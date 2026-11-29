from __future__ import annotations

import argparse
import math
import os
import random
import tempfile
from contextlib import nullcontext
from pathlib import Path

from code_as_world.kaggle.artifacts import read_json, sha256, write_json

from .common import (FPS, FRAMES, MODEL, MODEL_REV, PIXELS, SEED, git_commit, load_contract, metrics,
                     read_csv, row_score)
from .runtime import JX_VIDEO_PROFILE, JX_VIDEO_SETTINGS, Encoder, generate, load_model, prepared, runtime

ACCUMULATION = 8
EFFECTIVE_BATCH = 16
LR = 5e-5


def epoch_batches(rows, epoch, rank):
    indices = list(range(len(rows)))
    random.Random(SEED + epoch).shuffle(indices)
    padding = -len(indices) % EFFECTIVE_BATCH
    indices += (indices * math.ceil(padding / len(indices)))[:padding]
    return [[rows[index] for index in indices[start + rank:start + EFFECTIVE_BATCH:2]]
            for start in range(0, len(indices), EFFECTIVE_BATCH)]


def checkpoint_steps(steps_per_epoch, epochs):
    return {epoch * steps_per_epoch + math.ceil(steps_per_epoch * quarter / 4)
            for epoch in range(epochs) for quarter in range(1, 5)}


def verify_sanity_receipt(receipt, files, commit, jx_inference_video):
    if (receipt.get("scope") != "sanity" or receipt.get("status") != "PASS"
            or receipt.get("prepared_files") != files or receipt.get("commit") != commit):
        raise ValueError("Sanity receipt must pass on this checkout and prepared split")
    expected = JX_VIDEO_PROFILE if jx_inference_video else None
    if receipt.get("jx_inference_video") != expected:
        raise ValueError("Sanity and full training must use the same video profile")
    if jx_inference_video:
        devices = receipt.get("gpus", {})
        if set(devices) != {"0", "1"} or any(
            "T4" not in gpu.get("name", "") or gpu.get("real_weight_updates", 0) < 1
            or gpu.get("max_processed_frames", 0) != expected["max_frames"] for gpu in devices.values()
        ):
            raise ValueError("JX video sanity must exercise 32 frames and verify a weight update on each T4")


def evaluate(model, encoder, contract, rows, rank):
    import torch.distributed as dist

    model.eval()
    results = []
    for row in rows[rank::2]:
        result = generate(model, encoder, contract, row)
        result["teacher_value"] = float(row["teacher_value"])
        result["mra"] = row_score(result["parsed_value"], result["teacher_value"])
        results.append(result)
    parts = [None, None]
    dist.all_gather_object(parts, results)
    return sorted(parts[0] + parts[1], key=lambda row: int(row["id"]))


def optimizer_step(batch, ddp, encoder, optimizer, scaler, trainable, device, seed, verify_update):
    import torch
    import torch.distributed as dist
    from torch.nn import functional as F

    for attempt in range(10):
        torch.manual_seed(seed)
        optimizer.zero_grad(set_to_none=True)
        trace = []
        for index, row in enumerate(batch):
            sync = ddp.no_sync() if index < len(batch) - 1 else nullcontext()
            with sync:
                inputs, targets, details = encoder.supervised(row)
                if encoder.jx_inference_video and verify_update:
                    print(f"GPU {device.index} JX video question {row['id']}: {details['processed_frames']} frames × "
                          f"{details['pixels_per_frame']} pixels, {details['input_tokens']} input tokens", flush=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    # Suffix-only causal loss also avoids allocating vocab logits for every video token.
                    logits = ddp(**inputs, use_cache=False, logits_to_keep=targets.shape[1] + 1).logits
                    loss = F.cross_entropy(logits[:, :-1].float().flatten(0, 1), targets.flatten())
                finite_loss = torch.isfinite(loss.detach()).to(dtype=torch.int32, device=device)
                dist.all_reduce(finite_loss, op=dist.ReduceOp.MIN)
                if not finite_loss.item():
                    raise FloatingPointError(f"Non-finite FP16 forward loss near question {row['id']}")
                scaler.scale(loss / len(batch)).backward()
            trace.append({"id": row["id"], "video_id": row["video_id"], "video_sha256": row["video_sha256"],
                          "loss": loss.item(), **details})
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0).item()
        tracked = next((p for p in trainable if p.grad is not None and p.grad.abs().max().item() > 0), None) if verify_update else None
        before = tracked.detach().clone() if tracked is not None else None
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= old_scale:
            if not math.isfinite(norm) or norm <= 0:
                raise FloatingPointError(f"Invalid LoRA gradient norm {norm}")
            changed = not torch.equal(before, tracked.detach()) if before is not None else None
            return {"gradient_norm": norm, "optimizer_changed_weight": changed,
                    "scaler": scaler.get_scale(), "fp16_retries": attempt,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(device), "microbatches": trace}
    raise FloatingPointError("FP16 gradient overflow persisted after 10 attempts")


def save_checkpoint(output, step, model, state, results, summary):
    import torch

    destination = output / f"checkpoint-{step:05d}"
    with tempfile.TemporaryDirectory(prefix=".saving-", dir=output) as temporary:
        staging = Path(temporary) / "checkpoint"
        model.save_pretrained(staging, save_embedding_layers=False)
        torch.save(state, staging / "trainer.pt")
        write_json(staging / "teacher_dev_predictions.json", results)
        write_json(staging / "metrics.json", summary)
        staging.rename(destination)
    return destination


def reload_adapter(model, checkpoint):
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    state = load_file(checkpoint / "adapter_model.safetensors")
    current = get_peft_model_state_dict(model)
    if set(state) != set(current):
        raise ValueError(f"Unexpected adapter keys in {checkpoint}")
    set_peft_model_state_dict(model, state)
    reloaded = get_peft_model_state_dict(model)
    if any(not torch.equal(saved, reloaded[key].detach().cpu()) for key, saved in state.items()):
        raise ValueError(f"Adapter reload failed verification in {checkpoint}")


def main():
    parser = argparse.ArgumentParser(description="Train configuration B with DDP on two T4 GPUs")
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scope", choices=("sanity", "full"), required=True)
    parser.add_argument("--sanity-receipt", type=Path)
    parser.add_argument("--jx-inference-video", action="store_true", dest="jx_inference_video",
                        help="Use the published JX inference video sampler during training")
    parser.add_argument("--epochs", type=int, default=2, help="Number of epochs for full training")
    args = parser.parse_args()
    if args.epochs < 1 or (args.scope == "sanity" and args.epochs != 2):
        parser.error("--epochs must be positive and applies only to --scope full")

    if args.jx_inference_video:
        os.environ["FORCE_QWENVL_VIDEO_READER"] = "decord"

    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from transformers import get_cosine_schedule_with_warmup

    info = prepared(args.prepared)
    current_commit = git_commit()
    sanity = args.scope == "sanity"
    if not sanity:
        if args.sanity_receipt:
            verify_sanity_receipt(read_json(args.sanity_receipt), info["files"], current_commit, args.jx_inference_video)
        elif not args.jx_inference_video:
            raise ValueError("Full training requires the successful sanity receipt")

    rank, local_rank, device = runtime()
    torch.manual_seed(SEED)
    train = read_csv(args.prepared / ("sanity_train.csv" if sanity else "train_manifest.csv"))
    dev = read_csv(args.prepared / ("sanity_dev.csv" if sanity else "teacher_dev_manifest.csv"))
    contract = load_contract(args.cache / "jx")
    model, processor, targets = load_model(args.cache / "model", local_rank, train=True)
    encoder = Encoder(processor, device, cache=args.cache, jx_inference_video=args.jx_inference_video)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.01)
    epochs = 1 if sanity else args.epochs
    epoch_steps = math.ceil(len(train) / EFFECTIVE_BATCH)
    total_steps = epoch_steps * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, math.ceil(total_steps * 0.05), total_steps)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)
    ddp = DistributedDataParallel(model, device_ids=[local_rank], broadcast_buffers=False)
    output = args.output.resolve()
    identity = {"scope": args.scope, "commit": current_commit, "prepared_commit": info["commit"],
                "manifest_hashes": info["files"], "model": MODEL,
                "revision": MODEL_REV, "frames": FRAMES, "sample_fps": FPS, "max_pixels": PIXELS, "lr": LR,
                "effective_batch_size": EFFECTIVE_BATCH, "gradient_accumulation_steps": ACCUMULATION,
                "epochs": epochs, "steps_per_epoch": epoch_steps, "target_modules": targets,
                "trainable_parameters": sum(parameter.numel() for parameter in trainable),
                "gradient_checkpointing": True, "optimizer": "AdamW", "weight_decay": 0.01,
                "warmup_fraction": 0.05, "gradient_clip": 1.0, "scheduler": "cosine", "precision": "NF4/fp16"}
    if args.jx_inference_video:
        identity.update(JX_VIDEO_SETTINGS)
    if rank == 0:
        print(f"Trainable LoRA parameters: {identity['trainable_parameters']}; projection modules: {len(targets)}", flush=True)
        if (output / "run.json").exists() and read_json(output / "run.json") != identity:
            raise ValueError("Training output belongs to a different run")
        write_json(output / "run.json", identity)
    dist.barrier()
    checkpoints = sorted(output.glob("checkpoint-*"))
    step = 0
    if checkpoints:
        latest = checkpoints[-1]
        reload_adapter(model, latest)
        state = torch.load(latest / "trainer.pt", map_location="cpu", weights_only=True)
        step = state["step"]
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
    save_at = checkpoint_steps(epoch_steps, epochs)
    for epoch in range(epochs):
        for batch_index, batch in enumerate(epoch_batches(train, epoch, rank), 1):
            expected_step = epoch * epoch_steps + batch_index
            if expected_step <= step:
                continue
            ddp.train()
            rate = scheduler.get_last_lr()[0]
            try:
                trace = optimizer_step(batch, ddp, encoder, optimizer, scaler, trainable, device,
                                       SEED + expected_step * 2 + rank, verify_update=sanity)
            except torch.cuda.OutOfMemoryError as error:
                if args.jx_inference_video:
                    write_json(output / f"oom_gpu_{rank}.json", {"rank": rank, "step": expected_step,
                               **JX_VIDEO_PROFILE,
                               "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                               "peak_reserved_bytes": torch.cuda.max_memory_reserved(device), "error": str(error)})
                raise
            scheduler.step()
            step = expected_step
            trace.update(step=step, rank=rank, lr=rate)
            write_json(output / "train_trace" / f"step-{step:05d}-gpu-{rank}.json", trace)
            if rank == 0:
                print(f"step {step}/{total_steps} lr={rate:.2g} loss={trace['microbatches'][-1]['loss']:.4f}", flush=True)
            if step not in save_at:
                continue
            results = evaluate(model, encoder, contract, dev, rank)
            if rank == 0:
                summary = metrics(results)
                checkpoint = save_checkpoint(output, step, model, {"step": step, "optimizer": optimizer.state_dict(),
                                             "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict()}, results, summary)
                print(f"{checkpoint.name}: teacher_dev macro MRA {summary['macro_mra']}", flush=True)
            dist.barrier()
            if sanity:
                reload_adapter(model, output / f"checkpoint-{step:05d}")

    if rank == 0:
        checkpoints = sorted(output.glob("checkpoint-*"))
        summaries = {path.name: read_json(path / "metrics.json") for path in checkpoints}
        best = max(checkpoints, key=lambda path: (summaries[path.name]["macro_mra"],
                                                  summaries[path.name]["all"]["coverage"], -int(path.name.split("-")[1])))
        chosen = {"checkpoint": best.name, "adapter_sha256": sha256(best / "adapter_model.safetensors"),
                  "adapter_config_sha256": sha256(best / "adapter_config.json"), "teacher_dev": summaries[best.name],
                  "checkpoints": summaries, "commit": current_commit, "prepared_commit": info["commit"],
                  "prepared_files": info["files"], "scope": args.scope}
        if args.jx_inference_video:
            chosen.update(jx_inference_video=JX_VIDEO_PROFILE, epochs=epochs, optimizer_steps=total_steps)
        if sanity:
            gpu_evidence = {str(gpu): [read_json(output / "train_trace" / f"step-{s:05d}-gpu-{gpu}.json")
                                       for s in range(1, total_steps + 1)] for gpu in (0, 1)}
            if (any(not any(t["gradient_norm"] > 0 and t["optimizer_changed_weight"] for t in traces)
                    for traces in gpu_evidence.values())
                    or not chosen["teacher_dev"]["all"]["parsed_n"]):
                raise ValueError("Sanity failed to verify optimizer progress or answer parsing")
            reload_adapter(model, best)
            chosen.update(status="PASS", gpus={gpu: {"name": torch.cuda.get_device_name(int(gpu)), "steps": len(traces),
                          "peak_allocated_bytes": max(t["peak_allocated_bytes"] for t in traces)}
                          for gpu, traces in gpu_evidence.items()})
            if args.jx_inference_video:
                for gpu, traces in gpu_evidence.items():
                    microbatches = [row for step_trace in traces for row in step_trace["microbatches"]]
                    chosen["gpus"][gpu].update(
                        peak_reserved_bytes=max(t["peak_reserved_bytes"] for t in traces),
                        max_input_tokens=max(row["input_tokens"] for row in microbatches),
                        min_distinct_source_frames=min(row["distinct_source_frames"] for row in microbatches),
                        max_processed_frames=max(row["processed_frames"] for row in microbatches),
                        max_pixels_per_frame=max(row["pixels_per_frame"] for row in microbatches),
                        real_weight_updates=sum(bool(t["optimizer_changed_weight"]) for t in traces),
                    )
            verify_sanity_receipt(chosen, info["files"], current_commit, args.jx_inference_video)
        write_json(output / "selection.json", chosen)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
