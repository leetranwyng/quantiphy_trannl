from __future__ import annotations

import functools
import os
import re
from pathlib import Path

import cv2
import numpy as np
from jinja2 import Template

from code_as_world import evaluation as upstream
from code_as_world.kaggle.artifacts import read_json, sha256

from .common import (FPS, FRAMES, MODEL, MODEL_REV, MODEL_SHA, PIXELS, TEST_REV, VAL_FILE, VAL_REV,
                     fetch_jx, finite, read_csv)

TARGETS = {"q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "gate_proj", "down_proj",
           "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"}
TIME = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(?:seconds?\b|s\b)(?!\s*\^)", re.I)
JX_INFERENCE_FRAMES = 32
JX_INFERENCE_PIXELS = 262144
JX_VIDEO_PROFILE = {"max_frames": JX_INFERENCE_FRAMES, "max_pixels": JX_INFERENCE_PIXELS}
JX_VIDEO_SETTINGS = {"frames": JX_INFERENCE_FRAMES, "max_pixels": JX_INFERENCE_PIXELS, "sample_fps": None,
                     "video_sampling": "jx_inference_decord", "video_fps_argument": 2.0}


def prepared(path):
    info = read_json(path / "prepare.json")
    for name, expected in info["files"].items():
        if sha256(path / name) != expected:
            raise ValueError(f"Prepared file changed: {name}")
    return info


@functools.lru_cache(maxsize=8)
def _video_index(root_str):
    root = Path(root_str)
    if not root.is_dir():
        return {}
    index = {}
    for path in sorted(root.rglob("*.mp4")):
        index.setdefault(path.stem.strip(), []).append(path)
    return index


def resolve_video_path(row, cache=None):
    recorded = Path(row["video_path"])
    if recorded.is_file():
        return str(recorded)
    if cache is None:
        raise FileNotFoundError(f"Video not found at {recorded} and no cache directory was provided")
    cache_root = Path(cache).resolve()
    video_id = row["video_id"].strip()
    expected_sha = row["video_sha256"]
    candidates = []
    for sub in ("test", "validation"):
        candidates.extend(_video_index(str(cache_root / sub)).get(video_id, ()))
    if not candidates:
        candidates.extend(_video_index(str(cache_root)).get(video_id, ()))
    for candidate in candidates:
        if sha256(candidate) == expected_sha:
            return str(candidate)
    raise FileNotFoundError(
        f"Could not resolve video {video_id} (sha256={expected_sha[:12]}...) from {recorded} or cache {cache_root}"
    )


def ensure_cache_assets(cache, prepared_dir, scope):
    from huggingface_hub import snapshot_download

    cache_root = Path(cache).resolve()
    prepared_root = Path(prepared_dir).resolve()
    fetch_jx(cache_root / "jx", "answer_contract.py")
    inventory = read_json(prepared_root / "video_inventory.json")
    manifests = ("sanity_train.csv", "sanity_dev.csv") if scope == "sanity" else (
        "train_manifest.csv", "teacher_dev_manifest.csv", "evaluation_manifest.csv"
    )
    needed_test, needed_val = set(), set()
    for name in manifests:
        split = "validation" if name == "evaluation_manifest.csv" else "test"
        for row in read_csv(prepared_root / name):
            try:
                resolve_video_path(row, cache_root)
                continue
            except FileNotFoundError:
                pass
            key = f"{split}:{row['video_id']}"
            rel = Path(inventory[key]["path"]).name if key in inventory else f"{row['video_id']}.mp4"
            if split == "test":
                needed_test.add(f"**/{rel}")
                needed_test.add(rel)
            else:
                needed_val.add(f"**/{rel}")
                needed_val.add(rel)
    if needed_test:
        snapshot_download("PaulineLi/QuantiPhy", repo_type="dataset", revision=TEST_REV,
                          allow_patterns=sorted(needed_test), local_dir=cache_root / "test")
        _video_index.cache_clear()
    val_patterns = set(needed_val)
    if scope == "full" and not (cache_root / "validation" / VAL_FILE).is_file():
        val_patterns.add(VAL_FILE)
    if val_patterns:
        snapshot_download("PaulineLi/QuantiPhy-validation", repo_type="dataset", revision=VAL_REV,
                          allow_patterns=sorted(val_patterns), local_dir=cache_root / "validation")
        _video_index.cache_clear()


def runtime():
    import torch
    import torch.distributed as dist

    world, rank, local = (int(os.environ[key]) for key in ("WORLD_SIZE", "RANK", "LOCAL_RANK"))
    if world != 2 or torch.cuda.device_count() != 2:
        raise ValueError("Launch with torchrun --standalone --nproc-per-node=2 and two visible GPUs")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_device(local)
    dist.init_process_group("nccl")
    return rank, local, torch.device(f"cuda:{local}")


def model_snapshot(cache):
    from huggingface_hub import snapshot_download

    model_path = Path(snapshot_download(MODEL, revision=MODEL_REV, local_dir=cache / "model"))
    if sha256(model_path / "model.safetensors") != MODEL_SHA:
        raise ValueError("CAW-4B weights failed checksum")
    return model_path


def load_model(path, local_rank, train):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.float16, llm_int8_skip_modules=["visual", "lm_head"])
    processor = AutoProcessor.from_pretrained(path)
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.float16, device_map={"": local_rank},
                                                       quantization_config=quant, attn_implementation="sdpa")
    model.requires_grad_(False)
    if train:
        names = sorted(name for name, _ in model.named_modules()
                       if name.startswith("model.language_model.layers.") and name.rsplit(".", 1)[1] in TARGETS)
        if len(names) != 248 or {name.rsplit(".", 1)[1] for name in names} != TARGETS:
            raise ValueError(f"Unexpected CAW LoRA modules ({len(names)}): {names}")
        model.config.use_cache = False
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                                                 task_type="CAUSAL_LM", target_modules=names,
                                                 revision=MODEL_REV))
        trainable = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
        if len(trainable) != 496 or any(".language_model." not in name or "lora_" not in name for name, _ in trainable):
            raise ValueError("Unexpected trainable parameters in CAW")
        return model, processor, names
    return model.eval(), processor


def frame_indices(count, fps, times):
    # Spread the capped sample over the entire clip and retain requested instants.
    wanted = min(FRAMES, max(2, int(count / fps * FPS) // 2 * 2), count)
    wanted = max(1, wanted // 2 * 2)
    nominal = np.linspace(0, count - 1, wanted).round().astype(int).tolist()
    anchors = sorted({round(time * fps) for time in times if 0 <= round(time * fps) < count})
    occupied = set(nominal) & set(anchors)
    for index in anchors:
        if index in occupied:
            continue
        replaceable = set(nominal) - occupied
        if not replaceable:
            break
        nearest = min(replaceable, key=lambda value: (abs(value - index), value))
        nominal[nominal.index(nearest)] = index
        occupied.add(index)
    return sorted(nominal) if wanted > 1 else nominal * 2


@functools.lru_cache(maxsize=4)
def decoded_video(path, expected_sha, requested_times):
    if sha256(Path(path)) != expected_sha:
        raise ValueError(f"Video changed since preparation: {path}")
    cap = cv2.VideoCapture(path)
    try:
        count, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
        if count < 1 or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Unreadable training video: {path}")
        indices = frame_indices(count, fps, requested_times)
        frames = []
        seek_failed = False
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok or frame is None:
                seek_failed = True
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if seek_failed:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            all_frames = []
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                all_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if not all_frames:
                raise ValueError(f"Cannot decode any frame in {path}")
            count = len(all_frames)
            indices = frame_indices(count, fps, requested_times)
            frames = [all_frames[index] for index in indices]
        return np.stack(frames), indices, fps, count
    finally:
        cap.release()


@functools.lru_cache(maxsize=4)
def decoded_jx_inference_video(path, expected_sha):
    from decord import VideoReader, cpu
    from qwen_vl_utils import fetch_video

    if sha256(Path(path)) != expected_sha:
        raise ValueError(f"Video changed since preparation: {path}")
    reader = VideoReader(path, ctx=cpu(0), num_threads=1)
    frame_count = len(reader)
    fps = float(reader.get_avg_fps())
    del reader
    nframes = min(JX_INFERENCE_FRAMES, frame_count // 2 * 2)
    if nframes < 2:
        raise ValueError(f"JX inference sampler requires at least two source frames: {path}")
    # Match the published infer.py, where explicit nframes takes precedence over video_fps.
    (frames, metadata), _ = fetch_video(
        dict(video=path, min_pixels=0, max_pixels=JX_INFERENCE_PIXELS, video_fps=2.0, nframes=nframes),
        return_video_sample_fps=True, return_video_metadata=True,
    )
    metadata = {key: value for key, value in dict(metadata).items()
                if key in {"total_num_frames", "fps", "width", "height", "duration", "video_backend", "frames_indices"}}
    metadata["frames_indices"] = [int(index) for index in metadata["frames_indices"]]
    video = frames.permute(0, 2, 3, 1).cpu().numpy().astype(np.uint8)
    return video, metadata, fps


class Encoder:
    def __init__(self, processor, device, cache=None, *, jx_inference_video=False):
        self.processor = processor
        self.device = device
        self.cache = Path(cache).resolve() if cache is not None else None
        self.jx_inference_video = jx_inference_video
        self.template = Template(upstream.FORMAT_PROMPT.read_text(encoding="utf-8"))

    def inputs(self, row, clarification=None):
        import torch

        times = tuple(float(value) for value in TIME.findall(row["question"]))
        video_path = resolve_video_path(row, self.cache)
        if self.jx_inference_video:
            video, metadata, fps = decoded_jx_inference_video(video_path, row["video_sha256"])
            metadata = {**metadata, "fps": upstream._positive_float(row["fps"]) or 24.0,
                        "frames_indices": metadata["frames_indices"].copy()}
            indices = metadata["frames_indices"]
            video_options = {}
        else:
            video, indices, fps, count = decoded_video(video_path, row["video_sha256"], times)
            metadata = {"frames_indices": indices.copy(), "fps": fps, "total_num_frames": count}
            video_options = {"size": {"shortest_edge": 1024, "longest_edge": PIXELS * len(video)}}
        user = upstream._message_content(row, self.template)
        if clarification:
            user.append({"type": "text", "text": "\n" + clarification})
        messages = [{"role": "system", "content": upstream.SYSTEM_PROMPT}, {"role": "user", "content": user}]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False,
                                                    enable_thinking=False) + "<think>\n\n</think>\n\n"
        features = self.processor(text=prompt, videos=[video], return_tensors="pt",
                                  videos_kwargs={"return_metadata": True, "do_sample_frames": False,
                                                 "video_metadata": [metadata], **video_options})
        inputs = {key: value.to(self.device, dtype=torch.float16 if key == "pixel_values_videos" else value.dtype)
                  for key, value in features.items() if isinstance(value, torch.Tensor)}
        grid = inputs["video_grid_thw"][0].tolist()
        patch = self.processor.video_processor.patch_size
        actual_pixels = grid[1] * grid[2] * patch**2
        processed_frames = grid[0] * self.processor.video_processor.temporal_patch_size
        if not self.jx_inference_video and actual_pixels > PIXELS:
            raise ValueError(f"Processor exceeded frame pixel budget for {row['id']}: {grid}")
        trace = {"prompt": prompt, "frame_indices": indices, "frame_timestamps": [index / fps for index in indices],
                 "video_fps": fps, "processor_timestamp_fps": metadata["fps"], "video_grid_thw": grid,
                 "input_tokens": inputs["input_ids"].shape[1], "decoded_pixels_per_frame": video.shape[1] * video.shape[2],
                 "processed_frames": processed_frames, "pixels_per_frame": actual_pixels,
                 "distinct_source_frames": len(set(indices)),
                 "requested_timestamps": times, "nearest_frame_error_seconds": {
                     str(time): min(abs(time - index / fps) for index in indices) for time in times}}
        return inputs, trace

    def supervised(self, row):
        import torch

        inputs, trace = self.inputs(row)
        answer = f"{row['teacher_value']} {row['unit']}"
        tokenizer = self.processor.tokenizer
        suffix = tokenizer.encode(answer + "<|im_end|>", add_special_tokens=False)
        if len(suffix) < 2 or suffix[-1] != tokenizer.convert_tokens_to_ids("<|im_end|>"):
            raise ValueError("Missing supervised answer/EOS tokens")
        targets = torch.tensor([suffix], dtype=torch.long, device=self.device)
        inputs["input_ids"] = torch.cat((inputs["input_ids"], targets), dim=1)
        for key in ("attention_mask", "mm_token_type_ids", "token_type_ids"):
            if key in inputs:
                fill = 1 if key == "attention_mask" else 0
                extension = torch.full_like(targets, fill, dtype=inputs[key].dtype)
                inputs[key] = torch.cat((inputs[key], extension), dim=1)
        trace.update(assistant_answer=answer, supervised_token_ids=suffix)
        return inputs, targets, trace


def validate_generation(contract, row, answer, ids, eos, clarification):
    ended = bool(ids and ids[-1] in eos)
    if row["unit"]:
        return contract.validate_answer(answer, row["question"], new_tokens=len(ids), ended_with_eos=ended,
                                        require_known_eos=True, enforce_six_digits=bool(clarification))
    # Use the benchmark's native numeric scale when the question leaves the unit unspecified.
    raw = answer.strip().replace("−", "-")
    match = re.fullmatch(rf"({contract.NUMBER})\s*(.*?)", raw)
    value, unit = None, None
    reasons = []
    if match:
        number, suffix = match.groups()
        unit = contract.canonical_unit(suffix) if suffix else None
        value = finite(number)
        if value is None:
            reasons.append("NONFINITE_VALUE")
        elif value < 0 and contract.nonnegative_quantity(row["question"]):
            reasons.append("NEGATIVE_SCALAR_MAGNITUDE")
        if suffix and unit is None:
            reasons.append("MALFORMED_OR_UNRECOGNIZED_UNIT")
    else:
        reasons.append("MALFORMED_WHOLE_ANSWER")
    if not ended or len(ids) >= 64:
        reasons.append("MISSING_EOS_OR_TOKEN_LIMIT")
    return {"accepted": not reasons, "reasons": reasons, "parsed_value": value if not reasons else None,
            "requested_unit": None, "response_unit": unit, "ended_with_eos": ended}


def generate(model, encoder, contract, row):
    import torch

    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or ())
    attempts = []
    retry = (f"Answer this question in {row['unit']}. Return exactly one finite number with at most "
             "six significant digits followed by that unit. Do not include explanations." if row["unit"]
             else "Return exactly one finite number, optionally followed by its unit. Do not include explanations.")
    for clarification in (None, retry):
        inputs, trace = encoder.inputs(row, clarification)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            sequence = model.generate(**inputs, do_sample=False, max_new_tokens=64, use_cache=True)
        ids = sequence[0, trace["input_tokens"]:].tolist()
        answer = encoder.processor.tokenizer.decode(ids, skip_special_tokens=True)
        validation = validate_generation(contract, row, answer, ids, eos, clarification)
        attempts.append({**trace, "generated_ids": ids, "raw_output": answer, "validation": validation})
        if validation["accepted"]:
            break
    return {"id": row["id"], "video_id": row["video_id"], "group": row["group"],
            "video_sha256": row["video_sha256"], "attempts": attempts, "raw_output": answer,
            "parsed_value": validation["parsed_value"], "status": "parsed" if validation["accepted"] else "parse_failure"}
