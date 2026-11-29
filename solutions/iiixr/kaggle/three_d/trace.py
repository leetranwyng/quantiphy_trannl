"""Instrumentation imported by the isolated upstream subprocesses."""
from __future__ import annotations

import hashlib
import io
import json
import os
import random
import time
import uuid
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import numpy as np

CURRENT_VIDEO = None
VIDEO_TOKEN_BUDGETS = (3072, 1536, 768)


def identify(video_id):
    global CURRENT_VIDEO
    CURRENT_VIDEO = str(video_id)


def start():
    random.seed(0)
    np.random.seed(0)
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        import torch

        torch.cuda.init()
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        torch.cuda.reset_peak_memory_stats()


def write_usage():
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        import torch

        print("IIIXR_GPU_USAGE", json.dumps({
            "allocated_peak_bytes": torch.cuda.max_memory_allocated(),
            "reserved_peak_bytes": torch.cuda.max_memory_reserved(),
        }), flush=True)


def value(obj):
    if hasattr(obj, "detach"):
        obj = obj.detach().cpu()
        if str(obj.dtype) == "torch.bfloat16":
            obj = obj.float()
        return obj.numpy()
    return np.asarray(obj)


def blob(**arrays):
    stream = io.BytesIO()
    np.savez_compressed(stream, **{key: value(v) for key, v in arrays.items() if v is not None})
    data = stream.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    path = Path(os.environ["IIIXR_TRACE_DIR"]) / "arrays" / f"{digest}.npz"
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    return path.relative_to(Path(os.environ["IIIXR_TRACE_DIR"])).as_posix()


def log(kind, context=None, **fields):
    scope = context or {}
    location = {key: val for key in ("v", "j", "fi", "k", "oid", "desc", "text", "phrase", "key", "vi")
                if isinstance((val := scope.get(key)), (int, float, str, np.integer))}
    record = {"event_id": uuid.uuid4().hex, "parent_id": os.environ["IIIXR_STAGE_EVENT"], "video_id": CURRENT_VIDEO,
              "kind": kind, "timestamp": time.time(), "location": location, **fields}
    with (Path(os.environ["IIIXR_TRACE_DIR"]) / "calls.jsonl").open("a", encoding="utf-8") as out:
        out.write(json.dumps(record, default=str, ensure_ascii=False, allow_nan=False) + "\n")


def arrays(kind, context, **values):
    log(kind, context, artifact=blob(**values))


def geometry(row, track, **values):
    log("measurement", question_id=int(row["id"]), video_id=row["video_id"],
        artifact=blob(**values), frame_indices=track.okc.tolist(),
        track_key=track.q.get("key"), note="See the trace array and corresponding measurement CSV")


class SamplingParams(SimpleNamespace):
    pass


MOLMO_SKIP_MODULES = ("model.vision_backbone", "vision_backbone", "lm_head", "model.transformer.ff_out", "ff_out")


class Molmo:
    """Run a single pointing prompt at a time on the worker's assigned GPU."""

    def __init__(self, model):
        import torch
        from transformers import AutoModelForImageTextToText, BitsAndBytesConfig, __version__

        print(f"Molmo Transformers {__version__}", flush=True)
        self.processor = self.load_processor(model)
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
            llm_int8_skip_modules=list(MOLMO_SKIP_MODULES),
        )
        self.model = AutoModelForImageTextToText.from_pretrained(
            model, trust_remote_code=True, local_files_only=True, dtype=torch.float16,
            device_map={"": 0}, attn_implementation="sdpa",
            quantization_config=quant,
        ).eval()
        vision = getattr(self.model, "vision_backbone", None) or getattr(
            getattr(self.model, "model", None), "vision_backbone", None
        )
        if vision is not None:
            if any(param.dtype == torch.uint8 for param in vision.parameters()):
                raise RuntimeError("Molmo vision_backbone was quantized to uint8; check llm_int8_skip_modules")
            if getattr(vision, "dtype", None) != torch.float16:
                vision.to(dtype=torch.float16)

    @staticmethod
    def load_processor(model):
        from transformers import AutoProcessor

        return AutoProcessor.from_pretrained(model, trust_remote_code=True, local_files_only=True)

    @staticmethod
    def point_inputs(processor, image, prompt):
        messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                                  {"type": "text", "text": prompt}]}]
        return processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                             return_tensors="pt", return_dict=True)

    def point(self, image, prompt):
        import torch

        raw_inputs = self.point_inputs(self.processor, image, prompt)
        inputs = {
            key: (
                val.to(device=self.model.device, dtype=torch.float16)
                if isinstance(val, torch.Tensor) and torch.is_floating_point(val)
                else (val.to(device=self.model.device) if isinstance(val, torch.Tensor) else val)
            )
            for key, val in raw_inputs.items()
        }
        with torch.inference_mode():
            output = self.model.generate(**inputs, do_sample=False, max_new_tokens=96)
        return self.processor.tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


class Qwen:
    """Preserve upstream prompts and frame order while bounding video prefill memory."""

    def __init__(self, model, **config):
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

        self.config = config
        self._video_frames = None
        self._video_blob_cache = {}
        self.processor = AutoProcessor.from_pretrained(model, local_files_only=True)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model, local_files_only=True, device_map={"": 0}, dtype=torch.float16,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                 bnb_4bit_compute_dtype=torch.float16),
            attn_implementation="sdpa",
        ).eval()

    def generate(self, requests, sampling, use_tqdm=False):
        import torch

        results = []
        for request in requests:
            media = {} if isinstance(request, str) else request.get("multi_modal_data", {})
            budgets = VIDEO_TOKEN_BUDGETS if media.get("video") else (None,)
            for i, budget in enumerate(budgets):
                try:
                    result = self._generate_request(request, media, sampling, budget)
                except torch.cuda.OutOfMemoryError:
                    if i + 1 == len(budgets):
                        raise
                    print(f"Qwen video CUDA out of memory with a {budget}-token budget. "
                          f"Retrying with {budgets[i + 1]}.", flush=True)
                else:
                    results.append(result)
                    break
                # Release the failed forward's tensors after leaving the exception handler.
                torch.cuda.empty_cache()
        return results

    def _generate_request(self, request, media, sampling, video_budget):
        import torch
        from transformers.video_utils import VideoMetadata

        started = time.time()
        prompt = request if isinstance(request, str) else request["prompt"]
        context = {} if isinstance(request, str) else request.get("trace_context", {})
        kwargs = {"text": [prompt], "return_tensors": "pt", "padding": True}
        metadata = None
        frames = None
        if media.get("image") is not None:
            kwargs["images"] = [media["image"]]
        if media.get("video"):
            frames, metadata = media["video"][0]
            if isinstance(metadata, dict):
                allowed = {f.name for f in fields(VideoMetadata)}
                do_sample_frames = bool(metadata.get("do_sample_frames", False))
                clean_metadata = {k: v for k, v in metadata.items() if k in allowed}
            else:
                do_sample_frames = False
                clean_metadata = metadata
            processor = self.processor.video_processor
            # One LLM video token covers a temporal patch and a spatial merge block.
            pixels_per_token = processor.temporal_patch_size * (processor.patch_size * processor.merge_size) ** 2
            pixel_budget = min(video_budget * pixels_per_token, processor.size["longest_edge"])
            video_kwargs = {
                "video_metadata": [clean_metadata],
                "do_sample_frames": do_sample_frames,
                "size": {"shortest_edge": min(processor.size["shortest_edge"], pixel_budget),
                         "longest_edge": pixel_budget},
            }
            if hasattr(processor, "cap_pixels_per_frame"):
                # Transformers 5.18's per-frame path can override the total budget.
                video_kwargs["cap_pixels_per_frame"] = False
            kwargs.update(videos=[frames], videos_kwargs=video_kwargs)

        event = {"prompt": prompt, "artifact": None, "media_artifact": None, "media_metadata": metadata,
                 "generation": vars(sampling), "start": started, **context}
        if video_budget is not None:
            event["video_token_budget"] = video_budget
        try:
            batch = self.processor(**kwargs)
            if video_budget is not None:
                grid = batch["video_grid_thw"]
                video_tokens = int(grid.prod(dim=-1).sum().item()) // processor.merge_size ** 2
                event.update(video_tokens=video_tokens, video_grid_thw=grid.tolist())
                if video_tokens > video_budget:
                    raise ValueError(f"Qwen processor produced {video_tokens} video tokens, exceeding {video_budget}")
            token_tensors = {k: batch[k] for k in batch if k not in ("pixel_values", "pixel_values_videos")}
            event["artifact"] = blob(**token_tensors) if token_tensors else None
            if "pixel_values_videos" in batch and frames is not None:
                if frames is not self._video_frames:
                    self._video_frames = frames
                    self._video_blob_cache.clear()
                if video_budget not in self._video_blob_cache:
                    self._video_blob_cache[video_budget] = blob(pixel_values_videos=batch["pixel_values_videos"])
                event["media_artifact"] = self._video_blob_cache[video_budget]
            elif "pixel_values" in batch:
                event["media_artifact"] = blob(pixel_values=batch["pixel_values"])
            batch = batch.to(getattr(self.model, "device", "cuda:0"))
            limits = {"max_new_tokens": sampling.max_tokens, "do_sample": sampling.temperature > 0}
            if limits["do_sample"]:
                limits.update(temperature=sampling.temperature, top_k=sampling.top_k, top_p=sampling.top_p)
                torch.manual_seed(sampling.seed)
            with torch.inference_mode():
                generated = self.model.generate(**batch, **limits)
            ids = generated[0][batch.input_ids.shape[1]:]
            response = self.processor.decode(ids, skip_special_tokens=True)
            log("generation", response=response, **event)
            return SimpleNamespace(outputs=[SimpleNamespace(text=response)],
                                   prompt_token_ids=batch.input_ids[0].tolist())
        except Exception as exc:
            log("generation_error", error=repr(exc), **event)
            raise
