from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from solutions.physmind.colab.manifest_utils import classify_physmind_run


PIPELINE_STAGE_SPECS = [
    {
        "id": "object_plan",
        "title": "Scene assessment & object plan",
        "suffix": "/object_plan/object_plan.json",
    },
    {
        "id": "sam3_video_tracks",
        "title": "SAM3 full-video tracking",
        "suffix": "/sam3_video_tracks/sam3_video_tracks.json",
    },
    {
        "id": "sam3_video_track_labels",
        "title": "SAM3 track VLM labeling",
        "suffix": "/sam3_video_track_labels/sam3_video_track_labels.json",
    },
    {
        "id": "moge2_intrinsics",
        "title": "MoGe-2 camera intrinsics",
        "suffix": "/moge2_intrinsics/moge2_intrinsics.json",
    },
    {
        "id": "video_metric_depth",
        "title": "Metric video depth",
        "suffix": "/video_metric_depth/video_metric_depth.json",
    },
    {
        "id": "sam3d_objects",
        "title": "SAM 3D Objects mesh reconstruction",
        "suffix": "/sam3d_objects/sam3d_meshes.json",
    },
    {
        "id": "mesh_conditioning",
        "title": "Mesh conditioning & scaling",
        "suffix": "/mesh_conditioning/mesh_conditioning.json",
    },
    {
        "id": "foundationpose",
        "title": "FoundationPose 6D pose tracking",
        "suffix": "/foundationpose/foundationpose_poses.json",
    },
    {
        "id": "pose_correction",
        "title": "GeoCalib gravity & pose correction",
        "suffix": "/pose_correction/pose_correction.json",
    },
    {
        "id": "simulatable_world_reconstruction",
        "title": "Simulatable world reconstruction (physics sysid)",
        "suffix": "/simulatable-world-reconstruction/summary/simulatable_world_reconstruction.json",
    },
]

STOP_STAGE_ORDER = {
    "object-planning": 0,
    "object-segmentation-and-event-detection": 2,
    "metric-mesh-reconstruction": 6,
    "pose-tracking": 8,
    "simulatable-world-reconstruction": 9,
    "query-conditioned-physical-rollout": 10,
    "answering": 11,
    "evaluation": 12,
}


class ArtifactStore:
    """Unified read-only interface over either a ZIP archive or an extracted run directory."""

    def __init__(self, source: Path) -> None:
        self.source = Path(source)
        self._zf: Optional[zipfile.ZipFile] = None
        self.crc_ok: Optional[bool] = None
        if self.source.is_file() and self.source.suffix.lower() == ".zip":
            self._zf = zipfile.ZipFile(self.source, "r")
            bad = self._zf.testzip()
            if bad is not None:
                raise ValueError(f"ZIP CRC verification failed on member: {bad}")
            self.crc_ok = True
            self._entries: Dict[str, int] = {
                info.filename.replace("\\", "/"): info.file_size
                for info in self._zf.infolist()
                if not info.is_dir()
            }
        elif self.source.is_dir():
            self._entries = {
                str(p.relative_to(self.source)).replace("\\", "/"): p.stat().st_size
                for p in sorted(self.source.rglob("*"))
                if p.is_file()
            }
        else:
            raise FileNotFoundError(f"PhysMind archive or directory not found: {self.source}")
        self._names = sorted(self._entries.keys())

    def close(self) -> None:
        if self._zf is not None:
            self._zf.close()
            self._zf = None

    def __enter__(self) -> "ArtifactStore":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    @property
    def is_zip(self) -> bool:
        return self._zf is not None

    def list_names(self) -> List[str]:
        return list(self._names)

    def file_size(self, name: str) -> int:
        return self._entries.get(name, 0)

    def find_all(self, suffix: str) -> List[str]:
        norm = suffix.replace("\\", "/")
        return [n for n in self._names if n.endswith(norm)]

    def find_one(self, suffix: str) -> Optional[str]:
        matches = self.find_all(suffix)
        return matches[0] if matches else None

    def read_bytes(self, name: str) -> bytes:
        if self._zf is not None:
            return self._zf.read(name)
        return (self.source / name).read_bytes()

    def read_text(self, name: str) -> str:
        return self.read_bytes(name).decode("utf-8", errors="replace")

    def read_json(self, name: str) -> Any:
        return json.loads(self.read_text(name))

    def read_optional_json(self, suffix: str) -> tuple[Optional[str], Any]:
        match = self.find_one(suffix)
        if not match:
            return None, None
        return match, self.read_json(match)


def _load_vlm_calls(store: ArtifactStore) -> tuple[str, List[Dict[str, Any]]]:
    """Load VLM call records from either native 08c local_qwen_traces or legacy 08b calls/."""
    calls: List[Dict[str, Any]] = []

    # 1. Native 08c local_qwen_traces (*_trace.json)
    native_traces = sorted(
        n for n in store.list_names() if "local_qwen_traces/" in n and n.endswith("_trace.json")
    )
    if native_traces:
        for trace_name in native_traces:
            rec = store.read_json(trace_name)
            prefix = trace_name[: -len("_trace.json")]
            log_name = prefix + "_worker.log"
            prompt_txt_name = prefix + "_response.json.prompt.txt"
            req_name = prefix + "_request.json"
            resp_name = prefix + "_response.json"
            calls.append(
                {
                    "format": "local_qwen_native",
                    "id": rec.get("request_id") or Path(prefix).name,
                    "stage": rec.get("stage") or "unknown",
                    "scene_index": rec.get("scene_index"),
                    "question_id": rec.get("question_id"),
                    "question_type": rec.get("question_type"),
                    "track_id": rec.get("track_id"),
                    "model": rec.get("model"),
                    "status": rec.get("status") or "ok",
                    "error": rec.get("error"),
                    "elapsed_sec": rec.get("elapsed_sec"),
                    "peak_vram_gib": (rec.get("worker_metrics") or {}).get("peak_vram_gib"),
                    "usage": rec.get("usage") or {},
                    "finish_reason": rec.get("finish_reason"),
                    "image_count": rec.get("image_count", 0),
                    "image_paths": rec.get("image_paths") or [],
                    "prompt": rec.get("prompt_text") or "",
                    "expanded_prompt": store.read_text(prompt_txt_name) if prompt_txt_name in store._entries else "",
                    "raw_output": rec.get("raw_output") or rec.get("parsed_text") or "",
                    "parsed_text": rec.get("parsed_text") or "",
                    "log": store.read_text(log_name) if log_name in store._entries else "",
                    "request_json": store.read_json(req_name) if req_name in store._entries else None,
                    "response_json": store.read_json(resp_name) if resp_name in store._entries else None,
                    "trace_path": trace_name,
                }
            )
        return "08c_native", calls

    # 2. Legacy 08b monkey-patch calls/ (*_request.json + *_generation.json)
    legacy_reqs = sorted(
        n for n in store.list_names() if n.startswith("calls/") and n.endswith("_request.json")
    )
    for req_name in legacy_reqs:
        prefix = req_name[: -len("_request.json")]
        resp_name = prefix + "_response.json"
        gen_name = prefix + "_generation.json"
        if resp_name not in store._entries or gen_name not in store._entries:
            continue
        request = store.read_json(req_name)
        response = store.read_json(resp_name)
        gen = store.read_json(gen_name)
        content = [
            c
            for m in request.get("kwargs", {}).get("messages", [])
            for c in (m.get("content") if isinstance(m.get("content"), list) else [{"type": "text", "text": str(m.get("content") or "")}])
        ]
        prompt = "\n\n".join(c["text"] for c in content if isinstance(c, dict) and c.get("type") == "text")
        media = [
            "calls/" + c["image_url"]["url"]["file"]
            for c in content
            if isinstance(c, dict) and c.get("type") == "image_url" and isinstance(c.get("image_url", {}).get("url"), dict)
        ]
        log_name = prefix + "_worker.log"
        prompt_txt_name = prefix + "_generation.json.prompt.txt"
        calls.append(
            {
                "format": "08b_legacy",
                "id": prefix.split("/")[-1],
                "stage": "08b_call",
                "scene_index": None,
                "question_id": None,
                "question_type": None,
                "track_id": None,
                "model": response.get("model"),
                "status": "ok",
                "error": None,
                "elapsed_sec": gen.get("seconds"),
                "peak_vram_gib": gen.get("peak_allocated_gib"),
                "usage": response.get("usage") or {},
                "finish_reason": gen.get("finish_reason"),
                "image_count": len(media),
                "image_paths": media,
                "prompt": prompt,
                "expanded_prompt": store.read_text(prompt_txt_name) if prompt_txt_name in store._entries else "",
                "raw_output": gen.get("raw") or gen.get("text") or "",
                "parsed_text": gen.get("text") or "",
                "log": store.read_text(log_name) if log_name in store._entries else "",
                "request_json": request,
                "response_json": response,
                "generation_json": gen,
                "trace_path": req_name,
            }
        )
    return ("08b_legacy" if calls else "08c_native"), calls


def _evaluate_stage_statuses(
    store: ArtifactStore,
    *,
    run_config: Dict[str, Any],
    world_modeling_failure: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    stop_stage = str(run_config.get("stop_after_stage") or "evaluation")
    max_stage_idx = STOP_STAGE_ORDER.get(stop_stage, 12)
    failed_stage_id = (
        str(world_modeling_failure.get("failed_stage") or world_modeling_failure.get("failed_tool") or "")
        if isinstance(world_modeling_failure, dict)
        else ""
    )

    stages: List[Dict[str, Any]] = []
    upstream_failed = False

    for idx, spec in enumerate(PIPELINE_STAGE_SPECS):
        sid = spec["id"]
        path, payload = store.read_optional_json(spec["suffix"])
        if path is not None and isinstance(payload, dict):
            raw_status = str(payload.get("status") or "ok").lower()
            if raw_status in {"ok", "loaded", "bootstrap", "dry_run"}:
                state = "ok"
                detail = f"status={raw_status}"
            elif raw_status in {"skipped", "not_required"}:
                state = "not_required_by_route"
                detail = f"status={raw_status}"
            else:
                state = "stage_failed"
                detail = str(payload.get("error_message") or payload.get("message") or f"status={raw_status}")
                upstream_failed = True
        else:
            if sid == failed_stage_id:
                state = "stage_failed"
                detail = str((world_modeling_failure or {}).get("error_message") or "stage failed")
                upstream_failed = True
            elif idx > max_stage_idx:
                state = "not_required_by_route"
                detail = f"Not required (stop_after_stage={stop_stage})"
            elif upstream_failed:
                state = "not_required_by_route"
                detail = f"Not reached because earlier stage '{failed_stage_id or 'world-modeling'}' failed"
            else:
                state = "missing_artifact"
                detail = f"Expected artifact missing ({spec['suffix']})"

        stages.append(
            {
                "id": sid,
                "title": spec["title"],
                "state": state,
                "artifact_path": path,
                "detail": detail,
                "payload": payload,
            }
        )
    return stages


def load_physmind_run(source: Path) -> Dict[str, Any]:
    """Load all structured artifacts, traces, questions, and classifications from a 08b or 08c run."""
    with ArtifactStore(source) as store:
        run_format, calls = _load_vlm_calls(store)
        run_config_path, run_config = store.read_optional_json("/run_config.json")
        run_config = run_config if isinstance(run_config, dict) else {}
        metrics_path, metrics = store.read_optional_json("/metrics.json")
        metrics = metrics if isinstance(metrics, dict) else {}
        settings_path, settings = store.read_optional_json("settings.json")
        manifest_path, manifest_snapshot = store.read_optional_json("manifest_snapshot.json")
        timings_path, timings_raw = store.read_optional_json("/scene_timings.json")
        scene_timing = timings_raw[0] if isinstance(timings_raw, list) and timings_raw else {}

        trace_path = store.find_one("/trace.jsonl")
        trace_events: List[Dict[str, Any]] = []
        if trace_path:
            for line in store.read_text(trace_path).splitlines():
                if line.strip():
                    trace_events.append(json.loads(line))
        completed_by_qid = {
            int(ev["question_id"]): ev
            for ev in trace_events
            if ev.get("event") == "question_complete" and ev.get("question_id") is not None
        }

        mp_path, mp_raw = store.read_optional_json("/metric_predictions.json")
        metric_questions: List[Dict[str, Any]] = []
        scene_index: Optional[int] = None
        if isinstance(mp_raw, list) and mp_raw:
            scene_index = mp_raw[0].get("scene_index")
            metric_questions = sorted(
                mp_raw[0].get("questions") or [],
                key=lambda q: int(q.get("question_id", 0)),
            )

        val_path, val_raw = store.read_optional_json("input/validation.json")
        gt_by_qid: Dict[int, Dict[str, Any]] = {}
        if isinstance(val_raw, list) and val_raw:
            if scene_index is None:
                scene_index = val_raw[0].get("scene_index")
            for q in val_raw[0].get("questions") or []:
                gt_by_qid[int(q["question_id"])] = q

        # Collect per-question artifacts (final_answer.json, trajectory.json, result.json)
        final_answer_files = store.find_all("/artifact-based-answering/final_answer/final_answer.json")
        fa_by_qid: Dict[int, tuple[str, Dict[str, Any]]] = {}
        for fa_path in final_answer_files:
            payload = store.read_json(fa_path)
            if payload.get("question_id") is not None:
                fa_by_qid[int(payload["question_id"])] = (fa_path, payload)

        traj_files = store.find_all("/query-conditioned-physical-rollout/query_conditioned_physical_rollout/simulation/trajectory.json")
        traj_by_qid: Dict[int, tuple[str, Dict[str, Any]]] = {}
        for t_path in traj_files:
            payload = store.read_json(t_path)
            if payload.get("question_id") is not None:
                traj_by_qid[int(payload["question_id"])] = (t_path, payload)

        # Detect world modeling failure
        world_modeling_failure: Optional[Dict[str, Any]] = None
        wm_failures = run_config.get("world_modeling_failures")
        if isinstance(wm_failures, dict) and wm_failures:
            world_modeling_failure = next(iter(wm_failures.values()))
        if world_modeling_failure is None:
            for _, fa in fa_by_qid.values():
                if isinstance(fa.get("pipeline_failure"), dict):
                    world_modeling_failure = fa["pipeline_failure"]
                    break

        stages = _evaluate_stage_statuses(
            store,
            run_config=run_config,
            world_modeling_failure=world_modeling_failure,
        )

        # Build unified question rows
        all_qids = sorted(
            {int(q["question_id"]) for q in metric_questions}
            | set(fa_by_qid.keys())
            | set(completed_by_qid.keys())
        )
        mq_by_qid = {int(q["question_id"]): q for q in metric_questions}
        questions: List[Dict[str, Any]] = []
        for qid in all_qids:
            mq = mq_by_qid.get(qid, {})
            fa_path, fa = fa_by_qid.get(qid, (None, {}))
            traj_path, traj = traj_by_qid.get(qid, (None, {}))
            ev = completed_by_qid.get(qid, {})
            gold = gt_by_qid.get(qid, {})

            backend = str(fa.get("backend") or "unknown")
            fallback_used = bool(ev.get("fallback_used")) or backend == "answer.direct_fallback"
            fallback_blocked = bool(ev.get("direct_fallback_blocked")) or backend == "answer.direct_fallback_blocked"

            # Match VLM calls for this question
            matched_calls = [
                c for c in calls if c.get("question_id") == qid
            ]
            if not matched_calls and fa.get("raw_response"):
                raw_resp = str(fa["raw_response"]).strip()
                q_text = str(mq.get("question") or fa.get("question") or "")
                matched_calls = [
                    c
                    for c in calls
                    if (not q_text or q_text in c.get("prompt", ""))
                    and c.get("parsed_text", "").strip() == raw_resp
                ]

            q_record = {
                "question_id": qid,
                "question_type": mq.get("question_type") or fa.get("question_type") or gold.get("question_type") or "unknown",
                "question": mq.get("question") or fa.get("question") or gold.get("question") or "",
                "prediction": mq.get("prediction") if "prediction" in mq else fa.get("extracted_answer"),
                "expected_answer": mq.get("expected_answer") if "expected_answer" in mq else gold.get("answer"),
                "is_correct": mq.get("is_correct"),
                "choices": mq.get("choices") or [],
                "status": fa.get("status") or ev.get("status") or "unknown",
                "backend": backend,
                "fallback_used": fallback_used,
                "direct_fallback_blocked": fallback_blocked,
                "error_message": fa.get("error_message"),
                "reasoning_summary": fa.get("reasoning_summary"),
                "per_choice_results": fa.get("per_choice_results") or [],
                "final_answer_path": fa_path,
                "final_answer": fa,
                "trajectory_path": traj_path,
                "trajectory": traj,
                "trace_event": ev,
                "matched_calls": matched_calls,
            }
            questions.append(q_record)

        wm_failed_stage = (
            str(world_modeling_failure.get("failed_stage") or world_modeling_failure.get("failed_tool"))
            if isinstance(world_modeling_failure, dict)
            else None
        )
        classification = classify_physmind_run(
            question_records=questions,
            world_modeling_failed_stage=wm_failed_stage,
        )

        # Track labels & SAM3 tracks
        _, tracks_payload = store.read_optional_json("/sam3_video_tracks/sam3_video_tracks.json")
        _, label_inputs_payload = store.read_optional_json("/sam3_video_track_labels/sam3_video_track_label_inputs.json")
        _, track_labels_payload = store.read_optional_json("/sam3_video_track_labels/sam3_video_track_labels.json")
        _, object_plan_payload = store.read_optional_json("/object_plan/object_plan.json")

        # Find simulation / debug videos
        debug_videos = sorted(
            n for n in store.list_names() if n.lower().endswith(".mp4")
        )

        return {
            "source": str(source),
            "source_name": Path(source).name,
            "run_format": run_format,
            "crc_ok": store.crc_ok,
            "scene_index": scene_index,
            "run_config_path": run_config_path,
            "run_config": run_config,
            "metrics_path": metrics_path,
            "metrics": metrics,
            "settings": settings,
            "manifest_snapshot": manifest_snapshot,
            "scene_timing": scene_timing,
            "trace_path": trace_path,
            "trace_events": trace_events,
            "world_modeling_failure": world_modeling_failure,
            "stages": stages,
            "classification": classification,
            "questions": questions,
            "calls": calls,
            "tracks": tracks_payload,
            "label_inputs": label_inputs_payload,
            "track_labels": track_labels_payload,
            "object_plan": object_plan_payload,
            "debug_videos": debug_videos,
            "inventory": [(n, store.file_size(n)) for n in store.list_names()],
        }
