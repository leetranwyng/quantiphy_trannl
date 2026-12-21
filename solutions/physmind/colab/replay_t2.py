from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional


VALID_GEOMETRY_TYPES = {"sphere", "box", "cylinder", "irregular"}
VALID_MATERIALS = {"metal", "rubber"}
PAID_KEY_ENVS = ("OPEN_ROUTER_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "CLOSEAI_API_KEY", "HF_TOKEN")


def _remap_label_input_path(raw_path: Any, label_inputs_dir: Path) -> Any:
    if not isinstance(raw_path, str) or not raw_path.strip():
        return raw_path
    normalized = raw_path.replace("\\", "/")
    marker = "/label_inputs/"
    if marker in normalized:
        suffix = normalized.split(marker, 1)[1]
        return str((label_inputs_dir / suffix).resolve())
    if normalized.endswith("/label_inputs"):
        return str(label_inputs_dir.resolve())
    return raw_path


def extract_and_remap_08b_track_inputs(
    archive_zip: Path,
    work_dir: Path,
) -> Dict[str, Any]:
    """Extract 08b track label inputs + object_plan (zero GT!) and remap stale /content paths."""
    work_dir.mkdir(parents=True, exist_ok=True)
    label_inputs_dir = work_dir / "label_inputs"
    label_inputs_dir.mkdir(parents=True, exist_ok=True)

    extracted_images: List[str] = []
    raw_label_inputs: Optional[Dict[str, Any]] = None
    raw_object_plan: Optional[Dict[str, Any]] = None

    with zipfile.ZipFile(archive_zip, "r") as zf:
        for member in zf.namelist():
            if member.endswith("/"):
                continue
            norm = member.replace("\\", "/")
            if norm.endswith("/sam3_video_track_label_inputs.json"):
                raw_label_inputs = json.loads(zf.read(member).decode("utf-8"))
            elif norm.endswith("/object_plan/object_plan.json"):
                raw_object_plan = json.loads(zf.read(member).decode("utf-8"))
            elif "/sam3_video_track_labels/label_inputs/" in norm:
                rel = norm.split("/sam3_video_track_labels/label_inputs/", 1)[1]
                dest = label_inputs_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(zf.read(member))
                extracted_images.append(str(dest.resolve()))

    if raw_label_inputs is None:
        raise FileNotFoundError(
            f"sam3_video_track_label_inputs.json not found in {archive_zip}"
        )
    if raw_object_plan is None:
        raise FileNotFoundError(f"object_plan.json not found in {archive_zip}")

    # Remap all stale /content paths cleanly to local extracted paths
    remapped = json.loads(json.dumps(raw_label_inputs))
    remapped["image_dir"] = str(label_inputs_dir.resolve())

    track_image_map: Dict[str, str] = {}
    for track in remapped.get("tracks", []):
        if not isinstance(track, dict):
            continue
        for key in ("representative_image_path", "representative_overlay_path", "selected_frame_image"):
            if key in track:
                track[key] = _remap_label_input_path(track[key], label_inputs_dir)
        rep_frame = track.get("representative_frame")
        if isinstance(rep_frame, dict):
            for key in ("representative_image_path", "representative_overlay_path", "selected_frame_image"):
                if key in rep_frame:
                    rep_frame[key] = _remap_label_input_path(rep_frame[key], label_inputs_dir)
        rep_frames = track.get("representative_frames")
        if isinstance(rep_frames, list):
            for item in rep_frames:
                if isinstance(item, dict):
                    for key in ("representative_image_path", "representative_overlay_path", "selected_frame_image"):
                        if key in item:
                            item[key] = _remap_label_input_path(item[key], label_inputs_dir)
        tid = str(track.get("track_id") or "")
        img_path = track.get("representative_image_path")
        if tid and img_path:
            if not Path(img_path).is_file():
                raise FileNotFoundError(
                    f"Remapped representative image missing for {tid}: {img_path}"
                )
            track_image_map[tid] = str(img_path)

    # Strip any question/answer fields defensively so T2 never sees GT
    sanitized_object_plan = json.loads(json.dumps(raw_object_plan))
    sanitized_object_plan["question"] = ""
    sanitized_object_plan["choices"] = []

    remapped_inputs_path = work_dir / "sam3_video_track_label_inputs.remapped.json"
    object_plan_path = work_dir / "object_plan.sanitized.json"
    remapped_inputs_path.write_text(
        json.dumps(remapped, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    object_plan_path.write_text(
        json.dumps(sanitized_object_plan, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {
        "label_inputs_path": remapped_inputs_path,
        "object_plan_path": object_plan_path,
        "label_inputs_dir": label_inputs_dir,
        "track_image_map": track_image_map,
        "extracted_image_count": len(extracted_images),
    }


def validate_track_labels_output(
    output_path: Path,
    *,
    expected_track_ids: List[str],
) -> Dict[str, Any]:
    if not output_path.is_file():
        raise FileNotFoundError(f"Track labels output file was not written: {output_path}")
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    if payload.get("status") != "ok":
        raise ValueError(f"Unexpected track labels status: {payload.get('status')!r}")
    labels = payload.get("track_labels")
    if not isinstance(labels, list):
        raise ValueError("track_labels must be a list.")

    by_id = {str(item.get("track_id")): item for item in labels if isinstance(item, dict)}
    missing = [tid for tid in expected_track_ids if tid not in by_id]
    if missing:
        raise ValueError(f"Missing expected track_ids in T2 output: {missing}")

    issues: List[str] = []
    for tid in expected_track_ids:
        item = by_id[tid]
        desc = str(item.get("description") or "").strip()
        geom = str(item.get("geometry_type") or "").strip()
        app = item.get("appearance") if isinstance(item.get("appearance"), dict) else {}
        color = str(app.get("color") or "").strip()
        mat = str(app.get("material") or "").strip()
        if not desc or desc == f"tracked dynamic object {tid}":
            issues.append(f"{tid}: placeholder or empty description {desc!r}")
        if geom not in VALID_GEOMETRY_TYPES:
            issues.append(f"{tid}: invalid geometry_type {geom!r}")
        if not color or color == "unknown":
            issues.append(f"{tid}: missing/unknown color {color!r}")
        if mat not in VALID_MATERIALS:
            issues.append(f"{tid}: invalid material {mat!r}")

    return {
        "ok": len(issues) == 0,
        "track_count": len(labels),
        "expected_track_ids": expected_track_ids,
        "issues": issues,
        "track_labels": labels,
    }


def run_t2_replay(
    *,
    physmind_dir: Path,
    archive_08b_zip: Path,
    work_dir: Path,
    python_exe: str,
    local_qwen_python: str,
    local_qwen_model_path: str,
    local_qwen_worker_script: Optional[str] = None,
    model_name: str = "Qwen/Qwen3.5-9B",
    device: str = "cuda",
    dtype: str = "bfloat16",
    request_timeout: float = 300.0,
) -> Dict[str, Any]:
    """Run T2: replay 08b track labeling through real child CLI using local_qwen (zero paid keys)."""
    staged = extract_and_remap_08b_track_inputs(archive_08b_zip, work_dir)
    trace_dir = work_dir / "local_qwen_traces"
    output_path = work_dir / "sam3_video_track_labels.json"

    env = os.environ.copy()
    for secret_key in PAID_KEY_ENVS:
        env.pop(secret_key, None)
    existing_pp = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        str(physmind_dir) if not existing_pp else f"{physmind_dir}{os.pathsep}{existing_pp}"
    )
    env.update(
        {
            "PHYSMIND_PROVIDER": "local_qwen",
            "PHYSMIND_MODEL": model_name,
            "PHYSMIND_STRICT_LOCAL": "1",
            "PHYSMIND_ALLOW_DIRECT_FALLBACK": "0",
            "PHYSMIND_LOCAL_QWEN_PYTHON": str(local_qwen_python),
            "PHYSMIND_LOCAL_QWEN_MODEL_PATH": str(local_qwen_model_path),
            "PHYSMIND_LOCAL_QWEN_TRACE_DIR": str(trace_dir),
            "PHYSMIND_LOCAL_QWEN_DEVICE": str(device),
            "PHYSMIND_LOCAL_QWEN_DTYPE": str(dtype),
            "PHYSMIND_LOCAL_QWEN_ENABLE_THINKING": "0",
            "PHYSMIND_LOCAL_QWEN_DO_SAMPLE": "0",
        }
    )
    if local_qwen_worker_script:
        env["PHYSMIND_LOCAL_QWEN_WORKER_SCRIPT"] = str(local_qwen_worker_script)

    cmd = [
        str(python_exe),
        "-m",
        "scripts.world_model.label_sam3_video_tracks",
        "--label-inputs",
        str(staged["label_inputs_path"]),
        "--object-plan",
        str(staged["object_plan_path"]),
        "--output",
        str(output_path),
        "--bench",
        "clevrer",
        "--provider",
        "local_qwen",
        "--model",
        model_name,
        "--request-timeout",
        str(request_timeout),
        "--strict-local",
    ]
    completed = subprocess.run(
        cmd,
        cwd=str(physmind_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    log_path = work_dir / "t2_replay.log"
    log_path.write_text(
        f"returncode={completed.returncode}\n"
        f"command={json.dumps(cmd)}\n"
        f"--- STDOUT ---\n{completed.stdout}\n"
        f"--- STDERR ---\n{completed.stderr}\n",
        encoding="utf-8",
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"T2 track labeling replay failed (exit={completed.returncode}). "
            f"See {log_path}\n{(completed.stderr or completed.stdout)[-1500:]}"
        )

    expected_ids = sorted(staged["track_image_map"].keys())
    validation = validate_track_labels_output(output_path, expected_track_ids=expected_ids)
    traces = sorted(str(p) for p in trace_dir.glob("*_trace.json"))
    summary = {
        "status": "ok" if validation["ok"] else "validation_warning",
        "output_path": str(output_path),
        "log_path": str(log_path),
        "trace_dir": str(trace_dir),
        "trace_count": len(traces),
        "validation": validation,
    }
    (work_dir / "t2_replay_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Replay 08b SAM3 track labeling with local_qwen (T2).")
    parser.add_argument("--physmind-dir", required=True)
    parser.add_argument("--archive-08b-zip", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--python-exe", default=sys.executable)
    parser.add_argument("--local-qwen-python", required=True)
    parser.add_argument("--local-qwen-model-path", required=True)
    parser.add_argument("--local-qwen-worker-script", default=None)
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--request-timeout", type=float, default=300.0)
    args = parser.parse_args(argv)

    summary = run_t2_replay(
        physmind_dir=Path(args.physmind_dir),
        archive_08b_zip=Path(args.archive_08b_zip),
        work_dir=Path(args.work_dir),
        python_exe=args.python_exe,
        local_qwen_python=args.local_qwen_python,
        local_qwen_model_path=args.local_qwen_model_path,
        local_qwen_worker_script=args.local_qwen_worker_script,
        model_name=args.model,
        device=args.device,
        dtype=args.dtype,
        request_timeout=args.request_timeout,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["validation"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
