from __future__ import annotations

import datetime
import json
import os
import shlex
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from solutions.physmind.colab.download_weights import default_sam3_checkpoint_path
from solutions.physmind.colab.manifest_utils import (
    classify_physmind_run,
    load_manifest,
    sha256_file,
    verify_physmind_checkout,
    verify_zip_archive,
)
from solutions.physmind.colab.replay_t2 import run_t2_replay
from solutions.physmind.colab.setup_env import (
    SECRET_ENV_KEYS,
    build_pm312_env_vars,
    run_logged_shell,
)


def resolve_sam3_checkpoint_path(
    physmind_dir: Path,
    *,
    hf_hub_cache: Optional[Path] = None,
) -> Optional[Path]:
    """Locate local facebook/sam3 checkpoint (sam3.pt) so SAM 3 loads offline without HF_TOKEN."""
    local_ckpt = default_sam3_checkpoint_path(physmind_dir)
    if local_ckpt.is_file() and local_ckpt.stat().st_size > 0:
        return local_ckpt

    hub_cache = hf_hub_cache or (Path.home() / ".cache" / "huggingface" / "hub")
    sam3_snapshots = hub_cache / "models--facebook--sam3" / "snapshots"
    if sam3_snapshots.is_dir():
        candidates = [
            p
            for p in sam3_snapshots.glob("*/sam3.pt")
            if p.is_file() and p.stat().st_size > 0
        ]
        if candidates:
            candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            return candidates[0]
    return None


def build_local_qwen_runtime_env(
    *,
    pm312_dir: Path,
    cuda_dir: Path,
    physmind_dir: Path,
    qwen_python: str,
    qwen_model_path: str,
    trace_dir: Path,
    model_name: str = "Qwen/Qwen3.5-9B",
    strict_local: bool = True,
    allow_direct_fallback: bool = False,
    num_frames: int = 8,
    max_output_tokens: int = 4096,
    request_timeout: float = 300.0,
    sam3_checkpoint_path: Optional[Path] = None,
) -> Dict[str, str]:
    env = build_pm312_env_vars(pm312_dir, cuda_dir)
    for key in SECRET_ENV_KEYS:
        env.pop(key, None)
    existing_pp = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        str(physmind_dir) if not existing_pp else f"{physmind_dir}{os.pathsep}{existing_pp}"
    )
    env.update(
        {
            "PHYSMIND_PROVIDER": "local_qwen",
            "PHYSMIND_MODEL": model_name,
            "PHYSMIND_NUM_FRAMES": str(num_frames),
            "PHYSMIND_MAX_OUTPUT_TOKENS": str(max_output_tokens),
            "PHYSMIND_REQUEST_TIMEOUT": str(request_timeout),
            "PHYSMIND_STRICT_LOCAL": "1" if strict_local else "0",
            "PHYSMIND_ALLOW_DIRECT_FALLBACK": "1" if allow_direct_fallback else "0",
            "PHYSMIND_LOCAL_QWEN_PYTHON": str(qwen_python),
            "PHYSMIND_LOCAL_QWEN_MODEL_PATH": str(qwen_model_path),
            "PHYSMIND_LOCAL_QWEN_WORKER_SCRIPT": str(
                physmind_dir / "scripts" / "world_model" / "local_qwen_worker.py"
            ),
            "PHYSMIND_LOCAL_QWEN_TRACE_DIR": str(trace_dir),
            "PHYSMIND_LOCAL_QWEN_DEVICE": "cuda",
            "PHYSMIND_LOCAL_QWEN_DTYPE": "bfloat16",
            "PHYSMIND_LOCAL_QWEN_ENABLE_THINKING": "0",
            "PHYSMIND_LOCAL_QWEN_DO_SAMPLE": "0",
            "PHYSMIND_MOGE2_MODEL": "microsoft/moge-2-vitl-normal",
        }
    )
    resolved_sam3 = sam3_checkpoint_path or resolve_sam3_checkpoint_path(physmind_dir)
    if resolved_sam3 is not None:
        env["PHYSMIND_SAM3_CHECKPOINT"] = str(resolved_sam3)
        env["PHYSMIND_SAM3_VIDEO_TRACKS_CMD"] = (
            f"python -m scripts.world_model.run_sam3_video_tracks --checkpoint {shlex.quote(str(resolved_sam3))}"
        )
    return env


def run_preflight_and_t1_smoke(
    *,
    physmind_dir: Path,
    pm312_dir: Path,
    cuda_dir: Path,
    qwen_python: str,
    qwen_model_path: str,
    out_dir: Path,
    model_name: str = "Qwen/Qwen3.5-9B",
) -> Dict[str, Any]:
    """Run CUDA extension preflight + T1 live child-subprocess local_qwen check (zero paid keys)."""
    log_dir = out_dir / "logs"
    trace_dir = out_dir / "t1_smoke_traces"
    env = build_local_qwen_runtime_env(
        pm312_dir=pm312_dir,
        cuda_dir=cuda_dir,
        physmind_dir=physmind_dir,
        qwen_python=qwen_python,
        qwen_model_path=qwen_model_path,
        trace_dir=trace_dir,
        model_name=model_name,
        strict_local=True,
        allow_direct_fallback=False,
        max_output_tokens=128,
        request_timeout=240.0,
    )

    run_logged_shell(
        """
        CUDA_VISIBLE_DEVICES=0 python - <<'PY'
import torch
import xformers.ops
import flash_attn
import nvdiffrast.torch
import kaolin
import pytorch3d
import gsplat
import spconv.pytorch

print("torch:", torch.__version__, "cuda:", torch.version.cuda)
print("gpu:", torch.cuda.get_device_name(0))
print("CUDA extensions OK")
PY
        python -c "from sam3.model_builder import build_sam3_video_predictor; print('SAM3 OK')"
        python -c "from moge.model.v2 import MoGeModel; print('MoGe-2 OK')"
        python -c "from geocalib import GeoCalib; print('GeoCalib OK')"
        python physmind.py --help >/dev/null && echo "physmind CLI OK"

        # T1: child Python process invoking local_qwen natively with ZERO paid API keys
        python - <<'PY'
import os, json
from utils.config import build_model_config, PAID_API_KEY_ENV_VARS
from agent.query import answer_text_only
from utils.json_parsing import extract_json_object

for key in PAID_API_KEY_ENV_VARS:
    assert not os.environ.get(key), f"Unexpected paid key in preflight env: {key}"

cfg = build_model_config(strict_local=True, max_output_tokens=64)
resp = answer_text_only(
    config=cfg,
    prompt='Return strictly valid JSON inside <answer> </answer>: {"status": "local_qwen_ready"}',
    request_context={"stage": "t1_preflight_smoke"},
)
parsed = extract_json_object(resp.text)
print("T1 local_qwen parsed:", json.dumps(parsed), "usage:", resp.usage)
assert isinstance(parsed, dict), "Expected JSON dict from local_qwen smoke test"
PY
        """,
        name="12_preflight_and_t1_smoke",
        cwd=physmind_dir,
        log_dir=log_dir,
        env=env,
    )
    traces = sorted(str(p) for p in trace_dir.glob("*_trace.json"))
    if not traces:
        raise RuntimeError(f"T1 smoke completed but no trace JSON found in {trace_dir}")
    return {"status": "ok", "t1_trace_count": len(traces), "trace_dir": str(trace_dir)}


def sync_dir_to_drive(src_dir: Path, drive_dest_dir: Optional[Path]) -> Optional[str]:
    if not drive_dest_dir:
        return None
    drive_dest_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_dir, drive_dest_dir, dirs_exist_ok=True, symlinks=False)
    print(f"[drive-sync] synced {src_dir} -> {drive_dest_dir}", flush=True)
    return str(drive_dest_dir)


def _collect_question_records(
    run_dir: Path,
) -> tuple[List[Dict[str, Any]], Optional[str], Optional[str]]:
    records: List[Dict[str, Any]] = []
    failed_stage: Optional[str] = None
    failure_error: Optional[str] = None
    run_cfg_path = run_dir / "run_config.json"
    if run_cfg_path.is_file():
        rc = json.loads(run_cfg_path.read_text(encoding="utf-8"))
        wm_failures = rc.get("world_modeling_failures") or {}
        if isinstance(wm_failures, dict) and wm_failures:
            first_failure = next(iter(wm_failures.values()))
            if isinstance(first_failure, dict):
                failed_stage = first_failure.get("failed_stage")
                raw_err = first_failure.get("error_message") or first_failure.get("message")
                if raw_err:
                    failure_error = str(raw_err)

    for fa_path in sorted(run_dir.glob("artifacts/scene_*/question_*/artifact-based-answering/final_answer/final_answer.json")):
        payload = json.loads(fa_path.read_text(encoding="utf-8"))
        records.append(
            {
                "scene_index": payload.get("scene_index"),
                "question_id": payload.get("question_id"),
                "question_type": payload.get("question_type"),
                "backend": payload.get("backend"),
                "status": payload.get("status"),
                "fallback_used": payload.get("backend") == "answer.direct_fallback"
                or bool(payload.get("fallback_used")),
                "direct_fallback_blocked": bool(payload.get("direct_fallback_blocked_by_policy")),
                "extracted_answer": payload.get("extracted_answer"),
                "failed_stage": payload.get("failed_stage"),
            }
        )
        pf = payload.get("pipeline_failure")
        if isinstance(pf, dict):
            if not failed_stage:
                failed_stage = pf.get("failed_stage")
            if not failure_error:
                raw_err = pf.get("error_message") or pf.get("message")
                if raw_err:
                    failure_error = str(raw_err)

    if failed_stage and not failure_error:
        for stage_json in sorted(run_dir.glob(f"artifacts/scene_*/world-modeling/*/{failed_stage}/{failed_stage}.json")):
            try:
                sp = json.loads(stage_json.read_text(encoding="utf-8"))
            except Exception:
                continue
            raw_err = sp.get("error_message") or sp.get("message")
            if raw_err:
                failure_error = str(raw_err)
                break

    if failure_error:
        failure_error = failure_error.strip()
        if len(failure_error) > 2000:
            failure_error = "...<truncated head>...\n" + failure_error[-2000:]
    return records, failed_stage, failure_error


def package_and_verify_run(
    *,
    out_dir: Path,
    zip_name: str,
    drive_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Create a ZIP archive of out_dir, verify CRC + SHA-256, and verify Drive copy byte-for-byte."""
    local_zip = out_dir.parent / zip_name
    with zipfile.ZipFile(local_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(out_dir.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=str(file_path.relative_to(out_dir)))

    verification = verify_zip_archive(local_zip)
    drive_zip_info: Optional[Dict[str, Any]] = None
    if drive_dir:
        drive_dir.mkdir(parents=True, exist_ok=True)
        drive_zip = drive_dir / zip_name
        shutil.copy2(local_zip, drive_zip)
        drive_sha = sha256_file(drive_zip)
        if drive_sha != verification["sha256"]:
            raise RuntimeError(
                f"Drive ZIP SHA-256 mismatch! local={verification['sha256']} drive={drive_sha}"
            )
        drive_zip_info = {
            "drive_zip_path": str(drive_zip),
            "sha256": drive_sha,
            "sha256_match": True,
        }
        print(
            f"[archive] verified Drive ZIP: {drive_zip} ({verification['size_bytes'] / (1024**2):.2f} MB, sha256={drive_sha[:16]}...)",
            flush=True,
        )

    return {
        "local_zip": verification,
        "drive_zip": drive_zip_info,
    }


def execute_08c_mode(
    *,
    mode: str,
    parent_repo_dir: Path,
    physmind_dir: Path,
    pm312_dir: Path,
    cuda_dir: Path,
    qwen_python: str,
    qwen_model_path: str,
    dataset_root: Optional[Path],
    out_dir: Path,
    scene_id: int = 10000,
    strict_local: bool = True,
    allow_direct_fallback: bool = False,
    stop_after_stage: str = "evaluation",
    resume_run_dir: Optional[str] = None,
    baseline_08b_zip: Optional[Path] = None,
    drive_dir: Optional[Path] = None,
    manifest: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Unified execution entrypoint for 08c notebook modes: smoke, t2_replay, t3_subset, t4_full."""
    cfg = manifest or load_manifest()
    vlm = cfg["local_vlm"]
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir / "logs"

    checkout_report = verify_physmind_checkout(
        physmind_dir,
        manifest=cfg,
        require_submodules_checked_out=False,
        require_exact_fork_sha=False,
    )
    run_id = out_dir.name
    drive_run_dir = (drive_dir / run_id) if drive_dir else None

    result_bundle: Dict[str, Any] = {
        "mode": mode,
        "scene_id": scene_id,
        "strict_local": strict_local,
        "allow_direct_fallback": allow_direct_fallback,
        "stop_after_stage": stop_after_stage,
        "started_at_utc": datetime.datetime.utcnow().isoformat() + "Z",
        "checkout": checkout_report,
        "local_vlm": vlm,
        "status": "running",
    }

    # Always run preflight + T1 smoke first
    t1_info = run_preflight_and_t1_smoke(
        physmind_dir=physmind_dir,
        pm312_dir=pm312_dir,
        cuda_dir=cuda_dir,
        qwen_python=qwen_python,
        qwen_model_path=qwen_model_path,
        out_dir=out_dir,
        model_name=vlm["model_id"],
    )
    result_bundle["t1_smoke"] = t1_info
    sync_dir_to_drive(out_dir, drive_run_dir)

    if mode == "smoke":
        result_bundle["status"] = "ok"
        (out_dir / "manifest_snapshot.json").write_text(
            json.dumps(result_bundle, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        sync_dir_to_drive(out_dir, drive_run_dir)
        return result_bundle

    if mode == "t2_replay":
        archive_zip = baseline_08b_zip or (
            parent_repo_dir / cfg["baseline_08b"]["archive"]
        )
        t2_summary = run_t2_replay(
            physmind_dir=physmind_dir,
            archive_08b_zip=archive_zip,
            work_dir=out_dir / "t2_replay",
            python_exe=str(pm312_dir / "bin" / "python"),
            local_qwen_python=qwen_python,
            local_qwen_model_path=qwen_model_path,
            local_qwen_worker_script=str(
                physmind_dir / "scripts" / "world_model" / "local_qwen_worker.py"
            ),
            model_name=vlm["model_id"],
            device="cuda",
            dtype=vlm["dtype"],
        )
        result_bundle["t2_replay"] = t2_summary
        result_bundle["status"] = "ok" if t2_summary["validation"]["ok"] else "validation_warning"
        (out_dir / "manifest_snapshot.json").write_text(
            json.dumps(result_bundle, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        sync_dir_to_drive(out_dir, drive_run_dir)
        return result_bundle

    if mode not in {"t3_subset", "t4_full"}:
        raise ValueError(f"Unsupported 08c mode: {mode!r}. Choose from smoke, t2_replay, t3_subset, t4_full.")
    if dataset_root is None:
        raise ValueError("dataset_root is required for t3_subset and t4_full modes.")

    sam3_ckpt = resolve_sam3_checkpoint_path(physmind_dir)
    if sam3_ckpt is None:
        raise FileNotFoundError(
            f"Missing local SAM 3 checkpoint ({default_sam3_checkpoint_path(physmind_dir)}). "
            "Re-run Cell 5 (download_all_weights) with HF_TOKEN in Colab Secrets so facebook/sam3 "
            "(sam3.pt + config.json) is cached locally before offline inference."
        )
    result_bundle["sam3_checkpoint_path"] = str(sam3_ckpt)

    question_types = (
        "predictive,counterfactual"
        if mode == "t3_subset"
        else "counterfactual,descriptive,explanatory,predictive"
    )
    trace_dir = out_dir / "local_qwen_traces"
    env = build_local_qwen_runtime_env(
        pm312_dir=pm312_dir,
        cuda_dir=cuda_dir,
        physmind_dir=physmind_dir,
        qwen_python=qwen_python,
        qwen_model_path=qwen_model_path,
        trace_dir=trace_dir,
        model_name=vlm["model_id"],
        strict_local=strict_local,
        allow_direct_fallback=allow_direct_fallback,
        num_frames=int(vlm["num_frames_direct_video"]),
        max_output_tokens=int(vlm["max_output_tokens"]),
        request_timeout=300.0,
        sam3_checkpoint_path=sam3_ckpt,
    )

    flags = [
        "python",
        "-u",
        "physmind.py",
        "--bench",
        "clevrer",
        "--mode",
        "world-model-agent",
        "--provider",
        "local_qwen",
        "--model",
        vlm["model_id"],
        "--num-frames",
        str(vlm["num_frames_direct_video"]),
        "--max-output-tokens",
        str(vlm["max_output_tokens"]),
        "--dataset-root",
        str(dataset_root),
        "--scene-ids",
        str(scene_id),
        "--limit",
        "1",
        "--question-types",
        question_types,
        "--stop-after-stage",
        stop_after_stage,
        "--debug-artifacts",
        "--no-persistent-workers",
    ]
    if strict_local:
        flags.append("--strict-local")
    if allow_direct_fallback:
        flags.append("--allow-direct-fallback")
    else:
        flags.append("--no-direct-fallback")
    if resume_run_dir:
        flags.extend(["--resume-run-dir", str(resume_run_dir)])

    run_root = physmind_dir / "runs"
    before = set(run_root.glob("*")) if run_root.exists() else set()
    exec_error: Optional[str] = None
    try:
        run_logged_shell(
            shlex.join(flags),
            name=f"13_physmind_{mode}",
            cwd=physmind_dir,
            log_dir=log_dir,
            env=env,
        )
    except Exception as exc:
        exec_error = str(exc)
        result_bundle["status"] = "partial_error"
        result_bundle["error_message"] = exec_error
    finally:
        after = set(run_root.glob("*")) if run_root.exists() else set()
        new_runs = sorted(after - before)
        if resume_run_dir and Path(resume_run_dir).is_dir():
            new_runs = sorted({*new_runs, Path(resume_run_dir)})
        copied_runs: List[str] = []
        for folder in new_runs:
            if folder.is_dir():
                dest = out_dir / "runs" / folder.name
                shutil.copytree(folder, dest, dirs_exist_ok=True, symlinks=False)
                copied_runs.append(str(dest))
        result_bundle["copied_runs"] = copied_runs

        # Classify latest run
        if copied_runs:
            latest_run = Path(copied_runs[-1])
            q_records, wm_failed_stage, wm_failure_tail = _collect_question_records(latest_run)
            classification = classify_physmind_run(
                question_records=q_records,
                world_modeling_failed_stage=wm_failed_stage,
            )
            result_bundle["run_classification"] = classification
            if wm_failed_stage or wm_failure_tail:
                result_bundle["world_modeling_failure"] = {
                    "failed_stage": wm_failed_stage,
                    "error_tail": wm_failure_tail,
                }
            metrics_file = latest_run / "metrics.json"
            if metrics_file.is_file():
                result_bundle["metrics"] = json.loads(metrics_file.read_text(encoding="utf-8"))
        if exec_error is None:
            result_bundle["status"] = "ok"
        result_bundle["finished_at_utc"] = datetime.datetime.utcnow().isoformat() + "Z"
        (out_dir / "manifest_snapshot.json").write_text(
            json.dumps(result_bundle, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        sync_dir_to_drive(out_dir, drive_run_dir)

    if exec_error is not None:
        raise RuntimeError(
            f"PhysMind {mode} exited with error (partial artifacts synced to Drive): {exec_error}"
        )
    return result_bundle
