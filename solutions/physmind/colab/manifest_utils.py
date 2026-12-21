from __future__ import annotations

import hashlib
import json
import subprocess
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_MANIFEST_PATH = Path(__file__).resolve().parents[1] / "manifest.json"


def load_manifest(path: Optional[Path] = None) -> Dict[str, Any]:
    manifest_path = Path(path) if path else DEFAULT_MANIFEST_PATH
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_zip_archive(zip_path: Path) -> Dict[str, Any]:
    if not zip_path.is_file():
        raise FileNotFoundError(f"ZIP archive does not exist: {zip_path}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            raise ValueError(f"Corrupted ZIP member detected: {bad_member}")
        names = zf.namelist()
    return {
        "zip_path": str(zip_path),
        "size_bytes": zip_path.stat().st_size,
        "member_count": len(names),
        "sha256": sha256_file(zip_path),
        "crc_ok": True,
    }


def _git_output(args: List[str], cwd: Path) -> str:
    return subprocess.check_output(
        ["git", *args],
        cwd=str(cwd),
        text=True,
        stderr=subprocess.STDOUT,
    ).strip()


def verify_physmind_checkout(
    physmind_dir: Path,
    *,
    manifest: Optional[Dict[str, Any]] = None,
    require_submodules_checked_out: bool = False,
    require_exact_fork_sha: bool = True,
) -> Dict[str, Any]:
    cfg = manifest or load_manifest()
    fork_info = cfg["physmind_fork"]
    expected_fork_sha = fork_info["commit_sha"]
    actual_fork_sha = _git_output(["rev-parse", "HEAD"], cwd=physmind_dir)
    branch = _git_output(["branch", "--show-current"], cwd=physmind_dir)

    errors: List[str] = []
    if require_exact_fork_sha and actual_fork_sha != expected_fork_sha:
        errors.append(
            f"PhysMind fork HEAD {actual_fork_sha} != manifest pinned SHA {expected_fork_sha}"
        )

    submodule_reports: List[Dict[str, Any]] = []
    for sub in cfg["third_party_submodules"]:
        rel_path = sub["path"]
        expected_sha = sub["commit_sha"]
        tree_line = _git_output(["ls-tree", "HEAD", rel_path], cwd=physmind_dir)
        gitlink_sha = tree_line.split()[2] if len(tree_line.split()) >= 3 else ""
        if gitlink_sha != expected_sha:
            errors.append(
                f"Gitlink mismatch for {rel_path}: {gitlink_sha} != {expected_sha}"
            )
        sub_dir = physmind_dir / rel_path
        checked_out_sha: Optional[str] = None
        dirty = False
        if (sub_dir / ".git").exists():
            checked_out_sha = _git_output(["rev-parse", "HEAD"], cwd=sub_dir)
            dirty = bool(_git_output(["status", "--porcelain"], cwd=sub_dir))
            if checked_out_sha != expected_sha:
                errors.append(
                    f"Checked-out submodule {rel_path} at {checked_out_sha} != {expected_sha}"
                )
            if dirty:
                errors.append(f"Third-party submodule {rel_path} has uncommitted changes.")
        elif require_submodules_checked_out:
            errors.append(f"Third-party submodule {rel_path} is not initialized/checked out.")
        submodule_reports.append(
            {
                "path": rel_path,
                "url": sub["url"],
                "expected_sha": expected_sha,
                "gitlink_sha": gitlink_sha,
                "checked_out_sha": checked_out_sha,
                "dirty": dirty,
            }
        )

    report = {
        "physmind_dir": str(physmind_dir),
        "branch": branch,
        "actual_fork_sha": actual_fork_sha,
        "expected_fork_sha": expected_fork_sha,
        "upstream_base_sha": fork_info["upstream_base_sha"],
        "submodules": submodule_reports,
        "errors": errors,
        "ok": len(errors) == 0,
    }
    return report


def classify_physmind_run(
    *,
    question_records: List[Dict[str, Any]],
    world_modeling_failed_stage: Optional[str] = None,
) -> Dict[str, Any]:
    """Classify a PhysMind run transparently per PHYSMIND_INTEGRATION_PLAN §7."""
    total = len(question_records)
    fallback_count = 0
    blocked_fallback_count = 0
    world_model_ok_count = 0
    error_count = 0
    backends: Dict[str, int] = {}

    for rec in question_records:
        backend = str(rec.get("backend") or "unknown")
        backends[backend] = backends.get(backend, 0) + 1
        status = str(rec.get("status") or "unknown")
        is_fallback = bool(rec.get("fallback_used")) or backend == "answer.direct_fallback"
        is_blocked = bool(rec.get("direct_fallback_blocked")) or backend == "answer.direct_fallback_blocked"
        if is_fallback:
            fallback_count += 1
        elif is_blocked:
            blocked_fallback_count += 1
            error_count += 1
        elif status == "ok":
            world_model_ok_count += 1
        else:
            error_count += 1

    if total == 0:
        classification = "failed_run"
        label = "No evaluated questions"
    elif fallback_count == total:
        classification = "direct_fallback_only"
        label = (
            f"Direct VLM fallback only ({fallback_count}/{total} fallback"
            + (f", failed at {world_modeling_failed_stage}" if world_modeling_failed_stage else "")
            + ")"
        )
    elif fallback_count > 0:
        classification = "mixed_world_model_and_fallback"
        label = f"Mixed ({world_model_ok_count}/{total} world-model, {fallback_count}/{total} direct fallback)"
    elif world_model_ok_count == total:
        classification = "full_world_model_run"
        label = f"Full PhysMind world-model run ({world_model_ok_count}/{total} questions via world-model, 0 fallback)"
    elif world_model_ok_count > 0:
        classification = "partial_world_model_run"
        label = (
            f"Partial world-model run ({world_model_ok_count}/{total} ok, {error_count}/{total} failed, 0 fallback)"
        )
    else:
        classification = "failed_run"
        label = (
            f"Failed run ({error_count}/{total} failed, 0 fallback"
            + (f", failed at {world_modeling_failed_stage}" if world_modeling_failed_stage else "")
            + ")"
        )

    return {
        "classification": classification,
        "label": label,
        "total_questions": total,
        "world_model_ok_count": world_model_ok_count,
        "direct_fallback_count": fallback_count,
        "direct_fallback_blocked_count": blocked_fallback_count,
        "error_count": error_count,
        "world_modeling_failed_stage": world_modeling_failed_stage,
        "backends": backends,
    }
