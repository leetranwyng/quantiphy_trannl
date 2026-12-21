from __future__ import annotations

import json
import runpy
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, Optional

from solutions.physmind.colab.manifest_utils import load_manifest
from solutions.physmind.colab.setup_env import build_pm312_env_vars, run_logged_shell


GATED_HF_REPOS = (
    "facebook/sam3",
    "facebook/sam-3d-objects",
)


def default_sam3_checkpoint_path(physmind_dir: Path) -> Path:
    return physmind_dir / "data" / "models" / "sam3" / "sam3.pt"


def verify_gated_hf_access(hf_token: str) -> Dict[str, int]:
    if not hf_token or not hf_token.strip():
        raise ValueError(
            "HF_TOKEN is required to download gated SAM 3 and SAM 3D Objects checkpoints. "
            "Store HF_TOKEN in Colab Secrets (it is only passed to the download stage and never to VLM inference)."
        )
    statuses: Dict[str, int] = {}
    for repo_id in GATED_HF_REPOS:
        req = urllib.request.Request(
            f"https://huggingface.co/api/models/{repo_id}/auth-check",
            headers={"Authorization": f"Bearer {hf_token.strip()}"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            statuses[repo_id] = int(resp.status)
            print(f"[hf-auth] {repo_id}: HTTP {resp.status}", flush=True)
    return statuses


def download_all_weights(
    *,
    physmind_dir: Path,
    pm312_dir: Path,
    cuda_dir: Path,
    log_dir: Path,
    hf_token: str,
    manifest: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """Download MoGe-2, GeoCalib, Metric-VDA, Grounding-DINO, SAM-3D-Objects, and FoundationPose weights."""
    cfg = manifest or load_manifest()
    moge2_model = cfg["runtime_pins"]["moge2_model"]
    verify_gated_hf_access(hf_token)

    env = build_pm312_env_vars(pm312_dir, cuda_dir)

    # 1. Hugging Face models (HF_TOKEN injected ONLY for this download step!)
    run_logged_shell(
        f"""
        echo "Downloading MoGe-2: {moge2_model}"
        python -c "from moge.model.v2 import MoGeModel; MoGeModel.from_pretrained('{moge2_model}')"
        python -c "from geocalib import GeoCalib; GeoCalib(weights='pinhole')"
        mkdir -p third_party/Video-Depth-Anything/checkpoints
        if [ ! -s third_party/Video-Depth-Anything/checkpoints/metric_video_depth_anything_vitl.pth ]; then
            hf download depth-anything/Metric-Video-Depth-Anything-Large \
              metric_video_depth_anything_vitl.pth \
              --local-dir third_party/Video-Depth-Anything/checkpoints
        fi
        if [ ! -d data/models/grounding-dino-base ] || [ -z "$(ls -A data/models/grounding-dino-base 2>/dev/null)" ]; then
            hf download IDEA-Research/grounding-dino-base \
              --local-dir data/models/grounding-dino-base
        fi
        if [ ! -d third_party/sam-3d-objects/checkpoints/hf ] || [ -z "$(ls -A third_party/sam-3d-objects/checkpoints/hf 2>/dev/null)" ]; then
            hf download facebook/sam-3d-objects \
              --local-dir third_party/sam-3d-objects/checkpoints/repository
            mkdir -p third_party/sam-3d-objects/checkpoints/hf
            cp -alf third_party/sam-3d-objects/checkpoints/repository/checkpoints/. third_party/sam-3d-objects/checkpoints/hf/
        fi
        # Download gated SAM 3 checkpoint locally while HF_TOKEN is available
        # (kept under gitignored data/models/sam3/ so submodules stay clean and inference needs no HF_TOKEN)
        mkdir -p data/models/sam3
        if [ ! -s data/models/sam3/sam3.pt ]; then
            hf download facebook/sam3 config.json sam3.pt \
              --local-dir data/models/sam3
        fi
        test -s data/models/sam3/sam3.pt
        python -c "from sam3.model_builder import build_sam3_video_predictor; print('SAM3 builder import OK')"
        """,
        name="09_download_hf_weights",
        cwd=physmind_dir,
        log_dir=log_dir,
        env=env,
        extra_env={"HF_TOKEN": hf_token.strip()},
    )

    # 2. FoundationPose weights (Google Drive via gdown; no HF_TOKEN needed)
    fp_weights_dir = physmind_dir / "third_party" / "FoundationPose" / "weights"
    fp_ready = all(
        (fp_weights_dir / folder / name).is_file()
        and (fp_weights_dir / folder / name).stat().st_size > 0
        for folder in ("2023-10-28-18-33-37", "2024-01-11-20-02-45")
        for name in ("config.yml", "model_best.pth")
    )
    if not fp_ready:
        run_logged_shell(
            """
            mkdir -p third_party/FoundationPose/weights
            gdown --folder \
              "https://drive.google.com/drive/folders/1DFezOAD0oD1BblsXVxqDsl8fj0qzB82i?usp=sharing" \
              -O third_party/FoundationPose/weights
            for folder in 2023-10-28-18-33-37 2024-01-11-20-02-45; do
                test -s "third_party/FoundationPose/weights/$folder/config.yml"
                test -s "third_party/FoundationPose/weights/$folder/model_best.pth"
            done
            """,
            name="10_download_foundationpose_weights",
            cwd=physmind_dir,
            log_dir=log_dir,
            env=env,
        )
    else:
        print("[10_download_foundationpose_weights] reusing cached FoundationPose weights", flush=True)

    return {
        "moge2_model": moge2_model,
        "foundationpose_weights_dir": str(fp_weights_dir),
        "sam3d_checkpoints_dir": str(physmind_dir / "third_party" / "sam-3d-objects" / "checkpoints" / "hf"),
        "sam3_checkpoint_path": str(default_sam3_checkpoint_path(physmind_dir)),
    }


def prepare_clevrer_scene(
    *,
    physmind_dir: Path,
    dataset_dir: Path,
    cache_dir: Path,
    scene_id: int = 10000,
    local_video_path: Optional[Path] = None,
    log_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Download validation.json slice and single CLEVRER scene video via RemoteZip (with curl fallback)."""
    dataset_dir.mkdir(parents=True, exist_ok=True)
    prep = runpy.run_path(str(physmind_dir / "scripts" / "prepare_clevrer.py"))

    with urllib.request.urlopen(prep["VALIDATION_QUESTIONS_URL"], timeout=90) as resp:
        selected = [item for item in json.load(resp) if int(item["scene_index"]) == int(scene_id)]
    if len(selected) != 1 or not selected[0].get("questions"):
        raise ValueError(f"Expected 1 CLEVRER validation scene for scene_id={scene_id}, found {len(selected)}")

    val_json_path = dataset_dir / "validation.json"
    val_json_path.write_text(json.dumps(selected, indent=2), encoding="utf-8")

    video_name = Path(selected[0]["video_filename"]).name
    video_path = dataset_dir / "video_validation" / video_name
    video_path.parent.mkdir(parents=True, exist_ok=True)

    def _extract_scene(zf: Any) -> None:
        matches = [name for name in zf.namelist() if Path(name).name == video_name]
        if len(matches) != 1:
            raise ValueError(f"Expected 1 match for {video_name} in archive, found {matches}")
        with zf.open(matches[0]) as src, video_path.open("wb") as dst:
            shutil.copyfileobj(src, dst)

    if not video_path.is_file() or video_path.stat().st_size == 0:
        if local_video_path and Path(local_video_path).is_file():
            shutil.copyfile(local_video_path, video_path)
        else:
            url = prep["VALIDATION_VIDEOS_URL"]
            try:
                from remotezip import RemoteZip

                with RemoteZip(url, timeout=90) as zf:
                    _extract_scene(zf)
            except Exception as exc:
                print(
                    f"[clevrer] RemoteZip failed ({type(exc).__name__}: {exc}); falling back to curl.",
                    flush=True,
                )
                zip_dest = cache_dir / "clevrer_validation_videos.zip"
                run_logged_shell(
                    f'curl -fL --retry 3 -C - -o "{zip_dest}" "{url}"',
                    name="11_clevrer_video_download",
                    cwd=cache_dir,
                    log_dir=log_dir or cache_dir,
                )
                with zipfile.ZipFile(zip_dest, "r") as zf:
                    _extract_scene(zf)

    subprocess.run(
        ["ffmpeg", "-v", "error", "-xerror", "-i", str(video_path), "-f", "null", "-"],
        check=True,
    )
    return {
        "scene_id": int(scene_id),
        "dataset_root": str(dataset_dir),
        "validation_json": str(val_json_path),
        "video_path": str(video_path),
        "question_count": len(selected[0]["questions"]),
    }
