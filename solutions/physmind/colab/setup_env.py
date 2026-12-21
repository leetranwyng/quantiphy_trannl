from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from solutions.physmind.colab.manifest_utils import load_manifest


SECRET_ENV_KEYS = (
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "OPEN_ROUTER_KEY",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "CLOSEAI_API_KEY",
)


def _scrub_text(text: str, secrets: List[str]) -> str:
    cleaned = text
    for secret in secrets:
        if secret and len(secret) >= 6:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned


def run_logged_shell(
    script: str,
    *,
    name: str,
    cwd: Path,
    log_dir: Path,
    env: Optional[Dict[str, str]] = None,
    extra_env: Optional[Dict[str, str]] = None,
    stream: bool = True,
) -> Path:
    """Execute a bash snippet cleanly, streaming output and saving a scrubbed log file."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{name}.log"
    merged_env = dict(env if env is not None else os.environ)
    if extra_env:
        merged_env.update(extra_env)

    secret_values = [merged_env.get(k, "") for k in SECRET_ENV_KEYS if merged_env.get(k)]
    t0 = time.monotonic()
    print(f"[{name}] start cwd={cwd}", flush=True)

    full_script = "set -euo pipefail\n" + script
    proc = subprocess.Popen(
        ["bash", "-c", full_script],
        cwd=str(cwd),
        env=merged_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    lines: List[str] = []
    assert proc.stdout is not None
    with log_path.open("w", encoding="utf-8") as log_file:
        for line in proc.stdout:
            scrubbed = _scrub_text(line, secret_values)
            log_file.write(scrubbed)
            lines.append(scrubbed)
            if stream:
                sys.stdout.write(scrubbed)
                sys.stdout.flush()
    rc = proc.wait()
    elapsed = time.monotonic() - t0
    print(f"[{name}] end rc={rc} elapsed={elapsed:.1f}s log={log_path}", flush=True)
    if rc != 0:
        tail = "".join(lines[-40:])
        raise subprocess.CalledProcessError(rc, ["bash", "-c", name], output=tail)
    return log_path


def find_cuda_12_toolkit() -> Optional[Path]:
    candidates = [
        Path("/usr/local/cuda-12.6"),
        *sorted(Path("/usr/local").glob("cuda-12.*")),
        Path("/usr/local/cuda"),
    ]
    for candidate in candidates:
        nvcc = candidate / "bin" / "nvcc"
        if not nvcc.exists():
            continue
        try:
            ver = subprocess.check_output([str(nvcc), "--version"], text=True)
        except Exception:
            continue
        if "release 12." in ver:
            return candidate
    return None


def ensure_cuda_12_toolkit(*, cache_dir: Path, log_dir: Path) -> Path:
    """Return an existing CUDA 12.x toolkit or install CUDA 12.6 compiler/headers alongside CUDA 13."""
    existing = find_cuda_12_toolkit()
    if existing is not None:
        return existing

    print(
        "[cuda-12.6] Preinstalled CUDA 12 toolkit not found (Colab default runtime is likely CUDA 13.0). "
        "Installing cuda-minimal-build-12-6 + cuda-libraries-dev-12-6 into /usr/local/cuda-12.6...",
        flush=True,
    )
    run_logged_shell(
        """
        . /etc/os-release
        DISTRO="ubuntu2404"
        if [ "${VERSION_ID:-24.04}" = "22.04" ]; then
            DISTRO="ubuntu2204"
        fi
        KEYRING="cuda-keyring_1.1-1_all.deb"
        curl -fL --retry 3 "https://developer.download.nvidia.com/compute/cuda/repos/${DISTRO}/x86_64/${KEYRING}" -o "${KEYRING}"
        dpkg -i "${KEYRING}"
        apt-get update -qq
        DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
            cuda-minimal-build-12-6 \
            cuda-libraries-dev-12-6 \
            cuda-nvtx-12-6
        /usr/local/cuda-12.6/bin/nvcc --version
        """,
        name="03b_install_cuda126_toolkit",
        cwd=cache_dir,
        log_dir=log_dir,
    )
    installed = find_cuda_12_toolkit()
    if installed is None:
        raise RuntimeError(
            "Failed to locate CUDA 12 toolkit (nvcc) even after installing cuda-minimal-build-12-6. "
            "In Colab, try Runtime -> Change runtime type -> Runtime version -> Fallback (CUDA 12.6)."
        )
    return installed


def install_system_packages(*, log_dir: Path, work_dir: Path) -> None:
    run_logged_shell(
        """
        apt-get update -qq
        DEBIAN_FRONTEND=noninteractive apt-get install -y \
            build-essential cmake git git-lfs curl \
            libboost-all-dev libeigen3-dev \
            libgl1 libegl1 libxrender1 libxfixes3 libxi6 libxkbcommon0 \
            libsm6 libxext6 libxxf86vm1 libxrandr2 ffmpeg
        nvidia-smi
        """,
        name="01_system_packages",
        cwd=work_dir,
        log_dir=log_dir,
    )
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv", "remotezip"], check=True)


def setup_qwen_env_and_weights(
    *,
    cache_dir: Path,
    log_dir: Path,
    hf_token: Optional[str] = None,
    manifest: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """Create dedicated qwen35 venv (torch 2.7.1 cu126, transformers 5.5.0) and pin Qwen3.5-9B."""
    cfg = manifest or load_manifest()
    vlm = cfg["local_vlm"]
    pins = cfg["runtime_pins"]
    model_id = vlm["model_id"]
    model_rev = vlm["revision"]

    qenv = cache_dir / "qwen35"
    qpy = qenv / "bin" / "python"
    cache_dir.mkdir(parents=True, exist_ok=True)

    if not qpy.exists():
        subprocess.run(
            [sys.executable, "-m", "uv", "venv", "--seed", "--python", "3.12", str(qenv)],
            check=True,
        )
        run_logged_shell(
            f"""
            "{qpy}" -m pip install --upgrade pip
            "{qpy}" -m pip install torch=={pins['qwen_torch']} torchvision=={pins['qwen_torchvision']} \
                --index-url {pins['cuda_wheel_index']}
            "{qpy}" -m pip install transformers=={pins['qwen_transformers']} accelerate pillow huggingface_hub
            "{qpy}" -m pip freeze > "{log_dir / 'qwen35_freeze.txt'}"
            """,
            name="02_qwen35_venv",
            cwd=cache_dir,
            log_dir=log_dir,
        )
    else:
        print(f"[02_qwen35_venv] reusing cached venv: {qenv}", flush=True)

    qwen_path_file = cache_dir / "qwen_model_path.txt"
    extra = {"HF_TOKEN": hf_token} if hf_token else {}
    run_logged_shell(
        f"""
        "{qpy}" - <<'PY'
from huggingface_hub import snapshot_download
from pathlib import Path

model_path = snapshot_download(
    repo_id="{model_id}",
    revision="{model_rev}",
    max_workers=2,
    allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model"],
)
Path("{qwen_path_file}").write_text(model_path, encoding="utf-8")
print("Pinned Qwen3.5-9B snapshot:", model_path)
PY
        """,
        name="03_qwen35_download",
        cwd=cache_dir,
        log_dir=log_dir,
        extra_env=extra,
    )
    qwen_model_path = qwen_path_file.read_text(encoding="utf-8").strip()
    if not Path(qwen_model_path).exists():
        raise FileNotFoundError(f"Downloaded Qwen model path missing: {qwen_model_path}")
    return {
        "qwen_python": str(qpy),
        "qwen_model_path": qwen_model_path,
        "qwen_model_id": model_id,
        "qwen_revision": model_rev,
    }


def build_pm312_env_vars(pm312_dir: Path, cuda_dir: Path) -> Dict[str, str]:
    env = os.environ.copy()
    for secret_key in SECRET_ENV_KEYS:
        env.pop(secret_key, None)
    env.update(
        {
            "CUDA_HOME": str(cuda_dir),
            "CUB_HOME": str(cuda_dir / "include"),
            "VIRTUAL_ENV": str(pm312_dir),
            "PATH": f"{pm312_dir / 'bin'}:{cuda_dir / 'bin'}:{env.get('PATH', '')}",
            "MAX_JOBS": "1",
            "CMAKE_BUILD_PARALLEL_LEVEL": "1",
            "CFLAGS": "-O1 -g0",
            "CXXFLAGS": "-O1 -g0",
            "XFORMERS_IGNORE_FLASH_VERSION_CHECK": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "PYTHONUNBUFFERED": "1",
        }
    )
    pm_py = pm312_dir / "bin" / "python"
    if pm_py.exists():
        site = Path(
            subprocess.check_output(
                [str(pm_py), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
                env=env,
                text=True,
            ).strip()
        )
        for key, paths in (
            ("CPATH", [cuda_dir / "include", *sorted(site.glob("nvidia/*/include"))]),
            ("LIBRARY_PATH", [cuda_dir / "lib64", cuda_dir / "lib", *sorted(site.glob("nvidia/*/lib"))]),
        ):
            existing = [x for x in env.get(key, "").split(os.pathsep) if x]
            env[key] = os.pathsep.join(
                dict.fromkeys([str(p) for p in paths if p.is_dir()] + existing)
            )
    return env


def setup_pm312_env_and_extensions(
    *,
    physmind_dir: Path,
    cache_dir: Path,
    log_dir: Path,
    manifest: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """Create pm312 venv, install PhysMind dependencies, CUDA extensions, PyTorch3D KNN, FoundationPose, Blender."""
    cfg = manifest or load_manifest()
    pins = cfg["runtime_pins"]
    cuda_dir = ensure_cuda_12_toolkit(cache_dir=cache_dir, log_dir=log_dir)
    pm312_dir = cache_dir / "pm312"
    pm_py = pm312_dir / "bin" / "python"
    marker = cache_dir / "pm312_extensions_ok.json"

    if not pm_py.exists():
        subprocess.run(
            [sys.executable, "-m", "uv", "venv", "--seed", "--python", "3.12", str(pm312_dir)],
            check=True,
        )

    env = build_pm312_env_vars(pm312_dir, cuda_dir)

    if marker.exists():
        print(f"[04_pm312] reusing cached pm312 + extensions ({marker})", flush=True)
        return {
            "pm312_python": str(pm_py),
            "cuda_home": str(cuda_dir),
            "blender_bin": str(physmind_dir / "third_party" / "blender" / "blender"),
        }

    run_logged_shell(
        f"""
        python -V && nvcc --version
        python -m pip install --upgrade pip ninja wheel
        python -m pip install -r requirements.txt
        python -m pip install --no-deps \
          "git+https://github.com/EasternJournalist/utils3d.git@{pins['utils3d_rev']}" \
          "git+https://github.com/EasternJournalist/pipeline.git@{pins['pipeline_rev']}"
        python -m pip install -e third_party/MoGe --no-deps
        python -m pip install -e third_party/GeoCalib --no-deps
        python -m pip install -e third_party/sam3 --no-deps
        """,
        name="04_pm312_packages",
        cwd=physmind_dir,
        log_dir=log_dir,
        env=env,
    )

    # Refresh CPATH/LIBRARY_PATH after torch/nvidia wheels are installed
    env = build_pm312_env_vars(pm312_dir, cuda_dir)

    run_logged_shell(
        f"""
        python -m pip install --no-deps kaolin=={pins['kaolin_version']} \
          -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.7.0_cu126.html
        python -m pip install --no-deps \
          "https://github.com/Dao-AILab/flash-attention/releases/download/v{pins['flash_attn_version']}/flash_attn-{pins['flash_attn_version']}%2Bcu12torch2.7cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
        python -m pip install ccimport==0.4.4 pccm==0.4.16
        python -m pip install --no-deps cumm-cu121==0.7.11 spconv-cu121==2.3.8
        """,
        name="05_extensions_base",
        cwd=physmind_dir,
        log_dir=log_dir,
        env=env,
    )

    env = build_pm312_env_vars(pm312_dir, cuda_dir)
    p3d_rev = pins["pytorch3d_rev"]
    try:
        run_logged_shell(
            f"""
            export FORCE_CUDA=1
            rev="{p3d_rev}"
            src="pytorch3d-$rev"
            if [ ! -d "$src/.git" ]; then
                git clone --filter=blob:none --no-checkout https://github.com/facebookresearch/pytorch3d.git "$src"
            fi
            cd "$src"
            git checkout --detach "$rev"
            test "$(git rev-parse HEAD)" = "$rev"
            python -m pip install -v --no-build-isolation --no-deps .
            cd ..
            python - <<'PY'
import torch
from pytorch3d import _C
from pytorch3d.ops import knn_points
x = torch.tensor([[[0., 0., 0.], [1., 0., 0.]]], device="cuda")
assert knn_points(x, x, K=1).dists.max().item() == 0
print("PyTorch3D CUDA KNN OK:", _C.__file__)
PY
            """,
            name="06_pytorch3d_build",
            cwd=cache_dir,
            log_dir=log_dir,
            env=env,
        )
    except subprocess.CalledProcessError:
        log_path = log_dir / "06_pytorch3d_build.log"
        if log_path.is_file():
            err_lines = [
                line
                for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                if re.search(r"fatal error|error:|Killed|undefined reference|No space left", line, re.I)
            ]
            print("[06_pytorch3d_build] Diagnostic error lines:", "\n".join(err_lines[:15]), flush=True)
        raise

    run_logged_shell(
        f"""
        python -m pip install --no-build-isolation --no-deps \
          "gsplat @ git+https://github.com/nerfstudio-project/gsplat.git@{pins['gsplat_rev']}"
        python -m pip install --no-build-isolation --no-deps \
          "nvdiffrast @ git+https://github.com/NVlabs/nvdiffrast.git"

        cd third_party/FoundationPose/mycpp
        cmake -S . -B build \
          -Dpybind11_DIR="$(python -c 'import pybind11; print(pybind11.get_cmake_dir())')"
        cmake --build build --parallel "$MAX_JOBS"
        cd ../../..

        cd third_party/FoundationPose/bundlesdf/mycuda
        python -m pip install --no-build-isolation -e .
        cd ../../../..
        """,
        name="07_cuda_extensions_and_foundationpose",
        cwd=physmind_dir,
        log_dir=log_dir,
        env=env,
    )

    blender_ver = pins["blender_version"]
    blender_bin = physmind_dir / "third_party" / "blender" / "blender"
    if not blender_bin.exists():
        run_logged_shell(
            f"""
            mkdir -p third_party/blender
            curl -fL --retry 3 \
              https://download.blender.org/release/Blender4.2/blender-{blender_ver}-linux-x64.tar.xz \
              -o "{cache_dir / f'blender-{blender_ver}-linux-x64.tar.xz'}"
            tar -xf "{cache_dir / f'blender-{blender_ver}-linux-x64.tar.xz'}" \
              --strip-components=1 -C third_party/blender
            third_party/blender/blender --version
            python -m pip freeze > "{log_dir / 'pm312_freeze.txt'}"
            """,
            name="08_blender_install",
            cwd=physmind_dir,
            log_dir=log_dir,
            env=env,
        )

    marker.write_text(
        json.dumps(
            {
                "pm312_python": str(pm_py),
                "cuda_home": str(cuda_dir),
                "pytorch3d_rev": p3d_rev,
                "blender_bin": str(blender_bin),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "pm312_python": str(pm_py),
        "cuda_home": str(cuda_dir),
        "blender_bin": str(blender_bin),
    }
