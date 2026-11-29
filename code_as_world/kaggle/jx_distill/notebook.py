"""Kaggle notebook driver for configuration B."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from code_as_world.kaggle.artifacts import read_json

from .runtime import ensure_cache_assets, model_snapshot, prepared

PACKAGE = "code_as_world.kaggle.jx_distill"


def run_module(module, arguments, distributed=False):
    prefix = ["-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2"] if distributed else []
    command = [sys.executable, "-u", *prefix, "-m", f"{PACKAGE}.{module}", *map(str, arguments)]
    print(" ".join(command), flush=True)
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", choices=("sanity", "full"), required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, help="Prebuilt manifests directory from an offline/CPU prepare run")
    parser.add_argument("--review", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--jx-inference-video", action="store_true", dest="jx_inference_video")
    parser.add_argument("--epochs", type=int, default=2, help="Number of epochs for full training")
    args = parser.parse_args()
    if args.epochs < 1 or (args.scope == "sanity" and args.epochs != 2):
        parser.error("--epochs must be positive and applies only to --scope full")
    if args.jx_inference_video and args.prepare_only:
        parser.error("--jx-inference-video applies only to training runs")

    import torch

    if not args.prepare_only and (torch.cuda.device_count() != 2
                                 or any("T4" not in torch.cuda.get_device_name(i) for i in range(2))):
        raise ValueError("Select GPU T4 x2 in the Kaggle notebook settings")
    cache, output = args.cache.resolve(), args.output.resolve()
    if args.prepared is not None:
        manifests = args.prepared.resolve()
        prepared(manifests)
        if args.prepare_only:
            print((manifests / "prepare.json").read_text(encoding="utf-8"), flush=True)
            return
        ensure_cache_assets(cache, manifests, args.scope)
    else:
        manifests = output / "manifests"
        review = ["--review", args.review] if args.review else []
        run_module("prepare_jx_distill", ["--cache", cache, "--output", manifests, *review])
        if args.prepare_only:
            return
    model_snapshot(cache)
    shared = ["--cache", cache, "--prepared", manifests]
    video_profile = ["--jx-inference-video"] if args.jx_inference_video else []
    receipt_args = []
    if args.scope == "sanity" or not args.jx_inference_video:
        sanity = output / "sanity"
        run_module("train_jx_qlora_t4", [*shared, "--scope", "sanity", "--output", sanity, *video_profile], distributed=True)
        receipt = sanity / "selection.json"
        if read_json(receipt)["status"] != "PASS":
            raise RuntimeError("Configuration B failed sanity checks")
        if args.scope == "sanity":
            print(receipt.read_text(encoding="utf-8"), flush=True)
            return
        receipt_args = ["--sanity-receipt", receipt]

    training = output / "training"
    run_module("train_jx_qlora_t4", [*shared, "--scope", "full", "--output", training,
                                   "--epochs", args.epochs, *video_profile, *receipt_args], distributed=True)
    run_module("eval_jx_distill", [*shared, "--training", training, "--output", output / "evaluation"], distributed=True)
    print((output / "evaluation" / "evaluation.json").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
