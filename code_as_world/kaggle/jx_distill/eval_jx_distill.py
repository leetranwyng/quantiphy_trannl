from __future__ import annotations

import argparse
import os
from collections import defaultdict
from contextlib import nullcontext
from html import escape
from pathlib import Path

from code_as_world.kaggle.artifacts import read_json, sha256, write_json, write_jsonl, write_text

from .common import (FPS, FRAMES, MODEL_REV, PIXELS, VAL_FILE, finite, git_commit, load_contract, metrics,
                     norm, read_csv, row_score, table, write_csv)
from .runtime import JX_VIDEO_PROFILE, JX_VIDEO_SETTINGS, Encoder, generate, load_model, prepared, runtime

LEGACY_TYPOS = {"2352": ("velolicty", "velocity"), "2916": ("diasplacement", "displacement"),
                "2917": ("soccerball", "soccer ball")}


def comparisons(other, adapter):
    shared = sorted(set(other) & set(adapter), key=int)
    baseline = metrics([other[key] for key in shared])
    candidate = metrics([adapter[key] for key in shared])
    differences = {}
    for cohort in ("all", "three_d", "macro_mra"):
        a, b = baseline[cohort], candidate[cohort]
        if cohort != "macro_mra":
            a, b = a["mra"], b["mra"]
        differences[cohort] = b - a if a is not None and b is not None else None
    return {"ids": shared, "baseline": baseline, "adapter": candidate, "delta_mra": differences}


def score_predictions(answers, predictions):
    scored = {}
    for key, row in predictions.items():
        answer = finite(answers[key]["ground_truth_posterior"])
        scored[key] = {**row, "ground_truth": answer, "mra": row_score(row["parsed_value"], answer)}
    return scored


def report(output, eval_rows, sealed, answers):
    prediction_sets = {}
    for variant in ("base", "adapter"):
        prediction_sets[variant] = {row["id"]: read_json(output / "trace" / variant / f"{row['id']}.json")
                                    for row in eval_rows}
        write_jsonl(output / f"{variant}_predictions.jsonl", prediction_sets[variant].values())
    base, adapter = (score_predictions(answers, prediction_sets[variant]) for variant in ("base", "adapter"))
    legacy_path = Path(__file__).with_name("previous_caw.json")
    legacy = read_json(legacy_path)
    legacy_rows, metadata_conflicts, spelling_changes = {}, [], []
    for row in eval_rows:
        key = row["id"]
        if key not in legacy["predictions"]:
            continue
        previous = legacy["predictions"][key]
        current_question, previous_question = norm(row["question"]), norm(previous["question"])
        changed_question = current_question != previous_question
        if changed_question and key in LEGACY_TYPOS:
            typo, corrected = LEGACY_TYPOS[key]
            current_question = current_question.replace(typo, corrected)
        if (current_question != previous_question or any(norm(row[field]) != norm(previous[field])
                                                         for field in ("video_id", "ground_truth_prior"))):
            metadata_conflicts.append(key)
            continue
        if changed_question:
            spelling_changes.append(key)
        legacy_rows[key] = {"id": key, "video_id": row["video_id"], "group": row["group"],
                            "status": previous["status"], "parsed_value": previous["parsed_value"]}
    old = score_predictions(answers, legacy_rows)
    by_video = defaultdict(lambda: {"base": [], "adapter": []})
    per_question = []
    for row in eval_rows:
        key, group, video = row["id"], row["group"], row["video_id"]
        a, b = base[key], adapter[key]
        delta = b["mra"] - a["mra"] if a["mra"] is not None and b["mra"] is not None else None
        if group.endswith("3"):
            by_video[video]["base"].append(a)
            by_video[video]["adapter"].append(b)
        per_question.append({"id": key, "video_id": video, "group": group, "question": row["question"], "unit": row["unit"],
                             "ground_truth": a["ground_truth"], "base_value": a["parsed_value"],
                             "adapter_value": b["parsed_value"], "previous_caw_value": old.get(key, {}).get("parsed_value"),
                             "base_mra": a["mra"], "adapter_mra": b["mra"], "delta_mra": delta,
                             "previous_caw_mra": old.get(key, {}).get("mra"), "base_status": a["status"], "adapter_status": b["status"]})
    write_csv(output / "per_question.csv", per_question, tuple(per_question[0]))
    write_json(output / "evaluation.json", {"run": sealed, "adapter_vs_base": comparisons(base, adapter),
               "adapter_vs_previous_caw": comparisons(old, adapter), "previous_caw_source_sha256": legacy["source_sha256"],
               "previous_caw_metadata_conflicts": metadata_conflicts, "previous_caw_spelling_changes": spelling_changes,
               "three_d_by_video": {
                   video: {variant: metrics(items)["three_d"] for variant, items in results.items()}
                   for video, results in sorted(by_video.items())}})
    rows_html = []
    for row in sorted(per_question, key=lambda item: (not item["group"].endswith("3"),
                                                       item["delta_mra"] if item["delta_mra"] is not None else 0)):
        key = row["id"]
        display = (key, row["video_id"], row["group"], row["question"], row["base_mra"], row["adapter_mra"], row["delta_mra"])
        cells = "".join(f"<td>{escape(str(value)) if value is not None else ''}</td>" for value in display)
        rows_html.append(f'<tr>{cells}<td><a href="trace/base/{key}.json">Base</a> '
                         f'<a href="trace/adapter/{key}.json">Adapter</a></td></tr>')
    write_text(output / "index.html", '<!doctype html><html lang="en"><meta charset="utf-8">'
               '<title>QuantiPhy · JX configuration B</title><style>body{font:16px system-ui;margin:2rem} '
               'td,th{text-align:left;padding:.55rem;border-bottom:1px solid #ddd} a{color:#145eaf}</style>'
               '<h1>QuantiPhy · JX configuration B</h1><p><a href="evaluation.json">Evaluation metrics</a> · '
               '<a href="per_question.csv">Per-question CSV</a></p><table><thead><tr><th>ID</th><th>Video</th>'
               '<th>Group</th><th>Question</th><th>Base MRA</th><th>Adapter MRA</th><th>Δ MRA</th><th>Trace</th>'
               '</tr></thead><tbody>' + "".join(rows_html) + '</tbody></table></html>')


def main():
    parser = argparse.ArgumentParser(description="Compare the locked configuration B checkpoint and base on official validation")
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import torch.distributed as dist
    from peft import PeftModel

    info = prepared(args.prepared)
    current_commit = git_commit()
    selection = read_json(args.training / "selection.json")
    if selection["scope"] != "full" or selection["commit"] != current_commit or selection["prepared_files"] != info["files"]:
        raise ValueError("Evaluation requires a full checkpoint selected on this manifest's teacher_dev")
    jx_profile = selection.get("jx_inference_video")
    if jx_profile is not None:
        if jx_profile != JX_VIDEO_PROFILE:
            raise ValueError(f"Unsupported checkpoint video profile: {jx_profile}")
        os.environ["FORCE_QWENVL_VIDEO_READER"] = "decord"
    adapter_path = args.training / selection["checkpoint"]
    if (sha256(adapter_path / "adapter_model.safetensors") != selection["adapter_sha256"]
            or sha256(adapter_path / "adapter_config.json") != selection["adapter_config_sha256"]):
        raise ValueError("Selected checkpoint changed after selection")
    rank, local_rank, device = runtime()
    output = args.output.resolve()
    eval_rows = read_csv(args.prepared / "evaluation_manifest.csv")
    sealed = {"commit": current_commit, "prepared_commit": info["commit"], "adapter_sha256": selection["adapter_sha256"], "adapter_config_sha256": selection["adapter_config_sha256"],
              "selection": selection["checkpoint"], "selection_sha256": sha256(args.training / "selection.json"),
              "manifest_sha256": info["files"]["evaluation_manifest.csv"], "validation_csv_sha256": info["validation_csv_sha256"],
              "model_revision": MODEL_REV, "frames": FRAMES, "sample_fps": FPS, "max_pixels": PIXELS,
              "precision": "NF4/fp16", "do_sample": False, "max_new_tokens": 64}
    if jx_profile is not None:
        sealed.update(JX_VIDEO_SETTINGS)
    if rank == 0:
        if (output / "evaluation_lock.json").exists() and read_json(output / "evaluation_lock.json") != sealed:
            raise ValueError("Evaluation output is locked to another checkpoint or configuration")
        write_json(output / "evaluation_lock.json", sealed)
    dist.barrier()
    contract = load_contract(args.cache / "jx")
    base, processor = load_model(args.cache / "model", local_rank, train=False)
    model = PeftModel.from_pretrained(base, adapter_path, is_trainable=False).eval()
    encoder = Encoder(processor, device, cache=args.cache, jx_inference_video=jx_profile is not None)
    tasks = eval_rows[rank::2]
    for variant in ("base", "adapter"):
        with model.disable_adapter() if variant == "base" else nullcontext():
            for index, row in enumerate(tasks, 1):
                path = output / "trace" / variant / f"{row['id']}.json"
                if not path.is_file():
                    write_json(path, generate(model, encoder, contract, row))
                if index % 20 == 0 or index == len(tasks):
                    print(f"GPU {rank} {variant} {index}/{len(tasks)}", flush=True)
    dist.barrier()
    if rank == 0:
        val_path = args.cache / "validation" / VAL_FILE
        if sha256(val_path) != sealed["validation_csv_sha256"]:
            raise ValueError("Validation CSV changed since preparation")
        answers = table(val_path, "ground_truth_posterior")
        if set(answers) != {row["id"] for row in eval_rows}:
            raise ValueError("Evaluation scope is incomplete")
        report(output, eval_rows, sealed, answers)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
