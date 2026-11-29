from __future__ import annotations

import argparse
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote

import cv2

from code_as_world.kaggle.artifacts import read_json, sha256, write_json

from .common import (FIELDS, GROUPS, JX_FILES, JX_REV, SEED, TEST_REV, VAL_FILE, VAL_REV, clip_id, fetch_jx,
                     finite, git_commit, load_contract, norm, read_csv, table, write_csv)
from .overlap import fingerprint_video, group_clips

MANIFEST_FIELDS = (*FIELDS, "group", "video_group", "video_path", "video_sha256", "duration",
                   "unit", "teacher_value")
FILENAMES = ("train_manifest.csv", "teacher_dev_manifest.csv", "evaluation_manifest.csv",
             "sanity_train.csv", "sanity_dev.csv", "excluded_overlap.csv", "invalid_labels.csv",
             "overlap_candidates.json", "video_inventory.json")


def validation_scope(rows):
    expected = Path(__file__).resolve().parents[3] / "solutions/iiixr/kaggle/three_d/validation_inputs.json"
    pinned = {str(row["id"]): row for row in read_json(expected)["questions"]}
    actual = {key: row for key, row in rows.items() if row["group"].endswith("3")}
    if (len(pinned) != 90 or "2607" not in actual or set(actual) != set(pinned)
            or len({row["video_id"] for row in actual.values()}) != 12):
        raise ValueError("Official validation must include the complete pinned 90-question 3D cohort")
    for identity, row in actual.items():
        differing = [field for field in FIELDS[1:] if field != "fps" and norm(row[field]) != norm(pinned[identity][field])]
        if differing or finite(row["fps"]) != finite(pinned[identity]["fps"]):
            raise ValueError(f"Official 3D metadata mismatch for {identity}: {differing}")


def join_teacher(test, teacher, contract):
    valid, invalid = {}, []
    for identity in sorted(test.keys() | teacher.keys(), key=int):
        if identity not in test or identity not in teacher:
            reason = "unmatched_teacher_id" if identity not in test else "missing_teacher_id"
            invalid.append({"id": identity, "reason": reason})
            continue
        row, label = test[identity], teacher[identity]
        if row["parsed_value"]:
            raise ValueError(f"JX input table unexpectedly contains a label for {identity}")
        if any(norm(row[key]) != norm(label[key]) for key in FIELDS[1:] if key != "fps") or finite(row["fps"]) != finite(label["fps"]):
            raise ValueError(f"Teacher/test metadata disagree for ID {identity}")
        try:
            unit = contract.requested_unit(row["question"])
        except ValueError:
            invalid.append({"id": identity, "reason": "invalid_requested_unit"})
            continue
        raw = label["parsed_value"]
        if finite(raw) is None or not contract.validate_answer(f"{raw} {unit}", row["question"])["accepted"]:
            invalid.append({"id": identity, "reason": "invalid_teacher_value"})
            continue
        valid[identity] = {**{field: row[field] for field in (*FIELDS, "group")}, "unit": unit,
                           "teacher_value": raw}
    return valid, invalid


def split_by_group(rows):
    clips = defaultdict(list)
    for row in rows:
        clips[row["video_group"]].append(row)
    keys = sorted(clips)
    target = max(1, round(len(clips) * 0.10))
    if len(keys) < 2:
        raise ValueError("Too few unique video groups after filtering")

    def features(items):
        return Counter((row["group"], row["video_source"]) for row in items)

    totals = features(rows)
    per_group = {key: features(clip_rows) for key, clip_rows in clips.items()}
    rng = random.Random(SEED)
    best = None
    for _ in range(512):
        candidate = set(rng.sample(keys, target))
        counts = sum((per_group[key] for key in sorted(candidate)), Counter())
        dev_groups = {group for group, _ in counts}
        train_groups = {group for (group, source), count in totals.items() if count > counts[group, source]}
        score = (2 * (len(GROUPS) - len(train_groups)) + len(GROUPS) - len(dev_groups),
                 sum(abs(counts[key] - total * 0.1) / max(1, total) for key, total in totals.items()))
        if best is None or score < best[0]:
            best = score, candidate
    if best[0][0]:
        raise ValueError("Could not cover all four groups in both train and teacher_dev")
    dev = best[1]
    return ([row for row in rows if row["video_group"] not in dev],
            [row for row in rows if row["video_group"] in dev])


def sanity_rows(rows, per_group):
    selected = []
    for group in GROUPS:
        items = [row for row in rows if row["group"] == group]
        if len(items) < per_group:
            raise ValueError(f"Need {per_group} sanity rows for {group}")
        def latest(row):
            times = re.findall(r"(\d+(?:\.\d+)?)\s*(?:seconds?\b|s\b)", row["question"], re.I)
            return max(map(float, times), default=-1)
        ordered = sorted(items, key=lambda row: (-latest(row), -float(row["duration"]), int(row["id"])))
        selected.extend(ordered[:per_group])
    return sorted(selected, key=lambda row: int(row["id"]))


def stage_videos(questions, split, source, inventory, fingerprints, hash_manifest=None):
    video_names = {row["video_id"] for row in questions.values()}
    paths = {}
    for path in sorted(source.rglob("*.mp4")):
        name = path.stem.strip()
        if name in video_names:
            if name in paths:
                raise ValueError(f"Ambiguous video path for {split}:{name}")
            paths[name] = path
    if set(paths) != video_names:
        raise ValueError(f"Missing {split} videos: {sorted(video_names - paths.keys())}")
    dataset, revision = ("QuantiPhy", TEST_REV) if split == "test" else ("QuantiPhy-validation", VAL_REV)
    for name, path in sorted(paths.items()):
        key = f"{split}:{name}"
        digest = sha256(path)
        if hash_manifest is not None and hash_manifest.get(name) != digest:
            raise ValueError(f"JX test video hash mismatch: {name}")
        if digest not in fingerprints:
            fingerprints[digest] = fingerprint_video(path)
        remote_path = quote(path.relative_to(source).as_posix())
        source_url = f"https://huggingface.co/datasets/PaulineLi/{dataset}/resolve/{revision}/{remote_path}"
        inventory[key] = {"video_id": name, "path": str(path.resolve()), "source_url": source_url,
                          "sha256": digest, **fingerprints[digest]}


def main():
    parser = argparse.ArgumentParser(description="Download, audit and split immutable QuantiPhy inputs")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review", type=Path, help="CSV with a,b,decision for inspected video pairs")
    args = parser.parse_args()

    from huggingface_hub import snapshot_download

    cv2.setNumThreads(1)
    cache, output = args.cache.resolve(), args.output.resolve()
    jx = cache / "jx"
    files = {name: fetch_jx(jx, name) for name in JX_FILES}
    contract = load_contract(jx)
    test = table(files["questions.csv"], "parsed_value")
    teacher = table(files["teacher-FROZEN.csv"], "parsed_value")
    valid, invalid = join_teacher(test, teacher, contract)
    assets = {split: Path(snapshot_download(repo_id, repo_type="dataset", revision=revision,
                                         allow_patterns=patterns, local_dir=cache / split))
              for split, repo_id, revision, patterns in (
                  ("validation", "PaulineLi/QuantiPhy-validation", VAL_REV, (VAL_FILE, "*.mp4")),
                  ("test", "PaulineLi/QuantiPhy", TEST_REV, ("*.mp4",)))}
    val_path = assets["validation"] / VAL_FILE
    val = table(val_path)
    validation_scope(val)
    for row in val.values():
        try:
            row["unit"] = contract.requested_unit(row["question"])
        except ValueError:
            # Some validation questions omit a unit, unlike the frozen teacher table.
            row["unit"] = ""
    hash_rows = read_csv(files["VIDEO_MANIFEST_SHA256.csv"])
    test_hashes = {entry["video_id"]: entry["sha256"] for entry in hash_rows}
    if len(test_hashes) != len(hash_rows):
        raise ValueError("Duplicate JX test video hashes by ID")
    inventory, fingerprints = {}, {}
    stage_videos(test, "test", assets["test"], inventory, fingerprints, test_hashes)
    stage_videos(val, "validation", assets["validation"], inventory, fingerprints)
    reviews = {}
    if args.review:
        for row in read_csv(args.review):
            a, b = sorted((row["a"], row["b"]))
            if a == b or a not in inventory or b not in inventory or row["decision"] not in {"same", "distinct"} or (a, b) in reviews:
                raise ValueError(f"Invalid overlap review: {row}")
            reviews[a, b] = row["decision"]
    groups, evidence = group_clips(inventory, reviews)

    def attach(row, split):
        key = f"{split}:{row['video_id']}"
        return {**row, "video_group": groups[key], "video_path": inventory[key]["path"],
                "video_sha256": inventory[key]["sha256"], "duration": inventory[key]["duration"],
                "teacher_value": row.get("teacher_value", "")}

    def question_key(row):
        return (clip_id(row["video_id"]), norm(row["question"]), norm(row["ground_truth_prior"]))

    eval_rows = [attach(row, "validation") for row in val.values()]
    eval_groups, eval_questions = defaultdict(list), defaultdict(list)
    for row in eval_rows:
        eval_groups[row["video_group"]].append(row["id"])
        eval_questions[question_key(row)].append(row["id"])
    remaining, excluded = [], []
    for raw in valid.values():
        row = attach(raw, "test")
        reasons = {}
        if row["id"] in val and question_key(row) == question_key(val[row["id"]]):
            reasons["shared_question_id"] = [row["id"]]
        if question_key(row) in eval_questions:
            reasons["normalized_question"] = eval_questions[question_key(row)]
        if row["video_group"] in eval_groups:
            reasons["shared_video_group"] = eval_groups[row["video_group"]]
        if reasons:
            for reason, eval_ids in reasons.items():
                excluded.extend({"id": row["id"], "eval_id": identity, "reason": reason,
                                 "video_id": row["video_id"], "eval_video_id": val[identity]["video_id"]}
                                for identity in eval_ids)
        else:
            remaining.append(row)
    train, dev = split_by_group(remaining)
    sets = [{row["video_group"] for row in rows} for rows in (train, dev, eval_rows)]
    if sets[0] & sets[1] or sets[1] & sets[2] or sets[0] & sets[2]:
        raise ValueError("Video group leakage detected")
    for name, rows in zip(FILENAMES[:5], (train, dev, eval_rows, sanity_rows(train, 8), sanity_rows(dev, 2)), strict=True):
        write_csv(output / name, rows, MANIFEST_FIELDS)
    write_csv(output / "excluded_overlap.csv", excluded, ("id", "eval_id", "reason", "video_id", "eval_video_id"))
    write_csv(output / "invalid_labels.csv", invalid, ("id", "reason"))
    write_json(output / "overlap_candidates.json", evidence)
    write_json(output / "video_inventory.json", {key: {k: v for k, v in entry.items() if k != "signatures"}
                                                for key, entry in inventory.items()})
    summary = {"commit": git_commit(), "seed": SEED, "jx_revision": JX_REV, "test_revision": TEST_REV, "validation_revision": VAL_REV,
               "validation_csv_sha256": sha256(val_path), "jx_hashes": {name: sha256(path) for name, path in files.items()},
               "test_rows": len(test), "teacher_rows": len(teacher), "id_matches": len(test.keys() & teacher.keys()),
               "cross_split_id_collisions": sum(question_key(test[key]) != question_key(val[key]) for key in test.keys() & val.keys()),
               "validation_without_unique_unit": [row["id"] for row in val.values() if not row["unit"]],
               "valid_teacher_labels": len(valid), "invalid_labels": dict(Counter(row["reason"] for row in invalid)),
               "excluded_rows": len({row["id"] for row in excluded}), "overlap_candidates": len(evidence),
               "low_contrast_videos": sorted(key for key, entry in inventory.items() if entry.get("low_contrast_audit")),
               "split": {name: {"rows": len(rows), "video_groups": len({row["video_group"] for row in rows}),
                                "by_group": dict(Counter(row["group"] for row in rows))}
                         for name, rows in (("train", train), ("teacher_dev", dev), ("evaluation", eval_rows))},
               "files": {name: sha256(output / name) for name in FILENAMES}}
    write_json(output / "prepare.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
