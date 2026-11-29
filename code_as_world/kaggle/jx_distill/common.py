from __future__ import annotations

import csv
import importlib.util
import io
import math
import re
import subprocess
import unicodedata
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

from code_as_world.evaluation import MRA_THRESHOLDS, _category_from_fields
from code_as_world.kaggle.artifacts import atomic_write, sha256

MODEL = "MirroS-Lab/Code-as-World-VL-4B"
MODEL_REV = "104afb28b4f1eee1d1131a50281be590e930babb"
MODEL_SHA = "b0a64f8fc11e9eb66b027901f503426557e45dcb61cbeb83a4fd529fe874f1bc"
TEST_REV = "072ede13a186ee71d76ae628692cbdb11c4e1721"
VAL_REV = "74aec82473912ccab6a589645a39fcd0e78ee23c"
VAL_FILE = "validation_dataset.csv"
JX_REV = "58f3ce89b8557561a5308ee17d3f884dc9f273b0"
JX = f"https://raw.githubusercontent.com/SuperCuteCC/ComTrackB/{JX_REV}/1.Code/"
JX_FILES = {
    "teacher-FROZEN.csv": ("training_materials/teacher-FROZEN.csv", "98d965e87049e37485a593e7955662f70f2594a8669f497ade0b5f7072db54ab"),
    "questions.csv": ("data/questions.csv", "5f1e8367308ebaee6718929d74a175fecd6813a8d5862fc72a709d07d2328c18"),
    "VIDEO_MANIFEST_SHA256.csv": ("data/VIDEO_MANIFEST_SHA256.csv", "9df27733975f03f75303441adb3b3a6b402b7fe2d0372582a11ee456d1c93fac"),
    "answer_contract.py": ("code/answer_contract.py", "4607716f2bd1839c705df747ebf43805452adf9cc766875e7211103d03b9b43d"),
}
FIELDS = ("id", "video_id", "video_source", "video_type", "fps", "inference_type", "question",
          "ground_truth_prior", "depth_info")
GROUPS = ("S2", "D2", "S3", "D3")
SEED = 42
FRAMES = 16
FPS = 2
PIXELS = 131072


def norm(value):
    return " ".join(unicodedata.normalize("NFC", value).casefold().split())


def clip_id(value):
    return re.sub(r"(?:[_ -](?:segmented|segment\d*|crop\d*|cropped|reencode\d*|reencoded))+$", "",
                  norm(Path(value.strip()).stem))


def finite(value):
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def table(path, label=None):
    """Project only the requested columns even when the source table has answers."""
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = [name.strip() for name in next(reader)]
        if header[0] in ("", "Unnamed: 0"):
            header[0] = "id"
        fields = FIELDS + ((label,) if label else ())
        if any(header.count(field) != 1 for field in fields):
            raise ValueError(f"Unexpected QuantiPhy columns in {path}: {header}")
        indices = {field: header.index(field) for field in fields}
        by_id = {}
        for cells in reader:
            if not any(cell.strip() for cell in cells):
                continue
            row = {key: cells[index].strip() for key, index in indices.items()}
            row["id"] = str(int(row["id"]))
            row["group"] = _category_from_fields(row["inference_type"], row["video_type"])
            if row["id"] in by_id or not row["group"] or not row["video_id"] or not row["question"]:
                raise ValueError(f"Invalid or duplicate question at {path}:{reader.line_num}")
            by_id[row["id"]] = row
    return by_id


def write_csv(path, rows, fields):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fields)
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(path, lambda stream: stream.write(buffer.getvalue().encode("utf-8")))


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def fetch_jx(cache, name):
    source, expected = JX_FILES[name]
    path = cache / name
    if not path.is_file() or sha256(path) != expected:
        def download(stream):
            import hashlib
            with urlopen(JX + source, timeout=60) as response:
                contents = response.read()
            if hashlib.sha256(contents).hexdigest() != expected:
                raise ValueError(f"JX hash mismatch for {name}")
            stream.write(contents)
        atomic_write(path, download)
    return path


def load_contract(cache):
    path = cache / "answer_contract.py"
    if sha256(path) != JX_FILES[path.name][1]:
        raise ValueError("JX answer contract failed checksum")
    spec = importlib.util.spec_from_file_location("jx_answer_contract", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def git_commit():
    root = Path(__file__).resolve().parents[3]
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def row_score(prediction, answer):
    if answer is None or answer == 0:
        return None
    if prediction is None:
        return 0.0
    error = abs(abs(prediction) - answer) / answer
    return sum(error < 1 - theta for theta in MRA_THRESHOLDS) / len(MRA_THRESHOLDS)


def metrics(rows):
    def summarize(selected):
        scores = [row["mra"] for row in selected if row["mra"] is not None]
        parsed = sum(row["parsed_value"] is not None for row in selected)
        return {"n": len(selected), "scored_n": len(scores), "parsed_n": parsed,
                "parse_failures": len(selected) - parsed,
                "coverage": parsed / len(selected) if selected else None,
                "mra": math.fsum(scores) / len(scores) if scores else None}
    groups = {group: summarize([row for row in rows if row["group"] == group]) for group in GROUPS}
    scored_group_means = [value["mra"] for value in groups.values() if value["mra"] is not None]
    return {"all": summarize(rows), "groups": groups,
            "macro_mra": math.fsum(scored_group_means) / len(scored_group_means) if scored_group_means else None,
            "three_d": summarize([row for row in rows if row["group"].endswith("3")]),
            "status_counts": dict(Counter(row.get("status", "unknown") for row in rows))}
