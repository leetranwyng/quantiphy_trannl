"""Launch the same module from either Kaggle notebook or a local notebook smoke test."""
from __future__ import annotations

import json
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

def launch(source, config):
    output = Path(config["OUTPUT"])
    if (output / "run").exists():
        output = Path(tempfile.mkdtemp(prefix="run-", dir=output))
    cmd = [sys.executable, "-u", "-m", f"{__package__}.workflow",
           "--scope", config["SCOPE"], "--mode", config["MODE"], "--output", str(output),
           "--cache", config["CACHE"], "--shards", str(config["SHARDS"]), "--shard", str(config["SHARD"]),
           "--download"]
    if config["MODE"] == "fresh":
        cmd.extend(["--molmo", config["MOLMO"]])
    if config["RESUME"]:
        cmd.extend(["--resume", config["RESUME"]])
    print(shlex.join(cmd), flush=True)
    subprocess.run(cmd, cwd=source, check=True)
    print(f"Archive  {output / 'iiixr_3d.zip'}")
    print("Extract the archive and open run/index.html.")
    evaluation = json.loads((output / "run/evaluation.json").read_text(encoding="utf-8"))
    print(json.dumps({key: evaluation[key] for key in ("mode", "all", "by_type", "routes")}, indent=2))
    if config["MODE"] == "fresh" and config["MOLMO"] != "disabled":
        stages = json.loads((output / "run/stages.json").read_text(encoding="utf-8"))
        failed_molmo = [stage for stage in stages if stage["stage"] == "molmo" and stage["status"] == "error"]
        if failed_molmo:
            failure = failed_molmo[0]
            detail = failure.get("log_tail") or failure.get("error")
            message = f"Molmo {config['MOLMO']} failed in {len(failed_molmo)} worker(s).\n{detail}"
            if config["SCOPE"] == "sanity":
                raise RuntimeError(message)
            print(message, flush=True)
    questions = json.loads((output / "run/questions.json").read_text(encoding="utf-8"))
    failed_clips = {row["video_id"]: row["clip"].get("error")
                    for row in questions if row["clip"]["status"] != "ok"}
    if failed_clips:
        raise RuntimeError(f"Validation clips unavailable. Check Kaggle Internet and the pinned Hugging Face files: {failed_clips}")
    coverage = evaluation["all"]
    if config["MODE"] == "fresh" and coverage["covered"] != coverage["n"]:
        predictions = json.loads((output / "run/predictions_locked.json").read_text(encoding="utf-8"))
        first = next(p for p in predictions["predictions"] if p["parsed_value"] is None)
        detail = first.get("reason") or first.get("decision", {}).get("meas_why")
        raise RuntimeError(f"Fresh coverage {coverage['covered']}/{coverage['n']}. "
                           f"First missing prediction: question {first['id']}, stage {first['stage']}. "
                           f"{detail or 'See the decision in the run archive.'}")
    return evaluation
