from __future__ import annotations

import ast
import json
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from solutions.physmind.colab.download_weights import default_sam3_checkpoint_path
from solutions.physmind.colab.manifest_utils import (
    classify_physmind_run,
    load_manifest,
    verify_physmind_checkout,
    verify_zip_archive,
)
from solutions.physmind.colab.replay_t2 import (
    extract_and_remap_08b_track_inputs,
    run_t2_replay,
)
from solutions.physmind.colab.run_scene import (
    _collect_question_records,
    build_local_qwen_runtime_env,
    package_and_verify_run,
    resolve_sam3_checkpoint_path,
)
from tools.physmind.reader import load_physmind_run
from tools.physmind.review import render_diagnostic_html


ROOT = Path(__file__).resolve().parents[1]
BASELINE_08B_ZIP = ROOT / "notebooks_results" / "physmind" / "physmind_qwen_10000_zy6k0uxo.zip"
NOTEBOOK_08C = ROOT / "notebooks" / "qpe" / "08c_physmind_local_colab.ipynb"
PHYSMIND_FORK_DIR = ROOT / "solutions" / "physmind" / "upstream"


MOCK_T2_WORKER = textwrap.dedent(
    """\
    import argparse
    import json
    import os
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True)
    parser.add_argument("--response", required=True)
    args = parser.parse_args()

    req = json.loads(Path(args.request).read_text(encoding="utf-8"))
    for key in ("OPEN_ROUTER_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "CLOSEAI_API_KEY", "HF_TOKEN"):
        assert not os.environ.get(key), f"Leaked secret {key}"

    images = []
    for msg in req.get("messages") or []:
        if isinstance(msg.get("content"), list):
            for item in msg["content"]:
                if isinstance(item, dict) and item.get("type") == "image_path":
                    p = Path(item["image_path"])
                    assert p.is_file(), f"Missing image {p}"
                    images.append(str(p))

    assert len(images) == 4, f"Expected 4 track images, got {len(images)}"
    labels = {
        "track_labels": [
            {
                "track_id": "anonymous_track_000",
                "description": "blue metal cylinder",
                "geometry_type": "cylinder",
                "appearance": {"color": "blue", "material": "metal", "material_confidence": 0.9, "reasoning": "cylindrical blue surface"},
                "confidence": 0.91,
                "is_false_positive": False,
                "reason": "solid cylinder",
            },
            {
                "track_id": "anonymous_track_001",
                "description": "gray metal sphere",
                "geometry_type": "sphere",
                "appearance": {"color": "gray", "material": "metal", "material_confidence": 0.92, "reasoning": "specular gray ball"},
                "confidence": 0.95,
                "is_false_positive": False,
                "reason": "solid sphere",
            },
            {
                "track_id": "anonymous_track_002",
                "description": "brown rubber cube",
                "geometry_type": "box",
                "appearance": {"color": "brown", "material": "rubber", "material_confidence": 0.87, "reasoning": "matte brown cube"},
                "confidence": 0.89,
                "is_false_positive": False,
                "reason": "solid cube",
            },
            {
                "track_id": "anonymous_track_003",
                "description": "yellow rubber cube",
                "geometry_type": "box",
                "appearance": {"color": "yellow", "material": "rubber", "material_confidence": 0.88, "reasoning": "matte yellow cube"},
                "confidence": 0.90,
                "is_false_positive": False,
                "reason": "solid cube",
            },
        ]
    }
    text = f"<answer>{json.dumps(labels)}</answer>"
    Path(args.response).write_text(
        json.dumps(
            {
                "status": "ok",
                "request_id": req.get("request_id"),
                "model": req.get("model_name"),
                "text": text,
                "raw_text": text,
                "finish_reason": "stop",
                "usage": {"prompt_tokens": 512, "completion_tokens": 180, "total_tokens": 692},
                "pid": os.getpid(),
                "metrics": {"image_count": len(images), "peak_vram_gib": 0.0},
            }
        ),
        encoding="utf-8",
    )
    """
)


class PhysMindIntegrationTest(unittest.TestCase):
    def test_manifest_matches_physmind_fork_and_all_six_third_party_gitlinks(self) -> None:
        manifest = load_manifest()
        self.assertEqual(
            manifest["physmind_fork"]["upstream_base_sha"],
            "f4e87cb2985a8ee5e037913e71be8a8eac7241d6",
        )
        self.assertEqual(len(manifest["third_party_submodules"]), 6)
        self.assertEqual(manifest["runtime_pins"]["moge2_model"], "microsoft/moge-2-vitl-normal")
        self.assertEqual(
            manifest["local_vlm"]["revision"],
            "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        )

        if (PHYSMIND_FORK_DIR / ".git").exists():
            report = verify_physmind_checkout(
                PHYSMIND_FORK_DIR,
                manifest=manifest,
                require_submodules_checked_out=False,
                require_exact_fork_sha=True,
            )
            self.assertTrue(report["ok"], msg=f"Checkout mismatch: {report['errors']}")

    def test_08c_notebook_json_and_code_cells_are_syntactically_valid(self) -> None:
        self.assertTrue(NOTEBOOK_08C.is_file())
        nb = json.loads(NOTEBOOK_08C.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 6)

        combined = ""
        for idx, cell in enumerate(code_cells):
            src = "".join(cell["source"])
            combined += "\n" + src
            ast.parse(src, filename=f"08c_cell_{idx}")

        for required_symbol in (
            "PARENT_SHA",
            "SCENE_ID = 10000",
            "STRICT_LOCAL = True",
            "ALLOW_DIRECT_FALLBACK = False",
            "CACHE_DIR = \"/content/physmind_08c_cache\"",
            "execute_08c_mode",
            "package_and_verify_run",
        ):
            self.assertIn(required_symbol, combined)

    def test_run_classification_categories(self) -> None:
        full = classify_physmind_run(
            question_records=[
                {"backend": "answer.vlm_tools", "status": "ok", "fallback_used": False}
                for _ in range(4)
            ]
        )
        self.assertEqual(full["classification"], "full_world_model_run")

        fb = classify_physmind_run(
            question_records=[
                {"backend": "answer.direct_fallback", "status": "ok", "fallback_used": True}
                for _ in range(16)
            ],
            world_modeling_failed_stage="sam3_video_track_labels",
        )
        self.assertEqual(fb["classification"], "direct_fallback_only")

        partial = classify_physmind_run(
            question_records=[
                {"backend": "answer.vlm_tools", "status": "ok", "fallback_used": False},
                {"backend": "answer.direct_fallback_blocked", "status": "tool_error", "direct_fallback_blocked": True},
            ]
        )
        self.assertEqual(partial["classification"], "partial_world_model_run")

        failed = classify_physmind_run(
            question_records=[
                {"backend": "answer.direct_fallback_blocked", "status": "tool_error", "direct_fallback_blocked": True}
            ],
            world_modeling_failed_stage="sam3_video_track_labels",
        )
        self.assertEqual(failed["classification"], "failed_run")

    def test_t2_replay_on_real_08b_zip_with_mock_local_qwen_worker(self) -> None:
        if not BASELINE_08B_ZIP.is_file() or not (PHYSMIND_FORK_DIR / "scripts").is_dir():
            self.skipTest("08b baseline ZIP or PhysMind fork checkout not available")

        with tempfile.TemporaryDirectory() as td:
            work_dir = Path(td) / "t2_work"
            model_dir = Path(td) / "mock_qwen_model"
            model_dir.mkdir(parents=True, exist_ok=True)
            worker_path = Path(td) / "mock_t2_worker.py"
            worker_path.write_text(MOCK_T2_WORKER, encoding="utf-8")

            staged = extract_and_remap_08b_track_inputs(BASELINE_08B_ZIP, work_dir / "stage_check")
            self.assertEqual(len(staged["track_image_map"]), 4)
            for img_path in staged["track_image_map"].values():
                self.assertTrue(Path(img_path).is_file())
                self.assertNotIn("/content/", img_path)

            summary = run_t2_replay(
                physmind_dir=PHYSMIND_FORK_DIR,
                archive_08b_zip=BASELINE_08B_ZIP,
                work_dir=work_dir / "run",
                python_exe=sys.executable,
                local_qwen_python=sys.executable,
                local_qwen_model_path=str(model_dir),
                local_qwen_worker_script=str(worker_path),
                device="cpu",
                dtype="float32",
            )
            self.assertEqual(summary["status"], "ok")
            self.assertTrue(summary["validation"]["ok"])
            self.assertEqual(summary["validation"]["track_count"], 4)
            self.assertEqual(summary["trace_count"], 1)

    def test_diagnostic_viewer_on_real_08b_zip_and_synthetic_08c_run(self) -> None:
        if not BASELINE_08B_ZIP.is_file():
            self.skipTest("08b baseline ZIP not available")

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # 1. Verify 08b baseline ZIP rendering with strict 08b assertions
            out_08b = tmp / "diag_08b.html"
            summary_08b = render_diagnostic_html(
                archive_path=BASELINE_08B_ZIP,
                output_path=out_08b,
                assert_08b_baseline=True,
            )
            self.assertEqual(summary_08b["run_format"], "08b_legacy")
            self.assertEqual(summary_08b["exact_correct"], 10)
            self.assertEqual(summary_08b["questions"], 16)
            self.assertEqual(summary_08b["classification"]["classification"], "direct_fallback_only")
            html_08b = out_08b.read_text(encoding="utf-8")
            self.assertIn("STAGE FAILED", html_08b)
            self.assertIn("DIRECT FALLBACK", html_08b)

            # 2. Build synthetic 08c full world-model run directory and render with 08b comparison
            run_08c = tmp / "physmind_08c_synthetic"
            art_scene = run_08c / "runs" / "run_08c" / "artifacts" / "scene_10000"
            wm = art_scene / "world-modeling"
            (wm / "object-identification-and-planning" / "object_plan").mkdir(parents=True)
            (wm / "object-identification-and-planning" / "object_plan" / "object_plan.json").write_text(
                json.dumps({"scene_index": 10000, "status": "ok"}), encoding="utf-8"
            )
            (wm / "object-segmentation-and-event-detection" / "sam3_video_tracks").mkdir(parents=True)
            (wm / "object-segmentation-and-event-detection" / "sam3_video_tracks" / "sam3_video_tracks.json").write_text(
                json.dumps(
                    {
                        "status": "ok",
                        "video_metadata": {"width": 480, "height": 320, "frame_count": 128, "fps": 25.0},
                        "tracks": [],
                        "tracks_by_object": {"anonymous_track_000": [{"frame_index": 0}]},
                    }
                ),
                encoding="utf-8",
            )
            (wm / "object-segmentation-and-event-detection" / "sam3_video_track_labels").mkdir(parents=True)
            (wm / "object-segmentation-and-event-detection" / "sam3_video_track_labels" / "sam3_video_track_labels.json").write_text(
                json.dumps(
                    {
                        "status": "ok",
                        "track_labels": [
                            {
                                "track_id": "anonymous_track_000",
                                "description": "blue metal cylinder",
                                "geometry_type": "cylinder",
                                "appearance": {"color": "blue", "material": "metal"},
                                "confidence": 0.94,
                                "vlm_false_positive_suggestion": False,
                                "reason": "clear cylinder",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            q13_dir = art_scene / "question_13" / "artifact-based-answering" / "final_answer"
            q13_dir.mkdir(parents=True)
            (q13_dir / "final_answer.json").write_text(
                json.dumps(
                    {
                        "scene_index": 10000,
                        "question_id": 13,
                        "question_type": "predictive",
                        "question": "What will happen next?",
                        "backend": "answer.vlm_tools",
                        "status": "ok",
                        "extracted_answer": "A",
                        "reasoning_summary": "Physics rollout confirms collision.",
                    }
                ),
                encoding="utf-8",
            )
            run_root = run_08c / "runs" / "run_08c"
            (run_root / "run_config.json").write_text(
                json.dumps(
                    {
                        "provider": "local_qwen",
                        "model": "Qwen/Qwen3.5-9B",
                        "strict_local": True,
                        "allow_direct_fallback": False,
                        "stop_after_stage": "evaluation",
                    }
                ),
                encoding="utf-8",
            )
            (run_root / "metrics.json").write_text(
                json.dumps(
                    {
                        "multiple_choice": {
                            "predictive": {
                                "total_questions": 1,
                                "correct_questions": 1,
                                "total_options": 2,
                                "correct_options": 2,
                                "per_option_accuracy": 1.0,
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            (run_root / "metric_predictions.json").write_text(
                json.dumps(
                    [
                        {
                            "scene_index": 10000,
                            "questions": [
                                {
                                    "question_id": 13,
                                    "question_type": "predictive",
                                    "question": "What will happen next?",
                                    "prediction": "A",
                                    "expected_answer": "A",
                                    "is_correct": True,
                                    "choices": [
                                        {
                                            "choice_id": 0,
                                            "choice_letter": "A",
                                            "choice": "The gray sphere collides with the blue cylinder.",
                                            "prediction": "correct",
                                            "expected_answer": "correct",
                                            "is_correct": True,
                                        }
                                    ],
                                }
                            ],
                        }
                    ]
                ),
                encoding="utf-8",
            )
            traces_dir = run_root / "local_qwen_traces"
            traces_dir.mkdir(parents=True)
            (traces_dir / "lq_001_trace.json").write_text(
                json.dumps(
                    {
                        "request_id": "lq_001",
                        "stage": "final_answer_vlm_tools",
                        "scene_index": 10000,
                        "question_id": 13,
                        "model": "Qwen/Qwen3.5-9B",
                        "status": "ok",
                        "elapsed_sec": 4.2,
                        "image_count": 0,
                        "prompt_text": "Answer using physics rollout facts.",
                        "raw_output": "<answer>{\"selected_choices\":[\"A\"]}</answer>",
                        "parsed_text": "<answer>{\"selected_choices\":[\"A\"]}</answer>",
                        "usage": {"prompt_tokens": 120, "completion_tokens": 25, "total_tokens": 145},
                        "worker_metrics": {"peak_vram_gib": 18.4},
                    }
                ),
                encoding="utf-8",
            )

            out_08c = tmp / "diag_08c.html"
            summary_08c = render_diagnostic_html(
                archive_path=run_08c,
                output_path=out_08c,
                baseline_archive=BASELINE_08B_ZIP,
            )
            self.assertEqual(summary_08c["run_format"], "08c_native")
            self.assertEqual(summary_08c["classification"]["classification"], "full_world_model_run")
            html_08c = out_08c.read_text(encoding="utf-8")
            self.assertIn("blue metal cylinder", html_08c)
            self.assertIn("WORLD-MODEL · answer.vlm_tools", html_08c)
            self.assertIn("IMPROVED vs 08b", html_08c)
            self.assertIn("MISSING ARTIFACT", html_08c)

            # 3. Verify ZIP packaging + CRC + Drive SHA-256 verification
            drive_mock = tmp / "drive_dest"
            pkg = package_and_verify_run(
                out_dir=run_08c,
                zip_name="synthetic_08c.zip",
                drive_dir=drive_mock,
            )
            self.assertTrue(pkg["local_zip"]["crc_ok"])
            self.assertTrue(pkg["drive_zip"]["sha256_match"])
            reloaded = load_physmind_run(Path(pkg["local_zip"]["zip_path"]))
            self.assertEqual(reloaded["classification"]["classification"], "full_world_model_run")

    def test_sam3_local_checkpoint_wiring_and_failure_error_tail_collection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            pm_dir = tmp / "upstream"
            pm_dir.mkdir(parents=True)
            empty_cache = tmp / "hf_cache"
            self.assertIsNone(resolve_sam3_checkpoint_path(pm_dir, hf_hub_cache=empty_cache))

            # 1. Local data/models/sam3/sam3.pt takes priority and wires --checkpoint with zero HF_TOKEN
            ckpt = default_sam3_checkpoint_path(pm_dir)
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            ckpt.write_bytes(b"fake-sam3-weights")

            resolved = resolve_sam3_checkpoint_path(pm_dir, hf_hub_cache=empty_cache)
            self.assertEqual(resolved, ckpt)

            env = build_local_qwen_runtime_env(
                pm312_dir=tmp / "pm312",
                cuda_dir=tmp / "cuda",
                physmind_dir=pm_dir,
                qwen_python="/usr/bin/python3",
                qwen_model_path="/models/qwen",
                trace_dir=tmp / "traces",
            )
            self.assertNotIn("HF_TOKEN", env)
            self.assertEqual(env["PHYSMIND_SAM3_CHECKPOINT"], str(ckpt))
            self.assertIn("scripts.world_model.run_sam3_video_tracks", env["PHYSMIND_SAM3_VIDEO_TRACKS_CMD"])
            self.assertIn("--checkpoint", env["PHYSMIND_SAM3_VIDEO_TRACKS_CMD"])
            self.assertIn("sam3.pt", env["PHYSMIND_SAM3_VIDEO_TRACKS_CMD"])

            # 2. _collect_question_records surfaces root failure tail even when long warning headers precede it
            run_dir = tmp / "run_failed"
            fa_dir = run_dir / "artifacts" / "scene_10000" / "question_0" / "artifact-based-answering" / "final_answer"
            fa_dir.mkdir(parents=True)
            long_error = ("FutureWarning: noisy warning\n" * 120) + "GatedRepoError: 401 Client Error for facebook/sam3"
            (fa_dir / "final_answer.json").write_text(
                json.dumps(
                    {
                        "scene_index": 10000,
                        "question_id": 0,
                        "question_type": "descriptive",
                        "backend": "answer.direct_fallback_blocked",
                        "status": "error",
                        "direct_fallback_blocked_by_policy": True,
                        "pipeline_failure": {
                            "failed_stage": "sam3_video_tracks",
                            "error_message": long_error,
                        },
                    }
                ),
                encoding="utf-8",
            )
            records, failed_stage, failure_tail = _collect_question_records(run_dir)
            self.assertEqual(len(records), 1)
            self.assertEqual(failed_stage, "sam3_video_tracks")
            self.assertIsNotNone(failure_tail)
            self.assertIn("GatedRepoError: 401 Client Error for facebook/sam3", failure_tail)


if __name__ == "__main__":
    unittest.main()
