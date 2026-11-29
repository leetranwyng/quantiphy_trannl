"""CPU checks for IIIXR 3D input isolation, real routing and stage resume."""
from __future__ import annotations

import csv
import json
import os
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from solutions.iiixr.kaggle.schema import REPO_ROOT, read_json, write_json_atomic
from solutions.iiixr.kaggle.three_d import data, report, trace, verify, worker, workflow


class ThreeDTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_molmo_skips_empty_requests_and_preserves_asset_error(self):
        self.run_molmo_fixture("other", asset_error="weights unavailable")
        self.assertEqual((self.root / "geo/out/molmoground_val.jsonl").read_text(), "")
        with self.assertRaisesRegex(RuntimeError, "hf-bnb assets unavailable: weights unavailable.*captured_0013.*slope"):
            self.run_molmo_fixture("target_no_track", asset_error="weights unavailable")

    def test_molmo_runtime_uses_a_versioned_target_and_reuses_it_offline(self):
        with self.assertRaisesRegex(FileNotFoundError, "Molmo runtime cache missing"):
            workflow.molmo_runtime(self.root, local_only=True)

        def install(command, step):
            self.assertEqual(step, "runtime installation")
            self.assertIn("--no-deps", command)
            self.assertIn("transformers==4.57.6", command)
            Path(command[command.index("--target") + 1]).mkdir()

        with patch.object(workflow, "run_molmo_setup", side_effect=install) as setup:
            target = workflow.molmo_runtime(self.root, local_only=False)
            self.assertEqual(workflow.molmo_runtime(self.root, local_only=True), target)
        setup.assert_called_once()

    def test_only_hf_molmo_stage_gets_isolated_runtime(self):
        runtime = self.root / "molmo-runtime"
        config = {"scope": [], "models": {"molmo": {"available": True}}, "gpu": "", "input_key": "fixture",
                  "molmo": "hf-bnb", "molmo_runtime_path": str(runtime)}
        stages = worker.Stages(self.root, config)
        with patch.object(worker.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as launch:
            self.assertTrue(stages.run("molmo", "geo/molmo_ground.py", models=("molmo",)))
            self.assertTrue(stages.run("parse_v2", "geo/parse_v2.py"))
        molmo, parse = [call.kwargs["env"]["PYTHONPATH"].split(os.pathsep) for call in launch.call_args_list]
        self.assertEqual(molmo, [str(runtime), *parse])

    def test_molmo_hf_points_keep_upstream_coordinates_and_trace(self):
        with patch.object(trace, "Molmo") as backend, patch.object(trace, "log") as log:
            backend.return_value.point.return_value = '<points coords="1 0250 0500">slope</points>'
            self.run_molmo_fixture("target_no_track")
        backend.assert_called_once_with(f"{self.root}/models/Molmo2-8B")
        self.assertEqual([call.args[1] for call in backend.return_value.point.call_args_list], ["Point to the slope."] * 3)
        output = self.root / "geo/out/molmoground_val.jsonl"
        self.assertEqual([json.loads(line)["points"] for line in output.read_text().splitlines()], [[[5.0, 5.0]]] * 3)
        self.assertEqual([call.kwargs["frame_index"] for call in log.call_args_list], [1, 2, 3])
        self.assertEqual(log.call_args.kwargs["backend"], "hf-bnb")

    def test_molmo_skips_vision_backbone_from_4bit_byte_quantization(self):
        import torch
        from PIL import Image
        from transformers import AutoModelForImageTextToText
        from transformers.integrations.bitsandbytes import should_convert_module

        patterns = list(trace.MOLMO_SKIP_MODULES)
        # Vision backbone & LM head must NEVER be quantized to uint8 Params4bit
        self.assertFalse(should_convert_module("model.vision_backbone.image_vit.patch_embedding", patterns))
        self.assertFalse(should_convert_module("model.vision_backbone.image_pooling_2d.wq", patterns))
        self.assertFalse(should_convert_module("model.vision_backbone.image_projector.w1", patterns))
        self.assertFalse(should_convert_module("lm_head", patterns))
        # LLM decoder layers MUST still be quantized to 4-bit NF4 so Molmo2-8B fits on a 15 GiB T4
        self.assertTrue(should_convert_module("model.transformer.blocks.0.self_attn.q_proj", patterns))
        self.assertTrue(should_convert_module("model.transformer.blocks.27.mlp.up_proj", patterns))

        class MiniVisionBackbone(torch.nn.Module):
            def __init__(self, quantize_patch_to_byte=False):
                super().__init__()
                self.patch_embedding = torch.nn.Linear(12, 8)
                if quantize_patch_to_byte:
                    self.patch_embedding.weight = torch.nn.Parameter(
                        torch.ones((8, 12), dtype=torch.uint8), requires_grad=False
                    )
                self.attention_norm = torch.nn.LayerNorm(8)

            @property
            def dtype(self):
                return self.patch_embedding.weight.dtype

            def forward(self, pixel_values):
                # Mirrors modeling_molmo2.py casting images to vision_backbone.dtype before LayerNorm
                x = pixel_values.to(self.dtype)
                if x.dtype != torch.uint8:
                    x = self.patch_embedding(x)
                return self.attention_norm(x)

        class MiniMolmoModel(torch.nn.Module):
            def __init__(self, quantize_patch_to_byte=False):
                super().__init__()
                self.device = torch.device("cpu")
                self.model = torch.nn.Module()
                self.model.vision_backbone = MiniVisionBackbone(quantize_patch_to_byte=quantize_patch_to_byte)

            def generate(self, **kwargs):
                # Run LayerNorm in float32 on CPU after verifying vision_backbone.dtype is float16 (never uint8 Byte)
                assert kwargs["pixel_values"].dtype == torch.float16
                assert kwargs["input_ids"].dtype == torch.long
                assert kwargs["image_masks"].dtype == torch.bool
                assert self.model.vision_backbone.dtype == torch.float16
                _ = self.model.vision_backbone.to(torch.float32)(kwargs["pixel_values"].float())
                self.model.vision_backbone.to(torch.float16)
                return torch.cat([kwargs["input_ids"], torch.tensor([[99]], dtype=torch.long)], dim=1)

        class DummyProc:
            tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens=True: '<points coords="1 0500 0500">ball</points>')

            def apply_chat_template(self, messages, **kwargs):
                return {
                    "input_ids": torch.tensor([[10, 11, 12]], dtype=torch.long),
                    "pixel_values": torch.randn(1, 4, 12, dtype=torch.float32),
                    "image_masks": torch.ones(1, 4, dtype=torch.bool),
                }

        # 1. Confirm uint8 ('Byte') input into layer_norm raises NotImplementedError, and Molmo.__init__ rejects uint8 vision weights
        with self.assertRaisesRegex(NotImplementedError, "LayerNormKernelImpl.*Byte"):
            torch.nn.functional.layer_norm(torch.ones(1, 4, 8, dtype=torch.uint8), [8])

        with (
            patch.object(trace.Molmo, "load_processor", return_value=DummyProc()),
            patch.object(AutoModelForImageTextToText, "from_pretrained", return_value=MiniMolmoModel(quantize_patch_to_byte=True)),
        ):
            with self.assertRaisesRegex(RuntimeError, "vision_backbone was quantized to uint8"):
                trace.Molmo("mock-molmo-dir")

        # 2. Confirm skipped vision_backbone passes quantization config, enforces float16 dtype, and points cleanly
        captured_kwargs = {}

        def fake_from_pretrained(_path, **kwargs):
            captured_kwargs.update(kwargs)
            return MiniMolmoModel(quantize_patch_to_byte=False)

        with (
            patch.object(trace.Molmo, "load_processor", return_value=DummyProc()),
            patch.object(AutoModelForImageTextToText, "from_pretrained", side_effect=fake_from_pretrained),
        ):
            molmo = trace.Molmo("mock-molmo-dir")
            resp = molmo.point(Image.new("RGB", (64, 64)), "Point to the ball.")

        self.assertEqual(captured_kwargs["quantization_config"].llm_int8_skip_modules, list(trace.MOLMO_SKIP_MODULES))
        self.assertEqual(molmo.model.model.vision_backbone.dtype, torch.float16)
        self.assertIn("0500", resp)

    def run_molmo_fixture(self, reason, asset_error=""):
        (self.root / "preds").mkdir(exist_ok=True)
        (self.root / "geo/out").mkdir(parents=True, exist_ok=True)
        (self.root / "preds/val_geo_v4ntrj5pbsrng_d_vw_raw.csv").write_text(
            f"Unnamed: 0,meas_why\n1,{reason}\n", encoding="utf-8")
        (self.root / worker.PARSE).write_text(json.dumps({"id": 1, "video_id": "captured_0013",
                                                         "target": {"phrase": "slope"}}) + "\n", encoding="utf-8")
        name = "geo/molmo_ground.py"
        script = REPO_ROOT / "solutions/iiixr/upstream" / name
        source = worker.adapt(name, script.read_text(encoding="utf-8"))
        mocks = {"qp_common": SimpleNamespace(load_split=lambda _split: SimpleNamespace(
                     video_id=["captured_0013"], video_path=["captured_0013.mp4"])),
                 "track_common": SimpleNamespace(load_video=lambda _path: np.zeros((5, 10, 20, 3), dtype=np.uint8))}
        env = {"QP_ROOT": str(self.root), "IIIXR_MOLMO": "hf-bnb", "IIIXR_MOLMO_ASSET_ERROR": asset_error}
        with (patch.dict(os.environ, env), patch.dict(sys.modules, mocks), patch.object(sys, "argv", [str(script)]),
              patch.object(sys, "path", sys.path.copy()), patch.object(trace, "identify")):
            exec(compile(source, str(script), "exec"), {"__name__": "__main__", "__file__": str(script)})

    def test_pinned_replay_and_paired_clip(self):
        inputs, provenance, _ = data.resolve_inputs(None, self.root, False)
        self.assertFalse(provenance["official_compared"])
        self.assertEqual(len(inputs), 90)
        self.assertEqual(inputs[2607]["video_id"], inputs[2604]["video_id"])
        self.assertEqual(len(inputs[2607]["depth_info"].splitlines()), 4)
        results, _ = report.replay(self.root, sorted(inputs))
        self.assertEqual(sum(r["source"] == "meas" for r in results.values()), 81)
        self.assertEqual(sum(r["source"] == "vlm" for r in results.values()), 9)
        self.assertEqual(results[2607]["decision"]["meas_why"], "part_target")
        self.assertEqual(results[2607]["parsed_value"], 44.0)

    def test_legacy_validation_csv_keeps_question_ids_and_scores_replay(self):
        reference = data.csv_bytes(data.pinned_member(data.REFERENCE))
        csv_path = self.root / "validation_dataset.csv"
        with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["", *data.FIELDS[1:], "ground_truth_posterior", *([""] * 17)])
            for row in reference.values():
                values = [str(row[field]).replace("\n", "\r\n") for field in data.FIELDS]
                writer.writerow([*values, row["ground_truth_posterior"], "", "#NAME?", *([""] * 15)])

        inputs, provenance, official = data.resolve_inputs(self.root, self.root, False)
        self.assertTrue(provenance["official_compared"])
        self.assertEqual(len(inputs), 90)
        self.assertEqual(len(inputs[2607]["depth_info"].splitlines()), 4)
        self.assertEqual(official, csv_path)
        questions = [inputs[q] for q in data.SANITY_IDS]
        clips = {row["video_id"]: {"status": "missing"} for row in questions}
        manifest = data.question_manifest(questions, clips)
        results, stages = report.replay(self.root, sorted(data.SANITY_IDS))
        workflow.seal(self.root, manifest, results, "replay", "sanity", stages)
        evaluation = report.evaluate(self.root, official)
        self.assertEqual(evaluation["all"]["scored_n"], 4)
        self.assertAlmostEqual(evaluation["all"]["mra"], 0.675)

    def test_clean_worker_runs_actual_rejection_and_arbitration(self):
        for name in ("geo/out/tracks_val", "preds", "models", "data/val/validation_videos",
                     "caw/sc/inputs", "caw/sc/out/val_ruler"):
            (self.root / name).mkdir(parents=True)
        worker.stage_sources(self.root)
        inputs, _, _ = data.resolve_inputs(None, self.root, False)
        questions = [inputs[2604], inputs[2607]]
        path = self.root / "data/val/validation_dataset.csv"
        data.write_worker_inputs(path, questions)
        self.assertTrue(all(not row["ground_truth_posterior"] for row in data.csv_bytes(path.read_bytes()).values()))
        (self.root / "data/val/validation_videos/captured_0027s.mp4").touch()
        (self.root / "geo/out/llm_parse_val.jsonl").touch()
        (self.root / "geo/out/vlmground_val_notext.jsonl").touch()
        write_json_atomic(self.root / "geo/out/tracks_val/captured_0027s.json", {
            "video_id": "captured_0027s", "H": 480, "W": 854, "N": 3, "stride": 1, "fidx": [0, 1, 2],
            "fps": 24, "cam": [[0, 0], [0, 0]], "queries": [],
        })
        for tag, values in (("qwen3vl8b_video", (9, 44)), ("h1_prior_copy", (7, 7))):
            with (self.root / f"preds/val_{tag}.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["Unnamed: 0", "parsed_value"])
                writer.writerows(zip([2604, 2607], values))
        stages = worker.Stages(self.root, {"scope": questions, "models": {}, "gpu": "", "input_key": "cpu_fixture"})
        fixture = (
            ("parse", "geo/parse.py", ("--no_llm",)),
            ("parse_v2", "geo/parse_v2.py", ()),
            ("measure", "geo/measure_v3.py", ("--tag", "_fixture", "--fix", "abcdef")),
            ("arbitrate", "geo/arbitrate_v2.py", ("--meas_tag", "_fixture", "--tag", "geo_fixture")),
            ("fuse", "analysis/v3/fuse_v3.py", ("val", "_fixture", "_fixture", "geo_cpu")),
            ("xground", "analysis/v3/xground.py", ("val",)),
            ("ruler_q", "analysis/v3/ruler_build.py", ("val", "q")),
        )
        for name, script, args in fixture:
            flags = worker.FLAGS
            if name == "xground":
                flags = {**flags, "XG_BASE": "geo_cpu_d_vw", "XG_RD": "geo_fixture", "XG_RV": "geo_fixture", "XG_VG": "_notext"}
            if name == "ruler_q":
                flags = {**flags, "RL_BASE_Q": "geo_v4xg_d_vw"}
            ok = stages.run(name, script, args, flags=flags)
            self.assertTrue(ok, (self.root / stages.records[-1]["stderr"]).read_text(encoding="utf-8"))
        output = data.csv_bytes((self.root / "preds/val_geo_v4xg_d_vw_raw.csv").read_bytes())
        self.assertEqual(output[2607]["meas_why"], "part_target")
        self.assertEqual(output[2607]["answer_source"], "vlm")
        self.assertEqual(float(output[2607]["parsed_value"]), 44)
        self.assertEqual(read_json(self.root / "analysis/v3/ruler_val.json"), {})

    def test_worker_failure_and_resume_checkpoint(self):
        root = self.root / "run"
        lane = root / "workers/lane"
        (lane / "models").mkdir(parents=True)
        write_json_atomic(root / "config.json", {"mode": "fresh"})
        script = lane / "probe.py"
        script.write_text("from pathlib import Path\nPath('result.txt').write_text('partial')\nraise RuntimeError('crash')",
                          encoding="utf-8")
        config = {"scope": [], "gpu": "", "models": {}, "input_key": "test"}
        failed = worker.Stages(lane, config)
        self.assertFalse(failed.run("probe", "probe.py", outputs=("result.txt",)))
        self.assertIn("RuntimeError: crash", failed.records[0]["log_tail"])
        script.write_text("from pathlib import Path\nassert not Path('result.txt').exists()\nPath('result.txt').write_text('done')",
                          encoding="utf-8")
        self.assertTrue(worker.Stages(lane, config).run("probe", "probe.py", outputs=("result.txt",)))
        checkpoint = self.root / "checkpoint.zip"
        workflow.save_checkpoint(root, checkpoint, [lane])
        restored = self.root / "restored"
        workflow.extract_run(checkpoint, restored)
        resumed = worker.Stages(restored / "workers/lane", config)
        self.assertTrue(resumed.run("probe", "probe.py", outputs=("result.txt",)))
        self.assertEqual(resumed.records[0]["attempt"], 2)
        self.assertEqual((restored / "workers/lane/result.txt").read_text(), "done")
        checkpoint.write_bytes(checkpoint.read_bytes()[:40])
        with self.assertRaisesRegex(Exception, "zip file"):
            workflow.extract_run(checkpoint, self.root / "bad")

    def test_fresh_chain_patches_both_validation_track_variants(self):
        worker.stage_sources(self.root)
        (self.root / "models").mkdir()
        output = self.root / "geo/out"
        for filename in ("movers_val.json", "movertracks_val.json"):
            write_json_atomic(output / filename, {})
        (output / "parse_val_v2.jsonl").touch()
        for variant in ("v2mo", "v3ntmo"):
            write_json_atomic(output / f"tracks_val_{variant}" / "clip.json", {"variant": variant})

        run_stage = worker.Stages.run

        def run_through_patches(stages, name, script, *args, **kwargs):
            if script == "geo/patch_movers.py":
                return run_stage(stages, name, script, *args, **kwargs)
            if name == "sa2va":
                raise RuntimeError("fixture stops after mover patches")
            return True

        config = {"scope": [], "gpu": "", "models": {}, "input_key": "mover_patch_fixture"}
        with patch.object(worker.Stages, "run", run_through_patches):
            result = worker.run_chain(self.root, config)
        self.assertEqual(result["error"], "fixture stops after mover patches")
        for source, dest in (("v2mo", "v2mv"), ("v3ntmo", "v3ntmv")):
            self.assertEqual(read_json(output / f"tracks_val_{dest}" / "clip.json"), {"variant": source})

    def test_qwen_video_failure_surfaces_before_tracking(self):
        config = {
            "scope": [], "gpu": "0", "input_key": "qwen_failure_fixture",
            "models": {"qwen": {"available": False, "error": "fixture model download error"}},
        }
        result = worker.run_chain(self.root, config)
        self.assertEqual([stage["stage"] for stage in result["stages"]], ["qwen_fallback"])
        self.assertIn("qwen_fallback: Model or dependency unavailable", result["error"])
        self.assertIn("fixture model download error", result["error"])

    def test_qwen_video_metadata_sanitization_and_media_dedup(self):
        import torch
        from transformers.feature_extraction_utils import BatchFeature
        from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

        trace_dir = self.root / "qwen_trace"
        trace_dir.mkdir(parents=True)
        video_proc = Qwen3VLVideoProcessor()

        class RealVideoProcWrapper:
            video_processor = video_proc

            def __call__(self, *, text, videos=None, videos_kwargs=None, **kwargs):
                # Exercises actual transformers 5.x Qwen3VLVideoProcessor -> make_batched_metadata -> VideoMetadata
                vid_out = self.video_processor(videos=videos, **videos_kwargs, return_tensors="pt")
                tok_len = 8 + len(text[0]) % 5
                return BatchFeature(
                    data={
                        "input_ids": torch.arange(tok_len, dtype=torch.long).unsqueeze(0),
                        "attention_mask": torch.ones((1, tok_len), dtype=torch.long),
                        **vid_out,
                    },
                    tensor_type="pt",
                )

            def decode(self, ids, skip_special_tokens=True):
                return "2.5 m"

        class DummyModel:
            device = torch.device("cpu")
            token_limit = None

            def generate(self, **kwargs):
                tokens = int(kwargs["video_grid_thw"].prod(dim=-1).sum().item()) // video_proc.merge_size ** 2
                if self.token_limit is not None and tokens > self.token_limit:
                    raise torch.cuda.OutOfMemoryError("simulated attention allocation")
                inp = kwargs["input_ids"]
                extra = torch.tensor([[42, 43]], dtype=torch.long)
                return torch.cat([inp, extra], dim=1)

        qwen = trace.Qwen.__new__(trace.Qwen)
        qwen.config = {}
        qwen._video_frames = None
        qwen._video_blob_cache = {}
        qwen.processor = RealVideoProcWrapper()
        qwen.model = DummyModel()

        frames = np.zeros((4, 240, 320, 3), dtype=np.uint8)
        # Exact metadata dict shape produced by upstream/tools/run_vlm.py (includes 'do_sample_frames': False)
        vllm_meta = {
            "fps": 24.0,
            "duration": 2.0,
            "total_num_frames": 48,
            "frames_indices": [0, 12, 24, 36],
            "video_backend": "opencv",
            "do_sample_frames": False,
        }
        reqs = [
            {
                "prompt": "Question 1 about video",
                "multi_modal_data": {"video": [(frames, vllm_meta)]},
                "trace_context": {"question_id": 1001, "video_id": "captured_0027s"},
            },
            {
                "prompt": "Different question 2 about the very same video",
                "multi_modal_data": {"video": [(frames, vllm_meta)]},
                "trace_context": {"question_id": 1002, "video_id": "captured_0027s"},
            },
        ]
        sp = trace.SamplingParams(temperature=0.0, max_tokens=16)
        with patch.dict(os.environ, {"IIIXR_TRACE_DIR": str(trace_dir), "IIIXR_STAGE_EVENT": "evt-qwen-test"}):
            outs = qwen.generate(reqs, sp)

        self.assertEqual([o.outputs[0].text for o in outs], ["2.5 m", "2.5 m"])
        calls = [json.loads(ln) for ln in (trace_dir / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(calls), 2)
        # Different prompts produce distinct token input artifacts, but share 1 deduplicated video pixel artifact
        self.assertNotEqual(calls[0]["artifact"], calls[1]["artifact"])
        self.assertIsNotNone(calls[0]["media_artifact"])
        self.assertEqual(calls[0]["media_artifact"], calls[1]["media_artifact"])
        npz_files = list((trace_dir / "arrays").glob("*.npz"))
        self.assertEqual(len(npz_files), 3)  # 2 small token blobs + 1 shared video pixel blob

        retry_dir = self.root / "qwen_retry"
        retry_dir.mkdir()
        qwen._video_frames = None
        qwen.model.token_limit = 48
        with (patch.dict(os.environ, {"IIIXR_TRACE_DIR": str(retry_dir), "IIIXR_STAGE_EVENT": "evt-retry-test"}),
              patch.object(trace, "VIDEO_TOKEN_BUDGETS", (96, 48, 24)),
              patch.object(torch.cuda, "empty_cache") as empty_cache):
            outs = qwen.generate(reqs[:1], sp)
        empty_cache.assert_called_once()
        self.assertEqual(outs[0].outputs[0].text, "2.5 m")
        attempts = [json.loads(line) for line in (retry_dir / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([a["kind"] for a in attempts], ["generation_error", "generation"])
        self.assertEqual([a["video_token_budget"] for a in attempts], [96, 48])
        self.assertTrue(48 < attempts[0]["video_tokens"] <= 96)
        self.assertLessEqual(attempts[1]["video_tokens"], 48)
        for attempt in attempts:
            self.assertEqual(attempt["media_metadata"]["frames_indices"], [0, 12, 24, 36])
            self.assertEqual(attempt["video_grid_thw"][0][0], len(frames) // video_proc.temporal_patch_size)

    def test_spaced_captured_0041x_staging_fail_fast_and_full_3d_replay(self):
        caw_tar = REPO_ROOT / "quantiphy_full.tar"
        self.assertTrue(caw_tar.is_file(), "quantiphy_full.tar required for clip staging test")

        # Extract real captured_0041x.mp4 from quantiphy_full.tar to simulate HuggingFace spaced filename
        real_mp4 = self.root / "real_0041x.mp4"
        with tarfile.open(caw_tar) as archive:
            real_mp4.write_bytes(archive.extractfile("run/videos/captured_0041x.mp4").read())

        inputs, _, _ = data.resolve_inputs(None, self.root / "cache", False)
        q_0041x = [r for r in inputs.values() if r["video_id"] == "captured_0041x"]
        self.assertGreaterEqual(len(q_0041x), 1)

        # 1. Simulate Hugging Face returning 404 on 'validation_videos/captured_0041x.mp4'
        #    and succeeding on 'validation_videos/ captured_0041x.mp4'
        calls_seen = []

        def fake_hf_download(repo_id, filename, **kwargs):
            calls_seen.append(filename)
            if filename == "validation_videos/captured_0041x.mp4":
                raise RuntimeError("404 Client Error: Entry Not Found for validation_videos/captured_0041x.mp4")
            if filename == "validation_videos/ captured_0041x.mp4":
                return str(real_mp4)
            raise AssertionError(f"Unexpected HF filename: {filename}")

        with patch("huggingface_hub.hf_hub_download", side_effect=fake_hf_download):
            staged = data.stage_videos(q_0041x, self.root / "videos_hf", None, self.root / "cache", None, True)

        self.assertEqual(
            calls_seen,
            ["validation_videos/captured_0041x.mp4", "validation_videos/ captured_0041x.mp4"],
        )
        self.assertEqual(staged["captured_0041x"]["status"], "ok")
        self.assertEqual(staged["captured_0041x"]["path"], "videos/captured_0041x.mp4")
        self.assertEqual(
            staged["captured_0041x"]["sha256"],
            "f096debad0a8cabda4addbd216c22fc4d0a5c487417a4807149b6b13cf75b29c",
        )

        # 2. Verify fail-fast in fresh mode BEFORE launching GPU preflight/workers when clips are missing
        with patch.object(workflow, "predictions_from_fresh") as mock_fresh:
            with self.assertRaisesRegex(RuntimeError, "Validation clips unavailable"):
                workflow.main([
                    "--scope", "sanity",
                    "--mode", "fresh",
                    "--output", str(self.root / "fail_fast_out"),
                    "--cache", str(self.root / "cache"),
                ])
            mock_fresh.assert_not_called()

        # 3. Verify full 90-question 3D replay with all 12 real videos (including captured_0041x) + verify.check()
        replay_out = self.root / "full_3d_replay"
        workflow.main([
            "--scope", "full",
            "--mode", "replay",
            "--caw-tar", str(caw_tar),
            "--output", str(replay_out),
            "--cache", str(self.root / "cache"),
        ])
        chk = verify.check(replay_out / "run")
        self.assertEqual(chk["questions"], 90)
        ev = read_json(replay_out / "run/evaluation.json")
        self.assertEqual(ev["all"]["n"], 90)
        self.assertEqual(ev["all"]["covered"], 90)
        self.assertAlmostEqual(ev["all"]["mra"], 0.6488888888888888, places=6)
        qs_manifest = read_json(replay_out / "run/questions.json")
        self.assertTrue(all(q["clip"]["status"] == "ok" for q in qs_manifest))


if __name__ == "__main__":
    unittest.main()
