import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from code_as_world.kaggle.jx_distill import notebook
from code_as_world.kaggle.jx_distill.runtime import JX_VIDEO_PROFILE
from code_as_world.kaggle.jx_distill.train_jx_qlora_t4 import checkpoint_steps, verify_sanity_receipt


class FullTrainingTests(unittest.TestCase):
    def setUp(self):
        self.receipt = {"commit": "current", "scope": "sanity", "status": "PASS", "prepared_files": {},
                        "jx_inference_video": JX_VIDEO_PROFILE,
                        "gpus": {str(rank): {"name": "Tesla T4", "max_processed_frames": 32,
                                            "real_weight_updates": 1} for rank in (0, 1)}}

    def test_guard_checks_profile_manifest_and_both_gpus(self):
        verify_sanity_receipt(self.receipt, {}, "current", True)
        with self.assertRaisesRegex(ValueError, "same video profile"):
            verify_sanity_receipt(self.receipt, {}, "current", False)
        with self.assertRaisesRegex(ValueError, "prepared split"):
            verify_sanity_receipt(self.receipt, {"train": "different"}, "current", True)
        for field, value in (("max_processed_frames", 30), ("real_weight_updates", 0)):
            with patch.dict(self.receipt["gpus"]["1"], {field: value}):
                with self.assertRaisesRegex(ValueError, "each T4"):
                    verify_sanity_receipt(self.receipt, {}, "current", True)

    def test_three_epoch_checkpoint_cadence(self):
        steps = checkpoint_steps(145, 3)
        self.assertEqual(len(steps), 12)
        self.assertEqual(max(steps), 435)
        self.assertTrue({145, 290, 435}.issubset(steps))

    def test_jx_full_notebook_launches_train_and_eval_directly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            evaluation = root / "evaluation"
            evaluation.mkdir()
            (evaluation / "evaluation.json").write_text("{}", encoding="utf-8")
            argv = ["notebook", "--scope", "full", "--cache", tmp, "--output", tmp,
                    "--prepared", tmp, "--epochs", "3", "--jx-inference-video"]
            cuda = SimpleNamespace(device_count=lambda: 2, get_device_name=lambda _: "Tesla T4")
            with (patch.object(sys, "argv", argv), patch.dict(sys.modules, {"torch": SimpleNamespace(cuda=cuda)}),
                  patch.object(notebook, "prepared"), patch.object(notebook, "ensure_cache_assets"),
                  patch.object(notebook, "model_snapshot"), patch.object(notebook, "run_module") as run):
                notebook.main()
            self.assertEqual([call.args[0] for call in run.call_args_list], ["train_jx_qlora_t4", "eval_jx_distill"])
            train_args = run.call_args_list[0].args[1]
            self.assertIn("--jx-inference-video", train_args)
            self.assertEqual(train_args[train_args.index("--epochs") + 1], 3)
            self.assertEqual(train_args[train_args.index("--scope") + 1], "full")
            self.assertNotIn("--sanity-receipt", train_args)
