from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from code_as_world.kaggle.artifacts import sha256, write_json
from code_as_world.kaggle.jx_distill.runtime import _video_index, prepared, resolve_video_path


class PreparedManifestTests(unittest.TestCase):
    def test_prepared_allows_different_commit_if_hashes_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample = root / "train_manifest.csv"
            sample.write_text("id,video_id\n1,clip_a\n", encoding="utf-8")
            write_json(root / "prepare.json", {
                "commit": "0000000000000000000000000000000000000000",
                "files": {"train_manifest.csv": sha256(sample)},
            })
            info = prepared(root)
            self.assertEqual(info["commit"], "0000000000000000000000000000000000000000")

            # Tampering with a prepared file must still fail checksum validation.
            sample.write_text("id,video_id\n1,clip_b\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                prepared(root)

    def test_resolve_video_path_falls_back_to_cache_and_verifies_sha256(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "cache"
            target = cache / "test" / "nested" / "captured_0053x.mp4"
            target.parent.mkdir(parents=True)
            target.write_bytes(b"synthetic-mp4-bytes")
            digest = sha256(target)
            _video_index.cache_clear()

            row = {
                "video_id": "captured_0053x",
                "video_path": str(root / "nonexistent_session" / "captured_0053x.mp4"),
                "video_sha256": digest,
            }
            resolved = resolve_video_path(row, cache)
            self.assertEqual(Path(resolved).resolve(), target.resolve())

            # Wrong SHA-256 must be rejected.
            bad_row = {**row, "video_sha256": "0" * 64}
            with self.assertRaises(FileNotFoundError):
                resolve_video_path(bad_row, cache)

    def test_notebooks_are_valid_json(self):
        repo_root = Path(__file__).resolve().parents[4]
        for name in (
            "quantiphy_jx_prepare_cpu.ipynb",
            "quantiphy_jx_qlora_b_sanity_t4.ipynb",
            "quantiphy_jx_qlora_b_full_t4.ipynb",
        ):
            nb = json.loads((repo_root / "notebooks" / name).read_text(encoding="utf-8"))
            self.assertIn("cells", nb)
            self.assertGreaterEqual(len(nb["cells"]), 4)


if __name__ == "__main__":
    unittest.main()
