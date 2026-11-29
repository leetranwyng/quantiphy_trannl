from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from code_as_world.kaggle.jx_distill.overlap import fingerprint_video, group_clips


def _write_video(path: Path, frames: list[np.ndarray], fps: float = 24.0) -> None:
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened(), f"Failed to open VideoWriter for {path}"
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()


class OverlapAuditTests(unittest.TestCase):
    def test_high_contrast_video_and_duplicate_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            x = np.linspace(0, 255, 160, dtype=np.uint8)
            frames = []
            for t in range(12):
                img = np.zeros((120, 160, 3), dtype=np.uint8)
                img[:, :, 0] = np.roll(x, t * 5)[None, :]
                img[:, :, 1] = np.roll(x[::-1], t * 3)[None, :]
                img[20:100, 30 + t * 4:70 + t * 4, 2] = 220
                frames.append(img)
            p1, p2 = root / "clip_a.mp4", root / "clip_b.mp4"
            _write_video(p1, frames)
            _write_video(p2, frames)
            fp1 = fingerprint_video(p1)
            fp2 = fingerprint_video(p2)
            self.assertFalse(fp1["low_contrast_audit"])
            self.assertGreaterEqual(len({s[0] for s in fp1["signatures"]}), 2)
            videos = {
                "test:clip_a": {"video_id": "clip_a", "sha256": "aaa", **fp1},
                "validation:clip_b": {"video_id": "clip_b", "sha256": "bbb", **fp2},
            }
            groups, audit = group_clips(videos, {})
            self.assertEqual(groups["test:clip_a"], groups["validation:clip_b"])
            self.assertTrue(any("perceptual_frames" in e["reasons"] for e in audit))

    def test_low_contrast_video_does_not_crash_and_still_matches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Low contrast scene: std around 3-5 (< 8 threshold) after 9x8 downscale.
            gradient = np.linspace(115, 130, 160, dtype=np.uint8)
            frames = []
            for t in range(12):
                img = np.full((120, 160, 3), 120, dtype=np.uint8)
                img[:, :, 0] = np.roll(gradient, t * 4)[None, :]
                img[:, :, 1] = np.roll(gradient, t * 2)[None, :]
                img[:, :, 2] = np.roll(gradient, t * 3)[None, :]
                frames.append(img)
            p1, p2 = root / "low_a.mp4", root / "low_b.mp4"
            _write_video(p1, frames)
            _write_video(p2, frames)
            fp1 = fingerprint_video(p1)
            fp2 = fingerprint_video(p2)
            self.assertTrue(fp1["low_contrast_audit"])
            self.assertGreaterEqual(len({s[0] for s in fp1["signatures"]}), 2)
            videos = {
                "test:low_a": {"video_id": "low_a", "sha256": "aaa", **fp1},
                "validation:low_b": {"video_id": "low_b", "sha256": "bbb", **fp2},
            }
            groups, audit = group_clips(videos, {})
            self.assertEqual(groups["test:low_a"], groups["validation:low_b"])

    def test_flat_video_does_not_crash_and_avoids_false_positive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dark = [np.full((120, 160, 3), 10, dtype=np.uint8) for _ in range(8)]
            bright = [np.full((120, 160, 3), 240, dtype=np.uint8) for _ in range(8)]
            p1, p2 = root / "flat_dark.mp4", root / "flat_bright.mp4"
            _write_video(p1, dark)
            _write_video(p2, bright)
            fp1 = fingerprint_video(p1)
            fp2 = fingerprint_video(p2)
            self.assertTrue(fp1["low_contrast_audit"])
            self.assertTrue(fp2["low_contrast_audit"])
            self.assertEqual(fp1["signatures"], [])
            videos = {
                "test:flat_dark": {"video_id": "flat_dark", "sha256": "aaa", **fp1},
                "validation:flat_bright": {"video_id": "flat_bright", "sha256": "bbb", **fp2},
            }
            groups, _ = group_clips(videos, {})
            self.assertNotEqual(groups["test:flat_dark"], groups["validation:flat_bright"])

    def test_center_crop_duplicate_matches_and_cross_source_skips_auto_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            x = np.linspace(0, 255, 160, dtype=np.uint8)
            full_frames, cropped_frames = [], []
            for t in range(12):
                img = np.zeros((120, 160, 3), dtype=np.uint8)
                img[:, :, 0] = np.roll(x, t * 5)[None, :]
                img[:, :, 1] = np.roll(x[::-1], t * 3)[None, :]
                img[25:95, 35 + t * 3:75 + t * 3, 2] = 220
                full_frames.append(img)
                cropped_frames.append(img[round(120 * 0.15):round(120 * 0.85),
                                          round(160 * 0.15):round(160 * 0.85)])
            p_full, p_crop = root / "captured_0001.mp4", root / "captured_0002.mp4"
            _write_video(p_full, full_frames)
            _write_video(p_crop, cropped_frames)
            fp_full = fingerprint_video(p_full)
            fp_crop = fingerprint_video(p_crop)
            # Same source prefix -> auto-grouped via full-frame vs center-crop 256-bit dHash
            same_source = {
                "test:captured_0001": {"video_id": "captured_0001", "sha256": "aaa", **fp_full},
                "validation:captured_0002": {"video_id": "captured_0002", "sha256": "bbb", **fp_crop},
            }
            groups, audit = group_clips(same_source, {})
            self.assertEqual(groups["test:captured_0001"], groups["validation:captured_0002"])
            self.assertEqual(audit[0]["decision"], "grouped_automatically")

            # Different source prefixes -> logged for audit as skipped_cross_source, not auto-chained
            cross_source = {
                "test:captured_0001": {"video_id": "captured_0001", "sha256": "aaa", **fp_full},
                "validation:simulation_0098": {"video_id": "simulation_0098", "sha256": "bbb", **fp_crop},
            }
            groups_x, audit_x = group_clips(cross_source, {})
            self.assertNotEqual(groups_x["test:captured_0001"], groups_x["validation:simulation_0098"])
            self.assertEqual(audit_x[0]["decision"], "skipped_cross_source")


if __name__ == "__main__":
    unittest.main()
