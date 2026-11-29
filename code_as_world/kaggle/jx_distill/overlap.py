"""Group exact and candidate near-duplicate video clips before splitting."""
from collections import defaultdict
from itertools import combinations

import cv2
import numpy as np

from .common import clip_id


def _extract_signatures(frames, min_std):
    signatures = []
    for index, image in frames:
        h, w = image.shape[:2]
        views = [image]
        for dx, dy in ((0.15, 0.15), (0, 0), (0.30, 0), (0, 0.30), (0.30, 0.30)):
            views.append(image[round(h * dy):round(h * (dy + 0.70)),
                               round(w * dx):round(w * (dx + 0.70))])
        for view in views:
            gray = cv2.resize(cv2.cvtColor(view, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
            if float(gray.std()) < min_std:
                continue
            binary = np.packbits(gray[:, 1:] > gray[:, :-1])
            mean = cv2.mean(view)[:3]
            signatures.append((int(index), int.from_bytes(binary.tobytes(), "big"), mean))
    return signatures


def fingerprint_video(path):
    cap = cv2.VideoCapture(str(path))
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not count or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Cannot probe {path}")
        targets = np.unique(np.linspace(0, count - 1, min(count, 16)).round().astype(int)).tolist()
        frames = []
        for index in targets:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, image = cap.read()
            if ok and image is not None:
                frames.append((int(index), image))
        if len(frames) < 2:
            # Fallback to sequential decode when container frame count or random seek is unreliable.
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            decoded = []
            while True:
                ok, image = cap.read()
                if not ok or image is None:
                    break
                decoded.append(image)
            if len(decoded) < 2:
                raise ValueError(f"Cannot decode at least 2 frames in {path}")
            count = len(decoded)
            sample_indices = np.unique(np.linspace(0, count - 1, min(count, 16)).round().astype(int)).tolist()
            frames = [(int(index), decoded[index]) for index in sample_indices]
        signatures = _extract_signatures(frames, min_std=8.0)
        low_contrast = False
        if len({entry[0] for entry in signatures}) < 2:
            low_contrast = True
            signatures = _extract_signatures(frames, min_std=1.5)
        return {"duration": count / fps, "signatures": signatures, "low_contrast_audit": low_contrast}
    finally:
        cap.release()


def visual_matches(videos):
    # Search four independent hash bands, then demand two ordered frame matches.
    index = defaultdict(list)
    matches = defaultdict(set)
    for name, entry in sorted(videos.items()):
        for frame, signature, mean in entry["signatures"]:
            bands = [(shift, (signature >> shift) & 65535) for shift in range(0, 64, 16)]
            for band in bands:
                for other, old_frame, old_signature, old_mean in index[band]:
                    if other == name or (frame, old_frame) in matches.get((name, other), ()):
                        continue
                    if ((signature ^ old_signature).bit_count() <= 7
                            and max(abs(a - b) for a, b in zip(mean, old_mean)) <= 22):
                        matches[name, other].add((frame, old_frame))
                index[band].append((name, frame, signature, mean))
    for (name, other), frames in sorted(matches.items()):
        if any(a < c and b < d for a, b in frames for c, d in frames):
            yield name, other, sorted(frames)


def group_clips(videos, reviews):
    parents = {name: name for name in videos}

    def root(name):
        while parents[name] != name:
            name = parents[name]
        return name

    def connect(a, b):
        a, b = sorted((root(a), root(b)))
        parents[b] = a

    evidence = {}
    for a, b in combinations(sorted(videos), 2):
        a_meta, b_meta = videos[a], videos[b]
        reasons = []
        if clip_id(a_meta["video_id"]) == clip_id(b_meta["video_id"]):
            reasons.append("normalized_video_id")
        if a_meta["sha256"] == b_meta["sha256"]:
            reasons.append("video_sha256")
        if reasons:
            evidence[a, b] = {"reasons": reasons, "frame_matches": []}
    for a, b, matches in visual_matches(videos):
        entry = evidence.setdefault((b, a), {"reasons": [], "frame_matches": []})
        entry["reasons"].append("perceptual_frames")
        entry["frame_matches"] = matches
    for pair, decision in reviews.items():
        if decision == "distinct" and (pair not in evidence or evidence[pair]["reasons"] != ["perceptual_frames"]):
            raise ValueError(f"Can only mark a fingerprint-only candidate distinct: {pair}")
        if decision == "same":
            evidence.setdefault(pair, {"reasons": [], "frame_matches": []})["reasons"].append("manual_match")
    audit = []
    for (a, b), entry in sorted(evidence.items()):
        decision = reviews.get((a, b), "grouped_automatically")
        if decision != "distinct":
            connect(a, b)
        audit.append({"a": a, "b": b, "decision": decision, **entry})
    return {name: root(name) for name in videos}, audit
