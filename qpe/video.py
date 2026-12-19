from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def sample(path, n, max_side=768):
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not np.isfinite(fps) or fps <= 0 or total <= 0:
            raise ValueError(f'Cannot recover timing from {path}')
        ids = np.unique(np.linspace(0,total-1,min(total,n)).round().astype(int))
        frames, times = [], []
        for i in ids:
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(i))
            ok, bgr = cap.read()
            if not ok:
                raise ValueError(f'Frame {i} unavailable')
            h,w = bgr.shape[:2]
            scale = min(1.,max_side/max(h,w))
            if scale < 1:
                bgr = cv2.resize(bgr,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
            frames.append(Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)))
            times.append(float(i/fps))
        return frames, times, {'fps':fps,'total_frames':total,'indices':ids.tolist(),'timing':'frame_index / video_fps (CFR assumption)'}
    finally:
        cap.release()
