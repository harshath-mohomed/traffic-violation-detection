"""Keeps a short rolling buffer in memory and only writes a clip when a violation happens.
Everything else is thrown away. Old evidence is deleted by purge()."""
import os
import time
from collections import deque

import cv2


class EvidenceRecorder:
    def __init__(self, out_dir, fps, pre_s=3, post_s=2):
        os.makedirs(out_dir, exist_ok=True)
        self.dir, self.fps = out_dir, fps
        self.post = max(1, int(post_s * fps))
        self.buf = deque(maxlen=max(1, int(pre_s * fps)))
        self.active = []

    def push(self, frame):
        for a in list(self.active):
            a["writer"].write(frame)
            a["left"] -= 1
            if a["left"] <= 0:
                a["writer"].release()
                self.active.remove(a)
        self.buf.append(frame.copy())

    def trigger(self, frame, name):
        h, w = frame.shape[:2]
        base = os.path.join(self.dir, name)
        cv2.imwrite(base + ".jpg", frame)
        writer = cv2.VideoWriter(base + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
        for f in self.buf:
            writer.write(f)
        self.active.append({"writer": writer, "left": self.post})
        return base + ".mp4"

    def close(self):
        for a in self.active:
            a["writer"].release()
        self.active.clear()

    def purge(self, max_age_hours):
        """Delete evidence files older than the retention period."""
        cutoff, removed = time.time() - max_age_hours * 3600, 0
        for f in os.listdir(self.dir):
            p = os.path.join(self.dir, f)
            if f.endswith((".jpg", ".mp4")) and os.path.getmtime(p) < cutoff:
                os.remove(p)
                removed += 1
        return removed
