"""Makes a synthetic 640x480 video: car 1 crosses the stop line at ~3 s (red),
car 2 crosses at ~6 s (green). Use it to test the pipeline without a model."""
import sys

import cv2
import numpy as np

out = sys.argv[1] if len(sys.argv) > 1 else "demo.mp4"
w, h, fps = 640, 480, 25
vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
for i in range(220):
    img = np.full((h, w, 3), 90, np.uint8)
    cv2.rectangle(img, (200, 0), (440, h), (60, 60, 60), -1)   # road
    for start in (30, 110):                                     # car start frames
        if i >= start:
            bottom = 80 + 5 * (i - start)
            if bottom - 40 < h:
                cv2.rectangle(img, (290, bottom - 40), (350, bottom), (40, 90, 220), -1)
    vw.write(img)
vw.release()
print("wrote", out)
