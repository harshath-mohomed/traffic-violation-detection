"""Measure speed on your own video and print a markdown table for the README.

  python tools/benchmark.py --video traffic.mp4 --models yolov8n.onnx
  python tools/benchmark.py --video traffic.mp4 --models yolov8n_320.onnx yolov8n.onnx yolov8n_640.onnx \\
         --backends ort openvino --skip 1 2 3

Export one model per input size in Colab (imgsz=320, 416, 640). Frames are loaded into memory
first, so disk and video decoding are not counted. "FPS" = whole pipeline: detect (every Nth frame),
track, rule, blur.
"""
import argparse
import os
import sys
import time

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tvd.detector import YoloOnnx  # noqa: E402
from tvd.privacy import blur_regions  # noqa: E402
from tvd.rules import RedLightRule  # noqa: E402
from tvd.tracker import IouTracker  # noqa: E402


def load_frames(path, n):
    cap, frames = cv2.VideoCapture(path), []
    while len(frames) < n:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        sys.exit("could not read frames from " + path)
    return frames


def run_pipeline(det, frames, skip):
    h, w = frames[0].shape[:2]
    tracker, rule = IouTracker(), RedLightRule((0, h // 2), (w, h // 2))
    people = []
    t0 = time.perf_counter()
    for i, f in enumerate(frames):
        if i % skip == 0:
            dets = det.detect(f)
            people = [d[:4] for d in dets if d[5] == "person"]
            rule.check(tracker.update([d for d in dets if d[5] != "person"]), True)
        blur_regions(f.copy(), people)
    return len(frames) / (time.perf_counter() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--backends", nargs="+", default=["ort"], choices=["ort", "openvino"])
    ap.add_argument("--device", default="CPU")
    ap.add_argument("--skip", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--save", default="benchmark_results.md")
    a = ap.parse_args()

    frames = load_frames(a.video, a.frames)
    rows = []
    for model in a.models:
        for backend in a.backends:
            try:
                det = YoloOnnx(model, backend=backend, device=a.device)
            except Exception as e:  # e.g. openvino not installed
                print(f"skip {model} [{backend}]: {e}")
                continue
            for f in frames[:a.warmup]:
                det.detect(f)
            t0 = time.perf_counter()
            for f in frames:
                det.detect(f)
            ms = (time.perf_counter() - t0) / len(frames) * 1000
            fps = [run_pipeline(det, [f.copy() for f in frames], k) for k in a.skip]
            size = f"{det.size[0]}x{det.size[1]}"
            rows.append((os.path.basename(model), size, backend + ("/" + a.device if backend == "openvino" else ""), ms, fps))
            print(f"done {model} [{backend}]")

    head = "| Model | Input | Backend | Detect ms/frame | " + " | ".join(f"FPS skip={k}" for k in a.skip) + " |\n"
    head += "|---|---|---|---|" + "---|" * len(a.skip) + "\n"
    body = "".join(f"| {m} | {s} | {b} | {ms:.1f} | " + " | ".join(f"{v:.1f}" for v in fps) + " |\n"
                   for m, s, b, ms, fps in rows)
    table = head + body
    print("\n" + table)
    open(a.save, "w").write(table)
    print("saved to", a.save)


if __name__ == "__main__":
    main()
