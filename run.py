"""Traffic light violation detection prototype.

Examples:
  python run.py --source demo.mp4 --detector motion --cycle 4,4 --line 0,300,640,300 --headless
  python run.py --source traffic.mp4 --model yolov8n.onnx --cycle 10,10
  python run.py --source 0 --model yolov8n.onnx          (laptop camera; click the stop line)
Keys: space = toggle red/green (manual mode), q or Esc = quit
"""
import argparse
import os
import sys
import time
from collections import deque

import cv2

from tvd.audit import AuditLog
from tvd.detector import DEFAULT_CLASSES, MotionDetector, YoloOnnx
from tvd.evidence import EvidenceRecorder
from tvd.privacy import blur_regions
from tvd.rules import MockSignal, RedLightRule
from tvd.tracker import IouTracker


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="0", help="video file or camera index")
    p.add_argument("--detector", choices=["yolo", "motion"], default="yolo")
    p.add_argument("--model", default="yolov8n.onnx")
    p.add_argument("--size", type=int, default=416, help="input size for dynamic ONNX models")
    p.add_argument("--backend", choices=["ort", "openvino"], default="ort",
                   help="ort = ONNX Runtime, openvino = Intel OpenVINO (pip install openvino)")
    p.add_argument("--device", default="CPU", help="OpenVINO device: CPU or GPU (integrated graphics)")
    p.add_argument("--skip", type=int, default=1,
                   help="run the detector every Nth frame (2 or 3 is faster; boxes lag, keep it small)")
    p.add_argument("--conf", type=float, default=0.4)
    p.add_argument("--line", help="stop line as x1,y1,x2,y2 (if missing, click it on the first frame)")
    p.add_argument("--classes", default=",".join(DEFAULT_CLASSES),
                   help="vehicle classes to check, e.g. car,bus,bicycle (options: bicycle car motorcycle bus truck)")
    p.add_argument("--no-blur", action="store_true", help="do NOT pixelate people (debugging only)")
    p.add_argument("--flip", action="store_true", help="check traffic moving UP the screen")
    p.add_argument("--cycle", help="mock signal red,green seconds, e.g. 8,8 (if missing: manual with space)")
    p.add_argument("--start-red", action="store_true")
    p.add_argument("--out", default="output")
    p.add_argument("--retention-hours", type=float, default=72)
    p.add_argument("--headless", action="store_true", help="no window (for tests)")
    return p.parse_args()


def pick_line(frame):
    pts = []

    def on_mouse(ev, x, y, flags, _):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 2:
            pts.append((x, y))

    cv2.namedWindow("pick stop line")
    cv2.setMouseCallback("pick stop line", on_mouse)
    while True:
        img = frame.copy()
        for p in pts:
            cv2.circle(img, p, 5, (0, 255, 255), -1)
        if len(pts) == 2:
            cv2.line(img, pts[0], pts[1], (0, 255, 255), 2)
        cv2.putText(img, "Click 2 points | Enter = ok | r = reset", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("pick stop line", img)
        k = cv2.waitKey(30) & 0xFF
        if k in (10, 13) and len(pts) == 2:
            break
        if k == ord("r"):
            pts.clear()
        if k == 27:
            sys.exit(0)
    cv2.destroyWindow("pick stop line")
    return pts[0], pts[1]


def main():
    args = parse_args()
    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    ok, frame = cap.read()
    if not ok:
        sys.exit("Could not read from source: " + args.source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25

    if args.line:
        x1, y1, x2, y2 = map(int, args.line.split(","))
        a, b = (x1, y1), (x2, y2)
    elif args.headless:
        sys.exit("--line is required with --headless")
    else:
        a, b = pick_line(frame)

    detector = (YoloOnnx(args.model, args.size, args.conf, classes=args.classes.split(","),
                        backend=args.backend, device=args.device) if args.detector == "yolo"
                else MotionDetector())
    tracker = IouTracker()
    rule = RedLightRule(a, b, args.flip)
    cycle = tuple(float(v) for v in args.cycle.split(",")) if args.cycle else None
    signal = MockSignal(cycle, args.start_red)

    os.makedirs(args.out, exist_ok=True)
    recorder = EvidenceRecorder(os.path.join(args.out, "evidence"), fps)
    audit = AuditLog(os.path.join(args.out, "audit.jsonl"))
    purged = recorder.purge(args.retention_hours)
    audit.log("start", source=args.source, detector=args.detector, purged_files=purged)

    recent_people = deque(maxlen=3)  # keep blurring a person for a few frames if the detector misses them
    tracks = []
    frame_idx, fps_ema, violations = 0, 0.0, 0
    while ok:
        t0 = time.time()
        t = frame_idx / fps
        red = signal.is_red(t)
        if frame_idx % args.skip == 0:
            dets = detector.detect(frame)
            recent_people.append([d[:4] for d in dets if d[5] == "person"])
            tracks = tracker.update([d for d in dets if d[5] != "person"])
            hits = rule.check(tracks, red)
        else:  # skipped frame: reuse the last boxes (the rule only runs on fresh detections)
            hits = []

        vis = frame.copy()
        if not args.no_blur:
            blur_regions(vis, [b for boxes in recent_people for b in boxes])
        for tr in tracks:
            x1, y1, x2, y2 = map(int, tr.box)
            bad = tr.id in rule.flagged
            col = (0, 0, 255) if bad else (0, 255, 0)
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
            cv2.putText(vis, f"{tr.label} #{tr.id}", (x1, max(15, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
        cv2.line(vis, a, b, (0, 0, 255) if red else (0, 255, 0), 2)
        cv2.putText(vis, f"SIGNAL: {'RED' if red else 'GREEN'}   {fps_ema:.1f} FPS   violations: {violations}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        recorder.push(vis)
        for tr in hits:
            violations += 1
            name = time.strftime("%Y%m%d_%H%M%S") + f"_track{tr.id}"
            clip = recorder.trigger(vis, name)
            audit.log("violation", track=tr.id, label=tr.label, video_time_s=round(t, 2), clip=clip)
            print(f"VIOLATION track #{tr.id} ({tr.label}) at {t:.1f}s -> {clip}")

        if not args.headless:
            cv2.imshow("traffic violation prototype", vis)
            k = cv2.waitKey(1) & 0xFF
            if k in (27, ord("q")):
                break
            if k == 32 and not cycle:
                signal.toggle()

        ok, frame = cap.read()
        frame_idx += 1
        dt = time.time() - t0
        fps_ema = 1 / dt if fps_ema == 0 else 0.9 * fps_ema + 0.1 / max(dt, 1e-6)

    recorder.close()
    audit.log("stop", frames=frame_idx, violations=violations)
    cap.release()
    cv2.destroyAllWindows()
    print(f"Done. {frame_idx} frames, {violations} violation(s). Audit chain valid: "
          f"{AuditLog.verify(os.path.join(args.out, 'audit.jsonl'))}")


if __name__ == "__main__":
    main()
