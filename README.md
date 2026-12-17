# Traffic Light Violation Detection (CPU-only prototype)

Detects vehicles that cross a stop line while the signal is red, saves a short evidence clip, and keeps a tamper-evident audit log. Runs on CPU with ONNX Runtime. No PyTorch on your PC.

Prototype only. Use public or staged video. Do not record real people or plates without permission. See the design and privacy document before any real deployment.

## Setup

    pip install -r requirements.txt

## Get the model (once, in Google Colab, which has PyTorch)

    !pip install ultralytics
    from ultralytics import YOLO
    YOLO("yolov8n.pt").export(format="onnx", imgsz=416, simplify=True)

Download `yolov8n.onnx` into this folder.

## Try it without a model first

    python tools/make_demo_video.py demo.mp4
    python run.py --source demo.mp4 --detector motion --cycle 4,4 --line 0,300,640,300 --headless

Expected: 1 violation (the car crossing at about 3 s, while the signal is red).

## Run with YOLOv8n

    python run.py --source traffic.mp4 --model yolov8n.onnx --cycle 10,10
    python run.py --source 0 --model yolov8n.onnx        # laptop camera

With no `--line`, click two points on the first frame, then press Enter. Draw the line left to right. Traffic moving down the screen is checked by default; add `--flip` for traffic moving up. With no `--cycle`, press space to toggle red and green.

## Options

- `--classes car,bus,bicycle` chooses which vehicle classes are checked (default: car, motorcycle, bus, truck; also: bicycle).
- People are detected and pixelated in the display and in every saved clip, before anything is written to disk. `--no-blur` turns this off for debugging only. The whole person box is blurred, not just the face, and a person is kept blurred for 3 frames if the detector misses them. Detection can still miss people, so treat this as risk reduction, not a guarantee.

## Speed options

- `--backend openvino` runs the same ONNX model with Intel OpenVINO (`pip install openvino`). Add `--device GPU` to try the integrated graphics.
- `--skip 2` runs the detector on every 2nd frame (boxes lag a little, and the red-light check runs only on fresh detections). Keep it at 2 or 3, because people can move out of their blur box between detections.
- Benchmark on your own video and paste the table below:

      python tools/benchmark.py --video traffic.mp4 --models yolov8n_320.onnx yolov8n.onnx yolov8n_640.onnx --backends ort openvino

  Export one model per size in Colab (`imgsz=320`, `416`, `640`) and rename the files.

## Benchmark results

(paste your table here, with your CPU model)

## Output (in `output/`)

- `evidence/*.mp4` and `*.jpg`: 3 seconds before and 2 seconds after each violation. Nothing else is saved.
- `audit.jsonl`: hash-chained log. Check it with `AuditLog.verify("output/audit.jsonl")`.
- Evidence older than `--retention-hours` (default 72) is deleted at start-up.

## Tests

    pip install -r requirements-dev.txt
    python -m pytest tests

## Next steps

1. Measure FPS and accuracy (see above), then try INT8 quantisation.
2. Plate detector plus RapidOCR, and a salted-hash watchlist with fake plates.
3. Review screen where an officer confirms or rejects each violation.
