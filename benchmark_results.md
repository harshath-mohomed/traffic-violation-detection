| Model | Input | Backend | Detect ms/frame | FPS skip=1 | FPS skip=2 | FPS skip=3 |
|---|---|---|---|---|---|---|
| yolov8n.onnx | 416x416 | ort | 38.7 | 20.0 | 29.4 | 38.1 |
| yolov8n.onnx | 416x416 | openvino/CPU | 55.3 | 19.9 | 35.8 | 39.2 |
