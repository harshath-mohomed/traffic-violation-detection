"""Detectors return a list of (x1, y1, x2, y2, score, label) in frame pixels."""
import cv2
import numpy as np

# COCO class ids we can use
ALL_CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
DEFAULT_CLASSES = ("car", "motorcycle", "bus", "truck")


def select_ids(classes):
    """COCO ids for the requested vehicle classes, plus 'person' (needed for privacy blurring)."""
    unknown = set(classes) - set(ALL_CLASSES.values())
    if unknown:
        raise ValueError(f"unknown class(es): {sorted(unknown)}; choose from {sorted(ALL_CLASSES.values())}")
    return {i: n for i, n in ALL_CLASSES.items() if n in classes or n == "person"}


class YoloOnnx:
    """YOLOv8 ONNX model on CPU, run with ONNX Runtime (backend="ort") or OpenVINO
    (backend="openvino", device "CPU" or "GPU" for the Intel integrated graphics).
    Returns the requested vehicle classes plus people (label "person"), which are only
    used for privacy blurring and never tracked."""

    def __init__(self, path, size=416, conf=0.4, iou=0.5, threads=4, classes=DEFAULT_CLASSES,
                 backend="ort", device="CPU"):
        self.backend = backend
        if backend == "ort":
            import onnxruntime as ort

            so = ort.SessionOptions()
            so.intra_op_num_threads = threads
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
            inp = self.sess.get_inputs()[0]
            self.name = inp.name
            shp = inp.shape
        elif backend == "openvino":
            import openvino as ov

            core = ov.Core()
            model = core.read_model(path)
            try:
                shp = list(model.input(0).shape)
            except Exception:  # dynamic shape
                shp = [1, 3, None, None]
            self.cm = core.compile_model(model, device, {"PERFORMANCE_HINT": "LATENCY"})
        else:
            raise ValueError("backend must be 'ort' or 'openvino'")
        h, w = shp[2], shp[3]
        # static export -> use the model's size, dynamic export -> use --size
        self.size = (int(w), int(h)) if isinstance(h, int) and isinstance(w, int) else (size, size)
        self.conf, self.iou = conf, iou
        self.ids = select_ids(classes)

    def _infer(self, blob):
        if self.backend == "ort":
            return self.sess.run(None, {self.name: blob})[0]
        return next(iter(self.cm(blob).values()))

    def _letterbox(self, img):
        h, w = img.shape[:2]
        tw, th = self.size
        r = min(tw / w, th / h)
        nw, nh = int(round(w * r)), int(round(h * r))
        canvas = np.full((th, tw, 3), 114, np.uint8)
        px, py = (tw - nw) // 2, (th - nh) // 2
        canvas[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh))
        return canvas, r, px, py

    def detect(self, frame):
        img, r, px, py = self._letterbox(frame)
        blob = cv2.dnn.blobFromImage(img, 1 / 255.0, swapRB=True)
        out = self._infer(blob)[0].T  # (N, 4 + classes)
        scores = out[:, 4:]
        cls = scores.argmax(1)
        conf = scores.max(1)
        keep = np.isin(cls, list(self.ids)) & (conf > self.conf)
        if not keep.any():
            return []
        b, conf, cls = out[keep, :4], conf[keep], cls[keep]
        x = (b[:, 0] - b[:, 2] / 2 - px) / r
        y = (b[:, 1] - b[:, 3] / 2 - py) / r
        w, h = b[:, 2] / r, b[:, 3] / r
        idx = cv2.dnn.NMSBoxes(np.stack([x, y, w, h], 1).tolist(), conf.tolist(), self.conf, self.iou)
        dets = []
        for i in np.array(idx).flatten():
            dets.append((float(x[i]), float(y[i]), float(x[i] + w[i]), float(y[i] + h[i]),
                         float(conf[i]), self.ids[int(cls[i])]))
        return dets


class MotionDetector:
    """Background subtraction. Not a real detector: lets you test the pipeline
    (tracking, rules, evidence) on simple videos before you have an ONNX model."""

    def __init__(self, min_area=400):
        self.bg = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=40, detectShadows=False)
        self.min_area = min_area

    def detect(self, frame):
        mask = self.bg.apply(frame)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.dilate(mask, np.ones((7, 7), np.uint8), iterations=2)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets = []
        for c in cnts:
            if cv2.contourArea(c) >= self.min_area:
                x, y, w, h = cv2.boundingRect(c)
                dets.append((x, y, x + w, y + h, 1.0, "car"))
        return dets
