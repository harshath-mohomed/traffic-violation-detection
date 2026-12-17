import numpy as np
import pytest

pytest.importorskip("onnx")
from tvd.detector import YoloOnnx  # noqa: E402
from fakemodel import build_fake_model  # noqa: E402

BACKENDS = ["ort"]
try:
    import openvino  # noqa: F401
    BACKENDS.append("openvino")
except ImportError:
    pass


@pytest.mark.parametrize("backend", BACKENDS)
def test_decode_maps_boxes_back_to_frame(tmp_path, backend):
    path = str(tmp_path / "fake.onnx")
    build_fake_model(path)
    det = YoloOnnx(path, backend=backend)
    dets = det.detect(np.zeros((480, 640, 3), np.uint8))
    labels = sorted(d[5] for d in dets)
    assert labels == ["car", "person"]          # bicycle is off by default
    car = next(d for d in dets if d[5] == "car")
    # 640x480 frame letterboxed into 416x416: scale 0.65, vertical pad 52
    assert car[:4] == pytest.approx((243.1, 163.1, 396.9, 316.9), abs=2)


def test_bicycle_can_be_enabled(tmp_path):
    path = str(tmp_path / "fake.onnx")
    build_fake_model(path)
    det = YoloOnnx(path, classes=["car", "bicycle"])
    labels = sorted(d[5] for d in det.detect(np.zeros((480, 640, 3), np.uint8)))
    assert labels == ["bicycle", "car", "person"]
