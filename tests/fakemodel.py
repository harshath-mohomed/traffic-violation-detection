"""Builds a tiny ONNX file with the same output layout as YOLOv8 (1, 84, N) and three known
detections, so the decoding code can be tested without downloading real weights."""
import numpy as np


def build_fake_model(path, size=416, n=3549):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    out = np.zeros((1, 84, n), np.float32)

    def put(i, cx, cy, w, h, cls, score):
        out[0, :4, i] = [cx, cy, w, h]
        out[0, 4 + cls, i] = score

    put(0, 208, 208, 100, 100, 2, 0.9)   # car
    put(1, 100, 100, 40, 80, 0, 0.8)     # person
    put(2, 300, 300, 40, 40, 1, 0.7)     # bicycle
    nodes = [
        helper.make_node("ReduceMean", ["images"], ["m"], axes=[1, 2, 3], keepdims=1),
        helper.make_node("Mul", ["m", "zero"], ["z"]),
        helper.make_node("Reshape", ["z", "shp"], ["z3"]),
        helper.make_node("Add", ["const", "z3"], ["output0"]),
    ]
    inits = [numpy_helper.from_array(out, "const"),
             numpy_helper.from_array(np.array(0.0, np.float32), "zero"),
             numpy_helper.from_array(np.array([1, 1, 1], np.int64), "shp")]
    graph = helper.make_graph(
        nodes, "fake",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, size, size])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 84, n])], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, path)
