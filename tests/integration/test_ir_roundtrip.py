"""Build a small ONNX model in memory and load it through the Python frontend."""
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper  # noqa: E402

from edgeai.frontend.onnx_loader import load_onnx  # noqa: E402


def _tiny_model():
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    nodes = [
        helper.make_node("Relu", ["x"], ["r"], name="relu"),
        helper.make_node("Sigmoid", ["r"], ["y"], name="sig"),
    ]
    return helper.make_model(helper.make_graph(nodes, "tiny", [x], [y]))


def test_load_and_toposort(tmp_path):
    path = tmp_path / "tiny.onnx"
    onnx.save(_tiny_model(), path)
    g = load_onnx(str(path))
    assert [n.op_type for n in g.topological_order()] == ["Relu", "Sigmoid"]
    assert g.inputs == ["x"] and g.outputs == ["y"]
