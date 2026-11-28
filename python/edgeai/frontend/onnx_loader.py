"""Load an ONNX model into the Python IR."""
from __future__ import annotations

import onnx
from onnx import helper, shape_inference

from edgeai.frontend.ir import Graph, Node, TensorInfo

_DTYPES = {
    onnx.TensorProto.FLOAT: "FP32",
    onnx.TensorProto.FLOAT16: "FP16",
    onnx.TensorProto.INT8: "INT8",
    onnx.TensorProto.UINT8: "UINT8",
    onnx.TensorProto.INT32: "INT32",
    onnx.TensorProto.INT64: "INT64",
    onnx.TensorProto.BOOL: "BOOL",
}


def _shape(vi) -> list[int]:
    dims = vi.type.tensor_type.shape.dim
    return [d.dim_value if d.HasField("dim_value") else -1 for d in dims]


def load_onnx(path: str, infer_shapes: bool = True) -> Graph:
    model = onnx.load(path)
    if infer_shapes:
        model = shape_inference.infer_shapes(model)
    g = model.graph
    graph = Graph(name=g.name or "graph")

    for init in g.initializer:
        graph.tensors[init.name] = TensorInfo(
            init.name, list(init.dims), _DTYPES.get(init.data_type, "UNKNOWN"), True
        )
    init_names = set(graph.tensors)

    for vi in list(g.input) + list(g.value_info) + list(g.output):
        if vi.name in init_names:
            continue
        graph.tensors[vi.name] = TensorInfo(
            vi.name, _shape(vi), _DTYPES.get(vi.type.tensor_type.elem_type, "UNKNOWN")
        )

    graph.inputs = [i.name for i in g.input if i.name not in init_names]
    graph.outputs = [o.name for o in g.output]
    for i, n in enumerate(g.node):
        attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        graph.nodes.append(
            Node(n.name or f"{n.op_type}_{i}", n.op_type, list(n.input), list(n.output), attrs)
        )
    return graph
