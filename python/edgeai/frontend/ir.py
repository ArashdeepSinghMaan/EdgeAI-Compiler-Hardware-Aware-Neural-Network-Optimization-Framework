"""Python mirror of the C++ IR, used for ONNX import, inspection and visualization."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TensorInfo:
    name: str
    shape: list[int] = field(default_factory=list)
    dtype: str = "UNKNOWN"
    is_constant: bool = False


@dataclass
class Node:
    name: str
    op_type: str
    inputs: list[str]
    outputs: list[str]
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass
class Graph:
    name: str
    nodes: list[Node] = field(default_factory=list)
    tensors: dict[str, TensorInfo] = field(default_factory=dict)
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)

    def topological_order(self) -> list[Node]:
        producer = {o: i for i, n in enumerate(self.nodes) for o in n.outputs}
        indeg = [0] * len(self.nodes)
        succ: dict[int, list[int]] = {i: [] for i in range(len(self.nodes))}
        for i, n in enumerate(self.nodes):
            for t in n.inputs:
                if t in producer:
                    succ[producer[t]].append(i)
                    indeg[i] += 1
        q = deque(i for i, d in enumerate(indeg) if d == 0)
        order = []
        while q:
            i = q.popleft()
            order.append(self.nodes[i])
            for s in succ[i]:
                indeg[s] -= 1
                if indeg[s] == 0:
                    q.append(s)
        if len(order) != len(self.nodes):
            raise ValueError(f"graph '{self.name}' contains a cycle")
        return order

    def summary(self) -> str:
        lines = [f"Graph: {self.name}", f"  inputs : {self.inputs}", f"  outputs: {self.outputs}"]
        for idx, n in enumerate(self.topological_order()):
            lines.append(f"\nNode {idx}: {n.op_type} ({n.name})")
            for t in n.inputs:
                lines.append(f"  Input:  {t}")
            for t in n.outputs:
                info = self.tensors.get(t)
                extra = f"  Shape: {info.shape}  Dtype: {info.dtype}" if info and info.shape else ""
                lines.append(f"  Output: {t}{extra}")
        return "\n".join(lines)
