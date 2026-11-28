"""Command-line entry points."""
from __future__ import annotations

import argparse
from collections import Counter


def inspect_main() -> None:
    from edgeai.frontend.onnx_loader import load_onnx

    p = argparse.ArgumentParser(description="Inspect an ONNX model as EdgeAI IR")
    p.add_argument("model")
    p.add_argument("--summary-only", action="store_true")
    args = p.parse_args()

    g = load_onnx(args.model)
    ops = Counter(n.op_type for n in g.nodes)
    print(f"{g.name}: {len(g.nodes)} nodes, {len(g.tensors)} tensors")
    for op, count in ops.most_common():
        print(f"  {op:<24}{count}")
    if not args.summary_only:
        print()
        print(g.summary())
