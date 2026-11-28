# Architecture Overview

```text
ONNX model
   -> frontend/   (onnx_parser, graph_builder, shape_inference, operator_registry)
   -> compiler/ir (Graph, Node, TensorInfo)
   -> compiler/   passes via PassManager
        constant_folding, dead_node_elimination, operator_fusion,
        layout_optimizer, memory_planner
   -> quantization/  (fp16, int8, calibration, fixed_point, pruning)
   -> backends/   (cpu/scalar, cpu/avx2, cpu/neon, cuda, tensorrt)
   -> profiling/ + benchmarks/ -> reports (MLflow)
```

## Design principles

1. Separation of concerns: parsing, optimization, execution and profiling are independent libraries.
2. Hardware abstraction: `compiler/` never links against a backend; backends implement `edgeai::backends::Backend`.
3. Reproducibility: every experiment is driven by a YAML file in `configs/`.
4. Numerical correctness: `backends/cpu/scalar` is the reference; every optimized kernel is tested against it.
5. Performance transparency: every optimization ships with a benchmark.
6. Incremental development: each phase is independently buildable and testable.

## CMake targets

| Target | Depends on |
|---|---|
| `edgeai::compiler` | `edgeai::options` |
| `edgeai::frontend` | `edgeai::compiler` |
| `edgeai::kernels` | `edgeai::options` |
| `edgeai::quantization` | `edgeai::options` |
| `edgeai::backend_cpu` | `edgeai::compiler`, `edgeai::kernels` |
| `edgeai::runtime` | `edgeai::compiler` |
| `edgeai::profiling` | header-only |
