# EdgeAI Compiler

Hardware-aware neural network compilation, optimization and embedded inference framework.

C++17 core with a Python toolchain for ONNX ingestion, graph optimization, quantization and
benchmarking across x86 (AVX2), ARM64 (NEON) and NVIDIA GPU (CUDA / TensorRT).

## Build

```bash
# Core compiler + scalar CPU backend + tests (no GPU required)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure

# Optional backends
cmake -S . -B build -DEDGEAI_ENABLE_AVX2=ON -DEDGEAI_ENABLE_OPENMP=ON
cmake -S . -B build -DEDGEAI_ENABLE_CUDA=ON -DEDGEAI_ENABLE_TENSORRT=ON
cmake -S . -B build-arm -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/aarch64-linux-gnu.cmake
```

## Python tooling

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest tests/numerical
edgeai-inspect path/to/model.onnx
```

## Repository layout

| Directory | Purpose |
|---|---|
| `frontend/` | ONNX parsing, graph building, shape inference, operator registry |
| `compiler/` | Custom IR, graph analysis and optimization passes, memory planner |
| `runtime/` | Tensors, memory arenas, scheduler, execution engine |
| `backends/` | CPU (scalar / AVX2 / NEON), CUDA, TensorRT |
| `quantization/` | FP16, INT8, calibration, fixed-point, pruning |
| `kernels/` | GEMM, convolution, activation, tensor ops |
| `profiling/` | Latency, memory, throughput, hardware counters |
| `automotive/` | YOLO perception pipeline and benchmarking |
| `benchmarks/` | Controlled CPU / GPU / memory / quantization / cross-platform experiments |
| `tests/` | Unit, integration, numerical and regression tests |
| `python/edgeai/` | Python package: ONNX frontend, quantization, benchmarking utilities |
| `configs/`, `scripts/`, `docs/` | Experiment configs, helper scripts, documentation |

## Roadmap

| Phase | Focus | Status |
|---|---|---|
| 1 | ONNX frontend, graph, IR, topological sort | Scaffolded |
| 2 | Constant folding, DNE, CSE, fusion, memory planner | Interfaces in place |
| 3 | Cache-blocked / AVX2 / OpenMP CPU kernels | Naive + blocked GEMM in place |
| 4 | FP16, INT8 PTQ/QAT, fixed-point, pruning | Affine quant helpers in place |
| 5 | CUDA, TensorRT, ARM NEON | Build options in place |
| 6 | YOLO perception benchmark, MLflow | Pending |

Benchmark numbers are generated from real experiments only; see `docs/benchmarks/`.
