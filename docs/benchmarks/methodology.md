# Benchmark Methodology

Every experiment records: baseline and optimized implementation, identical inputs, identical
hardware, warm-up iterations, repeated measurements, accuracy validation, and statistics
(mean, P50/P90/P95/P99, FPS).

Always document: warm-up count, batch size, input resolution, thread count, precision,
power mode and hardware (`scripts/collect_env.py`).

End-to-end latency (pre + inference + post) is reported separately from model-only latency.
Unsupported precision/backend combinations are recorded as unsupported, never substituted.

| Configuration | Latency | FPS | Peak Memory | mAP |
|---|---:|---:|---:|---:|
| FP32 Baseline | TBD | TBD | TBD | TBD |
| FP32 Optimized | TBD | TBD | TBD | TBD |
| FP16 | TBD | TBD | TBD | TBD |
| INT8 PTQ | TBD | TBD | TBD | TBD |
| INT8 QAT | TBD | TBD | TBD | TBD |
