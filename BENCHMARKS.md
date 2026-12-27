# RTX 3050 Benchmarks

Measured on **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)**, WSL2 Ubuntu 24.04, Python 3.12.3, PyTorch `2.15.0+cu132`, Triton `3.9.0`.

## 1. Delta Lake to GPU Streaming (`deltavram/benchmarks/bench_viability.py`)
Dataset: 50,000 rows x 512-d FP32 (102.4 MB) | FP16 MLP `512->1024->128` | `batch_size=2048`

| Arm | Wall (ms) | Throughput | Peak VRAM | Speedup vs Warm `deltavram` |
|---|---:|---:|---:|---:|
| `deltavram` (Warm Reusable Ring) | **214.12** | **233,518 rows/s** | 29.75 MB | 1.00x |
| Naive `deltalake` + PyTorch sync | 398.57 | 125,450 rows/s | 17.17 MB | 1.86x slower |
| PySpark `mapInArrow` (Warm) | 1,231.28 | 40,608 rows/s | — | 5.75x slower |
| PySpark `mapInArrow` (Cold + JVM) | 23,430.84 | 2,134 rows/s | — | 109.43x slower |

*Incremental CDF + MERGE (1,000 inserts + 200 updates over 51K rows):* **308.44 ms** vs 553.28 ms full rescore (**1.79x faster**).

## 2. E2E Closed Loop + Medallion ETL (`deltavram/benchmarks/bench_pipeline_e2e.py`)
200K v0 rows (512-d, hidden=2048) + 20K append + 50 NaN/Inf DLQ + 5K MERGE updates -> `gold_deltavram_run_summary` (6 runs).

| Variant | Stage | Rows | DLQ | Rows/s | Peak VRAM | Avg W | Rows/J | Artifact |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `fp16` | train | 199,795 | 0 | 66,945 | 88.75 MB | 18.8 W | 3,553 | 2,056.30 KB |
| `fp16` | score_snapshot | 200,000 | 0 | 20,480 | 33.70 MB | 12.6 W | 1,620 | — |
| `fp16` | score_cdf | 25,000 | 50 | 16,633 | 33.70 MB | 5.1 W | 3,284 | — |
| `subbit` | train | 199,795 | 0 | 88,898 | 237.12 MB | 15.2 W | 5,837 | **33.50 KB (61.38x)** |
| `subbit` | score_snapshot | 200,000 | 0 | 20,516 | 49.59 MB | 11.0 W | 1,859 | — |
| `subbit` | score_cdf | 25,000 | 50 | 15,763 | 49.59 MB | 5.6 W | 2,832 | — |

## 3. Sub-1-Bit Kernels & CausalLM (`subbit-runtime/benchmarks/compare.py`)

| Layer / Model | Method | BPW | VRAM | Latency | Speedup | Watts |
|---|---|---:|---:|---:|---:|---:|
| 8B Attn `4096->4096` | FP16 / `nanoquant` | 16.00 / 0.26 | 32.00 / **0.52 MB** | 0.198 / **0.082 ms** | **2.42x** | 22.5 / 32.4 W |
| 8B MLP `4096->14336` | FP16 / `nanoquant` | 16.00 / 0.17 | 112.00 / **1.16 MB** | 0.659 / **0.145 ms** | **4.56x** | 43.4 / 36.8 W |
| 70B MLP `8192->28672` | FP16 / `nanoquant` | 16.00 / 0.16 | 448.00 / **4.57 MB** | 2.585 / **0.532 ms** | **4.86x** | 48.8 / 47.3 W |

`SubBitForCausalLM` + `LatentKVCache`: **10.25 MB** weights (vs 784 MB FP16, `0.21 BPW`), **1.031 MB** KV cache (vs 8.25 MB), **40.86 ms** TTFT (64 tok), **168.82 tok/s** decode, **15.42 MB** pinned VRAM.
