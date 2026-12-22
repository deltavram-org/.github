# deltavram-org

**Zero-JVM Delta Lake to GPU VRAM streaming, sub-1-bit Triton inference kernels, and Databricks Lakehouse telemetry.**

We build hardware-verified data-to-silicon pipelines that eliminate JVM and serialization bottlenecks between Delta Lake storage and CUDA GPUs.

---

## Repositories

| Repository | Purpose | Core Stack |
|---|---|---|
| [**`deltavram`**](https://github.com/deltavram-org/deltavram) | Zero-JVM Delta Lake -> GPU VRAM streaming engine, Change Data Feed (`load_cdf`) + atomic `MERGE`, and PyTorch/DLPack DataLoader with DDP sharding & OOM guard | Rust `deltalake`, Apache Arrow, PyTorch CUDA, DLPack |
| [**`subbit-runtime`**](https://github.com/deltavram-org/subbit-runtime) | Sub-1-bit LLM weight compression (`FactorizedBinaryLinear`, SVD/LittleBit/NanoQuant) and fused OpenAI Triton GPU inference kernels | PyTorch, OpenAI Triton, CUDA |
| [**`subbit-databricks`**](https://github.com/deltavram-org/subbit-databricks) | Azure Databricks Auto Loader Medallion ETL, Databricks Asset Bundles (DAB) deployment, and PySpark `mapInArrow` reference baselines | Azure Databricks, PySpark, Delta Lake, DAB |

---

## End-to-End Architecture

```text
Delta Lake (Parquet / CDF / Deletion Vectors)
        │
        ▼  deltavram (Rust deltalake + Arrow prefetch + pinned K-slot VRAM ring buffer)
GPU VRAM (Zero-copy DLPack tensors, overlapped copy_stream + compute_stream)
        │
        ▼  subbit-runtime (Fused Triton sub-1-bit inference / PyTorch training)
NVML Energy & Throughput JSONL Telemetry + Atomic Delta MERGE Sink
        │
        ▼  subbit-databricks (Auto Loader Bronze -> Silver -> Gold Lakehouse)
```

---

## Hardware-Verified Benchmarks (RTX 3050, 4 GB VRAM)

Measured via `deltavram/benchmarks/bench_viability.py` on 50,000 rows x 512-d FP32 (`102.4 MB`) -> FP16 MLP (`512 -> 1024 -> 128`):

| Pipeline | Wall Time | Throughput | Speedup vs. Naive |
|---|---:|---:|---:|
| **`deltavram` (Warm Reusable Ring)** | **170.43 ms** | **293,377 rows/s** | **1.64x** |
| Naive `deltalake` + PyTorch sync | 278.75 ms | 179,372 rows/s | 1.00x |
| PySpark `mapInArrow` (Warm) | 1,120.31 ms | 44,630 rows/s | 6.57x slower than `deltavram` |
| PySpark `mapInArrow` (Cold + JVM) | 27,348.97 ms | 1,828 rows/s | 160.47x slower than `deltavram` |

- **Incremental CDF + Atomic `MERGE`:** `1.94x` faster than full-table rescoring (`250.14 ms` vs. `485.16 ms`) on 1,000 inserts + 200 updates.
- **Constant VRAM Footprint:** `1.05 MB` peak VRAM allocated across 10,000 rows in `DeltaVRAMLoader`.
