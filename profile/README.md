# deltavram-org

**Zero-JVM Delta Lake to GPU VRAM streaming, sub-1-bit Triton compression, and decoupled Databricks Lakehouse orchestration.**

`deltavram-org` builds a modular three-repository stack for training, compressing, incrementally scoring, and monitoring ML models directly against Delta Lake tables—engineered to run deterministically on both consumer GPUs (4 GB VRAM) and Azure Databricks clusters.

```mermaid
flowchart LR
    DL["Delta Lake Feature Tables<br/>Local · abfss:// · s3:// · Unity Catalog"]
    DV["deltavram (v0.2.2)<br/>Zero-JVM Ring Buffer<br/>DLPack Loader + CLI"]
    SR["subbit-runtime (v0.4.1)<br/>Sub-1-Bit SVD Packing<br/>Fused Split-K Triton Kernels"]
    TEL["JSONL Telemetry<br/>Throughput · VRAM · Wattage<br/>Joules · DLQ Rate"]
    DBX["subbit-databricks (v0.2.1)<br/>Auto Loader Medallion ETL<br/>Azure + Free Serverless DAB"]
    GOLD["Gold Analytics Tables<br/>gold_deltavram_run_summary<br/>gold_ptq_pareto · gold_kernel_regressions"]
    OUT["Delta Predictions + DLQ<br/>Atomic MERGE + Lineage<br/>SHA-256 Manifest"]

    DL --> DV
    DV -. optional model .-> SR
    SR --> TEL
    DV --> TEL
    TEL --> DBX
    DBX --> GOLD
    DV --> OUT
```

---

## Repositories

| Repository | Release | Role | Maturity |
|---|---|---|---|
| [**`deltavram`**](https://github.com/deltavram-org/deltavram) | `v0.2.2` | Zero-JVM Delta Lake → VRAM streaming engine (`PinnedVRAMRingBuffer`), PyTorch/DLPack DataLoader (`DeltaVRAMLoader`), and unified `init-config` / `train` / `score` / `status` CLI with SHA-256 manifests, CDF auto-bootstrap, DLQ quarantine, and Deletion Vector / Column Mapping support. | **Production-ready** (model-agnostic; works with FP16/BF16/NF4 or custom callables) |
| [**`subbit-runtime`**](https://github.com/deltavram-org/subbit-runtime) | `v0.4.1` | Sub-1-bit model compression (`FactorizedBinaryLinear`, `LatentKVCache`), CPU-offloaded Hessian PTQ + top-K KL distillation inside 4 GB VRAM, and fused Split-K OpenAI Triton GPU inference kernels with CUDA Graph decode. | **Experimental R&D** (verified Triton kernels; single-path 0.5B PTQ collapses PPL) |
| [**`subbit-databricks`**](https://github.com/deltavram-org/subbit-databricks) | `v0.2.1` | Databricks companion package providing Auto Loader Bronze → Silver → Gold Medallion ETL (`subbit-dbx-etl`), a PySpark `mapInArrow` GPU scoring conduit, an Azure CPU/GPU bundle (`databricks.yml`), and a Free Edition Serverless bundle (`bundles/free/databricks.yml`). Lists `subbit-runtime` as a package dependency for the Arrow-to-GPU conduit. | **Production-ready** (Medallion ETL verified live in Unity Catalog Serverless) |

---

## Verified Hardware Benchmarks (RTX 3050 Laptop GPU, 4 GB VRAM)

All numbers below are reproducible locally via the benchmark suites included in each repository (WSL2 Ubuntu 24.04, Python 3.12, PySpark 4.1.4, Delta Lake 4.4.1):

- **Zero-JVM Streaming Throughput (`deltavram`):** **293,377 rows/s** warm on 50k × 512-d FP32 (`1.64x` faster than naive `deltalake`, **6.57x** faster than warm PySpark `mapInArrow`, **160.47x** faster than cold PySpark + JVM).
- **Constant-VRAM Incremental Scoring (`deltavram` + `subbit-runtime`):** On a 200,000-row × 512-d closed-loop benchmark, peak scoring VRAM stayed identical across 200k-row snapshots and 25k-row CDF updates (**33.70 MB** FP16 / **49.59 MB** `subbit`). Incremental CDF (`v1..v2`) ran **~5.8x faster** (`1.71 s` vs. `10.16 s`) using **~13.4x less energy** (`8.50 J` vs. `114.27 J`), quarantining 100% of injected NaN/Inf rows (`50/50`) to DLQ.
- **Sub-1-Bit Weight & KV Compression (`subbit-runtime`):** **61.38x** smaller `.safetensors` artifact in the E2E MLP benchmark (`2,056.30 KB` → `33.50 KB`); **0.4472 BPW** (`35.78x` linear compression, `591.82 MB` VRAM) on `Qwen/Qwen2.5-1.5B-Instruct`; **0.2093 BPW** (`76.46x` weight compression, `8.0x` Latent KV compression, `168.8 tok/s` CUDA Graph decode).

---
### Latest Verified Additions (Dec 2026)

- **Out-of-Core Streaming & Parity (`deltavram`):** Streamed **12.29 GB** on a 4 GB RTX 3050 at a flat **73.8 MB** allocated VRAM; `s3://` HTTP 206 range prefetching (`prefetch_batches=3`) achieved **1.78×** throughput and **3.87×** lower time-to-first-batch vs. naive full-table S3 loads. Verified exact 20,000-row numerical & row-ID parity: **FP16 `max_abs_err = 0.00e+00`** (`cosine_sim = 1.00000000`), **FP32 `max_abs_err = 1.55e-06`** (`mean_abs_err = 1.65e-07`, `cosine_sim = 1.00000000`).
- **Kernel Speedup vs. Honest 0.5B PTQ Accuracy (`subbit-runtime`):** Passed **19/19** Triton kernel parity tests with up to **4.91×** decode speedup over FP16 on 70B-sized MLP layers (`8192 -> 28672`). On `Qwen/Qwen2.5-0.5B-Instruct` (WikiText-2 test split), **FP16 = `22.44` PPL** (`960.8 MB`, `31.75 tok/s`), **INT8 = `22.45` PPL** (`612.9 MB`, `6.47 tok/s`), **4-bit NF4 = `25.02` PPL** (`447.0 MB`, `22.03 tok/s`), while unprotected single-path `0.76 BPW` PTQ collapsed to **`468.10` PPL** (`334.7 MB`, `18.50 tok/s`). Use FP16/NF4 for production 0.5B–3B serving; keep `subbit-runtime` for Triton kernel R&D and QAT backends.
- **Unity Catalog Serverless Sync (`subbit-databricks`):** Live Serverless Medallion ETL run populated `workspace.subbit_telemetry` with `gold_kernel_regressions` (36 rows), `gold_deltavram_run_summary` (6 rows), `silver_e2e_decode_benchmarks` (3 rows), and `gold_ptq_pareto` (1 row).

Full tables and telemetry logs: [**`BENCHMARKS.md`**](https://github.com/deltavram-org/.github/blob/main/BENCHMARKS.md)

## Quick Install

```bash
pip install deltavram
pip install subbit-runtime
pip install subbit-databricks
```

---

## License

All repositories under `deltavram-org` are released under the **MIT License**.
