# deltavram-org

**Zero-JVM Delta Lake to GPU VRAM streaming, sub-1-bit Triton compression, and decoupled Databricks Lakehouse orchestration.**

`deltavram-org` builds a modular three-repository stack for training, compressing, incrementally scoring, and monitoring ML models directly against Delta Lake tables—engineered to run deterministically on both consumer GPUs (4 GB VRAM) and Azure Databricks clusters.

```mermaid
flowchart LR
    DL["Delta Lake Feature Tables<br/>Local · abfss:// · s3:// · Unity Catalog"]
    DV["deltavram (v0.2.0)<br/>Zero-JVM Ring Buffer<br/>DLPack Loader + CLI"]
    SR["subbit-runtime (v0.4.0)<br/>Sub-1-Bit SVD Packing<br/>Fused Split-K Triton Kernels"]
    TEL["JSONL Telemetry<br/>Throughput · VRAM · Wattage<br/>Joules · DLQ Rate"]
    DBX["subbit-databricks (v0.2.0)<br/>Auto Loader Medallion ETL<br/>Decoupled CPU/GPU DAB"]
    GOLD["Gold Analytics Tables<br/>gold_deltavram_run_summary<br/>gold_ptq_pareto · gold_kernel_regressions"]
    OUT["Delta Predictions + DLQ<br/>Atomic MERGE + Lineage<br/>SHA-256 Manifest"]

    DL --> DV
    DV <--> SR
    SR --> TEL
    DV --> TEL
    TEL --> DBX
    DBX --> GOLD
    DV --> OUT
```

---

## Repositories

| Repository | Release | Role |
|---|---|---|
| [**`deltavram`**](https://github.com/deltavram-org/deltavram) | `v0.2.0` | Zero-JVM Delta Lake → VRAM streaming engine (`PinnedVRAMRingBuffer`), PyTorch/DLPack DataLoader (`DeltaVRAMLoader`), and unified `init-config` / `train` / `score` / `status` CLI with SHA-256 manifests, CDF auto-bootstrap, DLQ quarantine, and Deletion Vector / Column Mapping support. |
| [**`subbit-runtime`**](https://github.com/deltavram-org/subbit-runtime) | `v0.4.0` | Sub-1-bit model compression (`FactorizedBinaryLinear`, `LatentKVCache`), CPU-offloaded Hessian PTQ + top-K KL distillation inside 4 GB VRAM, and fused Split-K OpenAI Triton GPU inference kernels with CUDA Graph decode. |
| [**`subbit-databricks`**](https://github.com/deltavram-org/subbit-databricks) | `v0.2.0` | Azure Databricks companion package providing Auto Loader Bronze → Silver → Gold Medallion ETL (`subbit-dbx-etl`), a PySpark `mapInArrow` GPU scoring conduit, and a decoupled CPU/GPU Databricks Asset Bundle (`databricks.yml`). |

---

## Verified Hardware Benchmarks (RTX 3050 Laptop GPU, 4 GB VRAM)

All numbers below are reproducible locally via the benchmark suites included in each repository (WSL2 Ubuntu 24.04, Python 3.12, PySpark 4.1.4, Delta Lake 4.4.1):

- **Zero-JVM Streaming Throughput (`deltavram`):** **293,377 rows/s** warm on 50k × 512-d FP32 (`1.64x` faster than naive `deltalake`, **6.57x** faster than warm PySpark `mapInArrow`, **160.47x** faster than cold PySpark + JVM).
- **Constant-VRAM Incremental Scoring (`deltavram` + `subbit-runtime`):** On a 200,000-row × 512-d closed-loop benchmark, peak scoring VRAM stayed identical across 200k-row snapshots and 25k-row CDF updates (**33.70 MB** FP16 / **49.59 MB** `subbit`). Incremental CDF (`v1..v2`) ran **~5.8x faster** (`1.71 s` vs. `10.16 s`) using **~13.4x less energy** (`8.50 J` vs. `114.27 J`), quarantining 100% of injected NaN/Inf rows (`50/50`) to DLQ.
- **Sub-1-Bit Weight & KV Compression (`subbit-runtime`):** **61.38x** smaller `.safetensors` artifact in the E2E MLP benchmark (`2,056.30 KB` → `33.50 KB`); **0.4472 BPW** (`35.78x` linear compression, `591.82 MB` VRAM) on `Qwen/Qwen2.5-1.5B-Instruct`; **0.2093 BPW** (`76.46x` weight compression, `8.0x` Latent KV compression, `168.8 tok/s` CUDA Graph decode).

---

## Quick Install

Install pinned release wheels directly:

```bash
# Core zero-JVM Delta -> GPU engine & CLI
pip install [https://github.com/deltavram-org/deltavram/releases/download/v0.2.0/deltavram-0.2.0-py3-none-any.whl](https://github.com/deltavram-org/deltavram/releases/download/v0.2.0/deltavram-0.2.0-py3-none-any.whl)

# Sub-1-bit Triton kernels (optional compression backend)
pip install "subbit-runtime @ git+[https://github.com/deltavram-org/subbit-runtime.git@v0.4.0](https://github.com/deltavram-org/subbit-runtime.git@v0.4.0)"

# Databricks Auto Loader Medallion ETL & Asset Bundle companion
pip install [https://github.com/deltavram-org/subbit-databricks/releases/download/v0.2.0/subbit_databricks-0.2.0-py3-none-any.whl](https://github.com/deltavram-org/subbit-databricks/releases/download/v0.2.0/subbit_databricks-0.2.0-py3-none-any.whl)
```

---

## License

All repositories under `deltavram-org` are released under the **MIT License**.
