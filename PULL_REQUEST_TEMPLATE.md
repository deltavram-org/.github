## Summary
<!-- Briefly describe what changed and why. -->

## Type of Change
- [ ] Feature (`feat`)
- [ ] Bug fix (`fix`)
- [ ] Performance / Kernel / Streaming (`perf`)
- [ ] CI / Build / Packaging (`ci` / `chore`)
- [ ] Documentation (`docs`)

## Verification
- [ ] `ruff check` passes cleanly
- [ ] CPU-safe `pytest -v` passes (`CUDA_VISIBLE_DEVICES="" pytest -v`)
- [ ] Local CUDA GPU test suite passes *(required when touching kernels, ring buffer, CUDA streams, or `subbit-runtime` paths; check N/A if docs/CI-only)*
- [ ] Wheel builds cleanly (`python -m build --wheel`)

## Breaking Changes / Cross-Repo Impact
<!-- Note any version pins, schema changes (Delta/JSONL/pipeline.yaml), or downstream impacts across deltavram / subbit-runtime / subbit-databricks. -->
