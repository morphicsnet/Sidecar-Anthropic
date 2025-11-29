# HMCS Sidecar Evaluation and Benchmarking Plan v1

Profile alignment: PyTorch primary with tch-rs interop, transformer LLMs, MVP is passive mapping only, local structure learning via Gumbel Softmax on small subgraphs, manifold via autoencoder to 16D with kNN Rips complex, target 5 percent average step overhead with configurable refresh cadence.

See scope and API references in [docs/hmcs_mvp_scope.md](docs/hmcs_mvp_scope.md) and [docs/api_surface.md](docs/api_surface.md).

1. Goals and pass fail criteria
- Overhead budget
  - PASS: Moving average training step overhead under 5 percent across 1000 measured steps with default config on GPT2 small and GPT2 medium on NVIDIA A100, batch size and sequence length specified below.
  - PASS: 99th percentile overhead under 10 percent in the same runs.
  - PASS: Governor demonstrates at least one budget control action without exceeding hard cap.
- Snapshot correctness
  - PASS: At each refresh, the following Parquet tables are non empty and schema valid: features, knn, rips_edges, hyper_edges, metrics. See schemas in [docs/data_schemas.md](docs/data_schemas.md).
- Structure learning efficacy
  - PASS: On planted causal synthetic batches, precision at 50 on proposed hyperedges exceeds random baseline by at least 3x with statistical significance p less than 0.01 via bootstrap.
- Manifold stability
  - PASS: 16D code drift median cosine distance less than 0.1 over 1000 steps at fixed data mix.
  - PASS: Trustworthiness at k equals 15 of codes relative to activation neighborhoods at least 0.95 on sampled windows.

2. Test matrix
Models
- GPT2 small 124M parameters
- GPT2 medium 355M parameters

Datasets
- OpenWebText for language modeling
- Wikitext 103 as secondary corpus for cross check
- Synthetic planted causal sequences for structure learning validation

Training setup
- Sequence length 1024 tokens
- Batch sizes tuned to GPU memory but held constant across baseline and Sidecar runs per model
- Optimizer AdamW, default PyTorch settings unless otherwise noted
- Mixed precision bf16 or fp16 consistent across conditions

Hardware and software
- GPUs NVIDIA A100 40GB or H100 80GB, CUDA 12.x
- CPU 16 plus cores
- Python 3.10 plus, PyTorch 2.4 plus
- Deterministic flags set where feasible to reduce variance

3. Measurement protocol
3.1 Overhead timing
- Conditions
  1. Baseline no Sidecar instrumentation
  2. Sidecar attached but refresh disabled to measure hook and buffer costs only
  3. Sidecar attached with default config and scheduled refreshes
- Warmup
  - Discard first 200 steps for kernel warmup and caching
- Sampling window
  - Measure next 1200 steps
  - Compute moving averages with window 100 steps and record p50, p90, p99 overhead
- Timing sources
  - CUDA measured per step using torch.cuda.Event start stop and synchronize
  - Host wall clock using time.perf_counter for Sidecar sections
- Overhead computation
  - overhead percent equals (t_sidecar minus t_base) divided by t_base times 100
- Repeat
  - 3 independent runs per condition with different seeds report mean and 95 percent CI

3.2 Governor validation
- Configure [sidecar.overhead.Governor](python/sidecar/overhead.py:8) target_percent equals 5 hard_cap_ms equals 8 window_steps equals 100
- Force a high cost scenario by enabling triangles in Rips and increasing k to 30 for a subset of steps
- Expected
  - Governor reduces token stride or layer subset and can skip at most 1 refresh in every 500 steps while maintaining overhead under target
- Evidence
  - Logs in metrics.jsonl show decisions fields dropped_batches skipped_refresh sampling_stride layer_subset

3.3 Snapshot validation
- At each refresh triggered via [sidecar.refresh()](python/sidecar/schedule.py:10), validate that [sidecar.snapshots.write_parquet()](python/sidecar/snapshots/io.py:9) creates expected partitions and tables
- Validate against schemas in [docs/data_schemas.md](docs/data_schemas.md) using pyarrow schema checks
- Verify monotonic step within run_id and presence of run_id across all tables
- Volume budgets per refresh default
  - features up to 5e6 rows
  - knn up to 5e6 edges
  - rips_edges up to 5e6 edges
  - rips_triangles optional capped at 5e5
  - hyper_nodes and hyper_edges append only sized by new discoveries

3.4 Structure learning efficacy on synthetic planted edges
- Construct synthetic batches where latent codes are engineered to include planted triadic relations among features A C predicts B within local windows
- Run [sidecar.structlearn.GumbelHyperedgeLearner.fit()](python/sidecar/structlearn/gumbel.py:28) on sliding windows
- Compare to random edge proposals with identical size distribution
- Metrics
  - Precision at 10 and at 50
  - Average score gap between positive and negative
  - AUC versus threshold
- Statistical test
  - Bootstrap 10k resamples compute confidence intervals require lower bound above random baseline times 3 for PASS

3.5 Manifold metrics
- Trustworthiness and continuity between activation space and code space using k equals 15 and equals 30
- Code drift
  - Pair activation windows 1000 steps apart for matched token and layer selection
  - Compute median cosine distance between codes
- Geodesic estimates
  - Compute shortest path distances on kNN graph via [sidecar.manifold.metrics.compute_geodesics()](python/sidecar/manifold/metrics.py:12)
  - Report distribution summary and stability across refreshes

4. Config grid for overhead sweeps
Base default
- knn_k equals 15
- rips_triangles equals false
- token stride equals 4
- max_tokens_per_batch equals 64
- refresh_every_steps equals 500

Sweeps
- refresh_every_steps in 100 250 500 1000
- token stride in 1 2 4 8
- knn_k in 10 15 30
- subgraph size in 32 64
- gumbel_tau in 0.5 1.0
- threshold in 0.7 0.9

5. Automation artifacts
Bench scripts
- [bench/perf_overhead.py](bench/perf_overhead.py)
  - run_baseline(model_cfg)
  - run_sidecar_idle(model_cfg cfg)
  - run_sidecar_active(model_cfg cfg)
  - common measurement harness that uses [sidecar.attach()](python/sidecar/__init__.py:42), [sidecar.refresh()](python/sidecar/schedule.py:10), [sidecar.detach()](python/sidecar/__init__.py:73)
- Output
  - CSV summary with columns run_id model steps mean_overhead p99_overhead refreshes skipped_refresh dropped_batches
  - JSON with full distribution and config

Metrics
- JSONL at run_dir metrics.jsonl via [sidecar.metrics.emit()](python/sidecar/metrics.py:11)
  - Keys overhead_pct buffer_utilization hook_coverage knn_k rips_triangles sampling_stride dropped_batches skipped_refresh

6. Reporting
- Aggregate notebook or script to produce plots for overhead versus refresh cadence and sampling stride
- Produce table mapping acceptance criteria to observed metrics with PASS FAIL flags
- Store reports under out_dir reports with timestamp

7. Reproducibility
- Random seeds fixed for data order model init and Sidecar randomness
- Environment capture
  - CUDA version PyTorch version GPU device properties and driver
- Determinism
  - torch.use_deterministic_algorithms set true when viable note any exceptions

8. Risks triage and mitigation
- Hook interference risk
  - Validate numerically that outputs with and without Sidecar are bitwise equal in eval mode using torch.no_grad
- kNN cost risk
  - If overhead fails target reduce knn_k and amortize builds across refresh windows controlled by Governor
- Gumbel relaxation density risk
  - Enforce strict subgraph size caps and sparsity masks always under memory budget thresholds
- Disk I O saturation
  - Activate Arrow IPC spilling with bounded writer concurrency ensure snapshot flushes outside critical training path

9. Example harness pseudocode

- Baseline
  - Initialize model optimizer data loader
  - For steps
    - record cuda event start
    - loss equals model batch
    - backward step
    - record cuda event end and log step time

- Sidecar active
  - ctx equals [sidecar.attach()](python/sidecar/__init__.py:42)
  - Same loop plus every K steps call [sidecar.refresh(ctx)](python/sidecar/schedule.py:10) guarded by scheduler
  - On exit [sidecar.detach(ctx)](python/sidecar/__init__.py:73)

10. Mermaid overview

```mermaid
flowchart TD
A[Baseline step timing] --> B[Sidecar idle hook timing]
B --> C[Sidecar active overhead timing]
C --> D[Snapshot validation]
C --> E[Structure learning planted edge tests]
C --> F[Manifold stability metrics]
D --> G[Report PASS FAIL]
E --> G
F --> G
```

11. Acceptance criteria checklist
- Overhead meets p50 and p99 thresholds on both models PASS
- Snapshots present and schema valid across at least 3 refreshes PASS
- Structure learning exceeds random baseline by at least 3x precision at 50 PASS
- Manifold code drift stable and trustworthiness above threshold PASS
- Governor actions observed and logged without exceeding hard cap PASS

12. Links
- API surface [docs/api_surface.md](docs/api_surface.md)
- Scope and config example [docs/hmcs_mvp_scope.md](docs/hmcs_mvp_scope.md)