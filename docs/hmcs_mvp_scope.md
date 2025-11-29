# HMCS Sidecar MVP Scope v1

Profile: PyTorch primary with tch-rs interop; transformer LLMs; passive mapping only; local structure learning via Gumbel Softmax on small subgraphs; manifold via autoencoder to 16D with kNN Rips complex; about 5 percent training overhead target with configurable refresh cadence.

Status: Architecture and acceptance criteria for v1. Active Laplacian and manifold regularizers are out of scope for v1 and will be added later as optional loss terms.

1. Objectives
- Map emerging features and relations during training without modifying the loss.
- Maintain under 5 percent average step overhead with a governor.
- Export consistent snapshots of hypergraph, manifold codes, and metrics for offline analysis.
- Keep mapping hooks stable for v2 where active control is added.

2. Scope and Non Scope
In scope:
- Passive activation capture on selected transformer layers and tokens.
- Online feature lens via 16D autoencoder on captured activations.
- kNN graph over latent codes and Rips 1 skeleton with optional 2 simplices.
- Local structure learning on small subgraphs via Gumbel Softmax relaxation.
- Hypergraph store via Rust hmcs_core with PyO3 bindings.
- Snapshots to Parquet and metrics emitters.
- Configurable refresh schedule and overhead governor.
Out of scope for v1:
- Laplacian or manifold regularizers in the training loss.
- LLC based triggers, implicit differentiation, FEEC simplicial manifolds.

3. API Surface v1
Python SDK entry points:
- [sidecar.attach()](python/sidecar/__init__.py:42) Attach to a model and trainer, register hooks, start governor.
- [sidecar.detach()](python/sidecar/__init__.py:73) Remove hooks, flush buffers, close writers.
- [sidecar.configure()](python/sidecar/config.py:18) Load and validate configuration.
- [sidecar.refresh()](python/sidecar/schedule.py:10) Trigger manifold and hypergraph rebuild and snapshot.
- [sidecar.hooks.register_forward_hooks()](python/sidecar/hooks.py:14) Register forward hooks with selection predicates.
- [sidecar.overhead.Governor()](python/sidecar/overhead.py:8) Time and memory budget controller with adaptive sampling.
- [sidecar.buffer.ActivationBuffer()](python/sidecar/buffer.py:12) Ring buffer and Arrow IPC batching.
- [sidecar.manifold.Autoencoder16.train_step()](python/sidecar/manifold/autoencoder.py:36) Online training of feature lens.
- [sidecar.manifold.knn_graph()](python/sidecar/manifold/knn.py:22) Build kNN over codes.
- [sidecar.manifold.rips_build()](python/sidecar/manifold/rips.py:15) Build Rips 1 skeleton plus optional triangles.
- [hmcs_core::discrete::add_causal_hyperedge()](rust/hmcs-core/src/discrete.rs:120) Add a hyperedge to the dynamic graph.
- [hmcs_core::discrete::freeze()](rust/hmcs-core/src/discrete.rs:310) Freeze dynamic graph into CSR snapshot.
- [hmcs_core::discrete::snapshot()](rust/hmcs-core/src/discrete.rs:240) Extract snapshot for Parquet writer.

4. Dataflow and Scheduling
Flow:
- Hooks capture selected activations at configured cadence and sampling rate.
- Activations enter ring buffer, batched to Arrow IPC, and fed to Autoencoder16.
- Latent codes feed kNN builder and Rips skeleton for local topology summaries.
- Gumbel subgraph learner proposes local hyperedges among recent features.
- hmcs_core dynamic graph updated; periodic refresh freezes and snapshots.

Refresh cadence:
- Fixed interval in steps or seconds, configurable.
- Optional early refresh if rolling variance of codes or loss exceeds threshold.
- Governor enforces budget by reducing sampling rate or deferring refresh.

5. Overhead Governor
Goals:
- Maintain moving average overhead under target percent.
- Provide hard cap per step to drop non critical work.
Signals:
- CUDA event timings for forward and backward per step.
- Host wall time for sidecar sections.
- GPU memory watermark before and after sidecar work.
Controls:
- Downsample tokens, layers, and batches.
- Reduce k in kNN, delay Rips triangles, shrink subgraph window.
- Skip refresh if budget would be exceeded.

6. Structure Learning v1
- Input candidates: latent features within a sliding window over recent steps.
- Neighborhood restriction: top K by mutual information approximated via cosine sim in latent space.
- Relaxation: Gumbel Softmax to assign soft weights to candidate hyperedges within small subgraphs.
- Decision: Threshold soft weights to propose edges; compute metadata scores.
- Forward sparsity is preserved because subgraphs are small and local.

7. Manifold v1
- Feature lens: 16D autoencoder trained online with a small learning rate and EMA weights.
- kNN builder: approximate with faiss or sklearn like primitives through Python, or custom CUDA free variant for small N.
- Rips 1 skeleton: edges from kNN; triangles optional controlled by budget.
- Geodesics: approximate by shortest paths on kNN graph.
- Metrics: degree distribution, clustering, path lengths, component counts.

8. Hypergraph Store v1
- hmcs_core implemented in Rust with pyo3.
- Dynamic state: adjacency lists for mutation.
- Frozen state: CSR for fast snapshot and iteration.
- APIs: add, remove limited, freeze, unfreeze, snapshot, iterate edges and nodes.
- Parquet snapshot includes nodes, edges, attributes, time indices, provenance.

9. File and Table Schemas
Parquet datasets:
- features.parquet columns: run_id, step, layer, token_ix, code[16], code_norm, batch_id.
- knn.parquet columns: run_id, step, i, j, dist, k.
- rips_edges.parquet columns: run_id, step, u, v, weight.
- rips_triangles.parquet columns: run_id, step, a, b, c, weight optional.
- hyper_nodes.parquet columns: run_id, node_id, created_step, feature_id, stats json.
- hyper_edges.parquet columns: run_id, edge_id, step, nodes list, weight, score json, method.
- metrics.parquet columns: run_id, step, key, value, tag.

10. Configuration Schema v1
YAML example:
```yaml
run:
  run_id: exp_llm_sidecar_v1
  output_dir: ./sidecar_out
overhead:
  target_percent: 5.0
  hard_cap_ms: 8
  window_steps: 100
hooks:
  layers:
    - pattern: transformer.h.0.mlp
    - pattern: transformer.h.0.attn
    - pattern: transformer.h.11.mlp
  tokens:
    stride: 4
    max_tokens_per_batch: 64
  dtype: float16
buffer:
  max_ram_mb: 512
  arrow_batch_rows: 16384
manifold:
  lens: autoencoder16
  ae_hidden: 1024
  ae_lr: 1e-3
  ae_batch: 2048
  knn_k: 15
  rips_triangles: false
structlearn:
  method: gumbel_softmax
  max_subgraph_nodes: 64
  max_hyperedge_size: 3
  gumbel_tau: 0.5
  threshold: 0.7
schedule:
  refresh_every_steps: 500
  refresh_every_seconds: null
  early_refresh_loss_delta: 0.02
metrics:
  emit_jsonl: true
  emit_prometheus: false
  interval_steps: 50
```
Notes:
- Either steps or seconds refresh can be set; both null disables automatic refresh.
- Governor may skip a refresh if predicted cost exceeds hard cap.

11. Observability
- [sidecar.metrics.emit()](python/sidecar/metrics.py:11) emits JSONL with timestamps, overhead, sampling rates, k, queue sizes.
- Health counters: dropped_batches, skipped_refresh, buffer_utilization, hook_coverage.

12. Example Integration
- Minimal GPT2 small training loop with hooks and refresh calls: [examples/llm_gpt2_sidecar.py](examples/llm_gpt2_sidecar.py)

13. Acceptance Criteria
- Overhead: moving average over 100 steps under 5 percent on A100 for GPT2 small with default config.
- Snapshots: consistent Parquet datasets created at each refresh with non empty tables features, knn, hyper_edges.
- Hooks: enable selection by layer pattern and token stride; demonstrate with at least two distinct layers.
- Structure learning: produce at least N hyperedges per refresh on synthetic causal toy batch, with precision above baseline random by measured hit rate on planted edges.
- Manifold: 16D codes stable across epochs measured by cosine similarity drift under 0.1 over 1k steps at fixed data mix.
- Governor: proves ability to downsample and skip refresh to maintain budget; logs decisions.

14. Risks and Mitigations
- Risk: Gumbel relaxation dense matrices. Mitigation: limit subgraph size and enforce sparsity masks.
- Risk: kNN cost. Mitigation: approximate or amortize across steps with rolling index.
- Risk: Buffer memory pressure. Mitigation: Arrow IPC spill to disk when RAM budget exceeded.

15. Mermaid Overview
```mermaid
flowchart TD
A[Hooks capture] --> B[Activation buffer]
B --> C[Autoencoder codes]
C --> D[kNN builder]
D --> E[Rips skeleton]
C --> F[Gumbel subgraph learner]
F --> G[Hypergraph dynamic]
G --> H[Freeze and snapshot]
H --> I[Parquet datasets]
```

16. Directory Plan
- python package under python/sidecar with submodules hooks buffer manifold structlearn viz snapshots metrics
- rust crate under rust/hmcs-core with discrete module
- examples, docs, configs, bench, tests, cli, packaging

17. V2 Forward Compatibility
- Add Laplacian regularizer and manifold smoothness toggles as off by default in [sidecar.flags.FeatureToggles()](python/sidecar/flags.py:5)
- Add LLC triggers and plastic window scheduling with active control modes
- Optionally adopt ComputableManifold and simplicial meshes in place of Rips skeleton