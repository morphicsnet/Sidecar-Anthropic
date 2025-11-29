# HMCS Sidecar Python API Surface v1

Profile alignment: PyTorch primary with tch-rs interop, transformer LLMs, passive mapping only, local structure learning via Gumbel-Softmax on small subgraphs, manifold via autoencoder to 16D with k-NN Rips complex, ~5% overhead with configurable refresh.

This document defines the public Python SDK and Rust FFI surfaces for the v1 Sidecar. Function names link to their intended source locations.

1. Design principles
- Non-intrusive: default install should require zero model code changes beyond a single call to [sidecar.attach()](python/sidecar/__init__.py:42).
- Safety and budget: an explicit governor [sidecar.overhead.Governor()](python/sidecar/overhead.py:8) ensures average overhead under target.
- Stream-first: activations buffered in Arrow IPC via [sidecar.buffer.ActivationBuffer()](python/sidecar/buffer.py:12).
- Stable hooks: mapping hooks remain stable into v2 when active regularizers arrive.

2. Package layout (planned)
- python/sidecar/
  - __init__.py — exports top-level helpers [sidecar.attach()](python/sidecar/__init__.py:42), [sidecar.detach()](python/sidecar/__init__.py:73), [sidecar.configure()](python/sidecar/config.py:18), [sidecar.refresh()](python/sidecar/schedule.py:10).
  - config.py — [sidecar.config.SidecarConfig](python/sidecar/config.py:6) schema and validation.
  - hooks.py — [sidecar.hooks.register_forward_hooks()](python/sidecar/hooks.py:14), [sidecar.hooks.unregister()](python/sidecar/hooks.py:90).
  - buffer.py — [sidecar.buffer.ActivationBuffer()](python/sidecar/buffer.py:12).
  - manifold/
    - autoencoder.py — [sidecar.manifold.Autoencoder16](python/sidecar/manifold/autoencoder.py:10), [sidecar.manifold.Autoencoder16.train_step()](python/sidecar/manifold/autoencoder.py:36).
    - knn.py — [sidecar.manifold.knn_graph()](python/sidecar/manifold/knn.py:22).
    - rips.py — [sidecar.manifold.rips_build()](python/sidecar/manifold/rips.py:15).
    - metrics.py — [sidecar.manifold.metrics.compute_geodesics()](python/sidecar/manifold/metrics.py:12).
  - structlearn/
    - gumbel.py — [sidecar.structlearn.GumbelHyperedgeLearner](python/sidecar/structlearn/gumbel.py:8), [sidecar.structlearn.GumbelHyperedgeLearner.fit()](python/sidecar/structlearn/gumbel.py:28).
  - snapshots/
    - io.py — [sidecar.snapshots.write_parquet()](python/sidecar/snapshots/io.py:9).
  - viz/
    - mermaid.py — [sidecar.viz.export_mermaid()](python/sidecar/viz/mermaid.py:7).
  - metrics.py — [sidecar.metrics.emit()](python/sidecar/metrics.py:11).
  - schedule.py — [sidecar.schedule.RefreshScheduler](python/sidecar/schedule.py:10).
  - overhead.py — [sidecar.overhead.Governor](python/sidecar/overhead.py:8).
- rust/hmcs-core/
  - src/lib.rs — [hmcs_core](rust/hmcs-core/src/lib.rs:1) Python module via pyo3.
  - src/discrete.rs — [hmcs_core::discrete::add_causal_hyperedge()](rust/hmcs-core/src/discrete.rs:120), [hmcs_core::discrete::freeze()](rust/hmcs-core/src/discrete.rs:310), [hmcs_core::discrete::snapshot()](rust/hmcs-core/src/discrete.rs:240), [hmcs_core::discrete::unfreeze()](rust/hmcs-core/src/discrete.rs:350).

3. Top-level lifecycle
- [sidecar.configure(cfg: Union[dict, Path, SidecarConfig])](python/sidecar/config.py:18) -> SidecarConfig
  Loads YAML or dict, validates types and constraints, and returns an immutable config object.
- [sidecar.attach(model, optimizer=None, trainer=None, cfg: SidecarConfig=None)](python/sidecar/__init__.py:42) -> SidecarContext
  Registers hooks, starts governor, allocates buffers, returns [sidecar.SidecarContext](python/sidecar/__init__.py:60).
- [sidecar.refresh(ctx: SidecarContext)](python/sidecar/schedule.py:10) -> RefreshResult
  Rebuilds manifold artifacts and hypergraph snapshot if within budget; writes Parquet.
- [sidecar.detach(ctx: SidecarContext)](python/sidecar/__init__.py:73) -> None
  Unregisters hooks, flushes buffers, finalizes writers.

SidecarContext fields
- run_id: str
- cfg: [sidecar.config.SidecarConfig](python/sidecar/config.py:6)
- metrics: Dict[str, float]
- state: Dict[str, Any] including handles to hooks, buffer, autoencoder, knn index, rips, and hmcs_core handle.

4. Hooks API
- [sidecar.hooks.register_forward_hooks(model, selector: LayerSelector, token_sampler: TokenSampler, dtype: torch.dtype, downsample_stride: int)](python/sidecar/hooks.py:14) -> List[HookHandle]
  Selector supports:
  - name patterns: glob or regex over module names.
  - predicate: callable(module) -> bool
- TokenSampler
  - stride: int
  - max_tokens_per_batch: int
- [sidecar.hooks.unregister(handles: List[HookHandle])](python/sidecar/hooks.py:90) -> None

5. Activation Buffer
- [sidecar.buffer.ActivationBuffer(capacity_rows: int, max_ram_mb: int, arrow_batch_rows: int)](python/sidecar/buffer.py:12)
  Methods:
  - put(batch: ActivationBatch) -> bool (may drop if over budget)
  - flush_to_arrow(path: Path) -> None
  - drain(n_rows: Optional[int]) -> Iterable[ActivationRow]
Schema: see [docs/data_schemas.md](docs/data_schemas.md).

6. Manifold layer
- [sidecar.manifold.Autoencoder16(in_dim: int, hidden: int=1024, code_dim: int=16, lr: float=1e-3)](python/sidecar/manifold/autoencoder.py:10)
  - [sidecar.manifold.Autoencoder16.train_step(batch)](python/sidecar/manifold/autoencoder.py:36) -> Loss
  - encode(x: Tensor) -> Tensor[*, 16]
- [sidecar.manifold.knn_graph(codes: np.ndarray, k: int=15, approx: bool=True)](python/sidecar/manifold/knn.py:22) -> KNNGraph
- [sidecar.manifold.rips_build(knn: KNNGraph, triangles: bool=False)](python/sidecar/manifold/rips.py:15) -> RipsSkeleton
- [sidecar.manifold.metrics.compute_geodesics(knn: KNNGraph)](python/sidecar/manifold/metrics.py:12) -> GeodesicStats

7. Local structure learning (v1)
- [sidecar.structlearn.GumbelHyperedgeLearner(max_subgraph_nodes: int=64, max_hyperedge_size: int=3, tau: float=0.5, threshold: float=0.7)](python/sidecar/structlearn/gumbel.py:8)
  - [sidecar.structlearn.GumbelHyperedgeLearner.fit(codes: np.ndarray, knn: KNNGraph, window: Window)](python/sidecar/structlearn/gumbel.py:28) -> List[ProposedEdge]
Notes:
- Operates on sliding windows of recent features; constructs tiny candidate subgraphs; applies Gumbel-Softmax relaxation and thresholds proposals.

8. Hypergraph core (Rust)
- [hmcs_core::discrete::add_causal_hyperedge(nodes: &[NodeId])](rust/hmcs-core/src/discrete.rs:120) -> EdgeId
- [hmcs_core::discrete::freeze()](rust/hmcs-core/src/discrete.rs:310) -> ()
- [hmcs_core::discrete::snapshot()](rust/hmcs-core/src/discrete.rs:240) -> Snapshot
- [hmcs_core::discrete::unfreeze()](rust/hmcs-core/src/discrete.rs:350) -> ()
- Types exported to Python via [hmcs_core](rust/hmcs-core/src/lib.rs:1): NodeId, EdgeId, DynamicGraph, CsrGraph, Snapshot.

9. Snapshots and IO
- [sidecar.snapshots.write_parquet(run_id: str, step: int, out_dir: Path, snapshot: Snapshot, features: DataFrame, knn: DataFrame, rips_edges: DataFrame, rips_triangles: Optional[DataFrame], metrics: DataFrame)](python/sidecar/snapshots/io.py:9) -> Paths
- File and table schemas in [docs/data_schemas.md](docs/data_schemas.md).

10. Scheduling and budgets
- [sidecar.schedule.RefreshScheduler(cfg: SidecarConfig, governor: Governor)](python/sidecar/schedule.py:10)
  - should_refresh(step: int, wall_clock: float, loss_delta: Optional[float]) -> bool
  - on_refresh_begin(), on_refresh_end(result: RefreshResult)
- [sidecar.overhead.Governor(target_percent: float, hard_cap_ms: float, window_steps: int)](python/sidecar/overhead.py:8)
  - token_downsample(stride: int) -> int
  - layer_subset(n: int) -> List[str]
  - admit(cost_estimate_ms: float) -> bool

11. Metrics and observability
- [sidecar.metrics.emit(ctx: SidecarContext, payload: Dict[str, Any], every_steps: int)](python/sidecar/metrics.py:11)
  - Emits JSONL lines to run_dir/metrics.jsonl
  - Keys include overhead_pct, dropped_batches, skipped_refresh, buffer_utilization.

12. Error types
- SidecarConfigError
- HookRegistrationError
- OverheadBudgetExceeded
- SnapshotIOError
- HmcsCoreError

13. Configuration mapping
- YAML keys map to [sidecar.config.SidecarConfig](python/sidecar/config.py:6) fields.
- See reference in [docs/hmcs_mvp_scope.md](docs/hmcs_mvp_scope.md) and [configs/sidecar_mvp.yaml](configs/sidecar_mvp.yaml).

14. Interop and build
- Rust extension built with maturin; packaged wheel exposes [hmcs_core](rust/hmcs-core/src/lib.rs:1).
- CPU-only by default; optional FAISS/annoy interop via extras.
- Tested on Python 3.10+; PyTorch 2.4+.

15. Usage example (LLM trainer fragment)

Pseudo-steps:
- Create config and load with [sidecar.configure()](python/sidecar/config.py:18).
- Call [sidecar.attach()](python/sidecar/__init__.py:42) after model and optimizer init.
- Inside training loop, periodically call [sidecar.refresh()](python/sidecar/schedule.py:10).
- On shutdown, call [sidecar.detach()](python/sidecar/__init__.py:73).

16. Backward compatibility and V2 hooks
- All v1 APIs remain stable; v2 will add optional loss hooks for Laplacian and manifold smoothness and LLC triggers without breaking the passive pipeline.