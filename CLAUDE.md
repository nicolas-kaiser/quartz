# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository layout

All code lives in the `quartz/` subdirectory — that is the git repository and Cargo workspace root. Run all cargo commands from `quartz/`.

## What Quartz is

A multi-dimensional portfolio optimizer in Rust. It is a **modeler + compiler**, not a solver: it translates high-level portfolio strategies (risk, return, ESG scores, climate risk, custom dimensions) into a quadratic program `min ½xᵀPx + qᵀx s.t. Ax + s = b, s ∈ K` and delegates solving to Clarabel.rs. Licensed MIT.

## Commands

```sh
cargo build                                              # Build all crates
cargo test                                               # Run all unit tests
cargo test -p quartz-portfolio --no-default-features     # Serial fallback (no rayon) must also pass
cargo test -p quartz-solver --features osqp              # OSQP backend tests (needs cmake + C compiler)
cargo test -p quartz-portfolio --features osqp           # OSQP integration tests
cargo test -p quartz-portfolio                           # Test a single crate
cargo test -p quartz-portfolio compiler::                # Run tests in one module
cargo run --example markowitz -p quartz-portfolio        # Min-variance, 3 assets
cargo run --example multi_dimension -p quartz-portfolio  # Multi-dim ESG, 5 assets
```

Rust stable, edition 2021. Pure Rust — no C/C++ toolchain needed.

## Architecture

Three workspace crates with a strict layering (data → solver wrapper → business logic):

| Crate | Role |
|-------|------|
| `quartz-core` | Data types only: `Asset`, `Universe`, `Dimension`, `CovarianceModel`. Depends only on `clarabel` (for `CscMatrix`) and `serde`. No solver logic. |
| `quartz-solver` | Solver wrapper: `CompiledProblem → RawSolution` via `solve_qp()` / `solve_qp_with(problem, settings, Backend, Option<&WarmStart>)`. Backends: Clarabel (default, interior-point, pure Rust) and OSQP (`osqp` cargo feature, off by default — vendors the OSQP C solver, needs cmake+cc; ADMM, supports warm starts). All solver API usage is isolated here. |
| `quartz-portfolio` | Everything else: constraints, `Strategy`/`Tactic`/`Restrictions`, the compiler, and the `PortfolioModel` facade. |

Two more crates sit on top:

- `quartz-python` — PyO3 bindings (`import quartz`), built with maturin. The `pyo3/extension-module` feature is enabled **only** in its pyproject.toml (`[tool.maturin] features`), never in Cargo.toml — that keeps workspace `cargo test` linking libpython normally; the crate also sets `[lib] test = false, doctest = false` (tests are pytest). Binding patterns: kwargs constructors for data types, `PyRefMut` chaining for Strategy/Tactic (relies on `#[derive(Clone)]` on the Rust builders), one `QuartzError(ValueError)` exception, and `Python::detach` around every solve (clone Rust values out of pyclasses first — PyRef is not Send) so `solve_batch` runs rayon-parallel with the GIL released. Dev loop: `python3 -m venv .venv && .venv/bin/pip install maturin pytest numpy`, then `VIRTUAL_ENV=$PWD/.venv .venv/bin/maturin develop --release -m crates/quartz-python/Cargo.toml` and `.venv/bin/pytest crates/quartz-python/tests -q`.
- `quartz-json` — the JSON bridge as a library: `run_json(&str) -> Result<String, String>` (single solve, `frontier`, and `batch` modes; batch items may override strategy, restrictions, turnover and costs). Depends on `quartz-portfolio` with `default-features = false`; its own `parallel` feature (default on) forwards to it. See `docs/json-bridge.md`.
- `quartz-wasm` — `wasm-bindgen` wrapper around `quartz-json` without `parallel`, exporting one `solve(spec_json) -> String`. Build with `cargo build -p quartz-wasm --target wasm32-unknown-unknown --profile wasm-release` (never `--workspace` for that target: pyo3 does not build there); test with `cargo test -p quartz-wasm --target wasm32-unknown-unknown` (Node, via `wasm-bindgen-test-runner`; the CLI version must equal `wasm-bindgen` in `Cargo.lock`, which the crate pins with `=`). No `std::time::Instant` on any path it reaches. The website's demo page loads this module. See `docs/wasm.md`.
- `quartz-demo` — thin stdin/stdout command line over `quartz-json`. The Streamlit demo in `demo/` now imports the `quartz` bindings directly instead of shelling out to this binary; the app needs the wheel installed (`maturin build --release -m crates/quartz-python/Cargo.toml && pip install target/wheels/quartz-*.whl`). Demo data: `python demo/fetch_data.py` (Yahoo Finance → CSVs; ESG/climate scores are random placeholders), then `streamlit run demo/app.py`.

### Compilation pipeline

`PortfolioModel::solve()` (`model.rs`) → `compile()` (`compiler.rs`) → `solve_qp()` (quartz-solver) → `PortfolioSolution` (`solution.rs`).

The compiler is the heart of the system. Each constraint type in `quartz-portfolio/src/constraints/` implements `compile() -> ConstraintContribution` — a set of `(row, col, val)` triplets, `b` entries, equality/inequality row counts, and optional `soc_blocks` (second-order cone dims). The compiler offsets local row indices, assembles everything into Clarabel's `CscMatrix` (no `sprs` dependency), and orders rows **equalities first (ZeroConeT), then inequalities (NonnegativeConeT), then SOC blocks (SecondOrderConeT, rows and cones in the same iteration order)**.

Risk constraints on `Strategy` (both `#[serde(default)]`, passed through `tactic::merge` unchanged): **tracking error** `‖w − w_b‖_Σ ≤ TE` compiles to one SOC block via a Cholesky factor (`math.rs`, escalating-jitter for PSD-singular covariances; factor-model variant splits into `‖GᵀBᵀd‖² + ‖D^½d‖²` written over w columns directly — never reuse the y aux vars); **CVaR** (Rockafellar–Uryasev over `Universe.scenarios`) is pure inequality rows + `1+S` aux vars at the end of the layout — it works on OSQP, while TE correctly fails there as `Unsupported`. Ex-post `tracking_error`/`cvar` land in `portfolio_scores`, gated on constraint presence (not on the quadratic dimension like `financial_risk`). TE + exclusions of benchmark-weighted assets can be solver-Infeasible — that's correct, not a compile error.

### OSQP warm-start backend

`Backend::Osqp` (feature `osqp`, off by default) converts the Clarabel form to OSQP's `l ≤ Ax ≤ u`: ZeroConeT rows → `l = u = b`, NonnegativeConeT rows → `l = −OSQP_INFTY, u = b`; other cones error loudly. **Pitfalls**: OSQP's infinity is `1e30` (`OSQP_INFTY`) — IEEE `−inf` bounds NaN-poison its duality-gap termination check and every solve runs to max_iter despite converged residuals; Clarabel-tuned settings (max_iter 200, tol 1e-8) are pathological for ADMM — use `SolverSettings::default_for(Backend::Osqp)` (20k iters, 1e-6, polishing on); on infeasibility OSQP has no primal iterate, so the backend returns full-length NaN vectors to keep `raw.x[..n]` indexing safe. Warm-start round-trip: `PortfolioSolution.raw_x/raw_z` (full `[w, t?, y]` layout) → `PortfolioModel::warm_start(&prev)`; Clarabel accepts and ignores the hint; OSQP hard-errors on dimension mismatch (means chaining across structurally different problems). Dual sign conventions agree across backends. Sequential turnover-chained backtests are the use case (`examples/backtest_warmstart.rs`); parallel `solve_batch` doesn't benefit. Workspace reuse (`update_lin_cost`/`update_bounds` on a persistent OSQP problem) is a documented future optimization.

### Parallel batch solving

`batch.rs` exposes `solve_batch(&[BatchProblem], &SolverSettings)` — independent problems (e.g. one per backtest date) solved on the rayon pool, results in input order, errors isolated per item (infeasible is an `Ok` status, not `Err`). Parallelism is the `parallel` cargo feature (default on; `rayon` optional dep) routed through the crate-private `par::par_map` shim so the serial fallback compiles identically — the frontier module uses the same shim. Clarabel is deterministic and has no shared mutable state, so results are bit-identical across thread counts. Turnover *chaining* across dates is inherently sequential and out of scope; don't use `verbose: true` in parallel runs (interleaved stdout).

### Strategy files

`config.rs` gives `Strategy`/`Tactic`/`Restrictions` file I/O: `from_json_str`/`from_yaml_str`/`to_json_string`/`to_yaml_string`/`load(path)`/`save(path)` (extension dispatch .json/.yaml/.yml; `ConfigError` plain enum). YAML crate is `yaml_serde` (the YAML org's maintained serde-yaml continuation) cargo-renamed to `serde_yaml`. Wire format is tuned for hand-authoring: `Dimension.dim_type` is flattened + internally tagged (`type: quadratic` / `type: linear` + `score_key`), `Sense` lowercase (old capitalized values accepted via aliases); `ScoreBound`/`Exclusion` stay externally tagged — YAML tag syntax `bound: !min 5.0`, `- !by_asset XYZ` (internal tagging fails on newtype-of-scalar variants). The Strategy **file API normalizes dimension weights** (like the builder); raw serde does not. **Unknown keys are rejected at load** (`deny_unknown_fields` on `Strategy`, `Tactic`, `Restrictions`, the constraint structs and the `quartz-json` specs); `Dimension` deserializes through the strict `DimensionRepr` (`try_from`) because `flatten` cannot be combined with `deny_unknown_fields` — a new field on any of these types must be added to the struct (and to `DimensionRepr`) or files using it fail. Names are checked at solve time: `compiler::validate_references` (after the tactic merge, weights ignored; also called once in `PortfolioModel` before the anchor solves) turns unknown score keys, scores missing on a non-excluded asset, unknown tag keys, case-only tag-value near-misses and unknown excluded asset ids into `CompileError`s. A tag *value* absent from the universe stays legal; `Restrictions.ignore_unknown_assets` is the opt-out for excluded ids only. See `docs/reference-validation.md`.

### Pareto frontier

`frontier.rs` re-solves the QP across dimension-weight combinations: `FrontierExplorer::sweep(dim_a, dim_b, n)` trades two dimensions (others fixed; the base strategy lies on the sweep) and `simplex_grid(resolution)` enumerates all compositions over every dimension (capped at 10 000 solves). Non-dominated points are flagged via `pareto_flags` over sense-canonicalized metrics. Two invariants: the tactic is merged **once up front** (per-point solves pass tactic `None` — `tactic::merge` would re-apply the tactic's weight overrides, which are final shares, and reset the swept weights), and the quadratic dimension is kept at weight 0 rather than dropped (so `financial_risk` stays reported and factor-model y-vars stay constrained).

### Three-layer constraint model

- **Strategy** — long-term dimension weights and allocation bounds ("40% risk, 25% return, EUR 40–60%")
- **Tactic** — short-term overlay merged into the strategy by **interval intersection** (`[max(l), min(u)]`) for group **and score** bounds; bounds only tighten, never loosen; empty intersection is a `MergeError` (`EmptyGroupInterval` / `EmptyScoreInterval`) before solving. A dimension **weight override is the final share** ("risk to 55%" = 0.55): the dimensions not overridden keep their proportions and share the rest (`tactic::merge_weights`); unknown dimension names, negative values and sums above 1 are `MergeError`s too. See `docs/tactic-merge.md`
- **Restrictions** — hard compliance constraints (long-only, fully invested, max weight, exclusions)

### Key design decisions

- Auxiliary variables extend the decision vector in a fixed order: `[w (n), t (n, if turnover), y (k, if factor covariance), ζ+u (1+S, if CVaR)]`. Turnover hardcodes t at columns `n..2n`, so later blocks always come after it (`n_aux` in `CompiledProblem` counts them all). Warm-starting across problems whose aux blocks differ is a dimension mismatch (hard error under OSQP).
- Transaction costs (`TransactionCosts`, `compile_with_costs`) make one score **net of costs** (`sᵀw − cᵀt` on the turnover t vars) only where more of it is wanted — maximising linear dimensions and `score_min` rows; never in minimised scores or upper bounds (t is only a lower bound on |Δw|, so it would inflate). They need a turnover constraint (`TransactionCostsWithoutTurnover` otherwise). See `docs/transaction-costs.md`.
- The quadratic block of P is `2λ·Σ` (λ = summed signed weights of the quadratic dimensions): the solver minimises `½xᵀPx`, so the risk term is exactly `λ·wᵀΣw`, on the same scale as the linear terms, and `objective_value` is the weighted sum of the reported scores. See `docs/compiler.md`.
- Dimension weights are applied to **range-normalised** dimensions by default (`Strategy.normalization: range | raw`, `normalization.rs`): `PortfolioModel::solve` runs one single-objective "anchor" solve per weighted dimension (same constraints, other weights 0 but dimensions kept), takes `best` = own optimum and `worst` = worst value over all anchors, and divides the dimension's coefficient by `|worst − best|` (`compiler::compile_scaled`). The public `compile`/`compile_with_costs` stay raw and solver-free. An infeasible anchor falls through to the normal solve (status `Infeasible`); an unbounded one is `PortfolioError::Normalization` (use `raw` or bound the problem). The frontier validates its arguments, then measures ranges **once** for all dimensions and passes them to every point via `PortfolioModel::dimension_ranges`. See `docs/dimension-normalization.md`.
- Tags are `HashMap<String, String>` and scores `HashMap<String, f64>` — extensible, not enums.
- `CovarianceModel::Factor` (Σ = BFBᵀ + D) compiles via k auxiliary variables y = Bᵀw so the objective is `yᵀFy + wᵀDw` (block-diagonal sparse P, O(nk²)) plus k equality link rows (`constraints/factor.rs`). y vars are only allocated when a quadratic dimension is present — dead free variables can make Clarabel's KKT system singular. Covariance matrices (Σ and F) must be stored full-symmetric; the compiler extracts the upper triangle (Clarabel silently drops strict-lower-triangle P entries).
- No MIP support in v1: no cardinality or semi-continuous constraints.

## Conventions

- Builder patterns for all public-facing types (`Asset::new("X").tag(...).score(...)`, `Strategy::builder(...)`, `Restrictions::builder()`).
- Error types are per-crate plain enums implementing `Display` + `Error` — no `anyhow`/`thiserror`.
- `serde::Serialize`/`Deserialize` on all public data types.
- Tests live in `#[cfg(test)] mod tests` at the bottom of each file; examples in `crates/quartz-portfolio/examples/`.
- **Adding a new constraint type**: create a file in `quartz-portfolio/src/constraints/`, implement `compile() -> ConstraintContribution`, re-export from `constraints/mod.rs`, and wire it into `compiler.rs`.
- **Documenting changes**: every non-trivial change to quartz (new feature, API addition, constraint, design decision) must ship a Markdown file under `quartz/docs/`. Name it `<topic>.md` (e.g. `transaction-costs.md`). Update existing docs when the behaviour they describe changes.
