# JSON bridge

The `quartz-json` crate turns a problem written as JSON into a solution
written as JSON. Two front ends use it:

- `quartz-demo`, a command line program: spec on stdin, result on stdout.
- `quartz-wasm`, a WebAssembly module for browsers (see [wasm.md](wasm.md)).

```rust
let json: Result<String, String> = quartz_json::run_json(spec);
```

Unknown keys are rejected everywhere in the spec.

## Spec

```json
{
  "assets": [
    {"id": "A", "tags": {"currency": "USD"}, "scores": {"expected_return": 0.10}},
    {"id": "B", "tags": {"currency": "EUR"}, "scores": {"expected_return": 0.05}}
  ],
  "covariance": [[0.04, 0.0], [0.0, 0.01]],
  "strategy": {
    "name": "S",
    "dimensions": [
      {"kind": "risk", "sense": "minimize", "weight": 0.5},
      {"kind": "linear", "score_key": "expected_return", "sense": "maximize", "weight": 0.5}
    ],
    "groups": [{"tag_key": "currency", "tag_value": "EUR", "lower": 0.2, "upper": 0.8}],
    "score_bounds": [{"score_key": "expected_return", "bound": "min", "threshold": 0.06}],
    "tracking_error": {"benchmark": [0.5, 0.5], "max_te": 0.05},
    "normalization": "range"
  },
  "restrictions": {"long_only": true, "fully_invested": true, "max_single_weight": 0.8},
  "turnover": {"previous_weights": [0.5, 0.5], "max_turnover": 0.3},
  "transaction_costs": {"rates": [0.001, 0.001], "score_key": "expected_return"},
  "settings": {"max_iter": 500}
}
```

| Key | Meaning |
|---|---|
| `covariance` or `factor_model` | Exactly one. The factor model is `{loadings, factor_cov, specific_variance}`. |
| `strategy.cvar` | `{alpha, max_cvar}`; needs `scenarios` (S rows of n returns). |
| `strategy.normalization` | `range` (default) or `raw`; see [dimension-normalization.md](dimension-normalization.md). |
| `restrictions` | Also `exclude_assets`, `exclude_tags`, `ignore_unknown_assets`. |
| `transaction_costs` | One rate per asset; needs `turnover`. See [transaction-costs.md](transaction-costs.md). |
| `settings` | `max_iter`, `tol_gap_abs`, `tol_gap_rel`, `tol_feas`. Each is optional. |

## Modes

**Single solve** (default). Result: `{status, weights: [{id, weight}],
portfolio_scores, objective_value, solve_time_s, iterations, dimension_ranges}`.
An infeasible problem is a `status`, not an error.

**Frontier**: add `"frontier": {"mode": "sweep", "dim_a": ..., "dim_b": ...,
"n_points": 25}` or `{"mode": "grid", "resolution": 5}`.

**Batch**: add `"batch": {"items": [...]}`. Every item is one independent
problem on the shared `assets`. An item may override:

| Item key | Falls back to |
|---|---|
| `covariance` / `factor_model` | the spec-level one |
| `scenarios` | the spec-level one |
| `scores` (`{asset id: {score key: value}}`) | the asset's scores |
| `strategy` | the spec-level strategy |
| `restrictions` | the spec-level restrictions |
| `turnover`, `transaction_costs` | none: in batch mode they are per item only |

Result: `{solutions, n_items, wall_time_s, sum_solve_time_s}`. A solution is
either a single-solve result or `{"error": "..."}`; one bad item does not
affect the others. `wall_time_s` is 0 in WebAssembly, where the caller has
the clock.

Per-item strategies are what make an evenly spaced efficient frontier one
batch: the same minimum-risk strategy with a different `score_min` on the
return in each item.
