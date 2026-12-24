//! JSON bridge to Quartz: a problem spec as a JSON string in, the solution
//! as a JSON string out. Shared by the `quartz-demo` command line and the
//! `quartz-wasm` WebAssembly module. See `docs/json-bridge.md`.

use std::collections::HashMap;

use clarabel::algebra::CscMatrix;
use serde::{Deserialize, Serialize};

use quartz_core::{Asset, Dimension, Sense, Universe};
use quartz_portfolio::solution::PortfolioSolution;
use quartz_portfolio::{
    solve_batch, BatchProblem, DimensionRange, FrontierExplorer, Normalization, PortfolioModel,
    Restrictions, Strategy,
};
use quartz_solver::SolverSettings;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProblemSpec {
    assets: Vec<AssetSpec>,
    /// Dense n×n covariance matrix, row-major. Exactly one of `covariance`
    /// and `factor_model` must be provided.
    #[serde(default)]
    covariance: Option<Vec<Vec<f64>>>,
    #[serde(default)]
    factor_model: Option<FactorModelSpec>,
    strategy: StrategySpec,
    restrictions: RestrictionsSpec,
    /// Return scenarios (S rows × n assets) for CVaR constraints.
    #[serde(default)]
    scenarios: Option<Vec<Vec<f64>>>,
    #[serde(default)]
    turnover: Option<TurnoverSpec>,
    /// Makes one score net of trading costs. Needs `turnover`.
    #[serde(default)]
    transaction_costs: Option<CostsSpec>,
    /// Solver iteration limit and tolerances; defaults when omitted.
    #[serde(default)]
    settings: Option<SettingsSpec>,
    /// When present, explore a Pareto frontier instead of a single solve.
    #[serde(default)]
    frontier: Option<FrontierSpec>,
    /// When present, solve many independent problems in parallel (backtest mode).
    #[serde(default)]
    batch: Option<BatchSpec>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BatchSpec {
    items: Vec<BatchItemSpec>,
}

/// Per-item overrides applied on top of the shared spec-level assets.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BatchItemSpec {
    /// Item covariance; falls back to the spec-level covariance if omitted.
    #[serde(default)]
    covariance: Option<Vec<Vec<f64>>>,
    #[serde(default)]
    factor_model: Option<FactorModelSpec>,
    /// Sparse score overrides: asset id -> { score_key -> value }.
    #[serde(default)]
    scores: HashMap<String, HashMap<String, f64>>,
    /// Per-item scenarios; falls back to the spec-level scenarios if omitted.
    #[serde(default)]
    scenarios: Option<Vec<Vec<f64>>>,
    #[serde(default)]
    turnover: Option<TurnoverSpec>,
    #[serde(default)]
    transaction_costs: Option<CostsSpec>,
    /// Item strategy; falls back to the spec-level strategy if omitted.
    #[serde(default)]
    strategy: Option<StrategySpec>,
    /// Item restrictions; fall back to the spec-level restrictions if omitted.
    #[serde(default)]
    restrictions: Option<RestrictionsSpec>,
}

/// Linear trading costs: `score_key` becomes net of `Σ rates[i]·|wᵢ − wᵢ_prev|`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CostsSpec {
    /// One rate per asset, ordered like `assets`.
    rates: Vec<f64>,
    score_key: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SettingsSpec {
    #[serde(default)]
    max_iter: Option<u32>,
    #[serde(default)]
    tol_gap_abs: Option<f64>,
    #[serde(default)]
    tol_gap_rel: Option<f64>,
    #[serde(default)]
    tol_feas: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FrontierSpec {
    /// "sweep" (two dimensions) or "grid" (simplex lattice over all dimensions).
    mode: String,
    /// Dimension names: the score_key, or "financial_risk" for the risk dim.
    #[serde(default)]
    dim_a: Option<String>,
    #[serde(default)]
    dim_b: Option<String>,
    /// Sweep steps (default 25).
    #[serde(default)]
    n_points: Option<usize>,
    /// Grid lattice resolution (default 5).
    #[serde(default)]
    resolution: Option<usize>,
}

/// Factor covariance model Σ = BFBᵀ + D.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FactorModelSpec {
    /// Dense n×k loadings B, row-major.
    loadings: Vec<Vec<f64>>,
    /// Dense k×k factor covariance F, row-major, full-symmetric.
    factor_cov: Vec<Vec<f64>>,
    /// Length-n specific variance diagonal d (all ≥ 0).
    specific_variance: Vec<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AssetSpec {
    id: String,
    #[serde(default)]
    tags: HashMap<String, String>,
    #[serde(default)]
    scores: HashMap<String, f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StrategySpec {
    name: String,
    dimensions: Vec<DimensionSpec>,
    #[serde(default)]
    groups: Vec<GroupSpec>,
    #[serde(default)]
    score_bounds: Vec<ScoreBoundSpec>,
    #[serde(default)]
    tracking_error: Option<TrackingErrorSpec>,
    #[serde(default)]
    cvar: Option<CvarSpec>,
    /// "range" (default) or "raw": how dimension weights are applied.
    #[serde(default)]
    normalization: Normalization,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TrackingErrorSpec {
    /// Benchmark weights, ordered like `assets`.
    benchmark: Vec<f64>,
    max_te: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CvarSpec {
    alpha: f64,
    max_cvar: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DimensionSpec {
    /// "risk" for the quadratic variance dimension, "linear" for score-based.
    kind: String,
    #[serde(default)]
    score_key: Option<String>,
    /// "minimize" or "maximize".
    sense: String,
    weight: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GroupSpec {
    tag_key: String,
    tag_value: String,
    lower: f64,
    upper: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ScoreBoundSpec {
    score_key: String,
    /// "min" or "max".
    bound: String,
    threshold: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RestrictionsSpec {
    #[serde(default)]
    long_only: bool,
    #[serde(default)]
    fully_invested: bool,
    #[serde(default)]
    max_single_weight: Option<f64>,
    #[serde(default)]
    exclude_assets: Vec<String>,
    #[serde(default)]
    exclude_tags: Vec<(String, String)>,
    /// Accept excluded asset ids that are not in the universe.
    #[serde(default)]
    ignore_unknown_assets: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TurnoverSpec {
    previous_weights: Vec<f64>,
    max_turnover: f64,
}

#[derive(Serialize)]
struct SolutionOutput {
    status: String,
    weights: Vec<WeightOutput>,
    portfolio_scores: HashMap<String, f64>,
    objective_value: f64,
    solve_time_s: f64,
    iterations: u32,
    /// Feasible range each dimension was divided by (empty when raw).
    dimension_ranges: Vec<DimensionRange>,
}

#[derive(Serialize)]
struct WeightOutput {
    id: String,
    weight: f64,
}

#[derive(Serialize)]
struct BatchOutput {
    solutions: Vec<BatchItemOutput>,
    n_items: usize,
    /// Wall-clock time around solve_batch only (excludes universe building).
    wall_time_s: f64,
    /// Sum of per-item solver times (excludes compile/extraction overhead).
    sum_solve_time_s: f64,
}

#[derive(Serialize)]
#[serde(untagged)]
enum BatchItemOutput {
    Ok(SolutionOutput),
    Err { error: String },
}

fn dense_to_csc(rows: &[Vec<f64>]) -> Result<CscMatrix<f64>, String> {
    let m = rows.len();
    if m == 0 {
        return Err("covariance matrix is empty".into());
    }
    let n = rows[0].len();
    let mut colptr = Vec::with_capacity(n + 1);
    let mut rowval = Vec::new();
    let mut nzval = Vec::new();
    colptr.push(0);
    for j in 0..n {
        for (i, row) in rows.iter().enumerate() {
            if row.len() != n {
                return Err(format!(
                    "covariance row {i} has {} entries, expected {n}",
                    row.len()
                ));
            }
            let v = row[j];
            if v != 0.0 {
                rowval.push(i);
                nzval.push(v);
            }
        }
        colptr.push(rowval.len());
    }
    Ok(CscMatrix::new(m, n, colptr, rowval, nzval))
}

fn parse_sense(s: &str) -> Result<Sense, String> {
    match s {
        "minimize" => Ok(Sense::Minimize),
        "maximize" => Ok(Sense::Maximize),
        other => Err(format!("unknown sense '{other}' (expected minimize|maximize)")),
    }
}

/// Build a universe from the shared assets plus optional per-item score
/// overrides and either covariance form.
fn build_universe(
    assets: &[AssetSpec],
    covariance: &Option<Vec<Vec<f64>>>,
    factor_model: &Option<FactorModelSpec>,
    score_overrides: Option<&HashMap<String, HashMap<String, f64>>>,
    scenarios: Option<&Vec<Vec<f64>>>,
) -> Result<Universe, String> {
    let mut ub = Universe::builder();
    if let Some(s) = scenarios {
        ub = ub.scenarios(s.clone());
    }
    for a in assets {
        let mut asset = Asset::new(a.id.as_str());
        for (k, v) in &a.tags {
            asset = asset.tag(k, v);
        }
        for (k, &v) in &a.scores {
            asset = asset.score(k, v);
        }
        if let Some(overrides) = score_overrides {
            if let Some(asset_scores) = overrides.get(&a.id) {
                for (k, &v) in asset_scores {
                    asset = asset.score(k, v);
                }
            }
        }
        ub = ub.add_asset(asset);
    }
    match (covariance, factor_model) {
        (Some(cov), None) => ub.covariance_full(dense_to_csc(cov)?).build(),
        (None, Some(fm)) => ub
            .covariance_factor(
                dense_to_csc(&fm.loadings)?,
                dense_to_csc(&fm.factor_cov)?,
                fm.specific_variance.clone(),
            )
            .build(),
        (Some(_), Some(_)) => {
            return Err("provide either covariance or factor_model, not both".into())
        }
        (None, None) => return Err("one of covariance or factor_model is required".into()),
    }
    .map_err(|e| e.to_string())
}

fn solution_output(universe: &Universe, solution: PortfolioSolution) -> SolutionOutput {
    SolutionOutput {
        status: format!("{:?}", solution.status),
        weights: universe
            .assets
            .iter()
            .zip(solution.weights_vec.iter())
            .map(|(a, &w)| WeightOutput {
                id: a.id.to_string(),
                weight: w,
            })
            .collect(),
        portfolio_scores: solution.portfolio_scores,
        objective_value: solution.objective_value,
        solve_time_s: solution.solve_time_s,
        iterations: solution.iterations,
        dimension_ranges: solution.dimension_ranges,
    }
}

fn build_strategy(spec: &StrategySpec) -> Result<Strategy, String> {
    let mut sb = Strategy::builder(&spec.name);
    for d in &spec.dimensions {
        let sense = parse_sense(&d.sense)?;
        let dim = match d.kind.as_str() {
            "risk" => Dimension::quadratic("financial_risk", sense, d.weight),
            "linear" => {
                let key = d
                    .score_key
                    .as_deref()
                    .ok_or("linear dimension requires score_key")?;
                Dimension::linear(key, key, sense, d.weight)
            }
            other => return Err(format!("unknown dimension kind '{other}' (expected risk|linear)")),
        };
        sb = sb.dimension(dim);
    }
    for g in &spec.groups {
        sb = sb.group(&g.tag_key, &g.tag_value, g.lower, g.upper);
    }
    for s in &spec.score_bounds {
        sb = match s.bound.as_str() {
            "min" => sb.score_min(&s.score_key, s.threshold),
            "max" => sb.score_max(&s.score_key, s.threshold),
            other => return Err(format!("unknown score bound '{other}' (expected min|max)")),
        };
    }
    if let Some(te) = &spec.tracking_error {
        sb = sb.max_tracking_error(te.benchmark.clone(), te.max_te);
    }
    if let Some(cvar) = &spec.cvar {
        sb = sb.max_cvar(cvar.alpha, cvar.max_cvar);
    }
    // Fully-invested is controlled via restrictions in the spec.
    Ok(sb
        .fully_invested(false)
        .normalization(spec.normalization)
        .build())
}

fn build_restrictions(spec: &RestrictionsSpec) -> Restrictions {
    let mut rb = Restrictions::builder();
    if spec.long_only {
        rb = rb.long_only();
    }
    if spec.fully_invested {
        rb = rb.fully_invested();
    }
    if let Some(max_w) = spec.max_single_weight {
        rb = rb.max_single_weight(max_w);
    }
    if spec.ignore_unknown_assets {
        rb = rb.ignore_unknown_assets();
    }
    for id in &spec.exclude_assets {
        rb = rb.exclude_asset(id.as_str());
    }
    for (k, v) in &spec.exclude_tags {
        rb = rb.exclude_tag(k, v);
    }
    rb.build()
}

fn build_settings(spec: Option<&SettingsSpec>) -> SolverSettings {
    let mut s = SolverSettings::default();
    if let Some(spec) = spec {
        s.max_iter = spec.max_iter.unwrap_or(s.max_iter);
        s.tol_gap_abs = spec.tol_gap_abs.unwrap_or(s.tol_gap_abs);
        s.tol_gap_rel = spec.tol_gap_rel.unwrap_or(s.tol_gap_rel);
        s.tol_feas = spec.tol_feas.unwrap_or(s.tol_feas);
    }
    s
}

/// Seconds since an arbitrary origin. `std::time::Instant` panics on
/// `wasm32-unknown-unknown`, so there the wall time is reported as 0 and the
/// caller times the call itself.
#[cfg(not(target_family = "wasm"))]
fn wall_clock() -> impl Fn() -> f64 {
    let t0 = std::time::Instant::now();
    move || t0.elapsed().as_secs_f64()
}

#[cfg(target_family = "wasm")]
fn wall_clock() -> impl Fn() -> f64 {
    || 0.0
}

/// Parse a JSON problem spec, solve it and return the result as JSON.
pub fn run_json(input: &str) -> Result<String, String> {
    let spec: ProblemSpec =
        serde_json::from_str(input).map_err(|e| format!("invalid spec JSON: {e}"))?;
    run(spec)
}

/// Solve a parsed spec: single solve, `frontier` or `batch` mode.
pub fn run(spec: ProblemSpec) -> Result<String, String> {
    let universe = if spec.batch.is_some() {
        // Batch items build their own universes; a spec-level covariance is
        // only a fallback and may legitimately be absent.
        None
    } else {
        Some(build_universe(
            &spec.assets,
            &spec.covariance,
            &spec.factor_model,
            None,
            spec.scenarios.as_ref(),
        )?)
    };

    let strategy = build_strategy(&spec.strategy)?;
    let restrictions = build_restrictions(&spec.restrictions);
    let settings = build_settings(spec.settings.as_ref());

    // Batch mode (backtest): many independent problems solved in parallel
    if let Some(batch) = &spec.batch {
        if spec.frontier.is_some() {
            return Err("batch and frontier modes are mutually exclusive".into());
        }
        if spec.turnover.is_some() || spec.transaction_costs.is_some() {
            return Err(
                "in batch mode, specify turnover and transaction_costs per item, not at the spec level"
                    .into(),
            );
        }

        // Per-item strategies and restrictions, built before the problems
        // that borrow them. A bad item strategy keeps its slot as an error.
        let item_strategies: Vec<Option<Result<Strategy, String>>> = batch
            .items
            .iter()
            .map(|item| item.strategy.as_ref().map(build_strategy))
            .collect();

        // Per-item universes; a bad item doesn't kill the batch.
        let built: Vec<Result<Universe, String>> = batch
            .items
            .iter()
            .map(|item| {
                let (cov, fm) = if item.covariance.is_some() || item.factor_model.is_some() {
                    (&item.covariance, &item.factor_model)
                } else {
                    (&spec.covariance, &spec.factor_model)
                };
                let scen = item.scenarios.as_ref().or(spec.scenarios.as_ref());
                build_universe(&spec.assets, cov, fm, Some(&item.scores), scen)
            })
            .zip(&item_strategies)
            .map(|(u, s)| match s {
                Some(Err(e)) => Err(e.clone()),
                _ => u,
            })
            .collect();

        let problems: Vec<BatchProblem> = built
            .iter()
            .zip(&batch.items)
            .zip(&item_strategies)
            .filter_map(|((b, item), item_strategy)| {
                b.as_ref().ok().map(|u| {
                    let s = match item_strategy {
                        Some(Ok(s)) => s,
                        _ => &strategy,
                    };
                    let r = match &item.restrictions {
                        Some(r) => build_restrictions(r),
                        None => restrictions.clone(),
                    };
                    let mut p = BatchProblem::new(u, s).restrictions(r);
                    if let Some(t) = &item.turnover {
                        p = p.turnover(t.previous_weights.clone(), t.max_turnover);
                    }
                    if let Some(c) = &item.transaction_costs {
                        p = p.transaction_costs(c.rates.clone(), c.score_key.as_str());
                    }
                    p
                })
            })
            .collect();

        let elapsed = wall_clock();
        let results = solve_batch(&problems, &settings);
        let wall_time_s = elapsed();

        // Reassemble in item order: universe-build errors keep their slot.
        let mut results_iter = results.into_iter();
        let mut solutions = Vec::with_capacity(built.len());
        let mut sum_solve_time_s = 0.0;
        for b in &built {
            match b {
                Err(e) => solutions.push(BatchItemOutput::Err { error: e.clone() }),
                Ok(u) => match results_iter.next() {
                    Some(Ok(sol)) => {
                        sum_solve_time_s += sol.solve_time_s;
                        solutions.push(BatchItemOutput::Ok(solution_output(u, sol)));
                    }
                    Some(Err(e)) => solutions.push(BatchItemOutput::Err { error: e.to_string() }),
                    None => solutions.push(BatchItemOutput::Err {
                        error: "internal error: missing solve result".into(),
                    }),
                },
            }
        }
        let out = BatchOutput {
            n_items: solutions.len(),
            solutions,
            wall_time_s,
            sum_solve_time_s,
        };
        // Compact JSON: pretty-printing triples the size of large batches.
        return serde_json::to_string(&out)
            .map_err(|e| format!("failed to serialize batch output: {e}"));
    }

    let universe = universe.ok_or("internal error: universe missing for non-batch mode")?;

    // Frontier exploration mode
    if let Some(fs) = &spec.frontier {
        let mut explorer = FrontierExplorer::new(&universe, &strategy).restrictions(restrictions);
        if let Some(t) = &spec.turnover {
            explorer = explorer.turnover(t.previous_weights.clone(), t.max_turnover);
        }
        if let Some(c) = &spec.transaction_costs {
            explorer = explorer.transaction_costs(c.rates.clone(), c.score_key.as_str());
        }
        let result = match fs.mode.as_str() {
            "sweep" => {
                let a = fs.dim_a.as_deref().ok_or("frontier sweep requires dim_a")?;
                let b = fs.dim_b.as_deref().ok_or("frontier sweep requires dim_b")?;
                explorer.sweep(a, b, fs.n_points.unwrap_or(25))
            }
            "grid" => explorer.simplex_grid(fs.resolution.unwrap_or(5)),
            other => return Err(format!("unknown frontier mode '{other}' (expected sweep|grid)")),
        }
        .map_err(|e| e.to_string())?;
        return serde_json::to_string_pretty(&result)
            .map_err(|e| format!("failed to serialize frontier result: {e}"));
    }

    // Single solve
    let mut model = PortfolioModel::new(&universe)
        .strategy(&strategy)
        .restrictions(restrictions)
        .solver_settings(settings);
    if let Some(t) = &spec.turnover {
        model = model.turnover(t.previous_weights.clone(), t.max_turnover);
    }
    if let Some(c) = &spec.transaction_costs {
        model = model.transaction_costs(c.rates.clone(), c.score_key.as_str());
    }
    let solution = model.solve().map_err(|e| e.to_string())?;
    let out = solution_output(&universe, solution);
    serde_json::to_string_pretty(&out).map_err(|e| format!("failed to serialize solution: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPEC: &str = r#"{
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
            ]
        },
        "restrictions": {"long_only": true, "fully_invested": true}
    }"#;

    fn parse(spec: &str) -> Result<ProblemSpec, String> {
        serde_json::from_str(spec).map_err(|e| e.to_string())
    }

    #[test]
    fn test_valid_spec_solves() {
        let out = run(parse(SPEC).unwrap()).unwrap();
        assert!(out.contains("\"status\": \"Optimal\"") || out.contains("\"status\":\"Optimal\""), "{out}");
    }

    #[test]
    fn test_costs_and_settings() {
        let spec = SPEC.replacen(
            "\"restrictions\"",
            "\"turnover\": {\"previous_weights\": [0.5, 0.5], \"max_turnover\": 2.0},
             \"transaction_costs\": {\"rates\": [0.5, 0.5], \"score_key\": \"expected_return\"},
             \"settings\": {\"max_iter\": 500},
             \"restrictions\"",
            1,
        );
        let with_costs: serde_json::Value = serde_json::from_str(&run_json(&spec).unwrap()).unwrap();
        let without: serde_json::Value = serde_json::from_str(&run_json(SPEC).unwrap()).unwrap();
        assert_eq!(with_costs["status"], "Optimal");
        // Prohibitive costs keep the portfolio closer to the previous weights.
        let moved = |v: &serde_json::Value| (v["weights"][0]["weight"].as_f64().unwrap() - 0.5).abs();
        assert!(moved(&with_costs) < moved(&without) - 1e-3, "{with_costs} vs {without}");
    }

    #[test]
    fn test_batch_items_override_strategy_and_restrictions() {
        let min_risk = r#"{"name": "R", "dimensions": [{"kind": "risk", "sense": "minimize", "weight": 1.0}],
                           "score_bounds": [{"score_key": "expected_return", "bound": "min", "threshold": 0.09}]}"#;
        let spec = SPEC.replacen(
            "\"restrictions\"",
            &format!(
                "\"batch\": {{\"items\": [{{}}, {{\"strategy\": {min_risk}}},
                 {{\"restrictions\": {{\"long_only\": true, \"fully_invested\": true, \"max_single_weight\": 0.5}}}},
                 {{\"strategy\": {{\"name\": \"bad\", \"dimensions\": [{{\"kind\": \"x\", \"sense\": \"minimize\", \"weight\": 1}}]}}}}]}},
                 \"restrictions\""
            ),
            1,
        );
        let out: serde_json::Value = serde_json::from_str(&run_json(&spec).unwrap()).unwrap();
        let sols = out["solutions"].as_array().unwrap();
        assert_eq!(sols.len(), 4);
        let w_a = |i: usize| sols[i]["weights"][0]["weight"].as_f64().unwrap();
        // return >= 0.09 with returns 0.10 / 0.05 needs at least 80% in A
        assert!(w_a(1) >= 0.8 - 1e-6, "{}", w_a(1));
        assert!((w_a(2) - 0.5).abs() < 1e-6, "{}", w_a(2));
        assert!(sols[3]["error"].as_str().unwrap().contains("unknown dimension kind"));
    }

    #[test]
    fn test_misspelt_keys_are_rejected() {
        // top level, strategy, restrictions, dimension
        for (from, to) in [
            ("\"restrictions\"", "\"restriction\""),
            ("\"dimensions\"", "\"dimensions\": [], \"dimensons\""),
            ("\"long_only\"", "\"exclude_asset\": [\"A\"], \"long_only\""),
            ("\"weight\": 0.5}\n", "\"weight\": 0.5, \"wieght\": 1}\n"),
        ] {
            let spec = SPEC.replacen(from, to, 1);
            assert_ne!(spec, SPEC, "{from}");
            let err = parse(&spec).err().unwrap_or_else(|| panic!("accepted: {to}"));
            assert!(err.contains("unknown field"), "{err}");
        }
    }

    #[test]
    fn test_unknown_names_are_errors_not_noops() {
        let typo = SPEC.replacen("\"score_key\": \"expected_return\"", "\"score_key\": \"expected_retrun\"", 1);
        let err = run(parse(&typo).unwrap()).unwrap_err();
        assert!(err.contains("expected_retrun") && err.contains("expected_return"), "{err}");

        let excl = SPEC.replacen("\"long_only\": true", "\"long_only\": true, \"exclude_assets\": [\"C\"]", 1);
        let err = run(parse(&excl).unwrap()).unwrap_err();
        assert!(err.contains("'C'") || err.contains(": C"), "{err}");

        let ok = excl.replacen("\"long_only\": true", "\"long_only\": true, \"ignore_unknown_assets\": true", 1);
        assert!(run(parse(&ok).unwrap()).is_ok());
    }
}
