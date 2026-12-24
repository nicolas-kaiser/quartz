//! Runs in Node through `wasm-bindgen-test-runner`:
//! `cargo test -p quartz-wasm --target wasm32-unknown-unknown`.
#![cfg(target_family = "wasm")]

use wasm_bindgen_test::wasm_bindgen_test;

const ASSETS: &str = r#""assets": [
    {"id": "A", "scores": {"expected_return": 0.10}},
    {"id": "B", "scores": {"expected_return": 0.05}}
], "covariance": [[0.04, 0.0], [0.0, 0.01]],
"restrictions": {"long_only": true, "fully_invested": true}"#;

const MIN_RISK: &str =
    r#"{"name": "S", "dimensions": [{"kind": "risk", "sense": "minimize", "weight": 1.0}]}"#;

#[wasm_bindgen_test]
fn quadratic_program() {
    let out = quartz_wasm::solve(&format!("{{{ASSETS}, \"strategy\": {MIN_RISK}}}"));
    assert!(out.contains("\"status\": \"Optimal\""), "{out}");
    // minimum variance: weights proportional to 1/variance = 0.2 / 0.8
    assert!(out.contains("\"weight\": 0.2") || out.contains("\"weight\": 0.19999"), "{out}");
}

/// The volatility cap: tracking error against a zero benchmark, a
/// second-order cone, with return maximised.
#[wasm_bindgen_test]
fn second_order_cone() {
    let strategy = r#"{"name": "S", "normalization": "raw", "dimensions": [
        {"kind": "linear", "score_key": "expected_return", "sense": "maximize", "weight": 1.0},
        {"kind": "risk", "sense": "minimize", "weight": 0.000001}],
        "tracking_error": {"benchmark": [0.0, 0.0], "max_te": 0.12}}"#;
    let out = quartz_wasm::solve(&format!("{{{ASSETS}, \"strategy\": {strategy}}}"));
    assert!(out.contains("\"status\": \"Optimal\""), "{out}");
    assert!(out.contains("\"tracking_error\": 0.1199") || out.contains("\"tracking_error\": 0.12"), "{out}");
}

/// Batch mode must not touch `std::time::Instant`, which panics here.
#[wasm_bindgen_test]
fn batch() {
    let out = quartz_wasm::solve(&format!(
        "{{{ASSETS}, \"strategy\": {MIN_RISK}, \"batch\": {{\"items\": [{{}}, {{}}]}}}}"
    ));
    assert!(out.contains("\"n_items\":2") && !out.contains("error"), "{out}");
}
