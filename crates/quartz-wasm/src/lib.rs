//! WebAssembly entry point of the Quartz JSON bridge.
//!
//! One function: a problem spec as a JSON string in, a JSON string out. The
//! spec is the one `quartz-demo` reads (single solve, `frontier` or `batch`
//! mode); see `docs/json-bridge.md` and `docs/wasm.md`.

use wasm_bindgen::prelude::*;

/// Solve a JSON problem spec. Never throws: an invalid spec or a compile
/// error comes back as `{"error": "..."}`.
#[wasm_bindgen]
pub fn solve(spec_json: &str) -> String {
    match quartz_json::run_json(spec_json) {
        Ok(json) => json,
        Err(e) => format!("{{\"error\":{}}}", json_string(&e)),
    }
}

/// A JSON string literal, without pulling serde_json into this crate.
fn json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn errors_are_json() {
        let out = solve("{\"assets\": \"no\"}");
        assert!(out.starts_with("{\"error\":\"invalid spec JSON"), "{out}");
        assert_eq!(json_string("a\"b\\c\nd"), "\"a\\\"b\\\\c\\nd\"");
    }
}
