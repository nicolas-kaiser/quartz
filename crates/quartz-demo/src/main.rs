//! JSON bridge on the command line: reads a problem spec on stdin, solves it
//! with Quartz, and writes the solution as JSON on stdout. The spec and the
//! solving are in the `quartz-json` crate.
//!
//! On any error, writes `{"error": "..."}` to stdout and exits with code 1,
//! so the calling process always gets parseable JSON.

use std::io::Read;

fn main() {
    let mut input = String::new();
    if let Err(e) = std::io::stdin().read_to_string(&mut input) {
        println!("{}", serde_json::json!({ "error": format!("failed to read stdin: {e}") }));
        std::process::exit(1);
    }

    match quartz_json::run_json(&input) {
        Ok(json) => println!("{json}"),
        Err(e) => {
            println!("{}", serde_json::json!({ "error": e }));
            std::process::exit(1);
        }
    }
}
