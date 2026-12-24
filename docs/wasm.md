# WebAssembly build

`crates/quartz-wasm` compiles the [JSON bridge](json-bridge.md) to
`wasm32-unknown-unknown`, so Quartz runs in a browser without a server.

```js
import init, { solve } from './quartz_wasm.js';
await init();                       // fetches quartz_wasm_bg.wasm
const result = JSON.parse(solve(JSON.stringify(spec)));
if (result.error) { /* invalid spec or compile error */ }
```

`solve` never throws for a bad spec: errors come back as `{"error": "..."}`.

## Build

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.115 --locked   # must equal the version in Cargo.lock
cargo build -p quartz-wasm --target wasm32-unknown-unknown --profile wasm-release
wasm-bindgen --target web --out-dir pkg target/wasm32-unknown-unknown/wasm-release/quartz_wasm.wasm
```

The `wasm-release` profile (workspace `Cargo.toml`) optimises for size. The
module is about 565 kB, 215 kB with gzip.

Always build with `-p quartz-wasm`. A workspace build would try to compile the
Python bindings for the wasm target.

## Tests

```sh
cargo test -p quartz-wasm                                   # native
cargo test -p quartz-wasm --target wasm32-unknown-unknown   # in Node, through wasm-bindgen-test-runner
```

The second form solves a quadratic program, a second-order cone problem and a
batch inside the module. `.cargo/config.toml` sets the runner.

## What differs from a native build

- **One thread.** `quartz-json` is built without its `parallel` feature, so
  batches and frontiers run one item after the other. Run the module in a
  web worker to keep the page responsive.
- **No clock in batch mode.** `std::time::Instant` panics on this target;
  `wall_time_s` is 0. Per-solve `solve_time_s` works (Clarabel uses
  `performance.now()` through `web-time`), so the environment must have a
  global `performance`: browsers, workers and Node do.
- **Clarabel only.** OSQP is C code and is not built.
- **A panic ends the module.** The profile aborts on panic. Recreate the
  worker after an exception.

Measured in Node on a 25-asset universe: about 1 ms per solve, 21 ms for a
batch of 25.
