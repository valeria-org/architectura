# Architectura Semantics Playground (`playground/`)

Self-contained WebAssembly sandbox for lifting instruction sequences, visualizing multi-stage simplification (including dead flag removal and flag fusion), and concretely stepping through machine code and VM bytecode directly in the browser with zero backend server or npm build step.

## Features

- **Architectures**: `x86-64` (`LONG64`), `x86-32` (`PROT32`), `x86-16` (`REAL16`), `AArch64` (`A64`), `EVM` (`Osaka` CFG), and `WebAssembly` (full `.wasm` modules or auto-wrapped raw function bodies).
- **Multi-Instruction Sequence Interaction & 4-Stage Simplification**: Lifts full sequences into `architectura::ir::Function` CFGs and captures inspectable snapshots across **Stage 0 (Raw Lifted)** → **Stage 1 (Local Simplify)** → **Stage 2 (Forward & SCCP)** → **Stage 3 (Flag Fusion & Dead Flag Removal)**, with toggleable ghosted/removed diff views and Exit-Liveness controls.
- **4 Interactive Views (Sequence & Single-Instruction Scope)**:
  1. **Storyboard** — ordered operations grouped by basic block, colored input chips, "What It Modifies" panel, and live dependency tracing.
  2. **Flow Graph** — pan/zoom SVG Bezier interaction graphs across instructions (showing register flow, flag flow, and overwritten dead writes) and 3-column single-instruction graphs.
  3. **Spec & Matrix** — structured readable operations synced with a zero-crossing *Modifies × Reads* table.
  4. **Bit-Level RTL** — zoomable unified whole-sequence RTL dataflow graph across basic blocks with cross-instruction handoff wires and causal-cone tracing, plus synced single-instruction RTL DAG, raw vs. simplified diff, fired `RuleId` rewrites, Known Bits (`0`/`1`/`?`), Demanded Bits, parent register write masks (`ZeroExtend`/`Merge`), `Choice` / `Fidelity` / `Memory` contracts, `SemProgram`, and `ActionRecorder` JSON.
- **Concrete Execution & Stepper Sandbox (`architectura::reference`)**: 32 curated presets (49 runnable concrete scenarios) across all 6 targets, plus live register/flag/memory initialization and forward/backward stepping with `old → new` deltas, branch outcomes, traps, and observed choices.

## Building & Running Locally

Ensure Rust `1.100.0` and the `wasm32-unknown-unknown` target are installed:

```sh
rustup target add wasm32-unknown-unknown
cargo build --manifest-path playground/Cargo.toml --target wasm32-unknown-unknown --release
```

Copy the compiled WebAssembly module alongside the static frontend and serve over HTTP:

```sh
cp playground/target/wasm32-unknown-unknown/release/architectura_playground.wasm playground/web/
python3 -m http.server --directory playground/web 8080
```

Then open `http://localhost:8080`.

## Running Tests

```sh
cargo test --manifest-path playground/Cargo.toml
```
