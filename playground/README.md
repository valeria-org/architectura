# Architectura Bytecode Explorer (`playground/`)

Self-contained WebAssembly playground for lifting, simplifying, and inspecting machine code and VM bytecode directly in the browser with zero backend server or npm build step.

## Features

- **Architectures**: `x86-64` (`LONG64`), `x86-32` (`PROT32`), `x86-16` (`REAL16`), `AArch64` (`A64`), `EVM` (`Osaka` CFG), and `WebAssembly` (full `.wasm` modules or auto-wrapped raw function bodies).
- **Lifted IR & Simplification**: Side-by-side raw vs. simplified RTL with human-readable architectural register names, fired `RuleId` rewrite counts, value aliases, and terminal `ControlEffect`.
- **Known Bits & Value Ranges**: Per-SSA-value `0`/`1`/`?` bit patterns, known-zero/known-one hex masks, constant values, unsigned `[min, max]` ranges, and `choice_dependent` / `may_be_invalid` indicators.
- **Demanded Bits & Register Bit Effects**: Backward `DemandMask` masks, register read demands, and parent-coordinate register write facts (`written_mask`, `preserved_mask`, `known_zero_mask`, `known_one_mask`).
- **Fidelity, Effects & `SemProgram`**: `SemanticFidelity` classification, memory/register/choice `EffectSummary`, rendered `.asem` `SemProgram` micro-ops, and collapsible `ActionRecorder` canonical JSON.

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
