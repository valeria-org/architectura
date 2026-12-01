# Contributing to Architectura

Thank you for helping improve Architectura (`archsem`). Contributions should preserve the explicit semantic, validation, and resource-limit contracts documented in [The Architectura Book](book/src/SUMMARY.md).

## Development Setup

The workspace supports Rust `1.88.0` and later:

```sh
rustup toolchain install 1.88.0 --profile minimal --component rustfmt --component clippy
rustup target add wasm32-unknown-unknown wasm32-wasip1 --toolchain 1.88.0
```

Before opening a pull request, run:

```sh
cargo +1.88.0 fmt --all -- --check
cargo +1.88.0 test --locked
cargo +1.88.0 test --locked --workspace --all-targets --all-features --exclude archsem-llvm
cargo +1.88.0 clippy --locked --workspace --all-targets --all-features --exclude archsem-llvm -- -D warnings
cargo +1.88.0 check --locked --target wasm32-unknown-unknown --all-targets --all-features \
  -p archsem-core -p archsem-record -p archsem-ir -p archsem-simplify -p archsem-symex \
  -p archsem-ref -p archsem-conformance -p archsem-x86 -p archsem-arm64
```

LLVM 21 (`archsem-llvm`), Lean 4 (`formal/`), CMake (`archsem-capi`), fuzzing (`fuzz/`), and deterministic performance baselines (`archsem-benchmarks`) run as dedicated CI jobs in [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

## Authoring Instruction Semantics (`.asem`)

- Instruction semantics live in `semantics/<arch>/*.asem` and compile into checked-in Rust modules via `archsemc`. Never hand-edit generated `*_programs.rs` files:

  ```sh
  cargo run -p archsemc -- build --emit rust \
    --out archsem-x86/src/generated/<name>_programs.rs --write semantics/x86/<name>.asem
  ```

  Use `--check` instead of `--write` to verify without writing. The workspace drift tests (`archsem-lang/tests/*_parity.rs` and `generated_x86_drift.rs`) verify that checked-in generated modules match their `.asem` sources.
- Emit architecturally undefined outputs as `choose unspecified` rather than hard-coding one host CPU's observed behavior.
- Integration tests in `archsem-ref`, `archsem-lang`, `archsem-x86`, and `archsem-capi` compile as a single `suite` binary per crate (`tests/suite.rs`); register new `tests/*.rs` files there.
- Treat serialized artifacts and external-oracle inputs as untrusted data.
- Never commit build outputs, credentials, third-party binary samples, or machine-local paths.

## License

Contributions are accepted under the project's [MIT License](LICENSE).
