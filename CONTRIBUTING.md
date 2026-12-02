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

- Instruction semantics live locally inside each ISA/VM crate under `archsem-<arch>/semantics/*.asem` (for example, `archsem-x86/semantics/` and `archsem-arm64/semantics/`). Each crate's `build.rs` uses `archsem_lang::build_support::SemanticsBuild` to compile, canonically verify, and emit Rust into `OUT_DIR` automatically during `cargo build` and `cargo test`—there are no checked-in generated `.rs` files to regenerate by hand.
- For fast standalone checking or formatting of a single `.asem` file without triggering a crate build, run `archsemc`:

  ```sh
  cargo run -p archsemc -- check archsem-x86/semantics/<name>.asem
  cargo run -p archsemc -- fmt --check archsem-x86/semantics/<name>.asem
  ```

  The workspace conformance and drift tests (`archsem-lang/tests/semantics_conformance.rs`, `generated_x86_drift.rs`, `generated_arm64_drift.rs`, and `*_parity.rs`) also sweep `<crate>/semantics/*.asem` to verify compilation, canonical verification, and Rust emission.
- Emit architecturally undefined outputs as `choose unspecified` rather than hard-coding one host CPU's observed behavior.
- Integration tests in `archsem-ref`, `archsem-lang`, `archsem-x86`, and `archsem-capi` compile as a single `suite` binary per crate (`tests/suite.rs`); register new `tests/*.rs` files there.
- Treat serialized artifacts and external-oracle inputs as untrusted data.
- Never commit build outputs, credentials, third-party binary samples, or machine-local paths.

## Contributor License Agreement & Code of Conduct

- All external contributors must accept the [Valeria Labs Contributor License Agreement](CLA.md) before a pull request can be merged. The CLA is an Apache-style **license grant** (you keep copyright in your contribution while granting Valeria Labs perpetual open-source and commercial licensing and patent rights). Signify agreement by checking the CLA box in the pull request template or commenting `I have read the CLA Document and I hereby sign the CLA` on the pull request; the automated `CLA` workflow verifies this check on every PR.
- Participation in this project is governed by our [Code of Conduct](CODE_OF_CONDUCT.md).
- Outbound repository distributions remain licensed under the [MIT License](LICENSE) (with [`archsem-symex`](archsem-symex/README.md)'s noncommercial solver dependency explicitly isolated from `default-members`).
