# Contributing to Architectura

Thank you for helping improve Architectura. Contributions should preserve the explicit semantic, validation, and resource-limit contracts documented in [The Architectura Book](book/src/SUMMARY.md).

## Development Setup

The workspace supports Rust `1.100.0` and later:

```sh
rustup toolchain install 1.100.0 --profile minimal --component rustfmt --component clippy
rustup target add wasm32-unknown-unknown wasm32-wasip1 --toolchain 1.100.0
```

Before opening a pull request, run:

```sh
cargo +1.100.0 fmt --all -- --check
cargo +1.100.0 test --locked
cargo +1.100.0 test --locked --workspace --features architectura/full,architectura-core/serde,architectura-lang/serde,archsem-capi/symex
cargo +1.100.0 clippy --locked --workspace --all-targets --features architectura/full,architectura-core/serde,architectura-lang/serde,archsem-capi/symex -- -D warnings
cargo +1.100.0 check --locked --target wasm32-unknown-unknown -p architectura-core -p architectura \
  --features architectura-core/serde,architectura/ir,architectura/simplify,architectura/record,architectura/reference,architectura/symex,architectura/x86-semantics,architectura/arm64-semantics,architectura/serde
```

LLVM 21 (`architectura --features llvm`), Lean 4 (`formal/`), CMake (`archsem-capi`), fuzzing (`fuzz/`), and deterministic performance baselines (`archsem-benchmarks`) run as dedicated CI jobs in [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

## Authoring Instruction Semantics (`.asem`)

- Instruction semantics live under `architectura/semantics/<arch>/*.asem` (for example, `architectura/semantics/x86/` and `architectura/semantics/arm64/`). `architectura/build.rs` uses `architectura_lang::build_support::SemanticsBuild` to compile, canonically verify, and emit Rust into `OUT_DIR` automatically during `cargo build` and `cargo test`—there are no checked-in generated `.rs` files to regenerate by hand.
- For fast standalone checking or formatting of a single `.asem` file without triggering a crate build, run `archsemc`:

  ```sh
  cargo run -p archsemc -- check architectura/semantics/x86/<name>.asem
  cargo run -p archsemc -- fmt --check architectura/semantics/x86/<name>.asem
  ```

  The workspace conformance and drift tests (`architectura-lang/tests/semantics_conformance.rs`, `generated_x86_drift.rs`, `generated_arm64_drift.rs`, and `*_parity.rs`) also sweep `architectura/semantics/<arch>/*.asem` to verify compilation, canonical verification, and Rust emission.
- Emit architecturally undefined outputs as `choose unspecified` rather than hard-coding one host CPU's observed behavior.
- Integration test suites in `architectura` (`tests/reference/suite.rs`, `tests/x86/suite.rs`), `architectura-lang` (`tests/suite.rs`), and `archsem-capi` (`tests/suite.rs`) group submodules into consolidated suite binaries; register new submodule files in the corresponding `suite.rs` or `architectura/Cargo.toml`.
- Treat serialized artifacts and external-oracle inputs as untrusted data.
- Never commit build outputs, credentials, third-party binary samples, or machine-local paths.

## Contributor License Agreement & Code of Conduct

- All external contributors must accept the [Valeria Labs Contributor License Agreement](CLA.md) before a pull request can be merged. The CLA is an Apache-style **license grant** (you keep copyright in your contribution while granting Valeria Labs perpetual open-source and commercial licensing and patent rights). Signify agreement by checking the CLA box in the pull request template or commenting `I have read the CLA Document and I hereby sign the CLA` on the pull request; the automated `CLA` workflow verifies this check on every PR.
- Participation in this project is governed by our [Code of Conduct](CODE_OF_CONDUCT.md).
- Outbound repository distributions and all workspace dependencies (including `bitwright`) are licensed under the [MIT License](LICENSE) (with `evm-disassembler` licensed under `MIT OR Apache-2.0`).
