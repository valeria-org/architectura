# Workspace & Crate Map

Architectura is organized as a Cargo workspace (`edition = "2024"`, MSRV **1.88**) publishing **three crates** to `crates.io` (`architectura-core`, `architectura-lang`, and `architectura`). A plain `cargo build` or `cargo check` operates only on `default-members`—those three pure-MIT, environment-independent crates—so checking the workspace never unexpectedly pulls external decoders, LLVM, or noncommercial solver dependencies.

## Published `crates.io` Crates

| Crate | Purpose | Default Features | Optional Features | License |
| --- | --- | --- | --- | --- |
| `architectura-core` | `IrEmitter` trait, `SemProgram` micro-op VM & verifier, `ArchManifest`, `DecodeContext`, `ControlEffect` / `SemanticControl`, `Choice`, `OpaqueIntrinsic`, canonical wire encoder | `[]` | `serde` (RON/JSON artifact loading & serialization) | MIT |
| `architectura-lang` | Asem compiler library (lexer, parser, lowerer, Rust & `.asemc` emitter, parallel `SemanticsBuild` driver for `build.rs`) | `[]` | `serde` | MIT |
| `architectura` | Unified user-facing library re-exporting `architectura::core` plus IR, simplification, recording, reference execution, symbolic execution, LLVM lowering, and all native ISA / bytecode VM frontends | `["ir", "simplify", "record", "reference"]` | `x86`, `x86-semantics`, `arm64`, `arm64-semantics`, `arm64-guest`, `wasm`, `evm`, `cil`, `lua`, `lua-runtime`, `python`, `symex`, `transform-check`, `llvm`, `serde`, `full` | MIT (`symex` links `bitwright` under `PolyForm-Noncommercial-1.0.0`) |

## Modules & Features Inside `architectura`

### Core, IR & Execution Modules

| Module | Feature Flag | Purpose |
| --- | --- | --- |
| `architectura::core` | *(always enabled)* | Re-export of `architectura-core` |
| `architectura::ir` | `ir` *(default)* | `RtlEmitter`, `Fragment`, `Function` CFG discovery, `OriginGraph` provenance, `SemanticFidelity`, backward slicing, effect summaries, register & memory SSA, replay |
| `architectura::simplify` | `simplify` *(default)* | Self-contained 1–512-bit known-bits, demanded-bits, and effect-aware integer simplification over `architectura::ir` |
| `architectura::record` | `record` *(default)* | `IrEmitter` action-stream recorder producing validated `RecordedInstruction` traces (`serde` adds JSON/RON serialization) |
| `architectura::reference` | `reference` *(default)* | Independent bounded concrete reference executor (`ConcreteEnvironment`, `ReferenceEmitter`; `arm64-guest` adds AArch64 guest services) |
| `architectura::symex` | `symex` | Bounded symbolic execution, concolic execution, proof obligations, and validation artifacts (`transform-check` adds rewrite translation validation) |
| `architectura::llvm` | `llvm` | Reference LLVM 21.1 IR emitter (`LlvmEmitter` via `llvm-sys`) and Register-SSA replay sink (host-only) |

### Architecture & Bytecode Frontends

| Module | Target Architecture | Feature Flags | External Decoder / Runtime |
| --- | --- | --- | --- |
| `architectura::x86` | x86 (16/32/64-bit) | `x86` (with decoder), `x86-semantics` (data-only) | `iced-x86` (`1.21`, `mvex`) |
| `architectura::arm64` | AArch64 (A64, SIMD, SVE/SME, system) | `arm64` (with decoder), `arm64-semantics` (data-only), `arm64-guest` | `fARM64` |
| `architectura::wasm` | WebAssembly modules & functions | `wasm` | `fWASM` |
| `architectura::evm` | Ethereum Virtual Machine bytecode | `evm` | `evm-disassembler` |
| `architectura::cil` | ECMA-335 (.NET CIL) PE images & methods | `cil` | `cildec`, `fNET` |
| `architectura::lua` | Lua 5.1–5.4 & LuaJIT bytecode chunks | `lua`, `lua-runtime` (with `architectura::reference`) | `fLUA` |
| `architectura::python` | Experimental CPython 3.11.9 wordcode handler subset | `python` | Self-contained wordcode decoder |

## Native Bindings, Authoring Tooling & Workspace Suites (`publish = false`)

| Crate | Role | License |
| --- | --- | --- |
| `archsem-capi` | C ABI (`archsem.h`), C++17 header (`archsem.hpp`), CMake target `archsem::archsem`; optional `symex` feature | MIT (with `symex`: links `bitwright` under `PolyForm-Noncommercial-1.0.0`) |
| `archsemc` | Asem compiler CLI (`check`, `build`, `fmt`, `schematic`) | MIT |
| `archsem-lsp` | Language Server Protocol server for `.asem` files | MIT |
| `archsem-export` | Machine-readable JSON exporter for semantic tables and coverage catalogs | MIT |
| `archsem-uops-info` | Offline importer for pinned `uops.info` XML snapshots | MIT |
| `archsem-conformance` | Shared cross-component conformance corpus, adversarial fixtures, and `external_oracle` sidecar protocol | MIT |
| `archsem-examples` | Runnable target-neutral public API examples | MIT |
| `archsem-benchmarks` | Deterministic provider-pipeline performance baselines | MIT |

> [!TIP]
> `editors/zed/asem` is a `wasm32-wasip2` Zed editor extension built independently by Zed's extension builder (excluded from the Cargo workspace so `cargo` does not descend into it automatically).

## Platform & WebAssembly Portability

- **MSRV:** Rust `1.88.0` (`rust-version = "1.88"`).
- **Portable Host Platforms:** Linux, macOS, and Windows.
- **WebAssembly Targets:** `architectura-core` and all portable modules of `architectura` (`ir`, `simplify`, `record`, `reference`, `symex`, `x86-semantics`, `arm64-semantics`, `serde`) compile cleanly for both `wasm32-unknown-unknown` and `wasm32-wasip1`:

```bash
cargo check --locked --target wasm32-unknown-unknown -p architectura-core -p architectura \
  --features architectura-core/serde,architectura/ir,architectura/simplify,architectura/record,architectura/reference,architectura/symex,architectura/x86-semantics,architectura/arm64-semantics,architectura/serde
```

- **Host-Only Surfaces:** `architectura --features llvm` (requires LLVM 21.1 `llvm-config`), `archsemc`, `archsem-lsp`, `archsem-export`, `archsem-uops-info`, `archsem-benchmarks`, fuzzers (`fuzz/`), and native hardware differential tests are host-only. (`architectura-lang` is a publishable `[build-dependencies]` crate invoked by `architectura/build.rs`.)

## Licensing Summary

| Scope | License | Notes |
| --- | --- | --- |
| Workspace default & all crates/features except `symex` | **MIT License** (`Copyright (c) 2026 valeria-org`) | Permissive commercial and noncommercial use |
| `architectura` (`symex`) & `archsem-capi` (`symex` / `ARCHSEM_SYMEX=ON`) | MIT wrapper + **`bitwright`** (`PolyForm-Noncommercial-1.0.0`) | `bitwright` is free for noncommercial use; commercial use requires a license from its licensor |
| Formal proofs (`formal/`) | MIT | Pinned to Lean `4.32.0`, stdlib-only |
