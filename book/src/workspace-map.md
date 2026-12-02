# Workspace & Crate Map

Architectura is organized as a modular Cargo workspace (`edition = "2024"`, MSRV **1.88**). A plain `cargo build` or `cargo check` operates only on `default-members`—the environment-independent portable crates—so checking the workspace never unexpectedly pulls LLVM or optional external tooling.

## Crate Reference

### Core & IR Layers

| Crate | Purpose | Default Features | Optional Features | License |
| --- | --- | --- | --- | --- |
| `archsem-core` | `IrEmitter` trait, `SemProgram` micro-op VM & verifier, `ArchManifest`, `DecodeContext`, `ControlEffect` / `SemanticControl`, `Choice`, `OpaqueIntrinsic`, canonical wire encoder | `[]` | `serde` (RON/JSON artifact loading & serialization) | MIT |
| `archsem-record` | `IrEmitter` action-stream recorder producing validated `RecordedInstruction` traces | `[]` | `serde` | MIT |
| `archsem-ir` | `RtlEmitter`, `Fragment`, `Function` CFG discovery, `OriginGraph` provenance, `SemanticFidelity`, backward slicing, effect summaries, register & memory SSA, replay | `[]` | — | MIT |
| `archsem-simplify` | Self-contained 1–512-bit known-bits, demanded-bits, and effect-aware integer simplification over `archsem-ir` | `[]` | — | MIT |
| `archsem-ref` | Independent bounded concrete reference executor (`ConcreteEnvironment`, `ReferenceEmitter`) | `[]` | `arm64-guest` (links `archsem-arm64/farm64`) | MIT |
| `archsem-symex` | Bounded symbolic execution, concolic execution, proof obligations, and validation artifacts (backed by `bitwright`) | `[]` | `serde`, `transform-check` | MIT + **`bitwright` (`PolyForm-Noncommercial-1.0.0`)** |
| `archsem-llvm` | Reference LLVM 21.1 IR emitter (`LlvmEmitter` via `llvm-sys`) and SSA replay sink (host-only, `publish = false`) | `[]` | — | MIT |

### Architecture Frontends

| Crate | Target Architecture | Default Features | Optional Features | External Decoder / Runtime | License |
| --- | --- | --- | --- | --- | --- |
| `archsem-x86` | x86 (16/32/64-bit) | `[]` | `iced` (`iced-x86`) | `iced-x86` (`1.21`, `mvex`) | MIT |
| `archsem-arm64` | AArch64 (A64, SIMD, SVE/SME, system) | `[]` | `farm64` (`fARM64`) | `fARM64` | MIT |
| `archsem-wasm` | WebAssembly modules & functions | Enabled (`wasm`) | — | `fWASM` | MIT |
| `archsem-evm` | Ethereum Virtual Machine bytecode | Enabled (`evm`) | — | `evm-disassembler` | MIT |
| `archsem-cil` | ECMA-335 (.NET CIL) PE images & methods | Enabled (`cil`) | — | `cildec`, `fNET` | MIT |
| `archsem-lua` | Lua 5.1–5.4 & LuaJIT bytecode chunks | Enabled (`lua`) | `runtime` (`archsem-ref`) | `fLUA` | MIT |
| `archsem-python` | Experimental CPython 3.11.9 wordcode handler subset | `[]` | `python` | Self-contained wordcode decoder | MIT |

### Bindings, Authoring Tooling & Verification

| Crate | Role | Host-only / Publishable | License |
| --- | --- | --- | --- |
| `archsem-capi` | C ABI (`archsem.h`), C++17 header (`archsem.hpp`), CMake target `archsem::archsem` | Native library (`publish = false`); optional `symex` feature | MIT (with `symex`: links `bitwright` under `PolyForm-Noncommercial-1.0.0`) |
| `archsem-lang` | Asem compiler library (lexer, parser, lowerer, Rust & `.asemc` emitter, `SemanticsBuild` for `build.rs`) | Publishable (`MIT`, build-dependency of ISA/VM crates) | MIT |
| `archsemc` | Asem compiler CLI (`check`, `build`, `fmt`, `schematic`) | Host-only (`publish = false`) | MIT |
| `archsem-lsp` | Language Server Protocol server for `.asem` files | Host-only (`publish = false`) | MIT |
| `archsem-export` | Machine-readable JSON exporter for semantic tables and coverage catalogs | Host-only (`publish = false`) | MIT |
| `archsem-uops-info` | Offline importer for pinned `uops.info` XML snapshots | Host-only (`publish = false`) | MIT |
| `archsem-conformance` | Shared cross-component conformance corpus, adversarial fixtures, and `external_oracle` sidecar protocol | Publishable (`MIT`) | MIT |
| `archsem-examples` | Runnable target-neutral public API examples | Workspace examples (`publish = false`) | MIT |
| `archsem-benchmarks` | Deterministic provider-pipeline performance baselines | Workspace bench (`publish = false`) | MIT |

> [!TIP]
> `editors/zed/asem` is a `wasm32-wasip2` Zed editor extension built independently by Zed's extension builder (excluded from the Cargo workspace so `cargo` does not descend into it automatically).

## Platform & WebAssembly Portability

- **MSRV:** Rust `1.88.0` (`rust-version = "1.88"`).
- **Portable Host Platforms:** Linux, macOS, and Windows.
- **WebAssembly Targets:** All core portable crates (`archsem-core`, `archsem-record`, `archsem-ir`, `archsem-simplify`, `archsem-symex`, `archsem-ref`, `archsem-conformance`, `archsem-x86`, `archsem-arm64`) compile cleanly for both `wasm32-unknown-unknown` and `wasm32-wasip1` (with `--all-features`):

```bash
cargo check --locked --target wasm32-unknown-unknown --all-targets --all-features \
  -p archsem-core -p archsem-record -p archsem-ir -p archsem-simplify \
  -p archsem-symex -p archsem-ref -p archsem-conformance -p archsem-x86 -p archsem-arm64
```

- **Host-Only Surfaces:** `archsem-llvm` (requires LLVM 21.1 `llvm-config` on `PATH`), `archsemc`, `archsem-lsp`, `archsem-export`, `archsem-uops-info`, `archsem-benchmarks`, fuzzers (`fuzz/`), and native hardware differential tests are host-only. (`archsem-lang` is a publishable `[build-dependencies]` crate invoked by each ISA/VM crate's `build.rs`.)

## Licensing Summary

| Scope | License | Notes |
| --- | --- | --- |
| Workspace default & all crates except `archsem-symex` | **MIT License** (`Copyright (c) 2026 valeria-org`) | Permissive commercial and noncommercial use |
| `archsem-symex` & `archsem-capi` (`symex` / `ARCHSEM_SYMEX=ON`) | MIT wrapper + **`bitwright`** (`PolyForm-Noncommercial-1.0.0`) | `bitwright` is free for noncommercial use; commercial use requires a license from its licensor |
| Formal proofs (`formal/`) | MIT | Pinned to Lean `4.32.0`, stdlib-only |
