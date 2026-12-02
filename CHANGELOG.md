# Changelog

All notable changes to Architectura (`archsem`) will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - Unreleased

### Added

- **`archsem-core`:** Target-neutral `IrEmitter` trait, verified `SemProgram` micro-op VM, typed `DecodeContext`, guest memory/atomic/fault/transaction contracts, `OpaqueIntrinsic` descriptors, and scoped `Choice` / `ChoiceBindingEnvironment` support.
- **`archsem-ir` & `archsem-simplify`:** Typed backend-neutral RTL/SSA (`Fragment`, `Function`), reachable CFG lifting, `OriginGraph` provenance, `SemanticFidelity` tracking, backward slicing, register/memory SSA, effect-aware integer simplification, and Lean 4 simplifier proofs (`formal/`).
- **Execution & recording backends:** Concrete reference execution (`archsem-ref`), bounded symbolic and concolic execution with proof-obligation export (`archsem-symex`), deterministic action-stream recording (`archsem-record`), and LLVM 21 IR lowering (`archsem-llvm`), with optional `scripts/setup-llvm.ps1` / `scripts/setup-llvm.sh` that find and check a local LLVM install and set `LLVM_SYS_211_PREFIX`.
- **Native & bytecode frontends:** x86/x86-64 (`archsem-x86`), AArch64 including SVE/SME scalable state (`archsem-arm64`), WebAssembly (`archsem-wasm`), Ethereum Virtual Machine (`archsem-evm`), ECMA-335 CIL (`archsem-cil`), Lua 5.1–5.4 / LuaJIT 2.1 (`archsem-lua`), and CPython 3.11.9 wordcode (`archsem-python`).
- **Asem toolchain & native C/C++ API:** `.asem` source compiler and parallel `build.rs` generator (`archsem-lang`, `archsemc`), LSP server (`archsem-lsp`), Zed extension (`editors/zed/asem`), JSON table exporter (`archsem-export`), and C/C++17 native library (`archsem-capi`).

[0.1.0]: https://github.com/valeria-org/architectura/releases/tag/v0.1.0
