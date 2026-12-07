# Changelog

All notable changes to Architectura will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Bit facts for opaque register effects:** `register_bit_effects`, `RegisterBitAnalysis` and `analyze_demanded_bits` now accept instructions whose opaque boundary declares register effects (for example `retf`), instead of refusing them. `RegisterBitEffects::opaque_register_effects` lists those effects in program order.
- **Bit facts for REP string instructions:** `ir::lift_repeat_part` lifts the body and latch of a repeat instruction. `simplify::repeat_register_bit_effects` and `RepeatBitAnalysis` summarize the root, body and latch together, for any iteration count.

### Fixed

- **x86 privileged instructions raise their documented exceptions:**
  - `MOV` to or from a control or debug register is #GP(0) outside CPL 0, and a debug-register access is #DB while DR7.GD is set. Loads into CR/DR cross an opaque boundary that keeps their reserved-bit checks and side effects explicit.
  - `RDTSC`/`RDTSCP` are #GP(0) at CPL > 0 under CR4.TSD.
  - `SLDT`/`STR`/`SMSW`/`SGDT`/`SIDT` are #GP(0) at CPL > 0 under CR4.UMIP.
  - `RDMSR`/`WRMSR`/`CLTS`/`LMSW` are #GP(0) outside CPL 0.
  - `XGETBV`/`XSETBV` are #UD without CR4.OSXSAVE, and `XSETBV` is #GP(0) outside CPL 0.
- **x86 VMREAD/VMWRITE flags:** they set CF/ZF from the VMX status and clear PF/AF/SF/OF, instead of clobbering every flag. VMREAD writes its destination only on success.
- **x86 `LOCK INC`/`LOCK DEC`:** they no longer read and rewrite CF, matching the unlocked forms.

## [0.1.1] - 2026-12-03

### Changed

- **MIT-licensed `bitwright` (`0.32.36`) & default-on `symex`:** Upgraded `bitwright` to `0.32.36` (MIT) and enabled bounded symbolic and concolic execution (`symex`) by default in both `architectura` and `archsem-capi` (`ARCHSEM_SYMEX=ON` in CMake). Every workspace crate and dependency is now MIT-licensed (`evm-disassembler` dual-licensed under `MIT OR Apache-2.0`).
- **MSRV `1.100`:** Updated workspace Minimum Supported Rust Version to `1.100` to match `bitwright 0.32.36`.
- **`architectura-lang` structured AST emitter:** Refactored generated Rust semantics rendering to construct structured `syn`/`quote` syntax trees formatted via `prettyplease`.

## [0.1.0] - 2026-12-02

### Added

- **`architectura-core`:** Target-neutral `IrEmitter` trait, verified `SemProgram` micro-op VM, typed `DecodeContext`, guest memory/atomic/fault/transaction contracts, `OpaqueIntrinsic` descriptors, and scoped `Choice` / `ChoiceBindingEnvironment` support.
- **`architectura` (`ir` & `simplify`):** Typed backend-neutral RTL/SSA (`Fragment`, `Function`), reachable CFG lifting, `OriginGraph` provenance, `SemanticFidelity` tracking, backward slicing, register/memory SSA, effect-aware integer simplification, and Lean 4 simplifier proofs (`formal/`).
- **Execution & recording backends (`architectura`):** Concrete reference execution (`reference`), bounded symbolic and concolic execution with proof-obligation export (`symex`), deterministic action-stream recording (`record`), and LLVM 21 IR lowering (`llvm`), with optional `scripts/setup-llvm.ps1` / `scripts/setup-llvm.sh` that find and check a local LLVM install and set `LLVM_SYS_211_PREFIX`.
- **Native & bytecode frontends (`architectura`):** x86/x86-64 (`x86` / `x86-semantics`), AArch64 including SVE/SME scalable state (`arm64` / `arm64-semantics` / `arm64-guest`), WebAssembly (`wasm`), Ethereum Virtual Machine (`evm`), ECMA-335 CIL (`cil`), Lua 5.1–5.4 / LuaJIT 2.1 (`lua` / `lua-runtime`), and CPython 3.11.9 wordcode (`python`).
- **Asem toolchain & native C/C++ API:** `.asem` source compiler and parallel `build.rs` generator (`architectura-lang`, `archsemc`), LSP server (`archsem-lsp`), Zed extension (`editors/zed/asem`), JSON table exporter (`archsem-export`), and C/C++17 native library (`archsem-capi`).

[0.1.1]: https://github.com/valeria-org/architectura/releases/tag/v0.1.1
[0.1.0]: https://github.com/valeria-org/architectura/releases/tag/v0.1.0
