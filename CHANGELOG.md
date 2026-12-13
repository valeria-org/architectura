# Changelog

All notable changes to Architectura will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.6.0] - 2026-12-13

- Upgrade direct dependencies on `architectura`, `architectura-core` and `architectura-lang` together to `0.6`. Rust defaults and the C ABI are unchanged.
- Enable the experimental `pcode` feature separately from `full` to export raw P-Code for a subset of little-endian AArch64 instructions. The [Ghidra pilot](experiments/ghidra/README.md) and [borrowed IR study](experiments/foreign-ir/traversal.md) remain repository experiments.
- Trace individual memory bytes in the playground. Query overlapping stack stores, forward fully known loads and retain [fixed-image byte dependencies](docs/byte-provenance.md) when instruction effects become dead. Memory specialization remains opt-in.
- Update optional symbolic execution and the standalone validation hosts to Bitwright 0.34.0. Consumers using `symex-interop` must align their direct Bitwright dependency. See the [migration guide](docs/symbolic-execution.md#bitwright-034).
- Reduce cold symbolic simplification work by checking fault predicates only when a replacement needs validation and reusing temporary buffers within each call. See the [signed division measurements](experiments/bitwright/division.md).
- Scope cached facts to their arena. Preserve contradictory paths and reject malformed symbolic extension results. Allow interrupted rewrites and saturation to be retried after increasing their budgets.
- Replay sampled counterexamples against original terms, disambiguate choice labels, and preserve both correlated choice domains and rotation semantics in SMT-LIB export.
- Paired SMT-LIB queries now compare validity without assuming both outputs are defined. Set `smtlib.assert_definedness_roots = true` only for equivalence on the common defined domain. Single-obligation export is unchanged.

## [0.5.0] - 2026-12-12

- Upgrade direct dependencies on `architectura`, `architectura-core` and `architectura-lang` together to `0.5`.
- **Breaking Rust default change.** Enable `symex` explicitly to keep using `architectura::symex`. The `full` and `transform-check` features still enable it. The standalone C and C++ wrapper retains its default and now excludes Bitwright when built with `ARCHSEM_SYMEX=OFF`. See the [migration guide](docs/symbolic-execution.md).
- Added experimental `symex-interop` for scalar observations in a host-owned Bitwright context. Custom operation checks are cached per expression arena. Oversized exhaustive proof requests fall back to bounded refutation instead of wrapping a 64-bit assignment count.

## [0.4.0] - 2026-12-12

### Added

- The Apple AMX model now supports `architectura::arm64::apple::Generation::M5` and generation 5 in the C binding. M5 Pro measurements show that GENLUT selectors 0–6 preserve the register file and selectors 7–15 perform lookups. Operations without a measured difference use the M4 model.

### Changed

- Upgrade direct dependencies on `architectura`, `architectura-core` and `architectura-lang` together to `0.4`. Rust code that exhaustively matches the Apple `Generation` enum must handle `M5`.
- Known-bit analysis now covers widths through 2,048 bits. For widths above 512, use `KnownBits::from_full_masks`, `unsigned_min_full_limbs` and `unsigned_max_full_limbs`. The original eight-limb getters return only the low 512 bits. The `ExactBitVec` limit remains 512 bits.
- Regenerate derived semantic tables and review snapshot changes. The ARM64 export preserves all 11,388 record keys and changes 154 semantic definitions.
- **Default AArch64 decode features (`architectura::lifter`, C API):** A lifter built without an explicit extension list no longer enables the opt-in `gcs`, `apple_apflg`, `apple_prsv`, `apple_afp`, `apple_afp_fmul` and `apple_afp_minmax` features (`arm64::ARM64_OPT_IN_FEATURES`). In 0.3.0 the default set enabled them, so ordinary `RET`, `ADDS`, `AXFLAG`, `FMIN` and similar instructions required guarded-stack or Apple guest state. Name these extensions explicitly to select those profiles.

### Fixed

- AArch64 scalar SIMD writes, including FCSEL and FMOV, and narrow SIMD loads now clear inactive bits of the parent Q register. Memory indexing respects XZR and WZR. Indexed SME2 multiply broadcasts within each 128-bit segment.
- Corrected AArch64 alternative floating-point denormal handling, Apple AMX default NaNs and reference execution of signed and unsigned atomic min/max operations.
- **APX extended EVEX instructions (`architectura::x86`):** Existing EVEX (AVX-512, AVX10, FP16) instructions now decode with the Intel APX GPR extensions: EVEX.R4 for a GPR in ModRM.reg, EVEX.B4 for a GPR in ModRM.rm or the base, and EVEX.X4 (`~EVEX.U`) for the index. These encodings previously lifted as `#UD`. EVEX.U clear with a register ModRM.rm remains `#UD`; unused B4 and X4 bits are ignored, as the APX specification states.
- **PCMPESTRI/PCMPESTRM/PCMPISTRI/PCMPISTRM activation checks (`architectura::x86`):** The legacy SSE4.2 forms now raise `#UD` when `CR0.EM` is set or `CR4.OSFXSR` is clear and `#NM` when `CR0.TS` is set, and the VEX forms apply the AVX `XCR0`/`CR4.OSXSAVE` check, matching the rest of the audited SSE and AVX instructions (Intel SDM Exceptions Type 4). Standalone consumers must initialize these control registers for the string-compare instructions too.

## [0.3.0] - 2026-12-09

### Added

- **Expanded AArch64 guest semantics and Apple Silicon profiles (`architectura::arm64`, `architectura::reference`):** Opt-in reference policies for PAC, BTI, GCS (procedure calls, stack pointers, controls, exception entry and return), DAIF, NZCV, stack selection, AT/`PAR_EL1` translation, RCW/RCWS masks and translated RCW, LS64 traps, wait traps, `RPRFM`, ESB, and the Transactional Memory Extension (`aarch64_flat_tme`). Apple profiles add MUL53, APFLG, scalar AFP and parent preservation, GXF transitions, WKDM (including the QEMU-T8030 compatibility subset), `AT_AS1ELx`, `SDSB`, and `DC INCPA4K`. See the [AArch64 frontend guide](book/src/frontends/arm64.md).

### Changed

- Audited x86 and x86-64 instruction semantics, added APX and other instruction forms, and exposed processor-specific behavior as selectable machine-profile choices. See the [x86 consumer upgrade guide](book/src/frontends/x86.md#updating-to-the-x86-semantics-audit) for dependencies, native and WebAssembly builds, and artifact compatibility.
- Semantic artifact envelopes now use version `1.1` and `.asemc` packages use version `6`. Update readers before distributing new artifacts. Older artifacts retain their original semantics when accepted by the new readers.
- **SemVer bump to `0.3.0` (upgrade notes from `0.2.x`):**
  - `architectura-core`: Added `MemoryEventDescriptor::writeback_on_failure`; code that constructs `MemoryEventDescriptor` or `ProgramMemoryEffect` by literal must initialize it. `ARCHSEM_ARTIFACT_VERSION` is `1.1` and `ASEMC_VERSION` is `6`.
  - `architectura`: Added fields to the AArch64 reference `Bindings`; `reference::aarch64_walk::Stage1Fault` is now `TranslationFault` (the old name remains an alias).
  - `archsem-capi`: The ABI remains `4.12`.

## [0.2.0] - 2026-12-08

### Added

- **High-level Rust `Lifter` facade (`architectura::lifter`):** Ergonomic single-instruction, sequence, REP-group, and reachable-CFG lifting for x86/x86-64 and AArch64 with built-in decode context setup, validation, optional simplification, canonicalization, and audited fidelity/native-op metadata.
- **Flag-demand narrowing & condition fusion (`architectura::ir`, `architectura::simplify`, `architectura::lifter`):**
  - `RtlEmitter::with_flag_demand` / `set_flag_demand`, `LifterBuilder::flag_demand`, and backwards block-level flag-liveness (`analyze_block_flag_demand`, `lift_block_with_flag_demand`, `BlockFlagDemandOptions`) suppress dead architectural flag computation while respecting fault boundaries.
  - `RuleId::FlagConditionFusion`, 1-bit `Xor(Compare, 1)` `RuleId::CompareInversion`, `simplify::fuse_flag_conditions`, and `LifterBuilder::fuse_flag_conditions` collapse x86 `cmp`/`test` + `jcc`/`cmov`/`setcc` and AArch64 `cmp` + `b.cond` chains into direct comparisons.
- **Same-value identity in bit-fact analysis & simplification:** Repeated reads of an unmodified register slice unify to one value identity across pure nodes and `Select`, so zeroing and idempotent idioms (`xor r, r`, `sub r, r`, `cmp r, r`, `pxor`, `psub*`, `pcmpgt*`, `pcmpeq*`, `pandn`, `ptest`, `pmin*`, `and r, r`) produce exact known bits and empty read demand directly on raw and simplified fragments.
- **Bit facts for opaque register effects and REP string instructions:** `register_bit_effects`, `RegisterBitAnalysis`, and `analyze_demanded_bits` accept instructions whose opaque boundary declares register effects (`RegisterBitEffects::opaque_register_effects`). `ir::lift_repeat_part`, `simplify::repeat_register_bit_effects`, and `RepeatBitAnalysis` summarize repeat roots, bodies, and latches for arbitrary iteration counts.
- **C/C++ bit-fact API (`archsem-capi`, `ARCHSEM_ABI_MINOR_VERSION = 12`):** Exposed `RegisterBitAnalysis` and `RepeatBitAnalysis` (`archsem_fragment_bit_analysis`, `archsem_repeat_bit_analysis`, `archsem_lifter_repeat_bit_analysis`, `archsem_bit_analysis_effects`, one-shot wrappers, and C++17 wrappers in `archsem.hpp`).
- **SMT-LIB2 (`QF_BV`) export & equivalence checking (`architectura::symex::smtlib`, `archsem-export`):** Export bounded symbolic obligations as solver-neutral `QF_BV` SMT-LIB2 (verified with `z3` and `bitwuzla`), check fragment/obligation equivalence in-process via `check_obligation_equivalence`, and run `archsem-export smtlib` / `archsem-export equiv`.
- **Extended SSA replay & LLVM 21 handoffs (`architectura::ir`, `architectura::llvm`):**
  - Opt-in dynamic FP control threading on `RegisterSsaReplaySink` (`supports_dynamic_fp_control`, `emit_dynamic_fp_binop_status`, `emit_dynamic_fp_unary`, `emit_dynamic_fp_fma`) and `LlvmEmitter::with_dynamic_fp_control(bool)` lowers dynamically-rounded FP ops with live SSA `MXCSR`/`FPCR` control registers.
  - Opt-in `LlvmEmitter::with_vector_lanes(bool)` lowers uniform packed `ExtractElement`/`InsertElement` via `<N x iE>` `bitcast` + `extractelement`/`insertelement`.
  - Register-SSA replay in `LlvmEmitter` now lowers `SsaTerminator::Trap`, `ConditionalTrap`, and `Stop` via `@archsem.trap.<kind>[.imm<bits>]`, `@archsem.stop.halt`/`wait`, and bare `unreachable` for `ArchitecturallyUnreachable`.
- **Architecture-neutral native-op identities (`architectura::native_op`, `x86::native_op`, `arm64::native_fp`):** `NativeOpIdentity`, `NativeOpFamily` (`FloatingPoint`, `BitManip`, `SaturatingArith`), and `NativeControlDependency` expose exact `MXCSR`/`FPCR` control masks and FP status behavior on `InstructionMetadata::native_op`.
- **Expanded x86 & AArch64 semantics coverage:** Full user-mode x86 corpus forms, audited x86 integer/x87/SIMD/AVX-512 semantics, and expanded AArch64 semantics with verified translation ordering and `arm64::native_fp` tables.

### Changed

- **SemVer bump to `0.2.0` (upgrade notes from `0.1.x`):**
  - `architectura-core`: Added fields to `MemoryAccessRequest` and `ProgramMemoryEffect`; added `OwnedMicroOp::StoreExclCond` and `TransactionModel::Aarch64StructuredStore`.
  - `architectura-lang`: Added `PredExpr::MemoryBaseIs`.
  - `architectura`: Added fields to `ReplayCapabilities`, `RegisterBitEffects`, `Bindings`, `ExceptionalMemoryState`, `StateDelta`, `MemoryDelta`, `MemoryWriteFragment`, and trace/error variants; added variants to `MemoryTokenSite`, `SsaDefSite`, `arm64::decoder_extensions::Form`, `arm64::sve::AccessKind`, and `RuleId::FlagConditionFusion`; updated `arm64::scalable::program_for_view` to take `(insn, vector_overlap)`.
  - `architectura::llvm`: `LlvmEmitter` register-SSA replay now lowers `Trap`, `ConditionalTrap`, and `Stop` terminators directly through `@archsem.trap.*` / `@archsem.stop.*` / `unreachable` instead of returning `Err(LlvmSsaError::UnsupportedTrap)` / `Err(LlvmSsaError::UnsupportedStop)`.
  - `archsem-capi`: Bumped `ARCHSEM_ABI_MINOR_VERSION` from `11` to `12` (additive; existing minor-11 consumers remain binary-compatible).

### Fixed

- **AArch64 fixed-point `SCVTF`/`UCVTF`/`FCVTZS`/`FCVTZU` (`#fbits`) lowered concretely ([#16](https://github.com/valeria-org/architectura/issues/16)):** Replaced the unmodeled value-producing `aarch64.{scvtf,ucvtf,fcvtzs,fcvtzu}.fixed` opaque intrinsics with exact concrete semantics across scalar GPR<->FP (`H`/`S`/`D` x `W`/`X`), AdvSIMD scalar (`H`/`S`/`D`), and AdvSIMD vector (`4H`/`8H`/`2S`/`4S`/`2D`) forms, honoring `FPCR` rounding/flush/trap modes with zero double-rounding, handling half-precision `aarch64.{scvtf,ucvtf}.fixed.effects` traces natively in `reference::aarch64::fp_effects` and `archsem-capi` `Machine`, and adding `arm64::fp_values::{ieee_to_fixed, ieee_from_fixed}`.
- **x86 privileged instructions raise their documented exceptions:**
  - `MOV` to or from a control or debug register is #GP(0) outside CPL 0, and a debug-register access is #DB while DR7.GD is set. Loads into CR/DR cross an opaque boundary that keeps their reserved-bit checks and side effects explicit.
  - `RDTSC`/`RDTSCP` are #GP(0) at CPL > 0 under CR4.TSD.
  - `SLDT`/`STR`/`SMSW`/`SGDT`/`SIDT` are #GP(0) at CPL > 0 under CR4.UMIP.
  - `RDMSR`/`WRMSR`/`CLTS`/`LMSW` are #GP(0) outside CPL 0.
  - `XGETBV`/`XSETBV` are #UD without CR4.OSXSAVE, and `XSETBV` is #GP(0) outside CPL 0.
- **x86 VMREAD/VMWRITE flags:** they set CF/ZF from the VMX status and clear PF/AF/SF/OF, instead of clobbering every flag. VMREAD writes its destination only on success.
- **x86 `LOCK INC`/`LOCK DEC`:** they no longer read and rewrite CF, matching the unlocked forms.
- **Workspace hygiene:** Fixed workspace formatting and strict Rust 1.100 clippy warnings (including LLVM 21 targets).

## [0.1.1] - 2026-12-03

### Changed

- Upgraded `bitwright` to the MIT-licensed `0.32.36` release and enabled bounded symbolic and concolic execution (`symex`) by default in both `architectura` and `archsem-capi` (`ARCHSEM_SYMEX=ON` in CMake).
- **MSRV `1.100`:** Updated workspace Minimum Supported Rust Version to `1.100` to match `bitwright 0.32.36`.
- **`architectura-lang` structured AST emitter:** Refactored generated Rust semantics rendering to construct structured `syn`/`quote` syntax trees formatted via `prettyplease`.

## [0.1.0] - 2026-12-02

### Added

- **`architectura-core`:** Target-neutral `IrEmitter` trait, verified `SemProgram` micro-op VM, typed `DecodeContext`, guest memory/atomic/fault/transaction contracts, `OpaqueIntrinsic` descriptors, and scoped `Choice` / `ChoiceBindingEnvironment` support.
- **`architectura` (`ir` & `simplify`):** Typed backend-neutral RTL/SSA (`Fragment`, `Function`), reachable CFG lifting, `OriginGraph` provenance, `SemanticFidelity` tracking, backward slicing, register/memory SSA, effect-aware integer simplification, and Lean 4 simplifier proofs (`formal/`).
- **Execution & recording backends (`architectura`):** Concrete reference execution (`reference`), bounded symbolic and concolic execution with proof-obligation export (`symex`), deterministic action-stream recording (`record`), and LLVM 21 IR lowering (`llvm`), with optional `scripts/setup-llvm.ps1` / `scripts/setup-llvm.sh` that find and check a local LLVM install and set `LLVM_SYS_211_PREFIX`.
- **Native & bytecode frontends (`architectura`):** x86/x86-64 (`x86` / `x86-semantics`), AArch64 including SVE/SME scalable state (`arm64` / `arm64-semantics` / `arm64-guest`), WebAssembly (`wasm`), Ethereum Virtual Machine (`evm`), ECMA-335 CIL (`cil`), Lua 5.1–5.4 / LuaJIT 2.1 (`lua` / `lua-runtime`), and CPython 3.11.9 wordcode (`python`).
- **Asem toolchain & native C/C++ API:** `.asem` source compiler and parallel `build.rs` generator (`architectura-lang`, `archsemc`), LSP server (`archsem-lsp`), Zed extension (`editors/zed/asem`), JSON table exporter (`archsem-export`), and C/C++17 native library (`archsem-capi`).

[0.6.0]: https://github.com/valeria-org/architectura/releases/tag/v0.6.0
[0.5.0]: https://github.com/valeria-org/architectura/releases/tag/v0.5.0
[0.4.0]: https://github.com/valeria-org/architectura/tree/v0.4.0
[0.3.0]: https://github.com/valeria-org/architectura/releases/tag/v0.3.0
[0.2.0]: https://github.com/valeria-org/architectura/releases/tag/v0.2.0
[0.1.1]: https://github.com/valeria-org/architectura/releases/tag/v0.1.1
[0.1.0]: https://github.com/valeria-org/architectura/releases/tag/v0.1.0
