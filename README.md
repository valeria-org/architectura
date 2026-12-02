# Architectura (`archsem`)

[![CI](https://github.com/valeria-org/architectura/actions/workflows/ci.yml/badge.svg)](https://github.com/valeria-org/architectura/actions/workflows/ci.yml)
[![MSRV](https://img.shields.io/badge/rustc-1.88%2B-blue.svg)](https://blog.rust-lang.org/2025/06/26/Rust-1.88.0/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Architectura** (`archsem`) is a standalone, IR-agnostic instruction-semantics framework for lifting, optimizing, executing, and verifying machine code and VM bytecode.

Instead of coupling instruction semantics to a single compiler or analysis IR, Architectura expresses what instructions do as verified micro-op programs (`SemProgram`) driven through a single trait, `IrEmitter`. Control transfers are returned explicitly as a `ControlEffect` rather than baked into basic-block assumptions, and architectural underspecification is represented explicitly through typed `Choice` requests rather than silent `undef` or host-CPU accidents.

- **Read the documentation:** [The Architectura Book](book/src/SUMMARY.md) (`book/`)
- **Try it in the browser:** [Architectura Bytecode Explorer](https://valeria-org.github.io/architectura/) ([`playground/`](playground/))

---

## Naming at a Glance

| Name | Role |
| --- | --- |
| **Architectura** | Project and repository (`valeria-org/architectura`) |
| **`archsem-*` / `libarchsem`** | Modular Rust crates and native C/C++ library (`archsem.h`, `archsem.hpp`) |
| **Asem** (`.asem`) | Domain-specific language for authoring verified instruction semantics (`<crate>/semantics/*.asem`, compiled at build time by `archsem-lang` via `build.rs`) |

---

## Quick Start

### Rust: Lift and Simplify x86-64 Machine Code

Add the core, architecture, neutral-IR, and simplifier crates:

```toml
[dependencies]
archsem-core = "0.1"
archsem-x86 = { version = "0.1", features = ["iced"] }
archsem-ir = "0.1"
archsem-simplify = "0.1"
```

Decode `[0x48, 0x01, 0xd8]` (`add rax, rbx`), lift it into typed neutral RTL, validate, and simplify:

```rust
use archsem_core::{
    lookup_checked, BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures,
    InsnView, LiftCtx, NoDecodeState, NoState, ResourceLimits,
};
use archsem_ir::RtlEmitter;
use archsem_simplify::simplify_fragment;
use archsem_x86::{
    decode::{sem_index, IcedX86Decoder},
    profile_of, LONG64, X86_MANIFEST, X86_SEMANTICS,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bytes = [0x48, 0x01, 0xd8]; // add rax, rbx
    let va = 0x401000;

    let features = EnabledFeatures::try_from_iter(
        (0..X86_MANIFEST.extensions.len()).map(|i| DecodeFeature(i as u16)),
        &ResourceLimits::STANDARD,
    )?;
    let decode_ctx = DecodeContext::for_manifest(
        &X86_MANIFEST,
        LONG64,
        features,
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )?;

    let insn = IcedX86Decoder.decode(&bytes, va, &decode_ctx)?.instruction;
    let entry = lookup_checked(X86_SEMANTICS, sem_index(insn.instruction()).ok_or("unrouted")?)?;

    let mut emitter = RtlEmitter::new();
    let mut state = NoState;
    let mut ctx = LiftCtx {
        emitter: &mut emitter,
        arch: &X86_MANIFEST,
        mode: LONG64,
        profile: profile_of(LONG64).ok_or("unknown mode")?,
        insn_va: insn.address(),
        next_va: insn.next_address(),
        image: None,
        binary_mode: BinaryMode::Image,
        arch_state: &mut state,
    };

    let control = archsem_x86::lift(&mut ctx, &insn, entry)?;
    let mut fragment = emitter.finish(control);
    fragment.validate()?;
    simplify_fragment(&mut fragment)?;
    Ok(())
}
```

Bytecode frontends expose single-call CFG lifters out of the box:

```rust
use archsem_evm::lift_code_cfg;

let bytecode = [0x60, 0x02, 0x60, 0x03, 0x01, 0x00]; // PUSH1 2; PUSH1 3; ADD; STOP
let lifted = lift_code_cfg(&bytecode)?;
```

### C and C++17 (`archsem-capi`)

Native C (`archsem.h`) and header-only C++17 (`archsem.hpp`) consumers link the `archsem::archsem` CMake target (see [`archsem-capi/README.md`](archsem-capi/README.md)):

```cpp
#include <archsem.hpp>

int main() {
    archsem::Lifter lifter(archsem::Arch::X86_64);
    archsem::Fragment add = lifter.lift({0x48, 0x01, 0xd8}, 0x401000); // add rax, rbx

    archsem::Machine machine(archsem::Arch::X86_64,
                             archsem::MachineFlags::ZeroRegisters | archsem::MachineFlags::ZeroMemory);
    machine.write_reg("rax", 40);
    machine.write_reg("rbx", 2);
    machine.execute(add); // rax == 42
}
```

---

## Architecture Pipeline

```text
  Machine / VM Bytes
         │
         ▼
  Typed Decoder (x86, AArch64, Wasm, EVM, CIL, Lua)
         │
         ▼
  Verified SemProgram (.asem → archsem-core VM)
         │
         ├──► RtlEmitter (archsem-ir) ──► Simplify (archsem-simplify) ──► Replay / SSA
         ├──► Reference Executor (archsem-ref)
         ├──► Bounded Symbolic Executor (archsem-symex)
         ├──► Action Stream Recorder (archsem-record)
         └──► LLVM 21 IR Adapter (archsem-llvm) / Custom IrEmitter
```

Key properties of the semantic contract:
- **Zero-IR core:** `archsem-core` depends on no compiler IR or third-party disassembler.
- **Explicit control & memory contracts:** Control flow is returned as `ControlEffect`; guest memory operations retain address/data widths, endianness, masks, guards, volatility, fault policy, ordering, and atomicity.
- **Honest underspecification:** Architecturally undefined or implementation-defined outputs emit typed `Choice` requests (`ProducedValue`, `InstructionExecution`, `ExecutionSession`, `MachineProfile`, `ExternallySupplied`) rather than silently inventing constants.
- **Machine-checked rewrites:** Core integer simplification rules in `archsem-simplify` are backed by zero-axiom Lean 4 proofs in [`formal/`](formal/).

---

## Workspace Crates

### Core & Analysis Pipeline

| Crate | Description |
| --- | --- |
| [`archsem-core`](archsem-core) | `IrEmitter` trait, micro-op VM & verifier, manifests, decode/memory/choice/fault contracts |
| [`archsem-ir`](archsem-ir) | Typed backend-neutral RTL/SSA (`Fragment`, `Function`), provenance (`OriginGraph`), fidelity, slicing, replay |
| [`archsem-simplify`](archsem-simplify) | Known-bits, demanded-bits, flag-demand narrowing, and effect-aware integer simplification |
| [`archsem-ref`](archsem-ref) | Independent bounded concrete reference execution |
| [`archsem-symex`](archsem-symex) | Bounded symbolic and concolic execution, dependency slicing, and solver-neutral proof obligations |
| [`archsem-record`](archsem-record) | Deterministic, serializable semantic action-stream recorder |

### Architecture & Bytecode Frontends

| Crate | Target | Decoder Feature |
| --- | --- | --- |
| [`archsem-x86`](archsem-x86) | x86 / x86-64 (`REAL16`, `PROT32`, `LONG64`, x87, MMX, SSE–AVX-512, system) | `iced` (opt-in) |
| [`archsem-arm64`](archsem-arm64) | AArch64 (`A64`, FP/SIMD, SVE/SME scalable vectors, PAuth, MOPS, AMX) | `farm64` (opt-in) |
| [`archsem-wasm`](archsem-wasm) | WebAssembly modules and functions | `wasm` (default) |
| [`archsem-evm`](archsem-evm) | Ethereum Virtual Machine bytecode and stack-SSA linking | `evm` (default) |
| [`archsem-cil`](archsem-cil) | ECMA-335 (.NET CIL) method bodies and structured exception regions | `cil` (default) |
| [`archsem-lua`](archsem-lua) | PUC-Rio Lua (5.1–5.4) and LuaJIT 2.1 bytecode chunks + optional runtime | `lua` (default), `runtime` |
| [`archsem-python`](archsem-python) | Experimental CPython 3.11 baseline wordcode prototype | `python` (default) |

### Native Adapters, Asem Compiler & Tooling

| Path | Description |
| --- | --- |
| [`archsem-capi`](archsem-capi) | Native C ABI (`archsem.h`), header-only C++17 wrapper (`archsem.hpp`), and CMake target |
| [`archsem-llvm`](archsem-llvm) | LLVM 21 IR backend (`IrEmitter` over `llvm-sys`) |
| [`archsem-lang`](archsem-lang) / `archsemc` | Asem compiler library (build-time `build.rs` driver via `SemanticsBuild`) and CLI for `<crate>/semantics/*.asem` |
| [`archsem-lsp`](archsem-lsp) / [`editors/zed/asem`](editors/zed/asem) | Language server and Zed editor extension for `.asem` |
| `archsem-export` | Machine-readable JSON table, coverage, and instruction-inspection CLI |
| [`archsem-uops-info`](archsem-uops-info) | Offline `uops.info` XML snapshot importer |
| [`archsem-examples`](archsem-examples) / `archsem-benchmarks` / [`archsem-conformance`](archsem-conformance) | Runnable target-neutral examples, deterministic pipeline baselines, and conformance suite |

---

## Platform Support & Building

- **MSRV:** Rust `1.88.0` (`edition = "2024"`).
- **Portability:** Core, neutral-IR, simplification, reference execution, and ISA semantic crates support Linux, macOS, Windows, `wasm32-unknown-unknown`, and `wasm32-wasip1`.
- **Verification commands:**

```sh
cargo check --locked
cargo test --locked --workspace --all-targets --all-features --exclude archsem-llvm
cargo clippy --locked --workspace --all-targets --all-features --exclude archsem-llvm -- -D warnings
```

- **LLVM adapter** (optional; needs a local LLVM 21 with `llvm-config`). Run the setup script once per shell to find and check the install and set `LLVM_SYS_211_PREFIX`, then build:

```sh
# Windows (PowerShell). -Prefix picks an install; -Persist keeps the settings for new shells.
.\scripts\setup-llvm.ps1 [-Prefix <llvm-root>] [-MirrorTo <space-free-dir>] [-Persist]
# Linux / macOS (source it so the variable is exported).
. scripts/setup-llvm.sh [<llvm-root>]

cargo test --locked -p archsem-llvm
cargo clippy --locked -p archsem-llvm --all-targets -- -D warnings
```

The scripts read the required LLVM major version from `archsem-llvm/Cargo.toml` and never modify the repository or the LLVM install. On Windows they also handle two distribution quirks: `llvm-sys` word-splits `llvm-config --cflags`, so an install under a path with spaces (such as `C:\Program Files\LLVM`) needs `-MirrorTo` to use a space-free copy; and some LLVM builds list `libxml2s.lib` without shipping it, so the script builds an empty stub in `%LOCALAPPDATA%\archsem\llvm-shims\` (LLVM only uses libxml2 for manifest merging, which the C API never reaches). Any other missing system library is reported, not stubbed.

To build or serve [The Architectura Book](book/src/SUMMARY.md) locally with [mdBook](https://rust-lang.github.io/mdBook/):

```sh
mdbook serve book
```

See [CONTRIBUTING.md](CONTRIBUTING.md), [CLA.md](CLA.md), and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) for contributor guidelines, and [SECURITY.md](SECURITY.md) for vulnerability reporting.

---

## License

Architectura is released under the [MIT License](LICENSE) (`Copyright (c) 2026 valeria-org`).

> **Note on `archsem-symex`:** All workspace crates are MIT-licensed. The `archsem-symex` crate (and the opt-in `symex` / `ARCHSEM_SYMEX=ON` feature in `archsem-capi`) depends on [`bitwright`](https://crates.io/crates/bitwright), which is licensed under the `PolyForm-Noncommercial-1.0.0` license (free for noncommercial use; commercial use requires a separate license from its licensor). `archsem-symex` is excluded from default workspace builds and disabled by default in `archsem-capi` so standard builds remain purely MIT.
