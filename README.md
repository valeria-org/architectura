# Architectura

[![CI](https://github.com/valeria-org/architectura/actions/workflows/ci.yml/badge.svg)](https://github.com/valeria-org/architectura/actions/workflows/ci.yml)
[![MSRV](https://img.shields.io/badge/rustc-1.100%2B-blue.svg)](Cargo.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Architectura** is a standalone, IR-agnostic instruction-semantics framework for lifting, optimizing, executing, and verifying machine code and VM bytecode.

Instead of coupling instruction semantics to a single compiler or analysis IR, Architectura expresses what instructions do as verified micro-op programs (`SemProgram`) driven through a single trait, `IrEmitter`. Control transfers are returned explicitly as a `ControlEffect` rather than baked into basic-block assumptions, and architectural underspecification is represented explicitly through typed `Choice` requests rather than silent `undef` or host-CPU accidents.

- **Read the documentation:** [The Architectura Book](book/src/SUMMARY.md) (`book/`)
- **Try it in the browser:** [Architectura Bytecode Explorer](https://valeria-org.github.io/architectura/) ([`playground/`](playground/))

---

## Naming at a Glance

| Name | Role |
| --- | --- |
| **Architectura** | Project, repository (`valeria-org/architectura`), and unified `crates.io` library (`architectura`) |
| **`architectura-core` / `architectura-lang`** | Companion `crates.io` libraries: zero-IR semantic foundation and the build-time `.asem` compiler |
| **`libarchsem` (`archsem-capi`) & `archsem*` CLI** | Native C/C++17 library (`archsem.h`, `archsem.hpp`) and host CLI tools (`archsemc`, `archsem-lsp`, `archsem-export`, `archsem-uops-info`) |
| **Asem** (`.asem`) | Domain-specific language for authoring verified instruction semantics (`architectura/semantics/<arch>/*.asem`, compiled at build time by `architectura-lang` via `build.rs`) |

---

## Quick Start

### Rust: Lift and Simplify x86-64 Machine Code

The Rust defaults in 0.6 are `ir`, `simplify`, `record` and `reference`. Add `symex` explicitly if you use it. See the [migration guide](docs/symbolic-execution.md).

```toml
[dependencies]
architectura = { version = "0.6", features = ["x86"] }
```

Decode `[0x48, 0x01, 0xd8]` (`add rax, rbx`), lift it into typed neutral RTL, validate, and simplify with [`architectura::lifter::Lifter`](architectura/src/lifter.rs):

```rust
use architectura::lifter::{Lifter, TargetArch};
use architectura::simplify::OutputDemand;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let lifter = Lifter::builder(TargetArch::X86_64)
        .simplify(true)
        .build()?;
    let add = lifter.lift_instruction(&[0x48, 0x01, 0xd8], 0x401000)?;
    let facts = add.bit_effects(&OutputDemand::all())?;
    println!("{} ({} nodes, {} reads)", add.metadata.disassembly, add.fragment.nodes.len(), facts.reads.len());
    Ok(())
}
```

For custom `IrEmitter` backends or explicit decode/lift control, the lower-level `DecodeContext` / `LiftCtx` / `architectura::x86::lift` entry points remain available directly.

Bytecode frontends expose single-call CFG lifters out of the box (enable `features = ["evm"]`):

```rust
use architectura::core::ResourceLimits;
use architectura::evm::{lift_code_cfg, EvmCode, EvmFork};

let bytecode = [0x60, 0x02, 0x60, 0x03, 0x01, 0x00]; // PUSH1 2; PUSH1 3; ADD; STOP
let code = EvmCode::parse(&bytecode, EvmFork::default())?;
let lifted = lift_code_cfg(&code, &ResourceLimits::STANDARD)?;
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
  Typed Decoder (x86, AArch64, Wasm, EVM, CIL, Lua, Python)
         │
         ▼
  Verified SemProgram (.asem → architectura-core VM)
         │
         ├──► RtlEmitter (architectura::ir) ──► Simplify (architectura::simplify) ──► Replay / SSA
         ├──► Reference Executor (architectura::reference)
         ├──► Bounded Symbolic Executor (architectura::symex)
         ├──► Action Stream Recorder (architectura::record)
         └──► LLVM 21 IR Adapter (architectura::llvm) / Custom IrEmitter
```

Key properties of the semantic contract:
- **Zero-IR core:** `architectura-core` (re-exported as `architectura::core`) depends on no compiler IR or third-party disassembler.
- **Explicit control & memory contracts:** Control flow is returned as `ControlEffect`; guest memory operations retain address/data widths, endianness, masks, guards, volatility, fault policy, ordering, and atomicity.
- **Honest underspecification:** Architecturally undefined or implementation-defined outputs emit typed `Choice` requests (`ProducedValue`, `InstructionExecution`, `ExecutionSession`, `MachineProfile`, `ExternallySupplied`) rather than silently inventing constants.
- **Machine-checked rewrites:** Core integer simplification rules in `architectura::simplify` are backed by zero-axiom Lean 4 proofs in [`formal/`](formal/).

---

## Workspace Crates

### Published `crates.io` Crates

| Crate | Description |
| --- | --- |
| [`architectura`](architectura) | Unified user-facing library re-exporting `architectura-core` (`architectura::core`) alongside IR, simplification, execution, recording, LLVM lowering, and all native ISA / bytecode VM frontends behind Cargo features |
| [`architectura-core`](architectura-core) | Zero-IR foundation: `IrEmitter` trait, micro-op VM & verifier, manifests, decode/memory/choice/fault contracts, and canonical wire encoding |
| [`architectura-lang`](architectura-lang) | Asem (`.asem`) compiler library and parallel `build.rs` driver (`SemanticsBuild`) |

### Modules & Features in `architectura`

| Module | Feature Flag(s) | Description |
| --- | --- | --- |
| `architectura::core` | *(always enabled)* | Re-export of `architectura-core` |
| `architectura::ir` | `ir` *(default)* | Typed backend-neutral RTL/SSA (`Fragment`, `Function`), provenance (`OriginGraph`), fidelity, slicing, replay |
| `architectura::simplify` | `simplify` *(default)* | Known-bits, demanded-bits, flag-demand narrowing, and effect-aware integer simplification |
| `architectura::record` | `record` *(default)* | Deterministic, serializable semantic action-stream recorder |
| `architectura::reference` | `reference` *(default)*, `arm64-guest` | Independent bounded concrete reference execution (with optional AArch64 guest services) |
| `architectura::symex` | `symex`, `transform-check`, `symex-interop` (experimental) | Bounded symbolic and concolic execution, dependency slicing, and solver-neutral proof obligations |
| `architectura::pcode` | `pcode` | Experimental raw P-Code export for a subset of little-endian AArch64 instructions |
| `architectura::llvm` | `llvm` | LLVM 21 IR backend (`IrEmitter` and Register-SSA replay sink over `llvm-sys`) |
| `architectura::x86` | `x86` (`iced-x86`), `x86-semantics` | x86 / x86-64 (`REAL16`, `PROT32`, `LONG64`, x87, MMX, SSE–AVX-512, MVEX, system) |
| `architectura::arm64` | `arm64` (`fARM64`), `arm64-semantics` | AArch64 (`A64`, FP/SIMD, SVE/SME scalable vectors, PAuth, MOPS, MTE, AMX) |
| `architectura::wasm` | `wasm` | WebAssembly modules and functions (`fWASM`) |
| `architectura::evm` | `evm` | Ethereum Virtual Machine bytecode and stack-SSA linking (`evm-disassembler`) |
| `architectura::cil` | `cil` | ECMA-335 (.NET CIL) method bodies and structured exception regions (`cildec`, `fNET`) |
| `architectura::lua` | `lua`, `lua-runtime` | PUC-Rio Lua (5.1–5.4) and LuaJIT 2.1 bytecode chunks + optional suspensible runtime (`fLUA`) |
| `architectura::python` | `python` | Experimental CPython 3.11.9 baseline wordcode prototype |
| *(cross-cutting)* | `serde`, `full` | `serde` enables JSON/RON artifacts; `full` enables portable lifting, ISAs/VMs, `symex` and `serde`. Select `transform-check`, `symex-interop` and `pcode` separately |

### Native FFI, CLI Tools & Internal Workspace Crates (`publish = false`)

| Path | Description |
| --- | --- |
| [`archsem-capi`](archsem-capi) | Native C ABI (`archsem.h`), header-only C++17 wrapper (`archsem.hpp`), and `archsem::archsem` CMake target |
| [`archsemc`](archsemc) | Standalone CLI for checking, formatting, inspecting, and building `architectura/semantics/<arch>/*.asem` files |
| [`archsem-lsp`](archsem-lsp) / [`editors/zed/asem`](editors/zed/asem) | Language server and Zed editor extension for `.asem` |
| [`archsem-export`](archsem-export) | Machine-readable JSON table, coverage, instruction-inspection, SMT-LIB2 export, and equivalence-checking CLI |
| [`archsem-uops-info`](archsem-uops-info) | Offline `uops.info` XML snapshot importer |
| [`archsem-examples`](archsem-examples) / [`archsem-benchmarks`](archsem-benchmarks) / [`archsem-conformance`](archsem-conformance) | Runnable target-neutral examples, deterministic pipeline baselines, and cross-component conformance suite |
| [`arm64-hw`](tools/arm64-hw/README.md) | Differential tests on physical AArch64, including Apple Silicon, with offline replay of hardware observations |

Instruction counts and semantic coverage are generated from the live tables, not
maintained in this document. `cargo run -p archsem-export -- coverage x86` (or
`arm64`) emits the versioned, deterministic JSON report; add
`--profile <name>` for one architecture profile, use
`cargo run -p archsem-export -- inspect x86 4801d8` to print the resolved
semantic program of a single encoding, `smtlib x86 4801d8` to export a
self-contained `QF_BV` SMT-LIB2 script, and
`equiv x86 "48 01 c0" "48 d1 e0" --no-flags` (optionally with `--smtlib`) to
check instruction-sequence equivalence in-process or emit a solver refutation
query. Coverage schema major 10 exports, for every
decoder route, the exact resolved program, its statically verified form contracts,
an exclusive `implemented`/`implemented_with_opaque_boundary`/`explicit_opaque`/
`explicit_unsupported` disposition, and the reviewed fidelity label. This is
disposition completeness, not a claim of ISA feature parity: missing mappings stay
visible as `explicit_unsupported` and are never counted as implemented.

---

## Platform Support & Building

- **MSRV:** Rust `1.100.0` (`edition = "2024"`).
- **Portability:** `architectura-core` and `architectura` (core IR, simplification, recording, reference execution, symbolic execution, and decoder-free `x86-semantics` / `arm64-semantics`) support Linux, macOS, Windows, `wasm32-unknown-unknown`, and `wasm32-wasip1`.
- **Verification commands:**

```sh
cargo check --locked
cargo test --locked --workspace --features architectura/full,architectura-core/serde,architectura-lang/serde,archsem-capi/symex
cargo clippy --locked --workspace --all-targets --features architectura/full,architectura-core/serde,architectura-lang/serde,archsem-capi/symex -- -D warnings
```

- **LLVM adapter** (optional `--features llvm` in `architectura`; needs a local LLVM 21 with `llvm-config`). Run the setup script once per shell to find and check the install and set `LLVM_SYS_211_PREFIX`, then build:

```sh
# Windows (PowerShell). -Prefix picks an install; -Persist keeps the settings for new shells.
.\scripts\setup-llvm.ps1 [-Prefix <llvm-root>] [-MirrorTo <space-free-dir>] [-Persist]
# Linux / macOS (source it so the variable is exported).
. scripts/setup-llvm.sh [<llvm-root>]

cargo test --locked -p architectura --features llvm,x86,arm64 --test llvm_shared_conformance
cargo clippy --locked -p architectura --features llvm,x86,arm64 --lib --test llvm_shared_conformance -- -D warnings
```

The scripts read the required LLVM major version from `architectura/Cargo.toml` and never modify the repository or the LLVM install. On Windows they also handle two distribution quirks: `llvm-sys` word-splits `llvm-config --cflags`, so an install under a path with spaces (such as `C:\Program Files\LLVM`) needs `-MirrorTo` to use a space-free copy; and some LLVM builds list `libxml2s.lib` without shipping it, so the script builds an empty stub in `%LOCALAPPDATA%\archsem\llvm-shims\` (LLVM only uses libxml2 for manifest merging, which the C API never reaches). Any other missing system library is reported, not stubbed.

To build or serve [The Architectura Book](book/src/SUMMARY.md) locally with [mdBook](https://rust-lang.github.io/mdBook/):

```sh
mdbook serve book
```

See [CONTRIBUTING.md](CONTRIBUTING.md), [CLA.md](CLA.md), and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) for contributor guidelines, and [SECURITY.md](SECURITY.md) for vulnerability reporting.

---

## License

Architectura and its workspace crates are released under the [MIT License](LICENSE). Dependencies retain their own licenses and notices. [`bitwright`](https://crates.io/crates/bitwright) uses MIT, and `evm-disassembler` offers a choice of MIT or Apache-2.0.
