//! **Architectura** — standalone, IR-agnostic instruction semantics for lifting,
//! executing, simplifying, and verifying machine code and VM bytecode.
//!
//! ## Modules
//!
//! - [`core`] — IR-agnostic [`IrEmitter`](core::IrEmitter) trait, `SemProgram` micro-op VM, manifests, and guest contracts (re-exported from `architectura-core`).
//! - `ir` *(feature `ir`, default)* — Typed backend-neutral RTL/SSA (`Fragment`, `Function`), CFG driver, and provenance graphs.
//! - `lifter` *(feature `ir`, default)* — High-level ergonomic x86/AArch64 instruction, repeat, and CFG lifting facade (`Lifter`).
//! - `simplify` *(feature `simplify`, default)* — Effect-aware integer simplification, known-bits, and demanded-bits passes.
//! - `record` *(feature `record`, default)* — Deterministic action-stream recorder (`ActionRecorder`).
//! - `reference` *(feature `reference`, default)* — Concrete reference interpreter (`ConcreteEnvironment`).
//! - `symex` *(feature `symex`, opt-in)* — Bounded symbolic and concolic execution with Bitwright.
//! - `llvm` *(feature `llvm`)* — LLVM 21 IR emission backend.
//! - `pcode` *(feature `pcode`)* — Experimental raw P-Code export of one instruction.
//! - **ISA & VM frontends:** `x86` (`x86` / `x86-semantics`), `arm64` (`arm64` / `arm64-semantics`), `wasm`, `evm`, `cil`, `lua` (+ `lua-runtime`), and `python`.

pub use architectura_core as core;

pub mod native_op;

#[cfg(feature = "ir")]
pub mod ir;

#[cfg(feature = "ir")]
pub mod lifter;

#[cfg(feature = "simplify")]
pub mod simplify;

// The conformance dev-dependency activates x86 semantics. Its in-crate
// fixtures use ActionRecorder even in a minimal library test binary.
// Normal builds, including integration-test dependencies, still need record.
#[cfg(any(feature = "record", all(test, feature = "x86-semantics")))]
pub mod record;

#[cfg(feature = "reference")]
#[forbid(unsafe_code)]
pub mod reference;

#[cfg(feature = "symex")]
pub mod symex;

#[cfg(feature = "llvm")]
pub mod llvm;

#[cfg(feature = "pcode")]
#[forbid(unsafe_code)]
pub mod pcode;

#[cfg(feature = "x86-semantics")]
pub mod x86;

#[cfg(feature = "arm64-semantics")]
pub mod arm64;

#[cfg(feature = "wasm")]
pub mod wasm;

#[cfg(feature = "evm")]
pub mod evm;

#[cfg(feature = "cil")]
pub mod cil;

#[cfg(feature = "lua")]
#[forbid(unsafe_code)]
pub mod lua;

#[cfg(feature = "python")]
#[forbid(unsafe_code)]
pub mod python;
