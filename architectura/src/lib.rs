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
//! - `symex` *(feature `symex`, default)* — Bounded symbolic and concolic execution.
//! - `llvm` *(feature `llvm`)* — LLVM 21 IR emission backend.
//! - **ISA & VM frontends:** `x86` (`x86` / `x86-semantics`), `arm64` (`arm64` / `arm64-semantics`), `wasm`, `evm`, `cil`, `lua` (+ `lua-runtime`), and `python`.

pub use architectura_core as core;

pub mod native_op;

#[cfg(feature = "ir")]
pub mod ir;

#[cfg(feature = "ir")]
pub mod lifter;

#[cfg(feature = "simplify")]
pub mod simplify;

#[cfg(feature = "record")]
pub mod record;

#[cfg(feature = "reference")]
#[forbid(unsafe_code)]
pub mod reference;

#[cfg(feature = "symex")]
pub mod symex;

#[cfg(feature = "llvm")]
pub mod llvm;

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
