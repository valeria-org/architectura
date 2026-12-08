//! # archsem-llvm
//!
//! An LLVM IR backend for [`architectura_core`]: [`LlvmEmitter`] implements
//! [`IrEmitter`] on top of the LLVM C API (via `llvm-sys`). It is a first-class
//! IR target — the *same* semantic programs that drive neutral RTL and
//! reference execution also emit LLVM IR — which is the concrete proof of the
//! framework's IR-agnostic promise (a Remill-style recompiler path).
//!
//! ## Value representation
//!
//! Every [`IrEmitter::Value`] is an **integer** LLVM value of some width. This
//! keeps the register file and memory uniform: registers are width-typed `alloca`s,
//! memory accesses go through `inttoptr`, and floating-point ops round-trip
//! through `bitcast`. Vectors, when they appear, are wide integers.
//!
//! ## Fidelity of this reference adapter
//!
//! The integer/logic/shift/compare/width/memory/register/select/FP/atomic surface
//! is emitted as real LLVM instructions. Integer bit-count/reversal and saturating operations use exact LLVM intrinsic
//! declarations. Named guest state operations retain typed external calls. Unsupported guest-memory
//! contracts are a stricter case: they become named external calls with ordinary
//! side effects, so neither loads nor stores silently disappear. Every such case
//! is marked below.
//!
//! Guarded faults branch to `llvm.trap` and `unreachable` only when true.
//! Register commits, including parent effects, also stay on the true edge.
//! Conventional conditional guest accesses guard unsupported-contract calls
//! themselves; false loads yield zero through a PHI. Ordered/permission/region
//! guest-memory contracts and precise guest exception delivery need adapters.
//!
//! ## Register-SSA control ABI
//!
//! [`crate::ir::Function::replay_register_ssa`] lowers a whole guest function
//! into the emitter's `void` function. Discovered blocks become LLVM blocks
//! and live-in register parameters become PHIs. Edges branch directly; only
//! an edge that assigns PHIs while another arm of the same branch or switch
//! reaches the same block gets its own `ssa.edge*` bridge predecessor.
//! Single-edge successors inherit their predecessor's SSA values
//! instead of declaring parameters. The entry state is the per-register frozen
//! import described above. Control that leaves the function uses external
//! symbols whose register arguments are integers of the parent register's
//! width, in ascending [`crate::ir::ParentReg`] order:
//!
//! - **Return** calls `void @archsem.return(target, state...)` with the return
//!   target and the complete final architectural state of every register the
//!   function tracks (`@archsem.return.implicit(state...)` when the IR return
//!   has no target value), then `ret void`.
//! - **Jump** (a jump, branch arm, switch case, or call continuation) to a
//!   target outside the function, such as a tail call, calls
//!   `void @archsem.jump.0x<va>(state...)` or
//!   `void @archsem.jump.indirect(target, state...)` with the same complete
//!   state, then `ret void`. A branch or switch arm gets its own `ssa.exit*`
//!   block for this.
//! - **Call** to a direct target `va` calls `@archsem.call.0x<va>(inputs...)`;
//!   a computed call calls `@archsem.call.indirect(target, inputs...)`.
//!   `inputs` are the call summary's input registers. The result is a literal
//!   struct of the summary's output registers in the same order (`void` when it
//!   has none); those fields define the outputs at the continuation, and every
//!   other register keeps its pre-call value. A summary that does not return,
//!   or a call without a continuation, is followed by `unreachable`.
//!
//! - **Trap / ConditionalTrap** calls `void @archsem.trap.<kind>(state...)` (or
//!   `@archsem.trap.<kind>.imm<bits>(payload, state...)` when the trap carries
//!   an architectural immediate), followed by `unreachable`. A conditional trap
//!   branches to a dedicated `ssa.trap*` block on true and lowers the
//!   fallthrough edge on false.
//! - **Stop** lowers `ArchitecturallyUnreachable` to `unreachable`, and `Halt`
//!   / `Wait` to `void @archsem.stop.<reason>(state...)` followed by `ret void`.
//! - **Dynamic FP (opt-in)** via [`LlvmEmitter::with_dynamic_fp_control`] lowers
//!   dynamically-rounded FP operations in register-SSA replay to typed
//!   `@archsem.fp.*` external intrinsics carrying the live SSA FP control
//!   register (`MXCSR`/`FPCR`).
//!
//! Each symbol carries one signature per module; a second signature under the
//! same symbol is rejected as [`LlvmSsaError::ConflictingAbiSignature`]. The
//! external calls keep LLVM's default effects (they may read and write any
//! memory), a sound over-approximation of every
//! [`crate::ir::CallMemoryEffect`]. Unresolved computed targets, repeats, and
//! unwind edges are rejected before mutation.
//!
//! # Safety
//!
//! This module is a thin FFI wrapper: raw LLVM handles are created in
//! [`LlvmEmitter::new`] and freed in [`Drop`]. The public API is safe; all
//! `unsafe` is confined to the C-API calls.

//!
//! ## Crate layout
//!
//! [`LlvmEmitter`] is one struct whose behaviour is split by concern:
//!
//! | module | owns |
//! |---|---|
//! | `emitter` | the [`IrEmitter`] impl: a thin dispatch table into the modules below |
//! | `llvm` | low-level C-API helpers (types, constants, intrinsics, verification) |
//! | `registers` | width-typed register slots in the prologue |
//! | `choice` | architectural choice caching, binding and materialization |
//! | `arith` | integer, lane and floating-point operations |
//! | `guarded` | traps and guarded register commits |
//! | `memory` | guest memory: contract classification, native accesses, atomics, fences, and observable fallbacks |
//! | `opaque` | structured opaque intrinsics |
//! | `ssa` | the [`RegisterSsaReplaySink`] impl: edges, PHIs and the external control ABI |

mod arith;
mod choice;
mod emitter;
mod error;
mod guarded;
#[allow(clippy::module_inception)]
mod llvm;
mod memory;
mod opaque;
mod registers;
mod ssa;

use std::collections::HashMap;
use std::ffi::{CStr, CString};

use crate::ir::ParentReg;
#[cfg(doc)]
use crate::ir::RegisterSsaReplaySink;
#[cfg(doc)]
use architectura_core::IrEmitter;
use architectura_core::{
    ChoiceBindingEnvironment, ChoiceKey, ChoiceScope, InstructionExecutionGroupId, OpaqueIntrinsic,
    RegisterId, SemanticSite,
};
use llvm_sys::core::*;
use llvm_sys::prelude::*;

use choice::CorrelatedLlvmChoice;
use opaque::OpaqueSignatureKey;

pub use error::{LlvmEmitterCreationError, LlvmSsaError};
pub use memory::{
    FaultReportingLoadDiagnostic, FenceLoweringDiagnostic, FenceLoweringError,
    MemoryLoweringDiagnostic, MemoryLoweringError, MemoryOperation,
};
pub use opaque::{
    OpaqueLoweringCapability, OpaqueLoweringDiagnostic, OpaqueLoweringError, OpaqueLoweringPlan,
};

/// An [`IrEmitter`] that builds LLVM IR into a single function. Owns its own
/// context/module/builder; call [`LlvmEmitter::to_string`] to render the module.
pub struct LlvmEmitter {
    ctx: LLVMContextRef,
    module: LLVMModuleRef,
    builder: LLVMBuilderRef,
    /// Dedicated cursor for definitions which must dominate every body block.
    /// Keeping it separate preserves the caller's exact body insertion point.
    prologue_builder: LLVMBuilderRef,
    func: LLVMValueRef,
    /// Synthetic entry used for register storage and initial state import. It
    /// dominates every discovered block lowered through `RegisterSsaReplaySink`.
    prologue: LLVMBasicBlockRef,
    prologue_claimed: bool,
    next_edge: u64,
    /// `fresh_unknown` placeholders for the current block's call outputs, in
    /// request order. The next `Call` terminator binds each to its callee result.
    pending_call_outputs: Vec<(ParentReg, LLVMValueRef)>,
    /// Present only for the explicit cross-emitter API. Legacy `new` rejects
    /// persistent scopes rather than silently weakening their lifetime.
    choice_bindings: Option<ChoiceBindingEnvironment>,
    /// One width-typed alloca per architectural register view.
    regs: HashMap<(RegisterId, u16), LLVMValueRef>,
    instruction_choices: HashMap<ChoiceKey, CorrelatedLlvmChoice>,
    grouped_instruction_choices:
        HashMap<(InstructionExecutionGroupId, ChoiceKey), CorrelatedLlvmChoice>,
    active_instruction_execution: Option<InstructionExecutionGroupId>,
    active_repeat_parent: Option<SemanticSite>,
    persistent_choices: HashMap<(ChoiceScope, ChoiceKey), CorrelatedLlvmChoice>,
    memory_diagnostics: Vec<MemoryLoweringDiagnostic>,
    fence_diagnostics: Vec<FenceLoweringDiagnostic>,
    opaque_diagnostics: Vec<OpaqueLoweringDiagnostic>,
    opaque_contracts: HashMap<OpaqueSignatureKey, OpaqueIntrinsic>,
    fault_reporting_loads_enabled: bool,
    fault_reporting_loads: Vec<FaultReportingLoadDiagnostic>,
    vector_lanes: bool,
    dynamic_fp_control: bool,
}

impl LlvmEmitter {
    /// Create an emitter with a fresh module and a `void @<func_name>()` whose
    /// entry block the builder is positioned at.
    ///
    /// This constructor supports non-persistent choices only. A persistent
    /// choice request fails immediately; use
    /// [`Self::new_with_choice_bindings`] so the required lifetime is explicit.
    pub fn new(module_name: &str, func_name: &str) -> Result<Self, LlvmEmitterCreationError> {
        Self::create(module_name, func_name, None)
    }

    /// Create an emitter whose persistent choices participate in the supplied
    /// caller-owned cross-emitter binding environment. Each module still owns
    /// its LLVM values; only deterministic external symbol identity is shared.
    pub fn new_with_choice_bindings(
        module_name: &str,
        func_name: &str,
        choice_bindings: ChoiceBindingEnvironment,
    ) -> Result<Self, LlvmEmitterCreationError> {
        Self::create(module_name, func_name, Some(choice_bindings))
    }

    fn create(
        module_name: &str,
        func_name: &str,
        choice_bindings: Option<ChoiceBindingEnvironment>,
    ) -> Result<Self, LlvmEmitterCreationError> {
        let mname = CString::new(module_name).map_err(|error| {
            LlvmEmitterCreationError::ModuleNameContainsNul {
                position: error.nul_position(),
            }
        })?;
        let fname = CString::new(func_name).map_err(|error| {
            LlvmEmitterCreationError::FunctionNameContainsNul {
                position: error.nul_position(),
            }
        })?;
        unsafe {
            let ctx = LLVMContextCreate();
            let module = LLVMModuleCreateWithNameInContext(mname.as_ptr(), ctx);
            let builder = LLVMCreateBuilderInContext(ctx);
            let prologue_builder = LLVMCreateBuilderInContext(ctx);

            let void = LLVMVoidTypeInContext(ctx);
            let fnty = LLVMFunctionType(void, std::ptr::null_mut(), 0, 0);
            let func = LLVMAddFunction(module, fname.as_ptr(), fnty);
            let entry = LLVMAppendBasicBlockInContext(ctx, func, c"entry".as_ptr());
            LLVMPositionBuilderAtEnd(builder, entry);

            Ok(LlvmEmitter {
                ctx,
                module,
                builder,
                prologue_builder,
                func,
                prologue: entry,
                prologue_claimed: false,
                next_edge: 0,
                pending_call_outputs: Vec::new(),
                choice_bindings,
                regs: HashMap::new(),
                instruction_choices: HashMap::new(),
                grouped_instruction_choices: HashMap::new(),
                active_instruction_execution: None,
                active_repeat_parent: None,
                persistent_choices: HashMap::new(),
                memory_diagnostics: Vec::new(),
                fence_diagnostics: Vec::new(),
                opaque_diagnostics: Vec::new(),
                opaque_contracts: HashMap::new(),
                fault_reporting_loads_enabled: false,
                fault_reporting_loads: Vec::new(),
                vector_lanes: false,
                dynamic_fp_control: false,
            })
        }
    }

    /// Lower uniform packed lane `ExtractElement`/`InsertElement` operations
    /// via LLVM vector bitcasts (`<N x iE>`) instead of wide-integer
    /// shift/mask/or sequences. Defaults to `false`.
    pub fn with_vector_lanes(mut self, enabled: bool) -> Self {
        self.vector_lanes = enabled;
        self
    }

    /// Toggle vector-clean packed lane lowering in place.
    pub fn set_vector_lanes(&mut self, enabled: bool) {
        self.vector_lanes = enabled;
    }

    /// Opt into lowering dynamically-rounded FP operations during
    /// [`crate::ir::Function::replay_register_ssa`] via typed `@archsem.fp.*`
    /// external calls carrying the live SSA FP control register (`MXCSR`/`FPCR`).
    /// Defaults to `false`.
    pub fn with_dynamic_fp_control(mut self, enabled: bool) -> Self {
        self.dynamic_fp_control = enabled;
        self
    }

    /// Toggle dynamic-FP control SSA lowering in place.
    pub fn set_dynamic_fp_control(&mut self, enabled: bool) {
        self.dynamic_fp_control = enabled;
    }

    /// The function being built (for the consumer to terminate / inspect).
    pub fn function(&self) -> LLVMValueRef {
        self.func
    }

    /// Render the whole module to textual LLVM IR.
    #[allow(clippy::inherent_to_string)]
    pub fn to_string(&self) -> String {
        unsafe {
            let p = LLVMPrintModuleToString(self.module);
            let s = CStr::from_ptr(p).to_string_lossy().into_owned();
            LLVMDisposeMessage(p);
            s
        }
    }

    /// Unsupported guest-memory events emitted so far. Each corresponding LLVM
    /// fallback is an external call with observable memory side effects.
    pub fn memory_diagnostics(&self) -> &[MemoryLoweringDiagnostic] {
        &self.memory_diagnostics
    }

    pub fn take_memory_diagnostics(&mut self) -> Vec<MemoryLoweringDiagnostic> {
        std::mem::take(&mut self.memory_diagnostics)
    }

    pub fn fence_diagnostics(&self) -> &[FenceLoweringDiagnostic] {
        &self.fence_diagnostics
    }

    pub fn take_fence_diagnostics(&mut self) -> Vec<FenceLoweringDiagnostic> {
        std::mem::take(&mut self.fence_diagnostics)
    }

    pub fn opaque_diagnostics(&self) -> &[OpaqueLoweringDiagnostic] {
        &self.opaque_diagnostics
    }

    pub fn take_opaque_diagnostics(&mut self) -> Vec<OpaqueLoweringDiagnostic> {
        std::mem::take(&mut self.opaque_diagnostics)
    }

    /// Enable external LoadTry services. The caller must provide each helper
    /// reported by fault_reporting_load_diagnostics, resolve its full guest
    /// request, and distinguish architectural faults from host/binding errors.
    /// False guards never invoke a helper. Unconfigured emitters reject LoadTry
    /// in whole-program preflight before any target mutation.
    pub fn enable_guest_fault_reporting_loads(&mut self) {
        self.fault_reporting_loads_enabled = true;
    }
    pub fn fault_reporting_load_diagnostics(&self) -> &[FaultReportingLoadDiagnostic] {
        &self.fault_reporting_loads
    }
}

impl Drop for LlvmEmitter {
    fn drop(&mut self) {
        unsafe {
            LLVMDisposeBuilder(self.prologue_builder);
            LLVMDisposeBuilder(self.builder);
            LLVMDisposeModule(self.module);
            LLVMContextDispose(self.ctx);
        }
    }
}

#[cfg(test)]
mod tests;
