//! Unit tests, grouped by the module they exercise. Shared fixtures live here.

mod choices;
mod guarded;
mod memory;
mod opaque;
mod ops;
mod ssa;

use crate::ir::{
    BasicBlock, BlockId, CfgTarget, EventId, ExceptionalEdge, ExceptionalSite, Function,
    ReplayCapability, RtlEmitter, Terminator, TransactionRegionId,
};
use crate::x86::{profile_of, regmap, LONG64, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    AddrSpace, AddressSpaceResolution, AtomicDomain, AtomicOp, AtomicScope, AtomicUnit, Atomicity,
    BinOp, BinaryMode, ChoiceBindingEnvironment, ChoiceBindingError, ChoiceDomain, ChoiceKey,
    ChoiceKind, ChoiceRequest, ChoiceScope, CompareExchangeFailureOrdering, ControlEffect,
    FalseGuardEffect, FalseLoadValue, FalseStatusValue, FaultKind, FenceAccess, FenceCompletion,
    FenceDomain, FenceKind, FenceRequest, FenceScope, FlowClass, GuardEvaluation, GuardPolicy,
    InsnView, InstructionExecutionGroup, InstructionExecutionRole, IrEmitter, LiftCtx,
    MemoryAccessRequest, MemoryEndian, MemoryEventContract, MemoryEventDescriptor, MemoryEventKind,
    MemoryOrdering, MemoryVolatility, NoState, OpaqueBitWidth, OpaqueIntrinsic, OperandView,
    RegisterDesc, ReservationAction, SemEntry, SemProgram, SemanticSite, UnOp,
};
use llvm_sys::core::*;
use llvm_sys::prelude::*;

use crate::llvm::choice::choice_binding_symbol;
use crate::llvm::memory::classify::{classify_memory_request, llvm_atomic_ordering, ExpectedGuard};
use crate::llvm::*;

fn cfg_block(block: BlockId) -> CfgTarget {
    CfgTarget::Block {
        block,
        context: test_decode_edge(),
    }
}

fn grouped_repeat_choice_function() -> Function {
    static EMPTY_PROGRAM: SemProgram = SemProgram::new(0, &[]);

    let group = InstructionExecutionGroupId::new(0x44);
    let instruction_address = 0x5140;
    let parent = repeat_parent_site("llvm.grouped-repeat");

    let mut root_emitter = RtlEmitter::new();
    root_emitter.set_source_address(instruction_address);
    root_emitter.set_instruction_execution_root(group);
    root_emitter.set_terminal_semantic_site(Some(parent.as_ref()));
    let root_condition = root_emitter.imm(1, 1);
    let root_fragment = root_emitter.finish_legacy(ControlEffect::Rep {
        cond: root_condition,
        body: &EMPTY_PROGRAM,
        latch: &EMPTY_PROGRAM,
        entry: SemEntry::nop("GROUPED_REPEAT"),
    });
    let mut root = BasicBlock::new(BlockId(2), 0x5000);
    root.fragments.push(root_fragment.clone());
    root.terminator = Terminator::Jump(cfg_block(BlockId(0)));

    let mut body_emitter = RtlEmitter::new();
    body_emitter.set_source_address(instruction_address);
    body_emitter
        .continue_repeat_instruction_execution(&root_fragment, InstructionExecutionRole::RepeatBody)
        .unwrap();
    let body_terminal = repeat_child_site(&parent, InstructionExecutionRole::RepeatBody);
    body_emitter.set_terminal_semantic_site(Some(body_terminal.as_ref()));
    let _body_only = body_emitter.choice(correlated_choice(
        ChoiceScope::InstructionExecution,
        0x71,
        ChoiceDomain::Any,
    ));

    let mut latch_emitter = RtlEmitter::new();
    latch_emitter.set_source_address(instruction_address);
    latch_emitter
        .continue_repeat_instruction_execution(
            &root_fragment,
            InstructionExecutionRole::RepeatLatch,
        )
        .unwrap();
    let latch_terminal = repeat_child_site(&parent, InstructionExecutionRole::RepeatLatch);
    latch_emitter.set_terminal_semantic_site(Some(latch_terminal.as_ref()));
    let latch_condition = latch_emitter.imm(1, 1);

    let mut body = BasicBlock::new(BlockId(0), 0x5010);
    body.fragments
        .push(body_emitter.finish_legacy(ControlEffect::FallThrough));
    body.fragments
        .push(latch_emitter.finish_legacy(ControlEffect::LoopLatch {
            cond: latch_condition,
        }));
    body.terminator = Terminator::Branch {
        condition: Some(crate::ir::BlockValue {
            fragment: 1,
            value: latch_condition,
        }),
        taken: cfg_block(BlockId(0)),
        fallthrough: cfg_block(BlockId(1)),
    };

    let mut exit = BasicBlock::new(BlockId(1), 0x5020);
    exit.terminator = Terminator::Unreachable;

    let mut function = Function::new(BlockId(2));
    for block in [body, exit, root] {
        function.insert_block(block);
    }
    function.mark_complete().unwrap();
    function
}

fn test_decode_edge() -> architectura_core::MaterializedDecodeEdge {
    let current = architectura_core::DecodeContext::for_manifest(
        &X86_MANIFEST,
        LONG64,
        architectura_core::EnabledFeatures::empty(),
        architectura_core::NoDecodeState,
        &architectura_core::ResourceLimits::STANDARD,
    )
    .expect("test decode context is valid");
    architectura_core::materialize_decode_edge(
        &current,
        &architectura_core::DecodeContextTransition::default(),
        architectura_core::DecodeTransitionIntent::Preserve,
        None,
        None,
        &X86_MANIFEST,
        &architectura_core::ResourceLimits::STANDARD,
    )
    .expect("test decode edge materializes")
    .0
}

fn correlated_choice(scope: ChoiceScope, key: u64, domain: ChoiceDomain) -> ChoiceRequest {
    ChoiceRequest {
        bits: 8,
        kind: ChoiceKind::ImplementationDefined,
        scope,
        correlation: Some(ChoiceKey::new(key)),
        domain,
    }
}

fn repeat_parent_site(name: &'static str) -> SemanticSite {
    SemanticSite::try_new(
        architectura_core::SemanticProgramIdentity::try_new(
            name,
            architectura_core::SemanticProgramRevision::DEFAULT,
            &architectura_core::ResourceLimits::STANDARD,
        )
        .unwrap(),
        [architectura_core::SemanticPathElement::Op(0)],
        None,
        None,
        &architectura_core::ResourceLimits::STANDARD,
    )
    .unwrap()
}

fn repeat_child_site(parent: &SemanticSite, role: InstructionExecutionRole) -> SemanticSite {
    let mut path = parent.path().to_vec();
    match role {
        InstructionExecutionRole::RepeatBody => path.extend([
            architectura_core::SemanticPathElement::RepBody,
            architectura_core::SemanticPathElement::ImplicitTerminal,
        ]),
        InstructionExecutionRole::RepeatLatch => path.extend([
            architectura_core::SemanticPathElement::RepLatch,
            architectura_core::SemanticPathElement::Op(0),
        ]),
        InstructionExecutionRole::Root => unreachable!("root is not a repeat child"),
    }
    SemanticSite::try_new(
        parent.program().clone(),
        path,
        None,
        None,
        &architectura_core::ResourceLimits::STANDARD,
    )
    .unwrap()
}

fn mnemonic_less_instruction_choice_fragment(
) -> (crate::ir::Fragment, crate::ir::ValueId, crate::ir::ValueId) {
    let mut rtl = RtlEmitter::new();
    let request = correlated_choice(ChoiceScope::InstructionExecution, 0x51, ChoiceDomain::Any);
    let first = rtl.choice(request);
    let repeated = rtl.choice(request);
    let fragment = rtl.finish_legacy(ControlEffect::FallThrough);
    assert!(
        fragment.mnemonic.is_none(),
        "the lifecycle regression must not rely on mnemonic metadata"
    );
    (fragment, first, repeated)
}

fn shared_choice_bindings(base: u128) -> ChoiceBindingEnvironment {
    ChoiceBindingEnvironment::new(architectura_core::ChoiceBindingNamespaces::new(
        architectura_core::ChoiceBindingNamespace::new(base + 1),
        architectura_core::ChoiceBindingNamespace::new(base + 2),
        architectura_core::ChoiceBindingNamespace::new(base + 3),
    ))
}

struct MockInsn {
    ops: Vec<OperandView>,
}

impl InsnView for MockInsn {
    fn operand_count(&self) -> usize {
        self.ops.len()
    }
    fn operand(&self, i: usize) -> OperandView {
        self.ops[i].clone()
    }
    fn operand_width(&self) -> u16 {
        64
    }
    fn flow_control(&self) -> FlowClass {
        FlowClass::Sequential
    }
    fn byte_len(&self) -> usize {
        3
    }
    fn address(&self) -> u64 {
        0x1000
    }
    fn next_address(&self) -> u64 {
        0x1003
    }
}

fn ordinary_memory_request(bits: u16) -> MemoryAccessRequest {
    let mut request = MemoryAccessRequest::new(AddrSpace::Data, 64, bits, 8, MemoryEndian::Little);
    request.space_resolution = AddressSpaceResolution::Resolved {
        name: "data".into(),
        alias_group: architectura_core::AddressSpaceAliasGroup(0),
    };
    request.volatility = MemoryVolatility::AddressDependent;
    request
}

fn atomic_request(
    bits: u16,
    ordering: MemoryOrdering,
    reservation: ReservationAction,
) -> MemoryAccessRequest {
    let mut request = ordinary_memory_request(bits);
    request.ordering = ordering;
    request.atomicity = Atomicity::Atomic(architectura_core::AtomicAccess::single(
        AtomicUnit::Access,
        AtomicScope::System,
        AtomicDomain::FullSystem,
    ));
    request.reservation = reservation;
    request
}

fn atomic_event(
    request: MemoryAccessRequest,
    kind: MemoryEventKind,
    failure: CompareExchangeFailureOrdering,
) -> MemoryEventContract<LLVMValueRef> {
    MemoryEventContract::new(
        request,
        MemoryEventDescriptor::new(kind)
            .with_false_status(FalseStatusValue::NotApplicable)
            .with_compare_exchange_failure_ordering(failure),
        architectura_core::MemoryEventInputs::none(),
    )
    .expect("test atomic contract is valid")
}

struct TestImage {
    base: u64,
    bytes: &'static [u8],
}

impl architectura_core::ImageReader for TestImage {
    fn read_bytes(&self, va: u64, out: &mut [u8]) -> bool {
        let Some(start) = va
            .checked_sub(self.base)
            .and_then(|offset| usize::try_from(offset).ok())
        else {
            return false;
        };
        match self.bytes.get(start..start + out.len()) {
            Some(bytes) => {
                out.copy_from_slice(bytes);
                true
            }
            None => false,
        }
    }
}

fn lift_x86_function(base: u64, bytes: &'static [u8]) -> Function {
    let context = architectura_core::DecodeContext::for_manifest(
        &X86_MANIFEST,
        LONG64,
        architectura_core::EnabledFeatures::try_from_iter(
            (0..X86_MANIFEST.extensions.len())
                .map(|id| architectura_core::DecodeFeature(u16::try_from(id).unwrap())),
            &architectura_core::ResourceLimits::STANDARD,
        )
        .unwrap(),
        architectura_core::NoDecodeState,
        &architectura_core::ResourceLimits::STANDARD,
    )
    .unwrap();
    let config = crate::ir::CfgLiftConfig {
        address_range: Some(base..base + bytes.len() as u64),
        max_instruction_bytes: 15,
        ..crate::ir::CfgLiftConfig::default()
    };
    crate::ir::lift_reachable_stateless(
        &crate::x86::decode::IcedX86Decoder,
        &TestImage { base, bytes },
        &X86_MANIFEST,
        base,
        context,
        &config,
        |insn: &crate::x86::decode::IcedInsn, ctx: &mut LiftCtx<'_, RtlEmitter>| {
            let index = crate::x86::decode::sem_index(insn.instruction()).ok_or_else(|| {
                architectura_core::LiftError::unsupported(
                    format!("{:?}", insn.instruction().mnemonic()),
                    architectura_core::UnsupportedSemanticsReason::MissingProgram,
                )
            })?;
            let entry = architectura_core::lookup_checked(X86_SEMANTICS, index)?;
            crate::x86::lift(ctx, insn, entry)
        },
    )
    .unwrap()
    .function
}

/// The one instruction line (declarations excluded) containing `needle`.
fn unique_line<'a>(ir: &'a str, needle: &str) -> &'a str {
    let lines: Vec<_> = ir
        .lines()
        .filter(|line| line.contains(needle) && !line.starts_with("declare"))
        .collect();
    assert_eq!(lines.len(), 1, "expected one `{needle}` line:\n{ir}");
    lines[0]
}

struct FixedCallSummary(crate::ir::CallSummary);

impl crate::ir::CallSummaryProvider for FixedCallSummary {
    fn summarize(&self, _site: crate::ir::CallSite<'_>) -> Option<crate::ir::CallSummary> {
        Some(self.0.clone())
    }
}

fn summarized_call_function() -> (Function, crate::ir::CallSummary) {
    let rax = RegisterDesc::physical(regmap::RAX, regmap::ARCH, 64);
    let rbx = RegisterDesc::physical(regmap::RBX, regmap::ARCH, 64);
    let parent = |reg| crate::ir::register_view(reg, &X86_MANIFEST.register_file).parent;

    let mut rtl = RtlEmitter::new();
    let seven = rtl.imm(7, 64);
    rtl.write_reg(rax, seven);
    let mut call = BasicBlock::new(BlockId(0), 0x4000);
    call.fragments
        .push(rtl.finish_legacy(ControlEffect::FallThrough));
    call.terminator = Terminator::Call {
        target: CfgTarget::Direct {
            va: 0x9000,
            context: test_decode_edge(),
        },
        continuation: Some(cfg_block(BlockId(1))),
    };
    let mut rtl = RtlEmitter::new();
    let returned = rtl.reg(rbx);
    rtl.write_reg(rax, returned);
    let mut continuation = BasicBlock::new(BlockId(1), 0x4010);
    continuation
        .fragments
        .push(rtl.finish_legacy(ControlEffect::FallThrough));
    continuation.terminator = Terminator::Return { target: None };
    let mut function = Function::new(BlockId(0));
    function.insert_block(call);
    function.insert_block(continuation);
    function.mark_complete().unwrap();

    let summary = crate::ir::CallSummary {
        inputs: [parent(rax)].into_iter().collect(),
        outputs: [parent(rbx)].into_iter().collect(),
        memory: crate::ir::CallMemoryEffect::Read,
        returns: true,
    };
    (function, summary)
}
