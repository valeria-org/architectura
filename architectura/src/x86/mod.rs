//! # archsem-x86
//!
//! The x86-64 architecture definition for [`architectura_core`]: the [`X86_MANIFEST`]
//! (register file, flag model, addressing, privilege, CPU modes) and the
//! [`X86_SEMANTICS`] L1/L2 table. This crate is **pure IR-agnostic data** — it
//! depends only on `archsem-core`, no decoder, no IR. A decoder adapter
//! (iced-x86 → [`architectura_core::InsnView`]) is a separate concern that lives with
//! the iced dependency.

pub mod coverage;
#[cfg(any(feature = "x86", test))]
pub mod decode;
#[cfg(any(feature = "x86", test))]
mod fault_suppression;
#[cfg(test)]
mod flag_demand_tests;
#[cfg(any(feature = "x86", test))]
pub mod form;
#[cfg(test)]
mod fp16_tests;
pub mod manifest;
#[cfg(feature = "x86")]
pub mod native_op;
#[cfg(any(feature = "x86", test))]
pub mod performance;
pub mod programs;
pub mod regmap;
mod segmentation;
#[cfg(test)]
mod segmentation_ia32e_tests;
#[cfg(test)]
mod segmentation_tests;
pub mod table;
#[cfg(test)]
mod test_probe;
#[cfg(test)]
mod undocumented_legacy_tests;
#[cfg(test)]
mod vendor_tests;
pub mod x87_policy;
pub mod x87_projection;

pub use manifest::{
    profile_of, LONG64, PROT32, REAL16, X86_ARCHITECTURE_PROFILES, X86_MANIFEST, X86_PROFILE_AVX,
    X86_PROFILE_AVX512, X86_PROFILE_BASELINE, X86_PROFILE_CRYPTO, X86_PROFILE_LEGACY_BASE,
    X86_PROFILE_LEGACY_MMX, X86_PROFILE_MVEX, X86_PROFILE_OTHER_EXTENSION, X86_PROFILE_SSE,
    X86_PROFILE_X87,
};
pub use table::X86_SEMANTICS;

use architectura_core::{
    ArchState, ImplicitControlTransferStackEffect, InsnView, IrEmitter, LiftCtx, LiftError,
    OperandView, Pattern, ResourceLimits, SemEntry, SemanticControl, UnsupportedSemanticsReason,
    ValidatedInsn,
};

/// Selects MPX effects on branches and system-state instructions. The guest
/// register environment supplies the MPX configuration and effective enable.
/// Custom decoders retain the encoding to distinguish near relative JMP from
/// short JMP.
#[derive(Clone, Copy, Default, Debug)]
pub struct MpxState;

impl ArchState for MpxState {
    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }
}

/// Shadow-stack behavior for the selected processor.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ShadowStackPolicy {
    /// Intel's transfer ordering and saved-SSP rules.
    Intel,
    /// AMD's near-target validation order and fast system-transfer SSP rules.
    Amd,
}

/// Optional x86 architectural state used by checked lifting. The guest
/// supplies the state registers used by each enabled feature. Near CET
/// transfers use the active shadow-stack enable, SSP, and paging or CS state.
#[derive(Clone, Copy, Default, Debug)]
pub struct X86State {
    pub mpx: bool,
    pub shadow_stack: Option<ShadowStackPolicy>,
    /// Model the Intel indirect branch tracker. The decoder supplies encoded
    /// prefixes for near indirect branches. The caller schedules the entry
    /// check and delivers external events separately.
    pub cet_ibt: bool,
}

impl ArchState for X86State {
    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }
}

/// Enable descriptor-table VM exits with architectural segmentation. The
/// environment supplies the live VMX or SVM controls and performs the exit.
/// The wrapped state selects the other optional x86 architectural effects.
#[derive(Clone, Copy, Default, Debug)]
pub struct X86DescriptorExitState(pub X86State);

impl ArchState for X86DescriptorExitState {
    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }
}

fn partial_external_fidelity(
    baseline: architectura_core::SemanticFidelity,
) -> architectura_core::SemanticFidelity {
    use architectura_core::{CoverageLabel, FidelityReasons, ObservableFacets, SemanticFidelity};

    let reasons = baseline
        .reasons
        .union(FidelityReasons::OPAQUE_PRIMITIVE)
        .union(FidelityReasons::MISSING_FAULT_DETAIL);
    let mut fidelity = SemanticFidelity::coverage_claim(CoverageLabel::Partial, reasons);
    fidelity.facets = baseline
        .facets
        .union(ObservableFacets::REGISTERS)
        .union(ObservableFacets::MEMORY)
        .union(ObservableFacets::CONTROL)
        .union(ObservableFacets::FAULTS)
        .union(ObservableFacets::EXTERNAL);
    fidelity
}

fn is_x86_prefix(byte: u8, long_mode: bool) -> bool {
    matches!(
        byte,
        0x26 | 0x2e | 0x36 | 0x3e | 0x64 | 0x65 | 0x66 | 0x67 | 0xf0 | 0xf2 | 0xf3
    ) || (long_mode && (0x40..=0x4f).contains(&byte))
}

/// The prefix distinguishes VEX from unmasked short EVEX forms. Abstract
/// instruction views can also expose an EVEX-only operand or decoration.
fn uses_evex(insn: &ValidatedInsn, long_mode: bool) -> bool {
    let prefix = insn.encoding().and_then(|encoding| {
        encoding
            .as_bytes()
            .iter()
            .copied()
            .find(|&byte| !is_x86_prefix(byte, long_mode))
    });
    match prefix {
        Some(0x62) => true,
        Some(0xc4 | 0xc5) => false,
        _ => {
            insn.write_mask().is_some()
                || insn.is_broadcast()
                || insn.embedded_rounding().is_some()
                || insn.suppresses_all_exceptions()
                || insn.operand_width() == 512
        }
    }
}

fn vector_program_route(mnemonic: &'static str, insn: &ValidatedInsn, evex: bool) -> &'static str {
    let (evex_route, evex_only_destination_width) = match mnemonic {
        "VCVTNEPS2BF16" => ("VCVTNEPS2BF16.evex", 256),
        "VAESENC" => ("VAESENC.evex", 512),
        "VAESENCLAST" => ("VAESENCLAST.evex", 512),
        "VAESDEC" => ("VAESDEC.evex", 512),
        "VAESDECLAST" => ("VAESDECLAST.evex", 512),
        "VPCLMULQDQ" => ("VPCLMULQDQ.evex", 512),
        "VGF2P8MULB" => ("VGF2P8MULB.evex", 512),
        "VGF2P8AFFINEQB" => ("VGF2P8AFFINEQB.evex", 512),
        "VGF2P8AFFINEINVQB" => ("VGF2P8AFFINEINVQB.evex", 512),
        _ => return mnemonic,
    };
    if evex || insn.operand_width() == evex_only_destination_width {
        evex_route
    } else {
        mnemonic
    }
}

fn mpx_jmp_resets_bounds(insn: &ValidatedInsn) -> Option<bool> {
    if insn.rep_prefix() == Some(architectura_core::RepPrefix::RepNe) {
        return Some(false);
    }
    if matches!(
        insn.operands().first(),
        Some(OperandView::Register(_) | OperandView::Memory(_))
    ) {
        return Some(true);
    }
    let encoding = insn.encoding()?;
    let long_mode = insn.mode_addr_bits() == Some(64);
    let opcode = encoding
        .as_bytes()
        .iter()
        .copied()
        .find(|&byte| !is_x86_prefix(byte, long_mode));
    match opcode {
        Some(0xe9) => Some(true),
        Some(0xeb) => Some(false),
        _ => None,
    }
}

fn near_ibt_notrack(insn: &ValidatedInsn) -> Result<bool, LiftError> {
    let encoding = insn.encoding().ok_or_else(|| {
        architectura_core::DecoderFailure::new(
            architectura_core::DecoderFailureKind::AdapterFailure,
            insn.address(),
            insn.byte_len(),
        )
        .with_detail("CET indirect branch tracking requires the encoded prefixes")
    })?;
    let long_mode = insn.mode_addr_bits() == Some(64);
    let mut group_2 = None;
    let mut ds = false;
    let mut fs_or_gs = false;
    for prefix in encoding
        .as_bytes()
        .iter()
        .copied()
        .take_while(|&byte| is_x86_prefix(byte, long_mode))
        .filter(|&byte| matches!(byte, 0x26 | 0x2e | 0x36 | 0x3e | 0x64 | 0x65))
    {
        group_2 = Some(prefix);
        ds |= prefix == 0x3e;
        fs_or_gs |= matches!(prefix, 0x64 | 0x65);
    }
    Ok(if long_mode {
        ds && !fs_or_gs
    } else {
        group_2 == Some(0x3e)
    })
}

/// Lift the CET check for an ordinary target instruction. Schedule it
/// after instruction fetch and higher-priority checks, before execution. The
/// caller handles a mode-matching ENDBR, INT1, INT3, and successful
/// `ENCLU[ERESUME]` as exempt targets. The target and context address are linear,
/// including the code-segment base where applicable.
pub fn lift_cet_ibt_entry_check<E: IrEmitter>(
    ctx: &mut LiftCtx<E>,
    target: &dyn InsnView,
    limits: &ResourceLimits,
) -> Result<SemanticControl<E::Value>, LiftError> {
    architectura_core::run_program_with_limits(
        programs::cet_ibt_target_check_program(),
        ctx,
        target,
        &SemEntry::nop("CET_IBT_TARGET_CHECK"),
        limits,
    )
}

/// Lift one x86 instruction through its semantic entry: the generated `.asem`
/// program for its route, or one of the exact Rust state-image/x87/MMX routes.
/// A row with neither is refused before emission.
pub fn lift<E: IrEmitter>(
    ctx: &mut LiftCtx<E>,
    insn: &dyn InsnView,
    entry: &SemEntry,
) -> Result<SemanticControl<E::Value>, LiftError> {
    lift_checked(ctx, insn, entry)
}

/// Explicitly named checked alias of [`lift`].
pub fn lift_checked<E: IrEmitter>(
    ctx: &mut LiftCtx<E>,
    insn: &dyn InsnView,
    entry: &SemEntry,
) -> Result<SemanticControl<E::Value>, LiftError> {
    lift_with_limits(ctx, insn, entry, &ResourceLimits::STANDARD)
}

fn run_x86_program_with_limits<E: IrEmitter>(
    program: &architectura_core::SemProgram,
    ctx: &mut LiftCtx<E>,
    insn: &dyn InsnView,
    entry: &SemEntry,
    limits: &ResourceLimits,
) -> Result<SemanticControl<E::Value>, LiftError> {
    let dedicated = matches!(
        entry.mnemonic,
        "PUSH_REX2" | "POP_REX2" | "PUSHP" | "POPP" | "JMPABS" | "UD2"
    );
    if ctx.mode == LONG64
        && !dedicated
        && insn.encoding().is_some_and(|encoding| {
            encoding
                .as_bytes()
                .iter()
                .copied()
                .find(|&byte| !is_x86_prefix(byte, true))
                == Some(0xd5)
        })
    {
        return architectura_core::run_program_with_prologue_with_limits(
            program,
            programs::rex2_activation_program(),
            ctx,
            insn,
            entry,
            limits,
        );
    }
    architectura_core::run_program_with_limits(program, ctx, insn, entry, limits)
}

/// Lift under caller-selected resource limits. Decoder data is snapshotted and
/// all program/native-handler preconditions are checked before emission.
pub fn lift_with_limits<E: IrEmitter>(
    ctx: &mut LiftCtx<E>,
    insn: &dyn InsnView,
    entry: &SemEntry,
    limits: &ResourceLimits,
) -> Result<SemanticControl<E::Value>, LiftError> {
    let insn = ValidatedInsn::new(ctx.arch, ctx.mode, &ctx.profile, insn, limits)?;
    insn.validate_lift_addresses(ctx.insn_va, ctx.next_va)?;

    let explicit_lock = insn.has_lock_prefix();
    let memory_destination = matches!(insn.operands().first(), Some(OperandView::Memory(_)));
    if explicit_lock && (!entry.atomic || !memory_destination) {
        return Err(LiftError::unsupported(
            entry.mnemonic,
            UnsupportedSemanticsReason::ExplicitlyUnsupported,
        ));
    }

    // XCHG with a memory operand is implicitly locked; all other atomic routes
    // require the decoder-supplied explicit LOCK state. SemEntry::atomic only
    // says that the row is lock-capable and is never used as evidence that this
    // particular instruction encoded LOCK.
    let needs_atomic_event = (entry.mnemonic == "XCHG" && memory_destination) || explicit_lock;
    let atomic_program = needs_atomic_event
        .then(|| programs::atomic_program_for(entry.mnemonic))
        .flatten();
    if needs_atomic_event && atomic_program.is_none() {
        return Err(LiftError::unsupported(
            entry.mnemonic,
            UnsupportedSemanticsReason::ExplicitlyUnsupported,
        ));
    }

    // Under the architectural segmentation model every access in a segmented
    // mode is guarded by a segment fault, and the descriptor-loading
    // instructions have exact routes of their own.
    if ctx.segmentation_active() && !ctx.emitter.preserves_guarded_faults() {
        return Err(architectura_core::BackendCapabilityError::new(
            "architectural segmentation guarded faults",
        )
        .into());
    }
    let arch_state = ctx.arch_state.as_any_mut();
    let descriptor_exits = arch_state.downcast_ref::<X86DescriptorExitState>();
    let state = descriptor_exits
        .map(|guest| guest.0)
        .or_else(|| arch_state.downcast_ref::<X86State>().copied())
        .unwrap_or(X86State {
            mpx: arch_state.is::<MpxState>(),
            ..X86State::default()
        });
    let descriptor_exits = descriptor_exits.is_some();
    if segmentation::applies(ctx, &insn, entry.mnemonic) {
        let route =
            segmentation::architectural_route(ctx, &insn, entry.mnemonic, state, descriptor_exits);
        let program = programs::architectural_segmentation_program(route)
            .expect("every architectural segmentation route is generated");
        let external_transfer = route.contains(".arch.shadow")
            || route.ends_with(".guest")
            || matches!(
                route,
                "ERETS.fred.arch"
                    | "ERETU.fred.arch"
                    | "WAIT.arch"
                    | "XSAVES.arch"
                    | "XSAVES64.arch"
                    | "XRSTORS.arch"
                    | "XRSTORS64.arch"
            );
        if external_transfer && program.fidelity().is_none() {
            let mut entry = *entry;
            let baseline = coverage::audited_fidelity_for_form(&entry, true);
            entry.fidelity = partial_external_fidelity(baseline);
            return run_x86_program_with_limits(program, ctx, &insn, &entry, limits);
        }
        return run_x86_program_with_limits(program, ctx, &insn, entry, limits);
    }

    // A form that needs the atomic event is exact only through a locked
    // read-modify-write program; every other form is not atomic.
    let atomicity_exact =
        !needs_atomic_event || atomic_program.is_some_and(coverage::locked_rmw_program);
    let audited_entry = coverage::audited_entry_for_form(entry, atomicity_exact);
    let entry = &audited_entry;
    // A partial fidelity claim is diagnostic inventory, never permission to
    // emit an approximation. Exact decoded forms (including every supported
    // LOCK route) are promoted by the form-aware audit above; any route that
    // remains partial is missing an architectural facet and must fail before
    // the first emitter mutation.
    if !coverage::admitted_for_lift(entry.fidelity) {
        return Err(LiftError::unsupported(
            entry.mnemonic,
            UnsupportedSemanticsReason::ExplicitlyUnsupported,
        ));
    }
    if x87_projection::owns(entry.mnemonic) {
        return x87_projection::lift_state_image(ctx, &insn, entry, limits);
    }
    // Decoded-form selection for the legacy MMX profile: a form with an MMX
    // register operand runs its row's x87-aliased program (`mmx.asem`), never
    // a shared XMM program, and is refused when the row has none.
    if (0..insn.operand_count()).any(
        |index| matches!(insn.operand(index), OperandView::Register(register) if regmap::is_mmx(register)),
    ) {
        let program = programs::mmx_program_for(entry.mnemonic).ok_or_else(|| {
            LiftError::unsupported(
                entry.mnemonic,
                UnsupportedSemanticsReason::ExplicitlyUnsupported,
            )
        })?;
        return run_x86_program_with_limits(program, ctx, &insn, entry, limits);
    }
    if let Some(program) = atomic_program {
        return run_x86_program_with_limits(program, ctx, &insn, entry, limits);
    }
    if entry.mnemonic == "CALL"
        && !ctx
            .emitter
            .materialize_implicit_control_transfer_stack_effect(
                ImplicitControlTransferStackEffect::Call,
            )
    {
        architectura_core::verify_program_for_insn_with_limits(
            &programs::CALL,
            &insn,
            entry,
            limits,
        )?;
        let program = programs::unmaterialized_call_program();
        return run_x86_program_with_limits(program, ctx, &insn, entry, limits);
    }
    if entry.mnemonic == "RET"
        && insn.operand_count() == 0
        && !ctx
            .emitter
            .materialize_implicit_control_transfer_stack_effect(
                ImplicitControlTransferStackEffect::Return,
            )
    {
        architectura_core::verify_program_for_insn_with_limits(
            &programs::RET,
            &insn,
            entry,
            limits,
        )?;
        let program = programs::unmaterialized_return_program();
        return run_x86_program_with_limits(program, ctx, &insn, entry, limits);
    }
    if state.cet_ibt
        && let Some(program) = programs::cet_ibt_endbr_program(entry.mnemonic)
    {
        let mut ibt_entry = *entry;
        ibt_entry.fidelity = architectura_core::SemanticFidelity::exact(
            architectura_core::ObservableFacets::REGISTERS,
            architectura_core::DeterminismClass::Deterministic,
        );
        return run_x86_program_with_limits(program, ctx, &insn, &ibt_entry, limits);
    }
    let mpx_program = state
        .mpx
        .then(|| programs::mpx_state_program(entry.mnemonic))
        .flatten();
    let mpx = match (entry.mnemonic, mpx_program) {
        ("JMP", Some(_)) => mpx_jmp_resets_bounds(&insn).ok_or_else(|| {
            architectura_core::DecoderFailure::new(
                architectura_core::DecoderFailureKind::AdapterFailure,
                insn.address(),
                insn.byte_len(),
            )
            .with_detail("MPX branch effects require the relative JMP opcode")
        })?,
        (_, Some(_)) => true,
        (_, None) => false,
    };
    let shadow_program = state
        .shadow_stack
        .and_then(|policy| programs::cet_near_program(entry.mnemonic, mpx, policy));
    let ibt_program = if state.cet_ibt
        && matches!(entry.mnemonic, "CALL" | "JMP")
        && matches!(
            insn.operands().first(),
            Some(OperandView::Register(_) | OperandView::Memory(_))
        ) {
        programs::cet_ibt_near_program(
            entry.mnemonic,
            mpx,
            state.shadow_stack,
            near_ibt_notrack(&insn)?,
        )
    } else {
        None
    };
    if let Some(program) = ibt_program.or(shadow_program) {
        use architectura_core::ObservableFacets;

        let mut cet_entry = *entry;
        if shadow_program.is_some() {
            cet_entry.fidelity = partial_external_fidelity(entry.fidelity);
        }
        if ibt_program.is_some() {
            cet_entry.fidelity.facets = cet_entry
                .fidelity
                .facets
                .union(ObservableFacets::REGISTERS)
                .union(ObservableFacets::FAULTS);
        }
        return run_x86_program_with_limits(program, ctx, &insn, &cet_entry, limits);
    }
    if ctx.mode == LONG64
        && ctx.emitter.segmentation_model() == architectura_core::SegmentationModel::Architectural
        && let Some(program) = programs::architectural_near_program(entry.mnemonic, mpx)
    {
        return run_x86_program_with_limits(program, ctx, &insn, entry, limits);
    }
    if let Some(program) = mpx_program.filter(|_| mpx) {
        return run_x86_program_with_limits(program, ctx, &insn, entry, limits);
    }
    // Migration switch: a ported micro-op program supersedes the Rust handler.
    // AES/SHA/sin/cos stay compact opaque unless the emitter opts into IR.
    let evex = uses_evex(&insn, ctx.mode == LONG64);
    let mnemonic = vector_program_route(entry.mnemonic, &insn, evex);
    let evex_program = if evex {
        programs::evex_program_for(entry.mnemonic)
    } else {
        None
    };
    if let Some(prog) = evex_program
        .or_else(|| programs::program_for_with_expansion(mnemonic, ctx.emitter.opaque_expansion()))
    {
        return run_x86_program_with_limits(prog, ctx, &insn, entry, limits);
    }
    // A compatibility opaque row has no operand-role schema. Silently invoking
    // it with zero arguments would discard decoded register/value/address
    // dependencies, so explicit-operand forms must have an authored program.
    if matches!(entry.pattern, Pattern::Opaque) && insn.operand_count() != 0 {
        return Err(LiftError::unsupported(
            entry.mnemonic,
            UnsupportedSemanticsReason::MissingProgram,
        ));
    }
    if let Some(program) = entry.program {
        return run_x86_program_with_limits(program, ctx, &insn, entry, limits);
    }
    architectura_core::dispatch_with_limits(ctx, &insn, entry, limits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::record::{ActionRecorder, RecordedEventKind, SemanticAction, ValueRef};
    use architectura_core::OpaqueExpansion;
    use architectura_core::{
        AddrSpace, BinaryMode, ControlDestination, ControlTarget, ControlTransferKind, FlowClass,
        InsnView, IrEmitter, LiftCtx, MemoryView, NoState, OperandView, RegisterDesc,
        ResourceLimits, SemanticOperandRole, SemanticOperandSite, SemanticPathElement,
        SemanticProgramIdentityRef, SemanticProgramRevision, SemanticSiteRef, Writeback,
    };

    /// A hand-built instruction view for tests (no decoder dependency).
    struct MockInsn {
        ops: Vec<OperandView>,
        width: u16,
        flow: FlowClass,
    }

    impl InsnView for MockInsn {
        fn operand_count(&self) -> usize {
            self.ops.len()
        }
        fn operand(&self, i: usize) -> OperandView {
            self.ops[i].clone()
        }
        fn operand_width(&self) -> u16 {
            self.width
        }
        fn flow_control(&self) -> FlowClass {
            self.flow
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

    fn reg(cid: u32, bits: u16) -> OperandView {
        OperandView::Register(RegisterDesc::physical(cid, regmap::ARCH, bits))
    }

    fn immediate(value: u64, bits: u16) -> OperandView {
        OperandView::Immediate(
            architectura_core::DecodedImmediate::try_from_u64(value, bits)
                .expect("test immediate fits its declared width"),
        )
    }

    fn stale_semantic_site() -> SemanticSiteRef<'static> {
        static PATH: &[SemanticPathElement] = &[SemanticPathElement::Op(7)];
        SemanticSiteRef::try_new(
            SemanticProgramIdentityRef::try_new(
                "test.stale.native-site",
                SemanticProgramRevision::DEFAULT,
                &ResourceLimits::STANDARD,
            )
            .unwrap(),
            PATH,
            None,
            None,
            &ResourceLimits::STANDARD,
        )
        .unwrap()
    }

    /// The residual native tier is gone: a `Pattern::Native` row that no
    /// generated program shadows is refused before the first emitter call, so
    /// a stale semantic site set by an earlier instruction survives untouched.
    #[test]
    fn unshadowed_native_row_is_refused_before_emission() {
        let profile = profile_of(LONG64).unwrap();
        let entry = SemEntry::native("X86_TEST_UNSHADOWED_NATIVE");
        let insn = MockInsn {
            ops: Vec::new(),
            width: 64,
            flow: FlowClass::Sequential,
        };
        let mut recorder = ActionRecorder::new();
        recorder.set_semantic_site(Some(stale_semantic_site()));
        recorder.set_terminal_semantic_site(Some(stale_semantic_site()));
        let mut state = NoState;
        let error = {
            let mut context = LiftCtx {
                emitter: &mut recorder,
                arch: &X86_MANIFEST,
                mode: LONG64,
                profile,
                insn_va: insn.address(),
                next_va: insn.next_address(),
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            crate::x86::lift(&mut context, &insn, &entry).unwrap_err()
        };
        assert!(
            matches!(error, LiftError::UnsupportedSemantics(_)),
            "{error:?}"
        );
        assert!(recorder.actions.is_empty());
        let value = recorder.imm(1, 1);
        recorder.write_reg(regmap::flag(regmap::CF), value);
        let control: architectura_core::SemanticControl<ValueRef> =
            architectura_core::SemanticControl::fallthrough(
                architectura_core::DecodeTransitionIntent::Preserve,
                entry.fidelity,
            )
            .unwrap();
        let recorded = recorder.finish(control).unwrap();
        assert_eq!(recorded.semantic_sites().len(), 1);
        assert!(recorded
            .events()
            .iter()
            .all(|event| event.semantic_site.is_some()));
    }

    /// Lift `ADD rax, rbx` through the action recorder and check the stream is
    /// the neutral semantics we expect: an `Add`, a write to `RAX`, and flag
    /// writes — all produced by the shared, IR-agnostic handler.
    #[test]
    fn add_lifts_to_neutral_actions() {
        let insn = MockInsn {
            ops: vec![reg(regmap::RAX, 64), reg(regmap::RBX, 64)],
            width: 64,
            flow: FlowClass::Sequential,
        };

        let mut rec = ActionRecorder::new();
        let profile = profile_of(LONG64).unwrap();
        let mut state = NoState;

        let effect = {
            let mut ctx = LiftCtx {
                emitter: &mut rec,
                arch: &X86_MANIFEST,
                mode: LONG64,
                profile,
                insn_va: insn.address(),
                next_va: insn.next_address(),
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            crate::x86::lift(&mut ctx, &insn, &X86_SEMANTICS[table::IDX_ADD])
                .expect("valid ADD semantics")
        };

        assert_eq!(effect.kind(), ControlTransferKind::Fallthrough);

        assert!(rec.actions.iter().any(|action| matches!(
            action,
            SemanticAction::BinOp {
                op: architectura_core::BinOp::Add,
                ..
            }
        )));

        // Somewhere in the stream, RAX is written and the zero flag computed.
        let wrote_rax = rec.actions.iter().any(
            |a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::RAX),
        );
        let wrote_zf = rec
            .actions
            .iter()
            .any(|a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::ZF));
        assert!(wrote_rax, "RAX must be written");
        assert!(wrote_zf, "ZF must be written by the flag engine");
    }

    #[test]
    fn aesenc_lift_expands_only_when_requested() {
        let entry = X86_SEMANTICS
            .iter()
            .find(|entry| entry.mnemonic == "AESENC")
            .expect("AESENC");
        let insn = MockInsn {
            ops: vec![reg(regmap::VEC_BASE, 128), reg(regmap::VEC_BASE + 1, 128)],
            width: 128,
            flow: FlowClass::Sequential,
        };
        let profile = profile_of(LONG64).unwrap();
        let lift = |expansion: OpaqueExpansion| {
            let mut rec = ActionRecorder::new();
            rec.set_opaque_expansion(expansion);
            let mut state = NoState;
            {
                let mut ctx = LiftCtx {
                    emitter: &mut rec,
                    arch: &X86_MANIFEST,
                    mode: LONG64,
                    profile,
                    insn_va: insn.address(),
                    next_va: insn.next_address(),
                    image: None,
                    binary_mode: BinaryMode::Image,
                    arch_state: &mut state,
                };
                crate::x86::lift(&mut ctx, &insn, entry).expect("AESENC lifts");
            }
            rec.actions
        };
        let compact = lift(OpaqueExpansion::NONE);
        assert!(compact.iter().any(|action| matches!(
            action,
            SemanticAction::Intrinsic { descriptor, .. }
                if descriptor.identity.name.contains("aesenc")
        )));
        let expanded = lift(OpaqueExpansion::CRYPTO);
        assert!(expanded
            .iter()
            .any(|action| matches!(action, SemanticAction::Lut { .. })));
        assert!(!expanded.iter().any(|action| matches!(
            action,
            SemanticAction::Intrinsic { descriptor, .. }
                if descriptor.identity.name.contains("aesenc")
        )));
    }

    #[test]
    fn remaining_crypto_lifts_expand_only_when_requested() {
        let profile = profile_of(LONG64).unwrap();
        let cases: &[(&str, Vec<OperandView>, u16, &str)] = &[
            (
                "VSHA512MSG1",
                vec![reg(regmap::VEC_BASE, 256), reg(regmap::VEC_BASE + 1, 128)],
                256,
                "vsha512msg1",
            ),
            (
                "VSM3MSG1",
                vec![
                    reg(regmap::VEC_BASE, 128),
                    reg(regmap::VEC_BASE + 1, 128),
                    reg(regmap::VEC_BASE + 2, 128),
                ],
                128,
                "vsm3msg1",
            ),
            (
                "VCVTNEPS2BF16",
                vec![reg(regmap::VEC_BASE, 128), reg(regmap::VEC_BASE + 1, 256)],
                128,
                "vcvtneps2bf16",
            ),
        ];
        for &(mnemonic, ref ops, width, needle) in cases {
            let entry = X86_SEMANTICS
                .iter()
                .find(|entry| entry.mnemonic == mnemonic)
                .unwrap_or_else(|| panic!("{mnemonic}"));
            let insn = MockInsn {
                ops: ops.clone(),
                width,
                flow: FlowClass::Sequential,
            };
            let lift = |expansion: OpaqueExpansion| {
                let mut rec = ActionRecorder::new();
                rec.set_opaque_expansion(expansion);
                let mut state = NoState;
                {
                    let mut ctx = LiftCtx {
                        emitter: &mut rec,
                        arch: &X86_MANIFEST,
                        mode: LONG64,
                        profile,
                        insn_va: insn.address(),
                        next_va: insn.next_address(),
                        image: None,
                        binary_mode: BinaryMode::Image,
                        arch_state: &mut state,
                    };
                    crate::x86::lift(&mut ctx, &insn, entry).unwrap_or_else(|error| {
                        panic!("{mnemonic} lifts under {expansion:?}: {error}")
                    });
                }
                rec.actions
            };
            let compact = lift(OpaqueExpansion::NONE);
            assert!(
                compact.iter().any(|action| matches!(
                    action,
                    SemanticAction::Intrinsic { descriptor, .. }
                        if descriptor.identity.name.contains(needle)
                )),
                "{mnemonic} default must stay opaque ({needle})"
            );
            let expanded = lift(OpaqueExpansion::CRYPTO);
            assert!(
                !expanded.iter().any(|action| matches!(
                    action,
                    SemanticAction::Intrinsic { descriptor, .. }
                        if descriptor.identity.name.contains(needle)
                )),
                "{mnemonic} CRYPTO expansion must drop the opaque intrinsic"
            );
        }
    }

    #[test]
    fn memory_operand_expansion_separates_address_and_data_roles() {
        let mut memory = architectura_core::MemoryView::base(
            RegisterDesc::physical(regmap::RAX, regmap::ARCH, 64),
            64,
        );
        memory.displacement = 8;
        let insn = MockInsn {
            ops: vec![OperandView::Memory(memory), reg(regmap::RBX, 64)],
            width: 64,
            flow: FlowClass::Sequential,
        };
        let (control, recorder) = run_effect(&insn, "ADD");
        let recorded = recorder.finish(control).unwrap();
        let address = SemanticOperandSite::new(0, SemanticOperandRole::Address);
        let memory_data = SemanticOperandSite::new(0, SemanticOperandRole::MemoryData);
        let mut address_events = 0;
        let mut loads = 0;
        let mut stores = 0;
        for event in recorded.events() {
            let RecordedEventKind::Action(action) = &event.kind else {
                continue;
            };
            let Some(site) = event
                .semantic_site
                .and_then(|site| recorded.semantic_site(site))
            else {
                continue;
            };
            if site.operand() == Some(address) {
                address_events += 1;
            }
            if matches!(action.as_ref(), SemanticAction::Load { .. }) {
                loads += 1;
                assert_eq!(site.operand(), Some(memory_data));
            }
            if matches!(action.as_ref(), SemanticAction::Store { .. }) {
                stores += 1;
                assert_eq!(site.operand(), Some(memory_data));
            }
        }
        assert!(
            address_events >= 2,
            "read and write addresses are constructed"
        );
        assert_eq!(loads, 1);
        assert_eq!(stores, 1);
    }

    #[test]
    fn residual_opaque_rows_cannot_discard_explicit_operands() {
        let insn = MockInsn {
            ops: vec![reg(regmap::RAX, 64)],
            width: 64,
            flow: FlowClass::Sequential,
        };
        let entry = SemEntry::sys("TEST_EXPLICIT_OPAQUE", &[]);
        let mut recorder = ActionRecorder::new();
        let profile = profile_of(LONG64).unwrap();
        let mut state = NoState;
        let error = {
            let mut context = LiftCtx {
                emitter: &mut recorder,
                arch: &X86_MANIFEST,
                mode: LONG64,
                profile,
                insn_va: insn.address(),
                next_va: insn.next_address(),
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            crate::x86::lift(&mut context, &insn, &entry).unwrap_err()
        };
        assert!(matches!(
            error,
            LiftError::UnsupportedSemantics(ref unsupported)
                if unsupported.reason == UnsupportedSemanticsReason::MissingProgram
        ));
        assert!(recorder.actions.is_empty());
    }

    #[test]
    fn pause_is_a_preserved_opaque_form_not_a_pure_nop() {
        let entry = find("PAUSE");
        assert_eq!(entry.pattern, Pattern::Opaque);
        assert_eq!(
            entry.recompilation,
            architectura_core::RecompilationDisposition::PreserveForm
        );

        let insn = MockInsn {
            ops: vec![],
            width: 64,
            flow: FlowClass::Sequential,
        };
        let recording = run(&insn, "PAUSE");
        assert!(recording.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Intrinsic { descriptor, args, .. }
                if descriptor.identity.name == "PAUSE" && args.is_empty()
        )));
    }

    fn find(mnemonic: &str) -> &'static architectura_core::SemEntry {
        X86_SEMANTICS
            .iter()
            .find(|e| e.mnemonic == mnemonic)
            .expect("mnemonic in table")
    }

    fn run(insn: &MockInsn, mnemonic: &str) -> ActionRecorder {
        let mut rec = ActionRecorder::new();
        let profile = profile_of(LONG64).unwrap();
        let mut state = NoState;
        {
            let mut ctx = LiftCtx {
                emitter: &mut rec,
                arch: &X86_MANIFEST,
                mode: LONG64,
                profile,
                insn_va: 0x1000,
                next_va: 0x1003,
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            // Route through the crate's lift() so form-selected routes (MMX,
            // segmentation, x87 state images) are exercised.
            crate::x86::lift(&mut ctx, insn, find(mnemonic)).expect("valid test semantics");
        }
        rec
    }

    /// Like [`run`] but also returns the terminal control transfer — for the
    /// control-transfer families whose observable output is control itself.
    fn run_effect(
        insn: &dyn InsnView,
        mnemonic: &str,
    ) -> (SemanticControl<ValueRef>, ActionRecorder) {
        run_effect_with_recorder(insn, mnemonic, ActionRecorder::new())
    }

    fn run_effect_with_stack_policy(
        insn: &dyn InsnView,
        mnemonic: &str,
        materialize_stack: bool,
    ) -> (SemanticControl<ValueRef>, ActionRecorder) {
        let mut rec = ActionRecorder::new();
        rec.suppress_implicit_control_transfer_stack_effects(!materialize_stack);
        run_effect_with_recorder(insn, mnemonic, rec)
    }

    fn run_effect_with_recorder(
        insn: &dyn InsnView,
        mnemonic: &str,
        mut rec: ActionRecorder,
    ) -> (SemanticControl<ValueRef>, ActionRecorder) {
        let profile = profile_of(LONG64).unwrap();
        let mut state = NoState;
        let effect = {
            let mut ctx = LiftCtx {
                emitter: &mut rec,
                arch: &X86_MANIFEST,
                mode: LONG64,
                profile,
                insn_va: insn.address(),
                next_va: insn.next_address(),
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            crate::x86::lift(&mut ctx, insn, find(mnemonic)).expect("valid test semantics")
        };
        (effect, rec)
    }

    /// `INC` (IncDec pattern): adds 1 and preserves CF — the entry's
    /// carry-keeping recipe means the flag engine never writes CF, and the
    /// pattern reads no flag, so the instruction has no carry dependency.
    #[test]
    fn inc_adds_one_and_preserves_carry() {
        let insn = MockInsn {
            ops: vec![reg(regmap::RAX, 64)],
            width: 64,
            flow: FlowClass::Sequential,
        };
        let rec = run(&insn, "INC");
        let carry_writes = rec
            .actions
            .iter()
            .filter(
                |a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::CF),
            )
            .count();
        assert!(
            rec.actions.iter().any(|a| matches!(
                a,
                SemanticAction::BinOp {
                    op: architectura_core::BinOp::Add,
                    ..
                }
            )),
            "INC adds 1"
        );
        assert_eq!(carry_writes, 0, "CF is preserved, never written");
    }

    /// `IDIV` uses a poison-free divisor, guards #DE before every architectural
    /// write, and allows all six arithmetic flags to be undefined independently.
    #[test]
    fn idiv_fault_guard_precedes_all_architectural_writes() {
        let insn = MockInsn {
            ops: vec![reg(regmap::RCX, 64)],
            width: 64,
            flow: FlowClass::Sequential,
        };
        let rec = run(&insn, "IDIV");
        assert!(
            rec.actions.iter().any(|a| matches!(
                a,
                SemanticAction::BinOp {
                    op: architectura_core::BinOp::SDiv,
                    ..
                }
            )),
            "IDIV emits a signed divide"
        );
        let trap = rec
            .actions
            .iter()
            .position(|a| matches!(a, SemanticAction::TrapIf { .. }))
            .expect("IDIV guards #DE");
        assert!(
            !rec.actions
                .iter()
                .any(|a| matches!(a, SemanticAction::Fault { .. })),
            "IDIV must not fault unconditionally"
        );
        assert!(
            rec.actions[..trap].iter().all(|action| !matches!(
                action,
                SemanticAction::WriteReg { .. }
                    | SemanticAction::WriteRegCond { .. }
                    | SemanticAction::Store { .. }
                    | SemanticAction::StoreCond { .. }
            )),
            "the #DE edge observes no architectural writes"
        );
        assert!(
            rec.actions.iter().any(
                |a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::RDX)
            ),
            "IDIV writes the remainder to RDX"
        );
        let undefined_flags = rec.actions[trap + 1..]
            .iter()
            .filter(|action| {
                matches!(
                    action,
                    SemanticAction::WriteRegCond {
                        value: ValueRef::Choice(_),
                        ..
                    }
                )
            })
            .count();
        assert_eq!(
            undefined_flags, 6,
            "successful IDIV can leave all six arithmetic status flags unspecified"
        );
    }

    /// `XADD rax, rbx` (Native L3): `tmp = rax + rbx; rbx = rax; rax = tmp` — an
    /// Add and writes to both operands.
    #[test]
    fn xadd_exchanges_and_adds() {
        let insn = MockInsn {
            ops: vec![reg(regmap::RAX, 64), reg(regmap::RBX, 64)],
            width: 64,
            flow: FlowClass::Sequential,
        };
        let rec = run(&insn, "XADD");
        assert!(rec.actions.iter().any(|a| matches!(
            a,
            SemanticAction::BinOp {
                op: architectura_core::BinOp::Add,
                ..
            }
        )));
        let wrote_rax = rec.actions.iter().any(
            |a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::RAX),
        );
        let wrote_rbx = rec.actions.iter().any(
            |a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::RBX),
        );
        assert!(wrote_rax && wrote_rbx, "XADD writes both operands");
    }

    // ── control transfers with side effects (programs in programs.rs) ──

    /// `CALL rel` (direct near call): pushes the return address and transfers to
    /// the operand's absolute target VA.
    #[test]
    fn call_pushes_return_address_direct() {
        let insn = MockInsn {
            ops: vec![immediate(0x2000, 64)],
            width: 64,
            flow: FlowClass::Call,
        };
        let (effect, rec) = run_effect(&insn, "CALL");
        assert!(
            rec.actions
                .iter()
                .any(|a| matches!(a, SemanticAction::Store { .. })),
            "CALL pushes the return address"
        );
        assert!(
            rec.actions.iter().any(
                |a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::RSP)
            ),
            "CALL adjusts RSP"
        );
        let call = effect.call().expect("expected a call transfer");
        assert!(matches!(
            call.target().destination(),
            ControlDestination::Target(ControlTarget::Direct(0x2000))
        ));
        assert!(matches!(
            call.continuation()
                .map(|continuation| continuation.target()),
            Some(ControlTarget::Direct(0x1003))
        ));
    }

    #[test]
    fn direct_call_stack_materialization_can_be_suppressed() {
        let insn = MockInsn {
            ops: vec![immediate(0x2000, 64)],
            width: 64,
            flow: FlowClass::Call,
        };
        let (effect, rec) = run_effect_with_stack_policy(&insn, "CALL", false);
        assert!(
            !rec.actions
                .iter()
                .any(|action| matches!(action, SemanticAction::Store { .. })),
            "the opt-out emits no return-address store"
        );
        assert!(
            !rec.actions.iter().any(|action| {
                matches!(action, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::RSP)
            }),
            "the opt-out emits no RSP write"
        );
        let call = effect.call().expect("expected a call transfer");
        assert!(matches!(
            call.target().destination(),
            ControlDestination::Target(ControlTarget::Direct(0x2000))
        ));
        assert!(matches!(
            call.continuation()
                .map(|continuation| continuation.target()),
            Some(ControlTarget::Direct(0x1003))
        ));
    }

    /// `CALL r64` (indirect near call): still pushes, but the target is the
    /// register value (an indirect edge).
    #[test]
    fn call_indirect_reads_operand_target() {
        let insn = MockInsn {
            ops: vec![reg(regmap::RAX, 64)],
            width: 64,
            flow: FlowClass::IndirectCall,
        };
        let (effect, rec) = run_effect(&insn, "CALL");
        assert!(
            rec.actions
                .iter()
                .any(|a| matches!(a, SemanticAction::Store { .. })),
            "indirect CALL still pushes the return address"
        );
        assert!(matches!(
            effect
                .call()
                .expect("expected a call transfer")
                .target()
                .destination(),
            ControlDestination::Target(ControlTarget::Indirect(_))
        ));
    }

    #[test]
    fn stack_relative_indirect_call_reads_target_before_optional_push() {
        let insn = MockInsn {
            ops: vec![OperandView::Memory(MemoryView {
                base: Some(RegisterDesc::physical(regmap::RSP, regmap::ARCH, 64)),
                index: None,
                index_signed: false,
                displacement: 0x18,
                size_bits: 64,
                segment: None,
                writeback: Writeback::None,
                space: AddrSpace::Data,
            })],
            width: 64,
            flow: FlowClass::IndirectCall,
        };

        for materialize_stack in [true, false] {
            let (effect, rec) = run_effect_with_stack_policy(&insn, "CALL", materialize_stack);
            let target_read = rec
                .actions
                .iter()
                .position(|action| matches!(action, SemanticAction::Load { .. }))
                .expect("indirect memory target is read");
            let push = rec
                .actions
                .iter()
                .position(|action| matches!(action, SemanticAction::Store { .. }));
            if materialize_stack {
                assert!(target_read < push.expect("default CALL pushes"));
            } else {
                assert!(push.is_none(), "opt-out omits only the implicit push");
                assert!(!rec.actions.iter().any(|action| {
                    matches!(action, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::RSP)
                }));
            }
            assert!(matches!(
                effect
                    .call()
                    .expect("expected a call transfer")
                    .target()
                    .destination(),
                ControlDestination::Target(ControlTarget::Indirect(_))
            ));
        }
    }

    /// `RET` (near): pops the return address and adjusts RSP.
    #[test]
    fn ret_pops_return_address() {
        let insn = MockInsn {
            ops: vec![],
            width: 64,
            flow: FlowClass::Return,
        };
        let (effect, rec) = run_effect(&insn, "RET");
        assert!(
            rec.actions
                .iter()
                .any(|a| matches!(a, SemanticAction::Load { .. })),
            "RET pops (loads) the return address"
        );
        assert!(
            rec.actions.iter().any(
                |a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::RSP)
            ),
            "RET adjusts RSP"
        );
        assert_eq!(effect.kind(), ControlTransferKind::Return);
        assert!(matches!(
            effect.edges().unwrap().successors()[0].destination(),
            ControlDestination::Target(ControlTarget::Indirect(_))
        ));
    }

    #[test]
    fn plain_ret_stack_materialization_can_be_suppressed() {
        let insn = MockInsn {
            ops: vec![],
            width: 64,
            flow: FlowClass::Return,
        };
        let (effect, rec) = run_effect_with_stack_policy(&insn, "RET", false);
        assert!(
            !rec.actions
                .iter()
                .any(|action| matches!(action, SemanticAction::Load { .. })),
            "native re-emission leaves the return-address pop to hardware RET"
        );
        assert!(
            !rec.actions.iter().any(|action| {
                matches!(action, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::RSP)
            }),
            "native re-emission leaves the implicit RSP increment to hardware RET"
        );
        assert_eq!(effect.kind(), ControlTransferKind::Return);
        assert!(matches!(
            effect.edges().unwrap().successors()[0].destination(),
            ControlDestination::Incomplete(_)
        ));
    }

    #[test]
    fn ret_imm_keeps_faithful_stack_semantics_when_plain_ret_cannot_represent_it() {
        let insn = MockInsn {
            ops: vec![immediate(0x20, 16)],
            width: 64,
            flow: FlowClass::Return,
        };
        let (effect, rec) = run_effect_with_stack_policy(&insn, "RET", false);
        assert!(rec
            .actions
            .iter()
            .any(|action| matches!(action, SemanticAction::Load { .. })));
        assert!(rec.actions.iter().any(|action| {
            matches!(action, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::RSP)
        }));
        assert_eq!(effect.kind(), ControlTransferKind::Return);
    }

    /// `RET imm16`: pops, then releases `imm16` extra stack bytes (a second RSP add).
    #[test]
    fn ret_imm_releases_extra_stack() {
        let insn = MockInsn {
            ops: vec![immediate(0x20, 16)],
            width: 64,
            flow: FlowClass::Return,
        };
        let (effect, rec) = run_effect(&insn, "RET");
        let adds = rec
            .actions
            .iter()
            .filter(|a| {
                matches!(
                    a,
                    SemanticAction::BinOp {
                        op: architectura_core::BinOp::Add,
                        ..
                    }
                )
            })
            .count();
        assert!(
            adds >= 2,
            "RET imm16 adds the pop width then the imm16 release, got {adds}"
        );
        assert_eq!(effect.kind(), ControlTransferKind::Return);
        assert!(matches!(
            effect.edges().unwrap().successors()[0].destination(),
            ControlDestination::Target(ControlTarget::Indirect(_))
        ));
    }

    /// `LOOP rel8`: decrements RCX and conditionally branches to the operand VA.
    #[test]
    fn loop_decrements_rcx_and_branches() {
        let insn = MockInsn {
            ops: vec![immediate(0x1800, 64)],
            width: 64,
            flow: FlowClass::ConditionalBranch,
        };
        let (effect, rec) = run_effect(&insn, "LOOP");
        assert!(
            rec.actions.iter().any(
                |a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::RCX)
            ),
            "LOOP decrements RCX"
        );
        assert!(
            !rec.actions.iter().any(|a| matches!(
                a,
                SemanticAction::BinOp {
                    op: architectura_core::BinOp::And,
                    ..
                }
            )),
            "plain LOOP has no zero-flag conjunction"
        );
        assert_eq!(effect.kind(), ControlTransferKind::Branch);
        let successors = effect.edges().unwrap().successors();
        assert!(matches!(
            successors[0].destination(),
            ControlDestination::Target(ControlTarget::Direct(0x1800))
        ));
        assert!(matches!(
            successors[1].destination(),
            ControlDestination::Target(ControlTarget::Direct(0x1003))
        ));
    }

    /// `LOOPE`/`LOOPNE`: additionally conjoin `RCX != 0` with the zero flag — an
    /// extra `And` that plain `LOOP` lacks.
    #[test]
    fn loope_loopne_conjoin_zero_flag() {
        for mn in ["LOOPE", "LOOPNE"] {
            let insn = MockInsn {
                ops: vec![immediate(0x1800, 64)],
                width: 64,
                flow: FlowClass::ConditionalBranch,
            };
            let (effect, rec) = run_effect(&insn, mn);
            assert!(
                rec.actions.iter().any(|a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::RCX)),
                "{mn} decrements RCX"
            );
            assert!(
                rec.actions.iter().any(|a| matches!(
                    a,
                    SemanticAction::BinOp {
                        op: architectura_core::BinOp::And,
                        ..
                    }
                )),
                "{mn} conjoins RCX!=0 with the zero flag"
            );
            assert_eq!(
                effect.kind(),
                ControlTransferKind::Branch,
                "{mn} is a conditional branch"
            );
            assert!(matches!(
                effect.edges().unwrap().successors()[0].destination(),
                ControlDestination::Target(ControlTarget::Direct(_))
            ));
        }
    }

    /// Regression: `SBB` folds the carry in with a *subtraction* (`(a-b)-CF`).
    /// The shared carry-in path once hardcoded `Add`, silently computing
    /// `(a-b)+CF`. `ADC` (same macro, opposite op) must still add its carry.
    #[test]
    fn sbb_subtracts_the_carry_adc_adds_it() {
        let ops = || vec![reg(regmap::RAX, 64), reg(regmap::RBX, 64)];
        let sbb = MockInsn {
            ops: ops(),
            width: 64,
            flow: FlowClass::Sequential,
        };
        let subs = run(&sbb, "SBB")
            .actions
            .iter()
            .filter(|a| {
                matches!(
                    a,
                    SemanticAction::BinOp {
                        op: architectura_core::BinOp::Sub,
                        ..
                    }
                )
            })
            .count();
        assert!(
            subs >= 2,
            "SBB emits the base subtract and a carry subtract, got {subs}"
        );
        let adc = MockInsn {
            ops: ops(),
            width: 64,
            flow: FlowClass::Sequential,
        };
        let adds = run(&adc, "ADC")
            .actions
            .iter()
            .filter(|a| {
                matches!(
                    a,
                    SemanticAction::BinOp {
                        op: architectura_core::BinOp::Add,
                        ..
                    }
                )
            })
            .count();
        assert!(
            adds >= 2,
            "ADC emits the base add and a carry add, got {adds}"
        );
    }

    /// Regression: ADC/SBB compute the carry-*out* with the two-step recipe
    /// (`carry1 || carry2`), so CF is right on carry-propagation inputs. The
    /// `BinOp::Or` that combines the two carry stages is the tell — plain
    /// ADD/SUB never OR two carry terms for a flag.
    #[test]
    fn adc_sbb_carry_out_is_two_step() {
        let ops = || vec![reg(regmap::RAX, 64), reg(regmap::RBX, 64)];
        let has_flag_or = |mn| {
            let insn = MockInsn {
                ops: ops(),
                width: 64,
                flow: FlowClass::Sequential,
            };
            run(&insn, mn).actions.iter().any(|a| {
                matches!(
                    a,
                    SemanticAction::BinOp {
                        op: architectura_core::BinOp::Or,
                        bits: 1,
                        ..
                    }
                )
            })
        };
        assert!(has_flag_or("ADC"), "ADC ORs both carry stages for CF");
        assert!(has_flag_or("SBB"), "SBB ORs both borrow stages for CF");
        assert!(
            !has_flag_or("ADD"),
            "plain ADD uses a single-step CF (no flag-width Or)"
        );
        assert!(
            !has_flag_or("SUB"),
            "plain SUB uses a single-step CF (no flag-width Or)"
        );
    }

    /// A mock carrying a condition predicate — `CMPccXADD` recovers its `cc` via
    /// [`InsnView::predicate`].
    struct CcMock {
        ops: Vec<OperandView>,
        cc: architectura_core::Cond,
    }
    impl InsnView for CcMock {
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
            5
        }
        fn address(&self) -> u64 {
            0x1000
        }
        fn next_address(&self) -> u64 {
            0x1005
        }
        fn predicate(&self) -> Option<architectura_core::Cond> {
            Some(self.cc)
        }
    }

    /// CMPccXADD lifts to exactly one indivisible `CompareAdd` event whose
    /// condition is the decoded predicate; the former load/select/store
    /// approximation (an ordinary load and store of the memory operand) is gone.
    #[test]
    fn cmpccxadd_lifts_to_one_compare_add_event() {
        let mem = OperandView::Memory(architectura_core::MemoryView::base(
            RegisterDesc::physical(regmap::RAX, regmap::ARCH, 64),
            64,
        ));
        let insn = CcMock {
            ops: vec![mem, reg(regmap::RBX, 64), reg(regmap::RCX, 64)],
            cc: architectura_core::Cond::ULe, // CMPBEXADD
        };
        let mut rec = ActionRecorder::new();
        let mut state = NoState;
        {
            let mut ctx = LiftCtx {
                emitter: &mut rec,
                arch: &X86_MANIFEST,
                mode: LONG64,
                profile: profile_of(LONG64).unwrap(),
                insn_va: insn.address(),
                next_va: insn.next_address(),
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            crate::x86::lift(&mut ctx, &insn, find("CMPccXADD")).expect("CMPccXADD lifts");
        }
        let ops: Vec<_> = rec
            .actions
            .iter()
            .filter_map(|action| match action {
                SemanticAction::AtomicRmw { op, .. } => Some(*op),
                _ => None,
            })
            .collect();
        assert_eq!(
            ops,
            [architectura_core::AtomicOp::CompareAdd(
                architectura_core::Cond::ULe
            )]
        );
        assert!(!rec.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Load { .. } | SemanticAction::Store { .. }
        )));
    }

    /// `BT rax, rcx` (Native L3): sets CF from the tested bit, no writeback.
    #[test]
    fn bt_sets_carry_from_bit() {
        let insn = MockInsn {
            ops: vec![reg(regmap::RAX, 64), reg(regmap::RCX, 64)],
            width: 64,
            flow: FlowClass::Sequential,
        };
        let rec = run(&insn, "BT");
        assert!(rec.actions.iter().any(
            |a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::CF)
        ));
    }

    fn try_lift_with_limits(
        insn: &dyn InsnView,
        entry: &SemEntry,
        limits: &architectura_core::ResourceLimits,
    ) -> (
        Result<SemanticControl<ValueRef>, architectura_core::LiftError>,
        ActionRecorder,
    ) {
        let mut rec = ActionRecorder::new();
        let profile = profile_of(LONG64).unwrap();
        let mut state = NoState;
        let result = {
            let mut ctx = LiftCtx {
                emitter: &mut rec,
                arch: &X86_MANIFEST,
                mode: LONG64,
                profile,
                insn_va: 0x1000,
                next_va: 0x1003,
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            crate::x86::lift_with_limits(&mut ctx, insn, entry, limits)
        };
        (result, rec)
    }

    #[test]
    fn checked_lift_snapshots_external_instruction_once() {
        struct CountingInsn {
            inner: MockInsn,
            calls: core::cell::Cell<usize>,
        }

        impl InsnView for CountingInsn {
            fn operand_count(&self) -> usize {
                self.inner.operand_count()
            }
            fn operand(&self, i: usize) -> OperandView {
                self.calls.set(self.calls.get() + 1);
                self.inner.operand(i)
            }
            fn operand_width(&self) -> u16 {
                self.inner.operand_width()
            }
            fn flow_control(&self) -> FlowClass {
                self.inner.flow_control()
            }
            fn byte_len(&self) -> usize {
                self.inner.byte_len()
            }
            fn address(&self) -> u64 {
                self.inner.address()
            }
            fn next_address(&self) -> u64 {
                self.inner.next_address()
            }
        }

        let insn = CountingInsn {
            inner: MockInsn {
                ops: vec![reg(regmap::RAX, 64), reg(regmap::RBX, 64)],
                width: 64,
                flow: FlowClass::Sequential,
            },
            calls: core::cell::Cell::new(0),
        };
        let (result, rec) = try_lift_with_limits(
            &insn,
            find("ADD"),
            &architectura_core::ResourceLimits::STANDARD,
        );
        assert!(result.is_ok());
        assert!(!rec.actions.is_empty());
        assert_eq!(
            insn.calls.get(),
            insn.operand_count(),
            "the external decoder view is queried exactly once per operand"
        );
    }

    #[test]
    fn malformed_decoded_input_fails_before_emission() {
        let insn = MockInsn {
            ops: vec![
                reg(regmap::RAX, 64),
                OperandView::MultiReg(Default::default()),
            ],
            width: 64,
            flow: FlowClass::Sequential,
        };
        let (result, rec) = try_lift_with_limits(
            &insn,
            find("ADD"),
            &architectura_core::ResourceLimits::STANDARD,
        );
        assert!(matches!(
            result,
            Err(architectura_core::LiftError::MalformedDecodedInput(
                architectura_core::MalformedDecodedInput::EmptyRegisterList { operand: 1 }
            ))
        ));
        assert!(rec.actions.is_empty());
    }

    #[test]
    fn malformed_semantics_fail_before_emission() {
        use architectura_core::{EffectSpecRef, ImmExprRef, MicroOpRef, SemProgram};

        static BAD_OPS: &[MicroOpRef<'static>] = &[
            MicroOpRef::Const {
                dst: 0,
                val: ImmExprRef::Lit(1),
                w: ImmExprRef::Lit(64),
            },
            MicroOpRef::EffAddr { dst: 1, op: 0 },
            MicroOpRef::Return(EffectSpecRef::FallThrough),
        ];
        static BAD: SemProgram = SemProgram::new(2, BAD_OPS);

        let insn = MockInsn {
            ops: vec![immediate(1, 64)],
            width: 64,
            flow: FlowClass::Sequential,
        };
        let entry = SemEntry::nop("MALFORMED").program(&BAD);
        let (result, rec) =
            try_lift_with_limits(&insn, &entry, &architectura_core::ResourceLimits::STANDARD);
        assert!(matches!(
            result,
            Err(architectura_core::LiftError::MalformedSemantics(ref errors))
                if errors.contains(|kind| matches!(kind,
                    architectura_core::VerifyErrorKind::ExpectedAddressOperand { operand: 0 }))
        ));
        assert!(rec.actions.is_empty());
    }

    #[test]
    fn unsupported_and_resource_failures_are_distinct_and_emit_nothing() {
        let insn = MockInsn {
            ops: vec![reg(regmap::RAX, 64), reg(regmap::RBX, 64)],
            width: 64,
            flow: FlowClass::Sequential,
        };
        let unsupported = SemEntry::native("NO_SUCH_NATIVE");
        let (result, rec) = try_lift_with_limits(
            &insn,
            &unsupported,
            &architectura_core::ResourceLimits::STANDARD,
        );
        assert!(matches!(
            result,
            Err(architectura_core::LiftError::UnsupportedSemantics(_))
        ));
        assert!(rec.actions.is_empty());

        let mut limits = architectura_core::ResourceLimits::STANDARD;
        limits.instruction_operands = 1;
        let (result, rec) = try_lift_with_limits(&insn, find("ADD"), &limits);
        assert!(matches!(
            result,
            Err(architectura_core::LiftError::ResourceExhaustion(
                architectura_core::LimitExceeded {
                    resource: architectura_core::ResourceKind::InstructionOperands,
                    ..
                }
            ))
        ));
        assert!(rec.actions.is_empty());
    }

    #[test]
    fn manifest_is_well_formed() {
        assert_eq!(X86_MANIFEST.name, "x86-64");
        assert!(X86_MANIFEST.register_file.zero_register.is_none());
        assert_eq!(X86_MANIFEST.flag_model.flags.len(), 6);
        assert!(X86_SEMANTICS.len() > 1);
    }
}

/// End-to-end tests over the real iced-x86 decoder: decode machine bytes →
/// resolve the table entry → lift through the recorder. The decoder is a dev
/// dependency so this validation also runs without selecting the public
/// optional `iced` feature.
#[cfg(test)]
mod iced_tests {
    use super::*;
    use crate::record::{ActionRecorder, SemanticAction, ValueRef};
    use crate::x86::decode::{decoder_catalog, sem_index, IcedX86Decoder};
    use architectura_core::{
        lookup, AtomicDomain, AtomicInterleaving, AtomicOp, AtomicScope, AtomicUnit, Atomicity,
        BinOp, BinaryMode, CompareExchangeFailureOrdering, ControlDestination, ControlTransferKind,
        DecodeContext, Decoder, DecoderFailureKind, EnabledFeatures, Flag, InsnView, LiftCtx,
        LiftError, MemoryEventKind, MemoryOrdering, NoDecodeState, NoState, RegisterWritePolicy,
        ResourceLimits, SemanticControl, TrapImmediateRole, TrapImmediateSource, TrapPayload,
        ValidatedInsn,
    };

    fn decode_context(cpu_mode: architectura_core::CpuMode) -> DecodeContext<NoDecodeState> {
        DecodeContext::for_manifest(
            &X86_MANIFEST,
            cpu_mode,
            EnabledFeatures::try_from_iter(
                (0..X86_MANIFEST.extensions.len()).map(|id| {
                    architectura_core::DecodeFeature(
                        u16::try_from(id).expect("test manifest is small"),
                    )
                }),
                &ResourceLimits::STANDARD,
            )
            .unwrap(),
            NoDecodeState,
            &ResourceLimits::STANDARD,
        )
        .unwrap()
    }

    fn lift_bytes_at_in_mode(
        bytes: &[u8],
        address: u64,
        cpu_mode: architectura_core::CpuMode,
    ) -> (String, ActionRecorder) {
        let dec = IcedX86Decoder;
        let insn = dec
            .decode(bytes, address, &decode_context(cpu_mode))
            .expect("decodes")
            .instruction;
        let idx = sem_index(insn.instruction()).expect("mnemonic in table");
        let entry = lookup(X86_SEMANTICS, idx).expect("valid index");
        let name = entry.mnemonic.to_string();

        let mut rec = ActionRecorder::new();
        let profile = profile_of(cpu_mode).unwrap();
        let mut state = NoState;
        {
            let mut ctx = LiftCtx {
                emitter: &mut rec,
                arch: &X86_MANIFEST,
                mode: cpu_mode,
                profile,
                insn_va: insn.address(),
                next_va: insn.next_address(),
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            crate::x86::lift(&mut ctx, &insn, entry).expect("decoded instruction must lift");
        }
        (name, rec)
    }

    fn lift_bytes_in_mode(
        bytes: &[u8],
        cpu_mode: architectura_core::CpuMode,
    ) -> (String, ActionRecorder) {
        lift_bytes_at_in_mode(bytes, 0x1000, cpu_mode)
    }

    fn lift_bytes(bytes: &[u8]) -> (String, ActionRecorder) {
        lift_bytes_in_mode(bytes, LONG64)
    }

    #[test]
    fn fxrestore_long_mode_reads_every_field_before_publishing_state() {
        for bytes in [
            &[0x0f, 0xae, 0x09][..],
            &[0x48, 0x0f, 0xae, 0x09],
            &[0x67, 0x0f, 0xae, 0x09],
        ] {
            let (_, result, rec) = try_lift_bytes(bytes);
            assert!(result.is_ok(), "{result:?}");
            let first_write = rec
                .actions
                .iter()
                .position(|action| {
                    matches!(
                        action,
                        SemanticAction::WriteReg { .. } | SemanticAction::WriteRegCond { .. }
                    )
                })
                .unwrap();
            assert!(
                rec.actions[first_write..].iter().all(|action| !matches!(
                    action,
                    SemanticAction::Load { .. }
                        | SemanticAction::LoadCond { .. }
                        | SemanticAction::TrapIf { .. }
                )),
                "a memory/validity fault must not observe partial restored state"
            );
            assert!(!rec.actions.iter().any(|action| matches!(
                action,
                SemanticAction::Intrinsic { .. } | SemanticAction::IntrinsicMulti { .. }
            )));
            assert_eq!(
                rec.actions
                    .iter()
                    .filter(|action| matches!(
                        action, SemanticAction::TrapIf { kind, .. } if kind.name == "#GP"
                    ))
                    .count(),
                2
            );
            for cid in [
                regmap::FPU_IP,
                regmap::FPU_DP,
                regmap::FPU_OP,
                regmap::FPU_CS,
                regmap::FPU_DS,
            ] {
                assert!(rec.actions.iter().any(|action| matches!(
                    action, SemanticAction::WriteRegCond { reg, .. } if reg.id.cid == cid
                )));
            }
        }
    }

    fn try_lift_fx_in_mode(
        bytes: &[u8],
        cpu_mode: architectura_core::CpuMode,
    ) -> (Result<SemanticControl<ValueRef>, LiftError>, ActionRecorder) {
        try_lift_recoded_in_mode(bytes, cpu_mode, None)
    }

    /// Lift `bytes`, optionally re-coded to `code` first: iced decodes `9B`
    /// as a standalone WAIT, so the waiting FSTENV/FSAVE rows are reached
    /// only through an instruction carrying their code.
    fn try_lift_recoded_in_mode(
        bytes: &[u8],
        cpu_mode: architectura_core::CpuMode,
        code: Option<iced_x86::Code>,
    ) -> (Result<SemanticControl<ValueRef>, LiftError>, ActionRecorder) {
        let insn = IcedX86Decoder
            .decode(bytes, 0x1000, &decode_context(cpu_mode))
            .expect("decodes")
            .instruction;
        let insn = match code {
            Some(code) => {
                let mut recoded = insn.into_instruction();
                recoded.set_code(code);
                crate::x86::decode::IcedInsn::try_from(recoded).expect("recoded instruction")
            }
            None => insn,
        };
        let idx = sem_index(insn.instruction()).expect("mnemonic in table");
        let entry = lookup(X86_SEMANTICS, idx).expect("valid index");
        let mut rec = ActionRecorder::new();
        let mut state = NoState;
        let result = {
            let mut ctx = LiftCtx {
                emitter: &mut rec,
                arch: &X86_MANIFEST,
                mode: cpu_mode,
                profile: profile_of(cpu_mode).unwrap(),
                insn_va: insn.address(),
                next_va: insn.next_address(),
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            crate::x86::lift(&mut ctx, &insn, entry)
        };
        (result, rec)
    }

    /// Width and (when constant) value of a recorded address.
    fn recorded_address(rec: &ActionRecorder, value: &ValueRef) -> (u16, Option<u64>) {
        match value {
            ValueRef::Imm { value, bits } => (*bits, Some(*value)),
            ValueRef::Reg(desc) => (desc.bits, None),
            ValueRef::Temp(id) => rec
                .actions
                .iter()
                .find_map(|action| match action {
                    SemanticAction::BinOp {
                        dst,
                        op,
                        a,
                        b,
                        bits,
                    } if dst == id => {
                        let known =
                            match (op, recorded_address(rec, a).1, recorded_address(rec, b).1) {
                                (BinOp::Add, Some(a), Some(b)) => {
                                    Some(a.wrapping_add(b) & (u64::MAX >> (64 - bits)))
                                }
                                _ => None,
                            };
                        Some((*bits, known))
                    }
                    SemanticAction::Convert { dst, to_bits, .. } if dst == id => {
                        Some((*to_bits, None))
                    }
                    _ => None,
                })
                .expect("address temporary is defined"),
            other => panic!("unexpected address {other:?}"),
        }
    }

    /// `(offset, bits, guarded)` accesses touch every byte of a `size`-byte
    /// operand exactly once: unguarded accesses directly, guarded ones as
    /// complementary pairs (the same bytes under a guard and its inverse).
    fn assert_operand_accessed_once(accesses: &[(u64, u16, bool)], size: u64) {
        let mut count = vec![0u32; size as usize];
        for &(offset, bits, guarded) in accesses {
            let weight = if guarded {
                let pairs = accesses
                    .iter()
                    .filter(|&&a| a == (offset, bits, true))
                    .count();
                assert_eq!(pairs, 2, "guarded access at {offset} lacks its complement");
                1
            } else {
                2
            };
            for byte in offset..offset + u64::from(bits / 8) {
                count[byte as usize] += weight;
            }
        }
        for (byte, &count) in count.iter().enumerate() {
            assert_eq!(count, 2, "operand byte {byte} accessed {count}/2 times");
        }
    }

    /// Every load of a lifted absolute-address (`[0x2000]`) form, as
    /// `(offset, bits, guarded)`.
    fn absolute_loads(rec: &ActionRecorder) -> Vec<(u64, u16, bool)> {
        rec.actions
            .iter()
            .filter_map(|action| match action {
                SemanticAction::Load { addr, request, .. } => Some((addr, request, false)),
                SemanticAction::LoadCond { addr, request, .. } => Some((addr, request, true)),
                _ => None,
            })
            .map(|(addr, request, guarded)| {
                let known = recorded_address(rec, addr).1.expect("absolute address");
                (known - 0x2000, request.data_width_bits, guarded)
            })
            .collect()
    }

    #[test]
    fn fxrestore_long_mode_accesses_the_whole_512_byte_operand() {
        // fxrstor [0x2000] and fxrstor64 [0x2000]
        for bytes in [
            &[0x0f, 0xae, 0x0c, 0x25, 0x00, 0x20, 0x00, 0x00][..],
            &[0x48, 0x0f, 0xae, 0x0c, 0x25, 0x00, 0x20, 0x00, 0x00],
        ] {
            let (result, rec) = try_lift_fx_in_mode(bytes, LONG64);
            assert!(result.is_ok(), "{result:?}");
            assert_operand_accessed_once(&absolute_loads(&rec), 512);
        }
    }

    #[test]
    fn fxrestore_protected_mode_reads_the_32_bit_image_at_32_bit_addresses() {
        // fxrstor [ecx]; fxrstor [0x2000]; fxrstor [bx] (67: 16-bit address size)
        for bytes in [
            &[0x0f, 0xae, 0x09][..],
            &[0x0f, 0xae, 0x0d, 0x00, 0x20, 0x00, 0x00],
            &[0x67, 0x0f, 0xae, 0x0f],
        ] {
            let (result, rec) = try_lift_fx_in_mode(bytes, PROT32);
            assert!(result.is_ok(), "{bytes:02x?}: {result:?}");
            let first_write = rec
                .actions
                .iter()
                .position(|action| {
                    matches!(
                        action,
                        SemanticAction::WriteReg { .. } | SemanticAction::WriteRegCond { .. }
                    )
                })
                .unwrap();
            assert!(
                rec.actions[first_write..].iter().all(|action| !matches!(
                    action,
                    SemanticAction::Load { .. }
                        | SemanticAction::LoadCond { .. }
                        | SemanticAction::TrapIf { .. }
                )),
                "a memory/validity fault must not observe partial restored state"
            );
            assert!(!rec.actions.iter().any(|action| matches!(
                action,
                SemanticAction::Intrinsic { .. } | SemanticAction::IntrinsicMulti { .. }
            )));
            assert_eq!(
                rec.actions
                    .iter()
                    .filter(|action| matches!(
                        action, SemanticAction::TrapIf { kind, .. } if kind.name == "#GP"
                    ))
                    .count(),
                2
            );
            let mut fields = Vec::new();
            for action in &rec.actions {
                let (addr, request, guarded) = match action {
                    SemanticAction::Load { addr, request, .. } => (addr, request, false),
                    SemanticAction::LoadCond { addr, request, .. } => (addr, request, true),
                    _ => continue,
                };
                let (bits, known) = recorded_address(&rec, addr);
                assert_eq!((bits, request.address_width_bits), (32, 32));
                fields.push((known, request.data_width_bits, guarded));
            }
            // MXCSR, eight environment fields, eight x87 slots and XMM0-7,
            // the nine SSE loads again under the inverse guard, and 34
            // probes of the bytes no field reads (including rows 288..511).
            assert_eq!(fields.len(), 1 + 8 + 8 + 8 + 9 + 34);
            if bytes.len() == 7 {
                let offsets: Vec<_> = fields
                    .iter()
                    .map(|&(known, bits, guarded)| (known.unwrap() - 0x2000, bits, guarded))
                    .collect();
                let mut expected = vec![
                    (0, 16, false),
                    (2, 16, false),
                    (4, 8, false),
                    (6, 16, false),
                    (8, 32, false),
                    (12, 16, false),
                    (16, 32, false),
                    (20, 16, false),
                    (24, 32, true),
                ];
                expected.extend((0..8).map(|n| (32 + 16 * n, 80, false)));
                expected.extend((0..8).map(|n| (160 + 16 * n, 128, true)));
                assert!(expected.iter().all(|field| offsets.contains(field)));
                assert_operand_accessed_once(&offsets, 512);
            }
            let vector_writes: Vec<u32> = rec
                .actions
                .iter()
                .filter_map(|action| match action {
                    SemanticAction::WriteReg { reg, .. }
                        if (regmap::VEC_BASE..regmap::VEC_BASE + 32).contains(&reg.id.cid) =>
                    {
                        Some(reg.id.cid - regmap::VEC_BASE)
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(vector_writes, (0..8).collect::<Vec<_>>());
            for cid in [
                regmap::FPU_IP,
                regmap::FPU_DP,
                regmap::FPU_OP,
                regmap::FPU_CS,
                regmap::FPU_DS,
                regmap::FPU_POINTER_KNOWN_BITS,
            ] {
                assert!(rec.actions.iter().any(|action| matches!(
                    action, SemanticAction::WriteRegCond { reg, .. } if reg.id.cid == cid
                )));
            }
        }
        // FS/GS forms lift: the alignment check tests the base-added address.
        for (bytes, mode) in [
            (&[0x64, 0x0f, 0xae, 0x09][..], PROT32),
            (&[0x65, 0x0f, 0xae, 0x09][..], PROT32),
        ] {
            let (result, _) = try_lift_fx_in_mode(bytes, mode);
            assert!(result.is_ok(), "{bytes:02x?}: {result:?}");
        }
    }

    #[test]
    fn x87_environment_default_routes_lift_in_protected_and_long_mode() {
        // FLDENV/FRSTOR: exact, every load before the first write, addresses
        // at the mode's width; image size by operand size. The 32-bit image's
        // four reserved dword halves are probed so the whole operand faults.
        for (mode, address_bits, bytes, loads, data_registers) in [
            (
                PROT32,
                32,
                &[0xd9, 0x25, 0x00, 0x20, 0x00, 0x00][..],
                11,
                false,
            ),
            (
                PROT32,
                32,
                &[0x66, 0xd9, 0x25, 0x00, 0x20, 0x00, 0x00],
                7,
                false,
            ),
            (PROT32, 32, &[0xdd, 0x25, 0x00, 0x20, 0x00, 0x00], 19, true),
            (
                PROT32,
                32,
                &[0x66, 0xdd, 0x25, 0x00, 0x20, 0x00, 0x00],
                15,
                true,
            ),
            (PROT32, 32, &[0x67, 0xdd, 0x27], 19, true),
            (LONG64, 64, &[0xd9, 0x20], 11, false),
            (LONG64, 64, &[0x66, 0xdd, 0x20], 15, true),
        ] {
            let (result, rec) = try_lift_fx_in_mode(bytes, mode);
            assert!(result.is_ok(), "{bytes:02x?}: {result:?}");
            let first_write = rec
                .actions
                .iter()
                .position(|action| matches!(action, SemanticAction::WriteReg { .. }))
                .unwrap();
            assert!(!rec.actions[first_write..].iter().any(|action| matches!(
                action,
                SemanticAction::Load { .. } | SemanticAction::Store { .. }
            )));
            assert!(!rec
                .actions
                .iter()
                .any(|action| matches!(action, SemanticAction::Intrinsic { .. })));
            // Both are waiting instructions. Device availability and pending
            // unmasked exceptions are checked in that order before reading.
            let traps: Vec<_> = rec
                .actions
                .iter()
                .enumerate()
                .filter_map(|(at, action)| match action {
                    SemanticAction::TrapIf { kind, .. } => Some((at, kind.name.as_ref())),
                    _ => None,
                })
                .collect();
            let first_load = rec
                .actions
                .iter()
                .position(|action| matches!(action, SemanticAction::Load { .. }))
                .unwrap();
            assert!(
                matches!(traps[..], [(nm, "#NM"), (mf, "#MF")] if nm < mf && mf < first_load),
                "{bytes:02x?}"
            );
            let widths: Vec<u16> = rec
                .actions
                .iter()
                .filter_map(|action| match action {
                    SemanticAction::Load { addr, request, .. } => {
                        assert_eq!(request.address_width_bits, address_bits);
                        Some(recorded_address(&rec, addr).0)
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(widths.len(), loads, "{bytes:02x?}");
            assert!(widths.iter().all(|&bits| bits == address_bits));
            if bytes.len() >= 6 {
                let wide = bytes[0] != 0x66;
                let size = match (wide, data_registers) {
                    (false, false) => 14,
                    (true, false) => 28,
                    (false, true) => 94,
                    (true, true) => 108,
                };
                assert_operand_accessed_once(&absolute_loads(&rec), size);
            }
            let st_writes = rec
                .actions
                .iter()
                .filter(|action| {
                    matches!(
                        action,
                        SemanticAction::WriteReg { reg, .. }
                            if (regmap::ST_BASE..regmap::ST_BASE + 8).contains(&reg.id.cid)
                    )
                })
                .count();
            assert_eq!(st_writes, if data_registers { 8 } else { 0 });
            for cid in [
                regmap::FPCW,
                regmap::FPSW,
                regmap::FPTW,
                regmap::X87_TOP,
                regmap::FPU_IP,
                regmap::FPU_DP,
                regmap::FPU_OP,
                regmap::FPU_CS,
                regmap::FPU_DS,
                regmap::FPU_POINTER_KNOWN_BITS,
            ] {
                assert!(rec.actions.iter().any(|action| matches!(
                    action, SemanticAction::WriteReg { reg, .. } if reg.id.cid == cid
                )));
            }
        }
        // FNSTENV/FSTENV/FNSAVE/FSAVE: exact by default. The 32-bit image's
        // reserved halves are choice 8908 (probed, then conditionally
        // stored); FCS/FDS follow the deprecation choice 8902; the waiting
        // forms (iced decodes `9B` as a separate WAIT, so they are re-coded
        // here) deliver a pending #MF first.
        use iced_x86::Code;
        for (mode, bytes, waiting, reserved) in [
            (PROT32, &[0xd9, 0x30][..], None, 4),
            (PROT32, &[0xd9, 0x30], Some(Code::Fstenv_m28byte), 4),
            (PROT32, &[0x66, 0xdd, 0x30], None, 0),
            (PROT32, &[0xdd, 0x30], Some(Code::Fsave_m108byte), 4),
            (LONG64, &[0xdd, 0x30], None, 4),
        ] {
            let waits = waiting.is_some();
            let (result, rec) = try_lift_recoded_in_mode(bytes, mode, waiting);
            assert!(result.is_ok(), "{bytes:02x?}: {result:?}");
            assert!(!rec
                .actions
                .iter()
                .any(|action| matches!(action, SemanticAction::Intrinsic { .. })));
            let keys: Vec<u64> = rec
                .actions
                .iter()
                .filter_map(|action| match action {
                    SemanticAction::Choice { spec } => spec.request.correlation.map(|key| key.0),
                    _ => None,
                })
                .collect();
            assert!(keys.contains(&8908) && keys.contains(&8902), "{keys:?}");
            let conditional = rec
                .actions
                .iter()
                .filter(|action| matches!(action, SemanticAction::StoreCond { .. }))
                .count();
            assert_eq!(conditional, reserved, "{bytes:02x?} {waiting:?}");
            let mf = rec.actions.iter().any(|action| {
                matches!(
                    action, SemanticAction::TrapIf { kind, .. } if kind.name == "#MF"
                )
            });
            assert_eq!(mf, waits, "{bytes:02x?} {waiting:?}");
        }
        // The decoded `9B D9 30` pair: the WAIT delivers the pending #MF and
        // the FNSTENV that follows it does not wait again.
        let (result, rec) = try_lift_fx_in_mode(&[0x9b], PROT32);
        assert!(result.is_ok(), "{result:?}");
        assert!(rec.actions.iter().any(|action| matches!(
            action, SemanticAction::TrapIf { kind, .. } if kind.name == "#MF"
        )));
        let decoded = IcedX86Decoder
            .decode(&[0x9b, 0xd9, 0x30], 0x1000, &decode_context(PROT32))
            .expect("decodes")
            .instruction;
        assert_eq!(decoded.instruction().code(), Code::Wait);
        assert_eq!(decoded.instruction().len(), 1);
        // A 64-bit-mode `67` override still reads the protected image
        // through a 64-bit linear address.
        {
            let (bytes, mode) = (&[0x67, 0xd9, 0x20][..], LONG64);
            let (result, rec) = try_lift_fx_in_mode(bytes, mode);
            assert!(result.is_ok(), "{bytes:02x?}: {result:?}");
            let loads: Vec<_> = rec
                .actions
                .iter()
                .filter_map(|action| match action {
                    SemanticAction::Load { addr, request, .. } => {
                        Some((recorded_address(&rec, addr).0, request.address_width_bits))
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(loads, [(64, 64); 11]);
        }
    }

    #[test]
    fn xadd_memory_commits_before_its_address_register_changes() {
        for (bytes, source) in [
            (&[0x0f, 0xc0, 0x00][..], regmap::RAX),       // [rax], al
            (&[0x66, 0x0f, 0xc1, 0x00][..], regmap::RAX), // [rax], ax
            (&[0x0f, 0xc1, 0x00][..], regmap::RAX),       // [rax], eax
            (&[0x48, 0x0f, 0xc1, 0x00][..], regmap::RAX), // [rax], rax
            (
                &[0x4e, 0x0f, 0xc1, 0x9c, 0xdc, 0xa8, 0x56, 0xeb, 0xff][..],
                regmap::R11,
            ),
        ] {
            let (_, rec) = lift_bytes(bytes);
            let store = rec
                .actions
                .iter()
                .position(|a| matches!(a, SemanticAction::Store { .. }))
                .expect("XADD memory store");
            let source_write = rec
                .actions
                .iter()
                .position(|a| matches!(a,
                    SemanticAction::WriteReg { reg, .. }
                        if reg.id.cid == source && reg.id.role == architectura_core::RegisterRole::Physical))
                .expect("source register update");
            assert!(
                store < source_write,
                "memory must retain the pre-update address: {bytes:x?}"
            );
        }
    }

    #[test]
    fn cet_shadow_stack_pointer_forms_are_exact_and_stateful() {
        for (bytes, mnemonic) in [
            (&[0xF3, 0x0F, 0x1E, 0xC8][..], "RDSSPD"),
            (&[0xF3, 0x48, 0x0F, 0x1E, 0xC8][..], "RDSSPQ"),
        ] {
            let (name, rec) = lift_bytes(bytes);
            assert_eq!(name, mnemonic);
            assert!(rec.actions.iter().any(|action| matches!(
                action,
                SemanticAction::Select {
                    cond: ValueRef::Reg(enabled),
                    ..
                } if enabled.id.cid == regmap::SHSTK_ENABLED && enabled.bits == 1
            )));
            assert!(rec.actions.iter().any(|action| matches!(
                action,
                SemanticAction::WriteReg { reg, .. }
                    if reg.id.role == architectura_core::RegisterRole::Physical && reg.bits == 64
            )));
        }

        for (bytes, mnemonic, bits) in [
            (&[0xF3, 0x0F, 0xAE, 0xE8][..], "INCSSPD", 32),
            (&[0xF3, 0x48, 0x0F, 0xAE, 0xE8][..], "INCSSPQ", 64),
        ] {
            let (name, rec) = lift_bytes(bytes);
            assert_eq!(name, mnemonic);
            let disabled = rec
                .actions
                .iter()
                .find_map(|action| match action {
                    SemanticAction::Compare {
                        dst,
                        op: architectura_core::CmpOp::Eq,
                        a: ValueRef::Reg(enabled),
                        b: ValueRef::Imm { value: 0, bits: 1 },
                    } if enabled.id.cid == regmap::SHSTK_ENABLED => Some(*dst),
                    _ => None,
                })
                .expect("INCSSP compares shadow-stack enablement against zero");
            assert!(rec.actions.iter().any(|action| matches!(
                action,
                SemanticAction::TrapIf {
                    cond: ValueRef::Temp(cond),
                    kind,
                } if *cond == disabled && kind.name == "#UD"
            )));
            assert_eq!(
                rec.actions
                    .iter()
                    .filter(
                        |action| matches!(action, SemanticAction::LoadCond { request, .. }
                        if request.data_width_bits == bits)
                    )
                    .count(),
                2,
                "{mnemonic} must expose the first probe and the conditional last probe"
            );
            assert!(rec.actions.iter().any(|action| matches!(
                action,
                SemanticAction::WriteReg { reg, .. }
                    if reg.id.cid == regmap::SSP && reg.bits == 64
            )));
        }
    }

    #[test]
    fn cet_shadow_stack_is_32_bits_wide_outside_long_mode() {
        // RDSSPD reads SSP[31:0] in every mode.
        let (name, rec) = lift_bytes_in_mode(&[0xF3, 0x0F, 0x1E, 0xC8], PROT32);
        assert_eq!(name, "RDSSPD");
        assert!(rec
            .actions
            .iter()
            .any(|action| matches!(action, SemanticAction::Convert { to_bits: 32, .. })));

        // INCSSPD: SSP read at 32 bits, two four-byte probe operations at
        // 32-bit addresses, the advanced SSP wrapping at 32 bits and
        // committed zero-extended.
        let (name, rec) = lift_bytes_in_mode(&[0xF3, 0x0F, 0xAE, 0xE8], PROT32);
        assert_eq!(name, "INCSSPD");
        assert!(rec.actions.iter().any(|action| matches!(
            action,
            SemanticAction::TrapIf { kind, .. } if kind.name == "#UD"
        )));
        let probes: Vec<_> = rec
            .actions
            .iter()
            .filter_map(|action| match action {
                SemanticAction::LoadCond { request, .. } => {
                    Some((request.address_width_bits, request.data_width_bits))
                }
                _ => None,
            })
            .collect();
        assert_eq!(probes.len(), 2);
        assert!(probes.iter().all(|probe| *probe == (32, 32)), "{probes:?}");
        assert!(rec.actions.iter().any(|action| matches!(
            action,
            SemanticAction::BinOp { op: BinOp::Add, a: ValueRef::Reg(ssp), bits: 32, .. }
                if ssp.id.cid == regmap::SSP && ssp.bits == 32
        )));
        assert!(!rec
            .actions
            .iter()
            .any(|action| matches!(action, SemanticAction::BinOp { bits: 64, .. })));
        assert!(rec.actions.iter().any(|action| matches!(
            action,
            SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::SSP && reg.bits == 64
        )));

        // RSTORSSP crosses the compatibility-mode token contract with the
        // 32-bit SSP zero-extended into the 8-byte token.
        let (name, rec) = lift_bytes_in_mode(&[0xF3, 0x0F, 0x01, 0x28], PROT32);
        assert_eq!(name, "RSTORSSP");
        assert!(rec.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Intrinsic { descriptor, .. }
                | SemanticAction::IntrinsicMulti { descriptor, .. }
                if descriptor.identity.name == "x86.rstorssp.compat"
        )));
        let (_, rec) = lift_bytes(&[0xF3, 0x0F, 0x01, 0x28]);
        assert!(rec.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Intrinsic { descriptor, .. }
                | SemanticAction::IntrinsicMulti { descriptor, .. }
                if descriptor.identity.name == "x86.rstorssp"
        )));
    }

    #[test]
    fn legacy_mode_syscall_and_sysret_are_the_amd_transitions() {
        let (name, control, rec) = lift_control_bytes_in_mode(&[0x0F, 0x05], PROT32);
        assert_eq!(name, "SYSCALL");
        assert_eq!(control.kind(), ControlTransferKind::Jump);
        assert!(rec.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Intrinsic { descriptor, .. }
                | SemanticAction::IntrinsicMulti { descriptor, .. }
                if descriptor.identity.name == "x86.syscall.legacy"
        )));
        // ECX receives the next EIP; nothing is saved to R11.
        assert!(rec.actions.iter().any(|action| matches!(
            action,
            SemanticAction::WriteReg {
                reg,
                value: ValueRef::Imm { value: 0x1002, bits: 32 },
                ..
            } if reg.id.cid == regmap::RCX
        )));
        assert!(!rec.actions.iter().any(|action| matches!(
            action,
            SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::R11
        )));

        let (name, control, rec) = lift_control_bytes_in_mode(&[0x0F, 0x07], PROT32);
        assert_eq!(name, "SYSRET");
        assert_eq!(control.kind(), ControlTransferKind::Jump);
        // The return target is ECX and the only transition input: no R11 image.
        assert!(rec.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Intrinsic { descriptor, args, .. }
                | SemanticAction::IntrinsicMulti { descriptor, args, .. }
                if descriptor.identity.name == "x86.sysret.legacy"
                    && matches!(args.as_slice(), [ValueRef::Reg(rcx)]
                        if rcx.id.cid == regmap::RCX && rcx.bits == 32)
        )));
    }

    #[test]
    fn pop_orders_stack_update_before_aliasing_destination_write() {
        let (name, register_pop) = lift_bytes(&[0x5c]);
        assert_eq!(name, "POP");
        let loaded = register_pop
            .actions
            .iter()
            .find_map(|action| match action {
                SemanticAction::Load { dst, .. } => Some(*dst),
                _ => None,
            })
            .expect("POP RSP loads the popped value");
        let rsp_writes = register_pop
            .actions
            .iter()
            .enumerate()
            .filter_map(|(index, action)| match action {
                SemanticAction::WriteReg { reg, value, .. } if reg.id.cid == regmap::RSP => {
                    Some((index, value))
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(rsp_writes.len(), 2);
        assert!(
            matches!(rsp_writes[1].1, ValueRef::Temp(dst) if *dst == loaded),
            "the popped value must be the final RSP write"
        );

        let (name, memory_pop) = lift_bytes(&[0x8f, 0x04, 0x24]);
        assert_eq!(name, "POP");
        let stack_update = memory_pop
            .actions
            .iter()
            .position(|action| {
                matches!(
                    action,
                    SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::RSP
                )
            })
            .expect("POP [RSP] updates RSP");
        let destination_store = memory_pop
            .actions
            .iter()
            .position(|action| matches!(action, SemanticAction::Store { .. }))
            .expect("POP [RSP] stores the popped value");
        assert!(
            stack_update < destination_store,
            "RSP-based destination addresses use the post-increment stack pointer"
        );
    }

    fn try_lift_bytes(
        bytes: &[u8],
    ) -> (
        String,
        Result<SemanticControl<ValueRef>, LiftError>,
        ActionRecorder,
    ) {
        let dec = IcedX86Decoder;
        let insn = dec
            .decode(bytes, 0x1000, &decode_context(LONG64))
            .expect("decodes")
            .instruction;
        let idx = sem_index(insn.instruction()).expect("mnemonic in table");
        let entry = lookup(X86_SEMANTICS, idx).expect("valid index");
        let name = entry.mnemonic.to_string();
        let mut rec = ActionRecorder::new();
        let profile = profile_of(LONG64).unwrap();
        let mut state = NoState;
        let result = {
            let mut ctx = LiftCtx {
                emitter: &mut rec,
                arch: &X86_MANIFEST,
                mode: LONG64,
                profile,
                insn_va: insn.address(),
                next_va: insn.next_address(),
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            crate::x86::lift(&mut ctx, &insn, entry)
        };
        (name, result, rec)
    }

    /// Decoder-to-program structural coverage for retained work-in-progress
    /// programs. Public lifting rejects these programs because their audited
    /// fidelity is partial; this helper deliberately bypasses only that final
    /// admission check so their internal dataflow remains regression-tested.
    fn lift_non_admitted_bytes_for_test(bytes: &[u8]) -> (String, ActionRecorder) {
        let dec = IcedX86Decoder;
        let insn = dec
            .decode(bytes, 0x1000, &decode_context(LONG64))
            .expect("decodes")
            .instruction;
        let idx = sem_index(insn.instruction()).expect("mnemonic in table");
        let table_entry = lookup(X86_SEMANTICS, idx).expect("valid index");
        let name = table_entry.mnemonic.to_string();
        let program = programs::program_for(table_entry.mnemonic)
            .or(table_entry.program)
            .expect("retained compositional program");
        let entry = coverage::audited_entry_for_form(table_entry, true);
        let validated = ValidatedInsn::new(
            &X86_MANIFEST,
            LONG64,
            &profile_of(LONG64).unwrap(),
            &insn,
            &ResourceLimits::STANDARD,
        )
        .expect("decoded form validates");
        let mut rec = ActionRecorder::new();
        let mut state = NoState;
        {
            let mut ctx = LiftCtx {
                emitter: &mut rec,
                arch: &X86_MANIFEST,
                mode: LONG64,
                profile: profile_of(LONG64).unwrap(),
                insn_va: insn.address(),
                next_va: insn.next_address(),
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            architectura_core::run_program_with_limits(
                program,
                &mut ctx,
                &validated,
                &entry,
                &ResourceLimits::STANDARD,
            )
            .expect("retained program remains structurally valid");
        }
        (name, rec)
    }

    fn assert_no_split_memory(recording: &ActionRecorder) {
        assert!(
            !recording.actions.iter().any(|action| matches!(
                action,
                SemanticAction::Load { .. }
                    | SemanticAction::LoadCond { .. }
                    | SemanticAction::Store { .. }
                    | SemanticAction::StoreCond { .. }
            )),
            "atomic RMW must not leave an ordinary load/store: {:?}",
            recording.actions
        );
    }

    fn assert_sc_indivisible<V>(
        event: &architectura_core::MemoryEventContract<V>,
        kind: MemoryEventKind,
    ) {
        assert_eq!(event.descriptor().kind, kind);
        assert_eq!(
            event.request().ordering,
            MemoryOrdering::SequentiallyConsistent
        );
        let Atomicity::Atomic(access) = event.request().atomicity else {
            panic!("event is not atomic: {:?}", event.request().atomicity)
        };
        assert_eq!(access.unit, AtomicUnit::Access);
        assert_eq!(access.scope, AtomicScope::System);
        assert_eq!(access.domain, AtomicDomain::FullSystem);
        assert_eq!(access.interleaving, AtomicInterleaving::EventIndivisible);
        assert!(access.group.is_none());
        assert_eq!(event.request().address_width_bits, 64);
        assert!(event.request().data_width_bits > 0);
        assert_ne!(
            event.request().may_fault,
            architectura_core::MayFaultPolicy::Never,
            "ordinary x86 memory faults must remain possible"
        );
    }

    fn assert_one_atomic_rmw(recording: &ActionRecorder, expected_op: AtomicOp) -> u32 {
        assert_no_split_memory(recording);
        let atomics: Vec<_> = recording
            .actions
            .iter()
            .filter_map(|action| match action {
                SemanticAction::AtomicRmw { dst, op, event, .. } => Some((*dst, *op, event)),
                SemanticAction::AtomicCmpxchg { .. } => {
                    panic!("expected AtomicRmw, got AtomicCmpxchg")
                }
                _ => None,
            })
            .collect();
        assert_eq!(atomics.len(), 1, "recording: {:?}", recording.actions);
        let (old, op, event) = atomics[0];
        assert_eq!(op, expected_op);
        assert_sc_indivisible(event, MemoryEventKind::ReadModifyWrite);
        old
    }

    fn lift_control_bytes_in_mode(
        bytes: &[u8],
        cpu_mode: architectura_core::CpuMode,
    ) -> (String, SemanticControl<ValueRef>, ActionRecorder) {
        lift_control_bytes_with(&IcedX86Decoder, bytes, cpu_mode)
    }

    fn lift_control_bytes_with<D>(
        decoder: &D,
        bytes: &[u8],
        cpu_mode: architectura_core::CpuMode,
    ) -> (String, SemanticControl<ValueRef>, ActionRecorder)
    where
        D: Decoder<Insn = crate::x86::decode::IcedInsn, State = NoDecodeState>,
    {
        let insn = decoder
            .decode(bytes, 0x1000, &decode_context(cpu_mode))
            .expect("decodes")
            .instruction;
        let index = sem_index(insn.instruction()).expect("mnemonic in table");
        let entry = lookup(X86_SEMANTICS, index).expect("valid index");
        let name = entry.mnemonic.to_owned();
        let mut recorder = ActionRecorder::new();
        let profile = profile_of(cpu_mode).unwrap();
        let mut state = NoState;
        let control = {
            let mut context = LiftCtx {
                emitter: &mut recorder,
                arch: &X86_MANIFEST,
                mode: cpu_mode,
                profile,
                insn_va: insn.address(),
                next_va: insn.next_address(),
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            crate::x86::lift(&mut context, &insn, entry).expect("decoded instruction must lift")
        };
        (name, control, recorder)
    }

    fn assert_vector_payload(
        control: &SemanticControl<ValueRef>,
        value: u64,
        source: TrapImmediateSource,
    ) {
        let trap = control
            .edges()
            .expect("trap control has edges")
            .successors()
            .iter()
            .find_map(|successor| match successor.destination() {
                ControlDestination::Trap(trap) => Some(*trap),
                _ => None,
            })
            .expect("control has a trap successor");
        let TrapPayload::Immediate(vector) = trap.payload() else {
            panic!("trap must retain a vector payload")
        };
        assert_eq!(vector.role(), TrapImmediateRole::Vector);
        assert_eq!(vector.value(), value);
        assert_eq!(vector.bits(), 8);
        assert_eq!(vector.source(), source);
    }

    /// `bytes` are a complete encoding that does not exist in `cpu_mode`: they
    /// decode to the #UD instruction, which lifts to the #UD trap with no
    /// other effect. Returns the decoded length.
    fn assert_undefined_opcode(bytes: &[u8], cpu_mode: architectura_core::CpuMode) -> usize {
        let decoded = IcedX86Decoder
            .decode(bytes, 0x1000, &decode_context(cpu_mode))
            .unwrap_or_else(|error| panic!("{bytes:02x?} must decode to #UD: {error}"))
            .instruction;
        assert!(
            decoded.is_undefined_opcode(),
            "{bytes:02x?} decoded as {:?}",
            decoded.instruction().code()
        );
        let len = decoded.byte_len();
        assert_eq!(decoded.address(), 0x1000, "{bytes:02x?}");
        let (name, control, recorder) = lift_control_bytes_in_mode(bytes, cpu_mode);
        assert_eq!(name, "UD2", "{bytes:02x?}");
        assert!(recorder.actions.is_empty(), "{bytes:02x?}");
        assert_eq!(control.kind(), ControlTransferKind::Trap, "{bytes:02x?}");
        let trap = control
            .edges()
            .expect("trap control has edges")
            .successors()
            .iter()
            .find_map(|successor| match successor.destination() {
                ControlDestination::Trap(trap) => Some(*trap),
                _ => None,
            })
            .expect("control has a trap successor");
        assert_eq!(trap.kind().name, "#UD", "{bytes:02x?}");
        len
    }

    #[test]
    fn invalid_encodings_decode_to_the_ud_trap() {
        for (bytes, len) in [
            // LOCK on a register destination or a non-lockable instruction.
            (&[0xf0, 0x89, 0x18][..], 3),
            (&[0xf0, 0x01, 0xc3], 3),
            (&[0xf0, 0x0f, 0xa3, 0x18], 4),
            (&[0xf0, 0x87, 0xd8], 3),
            // Opcodes that do not exist in 64-bit mode.
            (&[0x06], 1),
            (&[0xd6], 1),
            (&[0x37], 1),
            (&[0x60], 1),
        ] {
            assert_eq!(assert_undefined_opcode(bytes, LONG64), len, "{bytes:02x?}");
        }
        // The trailing bytes of the next instruction are not part of it.
        assert_eq!(
            assert_undefined_opcode(&[0xf0, 0x89, 0x18, 0x90, 0x90], LONG64),
            3
        );
        // Instructions real-address mode does not recognize.
        assert_eq!(assert_undefined_opcode(&[0x63, 0xc8], REAL16), 2);
        assert_eq!(assert_undefined_opcode(&[0xc5, 0xf8, 0x77], REAL16), 3);
    }

    #[test]
    fn truncated_input_is_not_an_invalid_encoding() {
        for (bytes, mode) in [
            (&[0xf0, 0x89][..], LONG64),
            // LOCK ADD AL, imm8 is #UD, but its immediate is still to fetch.
            (&[0xf0, 0x04][..], LONG64),
            (&[0x0f][..], LONG64),
            (&[0x66][..], LONG64),
            (&[0xe9, 0x10, 0x00][..], PROT32),
        ] {
            let error = match IcedX86Decoder.decode(bytes, 0x1000, &decode_context(mode)) {
                Ok(outcome) => panic!(
                    "{bytes:02x?} decoded as {:?}",
                    outcome.instruction.instruction().code()
                ),
                Err(error) => error,
            };
            assert_eq!(
                error.kind,
                DecoderFailureKind::TruncatedInput,
                "{bytes:02x?}"
            );
        }
    }

    #[test]
    fn sha_memory_alignment_depends_on_the_decoder_personality() {
        use crate::x86::decode::IcedX86DecoderWithOptions;
        let context = decode_context(LONG64);
        // All seven SHA1/SHA256 memory forms, followed by an aligned PAND control.
        for bytes in [
            &[0x0f, 0x38, 0xc8, 0x06][..],
            &[0x0f, 0x38, 0xc9, 0x06],
            &[0x0f, 0x38, 0xca, 0x06],
            &[0x0f, 0x3a, 0xcc, 0x06, 0],
            &[0x0f, 0x38, 0xcb, 0x06],
            &[0x0f, 0x38, 0xcc, 0x06],
            &[0x0f, 0x38, 0xcd, 0x06],
        ] {
            let intel = IcedX86Decoder
                .decode(bytes, 0x1000, &context)
                .unwrap()
                .instruction;
            let amd = IcedX86DecoderWithOptions::AMD
                .decode(bytes, 0x1000, &context)
                .unwrap()
                .instruction;
            assert_eq!(intel.memory_alignment().unwrap().bytes, 16, "{bytes:02x?}");
            assert_eq!(amd.memory_alignment(), None, "{bytes:02x?}");
        }
        let (_, pand_guards, _) = alignment_guards(&[0x66, 0x0f, 0xdb, 0x06], LONG64);
        assert_eq!(pand_guards, [(15, true)]);
    }

    #[test]
    fn amd_decode_honours_the_operand_size_prefix_on_64_bit_near_branches() {
        use crate::x86::decode::IcedX86DecoderWithOptions;
        let amd = IcedX86DecoderWithOptions::AMD;
        let direct_target = |control: &SemanticControl<ValueRef>| {
            control
                .edges()
                .expect("a JMP has edges")
                .successors()
                .iter()
                .find_map(|successor| match successor.destination() {
                    ControlDestination::Target(architectura_core::ControlTarget::Direct(
                        target,
                    )) => Some(*target),
                    _ => None,
                })
                .expect("a relative JMP has a direct target")
        };
        let jmp = [0x66, 0xe9, 0x10, 0x00, 0x00, 0x00];
        // Intel (the default) ignores 66h: rel32, six bytes.
        let intel = IcedX86Decoder
            .decode(&jmp, 0x1000, &decode_context(LONG64))
            .expect("decodes")
            .instruction;
        assert_eq!(intel.byte_len(), 6);
        let (name, control, _) = lift_control_bytes_in_mode(&jmp, LONG64);
        assert_eq!(name, "JMP");
        assert_eq!(direct_target(&control), 0x1016);
        // AMD honours it: rel16, four bytes, the target truncated to 16 bits.
        let decoded = amd
            .decode(&jmp, 0x1000, &decode_context(LONG64))
            .expect("decodes")
            .instruction;
        assert_eq!(decoded.byte_len(), 4);
        let (name, control, _) = lift_control_bytes_with(&amd, &jmp, LONG64);
        assert_eq!(name, "JMP");
        assert_eq!(direct_target(&control), 0x1014);

        // The new IP wraps within 16 bits: 0x1004 + 0xf000 = 0x10004.
        let insn = amd
            .decode(&[0x66, 0xe9, 0x00, 0xf0], 0x1000, &decode_context(LONG64))
            .expect("decodes")
            .instruction;
        let OperandView::Immediate(target) = insn.operand(0) else {
            panic!("a relative JMP target is an immediate")
        };
        assert_eq!(target.try_u64().unwrap(), 0x0004);

        // RET pops a 2-byte IP under AMD, an 8-byte RIP under Intel.
        for (decoder, width) in [(IcedX86DecoderWithOptions(0), 64), (amd, 16)] {
            let insn = decoder
                .decode(&[0x66, 0xc3], 0x1000, &decode_context(LONG64))
                .expect("decodes")
                .instruction;
            assert_eq!(insn.operand_width(), width);
        }
    }

    #[test]
    fn software_interrupt_controls_preserve_vectors_and_into_mode_legality() {
        let (name, int, recorder) = lift_control_bytes_in_mode(&[0xcd, 0x81], LONG64);
        assert_eq!(name, "INT");
        assert!(recorder.actions.is_empty());
        assert_eq!(int.kind(), ControlTransferKind::Trap);
        assert_vector_payload(&int, 0x81, TrapImmediateSource::EncodedOperand(0));

        let (name, int3, recorder) = lift_control_bytes_in_mode(&[0xcc], LONG64);
        assert_eq!(name, "INT3");
        assert!(recorder.actions.is_empty());
        assert_eq!(int3.kind(), ControlTransferKind::Trap);
        assert_vector_payload(&int3, 3, TrapImmediateSource::Implicit);

        for mode in [REAL16, PROT32] {
            let (name, into, _recorder) = lift_control_bytes_in_mode(&[0xce], mode);
            assert_eq!(name, "INTO");
            assert_eq!(into.kind(), ControlTransferKind::ConditionalTrap);
            assert_vector_payload(&into, 4, TrapImmediateSource::Implicit);
        }

        assert_eq!(assert_undefined_opcode(&[0xce], LONG64), 1);
    }

    /// Every SysMisc encoding decodable by the adapter lifts through an
    /// authored program in each mode that admits it (no MissingProgram).
    #[test]
    fn system_misc_encodings_lift_in_every_admitting_mode() {
        let cases: &[(&[u8], &str)] = &[
            (&[0xf2, 0x0f, 0x38, 0xf8, 0x08], "ENQCMD"),
            (&[0xf3, 0x0f, 0x38, 0xf8, 0x08], "ENQCMDS"),
            (&[0xf3, 0x0f, 0xae, 0xf0], "UMONITOR"),
            (&[0xf2, 0x0f, 0xae, 0xf0], "UMWAIT"),
            (&[0x66, 0x0f, 0xae, 0xf0], "TPAUSE"),
            (&[0x0f, 0x01, 0xc8], "MONITOR"),
            (&[0x0f, 0x01, 0xc9], "MWAIT"),
            (&[0x0f, 0x01, 0xfa], "MONITORX"),
            (&[0x0f, 0x01, 0xfb], "MWAITX"),
            (&[0x0f, 0x01, 0xfc], "CLZERO"),
            (&[0x0f, 0x01, 0xe8], "SERIALIZE"),
            (&[0xf3, 0x0f, 0x01, 0xe8], "SETSSBSY"),
            (&[0xf3, 0x0f, 0xae, 0x30], "CLRSSBSY"),
            (&[0x0f, 0x38, 0xf6, 0x08], "WRSSD"),
            (&[0x66, 0x0f, 0x38, 0xf5, 0x08], "WRUSSD"),
            (&[0xf3, 0x0f, 0xae, 0x20], "PTWRITE"),
            (&[0xf2, 0x0f, 0x01, 0xe8], "XSUSLDTRK"),
            (&[0xf2, 0x0f, 0x01, 0xe9], "XRESLDTRK"),
            (&[0xf1], "INT1"),
            (&[0x0f, 0xaa], "RSM"),
            (&[0x0f, 0x37], "GETSEC"),
            (&[0x0f, 0x0d, 0x10], "PREFETCHWT1"),
            (&[0xf3, 0x0f, 0x3a, 0xf0, 0xc0, 0x01], "HRESET"),
            (&[0xf3, 0x0f, 0x01, 0xfa], "MCOMMIT"),
            (&[0x0f, 0x01, 0xc5], "PCONFIG"),
            (&[0x0f, 0x01, 0xfd], "RDPRU"),
            (&[0x0f, 0x01, 0xcf], "ENCLS"),
            (&[0x0f, 0x01, 0xd7], "ENCLU"),
            (&[0x0f, 0x01, 0xc0], "ENCLV"),
            (&[0xe4, 0x10], "IN"),
            (&[0xef], "OUT"),
            (&[0x6c], "INSB"),
            // Byte form: the W/D spelling of 6F follows the mode's operand size.
            (&[0xf3, 0x6e], "OUTSB"),
            (&[0xc7, 0xf8, 0x10, 0x00, 0x00, 0x00], "XBEGIN"),
            (&[0xc6, 0xf8, 0x01], "XABORT"),
            (&[0x0f, 0x01, 0xd5], "XEND"),
            (&[0x0f, 0x01, 0xd6], "XTEST"),
            (&[0x0f, 0x35], "SYSEXIT"),
        ];
        let long_only: &[(&[u8], &str)] = &[
            (&[0x48, 0x0f, 0x37], "GETSECQ"),
            (&[0x48, 0x0f, 0x38, 0xf6, 0x08], "WRSSQ"),
            (&[0x66, 0x48, 0x0f, 0x38, 0xf5, 0x08], "WRUSSQ"),
            (&[0xf3, 0x0f, 0x01, 0xee], "CLUI"),
            (&[0xf3, 0x0f, 0x01, 0xef], "STUI"),
            (&[0xf3, 0x0f, 0x01, 0xed], "TESTUI"),
            (&[0xf3, 0x0f, 0xc7, 0xf0], "SENDUIPI"),
            (&[0xf3, 0x0f, 0x01, 0xec], "UIRET"),
            (&[0x0f, 0x01, 0xc7], "PBNDKB"),
            (&[0xf3, 0x0f, 0x01, 0xff], "PSMASH"),
            (&[0xf2, 0x0f, 0x01, 0xff], "PVALIDATE"),
            (&[0xf3, 0x0f, 0x01, 0xfe], "RMPADJUST"),
            (&[0xf2, 0x0f, 0x01, 0xfe], "RMPUPDATE"),
            (&[0xf3, 0x0f, 0x01, 0xfd], "RMPQUERY"),
            (&[0x66, 0x0f, 0x01, 0xcc], "TDCALL"),
            (&[0x66, 0x0f, 0x01, 0xcd], "SEAMRET"),
            (&[0x66, 0x0f, 0x01, 0xce], "SEAMOPS"),
            (&[0x66, 0x0f, 0x01, 0xcf], "SEAMCALL"),
            (&[0xf2, 0x0f, 0x01, 0xca], "ERETS"),
            (&[0xf3, 0x0f, 0x01, 0xca], "ERETU"),
            (&[0x48, 0x0f, 0x35], "SYSEXITQ"),
            (&[0x48, 0x0f, 0x07], "SYSRETQ"),
            (&[0x8f, 0xe9, 0x78, 0x12, 0xc0], "LLWPCB"),
            (&[0x8f, 0xe9, 0xf8, 0x12, 0xc8], "SLWPCB"),
            (
                &[0x8f, 0xea, 0x78, 0x12, 0x00, 0xa0, 0x00, 0x00, 0x00],
                "LWPINS",
            ),
            (
                &[0x8f, 0xea, 0x78, 0x12, 0xc8, 0x10, 0x00, 0x00, 0x00],
                "LWPVAL",
            ),
        ];
        let mut lifted = 0;
        for &(bytes, expected) in cases {
            for mode in [LONG64, PROT32, REAL16] {
                if IcedX86Decoder
                    .decode(bytes, 0x1000, &decode_context(mode))
                    .map_or(true, |outcome| outcome.instruction.is_undefined_opcode())
                {
                    continue;
                }
                let (name, _control, _rec) = lift_control_bytes_in_mode(bytes, mode);
                assert_eq!(name, expected, "{bytes:02x?} in {mode:?}");
                lifted += 1;
            }
        }
        for &(bytes, expected) in long_only {
            let (name, _control, _rec) = lift_control_bytes_in_mode(bytes, LONG64);
            assert_eq!(name, expected, "{bytes:02x?}");
            lifted += 1;
        }
        assert!(
            lifted > cases.len() * 2,
            "most legacy forms decode in 32/16-bit mode"
        );
    }

    /// CET-enabled code starts every indirect-branch target with ENDBR. With
    /// no modelled IBT tracker both markers are an exact fall-through with no
    /// architectural action in every mode, whichever width the mode matches.
    #[test]
    fn endbr_markers_lift_as_exact_fallthrough_in_every_mode() {
        for (bytes, expected) in [
            (&[0xf3, 0x0f, 0x1e, 0xfa], "ENDBR64"),
            (&[0xf3, 0x0f, 0x1e, 0xfb], "ENDBR32"),
        ] {
            for mode in [LONG64, PROT32, REAL16] {
                let (name, control, rec) = lift_control_bytes_in_mode(bytes, mode);
                assert_eq!(name, expected, "{mode:?}");
                assert_eq!(control.kind(), ControlTransferKind::Fallthrough);
                assert!(
                    rec.actions.is_empty(),
                    "{expected} in {mode:?}: {:?}",
                    rec.actions
                );
            }
        }
    }

    fn io_accesses(rec: &ActionRecorder) -> Vec<(bool, u16)> {
        rec.actions
            .iter()
            .filter_map(|action| match action {
                SemanticAction::Load { request, .. }
                    if request.address_space == architectura_core::AddrSpace::Io =>
                {
                    assert_eq!(
                        request.volatility,
                        architectura_core::MemoryVolatility::Volatile
                    );
                    Some((false, request.data_width_bits))
                }
                SemanticAction::Store { request, .. }
                    if request.address_space == architectura_core::AddrSpace::Io =>
                {
                    assert_eq!(
                        request.volatility,
                        architectura_core::MemoryVolatility::Volatile
                    );
                    Some((true, request.data_width_bits))
                }
                _ => None,
            })
            .collect()
    }

    #[test]
    fn port_io_is_an_exact_volatile_io_space_access_between_fences() {
        // (bytes, mode, is_write, data bits)
        for (bytes, mode, write, bits) in [
            (&[0xe4, 0x10][..], LONG64, false, 8),
            (&[0xe5, 0x10][..], PROT32, false, 32),
            (&[0xe5, 0x10][..], REAL16, false, 16),
            (&[0xed][..], LONG64, false, 32),
            (&[0x66, 0xed][..], LONG64, false, 16),
            (&[0xe6, 0x80][..], PROT32, true, 8),
            (&[0xef][..], PROT32, true, 32),
            (&[0x66, 0xef][..], LONG64, true, 16),
        ] {
            let (name, rec) = lift_bytes_in_mode(bytes, mode);
            assert_eq!(name, if write { "OUT" } else { "IN" });
            assert_eq!(
                io_accesses(&rec),
                vec![(write, bits)],
                "{bytes:02x?} {mode:?}"
            );
            // The permission check precedes the access, and the access sits
            // between two sequentially consistent fences.
            let check = rec
                .actions
                .iter()
                .position(|action| {
                    matches!(
                        action,
                        SemanticAction::Intrinsic { descriptor, .. }
                            if descriptor.identity.name == "x86.io_permission"
                    )
                })
                .expect("I/O permission boundary");
            let fences: Vec<usize> = rec
                .actions
                .iter()
                .enumerate()
                .filter(|(_, action)| {
                    matches!(
                        action,
                        SemanticAction::Fence { request }
                            if request.ordering == MemoryOrdering::SequentiallyConsistent
                    )
                })
                .map(|(index, _)| index)
                .collect();
            assert_eq!(fences.len(), 2);
            assert!(check < fences[0]);
            // IN writes only the accumulator; OUT writes no register.
            let written: Vec<u32> = rec
                .actions
                .iter()
                .filter_map(|action| match action {
                    SemanticAction::WriteReg { reg, .. } => Some(reg.id.cid),
                    _ => None,
                })
                .collect();
            assert_eq!(written, if write { vec![] } else { vec![regmap::RAX] });
        }

        // Non-repeated INS reads the port then stores to ES:rDI; OUTS loads
        // DS:rSI then writes the port.
        let (name, rec) = lift_bytes_in_mode(&[0x6d], PROT32);
        assert_eq!(name, "INSD");
        assert_eq!(io_accesses(&rec), vec![(false, 32)]);
        assert!(rec.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Store { request, .. }
                if request.address_space == architectura_core::AddrSpace::Data
                    && request.data_width_bits == 32
        )));
        let (name, rec) = lift_bytes_in_mode(&[0x66, 0x6f], LONG64);
        assert_eq!(name, "OUTSW");
        assert_eq!(io_accesses(&rec), vec![(true, 16)]);
        let (name, control, _) = lift_control_bytes_in_mode(&[0xf3, 0x6c], LONG64);
        assert_eq!(name, "INSB");
        assert_eq!(control.kind(), ControlTransferKind::Repeat);
    }

    #[test]
    fn serialize_is_a_full_serializing_fence() {
        let (name, rec) = lift_bytes_in_mode(&[0x0f, 0x01, 0xe8], LONG64);
        assert_eq!(name, "SERIALIZE");
        let [SemanticAction::Fence { request }] = rec.actions.as_slice() else {
            panic!("SERIALIZE is exactly one fence: {:?}", rec.actions)
        };
        assert_eq!(request.kind, architectura_core::FenceKind::Combined);
        assert_eq!(request.ordering, MemoryOrdering::SequentiallyConsistent);
        assert_eq!(request.access, architectura_core::FenceAccess::All);
        assert_eq!(
            request.completion,
            architectura_core::FenceCompletion::SynchronizeInstructionStream
        );
    }

    #[test]
    fn clzero_zero_fills_the_line_under_a_declared_line_size_choice() {
        // The flat model's linear width: at least 32 bits, so a 16-bit rAX
        // offset is zero-extended rather than narrowing the stores.
        for (mode, addr_bits) in [(LONG64, 64), (PROT32, 32), (REAL16, 32)] {
            let (name, rec) = lift_bytes_in_mode(&[0x0f, 0x01, 0xfc], mode);
            assert_eq!(name, "CLZERO");
            let stores: Vec<_> = rec
                .actions
                .iter()
                .filter_map(|action| match action {
                    SemanticAction::StoreCond { value, request, .. } => Some((value, request)),
                    SemanticAction::Store { .. } => panic!("CLZERO stores are line-guarded"),
                    _ => None,
                })
                .collect();
            // Exactly one of the eight line widths is selected at execution.
            assert_eq!(stores.len(), 8);
            for (code, (value, request)) in stores.into_iter().enumerate() {
                let expected_bits = 64u16 << code;
                assert!(
                    matches!(value, ValueRef::Imm { value: 0, bits } if *bits == expected_bits)
                );
                assert_eq!(request.data_width_bits, expected_bits);
                assert_eq!(request.address_width_bits, addr_bits);
            }
            assert_eq!(
                rec.actions
                    .iter()
                    .filter(|action| matches!(action, SemanticAction::Choice { .. }))
                    .count(),
                1,
                "the line size is one machine-profile choice"
            );
        }
    }

    #[test]
    fn enqcmd_substitutes_the_pasid_and_reports_retry_in_zf() {
        let (name, rec) = lift_bytes_in_mode(&[0xf2, 0x0f, 0x38, 0xf8, 0x08], LONG64);
        assert_eq!(name, "ENQCMD");
        assert!(rec.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Load { request, .. } if request.data_width_bits == 512
        )));
        let identities: Vec<&str> = rec
            .actions
            .iter()
            .filter_map(|action| match action {
                SemanticAction::Intrinsic { descriptor, .. }
                | SemanticAction::IntrinsicMulti { descriptor, .. } => {
                    Some(descriptor.identity.name.as_str())
                }
                _ => None,
            })
            .collect();
        assert_eq!(identities, ["x86.ia32_pasid", "x86.enqcmd"]);
        let (name, rec) = lift_bytes_in_mode(&[0xf3, 0x0f, 0x38, 0xf8, 0x08], LONG64);
        assert_eq!(name, "ENQCMDS");
        assert!(!rec.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Intrinsic { descriptor, .. }
                if descriptor.identity.name == "x86.ia32_pasid"
        )));
    }

    #[test]
    fn user_interrupt_flag_instructions_update_the_modeled_uif() {
        for (bytes, mnemonic, value) in [
            (&[0xf3, 0x0f, 0x01, 0xee][..], "CLUI", 0),
            (&[0xf3, 0x0f, 0x01, 0xef][..], "STUI", 1),
        ] {
            let (name, rec) = lift_bytes_in_mode(bytes, LONG64);
            assert_eq!(name, mnemonic);
            assert!(rec.actions.iter().any(|action| matches!(
                action,
                SemanticAction::WriteReg { reg, value: ValueRef::Imm { value: v, bits: 1 }, .. }
                    if reg.id.cid == regmap::UIF && *v == value
            )));
            assert_eq!(
                rec.actions
                    .iter()
                    .filter(|action| matches!(
                        action, SemanticAction::TrapIf { kind, .. } if kind.name == "#UD"
                    ))
                    .count(),
                2,
                "CR4.UINTR and enclave-mode #UD"
            );
            assert!(!rec
                .actions
                .iter()
                .any(|action| matches!(action, SemanticAction::Intrinsic { .. })));
        }
        let (name, control, rec) = lift_control_bytes_in_mode(&[0xf3, 0x0f, 0x01, 0xec], LONG64);
        assert_eq!(name, "UIRET");
        assert_eq!(control.kind(), ControlTransferKind::Return);
        assert_eq!(
            rec.actions
                .iter()
                .filter(|action| matches!(action, SemanticAction::Load { .. }))
                .count(),
            3,
            "RIP, RFLAGS and RSP are popped"
        );
        assert!(rec.actions.iter().any(|action| matches!(
            action,
            SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::UIF
        )));
    }

    #[test]
    fn rtm_abort_paths_branch_to_the_fallback_with_eax_status() {
        let (name, control, rec) =
            lift_control_bytes_in_mode(&[0xc7, 0xf8, 0x10, 0x00, 0x00, 0x00], LONG64);
        assert_eq!(name, "XBEGIN");
        assert_eq!(control.kind(), ControlTransferKind::Branch);
        assert!(rec.actions.iter().any(|action| matches!(
            action,
            SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::RAX && reg.bits == 64
        )));
        let (name, control, _) = lift_control_bytes_in_mode(&[0xc6, 0xf8, 0x2a], PROT32);
        assert_eq!(name, "XABORT");
        assert_eq!(control.kind(), ControlTransferKind::Branch);
        let (name, control, _) = lift_control_bytes_in_mode(&[0x0f, 0x01, 0xd5], LONG64);
        assert_eq!(name, "XEND");
        assert_eq!(control.kind(), ControlTransferKind::Branch);
    }

    #[test]
    fn int1_is_a_debug_trap_through_vector_one() {
        let (name, int1, recorder) = lift_control_bytes_in_mode(&[0xf1], LONG64);
        assert_eq!(name, "INT1");
        assert!(recorder.actions.is_empty());
        assert_eq!(int1.kind(), ControlTransferKind::Trap);
        assert_vector_payload(&int1, 1, TrapImmediateSource::Implicit);
    }

    #[test]
    fn rex_w_sysret_and_sysexit_are_their_own_routes() {
        let (name, control, rec) = lift_control_bytes_in_mode(&[0x48, 0x0f, 0x07], LONG64);
        assert_eq!(name, "SYSRETQ");
        assert_eq!(control.kind(), ControlTransferKind::Jump);
        assert!(rec
            .actions
            .iter()
            .all(|action| !matches!(action, SemanticAction::Convert { .. })));
        // Without REX.W the return target is ECX zero-extended.
        let (name, _, rec) = lift_control_bytes_in_mode(&[0x0f, 0x07], LONG64);
        assert_eq!(name, "SYSRET");
        assert!(rec
            .actions
            .iter()
            .any(|action| matches!(action, SemanticAction::Convert { to_bits: 64, .. })));
        let (name, _, rec) = lift_control_bytes_in_mode(&[0x48, 0x0f, 0x35], LONG64);
        assert_eq!(name, "SYSEXITQ");
        assert!(rec.actions.iter().any(|action| matches!(
            action,
            SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::RSP && reg.bits == 64
        )));
    }

    /// Stack pointer and frame pointer values the stack-width tests evaluate
    /// recorded addresses against. The stack pointer has bits above 16 set so
    /// that a 32-bit operand on a 16-bit stack shows whether ESP[31:16] is kept.
    const STACK_BASE: u64 = 0x0012_8000;
    const FRAME_BASE: u64 = 0x0034_9000;

    fn low_bits(value: u64, bits: u16) -> u64 {
        if bits >= 64 {
            value
        } else {
            value & ((1_u64 << bits) - 1)
        }
    }

    /// The width of a stack access's linear address for a `stack`-bit stack:
    /// at least 32 bits, so a 16-bit stack offset is zero-extended rather than
    /// narrowing the access. The offset itself still wraps at `stack` bits,
    /// which the expected addresses (`low_bits(.., stack)` of a `STACK_BASE`
    /// with bits above 16 set) assert.
    fn linear_bits(stack: u16) -> u16 {
        stack.max(32)
    }

    /// Concrete value and width of a recorded value, with RSP at `STACK_BASE`
    /// and RBP at `FRAME_BASE`; `None` for anything depending on other state.
    fn stack_value(rec: &ActionRecorder, value: &ValueRef) -> Option<(u64, u16)> {
        match value {
            ValueRef::Imm { value, bits } => Some((low_bits(*value, *bits), *bits)),
            ValueRef::WideImm { limbs, bits } => {
                Some((low_bits(limbs.first().copied().unwrap_or(0), *bits), *bits))
            }
            ValueRef::Reg(desc) if desc.id.cid == regmap::RSP => {
                Some((low_bits(STACK_BASE, desc.bits), desc.bits))
            }
            ValueRef::Reg(desc) if desc.id.cid == regmap::RBP => {
                Some((low_bits(FRAME_BASE, desc.bits), desc.bits))
            }
            ValueRef::Temp(id) => rec.actions.iter().find_map(|action| match action {
                SemanticAction::BinOp {
                    dst,
                    op,
                    a,
                    b,
                    bits,
                } if dst == id => {
                    let (a, _) = stack_value(rec, a)?;
                    let (b, _) = stack_value(rec, b)?;
                    let result = match op {
                        BinOp::Add => a.wrapping_add(b),
                        BinOp::Sub => a.wrapping_sub(b),
                        BinOp::Mul => a.wrapping_mul(b),
                        BinOp::And => a & b,
                        BinOp::Or => a | b,
                        _ => return None,
                    };
                    Some((low_bits(result, *bits), *bits))
                }
                SemanticAction::Convert {
                    dst, a, to_bits, ..
                } if dst == id => {
                    let (value, _) = stack_value(rec, a)?;
                    Some((low_bits(value, *to_bits), *to_bits))
                }
                _ => None,
            }),
            _ => None,
        }
    }

    /// Width of a recorded value.
    fn value_width(rec: &ActionRecorder, value: &ValueRef) -> u16 {
        match value {
            ValueRef::Imm { bits, .. } | ValueRef::WideImm { bits, .. } => *bits,
            ValueRef::Reg(desc) => desc.bits,
            ValueRef::Temp(id) => rec
                .actions
                .iter()
                .find_map(|action| match action {
                    SemanticAction::BinOp { dst, bits, .. } if dst == id => Some(*bits),
                    SemanticAction::Convert { dst, to_bits, .. } if dst == id => Some(*to_bits),
                    SemanticAction::Load { dst, request, .. }
                    | SemanticAction::LoadCond { dst, request, .. }
                        if dst == id =>
                    {
                        Some(request.data_width_bits)
                    }
                    _ => None,
                })
                .expect("value is defined"),
            other => panic!("unexpected value {other:?}"),
        }
    }

    /// `(address, address width, data width, stored value)` of every store,
    /// conditional or not, in program order.
    fn recorded_stores(rec: &ActionRecorder) -> Vec<(u64, u16, u16, ValueRef)> {
        rec.actions
            .iter()
            .filter_map(|action| match action {
                SemanticAction::Store {
                    addr,
                    value,
                    request,
                }
                | SemanticAction::StoreCond {
                    addr,
                    value,
                    request,
                    ..
                } => {
                    let (address, bits) = stack_value(rec, addr).expect("stack address");
                    Some((address, bits, request.data_width_bits, value.clone()))
                }
                _ => None,
            })
            .collect()
    }

    /// `(address, address width, data width)` of every load, in program order.
    fn recorded_loads(rec: &ActionRecorder) -> Vec<(u64, u16, u16)> {
        rec.actions
            .iter()
            .filter_map(|action| match action {
                SemanticAction::Load { addr, request, .. }
                | SemanticAction::LoadCond { addr, request, .. } => {
                    let (address, bits) = stack_value(rec, addr).expect("stack address");
                    Some((address, bits, request.data_width_bits))
                }
                _ => None,
            })
            .collect()
    }

    /// `(register width, value)` of the last write to RSP.
    fn final_stack_pointer(rec: &ActionRecorder) -> (u16, u64) {
        rec.actions
            .iter()
            .rev()
            .find_map(|action| match action {
                SemanticAction::WriteReg { reg, value, .. } if reg.id.cid == regmap::RSP => {
                    Some((reg.bits, stack_value(rec, value).expect("stack pointer").0))
                }
                _ => None,
            })
            .expect("the stack pointer is written")
    }

    fn lift_control_at_in_mode(
        bytes: &[u8],
        address: u64,
        cpu_mode: architectura_core::CpuMode,
    ) -> (String, SemanticControl<ValueRef>, ActionRecorder) {
        let insn = IcedX86Decoder
            .decode(bytes, address, &decode_context(cpu_mode))
            .expect("decodes")
            .instruction;
        let index = sem_index(insn.instruction()).expect("mnemonic in table");
        let entry = lookup(X86_SEMANTICS, index).expect("valid index");
        let mut recorder = ActionRecorder::new();
        let mut state = NoState;
        let control = {
            let mut context = LiftCtx {
                emitter: &mut recorder,
                arch: &X86_MANIFEST,
                mode: cpu_mode,
                profile: profile_of(cpu_mode).unwrap(),
                insn_va: insn.address(),
                next_va: insn.next_address(),
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            crate::x86::lift(&mut context, &insn, entry).expect("decoded instruction must lift")
        };
        (entry.mnemonic.to_owned(), control, recorder)
    }

    #[test]
    fn near_call_pushes_an_operand_size_slot_at_the_stack_width() {
        // (mode, bytes, address, slot bits, stack bits, pushed IP, direct target)
        for (mode, bytes, address, slot, stack, pushed, target) in [
            // 66 E8 rel16 in 32-bit mode: a 2-byte IP, a 16-bit target.
            (
                PROT32,
                &[0x66, 0xe8, 0x00, 0x01][..],
                0x1234_0000,
                16,
                32,
                0x0004,
                0x0104,
            ),
            (
                PROT32,
                &[0xe8, 0x00, 0x01, 0x00, 0x00],
                0x1234_0000,
                32,
                32,
                0x1234_0005,
                0x1234_0105,
            ),
            (REAL16, &[0xe8, 0x00, 0x01], 0x1000, 16, 16, 0x1003, 0x1103),
            // 66 E8 rel32 in 16-bit mode: a 4-byte EIP through a 16-bit SP.
            (
                REAL16,
                &[0x66, 0xe8, 0x00, 0x01, 0x00, 0x00],
                0x1000,
                32,
                16,
                0x1006,
                0x1106,
            ),
            (
                LONG64,
                &[0xe8, 0x00, 0x01, 0x00, 0x00],
                0x1000,
                64,
                64,
                0x1005,
                0x1105,
            ),
        ] {
            let (name, control, rec) = lift_control_at_in_mode(bytes, address, mode);
            assert_eq!(name, "CALL");
            let bytes_moved = u64::from(slot / 8);
            let new_sp = low_bits(STACK_BASE - bytes_moved, stack);
            let stores = recorded_stores(&rec);
            assert_eq!(stores.len(), 1, "{bytes:02x?}");
            let (store_address, address_bits, data_bits, value) = &stores[0];
            assert_eq!(
                (*store_address, *address_bits, *data_bits),
                (new_sp, linear_bits(stack), slot),
                "{bytes:02x?}"
            );
            assert_eq!(
                stack_value(&rec, value),
                Some((pushed, slot)),
                "{bytes:02x?}"
            );
            assert_eq!(final_stack_pointer(&rec), (stack, new_sp), "{bytes:02x?}");
            assert_eq!(control.kind(), ControlTransferKind::Call);
            let call = control.call().expect("CALL is a call transfer");
            assert!(
                matches!(
                    call.target().destination(),
                    ControlDestination::Target(architectura_core::ControlTarget::Direct(t)) if *t == target
                ),
                "{bytes:02x?}: {control:?}"
            );
        }

        // 66 FF D0 (call ax) in 32-bit mode: a 2-byte slot, and EIP = zext(AX).
        let (name, control, rec) = lift_control_at_in_mode(&[0x66, 0xff, 0xd0], 0x1000, PROT32);
        assert_eq!(name, "CALL");
        let stores = recorded_stores(&rec);
        assert_eq!(stores.len(), 1);
        assert_eq!(
            (stores[0].0, stores[0].1, stores[0].2),
            (STACK_BASE - 2, 32, 16)
        );
        assert_eq!(stack_value(&rec, &stores[0].3), Some((0x1003, 16)));
        assert_eq!(final_stack_pointer(&rec), (32, STACK_BASE - 2));
        let call = control.call().expect("CALL is a call transfer");
        let architectura_core::ControlDestination::Target(
            architectura_core::ControlTarget::Indirect(target),
        ) = call.target().destination()
        else {
            panic!("CALL r/m16 transfers indirectly: {control:?}")
        };
        assert_eq!(value_width(&rec, target), 32);
        assert!(rec.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Convert { kind: crate::record::ConvertKind::Zext, a: ValueRef::Reg(source), to_bits: 32, .. }
                if source.id.cid == regmap::RAX && source.bits == 16
        )));
    }

    #[test]
    fn near_ret_pops_an_operand_size_slot_and_extends_it_to_the_pc() {
        // (mode, bytes, slot bits, stack bits, released bytes, target bits)
        for (mode, bytes, slot, stack, released, target_bits) in [
            (PROT32, &[0x66, 0xc3][..], 16, 32, 2, 32),
            (PROT32, &[0xc3], 32, 32, 4, 32),
            (PROT32, &[0x66, 0xc2, 0x08, 0x00], 16, 32, 2 + 8, 32),
            (PROT32, &[0xc2, 0x08, 0x00], 32, 32, 4 + 8, 32),
            (REAL16, &[0xc3], 16, 16, 2, 16),
            // A 32-bit slot in 16-bit code is the full EIP, as `66 E8 rel32`
            // reaches it; the CS limit check is the architectural model's.
            (REAL16, &[0x66, 0xc3], 32, 16, 4, 32),
            (LONG64, &[0xc3], 64, 64, 8, 64),
            (LONG64, &[0xc2, 0x10, 0x00], 64, 64, 8 + 0x10, 64),
        ] {
            let (name, control, rec) = lift_control_at_in_mode(bytes, 0x1000, mode);
            assert_eq!(name, "RET");
            assert_eq!(
                recorded_loads(&rec),
                vec![(low_bits(STACK_BASE, stack), linear_bits(stack), slot)],
                "{bytes:02x?}"
            );
            assert_eq!(
                final_stack_pointer(&rec),
                (stack, low_bits(STACK_BASE, stack) + released),
                "{bytes:02x?}"
            );
            assert_eq!(control.kind(), ControlTransferKind::Return);
            let architectura_core::ControlDestination::Target(
                architectura_core::ControlTarget::Indirect(target),
            ) = control.edges().unwrap().successors()[0].destination()
            else {
                panic!("RET returns through the popped value: {control:?}")
            };
            assert_eq!(value_width(&rec, target), target_bits, "{bytes:02x?}");
            if slot == target_bits {
                // Matching widths need no resize: the target is the popped
                // value itself (the stack address may still be zero-extended
                // to the linear width).
                let popped = rec.actions.iter().find_map(|action| match action {
                    SemanticAction::Load { dst, .. } => Some(*dst),
                    _ => None,
                });
                assert!(
                    matches!((target, popped), (ValueRef::Temp(id), Some(dst)) if *id == dst),
                    "{bytes:02x?}: {target:?}"
                );
            }
        }
    }

    const CS_CID: u32 = regmap::SEG_BASE + 1;

    /// The transfer successor of a far CALL/JMP/RET: an indirect target whose
    /// decode context is the dynamic (descriptor-chosen) mode.
    fn dynamic_indirect_target(control: &SemanticControl<ValueRef>) -> ValueRef {
        let successor = match control.call() {
            Some(call) => call.target(),
            None => &control
                .edges()
                .expect("far transfers have edges")
                .successors()[0],
        };
        assert!(
            matches!(
                successor.context(),
                architectura_core::SuccessorDecodeContext::Next(
                    architectura_core::DecodeTransitionIntent::Dynamic
                )
            ),
            "far transfer must land in a dynamic mode: {control:?}"
        );
        let ControlDestination::Target(architectura_core::ControlTarget::Indirect(target)) =
            successor.destination()
        else {
            panic!("far transfer target is computed: {control:?}")
        };
        target.clone()
    }

    /// `(condition, if_true, if_false)` of the select defining `value`.
    fn select_arms(rec: &ActionRecorder, value: &ValueRef) -> (ValueRef, ValueRef, ValueRef) {
        let ValueRef::Temp(id) = value else {
            panic!("expected a selected temporary, got {value:?}")
        };
        rec.actions
            .iter()
            .find_map(|action| match action {
                SemanticAction::Select {
                    dst,
                    cond,
                    if_true,
                    if_false,
                } if dst == id => Some((cond.clone(), if_true.clone(), if_false.clone())),
                _ => None,
            })
            .expect("value is a select")
    }

    /// The value last written to RSP, with its register width.
    fn last_stack_pointer_write(rec: &ActionRecorder) -> (u16, ValueRef) {
        rec.actions
            .iter()
            .rev()
            .find_map(|action| match action {
                SemanticAction::WriteReg { reg, value, .. } if reg.id.cid == regmap::RSP => {
                    Some((reg.bits, value.clone()))
                }
                _ => None,
            })
            .expect("the stack pointer is written")
    }

    fn opaque_identities(rec: &ActionRecorder) -> Vec<String> {
        rec.actions
            .iter()
            .filter_map(|action| match action {
                SemanticAction::Intrinsic { descriptor, .. }
                | SemanticAction::IntrinsicMulti { descriptor, .. } => {
                    Some(descriptor.identity.name.clone())
                }
                _ => None,
            })
            .collect()
    }

    fn writes_cs_selector(rec: &ActionRecorder) -> bool {
        rec.actions.iter().any(|action| {
            matches!(action, SemanticAction::WriteReg { reg, .. } if reg.id.cid == CS_CID && reg.bits == 16)
        })
    }

    fn load_widths(rec: &ActionRecorder) -> Vec<u16> {
        rec.actions
            .iter()
            .filter_map(|action| match action {
                SemanticAction::Load { request, .. } => Some(request.data_width_bits),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn far_call_pushes_cs_then_offset_in_operand_size_slots() {
        // (mode, bytes, slot bits, stack bits, far-pointer load bits, pushed
        // return offset, segment-path target, descriptor boundary)
        for (mode, bytes, slot, stack, pointer_load, pushed, target, boundary) in [
            // call far 0x23:0x12345678
            (
                PROT32,
                &[0x9a, 0x78, 0x56, 0x34, 0x12, 0x23, 0x00][..],
                32,
                32,
                None,
                0x1007,
                Some(0x1234_5678),
                "x86.far_call",
            ),
            // o16 call far 0x23:0x1234: a 2-byte CS slot and a 2-byte IP.
            (
                PROT32,
                &[0x66, 0x9a, 0x34, 0x12, 0x23, 0x00],
                16,
                32,
                None,
                0x1006,
                Some(0x1234),
                "x86.far_call",
            ),
            // call far [eax] / o16 call far [eax]: m16:32 and m16:16.
            (
                PROT32,
                &[0xff, 0x18],
                32,
                32,
                Some(48),
                0x1002,
                None,
                "x86.far_call",
            ),
            (
                PROT32,
                &[0x66, 0xff, 0x18],
                16,
                32,
                Some(32),
                0x1003,
                None,
                "x86.far_call",
            ),
            (
                REAL16,
                &[0x9a, 0x34, 0x12, 0x00, 0x10],
                16,
                16,
                None,
                0x1005,
                Some(0x1234),
                "x86.far_call",
            ),
            (
                REAL16,
                &[0xff, 0x1f],
                16,
                16,
                Some(32),
                0x1002,
                None,
                "x86.far_call",
            ),
            // call far [rax] (m16:32, 4-byte slots in 64-bit mode) and the
            // REX.W m16:64 form.
            (
                LONG64,
                &[0xff, 0x18],
                32,
                64,
                Some(48),
                0x1002,
                None,
                "x86.far_call.long_mode",
            ),
            (
                LONG64,
                &[0x48, 0xff, 0x18],
                64,
                64,
                Some(80),
                0x1003,
                None,
                "x86.far_call.long_mode",
            ),
        ] {
            let (name, control, rec) = lift_control_at_in_mode(bytes, 0x1000, mode);
            assert_eq!(name, "CALLF", "{bytes:02x?}");
            assert_eq!(control.kind(), ControlTransferKind::Call, "{bytes:02x?}");
            if let Some(bits) = pointer_load {
                // One access reads the whole far pointer, offset then selector.
                assert_eq!(load_widths(&rec), vec![bits], "{bytes:02x?}");
            } else {
                assert!(load_widths(&rec).is_empty(), "{bytes:02x?}");
            }
            assert_eq!(
                opaque_identities(&rec),
                vec![boundary.to_owned()],
                "{bytes:02x?}"
            );

            // CS into the first slot (its 16-bit selector, plus the
            // implementation-defined zero fill of a wider slot), then the
            // return offset into the second.
            let bytes_per_slot = u64::from(slot / 8);
            let cs_slot = low_bits(STACK_BASE - bytes_per_slot, stack);
            let return_slot = low_bits(STACK_BASE - 2 * bytes_per_slot, stack);
            let stores = recorded_stores(&rec);
            let shapes: Vec<_> = stores.iter().map(|(a, aw, dw, _)| (*a, *aw, *dw)).collect();
            let mut expected = vec![(cs_slot, linear_bits(stack), 16)];
            if slot > 16 {
                expected.push((cs_slot + 2, linear_bits(stack), slot - 16));
            }
            expected.push((return_slot, linear_bits(stack), slot));
            assert_eq!(shapes, expected, "{bytes:02x?}");
            assert!(
                matches!(&stores[0].3, ValueRef::Reg(reg) if reg.id.cid == CS_CID && reg.bits == 16),
                "{bytes:02x?}: the old CS is pushed"
            );
            assert_eq!(
                stack_value(&rec, &stores.last().unwrap().3),
                Some((pushed, slot)),
                "{bytes:02x?}"
            );
            assert!(
                rec.actions
                    .iter()
                    .all(|action| !matches!(action, SemanticAction::Store { .. })),
                "{bytes:02x?}: every push is committed only on the code-segment path"
            );
            let upper_choice = rec
                .actions
                .iter()
                .any(|action| matches!(action, SemanticAction::Choice { .. }));
            assert_eq!(upper_choice, slot > 16, "{bytes:02x?}");

            // ESP moves by two slots on the code-segment path.
            let (sp_bits, sp) = last_stack_pointer_write(&rec);
            assert_eq!(sp_bits, stack, "{bytes:02x?}");
            let (_, segment_sp, _) = select_arms(&rec, &sp);
            assert_eq!(
                stack_value(&rec, &segment_sp),
                Some((return_slot, stack)),
                "{bytes:02x?}"
            );
            assert!(writes_cs_selector(&rec), "{bytes:02x?}");

            let target_value = dynamic_indirect_target(&control);
            let (_, segment_target, _) = select_arms(&rec, &target_value);
            assert_eq!(value_width(&rec, &segment_target), 64, "{bytes:02x?}");
            if let Some(target) = target {
                assert_eq!(
                    stack_value(&rec, &segment_target),
                    Some((target, 64)),
                    "{bytes:02x?}"
                );
            }
        }
    }

    #[test]
    fn far_memory_call_is_never_lifted_as_a_near_call() {
        for (mode, bytes) in [
            (REAL16, &[0xff, 0x1f][..]),
            (PROT32, &[0xff, 0x18]),
            (PROT32, &[0x66, 0xff, 0x18]),
            (LONG64, &[0xff, 0x18]),
            (LONG64, &[0x48, 0xff, 0x18]),
        ] {
            let (name, _, _) = lift_control_at_in_mode(bytes, 0x1000, mode);
            assert_eq!(name, "CALLF", "{bytes:02x?}");
        }
        for (mode, bytes) in [
            (PROT32, &[0xff, 0x28][..]),
            (PROT32, &[0x66, 0xff, 0x28]),
            (LONG64, &[0x48, 0xff, 0x28]),
        ] {
            let (name, _, _) = lift_control_at_in_mode(bytes, 0x1000, mode);
            assert_eq!(name, "JMPF", "{bytes:02x?}");
        }
    }

    #[test]
    fn far_jump_loads_cs_and_lands_in_a_dynamic_mode() {
        // (mode, bytes, far-pointer load bits, segment-path target, boundary)
        for (mode, bytes, pointer_load, target, boundary) in [
            // jmp far 0x33:0x12345678 -- the WOW64 "heaven's gate".
            (
                PROT32,
                &[0xea, 0x78, 0x56, 0x34, 0x12, 0x33, 0x00][..],
                None,
                Some(0x1234_5678),
                "x86.far_jump",
            ),
            (
                PROT32,
                &[0x66, 0xea, 0x34, 0x12, 0x33, 0x00],
                None,
                Some(0x1234),
                "x86.far_jump",
            ),
            // o32 jmp far 0x08:0x00100000 from 16-bit code: the classic switch
            // into protected mode keeps the whole 32-bit offset.
            (
                REAL16,
                &[0x66, 0xea, 0x00, 0x00, 0x10, 0x00, 0x08, 0x00],
                None,
                Some(0x0010_0000),
                "x86.far_jump",
            ),
            (PROT32, &[0xff, 0x28], Some(48), None, "x86.far_jump"),
            (
                LONG64,
                &[0x48, 0xff, 0x28],
                Some(80),
                None,
                "x86.far_jump.long_mode",
            ),
        ] {
            let (name, control, rec) = lift_control_at_in_mode(bytes, 0x1000, mode);
            assert_eq!(name, "JMPF", "{bytes:02x?}");
            assert_eq!(control.kind(), ControlTransferKind::Jump, "{bytes:02x?}");
            assert_eq!(
                load_widths(&rec),
                pointer_load.into_iter().collect::<Vec<_>>(),
                "{bytes:02x?}"
            );
            assert!(recorded_stores(&rec).is_empty(), "{bytes:02x?}");
            assert_eq!(
                opaque_identities(&rec),
                vec![boundary.to_owned()],
                "{bytes:02x?}"
            );
            assert!(writes_cs_selector(&rec), "{bytes:02x?}");
            let target_value = dynamic_indirect_target(&control);
            let (_, segment_target, _) = select_arms(&rec, &target_value);
            if let Some(target) = target {
                assert_eq!(
                    stack_value(&rec, &segment_target),
                    Some((target, 64)),
                    "{bytes:02x?}"
                );
            }
        }
    }

    #[test]
    fn far_ret_pops_offset_then_cs_and_releases_the_immediate() {
        // (mode, bytes, slot bits, stack bits, released bytes)
        for (mode, bytes, slot, stack, released) in [
            (PROT32, &[0xcb][..], 32, 32, 8),
            (PROT32, &[0x66, 0xcb], 16, 32, 4),
            (PROT32, &[0xca, 0x08, 0x00], 32, 32, 8 + 8),
            (PROT32, &[0x66, 0xca, 0x08, 0x00], 16, 32, 4 + 8),
            (REAL16, &[0xcb], 16, 16, 4),
            (LONG64, &[0xcb], 32, 64, 8),
            (LONG64, &[0x48, 0xcb], 64, 64, 16),
            (LONG64, &[0x48, 0xca, 0x10, 0x00], 64, 64, 16 + 0x10),
        ] {
            let (name, control, rec) = lift_control_at_in_mode(bytes, 0x1000, mode);
            assert_eq!(name, "RETF", "{bytes:02x?}");
            assert_eq!(control.kind(), ControlTransferKind::Return, "{bytes:02x?}");
            let base = low_bits(STACK_BASE, stack);
            assert_eq!(
                recorded_loads(&rec),
                vec![
                    (base, linear_bits(stack), slot),
                    (base + u64::from(slot / 8), linear_bits(stack), slot)
                ],
                "{bytes:02x?}: offset, then the CS slot"
            );
            assert!(recorded_stores(&rec).is_empty(), "{bytes:02x?}");
            assert_eq!(opaque_identities(&rec), vec!["x86.far_return".to_owned()]);
            let (sp_bits, sp) = last_stack_pointer_write(&rec);
            assert_eq!(sp_bits, stack, "{bytes:02x?}");
            let (_, same_privilege_sp, _) = select_arms(&rec, &sp);
            assert_eq!(
                stack_value(&rec, &same_privilege_sp),
                Some((base + released, stack)),
                "{bytes:02x?}"
            );
            assert!(writes_cs_selector(&rec), "{bytes:02x?}");
            let target = dynamic_indirect_target(&control);
            assert_eq!(value_width(&rec, &target), 64, "{bytes:02x?}");
        }
    }

    #[test]
    fn enter_pushes_operand_size_slots_and_walks_the_frame_at_the_stack_width() {
        // Level 0 frames: one push of the frame pointer, then the allocation.
        // (mode, bytes, slot bits, stack bits, allocation)
        for (mode, bytes, slot, stack, allocation) in [
            (PROT32, &[0x66, 0xc8, 0x10, 0x00, 0x00][..], 16, 32, 0x10),
            (PROT32, &[0xc8, 0x10, 0x00, 0x00], 32, 32, 0x10),
            (REAL16, &[0xc8, 0x10, 0x00, 0x00], 16, 16, 0x10),
            (REAL16, &[0x66, 0xc8, 0x10, 0x00, 0x00], 32, 16, 0x10),
            (LONG64, &[0xc8, 0x10, 0x00, 0x00], 64, 64, 0x10),
            (LONG64, &[0x66, 0xc8, 0x10, 0x00, 0x00], 16, 64, 0x10),
        ] {
            let (name, rec) = lift_bytes_in_mode(bytes, mode);
            assert_eq!(name, "ENTER");
            let slot_bytes = u64::from(slot / 8);
            let frame_temp = low_bits(STACK_BASE - slot_bytes, stack);
            let stores = recorded_stores(&rec);
            assert_eq!(
                (stores[0].0, stores[0].1, stores[0].2),
                (frame_temp, linear_bits(stack), slot),
                "{bytes:02x?}"
            );
            assert_eq!(
                stack_value(&rec, &stores[0].3),
                Some((low_bits(FRAME_BASE, slot), slot)),
                "{bytes:02x?}: the old frame pointer at the operand size"
            );
            // FrameTemp at the operand size: the stack-size result over the
            // operand-size stack register, so a 32-bit operand on a 16-bit
            // stack keeps ESP[31:16].
            let frame_value = if slot > stack {
                (STACK_BASE & !low_bits(u64::MAX, stack)) | frame_temp
            } else {
                low_bits(frame_temp, slot)
            };
            let rbp_writes: Vec<_> = rec
                .actions
                .iter()
                .filter_map(|action| match action {
                    SemanticAction::WriteReg { reg, value, .. } if reg.id.cid == regmap::RBP => {
                        Some((reg.bits, stack_value(&rec, value).map(|v| v.0)))
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(rbp_writes, vec![(slot, Some(frame_value))], "{bytes:02x?}");
            assert_eq!(
                final_stack_pointer(&rec),
                (stack, frame_temp - allocation),
                "{bytes:02x?}"
            );
            // The implementation-defined probe of the final stack top: a
            // one-byte write probe (no read, no store), guarded by choice key
            // 8850.
            let top = frame_temp - allocation;
            assert!(
                !recorded_loads(&rec).iter().any(|&(_, _, data)| data == 8),
                "{bytes:02x?}"
            );
            assert!(
                !stores
                    .iter()
                    .any(|(address, _, data, _)| (*address, *data) == (top, 8)),
                "{bytes:02x?}"
            );
            let probes: Vec<_> = rec
                .actions
                .iter()
                .filter_map(|action| match action {
                    SemanticAction::ProbeWrite {
                        addr,
                        cond: Some(ValueRef::Choice(choice)),
                        request,
                    } if choice.request.correlation
                        == Some(architectura_core::ChoiceKey::new(8850))
                        && choice.request.kind
                            == architectura_core::ChoiceKind::ImplementationDefined =>
                    {
                        let (address, bits) = stack_value(&rec, addr).expect("stack address");
                        Some((address, bits, request.data_width_bits))
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(
                probes,
                vec![(top, linear_bits(stack), 8)],
                "{bytes:02x?}: {:?}",
                rec.actions
            );
        }

        // 32-bit operand, level 2: one display copy out of [EBP-4] and the
        // FrameTemp push below it.
        let (_, rec) = lift_bytes_in_mode(&[0xc8, 0x10, 0x00, 0x02], PROT32);
        let frame_temp = STACK_BASE - 4;
        let display_source = FRAME_BASE - 4;
        let loads = recorded_loads(&rec);
        assert!(loads.contains(&(display_source, 32, 32)), "{loads:x?}");
        assert!(
            loads
                .iter()
                .all(|&(_, bits, data)| bits == 32 && data == 32),
            "{loads:x?}"
        );
        assert!(
            rec.actions.iter().any(|action| matches!(
                action,
                SemanticAction::ProbeWrite { addr, cond: Some(_), request }
                    if stack_value(&rec, addr) == Some((frame_temp - 8 - 0x10, 32))
                        && request.data_width_bits == 8
            )),
            "{:?}",
            rec.actions
        );
        let stores = recorded_stores(&rec);
        assert!(stores
            .iter()
            .any(|(address, bits, data, _)| (*address, *bits, *data) == (frame_temp - 4, 32, 32)));
        assert!(stores.iter().any(|(address, bits, data, value)| {
            (*address, *bits, *data) == (frame_temp - 8, 32, 32)
                && stack_value(&rec, value) == Some((frame_temp, 32))
        }));
        assert_eq!(final_stack_pointer(&rec), (32, frame_temp - 8 - 0x10));
    }

    #[test]
    fn leave_restores_an_operand_size_frame_pointer_through_the_stack_width() {
        // (mode, bytes, slot bits, stack bits)
        for (mode, bytes, slot, stack) in [
            (PROT32, &[0x66, 0xc9][..], 16, 32),
            (PROT32, &[0xc9], 32, 32),
            (REAL16, &[0xc9], 16, 16),
            (REAL16, &[0x66, 0xc9], 32, 16),
            (LONG64, &[0xc9], 64, 64),
            (LONG64, &[0x66, 0xc9], 16, 64),
        ] {
            let (name, rec) = lift_bytes_in_mode(bytes, mode);
            assert_eq!(name, "LEAVE");
            let frame = low_bits(FRAME_BASE, stack);
            assert_eq!(
                recorded_loads(&rec),
                vec![(frame, linear_bits(stack), slot)],
                "{bytes:02x?}"
            );
            // The frame-pointer load precedes both register writes
            // (fault-before-commit), so RSP is written once, at the end.
            assert_eq!(
                recorded_register_writes(&rec),
                vec![(regmap::RBP, slot), (regmap::RSP, stack)],
                "{bytes:02x?}"
            );
            assert_eq!(
                final_stack_pointer(&rec),
                (stack, frame + u64::from(slot / 8)),
                "{bytes:02x?}"
            );
        }
    }

    #[test]
    fn pusha_and_popa_move_eight_operand_size_slots() {
        let order = [
            regmap::RAX,
            regmap::RCX,
            regmap::RDX,
            regmap::RBX,
            regmap::RSP,
            regmap::RBP,
            regmap::RSI,
            regmap::RDI,
        ];
        // (mode, bytes, mnemonic, slot bits, stack bits)
        for (mode, bytes, mnemonic, slot, stack) in [
            (PROT32, &[0x60][..], "PUSHAD", 32, 32),
            (PROT32, &[0x66, 0x60], "PUSHA", 16, 32),
            (REAL16, &[0x60], "PUSHA", 16, 16),
            (REAL16, &[0x66, 0x60], "PUSHAD", 32, 16),
        ] {
            let (name, rec) = lift_bytes_in_mode(bytes, mode);
            assert_eq!(name, mnemonic);
            let slot_bytes = u64::from(slot / 8);
            let stores = recorded_stores(&rec);
            assert_eq!(stores.len(), 8, "{bytes:02x?}");
            for (index, ((address, address_bits, data_bits, value), cid)) in
                stores.iter().zip(order).enumerate()
            {
                let offset = slot_bytes * (index as u64 + 1);
                assert_eq!(
                    (*address, *address_bits, *data_bits),
                    (
                        low_bits(STACK_BASE - offset, stack),
                        linear_bits(stack),
                        slot
                    ),
                    "{bytes:02x?} slot {index}"
                );
                // Every pushed value is the operand-size register, including
                // the original stack pointer (all of ESP for PUSHAD).
                assert!(
                    matches!(value, ValueRef::Reg(reg) if reg.id.cid == cid && reg.bits == slot),
                    "{bytes:02x?} slot {index}: {value:?}"
                );
            }
            assert_eq!(recorded_register_writes(&rec), vec![(regmap::RSP, stack)]);
            assert_eq!(
                final_stack_pointer(&rec),
                (stack, low_bits(STACK_BASE - 8 * slot_bytes, stack))
            );
        }

        for (mode, bytes, mnemonic, slot, stack) in [
            (PROT32, &[0x61][..], "POPAD", 32, 32),
            (PROT32, &[0x66, 0x61], "POPA", 16, 32),
            (REAL16, &[0x61], "POPA", 16, 16),
            (REAL16, &[0x66, 0x61], "POPAD", 32, 16),
        ] {
            let (name, rec) = lift_bytes_in_mode(bytes, mode);
            assert_eq!(name, mnemonic);
            let slot_bytes = u64::from(slot / 8);
            let base = low_bits(STACK_BASE, stack);
            // DI, SI, BP, (SP skipped), BX, DX, CX, AX.
            let expected_loads: Vec<_> = [0, 1, 2, 4, 5, 6, 7]
                .into_iter()
                .map(|index| (base + index * slot_bytes, linear_bits(stack), slot))
                .collect();
            assert_eq!(recorded_loads(&rec), expected_loads, "{bytes:02x?}");
            assert_eq!(
                recorded_register_writes(&rec),
                vec![
                    (regmap::RDI, slot),
                    (regmap::RSI, slot),
                    (regmap::RBP, slot),
                    (regmap::RBX, slot),
                    (regmap::RDX, slot),
                    (regmap::RCX, slot),
                    (regmap::RAX, slot),
                    (regmap::RSP, stack),
                ],
                "{bytes:02x?}"
            );
            let first_write = rec
                .actions
                .iter()
                .position(|action| matches!(action, SemanticAction::WriteReg { .. }))
                .unwrap();
            assert!(
                !rec.actions[first_write..]
                    .iter()
                    .any(|action| matches!(action, SemanticAction::Load { .. })),
                "every pop is loaded before any register is written"
            );
            assert_eq!(final_stack_pointer(&rec), (stack, base + 8 * slot_bytes));
        }

        for bytes in [&[0x60][..], &[0x61]] {
            assert_eq!(assert_undefined_opcode(bytes, LONG64), 1);
        }
    }

    #[test]
    fn jcxz_branches_on_the_address_size_count_register() {
        // (mode, bytes, address, mnemonic, count bits, taken target)
        for (mode, bytes, address, mnemonic, count, target) in [
            (PROT32, &[0xe3, 0x10][..], 0x1000, "JECXZ", 32, 0x1012),
            (PROT32, &[0x67, 0xe3, 0x10], 0x1000, "JCXZ", 16, 0x1013),
            // 66 E3 in 32-bit mode: ECX still, but a 16-bit IP.
            (
                PROT32,
                &[0x66, 0xe3, 0x10],
                0x1234_0000,
                "JECXZ",
                32,
                0x0013,
            ),
            (REAL16, &[0xe3, 0x10], 0x1000, "JCXZ", 16, 0x1012),
            (REAL16, &[0x67, 0xe3, 0x10], 0x1000, "JECXZ", 32, 0x1013),
            (LONG64, &[0xe3, 0x10], 0x1000, "JRCXZ", 64, 0x1012),
            (LONG64, &[0x67, 0xe3, 0x10], 0x1000, "JECXZ", 32, 0x1013),
        ] {
            let (name, control, rec) = lift_control_at_in_mode(bytes, address, mode);
            assert_eq!(name, mnemonic, "{bytes:02x?}");
            assert!(
                rec.actions.iter().any(|action| matches!(
                    action,
                    SemanticAction::Compare { op: architectura_core::CmpOp::Eq, a: ValueRef::Reg(reg), b: ValueRef::Imm { value: 0, .. }, .. }
                        if reg.id.cid == regmap::RCX && reg.bits == count
                )),
                "{bytes:02x?}: {:?}",
                rec.actions
            );
            assert!(
                !rec.actions.iter().any(|action| matches!(
                    action,
                    SemanticAction::WriteReg { .. }
                        | SemanticAction::Store { .. }
                        | SemanticAction::Load { .. }
                )),
                "JCXZ changes nothing"
            );
            assert_eq!(control.kind(), ControlTransferKind::Branch);
            let successors = control.edges().unwrap().successors();
            assert!(
                matches!(
                    successors[0].destination(),
                    ControlDestination::Target(architectura_core::ControlTarget::Direct(t)) if *t == target
                ),
                "{bytes:02x?}: {control:?}"
            );
        }
    }

    /// Evaluate a recorded one-bit condition under concrete flag values
    /// (`flags[cid]` for the per-bit flag cids), following the recorded
    /// boolean operations that `eval_cond` emits.
    fn eval_recorded_condition(rec: &ActionRecorder, value: &ValueRef, flags: &[u64; 8]) -> u64 {
        match value {
            ValueRef::Imm { value, .. } => *value,
            ValueRef::Reg(reg) => flags[reg.id.cid as usize],
            ValueRef::Temp(temp) => {
                let action =
                    rec.actions
                        .iter()
                        .find(|action| match action {
                            SemanticAction::BinOp { dst, .. }
                            | SemanticAction::UnOp { dst, .. } => dst == temp,
                            _ => false,
                        })
                        .expect("condition temporary is defined");
                match action {
                    SemanticAction::BinOp { op, a, b, .. } => {
                        let (a, b) = (
                            eval_recorded_condition(rec, a, flags),
                            eval_recorded_condition(rec, b, flags),
                        );
                        match op {
                            architectura_core::BinOp::And => a & b,
                            architectura_core::BinOp::Or => a | b,
                            architectura_core::BinOp::Xor => a ^ b,
                            other => panic!("unexpected condition op {other:?}"),
                        }
                    }
                    SemanticAction::UnOp {
                        op: architectura_core::UnOp::Not,
                        a,
                        ..
                    } => eval_recorded_condition(rec, a, flags) ^ 1,
                    other => panic!("unexpected condition action {other:?}"),
                }
            }
            other => panic!("unexpected condition value {other:?}"),
        }
    }

    /// SDM Jcc condition table, indexed by the low opcode nibble.
    fn jcc_reference(cc: u8, cf: bool, pf: bool, zf: bool, sf: bool, of: bool) -> bool {
        let base = match cc >> 1 {
            0 => of,
            1 => cf,
            2 => zf,
            3 => cf || zf,
            4 => sf,
            5 => pf,
            6 => sf != of,
            _ => (sf != of) || zf,
        };
        base ^ (cc & 1 == 1)
    }

    #[test]
    fn jcc_evaluates_every_condition_at_every_width_in_every_mode() {
        for cc in 0u8..16 {
            // (mode, bytes, address, taken target, fallthrough)
            let cases: Vec<(architectura_core::CpuMode, Vec<u8>, u64, u64, u64)> = vec![
                (REAL16, vec![0x70 + cc, 0x10], 0x1000, 0x1012, 0x1002),
                (
                    REAL16,
                    vec![0x0f, 0x80 + cc, 0x10, 0x00],
                    0x1000,
                    0x1014,
                    0x1004,
                ),
                // 66 0F 8x in 16-bit code: a 32-bit operand, narrowed to the IP.
                (
                    REAL16,
                    vec![0x66, 0x0f, 0x80 + cc, 0x10, 0, 0, 0],
                    0x1000,
                    0x1017,
                    0x1007,
                ),
                (PROT32, vec![0x70 + cc, 0x10], 0x1000, 0x1012, 0x1002),
                (
                    PROT32,
                    vec![0x0f, 0x80 + cc, 0x10, 0, 0, 0],
                    0x1000,
                    0x1016,
                    0x1006,
                ),
                // 66-prefixed forms in 32-bit code truncate EIP to 16 bits.
                (
                    PROT32,
                    vec![0x66, 0x70 + cc, 0x10],
                    0x1234_0000,
                    0x0013,
                    0x1234_0003,
                ),
                (
                    PROT32,
                    vec![0x66, 0x0f, 0x80 + cc, 0x10, 0x00],
                    0x1234_0000,
                    0x0015,
                    0x1234_0005,
                ),
                (
                    LONG64,
                    vec![0x70 + cc, 0xf0],
                    0x7fff_0000_1000,
                    0x7fff_0000_0ff2,
                    0x7fff_0000_1002,
                ),
                (
                    LONG64,
                    vec![0x0f, 0x80 + cc, 0x10, 0, 0, 0],
                    0x7fff_0000_1000,
                    0x7fff_0000_1016,
                    0x7fff_0000_1006,
                ),
            ];
            for (mode, bytes, address, target, fallthrough) in cases {
                let (name, control, rec) = lift_control_at_in_mode(&bytes, address, mode);
                assert_eq!(name, "Jcc", "{bytes:02x?}");
                assert!(
                    !rec.actions.iter().any(|action| matches!(
                        action,
                        SemanticAction::WriteReg { .. }
                            | SemanticAction::Store { .. }
                            | SemanticAction::Load { .. }
                    )),
                    "Jcc changes nothing: {bytes:02x?}"
                );
                assert_eq!(control.kind(), ControlTransferKind::Branch, "{bytes:02x?}");
                let successors = control.edges().unwrap().successors();
                assert!(
                    matches!(
                        successors[0].destination(),
                        ControlDestination::Target(architectura_core::ControlTarget::Direct(t)) if *t == target
                    ),
                    "{bytes:02x?}: {control:?}"
                );
                assert!(
                    matches!(
                        successors[1].destination(),
                        ControlDestination::Target(architectura_core::ControlTarget::Direct(t)) if *t == fallthrough
                    ),
                    "{bytes:02x?}: {control:?}"
                );
                let condition = successors[0]
                    .guard()
                    .value()
                    .expect("taken edge is guarded");
                for bits in 0u8..32 {
                    let bit = |n: u8| bits >> n & 1 == 1;
                    let (cf, pf, zf, sf, of) = (bit(0), bit(1), bit(2), bit(3), bit(4));
                    let mut flags = [0u64; 8];
                    flags[regmap::CF as usize] = cf as u64;
                    flags[regmap::PF as usize] = pf as u64;
                    flags[regmap::ZF as usize] = zf as u64;
                    flags[regmap::SF as usize] = sf as u64;
                    flags[regmap::OF as usize] = of as u64;
                    assert_eq!(
                        eval_recorded_condition(&rec, condition, &flags) == 1,
                        jcc_reference(cc, cf, pf, zf, sf, of),
                        "{bytes:02x?} cf={cf} pf={pf} zf={zf} sf={sf} of={of}"
                    );
                }
            }
        }
    }

    #[test]
    fn near_jmp_relative_forms_jump_to_the_operand_size_target() {
        // (mode, bytes, address, target)
        for (mode, bytes, address, target) in [
            (REAL16, &[0xeb, 0x10][..], 0x1000, 0x1012),
            (REAL16, &[0xe9, 0x10, 0x00], 0x1000, 0x1013),
            (REAL16, &[0x66, 0xe9, 0x10, 0, 0, 0], 0x1000, 0x1016),
            (PROT32, &[0xeb, 0x10], 0x1000, 0x1012),
            (PROT32, &[0xe9, 0x10, 0, 0, 0], 0x1000, 0x1015),
            (PROT32, &[0x66, 0xeb, 0x10], 0x1234_0000, 0x0013),
            (PROT32, &[0x66, 0xe9, 0x10, 0x00], 0x1234_0000, 0x0014),
            (LONG64, &[0xeb, 0xf0], 0x7fff_0000_1000, 0x7fff_0000_0ff2),
            (
                LONG64,
                &[0xe9, 0x10, 0, 0, 0],
                0x7fff_0000_1000,
                0x7fff_0000_1015,
            ),
        ] {
            let (name, control, rec) = lift_control_at_in_mode(bytes, address, mode);
            assert_eq!(name, "JMP", "{bytes:02x?}");
            assert!(
                rec.actions.is_empty()
                    || !rec.actions.iter().any(|action| matches!(
                        action,
                        SemanticAction::WriteReg { .. }
                            | SemanticAction::Store { .. }
                            | SemanticAction::Load { .. }
                    ))
            );
            assert_eq!(control.kind(), ControlTransferKind::Jump, "{bytes:02x?}");
            let successors = control.edges().unwrap().successors();
            assert_eq!(successors.len(), 1, "{bytes:02x?}");
            assert!(
                matches!(
                    successors[0].destination(),
                    ControlDestination::Target(architectura_core::ControlTarget::Direct(t)) if *t == target
                ),
                "{bytes:02x?}: {control:?}"
            );
        }
    }

    #[test]
    fn near_jmp_rm_forms_jump_to_the_zero_extended_operand() {
        // (mode, bytes, register source bits or None for memory, load bits, target bits)
        for (mode, bytes, source, load, target_bits) in [
            (REAL16, &[0xff, 0xe0][..], Some(16), None, 16),
            // 66 FF E0 (jmp eax) in 16-bit code: the full EIP.
            (REAL16, &[0x66, 0xff, 0xe0], Some(32), None, 32),
            (PROT32, &[0xff, 0xe0], Some(32), None, 32),
            // 66 FF E0 (jmp ax) in 32-bit mode: EIP = zext(AX).
            (PROT32, &[0x66, 0xff, 0xe0], Some(16), None, 32),
            (PROT32, &[0xff, 0x20], None, Some(32), 32),
            (PROT32, &[0x66, 0xff, 0x20], None, Some(16), 32),
            (LONG64, &[0xff, 0xe0], Some(64), None, 64),
            (LONG64, &[0xff, 0x20], None, Some(64), 64),
        ] {
            let (name, control, rec) = lift_control_at_in_mode(bytes, 0x1000, mode);
            assert_eq!(name, "JMP", "{bytes:02x?}");
            assert_eq!(control.kind(), ControlTransferKind::Jump, "{bytes:02x?}");
            let successors = control.edges().unwrap().successors();
            let ControlDestination::Target(architectura_core::ControlTarget::Indirect(target)) =
                successors[0].destination()
            else {
                panic!("JMP r/m transfers indirectly: {control:?}")
            };
            assert_eq!(value_width(&rec, target), target_bits, "{bytes:02x?}");
            if let Some(bits) = source {
                assert!(
                    rec.actions
                        .iter()
                        .all(|action| !matches!(action, SemanticAction::Load { .. })),
                    "{bytes:02x?}"
                );
                let reads_ax = |value: &ValueRef| matches!(value, ValueRef::Reg(reg) if reg.id.cid == regmap::RAX);
                assert!(
                    reads_ax(target)
                        || rec.actions.iter().any(|action| matches!(
                            action,
                            SemanticAction::Convert { a: ValueRef::Reg(reg), .. }
                                if reg.id.cid == regmap::RAX && reg.bits == bits
                        )),
                    "{bytes:02x?}: {:?}",
                    rec.actions
                );
            }
            if let Some(bits) = load {
                assert!(
                    rec.actions.iter().any(|action| matches!(
                        action,
                        SemanticAction::Load { request, .. } if request.data_width_bits == bits
                    )),
                    "{bytes:02x?}: {:?}",
                    rec.actions
                );
            }
        }
    }

    #[test]
    fn decoder_distinguishes_legacy_merge_from_vex_zero_upper() {
        let decoder = IcedX86Decoder;
        let legacy = decoder
            .decode(&[0x0f, 0x58, 0xc1], 0x1000, &decode_context(LONG64))
            .unwrap()
            .instruction;
        let vex = decoder
            .decode(&[0xc5, 0xf0, 0x58, 0xc2], 0x2000, &decode_context(LONG64))
            .unwrap()
            .instruction;
        assert_eq!(legacy.register_write_policy(0), RegisterWritePolicy::Merge);
        assert_eq!(vex.register_write_policy(0), RegisterWritePolicy::ZeroUpper);
    }

    fn segment_write(recording: &ActionRecorder, segment: u32) -> bool {
        recording.actions.iter().any(|action| {
            matches!(
                action,
                SemanticAction::WriteReg { reg, .. }
                    if reg.id.role == architectura_core::RegisterRole::System
                        && reg.id.cid == regmap::SEG_BASE + segment
                        && reg.bits == 16
            )
        })
    }

    fn stack_pointer_delta(recording: &ActionRecorder, op: BinOp) -> Option<(u64, u16)> {
        recording.actions.iter().find_map(|action| match action {
            SemanticAction::BinOp {
                op: found,
                a: ValueRef::Reg(reg),
                b: ValueRef::Imm { value, .. },
                bits,
                ..
            } if *found == op && reg.id.cid == regmap::RSP => Some((*value, *bits)),
            _ => None,
        })
    }

    fn intrinsic_position(recording: &ActionRecorder, identity: &str) -> Option<usize> {
        recording.actions.iter().position(|action| {
            matches!(
                action,
                SemanticAction::Intrinsic { descriptor, .. }
                    | SemanticAction::IntrinsicMulti { descriptor, .. }
                    if descriptor.identity.name == identity
            )
        })
    }

    #[test]
    fn segment_push_slot_is_the_operand_size_and_the_selector_is_16_bits() {
        // (bytes, mode, slot bits, segment index, stack-pointer width)
        for (bytes, mode, slot, segment, sp_bits) in [
            (&[0x06][..], PROT32, 32_u16, 0, 32),   // PUSH ES (Pushd_ES)
            (&[0x66, 0x06][..], PROT32, 16, 0, 32), // Pushw_ES
            (&[0x0e][..], PROT32, 32, 1, 32),       // PUSH CS
            (&[0x16][..], PROT32, 32, 2, 32),       // PUSH SS
            (&[0x1e][..], REAL16, 16, 3, 16),       // PUSH DS in real mode
            (&[0x66, 0x1e][..], REAL16, 32, 3, 16), // Pushd_DS in real mode
            (&[0x0f, 0xa8][..], PROT32, 32, 5, 32), // PUSH GS
            (&[0x0f, 0xa0][..], LONG64, 64, 4, 64), // Pushq_FS
            (&[0x66, 0x0f, 0xa0][..], LONG64, 16, 4, 64), // Pushw_FS
        ] {
            let (name, rec) = lift_bytes_in_mode(bytes, mode);
            assert_eq!(name, "PUSH_SREG", "{bytes:02x?}");
            let stores: Vec<_> = rec
                .actions
                .iter()
                .filter_map(|action| match action {
                    SemanticAction::Store { value, request, .. } => {
                        Some((value.clone(), request.data_width_bits))
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(stores.len(), 1, "{bytes:02x?}: one selector store");
            if slot == 64 {
                // A 64-bit slot is the zero-extended selector.
                assert_eq!(stores[0].1, 64, "{bytes:02x?}");
            } else {
                // Otherwise the selector itself is stored at the slot's low end.
                assert!(
                    matches!(
                        &stores[0],
                        (ValueRef::Reg(reg), 16)
                            if reg.id.cid == regmap::SEG_BASE + segment && reg.bits == 16
                    ),
                    "{bytes:02x?}: {stores:?}"
                );
            }
            assert_eq!(
                stack_pointer_delta(&rec, BinOp::Sub),
                Some((u64::from(slot) / 8, sp_bits)),
                "{bytes:02x?}: SP moves by the slot"
            );
            let conditional: Vec<_> = rec
                .actions
                .iter()
                .filter_map(|action| match action {
                    SemanticAction::StoreCond { request, .. } => Some(request.data_width_bits),
                    _ => None,
                })
                .collect();
            let choices = rec
                .actions
                .iter()
                .filter(|action| matches!(action, SemanticAction::Choice { .. }))
                .count();
            if slot == 32 {
                // The upper two slot bytes: zero-filled or left unmodified, as
                // the machine's declared implementation-defined policy.
                assert_eq!(conditional, vec![16], "{bytes:02x?}");
                assert_eq!(choices, 1, "{bytes:02x?}");
            } else {
                assert!(conditional.is_empty(), "{bytes:02x?}");
                assert_eq!(choices, 0, "{bytes:02x?}");
            }
        }
    }

    #[test]
    fn segment_pop_loads_the_slot_and_crosses_the_descriptor_load_boundary() {
        let decoder = IcedX86Decoder;
        // (bytes, mode, slot bits, segment index, stack-pointer width)
        for (bytes, mode, slot, segment, sp_bits) in [
            (&[0x1f][..], PROT32, 32, 3, 32),             // POP DS (Popd_DS)
            (&[0x66, 0x1f][..], PROT32, 16, 3, 32),       // Popw_DS
            (&[0x07][..], PROT32, 32, 0, 32),             // POP ES
            (&[0x17][..], PROT32, 32, 2, 32),             // POP SS
            (&[0x0f, 0xa9][..], PROT32, 32, 5, 32),       // POP GS
            (&[0x1f][..], REAL16, 16, 3, 16),             // POP DS in real mode
            (&[0x0f, 0xa1][..], LONG64, 64, 4, 64),       // Popq_FS
            (&[0x66, 0x0f, 0xa1][..], LONG64, 16, 4, 64), // Popw_FS
        ] {
            let (name, rec) = lift_bytes_in_mode(bytes, mode);
            assert_eq!(name, "POP_SREG", "{bytes:02x?}");
            assert!(rec.actions.iter().any(|action| matches!(
                action,
                SemanticAction::Load { request, .. } if request.data_width_bits == slot
            )));
            assert_eq!(
                stack_pointer_delta(&rec, BinOp::Add),
                Some((u64::from(slot) / 8, sp_bits)),
                "{bytes:02x?}"
            );
            assert!(segment_write(&rec, segment), "{bytes:02x?}: selector write");
            let boundary = intrinsic_position(&rec, "x86.load_segment_descriptor")
                .expect("descriptor load is an opaque boundary");
            let first_write = rec
                .actions
                .iter()
                .position(|action| matches!(action, SemanticAction::WriteReg { .. }))
                .unwrap();
            assert!(
                boundary < first_write,
                "{bytes:02x?}: a descriptor-load fault must precede every write"
            );
        }

        // A GPR POP keeps the general-purpose row.
        let insn = decoder
            .decode(&[0x58], 0x1000, &decode_context(LONG64))
            .expect("POP RAX decodes")
            .instruction;
        let index = sem_index(insn.instruction()).expect("POP RAX resolves");
        assert_eq!(lookup(X86_SEMANTICS, index).unwrap().mnemonic, "POP");
    }

    #[test]
    fn far_pointer_loads_write_offset_and_segment_selector() {
        // (bytes, mode, row, destination bits, segment index)
        for (bytes, mode, row, bits, segment) in [
            (&[0xc5, 0x08][..], PROT32, "LDS", 32, 3),
            (&[0x66, 0xc5, 0x08][..], PROT32, "LDS", 16, 3),
            (&[0xc4, 0x08][..], PROT32, "LES", 32, 0),
            (&[0x66, 0xc4, 0x08][..], REAL16, "LES", 32, 0),
            (&[0x0f, 0xb5, 0x08][..], PROT32, "LGS", 32, 5),
            (&[0x66, 0x0f, 0xb5, 0x08][..], PROT32, "LGS", 16, 5),
            (&[0x48, 0x0f, 0xb5, 0x08][..], LONG64, "LGS", 64, 5),
        ] {
            let (name, rec) = lift_bytes_in_mode(bytes, mode);
            assert_eq!(name, row, "{bytes:02x?}");
            assert!(intrinsic_position(&rec, "x86.load_far_pointer").is_some());
            // A 16-bit offset merges into the GPR; a 32-bit one is written
            // zero-extended into the 64-bit parent, like every 32-bit GPR write.
            let written = if bits == 16 { 16 } else { 64 };
            assert!(rec.actions.iter().any(|action| matches!(
                action,
                SemanticAction::WriteReg { reg, .. }
                    if reg.id.cid == regmap::RCX
                        && reg.id.role == architectura_core::RegisterRole::Physical
                        && reg.bits == written
            )));
            assert_eq!(
                bits == 32,
                rec.actions
                    .iter()
                    .any(|action| matches!(action, SemanticAction::Convert { to_bits: 64, .. })),
                "{bytes:02x?}: only a 32-bit offset is zero-extended"
            );
            assert!(segment_write(&rec, segment), "{bytes:02x?}");
        }
    }

    #[test]
    fn arpl_adjusts_only_the_16_bit_selector_and_zf() {
        // `63 C8` in 32-bit mode is iced's `Arpl_r32m16_r32` (`arpl eax, ecx`);
        // ARPL still reads and writes only AX/CX. ARPL is not recognized in
        // real-address mode, so REAL16 decodes it as #UD.
        assert_eq!(assert_undefined_opcode(&[0x63, 0xc8], REAL16), 2);
        for (bytes, mode) in [
            (&[0x63, 0xc8][..], PROT32),
            (&[0x66, 0x63, 0xc8][..], PROT32),
        ] {
            let (name, rec) = lift_bytes_in_mode(bytes, mode);
            assert_eq!(name, "ARPL", "{bytes:02x?}");
            let writes: Vec<_> = rec
                .actions
                .iter()
                .filter_map(|action| match action {
                    SemanticAction::WriteReg { reg, .. } => {
                        Some((reg.id.role, reg.id.cid, reg.bits))
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(
                writes,
                vec![
                    (architectura_core::RegisterRole::Physical, regmap::RAX, 16),
                    (architectura_core::RegisterRole::Flag, regmap::ZF, 1),
                ],
                "{bytes:02x?}"
            );
            assert!(rec.actions.iter().any(|action| matches!(
                action,
                SemanticAction::Compare {
                    op: architectura_core::CmpOp::ULt,
                    ..
                }
            )));
        }
        for bytes in [&[0x63, 0x08][..], &[0x66, 0x63, 0x08][..]] {
            let (name, rec) = lift_bytes_in_mode(bytes, PROT32);
            assert_eq!(name, "ARPL");
            assert!(rec.actions.iter().any(|action| matches!(
                action,
                SemanticAction::Load { request, .. } if request.data_width_bits == 16
            )));
            assert!(rec.actions.iter().any(|action| matches!(
                action,
                SemanticAction::Store { request, .. } if request.data_width_bits == 16
            )));
            assert!(!rec.actions.iter().any(|action| matches!(
                action,
                SemanticAction::Store { request, .. } if request.data_width_bits != 16
            )));
        }
    }

    #[test]
    fn bound_compares_signed_and_faults_with_br() {
        // (bytes, mode, bounds-pair bits): `66` toggles the operand size.
        for (bytes, mode, bounds_bits) in [
            (&[0x62, 0x08][..], PROT32, 64),
            (&[0x66, 0x62, 0x08][..], PROT32, 32),
            (&[0x62, 0x08][..], REAL16, 32),
            (&[0x66, 0x62, 0x08][..], REAL16, 64),
        ] {
            {
                let (name, control, rec) = lift_control_bytes_in_mode(bytes, mode);
                assert_eq!(name, "BOUND");
                assert_eq!(control.kind(), ControlTransferKind::ConditionalTrap);
                assert_vector_payload(&control, 5, TrapImmediateSource::Implicit);
                let trap = control
                    .edges()
                    .unwrap()
                    .successors()
                    .iter()
                    .find_map(|successor| match successor.destination() {
                        ControlDestination::Trap(trap) => Some(*trap),
                        _ => None,
                    })
                    .unwrap();
                assert_eq!(trap.kind().name, "#BR");
                assert_eq!(
                    trap.kind().trigger,
                    architectura_core::FaultTrigger::BoundRange
                );
                assert_eq!(trap.kind().class, architectura_core::FaultClass::Fault);
                assert!(rec.actions.iter().any(|action| matches!(
                    action,
                    SemanticAction::Load { request, .. } if request.data_width_bits == bounds_bits
                )));
                for op in [architectura_core::CmpOp::SLt, architectura_core::CmpOp::SGt] {
                    assert!(rec.actions.iter().any(|action| matches!(
                        action,
                        SemanticAction::Compare { op: found, .. } if *found == op
                    )));
                }
                assert!(rec.actions.iter().any(|action| matches!(
                    action,
                    SemanticAction::WriteRegCond { reg, value: ValueRef::Imm { value: 0, .. }, .. }
                        if reg.id.cid == regmap::BNDSTATUS
                )));
                assert!(!rec
                    .actions
                    .iter()
                    .any(|action| matches!(action, SemanticAction::WriteReg { .. })));
            }
        }
    }

    /// Every AMD XOP encoding (bar LWP, a separate system profile) and every
    /// VEX VPERMIL2PS/PD encoding resolves to an admitted exact route.
    #[test]
    fn xop_and_vpermil2_encodings_resolve_to_admitted_routes() {
        use iced_x86::{Code, EncodingKind, Mnemonic};
        let mut checked = 0;
        for code in Code::values() {
            let permil2 = matches!(code.mnemonic(), Mnemonic::Vpermil2ps | Mnemonic::Vpermil2pd);
            let lwp = matches!(
                code.mnemonic(),
                Mnemonic::Llwpcb | Mnemonic::Slwpcb | Mnemonic::Lwpins | Mnemonic::Lwpval
            );
            if !(permil2 || code.encoding() == EncodingKind::XOP) || lwp {
                continue;
            }
            let index = crate::x86::decode::sem_index_for_code(code)
                .unwrap_or_else(|| panic!("{code:?} has no semantic row"));
            assert!(
                crate::x86::decode::unmodelled_encoding_reason(code).is_none(),
                "{code:?}"
            );
            let entry = lookup(X86_SEMANTICS, index).expect("valid index");
            let fidelity = crate::x86::coverage::audited_fidelity_for_form(entry, true);
            assert!(
                crate::x86::coverage::admitted_for_lift(fidelity),
                "{code:?} -> {}: {fidelity:?}",
                entry.mnemonic
            );
            assert!(
                crate::x86::programs::program_for(entry.mnemonic).is_some(),
                "{code:?}"
            );
            if entry.mnemonic.starts_with('V') {
                checked += 1;
            }
        }
        // The vector encodings; the remaining XOP forms are TBM.
        assert_eq!(checked, 83);
    }

    /// Every Knights Corner encoding (MVEX and the KNC VEX map) resolves to its
    /// own `KNC_` row with a generated program and an admitted claim, except
    /// the opcodes no public source defines, which are refused as reserved
    /// encodings.
    #[test]
    fn knc_encodings_resolve_to_admitted_knc_routes() {
        use iced_x86::{Code, CpuidFeature, EncodingKind, Mnemonic};
        let (mut modeled, mut undocumented) = (0, 0);
        for code in Code::values() {
            if code.encoding() != EncodingKind::MVEX
                && !code.cpuid_features().contains(&CpuidFeature::KNC)
            {
                continue;
            }
            if code.mnemonic() == Mnemonic::Undoc {
                assert_eq!(
                    crate::x86::decode::unmodelled_encoding_reason(code),
                    Some("undocumented_reserved_encoding"),
                    "{code:?}"
                );
                undocumented += 1;
                continue;
            }
            assert!(
                crate::x86::decode::unmodelled_encoding_reason(code).is_none(),
                "{code:?}"
            );
            let index = crate::x86::decode::sem_index_for_code(code)
                .unwrap_or_else(|| panic!("{code:?} has no semantic row"));
            let entry = lookup(X86_SEMANTICS, index).expect("valid index");
            assert!(
                entry.mnemonic.starts_with("KNC_"),
                "{code:?} -> {}",
                entry.mnemonic
            );
            assert!(programs::program_for(entry.mnemonic).is_some(), "{code:?}");
            let fidelity = coverage::audited_fidelity_for_form(entry, true);
            assert!(
                coverage::admitted_for_lift(fidelity),
                "{code:?} -> {}: {fidelity:?}",
                entry.mnemonic
            );
            modeled += 1;
        }
        assert_eq!((modeled, undocumented), (217, 38));
    }

    /// Every documented KNC encoding lifts through its checked program in a
    /// register realization and in a memory realization (where it has one):
    /// the lift-time verifier must accept each program for real decoded
    /// operands, not only at `archsemc` time.
    #[test]
    fn every_knc_encoding_lifts_under_the_knc_decoder() {
        use crate::x86::decode::IcedX86DecoderWithOptions;
        use iced_x86::{
            Code, CpuidFeature, Encoder, EncodingKind, Instruction, MemoryOperand, Mnemonic,
            MvexRegMemConv, OpCodeOperandKind as K, Register,
        };
        let mut lifted = std::collections::BTreeSet::new();
        let mut failures = Vec::new();
        for code in Code::values() {
            let mvex = code.encoding() == EncodingKind::MVEX;
            if (!mvex && !code.cpuid_features().contains(&CpuidFeature::KNC))
                || code.mnemonic() == Mnemonic::Undoc
            {
                continue;
            }
            let op_code = code.op_code();
            let kinds: Vec<K> = (0..op_code.op_count())
                .map(|i| op_code.op_kind(i))
                .collect();
            for memory in [false, true] {
                let mut operands = Vec::new();
                let mut vsib = false;
                let mut used_memory = false;
                for (index, kind) in kinds.iter().enumerate() {
                    let register = match kind {
                        K::zmm_reg | K::zmm_vvvv | K::zmm_rm => {
                            Some(Register::ZMM1 as u32 + index as u32)
                        }
                        K::k_reg | K::k_rm | K::k_vvvv => Some(Register::K1 as u32 + index as u32),
                        K::r32_reg | K::r32_rm | K::r32_vvvv => {
                            Some(Register::ECX as u32 + index as u32)
                        }
                        K::r64_reg | K::r64_rm | K::r64_vvvv => {
                            Some(Register::RCX as u32 + index as u32)
                        }
                        K::zmm_or_mem if !memory => Some(Register::ZMM1 as u32 + index as u32),
                        _ => None,
                    };
                    if let Some(register) = register {
                        operands.push(Some(
                            iced_x86::Register::values().nth(register as usize).unwrap(),
                        ));
                    } else if matches!(kind, K::zmm_or_mem | K::mem) {
                        used_memory = true;
                        operands.push(None);
                    } else if matches!(kind, K::mem_vsib32z) {
                        used_memory = true;
                        vsib = true;
                        operands.push(None);
                    } else if matches!(kind, K::imm8) {
                        operands.push(Some(Register::None));
                    } else {
                        operands.clear();
                        break;
                    }
                }
                if operands.len() != kinds.len() || (memory && !used_memory) {
                    continue;
                }
                let mem = if vsib {
                    MemoryOperand::with_base_index_scale(Register::RAX, Register::ZMM7, 4)
                } else {
                    MemoryOperand::with_base(Register::RAX)
                };
                let mut instruction = Instruction::default();
                instruction.set_code(code);
                for (index, operand) in operands.iter().enumerate() {
                    let index = index as u32;
                    match operand {
                        Some(Register::None) => {
                            instruction.set_op_kind(index, iced_x86::OpKind::Immediate8);
                            instruction.set_immediate8(1);
                        }
                        Some(register) => {
                            instruction.set_op_kind(index, iced_x86::OpKind::Register);
                            instruction.set_op_register(index, *register);
                        }
                        None => {
                            instruction.set_op_kind(index, iced_x86::OpKind::Memory);
                            instruction.set_memory_base(mem.base);
                            instruction.set_memory_index(mem.index);
                            instruction.set_memory_index_scale(mem.scale);
                        }
                    }
                }
                if op_code.require_op_mask_register() || vsib {
                    instruction.set_op_mask(Register::K2);
                }
                if mvex && !memory {
                    instruction.set_mvex_reg_mem_conv(MvexRegMemConv::RegSwizzleNone);
                } else if mvex {
                    instruction.set_mvex_reg_mem_conv(MvexRegMemConv::MemConvNone);
                }
                let mut encoder = Encoder::new(64);
                if encoder.encode(&instruction, 0x1000).is_err() {
                    continue;
                }
                let bytes = encoder.take_buffer();
                let Ok(outcome) =
                    IcedX86DecoderWithOptions::KNC.decode(&bytes, 0x1000, &decode_context(LONG64))
                else {
                    continue;
                };
                let insn = outcome.instruction;
                if insn.instruction().code() != code {
                    continue;
                }
                let entry = lookup(X86_SEMANTICS, sem_index(insn.instruction()).unwrap()).unwrap();
                let mut rec = ActionRecorder::new();
                let mut state = NoState;
                let mut ctx = LiftCtx {
                    emitter: &mut rec,
                    arch: &X86_MANIFEST,
                    mode: LONG64,
                    profile: profile_of(LONG64).unwrap(),
                    insn_va: insn.address(),
                    next_va: insn.next_address(),
                    image: None,
                    binary_mode: BinaryMode::Image,
                    arch_state: &mut state,
                };
                match crate::x86::lift(&mut ctx, &insn, entry) {
                    Ok(_) => {
                        lifted.insert(code as u32);
                    }
                    Err(error) => failures.push(format!("{code:?} memory={memory}: {error}")),
                }
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
        assert!(
            lifted.len() >= 200,
            "only {} KNC encodings lifted",
            lifted.len()
        );
    }

    /// An MVEX register swizzle reaches the program through `InsnView::mvex`:
    /// `vpaddd zmm1, zmm2, zmm3 {cdab}` lifts, and the KNC personality is the
    /// only decoder that sees the encoding.
    #[test]
    fn mvex_swizzle_is_exposed_and_lifts_under_the_knc_decoder() {
        use crate::x86::decode::IcedX86DecoderWithOptions;
        use iced_x86::{Code, Encoder, Instruction, MvexRegMemConv, Register};
        let mut instruction = Instruction::with3(
            Code::MVEX_Vpaddd_zmm_k1_zmm_zmmmt,
            Register::ZMM1,
            Register::ZMM2,
            Register::ZMM3,
        )
        .unwrap();
        instruction.set_mvex_reg_mem_conv(MvexRegMemConv::RegSwizzleCdab);
        let mut encoder = Encoder::new(64);
        encoder.encode(&instruction, 0x1000).unwrap();
        let bytes = encoder.take_buffer();
        let insn = IcedX86DecoderWithOptions::KNC
            .decode(&bytes, 0x1000, &decode_context(LONG64))
            .expect("decodes under KNC")
            .instruction;
        assert_eq!(
            insn.mvex().and_then(|mvex| mvex.transform),
            Some(architectura_core::MvexTransform::SwizzleCdab)
        );
        let entry = lookup(X86_SEMANTICS, sem_index(insn.instruction()).unwrap()).unwrap();
        assert_eq!(entry.mnemonic, "KNC_VPADDD");
        let mut rec = ActionRecorder::new();
        let mut state = NoState;
        let mut ctx = LiftCtx {
            emitter: &mut rec,
            arch: &X86_MANIFEST,
            mode: LONG64,
            profile: profile_of(LONG64).unwrap(),
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };
        crate::x86::lift(&mut ctx, &insn, entry).expect("KNC_VPADDD lifts");
        // The default decoder does not decode MVEX as VPADDD.
        let default = IcedX86Decoder.decode(&bytes, 0x1000, &decode_context(LONG64));
        assert!(default.map_or(true, |outcome| {
            sem_index(outcome.instruction.instruction())
                .and_then(|index| lookup(X86_SEMANTICS, index))
                .is_none_or(|entry| entry.mnemonic != "KNC_VPADDD")
        }));
    }

    #[test]
    fn xop_vector_writes_zero_upper_destination_in_protected_and_long_mode() {
        for (bytes, mnemonic, writes_mxcsr) in [
            // VPCMOV xmm0, xmm1, xmm2, xmm3
            (&[0x8f, 0xe8, 0x70, 0xa2, 0xc2, 0x30][..], "VPCMOV", false),
            // VFRCZPS xmm0, xmm1
            (&[0x8f, 0xe9, 0x78, 0x80, 0xc1][..], "VFRCZPS", true),
            // VPERMIL2PS xmm0, xmm1, xmm2, xmm3, 2
            (
                &[0xc4, 0xe3, 0x71, 0x48, 0xc2, 0x32][..],
                "VPERMIL2PS",
                false,
            ),
        ] {
            for mode in [PROT32, LONG64] {
                let (name, rec) = lift_bytes_in_mode(bytes, mode);
                assert_eq!(name, mnemonic);
                assert!(
                    rec.actions.iter().any(|action| matches!(
                        action,
                        SemanticAction::WriteReg { reg, policy: RegisterWritePolicy::ZeroUpper, .. }
                            if reg.id.cid == regmap::VEC_BASE && reg.bits == 128
                    )),
                    "{mnemonic} writes xmm0 and clears the YMM upper half"
                );
                let mxcsr = rec.actions.iter().any(|action| {
                    matches!(
                        action,
                        SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::MXCSR
                    )
                });
                assert_eq!(mxcsr, writes_mxcsr, "{mnemonic} MXCSR status");
            }
        }
    }

    #[test]
    fn vex_evex_and_xop_are_invalid_in_real_address_mode() {
        let decoder = IcedX86Decoder;
        for bytes in [
            &[0xc5, 0xf8, 0x77][..],               // VZEROUPPER (VEX)
            &[0xc5, 0xf9, 0xf7, 0xca],             // VMASKMOVDQU (VEX)
            &[0x62, 0xf1, 0x7c, 0x48, 0x58, 0xc1], // VADDPS zmm (EVEX)
            &[0x8f, 0xe9, 0x78, 0x01, 0xc8],       // BLCFILL (XOP)
        ] {
            assert_undefined_opcode(bytes, REAL16);
            assert!(
                decoder
                    .decode(bytes, 0x1000, &decode_context(PROT32))
                    .is_ok(),
                "{bytes:02x?} is valid in 32-bit mode"
            );
        }
        // The legacy bytes those prefixes overlay still decode in real mode.
        assert!(decoder
            .decode(&[0xc5, 0x08], 0x1000, &decode_context(REAL16))
            .is_ok());
    }

    #[test]
    fn maskmov_implicit_destination_follows_address_size_and_segment() {
        use architectura_core::{OperandView, Segment};
        let decoder = IcedX86Decoder;
        // (bytes, mode, base cid bits, segment, stored bytes)
        for (bytes, mode, base_bits, segment, lanes) in [
            (&[0x0f, 0xf7, 0xca][..], PROT32, 32, Segment::Ds, 8),
            (&[0x67, 0x0f, 0xf7, 0xca][..], PROT32, 16, Segment::Ds, 8),
            (&[0x26, 0x0f, 0xf7, 0xca][..], PROT32, 32, Segment::Es, 8),
            (&[0x0f, 0xf7, 0xca][..], REAL16, 16, Segment::Ds, 8),
            (&[0x0f, 0xf7, 0xca][..], LONG64, 64, Segment::Ds, 8),
            (&[0x66, 0x0f, 0xf7, 0xca][..], PROT32, 32, Segment::Ds, 16),
            (
                &[0x67, 0x66, 0x0f, 0xf7, 0xca][..],
                PROT32,
                16,
                Segment::Ds,
                16,
            ),
            (&[0xc5, 0xf9, 0xf7, 0xca][..], PROT32, 32, Segment::Ds, 16),
        ] {
            let insn = decoder
                .decode(bytes, 0x1000, &decode_context(mode))
                .expect("MASKMOV decodes")
                .instruction;
            assert_eq!(insn.operand_count(), 3, "{bytes:02x?}");
            let OperandView::Memory(memory) = insn.operand(0) else {
                panic!("{bytes:02x?}: implicit destination is memory");
            };
            let base = memory.base.expect("rDI base");
            assert_eq!(base.id.cid, regmap::RDI, "{bytes:02x?}");
            assert_eq!(base.bits, base_bits, "{bytes:02x?}");
            assert_eq!(memory.segment, Some(segment), "{bytes:02x?}");

            let (_, rec) = lift_bytes_in_mode(bytes, mode);
            assert_eq!(
                rec.actions
                    .iter()
                    .filter(|action| matches!(
                        action,
                        SemanticAction::StoreCond { request, .. } if request.data_width_bits == 8
                    ))
                    .count(),
                lanes,
                "{bytes:02x?}"
            );
        }
    }

    #[test]
    fn mmx_integer_paths_use_physical_x87_aliases_and_explicit_state() {
        use architectura_core::RegisterRole;
        // MOVQ from/to GPR, packed operations, register-count and immediate
        // shifts, MMX register moves and 32-bit zero-extending MOVD.
        for bytes in [
            &[0x48, 0x0f, 0x6e, 0xc1][..],
            &[0x48, 0x0f, 0x7e, 0xc0],
            &[0x0f, 0xfd, 0xc1],
            &[0x0f, 0xf8, 0xc1],
            &[0x0f, 0xd5, 0xc1],
            &[0x0f, 0xef, 0xc1],
            &[0x0f, 0xdb, 0xc1],
            &[0x0f, 0xeb, 0xc1],
            &[0x0f, 0x73, 0xf0, 13],
            &[0x0f, 0xf3, 0xc1],
            &[0x0f, 0x63, 0xc1],
            &[0x0f, 0x60, 0xc1],
            &[0x0f, 0x6f, 0xc1],
            &[0x0f, 0x6e, 0xc1],
            &[0x0f, 0x7e, 0xc0],
        ] {
            let (_, r) = lift_bytes(bytes);
            let writes: Vec<_> = r
                .actions
                .iter()
                .filter_map(|a| match a {
                    SemanticAction::WriteReg { reg, .. } => Some(*reg),
                    _ => None,
                })
                .collect();
            assert!(writes
                .iter()
                .any(|r| r.id.cid == regmap::FPTW && r.bits == 16));
            assert!(writes
                .iter()
                .any(|r| r.id.cid == regmap::X87_TOP && r.bits == 3));
            // FSW[13:11] mirrors the reset TOP.
            assert!(writes
                .iter()
                .any(|r| r.id.cid == regmap::FPSW && r.bits == 16));
            assert!(writes.iter().all(|r| r.id.role != RegisterRole::Flag));
            assert!(!writes.iter().any(|r| regmap::is_mmx(*r)));
            if bytes[1] != 0x7e && !(bytes[0] == 0x48 && bytes[2] == 0x7e) {
                assert!(
                    writes
                        .iter()
                        .any(|r| r.id.cid == regmap::ST_BASE && r.bits == 80),
                    "{bytes:x?}"
                );
            }
        }
        // EMMS empties the tag word and resets TOP (mirrored into FSW[13:11])
        // while preserving data registers.
        for mode in [REAL16, PROT32, LONG64] {
            let (_, r) = lift_bytes_in_mode(&[0x0f, 0x77], mode);
            let writes: Vec<_> = r
                .actions
                .iter()
                .filter_map(|a| match a {
                    SemanticAction::WriteReg { reg, .. } => Some(*reg),
                    _ => None,
                })
                .collect();
            assert_eq!(
                writes,
                vec![
                    architectura_core::RegisterDesc::physical(regmap::FPTW, regmap::ARCH, 16),
                    architectura_core::RegisterDesc::physical(regmap::X87_TOP, regmap::ARCH, 3),
                    architectura_core::RegisterDesc::physical(regmap::FPSW, regmap::ARCH, 16)
                ]
            );
        }
    }

    /// MMn is Rn[63:0] of the one 80-bit x87 variable the write path and the
    /// x87 forms use. The manifest declares no x87 bank, so a 64-bit
    /// descriptor of `ST_BASE + n` would be an independent, never-written
    /// cell: `movd [rax], mm7` once read zeros through it.
    #[test]
    fn native_mmx_reads_see_the_80_bit_x87_register() {
        use architectura_core::RegisterDesc;
        let reads = |r: &ActionRecorder, n: u32, bits: u16| {
            let needle = format!(
                "{:?}",
                ValueRef::Reg(RegisterDesc::physical(
                    regmap::ST_BASE + n,
                    regmap::ARCH,
                    bits
                ))
            );
            format!("{:?}", r.actions).contains(&needle)
        };
        for (bytes, register) in [
            (&[0x0f, 0x7e, 0x38][..], 7),   // movd [rax], mm7
            (&[0x48, 0x0f, 0x7e, 0xc0], 0), // movq rax, mm0
            (&[0x0f, 0x7f, 0x08], 1),       // movq [rax], mm1
            (&[0x0f, 0xfd, 0xc1], 1),       // paddw mm0, mm1
            (&[0x0f, 0xef, 0xc1], 0),       // pxor mm0, mm1 (destination read)
            (&[0x0f, 0x73, 0xf0, 13], 0),   // psllq mm0, 13
        ] {
            let (_, r) = lift_bytes(bytes);
            assert!(
                reads(&r, register, 80),
                "{bytes:x?}: mm{register} not read at 80 bits"
            );
            assert!(
                (0..8).all(|n| !reads(&r, n, 64)),
                "{bytes:x?}: reads a 64-bit x87 cell"
            );
        }
    }

    /// The providers that touch x87 state — `mmx` (EMMS and the MMX forms)
    /// and the generated FXRSTOR/FXRSTOR64 routes
    /// (`semantics/x86/x87_state_image.asem`) — write `X87_TOP` at 3 bits, the
    /// width of FSW's TOP field (13:11).
    ///
    /// The authored x87 arithmetic programs (`semantics/x86/x87_*.asem`,
    /// `programs.rs`) still read and write TOP at 8 bits; that is a separate,
    /// tracked inconsistency.
    #[test]
    fn native_x87_state_providers_access_top_at_three_bits() {
        let top_writes = |r: &ActionRecorder| -> Vec<u16> {
            r.actions
                .iter()
                .filter_map(|a| match a {
                    SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::X87_TOP => {
                        Some(reg.bits)
                    }
                    _ => None,
                })
                .collect()
        };
        // Lifted through the recorder: EMMS in every mode, MMX forms (each
        // resets TOP), and FXRSTOR/FXRSTOR64 (which restore it).
        let mut runs = Vec::new();
        for mode in [REAL16, PROT32, LONG64] {
            runs.push(("EMMS", lift_bytes_in_mode(&[0x0f, 0x77], mode).1));
        }
        for bytes in [
            &[0x48, 0x0f, 0x6e, 0xc1][..],
            &[0x0f, 0xfd, 0xc1],
            &[0x0f, 0x6f, 0xc1],
            &[0x0f, 0x73, 0xf0, 13],
        ] {
            runs.push(("MMX", lift_bytes(bytes).1));
        }
        for bytes in [&[0x0f, 0xae, 0x09][..], &[0x48, 0x0f, 0xae, 0x09]] {
            let (_, result, rec) = try_lift_bytes(bytes);
            assert!(result.is_ok(), "{result:?}");
            runs.push(("FXRSTOR", rec));
        }
        for (name, rec) in &runs {
            let widths = top_writes(rec);
            assert!(!widths.is_empty(), "{name} writes TOP");
            assert!(
                widths.iter().all(|&w| w == 3),
                "{name}: TOP written at {widths:?}"
            );
        }
    }

    #[test]
    fn every_mmx_family_lifts_through_the_x87_alias_state() {
        // An MMX encoding never borrows the 128-bit XMM program sharing its
        // mnemonic (the fuzzer once found `Paddq_mm_mmm64` doing that): every
        // form below writes physical x87 Rn at 80 bits, tags all registers
        // valid and resets TOP (and FSW[13:11] with it), and never names an
        // XMM or MMX-bank register.
        let cases: &[(&[u8], &str)] = &[
            (&[0x0f, 0xfc, 0xc1], "PADDB"),
            (&[0x0f, 0xd4, 0xc1], "PADDQ"),
            (&[0x0f, 0xd8, 0xc1], "PSUBUSB"),
            (&[0x0f, 0x64, 0xc1], "PCMPGTB"),
            (&[0x0f, 0x67, 0xc1], "PACKUSWB"),
            (&[0x0f, 0x6a, 0xc1], "PUNPCKHDQ"),
            (&[0x0f, 0x71, 0xe0, 3], "PSRAW"),
            (&[0x0f, 0xd2, 0xc1], "PSRLD"),
            (&[0x0f, 0x70, 0xc1, 0x1b], "PSHUFW"),
            (&[0x0f, 0xc4, 0xc1, 2], "PINSRW"),
            (&[0x0f, 0xf5, 0xc1], "PMADDWD"),
            (&[0x0f, 0xf6, 0xc1], "PSADBW"),
            (&[0x0f, 0xe0, 0xc1], "PAVGB"),
            (&[0x0f, 0x38, 0x00, 0xc1], "PSHUFB"),
            (&[0x0f, 0x38, 0x01, 0xc1], "PHADDW"),
            (&[0x0f, 0x38, 0x04, 0xc1], "PMADDUBSW"),
            (&[0x0f, 0x38, 0x0b, 0xc1], "PMULHRSW"),
            (&[0x0f, 0x38, 0x08, 0xc1], "PSIGNB"),
            (&[0x0f, 0x38, 0x1c, 0xc1], "PABSB"),
            (&[0x0f, 0x3a, 0x0f, 0xc1, 3], "PALIGNR"),
            (&[0x0f, 0x0f, 0xc1, 0x9e], "PFADD"),
            (&[0x0f, 0x0f, 0xc1, 0xb4], "PFMUL"),
            (&[0x0f, 0x0f, 0xc1, 0x90], "PFCMPGE"),
            (&[0x0f, 0x0f, 0xc1, 0x1d], "PF2ID"),
            (&[0x0f, 0x0f, 0xc1, 0xae], "PFACC"),
            (&[0x0f, 0x0f, 0xc1, 0x96], "PFRCP"),
            (&[0x0f, 0x0f, 0xc1, 0xa6], "PFRCPIT1"),
            (&[0x0f, 0x0f, 0xc1, 0xb7], "PMULHRW"),
            (&[0x0f, 0x0f, 0xc1, 0xbb], "PSWAPD"),
            (&[0xf2, 0x0f, 0xd6, 0xc1], "MOVDQ2Q"),
        ];
        for (bytes, mnemonic) in cases {
            let (name, result, r) = try_lift_bytes(bytes);
            assert_eq!(name, *mnemonic, "{bytes:x?}");
            assert!(result.is_ok(), "{mnemonic}: {result:?}");
            let writes: Vec<_> = r
                .actions
                .iter()
                .filter_map(|a| match a {
                    SemanticAction::WriteReg { reg, .. } => Some(*reg),
                    _ => None,
                })
                .collect();
            assert!(
                writes
                    .iter()
                    .any(|w| w.id.cid == regmap::ST_BASE && w.bits == 80),
                "{mnemonic} publishes MM0 as x87 R0: {writes:?}"
            );
            assert!(writes
                .iter()
                .any(|w| w.id.cid == regmap::FPTW && w.bits == 16));
            assert!(writes
                .iter()
                .any(|w| w.id.cid == regmap::X87_TOP && w.bits == 3));
            assert!(
                writes
                    .iter()
                    .any(|w| w.id.cid == regmap::FPSW && w.bits == 16),
                "{mnemonic} mirrors TOP into FSW: {writes:?}"
            );
            assert!(!writes.iter().any(|w| regmap::is_mmx(*w)), "{mnemonic}");
            assert!(
                !writes.iter().any(|w| w.bits > 80),
                "{mnemonic} must not write a 128-bit value"
            );
        }
        // FEMMS is EMMS (AMD64 APM Vol. 5): tags emptied, TOP and FSW[13:11]
        // updated together.
        let (_, r) = lift_bytes(&[0x0f, 0x0e]);
        let writes: Vec<_> = r
            .actions
            .iter()
            .filter_map(|a| match a {
                SemanticAction::WriteReg { reg, .. } => Some(*reg),
                _ => None,
            })
            .collect();
        assert_eq!(
            writes,
            vec![
                architectura_core::RegisterDesc::physical(regmap::FPTW, regmap::ARCH, 16),
                architectura_core::RegisterDesc::physical(regmap::X87_TOP, regmap::ARCH, 3),
                architectura_core::RegisterDesc::physical(regmap::FPSW, regmap::ARCH, 16)
            ]
        );
        // The SSE2 XMM form of a shared mnemonic keeps its own program.
        let (name, sse) = lift_bytes(&[0x66, 0x0f, 0xfc, 0xc1]);
        assert_eq!(name, "PADDB");
        assert!(!sse.actions.iter().any(
            |a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::FPTW)
        ));
    }

    #[test]
    fn cyrix_emmi_writes_the_implied_register_in_protected_mode() {
        use architectura_core::Decoder as _;
        // PADDSIW mm1, mm2 (0F 51 /r) writes mm0; PMVZB mm2, [eax] reads its
        // condition from mm3 and writes mm2.
        for (bytes, mnemonic, written) in [
            (&[0x0f, 0x51, 0xca][..], "PADDSIW", 0u32),
            (&[0x0f, 0x58, 0x10][..], "PMVZB", 2),
            (&[0x0f, 0x59, 0xca][..], "PMULHRW_CYRIX", 1),
        ] {
            let insn = crate::x86::decode::IcedX86DecoderWithOptions::CYRIX
                .decode(bytes, 0x1000, &decode_context(PROT32))
                .expect("EMMI decodes under the Cyrix personality")
                .instruction;
            let index = sem_index(insn.instruction()).expect("EMMI resolves");
            let entry = lookup(X86_SEMANTICS, index).expect("row");
            assert_eq!(entry.mnemonic, mnemonic);
            let mut rec = ActionRecorder::new();
            let mut state = architectura_core::NoState;
            let result = {
                let mut ctx = LiftCtx {
                    emitter: &mut rec,
                    arch: &X86_MANIFEST,
                    mode: PROT32,
                    profile: profile_of(PROT32).unwrap(),
                    insn_va: insn.address(),
                    next_va: insn.next_address(),
                    image: None,
                    binary_mode: architectura_core::BinaryMode::Image,
                    arch_state: &mut state,
                };
                crate::x86::lift(&mut ctx, &insn, entry)
            };
            assert!(result.is_ok(), "{mnemonic}: {result:?}");
            let st_writes: Vec<u32> = rec
                .actions
                .iter()
                .filter_map(|a| match a {
                    SemanticAction::WriteReg { reg, .. }
                        if (regmap::ST_BASE..regmap::ST_BASE + 8).contains(&reg.id.cid) =>
                    {
                        Some(reg.id.cid - regmap::ST_BASE)
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(st_writes, vec![written], "{mnemonic}");
        }
    }

    #[test]
    fn retained_partial_vector_programs_keep_encoding_policy() {
        let (_, legacy) = lift_non_admitted_bytes_for_test(&[0x0f, 0x58, 0xc1]);
        let (_, vex) = lift_non_admitted_bytes_for_test(&[0xc5, 0xf0, 0x58, 0xc2]);
        assert!(legacy.actions.iter().any(|action| matches!(
            action,
            SemanticAction::WriteReg {
                policy: RegisterWritePolicy::Merge,
                ..
            }
        )));
        assert!(vex.actions.iter().any(|action| matches!(
            action,
            SemanticAction::WriteReg {
                policy: RegisterWritePolicy::ZeroUpper,
                ..
            }
        )));
    }

    #[test]
    fn x87_rows_lift_through_the_exact_route_in_every_mode() {
        // FADD ST(0),ST(1) and FSTP m32 were refused partial programs; the
        // exact `x87_exact.asem` routes now lift them in every mode, recording
        // FPSW, TOP and the last instruction pointer.
        for mode in [REAL16, PROT32, LONG64] {
            for (bytes, expected_name) in [
                (&[0xd8, 0xc1][..], "FADD"),
                (&[0xd9, 0x1e, 0x00, 0x20][..], "FSTP"),
                (&[0x9b][..], "WAIT"),
            ] {
                let (name, recording) = lift_bytes_in_mode(bytes, mode);
                assert_eq!(name, expected_name);
                let writes = |cid: u32| {
                    recording.actions.iter().any(|action| {
                        matches!(action, SemanticAction::WriteReg { reg, .. } if reg.id.cid == cid)
                    })
                };
                if expected_name == "WAIT" {
                    assert!(!writes(regmap::FPSW), "{mode:?} WAIT writes nothing");
                } else {
                    assert!(writes(regmap::FPSW), "{mode:?} {expected_name}");
                    assert!(writes(regmap::FPU_IP), "{mode:?} {expected_name}");
                }
            }
        }
    }

    #[test]
    fn xlat_reads_one_byte_and_preserves_the_accumulator_parent_and_flags() {
        for (mode, bytes, address_bits) in [
            (REAL16, &[0xd7][..], 16),
            (PROT32, &[0xd7][..], 32),
            (LONG64, &[0xd7][..], 64),
            (REAL16, &[0x67, 0xd7][..], 32),
            (PROT32, &[0x67, 0xd7][..], 16),
            (LONG64, &[0x67, 0xd7][..], 32),
            (LONG64, &[0x64, 0xd7][..], 64),
            (LONG64, &[0x65, 0xd7][..], 64),
        ] {
            let decoded = IcedX86Decoder
                .decode(bytes, 0x1000, &decode_context(mode))
                .unwrap()
                .instruction;
            let OperandView::Memory(memory) = decoded.operand(0) else {
                panic!("XLAT must expose its implicit table lookup");
            };
            assert_eq!(memory.size_bits, 8);
            let base = memory.base.unwrap();
            assert_eq!((base.id.cid, base.bits), (regmap::RBX, address_bits));
            let (index, scale) = memory.index.unwrap();
            assert_eq!((index.id.cid, index.bits, scale), (regmap::RAX, 8, 1));
            let (name, _control, recording) = lift_control_bytes_in_mode(bytes, mode);
            assert_eq!(name, "XLATB");
            let loads: Vec<_> = recording
                .actions
                .iter()
                .filter_map(|action| {
                    if let SemanticAction::Load { request, .. } = action {
                        Some((request.data_width_bits, request))
                    } else {
                        None
                    }
                })
                .collect();
            assert_eq!(loads.len(), 1);
            assert_eq!(loads[0].0, 8);
            assert_ne!(
                loads[0].1.may_fault,
                architectura_core::MayFaultPolicy::Never
            );
            let writes: Vec<_> = recording
                .actions
                .iter()
                .filter_map(|action| {
                    if let SemanticAction::WriteReg { reg, .. } = action {
                        Some(*reg)
                    } else {
                        None
                    }
                })
                .collect();
            assert_eq!(
                writes,
                vec![architectura_core::RegisterDesc::physical(
                    regmap::RAX,
                    regmap::ARCH,
                    8
                )]
            );
            assert!(!recording.actions.iter().any(|action| matches!(
                action,
                SemanticAction::Store { .. }
                    | SemanticAction::Intrinsic { .. }
                    | SemanticAction::IntrinsicMulti { .. }
            )));
        }
    }

    #[test]
    fn reviewed_bit_scan_handlers_lift_with_full_parent_writes() {
        for (bytes, expected_name, expected_unop) in [
            (
                &[0x48, 0x0f, 0xbc, 0xc3][..],
                "BSF",
                architectura_core::UnOp::Ctz,
            ),
            (
                &[0x48, 0x0f, 0xbd, 0xc3][..],
                "BSR",
                architectura_core::UnOp::Clz,
            ),
        ] {
            let (name, result, recording) = try_lift_bytes(bytes);
            assert_eq!(name, expected_name);
            assert!(result.is_ok(), "{expected_name}: {result:?}");
            assert!(recording.actions.iter().any(|action| matches!(
                action,
                SemanticAction::UnOp { op, .. } if *op == expected_unop
            )));
            assert!(
                recording.actions.iter().any(|action| matches!(
                    action,
                    SemanticAction::WriteReg { reg, .. } | SemanticAction::WriteRegCond { reg, .. }
                        if reg.id.cid == regmap::RAX && reg.bits == 64
                )),
                // Guarded: a zero source leaves the destination unwritten.
                "{expected_name}: the residual handler must update the full GPR parent"
            );
        }
    }

    /// `add rax, rbx` (48 01 D8) → the ADD entry → an Add of RAX/RBX written to RAX.
    #[test]
    fn decode_and_lift_add_reg_reg() {
        let (name, rec) = lift_bytes(&[0x48, 0x01, 0xD8]);
        assert_eq!(name, "ADD");
        assert!(rec
            .actions
            .iter()
            .any(|a| matches!(a, SemanticAction::BinOp { op: BinOp::Add, .. })));
        assert!(rec.actions.iter().any(
            |a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::RAX)
        ));
    }

    /// `mov eax, [rbx]` (8B 03) → the MOV entry → a Load of the memory source.
    #[test]
    fn decode_and_lift_mov_from_memory() {
        let (name, rec) = lift_bytes(&[0x8B, 0x03]);
        assert_eq!(name, "MOV");
        assert!(
            rec.actions
                .iter()
                .any(|a| matches!(a, SemanticAction::Load { .. })),
            "memory source lifts to a Load"
        );
    }

    #[test]
    fn memory_xchg_is_implicitly_atomic_and_register_xchg_is_not() {
        let (name, memory) = lift_bytes(&[0x87, 0x18]);
        assert_eq!(name, "XCHG");
        assert_one_atomic_rmw(&memory, AtomicOp::Xchg);
        assert!(memory.actions.iter().any(|action| matches!(
            action,
            SemanticAction::AtomicRmw {
                value: ValueRef::Reg(register),
                ..
            } if register.id.cid == regmap::RBX && register.bits == 32
        )));
        assert!(memory.actions.iter().any(|action| matches!(
            action,
            SemanticAction::WriteReg { reg, .. }
                if reg.id.cid == regmap::RBX && reg.bits == 64
        )));

        let (name, registers) = lift_bytes(&[0x87, 0xd8]);
        assert_eq!(name, "XCHG");
        assert_no_split_memory(&registers);
        assert!(!registers.actions.iter().any(|action| matches!(
            action,
            SemanticAction::AtomicRmw { .. } | SemanticAction::AtomicCmpxchg { .. }
        )));
        assert_eq!(
            registers
                .actions
                .iter()
                .filter(|action| matches!(action, SemanticAction::WriteReg { .. }))
                .count(),
            2
        );
    }

    #[test]
    fn decoded_lock_state_survives_validation_and_illegal_register_lock_is_rejected() {
        let decoder = IcedX86Decoder;
        let locked = decoder
            .decode(&[0xf0, 0xff, 0x4b, 0x08], 0x1000, &decode_context(LONG64))
            .expect("legal LOCK DEC memory form")
            .instruction;
        assert!(locked.has_lock_prefix());
        let validated = ValidatedInsn::new(
            &X86_MANIFEST,
            LONG64,
            &profile_of(LONG64).unwrap(),
            &locked,
            &ResourceLimits::STANDARD,
        )
        .expect("LOCK metadata validates");
        assert!(validated.has_lock_prefix());

        let unlocked = decoder
            .decode(&[0x87, 0x18], 0x2000, &decode_context(LONG64))
            .expect("implicit-lock XCHG has no explicit F0")
            .instruction;
        assert!(!unlocked.has_lock_prefix());

        assert_eq!(assert_undefined_opcode(&[0xf0, 0x87, 0xd8], LONG64), 3);
    }

    #[test]
    fn lock_cmpxchg_is_one_atomic_event_and_uses_returned_old_memory() {
        let (name, recording) = lift_bytes(&[0xf0, 0x0f, 0xb1, 0x51, 0x08]);
        assert_eq!(name, "CMPXCHG");
        assert_no_split_memory(&recording);

        let atomics: Vec<_> = recording
            .actions
            .iter()
            .filter_map(|action| match action {
                SemanticAction::AtomicCmpxchg {
                    old,
                    expected,
                    desired,
                    event,
                    ..
                } => Some((*old, expected, desired, event)),
                SemanticAction::AtomicRmw { .. } => panic!("CMPXCHG became AtomicRmw"),
                _ => None,
            })
            .collect();
        assert_eq!(atomics.len(), 1, "recording: {:?}", recording.actions);
        let (old, expected, desired, event) = atomics[0];
        assert!(matches!(
            expected,
            ValueRef::Reg(register)
                if register.id.cid == regmap::RAX && register.bits == 32
        ));
        assert!(matches!(
            desired,
            ValueRef::Reg(register)
                if register.id.cid == regmap::RDX && register.bits == 32
        ));
        assert_sc_indivisible(event, MemoryEventKind::CompareExchange);
        assert_eq!(
            event.descriptor().compare_exchange_failure_ordering,
            CompareExchangeFailureOrdering::SameAsEvent
        );

        // The accumulator takes the old value only when the compare failed: a
        // 32-bit write zero-extends, so an unconditional one cleared RAX[63:32].
        assert!(recording.actions.iter().any(|action| matches!(
            action,
            SemanticAction::WriteRegCond {
                reg,
                value: ValueRef::Temp(value),
                ..
            } if reg.id.cid == regmap::RAX && reg.bits == 32 && *value == old
        )));
        assert!(!recording.actions.iter().any(|action| matches!(
            action,
            SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::RAX
        )));
        let flag_result = recording.actions.iter().find_map(|action| match action {
            SemanticAction::BinOp {
                dst,
                op: BinOp::Sub,
                a: ValueRef::Reg(acc),
                b: ValueRef::Temp(memory_old),
                ..
            } if acc.id.cid == regmap::RAX && *memory_old == old => Some(*dst),
            _ => None,
        });
        let flag_result = flag_result.expect("flags must be based on ACC - returned old memory");
        assert!(recording.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Compare {
                a: ValueRef::Temp(value),
                ..
            } if *value == flag_result
        )));
    }

    #[test]
    fn lock_dec_is_one_atomic_event_leaves_cf_alone_and_flags_returned_old_value() {
        let (name, recording) = lift_bytes(&[0xf0, 0xff, 0x4b, 0x08]);
        assert_eq!(name, "DEC");
        let old = assert_one_atomic_rmw(&recording, AtomicOp::Sub);
        assert!(recording.actions.iter().any(|action| matches!(
            action,
            SemanticAction::AtomicRmw {
                value: ValueRef::Imm { value: 1, bits: 32 },
                ..
            }
        )));

        let result = recording.actions.iter().find_map(|action| match action {
            SemanticAction::BinOp {
                dst,
                op: BinOp::Sub,
                a: ValueRef::Temp(memory_old),
                b: ValueRef::Imm { value: 1, bits: 32 },
                ..
            } if *memory_old == old => Some(*dst),
            _ => None,
        });
        let result = result.expect("DEC result must be returned-old - 1");
        assert!(recording.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Compare {
                a: ValueRef::Temp(value),
                ..
            } if *value == result
        )));

        // Like plain DEC, LOCK DEC neither reads nor writes CF.
        let carry = X86_MANIFEST
            .flag_model
            .reg_of(Flag::Carry)
            .expect("x86 has CF");
        let carry_operand = format!("{:?}", ValueRef::Reg(carry));
        for action in &recording.actions {
            assert!(
                !format!("{action:?}").contains(&carry_operand),
                "LOCK DEC must not read CF: {action:?}"
            );
            assert!(
                !matches!(action, SemanticAction::WriteReg { reg, .. } if *reg == carry),
                "LOCK DEC must not write CF: {action:?}"
            );
        }
    }

    #[test]
    fn supported_lockable_memory_rmw_forms_never_split_load_and_store() {
        let cases: &[(&[u8], &str, AtomicOp)] = &[
            (&[0xf0, 0x01, 0x18], "ADD", AtomicOp::Add),
            (&[0xf0, 0x29, 0x18], "SUB", AtomicOp::Sub),
            (&[0xf0, 0x11, 0x18], "ADC", AtomicOp::Add),
            (&[0xf0, 0x19, 0x18], "SBB", AtomicOp::Sub),
            (&[0xf0, 0x21, 0x18], "AND", AtomicOp::And),
            (&[0xf0, 0x09, 0x18], "OR", AtomicOp::Or),
            (&[0xf0, 0x31, 0x18], "XOR", AtomicOp::Xor),
            (&[0xf0, 0xff, 0x00], "INC", AtomicOp::Add),
            (&[0xf0, 0xff, 0x08], "DEC", AtomicOp::Sub),
            (&[0xf0, 0xf7, 0x10], "NOT", AtomicOp::Not),
            (&[0xf0, 0xf7, 0x18], "NEG", AtomicOp::Neg),
            (&[0xf0, 0x0f, 0xc1, 0x18], "XADD", AtomicOp::Add),
        ];
        for &(bytes, expected_mnemonic, expected_op) in cases {
            let (mnemonic, recording) = lift_bytes(bytes);
            assert_eq!(mnemonic, expected_mnemonic);
            assert_one_atomic_rmw(&recording, expected_op);
        }
    }

    /// `CMPccXADD` (VEX.128.66.0F38 E0..EF, W0/W1) is one first-class
    /// `AtomicRmw` whose `CompareAdd` condition is the decoded predicate, at the
    /// access width, under the locked SC contract — never a load/select/store.
    /// The natural-alignment #GP check precedes the event, the event's value is
    /// the (comparand, addend) pair, and op1 receives the returned old value.
    #[test]
    fn cmpccxadd_is_one_compare_add_event_with_the_decoded_condition() {
        use architectura_core::Cond;
        let conditions = [
            Cond::Ovf,
            Cond::NoOvf,
            Cond::ULt,
            Cond::UGe,
            Cond::Eq,
            Cond::Ne,
            Cond::ULe,
            Cond::UGt,
            Cond::Neg,
            Cond::Pos,
            Cond::ParityEven,
            Cond::ParityOdd,
            Cond::SLt,
            Cond::SGe,
            Cond::SLe,
            Cond::SGt,
        ];
        for (offset, cond) in conditions.into_iter().enumerate() {
            for (vex2, bits) in [(0x71u8, 32u16), (0xf1, 64)] {
                // cmp<cc>xadd [rbx], eax/rax, ecx/rcx
                let opcode = 0xe0 + u8::try_from(offset).unwrap();
                let bytes = [0xc4, 0xe2, vex2, opcode, 0x03];
                let (name, recording) = lift_bytes(&bytes);
                assert_eq!(name, "CMPccXADD", "{bytes:02x?}");
                let old = assert_one_atomic_rmw(&recording, AtomicOp::CompareAdd(cond));
                let (event, value) = recording
                    .actions
                    .iter()
                    .find_map(|action| match action {
                        SemanticAction::AtomicRmw { event, value, .. } => Some((event, value)),
                        _ => None,
                    })
                    .expect("one atomic event");
                assert_eq!(event.request().data_width_bits, bits, "{bytes:02x?}");
                assert!(
                    matches!(value, ValueRef::Temp(_)),
                    "the event operand is the packed (comparand, addend) pair"
                );
                let fault = recording
                    .actions
                    .iter()
                    .position(|action| {
                        matches!(action, SemanticAction::TrapIf { kind, .. } if kind.name == "#GP")
                    })
                    .expect("natural-alignment #GP");
                let atomic = recording
                    .actions
                    .iter()
                    .position(|action| matches!(action, SemanticAction::AtomicRmw { .. }))
                    .unwrap();
                assert!(fault < atomic, "#GP(0) precedes the locked access");
                assert!(recording.actions[atomic..].iter().any(|action| matches!(
                    action,
                    SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::RAX
                )));
                if bits == 64 {
                    assert!(recording.actions.iter().any(|action| matches!(
                        action,
                        SemanticAction::WriteReg { reg, value: ValueRef::Temp(value), .. }
                            if reg.id.cid == regmap::RAX && *value == old
                    )));
                }
            }
        }
    }

    /// Every locked event carries the exact access width of its decoded form,
    /// in every mode, and the compare-exchanges order their failure path as
    /// the event itself. The unlocked memory forms stay non-atomic.
    #[test]
    fn locked_events_carry_access_width_and_failure_ordering_in_every_mode() {
        let rmw: &[(&[u8], &str, u16)] = &[
            (&[0xf0, 0x00, 0x18], "ADD", 8),
            (&[0x66, 0xf0, 0x01, 0x18], "ADD", 16),
            (&[0xf0, 0x01, 0x18], "ADD", 32),
            (&[0xf0, 0x48, 0x01, 0x18], "ADD", 64),
            (&[0xf0, 0x80, 0x30, 0x7f], "XOR", 8),
            (&[0xf0, 0x48, 0x0f, 0xab, 0x18], "BTS", 64),
            (&[0xf0, 0x0f, 0xba, 0x30, 0x05], "BTR", 32),
            (&[0x86, 0x18], "XCHG", 8),
            (&[0x48, 0x87, 0x18], "XCHG", 64),
            (&[0xf0, 0x48, 0x0f, 0xc1, 0x18], "XADD", 64),
        ];
        for &(bytes, expected, bits) in rmw {
            let (name, recording) = lift_bytes(bytes);
            assert_eq!(name, expected, "{bytes:02x?}");
            assert_no_split_memory(&recording);
            let widths: Vec<u16> = recording
                .actions
                .iter()
                .filter_map(|action| match action {
                    SemanticAction::AtomicRmw { event, .. } => {
                        assert_sc_indivisible(event, MemoryEventKind::ReadModifyWrite);
                        Some(event.request().data_width_bits)
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(widths, [bits], "{expected} {bytes:02x?}");
        }

        let cas: &[(&[u8], &str, u16)] = &[
            (&[0xf0, 0x0f, 0xb0, 0x18], "CMPXCHG", 8),
            (&[0xf0, 0x48, 0x0f, 0xb1, 0x18], "CMPXCHG", 64),
            (&[0xf0, 0x0f, 0xc7, 0x08], "CMPXCHG8B", 64),
            (&[0xf0, 0x48, 0x0f, 0xc7, 0x08], "CMPXCHG16B", 128),
        ];
        for &(bytes, expected, bits) in cas {
            let (name, recording) = lift_bytes(bytes);
            assert_eq!(name, expected, "{bytes:02x?}");
            assert_no_split_memory(&recording);
            let events: Vec<_> = recording
                .actions
                .iter()
                .filter_map(|action| match action {
                    SemanticAction::AtomicCmpxchg { event, .. } => Some(event),
                    SemanticAction::AtomicRmw { .. } => panic!("{expected} became AtomicRmw"),
                    _ => None,
                })
                .collect();
            assert_eq!(events.len(), 1, "{expected}");
            assert_sc_indivisible(events[0], MemoryEventKind::CompareExchange);
            assert_eq!(events[0].request().data_width_bits, bits, "{expected}");
            assert_eq!(
                events[0].descriptor().compare_exchange_failure_ordering,
                CompareExchangeFailureOrdering::SameAsEvent,
                "{expected}"
            );
        }

        // 32-bit protected mode and real mode: the same single locked event at
        // the decoded width, with the 32-bit linear address width (a 16-bit
        // offset is zero-extended, not narrowed).
        for (mode, address_bits, bytes, bits) in [
            (PROT32, 32u16, &[0xf0, 0x01, 0x18][..], 32u16),
            (PROT32, 32, &[0xf0, 0x0f, 0xc7, 0x08][..], 64),
            (PROT32, 32, &[0x87, 0x18][..], 32),
            (REAL16, 32, &[0xf0, 0x01, 0x07][..], 16),
            (REAL16, 32, &[0x86, 0x07][..], 8),
        ] {
            let (_, recording) = lift_bytes_in_mode(bytes, mode);
            assert_no_split_memory(&recording);
            let events: Vec<_> = recording
                .actions
                .iter()
                .filter_map(|action| match action {
                    SemanticAction::AtomicRmw { event, .. }
                    | SemanticAction::AtomicCmpxchg { event, .. } => Some(event),
                    _ => None,
                })
                .collect();
            assert_eq!(events.len(), 1, "{bytes:02x?} in {mode:?}");
            let request = events[0].request();
            assert_eq!(request.data_width_bits, bits, "{bytes:02x?}");
            assert_eq!(request.address_width_bits, address_bits, "{bytes:02x?}");
            assert_eq!(request.ordering, MemoryOrdering::SequentiallyConsistent);
            assert!(matches!(request.atomicity, Atomicity::Atomic(_)));
        }

        // The unlocked memory forms of the same rows are ordinary RMWs.
        for bytes in [
            &[0x01, 0x18][..],
            &[0x0f, 0xb1, 0x18][..],
            &[0x0f, 0xc1, 0x18][..],
        ] {
            let (_, recording) = lift_bytes(bytes);
            assert!(
                !recording.actions.iter().any(|action| matches!(
                    action,
                    SemanticAction::AtomicRmw { .. } | SemanticAction::AtomicCmpxchg { .. }
                )),
                "{bytes:02x?} has no LOCK and must stay non-atomic"
            );
        }
    }

    #[test]
    fn locked_byte_and_word_forms_are_atomic_at_the_access_width() {
        let cases: &[(&[u8], &str, AtomicOp, u16)] = &[
            (&[0x86, 0x18], "XCHG", AtomicOp::Xchg, 8),
            (&[0x66, 0x87, 0x18], "XCHG", AtomicOp::Xchg, 16),
            (&[0xf0, 0xf6, 0x18], "NEG", AtomicOp::Neg, 8),
            (&[0x66, 0xf0, 0xf7, 0x18], "NEG", AtomicOp::Neg, 16),
            (&[0xf0, 0xf6, 0x10], "NOT", AtomicOp::Not, 8),
            (&[0x66, 0xf0, 0xf7, 0x10], "NOT", AtomicOp::Not, 16),
            (&[0xf0, 0xfe, 0x00], "INC", AtomicOp::Add, 8),
            (&[0x66, 0xf0, 0xff, 0x00], "INC", AtomicOp::Add, 16),
            (&[0xf0, 0xfe, 0x08], "DEC", AtomicOp::Sub, 8),
            (&[0x66, 0xf0, 0xff, 0x08], "DEC", AtomicOp::Sub, 16),
            (&[0xf0, 0x00, 0x18], "ADD", AtomicOp::Add, 8),
            (&[0x66, 0xf0, 0x01, 0x18], "ADD", AtomicOp::Add, 16),
            (&[0xf0, 0x0f, 0xc0, 0x18], "XADD", AtomicOp::Add, 8),
            (&[0x66, 0xf0, 0x0f, 0xc1, 0x18], "XADD", AtomicOp::Add, 16),
        ];
        for &(bytes, expected_name, expected_op, width) in cases {
            let (name, recording) = lift_bytes(bytes);
            assert_eq!(name, expected_name);
            assert_one_atomic_rmw(&recording, expected_op);
            let event = recording
                .actions
                .iter()
                .find_map(|action| match action {
                    SemanticAction::AtomicRmw { event, .. } => Some(event),
                    _ => None,
                })
                .expect("one atomic event");
            assert_eq!(event.request().data_width_bits, width);
        }

        for (bytes, width) in [
            (&[0xf0, 0x0f, 0xb0, 0x18][..], 8u16),
            (&[0x66, 0xf0, 0x0f, 0xb1, 0x18][..], 16u16),
        ] {
            let (name, recording) = lift_bytes(bytes);
            assert_eq!(name, "CMPXCHG");
            assert_no_split_memory(&recording);
            let events: Vec<_> = recording
                .actions
                .iter()
                .filter_map(|action| match action {
                    SemanticAction::AtomicCmpxchg { event, .. } => Some(event),
                    _ => None,
                })
                .collect();
            assert_eq!(events.len(), 1);
            assert_sc_indivisible(events[0], MemoryEventKind::CompareExchange);
            assert_eq!(events[0].request().data_width_bits, width);
        }
    }

    #[test]
    fn locked_bit_updates_use_returned_old_value_and_never_split() {
        let cases: &[(&[u8], &str, AtomicOp, u16)] = &[
            (&[0x66, 0xf0, 0x0f, 0xab, 0x18], "BTS", AtomicOp::Or, 16),
            (&[0xf0, 0x0f, 0xab, 0x18], "BTS", AtomicOp::Or, 32),
            (&[0xf0, 0x48, 0x0f, 0xab, 0x18], "BTS", AtomicOp::Or, 64),
            (&[0x66, 0xf0, 0x0f, 0xb3, 0x18], "BTR", AtomicOp::And, 16),
            (&[0xf0, 0x48, 0x0f, 0xbb, 0x18], "BTC", AtomicOp::Xor, 64),
            (
                &[0xf0, 0x48, 0x0f, 0xba, 0x28, 0x05],
                "BTS",
                AtomicOp::Or,
                64,
            ),
            (
                &[0xf0, 0x48, 0x0f, 0xba, 0x30, 0x05],
                "BTR",
                AtomicOp::And,
                64,
            ),
            (
                &[0xf0, 0x48, 0x0f, 0xba, 0x38, 0x05],
                "BTC",
                AtomicOp::Xor,
                64,
            ),
        ];
        for &(bytes, expected_name, expected_op, width) in cases {
            let (name, recording) = lift_bytes(bytes);
            assert_eq!(name, expected_name);
            let old = assert_one_atomic_rmw(&recording, expected_op);
            let event = recording
                .actions
                .iter()
                .find_map(|action| match action {
                    SemanticAction::AtomicRmw { event, .. } => Some(event),
                    _ => None,
                })
                .expect("one atomic event");
            assert_eq!(event.request().data_width_bits, width);
            assert!(
                recording.actions.iter().any(|action| matches!(
                    action,
                    SemanticAction::BinOp {
                        op: BinOp::LShr,
                        a: ValueRef::Temp(value),
                        ..
                    } if *value == old
                )),
                "CF must be calculated from returned old memory: {:?}",
                recording.actions
            );
        }
    }

    #[test]
    fn wide_cmpxchg_forms_are_one_access_wide_atomic_event() {
        for (bytes, expected_name, width) in [
            (&[0xf0, 0x0f, 0xc7, 0x08][..], "CMPXCHG8B", 64u16),
            (&[0xf0, 0x48, 0x0f, 0xc7, 0x08][..], "CMPXCHG16B", 128u16),
        ] {
            let (name, recording) = lift_bytes(bytes);
            assert_eq!(name, expected_name);
            assert_no_split_memory(&recording);
            let events: Vec<_> = recording
                .actions
                .iter()
                .filter_map(|action| match action {
                    SemanticAction::AtomicCmpxchg { event, .. } => Some(event),
                    SemanticAction::AtomicRmw { .. } => {
                        panic!("wide compare-exchange became AtomicRmw")
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(events.len(), 1, "recording: {:?}", recording.actions);
            assert_sc_indivisible(events[0], MemoryEventKind::CompareExchange);
            assert_eq!(events[0].request().data_width_bits, width);
            assert_eq!(
                events[0].descriptor().compare_exchange_failure_ordering,
                CompareExchangeFailureOrdering::SameAsEvent
            );
            assert!(recording.actions.iter().any(|action| matches!(
                action,
                SemanticAction::WriteRegCond { reg, .. } if reg.id.cid == regmap::RAX && reg.bits == 64
            )));
            assert!(recording.actions.iter().any(|action| matches!(
                action,
                SemanticAction::WriteRegCond { reg, .. } if reg.id.cid == regmap::RDX && reg.bits == 64
            )));
            let zf = X86_MANIFEST
                .flag_model
                .reg_of(Flag::Zero)
                .expect("x86 has ZF");
            assert!(recording.actions.iter().any(|action| matches!(
                action,
                SemanticAction::WriteReg { reg, .. } if *reg == zf
            )));
        }

        let (_, cmpxchg8b) = lift_bytes(&[0xf0, 0x0f, 0xc7, 0x08]);
        assert_eq!(
            cmpxchg8b
                .actions
                .iter()
                .filter(|action| matches!(
                    action,
                    SemanticAction::Convert {
                        kind: crate::record::ConvertKind::Zext,
                        to_bits: 64,
                        ..
                    }
                ))
                .count(),
            2,
            "failure writes the zero-extended old halves"
        );
    }

    #[test]
    fn hypervisor_atomic_sequences_remain_indivisible_at_exact_addresses() {
        let cases: &[(&[u8], u64, &str, Option<AtomicOp>)] = &[
            (
                &[0x87, 0x05, 0x9e, 0xcc, 0x5b, 0x01],
                0x1800f8384,
                "XCHG",
                Some(AtomicOp::Xchg),
            ),
            (
                &[0xf0, 0x0f, 0xb1, 0x51, 0x08],
                0x1800f84eb,
                "CMPXCHG",
                None,
            ),
            (
                &[0xf0, 0xff, 0x4b, 0x08],
                0x1800f85a6,
                "DEC",
                Some(AtomicOp::Sub),
            ),
            (
                &[0xf0, 0xff, 0x4b, 0x0c],
                0x1800f85b4,
                "DEC",
                Some(AtomicOp::Sub),
            ),
            (
                &[0x87, 0x05, 0xea, 0xc6, 0x5b, 0x01],
                0x1800f8938,
                "XCHG",
                Some(AtomicOp::Xchg),
            ),
        ];

        for &(bytes, address, mnemonic, rmw_op) in cases {
            let (actual, recording) = lift_bytes_at_in_mode(bytes, address, LONG64);
            assert_eq!(actual, mnemonic);
            assert_no_split_memory(&recording);
            match rmw_op {
                Some(op) => {
                    assert_one_atomic_rmw(&recording, op);
                }
                None => {
                    let events: Vec<_> = recording
                        .actions
                        .iter()
                        .filter_map(|action| match action {
                            SemanticAction::AtomicCmpxchg { event, .. } => Some(event),
                            _ => None,
                        })
                        .collect();
                    assert_eq!(events.len(), 1);
                    assert_sc_indivisible(events[0], MemoryEventKind::CompareExchange);
                }
            }
            if mnemonic == "XCHG" {
                assert!(recording.actions.iter().any(|action| matches!(
                    action,
                    SemanticAction::AtomicRmw {
                        addr: ValueRef::Imm {
                            value: 0x1816b5028,
                            bits: 64
                        },
                        ..
                    }
                )));
            }
        }
    }

    #[test]
    fn avx512_vbmi_bitops_decode_to_compositional_programs() {
        // Encodings produced by LLVM MC 21. Cover both VBMI2 operand layouts,
        // VBMI multishift, and BITALG K-destination bit shuffle.
        let cases: &[(&[u8], &str, BinOp)] = &[
            (
                &[0x62, 0xf3, 0x65, 0xca, 0x71, 0xcc, 0x21],
                "VPSHLDD",
                BinOp::Shl,
            ),
            (
                &[0x62, 0xf2, 0x65, 0xca, 0x71, 0xcc],
                "VPSHLDVD",
                BinOp::Shl,
            ),
            (
                &[0x62, 0xf2, 0xe5, 0xca, 0x83, 0xcc],
                "VPMULTISHIFTQB",
                BinOp::Ror,
            ),
            (
                &[0x62, 0xf2, 0x65, 0x4a, 0x8f, 0xcc],
                "VPSHUFBITQMB",
                BinOp::LShr,
            ),
        ];
        for &(bytes, expected_name, characteristic_op) in cases {
            let (name, recording) = lift_bytes(bytes);
            assert_eq!(name, expected_name);
            assert!(
                recording.actions.iter().any(|action| matches!(
                    action,
                    SemanticAction::BinOp { op, .. } if *op == characteristic_op
                )),
                "{expected_name} did not emit its characteristic integer operation"
            );
        }
    }

    #[test]
    fn retained_partial_scalar_evex_programs_preserve_form_structure() {
        let insert_base = |recording: &ActionRecorder| {
            recording
                .actions
                .iter()
                .rev()
                .find_map(|action| match action {
                    SemanticAction::Intrinsic {
                        descriptor, args, ..
                    } if descriptor.identity.name == "vec.insert" => match args.first() {
                        Some(ValueRef::Reg(register)) => Some(register.id.cid),
                        _ => None,
                    },
                    _ => None,
                })
        };
        let extracts_from = |recording: &ActionRecorder, cid: u32| {
            recording
                .actions
                .iter()
                .filter(|action| matches!(
                    action,
                    SemanticAction::Intrinsic { descriptor, args, .. }
                        if descriptor.identity.name == "vec.extract"
                            && matches!(args.first(), Some(ValueRef::Reg(register)) if register.id.cid == cid)
                ))
                .count()
        };
        let conditional_loads = |recording: &ActionRecorder| {
            recording
                .actions
                .iter()
                .filter(|action| matches!(action, SemanticAction::LoadCond { .. }))
                .count()
        };

        // Ordinary scalar FP always sources bits 127:32 from SRC1 (xmm2), even
        // though a merge-masked lane 0 falls back to old DEST (xmm0).
        let (name, add_merge) =
            lift_non_admitted_bytes_for_test(&[0x62, 0xf1, 0x6e, 0x09, 0x58, 0xc3]);
        assert_eq!(name, "VADDSS");
        assert_eq!(insert_base(&add_merge), Some(regmap::VEC_BASE + 2));
        assert_eq!(extracts_from(&add_merge, regmap::VEC_BASE), 1);

        let (name, add_zero) =
            lift_non_admitted_bytes_for_test(&[0x62, 0xf1, 0x6e, 0x89, 0x58, 0xc3]);
        assert_eq!(name, "VADDSS");
        assert_eq!(insert_base(&add_zero), Some(regmap::VEC_BASE + 2));
        assert_eq!(extracts_from(&add_zero, regmap::VEC_BASE), 0);

        // Scalar FMA is destructive: its upper lanes remain from old DEST. The
        // merge form needs one additional old-DEST extraction for lane 0.
        let (name, fma_merge) =
            lift_non_admitted_bytes_for_test(&[0x62, 0xf2, 0x6d, 0x09, 0xa9, 0xc3]);
        assert_eq!(name, "VFMADD213SS");
        assert_eq!(insert_base(&fma_merge), Some(regmap::VEC_BASE));
        let (name, fma_zero_mem) =
            lift_non_admitted_bytes_for_test(&[0x62, 0xf2, 0x6d, 0x89, 0xa9, 0x00]);
        assert_eq!(name, "VFMADD213SS");
        assert_eq!(insert_base(&fma_zero_mem), Some(regmap::VEC_BASE));
        assert_eq!(conditional_loads(&fma_zero_mem), 1);

        // Every maskable memory form below carries a real conditional event,
        // not an unconditional read followed by a masked destination write.
        for (bytes, expected) in [
            (&[0x62, 0xf1, 0x6e, 0x89, 0x58, 0x00][..], "VADDSS"),
            (&[0x62, 0xf2, 0x6d, 0x89, 0x43, 0x00][..], "VGETEXPSS"),
            (&[0x62, 0xf3, 0x6d, 0x89, 0x51, 0x00, 0x03][..], "VRANGESS"),
            (&[0x62, 0xf1, 0x6e, 0x89, 0x5a, 0x00][..], "VCVTSS2SD"),
            (&[0x62, 0xf1, 0x6e, 0x09, 0xc2, 0x10, 0x04][..], "VCMPSS"),
            (
                &[0x62, 0xf3, 0x7d, 0x09, 0x67, 0x10, 0x04][..],
                "VFPCLASSSS",
            ),
        ] {
            let (name, recording) = lift_non_admitted_bytes_for_test(bytes);
            assert_eq!(name, expected);
            assert_eq!(conditional_loads(&recording), 1, "{expected}");
            assert!(!recording
                .actions
                .iter()
                .any(|action| matches!(action, SemanticAction::Load { .. })));
        }

        // Scalar moves distinguish masked load, masked store, and register
        // merge. Loads zero upper lanes; stores are predicated memory events.
        let (name, move_reg) =
            lift_non_admitted_bytes_for_test(&[0x62, 0xf1, 0x6e, 0x09, 0x10, 0xc3]);
        assert_eq!(name, "VMOVSS");
        assert_eq!(insert_base(&move_reg), Some(regmap::VEC_BASE + 2));
        let (name, move_load) =
            lift_non_admitted_bytes_for_test(&[0x62, 0xf1, 0x7e, 0x89, 0x10, 0x00]);
        assert_eq!(name, "VMOVSS");
        assert_eq!(conditional_loads(&move_load), 1);
        let (name, move_store) =
            lift_non_admitted_bytes_for_test(&[0x62, 0xf1, 0x7e, 0x09, 0x11, 0x18]);
        assert_eq!(name, "VMOVSS");
        assert!(move_store
            .actions
            .iter()
            .any(|action| matches!(action, SemanticAction::StoreCond { .. })));

        let (name, sqrt) = lift_non_admitted_bytes_for_test(&[0x62, 0xf1, 0x6e, 0x09, 0x51, 0xc3]);
        assert_eq!(name, "VSQRTSS");
        assert_eq!(insert_base(&sqrt), Some(regmap::VEC_BASE + 2));
    }

    #[test]
    fn reviewed_scalar_evex_fp_catalog_has_compositional_providers() {
        // Keep the decoder inventory coupled to the reviewed FP32/FP64 scalar
        // surface. This catches a newly added iced encoding silently landing on
        // a table-only/opaque route, while the byte tests above exercise the
        // distinct merge, zero, destructive-FMA, K-destination, load, and store
        // shapes. AVX-512 FP16 scalars, the AVX512ER scalar approximations
        // (structured opaque boundaries), and the four-register-block
        // V4FMADDSS/V4FNMADDSS are covered elsewhere and not claimed here.
        const REVIEWED: &[&str] = &[
            "VMOVSS",
            "VMOVSD",
            "VSQRTSS",
            "VSQRTSD",
            "VADDSS",
            "VADDSD",
            "VSUBSS",
            "VSUBSD",
            "VMULSS",
            "VMULSD",
            "VDIVSS",
            "VDIVSD",
            "VMINSS",
            "VMINSD",
            "VMAXSS",
            "VMAXSD",
            "VCVTSS2SD",
            "VCVTSD2SS",
            "VSCALEFSS",
            "VSCALEFSD",
            "VGETEXPSS",
            "VGETEXPSD",
            "VRCP14SS",
            "VRCP14SD",
            "VRSQRT14SS",
            "VRSQRT14SD",
            "VRNDSCALESS",
            "VRNDSCALESD",
            "VGETMANTSS",
            "VGETMANTSD",
            "VRANGESS",
            "VRANGESD",
            "VFIXUPIMMSS",
            "VFIXUPIMMSD",
            "VREDUCESS",
            "VREDUCESD",
            "VCMPSS",
            "VCMPSD",
            "VFPCLASSSS",
            "VFPCLASSSD",
            "VFMADD132SS",
            "VFMADD132SD",
            "VFMADD213SS",
            "VFMADD213SD",
            "VFMADD231SS",
            "VFMADD231SD",
            "VFMSUB132SS",
            "VFMSUB132SD",
            "VFMSUB213SS",
            "VFMSUB213SD",
            "VFMSUB231SS",
            "VFMSUB231SD",
            "VFNMADD132SS",
            "VFNMADD132SD",
            "VFNMADD213SS",
            "VFNMADD213SD",
            "VFNMADD231SS",
            "VFNMADD231SD",
            "VFNMSUB132SS",
            "VFNMSUB132SD",
            "VFNMSUB213SS",
            "VFNMSUB213SD",
            "VFNMSUB231SS",
            "VFNMSUB231SD",
        ];

        let catalog = decoder_catalog();
        for mnemonic in REVIEWED {
            assert!(
                programs::program_for(mnemonic).is_some(),
                "{mnemonic} lost its compositional provider"
            );
            let encodings: Vec<_> = catalog
                .iter()
                .filter(|entry| entry.mnemonic == *mnemonic && entry.encoding.starts_with("EVEX_"))
                .collect();
            assert!(!encodings.is_empty(), "no EVEX encoding for {mnemonic}");
            for encoding in encodings {
                assert!(
                    encoding.semantic_index.is_some(),
                    "{} no longer maps to the semantic table",
                    encoding.encoding
                );
            }
        }
    }

    /// `sete al` (0F 94 C0) → collapsed to the SETcc entry, with the Eq predicate
    /// evaluated from the flags.
    #[test]
    fn setcc_family_collapses_to_one_entry() {
        let (name, rec) = lift_bytes(&[0x0F, 0x94, 0xC0]);
        assert_eq!(name, "SETcc");
        // eval_cond(Eq) reads the zero flag → a register read of ZF appears.
        assert!(
            rec.actions
                .iter()
                .any(|a| matches!(a, SemanticAction::Convert { .. })),
            "SETcc zero-extends the condition bit"
        );
    }

    /// `rep movsb` (F3 A4): `MOVSB` collapses onto the `MOVS` table entry, the REP
    /// prefix surfaces on the `InsnView`, and the whole thing lifts (via the ported
    /// `MOVS` program) to a `ControlEffect::Rep` loop — the REP path end-to-end.
    #[test]
    fn rep_movsb_collapses_and_loops() {
        let dec = IcedX86Decoder;
        let insn = dec
            .decode(&[0xF3, 0xA4], 0x1000, &decode_context(LONG64))
            .expect("decodes")
            .instruction;
        let idx = sem_index(insn.instruction()).expect("mnemonic in table");
        let entry = lookup(X86_SEMANTICS, idx).expect("valid index");
        assert_eq!(entry.mnemonic, "MOVS", "MOVSB collapses onto MOVS");
        assert!(insn.rep_prefix().is_some(), "REP prefix surfaced");

        let mut rec = ActionRecorder::new();
        let profile = profile_of(LONG64).unwrap();
        let mut state = NoState;
        let effect = {
            let mut ctx = LiftCtx {
                emitter: &mut rec,
                arch: &X86_MANIFEST,
                mode: LONG64,
                profile,
                insn_va: insn.address(),
                next_va: insn.next_address(),
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            crate::x86::lift(&mut ctx, &insn, entry).expect("decoded instruction must lift")
        };
        assert_eq!(
            effect.kind(),
            ControlTransferKind::Repeat,
            "rep movsb → a driver loop"
        );
    }

    /// String instructions size their pointer and count registers by the
    /// address-size attribute, which `67` toggles: SI/DI/CX under a 16-bit
    /// address size, ESI/EDI/ECX under 32, RSI/RDI/RCX under 64. The upper
    /// pointer bits are preserved (sub-32-bit writes merge), so the offset
    /// wraps at the address size, and the access address is that offset
    /// zero-extended to the linear width (at least 32 bits).
    #[test]
    fn string_ops_use_address_size_pointer_and_count_registers() {
        // (mode, bytes, mnemonic, pointer/count bits, linear address bits)
        let cases: &[(architectura_core::CpuMode, &[u8], &str, u16, u16)] = &[
            (PROT32, &[0x67, 0xa4], "MOVS", 16, 32),
            (PROT32, &[0x67, 0xaa], "STOS", 16, 32),
            (PROT32, &[0x67, 0xab], "STOS", 16, 32),
            (PROT32, &[0x67, 0xac], "LODS", 16, 32),
            (PROT32, &[0x67, 0xa6], "CMPS", 16, 32),
            (PROT32, &[0x67, 0xae], "SCAS", 16, 32),
            (PROT32, &[0x67, 0xf3, 0xaa], "STOS", 16, 32),
            (PROT32, &[0x67, 0xf3, 0xa4], "MOVS", 16, 32),
            (PROT32, &[0x67, 0xf3, 0xae], "SCAS", 16, 32),
            (PROT32, &[0xf3, 0x67, 0xa5], "MOVS", 16, 32),
            (PROT32, &[0xf3, 0xa4], "MOVS", 32, 32),
            (PROT32, &[0xaa], "STOS", 32, 32),
            (REAL16, &[0xa4], "MOVS", 16, 32),
            (REAL16, &[0x67, 0xa4], "MOVS", 32, 32),
            (REAL16, &[0x67, 0xf3, 0xaa], "STOS", 32, 32),
            (LONG64, &[0x67, 0xa4], "MOVS", 32, 64),
            (LONG64, &[0x67, 0xf3, 0xab], "STOS", 32, 64),
            (LONG64, &[0xf3, 0xa4], "MOVS", 64, 64),
        ];
        for &(mode, bytes, mnemonic, pointer_bits, mode_bits) in cases {
            let insn = IcedX86Decoder
                .decode(bytes, 0x1000, &decode_context(mode))
                .expect("decodes")
                .instruction;
            let entry = lookup(X86_SEMANTICS, sem_index(insn.instruction()).unwrap()).unwrap();
            assert_eq!(entry.mnemonic, mnemonic, "{bytes:02x?}");
            let lift_with = |rec: &mut ActionRecorder, body: Option<_>| {
                let mut state = NoState;
                let mut ctx = LiftCtx {
                    emitter: rec,
                    arch: &X86_MANIFEST,
                    mode,
                    profile: profile_of(mode).unwrap(),
                    insn_va: insn.address(),
                    next_va: insn.next_address(),
                    image: None,
                    binary_mode: BinaryMode::Image,
                    arch_state: &mut state,
                };
                match body {
                    None => Some(crate::x86::lift(&mut ctx, &insn, entry).expect("lifts")),
                    Some((program, carried)) => {
                        architectura_core::run_program(program, &mut ctx, &insn, carried)
                            .expect("REP body runs");
                        None
                    }
                }
            };
            let mut rec = ActionRecorder::new();
            let control = lift_with(&mut rec, None).unwrap();
            // A REP form records only its loop head here; replay the iteration
            // (the latch for REPE/REPNE SCAS/CMPS, whose body is empty).
            if let Some(repeat) = control.repeat() {
                let latch_count_bits: Vec<_> = rec
                    .actions
                    .iter()
                    .filter_map(|action| match action {
                        SemanticAction::Compare {
                            a: ValueRef::Reg(reg),
                            ..
                        } if reg.id.cid == regmap::RCX => Some(reg.bits),
                        _ => None,
                    })
                    .collect();
                assert_eq!(
                    latch_count_bits,
                    vec![pointer_bits],
                    "{mode:?} {bytes:02x?}"
                );
                let parts = repeat.body();
                let iteration = if matches!(mnemonic, "SCAS" | "CMPS") {
                    parts.latch
                } else {
                    parts.body
                };
                let (program, carried) = (iteration, parts.entry);
                rec = ActionRecorder::new();
                lift_with(&mut rec, Some((program, &carried)));
            }
            let mut pointer_writes = 0;
            for action in &rec.actions {
                match action {
                    SemanticAction::WriteReg { reg, .. }
                        if reg.id.role == architectura_core::RegisterRole::Physical
                            && matches!(reg.id.cid, regmap::RSI | regmap::RDI | regmap::RCX) =>
                    {
                        assert_eq!(reg.bits, pointer_bits, "{mode:?} {bytes:02x?} {reg:?}");
                        pointer_writes += 1;
                    }
                    SemanticAction::Load { request, .. }
                    | SemanticAction::Store { request, .. } => {
                        assert_eq!(request.address_width_bits, mode_bits, "{bytes:02x?}");
                    }
                    _ => {}
                }
            }
            assert!(
                pointer_writes > 0,
                "{mode:?} {bytes:02x?} steps its pointer"
            );
            // The pointer is read at the address size and fitted once to the
            // mode's width for the access.
            let fitted = rec
                .actions
                .iter()
                .any(|action| matches!(action, SemanticAction::Convert { .. }));
            assert_eq!(fitted, pointer_bits != mode_bits, "{mode:?} {bytes:02x?}");
        }
    }

    /// `paddw xmm0, xmm1` (66 0F FD C1) → the new `PADDW` table row → its VecBinOp
    /// program → per-lane adds. The SSE expansion, decoded end-to-end.
    #[test]
    fn sse_paddw_decodes_and_lifts() {
        let (name, rec) = lift_bytes(&[0x66, 0x0F, 0xFD, 0xC1]);
        assert_eq!(name, "PADDW");
        assert!(rec
            .actions
            .iter()
            .any(|a| matches!(a, SemanticAction::BinOp { op: BinOp::Add, .. })));
    }

    #[test]
    fn system_state_programs_decode_and_lift_end_to_end() {
        let (name, rdtsc) = lift_bytes(&[0x0F, 0x31]);
        assert_eq!(name, "RDTSC");
        assert_eq!(
            rdtsc
                .actions
                .iter()
                .filter(|action| matches!(action, SemanticAction::Choice { .. }))
                .count(),
            1,
            "RDTSC observes one correlated TSC value before splitting it"
        );
        assert!(!rdtsc
            .actions
            .iter()
            .any(|action| matches!(action, SemanticAction::Fence { .. })));

        let (name, rdtscp) = lift_bytes(&[0x0F, 0x01, 0xF9]);
        assert_eq!(name, "RDTSCP");
        let tsd_check = rdtscp
            .actions
            .iter()
            .position(|action| matches!(action, SemanticAction::TrapIf { kind, .. } if kind.name == "#GP"))
            .expect("RDTSCP checks CR4.TSD at CPL > 0");
        let fence = rdtscp
            .actions
            .iter()
            .position(|action| {
                matches!(
                    action,
                    SemanticAction::Fence { request }
                        if request.access == architectura_core::FenceAccess::Reads
                            && request.ordering == architectura_core::MemoryOrdering::Acquire
                )
            })
            .expect("RDTSCP orders earlier reads");
        assert!(tsd_check < fence, "a faulting RDTSCP orders nothing");
        assert!(!rdtscp.actions[..fence]
            .iter()
            .any(|action| matches!(action, SemanticAction::Choice { .. })));
        assert_eq!(
            rdtscp
                .actions
                .iter()
                .filter(|action| matches!(action, SemanticAction::Choice { .. }))
                .count(),
            2,
            "RDTSCP observes TSC and TSC_AUX independently"
        );

        let (name, rdpid) = lift_bytes(&[0xF3, 0x0F, 0xC7, 0xF8]);
        assert_eq!(name, "RDPID");
        assert!(
            rdpid.actions.iter().any(|action| matches!(
                action,
                SemanticAction::WriteReg { reg, .. }
                    if reg.id.cid == regmap::RAX && reg.bits == 64
            )),
            "unexpected RDPID action stream: {:?}",
            rdpid.actions
        );
        assert!(
            rdpid
                .actions
                .iter()
                .any(|action| matches!(action, SemanticAction::Convert { to_bits: 64, .. })),
            "RDPID must zero-extend the 32-bit TSC_AUX value into r64"
        );

        let (name, cpuid) = lift_bytes(&[0x0F, 0xA2]);
        assert_eq!(name, "CPUID");
        assert!(cpuid.actions.iter().any(|action| matches!(
            action,
            SemanticAction::IntrinsicMulti {
                descriptor,
                dsts,
                args,
                ..
            } if descriptor.identity.name == "x86.cpuid" && dsts.len() == 4 && args.len() == 2
        )));

        let (name, rdmsr) = lift_bytes(&[0x0F, 0x32]);
        assert_eq!(name, "RDMSR");
        assert!(rdmsr.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Intrinsic {
                descriptor,
                args,
                dst: Some(_),
                ..
            } if descriptor.identity.name == "x86.rdmsr"
                && matches!(args.as_slice(), [ValueRef::Reg(reg)]
                    if reg.id.cid == regmap::RCX && reg.bits == 32)
        )));
        for output in [regmap::RAX, regmap::RDX] {
            assert!(rdmsr.actions.iter().any(|action| matches!(
                action,
                SemanticAction::WriteReg { reg, .. }
                    if reg.id.cid == output && reg.bits == 32
            )));
        }

        let (name, wrmsr) = lift_bytes(&[0x0F, 0x30]);
        assert_eq!(name, "WRMSR");
        assert!(wrmsr.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Intrinsic {
                descriptor, args, dst: None, ..
            } if descriptor.identity.name == "x86.wrmsr"
                && matches!(args.as_slice(),
                    [ValueRef::Reg(selector), ValueRef::Reg(lo), ValueRef::Reg(hi)]
                    if selector.id.cid == regmap::RCX && selector.bits == 32
                        && lo.id.cid == regmap::RAX && lo.bits == 32
                        && hi.id.cid == regmap::RDX && hi.bits == 32)
        )));

        let (name, rdpmc) = lift_bytes(&[0x0F, 0x33]);
        assert_eq!(name, "RDPMC");
        assert!(rdpmc.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Intrinsic { descriptor, args, .. }
                if descriptor.identity.name == "x86.rdpmc"
                    && matches!(args.as_slice(), [ValueRef::Reg(reg)]
                        if reg.id.cid == regmap::RCX && reg.bits == 32)
        )));

        let (name, invlpg) = lift_bytes(&[0x0F, 0x01, 0x38]);
        assert_eq!(name, "INVLPG");
        assert!(invlpg.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Intrinsic { descriptor, args, .. }
                if descriptor.identity.name == "x86.invlpg"
                    && args.len() == 1
                    && descriptor.inputs[0].role == architectura_core::OpaqueInputRole::Address
        )));
        assert!(!invlpg.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Load { .. } | SemanticAction::Store { .. }
        )));

        let (name, lidt) = lift_bytes(&[0x0F, 0x01, 0x18]);
        assert_eq!(name, "LIDT");
        assert!(lidt.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Load { request, .. } if request.data_width_bits == 80
        )));
        assert!(lidt.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Intrinsic { descriptor, args, .. }
                if descriptor.identity.name == "x86.lidt" && args.len() == 1
        )));

        let (name, sidt) = lift_bytes(&[0x0F, 0x01, 0x08]);
        assert_eq!(name, "SIDT");
        assert!(sidt.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Store { request, .. } if request.data_width_bits == 80
        )));

        let (name, invept) = lift_bytes(&[0x66, 0x0F, 0x38, 0x80, 0x00]);
        assert_eq!(name, "INVEPT");
        assert!(invept.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Load { request, .. } if request.data_width_bits == 128
        )));
        assert!(invept.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Intrinsic { descriptor, args, .. }
                if descriptor.identity.name == "x86.invept"
                    && args.len() == 2
                    && descriptor.clobbers_all_flags()
        )));

        let (name, vmfunc) = lift_bytes(&[0x0F, 0x01, 0xD4]);
        assert_eq!(name, "VMFUNC");
        assert!(vmfunc.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Intrinsic { descriptor, args, .. }
                if descriptor.identity.name == "x86.vmfunc"
                    && matches!(args.as_slice(), [ValueRef::Reg(function), ValueRef::Reg(index)]
                        if function.id.cid == regmap::RAX && function.bits == 32
                            && index.id.cid == regmap::RCX && index.bits == 32)
        )));

        let (name, vmrun) = lift_bytes(&[0x0F, 0x01, 0xD8]);
        assert_eq!(name, "VMRUN");
        assert!(vmrun.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Intrinsic { descriptor, args, .. }
                if descriptor.identity.name == "x86.vmrun"
                    && descriptor.control == architectura_core::OpaqueControlBehavior::Unknown
                    && matches!(args.as_slice(), [ValueRef::Reg(vmcb)]
                        if vmcb.id.cid == regmap::RAX && vmcb.bits == 64)
        )));

        let (name, mov_to_cr3) = lift_bytes(&[0x0F, 0x22, 0xD8]);
        assert_eq!(name, "MOV_TO_CR");
        assert!(mov_to_cr3.actions.iter().any(|action| matches!(
            action,
            SemanticAction::WriteReg { reg, value: ValueRef::Reg(source), .. }
                if reg.id.role == architectura_core::RegisterRole::System
                    && reg.id.cid == regmap::CR_BASE + 3
                    && source.id.cid == regmap::RAX
        )));

        let (name, mov_from_cr3) = lift_bytes(&[0x0F, 0x20, 0xD8]);
        assert_eq!(name, "MOV_FROM_CR");
        assert!(mov_from_cr3.actions.iter().any(|action| matches!(
            action,
            SemanticAction::WriteReg { reg, value: ValueRef::Reg(source), .. }
                if reg.id.cid == regmap::RAX
                    && source.id.role == architectura_core::RegisterRole::System
                    && source.id.cid == regmap::CR_BASE + 3
        )));

        let (name, mov_to_dr0) = lift_bytes(&[0x0F, 0x23, 0xC0]);
        assert_eq!(name, "MOV_TO_DR");
        assert!(mov_to_dr0.actions.iter().any(|action| matches!(
            action,
            SemanticAction::WriteReg { reg, .. }
                if reg.id.role == architectura_core::RegisterRole::System
                    && reg.id.cid == regmap::DR_BASE
        )));

        let (name, mov_to_ds) = lift_bytes(&[0x8E, 0xD8]);
        assert_eq!(name, "MOV");
        assert!(mov_to_ds.actions.iter().any(|action| matches!(
            action,
            SemanticAction::WriteReg { reg, .. }
                if reg.id.role == architectura_core::RegisterRole::System
                    && reg.id.cid == regmap::SEG_BASE + 3
                    && reg.bits == 16
        )));

        let (name, invpcid) = lift_bytes(&[0x66, 0x0F, 0x38, 0x82, 0x00]);
        assert_eq!(name, "INVPCID");
        assert!(invpcid.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Load { request, .. } if request.data_width_bits == 128
        )));
        assert!(invpcid.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Intrinsic { descriptor, args, .. }
                if descriptor.identity.name == "x86.invpcid" && args.len() == 2
        )));

        let (name, xsave) = lift_bytes(&[0x0F, 0xAE, 0x20]);
        assert_eq!(name, "XSAVE");
        assert!(xsave.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Intrinsic { descriptor, args, .. }
                if descriptor.identity.name == "x86.xsave"
                    && descriptor.identity.revision == 2
                    && args.len() == 6
                    && matches!(descriptor.memory, architectura_core::OpaqueMemoryBehavior::Events(_))
        )));
        assert!(!xsave.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Load { .. } | SemanticAction::Store { .. }
        )));
        assert!(xsave.actions.iter().any(|action| matches!(
            action,
            SemanticAction::LoadCond { request, .. } if request.data_width_bits == 64
        )));
        assert!(xsave.actions.iter().any(|action| matches!(
            action,
            SemanticAction::StoreCond { request, .. } if request.data_width_bits == 64
        )));

        let (name, cli) = lift_bytes(&[0xFA]);
        assert_eq!(name, "CLI");
        assert!(cli
            .actions
            .iter()
            .any(|action| matches!(action, SemanticAction::Intrinsic { .. })));
        assert!(cli
            .actions
            .iter()
            .any(|action| matches!(action, SemanticAction::WriteReg { .. })));

        let (name, stac) = lift_bytes(&[0x0F, 0x01, 0xCB]);
        assert_eq!(name, "STAC");
        assert!(stac
            .actions
            .iter()
            .any(|action| matches!(action, SemanticAction::Intrinsic { .. })));
        assert!(stac
            .actions
            .iter()
            .any(|action| matches!(action, SemanticAction::WriteReg { .. })));

        let (name, prefetch) = lift_bytes(&[0x0F, 0x18, 0x08]);
        assert_eq!(name, "PREFETCHT0");
        assert!(prefetch.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Intrinsic { descriptor, args, .. }
                if descriptor.identity.name == "x86.prefetch"
                    && args.len() == 1
                    && matches!(&descriptor.memory,
                        architectura_core::OpaqueMemoryBehavior::Events(events)
                            if events.len() == 1
                                && events[0].class
                                    == architectura_core::MemoryAccessClass::Prefetch)
        )));
        assert!(!prefetch.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Load { .. } | SemanticAction::Store { .. }
        )));

        let (name, clflush) = lift_bytes(&[0x0F, 0xAE, 0x38]);
        assert_eq!(name, "CLFLUSH");
        assert!(clflush.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Intrinsic { descriptor, args, .. }
                if descriptor.identity.name == "x86.clflush"
                    && args.len() == 1
                    && matches!(&descriptor.memory,
                        architectura_core::OpaqueMemoryBehavior::Events(events)
                            if events.len() == 1
                                && events[0].class
                                    == architectura_core::MemoryAccessClass::CacheMaintenance)
        )));
        assert!(!clflush.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Load { .. } | SemanticAction::Store { .. }
        )));

        let (name, swapgs) = lift_bytes(&[0x0F, 0x01, 0xF8]);
        assert_eq!(name, "SWAPGS");
        assert!(swapgs
            .actions
            .iter()
            .any(|action| matches!(action, SemanticAction::Intrinsic { .. })));
        assert!(swapgs
            .actions
            .iter()
            .any(|action| matches!(action, SemanticAction::WriteReg { .. })));

        let (name, gs_load) = lift_bytes(&[0x65, 0x48, 0x8B, 0x04, 0x25, 0, 0, 0, 0]);
        assert_eq!(name, "MOV");
        assert!(gs_load.actions.iter().any(|action| matches!(
            action,
            SemanticAction::BinOp {
                op: BinOp::Add,
                a: ValueRef::Reg(base),
                ..
            } | SemanticAction::BinOp {
                op: BinOp::Add,
                b: ValueRef::Reg(base),
                ..
            } if base.id.role == architectura_core::RegisterRole::System
                && base.id.cid == regmap::GS_BASE
                && base.bits == 64
        )));

        let (name, syscall_control, syscall) = lift_control_bytes_in_mode(&[0x0F, 0x05], LONG64);
        assert_eq!(name, "SYSCALL");
        assert_eq!(syscall_control.kind(), ControlTransferKind::Jump);
        assert!(syscall.actions.iter().any(|action| matches!(
            action,
            SemanticAction::WriteReg {
                reg,
                value: ValueRef::Imm { value: 0x1002, bits: 64 },
                ..
            } if reg.id.cid == regmap::RCX
        )));

        let (name, iret_control, iret) = lift_control_bytes_in_mode(&[0x48, 0xCF], LONG64);
        assert_eq!(name, "IRETQ");
        assert_eq!(iret_control.kind(), ControlTransferKind::Return);
        assert!(iret.actions.iter().any(|action| matches!(
            action,
            SemanticAction::IntrinsicMulti { descriptor, args, dsts, .. }
                if descriptor.identity.name == "x86.iret"
                    && dsts.len() == 2
                    && matches!(args.as_slice(), [ValueRef::Reg(sp)]
                        if sp.id.cid == regmap::RSP && sp.bits == 64)
                    && matches!(descriptor.memory, architectura_core::OpaqueMemoryBehavior::Events(_))
        )));

        let (name, hlt_control, hlt) = lift_control_bytes_in_mode(&[0xF4], LONG64);
        assert_eq!(name, "HLT");
        assert_eq!(hlt_control.kind(), ControlTransferKind::Stop);
        assert!(hlt.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Intrinsic { descriptor, args, dst: None, .. }
                if descriptor.identity.name == "x86.hlt" && args.is_empty()
        )));

        let (name, pushfq) = lift_bytes(&[0x9C]);
        assert_eq!(name, "PUSHFQ");
        assert!(pushfq.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Store { request, .. } if request.data_width_bits == 64
        )));
        let (name, popfq) = lift_bytes(&[0x9D]);
        assert_eq!(name, "POPFQ");
        assert!(popfq.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Load { request, .. } if request.data_width_bits == 64
        )));
        let (name, pushf) = lift_bytes(&[0x66, 0x9C]);
        assert_eq!(name, "PUSHF");
        assert!(pushf.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Store { request, .. } if request.data_width_bits == 16
        )));
        let (name, popf) = lift_bytes(&[0x66, 0x9D]);
        assert_eq!(name, "POPF");
        assert!(popf.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Load { request, .. } if request.data_width_bits == 16
        )));
        let (name, pushfd) = lift_bytes_in_mode(&[0x9C], PROT32);
        assert_eq!(name, "PUSHFD");
        assert!(pushfd.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Store { request, .. } if request.data_width_bits == 32
        )));
        let (name, popfd) = lift_bytes_in_mode(&[0x9D], PROT32);
        assert_eq!(name, "POPFD");
        assert!(popfd.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Load { request, .. } if request.data_width_bits == 32
        )));

        let (name, ldmxcsr_result, ldmxcsr) = try_lift_bytes(&[0x0F, 0xAE, 0x10]);
        assert_eq!(name, "LDMXCSR");
        assert!(ldmxcsr_result.is_ok());
        assert!(ldmxcsr.actions.iter().any(|action| matches!(
            action, SemanticAction::TrapIf { kind, .. } if kind.name == "#GP"
        )));
        // STMXCSR publishes MXCSR's control *and status* halves. Every
        // admitted floating-point route now folds the IEEE status it raises
        // into MXCSR (an unbound status keeps a route Partial and refused, and
        // FP opaque boundaries declare their own MXCSR effects), so the stored
        // image is the modeled register. Bit 17 (AMD MXCSR.MM) follows the
        // CPU's MXCSR_MASK. Bits 31:18 and 16 store as zero.
        let (name, stmxcsr_result, stmxcsr) = try_lift_bytes(&[0x0F, 0xAE, 0x18]);
        assert_eq!(name, "STMXCSR");
        assert!(stmxcsr_result.is_ok(), "{stmxcsr_result:?}");
        assert!(stmxcsr.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Store { request, .. } if request.data_width_bits == 32
        )));
        assert!(stmxcsr.actions.iter().any(|action| matches!(
            action,
            SemanticAction::BinOp { op: BinOp::And, a: ValueRef::Reg(mask), .. }
                if mask.id.cid == regmap::MXCSR_MASK
        )));
    }

    /// Lift `bytes` in `mode` and return the alignment guards it emitted, as
    /// `(mask applied to the address's low byte, waived by MXCSR.MM)`, plus
    /// the recording.
    fn alignment_guards(
        bytes: &[u8],
        mode: architectura_core::CpuMode,
    ) -> (String, Vec<(u64, bool)>, ActionRecorder) {
        let (name, rec) = lift_bytes_in_mode(bytes, mode);
        let producer = |value: &ValueRef| -> Option<&SemanticAction> {
            let ValueRef::Temp(id) = value else {
                return None;
            };
            rec.actions.iter().find(|action| match action {
                SemanticAction::BinOp { dst, .. } | SemanticAction::Compare { dst, .. } => {
                    dst == id
                }
                _ => false,
            })
        };
        // Trace each alignment #GP back through `[and(_, MM clear)] ←
        // ne(and(low_byte, mask), 0)` to its mask.
        let guards = rec
            .actions
            .iter()
            .filter_map(|action| match action {
                SemanticAction::TrapIf { cond, kind }
                | SemanticAction::TrapIfWithErrorCode { cond, kind, .. }
                    if kind.name == "#GP"
                        && kind.trigger == architectura_core::FaultTrigger::Alignment =>
                {
                    Some(cond)
                }
                _ => None,
            })
            .map(|cond| {
                let mut source = producer(cond);
                let mut waived = false;
                if let Some(SemanticAction::BinOp {
                    op: BinOp::And,
                    a,
                    bits: 1,
                    ..
                }) = source
                {
                    waived = true;
                    source = producer(a);
                }
                let Some(SemanticAction::Compare { a, .. }) = source else {
                    panic!("{name}: alignment #GP without an offset compare");
                };
                let Some(SemanticAction::BinOp {
                    op: BinOp::And,
                    b: ValueRef::Imm { value, bits: 8 },
                    ..
                }) = producer(a)
                else {
                    panic!("{name}: alignment #GP without a low-byte mask");
                };
                (*value, waived)
            })
            .collect::<Vec<_>>();
        if guards.iter().any(|&(_, waived)| waived) {
            assert!(rec.actions.iter().any(|action| matches!(
                action,
                SemanticAction::BinOp {
                    op: BinOp::And,
                    a: ValueRef::Reg(reg),
                    b: ValueRef::Imm { value: 0x2_0000, bits: 32 },
                    ..
                } if reg.id.cid == regmap::MXCSR
            )));
        }
        (name, guards, rec)
    }

    #[test]
    fn alignment_guards_follow_the_architectural_exception_classes() {
        // Explicitly aligned moves: full-width natural alignment, never waived.
        for (bytes, mode, mnemonic, mask) in [
            (&[0x0f, 0x28, 0x00][..], LONG64, "MOVAPS", 15), // movaps xmm0,[rax]
            (&[0x0f, 0x29, 0x00][..], LONG64, "MOVAPS", 15), // movaps [rax],xmm0
            (&[0x66, 0x0f, 0x6f, 0x00][..], LONG64, "MOVDQA", 15),
            (&[0x66, 0x0f, 0xe7, 0x00][..], LONG64, "MOVNTDQ", 15),
            (&[0x66, 0x0f, 0x38, 0x2a, 0x00][..], LONG64, "MOVNTDQA", 15),
            (&[0xc5, 0xfc, 0x28, 0x00][..], LONG64, "VMOVAPS", 31), // ymm
            (&[0xc5, 0xfd, 0x29, 0x00][..], LONG64, "VMOVAPD", 31), // ymm store
            (&[0xc5, 0xfd, 0x6f, 0x00][..], LONG64, "VMOVDQA", 31),
            (&[0xc5, 0xf8, 0x28, 0x00][..], LONG64, "VMOVAPS", 15), // xmm
            (
                &[0x62, 0xf1, 0x7c, 0x48, 0x28, 0x00][..],
                LONG64,
                "VMOVAPS",
                63,
            ), // zmm
            (
                &[0x62, 0xf1, 0xfd, 0x48, 0x6f, 0x00][..],
                LONG64,
                "VMOVDQA64",
                63,
            ),
            (
                &[0x62, 0xf1, 0x7c, 0xc9, 0x28, 0x00][..],
                LONG64,
                "VMOVAPS",
                63,
            ), // zmm masked zeroing load
            (
                &[0x62, 0xf1, 0xfd, 0x49, 0x7f, 0x00][..],
                LONG64,
                "VMOVDQA64",
                63,
            ), // zmm masked store
            (&[0xc5, 0xfc, 0x2b, 0x00][..], LONG64, "VMOVNTPS", 31),
            (&[0x0f, 0x28, 0x00][..], PROT32, "MOVAPS", 15),
        ] {
            let (name, guards, rec) = alignment_guards(bytes, mode);
            assert_eq!(name, mnemonic, "{bytes:02x?}");
            assert_eq!(guards, vec![(mask, false)], "{name} {bytes:02x?}");
            // The guard precedes every access and architectural write.
            let trap = rec
                .actions
                .iter()
                .position(|action| {
                    matches!(
                        action,
                        SemanticAction::TrapIf { kind, .. }
                            if kind.trigger == architectura_core::FaultTrigger::Alignment
                    )
                })
                .unwrap();
            if matches!(
                name.as_str(),
                "MOVAPS" | "MOVDQA" | "VMOVAPS" | "VMOVAPD" | "VMOVDQA" | "VMOVDQA64"
            ) {
                for fault in ["#UD", "#NM"] {
                    assert!(
                        rec.actions[..trap].iter().any(|action| matches!(
                            action, SemanticAction::TrapIf { kind, .. } if kind.name == fault
                        )),
                        "{name}: {fault} must precede alignment"
                    );
                }
            }
            assert!(
                rec.actions[..trap].iter().all(|action| !matches!(
                    action,
                    SemanticAction::Load { .. }
                        | SemanticAction::LoadCond { .. }
                        | SemanticAction::Store { .. }
                        | SemanticAction::StoreCond { .. }
                        | SemanticAction::WriteReg { .. }
                        | SemanticAction::Intrinsic { .. }
                        | SemanticAction::IntrinsicMulti { .. }
                )),
                "{name}: guard must precede accesses"
            );
        }
        // MOVDIR64B reads an unaligned source but checks the distinct
        // destination address before invoking the direct-store operation.
        let (_, guards, direct) = alignment_guards(&[0x66, 0x0f, 0x38, 0xf8, 0x01], LONG64);
        assert_eq!(guards, [(63, false)]);
        let alignment_fault = direct.actions.iter().position(|action| matches!(
            action,
            SemanticAction::TrapIfWithErrorCode { kind, error_code: ValueRef::Imm { value: 0, .. }, .. }
                if kind.trigger == architectura_core::FaultTrigger::Alignment
        )).unwrap();
        let direct_store = direct.actions.iter().position(|action| matches!(
            action,
            SemanticAction::Intrinsic { descriptor, .. } if descriptor.identity.name == "x86.movdir64b"
        )).unwrap();
        assert!(alignment_fault < direct_store);
        // Legacy-SSE m128 forms (exception types 2/4): 16 bytes, waivable by
        // AMD MXCSR.MM.
        for (bytes, mode, mnemonic) in [
            (&[0x0f, 0x58, 0x00][..], LONG64, "ADDPS"),
            (&[0x66, 0x0f, 0xfe, 0x00][..], LONG64, "PADDD"),
            (&[0x66, 0x0f, 0x70, 0x00, 0x1b][..], LONG64, "PSHUFD"),
            (&[0x66, 0x0f, 0x38, 0xdc, 0x00][..], LONG64, "AESENC"),
            (&[0x0f, 0x51, 0x00][..], LONG64, "SQRTPS"),
            (&[0x0f, 0x58, 0x00][..], PROT32, "ADDPS"),
        ] {
            let (name, guards, _) = alignment_guards(bytes, mode);
            assert_eq!(name, mnemonic, "{bytes:02x?}");
            assert_eq!(guards, vec![(15, true)], "{name} {bytes:02x?}");
        }
        // Unaligned forms: no guard at all.
        for (bytes, mnemonic) in [
            (&[0x0f, 0x10, 0x00][..], "MOVUPS"),
            (&[0xf3, 0x0f, 0x6f, 0x00][..], "MOVDQU"),
            (&[0xf2, 0x0f, 0xf0, 0x00][..], "LDDQU"),
            (&[0x66, 0x0f, 0x3a, 0x63, 0x00, 0x00][..], "PCMPISTRI"),
            (&[0xf3, 0x0f, 0x58, 0x00][..], "ADDSS"),
            (&[0x0f, 0x16, 0x00][..], "MOVHPS"),
            (&[0x66, 0x0f, 0x38, 0x30, 0x00][..], "PMOVZXBW"),
            (&[0xc5, 0xfc, 0x58, 0x00][..], "VADDPS"),
            (&[0xc5, 0xfc, 0x10, 0x00][..], "VMOVUPS"),
            (&[0x0f, 0x58, 0xc1][..], "ADDPS"),  // register source
            (&[0x0f, 0x28, 0xc1][..], "MOVAPS"), // register source
            (&[0x0f, 0xfe, 0x00][..], "PADDD"),  // MMX m64
        ] {
            let (name, guards, _) = alignment_guards(bytes, LONG64);
            assert_eq!(name, mnemonic, "{bytes:02x?}");
            assert!(guards.is_empty(), "{name} {bytes:02x?}: {guards:?}");
        }
    }

    /// Every admitted decoder form carrying an alignment requirement lifts with
    /// exactly one root guard, whichever route (VM program, MMX bridge view,
    /// ...) it takes — no special route may skip it.
    #[test]
    fn every_alignment_requiring_form_lifts_through_the_guarded_vm() {
        use iced_x86::{Code, Encoder, Instruction, MemoryOperand, Register};
        #[derive(Clone, Copy, PartialEq)]
        enum Op {
            Mem,
            Reg(Register),
            Imm,
        }
        let mut checked = 0;
        for code in Code::values() {
            let op_code = code.op_code();
            // KNC/MVEX forms decode only under the KNC decoder options and
            // are covered by that slice's own tests.
            if !op_code.mode64()
                || op_code.op_count() == 0
                || code.encoding() == iced_x86::EncodingKind::MVEX
                || code.cpuid_features().contains(&iced_x86::CpuidFeature::KNC)
            {
                continue;
            }
            let Some(index) = crate::x86::decode::sem_index_for_code(code) else {
                continue;
            };
            let entry = lookup(X86_SEMANTICS, index).unwrap();
            // Build a representative memory realization for the first r/m slot.
            let kinds: Vec<_> = (0..op_code.op_count())
                .map(|i| op_code.op_kind(i))
                .collect();
            let mem = MemoryOperand::with_base(Register::RAX);
            let regs = |kind: iced_x86::OpCodeOperandKind| -> Option<Register> {
                use iced_x86::OpCodeOperandKind as K;
                Some(match kind {
                    K::xmm_reg | K::xmm_vvvv | K::xmm_rm => Register::XMM1,
                    K::ymm_reg | K::ymm_vvvv | K::ymm_rm => Register::YMM1,
                    K::zmm_reg | K::zmm_vvvv | K::zmm_rm => Register::ZMM1,
                    K::mm_reg | K::mm_rm => Register::MM1,
                    K::r64_reg | K::r64_rm => Register::RCX,
                    K::r32_reg | K::r32_rm => Register::ECX,
                    _ => return None,
                })
            };
            let mut ops = Vec::new();
            for kind in &kinds {
                use iced_x86::OpCodeOperandKind as K;
                if !ops.contains(&Op::Mem)
                    && matches!(
                        kind,
                        K::xmm_or_mem | K::ymm_or_mem | K::zmm_or_mem | K::mem | K::mm_or_mem
                    )
                {
                    ops.push(Op::Mem);
                } else if let Some(reg) = regs(*kind) {
                    ops.push(Op::Reg(reg));
                } else if matches!(kind, K::imm8) {
                    ops.push(Op::Imm);
                } else {
                    break;
                }
            }
            if ops.len() != kinds.len() || !ops.contains(&Op::Mem) {
                continue;
            }
            let built = match ops.as_slice() {
                [Op::Mem] => Instruction::with1(code, mem),
                [Op::Reg(a), Op::Mem] => Instruction::with2(code, *a, mem),
                [Op::Mem, Op::Reg(a)] => Instruction::with2(code, mem, *a),
                [Op::Reg(a), Op::Mem, Op::Imm] => Instruction::with3(code, *a, mem, 0),
                [Op::Reg(a), Op::Reg(b), Op::Mem] => Instruction::with3(code, *a, *b, mem),
                [Op::Reg(a), Op::Reg(b), Op::Mem, Op::Imm] => {
                    Instruction::with4(code, *a, *b, mem, 0)
                }
                _ => continue,
            };
            let Ok(instruction) = built else { continue };
            let mut encoder = Encoder::new(64);
            if encoder.encode(&instruction, 0x1000).is_err() {
                continue;
            }
            let bytes = encoder.take_buffer();
            let Ok(decoded) = IcedX86Decoder.decode(&bytes, 0x1000, &decode_context(LONG64)) else {
                continue;
            };
            let insn = decoded.instruction;
            if insn.instruction().code() != code {
                continue;
            }
            if decode::x86_form_memory_alignment(insn.instruction(), iced_x86::DecoderOptions::NONE)
                .is_none()
            {
                continue;
            }
            let audited = coverage::audited_entry_for_form(entry, true);
            if !coverage::admitted_for_lift(audited.fidelity) {
                continue;
            }
            let (_, guards, _) = alignment_guards(&bytes, LONG64);
            assert_eq!(
                guards.len(),
                1,
                "{code:?}: route must emit exactly one guard"
            );
            checked += 1;
        }
        assert!(
            checked > 150,
            "only {checked} alignment-requiring forms lifted"
        );
    }

    /// Register writes recorded for one lift, as `(cid, bits)`.
    fn recorded_register_writes(recording: &ActionRecorder) -> Vec<(u32, u16)> {
        recording
            .actions
            .iter()
            .filter_map(|action| match action {
                SemanticAction::WriteReg { reg, .. } => Some((reg.id.cid, reg.bits)),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn bcd_adjustments_and_salc_write_only_al_or_ax_in_legacy_modes() {
        let status = [
            regmap::CF,
            regmap::OF,
            regmap::SF,
            regmap::ZF,
            regmap::AF,
            regmap::PF,
        ];
        let flag_writes = |recording: &ActionRecorder| -> Vec<u32> {
            let mut flags: Vec<u32> = recorded_register_writes(recording)
                .into_iter()
                .filter(|&(cid, bits)| bits == 1 && status.contains(&cid))
                .map(|(cid, _)| cid)
                .collect();
            flags.sort_unstable();
            flags
        };
        let mut all_status = status.to_vec();
        all_status.sort_unstable();
        // (bytes, mnemonic, accumulator write width, undefined-flag choices)
        let cases: &[(&[u8], &str, u16, usize)] = &[
            (&[0x37], "AAA", 16, 4),
            (&[0x3f], "AAS", 16, 4),
            (&[0x27], "DAA", 8, 1),
            (&[0x2f], "DAS", 8, 1),
            (&[0xd4, 0x0a], "AAM", 16, 3),
            (&[0xd5, 0x0a], "AAD", 16, 3),
        ];
        for mode in [PROT32, REAL16] {
            for &(bytes, mnemonic, width, undefined) in cases {
                let (name, recording) = lift_bytes_in_mode(bytes, mode);
                assert_eq!(name, mnemonic);
                let accumulator: Vec<_> = recorded_register_writes(&recording)
                    .into_iter()
                    .filter(|&(cid, bits)| bits > 1 || !status.contains(&cid))
                    .collect();
                assert_eq!(
                    accumulator,
                    vec![(regmap::RAX, width)],
                    "{mnemonic} writes exactly AL/AX and nothing wider"
                );
                assert_eq!(flag_writes(&recording), all_status, "{mnemonic}");
                let choices = recording
                    .actions
                    .iter()
                    .filter(|action| {
                        matches!(
                            action,
                            SemanticAction::Choice { spec }
                                if spec.request.kind == architectura_core::ChoiceKind::Unspecified
                        )
                    })
                    .count();
                assert_eq!(choices, undefined, "{mnemonic} undefined flags");
                assert!(!recording.actions.iter().any(|action| matches!(
                    action,
                    SemanticAction::Load { .. }
                        | SemanticAction::Store { .. }
                        | SemanticAction::Intrinsic { .. }
                        | SemanticAction::IntrinsicMulti { .. }
                )));
                let traps: Vec<_> = recording
                    .actions
                    .iter()
                    .filter_map(|action| match action {
                        SemanticAction::TrapIf { kind, .. } => Some(kind.name.as_ref()),
                        _ => None,
                    })
                    .collect();
                if mnemonic == "AAM" {
                    assert_eq!(traps, vec!["#DE"], "AAM 0 raises #DE");
                    let trap = recording
                        .actions
                        .iter()
                        .position(|action| matches!(action, SemanticAction::TrapIf { .. }))
                        .unwrap();
                    let first_write = recording
                        .actions
                        .iter()
                        .position(|action| matches!(action, SemanticAction::WriteReg { .. }))
                        .unwrap();
                    assert!(trap < first_write, "#DE precedes every write");
                } else {
                    assert!(traps.is_empty(), "{mnemonic} cannot fault");
                }
            }

            let (name, salc) = lift_bytes_in_mode(&[0xd6], mode);
            assert_eq!(name, "SALC");
            assert_eq!(recorded_register_writes(&salc), vec![(regmap::RAX, 8)]);
        }

        // None of these encodings exist in 64-bit mode.
        for bytes in [
            &[0x37][..],
            &[0x3f],
            &[0x27],
            &[0x2f],
            &[0xd4, 0x0a],
            &[0xd6],
        ] {
            assert_undefined_opcode(bytes, LONG64);
        }
        // AAD's old opcode is now the leading byte of REX2 in long mode.
        assert!(IcedX86Decoder
            .decode(&[0xd5, 0x0a], 0x1000, &decode_context(LONG64))
            .is_err_and(
                |error| error.kind == architectura_core::DecoderFailureKind::TruncatedInput
            ));
    }

    fn encode_avx512(instruction: iced_x86::Instruction) -> Vec<u8> {
        let mut encoder = iced_x86::Encoder::new(64);
        encoder.encode(&instruction, 0x1000).expect("encodes");
        encoder.take_buffer()
    }

    fn written_cids(rec: &ActionRecorder) -> Vec<u32> {
        rec.actions
            .iter()
            .filter_map(|action| match action {
                SemanticAction::WriteReg { reg, .. } => Some(reg.id.cid),
                _ => None,
            })
            .collect()
    }

    /// Every remaining AVX-512/AMX family this slice closes resolves through
    /// the semantic table in every decoder form.
    #[test]
    fn avx512_gap_families_map_every_decoder_form() {
        const MNEMONICS: &[&str] = &[
            "VSHUFF32X4",
            "VSHUFF64X2",
            "VSHUFI32X4",
            "VSHUFI64X2",
            "VPSCATTERQD",
            "VSCATTERDPS",
            "VSCATTERDPD",
            "VSCATTERQPS",
            "VSCATTERQPD",
            "VPSLLVW",
            "VPSRLVW",
            "VPSRAVW",
            "VPABSQ",
            "VBROADCASTF32X2",
            "VBROADCASTI32X2",
            "VP2INTERSECTD",
            "VP2INTERSECTQ",
            "V4FMADDPS",
            "V4FNMADDPS",
            "V4FMADDSS",
            "V4FNMADDSS",
            "VP4DPWSSD",
            "VP4DPWSSDS",
            "VEXP2PS",
            "VEXP2PD",
            "VRCP28PS",
            "VRCP28PD",
            "VRCP28SS",
            "VRCP28SD",
            "VRSQRT28PS",
            "VRSQRT28PD",
            "VRSQRT28SS",
            "VRSQRT28SD",
            "VGATHERPF0DPS",
            "VGATHERPF0DPD",
            "VGATHERPF0QPS",
            "VGATHERPF0QPD",
            "VGATHERPF1DPS",
            "VGATHERPF1DPD",
            "VGATHERPF1QPS",
            "VGATHERPF1QPD",
            "VSCATTERPF0DPS",
            "VSCATTERPF0DPD",
            "VSCATTERPF0QPS",
            "VSCATTERPF0QPD",
            "VSCATTERPF1DPS",
            "VSCATTERPF1DPD",
            "VSCATTERPF1QPS",
            "VSCATTERPF1QPD",
            "TCMMIMFP16PS",
            "TCMMRLFP16PS",
        ];
        let catalog = decoder_catalog();
        for mnemonic in MNEMONICS {
            assert!(
                programs::program_for(mnemonic).is_some(),
                "{mnemonic} has no program"
            );
            let forms: Vec<_> = catalog
                .iter()
                .filter(|entry| entry.mnemonic == *mnemonic && !entry.encoding.starts_with("MVEX_"))
                .collect();
            assert!(!forms.is_empty(), "{mnemonic} has no decoder form");
            for form in forms {
                assert!(
                    form.semantic_index.is_some(),
                    "{} is unmapped",
                    form.encoding
                );
                assert!(form.unmodelled.is_none(), "{} is refused", form.encoding);
                let entry = lookup(X86_SEMANTICS, form.semantic_index.unwrap()).unwrap();
                let audited = coverage::audited_entry_for_form(entry, true);
                assert!(
                    coverage::admitted_for_lift(audited.fidelity),
                    "{}",
                    form.encoding
                );
            }
        }
    }

    /// `VP2INTERSECTD k3, zmm1, zmm2`: the low bit of ModRM.reg is masked off,
    /// so the pair is k2 (operand 0) and k3 (the appended operand 3), and both
    /// are written whole.
    #[test]
    fn vp2intersect_writes_the_even_odd_mask_pair() {
        use iced_x86::{Code, Instruction, Register};
        let bytes = encode_avx512(
            Instruction::with3(
                Code::EVEX_Vp2intersectd_kp1_zmm_zmmm512b32,
                Register::K3,
                Register::ZMM1,
                Register::ZMM2,
            )
            .unwrap(),
        );
        let insn = IcedX86Decoder
            .decode(&bytes, 0x1000, &decode_context(LONG64))
            .unwrap()
            .instruction;
        assert_eq!(insn.operand_count(), 4);
        let (name, rec) = lift_bytes(&bytes);
        assert_eq!(name, "VP2INTERSECTD");
        let writes = written_cids(&rec);
        assert!(writes.contains(&(regmap::K_BASE + 2)), "{writes:?}");
        assert!(writes.contains(&(regmap::K_BASE + 3)), "{writes:?}");
    }

    /// `V4FMADDPS zmm1{k1}, zmm6+3, [rax]`: the block is zmm4..zmm7 (rounded
    /// down to a multiple of four), the m128 load is mask-conditional, and the
    /// per-step IEEE status is folded into MXCSR.
    #[test]
    fn v4fmaddps_reads_the_aligned_register_block_and_suppresses_its_load() {
        use iced_x86::{Code, Instruction, MemoryOperand, Register};
        let mut instruction = Instruction::with3(
            Code::EVEX_V4fmaddps_zmm_k1z_zmmp3_m128,
            Register::ZMM1,
            Register::ZMM6,
            MemoryOperand::with_base(Register::RAX),
        )
        .unwrap();
        instruction.set_op_mask(Register::K1);
        let bytes = encode_avx512(instruction);
        let insn = IcedX86Decoder
            .decode(&bytes, 0x1000, &decode_context(LONG64))
            .unwrap()
            .instruction;
        assert_eq!(insn.operand_count(), 6);
        for (operand, member) in [(1, 4), (3, 5), (4, 6), (5, 7)] {
            let OperandView::Register(reg) = insn.operand(operand) else {
                panic!("operand {operand} must be a block register");
            };
            assert_eq!(reg.id.cid, regmap::VEC_BASE + member, "operand {operand}");
        }
        let (_, rec) = lift_bytes(&bytes);
        assert!(rec
            .actions
            .iter()
            .any(|action| matches!(action, SemanticAction::LoadCond { .. })));
        assert!(!rec
            .actions
            .iter()
            .any(|action| matches!(action, SemanticAction::Load { .. })));
        let writes = written_cids(&rec);
        assert!(writes.contains(&(regmap::VEC_BASE + 1)), "{writes:?}");
        assert!(writes.contains(&regmap::MXCSR), "{writes:?}");
    }

    /// FP scatters store raw elements per lane under the mask, like VPSCATTER*.
    #[test]
    fn fp_scatters_store_each_lane_conditionally() {
        use iced_x86::{Code, Instruction, MemoryOperand, Register};
        for (code, index, source, lanes) in [
            (
                Code::EVEX_Vscatterdps_vm32z_k1_zmm,
                Register::ZMM2,
                Register::ZMM3,
                16,
            ),
            (
                Code::EVEX_Vscatterqps_vm64z_k1_ymm,
                Register::ZMM2,
                Register::YMM3,
                8,
            ),
            (
                Code::EVEX_Vpscatterqd_vm64x_k1_xmm,
                Register::XMM2,
                Register::XMM3,
                2,
            ),
        ] {
            let mut instruction = Instruction::with2(
                code,
                MemoryOperand::with_base_index_scale(Register::RAX, index, 4),
                source,
            )
            .unwrap();
            instruction.set_op_mask(Register::K1);
            let (_, rec) = lift_bytes(&encode_avx512(instruction));
            let stores = rec
                .actions
                .iter()
                .filter(|action| matches!(action, SemanticAction::StoreCond { .. }))
                .count();
            assert_eq!(stores, lanes, "{code:?}");
        }
    }

    /// AVX512PF: one prefetch-hint event per lane, no data access, mask kept.
    #[test]
    fn sparse_prefetches_emit_one_hint_per_lane() {
        use iced_x86::{Code, Instruction, MemoryOperand, Register};
        for (code, index, identity, lanes) in [
            (
                Code::EVEX_Vgatherpf0dps_vm32z_k1,
                Register::ZMM2,
                "x86.vgatherpf0",
                16,
            ),
            (
                Code::EVEX_Vgatherpf1dpd_vm32y_k1,
                Register::YMM2,
                "x86.vgatherpf1",
                8,
            ),
            (
                Code::EVEX_Vscatterpf0qps_vm64z_k1,
                Register::ZMM2,
                "x86.vscatterpf0",
                8,
            ),
            (
                Code::EVEX_Vscatterpf1qpd_vm64z_k1,
                Register::ZMM2,
                "x86.vscatterpf1",
                8,
            ),
        ] {
            let mut instruction = Instruction::with1(
                code,
                MemoryOperand::with_base_index_scale(Register::RAX, index, 4),
            )
            .unwrap();
            instruction.set_op_mask(Register::K1);
            let (_, rec) = lift_bytes(&encode_avx512(instruction));
            let hints = rec
                .actions
                .iter()
                .filter(|action| {
                    matches!(action, SemanticAction::Intrinsic { descriptor, .. }
                        if format!("{descriptor:?}").contains(identity))
                })
                .count();
            assert_eq!(hints, lanes, "{code:?}");
            assert!(!rec.actions.iter().any(|action| matches!(
                action,
                SemanticAction::Load { .. }
                    | SemanticAction::LoadCond { .. }
                    | SemanticAction::Store { .. }
                    | SemanticAction::StoreCond { .. }
            )));
            assert!(
                !written_cids(&rec).contains(&(regmap::K_BASE + 1)),
                "{code:?}"
            );
        }
    }
}
