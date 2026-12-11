//! # archsem-arm64
//!
//! The AArch64 architecture definition for [`architectura_core`]: the
//! [`ARM64_MANIFEST`] and the [`ARM64_SEMANTICS`] L1/L2 table. Pure IR-agnostic
//! data — depends only on `archsem-core`. A farm64 decoder adapter is a separate
//! concern.

pub mod address_dependency;
pub mod apple;
mod atomic_extra;
mod base_integer_extra;
pub(crate) mod base_system;
pub mod bfloat;
pub mod bti;
mod conditional_fault;
pub mod coverage;
pub(crate) mod daif;
#[cfg(feature = "arm64")]
pub mod decode;
#[cfg(feature = "arm64")]
pub mod decoded_profile;
#[cfg(feature = "arm64")]
mod decoder_contract_words;
pub mod decoder_extensions;
#[cfg(test)]
mod flag_demand_tests;
pub mod fp8_arith;
pub mod fp8_convert;
mod fp_atomic;
pub mod fp_bfloat;
pub mod fp_compare;
pub mod fp_complex;
pub mod fp_estimate;
pub mod fp_exception;
pub mod fp_matrix;
pub mod fp_minmax;
mod fp_misc;
pub mod fp_round;
pub mod fp_scale;
pub mod fp_sign;
pub mod fp_values;
pub mod gcs;
pub mod guest;
pub mod instruction_exception;
pub mod limited_order;
pub(crate) mod ls64;
mod lse_pair;
pub mod manifest;
mod memory_pair_extra;
pub mod mops;
mod mte_memory;
pub mod native_fp;
pub mod ordering;
pub(crate) mod ordinary_memory;
pub mod pair_memory;
pub mod pauth;
mod pointer;
pub mod programs;
pub mod rcpc;
pub mod rcw;
pub(crate) mod rcw_masks;
pub mod regmap;
pub mod release_acquire;
pub mod release_scope;
#[cfg(all(test, feature = "arm64"))]
mod reservation_tests;
pub mod scalable;
pub mod sme;
pub mod sme_array;
pub mod sme_convert;
pub mod sme_fp_convert;
pub mod sme_fp_outer;
pub mod sme_group;
mod sme_luti6;
pub mod sme_memory;
pub mod sme_mop4;
pub mod sme_multiply;
pub mod sme_outer;
pub mod sme_storage;
pub mod sme_tile;
pub mod stack_control;
pub mod sve;
pub mod sve_compare;
pub mod sve_count;
pub mod sve_counter;
pub mod sve_crypto;
mod sve_crypto_group;
pub mod sve_fp;
pub mod sve_fp_compare;
pub mod sve_fp_reduce;
pub mod sve_fp_special;
pub mod sve_fp_trig;
pub mod sve_integer;
pub mod sve_last;
mod sve_latest;
pub mod sve_memory;
pub mod sve_narrow;
mod sve_predicate_extra;
pub mod sve_predicates;
mod sve_prefetch;
pub mod sve_reduce;
mod system_extra;
pub mod table;
pub mod tindex;
pub mod tlbi;
pub mod tme;
#[cfg(all(test, feature = "arm64"))]
mod undefined_tests;
pub mod unprivileged;
#[cfg(all(test, feature = "arm64"))]
mod valid_rtl_tests;
pub mod vector_lookup;
pub mod vector_state;

pub use manifest::{
    profile_of, A64, ARM64_ARCHITECTURE_PROFILES, ARM64_FEATURE_CFLT, ARM64_FEATURE_CPA,
    ARM64_FEATURE_FLAGM, ARM64_FEATURE_FLAGM2, ARM64_FEATURE_GCS, ARM64_FEATURE_HINTE,
    ARM64_FEATURE_LRCPC, ARM64_FEATURE_LRCPC2, ARM64_FEATURE_LRCPC3, ARM64_FEATURE_LSC64B,
    ARM64_FEATURE_LSCP, ARM64_FEATURE_PAUTH_LR, ARM64_FEATURE_PCDPHINT, ARM64_FEATURE_RPRFM,
    ARM64_FEATURE_SVE_LRCPC, ARM64_FEATURE_XS, ARM64_MANIFEST, ARM64_OPT_IN_FEATURES,
    ARM64_PROFILE_BASE, ARM64_PROFILE_BF16, ARM64_PROFILE_COMPLEX, ARM64_PROFILE_CRYPTO,
    ARM64_PROFILE_DOT_PRODUCT, ARM64_PROFILE_FIXED_WIDTH_SIMD, ARM64_PROFILE_FP16,
    ARM64_PROFILE_FP8, ARM64_PROFILE_LSE, ARM64_PROFILE_OTHER_EXTENSION, ARM64_PROFILE_SME,
    ARM64_PROFILE_SVE, ARM64_PROFILE_UNKNOWN_EXTENSION,
};
pub use pointer::{CpaLevel, CpaPolicy};
pub use table::ARM64_SEMANTICS;

use architectura_core::{
    InsnView, IrEmitter, LiftCtx, LiftError, OperandConstraint, ResourceLimits, SemEntry,
    SemanticControl, ValidatedInsn,
};

/// Lift one AArch64 instruction through its semantic entry: the generated
/// program the decoded form selects, else the entry's shared pattern template.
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

/// Lift under caller-selected resource limits. Decoder data is snapshotted and
/// all program preconditions are checked before emission.
pub fn lift_with_limits<E: IrEmitter>(
    ctx: &mut LiftCtx<E>,
    insn: &dyn InsnView,
    entry: &SemEntry,
    limits: &ResourceLimits,
) -> Result<SemanticControl<E::Value>, LiftError> {
    let audited_entry = coverage::audited_entry(entry);
    let entry = &audited_entry;
    let mut insn = ValidatedInsn::new(ctx.arch, ctx.mode, &ctx.profile, insn, limits)?;
    insn.validate_lift_addresses(ctx.insn_va, ctx.next_va)?;
    if entry.mnemonic == "RPRFM" && !insn.aarch64_rprfm_implemented() {
        let program = programs::program_for("NOP").expect("A64 NOP program");
        return architectura_core::run_program_with_limits(program, ctx, &insn, entry, limits);
    }
    if let Some(program) =
        gcs::branch_program(&mut insn, entry.mnemonic, ctx.arch, &ctx.profile, limits)?
    {
        return architectura_core::run_program_with_limits(program, ctx, &insn, entry, limits);
    }

    #[cfg(feature = "arm64")]
    if let Some(program) = pauth::gcs_program(&insn, entry.mnemonic)? {
        return architectura_core::run_program_with_limits(program, ctx, &insn, entry, limits);
    }

    if ordinary_memory::unallocated_prefetch(entry.mnemonic, &insn) {
        let program = programs::program_for("NOP").expect("A64 NOP program");
        return architectura_core::run_program_with_limits(program, ctx, &insn, entry, limits);
    }
    if let Some(program) = gcs::exception_registers::program(&insn, entry.mnemonic)? {
        return architectura_core::run_program_with_limits(program, ctx, &insn, entry, limits);
    }
    if let Some(program) = gcs::pointer_registers::program(&insn, entry.mnemonic)? {
        return architectura_core::run_program_with_limits(program, ctx, &insn, entry, limits);
    }
    if let Some(program) = daif::program(entry.mnemonic, &insn)? {
        return architectura_core::run_program_with_limits(program, ctx, &insn, entry, limits);
    }
    if let Some(program) = stack_control::program(entry.mnemonic, &insn)? {
        return architectura_core::run_program_with_limits(program, ctx, &insn, entry, limits);
    }
    if let Some(program) = apple::apflg::program(entry.mnemonic, &insn)? {
        return architectura_core::run_program_with_limits(program, ctx, &insn, entry, limits);
    }
    if let Some(program) = apple::afpcr::program(entry.mnemonic, &insn)? {
        return architectura_core::run_program_with_limits(program, ctx, &insn, entry, limits);
    }
    if let Some(program) = rcw_masks::program(entry.mnemonic, &insn)? {
        return architectura_core::run_program_with_limits(program, ctx, &insn, entry, limits);
    }
    if let Some(program) = programs::state_register_program(entry.mnemonic, &insn) {
        return architectura_core::run_program_with_limits(program, ctx, &insn, entry, limits);
    }
    if let Some((access, word)) = limited_order::instruction_for(entry.mnemonic, &insn) {
        insn.append_program_operands(ctx.arch, &ctx.profile, &[word], limits)?;
        let program = if access.read {
            &programs::MRS_lor
        } else {
            &programs::MSR_lor
        };
        return architectura_core::run_program_with_limits(program, ctx, &insn, entry, limits);
    }
    if let Some(address) = ordinary_memory::address_operands(entry.mnemonic, &insn) {
        insn.append_program_operands(ctx.arch, &ctx.profile, &address, limits)?;
    }
    if let Some(writeback) = ordinary_memory::structured_writeback_operands(entry.mnemonic, &insn) {
        insn.append_program_operands(ctx.arch, &ctx.profile, &writeback, limits)?;
        insn.use_structured_writeback_in_program();
    }
    if let Some(sp) = unprivileged::address_operand(entry.mnemonic, &insn) {
        insn.append_program_operands(ctx.arch, &ctx.profile, &[sp], limits)?;
    }
    // A caller can supply a register file for a guest with only AdvSIMD
    // storage. The overlap hook uses a Z register and is only applicable
    // when the declared file carries that backing state.
    let vector_overlap = ctx
        .arch
        .register_file
        .bank_of(regmap::scalable_vector(0).id)
        .is_some_and(|bank| bank.widths.contains(&sve::MAX_VL_BITS));
    let apple_fp = apple::afp_fmul::program(entry.mnemonic, &insn)?;
    let apple_fp = match apple_fp {
        Some(program) => Some(program),
        None => apple::afp_minmax::program(entry.mnemonic, &insn)?,
    };
    let apple_fp = match apple_fp {
        Some(program) => Some(program),
        None => apple::prsv::program(entry.mnemonic, &insn)?,
    };
    if let Some(program) = apple_fp {
        let program = if vector_overlap {
            programs::neon_vector_state::vector_overlap(program, &insn, entry.mnemonic)
                .unwrap_or(program)
        } else {
            program
        };
        return architectura_core::run_program_with_limits(program, ctx, &insn, entry, limits);
    }
    #[cfg(feature = "arm64")]
    if let Some(program) = scalable::program_for_view(&insn, vector_overlap) {
        let mut scalable_entry = *entry;
        if !apple::system::is_mnemonic(entry.mnemonic) {
            scalable_entry.fidelity = sve_integer::program_fidelity(program);
        }
        return architectura_core::run_program_with_limits(
            program,
            ctx,
            &insn,
            &scalable_entry,
            limits,
        );
    }
    if vector_overlap && let Some(program) = vector_state::program_for_view(&insn, entry) {
        let mut vector_entry = *entry;
        vector_entry.fidelity = sve_integer::program_fidelity(program);
        return architectura_core::run_program_with_limits(
            program,
            ctx,
            &insn,
            &vector_entry,
            limits,
        );
    }
    // Scalable operands require a concrete retained encoding so an alias such
    // as ADD cannot silently run the fixed-width SIMD implementation.
    let scalable_operand = (0..insn.operand_count()).any(|i| match insn.operand(i) {
        architectura_core::OperandView::Register(r) => {
            r.bits == sve::MAX_VL_BITS
                || (r.id.cid >= regmap::PRED_BASE && r.id.cid < regmap::PRED_BASE + 16)
        }
        architectura_core::OperandView::MultiReg(regs) => {
            regs.iter().any(|r| r.bits == sve::MAX_VL_BITS)
        }
        architectura_core::OperandView::Memory(m) => {
            m.base.is_some_and(|r| r.bits == sve::MAX_VL_BITS)
                || m.index.is_some_and(|(r, _)| r.bits == sve::MAX_VL_BITS)
        }
        _ => false,
    });
    if scalable_operand
        && !matches!(
            entry.mnemonic,
            "PTRUE" | "PTRUES" | "PFALSE" | "SETFFR" | "RDFFR" | "RDFFRS" | "WRFFR"
        )
    {
        return Err(LiftError::unsupported(
            entry.mnemonic,
            architectura_core::UnsupportedSemanticsReason::MissingProgram,
        ));
    }
    validate_atomic_operand_shape(&insn, entry.mnemonic)?;
    // AArch64 register modifiers apply to Rm before the instruction's primary
    // operation; their scalar forms take the generated `<MNEMONIC>.extended` /
    // `<MNEMONIC>.shifted` routes, never the immediate/vector body of the row.
    if insn.vector_shape().is_none() {
        let apflg = insn
            .aarch64_apple_apflg_implemented()
            .then(|| programs::apple_apflg_program(entry.mnemonic))
            .flatten();
        if let Some(extension) = insn.operand_register_extension(2)
            && let Some(program) = programs::extended_register_program_for(entry.mnemonic)
        {
            validate_extended_register_form(ctx, &insn, entry.mnemonic, extension)?;
            return architectura_core::run_program_with_limits(program, ctx, &insn, entry, limits);
        }
        if let Some(shift) = insn.operand_register_shift(2)
            && let Some(program) = programs::shifted_register_program_for(entry.mnemonic)
        {
            validate_modified_register_operands(&insn)?;
            let program = if shift.amount == 0 {
                apflg.unwrap_or(program)
            } else {
                program
            };
            return architectura_core::run_program_with_limits(program, ctx, &insn, entry, limits);
        }
        if let Some(program) = apflg {
            return architectura_core::run_program_with_limits(program, ctx, &insn, entry, limits);
        }
    }
    if let Some(prog) = programs::program_for(entry.mnemonic) {
        return architectura_core::run_program_with_limits(prog, ctx, &insn, entry, limits);
    }
    architectura_core::dispatch_with_limits(ctx, &insn, entry, limits)
}

/// A modified Rm and its Rn are registers, and Rd is writable.
fn validate_modified_register_operands(insn: &ValidatedInsn) -> Result<(), LiftError> {
    insn.require_operand(0, OperandConstraint::Writable)?;
    insn.require_operand(1, OperandConstraint::Register)?;
    insn.require_operand(2, OperandConstraint::Register)?;
    Ok(())
}

/// `ExtendReg` admits a 32- or 64-bit operation, a left shift of at most 4, and
/// an Rm of the width its extension kind reads: W for the B/H/W kinds, and the
/// operation width (at most X) for the X kinds.
fn validate_extended_register_form<E: IrEmitter>(
    ctx: &LiftCtx<E>,
    insn: &ValidatedInsn,
    mnemonic: &str,
    extension: architectura_core::RegisterExtend,
) -> Result<(), LiftError> {
    use architectura_core::RegisterExtendKind::*;
    validate_modified_register_operands(insn)?;
    let bits = ctx.dst_width(insn);
    let register_bits = match extension.kind {
        Uxtx | Sxtx => bits.min(64),
        _ => 32,
    };
    if !matches!(bits, 32 | 64)
        || extension.amount > 4
        || ctx.operand_bits(insn, 2) != register_bits
    {
        return Err(LiftError::unsupported(
            mnemonic,
            architectura_core::UnsupportedSemanticsReason::ExplicitlyUnsupported,
        ));
    }
    Ok(())
}

/// The generic program verifier knows whether an atomic address operand is
/// memory, but a `ReadOp` intentionally accepts registers, immediates, or
/// memory. Pair atomics require all data operands to be registers; enforce that
/// architecture-specific shape before any emitter call.
fn validate_atomic_operand_shape(insn: &ValidatedInsn, mnemonic: &str) -> Result<(), LiftError> {
    let (registers, memory): (&[usize], usize) = match mnemonic {
        "LDXR" | "LDAXR" => (&[0], 1),
        "STXR" | "STLXR" => (&[0, 1], 2),
        "LDXP" | "LDAXP" => (&[0, 1], 2),
        "STXP" | "STLXP" => (&[0, 1, 2], 3),
        "CASP" => (&[0, 1, 2, 3], 4),
        _ => return Ok(()),
    };
    for &operand in registers {
        insn.require_operand(operand, OperandConstraint::Register)?;
    }
    insn.require_operand(memory, OperandConstraint::Memory)?;
    Ok(())
}

#[cfg(test)]
fn recorded_memory_address(
    rec: &crate::record::ActionRecorder,
) -> (&[u32], &[crate::record::ValueRef]) {
    let mut calls = rec.actions.iter().filter_map(|action| match action {
        crate::record::SemanticAction::IntrinsicMulti {
            descriptor,
            dsts,
            args,
            ..
        } if descriptor.identity.name == "aarch64.memory.address" => {
            Some((dsts.as_slice(), args.as_slice()))
        }
        _ => None,
    });
    let call = calls.next().expect("address preparation");
    assert!(calls.next().is_none());
    assert_eq!((call.0.len(), call.1.len()), (2, 5));
    call
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::record::{ActionRecorder, SemanticAction, ValueRef};
    use architectura_core::{
        AddrSpace, BinaryMode, CmpOp, Cond, MemoryView, NoState, OperandView, RegisterDesc,
        Writeback,
    };

    struct MockInsn {
        ops: Vec<OperandView>,
        width: u16,
        pred: Option<Cond>,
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
        fn flow_control(&self) -> architectura_core::FlowClass {
            architectura_core::FlowClass::Sequential
        }
        fn byte_len(&self) -> usize {
            4
        }
        fn address(&self) -> u64 {
            0
        }
        fn next_address(&self) -> u64 {
            4
        }
        fn predicate(&self) -> Option<Cond> {
            self.pred
        }
    }

    fn xreg(num: u32) -> OperandView {
        OperandView::Register(RegisterDesc::physical(num, regmap::ARCH, 64))
    }

    fn memory(base: u32, displacement: i64, writeback: Writeback) -> OperandView {
        OperandView::Memory(MemoryView {
            base: Some(RegisterDesc::physical(base, regmap::ARCH, 64)),
            index: None,
            index_signed: false,
            displacement,
            size_bits: 64,
            segment: None,
            writeback,
            space: AddrSpace::Data,
        })
    }

    fn record_lift(insn: &MockInsn, mnemonic: &str) -> ActionRecorder {
        let entry = ARM64_SEMANTICS
            .iter()
            .find(|entry| entry.mnemonic == mnemonic)
            .expect("test mnemonic exists");
        let mut rec = ActionRecorder::new();
        let profile = profile_of(A64).unwrap();
        let mut state = NoState;
        {
            let mut ctx = LiftCtx {
                emitter: &mut rec,
                arch: &ARM64_MANIFEST,
                mode: A64,
                profile,
                insn_va: 0,
                next_va: 4,
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            crate::arm64::lift(&mut ctx, insn, entry).expect("valid test semantics");
        }
        rec
    }

    fn is_add_of(rec: &ActionRecorder, value: &ValueRef, lhs_cid: u32, rhs: &ValueRef) -> bool {
        let ValueRef::Temp(wanted) = value else {
            return false;
        };
        rec.actions.iter().any(|action| {
            matches!(
                action,
                SemanticAction::BinOp {
                    dst,
                    op: architectura_core::BinOp::Add,
                    a: ValueRef::Reg(lhs),
                    b,
                    bits: 64,
                } if dst == wanted && lhs.id.cid == lhs_cid && b == rhs
            )
        })
    }

    fn check_indexed_address(
        rec: &ActionRecorder,
        address: &ValueRef,
        pre_indexed: bool,
        displacement: i64,
    ) -> ValueRef {
        let (outputs, inputs) = recorded_memory_address(rec);
        assert_eq!(*address, ValueRef::Temp(outputs[0]));
        assert!(matches!(&inputs[0], ValueRef::Reg(base) if base.id.cid == 5));
        if pre_indexed && displacement != 0 {
            assert!(is_add_of(
                rec,
                &inputs[1],
                5,
                &ValueRef::Imm {
                    value: displacement as u64,
                    bits: 64,
                }
            ));
        } else {
            assert_eq!(inputs[1], inputs[0]);
        }
        assert_eq!(
            inputs[2],
            ValueRef::WideImm {
                limbs: vec![if pre_indexed { 0 } else { 4 }],
                bits: 4
            }
        );
        assert_eq!(
            inputs[3],
            ValueRef::WideImm {
                limbs: vec![if pre_indexed { 0 } else { displacement as u64 }],
                bits: 64
            }
        );
        ValueRef::Temp(outputs[1])
    }

    /// `SUBS X0, X1, X2` must compute the carry flag with the *inverted* ARM
    /// polarity — a no-borrow test (`UGe`), not x86's borrow test (`ULt`). This
    /// falls out of the manifest's `CarryPolarity::BorrowClear` with no
    /// arch-specific handler code.
    #[test]
    fn subs_uses_inverted_carry_polarity() {
        let insn = MockInsn {
            ops: vec![xreg(0), xreg(1), xreg(2)],
            width: 64,
            pred: None,
        };

        let mut rec = ActionRecorder::new();
        let profile = profile_of(A64).unwrap();
        let mut state = NoState;

        {
            let mut ctx = LiftCtx {
                emitter: &mut rec,
                arch: &ARM64_MANIFEST,
                mode: A64,
                profile,
                insn_va: 0,
                next_va: 4,
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            crate::arm64::lift(&mut ctx, &insn, &ARM64_SEMANTICS[table::IDX_SUBS])
                .expect("valid SUBS semantics");
        }

        // The C flag (cid 0x82) is written, and the carry is a UGe (no-borrow)
        // comparison — proof the polarity knob drives the shared engine.
        let wrote_c = rec
            .actions
            .iter()
            .any(|a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::C));
        let has_uge = rec
            .actions
            .iter()
            .any(|a| matches!(a, SemanticAction::Compare { op: CmpOp::UGe, .. }));
        assert!(wrote_c, "C flag must be written by SUBS");
        assert!(has_uge, "ARM carry uses a no-borrow (UGe) test");
    }

    /// `CSEL X0, X1, X2, EQ` is the 3-operand form: the false source must be
    /// `X2` (operand 2), not the destination `X0`. Regression test for the
    /// CMOVcc-vs-CSEL operand-form bug.
    #[test]
    fn csel_reads_false_source_from_third_operand() {
        let insn = MockInsn {
            ops: vec![xreg(0), xreg(1), xreg(2)],
            width: 64,
            pred: Some(Cond::Eq),
        };

        let mut rec = ActionRecorder::new();
        let profile = profile_of(A64).unwrap();
        let mut state = NoState;
        {
            let mut ctx = LiftCtx {
                emitter: &mut rec,
                arch: &ARM64_MANIFEST,
                mode: A64,
                profile,
                insn_va: 0,
                next_va: 4,
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            crate::arm64::lift(&mut ctx, &insn, &ARM64_SEMANTICS[table::IDX_CSEL])
                .expect("valid CSEL semantics");
        }

        let select = rec
            .actions
            .iter()
            .find_map(|a| match a {
                SemanticAction::Select {
                    if_true, if_false, ..
                } => Some((if_true.clone(), if_false.clone())),
                _ => None,
            })
            .expect("CSEL must emit a Select");

        // true source = X1 (cid 1), false source = X2 (cid 2) — NOT X0.
        assert!(
            matches!(select.0, ValueRef::Reg(id) if id.id.cid == 1),
            "true source is Xn (X1)"
        );
        assert!(
            matches!(select.1, ValueRef::Reg(id) if id.id.cid == 2),
            "false source is Xm (X2), not the destination X0"
        );
    }

    /// `BIC X0, X1, X2` must compute `X1 & ~X2` — the declarative `BinOp::AndNot`
    /// carries the inverted second source (a plain `And` would drop the NOT).
    /// Regression test for the inverted-rhs logical family.
    #[test]
    fn bic_inverts_second_source() {
        let insn = MockInsn {
            ops: vec![xreg(0), xreg(1), xreg(2)],
            width: 64,
            pred: None,
        };
        let mut rec = ActionRecorder::new();
        let profile = profile_of(A64).unwrap();
        let mut state = NoState;
        {
            let mut ctx = LiftCtx {
                emitter: &mut rec,
                arch: &ARM64_MANIFEST,
                mode: A64,
                profile,
                insn_va: 0,
                next_va: 4,
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            let entry = ARM64_SEMANTICS
                .iter()
                .find(|e| e.mnemonic == "BIC")
                .unwrap();
            crate::arm64::lift(&mut ctx, &insn, entry).expect("valid BIC semantics");
        }
        assert!(
            rec.actions.iter().any(|a| matches!(
                a,
                SemanticAction::BinOp {
                    op: architectura_core::BinOp::AndNot,
                    ..
                }
            )),
            "BIC emits a single AndNot (Rn & ~Rm)"
        );
    }

    /// `CSINC X0, X1, X2, EQ` (Native L3): `cond ? X1 : X2+1` — a Select whose
    /// false source is incremented.
    #[test]
    fn csinc_increments_false_source() {
        let insn = MockInsn {
            ops: vec![xreg(0), xreg(1), xreg(2)],
            width: 64,
            pred: Some(Cond::Eq),
        };
        let mut rec = ActionRecorder::new();
        let profile = profile_of(A64).unwrap();
        let mut state = NoState;
        {
            let mut ctx = LiftCtx {
                emitter: &mut rec,
                arch: &ARM64_MANIFEST,
                mode: A64,
                profile,
                insn_va: 0,
                next_va: 4,
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            let entry = ARM64_SEMANTICS
                .iter()
                .find(|e| e.mnemonic == "CSINC")
                .unwrap();
            crate::arm64::lift(&mut ctx, &insn, entry).expect("valid CSINC semantics");
        }
        assert!(
            rec.actions.iter().any(|a| matches!(
                a,
                SemanticAction::BinOp {
                    op: architectura_core::BinOp::Add,
                    ..
                }
            )),
            "CSINC adds 1 to the false source"
        );
        assert!(
            rec.actions
                .iter()
                .any(|a| matches!(a, SemanticAction::Select { .. })),
            "CSINC selects"
        );
    }

    /// Scalar pre/post-index accesses must use the architecturally selected
    /// address and expose one base update only after the potentially faulting
    /// memory event. This covers both directions, negative and zero offsets.
    #[test]
    fn scalar_pre_post_index_address_and_writeback_order() {
        let cases = [
            ("LDR", Writeback::Pre, -16_i64, true),
            ("STR", Writeback::Pre, 0_i64, true),
            ("LDR", Writeback::Post, 24_i64, false),
            ("STR", Writeback::Post, 0_i64, false),
        ];

        for (mnemonic, writeback, displacement, pre_indexed) in cases {
            let insn = MockInsn {
                ops: vec![xreg(0), memory(5, displacement, writeback)],
                width: 64,
                pred: None,
            };
            let rec = record_lift(&insn, mnemonic);

            let (memory_pos, address) = rec
                .actions
                .iter()
                .enumerate()
                .find_map(|(position, action)| match (mnemonic, action) {
                    ("LDR", SemanticAction::Load { addr, .. })
                    | ("STR", SemanticAction::Store { addr, .. }) => Some((position, addr.clone())),
                    _ => None,
                })
                .expect("scalar access emits its memory event");

            let update = check_indexed_address(&rec, &address, pre_indexed, displacement);
            let writes: Vec<_> = rec
                .actions
                .iter()
                .enumerate()
                .filter_map(|(position, action)| match action {
                    SemanticAction::WriteReg { reg, value, .. } if reg.id.cid == 5 => {
                        Some((position, value))
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(writes.len(), 1, "{mnemonic} writes the base exactly once");
            assert!(
                memory_pos < writes[0].0,
                "{mnemonic} memory event precedes writeback"
            );
            assert_eq!(writes[0].1, &update);
        }
    }

    /// Pair accesses share one decoded memory operand. Their base update must
    /// therefore occur once, after the complete pair transfer, while pre-index uses the
    /// updated address and post-index uses the original base. Negative and zero
    /// displacements are kept explicit so neither case can regress through an
    /// unsigned-offset shortcut.
    #[test]
    fn pair_pre_post_index_address_and_writeback_order() {
        let cases = [
            ("LDP", Writeback::Pre, -16_i64, true),
            ("LDP", Writeback::Post, 0_i64, false),
            ("STP", Writeback::Pre, 0_i64, true),
            ("STP", Writeback::Post, -16_i64, false),
            ("LDPSW", Writeback::Pre, -8_i64, true),
            ("LDPSW", Writeback::Post, 0_i64, false),
        ];

        for (mnemonic, writeback, displacement, pre_indexed) in cases {
            let insn = MockInsn {
                ops: vec![xreg(0), xreg(1), memory(5, displacement, writeback)],
                width: 64,
                pred: None,
            };
            let rec = record_lift(&insn, mnemonic);
            let accesses: Vec<_> = rec
                .actions
                .iter()
                .enumerate()
                .filter_map(|(position, action)| match (mnemonic, action) {
                    ("LDP" | "LDPSW", SemanticAction::Load { addr, request, .. })
                    | ("STP", SemanticAction::Store { addr, request, .. }) => {
                        assert_eq!(
                            request.data_width_bits,
                            if mnemonic == "LDPSW" { 64 } else { 128 }
                        );
                        assert_eq!(
                            request.atomicity,
                            architectura_core::Atomicity::GuestDefined {
                                policy: pair_memory::GPR_PAIR,
                                group: None,
                            }
                        );
                        Some((position, addr.clone()))
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(
                accesses.len(),
                1,
                "{mnemonic} emits one compound pair transfer"
            );

            let update = check_indexed_address(&rec, &accesses[0].1, pre_indexed, displacement);
            let writes: Vec<_> = rec
                .actions
                .iter()
                .enumerate()
                .filter_map(|(position, action)| match action {
                    SemanticAction::WriteReg { reg, value, .. }
                    | SemanticAction::WriteRegCond {
                        reg,
                        value,
                        cond: ValueRef::Imm { value: 1, bits: 1 },
                        ..
                    } if reg.id.cid == 5 => Some((position, value)),
                    _ => None,
                })
                .collect();
            assert_eq!(writes.len(), 1, "{mnemonic} writes the base exactly once");
            assert!(
                accesses.iter().all(|(position, _)| *position < writes[0].0),
                "{mnemonic} completes the pair transfer before writeback"
            );
            assert_eq!(writes[0].1, &update);
        }
    }

    /// Concrete verification must reject pair programs whose address operand is
    /// not memory, or whose requested writeback has no base. `run_checked`
    /// guarantees this happens before the recorder observes the first load.
    #[test]
    fn pair_writeback_rejects_malformed_operands_before_emission() {
        let base_less = OperandView::Memory(MemoryView {
            base: None,
            index: None,
            index_signed: false,
            displacement: 16,
            size_bits: 64,
            segment: None,
            writeback: Writeback::Post,
            space: AddrSpace::Data,
        });
        let cases = [
            (
                MockInsn {
                    ops: vec![xreg(0), xreg(1), xreg(5)],
                    width: 64,
                    pred: None,
                },
                true,
            ),
            (
                MockInsn {
                    ops: vec![xreg(0), xreg(1), base_less],
                    width: 64,
                    pred: None,
                },
                false,
            ),
        ];
        let entry = ARM64_SEMANTICS
            .iter()
            .find(|entry| entry.mnemonic == "LDP")
            .expect("LDP table entry exists");

        for (insn, expected_memory_error) in cases {
            let mut rec = ActionRecorder::new();
            let profile = profile_of(A64).unwrap();
            let mut state = NoState;
            let result = {
                let mut ctx = LiftCtx {
                    emitter: &mut rec,
                    arch: &ARM64_MANIFEST,
                    mode: A64,
                    profile,
                    insn_va: 0,
                    next_va: 4,
                    image: None,
                    binary_mode: BinaryMode::Image,
                    arch_state: &mut state,
                };
                architectura_core::run_program_checked(&programs::LDP, &mut ctx, &insn, entry)
            };
            let error = result.expect_err("malformed pair operand must be rejected");
            assert!(
                rec.actions.is_empty(),
                "verification emits no partial actions"
            );
            match (expected_memory_error, error) {
                (true, architectura_core::LiftError::MalformedSemantics(errors)) => {
                    assert!(errors.diagnostics().iter().any(|diagnostic| matches!(
                        diagnostic.kind,
                        architectura_core::VerifyErrorKind::ExpectedMemoryOperand { operand: 2 }
                    )));
                }
                (
                    false,
                    architectura_core::LiftError::MalformedDecodedInput(
                        architectura_core::MalformedDecodedInput::WritebackRequiresBase {
                            operand: 2,
                        },
                    ),
                ) => {}
                (_, other) => {
                    panic!("malformed pair operand returned the wrong error category: {other}")
                }
            }
        }
    }

    #[test]
    fn casp_rejects_malformed_operand_shape_before_emission() {
        let entry = ARM64_SEMANTICS
            .iter()
            .find(|entry| entry.mnemonic == "CASP")
            .expect("CASP table entry exists");
        let cases = [
            MockInsn {
                ops: vec![xreg(0), xreg(1), xreg(2), xreg(3)],
                width: 64,
                pred: None,
            },
            MockInsn {
                ops: vec![xreg(0), xreg(1), xreg(2), xreg(3), xreg(5)],
                width: 64,
                pred: None,
            },
            MockInsn {
                ops: vec![
                    memory(6, 0, Writeback::None),
                    xreg(1),
                    xreg(2),
                    xreg(3),
                    memory(5, 0, Writeback::None),
                ],
                width: 64,
                pred: None,
            },
        ];

        for insn in cases {
            let mut recorder = ActionRecorder::new();
            let profile = profile_of(A64).unwrap();
            let mut state = NoState;
            let result = {
                let mut ctx = LiftCtx {
                    emitter: &mut recorder,
                    arch: &ARM64_MANIFEST,
                    mode: A64,
                    profile,
                    insn_va: 0,
                    next_va: 4,
                    image: None,
                    binary_mode: BinaryMode::Image,
                    arch_state: &mut state,
                };
                crate::arm64::lift(&mut ctx, &insn, entry)
            };
            assert!(matches!(
                result,
                Err(architectura_core::LiftError::MalformedSemantics(_))
                    | Err(architectura_core::LiftError::MalformedDecodedInput(_))
            ));
            assert!(
                recorder.actions.is_empty(),
                "Casp preflight must reject malformed operands before any read or effect"
            );
        }
    }

    /// Structured helpers own their writeback rather than routing each element
    /// through `read_operand`/`write_dst`: all element events must therefore
    /// precede one update. Aliasing the defined post-index source with the base
    /// also proves both reads observe the pre-write architectural value.
    #[test]
    fn structured_load_store_write_back_once_after_all_elements() {
        let vector = RegisterDesc::physical(regmap::VEC_BASE, regmap::ARCH, 64);

        for (mnemonic, writeback, update_rhs) in [
            (
                "LD1",
                Writeback::Post,
                ValueRef::WideImm {
                    limbs: vec![8],
                    bits: 64,
                },
            ),
            (
                "ST1",
                Writeback::PostRegister(RegisterDesc::physical(6, regmap::ARCH, 64)),
                ValueRef::Reg(RegisterDesc::physical(6, regmap::ARCH, 64)),
            ),
        ] {
            let displacement = if mnemonic == "LD1" { 8 } else { 0 };
            let insn = MockInsn {
                ops: vec![
                    OperandView::MultiReg(std::iter::once(vector).collect()),
                    memory(6, displacement, writeback),
                    xreg(6),
                ],
                width: 64,
                pred: None,
            };
            let rec = record_lift(&insn, mnemonic);
            let event_positions: Vec<_> = rec
                .actions
                .iter()
                .enumerate()
                .filter_map(|(position, action)| {
                    matches!(
                        (mnemonic, action),
                        ("LD1", SemanticAction::Load { .. })
                            | ("ST1", SemanticAction::Store { .. })
                    )
                    .then_some(position)
                })
                .collect();
            assert!(
                !event_positions.is_empty(),
                "{mnemonic} emits element accesses"
            );

            let writes: Vec<_> = rec
                .actions
                .iter()
                .enumerate()
                .filter_map(|(position, action)| match action {
                    SemanticAction::WriteReg { reg, value, .. } if reg.id.cid == 6 => {
                        Some((position, value))
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(writes.len(), 1, "{mnemonic} writes the base exactly once");
            assert!(
                event_positions
                    .iter()
                    .all(|position| *position < writes[0].0),
                "{mnemonic} completes every memory event before writeback"
            );
            assert!(rec.actions.iter().any(|action| matches!(action,
                SemanticAction::Intrinsic { descriptor, dst: Some(dst), args, .. }
                    if descriptor.identity.name == "aarch64.simd.structure.postindex_address"
                        && writes[0].1 == &ValueRef::Temp(*dst)
                        && matches!(args.as_slice(), [ValueRef::Reg(base), delta] if base.id.cid == 6 && delta == &update_rhs)
            )));
        }
    }

    #[test]
    fn manifest_models_arm_divergences() {
        assert!(ARM64_MANIFEST.register_file.zero_register.is_some());
        assert!(ARM64_MANIFEST.register_file.link_register.is_some());
        assert_eq!(ARM64_MANIFEST.flag_model.flags.len(), 4);
    }
}

/// End-to-end tests over the real farm64 decoder (feature `farm64`): decode
/// AArch64 bytes → resolve the table entry → lift through the recorder.
#[cfg(all(test, feature = "arm64"))]
mod farm64_tests {
    use super::*;
    use crate::arm64::decode::{sem_index, Farm64Decoder};
    use crate::ir::{Fragment, Node, RtlEmitter};
    use crate::record::{ActionRecorder, ConvertKind, SemanticAction, ValueRef};
    use architectura_core::{
        lookup, AtomicDomain, AtomicScope, AtomicUnit, Atomicity, BinOp, BinaryMode,
        CompareExchangeFailureOrdering, ControlDestination, ControlLinkValue, ControlTarget,
        ControlTransferKind, DecodeContext, Decoder, EnabledFeatures, FenceAccess, FenceCompletion,
        FenceDomain, FenceKind, FenceScope, FpOp, InsnView, LiftCtx, MemoryOrdering, NoDecodeState,
        NoState, OperandView, Pattern, ReservationAction, ResourceLimits, SemanticControl,
        Writeback,
    };

    fn decode_context() -> DecodeContext<NoDecodeState> {
        DecodeContext::for_manifest(
            &ARM64_MANIFEST,
            A64,
            EnabledFeatures::try_from_iter(
                (0..ARM64_MANIFEST.extensions.len()).map(|id| {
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

    fn decode_bytes(bytes: &[u8], address: u64) -> crate::arm64::decode::FarmInsn {
        Farm64Decoder
            .decode(bytes, address, &decode_context())
            .expect("decodes")
            .instruction
    }

    fn decode_word(word: u32) -> crate::arm64::decode::FarmInsn {
        decode_bytes(&word.to_le_bytes(), 0x1000)
    }

    #[test]
    fn integer_estimates_decode_both_arrangements_and_aliases() {
        for (base, name) in [(0x0ea1_c800, "URECPE"), (0x2ea1_c800, "URSQRTE")] {
            for q in 0..=1 {
                for (rd, rn) in [(0, 1), (1, 1), (31, 31), (0, 31)] {
                    let word = base | (q << 30) | (rn << 5) | rd;
                    let insn = decode_word(word);
                    assert_eq!(insn.vector_shape(), Some((32, if q == 0 { 2 } else { 4 })));
                    assert_eq!(lift_word(word).0, name);
                    assert_eq!(lift_word_ir(word).0, name);
                    let entry = ARM64_SEMANTICS
                        .iter()
                        .find(|entry| entry.mnemonic == name)
                        .unwrap();
                    assert_eq!(
                        crate::arm64::coverage::audited_fidelity(entry).coverage,
                        architectura_core::SemanticCoverage::Exact
                    );
                    assert!(programs::program_for(name)
                        .unwrap()
                        .verify_for_insn(&insn, entry)
                        .unwrap()
                        .obligations
                        .is_empty());
                }
            }
        }
    }

    #[test]
    fn crc_and_flag_extensions_decode_operand_widths_and_all_controls() {
        for (castagnoli, names) in [
            (false, ["CRC32B", "CRC32H", "CRC32W", "CRC32X"]),
            (true, ["CRC32CB", "CRC32CH", "CRC32CW", "CRC32CX"]),
        ] {
            for size in 0..4 {
                for (rd, rn, rm) in [
                    (0, 1, 2),
                    (1, 1, 2),
                    (2, 1, 2),
                    (31, 31, 31),
                    (0, 31, 2),
                    (0, 1, 31),
                ] {
                    let word = 0x1ac0_4000
                        | (u32::from(castagnoli) << 12)
                        | (size << 10)
                        | (u32::from(size == 3) << 31)
                        | (rm << 16)
                        | (rn << 5)
                        | rd;
                    let insn = decode_word(word);
                    for (index, bits) in [(0, 32), (1, 32), (2, if size == 3 { 64 } else { 32 })] {
                        let OperandView::Register(register) = insn.operand(index) else {
                            panic!("CRC register");
                        };
                        assert_eq!(register.bits, bits);
                    }
                    assert_eq!(lift_word(word).0, names[size as usize]);
                    assert_eq!(lift_word_ir(word).0, names[size as usize]);
                }
            }
        }
        for (word, name) in [
            (0xd500_401f, "CFINV"),
            (0xd500_405f, "AXFLAG"),
            (0xd500_403f, "XAFLAG"),
        ] {
            assert_eq!(decode_word(word).operand_count(), 0);
            assert_eq!(lift_word(word).0, name);
            assert_eq!(lift_word_ir(word).0, name);
        }
        for rn in [0, 1, 30, 31] {
            for shift in 0..64 {
                for mask in 0..16 {
                    let word = 0xba00_0400 | (shift << 15) | (rn << 5) | mask;
                    let insn = decode_word(word);
                    for (index, expected) in [(1, shift), (2, mask)] {
                        let OperandView::Immediate(value) = insn.operand(index) else {
                            panic!("RMIF immediate");
                        };
                        assert_eq!(value.try_u64(), Ok(u64::from(expected)));
                    }
                    assert_eq!(lift_word(word).0, "RMIF");
                    assert_eq!(lift_word_ir(word).0, "RMIF");
                }
            }
            for (base, name) in [(0x3a00_080d, "SETF8"), (0x3a00_480d, "SETF16")] {
                let word = base | (rn << 5);
                assert_eq!(lift_word(word).0, name);
                assert_eq!(lift_word_ir(word).0, name);
            }
        }
    }

    #[test]
    fn saturating_shift_narrows_decode_all_immediates_and_destination_forms() {
        for (base, name) in [
            (0x0f00_9400, "SQSHRN"),
            (0x2f00_9400, "UQSHRN"),
            (0x0f00_9c00, "SQRSHRN"),
            (0x2f00_9c00, "UQRSHRN"),
            (0x2f00_8400, "SQSHRUN"),
            (0x2f00_8c00, "SQRSHRUN"),
            (0x2f00_6400, "SQSHLU"),
        ] {
            for size in 0..if name == "SQSHLU" { 4 } else { 3 } {
                let bits = 8_u16 << size;
                for form in 0..3 {
                    if name == "SQSHLU" && bits == 64 && form == 0 {
                        continue;
                    }
                    let prefix = match form {
                        0 => 0,
                        1 => 1 << 30,
                        _ => 0x5000_0000,
                    };
                    for shift_index in 0..u32::from(bits) {
                        let (shift, encoded) = if name == "SQSHLU" {
                            (shift_index, u32::from(bits) + shift_index)
                        } else {
                            (shift_index + 1, 2 * u32::from(bits) - shift_index - 1)
                        };
                        for (rd, rn) in [(0, 1), (1, 1), (31, 31), (0, 31)] {
                            let word = base | prefix | (encoded << 16) | (rn << 5) | rd;
                            let insn = decode_word(word);
                            let expected_name = if form == 1 && name != "SQSHLU" {
                                format!("{name}2")
                            } else {
                                name.to_string()
                            };
                            assert_eq!(
                                insn.vector_shape(),
                                if form == 2 {
                                    None
                                } else {
                                    Some((bits, (if form == 1 { 128 } else { 64 }) / bits))
                                },
                                "{word:08x}"
                            );
                            let OperandView::Immediate(immediate) = insn.operand(2) else {
                                panic!("shift immediate");
                            };
                            assert_eq!(immediate.try_u64(), Ok(u64::from(shift)));
                            assert_eq!(lift_word(word).0, expected_name);
                            assert_eq!(lift_word_ir(word).0, expected_name);
                            let entry = ARM64_SEMANTICS
                                .iter()
                                .find(|entry| entry.mnemonic == expected_name)
                                .unwrap();
                            assert_eq!(
                                crate::arm64::coverage::audited_fidelity(entry).coverage,
                                architectura_core::SemanticCoverage::Exact
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn rounded_and_saturating_shifts_decode_register_and_immediate_forms() {
        for (base, u, name, saturating) in [
            (0x0e20_5400, 0, "SRSHL", false),
            (0x0e20_5400, 1, "URSHL", false),
            (0x0e20_4c00, 0, "SQSHL", true),
            (0x0e20_4c00, 1, "UQSHL", true),
            (0x0e20_5c00, 0, "SQRSHL", true),
            (0x0e20_5c00, 1, "UQRSHL", true),
        ] {
            for size in 0..4 {
                let bits = 8_u16 << size;
                for form in 0..3 {
                    if size == 3 && form == 0 || !saturating && form == 2 && size != 3 {
                        continue;
                    }
                    let count = match form {
                        0 => 64 / bits,
                        1 => 128 / bits,
                        _ => 1,
                    };
                    let prefix = match form {
                        0 => 0,
                        1 => 1 << 30,
                        _ => 0x5000_0000,
                    };
                    for (rd, rn, rm) in [(0, 1, 2), (1, 1, 2), (2, 1, 2), (31, 31, 31)] {
                        let word =
                            base | (u << 29) | (size << 22) | (rm << 16) | (rn << 5) | rd | prefix;
                        let insn = decode_word(word);
                        assert_eq!(
                            insn.vector_shape(),
                            if form == 2 { None } else { Some((bits, count)) },
                            "{word:08x}"
                        );
                        assert_eq!(lift_word(word).0, name);
                        assert_eq!(lift_word_ir(word).0, name);
                        if matches!(name, "SQSHL" | "UQSHL") {
                            for shift in 0..u32::from(bits) {
                                let word = 0x0f00_7400
                                    | (u << 29)
                                    | ((u32::from(bits) + shift) << 16)
                                    | (rn << 5)
                                    | rd
                                    | prefix;
                                let insn = decode_word(word);
                                let OperandView::Immediate(immediate) = insn.operand(2) else {
                                    panic!("immediate saturating shift");
                                };
                                assert_eq!(immediate.try_u64(), Ok(u64::from(shift)));
                                assert_eq!(lift_word(word).0, name);
                                assert_eq!(lift_word_ir(word).0, name);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn unary_and_mixed_saturation_decode_scalar_and_vector_forms() {
        use architectura_core::SemanticCoverage;
        for (base, u, name) in [
            (0x0e20_7800, 0, "SQABS"),
            (0x0e20_7800, 1, "SQNEG"),
            (0x0e20_3800, 0, "SUQADD"),
            (0x0e20_3800, 1, "USQADD"),
        ] {
            for size in 0..4 {
                let bits = 8_u16 << size;
                for form in 0..3 {
                    if size == 3 && form == 0 {
                        continue;
                    }
                    let count = match form {
                        0 => 64 / bits,
                        1 => 128 / bits,
                        _ => 1,
                    };
                    for (rd, rn) in [(0, 1), (1, 1), (31, 31), (0, 31)] {
                        let word = base
                            | (u << 29)
                            | (size << 22)
                            | (rn << 5)
                            | rd
                            | match form {
                                0 => 0,
                                1 => 1 << 30,
                                _ => 0x5000_0000,
                            };
                        let insn = decode_word(word);
                        assert_eq!(
                            insn.vector_shape(),
                            if form == 2 { None } else { Some((bits, count)) },
                            "{word:08x}"
                        );
                        let (lifted, _) = lift_word(word);
                        assert_eq!(lifted, name);
                        let entry = ARM64_SEMANTICS
                            .iter()
                            .find(|entry| entry.mnemonic == name)
                            .unwrap();
                        assert_eq!(
                            crate::arm64::coverage::audited_fidelity(entry).coverage,
                            SemanticCoverage::Exact
                        );
                        assert_eq!(lift_word_ir(word).0, name);
                    }
                }
            }
        }
    }

    #[test]
    fn halving_subtract_and_fixed_long_shift_decode_arrangements_and_aliases() {
        for size in 0..3 {
            let narrow = 8_u16 << size;
            for q in 0..=1 {
                for (rd, rn, rm) in [(0, 1, 2), (1, 1, 2), (2, 1, 2), (31, 31, 31)] {
                    for (u, name) in [(0, "SHSUB"), (1, "UHSUB")] {
                        let word = 0x0e20_2400
                            | (u << 29)
                            | (q << 30)
                            | (size << 22)
                            | (rm << 16)
                            | (rn << 5)
                            | rd;
                        let insn = decode_word(word);
                        assert_eq!(insn.vector_shape(), Some((narrow, (64 << q) / narrow)));
                        assert_eq!(lift_word(word).0, name);
                        assert_eq!(lift_word_ir(word).0, name);
                    }
                    let word = 0x2e21_3800 | (q << 30) | (size << 22) | (rn << 5) | rd;
                    let insn = decode_word(word);
                    let name = if q == 0 { "SHLL" } else { "SHLL2" };
                    assert_eq!(insn.vector_shape(), Some((narrow * 2, 64 / narrow)));
                    let OperandView::Immediate(shift) = insn.operand(2) else {
                        panic!("fixed shift immediate");
                    };
                    assert_eq!(shift.try_u64(), Ok(u64::from(narrow)));
                    assert_eq!(lift_word(word).0, name);
                    assert_eq!(lift_word_ir(word).0, name);
                }
            }
        }
    }

    #[test]
    fn absolute_difference_forms_decode_all_arrangements_aliases_and_high_halves() {
        use architectura_core::{RegisterDesc, SemanticCoverage};
        for (base, signed_name, unsigned_name, long) in [
            (0x0e20_7400_u32, "SABD", "UABD", false),
            (0x0e20_7c00, "SABA", "UABA", false),
            (0x0e20_7000, "SABDL", "UABDL", true),
            (0x0e20_5000, "SABAL", "UABAL", true),
        ] {
            for unsigned in [false, true] {
                for q in 0..=1 {
                    for size in 0..3 {
                        let narrow = 8_u16 << size;
                        let shape = if long {
                            (narrow * 2, 64 / narrow)
                        } else {
                            (narrow, (64 << q) / narrow)
                        };
                        let mut name =
                            if unsigned { unsigned_name } else { signed_name }.to_owned();
                        if long && q == 1 {
                            name.push('2');
                        }
                        for (rd, rn, rm) in [(0, 1, 2), (1, 1, 2), (2, 1, 2), (31, 31, 31)] {
                            let word = base
                                | (u32::from(unsigned) << 29)
                                | (q << 30)
                                | (size << 22)
                                | (rm << 16)
                                | (rn << 5)
                                | rd;
                            let insn = decode_word(word);
                            assert_eq!(insn.vector_shape(), Some(shape), "{name}");
                            for (op, register) in [rd, rn, rm].into_iter().enumerate() {
                                assert_eq!(
                                    insn.operand(op),
                                    OperandView::Register(RegisterDesc::physical(
                                        regmap::VEC_BASE + register,
                                        regmap::ARCH,
                                        128
                                    ))
                                );
                            }
                            let (actual_name, rec) = lift_word(word);
                            assert_eq!(actual_name, name);
                            assert_eq!(
                                rec.actions
                                    .iter()
                                    .filter(|a| matches!(a, SemanticAction::WriteReg { .. }))
                                    .count(),
                                2
                            );
                            assert!(rec
                                .actions
                                .iter()
                                .filter_map(|a| match a {
                                    SemanticAction::WriteReg { reg, .. } => Some(reg),
                                    _ => None,
                                })
                                .all(|reg| *reg
                                    == RegisterDesc::physical(
                                        regmap::VEC_BASE + rd,
                                        regmap::ARCH,
                                        reg.bits
                                    )
                                    && matches!(reg.bits, 128 | 2048)));
                            assert_eq!(lift_word_ir(word).0, name);
                            let entry = &ARM64_SEMANTICS
                                [usize::from(sem_index(insn.instruction()).unwrap().get())];
                            assert_eq!(
                                crate::arm64::coverage::audited_fidelity(entry).coverage,
                                SemanticCoverage::Exact
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn fnmul_decodes_scalar_precisions_and_retains_fp_state_and_parent_contracts() {
        use architectura_core::{RegisterDesc, SemanticCoverage};
        for (size, bits) in [(0, 32), (1, 64)] {
            for (rd, rn, rm) in [(0, 1, 2), (1, 1, 2), (2, 1, 2), (31, 31, 31)] {
                let word = 0x1e20_8800 | (size << 22) | (rm << 16) | (rn << 5) | rd;
                let insn = decode_word(word);
                assert_eq!(insn.vector_shape(), None);
                assert_eq!(insn.operand_width(), bits);
                let (name, recording) = lift_word(word);
                assert_eq!(name, "FNMUL");
                let multiply = recording
                    .actions
                    .iter()
                    .position(|action| {
                        matches!(action,
                    SemanticAction::FpBinOp { op: FpOp::Mul, bits: w, .. } if *w == bits)
                    })
                    .unwrap();
                let negate = recording.actions.iter().position(|action| matches!(action,
                    SemanticAction::Intrinsic { descriptor, .. } if descriptor.identity.name == "fp.neg")).unwrap();
                let boundary = recording.actions.iter().position(|action| matches!(action,
                    SemanticAction::Intrinsic { descriptor, .. } if descriptor.identity.name == "aarch64.fnmul.effects")).unwrap();
                let write = recording.actions.iter().position(|action| matches!(action,
                    SemanticAction::WriteReg { reg, .. } if *reg == RegisterDesc::physical(regmap::VEC_BASE + rd, regmap::ARCH, 128))).unwrap();
                assert!(multiply < negate && negate < boundary && boundary < write);
                assert_eq!(
                    recording
                        .actions
                        .iter()
                        .filter(|action| matches!(action, SemanticAction::WriteReg { .. }))
                        .count(),
                    2
                );
                assert_eq!(lift_word_ir(word).0, "FNMUL");
                let entry =
                    &ARM64_SEMANTICS[usize::from(sem_index(insn.instruction()).unwrap().get())];
                assert_eq!(
                    crate::arm64::coverage::audited_fidelity(entry).coverage,
                    SemanticCoverage::MixedPartial
                );
                assert!(crate::arm64::coverage::modeled_with_opaque_boundary(
                    "FNMUL"
                ));
            }
        }
        let half = decode_word(0x1ee2_8820);
        assert_eq!(half.operand_width(), 16);
        assert!(crate::arm64::decode::decoder_profile_supported(
            half.instruction()
        ));
        assert!(sem_index(half.instruction()).is_some());
        assert_eq!(lift_word_ir(0x1ee2_8820).0, "FNMUL");
    }

    #[test]
    fn replicate_loads_decode_all_shapes_wrapping_lists_and_writeback_modes() {
        use architectura_core::RegisterDesc;
        for (base, mnemonic, count) in [
            (0x0d60_c000_u32, "LD2R", 2),
            (0x0d40_e000, "LD3R", 3),
            (0x0d60_e000, "LD4R", 4),
        ] {
            for q in 0..=1 {
                for size in 0..4 {
                    let element_bits = 8_u16 << size;
                    for start in [0, 30, 31] {
                        for (post_bits, writeback) in [
                            (0, Writeback::None),
                            (0x009f_0000, Writeback::Post),
                            (
                                0x0085_0000,
                                Writeback::PostRegister(RegisterDesc::physical(
                                    5,
                                    regmap::ARCH,
                                    64,
                                )),
                            ),
                        ] {
                            let word =
                                base | (q << 30) | (size << 10) | (5 << 5) | start | post_bits;
                            let insn = decode_word(word);
                            assert_eq!(
                                insn.vector_shape(),
                                Some((element_bits, (64 << q) / element_bits))
                            );
                            let OperandView::MultiReg(registers) = insn.operand(0) else {
                                panic!("register list");
                            };
                            assert_eq!(registers.len(), count);
                            for (offset, register) in registers.iter().enumerate() {
                                assert_eq!(
                                    *register,
                                    RegisterDesc::physical(
                                        regmap::VEC_BASE + ((start + offset as u32) % 32),
                                        regmap::ARCH,
                                        128
                                    )
                                );
                            }
                            let OperandView::Memory(memory) = insn.operand(1) else {
                                panic!("memory");
                            };
                            assert_eq!(memory.writeback, writeback);
                            if writeback == Writeback::Post {
                                assert_eq!(
                                    memory.displacement,
                                    count as i64 * i64::from(element_bits / 8)
                                );
                            }
                            let (name, recording) = lift_word(word);
                            assert_eq!(name, mnemonic);
                            assert_eq!(recording.actions.iter().filter(|action| matches!(action, SemanticAction::Load { request, .. } if request.data_width_bits == element_bits)).count(), count);
                            assert_eq!(recording.actions.iter().filter(|action| matches!(action, SemanticAction::WriteReg { reg, .. } if reg.id.cid == 5)).count(), usize::from(writeback != Writeback::None));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn polynomial_byte_multiply_decodes_both_arrangements_and_register_aliases() {
        for q in 0..=1 {
            for (dst, a, b) in [(0, 1, 2), (1, 1, 2), (2, 1, 2), (0, 1, 1), (1, 1, 1)] {
                let word = 0x2e20_9c00 | (q << 30) | (b << 16) | (a << 5) | dst;
                assert_eq!(decode_word(word).vector_shape(), Some((8, 8 << q)));
                let (name, _) = lift_word(word);
                assert_eq!(name, "PMUL");
            }
        }
    }

    #[test]
    fn acquire_release_transfers_keep_width_ordering_and_zero_register_rules() {
        for size in 0..4 {
            let transfer = 8_u16 << size;
            for load in [false, true] {
                let name = match (load, size) {
                    (true, 0) => "LDARB",
                    (true, 1) => "LDARH",
                    (true, _) => "LDAR",
                    (false, 0) => "STLRB",
                    (false, 1) => "STLRH",
                    (false, _) => "STLR",
                };
                for base in [0, 5, 31] {
                    for data in [0, 5, 31] {
                        let word = 0x089f_fc00
                            | (u32::from(load) << 22)
                            | (size << 30)
                            | (base << 5)
                            | data;
                        let insn = decode_word(word);
                        assert_eq!(decoded_memory_bits(word, 1), transfer);
                        let (mnemonic, recording) = lift_word(word);
                        assert_eq!(mnemonic, name);
                        let requests = recording
                            .actions
                            .iter()
                            .filter_map(|action| match action {
                                SemanticAction::Load { request, .. } if load => Some(request),
                                SemanticAction::Store { request, .. } if !load => Some(request),
                                _ => None,
                            })
                            .collect::<Vec<_>>();
                        assert_eq!(requests.len(), 1);
                        let request = requests[0];
                        assert_eq!(request.data_width_bits, transfer);
                        assert_eq!(
                            request.ordering,
                            if load {
                                MemoryOrdering::Acquire
                            } else {
                                MemoryOrdering::Release
                            }
                        );
                        assert_eq!(
                            request.atomicity,
                            Atomicity::GuestDefined {
                                policy: super::pair_memory::GPR_ORDERED,
                                group: None
                            }
                        );
                        assert_eq!(request.reservation, ReservationAction::None);
                        assert_eq!(
                            request.volatility,
                            architectura_core::MemoryVolatility::NonVolatile
                        );
                        assert!(!recording
                            .actions
                            .iter()
                            .any(|action| matches!(action, SemanticAction::Fence { .. })));
                        if load && data == 31 {
                            assert!(!recording
                                .actions
                                .iter()
                                .any(|action| matches!(action, SemanticAction::WriteReg { .. })));
                        }
                        crate::arm64::programs::program_for(name)
                            .unwrap()
                            .verify_for_insn(
                                &insn,
                                &ARM64_SEMANTICS
                                    [usize::from(sem_index(insn.instruction()).unwrap().get())],
                            )
                            .unwrap();
                        lift_word_ir(word);
                    }
                }
            }
        }
        for word in [0x9980_08a0, 0xd980_08a0] {
            let insn = decode_word(word);
            let OperandView::Memory(memory) = insn.operand(1) else {
                panic!("memory");
            };
            assert_eq!(memory.writeback, Writeback::Pre);
            assert_eq!(memory.displacement, -i64::from(memory.size_bits / 8));
            let (_, recording) = lift_word(word);
            assert_prepared_base_write(&recording, 5);
            lift_word_ir(word);
        }
    }

    fn assert_prepared_base_write(recording: &ActionRecorder, base: u32) {
        let (outputs, _) = crate::arm64::recorded_memory_address(recording);
        let writes: Vec<_> = recording
            .actions
            .iter()
            .filter_map(|action| match action {
                SemanticAction::WriteReg { reg, value, .. }
                    if reg.id.cid == base && reg.bits == 64 =>
                {
                    Some(value)
                }
                _ => None,
            })
            .collect();
        assert_eq!(writes, [&ValueRef::Temp(outputs[1])]);
    }

    #[test]
    fn rcpc_forms_preserve_ordering_widths_fp_parents_and_writeback_overlap() {
        let verify = |word: u32, width: u16, load: bool, fp: bool, name: &str| {
            let (mnemonic, recording) = lift_word(word);
            assert_eq!(mnemonic, name, "{word:08x}");
            assert_eq!(decoded_memory_bits(word, 1), width);
            let requests = recording
                .actions
                .iter()
                .filter_map(|action| match action {
                    SemanticAction::Load { request, .. }
                    | SemanticAction::LoadCond { request, .. }
                        if load =>
                    {
                        Some(request)
                    }
                    SemanticAction::Store { request, .. } if !load => Some(request),
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert_eq!(requests.len(), usize::from(!fp));
            for request in requests {
                assert_eq!(request.data_width_bits, width);
                assert_eq!(
                    request.ordering,
                    if load {
                        MemoryOrdering::AcquirePerLocation
                    } else {
                        MemoryOrdering::Release
                    }
                );
                assert_eq!(
                    request.atomicity,
                    Atomicity::GuestDefined {
                        policy: super::pair_memory::GPR_ORDERED,
                        group: None,
                    }
                );
                assert_eq!(
                    request.volatility,
                    architectura_core::MemoryVolatility::NonVolatile
                );
                assert_eq!(request.reservation, ReservationAction::None);
            }
            if fp {
                let name = if load {
                    "aarch64.rcpc.simd.load"
                } else {
                    "aarch64.rcpc.simd.store"
                };
                let encoding = ValueRef::WideImm {
                    limbs: vec![u64::from(word)],
                    bits: 32,
                };
                let prepared = recording
                    .actions
                    .iter()
                    .find_map(|action| match action {
                        SemanticAction::Intrinsic {
                            descriptor,
                            dst: Some(dst),
                            args,
                            ..
                        } if descriptor.identity.name == "aarch64.rcpc.simd.prepare"
                            && args.first() == Some(&encoding) =>
                        {
                            Some(ValueRef::Temp(*dst))
                        }
                        _ => None,
                    })
                    .expect("RCpc SIMD address and permission check");
                assert!(recording.actions.iter().any(|action| matches!(action,
                    SemanticAction::Intrinsic { descriptor, args, dst, .. }
                        if descriptor.identity.name == name && args[0] == encoding && args[1] == prepared && dst.is_some() == load
                )));
            }
            if fp && load {
                assert!(recording.actions.iter().any(|action| matches!(action, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::VEC_BASE + (word & 31) && reg.bits == 128)));
            }
            assert!(!recording
                .actions
                .iter()
                .any(|action| matches!(action, SemanticAction::Fence { .. })));
            lift_word_ir(word);
        };
        for size in 0..4 {
            let width = 8_u16 << size;
            for base in [0, 5, 31] {
                for data in [0, 5, 31] {
                    verify(
                        0x38bf_c000 | size << 30 | base << 5 | data,
                        width,
                        true,
                        false,
                        match size {
                            0 => "LDAPRB",
                            1 => "LDAPRH",
                            _ => "LDAPR",
                        },
                    );
                    for offset in [-256_i32, -1, 0, 255] {
                        let word = 0x1900_0000
                            | size << 30
                            | ((offset as u32 & 511) << 12)
                            | base << 5
                            | data;
                        verify(
                            word | 1 << 22,
                            width,
                            true,
                            false,
                            match size {
                                0 => "LDAPURB",
                                1 => "LDAPURH",
                                _ => "LDAPUR",
                            },
                        );
                        verify(
                            word,
                            width,
                            false,
                            false,
                            match size {
                                0 => "STLURB",
                                1 => "STLURH",
                                _ => "STLUR",
                            },
                        );
                        if size <= 2 {
                            for opc in [2, 3] {
                                if size == 2 && opc == 3 {
                                    continue;
                                }
                                verify(
                                    word | opc << 22,
                                    width,
                                    true,
                                    false,
                                    match size {
                                        0 => "LDAPURSB",
                                        1 => "LDAPURSH",
                                        _ => "LDAPURSW",
                                    },
                                );
                            }
                        }
                    }
                }
            }
        }
        for (size, width, load_opc, store_opc) in [
            (0, 8, 1, 0),
            (1, 16, 1, 0),
            (2, 32, 1, 0),
            (3, 64, 1, 0),
            (0, 128, 3, 2),
        ] {
            for base in [5, 31] {
                for data in [0, 31] {
                    for offset in [-256_i32, -1, 0, 255] {
                        let word = 0x1d00_0800
                            | size << 30
                            | ((offset as u32 & 511) << 12)
                            | base << 5
                            | data;
                        verify(word | load_opc << 22, width, true, true, "LDAPUR");
                        verify(word | store_opc << 22, width, false, true, "STLUR");
                    }
                }
            }
        }
        for size in [2, 3] {
            for base in [0, 5, 31] {
                for data in [0, 5, 31] {
                    let word = 0x19c0_0800 | size << 30 | base << 5 | data;
                    verify(word, 8 << size, true, false, "LDAPR");
                    let insn = decode_word(word);
                    let OperandView::Memory(memory) = insn.operand(1) else {
                        panic!("memory");
                    };
                    assert_eq!(memory.writeback, Writeback::Post);
                    assert_eq!(memory.displacement, i64::from(memory.size_bits / 8));
                    let (_, recording) = lift_word(word);
                    let base_writes = recording.actions.iter().filter(|action| matches!(action, SemanticAction::WriteReg { reg, .. } if reg.id.cid == base)).count();
                    if base == data && base != 31 {
                        // Both the loaded parent and arbitrary base writes are
                        // guarded. SP is distinct from ZR and has no choices.
                        assert_eq!(base_writes, 0);
                        assert_eq!(recording.actions.iter().filter(|action| matches!(action, SemanticAction::WriteRegCond { reg, .. } if reg.id.cid == base && reg.bits == 64)).count(), 2);
                        assert_eq!(
                            recording
                                .actions
                                .iter()
                                .filter(|action| matches!(action, SemanticAction::Choice { .. }))
                                .count(),
                            2
                        );
                        assert!(!recording.actions.iter().any(|action| matches!(
                            action,
                            SemanticAction::BinOp {
                                op: architectura_core::BinOp::Add,
                                ..
                            }
                        )));
                    } else {
                        assert_prepared_base_write(&recording, base);
                    }
                }
            }
        }
    }

    #[test]
    fn decoder_admits_fp16_reductions_without_changing_their_profile_identity() {
        for (word, expected_name) in [
            (0x0E30_C800, "FMAXNMV"),
            (0x0EB0_C800, "FMINNMV"),
            (0x0E30_F800, "FMAXV"),
            (0x0EB0_F800, "FMINV"),
        ] {
            let instruction = decode_word(word);
            assert_eq!(
                instruction.instruction().mnemonic().name().to_uppercase(),
                expected_name
            );
            assert_eq!(instruction.vector_shape(), Some((16, 4)));
            assert!(matches!(
                instruction.operand(1),
                OperandView::Register(register) if register.bits == 128
            ));
            assert_eq!(
                crate::arm64::decoded_profile::classify_decoded_form(instruction.instruction()),
                crate::arm64::decoded_profile::DecodedFormProfile::Fp16Arithmetic,
                "{word:08x}"
            );
            assert!(crate::arm64::decode::decoder_profile_supported(
                instruction.instruction()
            ));
            assert!(sem_index(instruction.instruction()).is_some());
            let (name, recording) = lift_word(word);
            assert_eq!(name, expected_name);
            assert!(!recording
                .actions
                .iter()
                .any(|a| matches!(a, SemanticAction::FpBinOp { .. })));
        }
    }

    #[test]
    fn decode_and_lift_fixed_width_fp_reductions() {
        for (word, expected_name, expected_op) in [
            (0x6E30_C800, "FMAXNMV", FpOp::MaxNm),
            (0x6EB0_C800, "FMINNMV", FpOp::MinNm),
            (0x6E30_F800, "FMAXV", FpOp::Max),
            (0x6EB0_F800, "FMINV", FpOp::Min),
        ] {
            let instruction = decode_word(word);
            assert_eq!(instruction.vector_shape(), Some((32, 4)));
            assert_eq!(
                crate::arm64::decoded_profile::classify_decoded_form(instruction.instruction()),
                crate::arm64::decoded_profile::DecodedFormProfile::FixedWidth,
                "{word:08x}"
            );

            let (name, recording) = lift_word(word);
            assert_eq!(name, expected_name);
            assert_eq!(
                recording
                    .actions
                    .iter()
                    .filter(|action| matches!(
                        action,
                        SemanticAction::FpBinOp { op, bits: 32, .. } if *op == expected_op
                    ))
                    .count(),
                0,
                "integer graphs replace the generic floating-point primitive"
            );
            assert_eq!(
                recording
                    .actions
                    .iter()
                    .filter_map(SemanticAction::intrinsic_descriptor)
                    .filter(|d| d.identity.name == crate::arm64::fp_minmax::UNDERFLOW_QUERY_ID)
                    .count(),
                3
            );
        }
    }

    fn lift_word_effect(word: u32) -> (String, ActionRecorder, SemanticControl<ValueRef>) {
        lift_decoded_effect(decode_word(word))
    }

    fn lift_decoded_effect(
        insn: crate::arm64::decode::FarmInsn,
    ) -> (String, ActionRecorder, SemanticControl<ValueRef>) {
        let idx = sem_index(insn.instruction()).expect("mnemonic in table");
        let entry = lookup(ARM64_SEMANTICS, idx).expect("valid index");
        let name = entry.mnemonic.to_string();

        let mut rec = ActionRecorder::new();
        let profile = profile_of(A64).unwrap();
        let mut state = NoState;
        let effect = {
            let mut ctx = LiftCtx {
                emitter: &mut rec,
                arch: &ARM64_MANIFEST,
                mode: A64,
                profile,
                insn_va: insn.address(),
                next_va: insn.next_address(),
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            crate::arm64::lift(&mut ctx, &insn, entry).expect("decoded instruction must lift")
        };
        (name, rec, effect)
    }

    fn lift_word(word: u32) -> (String, ActionRecorder) {
        let (name, rec, _) = lift_word_effect(word);
        (name, rec)
    }

    #[test]
    fn all_valid_base_bitfield_encodings_route_to_implemented_aliases() {
        let mut aliases = std::collections::BTreeSet::new();
        let mut forms = 0;
        for (bits, bases) in [
            (32, [0x13000000u32, 0x33000000, 0x53000000]),
            (64, [0x93400000u32, 0xb3400000, 0xd3400000]),
        ] {
            for base in bases {
                for immr in 0..bits {
                    for imms in 0..bits {
                        let word = base | (immr << 16) | (imms << 10) | (1 << 5);
                        let (name, record) = lift_word(word);
                        assert!(
                            !matches!(name.as_str(), "UBFM" | "SBFM" | "BFM"),
                            "base spelling escaped alias routing: {word:08x}"
                        );
                        assert!(
                            record.actions.iter().any(|a| matches!(a,
                            SemanticAction::WriteReg { reg, .. } if reg.id.cid == 0)),
                            "alias {name} has no value graph: {word:08x}"
                        );
                        assert!(
                            !record
                                .actions
                                .iter()
                                .any(|a| a.intrinsic_descriptor().is_some()),
                            "alias {name} has an opaque fallback: {word:08x}"
                        );
                        aliases.insert(name);
                        forms += 1;
                    }
                }
            }
        }
        assert_eq!(forms, 15_360);
        for expected in [
            "ASR", "LSL", "LSR", "SBFX", "UBFX", "SBFIZ", "UBFIZ", "BFI", "BFXIL", "SXTB", "SXTH",
            "SXTW", "UXTB", "UXTH",
        ] {
            assert!(aliases.contains(expected), "missing alias {expected}");
        }
    }

    #[test]
    fn yield_is_a_preserved_opaque_form_not_a_pure_nop() {
        let entry = ARM64_SEMANTICS
            .iter()
            .find(|entry| entry.mnemonic == "YIELD")
            .expect("YIELD entry");
        assert_eq!(entry.pattern, Pattern::Opaque);
        assert_eq!(
            entry.recompilation,
            architectura_core::RecompilationDisposition::PreserveForm
        );

        let (name, recording) = lift_word(0xd503_203f);
        assert_eq!(name, "YIELD");
        assert!(recording.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Intrinsic { descriptor, args, .. }
                if descriptor.identity.name == "YIELD" && args.is_empty()
        )));
        let (name, fragment) = lift_word_ir(0xd503_203f);
        assert_eq!(name, "YIELD");
        assert_eq!(
            fragment.recompilation,
            architectura_core::RecompilationDisposition::PreserveForm
        );
        assert!(fragment.nodes.iter().any(|node| matches!(
            node,
            Node::Intrinsic { descriptor, args, .. }
                if descriptor.identity.name == "YIELD" && args.is_empty()
        )));
    }

    fn lift_word_ir(word: u32) -> (String, Fragment) {
        let bytes = word.to_le_bytes();
        let insn = decode_bytes(&bytes, 0x1000);
        let index = sem_index(insn.instruction()).expect("mnemonic in table");
        let entry = lookup(ARM64_SEMANTICS, index).expect("valid index");
        let name = entry.mnemonic.to_string();
        let mut emitter = RtlEmitter::new();
        let profile = profile_of(A64).unwrap();
        let mut state = NoState;
        let effect = {
            let mut ctx = LiftCtx {
                emitter: &mut emitter,
                arch: &ARM64_MANIFEST,
                mode: A64,
                profile,
                insn_va: insn.address(),
                next_va: insn.next_address(),
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            crate::arm64::lift(&mut ctx, &insn, entry).expect("decoded instruction must lift")
        };
        let fragment = emitter.finish(effect);
        fragment.validate().expect("lifted IR must validate");
        (name, fragment)
    }

    fn decoded_memory_bits(word: u32, operand: usize) -> u16 {
        let insn = decode_word(word);
        match insn.operand(operand) {
            OperandView::Memory(memory) => memory.size_bits,
            other => panic!("operand {operand} is not memory: {other:?}"),
        }
    }

    #[test]
    fn decode_and_lift_link_and_register_branches() {
        let context = DecodeContext::for_manifest(
            &ARM64_MANIFEST,
            A64,
            EnabledFeatures::empty(),
            NoDecodeState,
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        let lift = |word: u32| {
            let insn = Farm64Decoder
                .decode(&word.to_le_bytes(), 0x1000, &context)
                .expect("decodes on the base architecture")
                .instruction;
            lift_decoded_effect(insn)
        };

        // BL +8 at 0x1000: farm64 exposes the decoder-resolved absolute label.
        let (name, rec, effect) = lift(0x9400_0002);
        assert_eq!(name, "BL");
        assert!(rec.actions.iter().any(|action| matches!(
            action,
            SemanticAction::WriteReg {
                reg,
                value: ValueRef::Imm {
                    value: 0x1004,
                    bits: 64,
                },
                ..
            } if reg.id.cid == regmap::LR
        )));
        assert_eq!(effect.kind(), ControlTransferKind::Call);
        let call = effect.call().unwrap();
        assert!(matches!(
            call.target().destination(),
            ControlDestination::Target(ControlTarget::Direct(0x1008))
        ));
        assert!(matches!(
            call.continuation().unwrap().target(),
            ControlTarget::Direct(0x1004)
        ));
        assert!(matches!(
            call.link().return_address(),
            ControlLinkValue::Computed(ValueRef::Imm {
                value: 0x1004,
                bits: 64,
            })
        ));

        // BLR X3 captures X3 and writes the architectural link register.
        let (name, rec, effect) = lift(0xD63F_0060);
        assert_eq!(name, "BLR");
        assert!(rec.actions.iter().any(
            |action| matches!(action, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::LR)
        ));
        assert_eq!(effect.kind(), ControlTransferKind::Call);
        let call = effect.call().unwrap();
        assert!(matches!(
            call.target().destination(),
            ControlDestination::Target(ControlTarget::Indirect(ValueRef::Reg(id))) if id.id.cid == 3
        ));
        assert!(matches!(
            call.continuation().unwrap().target(),
            ControlTarget::Direct(0x1004)
        ));
        assert!(matches!(
            call.link().return_address(),
            ControlLinkValue::Computed(ValueRef::Imm {
                value: 0x1004,
                bits: 64,
            })
        ));

        // BR X3 carries no link write.
        let (name, rec, effect) = lift(0xD61F_0060);
        assert_eq!(name, "BR");
        assert!(!rec.actions.iter().any(
            |action| matches!(action, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::LR)
        ));
        assert_eq!(effect.kind(), ControlTransferKind::Jump);
        assert!(matches!(
            effect.edges().unwrap().successors()[0].destination(),
            ControlDestination::Target(ControlTarget::Indirect(ValueRef::Reg(id))) if id.id.cid == 3
        ));

        // The default RET encoding elides X30; an explicit register remains exact.
        let (name, _, effect) = lift(0xD65F_03C0);
        assert_eq!(name, "RET");
        assert_eq!(effect.kind(), ControlTransferKind::Return);
        assert!(matches!(
            effect.edges().unwrap().successors()[0].destination(),
            ControlDestination::Target(ControlTarget::Indirect(ValueRef::Reg(id)))
                if id.id.cid == regmap::LR
        ));
        let (name, _, effect) = lift(0xD65F_0220);
        assert_eq!(name, "RET");
        assert_eq!(effect.kind(), ControlTransferKind::Return);
        assert!(matches!(
            effect.edges().unwrap().successors()[0].destination(),
            ControlDestination::Target(ControlTarget::Indirect(ValueRef::Reg(id))) if id.id.cid == 17
        ));
    }

    #[test]
    fn decode_lse_byte_and_halfword_preserves_memory_width() {
        // LDADDB/H W0, W1, [X5] and CASB/H W0, W1, [X5]. The semantic table
        // intentionally folds suffixes to LDADD/CAS; the decoded memory operand
        // remains the source of the exact access width.
        for (word, expected_name, access_bits, cmpxchg) in [
            (0x3820_00A1_u32, "LDADD", 8, false),
            (0x7820_00A1_u32, "LDADD", 16, false),
            (0x08A0_7CA1_u32, "CAS", 8, true),
            (0x48A0_7CA1_u32, "CAS", 16, true),
        ] {
            let insn = decode_word(word);
            let memory_index = 2;
            assert!(matches!(
                insn.operand(memory_index),
                OperandView::Memory(memory) if memory.size_bits == access_bits
            ));

            let (name, rec, _) = lift_word_effect(word);
            assert_eq!(name, expected_name);
            if cmpxchg {
                assert!(rec.actions.iter().any(|action| matches!(
                    action,
                    SemanticAction::AtomicCmpxchg { event, .. }
                        if event.request().data_width_bits == access_bits
                )));
            } else {
                assert!(rec.actions.iter().any(|action| matches!(
                    action,
                    SemanticAction::AtomicRmw { event, .. }
                        if event.request().data_width_bits == access_bits
                )));
            }
            assert!(rec.actions.iter().any(|action| matches!(
                action,
                SemanticAction::Convert {
                    kind: crate::record::ConvertKind::Zext,
                    to_bits: 32,
                    ..
                }
            )));
        }

        // STADDB aliases an LDADD with discarded Rt and therefore has memory at
        // operand 1 rather than 2, but retains the same one-byte event width.
        let word = 0x3820_00BF_u32;
        let insn = decode_word(word);
        assert!(matches!(
            insn.operand(1),
            OperandView::Memory(memory) if memory.size_bits == 8
        ));
        let (name, rec, _) = lift_word_effect(word);
        assert_eq!(name, "STADD");
        assert!(rec.actions.iter().any(|action| matches!(action,
            SemanticAction::AtomicRmw { event, .. }
                if event.request().data_width_bits == 8
        )));
    }

    #[test]
    fn decode_scalar_narrow_loads_and_stores_preserve_transfer_width() {
        for (word, expected_name, access_bits, load) in [
            (0x3940_00A0_u32, "LDRB", 8, true),
            (0x7940_0020_u32, "LDRH", 16, true),
            (0x39C0_0020_u32, "LDRSB", 8, true),
            (0x79C0_0020_u32, "LDRSH", 16, true),
            (0x7980_0020_u32, "LDRSH", 16, true),
            (0xB980_0020_u32, "LDRSW", 32, true),
            (0x3900_0020_u32, "STRB", 8, false),
            (0x7900_0020_u32, "STRH", 16, false),
        ] {
            assert_eq!(decoded_memory_bits(word, 1), access_bits, "{word:08x}");
            let (name, record) = lift_word(word);
            assert_eq!(name, expected_name);
            let request = record
                .actions
                .iter()
                .find_map(|action| match (load, action) {
                    (true, SemanticAction::Load { request, .. }) => Some(request),
                    (false, SemanticAction::Store { request, .. }) => Some(request),
                    _ => None,
                });
            assert_eq!(
                request
                    .expect("one matching scalar memory event")
                    .data_width_bits,
                access_bits,
                "{word:08x}"
            );
        }
    }

    #[test]
    fn limited_order_memory_forms_keep_distinct_ordering_for_every_register() {
        for (base, name, width, register_width, load) in [
            (0x88df_7c00_u32, "LDLAR", 32, 32, true),
            (0xc8df_7c00, "LDLAR", 64, 64, true),
            (0x08df_7c00, "LDLARB", 8, 32, true),
            (0x48df_7c00, "LDLARH", 16, 32, true),
            (0x889f_7c00, "STLLR", 32, 32, false),
            (0xc89f_7c00, "STLLR", 64, 64, false),
            (0x089f_7c00, "STLLRB", 8, 32, false),
            (0x489f_7c00, "STLLRH", 16, 32, false),
        ] {
            for rd in 0..32 {
                for rn in 0..32 {
                    let word = base | (rn << 5) | rd;
                    let insn = decode_word(word);
                    assert!(
                        matches!(insn.operand(0), OperandView::Register(reg) if reg.bits == register_width)
                    );
                    assert!(
                        matches!(insn.operand(1), OperandView::Memory(memory) if memory.size_bits == width && memory.displacement == 0 && memory.writeback == Writeback::None)
                    );
                    let (decoded, record) = lift_word(word);
                    assert_eq!(decoded, name);
                    let requests: Vec<_> = record
                        .actions
                        .iter()
                        .filter_map(|action| match (load, action) {
                            (true, SemanticAction::Load { request, .. })
                            | (false, SemanticAction::Store { request, .. }) => Some(request),
                            _ => None,
                        })
                        .collect();
                    assert_eq!(requests.len(), 1);
                    assert_eq!(requests[0].data_width_bits, width);
                    assert_eq!(
                        requests[0].ordering,
                        if !load {
                            MemoryOrdering::ReleaseLimitedRegion
                        } else {
                            MemoryOrdering::AcquireLimitedRegion
                        }
                    );
                    assert_eq!(
                        requests[0].atomicity,
                        Atomicity::GuestDefined {
                            policy: super::pair_memory::GPR_ORDERED,
                            group: None,
                        }
                    );
                    let (_, fragment) = lift_word_ir(word);
                    fragment.validate().unwrap();
                }
            }
        }
    }

    #[test]
    fn unprivileged_memory_forms_preserve_policy_widths_and_all_signed_offsets() {
        for (base, name, width, register_width, load) in [
            (0xb840_0800_u32, "LDTR", 32, 32, true),
            (0xf840_0800, "LDTR", 64, 64, true),
            (0x3840_0800, "LDTRB", 8, 32, true),
            (0x7840_0800, "LDTRH", 16, 32, true),
            (0x38c0_0800, "LDTRSB", 8, 32, true),
            (0x3880_0800, "LDTRSB", 8, 64, true),
            (0x78c0_0800, "LDTRSH", 16, 32, true),
            (0x7880_0800, "LDTRSH", 16, 64, true),
            (0xb880_0800, "LDTRSW", 32, 64, true),
            (0xb800_0800, "STTR", 32, 32, false),
            (0xf800_0800, "STTR", 64, 64, false),
            (0x3800_0800, "STTRB", 8, 32, false),
            (0x7800_0800, "STTRH", 16, 32, false),
        ] {
            for offset in -256_i32..=255 {
                let word = base | ((offset as u32 & 511) << 12) | (1 << 5);
                let insn = decode_word(word);
                assert!(
                    matches!(insn.operand(0), OperandView::Register(reg) if reg.bits == register_width)
                );
                assert!(
                    matches!(insn.operand(1), OperandView::Memory(memory) if memory.size_bits == width && memory.displacement == i64::from(offset) && memory.writeback == Writeback::None)
                );
                let (decoded, record) = lift_word(word);
                assert_eq!(decoded, name);
                let requests: Vec<_> = record
                    .actions
                    .iter()
                    .filter_map(|action| match (load, action) {
                        (true, SemanticAction::Load { request, .. })
                        | (false, SemanticAction::Store { request, .. }) => Some(request),
                        _ => None,
                    })
                    .collect();
                assert_eq!(requests.len(), 1);
                assert_eq!(requests[0].data_width_bits, width);
                assert_eq!(
                    requests[0].privilege,
                    architectura_core::MemoryPrivilegePolicy::Unprivileged
                );
                let (_, fragment) = lift_word_ir(word);
                fragment.validate().unwrap();
            }
        }
    }

    #[test]
    fn unscaled_narrow_memory_forms_keep_signed_offsets_and_transfer_widths() {
        // Base words follow Arm's imm9 unscaled encodings, with Rt=0/Rn=1.
        for (base, mnemonic, bits, register_bits, load) in [
            (0x3840_0020_u32, "LDURB", 8, 32, true),
            (0x7840_0020, "LDURH", 16, 32, true),
            (0x38c0_0020, "LDURSB", 8, 32, true),
            (0x3880_0020, "LDURSB", 8, 64, true),
            (0x78c0_0020, "LDURSH", 16, 32, true),
            (0x7880_0020, "LDURSH", 16, 64, true),
            (0xb880_0020, "LDURSW", 32, 64, true),
            (0x3800_0020, "STURB", 8, 32, false),
            (0x7800_0020, "STURH", 16, 32, false),
        ] {
            for offset in [-256_i32, -1, 0, 1, 255] {
                let word = base | (((offset as u32) & 0x1ff) << 12);
                let insn = decode_word(word);
                assert!(
                    matches!(insn.operand(0), OperandView::Register(reg) if reg.bits == register_bits)
                );
                assert!(matches!(insn.operand(1), OperandView::Memory(mem)
                    if mem.size_bits == bits && mem.displacement == i64::from(offset)
                        && mem.writeback == Writeback::None));
                let (name, record) = lift_word(word);
                assert_eq!(name, mnemonic);
                let requests = record
                    .actions
                    .iter()
                    .filter_map(|action| match (load, action) {
                        (true, SemanticAction::Load { request, .. }) => Some(request),
                        (false, SemanticAction::Store { request, .. }) => Some(request),
                        _ => None,
                    })
                    .collect::<Vec<_>>();
                assert_eq!(requests.len(), 1);
                assert_eq!(requests[0].data_width_bits, bits);
                let (_, fragment) = lift_word_ir(word);
                fragment.validate().unwrap();
            }
        }
    }

    #[test]
    fn pairwise_integer_minmax_decodes_every_fixed_width_arrangement() {
        for (base, mnemonic) in [
            (0x0e22_a420_u32, "SMAXP"),
            (0x2e22_a420, "UMAXP"),
            (0x0e22_ac20, "SMINP"),
            (0x2e22_ac20, "UMINP"),
        ] {
            for q in 0..=1 {
                for size in 0..=2 {
                    let word = base | (q << 30) | (size << 22);
                    let insn = decode_word(word);
                    assert_eq!(
                        insn.vector_shape(),
                        Some((8 << size, (64 << q) / (8 << size)))
                    );
                    let (name, fragment) = lift_word_ir(word);
                    assert_eq!(name, mnemonic);
                    fragment.validate().unwrap();
                }
            }
        }
    }

    #[test]
    fn shift_gap_families_decode_every_legal_immediate_and_shape() {
        for (opcode, mnemonic) in [
            (0x0f00_1420_u32, "SSRA"),
            (0x2f00_1420, "USRA"),
            (0x0f00_3420, "SRSRA"),
            (0x2f00_3420, "URSRA"),
        ] {
            for elem in [8_u32, 16, 32, 64] {
                for q in 0..=1 {
                    if elem == 64 && q == 0 {
                        continue;
                    }
                    for shift in 1..=elem {
                        let word = opcode | (q << 30) | ((2 * elem - shift) << 16);
                        let (name, fragment) = lift_word_ir(word);
                        assert_eq!(name, mnemonic);
                        fragment.validate().unwrap();
                    }
                }
            }
            for shift in 1..=64 {
                let word = opcode | 0x5000_0000 | ((128 - shift) << 16);
                assert_eq!(decode_word(word).vector_shape(), None);
                assert_eq!(lift_word_ir(word).0, mnemonic);
            }
        }
        for (opcode, mnemonic, high_mnemonic) in [
            (0x0f00_8420_u32, "SHRN", "SHRN2"),
            (0x0f00_8c20, "RSHRN", "RSHRN2"),
        ] {
            for elem in [8_u32, 16, 32] {
                for q in 0..=1 {
                    for shift in 1..=elem {
                        let word = opcode | (q << 30) | ((2 * elem - shift) << 16);
                        let (name, fragment) = lift_word_ir(word);
                        assert_eq!(name, if q == 0 { mnemonic } else { high_mnemonic });
                        fragment.validate().unwrap();
                    }
                }
            }
        }
    }

    #[test]
    fn zero_memory_indices_are_constants_in_tile_and_scalar_lifts() {
        for (word, base) in [
            (0xe01f_0207, 16), // LD1B {ZA0H.B[W12,7]}, P0/Z, [X16]
            (0xf87f_7820, 1),  // LDR X0, [X1, XZR, LSL #3]
            (0xf87f_5820, 1),  // LDR X0, [X1, WZR, UXTW #3]
        ] {
            let (_, fragment) = lift_word_ir(word);
            assert!(fragment.nodes.iter().any(|node| matches!(
                node, Node::ReadReg { reg, .. } if reg.id == regmap::gpr(base, 64).id
            )));
            assert!(
                !fragment.nodes.iter().any(|node| matches!(
                    node, Node::ReadReg { reg, .. } if reg.id == regmap::gpr(regmap::XZR, 64).id
                )),
                "{word:#010x} must materialize the zero index"
            );
        }
    }

    #[test]
    fn memory_index_extension_precedes_scaling() {
        for (word, expected_kind) in [
            (
                0xF863_5820_u32, // LDR X0,[X1,W3,UXTW #3]
                crate::record::ConvertKind::Zext,
            ),
            (
                0xF863_D820_u32, // LDR X0,[X1,W3,SXTW #3]
                crate::record::ConvertKind::Sext,
            ),
        ] {
            let (_, record) = lift_word(word);
            assert!(
                record.actions.iter().any(|action| matches!(
                    action,
                    SemanticAction::Convert {
                        kind,
                        a: ValueRef::Reg(index),
                        to_bits: 64,
                        ..
                    } if *kind == expected_kind && index.id.cid == 3 && index.bits == 32
                )),
                "{word:08x} must apply {expected_kind:?} to W3 before address scaling"
            );
        }
    }

    #[test]
    fn decode_scalar_and_pair_exclusives_preserve_width_order_and_reservation() {
        // Canonical table names deliberately shadow all B/H and ordered decoder
        // mnemonics. The event contract must still retain their exact transfer.
        for (word, expected_name, bits, ordering, load) in [
            (0x085F_7CA0, "LDXR", 8, MemoryOrdering::Relaxed, true), // LDXRB W0,[X5]
            (0x485F_FCA0, "LDAXR", 16, MemoryOrdering::Acquire, true), // LDAXRH
            (0xC85F_FCA0, "LDAXR", 64, MemoryOrdering::Acquire, true), // LDAXR X0
            (0x0802_7CA0, "STXR", 8, MemoryOrdering::Relaxed, false), // STXRB W2,W0
            (0x4802_FCA0, "STLXR", 16, MemoryOrdering::Release, false), // STLXRH
            (0xC802_FCA0, "STLXR", 64, MemoryOrdering::Release, false), // STLXR X
        ] {
            assert_eq!(decoded_memory_bits(word, if load { 1 } else { 2 }), bits);
            let (name, record) = lift_word(word);
            assert_eq!(name, expected_name);
            let request = record
                .actions
                .iter()
                .find_map(|action| match (load, action) {
                    (true, SemanticAction::LoadExcl { event, .. }) => Some(event.request()),
                    (false, SemanticAction::StoreExcl { event, .. }) => Some(event.request()),
                    _ => None,
                });
            let request = request.expect("one matching exclusive event");
            assert_eq!(request.data_width_bits, bits);
            assert_eq!(request.ordering, ordering);
            match (&request.atomicity, request.reservation, load) {
                (Atomicity::Atomic(access), ReservationAction::Establish(id), true) => {
                    assert_eq!(id.0, 0);
                    assert_eq!(access.unit, AtomicUnit::Access);
                    assert_eq!(access.scope, AtomicScope::System);
                    assert_eq!(access.domain, AtomicDomain::FullSystem);
                }
                (Atomicity::Atomic(access), ReservationAction::TestAndClear(id), false) => {
                    assert_eq!(id.0, 0);
                    assert_eq!(access.unit, AtomicUnit::Access);
                    assert_eq!(access.scope, AtomicScope::System);
                    assert_eq!(access.domain, AtomicDomain::FullSystem);
                }
                other => panic!("incorrect exclusive contract: {other:?}"),
            }
            assert_eq!(
                record
                    .actions
                    .iter()
                    .filter(|action| matches!(
                        action,
                        SemanticAction::LoadExcl { .. } | SemanticAction::StoreExcl { .. }
                    ))
                    .count(),
                1,
                "one instruction must remain one exclusive event"
            );
            if !load {
                assert!(
                    record.actions.iter().any(|action| matches!(
                        action,
                        SemanticAction::BinOp {
                            op: BinOp::Xor,
                            bits: 1,
                            ..
                        }
                    )),
                    "STXR-family status is 0 on success, the inverse of the neutral success bit"
                );
            }
        }

        for (word, expected_name, bits, ordering, load) in [
            (0xC87F_04A0, "LDXP", 128, MemoryOrdering::Relaxed, true),
            (0xC87F_84A0, "LDAXP", 128, MemoryOrdering::Acquire, true),
            (0x8822_04A0, "STXP", 64, MemoryOrdering::Relaxed, false),
            (0xC822_84A0, "STLXP", 128, MemoryOrdering::Release, false),
        ] {
            assert_eq!(decoded_memory_bits(word, if load { 2 } else { 3 }), bits);
            let (name, record) = lift_word(word);
            assert_eq!(name, expected_name);
            let request = record
                .actions
                .iter()
                .find_map(|action| match (load, action) {
                    (true, SemanticAction::LoadExcl { event, .. }) => Some(event.request()),
                    (false, SemanticAction::StoreExcl { event, .. }) => Some(event.request()),
                    _ => None,
                });
            let request = request.expect("one pair-exclusive event");
            assert_eq!(request.data_width_bits, bits);
            assert_eq!(request.ordering, ordering);
            match (request.reservation, load) {
                (ReservationAction::Establish(id), true)
                | (ReservationAction::TestAndClear(id), false) => assert_eq!(id.0, 0),
                other => panic!("incorrect pair reservation contract: {other:?}"),
            }
            assert!(matches!(
                &request.atomicity,
                Atomicity::Atomic(access)
                    if access.unit == AtomicUnit::Access
                        && access.scope == AtomicScope::System
                        && access.domain == AtomicDomain::FullSystem
            ));
            assert_eq!(
                record
                    .actions
                    .iter()
                    .filter(|action| matches!(
                        action,
                        SemanticAction::LoadExcl { .. } | SemanticAction::StoreExcl { .. }
                    ))
                    .count(),
                1,
                "a pair exclusive must not split into scalar accesses"
            );
            if !load {
                assert!(
                    record.actions.iter().any(|action| matches!(
                        action,
                        SemanticAction::BinOp {
                            op: BinOp::Xor,
                            bits: 1,
                            ..
                        }
                    )),
                    "STXP-family status is 0 on success"
                );
            }
        }
    }

    #[test]
    fn decode_casp_is_one_pair_atomic_with_exact_success_and_failure_ordering() {
        for (word, bits, ordering, failure) in [
            (
                0x0820_7CA2,
                64,
                MemoryOrdering::Relaxed,
                MemoryOrdering::Relaxed,
            ),
            (
                0x4820_7CA2,
                128,
                MemoryOrdering::Relaxed,
                MemoryOrdering::Relaxed,
            ),
            (
                0x4860_7CA2,
                128,
                MemoryOrdering::Acquire,
                MemoryOrdering::Acquire,
            ),
            (
                0x4820_FCA2,
                128,
                MemoryOrdering::Release,
                MemoryOrdering::Relaxed,
            ),
            (
                0x4860_FCA2,
                128,
                MemoryOrdering::AcquireRelease,
                MemoryOrdering::Acquire,
            ),
        ] {
            assert_eq!(decoded_memory_bits(word, 4), bits);
            let (name, record) = lift_word(word);
            assert_eq!(name, "CASP");
            let events = record
                .actions
                .iter()
                .filter_map(|action| match action {
                    SemanticAction::AtomicCmpxchg { event, .. } => Some(event),
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert_eq!(events.len(), 1);
            let event = events[0];
            assert_eq!(event.request().data_width_bits, bits);
            assert_eq!(event.request().ordering, ordering);
            assert_eq!(
                event.descriptor().compare_exchange_failure_ordering,
                CompareExchangeFailureOrdering::Explicit(failure)
            );
            assert!(matches!(
                &event.request().atomicity,
                Atomicity::Atomic(access)
                    if access.unit == AtomicUnit::Access
                        && access.scope == AtomicScope::System
                        && access.domain == AtomicDomain::FullSystem
            ));
            for (cid, expected_writes) in [(0, 1), (1, 1), (2, 0), (3, 0)] {
                assert_eq!(
                    record
                        .actions
                        .iter()
                        .filter(|action| matches!(
                            action,
                            SemanticAction::WriteReg { reg, .. } if reg.id.cid == cid
                        ))
                        .count(),
                    expected_writes,
                    "CASP only overwrites the expected pair"
                );
            }
        }
    }

    #[test]
    fn pair_exclusive_and_casp_ir_are_single_validated_wide_events() {
        let (name, fragment) = lift_word_ir(0x4860_FCA2); // CASPAL X0,X1,X2,X3,[X5]
        assert_eq!(name, "CASP");
        let atomic = fragment.nodes.iter().find_map(|node| match node {
            Node::AtomicCmpxchg { old, ok, event, .. } => Some((*old, *ok, event)),
            _ => None,
        });
        let (old, ok, event) = atomic.expect("CASP atomic event");
        assert_eq!(fragment.value_bits[old.0 as usize], 128);
        assert_eq!(fragment.value_bits[ok.0 as usize], 1);
        assert_eq!(event.request().data_width_bits, 128);
        assert_eq!(event.request().ordering, MemoryOrdering::AcquireRelease);
        assert_eq!(
            fragment
                .nodes
                .iter()
                .filter(|node| matches!(node, Node::AtomicCmpxchg { .. }))
                .count(),
            1
        );

        let (name, fragment) = lift_word_ir(0xC87F_04A0); // LDXP X0,X1,[X5]
        assert_eq!(name, "LDXP");
        assert!(fragment.nodes.iter().any(|node| matches!(
            node,
            Node::LoadExcl { dst, event, .. }
                if fragment.value_bits[dst.0 as usize] == 128
                    && event.request().data_width_bits == 128
        )));

        let (name, fragment) = lift_word_ir(0xC822_84A0); // STLXP W2,X0,X1,[X5]
        assert_eq!(name, "STLXP");
        assert!(fragment.nodes.iter().any(|node| matches!(
            node,
            Node::StoreExcl { value, event, .. }
                if fragment.value_bits[value.0 as usize] == 128
                    && event.request().data_width_bits == 128
                    && event.request().ordering == MemoryOrdering::Release
        )));
    }

    #[test]
    fn decode_barriers_preserve_kind_scope_domain_access_and_completion() {
        // DMB ISHLD, DSB OSHST, and ISB SY exercise all distinctions that were
        // previously collapsed into one target-style sequentially-consistent
        // fence. The recorder must retain the guest barrier request verbatim.
        for (word, expected_name, expected) in [
            (
                0xD503_39BF,
                "DMB",
                (
                    FenceKind::Memory,
                    MemoryOrdering::Acquire,
                    FenceScope::System,
                    FenceDomain::FullSystem,
                    FenceAccess::Reads,
                    FenceCompletion::OrderingOnly,
                ),
            ),
            (
                0xD503_329F,
                "DSB",
                (
                    FenceKind::Memory,
                    MemoryOrdering::Release,
                    FenceScope::System,
                    FenceDomain::FullSystem,
                    FenceAccess::Writes,
                    FenceCompletion::Aarch64DataSynchronization {
                        maintenance: architectura_core::Aarch64DsbMaintenance::None,
                        xs: architectura_core::Aarch64DsbXs::ByHcrxEl2,
                    },
                ),
            ),
            (
                0xD503_3FDF,
                "ISB",
                (
                    FenceKind::InstructionSynchronization,
                    MemoryOrdering::NotApplicable,
                    FenceScope::Core,
                    FenceDomain::NonShareable,
                    FenceAccess::InstructionFetch,
                    FenceCompletion::SynchronizeInstructionStream,
                ),
            ),
        ] {
            let (name, rec) = lift_word(word);
            assert_eq!(name, expected_name);
            let request = rec
                .actions
                .iter()
                .find_map(|action| match action {
                    SemanticAction::Fence { request } => Some(*request),
                    _ => None,
                })
                .expect("barrier emits a fence request");
            assert_eq!(
                (
                    request.kind,
                    request.ordering,
                    request.scope,
                    request.domain,
                    request.access,
                    request.completion,
                ),
                expected,
                "{expected_name} retains decoder barrier metadata"
            );
        }
    }

    /// `ADD X0, X1, X2` (0x8B020020) → the ADD entry → an Add written to X0.
    #[test]
    fn decode_and_lift_add() {
        let (name, rec) = lift_word(0x8B02_0020);
        assert_eq!(name, "ADD");
        assert!(rec
            .actions
            .iter()
            .any(|a| matches!(a, SemanticAction::BinOp { op: BinOp::Add, .. })));
        assert!(rec
            .actions
            .iter()
            .any(|a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == 0)));
    }

    fn assert_shifted_binary_actions(
        word: u32,
        expected_name: &str,
        expected_shift: BinOp,
        expected_amount: u64,
        expected_main: BinOp,
        expected_bits: u16,
        expected_destination: u32,
    ) {
        let (name, recording) = lift_word(word);
        assert_eq!(name, expected_name);
        let shifted = recording
            .actions
            .iter()
            .find_map(|action| match action {
                SemanticAction::BinOp {
                    dst,
                    op,
                    a: ValueRef::Temp(_),
                    b: ValueRef::Imm { value, bits },
                    ..
                } if *op == expected_shift
                    && *value == expected_amount
                    && *bits == expected_bits =>
                {
                    Some(*dst)
                }
                _ => None,
            })
            .unwrap_or_else(|| {
                panic!(
                    "{expected_name} must apply {expected_shift:?} #{expected_amount} at {expected_bits} bits"
                )
            });
        let result = recording
            .actions
            .iter()
            .find_map(|action| match action {
                SemanticAction::BinOp {
                    dst,
                    op,
                    b: ValueRef::Temp(rhs),
                    bits,
                    ..
                } if *op == expected_main && *rhs == shifted && *bits == expected_bits => {
                    Some(*dst)
                }
                _ => None,
            })
            .unwrap_or_else(|| {
                panic!(
                    "{expected_name} must consume the shifted Rm in its {expected_main:?} operation"
                )
            });
        // A 64-bit destination takes the result directly; a 32-bit one is
        // the GPR write contract: zero-extend, then write the 64-bit parent.
        let (written, written_bits) = if expected_bits == 32 {
            let extended = recording
                .actions
                .iter()
                .find_map(|action| match action {
                    SemanticAction::Convert {
                        dst,
                        kind: ConvertKind::Zext,
                        a: ValueRef::Temp(source),
                        to_bits: 64,
                    } if *source == result => Some(*dst),
                    _ => None,
                })
                .unwrap_or_else(|| panic!("{expected_name} zero-extends its W result into X"));
            (extended, 64)
        } else {
            (result, expected_bits)
        };
        assert!(recording.actions.iter().any(|action| matches!(
            action,
            SemanticAction::WriteReg {
                reg,
                value: ValueRef::Temp(value),
                ..
            } if reg.id.cid == expected_destination
                && reg.bits == written_bits
                && *value == written
        )));
    }

    #[test]
    fn decode_and_lift_shifted_register_logical_and_arithmetic_forms() {
        // Encodings independently derived from the A64 shifted-register fields.
        // The first exercises `ORN` with a non-zero `ROR` shift.
        for (word, name, shift, amount, main, bits, destination) in [
            (0xAAE2_784A, "ORN", BinOp::Ror, 30, BinOp::OrNot, 64, 10), // ORN X10,X2,X2,ROR #30
            (0x0A2A_042B, "BIC", BinOp::Shl, 1, BinOp::AndNot, 32, 11), // BIC W11,W1,W10,LSL #1
            (0xCA25_1C83, "EON", BinOp::Shl, 7, BinOp::Xnor, 64, 3),    // EON X3,X4,X5,LSL #7
            (0xAA48_24E6, "ORR", BinOp::LShr, 9, BinOp::Or, 64, 6),     // ORR X6,X7,X8,LSR #9
            (0x8A8B_3149, "AND", BinOp::AShr, 12, BinOp::And, 64, 9),   // AND X9,X10,X11,ASR #12
            (0x8B42_1420, "ADD", BinOp::LShr, 5, BinOp::Add, 64, 0),    // ADD X0,X1,X2,LSR #5
            (0x4B85_0084, "SUB", BinOp::AShr, 0, BinOp::Sub, 32, 4), // SUB W4,W4,W5,ASR #0 (destination aliases Rn)
        ] {
            assert_shifted_binary_actions(word, name, shift, amount, main, bits, destination);
        }
    }

    #[test]
    fn shifted_register_zero_counts_and_unshifted_controls_stay_distinct() {
        for (word, name, shift, main) in [
            (0xAAE2_004A, "ORN", BinOp::Ror, BinOp::OrNot), // ROR #0
            (0xAA48_00E6, "ORR", BinOp::LShr, BinOp::Or),   // LSR #0
            (0x8A8B_0149, "AND", BinOp::AShr, BinOp::And),  // ASR #0
        ] {
            assert_shifted_binary_actions(word, name, shift, 0, main, 64, word & 0x1f);
        }

        for (word, expected_name, expected_main) in [
            (0xAA22_004A, "ORN", BinOp::OrNot),
            (0x0A2A_002B, "BIC", BinOp::AndNot),
            (0xCA25_0083, "EON", BinOp::Xnor),
        ] {
            let (name, recording) = lift_word(word);
            assert_eq!(name, expected_name);
            assert!(recording.actions.iter().any(|action| matches!(
                action,
                SemanticAction::BinOp { op, .. } if *op == expected_main
            )));
            assert!(!recording.actions.iter().any(|action| matches!(
                action,
                SemanticAction::BinOp {
                    op: BinOp::Shl | BinOp::LShr | BinOp::AShr | BinOp::Ror,
                    ..
                }
            )));
        }
    }

    #[test]
    fn shifted_w_register_form_retains_zero_extending_write_contract() {
        let (_, recording) = lift_word(0x0A2A_042B); // BIC W11,W1,W10,LSL #1
                                                     // The W11 result is zero-extended and written as the whole of X11.
        assert!(recording.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Convert {
                kind: ConvertKind::Zext,
                to_bits: 64,
                ..
            }
        )));
        assert!(recording.actions.iter().any(|action| matches!(
            action,
            SemanticAction::WriteReg { reg, .. } if reg.id.cid == 11 && reg.bits == 64
        )));
        assert!(!recording.actions.iter().any(|action| matches!(
            action,
            SemanticAction::WriteReg { reg, .. } if reg.id.cid == 11 && reg.bits == 32
        )));
        assert_eq!(
            ARM64_MANIFEST.register_file.write_rules.gpr_zero_extend_to,
            Some(64),
            "a 32-bit destination write clears the upper half of X11"
        );
        assert!(recording.actions.iter().all(|action| !matches!(
            action,
            SemanticAction::BinOp {
                op: BinOp::Shl | BinOp::AndNot,
                bits,
                ..
            } if *bits != 32
        )));
    }

    #[test]
    fn shifted_flag_setting_forms_use_the_modified_rhs() {
        for (word, name, shift, amount, main, bits) in [
            (0xEA62_0C20, "BICS", BinOp::LShr, 3, BinOp::AndNot, 64), // BICS X0,X1,X2,LSR #3
            (0xAB02_0C20, "ADDS", BinOp::Shl, 3, BinOp::Add, 64),     // ADDS X0,X1,X2,LSL #3
            (0x6B82_1020, "SUBS", BinOp::AShr, 4, BinOp::Sub, 32),    // SUBS W0,W1,W2,ASR #4
        ] {
            assert_shifted_binary_actions(word, name, shift, amount, main, bits, 0);
            let (_, recording) = lift_word(word);
            for flag in [regmap::N, regmap::Z, regmap::C, regmap::V] {
                assert!(
                    recording.actions.iter().any(|action| matches!(
                        action,
                        SemanticAction::WriteReg { reg, .. } if reg.id.cid == flag
                    )),
                    "{name} must update NZCV"
                );
            }
        }
    }

    #[test]
    fn decode_and_lift_extended_register_arithmetic_matrix() {
        for bits in [32_u16, 64] {
            // Every option is allocated for both sizes: a 32-bit UXTX/SXTX
            // reads Wm and only shifts it.
            let options: &[u32] = &[0, 1, 2, 3, 4, 5, 6, 7];
            for (op_bits, name, operation, writes_flags) in [
                (0, "ADD", BinOp::Add, false),
                (1 << 29, "ADDS", BinOp::Add, true),
                (1 << 30, "SUB", BinOp::Sub, false),
                ((1 << 30) | (1 << 29), "SUBS", BinOp::Sub, true),
            ] {
                for &option in options {
                    for amount in 0..=4_u32 {
                        let sf = u32::from(bits == 64) << 31;
                        let word = sf
                            | 0x0B20_0000
                            | op_bits
                            | (2 << 16)
                            | (option << 13)
                            | (amount << 10)
                            | (1 << 5);
                        let (decoded_name, recording) = lift_word(word);
                        assert_eq!(decoded_name, name, "{word:08x}");
                        assert!(
                            recording.actions.iter().any(|action| matches!(
                                action,
                                SemanticAction::BinOp { op, bits: width, .. }
                                    if *op == operation && *width == bits
                            )),
                            "{decoded_name} {word:08x} must perform {operation:?}"
                        );
                        let source_bits = match option & 3 {
                            0 => 8,
                            1 => 16,
                            2 => 32,
                            3 => 64,
                            _ => unreachable!(),
                        };
                        if source_bits < bits {
                            let expected = if option & 4 == 0 {
                                ConvertKind::Zext
                            } else {
                                ConvertKind::Sext
                            };
                            assert!(
                                recording.actions.iter().any(|action| matches!(
                                    action,
                                    SemanticAction::Convert {
                                        kind,
                                        to_bits,
                                        ..
                                    } if *kind == expected && *to_bits == bits
                                )),
                                "{decoded_name} {word:08x} must apply {expected:?}"
                            );
                        }
                        if amount != 0 {
                            assert!(
                                recording.actions.iter().any(|action| matches!(
                                    action,
                                    SemanticAction::BinOp {
                                        op: BinOp::Shl,
                                        b: ValueRef::Imm { value, .. },
                                        bits: width,
                                        ..
                                    } if *value == u64::from(amount) && *width == bits
                                )),
                                "{decoded_name} {word:08x} must shift by {amount}"
                            );
                        }
                        for flag in [regmap::N, regmap::Z, regmap::C, regmap::V] {
                            assert_eq!(
                                recording.actions.iter().any(|action| matches!(
                                    action,
                                    SemanticAction::WriteReg { reg, .. } if reg.id.cid == flag
                                )),
                                writes_flags,
                                "{decoded_name} {word:08x} flag {flag}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn decode_and_lift_all_fmov_data_shapes() {
        // LLVM MC 21 encodings spanning scalar, immediate, GP↔FP, lane, and
        // AdvSIMD-immediate forms. Every one must select the compositional FMOV
        // program. A scalar SIMD write replaces Q. A W write replaces X.
        for (word, destination_bits) in [
            (0x1E20_4020, 128), // FMOV S0, S1
            (0x1E6F_1002, 128), // FMOV D2, #1.5
            (0x1E26_0083, 64),  // FMOV W3, S4: the W write is the X3 write
            (0x9E67_00C5, 128), // FMOV D5, X6
            (0x9EAE_0107, 64),  // FMOV X7, V8.D[1]
            (0x9EAF_0149, 128), // FMOV V9.D[1], X10
            (0x4F03_F700, 128), // FMOV V0.4S, #1.5
            (0x6F00_F401, 128), // FMOV V1.2D, #2.0
        ] {
            let (name, recording) = lift_word(word);
            assert_eq!(name, "FMOV");
            assert!(recording.actions.iter().any(|action| matches!(
                action,
                SemanticAction::WriteReg { reg, .. } if reg.bits == destination_bits
            )));
        }

        let (_, lane_extract) = lift_word(0x9EAE_0107);
        assert!(lane_extract.actions.iter().any(|action| matches!(
            action,
            SemanticAction::BinOp {
                op: BinOp::LShr,
                bits: 128,
                ..
            }
        )));
        let (_, lane_insert) = lift_word(0x9EAF_0149);
        assert!(lane_insert.actions.iter().any(|action| {
            action
                .intrinsic_descriptor()
                .is_some_and(|descriptor| descriptor.identity.name == "vec.insert")
        }));
        let (_, vector_immediate) = lift_word(0x4F03_F700);
        assert_eq!(
            vector_immediate
                .actions
                .iter()
                .filter(|action| {
                    action.intrinsic_descriptor().is_some_and(|descriptor| {
                        descriptor.identity.name == "vec.insert"
                            && descriptor.outputs[0].bits == 128
                    })
                })
                .count(),
            4,
            "V0.4S immediate broadcast must insert the element into every lane"
        );
    }

    #[test]
    fn decode_and_lift_scalar_fp_round_convert_compare_and_js_families() {
        // Bytes independently assembled with LLVM MC 21 from canonical Arm
        // spellings. These cover both precision widths and every directed mode.
        for (word, expected_name, expected_intrinsic) in [
            (0x1E66_4062, "FRINTA", "aarch64.frinta.effects"), // FRINTA D2,D3
            (0x1E27_C0A4, "FRINTI", "aarch64.frinti.effects"), // FRINTI S4,S5
            (0x1E67_416A, "FRINTX", "aarch64.frintx.exact.effects"), // FRINTX D10,D11
            (0x1E28_C020, "FRINT32X", "aarch64.frint32x.effects"), // FRINT32X S0,S1
            (0x1E68_4062, "FRINT32Z", "aarch64.frint32z.effects"), // FRINT32Z D2,D3
            (0x1E29_C0A4, "FRINT64X", "aarch64.frint64x.effects"), // FRINT64X S4,S5
            (0x1E69_40E6, "FRINT64Z", "aarch64.frint64z.effects"), // FRINT64Z D6,D7
            (0x1E24_0020, "FCVTAS", "fp.to_sint.rna"),         // FCVTAS W0,S1
            (0x9E65_0062, "FCVTAU", "fp.to_uint.rna"),         // FCVTAU X2,D3
            (0x1E60_00A4, "FCVTNS", "fp.to_sint.rne"),         // FCVTNS W4,D5
            (0x9E21_00E6, "FCVTNU", "fp.to_uint.rne"),         // FCVTNU X6,S7
            (0x1E30_0128, "FCVTMS", "fp.to_sint.rtn"),         // FCVTMS W8,S9
            (0x9E71_016A, "FCVTMU", "fp.to_uint.rtn"),         // FCVTMU X10,D11
            (0x1E68_01AC, "FCVTPS", "fp.to_sint.rtp"),         // FCVTPS W12,D13
            (0x9E29_01EE, "FCVTPU", "fp.to_uint.rtp"),         // FCVTPU X14,S15
            (0x1E78_0230, "FCVTZS", "fp.to_sint.rtz"),         // FCVTZS W16,D17
            (0x9E39_0272, "FCVTZU", "fp.to_uint.rtz"),         // FCVTZU X18,S19
            (0x9E22_02B4, "SCVTF", "sint.to_fp"),              // SCVTF S20,X21
            (0x1E63_02F6, "UCVTF", "uint.to_fp"),              // UCVTF D22,W23
            (0x1E62_4338, "FCVT", "fp.convert"),               // FCVT S24,D25
            (0x1E02_E020, "SCVTF", "sint.to_fp"),              // SCVTF S0,W1,#8
            (0x9E43_C062, "UCVTF", "uint.to_fp"),              // UCVTF D2,X3,#16
            (0x1E18_E4A4, "FCVTZS", "fp.to_sint.rtz"),         // FCVTZS W4,S5,#7
            (0x9E59_80E6, "FCVTZU", "fp.to_uint.rtz"),         // FCVTZU X6,D7,#32
            (0x1E02_E020, "SCVTF", "aarch64.scvtf.effects"),   // SCVTF S0,W1,#8
            (0x9E43_C062, "UCVTF", "aarch64.ucvtf.effects"),   // UCVTF D2,X3,#16
            (0x1E18_E4A4, "FCVTZS", "aarch64.fcvtzs.effects"), // FCVTZS W4,S5,#7
            (0x9E59_80E6, "FCVTZU", "aarch64.fcvtzu.effects"), // FCVTZU X6,D7,#32
        ] {
            let (name, recording) = lift_word(word);
            assert_eq!(name, expected_name);
            assert!(
                recording
                    .actions
                    .iter()
                    .any(|action| action.intrinsic_name() == Some(expected_intrinsic)),
                "{expected_name} must retain {expected_intrinsic}"
            );
        }

        let (_, frinti) = lift_word(0x1E27_C0A4);
        assert!(frinti
            .actions
            .iter()
            .any(|action| { action.intrinsic_name() == Some("aarch64.frinti.effects") }));
        let (_, frintx) = lift_word(0x1E67_416A);
        assert!(frintx
            .actions
            .iter()
            .any(|action| { action.intrinsic_name() == Some("aarch64.frintx.exact.effects") }));

        for (word, expected_name, marker) in [
            (0x1E21_140A, "FCCMP", "aarch64.fccmp.quiet.effects"),
            (0x1E63_C455, "FCCMPE", "aarch64.fccmpe.signaling.effects"),
        ] {
            let (name, recording) = lift_word(word);
            assert_eq!(name, expected_name);
            for cid in [regmap::N, regmap::Z, regmap::C, regmap::V] {
                assert_eq!(
                    recording
                        .actions
                        .iter()
                        .filter(|action| matches!(action,
                    SemanticAction::WriteReg {reg,..} if reg.id.cid==cid))
                        .count(),
                    1
                );
            }
            assert!(recording
                .actions
                .iter()
                .any(|action| action.intrinsic_name() == Some(marker)));
        }

        let (name, recording) = lift_word(0x1E7E_00A4); // FJCVTZS W4,D5
        assert_eq!(name, "FJCVTZS");
        let js = recording
            .actions
            .iter()
            .filter_map(SemanticAction::intrinsic_descriptor)
            .filter(|descriptor| descriptor.identity.name == "aarch64.fjcvtzs.effects")
            .collect::<Vec<_>>();
        assert_eq!(js.len(), 1);
        assert_eq!(js[0].identity.revision, 1);
        assert_eq!(js[0].inputs.len(), 2);
        assert!(js[0].outputs.is_empty());
        for cid in [regmap::N, regmap::Z, regmap::C, regmap::V] {
            assert_eq!(
                recording
                    .actions
                    .iter()
                    .filter(|action| matches!(
                        action,
                        SemanticAction::WriteReg { reg, .. } if reg.id.cid == cid
                    ))
                    .count(),
                1
            );
        }
    }

    /// `BIC X0, X1, X2` (0x8A22_0020) → the declarative `AndNot` op.
    #[test]
    fn decode_and_lift_bic() {
        let (name, rec) = lift_word(0x8A22_0020);
        assert_eq!(name, "BIC");
        assert!(rec.actions.iter().any(|a| matches!(
            a,
            SemanticAction::BinOp {
                op: BinOp::AndNot,
                ..
            }
        )));
    }

    /// `LDR X0, [X1]` (0xF940_0020) → the LDR entry → a Load of the memory source.
    #[test]
    fn decode_and_lift_ldr() {
        let (name, rec) = lift_word(0xF940_0020);
        assert_eq!(name, "LDR");
        assert!(rec
            .actions
            .iter()
            .any(|a| matches!(a, SemanticAction::Load { .. })));
    }

    /// farm64 represents `[Xn], Xm` as a memory operand followed by a register
    /// operand. `ST3 {v5.d-v7.d}[0], [x6], x6` deliberately aliases Xm with Xn:
    /// the adapter must retain X6 as the update source, perform all stores at the
    /// original base, then write X6 exactly once.
    #[test]
    fn decode_post_register_retains_update_register_and_order() {
        const ST3_POST_X6: u32 = 0x0D86_A4C5;
        let insn = decode_word(ST3_POST_X6);
        match insn.operand(1) {
            OperandView::Memory(memory) => assert!(matches!(
                memory.writeback,
                Writeback::PostRegister(reg) if reg.id.cid == 6
            )),
            _ => panic!("operand 1 is the bracketed memory operand"),
        }
        assert!(matches!(
            insn.operand(2),
            OperandView::Register(reg) if reg.id.cid == 6
        ));

        let (name, rec) = lift_word(ST3_POST_X6);
        assert_eq!(name, "ST3");
        let stores: Vec<_> = rec
            .actions
            .iter()
            .enumerate()
            .filter_map(|(position, action)| {
                matches!(action, SemanticAction::Store { .. }).then_some(position)
            })
            .collect();
        assert_eq!(
            stores.len(),
            3,
            "single-lane ST3 stores one lane per register"
        );

        let writes: Vec<_> = rec
            .actions
            .iter()
            .enumerate()
            .filter_map(|(position, action)| match action {
                SemanticAction::WriteReg { reg, value, .. } if reg.id.cid == 6 => {
                    Some((position, value))
                }
                _ => None,
            })
            .collect();
        assert_eq!(writes.len(), 1, "post-index writes X6 exactly once");
        assert!(stores.iter().all(|position| *position < writes[0].0));
        assert!(rec.actions.iter().any(|action| matches!(action,
            SemanticAction::Intrinsic { descriptor, dst: Some(dst), args, .. }
                if descriptor.identity.name == "aarch64.simd.structure.postindex_address"
                    && writes[0].1 == &ValueRef::Temp(*dst)
                    && matches!(args.as_slice(), [ValueRef::Reg(lhs), ValueRef::Reg(rhs)] if lhs.id.cid == 6 && rhs.id.cid == 6)
        )));
    }

    /// `LDADDAL X1, X2, [X3]` (0xF8E1_0062) — a fully-suffixed LSE atomic. `sem_index`
    /// must fold the `AL` ordering suffix onto the base `LDADD` row and lift an
    /// atomic add. Proves the suffix-normalization decode path end-to-end.
    #[test]
    fn decode_and_lift_ldaddal() {
        let (name, rec) = lift_word(0xF8E1_0062);
        assert_eq!(name, "LDADD", "LDADDAL folds to the LDADD base row");
        assert!(rec.actions.iter().any(|a| matches!(
            a,
            SemanticAction::AtomicRmw {
                op: architectura_core::AtomicOp::Add,
                event,
                ..
            }
            if event.request().ordering == MemoryOrdering::AcquireRelease
        )));

        // The failed CASAL read is acquire-only: release ordering applies only
        // to the successful write. This must survive decoder → VM → recorder.
        let (name, rec) = lift_word(0xC8E0_FC61); // CASAL X0, X1, [X3]
        assert_eq!(name, "CAS");
        assert!(rec.actions.iter().any(|action| matches!(
            action,
            SemanticAction::AtomicCmpxchg { event, .. }
                if event.request().ordering == MemoryOrdering::AcquireRelease
                    && event.descriptor().compare_exchange_failure_ordering
                        == CompareExchangeFailureOrdering::Explicit(MemoryOrdering::Acquire)
        )));
    }
}
