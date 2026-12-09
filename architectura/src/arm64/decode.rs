//! farm64 decoder adapter (feature `farm64`). Bridges real AArch64 bytes to the
//! neutral [`InsnView`]/[`DecodedInsn`] surface. Mnemonics are already
//! alias-resolved by farm64, so `sem_index` is a direct uppercased-name lookup
//! into [`ARM64_SEMANTICS`]. Pure branch edges
//! (`B`/`B.cond`/`CBZ`/`TBZ`) are classified by flow-control rather than the
//! table; `BL`/`BLR`/`BR`/`RET` resolve to programs because they also carry link
//! register dataflow or an indirect target.

use std::collections::HashMap;
use std::fmt;
use std::sync::OnceLock;

use architectura_core::decoder::{DecodeContext, DecodeOutcome, NoDecodeState};
use architectura_core::AddrSpace;
use architectura_core::{
    Aarch64DsbMaintenance, Aarch64DsbXs, Architecture, ArchitectureProfileId,
    CompareExchangeFailureOrdering, Cond, DecodeFeature, DecodedImmediate, DecodedImmediateError,
    DecodedInsn, Decoder, DecoderFailure, DecoderFailureKind, FenceAccess, FenceCompletion,
    FenceDomain, FenceKind, FenceRequest, FenceScope, FlowClass, InsnView, MemoryOrdering,
    MemoryView, OperandView, RegisterDesc, RegisterExtend, RegisterExtendKind, RegisterShift,
    RegisterShiftKind, SemIndex, SystemRegisterSelector, Writeback,
};
use farm64::{
    Code, Condition, Decoder as FarmDecoder, DecoderOptions, ExtendType, Feature, FlowControl,
    Instruction, MemIndexMode, Mnemonic, Operand, RegClass, Register,
};

use crate::arm64::decoded_profile::{
    classify_decoded_form, is_known_fixed_feature, is_sme_code, is_sme_feature, is_sve_feature,
    DecodedFormProfile,
};
use crate::arm64::decoder_contract_words::DECODER_CONTRACT_WORDS;
use crate::arm64::decoder_extensions::{
    ConditionalFault, Form as ExtensionForm, OrderedTransfer, IDENTITY_WORDS,
};
use crate::arm64::regmap;
use crate::arm64::table::ARM64_SEMANTICS;
use crate::arm64::tlbi::Tlbi;
use crate::arm64::{
    ARM64_FEATURE_FLAGM, ARM64_FEATURE_FLAGM2, ARM64_FEATURE_LSC64B, ARM64_FEATURE_LSCP,
    ARM64_FEATURE_XS, ARM64_MANIFEST, ARM64_PROFILE_BASE, ARM64_PROFILE_BF16,
    ARM64_PROFILE_COMPLEX, ARM64_PROFILE_CRYPTO, ARM64_PROFILE_DOT_PRODUCT,
    ARM64_PROFILE_FIXED_WIDTH_SIMD, ARM64_PROFILE_FP16, ARM64_PROFILE_FP8, ARM64_PROFILE_LSE,
    ARM64_PROFILE_OTHER_EXTENSION, ARM64_PROFILE_SME, ARM64_PROFILE_SVE,
    ARM64_PROFILE_UNKNOWN_EXTENSION,
};

/// Decoder-owned predicate for an AArch64 pure conditional branch.
///
/// This is deliberately metadata rather than a [`SemProgram`](architectura_core::vm::SemProgram):
/// the consumer decides how to construct and discover CFG edges, while archsem
/// preserves the exact architectural test needed to do so.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum ConditionalBranchPredicate {
    /// `B.<cond>` / `BC.<cond>` tests NZCV through the shared condition model.
    Flags(Cond),
    /// `CBZ`/`CBNZ` compares operand `value_operand` with zero.
    Zero {
        value_operand: u8,
        taken_when_zero: bool,
    },
    /// `TBZ`/`TBNZ` tests the bit number held in `bit_operand` of
    /// `value_operand`.
    Bit {
        value_operand: u8,
        bit_operand: u8,
        taken_when_set: bool,
    },
}

/// Complete decoder metadata for one pure AArch64 conditional branch.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ConditionalBranchMetadata {
    pub predicate: ConditionalBranchPredicate,
    /// Decoder-resolved absolute taken address.
    pub taken: u64,
    pub fallthrough: u64,
}

/// Recover the exact predicate and successors of B.cond, CBZ/CBNZ, and
/// TBZ/TBNZ without imposing any CFG construction policy.
pub fn conditional_branch_metadata(insn: &Instruction) -> Option<ConditionalBranchMetadata> {
    use farm64::{Code, Mnemonic};

    let predicate = match insn.code() {
        Code::BCond | Code::BcCond => {
            ConditionalBranchPredicate::Flags(map_condition(insn.condition()?))
        }
        _ => match insn.mnemonic() {
            Mnemonic::Cbz => ConditionalBranchPredicate::Zero {
                value_operand: 0,
                taken_when_zero: true,
            },
            Mnemonic::Cbnz => ConditionalBranchPredicate::Zero {
                value_operand: 0,
                taken_when_zero: false,
            },
            Mnemonic::Tbz => ConditionalBranchPredicate::Bit {
                value_operand: 0,
                bit_operand: 1,
                taken_when_set: false,
            },
            Mnemonic::Tbnz => ConditionalBranchPredicate::Bit {
                value_operand: 0,
                bit_operand: 1,
                taken_when_set: true,
            },
            _ => return None,
        },
    };
    Some(ConditionalBranchMetadata {
        predicate,
        taken: insn.near_branch_target(),
        fallthrough: insn.next_ip(),
    })
}

/// A decoded farm64 instruction and its retained semantic feature choices.
pub struct FarmInsn(Instruction, SemanticFeatures);

struct SemanticFeatures {
    instruction_prefetch: bool,
    gcs: bool,
    apple_apflg: bool,
    apple_prsv: bool,
    apple_afp: bool,
    apple_afp_fmul: bool,
    apple_afp_minmax: bool,
    range_prefetch: bool,
}

impl Default for SemanticFeatures {
    fn default() -> Self {
        Self {
            instruction_prefetch: false,
            gcs: false,
            apple_apflg: false,
            apple_prsv: false,
            apple_afp: false,
            apple_afp_fmul: false,
            apple_afp_minmax: false,
            range_prefetch: true,
        }
    }
}

impl FarmInsn {
    /// Architecture-owned name, including exact forms absent from fARM64.
    pub fn mnemonic_name(&self) -> &str {
        if let Some(tlbi) = self.tlbi() {
            return if tlbi.paired() { "tlbip" } else { "tlbi" };
        }
        crate::arm64::decoder_extensions::Form::decode(self.0.word())
            .map(|f| f.mnemonic())
            .unwrap_or_else(|| self.0.mnemonic().name())
    }

    // Group instructions can carry a list in every source position. Preserve
    // list order and register wrap independently for each native operand.
    fn grouped_operand_map(&self) -> Option<Vec<OperandView>> {
        if let Some(form) = crate::arm64::decoder_extensions::Form::decode(self.0.word()) {
            return Some(form.operands(self.0.word()));
        }
        if let Some(ops) = crate::arm64::apple::operands(self.instruction()) {
            return Some(ops);
        }
        // Decoder aliases omit operands present in their canonical dataflow.
        if let Some((_, omitted)) = register_form_alias(&self.0) {
            let first = convert_operand(&self.0, 0).ok()?;
            let OperandView::Register(r) = first else {
                return None;
            };
            let zero =
                OperandView::Register(RegisterDesc::physical(regmap::XZR, regmap::ARCH, r.bits));
            let source = convert_operand(&self.0, 1).ok()?;
            return Some(match omitted {
                OmittedZeroRegister::Destination => vec![zero, first, source],
                OmittedZeroRegister::FirstSource => vec![first, zero, source],
            });
        }
        match self.0.mnemonic().name() {
            "bfc" if self.0.op_count() == 3 => {
                let dst = convert_operand(&self.0, 0).ok()?;
                let OperandView::Register(r) = dst else {
                    return None;
                };
                return Some(vec![
                    dst,
                    OperandView::Register(RegisterDesc::physical(
                        regmap::XZR,
                        regmap::ARCH,
                        r.bits,
                    )),
                    convert_operand(&self.0, 1).ok()?,
                    convert_operand(&self.0, 2).ok()?,
                ]);
            }
            "cinv" if self.0.op_count() == 3 => {
                let source = convert_operand(&self.0, 1).ok()?;
                let OperandView::Condition(cond) = convert_operand(&self.0, 2).ok()? else {
                    return None;
                };
                return Some(vec![
                    convert_operand(&self.0, 0).ok()?,
                    source.clone(),
                    source,
                    OperandView::Condition(cond.invert()),
                ]);
            }
            _ => {}
        }
        if let Some(ops) = crate::arm64::fp_atomic::operands(self.instruction()) {
            return Some(ops);
        }
        if let Some(ops) = crate::arm64::memory_pair_extra::operands(self.instruction()) {
            return Some(ops);
        }
        if let Some(ops) = crate::arm64::rcw::operands(self.instruction()) {
            return Some(ops);
        }
        if let Some(ops) = crate::arm64::atomic_extra::operands(self.instruction()) {
            return Some(ops);
        }
        if let Some(ops) = crate::arm64::system_extra::operands(self.instruction()) {
            return Some(ops);
        }
        if let Some(ops) = crate::arm64::tindex::operands(self.instruction()) {
            return Some(ops);
        }
        if let Some(ops) = crate::arm64::mops::operands(self.instruction()) {
            return Some(ops);
        }
        if let Some(ops) = crate::arm64::ls64::operands(self.instruction()) {
            return Some(ops);
        }
        if crate::arm64::rcpc::SimdUnscaled::decode(self.0.word()).is_some() {
            return Some(vec![
                convert_operand(&self.0, 0).ok()?,
                convert_operand(&self.0, 1).ok()?,
                unsigned_immediate(u64::from(self.0.word()), 32).ok()?,
            ]);
        }
        if let Some(ops) = crate::arm64::pauth::operands(self.instruction()) {
            return Some(ops);
        }
        if let Some(ops) = crate::arm64::mte_memory::operands(self.instruction()) {
            return Some(ops);
        }
        if let Some(ops) = crate::arm64::base_system::operands(self.instruction()) {
            return Some(ops);
        }
        if crate::arm64::lse_pair::program_for(self.instruction()).is_some() {
            return Some(vec![
                convert_operand(&self.0, 0).ok()?,
                convert_operand(&self.0, 1).ok()?,
                convert_operand(&self.0, 2).ok()?,
                unsigned_immediate(u64::from(self.0.word()), 32).ok()?,
            ]);
        }
        if self.0.code() == Code::SvePsel {
            let Operand::IndexedElement {
                reg, index, imm, ..
            } = self.0.op(2)
            else {
                return None;
            };
            return Some(vec![
                convert_operand(&self.0, 0).ok()?,
                convert_operand(&self.0, 1).ok()?,
                OperandView::Register(map_reg(reg)),
                OperandView::Register(map_reg(index)),
                signed_immediate(imm, 32).ok()?,
            ]);
        }
        crate::arm64::sve_latest::element_bits(self.instruction())
            .or_else(|| crate::arm64::sme_luti6::element_bits(self.instruction()))
            .or_else(|| crate::arm64::sve_crypto_group::element_bits(self.instruction()))
            .or_else(|| crate::arm64::sme_mop4::element_bits(self.instruction()))
            .or_else(|| crate::arm64::bfloat::element_bits(self.instruction()))
            .or_else(|| crate::arm64::fp_scale::element_bits(self.instruction()))
            .or_else(|| crate::arm64::fp8_convert::element_bits(self.instruction()))
            .or_else(|| crate::arm64::vector_lookup::element_bits(self.instruction()))
            .or_else(|| crate::arm64::sme_multiply::element_bits(self.instruction()))
            .or_else(|| crate::arm64::sme_fp_convert::element_bits(self.instruction()))
            .or_else(|| crate::arm64::sme_convert::element_bits(self.instruction()))
            .or_else(|| crate::arm64::sme_group::element_bits(self.instruction()))
            .or_else(|| crate::arm64::sme_array::element_bits(self.instruction()))
            .or_else(|| crate::arm64::sme_tile::group_element_bits(self.instruction()))?;
        let mut operands = Vec::new();
        for i in 0..self.0.op_count() {
            if i == 0
                && let Some(tile) = crate::arm64::sme_mop4::tile_operand(self.instruction())
            {
                operands.push(unsigned_immediate(u64::from(tile), 4).expect("tile number"));
                continue;
            }
            match self.0.op(i) {
                Operand::SveVecGroup {
                    first,
                    count,
                    stride,
                    ..
                } => {
                    for member in 0..count {
                        operands.push(OperandView::Register(regmap::scalable_vector(
                            (u32::from(first.number()) + u32::from(member) * u32::from(stride))
                                % 32,
                        )));
                    }
                }
                Operand::MultiReg { regs, count, .. } => {
                    for member in 0..count {
                        operands.push(OperandView::Register(map_reg(regs[usize::from(member)])));
                    }
                }
                _ => operands.push(convert_operand(&self.0, i).ok()?),
            }
        }
        Some(operands)
    }
    fn flattened_scalable_list(&self) -> Option<(usize, usize)> {
        if matches!(self.0.op(0), Operand::MultiReg {regs,..} if regs[0].class() == RegClass::Sve)
            && (0..self.0.op_count()).any(|i| {
                matches!(
                    self.0.op(i),
                    Operand::SveMem { .. } | Operand::MemExt { .. }
                )
            })
            && let Operand::MultiReg { count, .. } = self.0.op(0)
        {
            return Some((0, count as usize));
        }
        if matches!(self.0.op(0), Operand::SveVecGroup { .. })
            && (0..self.0.op_count()).any(|i| {
                matches!(
                    self.0.op(i),
                    Operand::SveMem { .. } | Operand::MemExt { .. }
                )
            })
            && let Operand::SveVecGroup { count, .. } = self.0.op(0)
        {
            return Some((0, count as usize));
        }
        let operand = match self.0.code() {
            Code::SvePextPair | Code::SveWhilePair => 0,
            Code::SveTbl | Code::SveTbl2 | Code::SveShiftNarrowMulti => 1,
            Code::SveSpliceCon => 2,
            _ => return None,
        };
        match self.0.op(operand) {
            Operand::MultiReg { count, .. } => Some((operand, count as usize)),
            _ => None,
        }
    }
    /// The farm64 operand behind normalized operand `i` of a register-form
    /// alias (`None` for the zero register the alias omits). Other forms keep
    /// native positions.
    fn native_operand_index(&self, i: usize) -> Option<usize> {
        match register_form_alias(&self.0) {
            None => Some(i),
            Some((_, OmittedZeroRegister::Destination)) => i.checked_sub(1),
            Some((_, OmittedZeroRegister::FirstSource)) => match i {
                0 => Some(0),
                1 => None,
                _ => Some(i - 1),
            },
        }
    }
    /// Inspect the decoder-native instruction without bypassing the adapter's
    /// post-index operand validation.
    pub const fn instruction(&self) -> &Instruction {
        &self.0
    }

    pub fn into_instruction(self) -> Instruction {
        self.0
    }

    /// Ordered translation maintenance and its encoded selector.
    pub fn tlbi(&self) -> Option<Tlbi> {
        Tlbi::from_word(self.0.word())
    }
}

impl TryFrom<Instruction> for FarmInsn {
    type Error = DecoderFailure;

    fn try_from(insn: Instruction) -> Result<Self, Self::Error> {
        if Tlbi::in_namespace(insn.word()) {
            return Tlbi::from_word(insn.word())
                .map(|_| Self(insn, SemanticFeatures::default()))
                .ok_or_else(|| {
                    DecoderFailure::new(DecoderFailureKind::InvalidEncoding, insn.ip(), insn.len())
                        .with_detail("unallocated AArch64 TLBI selector or pair register")
                });
        }
        if crate::arm64::decoder_extensions::Form::decode(insn.word()).is_some() {
            return Ok(Self(insn, SemanticFeatures::default()));
        }
        if insn.is_invalid() || !post_register_operands_are_well_formed(&insn) {
            return Err(DecoderFailure::new(
                DecoderFailureKind::InvalidEncoding,
                insn.ip(),
                insn.len(),
            ));
        }
        let candidate = Self(insn, SemanticFeatures::default());
        if candidate.grouped_operand_map().is_some() {
            return Ok(candidate);
        }
        let insn = candidate.0;
        for operand in 0..insn.op_count() {
            convert_operand(&insn, operand).map_err(|error| {
                DecoderFailure::new(DecoderFailureKind::AdapterFailure, insn.ip(), insn.len())
                    .with_detail(format!("farm64 operand conversion failed: {error}"))
            })?;
        }
        Ok(Self(insn, SemanticFeatures::default()))
    }
}

impl InsnView for FarmInsn {
    fn aarch64_prefetch_ir_enabled(&self) -> bool {
        self.1.instruction_prefetch
    }

    fn aarch64_gcs_implemented(&self) -> bool {
        self.1.gcs
    }

    fn aarch64_apple_apflg_implemented(&self) -> bool {
        self.1.apple_apflg
    }

    fn aarch64_apple_prsv_implemented(&self) -> bool {
        self.1.apple_prsv
    }

    fn aarch64_apple_afp_implemented(&self) -> bool {
        self.1.apple_afp
    }

    fn aarch64_apple_afp_fmul_enabled(&self) -> bool {
        self.1.apple_afp && self.1.apple_afp_fmul
    }

    fn aarch64_apple_afp_minmax_enabled(&self) -> bool {
        self.1.apple_afp && self.1.apple_afp_minmax
    }

    fn aarch64_rprfm_implemented(&self) -> bool {
        self.1.range_prefetch
    }

    fn operand_count(&self) -> usize {
        if let Some(operands) = self.grouped_operand_map() {
            return operands.len();
        }
        if self.0.code() == Code::SveExtCon {
            return 4;
        }
        if let Some((_, count)) = self.flattened_scalable_list() {
            return self.0.op_count() + count - 1;
        }
        self.0.op_count()
    }
    fn operand(&self, i: usize) -> OperandView {
        if let Some(operands) = self.grouped_operand_map() {
            return operands[i].clone();
        }
        if i == 0
            && let Some(tile) = crate::arm64::sme_outer::tile_operand(self.instruction())
                .or_else(|| crate::arm64::sme_fp_outer::tile_operand(self.instruction()))
        {
            return unsigned_immediate(u64::from(tile), 4).expect("architectural tile number");
        }
        if let Some((operand, count)) = self.flattened_scalable_list() {
            if i >= operand && i < operand + count {
                if let Operand::MultiReg { regs, .. } = self.0.op(operand) {
                    return OperandView::Register(map_reg(regs[i - operand]));
                }
                if let Operand::SveVecGroup { first, stride, .. } = self.0.op(operand) {
                    return OperandView::Register(regmap::scalable_vector(
                        (u32::from(first.number()) + ((i - operand) as u32) * u32::from(stride))
                            % 32,
                    ));
                }
            }
            let native = if i >= operand + count {
                i - count + 1
            } else {
                i
            };
            return convert_operand(&self.0, native).expect("validated scalable list operand");
        }
        // Constructive SVE EXT's pair is flattened into two ordered sources.
        // The Code and retained bytes preserve its consecutive-register syntax.
        if self.0.code() == Code::SveExtCon
            && let Operand::MultiReg { regs, count: 2, .. } = self.0.op(1)
        {
            return match i {
                1 | 2 => OperandView::Register(map_reg(regs[i - 1])),
                // fARM64 0.1.0 retains Binary Ninja's spurious Z0 operand;
                // the architectural immediate is the final native operand.
                3 => convert_operand(&self.0, self.0.op_count() - 1)
                    .expect("validated EXT immediate"),
                _ => convert_operand(&self.0, i).expect("validated EXT destination"),
            };
        }
        convert_operand(&self.0, i)
            .expect("FarmInsn construction prevalidated every normalized operand")
    }
    fn operand_width(&self) -> u16 {
        if let Some(form) = crate::arm64::decoder_extensions::Form::decode(self.0.word()) {
            return match form {
                crate::arm64::decoder_extensions::Form::Table { .. } => 512,
                crate::arm64::decoder_extensions::Form::ExtendedHint
                | crate::arm64::decoder_extensions::Form::OrderedLs64(_)
                | crate::arm64::decoder_extensions::Form::Auth171615 { .. } => 64,
                ExtensionForm::ConditionalFault(fault) => fault.width(self.0.word()),
                ExtensionForm::SveOrdered { .. } => 2048,
                ExtensionForm::ScopedReleaseBoundary
                | ExtensionForm::ScopeRelease
                | ExtensionForm::AppleSystem(_) => 64,
                _ => 128,
            };
        }
        dominant_bits(&self.0)
    }
    fn flow_control(&self) -> FlowClass {
        if crate::arm64::decoder_extensions::Form::decode(self.0.word()).is_some() {
            return FlowClass::Sequential;
        }
        if matches!(
            crate::arm64::apple::Operation::decode(self.0.word()),
            Some(crate::arm64::apple::Operation::Enter(_) | crate::arm64::apple::Operation::Exit)
        ) {
            return FlowClass::IndirectBranch;
        }
        if self.0.code() == Code::Tenter {
            return FlowClass::Exception;
        }
        // fARM64 0.1.0 recognizes UDF but reports it as FlowControl::Next.
        // Normalize its unconditional exception so CFG discovery cannot scan
        // beyond a permanently undefined instruction as ordinary fallthrough.
        if self.0.mnemonic() == Mnemonic::Udf {
            FlowClass::Exception
        } else {
            map_flow(self.0.flow_control())
        }
    }
    fn byte_len(&self) -> usize {
        self.0.len()
    }
    fn address(&self) -> u64 {
        self.0.ip()
    }
    fn next_address(&self) -> u64 {
        self.0.next_ip()
    }
    fn encoding(&self) -> Option<architectura_core::InsnEncoding> {
        architectura_core::InsnEncoding::new(&self.0.word().to_le_bytes())
    }
    fn predicate(&self) -> Option<Cond> {
        if matches!(
            ExtensionForm::decode(self.0.word()),
            Some(ExtensionForm::ConditionalFault(ConditionalFault::Flags))
        ) {
            return Some(map_condition(Condition::from_bits(self.0.word() as u8)));
        }
        let cond = self.0.condition().map(map_condition);
        // `CINV Rd, Rn, cond` prints the alias condition; it executes as
        // `CSINV Rd, Rn, Rn, invert(cond)`, whose row reads the encoded one.
        if self.0.mnemonic() == Mnemonic::Cinv && self.0.op_count() == 3 {
            return cond.map(Cond::invert);
        }
        cond
    }
    fn vector_shape(&self) -> Option<(u16, u16)> {
        if matches!(
            ExtensionForm::decode(self.0.word()),
            Some(ExtensionForm::AppleMul53 { .. })
        ) {
            return Some((64, 2));
        }
        if let Some(bits) = crate::arm64::sme_luti6::element_bits(self.instruction()) {
            return Some((bits, 2048 / bits));
        }
        if let Some(bits) = crate::arm64::sve_crypto_group::element_bits(self.instruction()) {
            return Some((bits, 2048 / bits));
        }
        if let Some(bits) = crate::arm64::sve_prefetch::element_bits(self.instruction()) {
            return Some((bits, 2048 / bits));
        }
        if let Some(bits) = crate::arm64::sve_predicate_extra::element_bits(self.instruction()) {
            return Some((bits, 2048 / bits));
        }
        if crate::arm64::fp_complex::supported(self.instruction())
            && matches!(self.0.op(0),Operand::Reg{reg,..} if reg.class()==RegClass::Sve)
        {
            let bits = crate::arm64::fp_complex::element_bits(self.instruction())?;
            return Some((bits, 2048 / bits));
        }
        if let Some(bits) = crate::arm64::sme_mop4::element_bits(self.instruction()) {
            return Some((bits, 2048 / bits));
        }
        if let Some(bits) = crate::arm64::bfloat::element_bits(self.instruction()) {
            return Some((
                bits,
                if matches!(self.0.op(0),Operand::Reg {reg,..} if reg.class()!=RegClass::Sve) {
                    self.operand_width() / bits
                } else {
                    2048 / bits
                },
            ));
        }
        if let Some(bits) = crate::arm64::fp_scale::element_bits(self.instruction()) {
            return Some((
                bits,
                if matches!(self.0.op(0),Operand::Reg {reg,..} if reg.class()!=RegClass::Sve) {
                    self.operand_width() / bits
                } else {
                    2048 / bits
                },
            ));
        }
        if let Some(bits) = crate::arm64::fp_matrix::element_bits(self.instruction()) {
            return Some((
                bits,
                if matches!(self.0.op(0),Operand::Reg {reg,..} if reg.class()!=RegClass::Sve) {
                    self.operand_width() / bits
                } else {
                    2048 / bits
                },
            ));
        }
        if let Some(bits) = crate::arm64::fp8_arith::element_bits(self.instruction()) {
            return Some((
                bits,
                if matches!(self.0.op(0),Operand::Reg {reg,..} if reg.class()!=RegClass::Sve) {
                    self.operand_width() / bits
                } else {
                    2048 / bits
                },
            ));
        }
        if let Some(bits) = crate::arm64::fp8_convert::element_bits(self.instruction()) {
            return Some((
                bits,
                if matches!(self.0.op(0),Operand::Reg {reg,..} if reg.class()!=RegClass::Sve) {
                    128 / bits
                } else {
                    2048 / bits
                },
            ));
        }
        if let Some(bits) = crate::arm64::vector_lookup::element_bits(self.instruction()) {
            return Some((
                bits,
                if matches!(self.0.op(0),Operand::Reg {reg,..} if reg.class()!=RegClass::Sve) {
                    128 / bits
                } else {
                    2048 / bits
                },
            ));
        }
        if let Some(bits) = crate::arm64::sve_fp_trig::element_bits(self.instruction()) {
            return Some((bits, 2048 / bits));
        }
        if let Some(bits) = crate::arm64::fp_bfloat::element_bits(self.instruction()) {
            return Some((bits, 2048 / bits));
        }
        if let Some(bits) = crate::arm64::sme_multiply::element_bits(self.instruction()) {
            return Some((bits, 2048 / bits));
        }
        if let Some(bits) = crate::arm64::sme_fp_convert::element_bits(self.instruction()) {
            return Some((bits, 2048 / bits));
        }
        if let Some(bits) = crate::arm64::sme_convert::element_bits(self.instruction()) {
            return Some((bits, 2048 / bits));
        }
        if let Some(bits) = crate::arm64::sme_array::element_bits(self.instruction()) {
            return Some((bits, 2048 / bits));
        }
        if let Some(bits) = crate::arm64::sme_group::element_bits(self.instruction()) {
            return Some((bits, 2048 / bits));
        }
        if let Some(bits) = crate::arm64::sme_memory::element_bits(self.instruction()) {
            return Some((bits, 2048 / bits));
        }
        if let Some(bits) = crate::arm64::sve_counter::element_bits(self.instruction()) {
            return Some((bits, 2048 / bits));
        }
        if let Some(bits) = crate::arm64::sve_fp_reduce::element_bits(self.instruction()) {
            return Some((bits, 2048 / bits));
        }
        if let Some(bits) = crate::arm64::sve_fp_special::element_bits(self.instruction()) {
            return Some((bits, 2048 / bits));
        }
        if let Some(bits) = crate::arm64::sve_fp::element_bits(self.instruction()) {
            return Some((bits, 2048 / bits));
        }
        if let Some(bits) = crate::arm64::sme_fp_outer::element_bits(self.instruction()) {
            return Some((bits, 2048 / bits));
        }
        if let Some(bits) = crate::arm64::sme_outer::element_bits(self.instruction()) {
            return Some((bits, 2048 / bits));
        }
        if let Some(bits) = crate::arm64::sme_tile::element_bits(self.instruction()) {
            return Some((bits, 2048 / bits));
        }
        if let Some((bits, total)) = crate::arm64::sve_memory::element_bits(self.instruction()) {
            return Some((bits, total / bits));
        }
        if let Some(bits) = crate::arm64::sve_count::element_bits(self.instruction()) {
            return Some((bits, crate::arm64::sve::MAX_VL_BITS / bits));
        }
        if let Some(bits) = crate::arm64::sve_integer::compact_element_bits(self.instruction()) {
            return Some((bits, crate::arm64::sve::MAX_VL_BITS / bits));
        }
        if self.0.code() == Code::SveMovprfxZz {
            return Some((8, 256));
        }
        if crate::arm64::sve_predicates::program_for(self.instruction()).is_some()
            || crate::arm64::sve_compare::program_for(self.instruction()).is_some()
            || crate::arm64::sve_fp_compare::program_for(self.instruction()).is_some()
        {
            for operand in 0..self.0.op_count() {
                if let Operand::Reg { arr: Some(arr), .. } = self.0.op(operand) {
                    let bits = indexed_arrangement_element_bits(arr)?;
                    return Some((bits, crate::arm64::sve::MAX_VL_BITS / bits));
                }
            }
        }
        if crate::arm64::sve_integer::program_for(self.instruction()).is_some()
            || crate::arm64::sve_reduce::program_for(self.instruction()).is_some()
            || crate::arm64::sve_narrow::program_for(self.instruction()).is_some()
            || crate::arm64::sve_last::program_for(self.instruction()).is_some()
        {
            for operand in 0..self.0.op_count() {
                if let Operand::Reg {
                    reg,
                    arr: Some(arr),
                    ..
                } = self.0.op(operand)
                    && reg.class() == RegClass::Sve
                {
                    let bits = indexed_arrangement_element_bits(arr)?;
                    return Some((bits, crate::arm64::sve::MAX_VL_BITS / bits));
                }
            }
        }
        if self.0.code() == Code::SvePtrue
            && let Operand::Reg { arr: Some(arr), .. } = self.0.op(0)
        {
            let elem = indexed_arrangement_element_bits(arr)?;
            // Maximum storage shape only. The program gets the current
            // scalable length through a volatile guest-state query.
            return Some((elem, crate::arm64::sve::MAX_VL_BITS / elem));
        }
        // The instruction's SIMD arrangement: the first register operand carrying
        // a packed (non-lane-indexed) arrangement. Lane-indexed operands
        // (`v0.s[2]`) and SVE size-only forms are scalar/VL-dependent → `None`.
        for i in 0..self.0.op_count() {
            let arr = match self.0.op(i) {
                farm64::Operand::Reg {
                    arr: Some(a),
                    lane: None,
                    ..
                } => Some(a),
                // Structured whole-register lists (`{v0.4s, ...}`) carry the
                // arrangement; the single-lane form (`{v0.s}[i]`) is `operand_lane`.
                farm64::Operand::MultiReg {
                    arr: Some(a),
                    lane: None,
                    ..
                } => Some(a),
                _ => None,
            };
            if let Some(shape) = arr.and_then(arrangement_shape) {
                return Some(shape);
            }
        }
        None
    }
    fn operand_lane(&self, i: usize) -> Option<(u16, u32)> {
        if i == 2
            && let Some(crate::arm64::decoder_extensions::Form::Lane { lane, .. }) =
                crate::arm64::decoder_extensions::Form::decode(self.0.word())
        {
            return Some((64, u32::from(lane)));
        }
        // Group expansion changes the normalized position of subsequent
        // indexed sources. Metadata must follow the same ordered expansion.
        let i = if self.grouped_operand_map().is_some() {
            let expanded = (0..self.0.op_count())
                .map(|n| match self.0.op(n) {
                    Operand::SveVecGroup { count, .. } | Operand::MultiReg { count, .. } => {
                        usize::from(count)
                    }
                    _ => 1,
                })
                .sum::<usize>();
            if expanded == self.operand_count() {
                let mut first = 0;
                let mut native = None;
                for n in 0..self.0.op_count() {
                    let count = match self.0.op(n) {
                        Operand::SveVecGroup { count, .. } | Operand::MultiReg { count, .. } => {
                            usize::from(count)
                        }
                        _ => 1,
                    };
                    if (first..first + count).contains(&i) {
                        native = Some(n);
                        break;
                    }
                    first += count;
                }
                native?
            } else {
                i
            }
        } else if let Some((first, count)) = self.flattened_scalable_list() {
            if i >= first + count {
                i - count + 1
            } else if i >= first {
                first
            } else {
                i
            }
        } else {
            i
        };
        // An element-indexed operand carries `arr` (element type) + `lane`; the
        // `reg` is the full 128-bit `V` register, so a whole-register read + a
        // lane extract is exact.
        let (arr, lane) = match self.0.op(i) {
            farm64::Operand::Reg {
                arr: Some(a),
                lane: Some(l),
                ..
            } => (a, l),
            // The single-structure NEON load/store form (`{v0.s}[i]`).
            farm64::Operand::MultiReg {
                arr: Some(a),
                lane: Some(l),
                ..
            } => (a, l),
            _ => return None,
        };
        let eb = indexed_arrangement_element_bits(arr)?;
        Some((eb, lane as u32))
    }
    fn operand_shift(&self, i: usize) -> Option<u32> {
        let i = self.native_operand_index(i)?;
        // The `LSL` folded into a wide-move immediate (`MOVK`/`MOVZ`), or a shift
        // on a register source. `convert_operand` flattens the value; this keeps
        // the shift amount for `MOVK`'s clear-mask.
        match self.0.op(i) {
            farm64::Operand::ImmShiftedMove { lsl, .. } => Some(lsl as u32),
            farm64::Operand::Reg {
                shift: Some((_, amt)),
                ..
            } => Some(amt as u32),
            _ => None,
        }
    }

    fn operand_register_shift(&self, i: usize) -> Option<RegisterShift> {
        let i = self.native_operand_index(i)?;
        let farm64::Operand::Reg {
            shift: Some((kind, amount)),
            ..
        } = self.0.op(i)
        else {
            return None;
        };
        let kind = match kind {
            farm64::ShiftType::Lsl => RegisterShiftKind::Lsl,
            farm64::ShiftType::Lsr => RegisterShiftKind::Lsr,
            farm64::ShiftType::Asr => RegisterShiftKind::Asr,
            farm64::ShiftType::Ror => RegisterShiftKind::Ror,
            farm64::ShiftType::None | farm64::ShiftType::Msl => return None,
        };
        Some(RegisterShift::new(kind, u32::from(amount)))
    }

    fn operand_register_extension(&self, i: usize) -> Option<RegisterExtend> {
        let i = self.native_operand_index(i)?;
        let farm64::Operand::Reg {
            extend: Some(kind),
            shift,
            ..
        } = self.0.op(i)
        else {
            return None;
        };
        let kind = match kind {
            ExtendType::Uxtb => RegisterExtendKind::Uxtb,
            ExtendType::Uxth => RegisterExtendKind::Uxth,
            ExtendType::Uxtw => RegisterExtendKind::Uxtw,
            ExtendType::Uxtx => RegisterExtendKind::Uxtx,
            ExtendType::Sxtb => RegisterExtendKind::Sxtb,
            ExtendType::Sxth => RegisterExtendKind::Sxth,
            ExtendType::Sxtw => RegisterExtendKind::Sxtw,
            ExtendType::Sxtx => RegisterExtendKind::Sxtx,
        };
        let amount = match shift {
            Some((farm64::ShiftType::Lsl, amount)) => u32::from(amount),
            None => 0,
            Some(_) => return None,
        };
        Some(RegisterExtend::new(kind, amount))
    }

    fn atomic_ordering(&self) -> MemoryOrdering {
        let name = self.0.mnemonic().name().to_uppercase();
        let ordering = lse_ordering(&name).unwrap_or(MemoryOrdering::Unknown);
        if lse_base(&name).is_some_and(|base| lse_discarded_result(base, self.0.word())) {
            match ordering {
                MemoryOrdering::Acquire => MemoryOrdering::Relaxed,
                MemoryOrdering::AcquireRelease => MemoryOrdering::Release,
                _ => ordering,
            }
        } else {
            ordering
        }
    }

    fn compare_exchange_failure_ordering(&self) -> CompareExchangeFailureOrdering {
        let name = self.0.mnemonic().name().to_uppercase();
        if !name.starts_with("CAS") {
            return CompareExchangeFailureOrdering::Unknown;
        }
        match self.atomic_ordering() {
            MemoryOrdering::Acquire | MemoryOrdering::AcquireRelease => {
                CompareExchangeFailureOrdering::Explicit(MemoryOrdering::Acquire)
            }
            MemoryOrdering::Relaxed | MemoryOrdering::Release => {
                CompareExchangeFailureOrdering::Explicit(MemoryOrdering::Relaxed)
            }
            _ => CompareExchangeFailureOrdering::Unknown,
        }
    }

    fn aarch64_load_barrier_read_excluded(&self) -> bool {
        let name = self.0.mnemonic().name().to_uppercase();
        lse_base(&name).is_some_and(|base| lse_discarded_result(base, self.0.word()))
            || crate::arm64::atomic_extra::load_barrier_read_excluded(&self.0)
            || crate::arm64::rcw::guest_form(&self.0).is_some_and(|(bits, kind, soft)| {
                crate::arm64::guest::AtomicForm::Rcw { bits, kind, soft }
                    .load_barrier_read_excluded(self.0.word())
            })
    }

    fn aarch64_non_temporal_pair_read(&self) -> bool {
        self.0.mnemonic() == Mnemonic::Ldnp
    }

    fn fence_request(&self) -> Option<FenceRequest> {
        aarch64_fence_request(&self.0)
    }
}

/// Map a farm64 [`VectorArrangement`] to `(element_bits, lane_count)`. Returns
/// `None` for the SVE size-only forms (lane count is VL-dependent).
fn arrangement_shape(a: farm64::VectorArrangement) -> Option<(u16, u16)> {
    use farm64::VectorArrangement as VA;
    Some(match a {
        VA::V8B => (8, 8),
        VA::V16B => (8, 16),
        VA::V4B => (8, 4),
        VA::V2B => (8, 2),
        VA::V4H => (16, 4),
        VA::V8H => (16, 8),
        VA::V2H => (16, 2),
        VA::V2S => (32, 2),
        VA::V4S => (32, 4),
        VA::V1D => (64, 1),
        VA::V2D => (64, 2),
        VA::V1Q => (128, 1),
        _ => return None,
    })
}

/// Element width for an explicitly lane-indexed operand. farm64 reuses its
/// size-only `Sb`/`Sh`/`Ss`/`Sd` tags for AdvSIMD `Vm.T[index]`; those tags must
/// remain excluded from [`arrangement_shape`] so scalar and SVE operands do not
/// masquerade as one-lane fixed vectors.
fn indexed_arrangement_element_bits(a: farm64::VectorArrangement) -> Option<u16> {
    use farm64::VectorArrangement as VA;
    match a {
        VA::Sb => Some(8),
        VA::Sh => Some(16),
        VA::Ss => Some(32),
        VA::Sd => Some(64),
        VA::Sq => Some(128),
        VA::None => None,
        _ => arrangement_shape(a).map(|(element_bits, _)| element_bits),
    }
}

impl DecodedInsn for FarmInsn {
    type Mnemonic = Mnemonic;
    fn mnemonic(&self) -> Mnemonic {
        if let Some(tlbi) = self.tlbi() {
            return if tlbi.paired() {
                Mnemonic::Tlbip
            } else {
                Mnemonic::Tlbi
            };
        }
        if let Some(form) = crate::arm64::decoder_extensions::Form::decode(self.0.word()) {
            return match form {
                crate::arm64::decoder_extensions::Form::Table { load: true } => Mnemonic::Ldr,
                crate::arm64::decoder_extensions::Form::Table { load: false } => Mnemonic::Str,
                crate::arm64::decoder_extensions::Form::Lane { load: true, .. } => Mnemonic::Ld1,
                crate::arm64::decoder_extensions::Form::Lane { load: false, .. } => Mnemonic::St1,
                crate::arm64::decoder_extensions::Form::ExtendedHint => Mnemonic::Hint,
                ExtensionForm::OrderedLs64(transfer) => match transfer {
                    OrderedTransfer::Load => Mnemonic::Ld64b,
                    OrderedTransfer::Store => Mnemonic::St64b,
                    OrderedTransfer::StoreStatus => Mnemonic::St64bv,
                    OrderedTransfer::StoreAccdata => Mnemonic::St64bv0,
                },
                ExtensionForm::ConditionalFault(_) => Mnemonic::Brk,
                ExtensionForm::SveOrdered { load: true } => Mnemonic::Ldr,
                ExtensionForm::SveOrdered { load: false } => Mnemonic::Str,
                ExtensionForm::ScopedReleaseBoundary | ExtensionForm::ScopeRelease => {
                    Mnemonic::Hint
                }
                // The architecture catalog owns these vendor identities.
                ExtensionForm::AppleMul53 { .. } | ExtensionForm::AppleSystem(_) => {
                    Mnemonic::Invalid
                }
                crate::arm64::decoder_extensions::Form::Auth171615 {
                    authenticate,
                    key_b,
                } => match (authenticate, key_b) {
                    (false, false) => Mnemonic::Pacia1716,
                    (false, true) => Mnemonic::Pacib1716,
                    (true, false) => Mnemonic::Autia1716,
                    (true, true) => Mnemonic::Autib1716,
                },
            };
        }
        self.0.mnemonic()
    }
}

/// A stateless AArch64 decoder over farm64.
pub struct Farm64Decoder;

impl Decoder for Farm64Decoder {
    type Insn = FarmInsn;
    type State = NoDecodeState;

    fn decode(
        &self,
        bytes: &[u8],
        address: u64,
        context: &DecodeContext<Self::State>,
    ) -> Result<DecodeOutcome<FarmInsn, Self::State>, DecoderFailure> {
        let mut dec = FarmDecoder::new(bytes, address, DecoderOptions::default());
        if !dec.can_decode() {
            return Err(DecoderFailure::new(
                DecoderFailureKind::TruncatedInput,
                address,
                bytes.len(),
            ));
        }
        let insn = dec.decode();
        if matches!(insn.code(), Code::Smstart | Code::Smstop)
            && crate::arm64::sme::program_for(&insn).is_none()
        {
            return Err(DecoderFailure::new(
                DecoderFailureKind::InvalidEncoding,
                address,
                bytes.len(),
            )
            .with_detail("reserved SMSTART/SMSTOP CRm field"));
        }
        let feature = insn.code().feature();
        let extension = crate::arm64::decoder_extensions::Form::decode(insn.word());
        let mut has_vector = matches!(
            extension,
            Some(crate::arm64::decoder_extensions::Form::Lane { .. })
        );
        let mut has_scalar_fp = false;
        for operand in 0..insn.op_count() {
            if let Operand::Reg { reg, .. } = insn.op(operand) {
                has_vector |= reg.class() == RegClass::Vector;
                has_scalar_fp |= reg.class() == RegClass::ScalarFp;
            }
        }
        let mnemonic = insn.mnemonic();
        let name = mnemonic.name();
        let floating_scalar = has_scalar_fp
            && (name.starts_with('f') || name.contains("cvtf") || name.contains("fcvt"));
        let enabled = context.enabled_features();
        if let Some(tlbi) = Tlbi::from_word(insn.word())
            && let Some(missing) = tlbi.missing_feature(enabled)
        {
            let name = ARM64_MANIFEST.extensions[usize::from(missing.0)].name;
            return Err(DecoderFailure::new(
                DecoderFailureKind::InvalidEncoding,
                address,
                bytes.len(),
            )
            .with_detail(format!("AArch64 TLBI requires disabled feature {name}")));
        }
        use crate::arm64::rcpc::RcpcLevel;
        let simd_unscaled = matches!(feature, Feature::Rcpc3)
            && matches!(mnemonic, Mnemonic::Ldapur | Mnemonic::Stlur);
        let lscp = matches!(
            insn.code(),
            Code::LdapPair | Code::LdappPair | Code::StlpPair
        );
        let rcpc = match mnemonic {
            // farm64 also tags the LSCP encodings as Rcpc3. Arm assigns them
            // a separate feature advertised by ID_AA64ISAR3_EL1.LSCP.
            _ if matches!(feature, Feature::Rcpc3) && !lscp => RcpcLevel::Lrcpc3,
            Mnemonic::Ldapr | Mnemonic::Ldaprb | Mnemonic::Ldaprh => RcpcLevel::Lrcpc,
            Mnemonic::Ldapur
            | Mnemonic::Ldapurb
            | Mnemonic::Ldapurh
            | Mnemonic::Ldapursb
            | Mnemonic::Ldapursh
            | Mnemonic::Ldapursw
            | Mnemonic::Stlur
            | Mnemonic::Stlurb
            | Mnemonic::Stlurh => RcpcLevel::Lrcpc2,
            _ if matches!(extension, Some(ExtensionForm::Lane { .. })) => RcpcLevel::Lrcpc3,
            _ => RcpcLevel::None,
        };
        if let Some(required) = rcpc.decode_feature()
            && RcpcLevel::from_features(enabled) < rcpc
        {
            let name = ARM64_MANIFEST.extensions[usize::from(required.0)].name;
            return Err(DecoderFailure::new(
                DecoderFailureKind::InvalidEncoding,
                address,
                bytes.len(),
            )
            .with_detail(format!(
                "instruction requires disabled AArch64 feature {name}"
            )));
        }
        let required =
            extension
                .and_then(ExtensionForm::decode_feature)
                .or_else(|| match mnemonic {
                    Mnemonic::Axflag | Mnemonic::Xaflag => Some(ARM64_FEATURE_FLAGM2),
                    Mnemonic::Cfinv | Mnemonic::Rmif | Mnemonic::Setf8 | Mnemonic::Setf16 => {
                        // ID_AA64ISAR0_EL1.TS=2 includes the behavior at TS=1.
                        (!enabled.contains(ARM64_FEATURE_FLAGM2)).then_some(ARM64_FEATURE_FLAGM)
                    }
                    Mnemonic::Dsb if is_dsb_nxs(insn.word()) => Some(ARM64_FEATURE_XS),
                    Mnemonic::Addpt
                    | Mnemonic::Subpt
                    | Mnemonic::Maddpt
                    | Mnemonic::Msubpt
                    | Mnemonic::Madpt
                    | Mnemonic::Mlapt => Some(crate::arm64::ARM64_FEATURE_CPA),
                    _ if lscp && !enabled.contains(ARM64_FEATURE_LSC64B) => {
                        Some(ARM64_FEATURE_LSCP)
                    }
                    _ if simd_unscaled => Some(DecodeFeature(1)), // FEAT_FP in the SIMD&FP description.
                    _ if matches!(feature, Feature::Lse | Feature::Lse128) => {
                        Some(DecodeFeature(2))
                    }
                    _ if has_vector || (has_scalar_fp && !floating_scalar) => {
                        Some(DecodeFeature(0))
                    }
                    _ if floating_scalar => Some(DecodeFeature(1)),
                    _ => None,
                });
        if let Some(required) = required
            && !enabled.contains(required)
        {
            let name = ARM64_MANIFEST.extensions[usize::from(required.0)].name;
            return Err(DecoderFailure::new(
                DecoderFailureKind::InvalidEncoding,
                address,
                bytes.len(),
            )
            .with_detail(format!(
                "instruction requires disabled AArch64 feature {name}"
            )));
        }
        let mut insn = FarmInsn::try_from(insn)?;
        insn.1 = SemanticFeatures {
            instruction_prefetch: enabled.contains(crate::arm64::ARM64_FEATURE_PCDPHINT),
            gcs: enabled.contains(crate::arm64::ARM64_FEATURE_GCS),
            apple_apflg: enabled.contains(crate::arm64::manifest::ARM64_FEATURE_APPLE_APFLG),
            apple_prsv: enabled.contains(crate::arm64::manifest::ARM64_FEATURE_APPLE_PRSV),
            apple_afp: enabled.contains(crate::arm64::manifest::ARM64_FEATURE_APPLE_AFP),
            apple_afp_fmul: enabled.contains(crate::arm64::manifest::ARM64_FEATURE_APPLE_AFP_FMUL),
            apple_afp_minmax: enabled
                .contains(crate::arm64::manifest::ARM64_FEATURE_APPLE_AFP_MINMAX),
            range_prefetch: enabled.contains(crate::arm64::manifest::ARM64_FEATURE_RPRFM),
        };
        Ok(DecodeOutcome::unchanged(insn))
    }
}

// ───────────────────────── mnemonic → SemIndex ─────────────────────────

fn table_index() -> &'static HashMap<String, u16> {
    static MAP: OnceLock<HashMap<String, u16>> = OnceLock::new();
    MAP.get_or_init(|| {
        let mut map = HashMap::with_capacity(ARM64_SEMANTICS.len());
        for (index, entry) in ARM64_SEMANTICS.iter().enumerate() {
            assert!(
                map.insert(entry.mnemonic.to_string(), index as u16)
                    .is_none(),
                "duplicate AArch64 semantic-table mnemonic {:?}",
                entry.mnemonic
            );
        }
        map
    })
}

fn sem_index_for_name(name: &str) -> Option<SemIndex> {
    let map = table_index();
    if let Some(&index) = map.get(name) {
        return Some(SemIndex::new(index));
    }
    simple_alias(name)
        .or_else(|| crate::arm64::atomic_extra::base_name(name))
        .or_else(|| exclusive_base(name))
        .or_else(|| lse_base(name))
        .and_then(|base| map.get(base))
        .map(|&index| SemIndex::new(index))
}

/// Resolve one farm64 mnemonic identity without fabricating an instruction.
pub fn sem_index_for_mnemonic(mnemonic: Mnemonic) -> Option<SemIndex> {
    sem_index_for_name(&mnemonic.name().to_uppercase())
}

/// One mnemonic in the farm64 decoder's current generated catalog.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecoderMnemonicCatalogEntry {
    pub mnemonic: String,
    pub semantic_index: Option<SemIndex>,
}

/// One encoding identity in the complete farm64 generated code catalog.
///
/// The canonical mnemonic is inventory metadata only. A concrete decoded form
/// may select an alias-specific mnemonic, so semantic routing remains based on
/// [`decoder_mnemonic_catalog`] and real representatives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecoderCodeCatalogEntry {
    pub encoding: String,
    pub canonical_mnemonic: String,
    /// Canonical architecture-profile membership for this encoding identity.
    /// Concrete forms can refine base decoder metadata through operand shape.
    pub profiles: Vec<ArchitectureProfileId>,
}

/// One real farm64-decoded representative used to discharge a resolved
/// semantic program's decoder-form contract.
///
/// The checked-in representatives are generated offline by exhaustively
/// sweeping the opcode/control fields with representative low register and
/// fixed-selector patterns, then deduplicating by decoder code, alias-resolved
/// mnemonic, and normalized operand profile. `Code::values()` supplies the
/// complete identity inventory; representatives remain necessary to validate
/// form-specific aliases, operands, profiles, and semantic admission.
pub struct DecoderFormCatalogEntry {
    pub representative_word: u32,
    pub encoding: String,
    /// The mnemonic whose semantic route executes this form: farm64's
    /// alias-resolved spelling, except that a register-form alias which runs
    /// on its base encoding's row (`NEG Xd, Xm, LSL #4` is `SUB`, `CMP Xn, Xm`
    /// is `SUBS`, ...) reports that base spelling, as its encoding identity does.
    pub mnemonic: String,
    /// `None` is an explicit current-profile rejection, distinct from a
    /// mnemonic with no semantic-table row. See [`classify_decoded_form`] for
    /// the architecture-local optional-profile boundary.
    pub semantic_index: Option<SemIndex>,
    pub unsupported_reason: Option<&'static str>,
    /// Canonical, alias-sensitive profile membership of this concrete form.
    pub profiles: Vec<ArchitectureProfileId>,
    pub insn: FarmInsn,
}

fn canonical_architecture_profiles(
    mut profiles: Vec<ArchitectureProfileId>,
) -> Vec<ArchitectureProfileId> {
    profiles.sort_unstable();
    profiles.dedup();
    assert!(
        !profiles.is_empty(),
        "every AArch64 decoder identity must belong to an architecture profile"
    );
    for &profile in &profiles {
        assert!(
            ARM64_MANIFEST.architecture_profile(profile).is_some(),
            "AArch64 decoder emitted undeclared architecture profile {profile:?}"
        );
    }
    profiles
}

fn crypto_mnemonic(mnemonic: Mnemonic) -> bool {
    let name = mnemonic.name();
    name.starts_with("aes")
        || name.starts_with("sha")
        || name.starts_with("sm3")
        || name.starts_with("sm4")
        || matches!(name, "bcax" | "eor3" | "rax1" | "xar")
        || name.starts_with("pmul")
        || name.starts_with("pmlal")
}

fn crypto_code(code: Code) -> bool {
    matches!(code.feature(), Feature::Crypto | Feature::SveAes2) || crypto_mnemonic(code.mnemonic())
}

fn code_uses_fixed_width_simd(code: Code) -> bool {
    let encoding = format!("{code:?}");
    encoding.ends_with("Vec")
        || encoding.starts_with('F')
        || encoding.starts_with("Scvtf")
        || encoding.starts_with("Ucvtf")
        || encoding.contains("Fp")
        || encoding.starts_with("Adv")
        || crypto_code(code)
}

fn instruction_uses_fixed_width_simd(instruction: &Instruction) -> bool {
    (0..instruction.op_count()).any(|index| match instruction.op(index) {
        Operand::Reg { reg, .. } | Operand::IndexedElement { reg, .. } => {
            matches!(reg.class(), RegClass::ScalarFp | RegClass::Vector)
        }
        Operand::MultiReg { regs, .. } => regs
            .first()
            .is_some_and(|register| register.class() == RegClass::Vector),
        _ => false,
    })
}

fn add_numeric_extension_profile(profiles: &mut Vec<ArchitectureProfileId>, feature: Feature) {
    match feature {
        Feature::Fp16 | Feature::F16f32mm | Feature::F16mm | Feature::SmeF16f16 => {
            profiles.push(ARM64_PROFILE_FP16);
        }
        Feature::Bf16 | Feature::SmeB16b16 | Feature::SveB16b16 => {
            profiles.push(ARM64_PROFILE_BF16);
        }
        Feature::I8mm | Feature::F16f32dot => profiles.push(ARM64_PROFILE_DOT_PRODUCT),
        Feature::Fp8
        | Feature::F8f16mm
        | Feature::F8f32mm
        | Feature::SmeF8f32
        | Feature::SmeF8f16 => profiles.push(ARM64_PROFILE_FP8),
        _ => {}
    }
}

/// Architecture-owned profile membership for one farm64 encoding identity.
///
/// This inventory view uses the feature tag plus stable encoding identity.
/// [`architecture_profiles_for_instruction`] is authoritative for a concrete
/// alias-resolved form because farm64 intentionally shares some `Base` codes
/// and mnemonics across scalar, fixed-vector, SVE, and SME shapes.
#[must_use]
pub fn architecture_profiles_for_code(code: Code) -> Vec<ArchitectureProfileId> {
    let feature = code.feature();
    let encoding = format!("{code:?}");
    let is_sme = is_sme_feature(feature) || is_sme_code(code) || encoding.starts_with("Sme");
    let is_sve = is_sve_feature(feature)
        || code == Code::RevdZPZ
        || (!is_sme && encoding.starts_with("Sve"));
    let is_crypto = crypto_code(code);
    let mut profiles = Vec::with_capacity(3);

    if matches!(
        code,
        Code::SdotVec | Code::UdotVec | Code::SdotIdx | Code::UdotIdx
    ) {
        profiles.push(ARM64_PROFILE_FIXED_WIDTH_SIMD);
        profiles.push(ARM64_PROFILE_DOT_PRODUCT);
    } else if code == Code::Invalid {
        profiles.push(ARM64_PROFILE_UNKNOWN_EXTENSION);
    } else if is_sme {
        profiles.push(ARM64_PROFILE_SME);
        add_numeric_extension_profile(&mut profiles, feature);
        if is_crypto {
            profiles.push(ARM64_PROFILE_CRYPTO);
        }
    } else if is_sve {
        profiles.push(ARM64_PROFILE_SVE);
        add_numeric_extension_profile(&mut profiles, feature);
        if is_crypto {
            profiles.push(ARM64_PROFILE_CRYPTO);
        }
    } else {
        match feature {
            Feature::Base => {
                if code_uses_fixed_width_simd(code) {
                    profiles.push(ARM64_PROFILE_FIXED_WIDTH_SIMD);
                } else {
                    profiles.push(ARM64_PROFILE_BASE);
                }
            }
            Feature::Lse | Feature::Lse128 => profiles.push(ARM64_PROFILE_LSE),
            Feature::Crypto => {
                profiles.push(ARM64_PROFILE_FIXED_WIDTH_SIMD);
                profiles.push(ARM64_PROFILE_CRYPTO);
            }
            Feature::Fp16
            | Feature::Bf16
            | Feature::I8mm
            | Feature::Fp8
            | Feature::F16f32mm
            | Feature::F16mm
            | Feature::F8f16mm
            | Feature::F8f32mm
            | Feature::F16f32dot => {
                profiles.push(ARM64_PROFILE_FIXED_WIDTH_SIMD);
                add_numeric_extension_profile(&mut profiles, feature);
            }
            _ if is_known_fixed_feature(feature) => {
                profiles.push(ARM64_PROFILE_OTHER_EXTENSION);
                if code_uses_fixed_width_simd(code) {
                    profiles.push(ARM64_PROFILE_FIXED_WIDTH_SIMD);
                }
            }
            _ => profiles.push(ARM64_PROFILE_UNKNOWN_EXTENSION),
        }
        if is_crypto {
            profiles.push(ARM64_PROFILE_CRYPTO);
        }
    }

    canonical_architecture_profiles(profiles)
}

/// Architecture-owned, alias-sensitive profile membership for one concrete
/// farm64 instruction form.
#[must_use]
pub fn architecture_profiles_for_instruction(
    instruction: &Instruction,
) -> Vec<ArchitectureProfileId> {
    if let Some(form) = crate::arm64::decoder_extensions::Form::decode(instruction.word()) {
        return vec![form.architecture_profile()];
    }
    let feature = instruction.code().feature();
    let is_crypto = crypto_code(instruction.code());
    let fixed_width_simd = instruction_uses_fixed_width_simd(instruction);
    let mut profiles = Vec::with_capacity(3);

    match classify_decoded_form(instruction) {
        DecodedFormProfile::FixedWidth => match feature {
            Feature::Base => {
                if fixed_width_simd || is_crypto {
                    profiles.push(ARM64_PROFILE_FIXED_WIDTH_SIMD);
                } else {
                    profiles.push(ARM64_PROFILE_BASE);
                }
            }
            Feature::Lse | Feature::Lse128 => profiles.push(ARM64_PROFILE_LSE),
            Feature::Crypto => profiles.push(ARM64_PROFILE_FIXED_WIDTH_SIMD),
            _ if is_known_fixed_feature(feature) => {
                profiles.push(ARM64_PROFILE_OTHER_EXTENSION);
                if fixed_width_simd {
                    profiles.push(ARM64_PROFILE_FIXED_WIDTH_SIMD);
                }
            }
            _ => profiles.push(ARM64_PROFILE_UNKNOWN_EXTENSION),
        },
        DecodedFormProfile::Fp16Arithmetic => {
            profiles.push(ARM64_PROFILE_FIXED_WIDTH_SIMD);
            profiles.push(ARM64_PROFILE_FP16);
        }
        DecodedFormProfile::BFloat16 => {
            profiles.push(ARM64_PROFILE_FIXED_WIDTH_SIMD);
            profiles.push(ARM64_PROFILE_BF16);
        }
        DecodedFormProfile::DotProduct => {
            profiles.push(ARM64_PROFILE_FIXED_WIDTH_SIMD);
            profiles.push(ARM64_PROFILE_DOT_PRODUCT);
        }
        DecodedFormProfile::Complex => {
            profiles.push(ARM64_PROFILE_FIXED_WIDTH_SIMD);
            profiles.push(ARM64_PROFILE_COMPLEX);
        }
        DecodedFormProfile::SveSve2 => {
            profiles.push(ARM64_PROFILE_SVE);
            add_numeric_extension_profile(&mut profiles, feature);
        }
        DecodedFormProfile::Sme => {
            profiles.push(ARM64_PROFILE_SME);
            add_numeric_extension_profile(&mut profiles, feature);
        }
        DecodedFormProfile::Fp8 => {
            profiles.push(ARM64_PROFILE_FIXED_WIDTH_SIMD);
            profiles.push(ARM64_PROFILE_FP8);
        }
        DecodedFormProfile::UnknownExtension(_) => {
            profiles.push(ARM64_PROFILE_UNKNOWN_EXTENSION);
        }
    }
    if is_crypto {
        profiles.push(ARM64_PROFILE_CRYPTO);
    }

    canonical_architecture_profiles(profiles)
}

/// Failure to reconstruct the checked-in decoder-form evidence corpus.
#[derive(Debug)]
#[non_exhaustive]
pub enum DecoderFormCatalogError {
    Decode { word: u32, source: DecoderFailure },
    Unmapped { word: u32, mnemonic: String },
}

impl fmt::Display for DecoderFormCatalogError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Decode { word, source } => {
                write!(f, "AArch64 contract word 0x{word:08x} no longer decodes: {source}")
            }
            Self::Unmapped { word, mnemonic } => write!(
                f,
                "AArch64 contract word 0x{word:08x} ({mnemonic}) no longer maps to the semantic table"
            ),
        }
    }
}

impl std::error::Error for DecoderFormCatalogError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Decode { source, .. } => Some(source),
            Self::Unmapped { .. } => None,
        }
    }
}

/// Decode the checked-in representative corpus through the production adapter.
///
/// This is intentionally fallible and fail-closed: a farm64 update which makes
/// a representative invalid or changes it to an unmapped mnemonic prevents
/// coverage export instead of silently retaining stale claims.
pub fn decoder_form_catalog() -> Result<Vec<DecoderFormCatalogEntry>, DecoderFormCatalogError> {
    DECODER_CONTRACT_WORDS
        .iter()
        .copied()
        .map(|word| {
            let bytes = word.to_le_bytes();
            let mut decoder = FarmDecoder::new(&bytes, 0x1000, DecoderOptions::NONE);
            let instruction = decoder.decode();
            let extension = crate::arm64::decoder_extensions::Form::decode(word);
            let encoding = extension
                .map(|f| f.identity().to_string())
                .unwrap_or_else(|| format!("{:?}", instruction.code()));
            let mnemonic = extension
                .map(|f| f.mnemonic().to_string())
                .or_else(|| register_form_alias(&instruction).map(|(base, _)| base.to_string()))
                .unwrap_or_else(|| instruction.mnemonic().name().to_uppercase());
            let profile = classify_decoded_form(&instruction);
            let profiles = architecture_profiles_for_instruction(&instruction);
            let supported = decoder_profile_supported(&instruction);
            let semantic_index = sem_index(&instruction);
            if supported && semantic_index.is_none() {
                return Err(DecoderFormCatalogError::Unmapped {
                    word,
                    mnemonic: mnemonic.clone(),
                });
            }
            let insn = FarmInsn::try_from(instruction)
                .map_err(|source| DecoderFormCatalogError::Decode { word, source })?;
            Ok(DecoderFormCatalogEntry {
                representative_word: word,
                encoding,
                mnemonic,
                semantic_index,
                unsupported_reason: if supported {
                    None
                } else {
                    specification_boundary(instruction.code())
                        .or_else(|| profile.boundary_reason().map(|reason| reason.stable_name()))
                },
                profiles,
                insn,
            })
        })
        .collect()
}

/// Enumerate the native mnemonic catalog plus exact architecture-owned additions.
pub fn decoder_mnemonic_catalog() -> Vec<DecoderMnemonicCatalogEntry> {
    let mut extension_names = std::collections::BTreeSet::new();
    Mnemonic::values()
        .map(|mnemonic| DecoderMnemonicCatalogEntry {
            mnemonic: mnemonic.name().to_uppercase(),
            semantic_index: sem_index_for_mnemonic(mnemonic),
        })
        .chain(
            IDENTITY_WORDS
                .iter()
                .map(|&word| ExtensionForm::decode(word).unwrap())
                .filter(|form| {
                    !matches!(form, ExtensionForm::Table { .. })
                        && extension_names.insert(form.mnemonic())
                })
                .map(|form| DecoderMnemonicCatalogEntry {
                    mnemonic: form.mnemonic().into(),
                    semantic_index: sem_index_for_name(form.mnemonic()),
                }),
        )
        .collect()
}

/// Enumerate farm64's complete encoding inventory.
pub fn decoder_code_catalog() -> Vec<DecoderCodeCatalogEntry> {
    Code::values()
        .map(|code| DecoderCodeCatalogEntry {
            encoding: format!("{code:?}"),
            canonical_mnemonic: code.mnemonic().name().to_uppercase(),
            profiles: architecture_profiles_for_code(code),
        })
        .chain(IDENTITY_WORDS.iter().map(|&word| {
            let form = ExtensionForm::decode(word).unwrap();
            DecoderCodeCatalogEntry {
                encoding: form.identity().into(),
                canonical_mnemonic: form.mnemonic().into(),
                profiles: vec![form.architecture_profile()],
            }
        }))
        .collect()
}

/// Enumerate encoding identities belonging to one declared architecture
/// profile. Unknown manifest-local IDs are rejected explicitly.
#[must_use]
pub fn decoder_code_catalog_for_profile(
    profile: ArchitectureProfileId,
) -> Option<Vec<DecoderCodeCatalogEntry>> {
    ARM64_MANIFEST.architecture_profile(profile)?;
    Some(
        decoder_code_catalog()
            .into_iter()
            .filter(|entry| entry.profiles.binary_search(&profile).is_ok())
            .collect(),
    )
}

/// Decode and filter the alias-sensitive representative corpus for one
/// declared architecture profile.
///
/// `None` means the profile ID is not declared by [`ARM64_MANIFEST`]; a known
/// profile returns the ordinary fallible corpus result, which can itself be an
/// empty vector when no representative currently belongs to the profile.
#[must_use]
pub fn decoder_form_catalog_for_profile(
    profile: ArchitectureProfileId,
) -> Option<Result<Vec<DecoderFormCatalogEntry>, DecoderFormCatalogError>> {
    ARM64_MANIFEST.architecture_profile(profile)?;
    Some(decoder_form_catalog().map(|catalog| {
        catalog
            .into_iter()
            .filter(|entry| entry.profiles.binary_search(&profile).is_ok())
            .collect()
    }))
}

/// Resolve an instruction to its table index by uppercased mnemonic name. LSE
/// atomics decode as fully-suffixed names (`LDADDALB`, `STADDL`, `SWPA`,
/// `CASPAL`…), while narrow exclusives have distinct B/H mnemonics. Unmatched
/// names are folded onto the canonical shadow-program row without losing the
/// decoded width or ordering metadata.
pub fn sem_index(insn: &Instruction) -> Option<SemIndex> {
    if Tlbi::in_namespace(insn.word()) {
        let tlbi = Tlbi::from_word(insn.word())?;
        return sem_index_for_mnemonic(if tlbi.paired() {
            Mnemonic::Tlbip
        } else {
            Mnemonic::Tlbi
        });
    }
    if let Some(form) = crate::arm64::decoder_extensions::Form::decode(insn.word()) {
        return table_index()
            .get(form.mnemonic())
            .copied()
            .map(SemIndex::new);
    }
    if !decoder_profile_supported(insn) {
        return None;
    }
    if let Some((base, _)) = register_form_alias(insn) {
        return table_index().get(base).copied().map(SemIndex::new);
    }
    sem_index_for_mnemonic(insn.mnemonic())
}

/// Exact forms for which public operation/encoding contracts are not yet
/// available or have not been reconciled with fARM64's representation. These
/// remain rejected even when their mnemonic shares a modeled definition.
#[must_use]
pub fn specification_boundary(code: Code) -> Option<&'static str> {
    Some(match code {
        // fARM64 never emits this legacy Code: the slot decodes as SvePsel.
        Code::SveDupPred => "decoder_unemitted_legacy_identity",
        _ => return None,
    })
}

/// Whether a decoded form has an admitted architecture-specific route.
///
/// FP16 arithmetic, BF16, dot-product, complex arithmetic, FP8, SVE/SVE2, SME,
/// and unknown future extensions are separate architecture-local profiles. The
/// neutral surface intentionally does not invent their state or relations, so
/// a shared mnemonic cannot silently select fixed-width semantics.
/// Dot-product admission includes implemented integer, I8MM and FP16-to-FP32
/// encodings, preserving their profile identities.
#[must_use]
pub fn decoder_profile_supported(insn: &Instruction) -> bool {
    if Tlbi::in_namespace(insn.word()) {
        return Tlbi::from_word(insn.word()).is_some();
    }
    if crate::arm64::decoder_extensions::Form::decode(insn.word()).is_some() {
        return true;
    }
    if specification_boundary(insn.code()).is_some() {
        return false;
    }
    match classify_decoded_form(insn) {
        DecodedFormProfile::FixedWidth => true,
        // Profile identity remains distinct for the implemented FP16 forms.
        DecodedFormProfile::Fp16Arithmetic => {
            crate::arm64::fp_matrix::supported(insn)
                || crate::arm64::bfloat::supported(insn)
                || crate::arm64::fp_atomic::supported(insn)
                || crate::arm64::fp_misc::program_for(insn).is_some()
                || matches!(
                    insn.mnemonic().name(),
                    "fadd"
                        | "fsub"
                        | "fmul"
                        | "fmulx"
                        | "fnmul"
                        | "fdiv"
                        | "fsqrt"
                        | "fabd"
                        | "fmadd"
                        | "fmsub"
                        | "fnmadd"
                        | "fnmsub"
                        | "fmla"
                        | "fmls"
                        | "faddp"
                        | "fcvt"
                        | "fcvtl"
                        | "fcvtl2"
                        | "fcvtn"
                        | "fcvtn2"
                        | "fcvtas"
                        | "fcvtau"
                        | "fcvtns"
                        | "fcvtnu"
                        | "fcvtms"
                        | "fcvtmu"
                        | "fcvtps"
                        | "fcvtpu"
                        | "fcvtzs"
                        | "fcvtzu"
                        | "scvtf"
                        | "ucvtf"
                )
                || matches!(
                    insn.code(),
                    Code::FcselH
                        | Code::FmovH
                        | Code::FmovImmH
                        | Code::FmovVecImmH
                        | Code::FmovFromGpH32
                        | Code::FmovFromGpH64
                        | Code::FmovToGpH32
                        | Code::FmovToGpH64
                        | Code::FrecpeVec
                        | Code::FrecpsVec
                        | Code::FrecpxVec
                        | Code::FrsqrteVec
                        | Code::FrsqrtsVec
                        | Code::FabsH
                        | Code::FnegH
                        | Code::FabsVec
                        | Code::FnegVec
                        | Code::FrintnH
                        | Code::FrintaH
                        | Code::FrintpH
                        | Code::FrintmH
                        | Code::FrintzH
                        | Code::FrintiH
                        | Code::FrintxH
                        | Code::FrintnVec
                        | Code::FrintaVec
                        | Code::FrintpVec
                        | Code::FrintmVec
                        | Code::FrintzVec
                        | Code::FrintiVec
                        | Code::FrintxVec
                        | Code::FcmpH
                        | Code::FcmpeH
                        | Code::FccmpH
                        | Code::FccmpeH
                        | Code::FcmeqVec
                        | Code::FcmgtVec
                        | Code::FcmgeVec
                        | Code::FcmltVec
                        | Code::FcmleVec
                        | Code::FacgeVec
                        | Code::FacgtVec
                        | Code::FminH
                        | Code::FmaxH
                        | Code::FminnmH
                        | Code::FmaxnmH
                        | Code::FminVec
                        | Code::FmaxVec
                        | Code::FminnmVec
                        | Code::FmaxnmVec
                        | Code::FminpVec
                        | Code::FmaxpVec
                        | Code::FminnmpVec
                        | Code::FmaxnmpVec
                        | Code::FminvVec
                        | Code::FmaxvVec
                        | Code::FminnmvVec
                        | Code::FmaxnmvVec
                )
        }
        DecodedFormProfile::BFloat16 => {
            crate::arm64::fp_atomic::supported(insn)
                || crate::arm64::fp_bfloat::supported(insn)
                || crate::arm64::bfloat::supported(insn)
                || crate::arm64::fp_scale::supported(insn)
        }
        DecodedFormProfile::Complex => crate::arm64::fp_complex::supported(insn),
        DecodedFormProfile::Fp8 => {
            crate::arm64::fp8_arith::supported(insn)
                || crate::arm64::fp8_convert::supported(insn)
                || crate::arm64::fp_scale::supported(insn)
        }
        DecodedFormProfile::DotProduct => {
            crate::arm64::fp_matrix::supported(insn)
                || matches!(
                    insn.code(),
                    Code::SdotVec
                        | Code::UdotVec
                        | Code::SdotIdx
                        | Code::UdotIdx
                        | Code::UsdotVec
                        | Code::UsdotIdx
                        | Code::SudotIdx
                        | Code::SmmlaVec
                        | Code::UmmlaVec
                        | Code::UsmmlaVec
                )
        }
        DecodedFormProfile::SveSve2 => {
            crate::arm64::scalable::program_for(insn).is_some()
                || matches!(
                    insn.code(),
                    Code::SvePtrue
                        | Code::SvePfalse
                        | Code::SveSetffr
                        | Code::SveRdffr
                        | Code::SveRdffrPred
                        | Code::SveWrffr
                        | Code::SveRdvl
                        | Code::SveAddvl
                        | Code::SveAddpl
                )
        }
        DecodedFormProfile::Sme => {
            insn.code() == Code::SveRdsvl || crate::arm64::scalable::program_for(insn).is_some()
        }
        DecodedFormProfile::UnknownExtension(_) => {
            crate::arm64::tindex::program_for(insn).is_some()
                || crate::arm64::sve_latest::program_for(insn).is_some()
                || crate::arm64::sme_luti6::program_for(insn).is_some()
                || crate::arm64::memory_pair_extra::program_for(insn).is_some()
                || crate::arm64::rcw::program_for(insn).is_some()
                || crate::arm64::atomic_extra::program_for(insn).is_some()
                || crate::arm64::system_extra::program_for(insn).is_some()
                || crate::arm64::mops::program_for(insn).is_some()
                || crate::arm64::ls64::program_for(insn).is_some()
                || crate::arm64::pauth::program_for(insn).is_some()
                || crate::arm64::mte_memory::program_for(insn).is_some()
                || crate::arm64::pointer::program_for(insn).is_some()
                || crate::arm64::sve_crypto_group::program_for(insn).is_some()
                || crate::arm64::sve_integer::program_for(insn).is_some()
                || crate::arm64::base_system::program_for(insn).is_some()
                || crate::arm64::vector_lookup::element_bits(insn).is_some()
                || crate::arm64::fp8_arith::supported(insn)
                || crate::arm64::fp_matrix::supported(insn)
        }
    }
}

/// The zero-register operand a register-form alias leaves out of its syntax.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OmittedZeroRegister {
    /// `CMP`/`CMN`/`TST`: the discarded destination (operand 0).
    Destination,
    /// `MVN`/`NEG`/`NEGS`: the zero first source (operand 1).
    FirstSource,
}

/// Scalar register-form aliases whose operation, including the shift or
/// extend applied to `Rm` and the NZCV result, is exactly their base
/// encoding's. They run on the base row with the omitted zero register
/// restored, so `Rm`'s modifier stays operand 2's. Immediate and vector forms
/// that share these mnemonics keep their own rows.
fn register_form_alias(insn: &Instruction) -> Option<(&'static str, OmittedZeroRegister)> {
    use OmittedZeroRegister::{Destination, FirstSource};
    if insn.op_count() != 2 {
        return None;
    }
    Some(match (insn.mnemonic(), insn.code()) {
        (Mnemonic::Mvn, Code::OrnShifted32 | Code::OrnShifted64) => ("ORN", FirstSource),
        (Mnemonic::Neg, Code::SubShifted32 | Code::SubShifted64) => ("SUB", FirstSource),
        (Mnemonic::Negs, Code::SubsShifted32 | Code::SubsShifted64) => ("SUBS", FirstSource),
        (
            Mnemonic::Cmp,
            Code::SubsShifted32 | Code::SubsShifted64 | Code::SubsExtended32 | Code::SubsExtended64,
        ) => ("SUBS", Destination),
        (
            Mnemonic::Cmn,
            Code::AddsShifted32 | Code::AddsShifted64 | Code::AddsExtended32 | Code::AddsExtended64,
        ) => ("ADDS", Destination),
        (Mnemonic::Tst, Code::AndsShifted32 | Code::AndsShifted64) => ("ANDS", Destination),
        _ => return None,
    })
}

fn simple_alias(name: &str) -> Option<&'static str> {
    Some(match name {
        "NEGS" => "SUBS",
        "BFC" => "BFI",
        "CINV" => "CSINV",
        "REVB" => "REV16",
        "REVH" => "REV32",
        "REVW" => "REV64",
        "REVD" => "REV",
        "FDUP" => "FMOV",
        "TBLQ" => "TBL",
        "SCVTFLT" => "SCVTF",
        "UCVTFLT" => "UCVTF",
        "SSBB" | "PSSBB" => "SB",
        "PLBI" | "GIC" | "MLBI" | "APAS" | "TRCIT" | "COSP" | "GSB" | "BRB" => "SYS",
        "GICR" => "SYSL",
        "ASRV" => "ASR",
        "LSLV" => "LSL",
        "LSRV" => "LSR",
        "RORV" => "ROR",
        "ZIPQ1" => "ZIP1",
        "ZIPQ2" => "ZIP2",
        "UZPQ1" => "UZP1",
        "UZPQ2" => "UZP2",
        _ => return None,
    })
}
fn exclusive_base(name: &str) -> Option<&'static str> {
    Some(match name {
        "LDXR" | "LDXRB" | "LDXRH" => "LDXR",
        "LDAXR" | "LDAXRB" | "LDAXRH" => "LDAXR",
        "STXR" | "STXRB" | "STXRH" => "STXR",
        "STLXR" | "STLXRB" | "STLXRH" => "STLXR",
        "LDXP" => "LDXP",
        "LDAXP" => "LDAXP",
        "STXP" => "STXP",
        "STLXP" => "STLXP",
        _ => return None,
    })
}

/// Fold an LSE atomic mnemonic's ordering (`A`/`L`/`AL`) + size (`B`/`H`) suffixes
/// onto its base table row; `None` for non-atomic mnemonics.
fn lse_base(name: &str) -> Option<&'static str> {
    const BASES: &[&str] = &[
        "LDCLRP", "LDSETP", "SWPP", "LDADD", "LDCLR", "LDEOR", "LDSET", "LDSMAX", "LDSMIN",
        "LDUMAX", "LDUMIN", "STADD", "STCLR", "STEOR", "STSET", "STSMAX", "STSMIN", "STUMAX",
        "STUMIN", "SWP", "CASP", "CAS",
    ];
    BASES.iter().copied().find(|&base| {
        name.strip_prefix(base).is_some_and(|rest| {
            matches!(
                rest,
                "" | "A" | "L" | "AL" | "B" | "H" | "AB" | "AH" | "LB" | "LH" | "ALB" | "ALH"
            )
        })
    })
}

fn lse_ordering(name: &str) -> Option<MemoryOrdering> {
    let base = lse_base(name)?;
    let suffix = name.strip_prefix(base)?;
    let order = suffix
        .strip_suffix('B')
        .or_else(|| suffix.strip_suffix('H'))
        .unwrap_or(suffix);
    Some(match order {
        "" => MemoryOrdering::Relaxed,
        "A" => MemoryOrdering::Acquire,
        "L" => MemoryOrdering::Release,
        "AL" => MemoryOrdering::AcquireRelease,
        _ => return None,
    })
}

fn lse_discarded_result(base: &str, word: u32) -> bool {
    match base {
        "CAS" => word >> 16 & 31 == 31,
        "CASP" | "SWPP" | "LDCLRP" | "LDSETP" => false,
        _ => word & 31 == 31,
    }
}

const fn is_dsb_nxs(word: u32) -> bool {
    word & !0x0c00 == 0xd503_323f
}

fn aarch64_fence_request(insn: &Instruction) -> Option<FenceRequest> {
    use Aarch64DsbMaintenance as Maintenance;
    let mnemonic = insn.mnemonic();
    if mnemonic == Mnemonic::Isb {
        // All CRm values invoke InstructionSynchronizationBarrier().
        return Some(FenceRequest::new(
            FenceKind::InstructionSynchronization,
            MemoryOrdering::NotApplicable,
            FenceScope::Core,
            FenceDomain::NonShareable,
            FenceAccess::InstructionFetch,
            FenceCompletion::SynchronizeInstructionStream,
        ));
    }

    let word = insn.word();
    let explicit_nxs = is_dsb_nxs(word);
    let option = word >> 8 & 15;
    // Arm DDI 0602 defines the required ordinary accesses by CRm<1:0>.
    // The explicit nXS encoding orders the same accesses as a full DSB.
    let (access, ordering) = match (explicit_nxs, option & 3) {
        (false, 1) => (FenceAccess::Reads, MemoryOrdering::Acquire),
        (false, 2) => (FenceAccess::Writes, MemoryOrdering::Release),
        _ => (FenceAccess::ReadsAndWrites, MemoryOrdering::AcquireRelease),
    };
    let completion = match mnemonic {
        Mnemonic::Dmb => FenceCompletion::OrderingOnly,
        Mnemonic::Dsb => {
            let maintenance = match (explicit_nxs, option & 3, option >> 2) {
                (false, 1 | 2, _) => Maintenance::None,
                (true, _, 1) | (false, 3, 1) => Maintenance::NonShareable,
                (true, _, 2) | (false, 3, 2) => Maintenance::InnerShareable,
                _ => Maintenance::OuterShareable,
            };
            FenceCompletion::Aarch64DataSynchronization {
                maintenance,
                xs: if explicit_nxs {
                    Aarch64DsbXs::XsZero
                } else {
                    Aarch64DsbXs::ByHcrxEl2
                },
            }
        }
        _ => return None,
    };
    Some(FenceRequest::new(
        FenceKind::Memory,
        ordering,
        FenceScope::System,
        FenceDomain::FullSystem,
        access,
        completion,
    ))
}

/// Data width of an LSE or exclusive byte/halfword mnemonic. Word/doubleword
/// forms take their width from their decoded W/X data register.
fn narrow_atomic_access_bits(name: &str) -> Option<u16> {
    match name {
        "LDXRB" | "LDAXRB" | "STXRB" | "STLXRB" => return Some(8),
        "LDXRH" | "LDAXRH" | "STXRH" | "STLXRH" => return Some(16),
        _ => {}
    }
    let base = lse_base(name)?;
    let suffix = name.strip_prefix(base)?;
    if suffix.ends_with('B') {
        Some(8)
    } else if suffix.ends_with('H') {
        Some(16)
    } else {
        None
    }
}

/// Exact transfer width of atomic/exclusive instructions whose memory operand
/// cannot use operand 0's width (status-first stores and pair operations).
fn atomic_memory_access_bits(insn: &Instruction) -> Option<u16> {
    let name = insn.mnemonic().name().to_uppercase();
    if let Some(bits) = narrow_atomic_access_bits(&name) {
        return Some(bits);
    }
    let register_bits = |index| match insn.op(index) {
        Operand::Reg { reg, .. } => Some(reg.width_bits()),
        _ => None,
    };
    if matches!(lse_base(&name), Some("LDCLRP" | "LDSETP" | "SWPP")) {
        return Some(128);
    }
    if lse_base(&name) == Some("CASP") {
        return register_bits(0).map(|bits| bits.saturating_mul(2));
    }
    match name.as_str() {
        "LDXR" | "LDAXR" => register_bits(0),
        "STXR" | "STLXR" => register_bits(1),
        "LDXP" | "LDAXP" => register_bits(0).map(|bits| bits.saturating_mul(2)),
        "STXP" | "STLXP" => register_bits(1).map(|bits| bits.saturating_mul(2)),
        _ => None,
    }
}

/// Exact transfer width for ordinary scalar narrow loads and stores.
fn scalar_memory_access_bits(insn: &Instruction) -> Option<u16> {
    match insn.mnemonic().name().to_uppercase().as_str() {
        "STILP" | "LDIAPP" => match insn.op(0) {
            Operand::Reg { reg, .. } => Some(reg.width_bits() * 2),
            _ => None,
        },
        "LDRB" | "LDRSB" | "STRB" | "LDURB" | "LDURSB" | "STURB" | "LDARB" | "STLRB" | "LDLARB"
        | "STLLRB" | "LDAPRB" | "LDAPURB" | "LDAPURSB" | "STLURB" | "LDTRB" | "LDTRSB"
        | "STTRB" => Some(8),
        "LDRH" | "LDRSH" | "STRH" | "LDURH" | "LDURSH" | "STURH" | "LDARH" | "STLRH" | "LDLARH"
        | "STLLRH" | "LDAPRH" | "LDAPURH" | "LDAPURSH" | "STLURH" | "LDTRH" | "LDTRSH"
        | "STTRH" => Some(16),
        "LDRSW" | "LDURSW" | "LDAPURSW" | "LDTRSW" => Some(32),
        _ => None,
    }
}

// ───────────────────────── operand conversion ─────────────────────────

fn dominant_bits(insn: &Instruction) -> u16 {
    if let Operand::Reg { reg, .. } = insn.op(0) {
        let w = reg.width_bits();
        if w != 0 {
            return w;
        }
    }
    64
}

/// Width of an integer immediate after farm64 has normalized it.
///
/// Packed AdvSIMD immediates are per-element values even though their first
/// register operand names a 64- or 128-bit vector. Declaring those values at
/// the whole-register width makes build-time controls such as `ImmOfOperand`
/// spuriously exceed their 64-bit domain. Scalar instructions retain their
/// 32/64-bit destination width. Controls with an architectural field width
/// independent of the element use that exact field width.
fn integer_immediate_bits(insn: &Instruction, operand: usize) -> u16 {
    if operand == 3 {
        match insn.code() {
            farm64::Code::Ext => return 4,
            farm64::Code::AdvXar => return 6,
            _ => {}
        }
    }

    (0..insn.op_count())
        .find_map(|index| match insn.op(index) {
            Operand::Reg {
                arr: Some(arrangement),
                lane: None,
                ..
            }
            | Operand::MultiReg {
                arr: Some(arrangement),
                lane: None,
                ..
            } => {
                let bits = arrangement.element_bits();
                (bits != 0).then_some(bits)
            }
            _ => None,
        })
        .unwrap_or_else(|| dominant_bits(insn))
}

#[derive(Debug)]
pub(crate) enum OperandConversionError {
    Immediate(DecodedImmediateError),
    UnsupportedFloatingWidth { bits: u16 },
    InexactHalfImmediate { value_bits: u32 },
    UnsupportedMemoryIndexShift { packed: u8, amount: u8 },
    UnsupportedOperand { operand: String },
}

impl fmt::Display for OperandConversionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Immediate(error) => write!(formatter, "{error}"),
            Self::UnsupportedFloatingWidth { bits } => {
                write!(formatter, "unsupported {bits}-bit floating immediate")
            }
            Self::InexactHalfImmediate { value_bits } => write!(
                formatter,
                "farm64 floating immediate 0x{value_bits:08x} is not exactly representable as binary16"
            ),
            Self::UnsupportedMemoryIndexShift { packed, amount } => write!(
                formatter,
                "farm64 packed memory-index shift 0x{packed:02x} has unrepresentable amount {amount}"
            ),
            Self::UnsupportedOperand { operand } => write!(
                formatter,
                "farm64 operand {operand} has no lossless neutral OperandView representation"
            ),
        }
    }
}

impl From<DecodedImmediateError> for OperandConversionError {
    fn from(error: DecodedImmediateError) -> Self {
        Self::Immediate(error)
    }
}

fn unsigned_immediate(value: u64, bits: u16) -> Result<OperandView, OperandConversionError> {
    Ok(OperandView::Immediate(DecodedImmediate::try_from_u64(
        value, bits,
    )?))
}

fn signed_immediate(value: i64, bits: u16) -> Result<OperandView, OperandConversionError> {
    if !(DecodedImmediate::MIN_BITS..=DecodedImmediate::MAX_BITS).contains(&bits) {
        return Ok(OperandView::Immediate(DecodedImmediate::try_from_limbs(
            bits,
            &[],
        )?));
    }
    if bits < 64 {
        let mask = (1_u64 << bits) - 1;
        let canonical = value as u64 & mask;
        let shift = u32::from(64 - bits);
        if ((canonical << shift) as i64) >> shift != value {
            return Err(DecodedImmediateError::ValueOutsideWidth { bits }.into());
        }
        return Ok(OperandView::Immediate(DecodedImmediate::try_from_u64(
            canonical, bits,
        )?));
    }
    let count = usize::from(bits).div_ceil(64);
    let mut limbs = [if value < 0 { u64::MAX } else { 0 }; 8];
    limbs[0] = value as u64;
    if !bits.is_multiple_of(64) {
        limbs[count - 1] &= (1_u64 << (bits % 64)) - 1;
    }
    Ok(OperandView::Immediate(DecodedImmediate::try_from_limbs(
        bits,
        &limbs[..count],
    )?))
}

/// Convert farm64's packed register-offset shift to `MemoryView`'s effective
/// multiplier. Bit 7 is a formatting-only "force show amount" flag; the low
/// seven bits are the architectural shift amount. Do not clamp an amount that
/// cannot be represented by `MemoryView`'s `u8` scale.
fn memory_index_multiplier(packed: u8) -> Result<u8, OperandConversionError> {
    const FORCE_SHOW_AMOUNT: u8 = 0x80;
    let amount = packed & !FORCE_SHOW_AMOUNT;
    1_u8.checked_shl(u32::from(amount))
        .ok_or(OperandConversionError::UnsupportedMemoryIndexShift { packed, amount })
}

fn f32_to_f16_exact(value: f32) -> Option<u16> {
    let raw = value.to_bits();
    let sign = ((raw >> 16) & 0x8000) as u16;
    let exponent = (raw >> 23) & 0xff;
    let fraction = raw & 0x7f_ffff;
    if exponent == 0 && fraction == 0 {
        return Some(sign);
    }
    if !(113..=142).contains(&exponent) || fraction & 0x1fff != 0 {
        return None;
    }
    let half_exponent = u16::try_from(exponent - 112).ok()?;
    let half_fraction = u16::try_from(fraction >> 13).ok()?;
    Some(sign | (half_exponent << 10) | half_fraction)
}

fn floating_immediate_bits(insn: &Instruction) -> Option<u16> {
    (0..insn.op_count()).find_map(|operand| match insn.op(operand) {
        Operand::Reg { reg, arr, .. } => arr
            .map(|arrangement| arrangement.element_bits())
            .filter(|&bits| bits != 0)
            .or_else(|| matches!(reg.width_bits(), 16 | 32 | 64).then(|| reg.width_bits())),
        _ => None,
    })
}

fn floating_immediate(
    insn: &Instruction,
    value: f32,
) -> Result<OperandView, OperandConversionError> {
    let bits =
        floating_immediate_bits(insn).ok_or(OperandConversionError::UnsupportedFloatingWidth {
            bits: dominant_bits(insn),
        })?;
    match bits {
        16 => f32_to_f16_exact(value)
            .ok_or(OperandConversionError::InexactHalfImmediate {
                value_bits: value.to_bits(),
            })
            .and_then(|value| unsigned_immediate(u64::from(value), 16)),
        32 => unsigned_immediate(u64::from(value.to_bits()), 32),
        64 => unsigned_immediate((value as f64).to_bits(), 64),
        _ => Err(OperandConversionError::UnsupportedFloatingWidth { bits }),
    }
}

fn system_token_immediate(name: &str) -> Option<(u64, u16)> {
    if name == "sm" {
        return Some((1, 2));
    }
    if name == "za" {
        return Some((2, 2));
    }
    // PSB only admits the architectural CSYNC token. Preserve that singleton
    // selector as a one-bit neutral immediate instead of dropping the decoded
    // operand from the form contract.
    if name == "csync" {
        return Some((0, 1));
    }

    let barrier = match name {
        "oshld" => 0b0001,
        "oshst" => 0b0010,
        "osh" => 0b0011,
        "nshld" => 0b0101,
        "nshst" => 0b0110,
        "nsh" => 0b0111,
        "ishld" => 0b1001,
        "ishst" => 0b1010,
        "ish" => 0b1011,
        "ld" => 0b1101,
        "st" => 0b1110,
        "sy" => 0b1111,
        _ => u64::MAX,
    };
    if barrier != u64::MAX {
        return Some((barrier, 4));
    }

    let prefetch = match name {
        "pldl1keep" => 0,
        "pldl1strm" => 1,
        "pldl2keep" => 2,
        "pldl2strm" => 3,
        "pldl3keep" => 4,
        "pldl3strm" => 5,
        "plil1keep" => 8,
        "plil1strm" => 9,
        "plil2keep" => 10,
        "plil2strm" => 11,
        "plil3keep" => 12,
        "plil3strm" => 13,
        "pstl1keep" => 16,
        "pstl1strm" => 17,
        "pstl2keep" => 18,
        "pstl2strm" => 19,
        "pstl3keep" => 20,
        "pstl3strm" => 21,
        _ => return None,
    };
    Some((prefetch, 5))
}

pub(crate) fn convert_operand(
    insn: &Instruction,
    i: usize,
) -> Result<OperandView, OperandConversionError> {
    if i == 0 && matches!(insn.mnemonic().name(), "prfm" | "prfum") {
        return unsigned_immediate(u64::from(insn.word() & 31), 5);
    }
    let bits = dominant_bits(insn);
    let immediate_bits = integer_immediate_bits(insn, i);
    let memory_bits = atomic_memory_access_bits(insn)
        .or_else(|| scalar_memory_access_bits(insn))
        .or_else(|| crate::arm64::sve_memory::memory_access_bits(insn))
        .or_else(|| crate::arm64::sme_tile::memory_access_bits(insn))
        .or_else(|| crate::arm64::sme_memory::memory_access_bits(insn))
        .unwrap_or(bits);
    Ok(match insn.op(i) {
        Operand::Reg { reg, .. } | Operand::RegBang(reg) => OperandView::Register(map_reg(reg)),
        // fARM64's table syntax encodes ZT0 as SME tile sentinel32.
        Operand::SmeTile {
            tile: 32,
            slice: farm64::SliceIndicator::None,
        } => OperandView::Register(regmap::REG_ZT0),
        Operand::ImmUnsigned(v) | Operand::ImmLogical(v) => {
            return unsigned_immediate(v, immediate_bits);
        }
        Operand::ImmSigned(v) | Operand::ImmSignedDec(v) => {
            return signed_immediate(v, immediate_bits);
        }
        Operand::ImmShiftedMove { imm, lsl } => {
            return unsigned_immediate(u64::from(imm) << lsl, immediate_bits);
        }
        Operand::ImmShiftedMsl { imm, msl } => {
            let value = (u64::from(imm) << msl) | ((1_u64 << msl) - 1);
            return unsigned_immediate(value, immediate_bits);
        }
        Operand::FpImm(value) => return floating_immediate(insn, value),
        Operand::ShiftAmount(a) => return unsigned_immediate(u64::from(a), 8),
        // LDR/LDRSW (literal) load from the PC-relative address farm64 has
        // already resolved: an absolute data-space access of the transfer
        // width. PRFM (literal) and branch/ADR labels remain address values.
        Operand::Label(v)
            if matches!(
                insn.code(),
                Code::LdrLit32
                    | Code::LdrLit64
                    | Code::LdrswLit
                    | Code::LdrLitFp32
                    | Code::LdrLitFp64
                    | Code::LdrLitFp128
            ) =>
        {
            OperandView::Memory(MemoryView {
                base: None,
                index: None,
                index_signed: false,
                displacement: v as i64,
                size_bits: memory_bits,
                segment: None,
                writeback: Writeback::None,
                space: AddrSpace::Data,
            })
        }
        Operand::Label(v) => return unsigned_immediate(v, 64),
        Operand::Cond(c) => OperandView::Condition(map_condition(c)),
        Operand::SysReg(selector) => OperandView::SystemRegister(
            SystemRegisterSelector::try_new(Architecture::ARM64, u64::from(selector.packed()), 16)
                .expect("farm64 SystemReg::packed is a canonical 16-bit selector"),
        ),
        Operand::SysOp(token) => {
            if crate::arm64::sve_prefetch::element_bits(insn).is_some() {
                return unsigned_immediate(u64::from(insn.word() & 15), 4);
            }
            let (value, bits) = system_token_immediate(token.name())
                .or_else(|| {
                    (!token.name().is_empty())
                        .then_some((u64::from((insn.word() >> 5) & 0x7fff), 15))
                })
                .ok_or_else(|| OperandConversionError::UnsupportedOperand {
                    operand: format!("SysOp({:?})", token.name()),
                })?;
            return unsigned_immediate(value, bits);
        }
        Operand::MemImm { base, imm, mode } => OperandView::Memory(MemoryView {
            base: reg_opt(base),
            index: None,
            index_signed: false,
            displacement: imm,
            size_bits: memory_bits,
            segment: None,
            writeback: map_writeback(insn, i, mode),
            space: AddrSpace::Data,
        }),
        Operand::MemExt {
            base,
            index,
            extend,
            shift,
        } => {
            let scale = memory_index_multiplier(shift)?;
            OperandView::Memory(MemoryView {
                base: reg_opt(base),
                index: reg_opt(index).map(|r| (r, scale)),
                index_signed: matches!(
                    extend,
                    ExtendType::Sxtb | ExtendType::Sxth | ExtendType::Sxtw | ExtendType::Sxtx
                ),
                displacement: 0,
                size_bits: memory_bits,
                segment: None,
                writeback: Writeback::None,
                space: AddrSpace::Data,
            })
        }
        // LDP/STP etc. are Native/opaque; expose the first register only.
        // A register list (`{v0.4s, v1.4s}`) for the structured NEON load/stores —
        // expose every valid register so `StructuredLoad`/`Store` can de-interleave.
        Operand::SveMem {
            base,
            offset,
            extend,
            imm,
            amount,
            ..
        } => OperandView::Memory(MemoryView {
            base: reg_opt(base),
            index: reg_opt(offset).map(|reg| (reg, if amount == 0xff { 1 } else { 1u8 << amount })),
            index_signed: matches!(extend, ExtendType::Sxtw | ExtendType::Sxtx),
            // For MUL VL forms this retains the encoded VL multiple. The
            // concrete scalable program resolves it using the guest VL.
            displacement: i64::from(imm),
            size_bits: memory_bits,
            segment: None,
            writeback: Writeback::None,
            space: AddrSpace::Data,
        }),
        Operand::MultiReg { regs, count, .. } => {
            OperandView::MultiReg((0..count as usize).map(|k| map_reg(regs[k])).collect())
        }
        Operand::SvePattern(value) => return unsigned_immediate(u64::from(value), 5),
        Operand::SmeZaMask { mask, .. } => return unsigned_immediate(u64::from(mask), 8),
        Operand::SmeZt0Index { .. } => OperandView::Register(regmap::REG_ZT0),
        Operand::IndexedElement { reg, .. } => OperandView::Register(map_reg(reg)),
        Operand::SmeTileSlice { sel, .. } | Operand::SmeZaSlice { sel, .. } => {
            OperandView::Register(map_reg(sel))
        }
        Operand::PredCounter { reg, .. } => OperandView::Register(map_reg(reg)),
        Operand::VlMul(value) => return unsigned_immediate(u64::from(value), 3),
        Operand::SveVecGroup {
            first,
            count,
            stride,
            ..
        } => OperandView::MultiReg(
            (0..count)
                .map(|i| {
                    regmap::scalable_vector(
                        (u32::from(first.number()) + u32::from(i) * u32::from(stride)) % 32,
                    )
                })
                .collect(),
        ),
        Operand::SveMul(value) => return unsigned_immediate(u64::from(value), 8),
        unsupported => {
            return Err(OperandConversionError::UnsupportedOperand {
                operand: format!("{unsupported:?}"),
            });
        }
    })
}

fn reg_opt(reg: Register) -> Option<RegisterDesc> {
    if reg == Register::None {
        None
    } else {
        Some(map_reg(reg))
    }
}

/// Map a farm64 register to a neutral [`RegisterDesc`], matching the crate's
/// cid layout (GPR = `number()`; SP/XZR sentinels; vector at `VEC_BASE`).
pub(crate) fn map_reg(reg: Register) -> RegisterDesc {
    let bits = reg.width_bits().max(8);
    match reg {
        Register::Ffr => regmap::REG_FFR,
        Register::Zt0 => regmap::REG_ZT0,
        // XZR/WZR → the manifest's zero register (read materializes imm(0)).
        Register::Xzr | Register::Wzr => {
            RegisterDesc::physical(regmap::XZR, regmap::ARCH, reg.width_bits().max(32))
        }
        Register::Sp => RegisterDesc::physical(regmap::SP, regmap::ARCH, 64),
        Register::Wsp => RegisterDesc::physical(regmap::SP, regmap::ARCH, 32),
        _ => match reg.class() {
            RegClass::Sve => regmap::scalable_vector(reg.number() as u32),
            RegClass::Predicate => regmap::predicate(reg.number() as u32),
            RegClass::Gp => RegisterDesc::physical(reg.number() as u32, regmap::ARCH, bits),
            RegClass::ScalarFp | RegClass::Vector => {
                let n = reg.full_register().number() as u32;
                RegisterDesc::physical(regmap::VEC_BASE + n, regmap::ARCH, bits)
            }
            // Predicate/SVE/prefetch/etc — a distinct sentinel bank.
            _ => RegisterDesc::physical(0xFF00 + reg.number() as u32, regmap::ARCH, bits),
        },
    }
}

/// farm64 carries a SIMD structure post-index register immediately after its
/// bracketed memory operand. Reject malformed decoder output rather than
/// interpreting the memory operand's zero immediate as the update amount.
fn post_register_operands_are_well_formed(insn: &Instruction) -> bool {
    (0..insn.op_count()).all(|i| {
        !matches!(
            insn.op(i),
            Operand::MemImm {
                mode: MemIndexMode::PostReg,
                ..
            }
        ) || matches!(insn.op(i + 1), Operand::Reg { reg, .. } if is_post_update_register(reg))
    })
}

fn is_post_update_register(reg: Register) -> bool {
    reg.class() == RegClass::Gp
        && reg.width_bits() == 64
        && !matches!(
            reg,
            Register::None | Register::Sp | Register::Wsp | Register::Xzr | Register::Wzr
        )
}

fn map_writeback(insn: &Instruction, i: usize, mode: MemIndexMode) -> Writeback {
    match mode {
        MemIndexMode::PreIndex | MemIndexMode::PreNoOffset => Writeback::Pre,
        MemIndexMode::PostImm => Writeback::Post,
        MemIndexMode::PostReg => match insn.op(i + 1) {
            Operand::Reg { reg, .. } if is_post_update_register(reg) => {
                Writeback::PostRegister(map_reg(reg))
            }
            _ => unreachable!("Farm64Decoder rejects malformed PostReg operands"),
        },
        _ => Writeback::None,
    }
}

fn map_flow(fc: FlowControl) -> FlowClass {
    match fc {
        FlowControl::Next => FlowClass::Sequential,
        FlowControl::UnconditionalBranch => FlowClass::UnconditionalBranch,
        FlowControl::ConditionalBranch => FlowClass::ConditionalBranch,
        FlowControl::IndirectBranch => FlowClass::IndirectBranch,
        FlowControl::Call => FlowClass::Call,
        FlowControl::IndirectCall => FlowClass::IndirectCall,
        FlowControl::Return => FlowClass::Return,
        FlowControl::Exception => FlowClass::Exception,
    }
}

fn map_condition(c: Condition) -> Cond {
    match c {
        Condition::Eq => Cond::Eq,
        Condition::Ne => Cond::Ne,
        Condition::Cs => Cond::UGe, // HS = unsigned >=
        Condition::Cc => Cond::ULt, // LO = unsigned <
        Condition::Mi => Cond::Neg,
        Condition::Pl => Cond::Pos,
        Condition::Vs => Cond::Ovf,
        Condition::Vc => Cond::NoOvf,
        Condition::Hi => Cond::UGt,
        Condition::Ls => Cond::ULe,
        Condition::Ge => Cond::SGe,
        Condition::Lt => Cond::SLt,
        Condition::Gt => Cond::SGt,
        Condition::Le => Cond::SLe,
        Condition::Al | Condition::Nv => Cond::Always,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::record::{ActionRecorder, SemanticAction, ValueRef};
    use architectura_core::{
        BinaryMode, DecodeContext, Decoder, EnabledFeatures, FlowClass, InsnView, LiftCtx,
        NoDecodeState, NoState, OperandView, ResourceLimits,
    };

    fn context() -> DecodeContext<NoDecodeState> {
        DecodeContext::for_manifest(
            &crate::arm64::ARM64_MANIFEST,
            crate::arm64::A64,
            EnabledFeatures::try_from_iter(
                (0..crate::arm64::ARM64_MANIFEST.extensions.len()).map(|id| {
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

    fn decode(word: u32) -> FarmInsn {
        Farm64Decoder
            .decode(&word.to_le_bytes(), 0x1000, &context())
            .expect("instruction decodes")
            .instruction
    }

    fn record_lift(insn: &FarmInsn) -> ActionRecorder {
        let index = sem_index(insn.instruction()).expect("instruction has modeled semantics");
        let entry = &ARM64_SEMANTICS[usize::from(index.get())];
        let mut recorder = ActionRecorder::new();
        let profile = crate::arm64::profile_of(crate::arm64::A64).expect("A64 profile exists");
        let mut state = NoState;
        let mut lift = LiftCtx {
            emitter: &mut recorder,
            arch: &ARM64_MANIFEST,
            mode: crate::arm64::A64,
            profile,
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };
        crate::arm64::lift(&mut lift, insn, entry).expect("decoded instruction lifts");
        recorder
    }

    fn assert_canonical_profiles(profiles: &[ArchitectureProfileId]) {
        assert!(!profiles.is_empty());
        assert!(profiles.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(profiles
            .iter()
            .all(|&profile| ARM64_MANIFEST.architecture_profile(profile).is_some()));
    }

    #[test]
    fn apple_mul53_selects_vendor_feature_and_preserves_vector_operands() {
        let no_vendor = DecodeContext::for_manifest(
            &ARM64_MANIFEST,
            crate::arm64::A64,
            EnabledFeatures::empty(),
            NoDecodeState,
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        for (word, mnemonic, disassembly) in [
            (0x0020_03e1u32, "MUL53LO", "mul53lo.2d v1, v31"),
            (0x0020_07ff, "MUL53HI", "mul53hi.2d v31, v31"),
        ] {
            assert!(Farm64Decoder
                .decode(&word.to_le_bytes(), 0, &no_vendor)
                .is_err());
            let insn = decode(word);
            assert_eq!(insn.mnemonic_name(), mnemonic);
            assert_eq!(insn.vector_shape(), Some((64, 2)));
            assert_eq!(insn.operand_count(), 2);
            for (index, register) in [word & 31, word >> 5 & 31].into_iter().enumerate() {
                assert_eq!(
                    insn.operand(index),
                    OperandView::Register(RegisterDesc::physical(
                        regmap::VEC_BASE + register,
                        regmap::ARCH,
                        128,
                    )),
                );
            }
            assert_eq!(
                ExtensionForm::decode(word).unwrap().disassembly(word),
                disassembly
            );
            let index = sem_index(insn.instruction()).unwrap();
            assert_eq!(ARM64_SEMANTICS[usize::from(index.get())].mnemonic, mnemonic);
            assert!(!record_lift(&insn).actions.is_empty());
        }
        assert!(matches!(
            ExtensionForm::decode(0x0020_0800),
            Some(ExtensionForm::AppleSystem(_))
        ));
    }

    #[test]
    fn packed_memory_index_shift_is_masked_and_range_checked() {
        assert_eq!(memory_index_multiplier(0x03).unwrap(), 8);
        assert_eq!(memory_index_multiplier(0x83).unwrap(), 8);
        assert_eq!(memory_index_multiplier(0x80).unwrap(), 1);
        assert_eq!(memory_index_multiplier(0x07).unwrap(), 128);
        assert!(matches!(
            memory_index_multiplier(0x88),
            Err(OperandConversionError::UnsupportedMemoryIndexShift {
                packed: 0x88,
                amount: 8
            })
        ));
    }

    #[test]
    fn ldr_scaled_register_offset_decodes_and_lifts_with_scale_eight() {
        let word = u32::from_le_bytes([0x20, 0x78, 0x63, 0xf8]);
        let insn = decode(word); // LDR X0, [X1, X3, LSL #3]

        let Operand::MemExt { shift, .. } = insn.instruction().op(1) else {
            panic!("farm64 must expose the register-offset memory operand")
        };
        assert_eq!(shift, 0x83, "bit 7 is formatter metadata, not shift data");

        let OperandView::Memory(memory) = insn.operand(1) else {
            panic!("neutral operand must remain memory")
        };
        assert_eq!(memory.base.map(|register| register.id.cid), Some(1));
        assert_eq!(
            memory
                .index
                .map(|(register, scale)| (register.id.cid, register.bits, scale)),
            Some((3, 64, 8))
        );

        let recorder = record_lift(&insn);
        let address = recorder
            .actions
            .iter()
            .find_map(|action| match action {
                SemanticAction::Load {
                    addr: ValueRef::Temp(address),
                    ..
                } => Some(*address),
                _ => None,
            })
            .expect("LDR emits one effective-addressed load");
        let (outputs, inputs) = crate::arm64::recorded_memory_address(&recorder);
        assert_eq!(outputs[0], address);
        let scaled_index = recorder
            .actions
            .iter()
            .find_map(|action| match action {
                SemanticAction::BinOp {
                    dst,
                    op: architectura_core::BinOp::Add,
                    a: ValueRef::Reg(base),
                    b: ValueRef::Temp(index),
                    bits: 64,
                } if inputs[1] == ValueRef::Temp(*dst) && base.id.cid == 1 => Some(*index),
                _ => None,
            })
            .expect("effective address is X1 plus a scaled index");
        assert!(
            recorder.actions.iter().any(|action| matches!(
                action,
                SemanticAction::BinOp {
                    dst,
                    op: architectura_core::BinOp::Mul,
                    a: ValueRef::Reg(index),
                    b: ValueRef::Imm { value: 8, bits: 64 },
                    bits: 64,
                } if *dst == scaled_index && index.id.cid == 3
            )),
            "effective address scales X3 by 8, not 128"
        );
    }

    #[test]
    fn memory_index_shift_fix_preserves_extension_forms() {
        for (word, expected_index_bits, expected_scale) in [
            (0xf863_5820, 32, 8), // LDR X0, [X1, W3, UXTW #3]
            (0xf863_d820, 32, 8), // LDR X0, [X1, W3, SXTW #3]
            (0xf863_f820, 64, 8), // LDR X0, [X1, X3, SXTX #3]
            (0xf863_6820, 64, 1), // LDR X0, [X1, X3]
        ] {
            let insn = decode(word);
            let OperandView::Memory(memory) = insn.operand(1) else {
                panic!("{word:08x} must expose memory")
            };
            assert_eq!(
                memory
                    .index
                    .map(|(register, scale)| (register.id.cid, register.bits, scale)),
                Some((3, expected_index_bits, expected_scale)),
                "{word:08x}"
            );
        }
    }

    #[test]
    fn register_shift_kind_and_amount_survive_the_neutral_decoder_view() {
        use architectura_core::{RegisterShift, RegisterShiftKind};

        for (word, expected) in [
            (0xAAE2_784A, RegisterShift::new(RegisterShiftKind::Ror, 30)), // ORN X10,X2,X2,ROR #30
            (0x0A2A_042B, RegisterShift::new(RegisterShiftKind::Lsl, 1)),  // BIC W11,W1,W10,LSL #1
            (0xAA48_24E6, RegisterShift::new(RegisterShiftKind::Lsr, 9)),  // ORR X6,X7,X8,LSR #9
            (0x8A8B_3149, RegisterShift::new(RegisterShiftKind::Asr, 12)), // AND X9,X10,X11,ASR #12
        ] {
            let instruction = decode(word);
            assert_eq!(instruction.operand_register_shift(2), Some(expected));
            assert_eq!(instruction.operand_shift(2), Some(expected.amount));
        }
    }

    #[test]
    fn wide_move_immediate_lsl_is_not_a_register_modifier() {
        let movz = decode(0xD2A0_0020); // MOVZ X0,#1,LSL #16 (alias-resolved MOV)
        assert_eq!(movz.operand_register_shift(1), None);
        assert!(matches!(
            movz.operand(1),
            OperandView::Immediate(value) if value.try_u64() == Ok(0x1_0000)
        ));

        let movk = decode(0xF2A0_0020); // MOVK X0,#1,LSL #16
        assert_eq!(movk.operand_shift(1), Some(16));
        assert_eq!(movk.operand_register_shift(1), None);
    }

    #[test]
    fn extended_register_metadata_survives_and_lifts() {
        let instruction = decode(0x8B22_4420); // ADD X0,X1,W2,UXTW #1
        assert_eq!(
            instruction.operand_register_extension(2),
            Some(RegisterExtend::new(RegisterExtendKind::Uxtw, 1))
        );
        let index = sem_index(instruction.instruction()).expect("form remains catalogued");
        let entry = &ARM64_SEMANTICS[usize::from(index.get())];
        let mut recorder = ActionRecorder::new();
        let profile = crate::arm64::profile_of(crate::arm64::A64).expect("A64 profile exists");
        let mut state = NoState;
        let result = {
            let mut lift = LiftCtx {
                emitter: &mut recorder,
                arch: &ARM64_MANIFEST,
                mode: crate::arm64::A64,
                profile,
                insn_va: instruction.address(),
                next_va: instruction.next_address(),
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            crate::arm64::lift(&mut lift, &instruction, entry)
        };
        assert!(
            result.is_ok(),
            "extended-register ADD must lift: {result:?}"
        );
        assert!(!recorder.actions.is_empty());
    }

    #[test]
    fn public_decoder_catalogs_are_complete_and_consistent() {
        let mnemonics = decoder_mnemonic_catalog();
        assert_eq!(
            mnemonics.first().map(|entry| entry.mnemonic.as_str()),
            Some("")
        );
        let mnemonic_names = mnemonics
            .iter()
            .map(|entry| entry.mnemonic.as_str())
            .collect::<std::collections::BTreeSet<_>>();
        let expected_names: std::collections::BTreeSet<_> = Mnemonic::values()
            .map(|mnemonic| mnemonic.name().to_uppercase())
            .chain(
                IDENTITY_WORDS
                    .iter()
                    .map(|&word| ExtensionForm::decode(word).unwrap().mnemonic().to_owned()),
            )
            .collect();
        assert!(mnemonic_names
            .iter()
            .copied()
            .eq(expected_names.iter().map(String::as_str)));
        assert_eq!(mnemonic_names.len(), mnemonics.len());

        let codes = decoder_code_catalog();
        assert_eq!(codes.len(), Code::values().len() + IDENTITY_WORDS.len());
        assert_eq!(
            codes.first().map(|entry| entry.canonical_mnemonic.as_str()),
            Some("")
        );
        let code_names = codes
            .iter()
            .map(|entry| entry.encoding.as_str())
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(code_names.len(), codes.len());
        assert!(codes
            .iter()
            .all(|entry| mnemonic_names.contains(entry.canonical_mnemonic.as_str())));
        assert!(codes.iter().all(|entry| {
            assert_canonical_profiles(&entry.profiles);
            true
        }));
    }

    #[test]
    fn architecture_profile_membership_is_total_over_code_and_form_catalogs() {
        for entry in decoder_code_catalog() {
            assert_canonical_profiles(&entry.profiles);
        }
        for entry in decoder_form_catalog().expect("checked-in form corpus") {
            assert_canonical_profiles(&entry.profiles);
            assert_eq!(
                entry.profiles,
                architecture_profiles_for_instruction(entry.insn.instruction()),
                "{} at {:08x}",
                entry.mnemonic,
                entry.representative_word
            );
        }
    }

    #[test]
    fn architecture_profile_membership_refines_features_with_concrete_shape() {
        assert_eq!(
            architecture_profiles_for_code(Code::AddImm64),
            vec![ARM64_PROFILE_BASE]
        );
        assert_eq!(
            architecture_profiles_for_code(Code::RevdZPZ),
            vec![ARM64_PROFILE_SVE],
            "farm64 intentionally tags this SVE encoding as Feature::Base"
        );
        assert_eq!(
            architecture_profiles_for_code(Code::AdvAese),
            vec![ARM64_PROFILE_FIXED_WIDTH_SIMD, ARM64_PROFILE_CRYPTO]
        );
        assert_eq!(
            architecture_profiles_for_code(Code::SveSm4e),
            vec![ARM64_PROFILE_CRYPTO, ARM64_PROFILE_SVE]
        );
        assert_eq!(
            architecture_profiles_for_code(Code::Ldadd32),
            vec![ARM64_PROFILE_LSE]
        );
        assert_eq!(
            architecture_profiles_for_code(Code::AddgImm),
            vec![ARM64_PROFILE_OTHER_EXTENSION]
        );

        let base = decode(0x9100_0420); // ADD X0, X1, #1
        assert_eq!(
            architecture_profiles_for_instruction(base.instruction()),
            vec![ARM64_PROFILE_BASE]
        );
        let scalar_fp = decode(0x1E22_2820); // FADD S0, S1, S2
        assert_eq!(
            architecture_profiles_for_instruction(scalar_fp.instruction()),
            vec![ARM64_PROFILE_FIXED_WIDTH_SIMD]
        );
        let crypto = decode(0x4E28_4820); // AESE V0.16B, V1.16B
        assert_eq!(
            architecture_profiles_for_instruction(crypto.instruction()),
            vec![ARM64_PROFILE_FIXED_WIDTH_SIMD, ARM64_PROFILE_CRYPTO]
        );
        let sve_crypto_word = 0x4533_EE14_u32; // FEAT_SVE_AES2 form
        let bytes = sve_crypto_word.to_le_bytes();
        let mut decoder = FarmDecoder::new(&bytes, 0x1000, DecoderOptions::NONE);
        let sve_crypto = decoder.decode();
        assert!(!sve_crypto.is_invalid());
        assert_eq!(
            architecture_profiles_for_instruction(&sve_crypto),
            vec![ARM64_PROFILE_CRYPTO, ARM64_PROFILE_SVE]
        );
    }

    #[test]
    fn architecture_profile_membership_preserves_alias_specific_admission() {
        let scalar_udiv = decode(0x1AC0_0800); // UDIV W0, W0, W0
        let sve_udiv = decode(0x0495_0000); // UDIV Z0.S, P0/M, Z0.S, Z0.S
        assert_eq!(
            scalar_udiv.instruction().mnemonic(),
            sve_udiv.instruction().mnemonic()
        );
        assert_eq!(
            architecture_profiles_for_instruction(scalar_udiv.instruction()),
            vec![ARM64_PROFILE_BASE]
        );
        assert_eq!(
            architecture_profiles_for_instruction(sve_udiv.instruction()),
            vec![ARM64_PROFILE_SVE]
        );
        assert!(sem_index(scalar_udiv.instruction()).is_some());
        assert!(sem_index(sve_udiv.instruction()).is_some());
        assert!(crate::arm64::scalable::program_for(sve_udiv.instruction()).is_some());

        let fp16 = decode(0x1EED_2AF8); // FADD H24, H23, H13
        assert_eq!(
            architecture_profiles_for_instruction(fp16.instruction()),
            vec![ARM64_PROFILE_FIXED_WIDTH_SIMD, ARM64_PROFILE_FP16]
        );
        assert!(sem_index(fp16.instruction()).is_some());
    }

    #[test]
    fn architecture_profile_catalog_queries_reject_unknown_ids() {
        let unknown = ArchitectureProfileId::new(u16::MAX);
        assert!(decoder_code_catalog_for_profile(unknown).is_none());
        assert!(decoder_form_catalog_for_profile(unknown).is_none());

        let base = decoder_code_catalog_for_profile(ARM64_PROFILE_BASE)
            .expect("declared profile is queryable");
        assert!(!base.is_empty());
        assert!(base
            .iter()
            .all(|entry| entry.profiles.binary_search(&ARM64_PROFILE_BASE).is_ok()));

        let sve = decoder_form_catalog_for_profile(ARM64_PROFILE_SVE)
            .expect("declared profile is queryable")
            .expect("checked-in form corpus");
        assert!(!sve.is_empty());
        assert!(sve
            .iter()
            .all(|entry| entry.profiles.binary_search(&ARM64_PROFILE_SVE).is_ok()));
    }

    #[test]
    fn floating_immediates_preserve_exact_nonzero_element_bits() {
        for (word, expected_bits, expected_value) in [
            (0x1EE0_9000, 16, 0x4100),                // FMOV H0, #2.5
            (0x1E24_B000, 32, 0x4128_0000),           // FMOV S0, #10.5
            (0x1E66_700B, 64, 0x4033_0000_0000_0000), // FMOV D11, #19.0
            (0x4F03_F6C0, 32, 0x3fb0_0000),           // FMOV V0.4S, #1.375
        ] {
            let insn = decode(word);
            let OperandView::Immediate(immediate) = insn.operand(1) else {
                panic!("FMOV immediate form must expose an exact bitvector")
            };
            assert_eq!(immediate.bits(), expected_bits);
            assert_eq!(immediate.try_u64(), Ok(expected_value));
            assert!(!immediate.is_zero());
        }
    }

    #[test]
    fn vector_integer_immediates_use_element_or_control_widths() {
        let movi = decode(0x4F02_249E); // MOVI V30.4S, #0x44, LSL #8
        let OperandView::Immediate(value) = movi.operand(1) else {
            panic!("MOVI must expose its normalized element immediate")
        };
        assert_eq!(value.bits(), 32);
        assert_eq!(value.try_u64(), Ok(0x4400));

        let ext = decode(0x6E08_0B29); // EXT V9.16B, V25.16B, V8.16B, #1
        let OperandView::Immediate(value) = ext.operand(3) else {
            panic!("EXT must expose its byte-index control")
        };
        assert_eq!(value.bits(), 4);
        assert_eq!(value.try_u64(), Ok(1));

        let xar = decode(0xCE8F_CBA8); // XAR V8.2D,V29.2D,V15.2D,#50
        let OperandView::Immediate(value) = xar.operand(3) else {
            panic!("XAR must expose its six-bit rotation control")
        };
        assert_eq!(value.bits(), 6);
        assert_eq!(value.try_u64(), Ok(50));

        for insn in [&movi, &ext, &xar] {
            let index = sem_index(insn.instruction()).expect("modeled vector instruction");
            let entry = &crate::arm64::ARM64_SEMANTICS[usize::from(index.get())];
            crate::arm64::programs::program_for(entry.mnemonic)
                .expect("vector instruction has a shadow program")
                .verify_for_insn(insn, entry)
                .expect("normalized immediate verifies concretely");
        }

        let scalar = decode(0x9100_0420); // ADD X0, X1, #1
        let OperandView::Immediate(value) = scalar.operand(2) else {
            panic!("scalar ADD must expose its immediate")
        };
        assert_eq!(value.bits(), 64);
        assert_eq!(value.try_u64(), Ok(1));
    }

    #[test]
    fn scalable_forms_resolve_to_exact_definitions_with_shared_mnemonics() {
        let sve_word = 0x0495_0000_u32; // UDIV Z0.S, P0/M, Z0.S, Z0.S
        let bytes = sve_word.to_le_bytes();
        let mut decoder = FarmDecoder::new(&bytes, 0x1000, DecoderOptions::NONE);
        let sve = decoder.decode();
        assert_eq!(sve.mnemonic(), Mnemonic::Udiv);
        assert!(decoder_profile_supported(&sve));
        assert!(sem_index(&sve).is_some());
        assert!(crate::arm64::scalable::program_for(&sve).is_some());

        let scalar_word = 0x1AC0_0800_u32; // UDIV W0, W0, W0
        let bytes = scalar_word.to_le_bytes();
        let mut decoder = FarmDecoder::new(&bytes, 0x1000, DecoderOptions::NONE);
        let scalar = decoder.decode();
        assert!(decoder_profile_supported(&scalar));
        assert!(sem_index(&scalar).is_some());

        // SVE/SVE2 table lookups share the base TBL/TBX mnemonics with NEON.
        // Their routes must retain scalable operands and storage.
        for (word, expected_mnemonic) in [
            (0x0522_3020_u32, Mnemonic::Tbl), // TBL Z0.B, {Z1.B}, Z2.B
            (0x0522_2c20_u32, Mnemonic::Tbx), // TBX Z0.B, Z1.B, Z2.B
        ] {
            let bytes = word.to_le_bytes();
            let mut decoder = FarmDecoder::new(&bytes, 0x1000, DecoderOptions::NONE);
            let instruction = decoder.decode();
            assert_eq!(instruction.mnemonic(), expected_mnemonic, "{word:08x}");
            assert!(decoder_profile_supported(&instruction), "{word:08x}");
            assert!(sem_index(&instruction).is_some(), "{word:08x}");
            let program =
                crate::arm64::scalable::program_for(&instruction).expect("exact scalable route");
            let view = FarmInsn::try_from(instruction).unwrap();
            let entry =
                &crate::arm64::ARM64_SEMANTICS[usize::from(sem_index(&instruction).unwrap().get())];
            program.verify_for_insn(&view, entry).unwrap();
        }

        // These SVE/SVE2 spellings share the new fixed-width saturating
        // multiply mnemonics. Their concrete routes must verify independently of the AdvSIMD programs.
        for (word, expected_mnemonic) in [
            (0x0462_7020_u32, "SQDMULH"),  // SQDMULH Z0.H, Z1.H, Z2.H
            (0x04a5_7483_u32, "SQRDMULH"), // SQRDMULH Z3.S, Z4.S, Z5.S
            (0x4448_70e6_u32, "SQRDMLAH"), // SQRDMLAH Z6.H, Z7.H, Z8.H
            (0x448b_7549_u32, "SQRDMLSH"), // SQRDMLSH Z9.S, Z10.S, Z11.S
        ] {
            let bytes = word.to_le_bytes();
            let mut decoder = FarmDecoder::new(&bytes, 0x1000, DecoderOptions::NONE);
            let instruction = decoder.decode();
            assert_eq!(
                instruction.mnemonic().name().to_uppercase(),
                expected_mnemonic,
                "{word:08x}"
            );
            assert!(decoder_profile_supported(&instruction), "{word:08x}");
            assert!(sem_index(&instruction).is_some(), "{word:08x}");
            let program =
                crate::arm64::scalable::program_for(&instruction).expect("exact scalable route");
            let view = FarmInsn::try_from(instruction).unwrap();
            let entry =
                &crate::arm64::ARM64_SEMANTICS[usize::from(sem_index(&instruction).unwrap().get())];
            program.verify_for_insn(&view, entry).unwrap();
        }

        // SME2's destructive multi-vector spelling also shares SQDMULH.
        let sme2_word = 0xc164_a400_u32; // SQDMULH {Z0.H-Z1.H}, same, Z4.H
        let bytes = sme2_word.to_le_bytes();
        let mut decoder = FarmDecoder::new(&bytes, 0x1000, DecoderOptions::NONE);
        let sme2 = decoder.decode();
        assert_eq!(sme2.mnemonic().name().to_uppercase(), "SQDMULH");
        assert!(decoder_profile_supported(&sme2));
        assert!(sem_index(&sme2).is_some());
        assert!(crate::arm64::scalable::program_for(&sme2).is_some());

        let corpus = decoder_form_catalog().expect("checked-in form corpus");
        let rejected = corpus
            .iter()
            .find(|form| form.representative_word == sve_word)
            .expect("SVE representative remains visible as rejected evidence");
        assert!(rejected.semantic_index.is_some());
        assert_eq!(rejected.unsupported_reason, None);
    }

    #[test]
    fn optional_fixed_width_profiles_preserve_identity_when_admitted() {
        for (word, expected_profile, expected_reason) in [
            (
                0x1EED_2AF8_u32, // FADD H24,H23,H13
                DecodedFormProfile::Fp16Arithmetic,
                "fp16_arithmetic_profile_unsupported",
            ),
            (
                0x1E63_4041_u32, // BFCVT H1,S2
                DecodedFormProfile::BFloat16,
                "bf16_profile_unsupported",
            ),
            (
                0x4E80_FC00_u32, // FDOT V0.4S,V0.8H,V0.8H (FP16->FP32)
                DecodedFormProfile::DotProduct,
                "dot_product_profile_unsupported",
            ),
            (
                0x6E47_E437_u32, // FCADD V23.8H,V1.8H,V7.8H,#90
                DecodedFormProfile::Complex,
                "complex_profile_unsupported",
            ),
            (
                0x0E00_F43E_u32, // FP8 FCVTN V30.8B,V1.4S,V0.4S
                DecodedFormProfile::Fp8,
                "fp8_profile_unsupported",
            ),
        ] {
            let instruction = decode(word);
            let profile = classify_decoded_form(instruction.instruction());
            assert_eq!(profile, expected_profile, "{word:08x}");
            assert_eq!(
                profile.boundary_reason().map(|reason| reason.stable_name()),
                Some(expected_reason),
                "{word:08x}"
            );
            assert!(
                decoder_profile_supported(instruction.instruction()),
                "{word:08x}"
            );
            assert!(sem_index(instruction.instruction()).is_some(), "{word:08x}");
        }

        // Scalar FCVT shares one mnemonic and semantic row across H/S/D. H/S/D
        // forms retain their architecture profile while sharing a semantic row.
        for word in [
            0x1E23_C000_u32, // FCVT H0,S0
            0x1E63_C000_u32, // FCVT H0,D0
            0x1EE2_4000_u32, // FCVT S0,H0
            0x1EE2_C000_u32, // FCVT D0,H0
        ] {
            let instruction = decode(word);
            assert_eq!(
                classify_decoded_form(instruction.instruction()),
                DecodedFormProfile::Fp16Arithmetic,
                "{word:08x}"
            );
            assert!(
                decoder_profile_supported(instruction.instruction()),
                "{word:08x}"
            );
            assert!(sem_index(instruction.instruction()).is_some(), "{word:08x}");
        }
        for word in [
            0x1E62_4000_u32, // FCVT S0,D0
            0x1E22_C000_u32, // FCVT D0,S0
        ] {
            let instruction = decode(word);
            assert_eq!(
                classify_decoded_form(instruction.instruction()),
                DecodedFormProfile::FixedWidth,
                "{word:08x}"
            );
            assert!(
                decoder_profile_supported(instruction.instruction()),
                "{word:08x}"
            );
            assert!(sem_index(instruction.instruction()).is_some(), "{word:08x}");
        }

        // Half lanes used only as an input/output representation conversion
        // remain in the admitted fixed-width tranche.
        for word in [
            0x0E21_7841_u32, // FCVTL V1.4S,V2.4H
            0x4E21_7841_u32, // FCVTL2 V1.4S,V2.8H
            0x0E21_6841_u32, // FCVTN V1.4H,V2.4S
            0x4E21_6841_u32, // FCVTN2 V1.8H,V2.4S
        ] {
            let instruction = decode(word);
            assert_eq!(
                classify_decoded_form(instruction.instruction()),
                DecodedFormProfile::FixedWidth,
                "{word:08x}"
            );
            assert!(
                decoder_profile_supported(instruction.instruction()),
                "{word:08x}"
            );
            assert!(sem_index(instruction.instruction()).is_some(), "{word:08x}");
        }
    }

    #[test]
    fn indexed_scalar_arrangements_expose_lane_without_becoming_vector_shapes() {
        use farm64::VectorArrangement as VA;

        for (word, expected_shape, expected_lane) in [
            (0x0F72_A020, (32, 4), (16, 3)), // SMULL V0.4S,V1.4H,V2.H[3]
            (0x4F65_A083, (32, 4), (16, 2)), // SMULL2 V3.4S,V4.8H,V5.H[2]
            (0x2FA8_A0E6, (64, 2), (32, 1)), // UMULL V6.2D,V7.2S,V8.S[1]
            (0x6F7B_A149, (32, 4), (16, 3)), // UMULL2 V9.4S,V10.8H,V11.H[3]
        ] {
            let insn = decode(word);
            assert_eq!(insn.vector_shape(), Some(expected_shape));
            assert_eq!(insn.operand_lane(2), Some(expected_lane));
            assert!(
                decoder_profile_supported(insn.instruction()),
                "an indexed AdvSIMD operand must not inherit SVE rejection from its size-only tag"
            );
        }

        // Size-only tags remain unsuitable as a packed-vector arrangement:
        // they gain an element width only in the lane-indexed query above.
        for (arrangement, bits) in [(VA::Sb, 8), (VA::Sh, 16), (VA::Ss, 32), (VA::Sd, 64)] {
            assert_eq!(arrangement_shape(arrangement), None);
            assert_eq!(indexed_arrangement_element_bits(arrangement), Some(bits));
        }
        assert_eq!(indexed_arrangement_element_bits(VA::None), None);
        assert_eq!(indexed_arrangement_element_bits(VA::Sq), Some(128));
        let scalar = decode(0x1E22_2820); // FADD S0, S1, S2
        assert_eq!(scalar.vector_shape(), None);
        assert_eq!(scalar.operand_lane(0), None);
    }

    #[test]
    fn common_fixed_width_neon_integer_forms_decode_to_verified_programs() {
        // Advanced-SIMD integer three-same:
        // `0 Q U 01110 size 1 Rm opcode 1 Rn Rd`.
        let three_same = |q: u32, u: u32, size: u32, opcode: u32| {
            (0b0000_1110_u32 << 24)
                | (q << 30)
                | (u << 29)
                | (size << 22)
                | (1 << 21)
                | (2 << 16)
                | (opcode << 11)
                | (1 << 10)
                | (1 << 5)
        };
        // Integer two-reg-misc (`ABS`):
        // `0 Q U 01110 size 1 0000 opcode 10 Rn Rd`.
        let two_misc = |q: u32, size: u32, opcode: u32| {
            (q << 30)
                | (0b0000_1110_u32 << 24)
                | (size << 22)
                | (1 << 21)
                | (opcode << 12)
                | (0b10 << 10)
                | (1 << 5)
        };
        // Shift-by-immediate: `0 Q U 011110 immh immb opcode 1 Rn Rd`.
        let shift = |q: u32, u: u32, immh: u32, immb: u32, opcode: u32| {
            (q << 30)
                | (u << 29)
                | (0b011110 << 23)
                | (immh << 19)
                | (immb << 16)
                | (opcode << 11)
                | (1 << 10)
                | (1 << 5)
        };

        let cases = [
            // Same-width arithmetic, mixed 64/128-bit arrangements.
            (two_misc(0, 0, 0b01011), "ABS", (8, 8)),
            (three_same(1, 0, 1, 0b01100), "SMAX", (16, 8)),
            (three_same(0, 1, 1, 0b01100), "UMAX", (16, 4)),
            (three_same(1, 0, 1, 0b01101), "SMIN", (16, 8)),
            (three_same(1, 1, 1, 0b01101), "UMIN", (16, 8)),
            (three_same(1, 0, 1, 0b00001), "SQADD", (16, 8)),
            (three_same(0, 1, 1, 0b00001), "UQADD", (16, 4)),
            (three_same(1, 0, 1, 0b00101), "SQSUB", (16, 8)),
            (three_same(1, 1, 1, 0b00101), "UQSUB", (16, 8)),
            (three_same(1, 0, 1, 0b00000), "SHADD", (16, 8)),
            (three_same(0, 1, 1, 0b00000), "UHADD", (16, 4)),
            (three_same(1, 0, 1, 0b00010), "SRHADD", (16, 8)),
            (three_same(1, 1, 1, 0b00010), "URHADD", (16, 8)),
            // Right shift `#16` (immh:immb=0b0010:000) exercises the
            // element-width boundary; left insert `#0` exercises its boundary.
            (shift(1, 0, 0b0010, 0, 0b00100), "SRSHR", (16, 8)),
            (shift(0, 1, 0b0010, 0, 0b00100), "URSHR", (16, 4)),
            (shift(0, 1, 0b0010, 0, 0b01000), "SRI", (16, 4)),
            (shift(0, 1, 0b0010, 0, 0b01010), "SLI", (16, 4)),
            // Long forms: 8->16 by 3 and upper-half 32->64 by 17.
            (shift(0, 0, 0b0001, 3, 0b10100), "SSHLL", (16, 8)),
            (shift(0, 1, 0b0001, 3, 0b10100), "USHLL", (16, 8)),
            (shift(1, 0, 0b0110, 1, 0b10100), "SSHLL2", (64, 2)),
            (shift(1, 1, 0b0110, 1, 0b10100), "USHLL2", (64, 2)),
        ];

        for (word, expected_mnemonic, expected_shape) in cases {
            let insn = Farm64Decoder
                .decode(&word.to_le_bytes(), 0x1000, &context())
                .unwrap_or_else(|error| {
                    panic!("{word:08X} ({expected_mnemonic}) failed to decode: {error:?}")
                })
                .instruction;
            assert_eq!(
                insn.instruction().mnemonic().name().to_uppercase(),
                expected_mnemonic,
                "{word:08X}"
            );
            assert_eq!(
                insn.vector_shape(),
                Some(expected_shape),
                "{expected_mnemonic}"
            );
            let index = sem_index(insn.instruction()).expect("NEON family has a table row");
            let entry = &crate::arm64::ARM64_SEMANTICS[usize::from(index.get())];
            assert_eq!(entry.mnemonic, expected_mnemonic);
            crate::arm64::programs::program_for(entry.mnemonic)
                .expect("NEON family has a shadow program")
                .verify_for_insn(&insn, entry)
                .unwrap_or_else(|error| panic!("{expected_mnemonic} failed verification: {error}"));
        }

        // Scalar encodings share the same program routes. Saturating byte add
        // and D-width rounding/insertion must verify without inventing a vector
        // arrangement (ElemBits=operand width, LaneCount=1).
        let scalar_three_same = |u: u32, size: u32, opcode: u32| {
            (0b0101_1110_u32 << 24)
                | (u << 29)
                | (size << 22)
                | (1 << 21)
                | (2 << 16)
                | (opcode << 11)
                | (1 << 10)
                | (1 << 5)
        };
        let scalar_shift = |u: u32, immh: u32, immb: u32, opcode: u32| {
            (1 << 30)
                | (u << 29)
                | (0b111110 << 23)
                | (immh << 19)
                | (immb << 16)
                | (opcode << 11)
                | (1 << 10)
                | (1 << 5)
        };
        for (word, expected) in [
            (scalar_three_same(0, 0, 0b00001), "SQADD"),
            (scalar_shift(0, 0b1000, 0, 0b00100), "SRSHR"), // D, #64
            (scalar_shift(1, 0b1000, 0, 0b01000), "SRI"),   // D, #64
        ] {
            let insn = Farm64Decoder
                .decode(&word.to_le_bytes(), 0x1000, &context())
                .unwrap_or_else(|error| panic!("{word:08X} ({expected}) failed: {error:?}"))
                .instruction;
            assert_eq!(
                insn.instruction().mnemonic().name().to_uppercase(),
                expected
            );
            assert_eq!(insn.vector_shape(), None);
            let index = sem_index(insn.instruction()).expect("scalar SIMD row");
            let entry = &crate::arm64::ARM64_SEMANTICS[usize::from(index.get())];
            crate::arm64::programs::program_for(entry.mnemonic)
                .expect("scalar SIMD shadow program")
                .verify_for_insn(&insn, entry)
                .expect("scalar form verifies");
        }
    }

    #[test]
    fn immediate_helpers_reject_noncanonical_high_bits() {
        assert!(matches!(
            unsigned_immediate(0x10, 4),
            Err(OperandConversionError::Immediate(
                DecodedImmediateError::ValueOutsideWidth { bits: 4 }
            ))
        ));
        for value in [128, -129] {
            assert!(matches!(
                signed_immediate(value, 8),
                Err(OperandConversionError::Immediate(
                    DecodedImmediateError::ValueOutsideWidth { bits: 8 }
                ))
            ));
        }
        let OperandView::Immediate(minus_one) = signed_immediate(-1, 8).unwrap() else {
            unreachable!()
        };
        assert_eq!(minus_one.limbs(), &[0xff]);
        assert_eq!(minus_one.try_signed_i64(), Ok(-1));
    }

    #[test]
    fn system_register_operands_preserve_known_and_unknown_selector_identity() {
        for (word, operand, expected) in [
            (0xD53B_4200, 1, 0xDA10), // MRS X0, NZCV
            (0xD539_533E, 1, 0xCA99), // MRS X30, unknown S<...>
            (0xD51B_192B, 0, 0xD8C9), // MSR unknown S<...>, X11
        ] {
            let insn = decode(word);
            let OperandView::SystemRegister(selector) = insn.operand(operand) else {
                panic!("system-register operand must remain explicitly typed")
            };
            assert_eq!(selector.architecture(), Architecture::ARM64);
            assert_eq!(selector.encoding_bits(), 16);
            assert_eq!(selector.encoding(), expected);
        }
    }

    #[test]
    fn pure_conditional_branch_metadata_is_exact_and_table_independent() {
        let cases = [
            (
                0x5400_0040,
                ConditionalBranchPredicate::Flags(Cond::Eq),
                0x1008,
            ), // B.eq +8
            (
                0x5400_0050,
                ConditionalBranchPredicate::Flags(Cond::Eq),
                0x1008,
            ), // BC.eq +8 (FEAT_HBC; fARM64 0.1.0 fixes its flow/target)
            (
                0xB400_0040,
                ConditionalBranchPredicate::Zero {
                    value_operand: 0,
                    taken_when_zero: true,
                },
                0x1008,
            ), // CBZ X0,+8
            (
                0xB500_0041,
                ConditionalBranchPredicate::Zero {
                    value_operand: 0,
                    taken_when_zero: false,
                },
                0x1008,
            ), // CBNZ X1,+8
            (
                0x3628_0042,
                ConditionalBranchPredicate::Bit {
                    value_operand: 0,
                    bit_operand: 1,
                    taken_when_set: false,
                },
                0x1008,
            ), // TBZ W2,#5,+8
            (
                0xB728_0043,
                ConditionalBranchPredicate::Bit {
                    value_operand: 0,
                    bit_operand: 1,
                    taken_when_set: true,
                },
                0x1008,
            ), // TBNZ X3,#37,+8
        ];

        for (word, expected_predicate, expected_taken) in cases {
            let insn = decode(word);
            assert_eq!(insn.flow_control(), FlowClass::ConditionalBranch);
            let metadata = conditional_branch_metadata(&insn.0).expect("known branch family");
            assert_eq!(metadata.predicate, expected_predicate);
            assert_eq!(metadata.taken, expected_taken);
            assert_eq!(metadata.fallthrough, 0x1004);
            assert!(
                sem_index(&insn.0).is_none(),
                "pure branch has no program row"
            );
        }

        let cbz = decode(0xB400_0040);
        assert!(matches!(
            cbz.operand(0),
            OperandView::Register(register) if register.id.cid == 0 && register.bits == 64
        ));
        let tbz = decode(0x3628_0042);
        assert!(matches!(
            tbz.operand(1),
            OperandView::Immediate(value) if value.try_u64() == Ok(5)
        ));
        let tbnz = decode(0xB728_0043);
        assert!(matches!(
            tbnz.operand(1),
            OperandView::Immediate(value) if value.try_u64() == Ok(37)
        ));
    }

    #[test]
    fn non_branch_conditions_do_not_masquerade_as_branch_metadata() {
        // CSEL X0,X1,X2,NE also has a decoded condition, but no branch metadata.
        let csel = decode(0x9A82_1020);
        assert_eq!(csel.predicate(), Some(Cond::Ne));
        assert!(conditional_branch_metadata(&csel.0).is_none());
    }

    #[test]
    fn prefetch_forms_retain_their_address_operand_and_semantic_row() {
        // Encodings are round-trip anchors from fARM64's load/store corpus.
        for (word, mnemonic, literal) in [
            (0xF981_8708, "PRFM", false),
            (0xD805_80C5, "PRFM", true),
            (0xF899_61AF, "PRFUM", false),
        ] {
            let insn = decode(word);
            assert_eq!(
                insn.instruction().mnemonic().name().to_uppercase(),
                mnemonic
            );
            assert_eq!(insn.operand_count(), 2);
            if literal {
                assert!(matches!(insn.operand(1), OperandView::Immediate(_)));
            } else {
                assert!(matches!(insn.operand(1), OperandView::Memory(_)));
            }
            let index = sem_index(insn.instruction()).expect("prefetch row is modeled");
            assert_eq!(
                crate::arm64::ARM64_SEMANTICS[usize::from(index.get())].mnemonic,
                mnemonic
            );
        }
    }

    #[test]
    fn load_literal_forms_are_absolute_pc_relative_memory_operands() {
        // Decoded at 0x1000; imm19 = 2 targets 0x1008, imm19 = -1 targets 0xffc.
        for (word, transfer_bits, address) in [
            (0x1800_0040, 32_u16, 0x1008_u64), // LDR W0, #8
            (0x5800_0040, 64, 0x1008),         // LDR X0, #8
            (0x9800_0040, 32, 0x1008),         // LDRSW X0, #8
            (0x1C00_0040, 32, 0x1008),         // LDR S0, #8
            (0x5C00_0040, 64, 0x1008),         // LDR D0, #8
            (0x9C00_0040, 128, 0x1008),        // LDR Q0, #8
            (0x58FF_FFE0, 64, 0x0FFC),         // LDR X0, #-4
        ] {
            let insn = decode(word);
            assert_eq!(insn.operand_count(), 2, "{word:08x}");
            let OperandView::Memory(memory) = insn.operand(1) else {
                panic!("{word:08x}: a load literal reads memory, not its address");
            };
            assert_eq!(memory.base, None, "{word:08x}");
            assert_eq!(memory.index, None, "{word:08x}");
            assert_eq!(memory.displacement as u64, address, "{word:08x}");
            assert_eq!(memory.size_bits, transfer_bits, "{word:08x}");
            assert_eq!(memory.writeback, Writeback::None, "{word:08x}");
            assert_eq!(memory.space, AddrSpace::Data, "{word:08x}");

            let recorder = record_lift(&insn);
            let (outputs, inputs) = crate::arm64::recorded_memory_address(&recorder);
            assert_eq!(
                inputs[1],
                ValueRef::Imm {
                    value: address,
                    bits: 64
                }
            );
            assert!(
                recorder.actions.iter().any(|action| matches!(
                    action,
                    SemanticAction::Load {
                        addr: ValueRef::Temp(prepared),
                        request,
                        ..
                    } if *prepared == outputs[0] && request.data_width_bits == transfer_bits
                )),
                "{word:08x} must load {transfer_bits} bits from {address:#x}"
            );
        }
    }

    #[test]
    fn register_form_aliases_run_on_their_base_rows_with_rm_modifiers() {
        enum Modifier {
            Shift(RegisterShiftKind, u32),
            Extend(RegisterExtendKind, u32),
        }
        use Modifier::{Extend, Shift};
        use RegisterExtendKind as E;
        use RegisterShiftKind as S;
        // (word, alias, base row, index of the restored zero register, Rm modifier)
        for (word, alias, base, zero, modifier) in [
            (0xCB01_13E0, "neg", "SUB", 1, Shift(S::Lsl, 4)), // NEG X0, X1, LSL #4
            (0x4B41_0FE0, "neg", "SUB", 1, Shift(S::Lsr, 3)), // NEG W0, W1, LSR #3
            (0x6B81_0FE0, "negs", "SUBS", 1, Shift(S::Asr, 3)), // NEGS W0, W1, ASR #3
            (0x2AA1_0BE0, "mvn", "ORN", 1, Shift(S::Asr, 2)), // MVN W0, W1, ASR #2
            (0xEB02_303F, "cmp", "SUBS", 0, Shift(S::Lsl, 12)), // CMP X1, X2, LSL #12
            (0x2B02_0C3F, "cmn", "ADDS", 0, Shift(S::Lsl, 3)), // CMN W1, W2, LSL #3
            (0xEAC2_143F, "tst", "ANDS", 0, Shift(S::Ror, 5)), // TST X1, X2, ROR #5
            (0xEB22_483F, "cmp", "SUBS", 0, Extend(E::Uxtw, 2)), // CMP X1, W2, UXTW #2
            (0xAB22_AC3F, "cmn", "ADDS", 0, Extend(E::Sxth, 3)), // CMN X1, W2, SXTH #3
            (0xEB22_C3FF, "cmp", "SUBS", 0, Extend(E::Sxtw, 0)), // CMP SP, W2, SXTW
            (0x6B22_07FF, "cmp", "SUBS", 0, Extend(E::Uxtb, 1)), // CMP WSP, W2, UXTB #1
        ] {
            let insn = decode(word);
            assert_eq!(insn.instruction().mnemonic().name(), alias, "{word:08x}");
            let index = sem_index(insn.instruction()).expect("alias form is modeled");
            assert_eq!(
                ARM64_SEMANTICS[usize::from(index.get())].mnemonic,
                base,
                "{word:08x}"
            );
            assert_eq!(insn.operand_count(), 3, "{word:08x}");
            let OperandView::Register(restored) = insn.operand(zero) else {
                panic!("{word:08x}: the omitted operand is a register");
            };
            assert_eq!(restored.id.cid, regmap::XZR, "{word:08x}");
            let OperandView::Register(rm) = insn.operand(2) else {
                panic!("{word:08x}: Rm is a register");
            };
            assert_eq!(
                rm.id.cid,
                if alias.starts_with('c') || alias == "tst" {
                    2
                } else {
                    1
                }
            );
            match modifier {
                Shift(kind, amount) => {
                    assert_eq!(
                        insn.operand_register_shift(2),
                        Some(RegisterShift::new(kind, amount)),
                        "{word:08x}"
                    );
                    assert_eq!(insn.operand_register_extension(2), None, "{word:08x}");
                }
                Extend(kind, amount) => assert_eq!(
                    insn.operand_register_extension(2),
                    Some(RegisterExtend::new(kind, amount)),
                    "{word:08x}"
                ),
            }
            for operand in 0..2 {
                assert_eq!(insn.operand_register_shift(operand), None, "{word:08x}");
                assert_eq!(insn.operand_register_extension(operand), None, "{word:08x}");
            }
            assert!(!record_lift(&insn).actions.is_empty(), "{word:08x}");
        }
        let cmp_sp = decode(0xEB22_C3FF);
        assert!(matches!(
            cmp_sp.operand(1),
            OperandView::Register(sp) if sp.id.cid == regmap::SP && sp.bits == 64
        ));

        // Immediate and vector forms that share these mnemonics keep their rows.
        for (word, row) in [
            (0xF100_103F, "CMP"), // CMP X1, #4
            (0x6EA0_B820, "NEG"), // NEG V0.4S, V1.4S
        ] {
            let insn = decode(word);
            let index = sem_index(insn.instruction()).expect("form is modeled");
            assert_eq!(ARM64_SEMANTICS[usize::from(index.get())].mnemonic, row);
            assert_eq!(insn.operand_count(), 2, "{word:08x}");
        }
    }

    #[test]
    fn cinv_runs_csinv_under_the_inverted_alias_condition() {
        let insn = decode(0xDA81_1020); // CINV X0, X1, EQ == CSINV X0, X1, X1, NE
        assert_eq!(insn.instruction().mnemonic().name(), "cinv");
        let index = sem_index(insn.instruction()).expect("CINV is modeled");
        assert_eq!(ARM64_SEMANTICS[usize::from(index.get())].mnemonic, "CSINV");
        assert_eq!(insn.predicate(), Some(Cond::Ne));
        assert_eq!(insn.operand(3), OperandView::Condition(Cond::Ne));
        assert!(matches!(insn.operand(2), OperandView::Register(r) if r.id.cid == 1));
    }
}
