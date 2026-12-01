//! A **data-driven decoder** for fully-custom, fixed-width ISAs — the Rust-free
//! decode path from the micro-op proposal (§9). A [`DecodeTable`] is a list of
//! bit-pattern [`DecodeRule`]s; each names the semantic-table index and a set of
//! [`FieldSpec`]s that slice bits out of the instruction word into an
//! [`OperandView`]. [`TableDecoder`] interprets it, producing a [`TableInsn`] that
//! implements [`InsnView`]/[`DecodedInsn`] — so decode *and* semantics are data
//! and a custom ISA ships `manifest + decode + programs` with **zero Rust**.
//!
//! Variable-length / prefix-heavy ISAs (x86) keep their battle-tested Rust bridge
//! (iced/farm64); this is for regular fixed-width encodings (most RISCs, DSPs, and
//! toy/教学 ISAs).

use crate::cond::Cond;
use crate::decoder::{
    DecodeContext, DecodeOutcome, DecodedInsn, Decoder, FlowClass, InsnView, NoDecodeState,
};
use crate::operand::{DecodedImmediate, DecodedImmediateError, OperandView};
use crate::register::RegisterDesc;
use crate::{DecoderFailure, DecoderFailureKind};

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// A whole custom ISA's decode description.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct DecodeTable {
    /// Match rules, tried in order; first `(word & mask) == match_` wins.
    pub rules: &'static [DecodeRule],
    /// Architecture byte stamped onto decoded register banks.
    pub arch: u8,
    /// Fixed instruction length in bytes (little-endian word).
    pub insn_bytes: u8,
}

/// One encoding pattern → mnemonic + operand extraction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct DecodeRule {
    pub mask: u32,
    pub match_: u32,
    /// Dense index into the [`SemEntry`](crate::SemEntry) table (the "mnemonic").
    pub mnemonic: u16,
    /// The instruction's dominant operand width.
    pub width: u16,
    pub fields: &'static [FieldSpec],
    pub flow: FlowClass,
    /// A per-instruction condition (`B.cond`), or `None`.
    pub predicate: Option<Cond>,
}

/// One operand: a `[hi:lo]` bit-slice interpreted as a register/immediate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FieldSpec {
    pub hi: u8,
    pub lo: u8,
    pub kind: FieldKind,
}

/// How a bit-field becomes an [`OperandView`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum FieldKind {
    /// Register number `base_cid + field` in the table's bank, `bits` wide.
    Reg { base_cid: u32, bits: u16 },
    /// Immediate: sign-extended from the field width if `signed`, then `<< scale`.
    Imm { signed: bool, scale: u16, bits: u16 },
    /// A fixed implicit register operand.
    FixedReg(RegisterDesc),
}

/// A decoded instruction backed by a matched [`DecodeRule`] and the raw word.
#[derive(Clone, Debug)]
pub struct TableInsn {
    rule: &'static DecodeRule,
    address: u64,
    len: usize,
    operands: Vec<OperandView>,
}

impl TableInsn {
    /// The dense mnemonic index (== the semantic-table row).
    pub fn mnemonic_index(&self) -> u16 {
        self.rule.mnemonic
    }
}

fn field_raw(word: u32, hi: u8, lo: u8) -> (u32, u32) {
    let width = (hi - lo + 1) as u32;
    let mask = if width >= 32 {
        u32::MAX
    } else {
        (1u32 << width) - 1
    };
    ((word >> lo) & mask, width)
}

fn decoded_immediate(
    raw: u32,
    field_width: u32,
    signed: bool,
    scale: u16,
    bits: u16,
) -> Result<DecodedImmediate, DecodedImmediateError> {
    if !(DecodedImmediate::MIN_BITS..=DecodedImmediate::MAX_BITS).contains(&bits) {
        return Err(DecodedImmediateError::WidthOutOfRange { bits });
    }
    if u32::from(scale).saturating_add(field_width) > u32::from(bits) {
        return Err(DecodedImmediateError::ValueOutsideWidth { bits });
    }

    let count = usize::from(bits).div_ceil(64);
    let negative = signed && raw & (1_u32 << (field_width - 1)) != 0;
    let mut unscaled = vec![if negative { u64::MAX } else { 0 }; count];
    let field_mask = if field_width == 32 {
        u64::from(u32::MAX)
    } else {
        (1_u64 << field_width) - 1
    };
    unscaled[0] = (unscaled[0] & !field_mask) | (u64::from(raw) & field_mask);

    let word_shift = usize::from(scale / 64);
    let bit_shift = u32::from(scale % 64);
    let mut shifted = vec![0_u64; count];
    for destination in (word_shift..count).rev() {
        let source = destination - word_shift;
        shifted[destination] = unscaled[source] << bit_shift;
        if bit_shift != 0 && source != 0 {
            shifted[destination] |= unscaled[source - 1] >> (64 - bit_shift);
        }
    }
    if !bits.is_multiple_of(64) {
        shifted[count - 1] &= (1_u64 << (bits % 64)) - 1;
    }
    DecodedImmediate::try_from_limbs(bits, &shifted)
}

fn decode_operand(
    word: u32,
    field: FieldSpec,
    arch: u8,
) -> Result<OperandView, DecodedImmediateError> {
    let (raw, field_width) = field_raw(word, field.hi, field.lo);
    match field.kind {
        FieldKind::Reg { base_cid, bits } => Ok(OperandView::Register(RegisterDesc::physical(
            base_cid + raw,
            arch,
            bits,
        ))),
        FieldKind::Imm {
            signed,
            scale,
            bits,
        } => decoded_immediate(raw, field_width, signed, scale, bits).map(OperandView::Immediate),
        FieldKind::FixedReg(desc) => Ok(OperandView::Register(desc)),
    }
}

fn decode_operands(
    word: u32,
    fields: &[FieldSpec],
    arch: u8,
) -> Result<Vec<OperandView>, DecodedImmediateError> {
    fields
        .iter()
        .copied()
        .map(|field| decode_operand(word, field, arch))
        .collect()
}

impl InsnView for TableInsn {
    fn operand_count(&self) -> usize {
        self.operands.len()
    }
    fn operand(&self, i: usize) -> OperandView {
        self.operands[i].clone()
    }
    fn operand_width(&self) -> u16 {
        self.rule.width
    }
    fn flow_control(&self) -> FlowClass {
        self.rule.flow
    }
    fn byte_len(&self) -> usize {
        self.len
    }
    fn address(&self) -> u64 {
        self.address
    }
    fn next_address(&self) -> u64 {
        self.address.wrapping_add(self.len as u64)
    }
    fn predicate(&self) -> Option<Cond> {
        self.rule.predicate
    }
}

impl DecodedInsn for TableInsn {
    type Mnemonic = u16;
    fn mnemonic(&self) -> u16 {
        self.rule.mnemonic
    }
}

/// A decoder that interprets a [`DecodeTable`]. `'static` because rules are
/// borrowed for the lifetime of the decoded instruction.
pub struct TableDecoder {
    pub table: &'static DecodeTable,
}

impl TableDecoder {
    pub fn new(table: &'static DecodeTable) -> Self {
        TableDecoder { table }
    }
}

impl Decoder for TableDecoder {
    type Insn = TableInsn;
    type State = NoDecodeState;

    fn decode(
        &self,
        bytes: &[u8],
        address: u64,
        _context: &DecodeContext<Self::State>,
    ) -> Result<DecodeOutcome<TableInsn, Self::State>, DecoderFailure> {
        let len = self.table.insn_bytes as usize;
        if len == 0 || len > 4 {
            return Err(DecoderFailure::new(
                DecoderFailureKind::AdapterFailure,
                address,
                bytes.len(),
            )
            .with_detail("fixed-width decode table has an invalid instruction width"));
        }
        if bytes.len() < len {
            return Err(DecoderFailure::new(
                DecoderFailureKind::TruncatedInput,
                address,
                bytes.len(),
            ));
        }
        let mut word = 0u32;
        for (i, &b) in bytes[..len].iter().enumerate() {
            word |= (b as u32) << (8 * i);
        }
        let rule = self
            .table
            .rules
            .iter()
            .find(|r| word & r.mask == r.match_)
            .ok_or_else(|| {
                DecoderFailure::new(DecoderFailureKind::InvalidEncoding, address, bytes.len())
            })?;
        let operands = decode_operands(word, rule.fields, self.table.arch).map_err(|error| {
            DecoderFailure::new(DecoderFailureKind::AdapterFailure, address, len).with_detail(
                format!("decode table produced an invalid immediate: {error}"),
            )
        })?;
        Ok(DecodeOutcome::unchanged(TableInsn {
            rule,
            address,
            len,
            operands,
        }))
    }
}

/// The owned, **deserializable** mirror of a [`DecodeTable`] — the RON/JSON load
/// path for a fully-custom ISA. The `&'static` slice types can't `Deserialize`
/// (they'd have to borrow from the input), so the owned form uses `Vec`s and
/// [`owned::OwnedDecodeTable::leak`] validates and promotes them to `&'static` for
/// the interpreter, exactly as the base design notes for `SemEntry`. Load once at
/// startup.
#[cfg(feature = "serde")]
pub mod owned {
    use super::{decode_operands, DecodeRule, DecodeTable, FieldKind, FieldSpec};
    use crate::cond::Cond;
    use crate::decoder::{
        DecodeContext, DecodeOutcome, DecodedInsn, Decoder, FlowClass, InsnView, NoDecodeState,
    };
    use crate::limits::{LimitExceeded, ResourceKind, ResourceLimits};
    use crate::operand::OperandView;
    use crate::{DecoderFailure, DecoderFailureKind};
    use serde::{Deserialize, Serialize};
    use std::collections::HashMap;
    use std::fmt;
    use std::sync::Arc;

    #[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
    pub struct OwnedRule {
        pub mask: u32,
        pub match_: u32,
        pub mnemonic: u16,
        pub width: u16,
        pub fields: Vec<FieldSpec>,
        pub flow: FlowClass,
        #[serde(default)]
        pub predicate: Option<Cond>,
    }

    #[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
    pub struct OwnedDecodeTable {
        pub rules: Vec<OwnedRule>,
        pub arch: u8,
        pub insn_bytes: u8,
    }

    /// Why an untrusted owned decode table was rejected.
    ///
    /// Validation happens when an [`OwnedTableDecoder`] is constructed, before
    /// any instruction can be decoded or any semantic emitter can be invoked.
    #[derive(Clone, Debug, PartialEq, Eq)]
    #[non_exhaustive]
    pub enum DecodeTableValidationError {
        LimitExceeded(LimitExceeded),
        InvalidInstructionBytes {
            actual: u8,
        },
        MatchOutsideMask {
            rule: usize,
        },
        ShadowedRule {
            rule: usize,
            by: usize,
        },
        ZeroInstructionWidth {
            rule: usize,
        },
        InvalidFieldRange {
            rule: usize,
            field: usize,
            hi: u8,
            lo: u8,
        },
        FieldOutsideInstruction {
            rule: usize,
            field: usize,
            hi: u8,
            instruction_bits: u16,
        },
        ZeroResultWidth {
            rule: usize,
            field: usize,
        },
        RegisterIdOverflow {
            rule: usize,
            field: usize,
            base_cid: u32,
            maximum_field: u32,
        },
        InvalidImmediateScale {
            rule: usize,
            field: usize,
            scale: u16,
        },
        InvalidImmediateResultWidth {
            rule: usize,
            field: usize,
            bits: u16,
        },
        ImmediateEncodingTooWide {
            rule: usize,
            field: usize,
            encoded_bits: u8,
            scale: u16,
            result_bits: u16,
        },
    }

    impl fmt::Display for DecodeTableValidationError {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            match self {
                Self::LimitExceeded(error) => write!(formatter, "{error}"),
                Self::InvalidInstructionBytes { actual } => write!(
                    formatter,
                    "fixed-width decode tables require 1..=4 instruction bytes, got {actual}"
                ),
                Self::MatchOutsideMask { rule } => write!(
                    formatter,
                    "decode rule {rule} has set match bits outside its mask"
                ),
                Self::ShadowedRule { rule, by } => write!(
                    formatter,
                    "decode rule {rule} is unreachable because earlier rule {by} matches every one of its encodings"
                ),
                Self::ZeroInstructionWidth { rule } => {
                    write!(formatter, "decode rule {rule} declares zero operand width")
                }
                Self::InvalidFieldRange {
                    rule,
                    field,
                    hi,
                    lo,
                } => write!(
                    formatter,
                    "decode rule {rule} field {field} has invalid bit range [{hi}:{lo}]"
                ),
                Self::FieldOutsideInstruction {
                    rule,
                    field,
                    hi,
                    instruction_bits,
                } => write!(
                    formatter,
                    "decode rule {rule} field {field} ends at bit {hi}, outside its {instruction_bits}-bit instruction"
                ),
                Self::ZeroResultWidth { rule, field } => write!(
                    formatter,
                    "decode rule {rule} field {field} declares a zero-width register or immediate"
                ),
                Self::RegisterIdOverflow {
                    rule,
                    field,
                    base_cid,
                    maximum_field,
                } => write!(
                    formatter,
                    "decode rule {rule} field {field} can overflow register ID {base_cid} + {maximum_field}"
                ),
                Self::InvalidImmediateScale {
                    rule,
                    field,
                    scale,
                } => write!(
                    formatter,
                    "decode rule {rule} field {field} has shift scale {scale}; the table decoder supports at most 511"
                ),
                Self::InvalidImmediateResultWidth { rule, field, bits } => write!(
                    formatter,
                    "decode rule {rule} field {field} has immediate result width {bits}; expected 1..=512"
                ),
                Self::ImmediateEncodingTooWide {
                    rule,
                    field,
                    encoded_bits,
                    scale,
                    result_bits,
                } => write!(
                    formatter,
                    "decode rule {rule} field {field} needs {encoded_bits} encoded bits shifted by {scale}, which does not fit its {result_bits}-bit representation"
                ),
            }
        }
    }

    impl std::error::Error for DecodeTableValidationError {}

    impl From<LimitExceeded> for DecodeTableValidationError {
        fn from(error: LimitExceeded) -> Self {
            Self::LimitExceeded(error)
        }
    }

    impl OwnedDecodeTable {
        /// Validate shape, resource usage, and first-match reachability.
        pub fn validate_with_limits(
            &self,
            limits: &ResourceLimits,
        ) -> Result<(), DecodeTableValidationError> {
            if !(1..=4).contains(&self.insn_bytes) {
                return Err(DecodeTableValidationError::InvalidInstructionBytes {
                    actual: self.insn_bytes,
                });
            }
            limits.check(ResourceKind::DecodeRows, self.rules.len() as u64)?;
            limits.check(ResourceKind::InstructionBytes, u64::from(self.insn_bytes))?;

            let instruction_bits = u16::from(self.insn_bytes) * 8;
            let mut total_fields = 0_u64;
            let mut exact_rules = HashMap::new();
            let mut catch_all = None;
            for (rule_index, rule) in self.rules.iter().enumerate() {
                if rule.match_ & !rule.mask != 0 {
                    return Err(DecodeTableValidationError::MatchOutsideMask { rule: rule_index });
                }
                if rule.width == 0 {
                    return Err(DecodeTableValidationError::ZeroInstructionWidth {
                        rule: rule_index,
                    });
                }
                limits.check(ResourceKind::InstructionOperands, rule.fields.len() as u64)?;
                total_fields = total_fields.saturating_add(rule.fields.len() as u64);
                limits.check(ResourceKind::DecodeFields, total_fields)?;

                for (field_index, field) in rule.fields.iter().enumerate() {
                    if field.hi < field.lo {
                        return Err(DecodeTableValidationError::InvalidFieldRange {
                            rule: rule_index,
                            field: field_index,
                            hi: field.hi,
                            lo: field.lo,
                        });
                    }
                    if u16::from(field.hi) >= instruction_bits {
                        return Err(DecodeTableValidationError::FieldOutsideInstruction {
                            rule: rule_index,
                            field: field_index,
                            hi: field.hi,
                            instruction_bits,
                        });
                    }
                    match field.kind {
                        FieldKind::Reg { bits: 0, .. }
                        | FieldKind::Imm { bits: 0, .. }
                        | FieldKind::FixedReg(crate::RegisterDesc { bits: 0, .. }) => {
                            return Err(DecodeTableValidationError::ZeroResultWidth {
                                rule: rule_index,
                                field: field_index,
                            });
                        }
                        FieldKind::Imm { bits, .. } if bits > crate::DecodedImmediate::MAX_BITS => {
                            return Err(DecodeTableValidationError::InvalidImmediateResultWidth {
                                rule: rule_index,
                                field: field_index,
                                bits,
                            });
                        }
                        FieldKind::Imm { scale, .. }
                            if scale >= crate::DecodedImmediate::MAX_BITS =>
                        {
                            return Err(DecodeTableValidationError::InvalidImmediateScale {
                                rule: rule_index,
                                field: field_index,
                                scale,
                            });
                        }
                        FieldKind::Imm { scale, bits, .. } => {
                            let encoded_bits = field.hi - field.lo + 1;
                            let shifted_bits = u16::from(encoded_bits).saturating_add(scale);
                            if shifted_bits > bits {
                                return Err(DecodeTableValidationError::ImmediateEncodingTooWide {
                                    rule: rule_index,
                                    field: field_index,
                                    encoded_bits,
                                    scale,
                                    result_bits: bits,
                                });
                            }
                        }
                        FieldKind::Reg { base_cid, .. } => {
                            let field_width = u32::from(field.hi - field.lo + 1);
                            let maximum_field = if field_width == 32 {
                                u32::MAX
                            } else {
                                (1_u32 << field_width) - 1
                            };
                            if base_cid.checked_add(maximum_field).is_none() {
                                return Err(DecodeTableValidationError::RegisterIdOverflow {
                                    rule: rule_index,
                                    field: field_index,
                                    base_cid,
                                    maximum_field,
                                });
                            }
                        }
                        _ => {}
                    }
                }

                // Exact duplicates and a preceding catch-all are the bounded,
                // O(n) shadow cases admitted at this untrusted-input boundary.
                // Deeper overlap/reachability analysis belongs to the generated
                // table integrity gate, where a caller can budget that work.
                if let Some(&earlier_index) = catch_all
                    .as_ref()
                    .or_else(|| exact_rules.get(&(rule.mask, rule.match_)))
                {
                    return Err(DecodeTableValidationError::ShadowedRule {
                        rule: rule_index,
                        by: earlier_index,
                    });
                }
                exact_rules.insert((rule.mask, rule.match_), rule_index);
                if rule.mask == 0 {
                    catch_all = Some(rule_index);
                }
            }
            Ok(())
        }

        pub fn validate(&self) -> Result<(), DecodeTableValidationError> {
            self.validate_with_limits(&ResourceLimits::STANDARD)
        }

        /// Promote to a `&'static DecodeTable` by leaking the owned buffers — the
        /// program lifetime is the process, so this is a one-time startup cost.
        ///
        /// New code should prefer [`OwnedTableDecoder`], which keeps the table in
        /// reference-counted owned storage and reclaims it normally.
        #[deprecated(note = "use OwnedTableDecoder for reclaimable validated storage")]
        pub fn leak(self) -> Result<&'static DecodeTable, DecodeTableValidationError> {
            self.validate()?;
            let rules: Vec<DecodeRule> = self
                .rules
                .into_iter()
                .map(|r| DecodeRule {
                    mask: r.mask,
                    match_: r.match_,
                    mnemonic: r.mnemonic,
                    width: r.width,
                    fields: Box::leak(r.fields.into_boxed_slice()),
                    flow: r.flow,
                    predicate: r.predicate,
                })
                .collect();
            let table = DecodeTable {
                rules: Box::leak(rules.into_boxed_slice()),
                arch: self.arch,
                insn_bytes: self.insn_bytes,
            };
            Ok(Box::leak(Box::new(table)))
        }
    }

    /// A decoded instruction retaining its validated table storage.
    #[derive(Clone, Debug)]
    pub struct OwnedTableInsn {
        table: Arc<OwnedDecodeTable>,
        rule_index: usize,
        address: u64,
        len: usize,
        operands: Vec<OperandView>,
    }

    impl OwnedTableInsn {
        pub fn mnemonic_index(&self) -> u16 {
            self.table.rules[self.rule_index].mnemonic
        }

        fn rule(&self) -> &OwnedRule {
            &self.table.rules[self.rule_index]
        }
    }

    impl InsnView for OwnedTableInsn {
        fn operand_count(&self) -> usize {
            self.operands.len()
        }

        fn operand(&self, index: usize) -> OperandView {
            self.operands[index].clone()
        }

        fn operand_width(&self) -> u16 {
            self.rule().width
        }

        fn flow_control(&self) -> FlowClass {
            self.rule().flow
        }

        fn byte_len(&self) -> usize {
            self.len
        }

        fn address(&self) -> u64 {
            self.address
        }

        fn next_address(&self) -> u64 {
            self.address.wrapping_add(self.len as u64)
        }

        fn predicate(&self) -> Option<Cond> {
            self.rule().predicate
        }
    }

    impl DecodedInsn for OwnedTableInsn {
        type Mnemonic = u16;

        fn mnemonic(&self) -> Self::Mnemonic {
            self.mnemonic_index()
        }
    }

    /// A reclaimable decoder for an untrusted, runtime-loaded table.
    #[derive(Clone, Debug)]
    pub struct OwnedTableDecoder {
        table: Arc<OwnedDecodeTable>,
    }

    impl OwnedTableDecoder {
        pub fn new(table: OwnedDecodeTable) -> Result<Self, DecodeTableValidationError> {
            Self::with_limits(table, &ResourceLimits::STANDARD)
        }

        pub fn with_limits(
            table: OwnedDecodeTable,
            limits: &ResourceLimits,
        ) -> Result<Self, DecodeTableValidationError> {
            table.validate_with_limits(limits)?;
            Ok(Self {
                table: Arc::new(table),
            })
        }

        pub fn owned(&self) -> &OwnedDecodeTable {
            &self.table
        }

        pub fn shares_storage_with(&self, other: &Self) -> bool {
            Arc::ptr_eq(&self.table, &other.table)
        }

        pub fn strong_count(&self) -> usize {
            Arc::strong_count(&self.table)
        }

        #[cfg(test)]
        pub(crate) fn downgrade(&self) -> std::sync::Weak<OwnedDecodeTable> {
            Arc::downgrade(&self.table)
        }
    }

    impl Decoder for OwnedTableDecoder {
        type Insn = OwnedTableInsn;
        type State = NoDecodeState;

        fn decode(
            &self,
            bytes: &[u8],
            address: u64,
            _context: &DecodeContext<Self::State>,
        ) -> Result<DecodeOutcome<Self::Insn, Self::State>, DecoderFailure> {
            let len = usize::from(self.table.insn_bytes);
            if bytes.len() < len {
                return Err(DecoderFailure::new(
                    DecoderFailureKind::TruncatedInput,
                    address,
                    bytes.len(),
                ));
            }
            let mut word = 0_u32;
            for (index, &byte) in bytes[..len].iter().enumerate() {
                word |= u32::from(byte) << (8 * index);
            }
            let rule_index = self
                .table
                .rules
                .iter()
                .position(|rule| word & rule.mask == rule.match_)
                .ok_or_else(|| {
                    DecoderFailure::new(DecoderFailureKind::InvalidEncoding, address, bytes.len())
                })?;
            let operands =
                decode_operands(word, &self.table.rules[rule_index].fields, self.table.arch)
                    .map_err(|error| {
                        DecoderFailure::new(DecoderFailureKind::AdapterFailure, address, len)
                            .with_detail(format!(
                                "decode table produced an invalid immediate: {error}"
                            ))
                    })?;
            Ok(DecodeOutcome::unchanged(OwnedTableInsn {
                table: Arc::clone(&self.table),
                rule_index,
                address,
                len,
                operands,
            }))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn context() -> DecodeContext<NoDecodeState> {
        DecodeContext::new(
            crate::CpuMode(0),
            crate::DecoderModeId(0),
            crate::EnabledFeatures::empty(),
            crate::Endian::Little,
            NoDecodeState,
        )
    }

    // A toy fixed-width ISA: 32-bit words.
    //  ADDI rd, rs, imm12:  bits[6:0]=0x13, rd=[11:7], rs=[19:15], imm=[31:20] (signed)
    static RULES: &[DecodeRule] = &[DecodeRule {
        mask: 0x0000_007f,
        match_: 0x0000_0013,
        mnemonic: 5,
        width: 32,
        fields: &[
            FieldSpec {
                hi: 11,
                lo: 7,
                kind: FieldKind::Reg {
                    base_cid: 0,
                    bits: 32,
                },
            },
            FieldSpec {
                hi: 19,
                lo: 15,
                kind: FieldKind::Reg {
                    base_cid: 0,
                    bits: 32,
                },
            },
            FieldSpec {
                hi: 31,
                lo: 20,
                kind: FieldKind::Imm {
                    signed: true,
                    scale: 0,
                    bits: 32,
                },
            },
        ],
        flow: FlowClass::Sequential,
        predicate: None,
    }];
    static TABLE: DecodeTable = DecodeTable {
        rules: RULES,
        arch: 7,
        insn_bytes: 4,
    };

    /// `ADDI x1, x2, -4` decodes to the right mnemonic, registers, and a
    /// sign-extended immediate — all from the data table, no Rust per-insn code.
    #[test]
    fn decodes_a_custom_isa_word() {
        // imm=-4 (0xFFC), rs=2, rd=1, opcode=0x13.
        let word: u32 = (0xFFCu32 << 20) | (2 << 15) | (1 << 7) | 0x13;
        let dec = TableDecoder::new(&TABLE);
        let insn = dec
            .decode(&word.to_le_bytes(), 0x8000, &context())
            .expect("decodes")
            .instruction;

        assert_eq!(insn.mnemonic(), 5);
        assert_eq!(insn.operand_count(), 3);
        assert!(
            matches!(insn.operand(0), OperandView::Register(d) if d.id.cid == 1 && d.id.arch == 7)
        );
        assert!(matches!(insn.operand(1), OperandView::Register(d) if d.id.cid == 2));
        assert!(
            matches!(insn.operand(2), OperandView::Immediate(value) if value.try_signed_i64() == Ok(-4))
        );
        assert_eq!(insn.next_address(), 0x8004);
    }

    /// An unmatched word yields a typed invalid-encoding failure.
    #[test]
    fn rejects_unknown_encoding() {
        let dec = TableDecoder::new(&TABLE);
        assert!(matches!(
            dec.decode(&0u32.to_le_bytes(), 0, &context()),
            Err(DecoderFailure {
                kind: DecoderFailureKind::InvalidEncoding,
                ..
            })
        ));
    }

    /// The full data round-trip: a `&'static` table serializes to JSON, loads
    /// back into a reclaimable owned decoder, and decodes identically — proving
    /// a custom ISA can ship its decoder as a data file.
    #[cfg(feature = "serde")]
    #[test]
    fn decode_table_serde_round_trip() {
        use super::owned::{OwnedDecodeTable, OwnedTableDecoder};

        let json = serde_json::to_string(&TABLE).unwrap();
        let owned: OwnedDecodeTable = serde_json::from_str(&json).unwrap();
        let dec = OwnedTableDecoder::new(owned).unwrap();

        let word: u32 = (0xFFCu32 << 20) | (2 << 15) | (1 << 7) | 0x13;
        let insn = dec
            .decode(&word.to_le_bytes(), 0x8000, &context())
            .expect("decodes")
            .instruction;
        assert_eq!(insn.mnemonic(), 5);
        assert!(
            matches!(insn.operand(2), OperandView::Immediate(value) if value.try_signed_i64() == Ok(-4))
        );
    }

    #[test]
    fn static_table_decodes_signed_80_and_unsigned_128_bit_immediates() {
        static WIDE_FIELDS: &[FieldSpec] = &[
            FieldSpec {
                hi: 7,
                lo: 0,
                kind: FieldKind::Imm {
                    signed: false,
                    scale: 70,
                    bits: 128,
                },
            },
            FieldSpec {
                hi: 7,
                lo: 0,
                kind: FieldKind::Imm {
                    signed: true,
                    scale: 4,
                    bits: 80,
                },
            },
        ];
        static WIDE_RULES: &[DecodeRule] = &[DecodeRule {
            mask: 0,
            match_: 0,
            mnemonic: 9,
            width: 128,
            fields: WIDE_FIELDS,
            flow: FlowClass::Sequential,
            predicate: None,
        }];
        static WIDE_TABLE: DecodeTable = DecodeTable {
            rules: WIDE_RULES,
            arch: 7,
            insn_bytes: 1,
        };

        let insn = TableDecoder::new(&WIDE_TABLE)
            .decode(&[0xfe], 0x9000, &context())
            .unwrap()
            .instruction;
        let OperandView::Immediate(unsigned) = insn.operand(0) else {
            panic!("expected an immediate")
        };
        assert_eq!(unsigned.bits(), 128);
        assert_eq!(unsigned.limbs(), &[0, 0x3f80]);

        let OperandView::Immediate(signed) = insn.operand(1) else {
            panic!("expected an immediate")
        };
        assert_eq!(signed.bits(), 80);
        assert_eq!(signed.limbs(), &[0xffff_ffff_ffff_ffe0, 0xffff]);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn owned_decoder_storage_is_reclaimed_after_instructions_drop() {
        use super::owned::{OwnedDecodeTable, OwnedTableDecoder};

        let owned: OwnedDecodeTable =
            serde_json::from_str(&serde_json::to_string(&TABLE).unwrap()).unwrap();
        let decoder = OwnedTableDecoder::new(owned).unwrap();
        let weak = decoder.downgrade();
        let word: u32 = (2 << 15) | (1 << 7) | 0x13;
        let instruction = decoder.decode(&word.to_le_bytes(), 0, &context()).unwrap();
        drop(decoder);
        assert!(
            weak.upgrade().is_some(),
            "decoded instructions retain the table"
        );
        drop(instruction);
        assert!(
            weak.upgrade().is_none(),
            "owned decode storage must be reclaimed"
        );
    }

    #[cfg(feature = "serde")]
    #[test]
    fn owned_table_round_trips_a_128_bit_scaled_immediate() {
        use super::owned::{OwnedDecodeTable, OwnedRule, OwnedTableDecoder};

        let table = OwnedDecodeTable {
            rules: vec![OwnedRule {
                mask: 0,
                match_: 0,
                mnemonic: 11,
                width: 128,
                fields: vec![FieldSpec {
                    hi: 7,
                    lo: 0,
                    kind: FieldKind::Imm {
                        signed: false,
                        scale: 100,
                        bits: 128,
                    },
                }],
                flow: FlowClass::Sequential,
                predicate: None,
            }],
            arch: 9,
            insn_bytes: 1,
        };
        let json = serde_json::to_string(&table).unwrap();
        let decoder = OwnedTableDecoder::new(serde_json::from_str(&json).unwrap()).unwrap();
        let insn = decoder
            .decode(&[0xab], 0x1000, &context())
            .unwrap()
            .instruction;
        let OperandView::Immediate(immediate) = insn.operand(0) else {
            panic!("expected immediate")
        };
        assert_eq!(immediate.bits(), 128);
        assert_eq!(immediate.limbs(), &[0, 0x0000_0ab0_0000_0000]);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn owned_decoder_rejects_malformed_and_shadowed_rows() {
        use super::owned::{
            DecodeTableValidationError, OwnedDecodeTable, OwnedRule, OwnedTableDecoder,
        };

        let rule = OwnedRule {
            mask: 0x7f,
            match_: 0x13,
            mnemonic: 0,
            width: 32,
            fields: vec![FieldSpec {
                hi: 32,
                lo: 31,
                kind: FieldKind::Imm {
                    signed: false,
                    scale: 0,
                    bits: 32,
                },
            }],
            flow: FlowClass::Sequential,
            predicate: None,
        };
        let error = OwnedTableDecoder::new(OwnedDecodeTable {
            rules: vec![rule],
            arch: 1,
            insn_bytes: 4,
        })
        .unwrap_err();
        assert!(matches!(
            error,
            DecodeTableValidationError::FieldOutsideInstruction { .. }
        ));

        let catch_all = OwnedRule {
            mask: 0,
            match_: 0,
            mnemonic: 0,
            width: 32,
            fields: vec![],
            flow: FlowClass::Sequential,
            predicate: None,
        };
        let specific = OwnedRule {
            mask: 0x7f,
            match_: 0x13,
            mnemonic: 1,
            width: 32,
            fields: vec![],
            flow: FlowClass::Sequential,
            predicate: None,
        };
        let error = OwnedTableDecoder::new(OwnedDecodeTable {
            rules: vec![catch_all, specific],
            arch: 1,
            insn_bytes: 4,
        })
        .unwrap_err();
        assert_eq!(
            error,
            DecodeTableValidationError::ShadowedRule { rule: 1, by: 0 }
        );

        let overflowing_register = OwnedRule {
            mask: 0xff,
            match_: 0x13,
            mnemonic: 0,
            width: 32,
            fields: vec![FieldSpec {
                hi: 7,
                lo: 0,
                kind: FieldKind::Reg {
                    base_cid: u32::MAX - 1,
                    bits: 32,
                },
            }],
            flow: FlowClass::Sequential,
            predicate: None,
        };
        let error = OwnedTableDecoder::new(OwnedDecodeTable {
            rules: vec![overflowing_register],
            arch: 1,
            insn_bytes: 4,
        })
        .unwrap_err();
        assert!(matches!(
            error,
            DecodeTableValidationError::RegisterIdOverflow { .. }
        ));

        let too_wide_immediate = OwnedRule {
            mask: 0xff,
            match_: 0x13,
            mnemonic: 0,
            width: 32,
            fields: vec![FieldSpec {
                hi: 7,
                lo: 0,
                kind: FieldKind::Imm {
                    signed: false,
                    scale: 0,
                    bits: 513,
                },
            }],
            flow: FlowClass::Sequential,
            predicate: None,
        };
        let error = OwnedTableDecoder::new(OwnedDecodeTable {
            rules: vec![too_wide_immediate],
            arch: 1,
            insn_bytes: 4,
        })
        .unwrap_err();
        assert!(matches!(
            error,
            DecodeTableValidationError::InvalidImmediateResultWidth { bits: 513, .. }
        ));

        let invalid_scale = OwnedRule {
            mask: 0xff,
            match_: 0x13,
            mnemonic: 0,
            width: 32,
            fields: vec![FieldSpec {
                hi: 0,
                lo: 0,
                kind: FieldKind::Imm {
                    signed: false,
                    scale: 512,
                    bits: 512,
                },
            }],
            flow: FlowClass::Sequential,
            predicate: None,
        };
        let error = OwnedTableDecoder::new(OwnedDecodeTable {
            rules: vec![invalid_scale],
            arch: 1,
            insn_bytes: 4,
        })
        .unwrap_err();
        assert!(matches!(
            error,
            DecodeTableValidationError::InvalidImmediateScale { scale: 512, .. }
        ));
    }

    #[cfg(feature = "serde")]
    #[test]
    #[allow(deprecated)]
    fn deprecated_owned_table_leak_validates_before_promotion() {
        use super::owned::{DecodeTableValidationError, OwnedDecodeTable, OwnedRule};

        let table = OwnedDecodeTable {
            rules: vec![OwnedRule {
                mask: 0xff,
                match_: 0x13,
                mnemonic: 0,
                width: 32,
                fields: vec![FieldSpec {
                    hi: 40,
                    lo: 40,
                    kind: FieldKind::Imm {
                        signed: false,
                        scale: 0,
                        bits: 32,
                    },
                }],
                flow: FlowClass::Sequential,
                predicate: None,
            }],
            arch: 1,
            insn_bytes: 4,
        };

        assert!(matches!(
            table.leak(),
            Err(DecodeTableValidationError::FieldOutsideInstruction { .. })
        ));
    }

    #[cfg(feature = "serde")]
    #[test]
    fn owned_decoder_applies_caller_resource_limits_before_decode() {
        use super::owned::{DecodeTableValidationError, OwnedDecodeTable, OwnedTableDecoder};
        use crate::{ResourceKind, ResourceLimits};

        let owned: OwnedDecodeTable =
            serde_json::from_str(&serde_json::to_string(&TABLE).unwrap()).unwrap();
        let mut limits = ResourceLimits::STANDARD;
        limits.decode_rows = 0;
        let error = OwnedTableDecoder::with_limits(owned, &limits).unwrap_err();
        assert!(matches!(
            error,
            DecodeTableValidationError::LimitExceeded(error)
                if error.resource == ResourceKind::DecodeRows
        ));

        let owned: OwnedDecodeTable =
            serde_json::from_str(&serde_json::to_string(&TABLE).unwrap()).unwrap();
        let mut limits = ResourceLimits::STANDARD;
        limits.decode_fields = 2;
        let error = OwnedTableDecoder::with_limits(owned, &limits).unwrap_err();
        assert!(matches!(
            error,
            DecodeTableValidationError::LimitExceeded(error)
                if error.resource == ResourceKind::DecodeFields
        ));
    }
}
