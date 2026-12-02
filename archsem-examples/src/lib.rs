//! Small target-neutral fixtures shared by the runnable API examples.
//!
//! This package is not an architecture definition. Its two-opcode decoder exists
//! only to exercise public APIs without selecting an ISA, backend, OS, or ABI.

use std::fmt;

use architectura::ir::{CfgLiftConfig, CfgTarget, RtlEmitter, ValueId};
use architectura_core::{
    materialize_decode_edge, AddrSpace, AddressSpaceAliasGroup, AddressSpaceDesc, AddressingModel,
    ArchManifest, Architecture, ControlEffect, ControlMaterializationError, ControlValidationError,
    CpuMode, DecodeContext, DecodeContextError, DecodeContextTransition, DecodeOutcome,
    DecodeTransitionIntent, DecodedInsn, Decoder, DecoderFailure, DecoderFailureKind,
    DecoderModeId, EnabledFeatures, Endian, FlagModel, FlowClass, ImageReader, InsnView, IrEmitter,
    LiftCtx, MemoryAccessClass, ModeDesc, ModeProfile, NoDecodeState, OperandView, PrivilegeModel,
    RegisterDesc, RegisterFile, ResourceLimits, SemanticControl, SemanticFidelity, StackDirection,
    StackModel, WriteRules, WritebackKind,
};

/// Tight, finite limits used at every example trust boundary.
pub const EXAMPLE_LIMITS: ResourceLimits = ResourceLimits {
    input_bytes: 4 * 1024,
    string_bytes: 1024,
    decode_rows: 32,
    decode_fields: 128,
    program_ops: 64,
    expression_nodes: 256,
    nesting_depth: 8,
    expansion_ops: 256,
    value_slots: 64,
    intrinsic_arguments: 16,
    identifiers: 64,
    lookup_table_bytes: 4 * 1024,
    permutation_elements: 256,
    register_list_entries: 32,
    instruction_bytes: 16,
    instruction_operands: 8,
    ir_values: 512,
    ir_events: 512,
    dependency_edges: 2 * 1024,
    cfg_blocks: 32,
    cfg_edges: 128,
    diagnostics: 32,
};

pub const TOY_MODE: CpuMode = CpuMode::new(0);
pub const TOY_BRANCH: u8 = 0x10;
pub const TOY_STOP: u8 = 0xff;
pub const TOY_REGISTER: RegisterDesc = RegisterDesc::physical(0, 0xfe, 64);

static TOY_MODES: &[ModeDesc] = &[ModeDesc {
    id: TOY_MODE,
    decoder_mode: DecoderModeId(0),
    profile: ModeProfile::flat(64),
}];

static TOY_ADDRESS_SPACES: &[AddressSpaceDesc] = &[AddressSpaceDesc::fixed(
    AddrSpace::Data,
    "data",
    AddressSpaceAliasGroup(0),
    8,
    Endian::Little,
    MemoryAccessClass::NormalData,
)];

/// Minimal manifest used only by these examples.
pub static TOY_MANIFEST: ArchManifest = ArchManifest {
    name: "archsem-example-toy",
    id: Architecture(0xfffe),
    modes: TOY_MODES,
    branch_delay_slots: 0,
    register_file: RegisterFile {
        banks: &[],
        zero_register: None,
        link_register: None,
        stack_pointer: TOY_REGISTER,
        write_rules: WriteRules::NONE,
    },
    flag_model: FlagModel::NONE,
    addressing: AddressingModel {
        has_segments: false,
        segment_bases: [None; 6],
        has_index_scale: false,
        has_writeback: WritebackKind::None,
        rip_relative: false,
        max_displacement_bits: 64,
        segment_caches: None,
    },
    privilege: PrivilegeModel::NONE,
    stack_model: StackModel {
        direction: StackDirection::Down,
        alignment_bytes: 8,
        sp: TOY_REGISTER,
    },
    address_spaces: TOY_ADDRESS_SPACES,
    endianness: Endian::Little,
    extensions: &[],
    profiles: &[],
    architectural_value_kinds: &[],
    architectural_value_operations: &[],
    addressing_granularity_bits: 8,
};

pub fn toy_decode_context() -> Result<DecodeContext<NoDecodeState>, DecodeContextError> {
    DecodeContext::for_manifest(
        &TOY_MANIFEST,
        TOY_MODE,
        EnabledFeatures::empty(),
        NoDecodeState,
        &EXAMPLE_LIMITS,
    )
}

pub fn toy_decode_edge(
) -> Result<architectura_core::MaterializedDecodeEdge, ControlMaterializationError> {
    let context = toy_decode_context()?;
    materialize_decode_edge(
        &context,
        &DecodeContextTransition::default(),
        DecodeTransitionIntent::Preserve,
        None,
        None,
        &TOY_MANIFEST,
        &EXAMPLE_LIMITS,
    )
    .map(|(edge, _)| edge)
}

pub fn toy_cfg_block(
    block: architectura::ir::BlockId,
) -> Result<CfgTarget, ControlMaterializationError> {
    Ok(CfgTarget::Block {
        block,
        context: toy_decode_edge()?,
    })
}

/// Read-only image used by the reachable-CFG example.
#[derive(Clone, Debug)]
pub struct SliceImage {
    base: u64,
    bytes: Vec<u8>,
}

impl SliceImage {
    pub fn new(base: u64, bytes: impl Into<Vec<u8>>) -> Self {
        Self {
            base,
            bytes: bytes.into(),
        }
    }

    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
}

impl ImageReader for SliceImage {
    fn read_bytes(&self, address: u64, output: &mut [u8]) -> bool {
        let Some(offset) = address
            .checked_sub(self.base)
            .and_then(|offset| usize::try_from(offset).ok())
        else {
            return false;
        };
        let Some(end) = offset.checked_add(output.len()) else {
            return false;
        };
        let Some(source) = self.bytes.get(offset..end) else {
            return false;
        };
        output.copy_from_slice(source);
        true
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ToyMnemonic {
    Branch,
    Stop,
}

#[derive(Clone, Copy, Debug)]
pub struct ToyInsn {
    mnemonic: ToyMnemonic,
    address: u64,
}

impl ToyInsn {
    pub const fn mnemonic_value(self) -> ToyMnemonic {
        self.mnemonic
    }
}

impl InsnView for ToyInsn {
    fn operand_count(&self) -> usize {
        0
    }

    fn operand(&self, _index: usize) -> OperandView {
        unreachable!("the example ISA has no operands")
    }

    fn operand_width(&self) -> u16 {
        64
    }

    fn flow_control(&self) -> FlowClass {
        match self.mnemonic {
            ToyMnemonic::Branch => FlowClass::ConditionalBranch,
            ToyMnemonic::Stop => FlowClass::Exception,
        }
    }

    fn byte_len(&self) -> usize {
        1
    }

    fn address(&self) -> u64 {
        self.address
    }

    fn next_address(&self) -> u64 {
        self.address + 1
    }
}

impl DecodedInsn for ToyInsn {
    type Mnemonic = ToyMnemonic;

    fn mnemonic(&self) -> Self::Mnemonic {
        self.mnemonic
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ToyDecoder;

impl Decoder for ToyDecoder {
    type Insn = ToyInsn;
    type State = NoDecodeState;

    fn decode(
        &self,
        bytes: &[u8],
        address: u64,
        _context: &DecodeContext<Self::State>,
    ) -> Result<DecodeOutcome<Self::Insn, Self::State>, DecoderFailure> {
        let byte = *bytes.first().ok_or_else(|| {
            DecoderFailure::new(DecoderFailureKind::TruncatedInput, address, bytes.len())
        })?;
        let mnemonic = match byte {
            TOY_BRANCH => ToyMnemonic::Branch,
            TOY_STOP => ToyMnemonic::Stop,
            _ => {
                return Err(DecoderFailure::new(
                    DecoderFailureKind::InvalidEncoding,
                    address,
                    bytes.len(),
                ))
            }
        };
        Ok(DecodeOutcome::unchanged(ToyInsn { mnemonic, address }))
    }
}

#[derive(Debug)]
pub enum ToyLiftError {
    UnsupportedOpcode(ToyMnemonic),
    InvalidControl(ControlValidationError),
}

impl fmt::Display for ToyLiftError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedOpcode(mnemonic) => {
                write!(formatter, "no example semantics for {mnemonic:?}")
            }
            Self::InvalidControl(error) => write!(formatter, "invalid example control: {error}"),
        }
    }
}

impl std::error::Error for ToyLiftError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidControl(error) => Some(error),
            Self::UnsupportedOpcode(_) => None,
        }
    }
}

/// Architecture callback used by reachable discovery. Both decode and lift
/// reject unknown operations rather than manufacturing opaque behavior.
pub fn lift_toy_instruction(
    instruction: &ToyInsn,
    context: &mut LiftCtx<'_, RtlEmitter>,
) -> Result<SemanticControl<ValueId>, ToyLiftError> {
    let effect = match instruction.mnemonic_value() {
        ToyMnemonic::Branch => {
            let condition = context
                .emitter
                .choice(architectura_core::ChoiceTemplate::unspecified().resolve(1));
            ControlEffect::Branch {
                cond: condition,
                taken: architectura_core::Target::direct(instruction.address() + 2),
                fallthrough: instruction.address() + 1,
                delay_slots: 0,
                annul: architectura_core::AnnulRule::None,
            }
        }
        ToyMnemonic::Stop => ControlEffect::Trap {
            kind: architectura_core::FaultKind::software("archsem.examples.stop"),
        },
    };
    effect
        .into_unified(SemanticFidelity::UNKNOWN, None, &EXAMPLE_LIMITS, |_| {
            Some(1)
        })
        .map_err(ToyLiftError::InvalidControl)
}

pub fn bounded_cfg_config(base: u64, byte_len: usize) -> CfgLiftConfig {
    CfgLiftConfig {
        address_range: Some(base..base.saturating_add(byte_len as u64)),
        max_instruction_bytes: 1,
        decode_limits: EXAMPLE_LIMITS,
        max_instructions: 16,
        max_blocks: 16,
        max_total_bytes: byte_len,
        max_switch_cases: 4,
        ..CfgLiftConfig::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toy_decoder_rejects_unknown_bytes() {
        let context = toy_decode_context().unwrap();
        let error = ToyDecoder.decode(&[0x00], 0x1000, &context).unwrap_err();
        assert_eq!(error.kind, DecoderFailureKind::InvalidEncoding);
    }
}
