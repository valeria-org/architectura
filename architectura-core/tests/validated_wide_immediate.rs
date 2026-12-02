use architectura_core::{
    AddrSpace, AddressSpaceAliasGroup, AddressSpaceDesc, AddressingModel, ArchManifest,
    Architecture, CpuMode, DecodedImmediate, DecoderModeId, Endian, FlagModel, FlowClass,
    ImmediateNarrowingError, InsnView, LiftError, MalformedDecodedInput, MemoryAccessClass,
    ModeDesc, ModeProfile, OperandView, PrivilegeModel, RegisterDesc, RegisterFile, ResourceLimits,
    StackDirection, StackModel, ValidatedInsn, WriteRules, WritebackKind,
};

const MODE: CpuMode = CpuMode::new(0);
const SP: RegisterDesc = RegisterDesc::physical(0, u8::MAX, 64);
static MODES: &[ModeDesc] = &[ModeDesc {
    id: MODE,
    decoder_mode: DecoderModeId(0),
    profile: ModeProfile::flat(64),
}];
static ADDRESS_SPACES: &[AddressSpaceDesc] = &[AddressSpaceDesc::fixed(
    AddrSpace::Data,
    "data",
    AddressSpaceAliasGroup(0),
    8,
    Endian::Little,
    MemoryAccessClass::NormalData,
)];
static MANIFEST: ArchManifest = ArchManifest {
    name: "validated-wide-immediate-test",
    id: Architecture(u16::MAX),
    modes: MODES,
    branch_delay_slots: 0,
    register_file: RegisterFile {
        banks: &[],
        zero_register: None,
        link_register: None,
        stack_pointer: SP,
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
        sp: SP,
    },
    address_spaces: ADDRESS_SPACES,
    endianness: Endian::Little,
    extensions: &[],
    profiles: &[],
    architectural_value_kinds: &[],
    architectural_value_operations: &[],
    addressing_granularity_bits: 8,
};

struct WideInsn {
    operands: Vec<OperandView>,
}

impl InsnView for WideInsn {
    fn operand_count(&self) -> usize {
        self.operands.len()
    }

    fn operand(&self, index: usize) -> OperandView {
        self.operands[index].clone()
    }

    fn operand_width(&self) -> u16 {
        128
    }

    fn flow_control(&self) -> FlowClass {
        FlowClass::Sequential
    }

    fn byte_len(&self) -> usize {
        1
    }

    fn address(&self) -> u64 {
        0x1000
    }

    fn next_address(&self) -> u64 {
        0x1001
    }
}

#[test]
fn validated_instruction_exposes_80_and_128_bit_immediates_without_narrowing() {
    let eighty = DecodedImmediate::try_from_limbs(80, &[0x0123_4567_89ab_cdef, 0xbeef]).unwrap();
    let one_twenty_eight =
        DecodedImmediate::try_from_u128(0xfedc_ba98_7654_3210_0123_4567_89ab_cdef, 128).unwrap();
    let decoded = WideInsn {
        operands: vec![
            OperandView::Immediate(eighty.clone()),
            OperandView::Immediate(one_twenty_eight.clone()),
        ],
    };

    let validated = ValidatedInsn::new(
        &MANIFEST,
        MODE,
        &MODES[0].profile,
        &decoded,
        &ResourceLimits::STANDARD,
    )
    .unwrap();

    assert_eq!(validated.immediate(0).unwrap(), &eighty);
    assert_eq!(validated.immediate(0).unwrap().bits(), 80);
    assert_eq!(
        validated.immediate(0).unwrap().limbs(),
        &[0x0123_4567_89ab_cdef, 0xbeef]
    );
    assert_eq!(validated.immediate(1).unwrap(), &one_twenty_eight);
    assert_eq!(
        validated.immediate(1).unwrap().try_u128(),
        one_twenty_eight.try_u128()
    );
    assert!(matches!(
        validated.immediate_u64(0),
        Err(LiftError::MalformedDecodedInput(
            MalformedDecodedInput::ImmediateNarrowing {
                operand: 0,
                error: ImmediateNarrowingError::DeclaredWidthExceeds {
                    bits: 80,
                    target_bits: 64
                }
            }
        ))
    ));
}
