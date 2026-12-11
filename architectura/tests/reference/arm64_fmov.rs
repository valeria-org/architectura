//! Independent concrete checks for AArch64 `FMOV` data shapes.
//!
//! `FMOV` is a bit move: these cases deliberately use payloads whose meaning as
//! floating-point values is irrelevant, and check exact architectural bits.

use architectura::arm64::{profile_of, programs, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS};
use architectura::reference::{
    execute_sem_program, BitVector, ConcreteEnvironment, ReferenceCompletion,
    ReferenceEmitterConfig, ReferenceProgramInput,
};
use architectura_core::{
    BinaryMode, DecodedImmediate, FlowClass, InsnView, NoState, OperandView, RegisterDesc,
};

#[derive(Clone)]
struct FmovInsn {
    operands: Vec<OperandView>,
    width: u16,
    vector_shape: Option<(u16, u16)>,
    lanes: Vec<Option<(u16, u32)>>,
}

impl InsnView for FmovInsn {
    fn operand_count(&self) -> usize {
        self.operands.len()
    }

    fn operand(&self, index: usize) -> OperandView {
        self.operands[index].clone()
    }

    fn operand_width(&self) -> u16 {
        self.width
    }

    fn flow_control(&self) -> FlowClass {
        FlowClass::Sequential
    }

    fn byte_len(&self) -> usize {
        4
    }

    fn address(&self) -> u64 {
        0x1000
    }

    fn next_address(&self) -> u64 {
        0x1004
    }

    fn vector_shape(&self) -> Option<(u16, u16)> {
        self.vector_shape
    }

    fn operand_lane(&self, index: usize) -> Option<(u16, u32)> {
        self.lanes.get(index).copied().flatten()
    }
}

fn vector(index: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(regmap::VEC_BASE + index, regmap::ARCH, bits)
}

fn gpr(index: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(index, regmap::ARCH, bits)
}

fn immediate(value: u64, bits: u16) -> OperandView {
    OperandView::Immediate(
        DecodedImmediate::try_from_u64(value, bits)
            .expect("FMOV immediate is canonical at its element width"),
    )
}

fn execute(insn: &impl InsnView, registers: &[(RegisterDesc, BitVector)]) -> ConcreteEnvironment {
    let mut environment = ConcreteEnvironment::new();
    for (register, value) in registers {
        environment
            .set_register(*register, value.clone())
            .expect("test register width matches its value");
    }
    let mut state = NoState;
    let entry = ARM64_SEMANTICS
        .iter()
        .find(|entry| entry.mnemonic == "FMOV")
        .expect("FMOV semantic row");
    let execution = execute_sem_program(
        &mut environment,
        ReferenceEmitterConfig::default(),
        ReferenceProgramInput {
            program: &programs::FMOV,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: profile_of(A64).expect("A64 profile"),
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
            insn,
            entry,
        },
    );
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "FMOV crossed a concrete-execution boundary: {:?}",
        execution.completion
    );
    environment
}

#[test]
fn decoded_scalar_writes_clear_the_rest_of_q_and_lane_insert_keeps_low_d() {
    let old_low = 0xaaaa_aaaa_aaaa_aaaa;
    let source = 0xdead_beef_1234_5678;
    let registers = [
        (
            vector(0, 128),
            BitVector::from_limbs(128, &[old_low, u64::MAX]).unwrap(),
        ),
        (vector(1, 16), BitVector::from_u64(0x5678, 16).unwrap()),
        (vector(1, 32), BitVector::from_u64(0x1234_5678, 32).unwrap()),
        (vector(1, 64), BitVector::from_u64(source, 64).unwrap()),
        (gpr(1, 64), BitVector::from_u64(source, 64).unwrap()),
    ];
    for (word, expected) in [
        (0x1ee0_4020_u32, [0x5678, 0]),   // FMOV H0, H1
        (0x1e20_4020, [0x1234_5678, 0]),  // FMOV S0, S1
        (0x1e60_4020, [source, 0]),       // FMOV D0, D1
        (0x1e2e_1000, [0x3f80_0000, 0]),  // FMOV S0, #1.0
        (0x9e67_0020, [source, 0]),       // FMOV D0, X1
        (0x9eaf_0020, [old_low, source]), // FMOV V0.D[1], X1
    ] {
        let bytes = word.to_le_bytes();
        let native = farm64::Decoder::new(&bytes, 0x1000, farm64::DecoderOptions::NONE).decode();
        let insn = architectura::arm64::decode::FarmInsn::try_from(native).unwrap();
        let environment = execute(&insn, &registers);
        assert_eq!(
            environment.register(vector(0, 128)).unwrap().limbs(),
            expected,
            "FMOV {word:08x}",
        );
    }
}

#[test]
fn scalar_and_vector_immediates_preserve_exact_ieee_payloads() {
    let scalar_destination = vector(2, 64);
    let scalar = FmovInsn {
        operands: vec![
            OperandView::Register(scalar_destination),
            immediate(0x3ff8_0000_0000_0000, 64),
        ],
        width: 64,
        vector_shape: None,
        lanes: vec![None, None],
    };
    let environment = execute(&scalar, &[]);
    assert_eq!(
        environment.register(vector(2, 128)),
        Some(&BitVector::from_u64(0x3ff8_0000_0000_0000, 128).unwrap())
    );

    let vector_destination = vector(0, 128);
    let packed = FmovInsn {
        operands: vec![
            OperandView::Register(vector_destination),
            immediate(0x3fc0_0000, 32),
        ],
        width: 128,
        vector_shape: Some((32, 4)),
        lanes: vec![None, None],
    };
    let environment = execute(&packed, &[]);
    assert_eq!(
        environment.register(vector_destination),
        Some(
            &BitVector::from_limbs(128, &[0x3fc0_0000_3fc0_0000, 0x3fc0_0000_3fc0_0000],).unwrap()
        )
    );
}

#[test]
fn lane_transfers_extract_and_insert_only_the_selected_qword() {
    let source_vector = vector(8, 128);
    let destination_gpr = gpr(7, 64);
    let extract = FmovInsn {
        operands: vec![
            OperandView::Register(destination_gpr),
            OperandView::Register(source_vector),
        ],
        width: 64,
        vector_shape: None,
        lanes: vec![None, Some((64, 1))],
    };
    let environment = execute(
        &extract,
        &[(
            source_vector,
            BitVector::from_limbs(128, &[0x1111_2222_3333_4444, 0xa5a5_5a5a_dead_beef]).unwrap(),
        )],
    );
    assert_eq!(
        environment.register(destination_gpr),
        Some(&BitVector::from_u64(0xa5a5_5a5a_dead_beef, 64).unwrap())
    );

    let destination_vector = vector(9, 128);
    let source_gpr = gpr(10, 64);
    let insert = FmovInsn {
        operands: vec![
            OperandView::Register(destination_vector),
            OperandView::Register(source_gpr),
        ],
        width: 128,
        vector_shape: None,
        lanes: vec![Some((64, 1)), None],
    };
    let environment = execute(
        &insert,
        &[
            (
                destination_vector,
                BitVector::from_limbs(128, &[0x0123_4567_89ab_cdef, 0]).unwrap(),
            ),
            (
                source_gpr,
                BitVector::from_u64(0xfedc_ba98_7654_3210, 64).unwrap(),
            ),
        ],
    );
    assert_eq!(
        environment.register(destination_vector),
        Some(
            &BitVector::from_limbs(128, &[0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210],).unwrap()
        )
    );
}
