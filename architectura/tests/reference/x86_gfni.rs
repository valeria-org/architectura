//! Concrete execution checks for the GFNI family.
//!
//! These execute the semantic bytecode with the independent reference emitter
//! and compare against a model written directly from the field definition:
//! GF(2⁸) multiplication by shift-and-reduce, and inversion by brute-force
//! search over the 255 nonzero elements. Neither borrows `architectura_core`'s
//! `GF256_INV` table, so this is an independent check of the lookup the
//! `GF2P8AFFINEINVQB` semantics performs — the family previously had no
//! executable coverage at all.

use architectura::reference::{
    execute_sem_program, insert_element, BitVector, ConcreteEnvironment, ReferenceCompletion,
    ReferenceEmitterConfig, ReferenceExecution, ReferenceProgramInput,
};
use architectura::x86::{profile_of, programs, regmap, LONG64, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    BinaryMode, DecodedImmediate, FlowClass, InsnView, NoState, OperandView, RegisterDesc,
    SemEntry, SemProgram, WriteMask,
};

// ── the independent field model ──────────────────────────────────────────

/// GF(2⁸) product with the AES reduction polynomial 0x11B.
fn gf_mul(mut a: u8, mut b: u8) -> u8 {
    let mut product = 0u8;
    for _ in 0..8 {
        if b & 1 != 0 {
            product ^= a;
        }
        let carry = a & 0x80;
        a <<= 1;
        if carry != 0 {
            a ^= 0x1b;
        }
        b >>= 1;
    }
    product
}

/// Multiplicative inverse by exhaustive search; `0` has none and maps to `0`.
fn gf_inv(x: u8) -> u8 {
    if x == 0 {
        return 0;
    }
    (1..=255u16)
        .map(|y| y as u8)
        .find(|&y| gf_mul(x, y) == 1)
        .expect("every nonzero element of GF(2⁸) is invertible")
}

/// One byte lane of `GF2P8AFFINE*QB`: the bit-matrix product of `matrix`
/// (a qword, most-significant byte first) with `byte`, xored with `imm8`.
fn affine(byte: u8, matrix: u64, imm: u8) -> u8 {
    let mut out = 0u8;
    for bit in 0..8u32 {
        let row = (matrix >> ((7 - bit) * 8)) as u8;
        let parity = (row & byte).count_ones() as u8 & 1;
        out |= (parity ^ ((imm >> bit) & 1)) << bit;
    }
    out
}

// ── harness ──────────────────────────────────────────────────────────────

#[derive(Clone)]
struct VectorInsn {
    operands: Vec<OperandView>,
    width: u16,
}

impl InsnView for VectorInsn {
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
        6
    }
    fn address(&self) -> u64 {
        0x1000
    }
    fn next_address(&self) -> u64 {
        0x1006
    }
    fn write_mask(&self) -> Option<WriteMask> {
        None
    }
    fn is_broadcast(&self) -> bool {
        false
    }
}

fn vector(index: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(regmap::VEC_BASE + index, regmap::ARCH, bits)
}

fn immediate(value: u64) -> OperandView {
    OperandView::Immediate(
        DecodedImmediate::try_from_u64(value, 8).expect("imm8 test value is representable"),
    )
}

fn entry(mnemonic: &str) -> &'static SemEntry {
    X86_SEMANTICS
        .iter()
        .find(|entry| entry.mnemonic == mnemonic)
        .unwrap_or_else(|| panic!("missing {mnemonic} semantic row"))
}

fn execute(
    mnemonic: &str,
    program: &'static SemProgram,
    insn: &VectorInsn,
    registers: &[(RegisterDesc, BitVector)],
) -> (ConcreteEnvironment, ReferenceExecution) {
    let mut environment = ConcreteEnvironment::new();
    // Legacy GFNI needs CR4.OSFXSR; the VEX/EVEX forms need CR4.OSXSAVE and
    // the AVX-512 XCR0 components.
    for (cid, value) in [
        (regmap::CR_BASE, 0),
        (regmap::CR_BASE + 4, (1 << 9) | (1 << 18)),
        (regmap::XCR0, 0xe7),
    ] {
        environment
            .set_register(
                regmap::system(cid, 64),
                BitVector::from_u64(value, 64).unwrap(),
            )
            .unwrap();
    }
    for (register, value) in registers {
        environment
            .set_register(*register, value.clone())
            .expect("test register width matches its value");
    }
    let mut state = NoState;
    let execution = execute_sem_program(
        &mut environment,
        ReferenceEmitterConfig::default(),
        ReferenceProgramInput {
            program,
            arch: &X86_MANIFEST,
            mode: LONG64,
            profile: profile_of(LONG64).expect("long mode profile"),
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
            insn,
            entry: entry(mnemonic),
        },
    );
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{mnemonic} crossed a concrete-execution boundary: {:?}",
        execution.completion
    );
    (environment, execution)
}

fn packed_bytes(values: &[u8]) -> BitVector {
    let total_bits = (values.len() * 8) as u16;
    let mut result = BitVector::zero(total_bits).expect("valid vector width");
    for (lane, &value) in values.iter().enumerate() {
        let element = BitVector::from_u64(u64::from(value), 8).expect("byte element");
        result = insert_element(&result, &element, lane as u32).expect("lane lies in vector");
    }
    result
}

/// Bytes that exercise 0 (the inversion special case), 1, the field
/// generator, both boundary values, and a spread of ordinary elements.
fn source_bytes(lanes: usize) -> Vec<u8> {
    let seeds: [u8; 16] = [
        0x00, 0x01, 0x02, 0x03, 0x53, 0x7f, 0x80, 0x8d, 0xab, 0xc4, 0xd1, 0xe5, 0xf6, 0xfd, 0xfe,
        0xff,
    ];
    (0..lanes)
        .map(|lane| seeds[lane % seeds.len()] ^ ((lane / seeds.len()) as u8))
        .collect()
}

/// One qword of affine matrix per 8 byte lanes, most-significant byte first.
fn matrices(qwords: usize) -> Vec<u64> {
    (0..qwords)
        .map(|i| 0x0102_0408_1020_4080_u64.rotate_left((i * 11) as u32) ^ (i as u64 * 0x0f0f))
        .collect()
}

fn packed_qwords(values: &[u64]) -> BitVector {
    let total_bits = (values.len() * 64) as u16;
    let mut result = BitVector::zero(total_bits).expect("valid vector width");
    for (lane, &value) in values.iter().enumerate() {
        let element = BitVector::from_u64(value, 64).expect("qword element");
        result = insert_element(&result, &element, lane as u32).expect("lane lies in vector");
    }
    result
}

// ── tests ────────────────────────────────────────────────────────────────

#[test]
fn affine_inverse_applies_the_field_inverse_before_the_matrix() {
    for &(mnemonic, program, width, vex) in &[
        (
            "GF2P8AFFINEINVQB",
            &programs::GF2P8AFFINEINVQB,
            128u16,
            false,
        ),
        (
            "VGF2P8AFFINEINVQB",
            &programs::VGF2P8AFFINEINVQB,
            128u16,
            true,
        ),
        (
            "VGF2P8AFFINEINVQB",
            &programs::VGF2P8AFFINEINVQB,
            256u16,
            true,
        ),
    ] {
        let lanes = usize::from(width) / 8;
        let source = source_bytes(lanes);
        let matrix = matrices(lanes / 8);
        for imm in [0x00u64, 0x63, 0xff, 0x5a] {
            let dst = vector(0, width);
            let src = vector(1, width);
            let mat = vector(2, width);
            let operands = if vex {
                vec![
                    OperandView::Register(dst),
                    OperandView::Register(src),
                    OperandView::Register(mat),
                    immediate(imm),
                ]
            } else {
                vec![
                    OperandView::Register(src),
                    OperandView::Register(mat),
                    immediate(imm),
                ]
            };
            // The SSE form reads and writes operand 0, so seed it with the source.
            let seeded = if vex { dst } else { src };
            let insn = VectorInsn { operands, width };
            let (environment, _) = execute(
                mnemonic,
                program,
                &insn,
                &[(src, packed_bytes(&source)), (mat, packed_qwords(&matrix))],
            );
            let expected: Vec<u8> = source
                .iter()
                .enumerate()
                .map(|(lane, &byte)| affine(gf_inv(byte), matrix[lane / 8], imm as u8))
                .collect();
            assert_eq!(
                environment.register(seeded),
                Some(&packed_bytes(&expected)),
                "{mnemonic} w={width} imm={imm:#04x}"
            );
        }
    }
}

#[test]
fn affine_without_inversion_applies_the_matrix_directly() {
    for &(mnemonic, program, width, vex) in &[
        ("GF2P8AFFINEQB", &programs::GF2P8AFFINEQB, 128u16, false),
        ("VGF2P8AFFINEQB", &programs::VGF2P8AFFINEQB, 128u16, true),
    ] {
        let lanes = usize::from(width) / 8;
        let source = source_bytes(lanes);
        let matrix = matrices(lanes / 8);
        let dst = vector(0, width);
        let src = vector(1, width);
        let mat = vector(2, width);
        let operands = if vex {
            vec![
                OperandView::Register(dst),
                OperandView::Register(src),
                OperandView::Register(mat),
                immediate(0x63),
            ]
        } else {
            vec![
                OperandView::Register(src),
                OperandView::Register(mat),
                immediate(0x63),
            ]
        };
        let seeded = if vex { dst } else { src };
        let insn = VectorInsn { operands, width };
        let (environment, _) = execute(
            mnemonic,
            program,
            &insn,
            &[(src, packed_bytes(&source)), (mat, packed_qwords(&matrix))],
        );
        let expected: Vec<u8> = source
            .iter()
            .enumerate()
            .map(|(lane, &byte)| affine(byte, matrix[lane / 8], 0x63))
            .collect();
        assert_eq!(
            environment.register(seeded),
            Some(&packed_bytes(&expected)),
            "{mnemonic} w={width}"
        );
    }
}

#[test]
fn packed_byte_multiply_is_the_field_product() {
    for &(mnemonic, program, width, vex) in &[
        ("GF2P8MULB", &programs::GF2P8MULB, 128u16, false),
        ("VGF2P8MULB", &programs::VGF2P8MULB, 128u16, true),
    ] {
        let lanes = usize::from(width) / 8;
        let lhs = source_bytes(lanes);
        let rhs: Vec<u8> = (0..lanes)
            .map(|lane| (lane as u8).wrapping_mul(17) ^ 0x39)
            .collect();
        let dst = vector(0, width);
        let a = vector(1, width);
        let b = vector(2, width);
        let operands = if vex {
            vec![
                OperandView::Register(dst),
                OperandView::Register(a),
                OperandView::Register(b),
            ]
        } else {
            vec![OperandView::Register(a), OperandView::Register(b)]
        };
        let seeded = if vex { dst } else { a };
        let insn = VectorInsn { operands, width };
        let (environment, _) = execute(
            mnemonic,
            program,
            &insn,
            &[(a, packed_bytes(&lhs)), (b, packed_bytes(&rhs))],
        );
        let expected: Vec<u8> = lhs.iter().zip(&rhs).map(|(&x, &y)| gf_mul(x, y)).collect();
        assert_eq!(
            environment.register(seeded),
            Some(&packed_bytes(&expected)),
            "{mnemonic} w={width}"
        );
    }
}

/// The whole point of the lookup table: it must agree with the field for
/// every one of the 256 byte values, not just the ones a vector test happens
/// to sample. Runs the identity matrix through `GF2P8AFFINEINVQB` in blocks.
#[test]
fn every_byte_value_inverts_correctly_through_the_program() {
    // Identity matrix, most-significant byte first: row i selects bit i.
    let identity: u64 = 0x0102_0408_1020_4080;
    for block in 0..16u16 {
        let source: Vec<u8> = (0..16).map(|i| (block * 16 + i) as u8).collect();
        let src = vector(1, 128);
        let mat = vector(2, 128);
        let insn = VectorInsn {
            operands: vec![
                OperandView::Register(src),
                OperandView::Register(mat),
                immediate(0),
            ],
            width: 128,
        };
        let (environment, _) = execute(
            "GF2P8AFFINEINVQB",
            &programs::GF2P8AFFINEINVQB,
            &insn,
            &[
                (src, packed_bytes(&source)),
                (mat, packed_qwords(&[identity, identity])),
            ],
        );
        let expected: Vec<u8> = source.iter().map(|&byte| gf_inv(byte)).collect();
        assert_eq!(
            environment.register(src),
            Some(&packed_bytes(&expected)),
            "inverse of bytes {:#04x}..={:#04x}",
            block * 16,
            block * 16 + 15
        );
    }
}
