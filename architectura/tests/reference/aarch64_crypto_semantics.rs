//! Differential execution of the compositional AArch64 SHA-512, SHA-3, SM3,
//! and SM4 programs against the standalone scalar oracle.
//!
//! Every live fixed-width farm64 form is exercised once with distinct registers
//! and once with all register operands aliased.  That second pass catches
//! accidental read-after-write behavior in destructive and sequential forms.

use architectura::arm64::{profile_of, programs, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS};
use architectura::reference::aarch64_crypto::{
    bcax, eor3, rax1, sha512h, sha512h2, sha512su0, sha512su1, sm3partw1, sm3partw2, sm3ss1,
    sm3tt1a, sm3tt1b, sm3tt2a, sm3tt2b, sm4e, sm4ekey, xar, U32x4, U64x2, U8x16,
};
use architectura::reference::{
    execute_sem_program, BitVector, ConcreteEnvironment, ReferenceCompletion,
    ReferenceEmitterConfig, ReferenceProgramInput,
};
use architectura_core::{
    BinaryMode, DecodedImmediate, FlowClass, InsnView, NoState, OperandView, RegisterDesc,
    SemProgram,
};

#[derive(Clone)]
struct CryptoInsn {
    operands: Vec<OperandView>,
    shape: (u16, u16),
    lanes: Vec<Option<(u16, u32)>>,
}

impl InsnView for CryptoInsn {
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
        4
    }

    fn address(&self) -> u64 {
        0x1000
    }

    fn next_address(&self) -> u64 {
        0x1004
    }

    fn vector_shape(&self) -> Option<(u16, u16)> {
        Some(self.shape)
    }

    fn operand_lane(&self, index: usize) -> Option<(u16, u32)> {
        self.lanes.get(index).copied().flatten()
    }
}

fn vector(number: u32) -> RegisterDesc {
    RegisterDesc::physical(regmap::VEC_BASE + number, regmap::ARCH, 128)
}

fn pack64(value: U64x2) -> u128 {
    u128::from(value[0]) | (u128::from(value[1]) << 64)
}

fn pack32(value: U32x4) -> u128 {
    u128::from(value[0])
        | (u128::from(value[1]) << 32)
        | (u128::from(value[2]) << 64)
        | (u128::from(value[3]) << 96)
}

fn pack8(value: U8x16) -> u128 {
    u128::from_le_bytes(value)
}

fn bytes(value: u128) -> U8x16 {
    value.to_le_bytes()
}

fn register_operands(registers: &[RegisterDesc]) -> Vec<OperandView> {
    registers
        .iter()
        .copied()
        .map(OperandView::Register)
        .collect()
}

fn insn(registers: &[RegisterDesc], shape: (u16, u16)) -> CryptoInsn {
    CryptoInsn {
        operands: register_operands(registers),
        shape,
        lanes: vec![None; registers.len()],
    }
}

fn indexed_insn(registers: &[RegisterDesc], lane: u32) -> CryptoInsn {
    let mut instruction = insn(registers, (32, 4));
    instruction.lanes[2] = Some((32, lane));
    instruction
}

fn xar_insn(registers: &[RegisterDesc], amount: u8) -> CryptoInsn {
    let mut instruction = insn(registers, (64, 2));
    instruction.operands.push(OperandView::Immediate(
        DecodedImmediate::try_from_u64(u64::from(amount), 6).expect("valid imm6"),
    ));
    instruction.lanes.push(None);
    instruction
}

fn execute(
    mnemonic: &str,
    program: &'static SemProgram,
    instruction: &CryptoInsn,
    registers: &[(RegisterDesc, u128)],
) -> ConcreteEnvironment {
    let mut environment = ConcreteEnvironment::new();
    for (register, value) in registers {
        environment
            .set_register(
                *register,
                BitVector::from_u128(*value, 128).expect("valid vector value"),
            )
            .expect("register width matches value");
    }
    let entry = ARM64_SEMANTICS
        .iter()
        .find(|entry| entry.mnemonic == mnemonic)
        .unwrap_or_else(|| panic!("missing {mnemonic} table row"));
    let mut state = NoState;
    let execution = execute_sem_program(
        &mut environment,
        ReferenceEmitterConfig::default(),
        ReferenceProgramInput {
            program,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: profile_of(A64).expect("A64 profile"),
            insn_va: instruction.address(),
            next_va: instruction.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
            insn: instruction,
            entry,
        },
    );
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{mnemonic} crossed a concrete-execution boundary: {:?}",
        execution.completion
    );
    environment
}

fn check(
    mnemonic: &str,
    program: &'static SemProgram,
    instruction: &CryptoInsn,
    destination: RegisterDesc,
    inputs: &[(RegisterDesc, u128)],
    expected: u128,
) {
    let environment = execute(mnemonic, program, instruction, inputs);
    assert_eq!(
        environment.register(destination),
        Some(&BitVector::from_u128(expected, 128).expect("valid expected vector")),
        "{mnemonic}"
    );
}

const D64: U64x2 = [0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210];
const N64: U64x2 = [0x0f1e_2d3c_4b5a_6978, 0x8877_6655_4433_2211];
const M64: U64x2 = [0x1357_9bdf_2468_ace0, 0x55aa_00ff_cc33_6699];

const D32: U32x4 = [0x0123_4567, 0x89ab_cdef, 0xfedc_ba98, 0x7654_3210];
const N32: U32x4 = [0x0f1e_2d3c, 0x4b5a_6978, 0x8877_6655, 0x4433_2211];
const M32: U32x4 = [0x1357_9bdf, 0x2468_ace0, 0x55aa_00ff, 0xcc33_6699];
const A32: U32x4 = [0xdead_beef, 0x0bad_f00d, 0xc001_d00d, 0xa5a5_5a5a];

#[test]
fn every_live_fixed_width_form_matches_the_independent_oracle() {
    let d = vector(0);
    let n = vector(1);
    let m = vector(2);
    let a = vector(3);
    let v64 = [(d, pack64(D64)), (n, pack64(N64)), (m, pack64(M64))];
    let v32 = [(d, pack32(D32)), (n, pack32(N32)), (m, pack32(M32))];

    check(
        "SHA512H",
        &programs::SHA512H,
        &insn(&[d, n, m], (64, 2)),
        d,
        &v64,
        pack64(sha512h(D64, N64, M64)),
    );
    check(
        "SHA512H2",
        &programs::SHA512H2,
        &insn(&[d, n, m], (64, 2)),
        d,
        &v64,
        pack64(sha512h2(D64, N64, M64)),
    );
    check(
        "SHA512SU0",
        &programs::SHA512SU0,
        &insn(&[d, n], (64, 2)),
        d,
        &v64[..2],
        pack64(sha512su0(D64, N64)),
    );
    check(
        "SHA512SU1",
        &programs::SHA512SU1,
        &insn(&[d, n, m], (64, 2)),
        d,
        &v64,
        pack64(sha512su1(D64, N64, M64)),
    );

    let n_bytes = bytes(pack32(N32));
    let m_bytes = bytes(pack32(M32));
    let a_bytes = bytes(pack32(A32));
    let sources = [(n, pack32(N32)), (m, pack32(M32)), (a, pack32(A32))];
    check(
        "EOR3",
        &programs::EOR3,
        &insn(&[d, n, m, a], (8, 16)),
        d,
        &sources,
        pack8(eor3(n_bytes, m_bytes, a_bytes)),
    );
    check(
        "BCAX",
        &programs::BCAX,
        &insn(&[d, n, m, a], (8, 16)),
        d,
        &sources,
        pack8(bcax(n_bytes, m_bytes, a_bytes)),
    );
    check(
        "RAX1",
        &programs::RAX1,
        &insn(&[d, n, m], (64, 2)),
        d,
        &v64[1..],
        pack64(rax1(N64, M64)),
    );
    check(
        "XAR",
        &programs::XAR,
        &xar_insn(&[d, n, m], 0),
        d,
        &v64[1..],
        pack64(xar(N64, M64, 0).unwrap()),
    );
    check(
        "XAR",
        &programs::XAR,
        &xar_insn(&[d, n, m], 63),
        d,
        &v64[1..],
        pack64(xar(N64, M64, 63).unwrap()),
    );

    let four_sources = [(n, pack32(N32)), (m, pack32(M32)), (a, pack32(A32))];
    check(
        "SM3SS1",
        &programs::SM3SS1,
        &insn(&[d, n, m, a], (32, 4)),
        d,
        &four_sources,
        pack32(sm3ss1(N32, M32, A32)),
    );
    for lane in 0..4_u8 {
        check(
            "SM3TT1A",
            &programs::SM3TT1A,
            &indexed_insn(&[d, n, m], u32::from(lane)),
            d,
            &v32,
            pack32(sm3tt1a(D32, N32, M32, lane).unwrap()),
        );
        check(
            "SM3TT1B",
            &programs::SM3TT1B,
            &indexed_insn(&[d, n, m], u32::from(lane)),
            d,
            &v32,
            pack32(sm3tt1b(D32, N32, M32, lane).unwrap()),
        );
        check(
            "SM3TT2A",
            &programs::SM3TT2A,
            &indexed_insn(&[d, n, m], u32::from(lane)),
            d,
            &v32,
            pack32(sm3tt2a(D32, N32, M32, lane).unwrap()),
        );
        check(
            "SM3TT2B",
            &programs::SM3TT2B,
            &indexed_insn(&[d, n, m], u32::from(lane)),
            d,
            &v32,
            pack32(sm3tt2b(D32, N32, M32, lane).unwrap()),
        );
    }
    check(
        "SM3PARTW1",
        &programs::SM3PARTW1,
        &insn(&[d, n, m], (32, 4)),
        d,
        &v32,
        pack32(sm3partw1(D32, N32, M32)),
    );
    check(
        "SM3PARTW2",
        &programs::SM3PARTW2,
        &insn(&[d, n, m], (32, 4)),
        d,
        &v32,
        pack32(sm3partw2(D32, N32, M32)),
    );
    check(
        "SM4E",
        &programs::SM4E,
        &insn(&[d, n], (32, 4)),
        d,
        &v32[..2],
        pack32(sm4e(D32, N32)),
    );
    check(
        "SM4EKEY",
        &programs::SM4EKEY,
        &insn(&[d, n, m], (32, 4)),
        d,
        &v32[1..],
        pack32(sm4ekey(N32, M32)),
    );
}

#[test]
fn every_live_form_preserves_operand_snapshots_under_full_aliasing() {
    let v = vector(7);
    let x64 = N64;
    let x32 = N32;
    let one64 = [(v, pack64(x64))];
    let one32 = [(v, pack32(x32))];
    let regs2 = [v, v];
    let regs3 = [v, v, v];
    let regs4 = [v, v, v, v];

    check(
        "SHA512H",
        &programs::SHA512H,
        &insn(&regs3, (64, 2)),
        v,
        &one64,
        pack64(sha512h(x64, x64, x64)),
    );
    check(
        "SHA512H2",
        &programs::SHA512H2,
        &insn(&regs3, (64, 2)),
        v,
        &one64,
        pack64(sha512h2(x64, x64, x64)),
    );
    check(
        "SHA512SU0",
        &programs::SHA512SU0,
        &insn(&regs2, (64, 2)),
        v,
        &one64,
        pack64(sha512su0(x64, x64)),
    );
    check(
        "SHA512SU1",
        &programs::SHA512SU1,
        &insn(&regs3, (64, 2)),
        v,
        &one64,
        pack64(sha512su1(x64, x64, x64)),
    );
    check(
        "EOR3",
        &programs::EOR3,
        &insn(&regs4, (8, 16)),
        v,
        &one32,
        pack8(eor3(
            bytes(pack32(x32)),
            bytes(pack32(x32)),
            bytes(pack32(x32)),
        )),
    );
    check(
        "BCAX",
        &programs::BCAX,
        &insn(&regs4, (8, 16)),
        v,
        &one32,
        pack8(bcax(
            bytes(pack32(x32)),
            bytes(pack32(x32)),
            bytes(pack32(x32)),
        )),
    );
    check(
        "RAX1",
        &programs::RAX1,
        &insn(&regs3, (64, 2)),
        v,
        &one64,
        pack64(rax1(x64, x64)),
    );
    check(
        "XAR",
        &programs::XAR,
        &xar_insn(&regs3, 17),
        v,
        &one64,
        pack64(xar(x64, x64, 17).unwrap()),
    );
    check(
        "SM3SS1",
        &programs::SM3SS1,
        &insn(&regs4, (32, 4)),
        v,
        &one32,
        pack32(sm3ss1(x32, x32, x32)),
    );
    check(
        "SM3TT1A",
        &programs::SM3TT1A,
        &indexed_insn(&regs3, 3),
        v,
        &one32,
        pack32(sm3tt1a(x32, x32, x32, 3).unwrap()),
    );
    check(
        "SM3TT1B",
        &programs::SM3TT1B,
        &indexed_insn(&regs3, 2),
        v,
        &one32,
        pack32(sm3tt1b(x32, x32, x32, 2).unwrap()),
    );
    check(
        "SM3TT2A",
        &programs::SM3TT2A,
        &indexed_insn(&regs3, 1),
        v,
        &one32,
        pack32(sm3tt2a(x32, x32, x32, 1).unwrap()),
    );
    check(
        "SM3TT2B",
        &programs::SM3TT2B,
        &indexed_insn(&regs3, 0),
        v,
        &one32,
        pack32(sm3tt2b(x32, x32, x32, 0).unwrap()),
    );
    check(
        "SM3PARTW1",
        &programs::SM3PARTW1,
        &insn(&regs3, (32, 4)),
        v,
        &one32,
        pack32(sm3partw1(x32, x32, x32)),
    );
    check(
        "SM3PARTW2",
        &programs::SM3PARTW2,
        &insn(&regs3, (32, 4)),
        v,
        &one32,
        pack32(sm3partw2(x32, x32, x32)),
    );
    check(
        "SM4E",
        &programs::SM4E,
        &insn(&regs2, (32, 4)),
        v,
        &one32,
        pack32(sm4e(x32, x32)),
    );
    check(
        "SM4EKEY",
        &programs::SM4EKEY,
        &insn(&regs3, (32, 4)),
        v,
        &one32,
        pack32(sm4ekey(x32, x32)),
    );
}
