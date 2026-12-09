//! Concrete execution of the AMD XOP vector family and VPERMIL2PS/PD.
//!
//! The host has no XOP, so each instruction is checked against a software
//! model written directly from AMD64 APM Vol. 4 (26568) / the XOP specification
//! (43479): real encodings are assembled with iced, decoded and lifted through
//! the x86 adapter, executed by the reference emitter, and the destination YMM
//! register (and MXCSR for VFRCZ*) is compared with the model. Both XOP.W
//! operand orders are encoded wherever the instruction has them, so the
//! decoder's operand swap is exercised along with the semantics.

#![cfg(target_arch = "x86_64")]

use architectura::reference::{
    BitVector, ChoiceEnvironment, ConcreteEnvironment, EnvironmentError, FloatingPointEnvironment,
    FloatingPointRequest, MemoryEnvironment, OpaqueEnvironment, OpaqueInvocation,
    ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig, RegisterEnvironment,
};
use architectura::x86::decode::{sem_index, IcedX86Decoder};
use architectura::x86::{coverage, profile_of, regmap, LONG64, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    lookup, BinaryMode, ChoiceContext, ChoiceSpec, DecodeContext, DecodeFeature,
    Decoder as ArchDecoder, EnabledFeatures, FpOp, FpUnOp, InsnView, LiftCtx, MemoryAccessRequest,
    NoDecodeState, NoState, RegisterDesc, RegisterId, RegisterRole, RegisterWritePolicy,
    ResourceLimits, RoundMode, SemanticCoverage,
};
use iced_x86::{Code, Encoder, Instruction, Register};

const MXCSR_DEFAULT: u32 = 0x1F80;
const MXCSR_ROUND_DOWN: u32 = 0x1F80 | (1 << 13);
const IE: u32 = 1 << 0;
const DE: u32 = 1 << 1;

const FP_INVALID: u32 = 1 << 0;
const FP_INEXACT: u32 = 1 << 4;
const FP_SUBNORMAL: u32 = 1 << 5;

type Ymm = [u8; 32];

// ── environment ───────────────────────────────────────────────────────────

/// YMM file + MXCSR with x86 sub-register aliasing, and an IEEE oracle for the
/// two operations the VFRCZ programs request: truncation toward zero and
/// subtraction.
struct XopEnv {
    inner: ConcreteEnvironment,
    ymm: [Ymm; 16],
    mxcsr: u32,
}

fn env_fail(detail: &str) -> EnvironmentError {
    EnvironmentError::failure("xop test environment", detail.to_string())
}

fn vec_index(register: RegisterDesc) -> Option<usize> {
    (register.id.role == RegisterRole::Physical
        && (regmap::VEC_BASE..regmap::VEC_BASE + 16).contains(&register.id.cid))
    .then(|| (register.id.cid - regmap::VEC_BASE) as usize)
}

fn is_mxcsr(register: RegisterDesc) -> bool {
    register.id == RegisterId::system(regmap::MXCSR, regmap::ARCH)
}

fn bytes_to_bitvector(bytes: &[u8]) -> BitVector {
    let limbs: Vec<u64> = bytes
        .chunks(8)
        .map(|chunk| {
            let mut limb = [0u8; 8];
            limb[..chunk.len()].copy_from_slice(chunk);
            u64::from_le_bytes(limb)
        })
        .collect();
    BitVector::from_limbs((bytes.len() * 8) as u16, &limbs).expect("vector width")
}

impl RegisterEnvironment for XopEnv {
    fn read_register(&mut self, register: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        if let Some(index) = vec_index(register) {
            let bytes = usize::from(register.bits / 8);
            return Ok(bytes_to_bitvector(&self.ymm[index][..bytes]));
        }
        if is_mxcsr(register) {
            return BitVector::from_u64(u64::from(self.mxcsr), register.bits)
                .map_err(|_| env_fail("MXCSR width"));
        }
        self.inner.read_register(register)
    }

    fn write_register(
        &mut self,
        register: RegisterDesc,
        value: &BitVector,
        policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        if let Some(index) = vec_index(register) {
            let previous = self.read_register(register)?;
            let mut bytes = Vec::new();
            for limb in value.limbs() {
                bytes.extend_from_slice(&limb.to_le_bytes());
            }
            let count = usize::from(register.bits / 8);
            if policy == RegisterWritePolicy::ZeroUpper {
                self.ymm[index] = [0; 32];
            }
            self.ymm[index][..count].copy_from_slice(&bytes[..count]);
            return Ok(Some(previous));
        }
        if is_mxcsr(register) {
            let previous = self.read_register(register)?;
            self.mxcsr = value.low_u64() as u32;
            return Ok(Some(previous));
        }
        self.inner.write_register(register, value, policy)
    }
}

impl MemoryEnvironment for XopEnv {
    fn load_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.inner.load_memory(address, request)
    }
    fn store_memory(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.inner.store_memory(address, value, request)
    }
}

impl ChoiceEnvironment for XopEnv {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        self.inner.choose(spec, context)
    }
}

impl OpaqueEnvironment for XopEnv {
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        self.inner.invoke_opaque(invocation)
    }
}

/// One IEEE binary format, by width.
#[derive(Clone, Copy)]
struct Format {
    bits: u16,
    mantissa: u32,
}

impl Format {
    fn of(bits: u16) -> Self {
        match bits {
            32 => Self { bits, mantissa: 23 },
            64 => Self { bits, mantissa: 52 },
            _ => panic!("unexpected FP width {bits}"),
        }
    }
    fn exponent_mask(self) -> u64 {
        ((1u64 << (self.bits as u32 - 1 - self.mantissa)) - 1) << self.mantissa
    }
    fn mantissa_mask(self) -> u64 {
        (1u64 << self.mantissa) - 1
    }
    fn quiet_bit(self) -> u64 {
        1u64 << (self.mantissa - 1)
    }
    fn sign_bit(self) -> u64 {
        1u64 << (self.bits - 1)
    }
    fn is_nan(self, x: u64) -> bool {
        x & self.exponent_mask() == self.exponent_mask() && x & self.mantissa_mask() != 0
    }
    fn is_snan(self, x: u64) -> bool {
        self.is_nan(x) && x & self.quiet_bit() == 0
    }
    fn is_inf(self, x: u64) -> bool {
        x & self.exponent_mask() == self.exponent_mask() && x & self.mantissa_mask() == 0
    }
    fn is_subnormal(self, x: u64) -> bool {
        x & self.exponent_mask() == 0 && x & self.mantissa_mask() != 0
    }
    fn default_nan(self) -> u64 {
        self.sign_bit() | self.exponent_mask() | self.quiet_bit()
    }
    fn to_f64(self, x: u64) -> f64 {
        if self.bits == 32 {
            f64::from(f32::from_bits(x as u32))
        } else {
            f64::from_bits(x)
        }
    }
    fn encode_f64(self, x: f64) -> u64 {
        if self.bits == 32 {
            u64::from((x as f32).to_bits())
        } else {
            x.to_bits()
        }
    }
}

impl XopEnv {
    fn dynamic(&self, round: RoundMode) -> RoundMode {
        if round != RoundMode::Dynamic {
            return round;
        }
        match (self.mxcsr >> 13) & 3 {
            0 => RoundMode::Nearest,
            1 => RoundMode::Down,
            2 => RoundMode::Up,
            _ => RoundMode::Zero,
        }
    }
}

impl FloatingPointEnvironment for XopEnv {
    fn evaluate_fp(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.evaluate_fp_with_status(request)
            .map(|(value, _)| value)
    }

    fn evaluate_fp_with_status(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<(BitVector, u32), EnvironmentError> {
        assert_eq!(
            self.mxcsr & ((1 << 6) | (1 << 15)),
            0,
            "the test keeps DAZ and FZ clear"
        );
        let (value, bits, status) = match request {
            FloatingPointRequest::Unary {
                op: FpUnOp::Round(_),
                value,
                bits,
                round,
            } => {
                assert_eq!(self.dynamic(*round), RoundMode::Zero, "VFRCZ truncates");
                let format = Format::of(*bits);
                let x = value.low_u64();
                let mut status = 0;
                if format.is_subnormal(x) {
                    status |= FP_SUBNORMAL;
                }
                let out = if format.is_nan(x) {
                    if format.is_snan(x) {
                        status |= FP_INVALID;
                    }
                    x | format.quiet_bit()
                } else if format.is_inf(x) {
                    x
                } else {
                    let real = format.to_f64(x);
                    let truncated = real.trunc();
                    if truncated != real {
                        status |= FP_INEXACT;
                    }
                    // Keep the sign of a zero truncation.
                    let bits = format.encode_f64(truncated);
                    if truncated == 0.0 {
                        x & format.sign_bit()
                    } else {
                        bits
                    }
                };
                (out, *bits, status)
            }
            FloatingPointRequest::Binary {
                op: FpOp::Sub,
                left,
                right,
                bits,
                round,
            } => {
                let format = Format::of(*bits);
                let (a, b) = (left.low_u64(), right.low_u64());
                let mut status = 0;
                if format.is_subnormal(a) || format.is_subnormal(b) {
                    status |= FP_SUBNORMAL;
                }
                let out = if format.is_nan(a) || format.is_nan(b) {
                    if format.is_snan(a) || format.is_snan(b) {
                        status |= FP_INVALID;
                    }
                    // x86 SSE: the first NaN source wins, quieted.
                    if format.is_nan(a) {
                        a | format.quiet_bit()
                    } else {
                        b | format.quiet_bit()
                    }
                } else if format.is_inf(a) && format.is_inf(b) && a == b {
                    status |= FP_INVALID;
                    format.default_nan()
                } else {
                    let (x, y) = (format.to_f64(a), format.to_f64(b));
                    let difference = x - y;
                    if difference == 0.0 && x == y {
                        // Opposite-signed zeros keep the minuend's sign; an
                        // exact cancellation is -0 only under round-down.
                        let negative = if x == 0.0 && a != b {
                            a & format.sign_bit() != 0
                        } else {
                            self.dynamic(*round) == RoundMode::Down
                        };
                        if negative {
                            format.sign_bit()
                        } else {
                            0
                        }
                    } else {
                        let out = format.encode_f64(difference);
                        // Every subtraction this test issues is exact.
                        assert_eq!(format.to_f64(out), difference, "exact difference");
                        out
                    }
                };
                (out, *bits, status)
            }
            other => {
                return Err(EnvironmentError::unsupported(
                    "floating point",
                    format!("outside the VFRCZ oracle: {other:?}"),
                ))
            }
        };
        let value = BitVector::from_u64(value, bits).map_err(|_| env_fail("FP width"))?;
        Ok((value, status))
    }
}

// ── harness ───────────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug)]
enum Op {
    Reg(usize),
    Imm(u32),
}

fn xmm(index: usize) -> Register {
    Register::XMM0 + index as u32
}

fn ymm(index: usize) -> Register {
    Register::YMM0 + index as u32
}

fn assemble(code: Code, ops: &[Op], wide: bool) -> Vec<u8> {
    let reg = |op: Op| match op {
        Op::Reg(index) if wide => ymm(index),
        Op::Reg(index) => xmm(index),
        Op::Imm(_) => unreachable!(),
    };
    let imm = |op: Op| match op {
        Op::Imm(value) => value,
        Op::Reg(_) => unreachable!(),
    };
    let instruction = match ops {
        [a, b] => Instruction::with2(code, reg(*a), reg(*b)),
        [a, b, Op::Imm(_)] => Instruction::with3(code, reg(*a), reg(*b), imm(ops[2])),
        [a, b, c] => Instruction::with3(code, reg(*a), reg(*b), reg(*c)),
        [a, b, c, Op::Imm(_)] => Instruction::with4(code, reg(*a), reg(*b), reg(*c), imm(ops[3])),
        [a, b, c, d] => Instruction::with4(code, reg(*a), reg(*b), reg(*c), reg(*d)),
        [a, b, c, d, _] => {
            Instruction::with5(code, reg(*a), reg(*b), reg(*c), reg(*d), imm(ops[4]))
        }
        _ => panic!("unexpected operand shape"),
    }
    .expect("valid operand shape");
    let mut encoder = Encoder::new(64);
    encoder.encode(&instruction, 0x1000).expect("encodes");
    encoder.take_buffer()
}

fn decode_context() -> DecodeContext<NoDecodeState> {
    DecodeContext::for_manifest(
        &X86_MANIFEST,
        LONG64,
        EnabledFeatures::try_from_iter(
            (0..X86_MANIFEST.extensions.len())
                .map(|id| DecodeFeature(u16::try_from(id).expect("extension id fits"))),
            &ResourceLimits::STANDARD,
        )
        .expect("feature set"),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .expect("long64 decode context")
}

/// Execute one instruction from `start`, returning the final YMM file and MXCSR.
fn execute(code: Code, ops: &[Op], wide: bool, start: &[Ymm; 16], mxcsr: u32) -> ([Ymm; 16], u32) {
    let bytes = assemble(code, ops, wide);
    let decoded = IcedX86Decoder
        .decode(&bytes, 0x1000, &decode_context())
        .expect("decodes")
        .instruction;
    assert_eq!(
        decoded.instruction().code(),
        code,
        "{bytes:02x?} round-trips"
    );
    let index = sem_index(decoded.instruction()).expect("XOP encodings resolve");
    let entry = lookup(X86_SEMANTICS, index).expect("table row");
    let fidelity = coverage::audited_fidelity_for_form(entry, true);
    assert_eq!(
        fidelity.coverage,
        SemanticCoverage::Exact,
        "{code:?} is admitted exact"
    );

    let mut environment = XopEnv {
        inner: ConcreteEnvironment::new(),
        ymm: *start,
        mxcsr,
    };
    for (cid, value) in [
        (regmap::CR_BASE, 0),
        (regmap::CR_BASE + 4, (1 << 10) | (1 << 18)),
        (regmap::XCR0, 7),
    ] {
        environment
            .inner
            .set_register(
                regmap::system(cid, 64),
                BitVector::from_u64(value, 64).unwrap(),
            )
            .unwrap();
    }
    let mut emitter = ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
    let mut arch_state = NoState;
    let control = {
        let mut context = LiftCtx {
            emitter: &mut emitter,
            arch: &X86_MANIFEST,
            mode: LONG64,
            profile: profile_of(LONG64).expect("long64 profile"),
            insn_va: decoded.address(),
            next_va: decoded.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut arch_state,
        };
        architectura::x86::lift(&mut context, &decoded, entry)
    };
    let execution = emitter.finish_vm(control);
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{code:?}: {:?}",
        execution.completion
    );
    (environment.ymm, environment.mxcsr)
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn file(&mut self) -> [Ymm; 16] {
        let mut file = [[0u8; 32]; 16];
        for register in &mut file {
            for chunk in register.chunks_mut(8) {
                chunk.copy_from_slice(&self.next().to_le_bytes());
            }
        }
        file
    }
}

fn lane(v: &Ymm, bits: usize, index: usize) -> u64 {
    let bytes = bits / 8;
    let mut out = [0u8; 8];
    out[..bytes].copy_from_slice(&v[index * bytes..(index + 1) * bytes]);
    u64::from_le_bytes(out)
}

fn set_lane(v: &mut Ymm, bits: usize, index: usize, value: u64) {
    let bytes = bits / 8;
    v[index * bytes..(index + 1) * bytes].copy_from_slice(&value.to_le_bytes()[..bytes]);
}

fn sext(value: u64, bits: usize) -> i64 {
    let shift = 64 - bits;
    ((value << shift) as i64) >> shift
}

fn mask(bits: usize) -> u64 {
    if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

/// Destination YMM after a 128-bit write: the upper half is cleared.
fn xmm_result(f: impl Fn(&mut Ymm)) -> Ymm {
    let mut out = [0u8; 32];
    f(&mut out);
    out
}

fn check(code: Code, ops: &[Op], wide: bool, start: &[Ymm; 16], expected: Ymm) {
    let (file, _) = execute(code, ops, wide, start, MXCSR_DEFAULT);
    assert_eq!(file[0], expected, "{code:?} {ops:?}");
}

const SEEDS: [u64; 6] = [
    0x9E37_79B9_7F4A_7C15,
    0x0123_4567_89AB_CDEF,
    0xDEAD_BEEF_CAFE_F00D,
    0x5555_AAAA_3333_CCCC,
    0x0F0F_F0F0_1234_8765,
    0x7FFF_8000_0001_FFFE,
];

// ── tests ─────────────────────────────────────────────────────────────────

#[test]
fn vpcmov_selects_bitwise_in_both_operand_orders_and_widths() {
    for seed in SEEDS {
        let start = Rng(seed).file();
        for (code, wide) in [
            (Code::XOP_Vpcmov_xmm_xmm_xmmm128_xmm, false),
            (Code::XOP_Vpcmov_xmm_xmm_xmm_xmmm128, false),
            (Code::XOP_Vpcmov_ymm_ymm_ymmm256_ymm, true),
            (Code::XOP_Vpcmov_ymm_ymm_ymm_ymmm256, true),
        ] {
            let width = if wide { 32 } else { 16 };
            let mut expected = [0u8; 32];
            for (byte, out) in expected.iter_mut().enumerate().take(width) {
                let (a, b, s) = (start[1][byte], start[2][byte], start[3][byte]);
                *out = (a & s) | (b & !s);
            }
            check(
                code,
                &[Op::Reg(0), Op::Reg(1), Op::Reg(2), Op::Reg(3)],
                wide,
                &start,
                expected,
            );
        }
    }
}

fn pperm_model(src1: &Ymm, src2: &Ymm, selector: &Ymm) -> Ymm {
    xmm_result(|out| {
        for byte in 0..16 {
            let control = selector[byte];
            let index = usize::from(control & 0x1F);
            let source = if index < 16 {
                src1[index]
            } else {
                src2[index - 16]
            };
            out[byte] = match control >> 5 {
                0 => source,
                1 => !source,
                2 => source.reverse_bits(),
                3 => (!source).reverse_bits(),
                4 => 0x00,
                5 => 0xFF,
                6 => ((source as i8) >> 7) as u8,
                _ => !(((source as i8) >> 7) as u8),
            };
        }
    })
}

#[test]
fn vpperm_applies_every_selector_operation() {
    for seed in SEEDS {
        let mut start = Rng(seed).file();
        // Make sure each of the eight operations appears.
        for (byte, slot) in start[3].iter_mut().enumerate().take(8) {
            *slot = (*slot & 0x1F) | ((byte as u8) << 5);
        }
        let expected = pperm_model(&start[1], &start[2], &start[3]);
        for code in [
            Code::XOP_Vpperm_xmm_xmm_xmmm128_xmm,
            Code::XOP_Vpperm_xmm_xmm_xmm_xmmm128,
        ] {
            check(
                code,
                &[Op::Reg(0), Op::Reg(1), Op::Reg(2), Op::Reg(3)],
                false,
                &start,
                expected,
            );
        }
    }
}

#[test]
fn vpcom_evaluates_every_predicate_signed_and_unsigned() {
    let families = [
        (Code::XOP_Vpcomb_xmm_xmm_xmmm128_imm8, 8, true),
        (Code::XOP_Vpcomw_xmm_xmm_xmmm128_imm8, 16, true),
        (Code::XOP_Vpcomd_xmm_xmm_xmmm128_imm8, 32, true),
        (Code::XOP_Vpcomq_xmm_xmm_xmmm128_imm8, 64, true),
        (Code::XOP_Vpcomub_xmm_xmm_xmmm128_imm8, 8, false),
        (Code::XOP_Vpcomuw_xmm_xmm_xmmm128_imm8, 16, false),
        (Code::XOP_Vpcomud_xmm_xmm_xmmm128_imm8, 32, false),
        (Code::XOP_Vpcomuq_xmm_xmm_xmmm128_imm8, 64, false),
    ];
    for seed in SEEDS {
        let mut rng = Rng(seed);
        let mut start = rng.file();
        // Equal lanes too, so EQ/LE/GE see both outcomes.
        let equal = start[1];
        start[2][..4].copy_from_slice(&equal[..4]);
        for &(code, bits, signed) in &families {
            for predicate in 0u32..8 {
                let imm = predicate | (rng.next() as u32 & 0xF8);
                let expected = xmm_result(|out| {
                    for index in 0..128 / bits {
                        let (a, b) = (lane(&start[1], bits, index), lane(&start[2], bits, index));
                        let ordering = if signed {
                            sext(a, bits).cmp(&sext(b, bits))
                        } else {
                            a.cmp(&b)
                        };
                        let truth = match predicate {
                            0 => ordering.is_lt(),
                            1 => ordering.is_le(),
                            2 => ordering.is_gt(),
                            3 => ordering.is_ge(),
                            4 => ordering.is_eq(),
                            5 => ordering.is_ne(),
                            6 => false,
                            _ => true,
                        };
                        set_lane(out, bits, index, if truth { mask(bits) } else { 0 });
                    }
                });
                check(
                    code,
                    &[Op::Reg(0), Op::Reg(1), Op::Reg(2), Op::Imm(imm)],
                    false,
                    &start,
                    expected,
                );
            }
        }
    }
}

#[test]
fn horizontal_add_and_subtract_widen_exactly() {
    let adds = [
        (Code::XOP_Vphaddbw_xmm_xmmm128, 8, 16, true),
        (Code::XOP_Vphaddbd_xmm_xmmm128, 8, 32, true),
        (Code::XOP_Vphaddbq_xmm_xmmm128, 8, 64, true),
        (Code::XOP_Vphaddwd_xmm_xmmm128, 16, 32, true),
        (Code::XOP_Vphaddwq_xmm_xmmm128, 16, 64, true),
        (Code::XOP_Vphadddq_xmm_xmmm128, 32, 64, true),
        (Code::XOP_Vphaddubw_xmm_xmmm128, 8, 16, false),
        (Code::XOP_Vphaddubd_xmm_xmmm128, 8, 32, false),
        (Code::XOP_Vphaddubq_xmm_xmmm128, 8, 64, false),
        (Code::XOP_Vphadduwd_xmm_xmmm128, 16, 32, false),
        (Code::XOP_Vphadduwq_xmm_xmmm128, 16, 64, false),
        (Code::XOP_Vphaddudq_xmm_xmmm128, 32, 64, false),
    ];
    let subs = [
        (Code::XOP_Vphsubbw_xmm_xmmm128, 8, 16),
        (Code::XOP_Vphsubwd_xmm_xmmm128, 16, 32),
        (Code::XOP_Vphsubdq_xmm_xmmm128, 32, 64),
    ];
    for seed in SEEDS {
        let start = Rng(seed).file();
        for &(code, from, to, signed) in &adds {
            let group = to / from;
            let expected = xmm_result(|out| {
                for index in 0..128 / to {
                    let mut sum: i128 = 0;
                    for part in 0..group {
                        let value = lane(&start[1], from, index * group + part);
                        sum += if signed {
                            i128::from(sext(value, from))
                        } else {
                            i128::from(value)
                        };
                    }
                    set_lane(out, to, index, (sum as u64) & mask(to));
                }
            });
            check(code, &[Op::Reg(0), Op::Reg(1)], false, &start, expected);
        }
        for &(code, from, to) in &subs {
            let expected = xmm_result(|out| {
                for index in 0..128 / to {
                    let even = sext(lane(&start[1], from, 2 * index), from);
                    let odd = sext(lane(&start[1], from, 2 * index + 1), from);
                    set_lane(out, to, index, (even.wrapping_sub(odd) as u64) & mask(to));
                }
            });
            check(code, &[Op::Reg(0), Op::Reg(1)], false, &start, expected);
        }
    }
}

fn saturate(value: i128, bits: usize) -> u64 {
    let max = (1i128 << (bits - 1)) - 1;
    let min = -(1i128 << (bits - 1));
    (value.clamp(min, max) as u64) & mask(bits)
}

#[test]
fn multiply_accumulate_wraps_or_saturates_per_apm() {
    // (code, product source width, accumulator width, source index of lane n
    // as (stride, first), saturate, pair-sum)
    let cases: [(Code, usize, usize, usize, usize, bool, bool); 12] = [
        (
            Code::XOP_Vpmacsww_xmm_xmm_xmmm128_xmm,
            16,
            16,
            1,
            0,
            false,
            false,
        ),
        (
            Code::XOP_Vpmacssww_xmm_xmm_xmmm128_xmm,
            16,
            16,
            1,
            0,
            true,
            false,
        ),
        (
            Code::XOP_Vpmacsdd_xmm_xmm_xmmm128_xmm,
            32,
            32,
            1,
            0,
            false,
            false,
        ),
        (
            Code::XOP_Vpmacssdd_xmm_xmm_xmmm128_xmm,
            32,
            32,
            1,
            0,
            true,
            false,
        ),
        (
            Code::XOP_Vpmacswd_xmm_xmm_xmmm128_xmm,
            16,
            32,
            2,
            1,
            false,
            false,
        ),
        (
            Code::XOP_Vpmacsswd_xmm_xmm_xmmm128_xmm,
            16,
            32,
            2,
            1,
            true,
            false,
        ),
        (
            Code::XOP_Vpmacsdql_xmm_xmm_xmmm128_xmm,
            32,
            64,
            2,
            0,
            false,
            false,
        ),
        (
            Code::XOP_Vpmacssdql_xmm_xmm_xmmm128_xmm,
            32,
            64,
            2,
            0,
            true,
            false,
        ),
        (
            Code::XOP_Vpmacsdqh_xmm_xmm_xmmm128_xmm,
            32,
            64,
            2,
            1,
            false,
            false,
        ),
        (
            Code::XOP_Vpmacssdqh_xmm_xmm_xmmm128_xmm,
            32,
            64,
            2,
            1,
            true,
            false,
        ),
        (
            Code::XOP_Vpmadcswd_xmm_xmm_xmmm128_xmm,
            16,
            32,
            2,
            0,
            false,
            true,
        ),
        (
            Code::XOP_Vpmadcsswd_xmm_xmm_xmmm128_xmm,
            16,
            32,
            2,
            0,
            true,
            true,
        ),
    ];
    for seed in SEEDS {
        let mut start = Rng(seed).file();
        // Extreme operands so the saturating forms clamp both ways.
        let [_, ref mut src1, ref mut src2, ..] = start;
        for (byte, (a, b)) in src1.iter_mut().zip(src2.iter_mut()).enumerate().take(4) {
            let value = if byte % 2 == 1 { 0x80 } else { 0x00 };
            *a = value;
            *b = value;
        }
        start[3][..8].copy_from_slice(&[0xFF, 0xFF, 0xFF, 0x7F, 0xFF, 0xFF, 0xFF, 0x7F]);
        for &(code, from, to, stride, first, saturating, pairs) in &cases {
            let expected = xmm_result(|out| {
                for index in 0..128 / to {
                    let product = |element: usize| {
                        i128::from(sext(lane(&start[1], from, element), from))
                            * i128::from(sext(lane(&start[2], from, element), from))
                    };
                    let mut sum = product(index * stride + first);
                    if pairs {
                        sum += product(index * stride + first + 1);
                    }
                    sum += i128::from(sext(lane(&start[3], to, index), to));
                    let value = if saturating {
                        saturate(sum, to)
                    } else {
                        (sum as u64) & mask(to)
                    };
                    set_lane(out, to, index, value);
                }
            });
            check(
                code,
                &[Op::Reg(0), Op::Reg(1), Op::Reg(2), Op::Reg(3)],
                false,
                &start,
                expected,
            );
        }
    }
}

fn rotate(value: u64, count: i64, bits: usize) -> u64 {
    let amount = count.rem_euclid(bits as i64) as u32;
    let value = value & mask(bits);
    if amount == 0 {
        value
    } else {
        ((value << amount) | (value >> (bits as u32 - amount))) & mask(bits)
    }
}

fn shift(value: u64, count: i64, bits: usize, arithmetic: bool) -> u64 {
    let magnitude = count.unsigned_abs() as usize;
    if count >= 0 {
        if magnitude >= bits {
            0
        } else {
            (value << magnitude) & mask(bits)
        }
    } else if arithmetic {
        let signed = sext(value, bits);
        ((signed >> magnitude.min(bits - 1)) as u64) & mask(bits)
    } else if magnitude >= bits {
        0
    } else {
        (value & mask(bits)) >> magnitude
    }
}

#[test]
fn rotates_and_shifts_take_a_signed_low_byte_count() {
    let rotates = [
        (
            Code::XOP_Vprotb_xmm_xmmm128_xmm,
            Code::XOP_Vprotb_xmm_xmm_xmmm128,
            Code::XOP_Vprotb_xmm_xmmm128_imm8,
            8,
        ),
        (
            Code::XOP_Vprotw_xmm_xmmm128_xmm,
            Code::XOP_Vprotw_xmm_xmm_xmmm128,
            Code::XOP_Vprotw_xmm_xmmm128_imm8,
            16,
        ),
        (
            Code::XOP_Vprotd_xmm_xmmm128_xmm,
            Code::XOP_Vprotd_xmm_xmm_xmmm128,
            Code::XOP_Vprotd_xmm_xmmm128_imm8,
            32,
        ),
        (
            Code::XOP_Vprotq_xmm_xmmm128_xmm,
            Code::XOP_Vprotq_xmm_xmm_xmmm128,
            Code::XOP_Vprotq_xmm_xmmm128_imm8,
            64,
        ),
    ];
    let shifts = [
        (
            Code::XOP_Vpshlb_xmm_xmmm128_xmm,
            Code::XOP_Vpshlb_xmm_xmm_xmmm128,
            8,
            false,
        ),
        (
            Code::XOP_Vpshlw_xmm_xmmm128_xmm,
            Code::XOP_Vpshlw_xmm_xmm_xmmm128,
            16,
            false,
        ),
        (
            Code::XOP_Vpshld_xmm_xmmm128_xmm,
            Code::XOP_Vpshld_xmm_xmm_xmmm128,
            32,
            false,
        ),
        (
            Code::XOP_Vpshlq_xmm_xmmm128_xmm,
            Code::XOP_Vpshlq_xmm_xmm_xmmm128,
            64,
            false,
        ),
        (
            Code::XOP_Vpshab_xmm_xmmm128_xmm,
            Code::XOP_Vpshab_xmm_xmm_xmmm128,
            8,
            true,
        ),
        (
            Code::XOP_Vpshaw_xmm_xmmm128_xmm,
            Code::XOP_Vpshaw_xmm_xmm_xmmm128,
            16,
            true,
        ),
        (
            Code::XOP_Vpshad_xmm_xmmm128_xmm,
            Code::XOP_Vpshad_xmm_xmm_xmmm128,
            32,
            true,
        ),
        (
            Code::XOP_Vpshaq_xmm_xmmm128_xmm,
            Code::XOP_Vpshaq_xmm_xmm_xmmm128,
            64,
            true,
        ),
    ];
    for seed in SEEDS {
        let mut rng = Rng(seed);
        let mut start = rng.file();
        // Small counts of both signs in the low bytes, alongside the random
        // (mostly out-of-range) ones elsewhere.
        for (byte, value) in [0u8, 1, 7, 0xFF, 0xF9, 0x80, 3, 0xFD].iter().enumerate() {
            start[2][byte * 2] = *value;
        }
        let (src, count) = (&start[1], &start[2]);
        for &(w0, w1, immediate, bits) in &rotates {
            let expected = xmm_result(|out| {
                for index in 0..128 / bits {
                    let count = sext(lane(count, bits, index) & 0xFF, 8);
                    set_lane(
                        out,
                        bits,
                        index,
                        rotate(lane(src, bits, index), count, bits),
                    );
                }
            });
            check(
                w0,
                &[Op::Reg(0), Op::Reg(1), Op::Reg(2)],
                false,
                &start,
                expected,
            );
            check(
                w1,
                &[Op::Reg(0), Op::Reg(1), Op::Reg(2)],
                false,
                &start,
                expected,
            );
            let imm = rng.next() as u8;
            let expected = xmm_result(|out| {
                for index in 0..128 / bits {
                    let value = rotate(lane(src, bits, index), i64::from(imm as i8), bits);
                    set_lane(out, bits, index, value);
                }
            });
            check(
                immediate,
                &[Op::Reg(0), Op::Reg(1), Op::Imm(u32::from(imm))],
                false,
                &start,
                expected,
            );
        }
        for &(w0, w1, bits, arithmetic) in &shifts {
            let expected = xmm_result(|out| {
                for index in 0..128 / bits {
                    let count = sext(lane(count, bits, index) & 0xFF, 8);
                    set_lane(
                        out,
                        bits,
                        index,
                        shift(lane(src, bits, index), count, bits, arithmetic),
                    );
                }
            });
            check(
                w0,
                &[Op::Reg(0), Op::Reg(1), Op::Reg(2)],
                false,
                &start,
                expected,
            );
            check(
                w1,
                &[Op::Reg(0), Op::Reg(1), Op::Reg(2)],
                false,
                &start,
                expected,
            );
        }
    }
}

fn permil2_model(src1: &Ymm, src2: &Ymm, selector: &Ymm, m2z: u32, bits: usize, wide: bool) -> Ymm {
    let mut out = [0u8; 32];
    let per_lane = 128 / bits;
    let total = if wide { 256 / bits } else { per_lane };
    for index in 0..total {
        let base = index / per_lane * per_lane;
        let control = lane(selector, bits, index);
        let pick = if bits == 32 {
            control & 7
        } else {
            (control >> 1) & 3
        } as usize;
        let value = if pick < per_lane {
            lane(src1, bits, base + pick)
        } else {
            lane(src2, bits, base + pick - per_lane)
        };
        let matched = (control >> 3) & 1 == 1;
        let zero = match m2z {
            2 => matched,
            3 => !matched,
            _ => false,
        };
        set_lane(&mut out, bits, index, if zero { 0 } else { value });
    }
    out
}

#[test]
fn vpermil2_selects_two_source_elements_with_match_to_zero() {
    let codes = [
        (Code::VEX_Vpermil2ps_xmm_xmm_xmmm128_xmm_imm4, 32, false),
        (Code::VEX_Vpermil2ps_xmm_xmm_xmm_xmmm128_imm4, 32, false),
        (Code::VEX_Vpermil2ps_ymm_ymm_ymmm256_ymm_imm4, 32, true),
        (Code::VEX_Vpermil2ps_ymm_ymm_ymm_ymmm256_imm4, 32, true),
        (Code::VEX_Vpermil2pd_xmm_xmm_xmmm128_xmm_imm4, 64, false),
        (Code::VEX_Vpermil2pd_xmm_xmm_xmm_xmmm128_imm4, 64, false),
        (Code::VEX_Vpermil2pd_ymm_ymm_ymmm256_ymm_imm4, 64, true),
        (Code::VEX_Vpermil2pd_ymm_ymm_ymm_ymmm256_imm4, 64, true),
    ];
    for seed in SEEDS {
        let start = Rng(seed).file();
        for &(code, bits, wide) in &codes {
            for m2z in 0u32..4 {
                let expected = permil2_model(&start[1], &start[2], &start[3], m2z, bits, wide);
                check(
                    code,
                    &[Op::Reg(0), Op::Reg(1), Op::Reg(2), Op::Reg(3), Op::Imm(m2z)],
                    wide,
                    &start,
                    expected,
                );
            }
        }
    }
}

/// The APM's VFRCZ definition: fraction with the input's sign; an integer or
/// zero gives a zero whose sign follows MXCSR.RC (-0 only under round-down);
/// infinity is invalid (default NaN); a QNaN passes silently; an SNaN is
/// invalid and quieted; a denormal operand reports DE and is its own fraction.
fn frcz_model(bits: usize, x: u64, round_down: bool) -> (u64, u32) {
    let format = Format::of(bits as u16);
    if format.is_nan(x) {
        let flags = if format.is_snan(x) { IE } else { 0 };
        return (x | format.quiet_bit(), flags);
    }
    if format.is_inf(x) {
        return (format.default_nan(), IE);
    }
    let flags = if format.is_subnormal(x) { DE } else { 0 };
    let real = format.to_f64(x);
    let fraction = real.fract();
    if fraction == 0.0 {
        return (if round_down { format.sign_bit() } else { 0 }, flags);
    }
    (format.encode_f64(fraction), flags)
}

fn frcz_inputs32() -> Vec<u64> {
    [
        1.75f32,
        -2.25,
        3.0,
        -0.0,
        0.0,
        0.5,
        -1e-3,
        8_388_607.5,
        1e30,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(1),
        f32::from_bits(0x8000_0003),
        f32::from_bits(0x7FC0_1234),
        f32::from_bits(0x7F80_0001),
        -7.0,
    ]
    .iter()
    .map(|value| u64::from(value.to_bits()))
    .collect()
}

fn frcz_inputs64() -> Vec<u64> {
    [
        1.75f64,
        -2.25,
        3.0,
        -0.0,
        0.0,
        0.5,
        -1e-3,
        4_503_599_627_370_495.5,
        1e300,
        f64::INFINITY,
        f64::from_bits(1),
        f64::from_bits(0x7FF8_0000_0000_1234),
        f64::from_bits(0x7FF0_0000_0000_0001),
        -7.0,
        123.0625,
        -0.125,
    ]
    .iter()
    .map(|value| value.to_bits())
    .collect()
}

#[test]
fn vfrcz_extracts_fractions_and_binds_mxcsr_status() {
    for round_down in [false, true] {
        let mxcsr = if round_down {
            MXCSR_ROUND_DOWN
        } else {
            MXCSR_DEFAULT
        };
        for (bits, inputs) in [(32usize, frcz_inputs32()), (64, frcz_inputs64())] {
            let (packed_xmm, packed_ymm, scalar) = if bits == 32 {
                (
                    Code::XOP_Vfrczps_xmm_xmmm128,
                    Code::XOP_Vfrczps_ymm_ymmm256,
                    Code::XOP_Vfrczss_xmm_xmmm32,
                )
            } else {
                (
                    Code::XOP_Vfrczpd_xmm_xmmm128,
                    Code::XOP_Vfrczpd_ymm_ymmm256,
                    Code::XOP_Vfrczsd_xmm_xmmm64,
                )
            };
            let per_ymm = 256 / bits;
            for chunk in inputs.chunks(per_ymm) {
                let mut start = Rng(0x1357_9BDF_2468_ACE0).file();
                for (index, &value) in chunk.iter().enumerate() {
                    set_lane(&mut start[1], bits, index, value);
                }
                for (code, wide) in [(packed_xmm, false), (packed_ymm, true)] {
                    let lanes = if wide { per_ymm } else { per_ymm / 2 };
                    let mut expected = [0u8; 32];
                    let mut flags = 0;
                    for index in 0..lanes {
                        let (value, raised) =
                            frcz_model(bits, lane(&start[1], bits, index), round_down);
                        set_lane(&mut expected, bits, index, value);
                        flags |= raised;
                    }
                    let (file, status) =
                        execute(code, &[Op::Reg(0), Op::Reg(1)], wide, &start, mxcsr);
                    assert_eq!(file[0], expected, "{code:?} rd={round_down} {chunk:x?}");
                    assert_eq!(
                        status,
                        mxcsr | flags,
                        "{code:?} MXCSR rd={round_down} {chunk:x?}"
                    );
                }
                for &input in chunk {
                    let mut seeded = start;
                    set_lane(&mut seeded[1], bits, 0, input);
                    let (value, flags) = frcz_model(bits, input, round_down);
                    let mut expected = [0u8; 32];
                    set_lane(&mut expected, bits, 0, value);
                    let (file, status) =
                        execute(scalar, &[Op::Reg(0), Op::Reg(1)], false, &seeded, mxcsr);
                    assert_eq!(file[0], expected, "{scalar:?} rd={round_down} {input:#x}");
                    assert_eq!(status, mxcsr | flags, "{scalar:?} MXCSR {input:#x}");
                }
            }
        }
    }
}
