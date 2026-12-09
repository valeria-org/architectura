//! The AVX-512 approximation instructions VRCP14*, VRSQRT14*, VRCP28*,
//! VRSQRT28* and VEXP2* against Intel's reference implementation.
//!
//! Their SDM pages each cite "a numerically exact implementation" of the
//! instruction: `RECIP14.c` and `RECIP28EXP2.c` from "Reference
//! Implementations for Intel® Architecture Approximation Instructions VRCP14,
//! VRSQRT14, VRCP28, VRSQRT28, and VEXP2" (Intel article 671685, 2015,
//! <https://www.intel.com/content/www/us/en/developer/articles/code-sample/reference-implementations-for-ia-approximation-instructions-vrcp14-vrsqrt14-vrcp28-vrsqrt28-vexp2.html>).
//! [`reference`] below is a function-by-function transcription of those C
//! routines — floating-point steps included, in IEEE binary32/binary64 with
//! round-to-nearest and no flushing, the configuration the source requires —
//! reading the same coefficient ROMs (`architectura_core::approx_tables`). The
//! Asem programs (`avx512_fp_special.asem`, `avx512_knights.asem`) are an
//! independent integer re-derivation; real EVEX encodings are decoded, lifted
//! and run on the reference interpreter and every lane compared bit for bit,
//! together with the reference's status word against MXCSR.
//!
//! The host has no AVX-512, so this oracle is the only differential.

use architectura::reference::{
    BitVector, ConcreteEnvironment, ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig,
};
use architectura::x86::decode::{sem_index, IcedX86Decoder};
use architectura::x86::{profile_of, regmap, LONG64, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    lookup, AddrSpace, BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures,
    InsnView, LiftCtx, NoDecodeState, NoState, RegisterDesc, RegisterId, ResourceLimits,
};
use iced_x86::{Code, Encoder, Instruction, MemoryOperand, Register};

const DAZ: u32 = 1 << 6;
const FTZ: u32 = 1 << 15;
const MXCSR_DEFAULT: u32 = 0x1f80;
const BASE: u64 = 0x10_0000;

// ───────────────────────────── harness ─────────────────────────────

fn decode_context() -> DecodeContext<NoDecodeState> {
    DecodeContext::for_manifest(
        &X86_MANIFEST,
        LONG64,
        EnabledFeatures::try_from_iter(
            (0..X86_MANIFEST.extensions.len())
                .map(|id| DecodeFeature(u16::try_from(id).expect("small manifest"))),
            &ResourceLimits::STANDARD,
        )
        .unwrap(),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .unwrap()
}

fn mxcsr() -> RegisterDesc {
    RegisterDesc::new(RegisterId::system(regmap::MXCSR, regmap::ARCH), 32)
}

fn vec(index: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(regmap::VEC_BASE + index, regmap::ARCH, bits)
}

fn k(index: u32) -> RegisterDesc {
    RegisterDesc::physical(regmap::K_BASE + index, regmap::ARCH, 64)
}

fn lanes_to_bits(values: &[u64], elem_bits: u16) -> BitVector {
    let total = elem_bits as usize * values.len();
    let mut limbs = vec![0_u64; total.div_ceil(64)];
    for (lane, &value) in values.iter().enumerate() {
        let value = if elem_bits == 64 {
            value
        } else {
            value & ((1 << elem_bits) - 1)
        };
        let bit = lane * elem_bits as usize;
        limbs[bit / 64] |= value << (bit % 64);
    }
    BitVector::from_limbs(total as u16, &limbs).unwrap()
}

fn bits_to_lanes(value: &BitVector, elem_bits: u16) -> Vec<u64> {
    let limbs = value.limbs();
    (0..value.bits() as usize / elem_bits as usize)
        .map(|lane| {
            let bit = lane * elem_bits as usize;
            let raw = limbs[bit / 64] >> (bit % 64);
            if elem_bits == 64 {
                raw
            } else {
                raw & ((1 << elem_bits) - 1)
            }
        })
        .collect()
}

/// A machine with AVX-512 enabled and k1, RAX and MXCSR initialized.
/// Each check seeds vector registers at the width the instruction reads them.
struct Machine {
    env: ConcreteEnvironment,
}

impl Machine {
    fn new(mxcsr_value: u32) -> Self {
        let mut env = ConcreteEnvironment::default();
        env.set_register(k(1), BitVector::from_u64(u64::MAX, 64).unwrap())
            .unwrap();
        env.set_register(
            RegisterDesc::physical(regmap::RAX, regmap::ARCH, 64),
            BitVector::from_u64(BASE, 64).unwrap(),
        )
        .unwrap();
        env.set_register(
            mxcsr(),
            BitVector::from_u64(mxcsr_value as u64, 32).unwrap(),
        )
        .unwrap();
        for (cid, value) in [
            (regmap::CR_BASE, 0),
            (regmap::CR_BASE + 4, (1 << 18) | (1 << 10)), // OSXSAVE, OSXMMEXCPT
            (regmap::XCR0, 0xe7),                         // x87 and AVX-512 state
        ] {
            env.set_register(
                regmap::system(cid, 64),
                BitVector::from_u64(value, 64).unwrap(),
            )
            .unwrap();
        }
        Self { env }
    }

    /// Seed a `width`-bit vector register; lanes past `lanes` keep a
    /// recognizable pattern.
    fn set_vec(&mut self, index: u32, lanes: &[u64], elem_bits: u16, width: u16) {
        let mut full =
            vec![0xdead_beef_dead_beef_u64 & mask(elem_bits); (width / elem_bits) as usize];
        full[..lanes.len()].copy_from_slice(lanes);
        self.env
            .set_register(vec(index, width), lanes_to_bits(&full, elem_bits))
            .unwrap();
    }

    fn vec(&self, index: u32, elem_bits: u16, width: u16) -> Vec<u64> {
        bits_to_lanes(
            self.env
                .register(vec(index, width))
                .expect("register written"),
            elem_bits,
        )
    }

    fn set_k1(&mut self, value: u64) {
        self.env
            .set_register(k(1), BitVector::from_u64(value, 64).unwrap())
            .unwrap();
    }

    fn mxcsr(&self) -> u32 {
        self.env.register(mxcsr()).unwrap().low_u64() as u32
    }

    fn write_memory(&mut self, bytes: &[u8]) {
        self.env
            .initialize_memory_bytes(
                AddrSpace::Data,
                &BitVector::from_u64(BASE, 64).unwrap(),
                bytes,
            )
            .unwrap();
    }

    /// Decode, lift and run one instruction; it must fall through.
    fn run(&mut self, instruction: &Instruction) {
        let mut encoder = Encoder::new(64);
        encoder.encode(instruction, 0x1000).expect("encodes");
        let bytes = encoder.take_buffer();
        let insn = IcedX86Decoder
            .decode(&bytes, 0x1000, &decode_context())
            .expect("decodes")
            .instruction;
        let entry = lookup(
            X86_SEMANTICS,
            sem_index(insn.instruction()).expect("has a row"),
        )
        .expect("valid row");
        let completion = {
            let mut emitter =
                ReferenceEmitter::new(&mut self.env, ReferenceEmitterConfig::default());
            let mut state = NoState;
            let control = {
                let mut context = LiftCtx {
                    emitter: &mut emitter,
                    arch: &X86_MANIFEST,
                    mode: LONG64,
                    profile: profile_of(LONG64).unwrap(),
                    insn_va: insn.address(),
                    next_va: insn.next_address(),
                    image: None,
                    binary_mode: BinaryMode::Image,
                    arch_state: &mut state,
                };
                architectura::x86::lift(&mut context, &insn, entry)
            };
            emitter.finish_vm(control).completion
        };
        assert!(
            matches!(completion, Ok(ReferenceCompletion::Control(_))),
            "{} did not fall through: {completion:?}",
            entry.mnemonic
        );
    }
}

fn mask(elem_bits: u16) -> u64 {
    if elem_bits == 64 {
        u64::MAX
    } else {
        (1 << elem_bits) - 1
    }
}

/// xorshift64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// Binary32 operands: the specials, the table boundaries of every row (the
/// first and last value of each of the 64 rows, with every 10-bit step
/// boundary sampled), subnormals across the 2^-128 cliff, the binary
/// exponent extremes, and uniformly random bit patterns.
fn binary32_inputs(seed: u64, random: usize) -> Vec<u64> {
    let mut values: Vec<u32> = vec![
        0,
        0x8000_0000,
        0x7f80_0000,
        0xff80_0000,
        0x7fc0_0000,
        0xffc0_0000,
        0x7f80_0001,
        0xff80_1234,
        0x7fbf_ffff,
        0x3f80_0000,
        0xbf80_0000,
        0x4000_0000,
        0x4080_0000,
        0x7f00_0000,
        0x7f7f_ffff,
        0xff7f_ffff,
        0x7e80_0000,
        0x7e80_0001,
        0x7e7f_ffff,
        0x0080_0000,
        0x0080_0001,
        0x007f_ffff,
        0x0000_0001,
        0x8000_0001,
        0x0020_0000,
        0x0020_0001,
        0x801f_ffff,
        0x8020_0001,
        0x0040_0000,
        0x8040_0000,
        0x0010_0000,
        0x42ff_ffff,
        0x4300_0000,
        0xc2fc_0000,
        0xc2fc_0001,
        0xc2fb_ffff,
        0x3300_0000,
        0xb300_0000,
        0x3280_0000,
        0x32ff_ffff,
        0x3f00_0000,
        0x4040_0000,
        0x41a0_0000,
        0xc1a0_0000,
        0x3f80_0001,
        0x3fff_ffff,
        0x407f_ffff,
    ];
    for row in 0..64u32 {
        for step in [0u32, 1, 511, 512, 513, 1022, 1023] {
            for low in [0u32, 0x7f] {
                let fraction = row << 17 | step << 7 | low;
                values.push(0x3f80_0000 | fraction);
                values.push(0x4000_0000 | fraction);
                values.push(0x0080_0000 | fraction);
                values.push(0xff00_0000 | fraction);
            }
        }
    }
    let mut rng = Rng(seed);
    for _ in 0..random {
        let r = rng.next();
        values.push(match r % 4 {
            0 | 1 => r as u32,
            2 => (r >> 32) as u32 & 0x807f_ffff,
            _ => {
                ((r >> 32) as u32 & 0x807f_ffff)
                    | (((r & 0x7) as u32 + [0, 120, 248, 1][(r >> 3) as usize % 4]) << 23)
            }
        });
    }
    values.into_iter().map(u64::from).collect()
}

/// Binary64 operands, the same shape as [`binary32_inputs`].
fn binary64_inputs(seed: u64, random: usize) -> Vec<u64> {
    let mut values: Vec<u64> = vec![
        0,
        1 << 63,
        0x7ff0 << 48,
        0xfff0 << 48,
        0x7ff8 << 48,
        0xfff8 << 48,
        (0x7ff0 << 48) | 1,
        (0xfff0 << 48) | 0x1234,
        0x3ff0 << 48,
        0xbff0 << 48,
        0x4000 << 48,
        0x7fe0 << 48,
        0xffe0 << 48,
        (0x7fe0 << 48) | 1,
        0x7fd0 << 48,
        (0x7fd0 << 48) | 1,
        0x7fef_ffff_ffff_ffff,
        0x0010 << 48,
        (0x0010 << 48) | 1,
        0x000f_ffff_ffff_ffff,
        1,
        (1 << 63) | 1,
        0x0004 << 48,
        (0x0004 << 48) | 1,
        0x0008 << 48,
        0x4090 << 48,
        0xc090 << 48,
        0x408f_ffff_ffff_ffff,
        0xc08f_ffff_ffff_ffff,
        0xc08f_f800_0000_0000,
        0x3e70 << 48,
        0xbe70 << 48,
        0x3fe0 << 48,
        0x4008 << 48,
    ];
    for row in 0..64u64 {
        for step in [0u64, 1, 511, 512, 513, 1022, 1023] {
            for low in [0u64, (1 << 36) - 1] {
                let fraction = row << 46 | step << 36 | low;
                values.push((0x3ff << 52) | fraction);
                values.push((0x400 << 52) | fraction);
                values.push((0x001 << 52) | fraction);
                values.push((0xffe << 52) | fraction);
            }
        }
    }
    let mut rng = Rng(seed);
    for _ in 0..random {
        let r = rng.next();
        values.push(match r % 4 {
            0 | 1 => r,
            2 => r & 0x800f_ffff_ffff_ffff,
            _ => {
                let exponents = [0u64, 1016, 2040, 1, 1012];
                (rng.next() & 0x800f_ffff_ffff_ffff)
                    | ((r >> 3 & 0x1f) + exponents[(r >> 8) as usize % 5]) << 52
            }
        });
    }
    values
}

#[derive(Clone, Copy)]
enum Op {
    Rcp14,
    Rsqrt14,
    Rcp28,
    Rsqrt28,
    Exp2,
}

/// The reference result and status word of one element.
fn expected(op: Op, elem_bits: u16, mxcsr: u32, x: u64) -> (u64, u32) {
    match (op, elem_bits) {
        (Op::Rcp14, 32) => (reference::rcp14s(mxcsr, x as u32) as u64, 0),
        (Op::Rcp14, _) => (rcp14d_architectural(mxcsr, x), 0),
        (Op::Rsqrt14, 32) => (reference::rsqrt14s(mxcsr, x as u32) as u64, 0),
        (Op::Rsqrt14, _) => (reference::rsqrt14d(mxcsr, x), 0),
        (Op::Rcp28, 32) => widen(reference::rcp28s(x as u32)),
        (Op::Rcp28, _) => reference::rcp28d(x),
        (Op::Rsqrt28, 32) => widen(reference::rsqrt28s(x as u32)),
        (Op::Rsqrt28, _) => reference::rsqrt28d(x),
        (Op::Exp2, 32) => widen(reference::exp2s(x as u32)),
        (Op::Exp2, _) => reference::exp2d(x),
    }
}

fn widen((value, flags): (u32, u32)) -> (u64, u32) {
    (value as u64, flags)
}

/// RCP14D with the one documented correction: for x = ±2^1022 under FTZ the
/// C flushes with `dst & FP32_SIGN_BIT`, a 32-bit mask that also clears the
/// binary64 sign. RCP14S keeps the sign in the same arm and the SDM flushes
/// "with the sign of the operand", so the program does too.
fn rcp14d_architectural(mxcsr: u32, x: u64) -> u64 {
    let result = reference::rcp14d(mxcsr, x);
    if mxcsr & FTZ != 0 && x & !(1 << 63) == 0x7fe0 << 48 {
        assert_eq!(result, 0, "the C clears the sign here");
        x & (1 << 63)
    } else {
        result
    }
}

/// Run `code zmm1{k1}{z?}, zmm2` over `inputs` in batches of one register,
/// comparing every lane and the accumulated MXCSR status.
fn check_packed(
    code: Code,
    op: Op,
    elem_bits: u16,
    inputs: &[u64],
    mxcsr_values: &[u32],
    sae: bool,
) {
    let per = 512 / elem_bits as usize;
    let mut rng = Rng(0x5eed ^ code as u64);
    for &mxcsr_value in mxcsr_values {
        for (batch, chunk) in inputs.chunks(per).enumerate() {
            // Alternate all-active, merge-masked and zero-masked batches.
            let write_mask = match batch % 3 {
                0 => u64::MAX,
                _ => rng.next(),
            };
            let zeroing = batch % 3 == 2;
            let old: Vec<u64> = (0..per).map(|_| rng.next() & mask(elem_bits)).collect();
            let mut machine = Machine::new(mxcsr_value);
            machine.set_vec(1, &old, elem_bits, 512);
            machine.set_vec(2, chunk, elem_bits, 512);
            machine.set_k1(write_mask);
            let mut instruction = Instruction::with2(code, Register::ZMM1, Register::ZMM2).unwrap();
            if batch % 3 != 0 {
                instruction.set_op_mask(Register::K1);
                instruction.set_zeroing_masking(zeroing);
            }
            instruction.set_suppress_all_exceptions(sae);
            machine.run(&instruction);
            let lanes = machine.vec(1, elem_bits, 512);
            let mut status = mxcsr_value;
            for lane in 0..per {
                let active = batch % 3 == 0 || write_mask >> lane & 1 == 1;
                let source = chunk
                    .get(lane)
                    .copied()
                    .unwrap_or(0xdead_beef_dead_beef & mask(elem_bits));
                let (value, flags) = expected(op, elem_bits, mxcsr_value, source);
                let want = if active {
                    status |= flags;
                    value
                } else if zeroing {
                    0
                } else {
                    old[lane]
                };
                assert_eq!(
                    lanes[lane], want,
                    "{code:?} mxcsr {mxcsr_value:#x} lane {lane} source {source:#x}"
                );
            }
            let status = if sae { mxcsr_value } else { status };
            assert_eq!(machine.mxcsr(), status, "{code:?} MXCSR, batch {batch}");
        }
    }
}

/// Run a scalar form `code xmm1{k1}{z}, xmm2, xmm3/mem` per input: element 0
/// computed (or merged/zeroed), elements 1.. from xmm2.
fn check_scalar(code: Code, op: Op, elem_bits: u16, inputs: &[u64], mxcsr_value: u32, sae: bool) {
    let per = 128 / elem_bits as usize;
    let mut rng = Rng(0xca11 ^ code as u64);
    for (index, &source) in inputs.iter().enumerate() {
        let mode = index % 4; // 0: unmasked, 1: k1[0] set, 2: merge-masked off, 3: zero-masked off
        let memory = index % 5 == 1;
        let old: Vec<u64> = (0..per).map(|_| rng.next() & mask(elem_bits)).collect();
        let upper: Vec<u64> = (0..per).map(|_| rng.next() & mask(elem_bits)).collect();
        let mut machine = Machine::new(mxcsr_value);
        machine.set_vec(1, &old, elem_bits, 128);
        machine.set_vec(2, &upper, elem_bits, 128);
        machine.set_vec(3, &[source], elem_bits, 128);
        machine.write_memory(&source.to_le_bytes()[..elem_bits as usize / 8]);
        let k1 = match mode {
            1 => rng.next() | 1,
            2 | 3 => rng.next() & !1,
            _ => u64::MAX,
        };
        machine.set_k1(k1);
        let mut instruction = if memory {
            Instruction::with3(
                code,
                Register::XMM1,
                Register::XMM2,
                MemoryOperand::with_base(Register::RAX),
            )
            .unwrap()
        } else {
            Instruction::with3(code, Register::XMM1, Register::XMM2, Register::XMM3).unwrap()
        };
        if mode != 0 {
            instruction.set_op_mask(Register::K1);
            instruction.set_zeroing_masking(mode == 3);
        }
        instruction.set_suppress_all_exceptions(sae && !memory);
        machine.run(&instruction);
        let lanes = machine.vec(1, elem_bits, 128);
        let active = mode < 2;
        let (value, flags) = expected(op, elem_bits, mxcsr_value, source);
        let element0 = if active {
            value
        } else if mode == 3 {
            0
        } else {
            old[0]
        };
        assert_eq!(
            lanes[0], element0,
            "{code:?} source {source:#x} mode {mode} memory {memory}"
        );
        assert_eq!(&lanes[1..per], &upper[1..per], "{code:?} upper elements");
        let status = if active && (memory || !sae) {
            mxcsr_value | flags
        } else {
            mxcsr_value
        };
        assert_eq!(
            machine.mxcsr(),
            status,
            "{code:?} MXCSR, source {source:#x}"
        );
    }
}

// ───────────────────────────── VRCP14 / VRSQRT14 ─────────────────────────────

const MXCSR_MODES: [u32; 4] = [
    MXCSR_DEFAULT,
    MXCSR_DEFAULT | DAZ,
    MXCSR_DEFAULT | FTZ,
    MXCSR_DEFAULT | DAZ | FTZ,
];

#[test]
fn vrcp14ps_matches_the_reference_under_every_daz_ftz_mode() {
    let inputs = binary32_inputs(1, 20_000);
    check_packed(
        Code::EVEX_Vrcp14ps_zmm_k1z_zmmm512b32,
        Op::Rcp14,
        32,
        &inputs,
        &MXCSR_MODES,
        false,
    );
}

#[test]
fn vrcp14pd_matches_the_reference_under_every_daz_ftz_mode() {
    let inputs = binary64_inputs(2, 12_000);
    check_packed(
        Code::EVEX_Vrcp14pd_zmm_k1z_zmmm512b64,
        Op::Rcp14,
        64,
        &inputs,
        &MXCSR_MODES,
        false,
    );
}

#[test]
fn vrsqrt14ps_matches_the_reference_under_every_daz_mode() {
    let inputs = binary32_inputs(3, 20_000);
    check_packed(
        Code::EVEX_Vrsqrt14ps_zmm_k1z_zmmm512b32,
        Op::Rsqrt14,
        32,
        &inputs,
        &MXCSR_MODES,
        false,
    );
}

#[test]
fn vrsqrt14pd_matches_the_reference_under_every_daz_mode() {
    let inputs = binary64_inputs(4, 12_000);
    check_packed(
        Code::EVEX_Vrsqrt14pd_zmm_k1z_zmmm512b64,
        Op::Rsqrt14,
        64,
        &inputs,
        &MXCSR_MODES,
        false,
    );
}

/// The binary32 significand space is small enough to sweep exhaustively at a
/// stride: every 64-row interpolation cell, every 10-bit step, at the [1, 2)
/// and [2, 4) binades the tables are indexed by.
#[test]
fn rcp14_and_rsqrt14_sweep_every_table_cell() {
    let mut inputs = Vec::new();
    for fraction in (0..1u32 << 23).step_by(97) {
        inputs.push(u64::from(0x3f80_0000 | fraction));
        inputs.push(u64::from(0x4000_0000 | fraction));
    }
    check_packed(
        Code::EVEX_Vrcp14ps_zmm_k1z_zmmm512b32,
        Op::Rcp14,
        32,
        &inputs,
        &[MXCSR_DEFAULT],
        false,
    );
    check_packed(
        Code::EVEX_Vrsqrt14ps_zmm_k1z_zmmm512b32,
        Op::Rsqrt14,
        32,
        &inputs,
        &[MXCSR_DEFAULT],
        false,
    );
}

#[test]
fn vrcp14_vrsqrt14_scalar_forms_merge_and_mask_element_zero() {
    let inputs32 = binary32_inputs(5, 300);
    let inputs64 = binary64_inputs(6, 300);
    for mxcsr_value in MXCSR_MODES {
        check_scalar(
            Code::EVEX_Vrcp14ss_xmm_k1z_xmm_xmmm32,
            Op::Rcp14,
            32,
            &inputs32,
            mxcsr_value,
            false,
        );
        check_scalar(
            Code::EVEX_Vrcp14sd_xmm_k1z_xmm_xmmm64,
            Op::Rcp14,
            64,
            &inputs64,
            mxcsr_value,
            false,
        );
        check_scalar(
            Code::EVEX_Vrsqrt14ss_xmm_k1z_xmm_xmmm32,
            Op::Rsqrt14,
            32,
            &inputs32,
            mxcsr_value,
            false,
        );
        check_scalar(
            Code::EVEX_Vrsqrt14sd_xmm_k1z_xmm_xmmm64,
            Op::Rsqrt14,
            64,
            &inputs64,
            mxcsr_value,
            false,
        );
    }
}

/// `{1to16}`/`{1to8}` broadcast and the 128/256-bit lengths.
#[test]
fn vrcp14_broadcast_and_vector_lengths() {
    for (code, elem_bits, element) in [
        (
            Code::EVEX_Vrcp14ps_zmm_k1z_zmmm512b32,
            32u16,
            0x4040_0000u64,
        ),
        (
            Code::EVEX_Vrsqrt14pd_zmm_k1z_zmmm512b64,
            64,
            0x4008_0000_0000_0000,
        ),
    ] {
        let mut machine = Machine::new(MXCSR_DEFAULT);
        machine.set_vec(1, &[], elem_bits, 512);
        machine.write_memory(&element.to_le_bytes()[..elem_bits as usize / 8]);
        let mut instruction = Instruction::with2(
            code,
            Register::ZMM1,
            MemoryOperand::with_base(Register::RAX),
        )
        .unwrap();
        instruction.set_is_broadcast(true);
        machine.run(&instruction);
        let op = if matches!(code, Code::EVEX_Vrcp14ps_zmm_k1z_zmmm512b32) {
            Op::Rcp14
        } else {
            Op::Rsqrt14
        };
        let (value, _) = expected(op, elem_bits, MXCSR_DEFAULT, element);
        assert!(
            machine
                .vec(1, elem_bits, 512)
                .iter()
                .all(|&lane| lane == value),
            "{code:?}"
        );
    }
    for (code, register, elem_bits, op) in [
        (
            Code::EVEX_Vrcp14ps_xmm_k1z_xmmm128b32,
            Register::XMM1,
            32u16,
            Op::Rcp14,
        ),
        (
            Code::EVEX_Vrcp14pd_ymm_k1z_ymmm256b64,
            Register::YMM1,
            64,
            Op::Rcp14,
        ),
        (
            Code::EVEX_Vrsqrt14ps_ymm_k1z_ymmm256b32,
            Register::YMM1,
            32,
            Op::Rsqrt14,
        ),
        (
            Code::EVEX_Vrsqrt14pd_xmm_k1z_xmmm128b64,
            Register::XMM1,
            64,
            Op::Rsqrt14,
        ),
    ] {
        let width: u16 = if matches!(register, Register::XMM1) {
            128
        } else {
            256
        };
        let per = (width / elem_bits) as usize;
        let inputs = if elem_bits == 32 {
            binary32_inputs(7, 0)
        } else {
            binary64_inputs(8, 0)
        };
        let source = &inputs[..per];
        let mut machine = Machine::new(MXCSR_DEFAULT);
        machine.set_vec(1, &[], elem_bits, width);
        machine.set_vec(2, source, elem_bits, width);
        let source_register = if width == 128 {
            Register::XMM2
        } else {
            Register::YMM2
        };
        machine.run(&Instruction::with2(code, register, source_register).unwrap());
        let lanes = machine.vec(1, elem_bits, width);
        for lane in 0..per {
            assert_eq!(
                lanes[lane],
                expected(op, elem_bits, MXCSR_DEFAULT, source[lane]).0,
                "{code:?}"
            );
        }
    }
}

// ───────────────────────────── AVX512ER ─────────────────────────────

/// MXCSR's DAZ, FTZ and RC fields do not reach the reference.
const ER_MODES: [u32; 3] = [
    MXCSR_DEFAULT,
    MXCSR_DEFAULT | DAZ | FTZ,
    MXCSR_DEFAULT | 0x6000,
];

#[test]
fn vrcp28_matches_the_reference_with_status() {
    check_packed(
        Code::EVEX_Vrcp28ps_zmm_k1z_zmmm512b32_sae,
        Op::Rcp28,
        32,
        &binary32_inputs(11, 20_000),
        &ER_MODES,
        false,
    );
    check_packed(
        Code::EVEX_Vrcp28pd_zmm_k1z_zmmm512b64_sae,
        Op::Rcp28,
        64,
        &binary64_inputs(12, 12_000),
        &ER_MODES,
        false,
    );
}

#[test]
fn vrsqrt28_matches_the_reference_with_status() {
    check_packed(
        Code::EVEX_Vrsqrt28ps_zmm_k1z_zmmm512b32_sae,
        Op::Rsqrt28,
        32,
        &binary32_inputs(13, 20_000),
        &ER_MODES,
        false,
    );
    check_packed(
        Code::EVEX_Vrsqrt28pd_zmm_k1z_zmmm512b64_sae,
        Op::Rsqrt28,
        64,
        &binary64_inputs(14, 12_000),
        &ER_MODES,
        false,
    );
}

#[test]
fn vexp2_matches_the_reference_with_status() {
    let mut inputs32 = binary32_inputs(15, 20_000);
    let mut inputs64 = binary64_inputs(16, 12_000);
    // The useful domain: |x| < 128 (binary64: 1024), integers and halves.
    let mut rng = Rng(17);
    for _ in 0..3000 {
        let r = rng.next();
        inputs32.push(u64::from(
            (r as u32 & 0x807f_ffff) | ((100 + (r >> 40) as u32 % 34) << 23),
        ));
        inputs64.push((r & 0x800f_ffff_ffff_ffff) | ((1000 + (r >> 40) % 34) << 52));
    }
    for integer in -130i32..=130 {
        inputs32.push(u64::from((integer as f32).to_bits()));
        inputs32.push(u64::from((integer as f32 + 0.5).to_bits()));
        inputs64.push((integer as f64).to_bits());
        inputs64.push((integer as f64 * 8.0 + 0.25).to_bits());
    }
    check_packed(
        Code::EVEX_Vexp2ps_zmm_k1z_zmmm512b32_sae,
        Op::Exp2,
        32,
        &inputs32,
        &ER_MODES,
        false,
    );
    check_packed(
        Code::EVEX_Vexp2pd_zmm_k1z_zmmm512b64_sae,
        Op::Exp2,
        64,
        &inputs64,
        &ER_MODES,
        false,
    );
}

/// `{sae}` computes the same elements and leaves MXCSR untouched.
#[test]
fn avx512er_sae_forms_set_no_status() {
    let inputs32 = binary32_inputs(18, 600);
    let inputs64 = binary64_inputs(19, 600);
    for (code, op) in [
        (Code::EVEX_Vrcp28ps_zmm_k1z_zmmm512b32_sae, Op::Rcp28),
        (Code::EVEX_Vrsqrt28ps_zmm_k1z_zmmm512b32_sae, Op::Rsqrt28),
        (Code::EVEX_Vexp2ps_zmm_k1z_zmmm512b32_sae, Op::Exp2),
    ] {
        check_packed(code, op, 32, &inputs32, &[MXCSR_DEFAULT], true);
    }
    for (code, op) in [
        (Code::EVEX_Vrcp28pd_zmm_k1z_zmmm512b64_sae, Op::Rcp28),
        (Code::EVEX_Vrsqrt28pd_zmm_k1z_zmmm512b64_sae, Op::Rsqrt28),
        (Code::EVEX_Vexp2pd_zmm_k1z_zmmm512b64_sae, Op::Exp2),
    ] {
        check_packed(code, op, 64, &inputs64, &[MXCSR_DEFAULT], true);
    }
}

#[test]
fn vrcp28_vrsqrt28_scalar_forms_merge_mask_and_status() {
    let inputs32 = binary32_inputs(20, 300);
    let inputs64 = binary64_inputs(21, 300);
    for sae in [false, true] {
        check_scalar(
            Code::EVEX_Vrcp28ss_xmm_k1z_xmm_xmmm32_sae,
            Op::Rcp28,
            32,
            &inputs32,
            MXCSR_DEFAULT,
            sae,
        );
        check_scalar(
            Code::EVEX_Vrcp28sd_xmm_k1z_xmm_xmmm64_sae,
            Op::Rcp28,
            64,
            &inputs64,
            MXCSR_DEFAULT,
            sae,
        );
        check_scalar(
            Code::EVEX_Vrsqrt28ss_xmm_k1z_xmm_xmmm32_sae,
            Op::Rsqrt28,
            32,
            &inputs32,
            MXCSR_DEFAULT,
            sae,
        );
        check_scalar(
            Code::EVEX_Vrsqrt28sd_xmm_k1z_xmm_xmmm64_sae,
            Op::Rsqrt28,
            64,
            &inputs64,
            MXCSR_DEFAULT,
            sae,
        );
    }
}

/// Spot values of the reference itself, so a transcription slip in
/// [`reference`] cannot hide behind agreement with the programs.
#[test]
fn reference_transcription_spot_values() {
    // 1/3, 1/sqrt(2) and 2^1.5 from the 14- and 28-bit tables.
    assert_eq!(reference::rcp14s(0, 3.0f32.to_bits()), 0x3eaa_aa80);
    assert_eq!(reference::rsqrt14s(0, 2.0f32.to_bits()), 0x3f35_0280);
    assert_eq!(reference::rcp28s(3.0f32.to_bits()), (0x3eaa_aaab, 0));
    assert_eq!(reference::rsqrt28s(2.0f32.to_bits()), (0x3f35_04f3, 0));
    assert_eq!(reference::exp2s(1.5f32.to_bits()), (0x4035_04f3, 0));
    // Exact powers of two and the documented specials.
    assert_eq!(reference::rcp14s(0, 0x4000_0000), 0x3f00_0000);
    assert_eq!(reference::rsqrt14d(0, 4.0f64.to_bits()), 0.5f64.to_bits());
    assert_eq!(reference::rcp28s(0x8000_0000), (0xff80_0000, 4));
    assert_eq!(reference::rsqrt28s(0xbf80_0000), (0xffc0_0000, 1));
    assert_eq!(reference::exp2s(0x4300_0000), (0x7f80_0000, 8));
    assert_eq!(reference::exp2d(3.0f64.to_bits()), (8.0f64.to_bits(), 0));
    assert_eq!(reference::exp2s((-126.0f32).to_bits()), (0x0080_0000, 0));
}

// ───────────────────────────── reference ─────────────────────────────

/// Transcription of `RECIP14.c` and `RECIP28EXP2.c`.
mod reference {
    use architectura_core::approx_tables::{
        EXP2_ROM, RCP14_COEFF, RCP28_ROM, RSQRT14_COEFF, RSQRT28_ROM,
    };

    // Literal transcription of Intel's RECIP14.c / RECIP28EXP2.c (2015, Marius
    // Cornea), function by function. Floating-point steps use the same IEEE
    // binary32/binary64 operations as the C (round-to-nearest, no FTZ/DAZ), the
    // configuration the source requires.

    const MXCSR_DAZ: u32 = 1 << 6;
    const MXCSR_FTZ: u32 = 1 << 15;

    fn is_normal32(u: u32) -> bool {
        f32::from_bits(u).is_normal()
    }
    fn is_normal64(u: u64) -> bool {
        f64::from_bits(u).is_normal()
    }

    pub fn rcp14s(mxcsr: u32, arg: u32) -> u32 {
        let ftz = mxcsr & MXCSR_FTZ != 0;
        let daz = mxcsr & MXCSR_DAZ != 0;
        let x = f32::from_bits(arg).abs();
        if x.is_nan() {
            arg | 0x0040_0000
        } else if x.is_infinite() {
            arg & 0x8000_0000
        } else if arg & 0x7fff_ffff == 0
            || (!x.is_normal() && (daz || (arg & 0x7fff_ffff) <= 0x0020_0000))
        {
            (arg & 0x8000_0000) | 0x7f80_0000
        } else if !x.is_normal() {
            let mut bexp: u32 = 0xfc;
            let sign = arg & 0x8000_0000;
            let mut arg1 = arg & 0x007f_ffff;
            while arg1 & 0x0080_0000 == 0 {
                arg1 <<= 1;
                bexp += 1;
            }
            arg1 = (arg1 & 0x007f_ffff) | 0x3f80_0000;
            let dst1 = rcp14s(mxcsr, arg1);
            if dst1 == 0x3f80_0000 {
                bexp += 1;
            }
            sign | (bexp << 23) | (dst1 & 0x007f_ffff)
        } else if arg & 0x007f_ffff == 0 {
            let bexp = (arg & 0x7f80_0000) >> 23;
            if bexp == 0xfe {
                let dst = (arg & 0x8000_0000) | 0x0040_0000;
                if ftz {
                    dst & 0x8000_0000
                } else {
                    dst
                }
            } else {
                let bexp = 0x7f_u32.wrapping_sub(bexp.wrapping_sub(0x7f)) << 23;
                (arg & 0x8070_0000) | bexp
            }
        } else if arg & 0x7f80_0000 == 0x3f80_0000 {
            let sign = arg & 0x8000_0000;
            let i = ((x as f64 - 1.0) * 64.0).floor() as u32;
            let y = (1.0 + 1.0 / 128.0 + i as f64 / 64.0) as f32;
            let x = f32::from_bits(x.to_bits() & 0xffff_ff80);
            let xmy = x - y;
            let a = RCP14_COEFF[2 * i as usize + 1];
            let b = RCP14_COEFF[2 * i as usize];
            let da = a as f64;
            let db = 256.0 * b as f64;
            let dxmy = xmy as f64;
            let dpr = db * dxmy;
            let drcp14 = da - dpr;
            let ui64 =
                (drcp14.to_bits() & 0xffff_fff0_0000_0000).wrapping_sub(0x0120_0000_0000_0000);
            let rcp14 = f64::from_bits(ui64) as f32;
            sign | rcp14.to_bits()
        } else {
            let bexp = (arg & 0x7f80_0000) >> 23;
            let signif = 0x0080_0000 | (arg & 0x007f_ffff);
            let mut dst;
            if bexp == 0xfe {
                let arg1 = (arg & 0x807f_ffff) | 0x3f80_0000;
                let dst1 = rcp14s(mxcsr, arg1);
                let signif = 0x0080_0000 | (dst1 & 0x007f_ffff);
                dst = (dst1 & 0x8000_0000) | (signif >> 2);
            } else if bexp == 0xfd && signif >= 0x0080_0001 {
                let arg1 = (arg & 0x807f_ffff) | 0x3f80_0000;
                let dst1 = rcp14s(mxcsr, arg1);
                let signif = 0x0080_0000 | (dst1 & 0x007f_ffff);
                dst = (dst1 & 0x8000_0000) | (signif >> 1);
            } else {
                let bexp = 0xfe - bexp;
                let arg1 = (arg & 0x807f_ffff) | 0x3f80_0000;
                let dst1 = rcp14s(mxcsr, arg1);
                dst = (dst1 & 0x807f_ffff) | ((bexp - 1) << 23);
            }
            if !is_normal32(dst) && ftz {
                dst &= 0x8000_0000;
            }
            dst
        }
    }

    pub fn rcp14d(mxcsr: u32, arg: u64) -> u64 {
        let ftz = mxcsr & MXCSR_FTZ != 0;
        let daz = mxcsr & MXCSR_DAZ != 0;
        const SIGN: u64 = 0x8000_0000_0000_0000;
        const EXP: u64 = 0x7ff0_0000_0000_0000;
        const MANT: u64 = 0x000f_ffff_ffff_ffff;
        const HIDDEN: u64 = 0x0010_0000_0000_0000;
        const ONE: u64 = 0x3ff0_0000_0000_0000;
        let x = f64::from_bits(arg).abs();
        if x.is_nan() {
            arg | 0x0008_0000_0000_0000
        } else if x.is_infinite() {
            arg & SIGN
        } else if arg & !SIGN == 0
            || (!x.is_normal() && (daz || (arg & !SIGN) <= 0x0004_0000_0000_0000))
        {
            (arg & SIGN) | EXP
        } else if !x.is_normal() {
            let mut bexp: u64 = 0x7fc;
            let sign = arg & SIGN;
            let mut arg1 = arg & MANT;
            while arg1 & HIDDEN == 0 {
                arg1 <<= 1;
                bexp += 1;
            }
            arg1 = (arg1 & MANT) | ONE;
            let dst1 = rcp14d(mxcsr, arg1);
            if dst1 == ONE {
                bexp += 1;
            }
            sign | (bexp << 52) | (dst1 & MANT)
        } else if arg & MANT == 0 {
            let bexp = (arg & EXP) >> 52;
            if bexp == 0x7fe {
                let dst = (arg & SIGN) | 0x0008_0000_0000_0000;
                // The C masks with FP32_SIGN_BIT here (a 32-bit constant), which
                // clears the 64-bit sign: the flushed result is +0.0 for either
                // input sign.
                if ftz {
                    dst & 0x8000_0000
                } else {
                    dst
                }
            } else {
                let bexp = 0x3ff_u64.wrapping_sub(bexp.wrapping_sub(0x3ff)) << 52;
                (arg & 0x800e_0000_0000_0000) | bexp
            }
        } else if arg & EXP == ONE {
            let sign = arg & SIGN;
            let i = ((x - 1.0) * 64.0).floor() as u32;
            let y = 1.0 + 1.0 / 128.0 + i as f64 / 64.0;
            let x = f64::from_bits(x.to_bits() & 0xffff_fff0_0000_0000);
            let xmy = x - y;
            let a = RCP14_COEFF[2 * i as usize + 1];
            let b = RCP14_COEFF[2 * i as usize];
            let da = a as f64;
            let db = 256.0 * b as f64;
            let dpr = db * xmy;
            let rcp14 = da - dpr;
            let ui64 =
                (rcp14.to_bits() & 0xffff_fff0_0000_0000).wrapping_sub(0x0120_0000_0000_0000);
            sign | ui64
        } else {
            let bexp = (arg & EXP) >> 52;
            let signif = HIDDEN | (arg & MANT);
            let mut dst;
            if bexp == 0x7fe {
                let arg1 = (arg & (SIGN | MANT)) | ONE;
                let dst1 = rcp14d(mxcsr, arg1);
                let signif = HIDDEN | (dst1 & MANT);
                dst = (dst1 & SIGN) | (signif >> 2);
            } else if bexp == 0x7fd && signif >= 0x0010_0000_0000_0001 {
                let arg1 = (arg & (SIGN | MANT)) | ONE;
                let dst1 = rcp14d(mxcsr, arg1);
                let signif = HIDDEN | (dst1 & MANT);
                dst = (dst1 & SIGN) | (signif >> 1);
            } else {
                let bexp = 0x7fe - bexp;
                let arg1 = (arg & (SIGN | MANT)) | ONE;
                let dst1 = rcp14d(mxcsr, arg1);
                dst = (dst1 & (SIGN | MANT)) | ((bexp - 1) << 52);
            }
            if !is_normal64(dst) && ftz {
                dst &= SIGN;
            }
            dst
        }
    }

    pub fn rsqrt14s(mxcsr: u32, mut arg: u32) -> u32 {
        let daz = mxcsr & MXCSR_DAZ != 0;
        let sign = arg & 0x8000_0000;
        if daz && (arg & 0x7fff_ffff) < 0x0080_0000 {
            arg = sign;
        }
        let x = f32::from_bits(arg);
        if x.is_nan() {
            arg | 0x0040_0000
        } else if x < 0.0 {
            0xffc0_0000
        } else if x.is_infinite() {
            0
        } else if arg & 0x7fff_ffff == 0 {
            sign | 0x7f80_0000
        } else if arg == 0x3f80_0000 {
            arg
        } else if arg & 0x7f80_0000 == 0x3f80_0000 {
            let i = ((x as f64 - 1.0) * 32.0).floor() as u32;
            let y = (1.0 + 1.0 / 64.0 + i as f64 / 32.0) as f32;
            let x = f32::from_bits(x.to_bits() & 0xffff_ff00);
            let xmy = x - y;
            let c = RSQRT14_COEFF[4 * i as usize + 1];
            let d = RSQRT14_COEFF[4 * i as usize];
            let dc = c as f64;
            let dd = 256.0 * d as f64;
            let dxmy = xmy as f64;
            let dpr = dd * dxmy;
            let drsqrt14 = dc - dpr;
            let ui64 =
                (drsqrt14.to_bits() & 0xffff_fff0_0000_0000).wrapping_sub(0x0130_0000_0000_0000);
            (f64::from_bits(ui64) as f32).to_bits()
        } else if arg & 0x7f80_0000 == 0x4000_0000 {
            let i = ((x as f64 - 2.0) * 16.0).floor() as u32;
            let y = (2.0 + 1.0 / 32.0 + i as f64 / 16.0) as f32;
            let x = f32::from_bits(x.to_bits() & 0xffff_ff00);
            let xmy = x - y;
            let c = RSQRT14_COEFF[4 * i as usize + 3];
            let d = RSQRT14_COEFF[4 * i as usize + 2];
            let dc = c as f64;
            let dd = 128.0 * d as f64;
            let dxmy = xmy as f64;
            let dpr = dd * dxmy;
            let drsqrt14 = dc - dpr;
            let ui64 =
                (drsqrt14.to_bits() & 0xffff_fff0_0000_0000).wrapping_sub(0x0130_0000_0000_0000);
            (f64::from_bits(ui64) as f32).to_bits()
        } else if arg & 0x7f80_0000 == 0 {
            let mut expon: i32 = -126;
            let mut signif = arg & 0x007f_ffff;
            while signif & 0x0080_0000 == 0 {
                signif <<= 1;
                expon -= 1;
            }
            if expon & 1 != 0 {
                let n = (expon - 1) / 2;
                let dst = rsqrt14s(mxcsr, 0x4000_0000 | (signif & 0x007f_ffff));
                dst.wrapping_sub((n << 23) as u32)
            } else {
                let n = expon / 2;
                let dst = rsqrt14s(mxcsr, 0x3f80_0000 | (signif & 0x007f_ffff));
                dst.wrapping_sub((n << 23) as u32)
            }
        } else {
            let expon = ((arg & 0x7f80_0000) >> 23) as i32 - 0x7f;
            let signif = (arg & 0x007f_ffff) | 0x0080_0000;
            if expon & 1 != 0 {
                let n = (expon - 1) / 2;
                let dst = rsqrt14s(mxcsr, 0x4000_0000 | (signif & 0x007f_ffff));
                dst.wrapping_sub((n << 23) as u32)
            } else {
                let n = expon / 2;
                let dst = rsqrt14s(mxcsr, 0x3f80_0000 | (signif & 0x007f_ffff));
                dst.wrapping_sub((n << 23) as u32)
            }
        }
    }

    pub fn rsqrt14d(mxcsr: u32, mut arg: u64) -> u64 {
        const SIGN: u64 = 0x8000_0000_0000_0000;
        const EXP: u64 = 0x7ff0_0000_0000_0000;
        const MANT: u64 = 0x000f_ffff_ffff_ffff;
        const HIDDEN: u64 = 0x0010_0000_0000_0000;
        const ONE: u64 = 0x3ff0_0000_0000_0000;
        const TWO: u64 = 0x4000_0000_0000_0000;
        let daz = mxcsr & MXCSR_DAZ != 0;
        let sign = arg & SIGN;
        if daz && (arg & !SIGN) < HIDDEN {
            arg = sign;
        }
        let x = f64::from_bits(arg);
        if x.is_nan() {
            arg | 0x0008_0000_0000_0000
        } else if x < 0.0 {
            0xfff8_0000_0000_0000
        } else if x.is_infinite() {
            0
        } else if arg & !SIGN == 0 {
            sign | EXP
        } else if arg == ONE {
            arg
        } else if arg & EXP == ONE {
            let i = ((x - 1.0) * 32.0).floor() as u32;
            let y = 1.0 + 1.0 / 64.0 + i as f64 / 32.0;
            let x = f64::from_bits(x.to_bits() & 0xffff_ffe0_0000_0000);
            let xmy = x - y;
            let c = RSQRT14_COEFF[4 * i as usize + 1];
            let d = RSQRT14_COEFF[4 * i as usize];
            let dc = c as f64;
            let dd = 256.0 * d as f64;
            let dpr = dd * xmy;
            let rsqrt14 = dc - dpr;
            (rsqrt14.to_bits() & 0xffff_fff0_0000_0000).wrapping_sub(0x0130_0000_0000_0000)
        } else if arg & EXP == TWO {
            let i = ((x - 2.0) * 16.0).floor() as u32;
            let y = 2.0 + 1.0 / 32.0 + i as f64 / 16.0;
            let x = f64::from_bits(x.to_bits() & 0xffff_ffe0_0000_0000);
            let xmy = x - y;
            let c = RSQRT14_COEFF[4 * i as usize + 3];
            let d = RSQRT14_COEFF[4 * i as usize + 2];
            let dc = c as f64;
            let dd = 128.0 * d as f64;
            let dpr = dd * xmy;
            let rsqrt14 = dc - dpr;
            (rsqrt14.to_bits() & 0xffff_fff0_0000_0000).wrapping_sub(0x0130_0000_0000_0000)
        } else if arg & EXP == 0 {
            let mut expon: i64 = -1022;
            let mut signif = arg & MANT;
            while signif & HIDDEN == 0 {
                signif <<= 1;
                expon -= 1;
            }
            if expon & 1 != 0 {
                let n = (expon - 1) / 2;
                let dst = rsqrt14d(mxcsr, TWO | (signif & MANT));
                dst.wrapping_sub((n << 52) as u64)
            } else {
                let n = expon / 2;
                let dst = rsqrt14d(mxcsr, ONE | (signif & MANT));
                dst.wrapping_sub((n << 52) as u64)
            }
        } else {
            let expon = ((arg & EXP) >> 52) as i64 - 0x3ff;
            let signif = (arg & MANT) | HIDDEN;
            if expon & 1 != 0 {
                let n = (expon - 1) / 2;
                let dst = rsqrt14d(mxcsr, TWO | (signif & MANT));
                dst.wrapping_sub((n << 52) as u64)
            } else {
                let n = expon / 2;
                let dst = rsqrt14d(mxcsr, ONE | (signif & MANT));
                dst.wrapping_sub((n << 52) as u64)
            }
        }
    }

    // ───────────────────────────── RECIP28EXP2.c ─────────────────────────────

    const INEXACT: u32 = 0x20;
    const OVERFLOW: u32 = 0x8;
    const DIVBYZERO: u32 = 0x4;
    const INVALID: u32 = 0x1;

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Class {
        PosZero,
        NegZero,
        PosDenorm,
        NegDenorm,
        PosNormal,
        NegNormal,
        PosInfinity,
        NegInfinity,
        SNan,
        QNan,
    }

    fn class_of(base: u32, sign: u32) -> Class {
        match (base, sign) {
            (0, 0) => Class::PosZero,
            (0, _) => Class::NegZero,
            (1, 0) => Class::PosDenorm,
            (1, _) => Class::NegDenorm,
            (2, 0) => Class::PosNormal,
            (2, _) => Class::NegNormal,
            (3, 0) => Class::PosInfinity,
            (3, _) => Class::NegInfinity,
            (4, 0) => Class::SNan,
            _ => Class::QNan,
        }
    }

    fn classify32(u: u32) -> Class {
        let exp = (u & 0x7f80_0000) >> 23;
        let mut sign = u >> 31;
        let mut base = 2;
        if (exp + 1) & 0xfe == 0 {
            base = if exp & 1 != 0 { 3 } else { 0 };
            let sig = u & 0x007f_ffff;
            if sig != 0 {
                base += 1;
            }
            if base == 4 {
                sign = sig >> 22;
            }
        }
        class_of(base, sign)
    }

    fn classify64(u: u64) -> Class {
        let exp = (u & 0x7ff0_0000_0000_0000) >> 52;
        let mut sign = (u >> 63) as u32;
        let mut base = 2;
        if (exp + 1) & 0x7fe == 0 {
            base = if exp & 1 != 0 { 3 } else { 0 };
            let sig = u & 0x000f_ffff_ffff_ffff;
            if sig != 0 {
                base += 1;
            }
            if base == 4 {
                sign = (sig >> 51) as u32;
            }
        }
        class_of(base, sign)
    }

    /// `{a, b, c}` of one ROM row, with the SINIT/UINIT scaling applied.
    fn coefficients(table: &[(u64, u32, u32)], signed_b: bool, index: usize) -> (i64, i64, i64) {
        // rcp28/rsqrt28: _S=3, _N=50, _Na=33, _Nb=_Nc=50; exp2: _S=9, _N=44, _Na=29, _Nb=_Nc=44.
        let (a_shift, bc_shift) = if signed_b { (20, 3) } else { (24, 9) };
        let (a, b, c) = table[index];
        let b = if signed_b {
            b as i64 - 0x40_0000
        } else {
            b as i64
        };
        ((a as i64) << a_shift, b << bc_shift, (c as i64) << bc_shift)
    }

    fn emul_square(x: u32) -> u64 {
        let xx = x as u64;
        (xx * xx) >> 24
    }

    /// `Emulation()`: returns the normalized magnitude and updates the sign and
    /// exponent fields of `dst`.
    fn emulation(dst: &mut u64, x: i64, table: &[(u64, u32, u32)], signed_b: bool) -> u64 {
        let index = (x >> 22) as usize;
        let xl = (x & 0x3f_ffff) as u32;
        let (a, b, c) = coefficients(table, signed_b, index);
        // C: addend(ull) + a + b*xl + c*EmulSquare(xl), in unsigned 64-bit.
        let mut emu = (a as u64)
            .wrapping_add((b.wrapping_mul(xl as i64)) as u64)
            .wrapping_add((c as u64).wrapping_mul(emul_square(xl))) as i64;
        let mut dst_val = *dst;
        if emu < 0 {
            dst_val ^= 0x8000_0000_0000_0000;
            emu = emu.wrapping_neg();
        }
        let mut scale: i32 = 10 + 1023;
        while emu > 0 {
            scale -= 1;
            emu = emu.wrapping_add(emu);
        }
        dst_val = (dst_val & !0x7ff0_0000_0000_0000) | ((scale as u64) << 52);
        *dst = dst_val;
        emu as u64
    }

    fn finish_d(dst: &mut u64, emu: u64, mut scale: i32, mut flags: u32) -> u32 {
        let mut emu = emu as i64;
        scale += ((*dst & 0x7ff0_0000_0000_0000) >> 52) as i32;
        if scale < -54 {
            scale = -54;
        }
        while scale <= 0 {
            scale += 1;
            emu = (((emu as u64) >> 1) | (emu as u64 & 1)) as i64;
        }
        let mut res = (emu as u64) >> 11;
        let sign = *dst & 0x8000_0000_0000_0000;
        if res < 0x0010_0000_0000_0000 {
            res = sign;
        } else if scale > 0x7ff - 1 {
            flags |= OVERFLOW;
            res = sign | 0x7ff0_0000_0000_0000;
        } else {
            res = sign | ((scale as u64) << 52) | (res & 0x000f_ffff_ffff_ffff);
        }
        *dst = res;
        flags
    }

    fn finish_f(tmp: u64, emu: u64, mut scale: i32, mut flags: u32) -> (u32, u32) {
        let mut emu = emu;
        scale = scale + ((tmp & 0x7ff0_0000_0000_0000) >> 52) as i32 + 127 - 1023;
        if scale < -25 {
            scale = -25;
        }
        while scale <= 0 {
            scale += 1;
            emu = (emu >> 1) | (emu & 1);
        }
        let incr = 1u64 << 39;
        let mut rnd_it = (emu >> 39) & 3;
        if emu & (incr - 1) != 0 {
            rnd_it |= 2;
        }
        if rnd_it == 3 {
            emu = emu.wrapping_add(incr);
        }
        if emu < incr {
            scale += 1;
            emu = (emu >> 1) | 0x8000_0000_0000_0000;
        }
        let mut res = emu >> 40;
        let sign = (tmp & 0x8000_0000_0000_0000) >> 32;
        if res < 0x0080_0000 {
            res = sign;
        } else if scale > 0xff - 1 {
            flags |= OVERFLOW;
            res = sign | 0x7f80_0000;
        } else {
            res = sign | ((scale as u64) << 23) | (res & 0x007f_ffff);
        }
        (res as u32, flags)
    }

    pub fn rcp28s(src: u32) -> (u32, u32) {
        let scale = (((src & 0x7f80_0000) >> 23) as i32) - 127;
        match classify32(src) {
            Class::NegInfinity => return (0x8000_0000, 0),
            Class::NegZero => return (0xff80_0000, DIVBYZERO),
            Class::PosZero => return (0x7f80_0000, DIVBYZERO),
            Class::PosInfinity => return (0, 0),
            Class::QNan => return (src, 0),
            Class::SNan => return (src | 0x0040_0000, INVALID),
            Class::NegDenorm => return (0xff80_0000, DIVBYZERO),
            Class::PosDenorm => return (0x7f80_0000, DIVBYZERO),
            Class::PosNormal | Class::NegNormal => {}
        }
        let mut tmp = ((src & 0x8000_0000) as u64) << 32;
        let emu = if src & 0x007f_ffff == 0 {
            tmp |= 0x3ff0_0000_0000_0000;
            1u64 << 63
        } else {
            emulation(
                &mut tmp,
                ((src << 7) & 0x3fff_ffff) as i64,
                &RCP28_ROM,
                true,
            )
        };
        finish_f(tmp, emu, -scale, 0)
    }

    pub fn rcp28d(src: u64) -> (u64, u32) {
        let class = classify64(src);
        let scale = (((src & 0x7ff0_0000_0000_0000) >> 52) as i32) - 1023;
        match class {
            Class::NegInfinity => return (0x8000_0000_0000_0000, 0),
            Class::NegZero => return (0xfff0_0000_0000_0000, DIVBYZERO),
            Class::PosZero => return (0x7ff0_0000_0000_0000, DIVBYZERO),
            Class::PosInfinity => return (0, 0),
            Class::QNan => return (src, 0),
            Class::SNan => return (src | 0x0008_0000_0000_0000, INVALID),
            Class::NegDenorm => return (0xfff0_0000_0000_0000, DIVBYZERO),
            Class::PosDenorm => return (0x7ff0_0000_0000_0000, DIVBYZERO),
            Class::PosNormal | Class::NegNormal => {}
        }
        let mut dst = src & 0x8000_0000_0000_0000;
        let emu = if src & 0x000f_ffff_ffff_ffff == 0 {
            dst |= 0x3ff0_0000_0000_0000;
            1u64 << 63
        } else {
            emulation(
                &mut dst,
                ((src >> 22) & 0x3fff_ffff) as i64,
                &RCP28_ROM,
                true,
            )
        };
        let flags = finish_d(&mut dst, emu, -scale, 0);
        (dst, flags)
    }

    pub fn rsqrt28s(src: u32) -> (u32, u32) {
        let scale = (((src & 0x7f80_0000) >> 23) as i32) - 127;
        match classify32(src) {
            Class::QNan => return (src, 0),
            Class::SNan => return (src | 0x0040_0000, INVALID),
            Class::NegNormal | Class::NegInfinity => return (0xffc0_0000, INVALID),
            Class::PosDenorm | Class::PosZero => return (0x7f80_0000, DIVBYZERO),
            Class::NegDenorm | Class::NegZero => return (0xff80_0000, DIVBYZERO),
            Class::PosInfinity => return (0, 0),
            Class::PosNormal => {}
        }
        let mut tmp = 0u64;
        let emu = if src & 0x00ff_ffff == 0x0080_0000 {
            tmp |= 0x3ff0_0000_0000_0000;
            1u64 << 63
        } else {
            emulation(
                &mut tmp,
                ((src << 7) & 0x7fff_ffff) as i64,
                &RSQRT28_ROM,
                true,
            )
        };
        finish_f(tmp, emu, -(scale >> 1), 0)
    }

    pub fn rsqrt28d(src: u64) -> (u64, u32) {
        let scale = (((src & 0x7ff0_0000_0000_0000) >> 52) as i32) - 1023;
        match classify64(src) {
            Class::QNan => return (src, 0),
            Class::SNan => return (src | 0x0008_0000_0000_0000, INVALID),
            Class::NegNormal | Class::NegInfinity => return (0xfff8_0000_0000_0000, INVALID),
            Class::PosDenorm | Class::PosZero => return (0x7ff0_0000_0000_0000, DIVBYZERO),
            Class::NegDenorm | Class::NegZero => return (0xfff0_0000_0000_0000, DIVBYZERO),
            Class::PosInfinity => return (0, 0),
            Class::PosNormal => {}
        }
        let mut dst = 0u64;
        let emu = if src & 0x001f_ffff_ffff_ffff == 0x0010_0000_0000_0000 {
            dst |= 0x3ff0_0000_0000_0000;
            1u64 << 63
        } else {
            emulation(
                &mut dst,
                ((src >> 22) & 0x7fff_ffff) as i64,
                &RSQRT28_ROM,
                true,
            )
        };
        let flags = finish_d(&mut dst, emu, -(scale >> 1), 0);
        (dst, flags)
    }

    /// `_sCvtdl`: round-to-nearest-even to a 64-bit integer, with the C's
    /// two's-complement conversion of a negative `floor`.
    fn cvt_dl(value: f64) -> (u64, u32) {
        let tmp = value.floor();
        let diff = value - tmp;
        let mut dst = (tmp as i64) as u64;
        let mut flags = INEXACT;
        if diff > 0.5 {
            dst = dst.wrapping_add(1);
        } else if diff < 0.5 {
            if diff == 0.0 {
                flags = 0;
            }
        } else {
            dst = dst.wrapping_add(dst & 1);
        }
        (dst, flags)
    }

    pub fn exp2s(src: u32) -> (u32, u32) {
        match classify32(src) {
            Class::NegDenorm | Class::PosDenorm | Class::NegZero | Class::PosZero => {
                return (0x3f80_0000, 0)
            }
            Class::NegInfinity => return (0, 0),
            Class::PosInfinity => return (0x7f80_0000, 0),
            Class::QNan => return (src, 0),
            Class::SNan => return (src | 0x0040_0000, INVALID),
            Class::PosNormal => {
                if src > 0x42ff_ffff {
                    return (0x7f80_0000, OVERFLOW);
                }
            }
            Class::NegNormal => {
                if src > 0xc2fc_0000 {
                    return (0, 0);
                }
            }
        }
        let scaled = src.wrapping_add(24 << 23);
        let (tmp_u, flags) = cvt_dl(f32::from_bits(scaled) as f64);
        let i_tmp = tmp_u as i64;
        let scale = (i_tmp >> 24) as i32;
        let mut tmp = 0u64;
        let mut flags = flags;
        let emu = if i_tmp << 11 == 0 && flags & INEXACT == 0 {
            tmp |= 0x3ff0_0000_0000_0000;
            1u64 << 63
        } else {
            flags &= !INEXACT;
            emulation(&mut tmp, (i_tmp << 4) & 0xfff_ffff, &EXP2_ROM, false)
        };
        finish_f(tmp, emu, scale, flags)
    }

    pub fn exp2d(src: u64) -> (u64, u32) {
        let b_exp = ((src & 0x7ff0_0000_0000_0000) >> 52) as i32;
        match classify64(src) {
            Class::NegDenorm | Class::PosDenorm | Class::NegZero | Class::PosZero => {
                return (0x3ff0_0000_0000_0000, 0)
            }
            Class::NegInfinity => return (0, 0),
            Class::PosInfinity => return (0x7ff0_0000_0000_0000, 0),
            Class::QNan => return (src, 0),
            Class::SNan => return (src | 0x0008_0000_0000_0000, INVALID),
            Class::PosNormal => {
                if b_exp >= 1023 + 10 {
                    return (0x7ff0_0000_0000_0000, OVERFLOW);
                }
            }
            Class::NegNormal => {
                if b_exp >= 1023 + 10 {
                    return (0, 0);
                }
            }
        }
        let scaled = src.wrapping_add(24u64 << 52);
        let (tmp_u, flags) = cvt_dl(f64::from_bits(scaled));
        let i_tmp = (tmp_u << 29) as i64;
        let mut dst = 0u64;
        let mut scale = (i_tmp >> 53) as i32;
        let mut flags = flags;
        let mut emu = if i_tmp << 11 == 0 && flags & INEXACT == 0 {
            dst |= 0x3ff0_0000_0000_0000;
            1u64 << 63
        } else {
            flags &= !INEXACT;
            emulation(&mut dst, (i_tmp >> 25) & 0xfff_ffff, &EXP2_ROM, false)
        };
        let mut incr = 1u64 << 39;
        if emu & (incr - 1) == 0 && (emu >> 39) & 3 != 3 {
            incr = 0;
        }
        emu = emu.wrapping_add(incr) & !0xff_ffff_ffff;
        if emu == 0 {
            emu = 1u64 << 63;
            scale += 1;
        }
        let flags = finish_d(&mut dst, emu, scale, flags);
        (dst, flags)
    }
}
