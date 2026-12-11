//! Shared harness for the decoded-bytes MMX / 3DNow! behaviour tests.
//!
//! `MMn` is the low 64 bits of x87 physical register `Rn`; the harness seeds
//! every `Rn` with exponent field `0x4000` so an MMX write (which sets it to
//! all ones) is visible, starts with an all-empty tag word and `TOP = 5`
//! (mirrored in FSW[13:11]), the FNINIT control word (every exception masked,
//! so no #MF is pending), and points both `RSI` and `RDI` at a 16-byte memory
//! window.
//!
//! Floating point is answered by a small host-float oracle written from IEEE
//! 754: binary32 add/sub/mul are computed exactly-enough in binary64 and then
//! rounded once (53 ≥ 2·24 + 2, so the double rounding is innocuous), and
//! integer↔float conversions are exact in binary64 before the final directed
//! rounding.

#![allow(dead_code)]

use architectura::reference::{
    BitVector, ChoiceEnvironment, ConcreteEnvironment, EnvironmentError, FloatingPointEnvironment,
    FloatingPointRequest, MemoryEnvironment, OpaqueEnvironment, OpaqueInvocation,
    ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig, RegisterEnvironment,
};
use architectura::x86::decode::{sem_index, IcedX86Decoder};
use architectura::x86::{profile_of, regmap, LONG64, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::AddrSpace;
use architectura_core::{
    lookup, BinaryMode, ChoiceContext, ChoiceSpec, DecodeContext, DecodeFeature, Decoder,
    EnabledFeatures, FpExceptionFlags, FpOp, InsnView, LiftCtx, MemoryAccessRequest, NoDecodeState,
    NoState, RegisterDesc, RegisterId, RegisterWritePolicy, ResourceLimits, RoundMode,
};

pub const MEMORY: u64 = 0x2000;
pub const START_TOP: u64 = 5;
pub const START_EXPONENT: u64 = 0x4000;
pub const MXCSR_DEFAULT: u32 = 0x1f80;
/// The FNINIT control word: every x87 exception masked.
pub const FCW_DEFAULT: u64 = 0x037f;
/// A clear status word whose TOP field (bits 13:11) agrees with `START_TOP`.
pub const START_FSW: u64 = START_TOP << 11;

#[derive(Clone, Copy, Debug)]
pub struct Setup {
    pub mm1: u64,
    pub mm2: u64,
    pub xmm1: u128,
    pub xmm2: u128,
    pub memory: [u8; 16],
    pub mxcsr: u32,
}

impl Setup {
    pub fn new() -> Self {
        Self {
            mm1: 0x0f0e_0d0c_0b0a_0908,
            mm2: 0x1716_1514_1312_1110,
            xmm1: 0xa5a5_a5a5_a5a5_a5a5_5a5a_5a5a_5a5a_5a5a,
            xmm2: 0x3c3c_3c3c_3c3c_3c3c_c3c3_c3c3_c3c3_c3c3,
            memory: [0xee; 16],
            mxcsr: MXCSR_DEFAULT,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Outcome {
    /// `R1` as `(low 64, exponent field)`.
    pub mm1: (u64, u64),
    pub mm2: (u64, u64),
    pub xmm1: u128,
    pub xmm2: u128,
    pub memory: [u8; 16],
    pub tags: u64,
    pub top: u64,
    /// FSW; MMX use keeps its TOP field equal to `top`.
    pub fsw: u64,
    pub mxcsr: u32,
}

fn st(index: u32) -> RegisterDesc {
    RegisterDesc::physical(regmap::ST_BASE + index, regmap::ARCH, 80)
}
fn xmm(index: u32) -> RegisterDesc {
    RegisterDesc::physical(regmap::VEC_BASE + index, regmap::ARCH, 128)
}
fn fptw() -> RegisterDesc {
    RegisterDesc::physical(regmap::FPTW, regmap::ARCH, 16)
}
fn top() -> RegisterDesc {
    RegisterDesc::physical(regmap::X87_TOP, regmap::ARCH, 3)
}
fn fpcw() -> RegisterDesc {
    RegisterDesc::physical(regmap::FPCW, regmap::ARCH, 16)
}
fn fpsw() -> RegisterDesc {
    RegisterDesc::physical(regmap::FPSW, regmap::ARCH, 16)
}
fn mxcsr() -> RegisterDesc {
    RegisterDesc::new(RegisterId::system(regmap::MXCSR, regmap::ARCH), 32)
}
fn u128_bits(value: u128) -> BitVector {
    BitVector::from_limbs(128, &[value as u64, (value >> 64) as u64]).unwrap()
}

fn decode_context() -> DecodeContext<NoDecodeState> {
    DecodeContext::for_manifest(
        &X86_MANIFEST,
        LONG64,
        EnabledFeatures::try_from_iter(
            (0..X86_MANIFEST.extensions.len()).map(|id| {
                DecodeFeature(u16::try_from(id).expect("x86 extension catalog fits u16"))
            }),
            &ResourceLimits::STANDARD,
        )
        .expect("all x86 extensions form a valid feature set"),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .expect("long64 decode context")
}

/// Decode `bytes`, check it reached the `mnemonic` row, and run it.
pub fn run(mnemonic: &str, bytes: &[u8], setup: &Setup) -> Outcome {
    let instruction = IcedX86Decoder
        .decode(bytes, 0x1000, &decode_context())
        .unwrap_or_else(|error| panic!("{bytes:02x?} did not decode: {error}"))
        .instruction;
    let entry = lookup(
        X86_SEMANTICS,
        sem_index(instruction.instruction())
            .unwrap_or_else(|| panic!("{mnemonic}: no semantic-table identity")),
    )
    .expect("semantic index in range");
    assert_eq!(
        entry.mnemonic, mnemonic,
        "{bytes:02x?} decoded to the wrong row"
    );

    let mut env = Oracle::default();
    let c = &mut env.concrete;
    for cid in 0..16 {
        c.set_register(
            regmap::gpr(cid, 64),
            BitVector::from_u64(0x1111_1111_1111_1111 * u64::from(cid), 64).unwrap(),
        )
        .unwrap();
    }
    for cid in [regmap::RSI, regmap::RDI] {
        c.set_register(
            regmap::gpr(cid, 64),
            BitVector::from_u64(MEMORY, 64).unwrap(),
        )
        .unwrap();
    }
    // MMX needs CR0.EM/TS clear and the SSE bridge forms CR4.OSFXSR.
    for (cid, value) in [(regmap::CR_BASE, 0), (regmap::CR_BASE + 4, 1 << 9)] {
        c.set_register(
            regmap::system(cid, 64),
            BitVector::from_u64(value, 64).unwrap(),
        )
        .unwrap();
    }
    for p in 0..8 {
        let low = match p {
            1 => setup.mm1,
            2 => setup.mm2,
            _ => 0x0123_4567_89ab_cdef ^ u64::from(p),
        };
        c.set_register(
            st(p),
            BitVector::from_limbs(80, &[low, START_EXPONENT]).unwrap(),
        )
        .unwrap();
    }
    for i in 0..16 {
        let value = match i {
            1 => setup.xmm1,
            2 => setup.xmm2,
            _ => 0x7777_u128 * u128::from(i),
        };
        c.set_register(xmm(i), u128_bits(value)).unwrap();
    }
    c.set_register(fptw(), BitVector::from_u64(0xffff, 16).unwrap())
        .unwrap();
    c.set_register(top(), BitVector::from_u64(START_TOP, 3).unwrap())
        .unwrap();
    c.set_register(fpcw(), BitVector::from_u64(FCW_DEFAULT, 16).unwrap())
        .unwrap();
    c.set_register(fpsw(), BitVector::from_u64(START_FSW, 16).unwrap())
        .unwrap();
    c.set_register(
        mxcsr(),
        BitVector::from_u64(u64::from(setup.mxcsr), 32).unwrap(),
    )
    .unwrap();
    c.initialize_memory_bytes(
        AddrSpace::Data,
        &BitVector::from_u64(MEMORY, 64).unwrap(),
        &setup.memory,
    )
    .unwrap();

    let execution = {
        let mut emitter = ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
        let mut state = NoState;
        let control = {
            let mut context = LiftCtx {
                emitter: &mut emitter,
                arch: &X86_MANIFEST,
                mode: LONG64,
                profile: profile_of(LONG64).expect("long64 profile"),
                insn_va: instruction.address(),
                next_va: instruction.next_address(),
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            architectura::x86::lift(&mut context, &instruction, entry)
        };
        emitter.finish_vm(control)
    };
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{mnemonic} {bytes:02x?}: {:?}",
        execution.completion
    );
    let c = &env.concrete;
    let image = |p| {
        let limbs = c.register(st(p)).unwrap().limbs().to_vec();
        (limbs[0], limbs[1] & 0xffff)
    };
    let vector = |i| {
        let limbs = c.register(xmm(i)).unwrap().limbs().to_vec();
        u128::from(limbs[0]) | (u128::from(limbs[1]) << 64)
    };
    let memory = std::array::from_fn(|i| {
        c.memory_byte(
            AddrSpace::Data,
            &BitVector::from_u64(MEMORY + i as u64, 64).unwrap(),
        )
        .unwrap()
    });
    Outcome {
        mm1: image(1),
        mm2: image(2),
        xmm1: vector(1),
        xmm2: vector(2),
        memory,
        tags: c.register(fptw()).unwrap().low_u64(),
        top: c.register(top()).unwrap().low_u64(),
        fsw: c.register(fpsw()).unwrap().low_u64(),
        mxcsr: c.register(mxcsr()).unwrap().low_u64() as u32,
    }
}

/// The x87 side effects of an MMX-touching instruction: TOP = 0 (in the TOP
/// cell and FSW[13:11]), all tags valid.
pub fn assert_mmx_state(name: &str, out: &Outcome) {
    assert_eq!(out.tags, 0, "{name}: MMX use marks every tag valid");
    assert_eq!(out.top, 0, "{name}: MMX use resets TOP");
    assert_eq!(
        out.fsw,
        START_FSW & !(7 << 11),
        "{name}: FSW's TOP field follows TOP and nothing else changes"
    );
}

/// No x87 transition at all.
pub fn assert_x87_untouched(name: &str, out: &Outcome) {
    assert_eq!(out.tags, 0xffff, "{name}: tag word untouched");
    assert_eq!(out.top, START_TOP, "{name}: TOP untouched");
    assert_eq!(out.fsw, START_FSW, "{name}: FSW untouched");
}

// ───────────────────────────── FP oracle ─────────────────────────────

#[derive(Default)]
struct Oracle {
    concrete: ConcreteEnvironment,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Dir {
    Nearest,
    Zero,
    Down,
    Up,
}

impl Oracle {
    fn rounding(&mut self, mode: RoundMode) -> Result<Dir, EnvironmentError> {
        Ok(match mode {
            RoundMode::Dynamic => {
                let mxcsr = self.concrete.read_register(mxcsr())?.low_u64();
                match (mxcsr >> 13) & 3 {
                    0 => Dir::Nearest,
                    1 => Dir::Down,
                    2 => Dir::Up,
                    _ => Dir::Zero,
                }
            }
            RoundMode::Nearest => Dir::Nearest,
            RoundMode::Zero => Dir::Zero,
            RoundMode::Down => Dir::Down,
            RoundMode::Up => Dir::Up,
            other => {
                return Err(EnvironmentError::unsupported(
                    "floating point",
                    format!("oracle has no {other:?} rounding"),
                ))
            }
        })
    }
}

/// Round an exactly-held binary64 value to binary32 in `dir`.
fn f64_to_f32(exact: f64, dir: Dir) -> (f32, u32) {
    let near = exact as f32;
    if f64::from(near) == exact {
        return (near, 0);
    }
    let inexact = FpExceptionFlags::INEXACT.bits();
    let toward = |up: bool| -> f32 {
        // The neighbour of `near` on the requested side of `exact`.
        if (f64::from(near) > exact) == up {
            near
        } else if up {
            f32::from_bits(if near >= 0.0 {
                near.to_bits() + 1
            } else {
                near.to_bits() - 1
            })
        } else {
            f32::from_bits(if near > 0.0 {
                near.to_bits() - 1
            } else {
                near.to_bits() + 1
            })
        }
    };
    let value = match dir {
        Dir::Nearest => near,
        Dir::Up => toward(true),
        Dir::Down => toward(false),
        Dir::Zero => toward(exact < 0.0),
    };
    let overflow = if value.is_infinite() {
        FpExceptionFlags::OVERFLOW.bits()
    } else {
        0
    };
    (value, inexact | overflow)
}

fn round_integral(value: f64, dir: Dir) -> f64 {
    match dir {
        Dir::Nearest => value.round_ties_even(),
        Dir::Zero => value.trunc(),
        Dir::Down => value.floor(),
        Dir::Up => value.ceil(),
    }
}

fn float(bits: u16, value: &BitVector) -> Result<f64, EnvironmentError> {
    match bits {
        32 => Ok(f64::from(f32::from_bits(value.low_u64() as u32))),
        64 => Ok(f64::from_bits(value.low_u64())),
        _ => Err(EnvironmentError::unsupported(
            "floating point",
            "binary32/64 only",
        )),
    }
}

fn from_exact(exact: f64, to_bits: u16, dir: Dir) -> Result<(u64, u32), EnvironmentError> {
    match to_bits {
        32 => {
            let (value, flags) = f64_to_f32(exact, dir);
            Ok((u64::from(value.to_bits()), flags))
        }
        // Inputs here are exactly representable in binary64.
        64 => Ok((exact.to_bits(), 0)),
        _ => Err(EnvironmentError::unsupported(
            "floating point",
            "binary32/64 only",
        )),
    }
}

impl FloatingPointEnvironment for Oracle {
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
        let refuse = |detail: &str| EnvironmentError::unsupported("floating point", detail);
        let (value, bits, flags) = match request {
            FloatingPointRequest::Binary {
                op,
                left,
                right,
                bits: 32,
                round,
            } => {
                let dir = self.rounding(*round)?;
                let (l, r) = (float(32, left)?, float(32, right)?);
                let exact = match op {
                    FpOp::Add => l + r,
                    FpOp::Sub => l - r,
                    FpOp::Mul => l * r,
                    _ => return Err(refuse("binary32 add/sub/mul only")),
                };
                if dir != Dir::Nearest {
                    return Err(refuse("binary32 arithmetic is round-to-nearest only"));
                }
                let (value, flags) = from_exact(exact, 32, dir)?;
                (value, 32, flags)
            }
            FloatingPointRequest::FromInteger {
                value,
                to_bits,
                signed,
                round,
            } => {
                let dir = self.rounding(*round)?;
                let width = value.bits();
                if width > 32 {
                    return Err(refuse("integers up to 32 bits"));
                }
                let raw = value.low_u64();
                let exact = if *signed {
                    ((raw << (64 - width)) as i64 >> (64 - width)) as f64
                } else {
                    raw as f64
                };
                let (value, flags) = from_exact(exact, *to_bits, dir)?;
                (value, *to_bits, flags)
            }
            FloatingPointRequest::ToInteger {
                value,
                to_bits,
                signed: true,
                round,
            } => {
                let dir = self.rounding(*round)?;
                let x = float(value.bits(), value)?;
                let indefinite = 1u64 << (to_bits - 1);
                let max = (indefinite - 1) as f64;
                let min = -(indefinite as f64);
                let rounded = round_integral(x, dir);
                if x.is_nan() || rounded > max || rounded < min {
                    (indefinite, *to_bits, FpExceptionFlags::INVALID.bits())
                } else {
                    let flags = if rounded == x {
                        0
                    } else {
                        FpExceptionFlags::INEXACT.bits()
                    };
                    let mask = u64::MAX >> (64 - to_bits);
                    ((rounded as i64 as u64) & mask, *to_bits, flags)
                }
            }
            _ => {
                return Err(refuse(
                    "oracle: binary32 arithmetic and integer conversions",
                ))
            }
        };
        let value = BitVector::from_u64(value, bits)
            .map_err(|error| EnvironmentError::failure("floating point", error.to_string()))?;
        Ok((value, flags))
    }
}

impl RegisterEnvironment for Oracle {
    fn read_register(&mut self, register: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        self.concrete.read_register(register)
    }
    fn write_register(
        &mut self,
        register: RegisterDesc,
        value: &BitVector,
        policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.concrete.write_register(register, value, policy)
    }
}

impl MemoryEnvironment for Oracle {
    fn load_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.concrete.load_memory(address, request)
    }
    fn store_memory(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.concrete.store_memory(address, value, request)
    }
}

impl ChoiceEnvironment for Oracle {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        self.concrete.choose(spec, context)
    }
}

impl OpaqueEnvironment for Oracle {
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        self.concrete.invoke_opaque(invocation)
    }
}
