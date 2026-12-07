//! Concrete AVX512-FP16 execution against a software binary16 oracle.
//!
//! The host has no AVX512-FP16, so the oracle is `architectura::reference::softfloat`: every
//! binary16 add, subtract, multiply and fused multiply-add the lifted program
//! asks for is answered by the exact single-rounding FMA (`a·1 ± b`, `a·b ± 0`),
//! with its IEEE status, and comparisons by an exact binary16 decode. The
//! expected results are computed independently from the SDM pseudocode with the
//! same primitives, so these tests check the program's composition — lane
//! extraction, write masking, the complex-multiply operation order and its
//! rounding points, NaN-preserving negation, the compare predicate table and
//! MXCSR status folding — rather than the arithmetic itself.
//!
//! The same oracle answers the `{er}` SCALEF primitives (`x86.vscalef{ph,ps,pd}.er`)
//! for finite operands whose `2^floor(src2)` is representable, rounding by the
//! `rounding_control` selector the program hands it; the `{er}` tests pin the
//! expected bits per rounding mode by hand.

use architectura::reference::softfloat::{
    fused_multiply_add, FloatFormat, FmaSigns, FpControl, NanPropagation, Rounding, SubnormalPolicy,
};
use architectura::reference::{
    BitVector, ChoiceEnvironment, ConcreteEnvironment, EnvironmentError, FloatingPointEnvironment,
    FloatingPointRequest, MemoryEnvironment, OpaqueEnvironment, OpaqueInvocation,
    ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig, RegisterEnvironment,
};
use architectura::x86::decode::{sem_index, IcedX86Decoder};
use architectura::x86::{profile_of, regmap, LONG64, PROT32, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    lookup, BinaryMode, ChoiceContext, ChoiceSpec, CpuMode, DecodeContext, Decoder,
    EnabledFeatures, FpCmp, FpExceptionFlags, FpOp, InsnView, LiftCtx, MemoryAccessRequest,
    NoDecodeState, NoState, RegisterDesc, RegisterId, RegisterWritePolicy, ResourceLimits,
    RoundMode,
};
use iced_x86::{Code, Encoder, Instruction, Register, RoundingControl};

const ONE: u64 = 0x3c00;
const POSITIVE_ZERO: u64 = 0x0000;
const NEGATIVE_ZERO: u64 = 0x8000;
const MXCSR_DEFAULT: u64 = 0x1f80;
const MXCSR_IE: u64 = 1 << 0;
const MXCSR_PE: u64 = 1 << 5;

/// Each EVEX `{er}` rounding control, the oracle rounding it names, and the
/// `embedded_rounding` selector a program hands an opaque primitive for it.
const EMBEDDED_ROUNDINGS: [(RoundingControl, Rounding, u64); 4] = [
    (RoundingControl::RoundToNearest, Rounding::NearestEven, 0),
    (RoundingControl::RoundDown, Rounding::TowardNegative, 1),
    (RoundingControl::RoundUp, Rounding::TowardPositive, 2),
    (RoundingControl::RoundTowardZero, Rounding::TowardZero, 3),
];

// ───────────────────────────── oracle ─────────────────────────────

fn control(round: Rounding) -> FpControl {
    FpControl {
        round,
        // FP16 instructions never consult MXCSR.DAZ/FTZ.
        subnormal: SubnormalPolicy::IEEE,
        nan: NanPropagation::IN_ORDER,
    }
}

fn fma16(a: u64, b: u64, c: u64, signs: FmaSigns, round: Rounding) -> (u64, FpExceptionFlags) {
    fused_multiply_add(FloatFormat::BINARY16, a, b, c, signs, control(round))
}

fn add16(a: u64, b: u64, round: Rounding) -> (u64, FpExceptionFlags) {
    fma16(a, ONE, b, FmaSigns::ADD, round)
}

fn sub16(a: u64, b: u64, round: Rounding) -> (u64, FpExceptionFlags) {
    fma16(a, ONE, b, FmaSigns::SUBTRACT, round)
}

/// `a·b` rounded once. The zero addend is the identity for every product,
/// including an exact zero: `+0 + −0 = +0` except toward −∞, where `−0 + +0 = −0`.
fn mul16(a: u64, b: u64, round: Rounding) -> (u64, FpExceptionFlags) {
    let zero = if round == Rounding::TowardNegative {
        POSITIVE_ZERO
    } else {
        NEGATIVE_ZERO
    };
    fma16(a, b, zero, FmaSigns::ADD, round)
}

/// An exact binary16 decode: `(is_nan, is_signalling, is_subnormal, value)`.
fn decode16(bits: u64) -> (bool, bool, bool, f64) {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = (bits >> 10) & 0x1f;
    let fraction = bits & 0x3ff;
    match exponent {
        0x1f if fraction != 0 => (true, fraction & 0x200 == 0, false, f64::NAN),
        0x1f => (false, false, false, sign * f64::INFINITY),
        0 => (
            false,
            false,
            fraction != 0,
            sign * fraction as f64 * 2f64.powi(-24),
        ),
        _ => (
            false,
            false,
            false,
            sign * (1024 + fraction) as f64 * 2f64.powi(exponent as i32 - 25),
        ),
    }
}

fn compare16(predicate: FpCmp, left: u64, right: u64) -> Option<(bool, FpExceptionFlags)> {
    let (left_nan, left_snan, left_sub, a) = decode16(left);
    let (right_nan, right_snan, right_sub, b) = decode16(right);
    let unordered = left_nan || right_nan;
    let mut flags = FpExceptionFlags::NONE;
    if left_snan || right_snan {
        flags.insert(FpExceptionFlags::INVALID);
    }
    if left_sub || right_sub {
        flags.insert(FpExceptionFlags::SUBNORMAL_INPUT);
    }
    let value = match predicate {
        FpCmp::Oeq => a == b,
        FpCmp::Olt => a < b,
        FpCmp::Ole => a <= b,
        FpCmp::Ogt => a > b,
        FpCmp::Oge => a >= b,
        FpCmp::One => !unordered && a != b,
        FpCmp::Ord => !unordered,
        FpCmp::Uno => unordered,
        FpCmp::Ueq => unordered || a == b,
        FpCmp::Une => unordered || a != b,
        _ => return None,
    };
    Some((value, flags))
}

/// The neutral `FpExceptionFlags` image folded into MXCSR's IE DE ZE OE UE PE.
fn mxcsr_bits(flags: FpExceptionFlags) -> u64 {
    let raw = u64::from(flags.bits());
    (raw & 1) | ((raw & 0x1e) << 1) | ((raw & 0x20) >> 4)
}

// ───────────────────────────── environment ─────────────────────────────

fn mxcsr_register() -> RegisterDesc {
    RegisterDesc::new(RegisterId::system(regmap::MXCSR, regmap::ARCH), 32)
}

fn xmm(index: u32) -> RegisterDesc {
    RegisterDesc::physical(regmap::VEC_BASE + index, regmap::ARCH, 128)
}

fn k(index: u32) -> RegisterDesc {
    RegisterDesc::physical(regmap::K_BASE + index, regmap::ARCH, 64)
}

#[derive(Default)]
struct Binary16Oracle {
    concrete: ConcreteEnvironment,
    /// `(identity, rounding selector)` of every `{er}` SCALEF primitive call.
    scalef_calls: Vec<(String, u64)>,
}

impl Binary16Oracle {
    fn rounding(&mut self, mode: RoundMode) -> Result<Rounding, EnvironmentError> {
        if mode == RoundMode::Dynamic {
            let mxcsr = self.concrete.read_register(mxcsr_register())?.low_u64();
            return Ok(match (mxcsr >> 13) & 3 {
                0 => Rounding::NearestEven,
                1 => Rounding::TowardNegative,
                2 => Rounding::TowardPositive,
                _ => Rounding::TowardZero,
            });
        }
        Rounding::try_from(mode)
            .map_err(|error| EnvironmentError::unsupported("floating point", error.to_string()))
    }
}

impl RegisterEnvironment for Binary16Oracle {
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

impl MemoryEnvironment for Binary16Oracle {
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

impl ChoiceEnvironment for Binary16Oracle {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        self.concrete.choose(spec, context)
    }
}

impl OpaqueEnvironment for Binary16Oracle {
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        let identity = invocation.descriptor.identity.name.as_str();
        let element = match identity {
            "x86.vscalefph.er" => 16,
            "x86.vscalefps.er" => 32,
            "x86.vscalefpd.er" => 64,
            _ => return self.concrete.invoke_opaque(invocation),
        };
        let format = match element {
            16 => FloatFormat::BINARY16,
            32 => FloatFormat::BINARY32,
            _ => FloatFormat::BINARY64,
        };
        let refuse = |detail: &str| EnvironmentError::unsupported("scalef oracle", detail);
        let [source, scale, selector] = invocation.arguments else {
            return Err(refuse("expects (src1, src2, rounding_control)"));
        };
        let round = match selector.low_u64() {
            0 => Rounding::NearestEven,
            1 => Rounding::TowardNegative,
            2 => Rounding::TowardPositive,
            3 => Rounding::TowardZero,
            _ => {
                return Err(refuse(
                    "the {er} path must carry a static rounding selector",
                ))
            }
        };
        self.scalef_calls
            .push((identity.to_owned(), selector.low_u64()));
        let lanes = source.bits() / element;
        let mut result = vec![0u64; usize::from(source.bits()).div_ceil(64)];
        for lane in 0..lanes {
            let exponent = float_value(lane_bits(scale, element, lane), element)
                .filter(|value| value.is_finite())
                .ok_or_else(|| refuse("finite scale operands only"))?
                .floor();
            let factor = power_of_two(element, exponent)
                .ok_or_else(|| refuse("2^floor(src2) must be representable"))?;
            // The product is never an exact zero here, so the addend's sign
            // cannot show through.
            let (value, _) = fused_multiply_add(
                format,
                lane_bits(source, element, lane),
                factor,
                1 << (element - 1),
                FmaSigns::ADD,
                control(round),
            );
            set_lane_bits(&mut result, element, lane, value);
        }
        BitVector::from_limbs(source.bits(), &result)
            .map(|value| vec![value])
            .map_err(|error| EnvironmentError::failure("scalef oracle", error.to_string()))
    }
}

fn lane_bits(value: &BitVector, element: u16, lane: u16) -> u64 {
    let offset = usize::from(element) * usize::from(lane);
    let word = value.limbs()[offset / 64] >> (offset % 64);
    if element == 64 {
        word
    } else {
        word & ((1 << element) - 1)
    }
}

fn set_lane_bits(limbs: &mut [u64], element: u16, lane: u16, value: u64) {
    let offset = usize::from(element) * usize::from(lane);
    limbs[offset / 64] |= value << (offset % 64);
}

/// The value of a binary16/32/64 encoding.
fn float_value(bits: u64, element: u16) -> Option<f64> {
    match element {
        16 => Some(decode16(bits).3),
        32 => Some(f64::from(f32::from_bits(bits as u32))),
        64 => Some(f64::from_bits(bits)),
        _ => None,
    }
}

/// The binary16/32/64 encoding of `2^exponent`, when it is representable as a
/// normal or subnormal.
fn power_of_two(element: u16, exponent: f64) -> Option<u64> {
    let (fraction_bits, bias) = match element {
        16 => (10i64, 15i64),
        32 => (23, 127),
        64 => (52, 1023),
        _ => return None,
    };
    let biased = exponent as i64 + bias;
    let max_biased = (1i64 << (i64::from(element) - fraction_bits - 1)) - 2;
    if biased > max_biased {
        None
    } else if biased >= 1 {
        Some((biased as u64) << fraction_bits)
    } else if biased > -fraction_bits {
        Some(1 << (fraction_bits + biased - 1))
    } else {
        None
    }
}

impl FloatingPointEnvironment for Binary16Oracle {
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
                bits: 16,
                round,
            } => {
                let round = self.rounding(*round)?;
                let (left, right) = (left.low_u64(), right.low_u64());
                let (value, flags) = match op {
                    FpOp::Add => add16(left, right, round),
                    FpOp::Sub => sub16(left, right, round),
                    FpOp::Mul => mul16(left, right, round),
                    _ => return Err(refuse("binary16 oracle: add/sub/mul only")),
                };
                (value, 16, flags)
            }
            FloatingPointRequest::FusedMultiplyAdd {
                left,
                right,
                addend,
                bits: 16,
                round,
            } => {
                let round = self.rounding(*round)?;
                let (value, flags) = fma16(
                    left.low_u64(),
                    right.low_u64(),
                    addend.low_u64(),
                    FmaSigns::ADD,
                    round,
                );
                (value, 16, flags)
            }
            FloatingPointRequest::Compare {
                predicate,
                left,
                right,
                bits: 16,
            } => {
                let (value, flags) = compare16(*predicate, left.low_u64(), right.low_u64())
                    .ok_or_else(|| refuse("binary16 oracle: unsupported predicate"))?;
                (u64::from(value), 1, flags)
            }
            _ => return Err(refuse("binary16 oracle: unsupported request")),
        };
        let value = BitVector::from_u64(value, bits)
            .map_err(|error| EnvironmentError::failure("floating point", error.to_string()))?;
        Ok((value, flags.bits()))
    }
}

// ───────────────────────────── execution ─────────────────────────────

fn decode_context(mode: CpuMode) -> DecodeContext<NoDecodeState> {
    DecodeContext::for_manifest(
        &X86_MANIFEST,
        mode,
        EnabledFeatures::try_from_iter(
            (0..X86_MANIFEST.extensions.len()).map(|id| {
                architectura_core::DecodeFeature(u16::try_from(id).expect("small manifest"))
            }),
            &ResourceLimits::STANDARD,
        )
        .unwrap(),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .unwrap()
}

fn halves(lanes: [u16; 8]) -> BitVector {
    let mut value = 0u128;
    for (lane, half) in lanes.iter().enumerate() {
        value |= u128::from(*half) << (16 * lane);
    }
    BitVector::from_u128(value, 128).unwrap()
}

fn lanes_of(value: &BitVector) -> [u16; 8] {
    let limbs = value.limbs();
    let raw = u128::from(limbs[0]) | (u128::from(limbs[1]) << 64);
    std::array::from_fn(|lane| (raw >> (16 * lane)) as u16)
}

/// Run one encoding with the given registers; `None` when it exits through a
/// fault rather than falling through.
fn run(
    bytes: &[u8],
    mode: CpuMode,
    registers: &[(RegisterDesc, BitVector)],
) -> Option<Binary16Oracle> {
    let instruction = IcedX86Decoder
        .decode(bytes, 0x1000, &decode_context(mode))
        .expect("decodes")
        .instruction;
    let index = sem_index(instruction.instruction()).expect("has a row");
    let entry = lookup(X86_SEMANTICS, index).expect("valid row");
    let mut environment = Binary16Oracle::default();
    environment
        .concrete
        .set_register(
            mxcsr_register(),
            BitVector::from_u64(MXCSR_DEFAULT, 32).unwrap(),
        )
        .unwrap();
    environment
        .concrete
        .set_register(
            RegisterDesc::new(RegisterId::system(regmap::CR_BASE + 4, regmap::ARCH), 64),
            BitVector::from_u64(1 << 10, 64).unwrap(),
        )
        .unwrap();
    for (register, value) in registers {
        environment
            .concrete
            .set_register(*register, value.clone())
            .unwrap();
    }
    let completion = {
        let mut emitter =
            ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
        let mut state = NoState;
        let control = {
            let mut context = LiftCtx {
                emitter: &mut emitter,
                arch: &X86_MANIFEST,
                mode,
                profile: profile_of(mode).unwrap(),
                insn_va: instruction.address(),
                next_va: instruction.next_address(),
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            architectura::x86::lift(&mut context, &instruction, entry)
        };
        emitter.finish_vm(control).completion
    };
    match completion {
        Ok(ReferenceCompletion::Control(_)) => Some(environment),
        Ok(ReferenceCompletion::ArchitecturalExit(_)) => None,
        Ok(other) => panic!(
            "{} ended in an unexpected completion: {other:?}",
            entry.mnemonic
        ),
        Err(error) => panic!("{} crossed a reference boundary: {error:?}", entry.mnemonic),
    }
}

fn read(environment: &mut Binary16Oracle, register: RegisterDesc) -> BitVector {
    environment.concrete.read_register(register).unwrap()
}

// ───────────────────────────── tests ─────────────────────────────

/// `vaddph xmm1{k1}{z}, xmm2, xmm3`: enabled lanes are the oracle sum, disabled
/// lanes are zero, and a disabled lane's inexact sum does not reach MXCSR.PE.
#[test]
fn vaddph_masks_lanes_and_their_status() {
    const VADDPH: &[u8] = &[0x62, 0xf5, 0x6c, 0x89, 0x58, 0xcb];
    // 1 + 2^-11 is a tie that rounds to 1 (inexact); every other pair is exact.
    let src1 = [
        0x3c00, 0x4000, 0xc200, 0x3c00, 0x7bff, 0x0001, 0x3555, 0x5640,
    ];
    let src2 = [
        0x1000, 0x3c00, 0x4000, 0x8000, 0x0000, 0x0001, 0x3555, 0xd640,
    ];
    for mode in [LONG64, PROT32] {
        for (mask, inexact_enabled) in [(0b1111_1110u64, false), (0b0000_0001, true)] {
            let mut environment = run(
                VADDPH,
                mode,
                &[
                    (xmm(1), halves([0xdead; 8])),
                    (xmm(2), halves(src1)),
                    (xmm(3), halves(src2)),
                    (k(1), BitVector::from_u64(mask, 64).unwrap()),
                ],
            )
            .expect("VADDPH falls through");
            let result = lanes_of(&read(&mut environment, xmm(1)));
            let mut status = FpExceptionFlags::NONE;
            for lane in 0..8 {
                if mask >> lane & 1 == 1 {
                    let (sum, flags) = add16(
                        u64::from(src1[lane]),
                        u64::from(src2[lane]),
                        Rounding::NearestEven,
                    );
                    assert_eq!(u64::from(result[lane]), sum, "lane {lane}");
                    status.insert(flags);
                } else {
                    assert_eq!(result[lane], 0, "lane {lane} is zeroed");
                }
            }
            let mxcsr = read(&mut environment, mxcsr_register()).low_u64();
            assert_eq!(mxcsr, MXCSR_DEFAULT | mxcsr_bits(status));
            assert_eq!(mxcsr & MXCSR_PE != 0, inexact_enabled);
        }
    }
}

/// The SDM complex multiply: `tmp := src1 · re(src2)` rounded, then each half is
/// one FMA into `tmp`. Operands are chosen so this differs from a single
/// rounding of the exact complex product.
#[test]
fn vfmulcph_rounds_at_every_fma_boundary() {
    const VFMULCPH: &[u8] = &[0x62, 0xf6, 0x6e, 0x08, 0xd6, 0xcb];
    // Pairs (re, im): (1+2i)(3+4i) = -5+10i exactly, then rounding-sensitive ones.
    let src1 = [
        0x3c00, 0x4000, 0x3c01, 0x3bff, 0x4d55, 0xc8f3, 0x2e66, 0x5a1d,
    ];
    let src2 = [
        0x4200, 0x4400, 0x3c01, 0x3c03, 0x3e3a, 0x4b97, 0xb19a, 0x0ccd,
    ];
    let mut environment = run(
        VFMULCPH,
        LONG64,
        &[
            (xmm(1), halves([0; 8])),
            (xmm(2), halves(src1)),
            (xmm(3), halves(src2)),
        ],
    )
    .expect("VFMULCPH falls through");
    let result = lanes_of(&read(&mut environment, xmm(1)));
    assert_eq!(&result[..2], &[0xc500, 0x4900], "(1+2i)(3+4i) = -5+10i");
    let round = Rounding::NearestEven;
    for pair in 0..4 {
        let (a0, a1) = (u64::from(src1[2 * pair]), u64::from(src1[2 * pair + 1]));
        let (b0, b1) = (u64::from(src2[2 * pair]), u64::from(src2[2 * pair + 1]));
        let (tmp_re, _) = mul16(a0, b0, round);
        let (tmp_im, _) = mul16(a1, b0, round);
        let negated = FmaSigns {
            negate_product: true,
            negate_addend: false,
        };
        let (re, _) = fma16(a1, b1, tmp_re, negated, round);
        let (im, _) = fma16(a0, b1, tmp_im, FmaSigns::ADD, round);
        assert_eq!(u64::from(result[2 * pair]), re, "pair {pair} real");
        assert_eq!(u64::from(result[2 * pair + 1]), im, "pair {pair} imaginary");
    }
}

/// `vfcmaddcsh xmm1{k1}, xmm2, xmm3`: conjugate accumulate into the low pair,
/// `xmm1[127:32] := xmm2[127:32]`, and a clear `k1[0]` keeps `xmm1[31:0]`.
#[test]
fn vfcmaddcsh_accumulates_the_conjugate_into_the_low_pair() {
    const VFCMADDCSH: &[u8] = &[0x62, 0xf6, 0x6f, 0x09, 0x57, 0xcb];
    let dest = [
        0x3800, 0xb400, 0x1111, 0x2222, 0x3333, 0x4444, 0x5555, 0x6666,
    ];
    let src1 = [
        0x4155, 0x3e66, 0x7001, 0x7002, 0x7003, 0x7004, 0x7005, 0x7006,
    ];
    let src2 = [0x3b33, 0xc0cd, 0x1, 0x2, 0x3, 0x4, 0x5, 0x6];
    for (mask, active) in [(1u64, true), (0, false)] {
        let mut environment = run(
            VFCMADDCSH,
            LONG64,
            &[
                (xmm(1), halves(dest)),
                (xmm(2), halves(src1)),
                (xmm(3), halves(src2)),
                (k(1), BitVector::from_u64(mask, 64).unwrap()),
            ],
        )
        .expect("VFCMADDCSH falls through");
        let result = lanes_of(&read(&mut environment, xmm(1)));
        assert_eq!(&result[2..], &src1[2..], "upper lanes come from src1");
        if active {
            let round = Rounding::NearestEven;
            let (a0, a1) = (u64::from(src1[0]), u64::from(src1[1]));
            let (b0, b1) = (u64::from(src2[0]), u64::from(src2[1]));
            let (tmp_re, _) = fma16(a0, b0, u64::from(dest[0]), FmaSigns::ADD, round);
            let (tmp_im, _) = fma16(a1, b0, u64::from(dest[1]), FmaSigns::ADD, round);
            let (re, _) = fma16(a1, b1, tmp_re, FmaSigns::ADD, round);
            let negated = FmaSigns {
                negate_product: true,
                negate_addend: false,
            };
            let (im, _) = fma16(a0, b1, tmp_im, negated, round);
            assert_eq!([u64::from(result[0]), u64::from(result[1])], [re, im]);
        } else {
            assert_eq!(&result[..2], &dest[..2], "merge-masking keeps the pair");
        }
    }
}

/// `vfmsub231ph xmm1, xmm2, xmm3` computes `src2·src3 − dest`; a NaN addend is
/// returned quieted with its own sign, never negated.
#[test]
fn vfmsub231ph_never_flips_a_nan_addend() {
    const VFMSUB231PH: &[u8] = &[0x62, 0xf6, 0x6d, 0x08, 0xba, 0xcb];
    let dest = [
        0x7e00, 0x7d00, 0x3c00, 0x4000, 0xc000, 0x0000, 0x3555, 0x1234,
    ];
    let src1 = [
        0x3c00, 0x3c00, 0x4000, 0x3e00, 0x3c00, 0x8000, 0x3555, 0x2345,
    ];
    let src2 = [
        0x4000, 0x4000, 0x4200, 0x3e00, 0x3c00, 0x3c00, 0x3555, 0x3456,
    ];
    let mut environment = run(
        VFMSUB231PH,
        LONG64,
        &[
            (xmm(1), halves(dest)),
            (xmm(2), halves(src1)),
            (xmm(3), halves(src2)),
        ],
    )
    .expect("VFMSUB231PH falls through");
    let result = lanes_of(&read(&mut environment, xmm(1)));
    assert_eq!(result[0], 0x7e00, "+QNaN addend stays positive");
    assert_eq!(result[1], 0x7f00, "+SNaN addend is quieted, sign kept");
    for lane in 2..8 {
        let (value, _) = fma16(
            u64::from(src1[lane]),
            u64::from(src2[lane]),
            u64::from(dest[lane]),
            FmaSigns::SUBTRACT,
            Rounding::NearestEven,
        );
        assert_eq!(u64::from(result[lane]), value, "lane {lane}");
    }
    let mxcsr = read(&mut environment, mxcsr_register()).low_u64();
    assert_ne!(mxcsr & MXCSR_IE, 0, "the SNaN addend is invalid");
}

/// imm8[4] flips a predicate between signalling and quiet: `LT_OS` is invalid
/// for a QNaN operand, `LT_OQ` is not; both are false on it.
#[test]
fn vcmpph_imm4_selects_signalling() {
    const LT_OQ: &[u8] = &[0x62, 0xf3, 0x6c, 0x08, 0xc2, 0xcb, 0x11];
    const LT_OS: &[u8] = &[0x62, 0xf3, 0x6c, 0x08, 0xc2, 0xcb, 0x01];
    let src1 = [
        0x3c00, 0x4000, 0x7e00, 0xbc00, 0x0001, 0x8000, 0x7c00, 0xfc00,
    ];
    let src2 = [
        0x4000, 0x3c00, 0x3c00, 0xbc00, 0x0002, 0x0000, 0x7c00, 0x7c00,
    ];
    // lt: 1<2, 2<1 no, NaN no, equal no, tiny yes, -0<+0 no, inf<inf no, -inf<inf yes.
    let expected = 0b1001_0001u64;
    for (bytes, invalid) in [(LT_OQ, false), (LT_OS, true)] {
        let mut environment = run(
            bytes,
            LONG64,
            &[
                (xmm(2), halves(src1)),
                (xmm(3), halves(src2)),
                (k(1), BitVector::from_u64(0, 64).unwrap()),
            ],
        )
        .expect("VCMPPH falls through");
        assert_eq!(read(&mut environment, k(1)).low_u64(), expected);
        let mxcsr = read(&mut environment, mxcsr_register()).low_u64();
        assert_eq!(mxcsr & MXCSR_IE != 0, invalid);
    }
}

// ───────────────────────────── embedded rounding ─────────────────────────────

fn zmm(index: u32) -> RegisterDesc {
    RegisterDesc::physical(regmap::VEC_BASE + index, regmap::ARCH, 512)
}

/// `code reg0, reg1, reg2` with EVEX embedded rounding `rc` (64-bit encoding).
fn encode_er(code: Code, registers: [Register; 3], rc: RoundingControl) -> Vec<u8> {
    let mut instruction = Instruction::with3(code, registers[0], registers[1], registers[2])
        .expect("register operands");
    instruction.set_rounding_control(rc);
    let mut encoder = Encoder::new(64);
    encoder.encode(&instruction, 0x1000).expect("{er} encodes");
    encoder.take_buffer()
}

fn pack(lanes: &[u64], element: u16, bits: u16) -> BitVector {
    let mut limbs = vec![0u64; usize::from(bits).div_ceil(64)];
    for (lane, value) in lanes.iter().enumerate() {
        set_lane_bits(&mut limbs, element, lane as u16, *value);
    }
    BitVector::from_limbs(bits, &limbs).unwrap()
}

fn unpack(value: &BitVector, element: u16) -> Vec<u64> {
    (0..value.bits() / element)
        .map(|lane| lane_bits(value, element, lane))
        .collect()
}

/// Scalar `{er}` binary16 arithmetic rounds lane 0 by the encoded RC, keeps
/// SRC1's upper lanes, and — `{er}` implying SAE — leaves MXCSR untouched even
/// though every case below is inexact.
#[test]
fn fp16_scalar_er_arithmetic_rounds_by_the_encoded_rc() {
    type Op = fn(u64, u64, Rounding) -> (u64, FpExceptionFlags);
    // 1 ± 2^-11·(1+2^-10) straddle a half ulp; (1+2^-10)^2 = 1 + 2^-9 + 2^-20.
    let cases: [(Code, u64, u64, Op); 3] = [
        (
            Code::EVEX_Vaddsh_xmm_k1z_xmm_xmmm16_er,
            0x3c00,
            0x1001,
            add16,
        ),
        (
            Code::EVEX_Vsubsh_xmm_k1z_xmm_xmmm16_er,
            0x3c00,
            0x1001,
            sub16,
        ),
        (
            Code::EVEX_Vmulsh_xmm_k1z_xmm_xmmm16_er,
            0x3c01,
            0x3c01,
            mul16,
        ),
    ];
    for (code, a, b, op) in cases {
        let mut outcomes = Vec::new();
        for (rc, round, _) in EMBEDDED_ROUNDINGS {
            let bytes = encode_er(code, [Register::XMM1, Register::XMM2, Register::XMM3], rc);
            let src1 = [
                a as u16, 0x1111, 0x2222, 0x3333, 0x4444, 0x5555, 0x6666, 0x7777,
            ];
            let mut environment = run(
                &bytes,
                LONG64,
                &[
                    (xmm(1), halves([0xdead; 8])),
                    (xmm(2), halves(src1)),
                    (xmm(3), halves([b as u16, 0, 0, 0, 0, 0, 0, 0])),
                ],
            )
            .unwrap_or_else(|| panic!("{code:?} falls through"));
            let result = lanes_of(&read(&mut environment, xmm(1)));
            let (expected, flags) = op(a, b, round);
            assert!(
                flags.contains(FpExceptionFlags::INEXACT),
                "{code:?} case is inexact"
            );
            assert_eq!(u64::from(result[0]), expected, "{code:?} {rc:?}");
            assert_eq!(result[1..], src1[1..], "{code:?} {rc:?} upper lanes");
            assert_eq!(
                read(&mut environment, mxcsr_register()).low_u64(),
                MXCSR_DEFAULT,
                "{code:?} {rc:?} raises nothing"
            );
            outcomes.push(expected);
        }
        outcomes.dedup();
        assert!(
            outcomes.len() > 1,
            "{code:?} cases must tell the modes apart"
        );
    }
}

/// `vfmadd213sh xmm1{er}, xmm2, xmm3`: `dest := src2·dest + src3` rounded once by
/// the encoded RC.
#[test]
fn vfmadd213sh_er_rounds_once_by_the_encoded_rc() {
    let (dest, src2, src3) = (0x3c01, 0x3c01, 0x1001);
    let mut outcomes = Vec::new();
    for (rc, round, _) in EMBEDDED_ROUNDINGS {
        let bytes = encode_er(
            Code::EVEX_Vfmadd213sh_xmm_k1z_xmm_xmmm16_er,
            [Register::XMM1, Register::XMM2, Register::XMM3],
            rc,
        );
        let destination = [
            dest as u16,
            0x1111,
            0x2222,
            0x3333,
            0x4444,
            0x5555,
            0x6666,
            0x7777,
        ];
        let mut environment = run(
            &bytes,
            LONG64,
            &[
                (xmm(1), halves(destination)),
                (xmm(2), halves([src2 as u16; 8])),
                (xmm(3), halves([src3 as u16; 8])),
            ],
        )
        .expect("VFMADD213SH falls through");
        let result = lanes_of(&read(&mut environment, xmm(1)));
        let (expected, _) = fma16(src2, dest, src3, FmaSigns::ADD, round);
        assert_eq!(u64::from(result[0]), expected, "{rc:?}");
        assert_eq!(result[1..], destination[1..], "{rc:?} upper lanes");
        assert_eq!(
            read(&mut environment, mxcsr_register()).low_u64(),
            MXCSR_DEFAULT
        );
        outcomes.push(expected);
    }
    outcomes.dedup();
    assert!(outcomes.len() > 1, "the case must tell the modes apart");
}

/// `vaddph zmm1{er}, zmm2, zmm3`: all 32 lanes round by the encoded RC.
#[test]
fn vaddph_zmm_er_rounds_every_lane_by_the_encoded_rc() {
    let src1: Vec<u64> = (0..32)
        .map(|lane| if lane % 2 == 0 { 0x3c00 } else { 0xbc00 })
        .collect();
    let src2: Vec<u64> = (0..32)
        .map(|lane| if lane % 4 < 2 { 0x1001 } else { 0x9001 })
        .collect();
    for (rc, round, _) in EMBEDDED_ROUNDINGS {
        let bytes = encode_er(
            Code::EVEX_Vaddph_zmm_k1z_zmm_zmmm512b16_er,
            [Register::ZMM1, Register::ZMM2, Register::ZMM3],
            rc,
        );
        let mut environment = run(
            &bytes,
            LONG64,
            &[
                (zmm(1), pack(&[0xdead; 32], 16, 512)),
                (zmm(2), pack(&src1, 16, 512)),
                (zmm(3), pack(&src2, 16, 512)),
            ],
        )
        .expect("VADDPH falls through");
        let result = unpack(&read(&mut environment, zmm(1)), 16);
        for lane in 0..32 {
            let (expected, _) = add16(src1[lane], src2[lane], round);
            assert_eq!(result[lane], expected, "{rc:?} lane {lane}");
        }
        assert_eq!(
            read(&mut environment, mxcsr_register()).low_u64(),
            MXCSR_DEFAULT
        );
    }
}

/// One SCALEF element width: the scale operand, four `src1` values whose
/// scaled products land between subnormals (a positive and a negative above a
/// half step, a positive and a negative tie), and each value's expected bits
/// under `[RN, RD, RU, RZ]`.
struct ScalefCase {
    element: u16,
    identity: &'static str,
    scale: u64,
    sources: [u64; 4],
    expected: [[u64; 4]; 4],
}

fn scalef_cases() -> [ScalefCase; 3] {
    [
        // 2^-20 = 16 binary16 subnormal steps: 16.75, -16.75, 16.5, -16.5.
        ScalefCase {
            element: 16,
            identity: "x86.vscalefph.er",
            scale: 0xcd00, // -20.0
            sources: [0x3c30, 0xbc30, 0x3c20, 0xbc20],
            expected: [
                [0x0011, 0x0010, 0x0011, 0x0010],
                [0x8011, 0x8011, 0x8010, 0x8010],
                [0x0010, 0x0010, 0x0011, 0x0010],
                [0x8010, 0x8011, 0x8010, 0x8010],
            ],
        },
        // 2^-140 = 512 binary32 subnormal steps: 512.75, -512.75, 512.5, -512.5.
        ScalefCase {
            element: 32,
            identity: "x86.vscalefps.er",
            scale: u64::from((-140.0f32).to_bits()),
            sources: [0x3f80_3000, 0xbf80_3000, 0x3f80_2000, 0xbf80_2000],
            expected: [
                [0x201, 0x200, 0x201, 0x200],
                [0x8000_0201, 0x8000_0201, 0x8000_0200, 0x8000_0200],
                [0x200, 0x200, 0x201, 0x200],
                [0x8000_0200, 0x8000_0201, 0x8000_0200, 0x8000_0200],
            ],
        },
        // 2^-1060 = 2^14 binary64 subnormal steps: ±(2^14 + 0.75), ±(2^14 + 0.5).
        ScalefCase {
            element: 64,
            identity: "x86.vscalefpd.er",
            scale: (-1060.0f64).to_bits(),
            sources: [
                0x3ff0_0030_0000_0000,
                0xbff0_0030_0000_0000,
                0x3ff0_0020_0000_0000,
                0xbff0_0020_0000_0000,
            ],
            expected: [
                [0x4001, 0x4000, 0x4001, 0x4000],
                [
                    0x8000_0000_0000_4001,
                    0x8000_0000_0000_4001,
                    0x8000_0000_0000_4000,
                    0x8000_0000_0000_4000,
                ],
                [0x4000, 0x4000, 0x4001, 0x4000],
                [
                    0x8000_0000_0000_4000,
                    0x8000_0000_0000_4001,
                    0x8000_0000_0000_4000,
                    0x8000_0000_0000_4000,
                ],
            ],
        },
    ]
}

/// VSCALEF{SH,SS,SD} and VSCALEF{PH,PS,PD} zmm with `{er}`: the result is
/// rounded by the encoded RC in every lane, and nothing reaches MXCSR.
/// The FP16 forms still hand the selector to an opaque primitive; FP32/64
/// compute the result directly in the DSL.
#[test]
fn vscalef_er_rounds_by_the_encoded_rc() {
    for case in scalef_cases() {
        let (scalar, packed) = match case.element {
            16 => (
                Code::EVEX_Vscalefsh_xmm_k1z_xmm_xmmm16_er,
                Code::EVEX_Vscalefph_zmm_k1z_zmm_zmmm512b16_er,
            ),
            32 => (
                Code::EVEX_Vscalefss_xmm_k1z_xmm_xmmm32_er,
                Code::EVEX_Vscalefps_zmm_k1z_zmm_zmmm512b32_er,
            ),
            _ => (
                Code::EVEX_Vscalefsd_xmm_k1z_xmm_xmmm64_er,
                Code::EVEX_Vscalefpd_zmm_k1z_zmm_zmmm512b64_er,
            ),
        };
        for (mode, (rc, _, selector)) in EMBEDDED_ROUNDINGS.into_iter().enumerate() {
            // Scalar: lane 0 per source value; SRC1's upper lanes pass through.
            for (index, source) in case.sources.iter().enumerate() {
                let bytes = encode_er(scalar, [Register::XMM1, Register::XMM2, Register::XMM3], rc);
                let lanes = 128 / case.element;
                let mut src1 =
                    vec![0x0123_4567_89ab_cdef & lane_mask(case.element); usize::from(lanes)];
                src1[0] = *source;
                let mut environment = run(
                    &bytes,
                    LONG64,
                    &[
                        (
                            xmm(1),
                            pack(&vec![0; usize::from(lanes)], case.element, 128),
                        ),
                        (xmm(2), pack(&src1, case.element, 128)),
                        (xmm(3), pack(&[case.scale], case.element, 128)),
                    ],
                )
                .unwrap_or_else(|| panic!("{scalar:?} falls through"));
                let result = unpack(&read(&mut environment, xmm(1)), case.element);
                assert_eq!(
                    result[0], case.expected[index][mode],
                    "{scalar:?} {rc:?} {source:#x}"
                );
                assert_eq!(result[1..], src1[1..], "{scalar:?} {rc:?} upper lanes");
                assert_eq!(
                    read(&mut environment, mxcsr_register()).low_u64(),
                    MXCSR_DEFAULT
                );
                if case.element == 16 {
                    assert_eq!(
                        environment.scalef_calls,
                        [(case.identity.to_owned(), selector)]
                    );
                } else {
                    assert!(environment.scalef_calls.is_empty());
                }
            }
            // Packed zmm: lane i scales sources[i % 4].
            let lanes = usize::from(512 / case.element);
            let src1: Vec<u64> = (0..lanes).map(|lane| case.sources[lane % 4]).collect();
            let bytes = encode_er(packed, [Register::ZMM1, Register::ZMM2, Register::ZMM3], rc);
            let mut environment = run(
                &bytes,
                LONG64,
                &[
                    (zmm(1), pack(&vec![0; lanes], case.element, 512)),
                    (zmm(2), pack(&src1, case.element, 512)),
                    (zmm(3), pack(&vec![case.scale; lanes], case.element, 512)),
                ],
            )
            .unwrap_or_else(|| panic!("{packed:?} falls through"));
            let result = unpack(&read(&mut environment, zmm(1)), case.element);
            for (lane, &got) in result.iter().enumerate().take(lanes) {
                assert_eq!(
                    got,
                    case.expected[lane % 4][mode],
                    "{packed:?} {rc:?} lane {lane}"
                );
            }
            assert_eq!(
                read(&mut environment, mxcsr_register()).low_u64(),
                MXCSR_DEFAULT
            );
            if case.element == 16 {
                assert_eq!(
                    environment.scalef_calls,
                    [(case.identity.to_owned(), selector)]
                );
            } else {
                assert!(environment.scalef_calls.is_empty());
            }
        }
    }
}

fn lane_mask(element: u16) -> u64 {
    if element == 64 {
        u64::MAX
    } else {
        (1 << element) - 1
    }
}
