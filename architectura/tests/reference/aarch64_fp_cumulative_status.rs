//! Guest-bound FPSR cumulative flags. Each case executes the live AArch64
//! program in a `ConcreteEnvironment` with the arm64 guest bindings, so the
//! numeric evaluator's ordered status reaches FPSR through the program's own
//! FP-state boundary, exactly as the C API machine resolves it.
#![cfg(feature = "arm64-guest")]

#[path = "fixtures/arm64_fp_state.rs"]
mod arm64_fp_state;
use architectura::arm64::guest::Bindings;
use architectura::arm64::{profile_of, programs, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS};
use architectura::reference::{
    execute_sem_program, BitVector, ConcreteEnvironment, ReferenceEmitterConfig,
    ReferenceProgramInput,
};
use architectura_core::{BinaryMode, FlowClass, InsnView, NoState, OperandView, RegisterDesc};

const IOC: u64 = 0x01;
const OFC: u64 = 0x04;
const IXC: u64 = 0x10;
const IDC: u64 = 0x80;
const QC: u64 = 1 << 27;
const FZ: u64 = 1 << 24;
const FZ16: u64 = 1 << 19;

struct Insn {
    operands: Vec<RegisterDesc>,
    shape: Option<(u16, u16)>,
    width: u16,
}

impl InsnView for Insn {
    fn operand_count(&self) -> usize {
        self.operands.len()
    }
    fn operand(&self, index: usize) -> OperandView {
        OperandView::Register(self.operands[index])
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
        self.shape
    }
}

fn gpr(number: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(number, regmap::ARCH, bits)
}

fn vreg(number: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(regmap::VEC_BASE + number, regmap::ARCH, bits)
}

fn scalar(operands: Vec<RegisterDesc>) -> Insn {
    Insn {
        width: operands[0].bits,
        operands,
        shape: None,
    }
}

fn half_vector(registers: [u32; 3], lanes: u16) -> Insn {
    Insn {
        operands: registers.iter().map(|&number| vreg(number, 128)).collect(),
        shape: Some((16, lanes)),
        width: 16 * lanes,
    }
}

fn pack16(lanes: [u16; 8]) -> u128 {
    lanes.iter().enumerate().fold(0, |packed, (lane, &value)| {
        packed | u128::from(value) << (16 * lane)
    })
}

/// Execute `mnemonic` with FPSR initially holding only QC, then return the
/// environment. QC must survive: cumulative flags are ORed into FPSR.
fn run(
    mnemonic: &str,
    insn: &Insn,
    fpcr: u64,
    inputs: &[(RegisterDesc, u128)],
) -> ConcreteEnvironment {
    let bindings = Bindings::configured(128, 128, 0, 0b100, None).unwrap();
    let mut environment = ConcreteEnvironment::new().with_arm64_bindings(bindings);
    for (register, value) in [(regmap::REG_FPCR, fpcr), (regmap::REG_FPSR, QC)] {
        environment
            .set_register(register, BitVector::from_u64(value, 32).unwrap())
            .unwrap();
    }
    for &(register, value) in inputs {
        environment
            .set_register(
                register,
                BitVector::from_u128(value, register.bits).unwrap(),
            )
            .unwrap();
    }
    arm64_fp_state::initialize(&mut environment);
    let program = programs::program_for(mnemonic).expect("live AArch64 program");
    let entry = ARM64_SEMANTICS
        .iter()
        .find(|entry| entry.mnemonic == mnemonic)
        .expect("AArch64 table row");
    let mut state = NoState;
    let execution = execute_sem_program(
        &mut environment,
        ReferenceEmitterConfig::default(),
        ReferenceProgramInput {
            program,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: profile_of(A64).unwrap(),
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
        execution.completion.is_ok(),
        "{mnemonic} reference execution failed: {:?}",
        execution.completion
    );
    environment
}

fn fpsr(environment: &ConcreteEnvironment) -> u64 {
    environment.register(regmap::REG_FPSR).unwrap().low_u64()
}

fn value(environment: &ConcreteEnvironment, register: RegisterDesc) -> u128 {
    let value = environment.register(register).unwrap();
    u128::from(value.limbs()[0]) | u128::from(value.limbs().get(1).copied().unwrap_or(0)) << 64
}

#[test]
fn fsqrt_of_two_is_inexact() {
    let insn = scalar(vec![vreg(0, 32), vreg(1, 32)]);
    let environment = run("FSQRT", &insn, 0, &[(vreg(1, 32), 0x4000_0000)]);
    assert_eq!(value(&environment, vreg(0, 128)), 0x3fb5_04f3);
    assert_eq!(fpsr(&environment), QC | IXC);
}

#[test]
fn fcvtzs_of_nan_is_invalid() {
    let insn = scalar(vec![gpr(0, 32), vreg(1, 32)]);
    let environment = run(
        "FCVTZS",
        &insn,
        0,
        &[
            (vreg(1, 32), 0x7fc0_0000),
            (gpr(0, 64), u128::from(u64::MAX)),
        ],
    );
    // An A64 W-register write zero-extends into the X parent.
    assert_eq!(value(&environment, gpr(0, 64)), 0);
    assert_eq!(fpsr(&environment), QC | IOC);
}

#[test]
fn vector_fcvtzs_accumulates_every_lane() {
    let insn = Insn {
        operands: vec![vreg(0, 128), vreg(1, 128)],
        shape: Some((32, 4)),
        width: 128,
    };
    let lanes = |words: [u32; 4]| {
        words.iter().enumerate().fold(0, |packed, (lane, &word)| {
            packed | u128::from(word) << (32 * lane)
        })
    };
    // NaN and 2^31 are invalid (IOC); 1.5 truncates inexactly (IXC).
    let source = lanes([0x7fc0_0000, 0x3fc0_0000, 0x4000_0000, 0x4f00_0000]);
    let environment = run("FCVTZS", &insn, 0, &[(vreg(1, 128), source)]);
    assert_eq!(
        value(&environment, vreg(0, 128)),
        lanes([0, 1, 2, 0x7fff_ffff])
    );
    assert_eq!(fpsr(&environment), QC | IOC | IXC);
}

#[test]
fn fmadd_flushes_a_denormal_input_under_fz_with_idc() {
    let insn = scalar(vec![vreg(0, 32), vreg(1, 32), vreg(2, 32), vreg(3, 32)]);
    let environment = run(
        "FMADD",
        &insn,
        FZ,
        &[
            (vreg(1, 32), 1),
            (vreg(2, 32), 0x3f80_0000),
            (vreg(3, 32), 0x3f80_0000),
        ],
    );
    // 0 * 1 + 1 after flushing is exact: IDC is the only exception.
    assert_eq!(value(&environment, vreg(0, 128)), 0x3f80_0000);
    assert_eq!(fpsr(&environment), QC | IDC);
}

#[test]
fn fabd_scvtf_and_fcvt_accumulate_their_rounding_exceptions() {
    // |1.0 - 2^-30| rounds to 1.0.
    let insn = scalar(vec![vreg(0, 32), vreg(1, 32), vreg(2, 32)]);
    let environment = run(
        "FABD",
        &insn,
        0,
        &[(vreg(1, 32), 0x3f80_0000), (vreg(2, 32), 0x3080_0000)],
    );
    assert_eq!(value(&environment, vreg(0, 128)), 0x3f80_0000);
    assert_eq!(fpsr(&environment), QC | IXC);

    // 2^24 + 1 is not representable in binary32.
    let insn = scalar(vec![vreg(0, 32), gpr(1, 32)]);
    let environment = run("SCVTF", &insn, 0, &[(gpr(1, 32), 0x0100_0001)]);
    assert_eq!(value(&environment, vreg(0, 128)), 0x4b80_0000);
    assert_eq!(fpsr(&environment), QC | IXC);

    // Narrowing 1e300 to binary32 overflows to +infinity.
    let insn = scalar(vec![vreg(0, 32), vreg(1, 64)]);
    let environment = run(
        "FCVT",
        &insn,
        0,
        &[(vreg(1, 64), 1e300_f64.to_bits().into())],
    );
    assert_eq!(value(&environment, vreg(0, 128)), 0x7f80_0000);
    assert_eq!(fpsr(&environment), QC | OFC | IXC);
}

#[test]
fn frsqrts_half_lanes_never_raise_idc_and_flush_only_under_fz16() {
    let insn = half_vector([0, 1, 2], 4);
    let inputs = [
        (vreg(1, 128), pack16([1, 1, 1, 1, 0, 0, 0, 0])),
        (
            vreg(2, 128),
            pack16([0x3c00, 0x3c00, 0x3c00, 0x3c00, 0, 0, 0, 0]),
        ),
    ];
    // FZ applies to S/D only: the FP16 denormal survives, (3 - 2^-24) / 2
    // rounds to 1.5 inexactly, and no IDC is raised.
    let environment = run("FRSQRTS", &insn, FZ, &inputs);
    assert_eq!(
        value(&environment, vreg(0, 128)),
        pack16([0x3e00, 0x3e00, 0x3e00, 0x3e00, 0, 0, 0, 0])
    );
    assert_eq!(fpsr(&environment), QC | IXC);

    // FZ16 flushes the FP16 denormal to zero, still without IDC, so the
    // result is exactly 1.5.
    let environment = run("FRSQRTS", &insn, FZ16, &inputs);
    assert_eq!(
        value(&environment, vreg(0, 128)),
        pack16([0x3e00, 0x3e00, 0x3e00, 0x3e00, 0, 0, 0, 0])
    );
    assert_eq!(fpsr(&environment), QC);
}

#[test]
fn frecps_eight_half_lanes_bind_the_upper_trace_group() {
    let insn = half_vector([0, 1, 2], 8);
    let mut operand = [0x3c00; 8];
    operand[7] = 0x3c01;
    let inputs = [
        (vreg(1, 128), pack16(operand)),
        (vreg(2, 128), pack16(operand)),
    ];
    // Lanes 0-6 compute 2 - 1*1 = 1 exactly; lane 7 computes
    // 2 - (1 + 2^-10)^2 = 1 - 2^-9 - 2^-20, which rounds to 1 - 2^-9.
    let environment = run("FRECPS", &insn, FZ, &inputs);
    let mut expected = [0x3c00; 8];
    expected[7] = 0x3bfc;
    assert_eq!(value(&environment, vreg(0, 128)), pack16(expected));
    assert_eq!(fpsr(&environment), QC | IXC);
}

/// Decode `word` at 0x1000 and execute its live lift (including the scalable
/// and optional-profile routes) against `environment`.
fn lift_word(word: u32, environment: &mut ConcreteEnvironment) {
    use architectura::reference::{ReferenceCompletion, ReferenceEmitter};
    use architectura_core::{
        DecodeContext, DecodeFeature, Decoder, EnabledFeatures, LiftCtx, NoDecodeState,
        ResourceLimits,
    };

    let context = DecodeContext::for_manifest(
        &ARM64_MANIFEST,
        A64,
        EnabledFeatures::try_from_iter(
            (0..ARM64_MANIFEST.extensions.len()).map(|i| DecodeFeature(i as u16)),
            &ResourceLimits::STANDARD,
        )
        .unwrap(),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .unwrap();
    let insn = architectura::arm64::decode::Farm64Decoder
        .decode(&word.to_le_bytes(), 0x1000, &context)
        .unwrap()
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(
        architectura::arm64::decode::sem_index(insn.instruction())
            .unwrap()
            .get(),
    )];
    let mut state = NoState;
    let mut emitter = ReferenceEmitter::new(environment, ReferenceEmitterConfig::default());
    let control = {
        let mut lift = LiftCtx {
            emitter: &mut emitter,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: profile_of(A64).unwrap(),
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };
        architectura::arm64::lift(&mut lift, &insn, entry)
    };
    let execution = emitter.finish_vm(control);
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{word:08x} crossed a reference boundary: {:?}",
        execution.completion
    );
}

/// `frecps z0.h, z1.h, z2.h` decoded and lifted through the scalable route
/// with a 128-bit SVE vector length. Its per-element reciprocal traces must bind
/// to `aarch64.sve.fp.scalar.effects` and follow the AdvSIMD FP16 rules.
#[test]
fn sve_frecps_half_lanes_accumulate_fpsr_without_idc() {
    // SVE implemented; SVE access, SIMD access and IsSVEEnabled; VL = 128 bits.
    let bindings = Bindings::configured(128, 128, 1, 0b100_0101, None).unwrap();
    let mut environment = ConcreteEnvironment::new().with_arm64_bindings(bindings);
    for (register, value) in [(regmap::REG_FPCR, FZ), (regmap::REG_FPSR, QC)] {
        environment
            .set_register(register, BitVector::from_u64(value, 32).unwrap())
            .unwrap();
    }
    // Lane 1: 2 - (1 + 2^-10)^2 is inexact. Lane 2: an FP16 denormal under
    // FZ (not FZ16) is neither flushed nor IDC; 2 - 2^-24 rounds to 2.0.
    let first = pack16([
        0x3c00, 0x3c01, 0x0001, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00,
    ]);
    let second = pack16([
        0x3c00, 0x3c01, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00,
    ]);
    for (number, low) in [(0, 0), (1, first), (2, second)] {
        let mut limbs = [0u64; 32];
        limbs[0] = low as u64;
        limbs[1] = (low >> 64) as u64;
        environment
            .set_register(
                regmap::scalable_vector(number),
                BitVector::from_limbs(2048, &limbs).unwrap(),
            )
            .unwrap();
    }

    lift_word(0x6542_1820, &mut environment);

    let result = environment.register(regmap::scalable_vector(0)).unwrap();
    assert_eq!(
        u128::from(result.limbs()[0]) | u128::from(result.limbs()[1]) << 64,
        pack16([0x3c00, 0x3bfc, 0x4000, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00])
    );
    assert_eq!(fpsr(&environment), QC | IXC);
}

/// FEAT_FHM `fmlal v0.2s, v1.2h, v2.h[0]`: lane 0 adds the FP16 product
/// `+0 * inf` to a signaling FP32 accumulator. FPProcessNaNs3H handles the
/// signaling addend first, so the result is the quieted addend with IOC, not
/// the default NaN of the quiet-addend inf*0 rule. Lane 1 is `1 + 1 * inf`.
#[test]
fn fmlal_signaling_accumulator_beats_the_inf_times_zero_default_nan() {
    // FEAT_FHM (feature bit 51) with SIMD access.
    let bindings = Bindings::configured(128, 128, 1 << 51, 0b100, None).unwrap();
    let mut environment = ConcreteEnvironment::new().with_arm64_bindings(bindings);
    for (register, value) in [(regmap::REG_FPCR, FZ), (regmap::REG_FPSR, QC)] {
        environment
            .set_register(register, BitVector::from_u64(value, 32).unwrap())
            .unwrap();
    }
    let accumulator = 0x3f80_0000_7fa0_0000_u128;
    let first = pack16([0x0000, 0x3c00, 0, 0, 0, 0, 0, 0]);
    let second = pack16([0x7c00, 0, 0, 0, 0, 0, 0, 0]);
    for (number, low) in [(0, accumulator), (1, first), (2, second)] {
        for bits in [16, 32, 64, 128] {
            environment
                .set_register(
                    vreg(number, bits),
                    BitVector::from_u128(low & (u128::MAX >> (128 - bits)), bits).unwrap(),
                )
                .unwrap();
        }
        let mut limbs = [0u64; 32];
        limbs[0] = low as u64;
        limbs[1] = (low >> 64) as u64;
        environment
            .set_register(
                regmap::scalable_vector(number),
                BitVector::from_limbs(2048, &limbs).unwrap(),
            )
            .unwrap();
    }
    lift_word(0x0f82_0020, &mut environment);
    assert_eq!(value(&environment, vreg(0, 128)), 0x7f80_0000_7fe0_0000);
    assert_eq!(fpsr(&environment), QC | IOC);
}
