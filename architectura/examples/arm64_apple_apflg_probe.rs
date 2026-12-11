//! Check the decoded Apple APFLG slice against the base A64 dataflow.
use architectura::arm64::{
    self,
    decode::{sem_index, Farm64Decoder},
    manifest::{ARM64_FEATURE_APPLE_APFLG, ARM64_FEATURE_FLAGM2},
    regmap::{self, REG_APPLE_APFLG_ENABLED, REG_APPLE_APFLG_FLAGS},
    A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    BitVector, ConcreteEnvironment, ExecutionEvent, ReferenceCompletion, ReferenceEmitter,
    ReferenceEmitterConfig, ReferenceExecution,
};
use architectura_core::{
    BinaryMode, DecodeContext, Decoder, EnabledFeatures, InsnView, LiftCtx, NoDecodeState, NoState,
    RegisterDesc, ResourceLimits,
};

const PC: u64 = 0x1000;
const MRS: u32 = 0xd53b_4200;
const MSR: u32 = 0xd51b_4200;
const AXFLAG: u32 = 0xd500_405f;
const XAFLAG: u32 = 0xd500_403f;

fn set(env: &mut ConcreteEnvironment, reg: RegisterDesc, value: u64) {
    env.set_register(reg, BitVector::from_u64(value, reg.bits).unwrap())
        .unwrap();
}

fn read(env: &ConcreteEnvironment, reg: RegisterDesc) -> u64 {
    env.register(reg).unwrap().low_u64()
}

fn decode_context(capable: bool, flagm2: bool) -> DecodeContext<NoDecodeState> {
    let limits = ResourceLimits::STANDARD;
    let enabled = EnabledFeatures::try_from_iter(
        capable
            .then_some(ARM64_FEATURE_APPLE_APFLG)
            .into_iter()
            .chain(flagm2.then_some(ARM64_FEATURE_FLAGM2)),
        &limits,
    )
    .unwrap();
    DecodeContext::for_manifest(&ARM64_MANIFEST, A64, enabled, NoDecodeState, &limits).unwrap()
}

fn run(env: &mut ConcreteEnvironment, word: u32, capable: bool) -> ReferenceExecution {
    let context = decode_context(capable, matches!(word, AXFLAG | XAFLAG));
    let insn = Farm64Decoder
        .decode(&word.to_le_bytes(), PC, &context)
        .unwrap()
        .instruction;
    assert_eq!(insn.aarch64_apple_apflg_implemented(), capable);
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(insn.instruction()).unwrap().get())];
    let mut emitter = ReferenceEmitter::new(env, ReferenceEmitterConfig::default());
    let lifted = arm64::lift_checked(
        &mut LiftCtx {
            emitter: &mut emitter,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: arm64::profile_of(A64).unwrap(),
            insn_va: PC,
            next_va: PC + 4,
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        },
        &insn,
        entry,
    );
    let execution = emitter.finish_vm(lifted);
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{word:#010x}: {:?}",
        execution.completion
    );
    execution
}

fn environment(a: u64, b: u64, carry: u64, zero: u64, mode: Option<bool>) -> ConcreteEnvironment {
    let bindings = arm64::guest::Bindings::configured(128, 128, 0, 0, None).unwrap();
    let mut env = ConcreteEnvironment::new().with_arm64_bindings(bindings);
    for (index, value) in [0x1234, a, b, 0, 0].into_iter().enumerate() {
        set(&mut env, regmap::gpr(index as u32, 64), value);
        set(&mut env, regmap::gpr(index as u32, 32), value);
    }
    for (cid, value) in [
        (regmap::N, 1),
        (regmap::Z, zero),
        (regmap::C, carry),
        (regmap::V, 1),
    ] {
        set(&mut env, regmap::flag(cid), value);
    }
    if let Some(enabled) = mode {
        set(&mut env, REG_APPLE_APFLG_ENABLED, u64::from(enabled));
        set(&mut env, REG_APPLE_APFLG_FLAGS, 3);
    }
    env
}

fn parity_and_adjust(result: u64, adjust: bool) -> u64 {
    u64::from((result as u8).count_ones().is_multiple_of(2)) | (u64::from(adjust) << 1)
}

fn addition(a: u64, b: u64, carry: u64) -> u64 {
    parity_and_adjust(
        a.wrapping_add(b).wrapping_add(carry),
        (a & 15) + (b & 15) + carry > 15,
    )
}

fn subtraction(a: u64, b: u64, borrow: u64) -> u64 {
    parity_and_adjust(
        a.wrapping_sub(b).wrapping_sub(borrow),
        (a & 15) < (b & 15) + borrow,
    )
}

fn check(word: u32, a: u64, b: u64, carry: u64, zero: u64, expected: u64) {
    let mut base = environment(a, b, carry, zero, None);
    let canonical = run(&mut base, word, false);
    run(&mut base, MRS | 4, false);
    let ordinary_nzcv = read(&base, regmap::gpr(4, 64));
    for mode in [false, true] {
        let mut env = environment(a, b, carry, zero, Some(mode));
        let result = run(&mut env, word, true);
        let canonical_writes: Vec<_> = result
            .outcome
            .state_delta
            .registers
            .iter()
            .filter(|write| write.register != REG_APPLE_APFLG_FLAGS)
            .cloned()
            .collect();
        assert_eq!(
            canonical_writes, canonical.outcome.state_delta.registers,
            "{word:#010x}"
        );
        if !mode {
            assert_eq!(
                result.outcome.state_delta, canonical.outcome.state_delta,
                "{word:#010x}"
            );
        }
        assert_eq!(
            read(&env, REG_APPLE_APFLG_FLAGS),
            if mode { expected } else { 3 },
            "{word:#010x}"
        );
        run(&mut env, MRS | 4, true);
        assert_eq!(
            read(&env, regmap::gpr(4, 64)),
            ordinary_nzcv | if mode { expected << 26 } else { 0 }
        );
        assert!(env.register(regmap::gpr(regmap::XZR, 64)).is_none());
    }
}

fn check_forms() {
    for size in [0, 1 << 31] {
        for (a, b) in [
            (0, 0),
            (0xf, 1),
            (0, 1),
            (1, 0),
            (0x80, 0xff),
            (0x8000_0000, u64::MAX),
            (u64::MAX, 1),
        ] {
            for carry in [0, 1] {
                // Rn=1, Rm=2. Include Rd aliasing both sources and zero.
                let a_reg = 1 << 5;
                let b_reg = 2 << 16;
                let regs = a_reg | b_reg;
                let imm = (b as u32) & 0xfff;
                let imm_operand = (imm << 10) | a_reg;
                let ands_imm = if size == 0 { 0x7200_1c20 } else { 0x7240_1c20 };
                for (word, expected) in [
                    (0x2b00_0000 | regs | 1, addition(a, b, 0)),
                    (0x6b00_0000 | regs | 2, subtraction(a, b, 0)),
                    (0x2b00_0000 | regs | 31, addition(a, b, 0)),
                    (0x6b00_0000 | regs | 31, subtraction(a, b, 0)),
                    (0x3100_0000 | imm_operand, addition(a, u64::from(imm), 0)),
                    (0x7100_0000 | imm_operand, subtraction(a, u64::from(imm), 0)),
                    (
                        0x3100_0000 | imm_operand | 31,
                        addition(a, u64::from(imm), 0),
                    ),
                    (
                        0x7100_0000 | imm_operand | 31,
                        subtraction(a, u64::from(imm), 0),
                    ),
                    (0x3a00_0000 | regs, addition(a, b, carry)),
                    (0x7a00_0000 | regs, subtraction(a, b, 1 - carry)),
                    (0x7a00_03e0 | b_reg, subtraction(0, b, 1 - carry)),
                    (0x6a00_0000 | regs, parity_and_adjust(a & b, false)),
                    (0x6a20_0000 | regs, parity_and_adjust(a & !b, false)),
                    (0x6a00_0000 | regs | 31, parity_and_adjust(a & b, false)),
                    (ands_imm, parity_and_adjust(a & 0xff, false)),
                    (ands_imm | 31, parity_and_adjust(a & 0xff, false)),
                ] {
                    check(word | size, a, b, carry, 0, expected);
                }
                // CCMP (register/immediate) with both outcomes of EQ.
                for zero in [0, 1] {
                    for (word, rhs) in [(0x7a42_0029, b), (0x7a4f_0829, 15)] {
                        check(
                            word | size,
                            a,
                            b,
                            carry,
                            zero,
                            if zero == 0 { 3 } else { subtraction(a, rhs, 0) },
                        );
                    }
                }
            }
        }
    }
}

fn check_nzcv() {
    for mode in [None, Some(false), Some(true)] {
        let mut env = environment(0, 0, 0, 0, mode);
        let capable = mode.is_some();
        let mask = if mode == Some(true) {
            0xfc00_0000
        } else {
            0xf000_0000
        };
        for source in [0, 1 << 26, 1 << 27, 15 << 28, u64::MAX] {
            set(&mut env, regmap::gpr(3, 64), source);
            let write = run(&mut env, MSR | 3, capable);
            let readback = run(&mut env, MRS | 4, capable);
            assert_eq!(read(&env, regmap::gpr(4, 64)), source & mask);
            for (event, name) in [(&write, "arm.msr"), (&readback, "arm.mrs")] {
                assert!(event.outcome.events.iter().any(|e| matches!(e,
                    ExecutionEvent::Opaque { descriptor, .. }
                        if descriptor.identity.name == name && descriptor.identity.revision == 0)));
            }
        }
        assert!(run(&mut env, MRS | 31, capable)
            .outcome
            .state_delta
            .registers
            .is_empty());
        run(&mut env, MSR | 31, capable);
        run(&mut env, MRS | 4, capable);
        assert_eq!(read(&env, regmap::gpr(4, 64)), 0);
    }
}

fn check_flagm2() {
    for word in [AXFLAG, XAFLAG] {
        for capable in [false, true] {
            let context = decode_context(capable, false);
            assert!(Farm64Decoder
                .decode(&word.to_le_bytes(), PC, &context)
                .is_err());
        }
    }

    for nzcv in 0..16_u64 {
        let z = nzcv & 4 != 0;
        let c = nzcv & 2 != 0;
        let v = nzcv & 1 != 0;
        let ax = (u64::from(z || v) << 2) | (u64::from(c && !v) << 1);
        let xa = (u64::from(!c && !z) << 3)
            | (u64::from(z && c) << 2)
            | (u64::from(z || c) << 1)
            | u64::from(!c && z);
        for (word, expected_nzcv) in [(AXFLAG, ax), (XAFLAG, xa)] {
            for mode in [None, Some(false), Some(true)] {
                let mut env = environment(0, 0, 0, 0, mode);
                let capable = mode.is_some();
                set(&mut env, regmap::gpr(3, 64), (nzcv << 28) | (3 << 26));
                run(&mut env, MSR | 3, capable);
                let execution = run(&mut env, word, capable);
                assert_eq!(
                    execution
                        .outcome
                        .state_delta
                        .registers
                        .iter()
                        .filter(|write| write.register == REG_APPLE_APFLG_FLAGS)
                        .count(),
                    usize::from(mode == Some(true)),
                    "{word:#010x}, input {nzcv:04b}, mode {mode:?}"
                );
                assert_eq!(
                    env.register(REG_APPLE_APFLG_FLAGS)
                        .map(|bits| bits.low_u64()),
                    mode.map(|active| if active { 0 } else { 3 })
                );
                run(&mut env, MRS | 4, capable);
                assert_eq!(
                    read(&env, regmap::gpr(4, 64)),
                    expected_nzcv << 28,
                    "{word:#010x}, input {nzcv:04b}, mode {mode:?}"
                );
            }
        }
    }
}

fn main() {
    check_forms();
    check_nzcv();
    check_flagm2();
    println!("Verified APFLG arithmetic, logic, NZCV and FlagM2 forms");
}
