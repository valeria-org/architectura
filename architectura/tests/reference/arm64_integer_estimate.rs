//! Independent nearest-estimate inequalities over every nine-bit input bucket.
use architectura::arm64::{profile_of, programs, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS};
use architectura::reference::{
    execute_sem_program, BitVector, ConcreteEnvironment, ReferenceCompletion,
    ReferenceEmitterConfig, ReferenceProgramInput,
};
use architectura_core::{BinaryMode, FlowClass, InsnView, NoState, OperandView, RegisterDesc};

#[macro_use]
#[path = "support/shard.rs"]
mod shard;

struct EstimateInsn {
    dst: u32,
    src: u32,
    lanes: u16,
}
fn vector(number: u32) -> RegisterDesc {
    RegisterDesc::physical(regmap::VEC_BASE + number, regmap::ARCH, 128)
}
impl InsnView for EstimateInsn {
    fn operand_count(&self) -> usize {
        2
    }
    fn operand(&self, index: usize) -> OperandView {
        OperandView::Register(vector(if index == 0 { self.dst } else { self.src }))
    }
    fn operand_width(&self) -> u16 {
        32 * self.lanes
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
        Some((32, self.lanes))
    }
}
fn estimate(value: u32, rsqrt: bool) -> u32 {
    let bucket = u64::from(value >> 23);
    if bucket < if rsqrt { 128 } else { 256 } {
        return u32::MAX;
    }
    // Find the rounded nine-bit integer from its defining interval. This
    // does not implement the VM's divide/round or binary-lifting operation graph.
    let result = if rsqrt {
        let scaled = if bucket < 256 {
            2 * bucket + 1
        } else {
            2 * (bucket & !1) + 2
        };
        (256..512_u64)
            .find(|r| scaled * (2 * r + 1) * (2 * r + 1) >= (1 << 28))
            .unwrap()
    } else {
        let denominator = 2 * bucket + 1;
        (256..512_u64)
            .find(|r| 2 * (r + 1) * denominator > (1 << 19) + denominator)
            .unwrap()
    };
    (result as u32) << 23
}
sharded_tests!(integer_estimates_exhaust_buckets_low_bit_invariance_aliases_and_parent_effects;
    part_0, part_1, part_2,
);
fn integer_estimates_exhaust_buckets_low_bit_invariance_aliases_and_parent_effects(
    mut shard: shard::Shard,
) {
    let mut low_patterns = vec![0_u32, 1, 0x007f_ffff, 0x003f_ffff, 0x0055_5555, 0x002a_aaaa];
    low_patterns.extend((0..23).map(|bit| 1 << bit));
    for (name, rsqrt) in [("URECPE", false), ("URSQRTE", true)] {
        let program = programs::program_for(name).unwrap();
        let entry = ARM64_SEMANTICS.iter().find(|e| e.mnemonic == name).unwrap();
        for lanes in [2, 4_u16] {
            for first in (0..512_u32).step_by(usize::from(lanes)) {
                if !shard.take() {
                    continue;
                }
                for (rotation, low) in low_patterns.iter().copied().enumerate() {
                    let values = std::array::from_fn::<u32, 4, _>(|lane| {
                        if lane < usize::from(lanes) {
                            ((first + lane as u32) << 23) | low
                        } else if rotation & 1 == 0 {
                            u32::MAX
                        } else {
                            0
                        }
                    });
                    let data = values
                        .into_iter()
                        .enumerate()
                        .fold(0_u128, |data, (i, v)| data | (u128::from(v) << (32 * i)));
                    let expected = values[..usize::from(lanes)]
                        .iter()
                        .copied()
                        .enumerate()
                        .fold(0_u128, |data, (i, v)| {
                            data | (u128::from(estimate(v, rsqrt)) << (32 * i))
                        });
                    for (rd, rn) in [(0, 1), (1, 1), (31, 31), (0, 31)] {
                        for status in [0x125, 0x0800_0125_u64] {
                            let insn = EstimateInsn {
                                dst: rd,
                                src: rn,
                                lanes,
                            };
                            let verification = program.verify_for_insn(&insn, entry).unwrap();
                            assert!(verification.obligations.is_empty());
                            let mut environment = ConcreteEnvironment::new();
                            if rd != rn {
                                environment
                                    .set_register(vector(rd), BitVector::ones(128).unwrap())
                                    .unwrap();
                            }
                            environment
                                .set_register(vector(rn), BitVector::from_u128(data, 128).unwrap())
                                .unwrap();
                            let fpcr = if rotation & 1 == 0 {
                                0
                            } else {
                                u32::MAX as u64
                            };
                            for (reg, value) in
                                [(regmap::REG_FPSR, status), (regmap::REG_FPCR, fpcr)]
                            {
                                environment
                                    .set_register(reg, BitVector::from_u64(value, 32).unwrap())
                                    .unwrap();
                            }
                            for cid in [regmap::N, regmap::Z, regmap::C, regmap::V] {
                                environment
                                    .set_register(
                                        regmap::flag(cid),
                                        BitVector::from_u64(u64::from(cid & 1), 1).unwrap(),
                                    )
                                    .unwrap();
                            }
                            let mut state = NoState;
                            let execution = execute_sem_program(
                                &mut environment,
                                ReferenceEmitterConfig::default(),
                                ReferenceProgramInput {
                                    program,
                                    arch: &ARM64_MANIFEST,
                                    mode: A64,
                                    profile: profile_of(A64).unwrap(),
                                    insn_va: 0x1000,
                                    next_va: 0x1004,
                                    image: None,
                                    binary_mode: BinaryMode::Image,
                                    arch_state: &mut state,
                                    insn: &insn,
                                    entry,
                                },
                            );
                            assert!(
                                matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
                                "{name}: {:?}",
                                execution.completion
                            );
                            assert_eq!(
                                environment.register(vector(rd)),
                                Some(&BitVector::from_u128(expected, 128).unwrap()),
                                "{name} lanes={lanes} first={first} low={low:06x} rd={rd} rn={rn}"
                            );
                            if rd != rn {
                                assert_eq!(
                                    environment.register(vector(rn)),
                                    Some(&BitVector::from_u128(data, 128).unwrap())
                                );
                            }
                            for (reg, value) in
                                [(regmap::REG_FPSR, status), (regmap::REG_FPCR, fpcr)]
                            {
                                assert_eq!(
                                    environment.register(reg).map(BitVector::low_u64),
                                    Some(value)
                                );
                            }
                            for cid in [regmap::N, regmap::Z, regmap::C, regmap::V] {
                                assert_eq!(
                                    environment
                                        .register(regmap::flag(cid))
                                        .map(BitVector::low_u64),
                                    Some(u64::from(cid & 1))
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

/// SVE `urecpe`/`ursqrte z0.s, p1/m, z2.s`, which fARM64 decodes to one
/// `SveRecipEst` code: the merging form reads Zn (not the governing predicate),
/// keeps inactive Zd lanes, and each mnemonic selects its own estimate.
#[cfg(feature = "arm64-guest")]
#[test]
fn sve_merging_integer_estimates_read_zn_and_keep_inactive_lanes() {
    use architectura::arm64::guest::Bindings;
    use architectura::reference::ReferenceEmitter;
    use architectura_core::{
        DecodeContext, DecodeFeature, Decoder, EnabledFeatures, LiftCtx, NoDecodeState,
        ResourceLimits,
    };

    fn set_z(environment: &mut ConcreteEnvironment, number: u32, low: u128) {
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
    let pack = |lanes: [u32; 4]| {
        lanes
            .iter()
            .enumerate()
            .fold(0_u128, |data, (i, &v)| data | (u128::from(v) << (32 * i)))
    };
    let inputs = [0x8000_0000_u32, 0x4000_0000, 0xc123_4567, 0x2000_0000];
    let old = [0x1111_1111_u32, 0x2222_2222, 0x3333_3333, 0x4444_4444];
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
    for (word, rsqrt) in [(0x4480_a440_u32, false), (0x4481_a440, true)] {
        // SVE implemented and enabled with a 128-bit vector length: four lanes.
        let bindings = Bindings::configured(128, 128, 1, 0b100_0101, None).unwrap();
        let mut environment = ConcreteEnvironment::new().with_arm64_bindings(bindings);
        set_z(&mut environment, 0, pack(old));
        set_z(&mut environment, 2, pack(inputs));
        // P1 holds one bit per byte: lanes 0 and 2 are active.
        environment
            .set_register(
                regmap::predicate(1),
                BitVector::from_limbs(256, &[0x0101, 0, 0, 0]).unwrap(),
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
        let mut emitter =
            ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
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
            "{word:08x}: {:?}",
            execution.completion
        );

        let result = environment.register(regmap::scalable_vector(0)).unwrap();
        let expected = pack([
            estimate(inputs[0], rsqrt),
            old[1],
            estimate(inputs[2], rsqrt),
            old[3],
        ]);
        assert_eq!(
            u128::from(result.limbs()[0]) | u128::from(result.limbs()[1]) << 64,
            expected,
            "{word:08x}"
        );
    }
}
