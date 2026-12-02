use architectura::arm64::{
    decode::{self, Farm64Decoder, FarmInsn},
    profile_of, programs, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    BitVector, ConcreteEnvironment, ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig,
    ReferenceExecution,
};
use architectura_core::{
    vm, BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, InsnView, IrEmitter,
    LiftCtx, NoDecodeState, NoState, OperandView, RegisterDesc, ResourceLimits, SemProgram,
};
use std::sync::OnceLock;

fn context() -> DecodeContext<NoDecodeState> {
    DecodeContext::for_manifest(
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
    .unwrap()
}
fn word(q: bool, unsigned: bool, index: Option<u32>, d: u32, n: u32, m: u32) -> u32 {
    let base = if index.is_some() {
        0x0f80_e000
    } else {
        0x0e80_9400
    };
    base | (u32::from(q) << 30)
        | (u32::from(unsigned) << 29)
        | m << 16
        | n << 5
        | d
        | index.map_or(0, |i| (i & 1) << 21 | (i >> 1) << 11)
}
fn decoded(q: bool, unsigned: bool, index: Option<u32>, d: u32, n: u32, m: u32) -> FarmInsn {
    Farm64Decoder
        .decode(
            &word(q, unsigned, index, d, n, m).to_le_bytes(),
            0x1000,
            &context(),
        )
        .unwrap()
        .instruction
}
fn authored(unsigned: bool) -> &'static SemProgram {
    static SIGNED: OnceLock<SemProgram> = OnceLock::new();
    static UNSIGNED: OnceLock<SemProgram> = OnceLock::new();
    (if unsigned { &UNSIGNED } else { &SIGNED }).get_or_init(|| {
        let unit = Box::leak(Box::new(
            architectura_lang::compile(
                "dot.asem",
                include_str!("../../architectura/semantics/arm64/neon_dot_product.asem"),
            )
            .unwrap_or_else(|d| panic!("{}", d.render())),
        ));
        unit.programs
            .iter()
            .find(|p| p.route == if unsigned { "UDOT" } else { "SDOT" })
            .unwrap()
            .program
            .as_program()
    })
}
fn vector(cid: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(regmap::VEC_BASE + cid, regmap::ARCH, bits)
}
fn bits(raw: u128, width: u16) -> BitVector {
    BitVector::from_u128(raw, width).unwrap()
}
fn run<E: IrEmitter>(
    emitter: &mut E,
    insn: &FarmInsn,
    program: &SemProgram,
) -> architectura_core::SemanticControl<E::Value> {
    let entry = &ARM64_SEMANTICS[decode::sem_index(insn.instruction()).unwrap().get() as usize];
    vm::run(
        program,
        &mut LiftCtx {
            emitter,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: profile_of(A64).unwrap(),
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        },
        insn,
        entry,
    )
    .unwrap()
}
fn execute(
    env: &mut ConcreteEnvironment,
    insn: &FarmInsn,
    program: &SemProgram,
    replay: bool,
) -> ReferenceExecution {
    let mut emitter = ReferenceEmitter::new(env, ReferenceEmitterConfig::default());
    let control = if replay {
        let mut rtl = architectura::ir::RtlEmitter::new();
        let control = run(&mut rtl, insn, program);
        let mut fragment = rtl.finish(control);
        fragment.validate().unwrap();
        fragment
            .optimize(architectura::ir::OptimizeConfig::default())
            .unwrap();
        fragment
            .replay_with_values(&mut emitter)
            .unwrap()
            .into_control()
    } else {
        run(&mut emitter, insn, program)
    };
    emitter.finish_vm(Ok(control))
}
fn oracle(
    old: u128,
    first: u128,
    second: u128,
    q: bool,
    unsigned: bool,
    index: Option<u32>,
) -> u128 {
    let a = first.to_le_bytes();
    let b = second.to_le_bytes();
    let acc = old.to_le_bytes();
    let mut result = [0u8; 16];
    for lane in 0..if q { 4 } else { 2 } {
        let old = u32::from_le_bytes(acc[lane * 4..lane * 4 + 4].try_into().unwrap());
        let sum: i64 = (0..4)
            .map(|i| {
                let x = a[lane * 4 + i];
                let y = b[index.map_or(lane, |i| i as usize) * 4 + i];
                if unsigned {
                    i64::from(x) * i64::from(y)
                } else {
                    i64::from(x as i8) * i64::from(y as i8)
                }
            })
            .sum();
        let value = old.wrapping_add(sum as u32);
        result[lane * 4..lane * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    u128::from_le_bytes(result)
}
fn environment(values: &[u128; 32]) -> ConcreteEnvironment {
    let mut env = ConcreteEnvironment::new();
    for (cid, raw) in values.iter().copied().enumerate() {
        env.set_register(vector(cid as u32, 128), bits(raw, 128))
            .unwrap();
        env.set_register(vector(cid as u32, 64), bits(raw & u128::from(u64::MAX), 64))
            .unwrap();
    }
    env.set_register(
        regmap::system(regmap::FPSR, 32),
        BitVector::from_u64(0x0800_009f, 32).unwrap(),
    )
    .unwrap();
    env.set_register(
        regmap::gpr(0, 64),
        BitVector::from_u64(0xdeadbeef, 64).unwrap(),
    )
    .unwrap();
    for cid in [regmap::N, regmap::Z, regmap::C, regmap::V] {
        env.set_register(
            regmap::flag(cid),
            BitVector::from_u64(u64::from(cid & 1), 1).unwrap(),
        )
        .unwrap();
    }
    env
}
fn state(seed: u64) -> [u128; 32] {
    let mut value = seed
        .wrapping_mul(0x9e3779b97f4a7c15)
        .wrapping_add(0x123456789abcdef);
    std::array::from_fn(|cid| {
        let mut bytes = [0u8; 16];
        for (i, byte) in bytes.iter_mut().enumerate() {
            value ^= value << 13;
            value ^= value >> 7;
            value ^= value << 17;
            *byte = match seed {
                0 => 0xff,
                1 => 0x80,
                2 => {
                    if i & 1 == 0 {
                        0x7f
                    } else {
                        0xff
                    }
                }
                3 => (cid * 16 + i) as u8,
                4 => {
                    if i < 8 {
                        0
                    } else {
                        0xa5
                    }
                }
                _ => value as u8,
            };
        }
        u128::from_le_bytes(bytes)
    })
}

#[test]
fn dot_product_all_registers_widths_and_index_groups_have_exact_admission() {
    let ctx = context();
    for q in [false, true] {
        for unsigned in [false, true] {
            for index in [None, Some(0), Some(1), Some(2), Some(3)] {
                for d in 0..32 {
                    for n in 0..32 {
                        for m in 0..32 {
                            let insn = Farm64Decoder
                                .decode(
                                    &word(q, unsigned, index, d, n, m).to_le_bytes(),
                                    0x1000,
                                    &ctx,
                                )
                                .unwrap()
                                .instruction;
                            assert_eq!(
                                architectura::arm64::decoded_profile::classify_decoded_form(
                                    insn.instruction()
                                ),
                                architectura::arm64::decoded_profile::DecodedFormProfile::DotProduct
                            );
                            assert!(decode::decoder_profile_supported(insn.instruction()));
                            assert_eq!(
                                decode::sem_index(insn.instruction()).unwrap().get(),
                                if unsigned { 503 } else { 502 }
                            );
                            assert_eq!(insn.vector_shape(), Some((32, if q { 4 } else { 2 })));
                            assert_eq!(insn.operand_count(), 3);
                            for (op, cid) in [(0, d), (1, n), (2, m)] {
                                let OperandView::Register(reg) = insn.operand(op) else {
                                    panic!()
                                };
                                assert_eq!(reg, vector(cid, 128));
                            }
                            assert_eq!(insn.operand_lane(2).map(|(_, i)| i), index);
                            assert!(decode::architecture_profiles_for_code(
                                insn.instruction().code()
                            )
                            .contains(&architectura::arm64::ARM64_PROFILE_DOT_PRODUCT));
                        }
                    }
                }
            }
        }
    }
    for raw in [0x4442_0020u32, 0x4442_0420, 0x4e80_fc00] {
        let insn = Farm64Decoder
            .decode(&raw.to_le_bytes(), 0x1000, &ctx)
            .unwrap()
            .instruction;
        assert!(decode::decoder_profile_supported(insn.instruction()));
        let index = decode::sem_index(insn.instruction()).unwrap().get() as usize;
        let concrete = architectura::arm64::scalable::program_for(insn.instruction()).unwrap();
        concrete
            .verify_for_insn(&insn, &ARM64_SEMANTICS[index])
            .unwrap();
    }
}

#[test]
fn dot_product_native_authored_and_optimized_rtl_match_host_oracles_with_aliases() {
    for q in [false, true] {
        for unsigned in [false, true] {
            for index in [None, Some(0), Some(1), Some(2), Some(3)] {
                for (d, n, m) in [
                    (0, 1, 2),
                    (0, 0, 2),
                    (0, 1, 0),
                    (0, 0, 0),
                    (31, 30, 31),
                    (0, 31, 31),
                ] {
                    let insn = decoded(q, unsigned, index, d, n, m);
                    for seed in 0..16 {
                        let values = state(seed);
                        let expected = oracle(
                            values[d as usize],
                            values[n as usize],
                            values[m as usize],
                            q,
                            unsigned,
                            index,
                        );
                        for program in [
                            if unsigned {
                                &programs::UDOT
                            } else {
                                &programs::SDOT
                            },
                            authored(unsigned),
                        ] {
                            for replay in [false, true] {
                                let mut env = environment(&values);
                                let execution = execute(&mut env, &insn, program, replay);
                                assert!(
                                    matches!(
                                        execution.completion,
                                        Ok(ReferenceCompletion::Control(_))
                                    ),
                                    "{:?}",
                                    execution.completion
                                );
                                for cid in 0..32 {
                                    let want = if cid == d {
                                        expected
                                    } else {
                                        values[cid as usize]
                                    };
                                    assert_eq!(env.register(vector(cid,128)),Some(&bits(want,128)),
                                "q={q} unsigned={unsigned} index={index:?} regs={d}/{n}/{m} seed={seed} replay={replay}");
                                }
                                assert_eq!(execution.outcome.state_delta.registers.len(), 1);
                                assert!(execution.outcome.state_delta.memory.is_empty());
                                assert_eq!(
                                    env.register(regmap::system(regmap::FPSR, 32))
                                        .unwrap()
                                        .low_u64(),
                                    0x0800009f
                                );
                                assert_eq!(
                                    env.register(regmap::gpr(0, 64)).unwrap().low_u64(),
                                    0xdeadbeef
                                );
                                for cid in [regmap::N, regmap::Z, regmap::C, regmap::V] {
                                    assert_eq!(
                                        env.register(regmap::flag(cid)).unwrap().low_u64(),
                                        u64::from(cid & 1)
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn dot_product_exhausts_all_byte_pair_products_in_distinct_lanes() {
    for unsigned in [false, true] {
        let insn = decoded(true, unsigned, None, 0, 1, 2);
        let program = if unsigned {
            &programs::UDOT
        } else {
            &programs::SDOT
        };
        for batch in (0..65536u32).step_by(16) {
            let mut values = state(6);
            let first = std::array::from_fn::<u8, 16, _>(|i| ((batch + i as u32) >> 8) as u8);
            let second = std::array::from_fn::<u8, 16, _>(|i| (batch + i as u32) as u8);
            values[0] = 0xffff_fff0_7fff_ffff_8000_0000_ffff_ffff;
            values[1] = u128::from_le_bytes(first);
            values[2] = u128::from_le_bytes(second);
            let expected = oracle(values[0], values[1], values[2], true, unsigned, None);
            let mut env = environment(&values);
            execute(&mut env, &insn, program, false);
            assert_eq!(
                env.register(vector(0, 128)),
                Some(&bits(expected, 128)),
                "unsigned={unsigned} batch={batch}"
            );
        }
    }
}

#[test]
fn dot_product_portable_programs_and_rust_output_keep_indexed_and_parent_effects() {
    let unit = architectura_lang::compile(
        "dot.asem",
        include_str!("../../architectura/semantics/arm64/neon_dot_product.asem"),
    )
    .unwrap();
    let wire =
        architectura_lang::package::encode(&architectura_lang::package::build_package(&unit));
    let loaded =
        architectura_lang::package::load_package(&wire, &ResourceLimits::STANDARD).unwrap();
    let rust = architectura_lang::emit::render_module("dot.asem", &unit).unwrap();
    assert!(rust.contains("OperandHasLane(2)"));
    assert!(rust.contains("Zext"));
    assert!(rust.contains("Lit(128)"));
    for q in [false, true] {
        for unsigned in [false, true] {
            for index in [None, Some(0), Some(1), Some(2), Some(3)] {
                let insn = decoded(q, unsigned, index, 0, 1, 2);
                let entry = &ARM64_SEMANTICS[if unsigned { 503 } else { 502 }];
                loaded
                    .iter()
                    .find(|p| p.route == entry.mnemonic)
                    .unwrap()
                    .program
                    .verify_for_insn(&insn, entry)
                    .unwrap();
                assert_eq!(
                    architectura::arm64::coverage::audited_fidelity(entry).coverage,
                    architectura_core::SemanticCoverage::Exact
                );
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum I8mm {
    Usdot,
    Sudot,
    Smmla,
    Ummla,
    Usmmla,
}
impl I8mm {
    const ALL: [Self; 5] = [
        Self::Usdot,
        Self::Sudot,
        Self::Smmla,
        Self::Ummla,
        Self::Usmmla,
    ];
    fn matrix(self) -> bool {
        matches!(self, Self::Smmla | Self::Ummla | Self::Usmmla)
    }
    fn unsigned(self) -> (bool, bool) {
        match self {
            Self::Usdot | Self::Usmmla => (true, false),
            Self::Sudot => (false, true),
            Self::Smmla => (false, false),
            Self::Ummla => (true, true),
        }
    }
    fn row(self) -> usize {
        504 + self as usize
    }
    fn forms(self) -> Vec<(bool, Option<u32>)> {
        if self.matrix() {
            return vec![(true, None)];
        }
        [false, true]
            .into_iter()
            .flat_map(|q| {
                let mut forms = vec![(q, Some(0)), (q, Some(1)), (q, Some(2)), (q, Some(3))];
                if matches!(self, Self::Usdot) {
                    forms.insert(0, (q, None));
                }
                forms
            })
            .collect()
    }
    fn word(self, q: bool, index: Option<u32>, d: u32, n: u32, m: u32) -> u32 {
        let base = match self {
            Self::Usdot if index.is_none() => 0x0e80_9c00,
            Self::Usdot => 0x0f80_f000,
            Self::Sudot => 0x0f00_f000,
            Self::Smmla => 0x4e80_a400,
            Self::Ummla => 0x6e80_a400,
            Self::Usmmla => 0x4e80_ac00,
        };
        base | u32::from(q) << 30
            | m << 16
            | n << 5
            | d
            | index.map_or(0, |i| (i & 1) << 21 | (i >> 1) << 11)
    }
    fn native(self) -> &'static SemProgram {
        match self {
            Self::Usdot => &programs::USDOT,
            Self::Sudot => &programs::SUDOT,
            Self::Smmla => &programs::SMMLA,
            Self::Ummla => &programs::UMMLA,
            Self::Usmmla => &programs::USMMLA,
        }
    }
    fn authored(self) -> &'static SemProgram {
        static PROGRAMS: OnceLock<Vec<SemProgram>> = OnceLock::new();
        &PROGRAMS.get_or_init(|| {
            let unit = Box::leak(Box::new(
                architectura_lang::compile(
                    "i8mm.asem",
                    include_str!("../../architectura/semantics/arm64/neon_i8mm.asem"),
                )
                .unwrap_or_else(|d| panic!("{}", d.render())),
            ));
            Self::ALL
                .into_iter()
                .map(|kind| {
                    unit.programs
                        .iter()
                        .find(|p| p.route == ARM64_SEMANTICS[kind.row()].mnemonic)
                        .unwrap()
                        .program
                        .as_program()
                })
                .collect()
        })[self as usize]
    }
    fn decode(self, q: bool, index: Option<u32>, d: u32, n: u32, m: u32) -> FarmInsn {
        Farm64Decoder
            .decode(
                &self.word(q, index, d, n, m).to_le_bytes(),
                0x1000,
                &context(),
            )
            .unwrap()
            .instruction
    }
    fn oracle(self, old: u128, first: u128, second: u128, q: bool, index: Option<u32>) -> u128 {
        let a = first.to_le_bytes();
        let b = second.to_le_bytes();
        let old = old.to_le_bytes();
        let (unsigned_a, unsigned_b) = self.unsigned();
        let integer = |x: u8, unsigned| {
            if unsigned {
                i64::from(x)
            } else {
                i64::from(x as i8)
            }
        };
        let mut out = [0; 16];
        for lane in 0..if q { 4 } else { 2 } {
            let sum: i64 = (0..if self.matrix() { 8 } else { 4 })
                .map(|k| {
                    let (i, j) = if self.matrix() {
                        ((lane / 2) * 8 + k, (lane % 2) * 8 + k)
                    } else {
                        (lane * 4 + k, index.map_or(lane, |i| i as usize) * 4 + k)
                    };
                    integer(a[i], unsigned_a) * integer(b[j], unsigned_b)
                })
                .sum();
            let acc = u32::from_le_bytes(old[lane * 4..lane * 4 + 4].try_into().unwrap());
            out[lane * 4..lane * 4 + 4]
                .copy_from_slice(&acc.wrapping_add(sum as u32).to_le_bytes());
        }
        u128::from_le_bytes(out)
    }
}

#[test]
fn i8mm_exact_forms_admit_every_register_and_index_combination() {
    let ctx = context();
    for kind in I8mm::ALL {
        for (q, index) in kind.forms() {
            for d in 0..32 {
                for n in 0..32 {
                    for m in 0..32 {
                        let insn = Farm64Decoder
                            .decode(&kind.word(q, index, d, n, m).to_le_bytes(), 0x1000, &ctx)
                            .unwrap()
                            .instruction;
                        assert_eq!(
                            architectura::arm64::decoded_profile::classify_decoded_form(
                                insn.instruction()
                            ),
                            architectura::arm64::decoded_profile::DecodedFormProfile::DotProduct
                        );
                        assert!(decode::decoder_profile_supported(insn.instruction()));
                        assert_eq!(
                            decode::sem_index(insn.instruction()).unwrap().get() as usize,
                            kind.row()
                        );
                        assert_eq!(insn.vector_shape(), Some((32, if q { 4 } else { 2 })));
                        assert_eq!(insn.operand_count(), 3);
                        for (op, cid) in [(0, d), (1, n), (2, m)] {
                            assert_eq!(insn.operand(op), OperandView::Register(vector(cid, 128)));
                        }
                        assert_eq!(insn.operand_lane(2).map(|(_, i)| i), index);
                        let profiles =
                            decode::architecture_profiles_for_code(insn.instruction().code());
                        assert!(profiles.contains(&architectura::arm64::ARM64_PROFILE_DOT_PRODUCT));
                        assert!(
                            profiles.contains(&architectura::arm64::ARM64_PROFILE_FIXED_WIDTH_SIMD)
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn i8mm_shared_mnemonics_use_exact_scalable_definitions() {
    for raw in [
        0x44a0_1c00u32,
        0x4480_7800,
        0x44a0_1800,
        0x4500_9800,
        0x45c0_9800,
        0x4580_9800,
    ] {
        let insn = Farm64Decoder
            .decode(&raw.to_le_bytes(), 0x1000, &context())
            .unwrap()
            .instruction;
        assert_eq!(
            architectura::arm64::decoded_profile::classify_decoded_form(insn.instruction()),
            architectura::arm64::decoded_profile::DecodedFormProfile::SveSve2
        );
        assert!(decode::decoder_profile_supported(insn.instruction()));
        let index = decode::sem_index(insn.instruction()).unwrap().get() as usize;
        let concrete = architectura::arm64::scalable::program_for(insn.instruction()).unwrap();
        concrete
            .verify_for_insn(&insn, &ARM64_SEMANTICS[index])
            .unwrap();
    }
}

#[test]
fn i8mm_native_authored_and_optimized_rtl_match_independent_oracles() {
    for kind in I8mm::ALL {
        for (q, index) in kind.forms() {
            for (d, n, m) in [
                (0, 1, 2),
                (0, 0, 2),
                (0, 1, 0),
                (0, 0, 0),
                (31, 30, 31),
                (0, 31, 31),
            ] {
                let insn = kind.decode(q, index, d, n, m);
                for seed in 0..16 {
                    let values = state(seed);
                    let expected = kind.oracle(
                        values[d as usize],
                        values[n as usize],
                        values[m as usize],
                        q,
                        index,
                    );
                    for program in [kind.native(), kind.authored()] {
                        for replay in [false, true] {
                            let mut env = environment(&values);
                            let execution = execute(&mut env, &insn, program, replay);
                            assert!(
                                matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
                                "{:?}",
                                execution.completion
                            );
                            for cid in 0..32 {
                                let want = if cid == d {
                                    expected
                                } else {
                                    values[cid as usize]
                                };
                                assert_eq!(env.register(vector(cid,128)),Some(&bits(want,128)),
                                "{kind:?} q={q} index={index:?} regs={d}/{n}/{m} seed={seed} replay={replay}");
                            }
                            assert_eq!(execution.outcome.state_delta.registers.len(), 1);
                            assert!(execution.outcome.state_delta.memory.is_empty());
                            assert_eq!(
                                env.register(regmap::system(regmap::FPSR, 32))
                                    .unwrap()
                                    .low_u64(),
                                0x0800009f
                            );
                            assert_eq!(
                                env.register(regmap::gpr(0, 64)).unwrap().low_u64(),
                                0xdeadbeef
                            );
                            for cid in [regmap::N, regmap::Z, regmap::C, regmap::V] {
                                assert_eq!(
                                    env.register(regmap::flag(cid)).unwrap().low_u64(),
                                    u64::from(cid & 1)
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn i8mm_every_byte_pair_and_matrix_row_column_basis_match_oracle() {
    for kind in I8mm::ALL {
        let index = if matches!(kind, I8mm::Sudot) {
            Some(0)
        } else {
            None
        };
        let insn = kind.decode(true, index, 0, 1, 2);
        // All 65,536 signed/unsigned byte pairs occur, including the 0x80 boundary.
        // For indexed SUDOT only four bytes of Vm are selected, so batch four.
        let batch_size = if index.is_some() {
            4
        } else if kind.matrix() {
            8
        } else {
            16
        };
        for batch in (0..65536u32).step_by(batch_size) {
            let mut values = state(7);
            values[0] = 0xffff_fff0_7fff_ffff_8000_0000_ffff_ffff;
            values[1] = u128::from_le_bytes(std::array::from_fn(|i| {
                ((batch + (i % batch_size) as u32) >> 8) as u8
            }));
            values[2] = u128::from_le_bytes(std::array::from_fn(|i| {
                (batch + (i % batch_size) as u32) as u8
            }));
            let expected = kind.oracle(values[0], values[1], values[2], true, index);
            let mut env = environment(&values);
            let result = execute(&mut env, &insn, kind.native(), false);
            assert!(result.completion.is_ok());
            assert_eq!(
                env.register(vector(0, 128)),
                Some(&bits(expected, 128)),
                "{kind:?} batch={batch}"
            );
        }
        if !kind.matrix() {
            continue;
        }
        // Each pair of byte positions proves row/column packing, including terms
        // that must contribute zero when their within-row k indices differ.
        for i in 0..16 {
            for j in 0..16 {
                let mut values = state(8);
                values[0] = 0;
                values[1] = 0x80u128 << (i * 8);
                values[2] = 0xffu128 << (j * 8);
                let expected = kind.oracle(0, values[1], values[2], true, None);
                for program in [kind.native(), kind.authored()] {
                    let mut env = environment(&values);
                    execute(&mut env, &insn, program, false);
                    assert_eq!(
                        env.register(vector(0, 128)),
                        Some(&bits(expected, 128)),
                        "{kind:?} basis={i}/{j}"
                    );
                }
            }
        }
    }
}

#[test]
fn i8mm_portable_programs_and_rust_output_preserve_integer_operations() {
    let unit = architectura_lang::compile(
        "i8mm.asem",
        include_str!("../../architectura/semantics/arm64/neon_i8mm.asem"),
    )
    .unwrap();
    let wire =
        architectura_lang::package::encode(&architectura_lang::package::build_package(&unit));
    let loaded =
        architectura_lang::package::load_package(&wire, &ResourceLimits::STANDARD).unwrap();
    let rust = architectura_lang::emit::render_module("i8mm.asem", &unit).unwrap();
    for primitive in [
        "OperandHasLane(2)",
        "Sext",
        "Zext",
        "Shr",
        "And",
        "Lit(128)",
    ] {
        assert!(rust.contains(primitive));
    }
    for kind in I8mm::ALL {
        for (q, index) in kind.forms() {
            let insn = kind.decode(q, index, 0, 1, 2);
            let entry = &ARM64_SEMANTICS[kind.row()];
            loaded
                .iter()
                .find(|p| p.route == entry.mnemonic)
                .unwrap()
                .program
                .verify_for_insn(&insn, entry)
                .unwrap();
            assert_eq!(
                architectura::arm64::coverage::audited_fidelity(entry).coverage,
                architectura_core::SemanticCoverage::Exact
            );
        }
    }
}
