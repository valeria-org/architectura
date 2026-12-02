//! Independent scalable predicate, FFR and vector-length oracles.
use architectura::arm64::{
    decode::{self, Farm64Decoder, FarmInsn},
    profile_of, programs, regmap, sve, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    BitVector, ChoiceEnvironment, ConcreteEnvironment, EnvironmentError, FloatingPointEnvironment,
    FloatingPointRequest, MemoryEnvironment, OpaqueEnvironment, OpaqueInvocation, ReferenceEmitter,
    ReferenceEmitterConfig, RegisterEnvironment,
};
use architectura_core::{
    vm, BinaryMode, ChoiceContext, ChoiceKind, ChoiceSpec, DecodeContext, DecodeFeature,
    DecodedInsn, Decoder, EnabledFeatures, InsnView, IrEmitter, LiftCtx, MemoryAccessRequest,
    NoDecodeState, NoState, RegisterDesc, RegisterWritePolicy, ResourceLimits, SemProgram,
};
use std::sync::OnceLock;

const SOURCE: &str = include_str!("../../architectura/semantics/arm64/sve_predicate.asem");
const NAMES: [&str; 11] = [
    "PTRUE", "PTRUES", "PFALSE", "SETFFR", "RDFFR", "RDFFRS", "WRFFR", "RDVL", "RDSVL", "ADDVL",
    "ADDPL",
];
fn bv(value: u64, bits: u16) -> BitVector {
    BitVector::from_u64(value, bits).unwrap()
}
fn predicate(f: impl Fn(usize) -> bool) -> BitVector {
    let mut words = [0u64; 4];
    for i in 0..256 {
        if f(i) {
            words[i / 64] |= 1 << (i % 64);
        }
    }
    BitVector::from_limbs(256, &words).unwrap()
}
fn context() -> &'static DecodeContext<NoDecodeState> {
    static CONTEXT: OnceLock<DecodeContext<NoDecodeState>> = OnceLock::new();
    CONTEXT.get_or_init(|| {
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
    })
}
fn decoded(word: u32) -> FarmInsn {
    Farm64Decoder
        .decode(&word.to_le_bytes(), 0x1000, context())
        .unwrap()
        .instruction
}
fn program(name: &str, authored: bool) -> &'static SemProgram {
    if !authored {
        return programs::program_for(name).unwrap();
    }
    static PROGRAMS: OnceLock<Vec<SemProgram>> = OnceLock::new();
    let all = PROGRAMS.get_or_init(|| {
        let unit = Box::leak(Box::new(
            architectura_lang::compile_with_loader(
                "sve_predicate.asem",
                SOURCE,
                &architectura_lang::RegisterEnv::new(),
                &architectura_lang::FileLoader::new(
                    "sve_predicate.asem",
                    std::path::Path::new(concat!(
                        env!("CARGO_MANIFEST_DIR"),
                        "/../architectura/semantics/arm64/sve_predicate.asem"
                    )),
                ),
            )
            .unwrap_or_else(|d| panic!("{}", d.render())),
        ));
        NAMES
            .iter()
            .map(|name| {
                unit.programs
                    .iter()
                    .find(|p| p.route == *name)
                    .unwrap()
                    .program
                    .as_program()
            })
            .collect()
    });
    &all[NAMES.iter().position(|n| *n == name).unwrap()]
}
fn run<E: IrEmitter>(
    e: &mut E,
    i: &FarmInsn,
    p: &SemProgram,
) -> architectura_core::SemanticControl<E::Value> {
    let index = decode::sem_index(i.instruction()).unwrap().get() as usize;
    vm::run(
        p,
        &mut LiftCtx {
            emitter: e,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: profile_of(A64).unwrap(),
            insn_va: i.address(),
            next_va: i.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        },
        i,
        &ARM64_SEMANTICS[index],
    )
    .unwrap()
}
fn state(vl: u16, svl: u16, streaming: bool) -> sve::ScalableState {
    sve::ScalableState {
        non_streaming_vl: sve::VectorLength::new(vl).unwrap(),
        streaming_vl: sve::VectorLength::new(svl).unwrap(),
        streaming,
        sve_implemented: true,
        sme_implemented: true,
        sve2p1_implemented: false,
        sve2_implemented: false,
        lut_implemented: false,
        fp8_implemented: false,
        sme2p2_implemented: false,
        ssve_aes_implemented: false,
        ssve_fexpa_implemented: false,
        sme2_implemented: false,
        sve_access: Some(true),
        sme_access: Some(true),
        full_a64_enabled: Some(true),
    }
}
struct Environment {
    data: ConcreteEnvironment,
    scalable: sve::ScalableState,
    zero_upper: bool,
    arbitrary: BitVector,
    queries: Vec<sve::AccessKind>,
}
impl RegisterEnvironment for Environment {
    fn read_register(&mut self, r: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        self.data.read_register(r)
    }
    fn write_register(
        &mut self,
        r: RegisterDesc,
        v: &BitVector,
        p: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.data.write_register(r, v, p)
    }
}
impl MemoryEnvironment for Environment {
    fn load_memory(
        &mut self,
        _: &BitVector,
        _: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        panic!("predicate operations do not access memory")
    }
    fn store_memory(
        &mut self,
        _: &BitVector,
        _: &BitVector,
        _: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        panic!("no memory")
    }
}
impl FloatingPointEnvironment for Environment {
    fn evaluate_fp(&mut self, _: &FloatingPointRequest) -> Result<BitVector, EnvironmentError> {
        panic!("no floating point")
    }
}
impl ChoiceEnvironment for Environment {
    fn choose(&mut self, s: ChoiceSpec, _: ChoiceContext) -> Result<BitVector, EnvironmentError> {
        match s.request.kind {
            ChoiceKind::ConstrainedUnpredictable => {
                assert_eq!(s.request.correlation.unwrap().0, sve::ZERO_UPPER_CHOICE_KEY);
                assert_eq!(s.request.bits, 1);
                Ok(bv(u64::from(self.zero_upper), 1))
            }
            ChoiceKind::Unspecified => {
                assert_eq!(s.request.bits, 256);
                Ok(self.arbitrary.clone())
            }
            other => panic!("unexpected choice {other:?}"),
        }
    }
}
impl OpaqueEnvironment for Environment {
    fn invoke_opaque(
        &mut self,
        i: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        if i.descriptor.identity.name.as_str() == architectura::arm64::vector_state::WRITE_EXTENT_ID
        {
            assert!(i.arguments.is_empty());
            let extent = if self.scalable.sve_implemented {
                self.scalable.non_streaming_vl.bits()
            } else {
                128
            };
            return Ok(vec![bv(u64::from(extent), 16)]);
        }
        if i.descriptor.identity.name.as_str() == "aarch64.sme.luti6.access" {
            // Explicit SME2p3, streaming, ZA/ZT-enabled guest fixture.
            assert_eq!(i.arguments.len(), 3);
            assert!(self.scalable.sme2_implemented);
            assert!(i.arguments[1].bit(0));
            assert!(i.arguments[2].bit(0));
            return Ok(vec![bv(u64::from(self.scalable.streaming_vl.bits()), 16)]);
        }
        assert_eq!(i.descriptor.identity.name.as_str(), sve::STATE_QUERY_ID);
        assert_eq!(i.descriptor.identity.revision, 0);
        assert!(i.descriptor.volatile);
        assert_eq!(
            i.descriptor.registers,
            [architectura_core::OpaqueRegisterEffect {
                target: architectura_core::OpaqueRegisterTarget::Slice(regmap::REG_STREAMING),
                effect: architectura_core::OpaqueRegisterEffectKind::Read,
            }]
        );
        assert_eq!(i.arguments.len(), 1);
        let kind = sve::AccessKind::try_from(i.arguments[0].low_u64() as u8).unwrap();
        self.queries.push(kind);
        self.scalable
            .vector_length(kind)
            .map(|vl| vec![bv(u64::from(vl.bits()), 16)])
            .map_err(|e| EnvironmentError::unsupported("guest scalable access", e.to_string()))
    }
}
fn environment(vl: u16, zero_upper: bool) -> Environment {
    let mut data = ConcreteEnvironment::new();
    for n in 0..16 {
        data.set_register(
            regmap::predicate(n),
            predicate(|i| (i + n as usize) % 3 != 1),
        )
        .unwrap();
    }
    data.set_register(regmap::REG_FFR, predicate(|i| i % 5 < 3))
        .unwrap();
    for n in 0..=31 {
        data.set_register(regmap::gpr(n, 64), bv(u64::MAX - u64::from(n), 64))
            .unwrap();
    }
    for (r, v) in [
        (regmap::N, 1),
        (regmap::Z, 0),
        (regmap::C, 0),
        (regmap::V, 1),
    ] {
        data.set_register(regmap::flag(r), bv(v, 1)).unwrap();
    }
    data.set_register(regmap::REG_FPCR, bv(0xa5a50003, 32))
        .unwrap();
    data.set_register(regmap::REG_FPSR, bv(0x8000009f, 32))
        .unwrap();
    Environment {
        data,
        scalable: state(vl, 1024, false),
        zero_upper,
        arbitrary: predicate(|i| i % 7 < 4),
        queries: vec![],
    }
}
fn execute(
    e: &mut Environment,
    i: &FarmInsn,
    authored: bool,
    replay: bool,
) -> architectura::reference::ReferenceExecution {
    let name = i.mnemonic().name().to_uppercase();
    let mut r = ReferenceEmitter::new(e, ReferenceEmitterConfig::default());
    let c = if replay {
        let mut rtl = architectura::ir::RtlEmitter::new();
        let c = run(&mut rtl, i, program(&name, authored));
        let mut f = rtl.finish(c);
        f.validate().unwrap();
        f.optimize(architectura::ir::OptimizeConfig::default())
            .unwrap();
        f.replay(&mut r).unwrap()
    } else {
        run(&mut r, i, program(&name, authored))
    };
    r.finish_vm(Ok(c))
}
fn read(e: &Environment, r: RegisterDesc) -> BitVector {
    e.data.register(r).unwrap().clone()
}
fn flags(e: &Environment) -> [bool; 4] {
    [regmap::N, regmap::Z, regmap::C, regmap::V].map(|r| read(e, regmap::flag(r)).bit(0))
}

#[test]
fn q0_fixed_add_clears_v_parent_and_current_vl_inside_shared_z_storage() {
    let insn = decoded(0x0e628423); // ADD V3.4H, V1.4H, V2.4H
    let index = decode::sem_index(insn.instruction()).unwrap().get() as usize;
    let program = architectura::arm64::scalable::program_for(insn.instruction()).unwrap();
    for vl in (128..=2048).step_by(128) {
        for enabled in [false, true] {
            for zero in [false, true] {
                let mut e = environment(vl, zero);
                e.scalable.sve_implemented = enabled;
                for r in 1..=3 {
                    let limbs = [u64::MAX - u64::from(r); 32];
                    e.data
                        .set_register(
                            regmap::scalable_vector(r),
                            BitVector::from_limbs(2048, &limbs).unwrap(),
                        )
                        .unwrap();
                    e.data
                        .set_register(
                            RegisterDesc::physical(regmap::VEC_BASE + r, regmap::ARCH, 128),
                            BitVector::from_limbs(128, &limbs[..2]).unwrap(),
                        )
                        .unwrap();
                }
                let mut emitter = ReferenceEmitter::new(&mut e, ReferenceEmitterConfig::default());
                let control = run(&mut emitter, &insn, program);
                assert!(emitter.finish_vm(Ok(control)).completion.is_ok());
                let mut expected_low = 0u64;
                for lane in 0..4 {
                    let a = ((u64::MAX - 1) >> (lane * 16)) as u16;
                    let b = ((u64::MAX - 2) >> (lane * 16)) as u16;
                    expected_low |= u64::from(a.wrapping_add(b)) << (lane * 16);
                }
                let parent = read(
                    &e,
                    RegisterDesc::physical(regmap::VEC_BASE + 3, regmap::ARCH, 128),
                );
                assert_eq!(parent.low_u64(), expected_low);
                assert!((64..128).all(|bit| !parent.bit(bit)));
                let full = read(&e, regmap::scalable_vector(3));
                let extent = if enabled { vl } else { 128 };
                for bit in 0..2048u32 {
                    let expected = if bit < 64 {
                        expected_low >> bit & 1 != 0
                    } else if bit < u32::from(extent) || zero {
                        false
                    } else {
                        (u64::MAX - 3) >> (bit % 64) & 1 != 0
                    };
                    assert_eq!(
                        full.bit(bit),
                        expected,
                        "VL={vl} enabled={enabled} zero={zero} bit={bit}"
                    );
                }
                let mut rtl = architectura::ir::RtlEmitter::new();
                let control = run(&mut rtl, &insn, program);
                rtl.finish(control).validate().unwrap();
                program
                    .verify_for_insn(&insn, &ARM64_SEMANTICS[index])
                    .unwrap();
            }
        }
    }
}

#[test]
fn sme_luti6_matches_packed_bitstream_oracle_across_vl_boundaries_and_aliases() {
    for word in [
        0xc120fc00, 0xc160fc00, 0xc13ffff3, 0xc120f400, 0xc17ff7fc, 0xc0c84000, 0xc0c843ff,
        0xc08a0000, 0xc09a0393,
    ] {
        let insn = decoded(word);
        let zt = word & (1 << 24) == 0;
        let bits = if zt { 8 } else { 16 };
        let count = if zt && word & (1 << 22) != 0 { 1 } else { 4 };
        let tables = if zt { 1 } else { 2 };
        let sources = if zt {
            if count == 1 {
                1
            } else {
                3
            }
        } else {
            2
        };
        let reg = |operand| match insn.operand(operand) {
            architectura_core::OperandView::Register(r) => r,
            other => panic!("{other:?}"),
        };
        let program = architectura::arm64::scalable::program_for(insn.instruction()).unwrap();
        for vl in [128u16, 256, 512, 1024, 2048] {
            if !zt && vl < 512 {
                continue;
            }
            for zero in [false, true] {
                let mut e = environment(vl, zero);
                e.scalable.streaming = true;
                e.scalable.streaming_vl = sve::VectorLength::new(vl).unwrap();
                e.scalable.sme2_implemented = true;
                for register in 0..32 {
                    let words = (0..32)
                        .map(|lane| {
                            0xa52d7139f026bc83u64.rotate_left(lane * 7 + register)
                                ^ (u64::from(register) * 0x10101)
                        })
                        .collect::<Vec<_>>();
                    e.data
                        .set_register(
                            regmap::scalable_vector(register),
                            BitVector::from_limbs(2048, &words).unwrap(),
                        )
                        .unwrap();
                }
                let table_words = (0..8)
                    .map(|n| 0x0706050403020100u64.wrapping_add(n * 0x0808080808080808))
                    .collect::<Vec<_>>();
                e.data
                    .set_register(
                        regmap::REG_ZT0,
                        BitVector::from_limbs(512, &table_words).unwrap(),
                    )
                    .unwrap();
                e.data
                    .set_register(regmap::REG_STREAMING, bv(1, 1))
                    .unwrap();
                e.data
                    .set_register(regmap::REG_ZA_ENABLED, bv(1, 1))
                    .unwrap();
                let old = (0..count).map(|r| read(&e, reg(r))).collect::<Vec<_>>();
                let table = (0..tables)
                    .map(|r| read(&e, reg(count + r)))
                    .collect::<Vec<_>>();
                let indexes = (0..sources)
                    .map(|r| read(&e, reg(count + tables + r)))
                    .collect::<Vec<_>>();
                let mut config = ReferenceEmitterConfig::default();
                config.execution.max_steps = 1_000_000;
                let mut emitter = ReferenceEmitter::new(&mut e, config);
                let control = run(&mut emitter, &insn, program);
                let result = emitter.finish_vm(Ok(control));
                assert!(
                    result.completion.is_ok(),
                    "{word:08x} VL={vl}: {:?}",
                    result.completion
                );
                let elements = usize::from(vl / bits);
                for (r, previous) in old.iter().enumerate().take(count) {
                    let actual = read(&e, reg(r));
                    for bit in 0..2048usize {
                        let expected = if bit >= usize::from(vl) {
                            !zero && previous.bit(bit as u32)
                        } else {
                            let position = (r * elements + bit / usize::from(bits)) * 6
                                + if !zt && word & (1 << 22) != 0 {
                                    usize::from(vl / 2)
                                } else {
                                    0
                                };
                            let mut index = 0usize;
                            for k in 0..6 {
                                let at = position + k;
                                index |= usize::from(
                                    indexes[at / usize::from(vl)]
                                        .bit((at % usize::from(vl)) as u32),
                                ) << k;
                            }
                            let table_number = if zt { 0 } else { index / 32 };
                            let table_index = if zt { index } else { index % 32 };
                            table[table_number].bit(
                                (table_index * usize::from(bits) + bit % usize::from(bits)) as u32,
                            )
                        };
                        assert_eq!(
                            actual.bit(bit as u32),
                            expected,
                            "{word:08x} VL={vl} r={r} bit={bit}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn scalable_add_matches_lane_oracle_for_every_vl_width_mask_alias_and_upper_choice() {
    let lane_value = |register: u32, lane: usize| {
        u64::MAX.wrapping_sub(u64::from(register) * 17 + lane as u64 * 13)
    };
    let vector = |register: u32, bits: u16| {
        let mut words = [0u64; 32];
        for bit in 0..2048usize {
            let lane = bit / usize::from(bits);
            if lane_value(register, lane) >> (bit % usize::from(bits)) & 1 != 0 {
                words[bit / 64] |= 1 << (bit % 64);
            }
        }
        BitVector::from_limbs(2048, &words).unwrap()
    };
    for vl in (128..=2048).step_by(128) {
        for size in 0..4 {
            let bits = 8u16 << size;
            for predicated in [false, true] {
                for alias in [false, true] {
                    let destination = if alias {
                        if predicated {
                            2
                        } else {
                            1
                        }
                    } else {
                        3
                    };
                    let first = if predicated { destination } else { 1 };
                    let word = if predicated {
                        0x04000040 | size << 22 | destination
                    } else {
                        0x04220020 | size << 22 | destination
                    };
                    let insn = decoded(word);
                    let program =
                        architectura::arm64::scalable::program_for(insn.instruction()).unwrap();
                    let index = decode::sem_index(insn.instruction()).unwrap().get() as usize;
                    architectura_core::vm_verify::verify_program_for_insn(
                        program,
                        &insn,
                        &ARM64_SEMANTICS[index],
                    )
                    .unwrap();
                    for zero in [false, true] {
                        let mut e = environment(vl, zero);
                        for register in 0..4 {
                            e.data
                                .set_register(
                                    regmap::scalable_vector(register),
                                    vector(register, bits),
                                )
                                .unwrap();
                        }
                        let old = read(&e, regmap::scalable_vector(destination));
                        let predicate = read(&e, regmap::predicate(0));
                        let old_flags = flags(&e);
                        let mut emitter =
                            ReferenceEmitter::new(&mut e, ReferenceEmitterConfig::default());
                        let control = run(&mut emitter, &insn, program);
                        assert!(emitter.finish_vm(Ok(control)).completion.is_ok());
                        let actual = read(&e, regmap::scalable_vector(destination));
                        for bit in 0..2048usize {
                            let lane = bit / usize::from(bits);
                            let expected = if bit >= usize::from(vl) {
                                !zero && old.bit(bit as u32)
                            } else if predicated
                                && !predicate.bit((lane * usize::from(bits / 8)) as u32)
                            {
                                old.bit(bit as u32)
                            } else {
                                let sum = lane_value(first, lane).wrapping_add(lane_value(2, lane));
                                sum >> (bit % usize::from(bits)) & 1 != 0
                            };
                            assert_eq!(
                                actual.bit(bit as u32),
                                expected,
                                "word={word:08x} VL={vl} zero={zero} bit={bit}"
                            );
                        }
                        assert_eq!(flags(&e), old_flags);
                    }
                }
            }
        }
    }
}
fn upper(active: &BitVector, old: &BitVector, pl: usize, zero: bool) -> BitVector {
    predicate(|i| {
        if i < pl {
            active.bit(i as u32)
        } else {
            !zero && old.bit(i as u32)
        }
    })
}
// An independent count oracle enumerates the architectural pattern table.
fn count(pattern: u32, elements: usize) -> usize {
    let fixed = match pattern {
        1..=8 => pattern as usize,
        9 => 16,
        10 => 32,
        11 => 64,
        12 => 128,
        13 => 256,
        _ => 0,
    };
    match pattern {
        0 => (1..=elements).rev().find(|n| n.is_power_of_two()).unwrap(),
        1..=13 => {
            if fixed <= elements {
                fixed
            } else {
                0
            }
        }
        29 => elements - elements % 4,
        30 => elements - elements % 3,
        31 => elements,
        _ => 0,
    }
}
#[test]
fn every_predicate_pattern_element_size_and_length_matches_independent_oracle() {
    for vl in (128..=2048).step_by(128) {
        for size in 0..4 {
            let bits = 8 << size;
            for pat in 0..32 {
                for setflags in [false, true] {
                    let word = 0x2518e000 | size << 22 | u32::from(setflags) << 16 | pat << 5 | 3;
                    let i = decoded(word);
                    assert_eq!(i.vector_shape(), Some((bits, 2048 / bits)));
                    assert_eq!(i.operand_count(), if pat == 31 { 1 } else { 2 });
                    let n = count(pat, usize::from(vl / bits));
                    let active = predicate(|p| {
                        p % usize::from(bits / 8) == 0 && p / usize::from(bits / 8) < n
                    });
                    for zero in [false, true] {
                        let mut e = environment(vl, zero);
                        let old = read(&e, regmap::predicate(3));
                        let result = execute(&mut e, &i, zero, false);
                        assert!(
                            result.completion.is_ok(),
                            "{word:08x} VL={vl}: {:?}",
                            result.outcome
                        );
                        assert_eq!(
                            read(&e, regmap::predicate(3)),
                            upper(&active, &old, usize::from(vl / 8), zero)
                        );
                        assert_eq!(
                            flags(&e),
                            if setflags {
                                [n != 0, n == 0, n == 0, false]
                            } else {
                                [true, false, false, true]
                            }
                        );
                        assert_eq!(e.queries, [sve::AccessKind::Current]);
                        assert_eq!(read(&e, regmap::REG_FFR), predicate(|p| p % 5 < 3));
                        assert_eq!(read(&e, regmap::REG_FPSR), bv(0x8000009f, 32));
                    }
                }
            }
        }
    }
}
#[test]
fn predicate_and_ffr_register_encodings_are_separate_and_verify() {
    for d in 0..16 {
        for size in 0..4 {
            for pat in 0..32 {
                for s in 0..2 {
                    let i = decoded(0x2518e000 | size << 22 | s << 16 | pat << 5 | d);
                    assert_eq!(
                        i.operand(0),
                        architectura_core::OperandView::Register(regmap::predicate(d))
                    );
                    let name = i.mnemonic().name().to_uppercase();
                    let index = decode::sem_index(i.instruction()).unwrap().get() as usize;
                    program(&name, false)
                        .verify_for_insn(&i, &ARM64_SEMANTICS[index])
                        .unwrap();
                }
            }
        }
        for g in 0..16 {
            for s in 0..2 {
                let i = decoded(0x2518f000 | s << 22 | g << 5 | d);
                assert_eq!(
                    i.operand(1),
                    architectura_core::OperandView::Register(regmap::predicate(g))
                );
                let name = i.mnemonic().name().to_uppercase();
                let index = decode::sem_index(i.instruction()).unwrap().get() as usize;
                program(&name, false)
                    .verify_for_insn(&i, &ARM64_SEMANTICS[index])
                    .unwrap();
            }
        }
    }
    let bank = ARM64_MANIFEST
        .register_file
        .banks
        .iter()
        .find(|b| b.name == "predicate")
        .unwrap();
    assert_eq!(bank.base_cid, regmap::PRED_BASE);
    assert_eq!(bank.count, 16);
    assert_ne!(regmap::REG_FFR.id, regmap::predicate(0).id);
    // Counter predicates and later scalable families have their own exact
    // definitions instead of reusing this foundation's mnemonic prototype.
    for word in [0x25207810u32, 0x04950000, 0x05223020, 0xc164a400] {
        let insn = decoded(word);
        let index = decode::sem_index(insn.instruction()).unwrap().get() as usize;
        let concrete = architectura::arm64::scalable::program_for(insn.instruction()).unwrap();
        concrete
            .verify_for_insn(&insn, &ARM64_SEMANTICS[index])
            .unwrap();
    }
}
#[test]
fn ffr_reads_flags_aliases_and_upper_storage_cover_all_lengths() {
    for vl in (128..=2048).step_by(128) {
        let pl = usize::from(vl / 8);
        for alias in [false, true] {
            for word in [0x2518e400, 0x2519f000, 0x2518f000, 0x2558f000, 0x252c9000] {
                for zero in [false, true] {
                    let raw = if word == 0x252c9000 {
                        word
                    } else {
                        word | 3 | (if alias { 3 } else { 7 }) << 5
                    };
                    // PFALSE and unpredicated RDFFR have fixed bits at 8:5.
                    let raw = if matches!(word, 0x2518e400 | 0x2519f000) {
                        word | 3
                    } else {
                        raw
                    };
                    let i = decoded(raw);
                    let mut e = environment(vl, zero);
                    let old = read(&e, regmap::predicate(3));
                    let ffr = read(&e, regmap::REG_FFR);
                    let g = read(&e, regmap::predicate(if alias { 3 } else { 7 }));
                    let active = predicate(|p| {
                        p < pl
                            && match word {
                                0x2518e400 => false,
                                0x252c9000 => true,
                                0x2519f000 => ffr.bit(p as u32),
                                _ => ffr.bit(p as u32) && g.bit(p as u32),
                            }
                    });
                    let result = execute(&mut e, &i, alias, zero);
                    assert!(result.completion.is_ok(), "{raw:08x}: {:?}", result.outcome);
                    let (dest, previous) = if word == 0x252c9000 {
                        (regmap::REG_FFR, &ffr)
                    } else {
                        (regmap::predicate(3), &old)
                    };
                    assert_eq!(read(&e, dest), upper(&active, previous, pl, zero));
                    if word == 0x2558f000 {
                        let selected: Vec<_> = (0..pl).filter(|p| g.bit(*p as u32)).collect();
                        let first = selected.first().is_some_and(|p| ffr.bit(*p as u32));
                        let last = selected.last().is_some_and(|p| ffr.bit(*p as u32));
                        let any = selected.iter().any(|p| ffr.bit(*p as u32));
                        assert_eq!(flags(&e), [first, !any, !last, false]);
                    } else {
                        assert_eq!(flags(&e), [true, false, false, true]);
                    }
                }
            }
        }
    }
}
#[test]
fn wrffr_monotonicity_and_arbitrary_nonmonotonic_values_use_only_active_prefix() {
    for vl in (128..=2048).step_by(128) {
        let pl = usize::from(vl / 8);
        // Every possible endpoint, plus a hole at every possible position.
        for endpoint in 0..=pl {
            for hole in [false, true] {
                for zero in [false, true] {
                    let mut e = environment(vl, zero);
                    let input = predicate(|p| {
                        if p < pl {
                            p < endpoint && !(hole && p + 2 == endpoint)
                        } else {
                            p % 2 == 1
                        }
                    });
                    e.data
                        .set_register(regmap::predicate(5), input.clone())
                        .unwrap();
                    let old = read(&e, regmap::REG_FFR);
                    let mut saw_zero = false;
                    let mut monotonic = true;
                    for p in 0..pl {
                        if input.bit(p as u32) {
                            monotonic &= !saw_zero;
                        } else {
                            saw_zero = true;
                        }
                    }
                    let expected = upper(
                        if monotonic { &input } else { &e.arbitrary },
                        &old,
                        pl,
                        zero,
                    );
                    let result = execute(&mut e, &decoded(0x252890a0), hole, false);
                    assert!(
                        result.completion.is_ok(),
                        "{vl}/{endpoint}/{hole}: {:?}",
                        result.outcome
                    );
                    assert_eq!(read(&e, regmap::REG_FFR), expected);
                    assert_eq!(read(&e, regmap::predicate(5)), input);
                    assert_eq!(flags(&e), [true, false, false, true]);
                }
            }
        }
    }
}
#[test]
fn signed_vector_length_immediates_and_sp_aliases_cover_all_lengths() {
    for vl in (128..=2048).step_by(128) {
        for imm in -32i32..=31 {
            for base in [0x04bf5000, 0x04bf5800, 0x04205000, 0x04605000] {
                for alias in [false, true] {
                    let add = matches!(base, 0x04205000 | 0x04605000);
                    let n = if alias { 31 } else { 7 };
                    let d = if alias { 31 } else { 3 };
                    let word = base | ((imm as u32 & 63) << 5) | d | if add { n << 16 } else { 0 };
                    let i = decoded(word);
                    let mut e = environment(vl, false);
                    e.scalable.streaming = alias;
                    let bits = if alias || base == 0x04bf5800 {
                        1024
                    } else {
                        vl
                    };
                    let units = bits / if base == 0x04605000 { 64 } else { 8 };
                    let old = u64::MAX - u64::from(n);
                    let expected = (i64::from(imm) * i64::from(units)) as u64;
                    let expected = if add {
                        old.wrapping_add(expected)
                    } else {
                        expected
                    };
                    let result = execute(&mut e, &i, alias, false);
                    assert!(
                        result.completion.is_ok(),
                        "{word:08x}: {:?}",
                        result.outcome
                    );
                    if add || d != 31 {
                        assert_eq!(read(&e, regmap::gpr(d, 64)), bv(expected, 64));
                    }
                    assert_eq!(flags(&e), [true, false, false, true]);
                    assert_eq!(
                        e.queries,
                        [if base == 0x04bf5800 {
                            sve::AccessKind::StreamingLength
                        } else {
                            sve::AccessKind::Current
                        }]
                    );
                }
            }
        }
    }
}
#[test]
fn guest_access_failure_precedes_all_register_flag_and_choice_effects() {
    for word in [
        0x2518e3e3, 0x2519e003, 0x2518e403, 0x252c9000, 0x2519f003, 0x2558f023, 0x252890a0,
        0x04bf5003, 0x04bf5803, 0x04275003, 0x04675003,
    ] {
        for replay in [false, true] {
            for case in 0..4 {
                let mut e = environment(384, false);
                match case {
                    0 => {
                        e.scalable.sve_access = None;
                        e.scalable.sme_access = None;
                    }
                    1 => {
                        e.scalable.sve_access = Some(false);
                        e.scalable.sme_access = Some(false);
                    }
                    2 => {
                        e.scalable.streaming = true;
                        e.scalable.full_a64_enabled = Some(false);
                        e.scalable.sme_access = Some(false);
                    }
                    _ => {
                        e.scalable.sve_implemented = false;
                        e.scalable.sme_implemented = false;
                    }
                }
                let result = execute(&mut e, &decoded(word), false, replay);
                assert!(result.completion.is_err());
                assert!(
                    result.outcome.state_delta.registers.is_empty(),
                    "{word:08x}: {:?}",
                    result.outcome
                );
                assert_eq!(flags(&e), [true, false, false, true]);
            }
        }
    }
    for full in [None, Some(false)] {
        let mut e = environment(384, false);
        e.scalable.streaming = true;
        e.scalable.full_a64_enabled = full;
        let result = execute(&mut e, &decoded(0x252c9000), true, true);
        assert!(result.completion.is_err());
        assert!(result.outcome.state_delta.registers.is_empty());
    }
}
#[test]
fn native_authored_portable_and_rtl_contracts_agree() {
    use architectura_core::canonical::{CanonicalEncode, CanonicalEncoder};
    let unit = architectura_lang::compile_with_loader(
        "sve_predicate.asem",
        SOURCE,
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "sve_predicate.asem",
            std::path::Path::new(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../architectura/semantics/arm64/sve_predicate.asem"
            )),
        ),
    )
    .unwrap();
    let wire =
        architectura_lang::package::encode(&architectura_lang::package::build_package(&unit));
    let loaded =
        architectura_lang::package::load_package(&wire, &ResourceLimits::STANDARD).unwrap();
    let canonical = |p: &SemProgram| {
        let mut e = CanonicalEncoder::new(1 << 20).unwrap();
        p.encode_canonical(&mut e).unwrap();
        e.as_bytes().to_vec()
    };
    for word in [
        0x2518e003, 0x25d9e3e3, 0x2518e403, 0x252c9000, 0x2519f003, 0x2518f063, 0x2558f063,
        0x252890a0, 0x04bf53e3, 0x04bf5c03, 0x04275403, 0x04675403,
    ] {
        let i = decoded(word);
        let name = i.mnemonic().name().to_uppercase();
        assert_eq!(
            canonical(program(&name, false)),
            canonical(program(&name, true))
        );
        let portable = loaded.iter().find(|p| p.route == name).unwrap();
        let index = decode::sem_index(i.instruction()).unwrap().get() as usize;
        portable
            .program
            .verify_for_insn(&i, &ARM64_SEMANTICS[index])
            .unwrap();
        let claim = architectura::arm64::coverage::audited_fidelity(&ARM64_SEMANTICS[index]);
        assert_eq!(
            claim.coverage,
            architectura_core::SemanticCoverage::MixedPartial
        );
        assert!(claim
            .reasons
            .contains(architectura_core::FidelityReasons::MISSING_ARCHITECTURAL_STATE));
        for vl in [128, 384, 1152, 2048] {
            let mut direct = environment(vl, false);
            let mut replay = environment(vl, false);
            assert!(execute(&mut direct, &i, false, false).completion.is_ok());
            assert!(execute(&mut replay, &i, true, true).completion.is_ok());
            for r in (0..16).map(regmap::predicate).chain([regmap::REG_FFR]) {
                assert_eq!(read(&direct, r), read(&replay, r));
            }
            assert_eq!(flags(&direct), flags(&replay));
        }
    }
}
