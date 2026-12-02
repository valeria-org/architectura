#[path = "fixtures/arm64_admission.rs"]
mod arm64_admission;
use architectura::arm64::{
    decode::{self, Farm64Decoder, FarmInsn},
    fp_sign, profile_of, programs, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    BitVector, ChoiceEnvironment, ConcreteEnvironment, EnvironmentError, FloatingPointEnvironment,
    FloatingPointRequest, MemoryEnvironment, OpaqueEnvironment, OpaqueInvocation, ReferenceEmitter,
    ReferenceEmitterConfig, RegisterEnvironment,
};
use architectura_core::{
    vm, BinaryMode, ChoiceContext, ChoiceSpec, DecodeContext, DecodeFeature, DecodedInsn, Decoder,
    EnabledFeatures, InsnView, IrEmitter, LiftCtx, MemoryAccessRequest, NoDecodeState, NoState,
    RegisterDesc, RegisterWritePolicy, ResourceLimits, SemProgram,
};
use std::sync::OnceLock;
fn bv(v: u128, b: u16) -> BitVector {
    BitVector::from_u128(v, b).unwrap()
}
fn vector(n: u32) -> RegisterDesc {
    RegisterDesc::physical(regmap::VEC_BASE + n, regmap::ARCH, 128)
}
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
#[derive(Clone, Copy, Debug)]
struct Form {
    bits: u16,
    lanes: Option<u16>,
    neg: bool,
}
impl Form {
    fn word(self, d: u32, n: u32) -> u32 {
        let base = if let Some(lanes) = self.lanes {
            (if self.bits == 16 {
                0x0ef8f800
            } else {
                0x0ea0f800
            }) | if lanes * self.bits == 128 { 1 << 30 } else { 0 }
                | if self.bits == 64 { 1 << 22 } else { 0 }
                | if self.neg { 1 << 29 } else { 0 }
        } else {
            (if self.neg { 0x1e214000 } else { 0x1e20c000 })
                | match self.bits {
                    16 => 3 << 22,
                    64 => 1 << 22,
                    _ => 0,
                }
        };
        base | d | (n << 5)
    }
    fn decode(self, d: u32, n: u32) -> FarmInsn {
        let result = Farm64Decoder
            .decode(&self.word(d, n).to_le_bytes(), 0x1000, &context())
            .unwrap()
            .instruction;
        assert_eq!(
            result.mnemonic().name(),
            if self.neg { "fneg" } else { "fabs" }
        );
        result
    }
    fn program(self, authored: bool) -> &'static SemProgram {
        if !authored {
            return if self.neg {
                &programs::FNEG
            } else {
                &programs::FABS
            };
        }
        static PROGRAMS: OnceLock<Vec<SemProgram>> = OnceLock::new();
        &PROGRAMS.get_or_init(|| {
            let u = Box::leak(Box::new(
                architectura_lang::compile_with_loader(
                    "sign.asem",
                    include_str!("../../architectura/semantics/arm64/fp_sign.asem"),
                    &architectura_lang::RegisterEnv::new(),
                    &architectura_lang::FileLoader::new(
                        "sign.asem",
                        std::path::Path::new(concat!(
                            env!("CARGO_MANIFEST_DIR"),
                            "/../architectura/semantics/arm64/fp_sign.asem"
                        )),
                    ),
                )
                .unwrap_or_else(|d| panic!("{}", d.render())),
            ));
            ["FABS", "FNEG"]
                .into_iter()
                .map(|name| {
                    u.programs
                        .iter()
                        .find(|p| p.route == name)
                        .unwrap()
                        .program
                        .as_program()
                })
                .collect()
        })[usize::from(self.neg)]
    }
}
const SHAPES: [(u16, Option<u16>); 8] = [
    (16, None),
    (32, None),
    (64, None),
    (16, Some(4)),
    (16, Some(8)),
    (32, Some(2)),
    (32, Some(4)),
    (64, Some(2)),
];

#[test]
fn all_register_encodings_have_precise_shapes_and_extension_forms_lift_to_rtl() {
    for (bits, lanes) in SHAPES {
        for neg in [false, true] {
            let form = Form { bits, lanes, neg };
            for d in 0..32 {
                for n in 0..32 {
                    let i = form.decode(d, n);
                    assert_eq!(i.vector_shape(), lanes.map(|l| (bits, l)));
                    assert!(decode::decoder_profile_supported(i.instruction()));
                    assert_eq!(i.operand_count(), 2);
                }
            }
        }
    }
    for raw in [
        0x1eed2af8u32,
        0x1ee1c000,
        0x5e403c00,
        0x5ef9f800,
        0x0ef9d800,
        0x6ed21776,
        0x04c0a020,
    ] {
        let i = Farm64Decoder
            .decode(&raw.to_le_bytes(), 0x1000, &context())
            .unwrap()
            .instruction;
        arm64_admission::assert_admitted(&i);
    }
}
struct Environment {
    state: ConcreteEnvironment,
    afp: Option<bool>,
    suppressed: Option<bool>,
    queries: usize,
}
impl RegisterEnvironment for Environment {
    fn read_register(&mut self, r: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        self.state.read_register(r)
    }
    fn write_register(
        &mut self,
        r: RegisterDesc,
        v: &BitVector,
        p: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.state.write_register(r, v, p)
    }
}
impl MemoryEnvironment for Environment {
    fn load_memory(
        &mut self,
        _: &BitVector,
        _: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        panic!("no memory")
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
impl ChoiceEnvironment for Environment {
    fn choose(&mut self, _: ChoiceSpec, _: ChoiceContext) -> Result<BitVector, EnvironmentError> {
        panic!("no choices")
    }
}
impl FloatingPointEnvironment for Environment {
    fn evaluate_fp(&mut self, _: &FloatingPointRequest) -> Result<BitVector, EnvironmentError> {
        panic!("sign operations must not use FP primitives")
    }
}
impl OpaqueEnvironment for Environment {
    fn invoke_opaque(
        &mut self,
        i: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        assert_eq!(
            i.descriptor.identity.name.as_str(),
            fp_sign::CONTROL_QUERY_ID
        );
        assert_eq!(
            i.descriptor.identity.revision,
            fp_sign::CONTROL_QUERY_REVISION
        );
        assert!(i.descriptor.registers.is_empty());
        assert_eq!(i.arguments.len(), 1);
        assert_eq!(i.arguments[0].bits(), 32);
        self.queries += 1;
        let c = fp_sign::controls(i.arguments[0].low_u64() as u32, self.afp, self.suppressed)
            .map_err(|e| EnvironmentError::unsupported("guest FP sign controls", e.to_string()))?;
        Ok(vec![bv(u128::from(c), 2)])
    }
}
fn env(source: u128, ctrl: u32, afp: Option<bool>, suppressed: Option<bool>) -> Environment {
    let mut state = ConcreteEnvironment::new();
    for (r, v) in [
        (vector(0), bv(0xabcddcba_deadbeef_12345678_76543210, 128)),
        (vector(1), bv(source, 128)),
        (regmap::system(regmap::FPCR, 32), bv(u128::from(ctrl), 32)),
        (regmap::system(regmap::FPSR, 32), bv(0xa800009f, 32)),
    ] {
        state.set_register(r, v).unwrap();
    }
    for (n, value) in [(0, 0xabcddcba_deadbeef_12345678_76543210u128), (1, source)] {
        for bits in [16, 32, 64] {
            state
                .set_register(
                    RegisterDesc::physical(regmap::VEC_BASE + n, regmap::ARCH, bits),
                    bv(value & ((1u128 << bits) - 1), bits),
                )
                .unwrap();
        }
    }
    Environment {
        state,
        afp,
        suppressed,
        queries: 0,
    }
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
fn execute(
    e: &mut Environment,
    f: Form,
    alias: bool,
    authored: bool,
    replay: bool,
) -> architectura::reference::ReferenceExecution {
    let i = f.decode(u32::from(alias), 1);
    let mut r = ReferenceEmitter::new(e, ReferenceEmitterConfig::default());
    let c = if replay {
        let mut rtl = architectura::ir::RtlEmitter::new();
        let c = run(&mut rtl, &i, f.program(authored));
        let mut fragment = rtl.finish(c);
        fragment.validate().unwrap();
        fragment
            .optimize(architectura::ir::OptimizeConfig::default())
            .unwrap();
        fragment.replay(&mut r).unwrap()
    } else {
        run(&mut r, &i, f.program(authored))
    };
    r.finish_vm(Ok(c))
}
// Independent encoding oracle; no FP evaluator or program helpers are used.
fn oracle(source: u128, parent: u128, f: Form, ctrl: u32, afp: bool, suppressed: bool) -> u128 {
    let sign = 1u128 << (f.bits - 1);
    let mask = (1u128 << f.bits) - 1;
    let (frac, exp) = match f.bits {
        16 => (10, 5),
        32 => (23, 8),
        _ => (52, 11),
    };
    let mut result = if f.lanes.is_none() && afp && ctrl & 4 != 0 && !suppressed {
        parent
    } else {
        0
    };
    for lane in 0..f.lanes.unwrap_or(1) {
        let value = (source >> (lane * f.bits)) & mask;
        let magnitude = value & (sign - 1);
        let nan = (magnitude >> frac) == (1 << exp) - 1 && magnitude & ((1 << frac) - 1) != 0;
        let out = if afp && ctrl & 2 != 0 && nan {
            value
        } else if f.neg {
            value ^ sign
        } else {
            magnitude
        };
        result = (result & !(mask << (lane * f.bits))) | (out << (lane * f.bits));
    }
    result
}
#[allow(clippy::too_many_arguments)] // Explicit operand, control and oracle cases.
fn check(
    f: Form,
    source: u128,
    ctrl: u32,
    afp: bool,
    suppressed: bool,
    alias: bool,
    authored: bool,
    replay: bool,
) {
    let mut e = env(source, ctrl, Some(afp), Some(suppressed));
    let d = u32::from(alias);
    let parent = e.state.register(vector(d)).unwrap().clone();
    let expected = oracle(
        source,
        parent.low_u64() as u128 | (parent.limbs()[1] as u128) << 64,
        f,
        ctrl,
        afp,
        suppressed,
    );
    let result = execute(&mut e, f, alias, authored, replay);
    assert!(result.completion.is_ok(), "{f:?} {:?}", result.completion);
    assert_eq!(
        e.state.register(vector(d)),
        Some(&bv(expected, 128)),
        "{f:?} source={source:x} ctrl={ctrl:x} afp={afp} suppression={suppressed}"
    );
    assert_eq!(
        e.state.register(regmap::REG_FPSR),
        Some(&bv(0xa800009f, 32))
    );
    assert_eq!(
        e.state.register(regmap::REG_FPCR),
        Some(&bv(u128::from(ctrl), 32))
    );
    assert_eq!(e.queries, 1);
    assert_eq!(result.outcome.state_delta.registers.len(), 1);
    assert!(result.outcome.state_delta.memory.is_empty());
}
#[test]
fn half_nan_signs_are_preserved_with_ah_even_when_ahp_is_set() {
    // Fixed expected encodings deliberately bypass the general oracle.
    for lanes in [None, Some(4), Some(8)] {
        for neg in [false, true] {
            for raw in [0x7c01u128, 0xfc01, 0x7e55, 0xfe55] {
                let source = (0..lanes.unwrap_or(1)).fold(0, |v, lane| v | (raw << (16 * lane)));
                for ahp in [0, 1 << 26] {
                    for authored in [false, true] {
                        for replay in [false, true] {
                            let mut e = env(source, 2 | ahp, Some(true), None);
                            let f = Form {
                                bits: 16,
                                lanes,
                                neg,
                            };
                            let result = execute(&mut e, f, false, authored, replay);
                            assert!(result.completion.is_ok());
                            assert_eq!(e.state.register(vector(0)), Some(&bv(source, 128)));
                            assert_eq!(
                                e.state.register(regmap::REG_FPSR),
                                Some(&bv(0xa800009f, 32))
                            );
                        }
                    }
                }
            }
        }
    }
}
#[test]
fn every_half_encoding_preserves_payload_signaling_and_all_ah_ahp_modes() {
    for neg in [false, true] {
        for ah in [0, 2] {
            for ahp in [0, 1 << 26] {
                for start in (0..65536u32).step_by(8) {
                    let source = (0..8).fold(0u128, |v, i| v | u128::from(start + i) << (16 * i));
                    for authored in [false, true] {
                        check(
                            Form {
                                bits: 16,
                                lanes: Some(8),
                                neg,
                            },
                            source,
                            ah | ahp | 4 | 0x03c09f01,
                            true,
                            false,
                            start % 16 == 0,
                            authored,
                            start % 4096 == 0,
                        );
                    }
                }
            }
        }
    }
}
#[test]
fn scalar_vector_parent_alias_and_guest_control_cross_product_matches_oracle() {
    for (bits, lanes) in SHAPES {
        for neg in [false, true] {
            let (fraction, exp) = match bits {
                16 => (10, 5),
                32 => (23, 8),
                _ => (52, 11),
            };
            let inf = ((1u64 << exp) - 1) << fraction;
            let sign = 1u64 << (bits - 1);
            let samples = [
                0,
                sign,
                1,
                sign | 1,
                (1 << fraction) - 1,
                1 << fraction,
                inf - 1,
                inf,
                sign | inf,
                inf | 7,
                sign | inf | 7,
                inf | (1 << (fraction - 1)) | 31,
                sign | inf | (1 << (fraction - 1)) | 31,
            ];
            for (ordinal, raw) in samples.into_iter().enumerate() {
                let f = Form { bits, lanes, neg };
                let source = (0..lanes.unwrap_or(1)).fold(0u128, |v, l| {
                    v | u128::from(samples[(ordinal + usize::from(l)) % samples.len()])
                        << (l * bits)
                });
                let source = if lanes.is_none() {
                    source | 0x12345678_abcd9876_00000000_00000000
                } else {
                    source
                };
                for c in 0..8 {
                    let ctrl = ((c & 3) << 1) | ((c >> 2) << 26) | 0x03c09f01;
                    for afp in [false, true] {
                        for suppressed in [false, true] {
                            for alias in [false, true] {
                                for authored in [false, true] {
                                    check(
                                        f,
                                        source,
                                        ctrl,
                                        afp,
                                        suppressed,
                                        alias,
                                        authored,
                                        ordinal % 3 == 0,
                                    );
                                }
                            }
                        }
                    }
                }
                let _ = raw;
            }
        }
    }
}
#[test]
fn missing_guest_state_fails_before_destination_and_flags_and_vectors_ignore_nep() {
    for (bits, lanes) in SHAPES {
        for neg in [false, true] {
            let f = Form { bits, lanes, neg };
            for (ctrl, afp, suppressed, fails) in [
                (0, None, None, false),
                (2, None, None, true),
                (4, Some(false), None, false),
                (4, Some(true), None, lanes.is_none()),
                (6, Some(true), Some(true), false),
            ] {
                for authored in [false, true] {
                    for replay in [false, true] {
                        let mut e = env(u128::MAX, ctrl, afp, suppressed);
                        let old = e.state.register(vector(0)).unwrap().clone();
                        let result = execute(&mut e, f, false, authored, replay);
                        assert_eq!(result.completion.is_err(), fails, "{f:?} ctrl={ctrl:x}");
                        if fails {
                            assert!(result.outcome.state_delta.registers.is_empty());
                            assert_eq!(e.state.register(vector(0)), Some(&old));
                        }
                        assert_eq!(
                            e.state.register(regmap::REG_FPSR),
                            Some(&bv(0xa800009f, 32))
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn native_authored_portable_packages_and_explicit_partial_claims_agree() {
    use architectura_core::canonical::{CanonicalEncode, CanonicalEncoder};
    let unit = architectura_lang::compile_with_loader(
        "sign.asem",
        include_str!("../../architectura/semantics/arm64/fp_sign.asem"),
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "sign.asem",
            std::path::Path::new(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../architectura/semantics/arm64/fp_sign.asem"
            )),
        ),
    )
    .unwrap();
    let bytes =
        architectura_lang::package::encode(&architectura_lang::package::build_package(&unit));
    let loaded =
        architectura_lang::package::load_package(&bytes, &ResourceLimits::STANDARD).unwrap();
    let canonical = |p: &SemProgram| {
        let mut e = CanonicalEncoder::new(1 << 20).unwrap();
        p.encode_canonical(&mut e).unwrap();
        e.as_bytes().to_vec()
    };
    for (bits, lanes) in SHAPES {
        for neg in [false, true] {
            let f = Form { bits, lanes, neg };
            let i = f.decode(0, 1);
            let index = decode::sem_index(i.instruction()).unwrap().get() as usize;
            let entry = &ARM64_SEMANTICS[index];
            assert_eq!(canonical(f.program(false)), canonical(f.program(true)));
            loaded
                .iter()
                .find(|p| p.route == entry.mnemonic)
                .unwrap()
                .program
                .verify_for_insn(&i, entry)
                .unwrap();
            let claim = architectura::arm64::coverage::audited_fidelity(entry);
            assert_eq!(
                claim.coverage,
                architectura_core::SemanticCoverage::MixedPartial
            );
            assert!(claim
                .reasons
                .contains(architectura_core::FidelityReasons::MISSING_ARCHITECTURAL_STATE));
            assert!(!claim
                .reasons
                .contains(architectura_core::FidelityReasons::MISSING_FLAG_DETAIL));
            let mut e = architectura::ir::RtlEmitter::new();
            let control = run(&mut e, &i, f.program(false));
            let fragment = e.finish(control);
            fragment.validate().unwrap();
            assert!(!fragment.nodes.iter().any(|n| matches!(
                n,
                architectura::ir::Node::FpBinOp { .. }
                    | architectura::ir::Node::FpFma { .. }
                    | architectura::ir::Node::FpFmaStatus { .. }
            )));
            assert!(!fragment.nodes.iter().any(|n| match n {
                architectura::ir::Node::ReadReg { reg, .. }
                | architectura::ir::Node::WriteReg { reg, .. }
                | architectura::ir::Node::WriteRegCond { reg, .. } => reg.id == regmap::REG_FPSR.id,
                _ => false,
            }));
        }
    }
}
