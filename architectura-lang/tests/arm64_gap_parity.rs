//! Execute compiled Asem and the live provider over every admitted real decoder
//! representative for the new ARM64 families. Independent scalar oracles live
//! in archsem-ref; this gate ensures the authored sources agree with that route.

use architectura::arm64::{
    decode, profile_of, programs, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    execute_sem_program, BitVector, ChoiceEnvironment, ConcreteEnvironment, EnvironmentError,
    FloatingPointEnvironment, FloatingPointRequest, MemoryEnvironment, OpaqueEnvironment,
    OpaqueInvocation, ReferenceCompletion, ReferenceEmitterConfig, ReferenceExecution,
    ReferenceProgramInput, RegisterEnvironment,
};
use architectura_core::{
    AddrSpace, BinaryMode, ChoiceContext, ChoiceSpec, FpOp, FpUnOp, InsnView, MemoryAccessRequest,
    NoState, RegisterDesc, RegisterWritePolicy, SemEntry, SemProgram,
};

struct GapEnvironment(ConcreteEnvironment);

impl RegisterEnvironment for GapEnvironment {
    fn read_register(&mut self, register: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        self.0.read_register(register)
    }
    fn write_register(
        &mut self,
        register: RegisterDesc,
        value: &BitVector,
        policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.0.write_register(register, value, policy)
    }
}
impl MemoryEnvironment for GapEnvironment {
    fn load_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        // Every mapped byte in this parity fixture is user-accessible. The
        // independent reference tests exercise the EL/UAO/HCR permission rule.
        let mut resolved = request.clone();
        // Explicit fixture: LORegions disabled, a single memory observer.
        resolved.ordering = match resolved.ordering {
            architectura_core::MemoryOrdering::AcquireLimitedRegion => {
                architectura_core::MemoryOrdering::Acquire
            }
            architectura_core::MemoryOrdering::ReleaseLimitedRegion => {
                architectura_core::MemoryOrdering::Release
            }
            architectura_core::MemoryOrdering::RelaxedLimitedRegion => {
                architectura_core::MemoryOrdering::Relaxed
            }
            ordering => ordering,
        };
        if resolved.privilege == architectura_core::MemoryPrivilegePolicy::Unprivileged {
            resolved.privilege = architectura_core::MemoryPrivilegePolicy::Current;
        }
        self.0.load_memory(address, &resolved)
    }
    fn store_memory(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        let mut resolved = request.clone();
        // Explicit fixture: LORegions disabled, a single memory observer.
        resolved.ordering = match resolved.ordering {
            architectura_core::MemoryOrdering::AcquireLimitedRegion => {
                architectura_core::MemoryOrdering::Acquire
            }
            architectura_core::MemoryOrdering::ReleaseLimitedRegion => {
                architectura_core::MemoryOrdering::Release
            }
            architectura_core::MemoryOrdering::RelaxedLimitedRegion => {
                architectura_core::MemoryOrdering::Relaxed
            }
            ordering => ordering,
        };
        if resolved.privilege == architectura_core::MemoryPrivilegePolicy::Unprivileged {
            resolved.privilege = architectura_core::MemoryPrivilegePolicy::Current;
        }
        self.0.store_memory(address, value, &resolved)
    }
}
impl ChoiceEnvironment for GapEnvironment {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        self.0.choose(spec, context)
    }
}
impl OpaqueEnvironment for GapEnvironment {
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        // The only opaque operations these sources perform carry the FP
        // status boundary: an FPCR read, an FPSR clobber, unknown faults. The
        // `*.effects` descriptors (`aarch64.fnmul.effects`, the
        // `fp_convert.asem` family's `aarch64.fcvt*.effects`, …) produce no
        // value. The `fp_convert.asem` fixed-point (`#fbits`) primitives
        // (`aarch64.{scvtf,ucvtf,fcvtzs,fcvtzu}.fixed`) also produce the one
        // converted value; this gate compares the authored source with the
        // live route on the same inputs, so it answers them with a fixed
        // function of the arguments, identical for both runs. Any other
        // descriptor shape fails here rather than being silently answered.
        let name = invocation.descriptor.identity.name.as_str();
        assert!(name.starts_with("aarch64."), "{name}");
        let outputs = if name.ends_with(".fixed") {
            let [output] = invocation.descriptor.outputs.as_slice() else {
                panic!("{name}: {:?}", invocation.descriptor.outputs);
            };
            let [source, fbits] = invocation.arguments else {
                panic!("{name}: {:?}", invocation.arguments);
            };
            let low = source.low_u64() ^ fbits.low_u64().rotate_left(17);
            let value = u128::from(low) | (u128::from(low.rotate_left(32)) << 64);
            vec![BitVector::from_u128(value, 128)
                .unwrap()
                .truncate(output.bits)
                .unwrap()]
        } else {
            assert!(
                name.ends_with(".effects") && invocation.descriptor.outputs.is_empty(),
                "{name}: {:?}",
                invocation.descriptor.outputs
            );
            vec![]
        };
        assert_eq!(invocation.descriptor.registers.len(), 2, "{name}");
        for (register, effect) in [
            (
                regmap::REG_FPCR,
                architectura_core::OpaqueRegisterEffectKind::Read,
            ),
            (
                regmap::REG_FPSR,
                architectura_core::OpaqueRegisterEffectKind::ConservativeClobber,
            ),
        ] {
            assert!(invocation
                .descriptor
                .registers
                .iter()
                .any(|item| item.target
                    == architectura_core::OpaqueRegisterTarget::Slice(register)
                    && item.effect == effect));
        }
        assert!(matches!(
            &invocation.descriptor.faults,
            architectura_core::OpaqueFaultBehavior::Unknown
        ));
        assert!(invocation.descriptor.volatile);
        Ok(outputs)
    }
}
impl GapEnvironment {
    fn fpcr(&self) -> u32 {
        self.0.register(regmap::REG_FPCR).unwrap().low_u64() as u32
    }
}
impl FloatingPointEnvironment for GapEnvironment {
    fn evaluate_fp(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        let bits = request.output_bits();
        let result = match request {
            FloatingPointRequest::Convert {
                value,
                from_bits: 64,
                to_bits: 32,
                round: architectura_core::RoundMode::Odd,
                ..
            } => {
                let input = f64::from_bits(value.low_u64());
                let nearest = input as f32;
                let result = if input.is_finite() && f64::from(nearest) != input {
                    let magnitude = nearest.to_bits() & 0x7fff_ffff;
                    let truncated = magnitude - u32::from(f64::from(nearest).abs() > input.abs());
                    (nearest.to_bits() & 0x8000_0000) | truncated | 1
                } else {
                    nearest.to_bits()
                };
                u64::from(result)
            }
            // fp_convert.asem's FCVTL/FCVTN and the integer conversions: the
            // shared IEEE model, so the live and authored programs see one
            // deterministic oracle.
            FloatingPointRequest::Convert {
                value,
                from_bits,
                to_bits,
                round,
            } => {
                architectura::arm64::fp_values::ieee_convert(
                    *from_bits,
                    *to_bits,
                    self.fpcr(),
                    *round,
                    value.low_u64(),
                )
                .unwrap()
                .0
            }
            FloatingPointRequest::ToInteger {
                value,
                to_bits,
                signed,
                round,
            } => {
                architectura::arm64::fp_values::ieee_to_integer(
                    value.bits(),
                    *to_bits,
                    *signed,
                    self.fpcr(),
                    *round,
                    value.low_u64(),
                )
                .unwrap()
                .0
            }
            FloatingPointRequest::FromInteger {
                value,
                to_bits,
                signed,
                round,
                ..
            } => {
                architectura::arm64::fp_values::ieee_from_integer(
                    value.bits(),
                    *to_bits,
                    *signed,
                    self.fpcr(),
                    *round,
                    value.low_u64(),
                )
                .unwrap()
                .0
            }
            FloatingPointRequest::Binary {
                op: FpOp::Mul,
                left,
                right,
                bits: 16,
                round,
            } => {
                architectura::arm64::fp_values::ieee_binary(
                    FpOp::Mul,
                    16,
                    self.fpcr(),
                    *round,
                    left.low_u64(),
                    right.low_u64(),
                )
                .unwrap()
                .0
            }
            FloatingPointRequest::Binary {
                op: FpOp::Mul,
                left,
                right,
                bits: 32,
                ..
            } => u64::from(
                (f32::from_bits(left.low_u64() as u32) * f32::from_bits(right.low_u64() as u32))
                    .to_bits(),
            ),
            FloatingPointRequest::Binary {
                op: FpOp::Mul,
                left,
                right,
                bits: 64,
                ..
            } => (f64::from_bits(left.low_u64()) * f64::from_bits(right.low_u64())).to_bits(),
            FloatingPointRequest::Unary {
                op: FpUnOp::Neg,
                value,
                ..
            } => value.low_u64() ^ (1 << (bits - 1)),
            _ => panic!("unexpected FP request in gap parity: {request:?}"),
        };
        Ok(BitVector::from_u64(result, bits).unwrap())
    }
}

fn execute(
    program: &SemProgram,
    insn: &dyn InsnView,
    entry: &SemEntry,
    fpcr: u64,
) -> ReferenceExecution {
    let mut environment = ConcreteEnvironment::new().with_sequential_atomic_accesses();
    for number in 0..32 {
        let gpr = RegisterDesc::physical(number, regmap::ARCH, 64);
        environment
            .set_register(
                gpr,
                BitVector::from_u64(0x4000 + u64::from(number) * 8, 64).unwrap(),
            )
            .unwrap();
        environment
            .set_register(
                RegisterDesc::physical(number, regmap::ARCH, 32),
                BitVector::from_u64(0x4000 + u64::from(number) * 8, 32).unwrap(),
            )
            .unwrap();
        let value = u128::MAX.wrapping_sub(u128::from(number) * 0x0102_0304_0506_0708);
        for width in [8_u16, 16, 32, 64, 128] {
            let reg = RegisterDesc::physical(regmap::VEC_BASE + number, regmap::ARCH, width);
            environment
                .set_register(
                    reg,
                    BitVector::from_u128(value, 128)
                        .unwrap()
                        .truncate(width)
                        .unwrap(),
                )
                .unwrap();
        }
    }
    environment
        .set_register(
            RegisterDesc::physical(regmap::SP, regmap::ARCH, 64),
            BitVector::from_u64(0x4000, 64).unwrap(),
        )
        .unwrap();
    let bytes = (0..0x1000)
        .map(|i| ((i * 37 + 128) & 255) as u8)
        .collect::<Vec<_>>();
    environment
        .initialize_memory_bytes(
            AddrSpace::Data,
            &BitVector::from_u64(0x3e00, 64).unwrap(),
            &bytes,
        )
        .unwrap();
    // A memory operand outside that window — a register-offset address
    // (base plus an index register, whose fixture value is itself an address)
    // or a PC-relative literal — gets bytes of its own at the address it names.
    for index in 0..insn.operand_count() {
        let architectura_core::OperandView::Memory(view) = insn.operand(index) else {
            continue;
        };
        let value = |register: RegisterDesc| environment.register(register).unwrap().low_u64();
        let mut address = view
            .base
            .map_or(0, value)
            .wrapping_add(view.displacement as u64);
        if let Some((register, scale)) = view.index {
            let raw = value(register);
            let extended = if view.index_signed && register.bits < 64 {
                let shift = 64 - u32::from(register.bits);
                (((raw << shift) as i64) >> shift) as u64
            } else {
                raw
            };
            address = address.wrapping_add(extended.wrapping_mul(u64::from(scale)));
        }
        if !(0x3e00..0x4d00).contains(&address) {
            environment
                .initialize_memory_bytes(
                    AddrSpace::Data,
                    &BitVector::from_u64(address, 64).unwrap(),
                    &bytes[..0x100],
                )
                .unwrap();
        }
    }
    environment
        .set_register(regmap::REG_FPCR, BitVector::from_u64(fpcr, 32).unwrap())
        .unwrap();
    environment
        .set_register(
            regmap::REG_FPSR,
            BitVector::from_u64(if fpcr & 1 == 0 { 0x125 } else { 0x0800_0125 }, 32).unwrap(),
        )
        .unwrap();
    for (bit, cid) in [
        (3, regmap::N),
        (2, regmap::Z),
        (1, regmap::C),
        (0, regmap::V),
    ] {
        environment
            .set_register(
                regmap::flag(cid),
                BitVector::from_u64((fpcr >> bit) & 1, 1).unwrap(),
            )
            .unwrap();
    }
    let mut environment = GapEnvironment(environment);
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
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{} execution failed: {:?}",
        entry.mnemonic,
        execution.completion
    );
    execution
}

#[test]
fn authored_gap_sources_match_live_semantics_on_real_decoder_forms() {
    let sources = [
        (
            "memory_transfer.asem",
            include_str!("../../architectura/semantics/arm64/memory_transfer.asem"),
        ),
        (
            "neon_pairwise_minmax.asem",
            include_str!("../../architectura/semantics/arm64/neon_pairwise_minmax.asem"),
        ),
        (
            "neon_shift_accumulate.asem",
            include_str!("../../architectura/semantics/arm64/neon_shift_accumulate.asem"),
        ),
        (
            "neon_shift_narrow.asem",
            include_str!("../../architectura/semantics/arm64/neon_shift_narrow.asem"),
        ),
        (
            "neon_polynomial_byte.asem",
            include_str!("../../architectura/semantics/arm64/neon_polynomial_byte.asem"),
        ),
        (
            "limited_order_memory.asem",
            include_str!("../../architectura/semantics/arm64/limited_order_memory.asem"),
        ),
        (
            "ordered_memory.asem",
            include_str!("../../architectura/semantics/arm64/ordered_memory.asem"),
        ),
        (
            "rcpc_memory.asem",
            include_str!("../../architectura/semantics/arm64/rcpc_memory.asem"),
        ),
        (
            "fp_multiply_negate.asem",
            include_str!("../../architectura/semantics/arm64/fp_multiply_negate.asem"),
        ),
        (
            "neon_absolute_difference.asem",
            include_str!("../../architectura/semantics/arm64/neon_absolute_difference.asem"),
        ),
        (
            "neon_halving.asem",
            include_str!("../../architectura/semantics/arm64/neon_halving.asem"),
        ),
        (
            "neon_long_shift.asem",
            include_str!("../../architectura/semantics/arm64/neon_long_shift.asem"),
        ),
        (
            "neon_unary_mixed_saturating.asem",
            include_str!("../../architectura/semantics/arm64/neon_unary_mixed_saturating.asem"),
        ),
        (
            "neon_adjusted_shift.asem",
            include_str!("../../architectura/semantics/arm64/neon_adjusted_shift.asem"),
        ),
        (
            "neon_saturating_shift_narrow.asem",
            include_str!("../../architectura/semantics/arm64/neon_saturating_shift_narrow.asem"),
        ),
        (
            "crc_and_flags.asem",
            include_str!("../../architectura/semantics/arm64/crc_and_flags.asem"),
        ),
        (
            "neon_integer_estimate.asem",
            include_str!("../../architectura/semantics/arm64/neon_integer_estimate.asem"),
        ),
        (
            "fp_convert.asem",
            include_str!("../../architectura/semantics/arm64/fp_convert.asem"),
        ),
        (
            "unprivileged_memory.asem",
            include_str!("../../architectura/semantics/arm64/unprivileged_memory.asem"),
        ),
    ];
    let mut authored = std::collections::BTreeMap::new();
    for (name, source) in sources {
        // The VM public entry point consumes static micro-op references. Keep
        // the compiled units for this test's lifetime (no product leak).
        let unit: &'static architectura_lang::CompiledUnit = Box::leak(Box::new(
            architectura_lang::compile_with_loader(
                name,
                source,
                &architectura_lang::RegisterEnv::new(),
                &architectura_lang::FileLoader::new(
                    name,
                    &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                        .join("../architectura/semantics/arm64")
                        .join(name),
                ),
            )
            .unwrap_or_else(|errors| panic!("{}", errors.render())),
        ));
        for program in &unit.programs {
            authored.insert(program.route.as_str(), program.program.as_program());
        }
    }
    let mut tested = std::collections::BTreeMap::<String, usize>::new();
    for form in decode::decoder_form_catalog().unwrap() {
        // These sources describe base and fixed-width AdvSIMD forms. Shared
        // scalable spellings have separate source, state and value oracles.
        if form.encoding.starts_with("Sve") || form.encoding.starts_with("Sme") {
            continue;
        }
        if form.unsupported_reason.is_some() {
            continue;
        }
        // Forms the scalable router owns (e.g. `LDR ZT0`) never reach the
        // base route table. A fixed-width AdvSIMD form also reaches the
        // scalable router, but only as its base route wrapped in the
        // V-over-Z write hook (`neon_vector_state.asem`, gated by its own
        // tests); the base route itself is what these sources author.
        if architectura::arm64::scalable::program_for(form.insn.instruction()).is_some()
            && architectura::arm64::vector_state::program_for_native(form.insn.instruction())
                .is_none()
        {
            continue;
        }
        let Some(source_program) = authored.get(form.mnemonic.as_str()) else {
            continue;
        };
        let entry = &ARM64_SEMANTICS
            [usize::from(decode::sem_index(form.insn.instruction()).unwrap().get())];
        let live = programs::program_for(entry.mnemonic).unwrap();
        let controls: &[u64] = if matches!(entry.mnemonic, "FCVTXN" | "FCVTXN2") {
            &[
                0,
                2,
                4,
                6,
                1 << 22,
                (1 << 22) | 4,
                2 << 22,
                (2 << 22) | 4,
                3 << 22,
                (3 << 22) | 4,
            ]
        } else if entry.mnemonic == "FNMUL" {
            &[0, 2, 4, 6]
        } else if matches!(
            entry.mnemonic,
            "CFINV" | "AXFLAG" | "XAFLAG" | "RMIF" | "SETF8" | "SETF16"
        ) {
            &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        } else if matches!(
            entry.mnemonic,
            "SQABS"
                | "SQNEG"
                | "SUQADD"
                | "USQADD"
                | "SRSHL"
                | "URSHL"
                | "SQSHL"
                | "UQSHL"
                | "SQRSHL"
                | "UQRSHL"
                | "SQSHLU"
                | "SQSHRN"
                | "SQSHRN2"
                | "UQSHRN"
                | "UQSHRN2"
                | "SQRSHRN"
                | "SQRSHRN2"
                | "UQRSHRN"
                | "UQRSHRN2"
                | "SQSHRUN"
                | "SQSHRUN2"
                | "SQRSHRUN"
                | "SQRSHRUN2"
                | "URECPE"
                | "URSQRTE"
        ) {
            // Exercise both initial QC states in the shared execution fixture.
            &[0, 1]
        } else {
            &[0]
        };
        for &control in controls {
            let expected = execute(live, &form.insn, entry, control);
            let actual = execute(source_program, &form.insn, entry, control);
            assert_eq!(
                actual.outcome.state_delta, expected.outcome.state_delta,
                "{} {}",
                form.mnemonic, form.encoding
            );
            assert_eq!(
                actual.outcome.stats.memory_reads,
                expected.outcome.stats.memory_reads
            );
            assert_eq!(
                actual.outcome.stats.memory_writes,
                expected.outcome.stats.memory_writes
            );
        }
        *tested.entry(form.mnemonic.clone()).or_default() += 1;
    }
    let untested: Vec<&str> = authored
        .keys()
        .copied()
        .filter(|route| !tested.contains_key(*route))
        .collect();
    assert!(
        untested.is_empty(),
        "every authored route needs admitted real-form evidence: {untested:?}"
    );
}
