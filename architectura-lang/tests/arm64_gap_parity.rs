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
    AddrSpace, BinaryMode, ChoiceContext, ChoiceSpec, InsnView, MemoryAccessRequest, NoState,
    RegisterDesc, RegisterWritePolicy, SemEntry, SemProgram,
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
    fn preflight_guest_atomicity(
        &self,
        policy: architectura_core::GuestAtomicityPolicy,
    ) -> Result<(), EnvironmentError> {
        self.0.preflight_guest_atomicity(policy)
    }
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
    fn opaque_effect_bound(
        &self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Option<usize>, EnvironmentError> {
        self.0.opaque_effect_bound(invocation)
    }
    fn opaque_memory_trace_bound(&self, invocation: OpaqueInvocation<'_>) -> Option<usize> {
        self.0.opaque_memory_trace_bound(invocation)
    }
    fn invoke_opaque_observed(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<architectura::reference::ObservedOpaqueResult, EnvironmentError> {
        self.0.invoke_opaque_observed(invocation)
    }
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        self.0.invoke_opaque(invocation)
    }
}
impl FloatingPointEnvironment for GapEnvironment {
    fn begin_fp_instruction(&mut self) {
        self.0.begin_fp_instruction();
    }
    fn evaluate_fp_with_status(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<(BitVector, u32), EnvironmentError> {
        self.0.evaluate_fp_with_status(request)
    }
    fn evaluate_fp(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.0.evaluate_fp(request)
    }
}

fn fixture(insn: &dyn InsnView, fpcr: u64) -> ConcreteEnvironment {
    use architectura::arm64::{
        guest::{Bindings, FEATURE_NAMES},
        pair_memory::{PairMemoryPolicy, ScaGranule},
    };
    let lrcpc3 = FEATURE_NAMES
        .iter()
        .position(|&name| name == "LRCPC3")
        .unwrap();
    let mut environment = ConcreteEnvironment::new()
        .with_sequential_atomic_accesses()
        .with_arm64_bindings(Bindings::configured(128, 128, 1 << lrcpc3, 4, None).unwrap())
        .with_arm64_pair_memory(PairMemoryPolicy {
            granule: ScaGranule::Unbounded,
            non_aligned_access: true,
            ..PairMemoryPolicy::FLAT_BASELINE
        });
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
    environment
}

fn execute(
    program: &SemProgram,
    insn: &dyn InsnView,
    entry: &SemEntry,
    fpcr: u64,
) -> ReferenceExecution {
    run(fixture(insn, fpcr), program, insn, entry)
}

fn run(
    environment: ConcreteEnvironment,
    program: &SemProgram,
    insn: &dyn InsnView,
    entry: &SemEntry,
) -> ReferenceExecution {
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

// The lifter selects Apple APFLG routes from decoder state, not from the
// mnemonic. Decode the real word with every manifest feature enabled and
// compare the live lift.
fn check_lifted_route(
    program: &SemProgram,
    word: u32,
    fpcr: u64,
    registers: &[(RegisterDesc, u64)],
) {
    use architectura::arm64;
    use architectura::reference::ReferenceEmitter;
    use architectura_core::{
        DecodeContext, DecodeFeature, Decoder, EnabledFeatures, LiftCtx, NoDecodeState,
        ResourceLimits,
    };

    let limits = ResourceLimits::STANDARD;
    let features = EnabledFeatures::try_from_iter(
        (0..ARM64_MANIFEST.extensions.len()).map(|n| DecodeFeature(n as u16)),
        &limits,
    )
    .unwrap();
    let context =
        DecodeContext::for_manifest(&ARM64_MANIFEST, A64, features, NoDecodeState, &limits)
            .unwrap();
    let insn = decode::Farm64Decoder
        .decode(&word.to_le_bytes(), 0x1000, &context)
        .unwrap()
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(decode::sem_index(insn.instruction()).unwrap().get())];
    let environment = || {
        let mut environment = fixture(&insn, fpcr);
        for &(register, value) in registers {
            environment
                .set_register(register, BitVector::from_u64(value, register.bits).unwrap())
                .unwrap();
        }
        environment
    };
    let mut live_env = GapEnvironment(environment());
    let mut emitter = ReferenceEmitter::new(&mut live_env, ReferenceEmitterConfig::default());
    let control = arm64::lift_checked(
        &mut LiftCtx {
            emitter: &mut emitter,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: profile_of(A64).unwrap(),
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        },
        &insn,
        entry,
    );
    let live = emitter.finish_vm(control);
    assert!(
        matches!(live.completion, Ok(ReferenceCompletion::Control(_))),
        "{word:08x} live lift failed: {:?}",
        live.completion
    );
    let compiled = run(environment(), program, &insn, entry);
    assert_eq!(
        compiled.outcome, live.outcome,
        "{word:08x} fpcr={fpcr:x} {registers:?}"
    );
}

// MRS and MSR select these two programs by the encoded system register.
// The mnemonic catalog's representative need not name a limited-order register.
fn check_lor_program(program: &SemProgram, read: bool) {
    use architectura::arm64::{
        self,
        limited_order::{AccessControls, DescriptorPriority, RegionBank, Register, RegisterAccess},
    };
    use architectura::reference::{
        aarch64_guest::{LimitedOrderPolicy, State},
        ReferenceEmitter,
    };
    use architectura_core::{
        DecodeContext, DecodeFeature, DecodedImmediate, Decoder, EnabledFeatures, LiftCtx,
        NoDecodeState, OperandView, ResourceLimits, ValidatedInsn,
    };

    let limits = ResourceLimits::STANDARD;
    let features = EnabledFeatures::try_from_iter(
        (0..ARM64_MANIFEST.extensions.len()).map(|n| DecodeFeature(n as u16)),
        &limits,
    )
    .unwrap();
    let context =
        DecodeContext::for_manifest(&ARM64_MANIFEST, A64, features, NoDecodeState, &limits)
            .unwrap();
    let register = if read {
        Register::Lorid
    } else {
        Register::Lorc
    };
    let word = RegisterAccess {
        register,
        read,
        rt: 7,
    }
    .word();
    let insn = decode::Farm64Decoder
        .decode(&word.to_le_bytes(), 0x1000, &context)
        .unwrap()
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(decode::sem_index(insn.instruction()).unwrap().get())];
    let profile = profile_of(A64).unwrap();
    let mut operands = ValidatedInsn::new(&ARM64_MANIFEST, A64, &profile, &insn, &limits).unwrap();
    operands
        .append_program_operands(
            &ARM64_MANIFEST,
            &profile,
            &[OperandView::Immediate(
                DecodedImmediate::try_from_u64(u64::from(word), 32).unwrap(),
            )],
            &limits,
        )
        .unwrap();
    let guest = || {
        let mut state = State::default();
        state.limited_order = Some(LimitedOrderPolicy {
            regions: RegionBank::from_lorid(0x30003, 48, DescriptorPriority::LowestIndex).unwrap(),
            access: AccessControls {
                implemented: true,
                current_el: 1,
                ..AccessControls::default()
            },
        });
        let mut env = ConcreteEnvironment::new().with_arm64_services(state);
        env.set_register(regmap::gpr(7, 64), BitVector::from_u64(1, 64).unwrap())
            .unwrap();
        env
    };
    let mut live_env = guest();
    let mut emitter = ReferenceEmitter::new(&mut live_env, ReferenceEmitterConfig::default());
    let control = arm64::lift_checked(
        &mut LiftCtx {
            emitter: &mut emitter,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile,
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        },
        &insn,
        entry,
    );
    let live = emitter.finish_vm(control);
    let mut env = guest();
    let compiled = execute_sem_program(
        &mut env,
        ReferenceEmitterConfig::default(),
        ReferenceProgramInput {
            program,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile,
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
            insn: &operands,
            entry,
        },
    );
    assert!(
        matches!(live.completion, Ok(ReferenceCompletion::Control(_))),
        "{:?}",
        live.completion
    );
    assert!(
        matches!(compiled.completion, Ok(ReferenceCompletion::Control(_))),
        "{:?}",
        compiled.completion
    );
    assert_eq!(compiled.outcome, live.outcome);
    assert_eq!(
        env.arm64_limited_order_regions().unwrap().read(register),
        live_env
            .arm64_limited_order_regions()
            .unwrap()
            .read(register)
    );
    if read {
        assert_eq!(env.register(regmap::gpr(7, 64)).unwrap().low_u64(), 0x30003);
    } else {
        assert_eq!(
            env.arm64_limited_order_regions()
                .unwrap()
                .read(Register::Lorc),
            1
        );
    }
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
    for (route, read) in [("MRS.lor", true), ("MSR.lor", false)] {
        check_lor_program(authored.get(route).unwrap(), read);
        tested.insert(route.to_owned(), 1);
    }
    for form in decode::decoder_form_catalog().unwrap() {
        if form.unsupported_reason.is_some() {
            continue;
        }
        // FEAT_FPRCVT forms route by encoding. Compare the base route, as the
        // loop above does; the V-over-Z write hook has its own tests.
        let route = format!("{}.fprcvt", form.mnemonic);
        if form.encoding.ends_with("Fprcvt")
            && let Some(program) = authored.get(route.as_str())
        {
            let entry = &ARM64_SEMANTICS
                [usize::from(decode::sem_index(form.insn.instruction()).unwrap().get())];
            let live = architectura::arm64::scalable::program_for_view(&form.insn, false).unwrap();
            for fpcr in [0, 2, 4, 6, 1 << 22, (2 << 22) | 4, 3 << 22] {
                let expected = execute(live, &form.insn, entry, fpcr);
                let actual = execute(program, &form.insn, entry, fpcr);
                assert_eq!(
                    actual.outcome.state_delta, expected.outcome.state_delta,
                    "{} {} fpcr={fpcr:x}",
                    form.mnemonic, form.encoding
                );
            }
            *tested.entry(route).or_default() += 1;
        }
        let route = format!("{}.apple_apflg", form.mnemonic);
        if let Some(program) = authored.get(route.as_str()) {
            for enabled in [0, 1] {
                for nzcv in 0..16 {
                    check_lifted_route(
                        program,
                        form.representative_word,
                        nzcv,
                        &[
                            (regmap::REG_APPLE_APFLG_ENABLED, enabled),
                            (regmap::REG_APPLE_APFLG_FLAGS, 3),
                        ],
                    );
                }
            }
            *tested.entry(route).or_default() += 1;
        }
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
