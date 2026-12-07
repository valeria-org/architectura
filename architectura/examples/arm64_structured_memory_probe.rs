//! Report the checked-lift addresses, data, and writeback for AdvSIMD structures.
use architectura::arm64::decode::{sem_index, Farm64Decoder};
use architectura::arm64::{
    self, guest::Bindings, regmap, sve, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    aarch64_guest::MemoryPolicy, aarch64_memory::STRUCTURED_SIMD_ACCESS,
    ArchitecturallyVisibleState, BitVector, ChoiceEnvironment, ConcreteEnvironment,
    EnvironmentError, ExecutionEvent, FaultInjectingEnvironment, FloatingPointEnvironment,
    FloatingPointRequest, MemoryAccessFilter, MemoryAccessKind, MemoryEnvironment,
    MemoryStoreProgress, MemoryWriteFragment, NthMemoryFault, OpaqueEnvironment, OpaqueInvocation,
    OpaqueResult, ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig,
    ReferenceTraceEvent, RegisterEnvironment, StateDelta,
};
use architectura_core::{
    AddrSpace, ArchManifest, BinaryMode, ChoiceContext, ChoiceSpec, DecodeContext, DecodeFeature,
    Decoder, EnabledFeatures, FaultClass, FaultKind, FaultTrigger, InsnView, IrEmitter, LiftCtx,
    LiftError, MemoryAccessRequest, MemoryEndian, MemoryOrdering, NoDecodeState, NoState,
    RegisterDesc, RegisterWritePolicy, ResourceLimits, SemanticControl,
};
use std::io::{self, BufRead, Write};
use std::num::NonZeroUsize;

const BASE: u64 = 0x4000;
const PC: u64 = 0x1000;
const FAULT: FaultKind = FaultKind::new("probe.data.abort", FaultTrigger::Page, FaultClass::Fault);
const ACCESS: FaultKind = FaultKind::new(
    "probe.simd.access",
    FaultTrigger::Privileged,
    FaultClass::Fault,
);
const SIMD_ALLOWED: u8 = 1 << 2;

fn vector(reg: u32) -> RegisterDesc {
    RegisterDesc::physical(regmap::VEC_BASE + reg, regmap::ARCH, 128)
}

fn lift<E: IrEmitter>(
    decode: &DecodeContext<NoDecodeState>,
    manifest: &ArchManifest,
    word: u32,
    emitter: &mut E,
) -> Result<SemanticControl<E::Value>, LiftError> {
    let insn = Farm64Decoder
        .decode(&word.to_le_bytes(), PC, decode)
        .unwrap_or_else(|error| panic!("{word:08x}: {error}"))
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(insn.instruction()).unwrap().get())];
    arm64::lift_checked(
        &mut LiftCtx {
            emitter,
            arch: manifest,
            mode: A64,
            profile: arm64::profile_of(A64).unwrap(),
            insn_va: PC,
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        },
        &insn,
        entry,
    )
}

fn observe(
    decode: &DecodeContext<NoDecodeState>,
    output: &mut impl Write,
    word: u32,
    fault: usize,
    initial_offset: u8,
) -> io::Result<()> {
    let rn = word >> 5 & 31;
    let base_reg = regmap::gpr(rn, 64);
    let mut image = ConcreteEnvironment::new()
        .with_arm64_bindings(Bindings::configured(128, 128, 0, SIMD_ALLOWED, None).unwrap());
    for r in 0..31 {
        let value = BitVector::from_u64(73, 64).unwrap();
        image.set_register(regmap::gpr(r, 64), value).unwrap();
    }
    image
        .set_register(base_reg, BitVector::from_u64(BASE, 64).unwrap())
        .unwrap();
    for r in 0..32 {
        let bytes = (0..16).map(|i| (16 * r + i + 1) as u8).collect::<Vec<_>>();
        let low = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        let high = u64::from_le_bytes(bytes[8..].try_into().unwrap());
        image
            .set_register(vector(r), BitVector::from_limbs(128, &[low, high]).unwrap())
            .unwrap();
        let mut backing = [0; 32];
        backing[..2].copy_from_slice(&[low, high]);
        let storage = RegisterDesc::physical(regmap::VEC_BASE + r, regmap::ARCH, sve::MAX_VL_BITS);
        image
            .set_register(
                storage,
                BitVector::from_limbs(sve::MAX_VL_BITS, &backing).unwrap(),
            )
            .unwrap();
    }
    let initial = (0..64)
        .map(|i| 0x80 + initial_offset + i)
        .collect::<Vec<_>>();
    image
        .initialize_memory_bytes(
            AddrSpace::Data,
            &BitVector::from_u64(BASE, 64).unwrap(),
            &initial,
        )
        .unwrap();
    let injection = NthMemoryFault::new(
        NonZeroUsize::new(if fault == 0 { usize::MAX } else { fault }).unwrap(),
        MemoryAccessFilter::Any,
        FAULT,
    );
    let mut env = FaultInjectingEnvironment::new(image, injection);

    let mut emitter = ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
    let lifted = lift(decode, &ARM64_MANIFEST, word, &mut emitter);
    let run = emitter.finish_vm(lifted);
    let status = match run.completion {
        Ok(ReferenceCompletion::Control(_)) => "complete",
        Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind == FAULT => "fault",
        other => panic!("{word:08x}/{fault}: {other:?}"),
    };
    let writeback = env.read_register(base_reg).unwrap().low_u64() - BASE;
    write!(output, "{word:08x}\t{fault}\t{status}\t{writeback}")?;
    let location = run.trace.iter().find_map(|event| match event {
        ReferenceTraceEvent::MemoryFault { address, .. } => Some(address.low_u64() - BASE),
        _ => None,
    });
    write!(
        output,
        "\t{}",
        location.map_or("-".to_owned(), |offset| offset.to_string())
    )?;
    let mut access = Vec::new();
    for event in &run.outcome.events {
        let (kind, address, request, value) = match event {
            ExecutionEvent::MemoryLoad {
                address,
                request,
                value,
            } => ("L", address, request, value),
            ExecutionEvent::MemoryStore(delta) => {
                ("S", &delta.address, &delta.request, &delta.value)
            }
            _ => continue,
        };
        assert_eq!(request.ordering, MemoryOrdering::Unordered);
        access.push(format!(
            "{kind}:{}:{}:{:x}",
            address.low_u64() - BASE,
            request.data_width_bits,
            value.low_u64(),
        ));
    }
    write!(output, "\t{}\t", access.join(","))?;
    let first = word & 31;
    for ordinal in 0..4 {
        if ordinal != 0 {
            write!(output, ",")?;
        }
        let value = env.read_register(vector((first + ordinal) % 32)).unwrap();
        let limbs = value.limbs();
        write!(output, "{:016x}{:016x}", limbs[1], limbs[0])?;
    }
    match run.visible_state {
        ArchitecturallyVisibleState::Aarch64StructuredStoreFault {
            known_visible,
            base,
            request,
        } => {
            assert_eq!(known_visible, StateDelta::default());
            assert_eq!(base.low_u64(), BASE);
            let member = request.structured_store_member.unwrap();
            write!(
                output,
                "\t{}:{}:{}",
                member.index, member.count, request.data_width_bits
            )?;
        }
        ArchitecturallyVisibleState::Aarch64StructuredLoadFault {
            known_visible,
            destinations,
        } => {
            assert_eq!(known_visible, StateDelta::default());
            write!(output, "\t")?;
            for (index, register) in destinations.registers().enumerate() {
                if index > 0 {
                    write!(output, ",")?;
                }
                assert_eq!(register, vector(register.id.cid - regmap::VEC_BASE));
                write!(output, "{}", register.id.cid - regmap::VEC_BASE)?;
            }
        }
        _ => write!(output, "\t-")?,
    }
    writeln!(output)
}

fn fault_cfg(
    decode: &DecodeContext<NoDecodeState>,
    manifest: &ArchManifest,
    word: u32,
    is_memory: impl Fn(&architectura::ir::Node) -> bool,
) -> (architectura::ir::Function, Vec<architectura::ir::EventSite>) {
    use architectura::ir::{
        BasicBlock, BlockId, EventSite, ExceptionalEdge, Function, RtlEmitter, Terminator,
    };

    let mut emitter = RtlEmitter::new();
    let control = lift(decode, manifest, word, &mut emitter).unwrap();
    let fragment = emitter.finish(control);
    let sites: Vec<_> = fragment
        .nodes_with_ids()
        .filter_map(|(event, node)| {
            is_memory(node).then_some(EventSite {
                block: BlockId(0),
                fragment: 0,
                event,
            })
        })
        .collect();
    let mut entry = BasicBlock::new(BlockId(0), PC);
    entry.fragments.push(fragment);
    entry.terminator = Terminator::Return { target: None };
    entry.exceptional_edges.extend(
        sites
            .iter()
            .copied()
            .map(|site| ExceptionalEdge::unresolved(site, BlockId(1))),
    );
    let mut unwind = BasicBlock::new(BlockId(1), PC + 0x1000);
    unwind.terminator = Terminator::Return { target: None };
    let mut function = Function::new(BlockId(0));
    function.insert_block(entry);
    function.insert_block(unwind);
    function.mark_complete().unwrap();
    (function, sites)
}

fn check_fault_cfg(decode: &DecodeContext<NoDecodeState>) {
    use architectura::ir::{
        BlockId, ConservativeMemorySsa, ExceptionalMemorySsaState, MemoryClassId, MemoryTokenSite,
        Node, ReplayCapability,
    };

    // ST4 {V0.D, V1.D, V2.D, V3.D}[1], [X2], #32.
    let (function, sites) = fault_cfg(decode, &ARM64_MANIFEST, 0x4dbfa440, |node| {
        matches!(node, Node::Store { .. })
    });
    assert_eq!(sites.len(), 4);
    assert!(function
        .replay_requirements()
        .contains(ReplayCapability::UnknownNonFaultingMemoryExceptionalState));
    let exceptional = function.exceptional_memory_states().unwrap();
    let ssa = ConservativeMemorySsa::build(&function).unwrap();
    for fault in &sites {
        let state = &exceptional[fault];
        assert!(state.known_visible.is_empty() && state.optionally_visible.is_empty());
        assert_eq!(
            state
                .unknown_if_nonfaulting
                .iter()
                .map(|effect| effect.site)
                .collect::<Vec<_>>(),
            sites
        );
        let ExceptionalMemorySsaState::UnknownIfNonFaulting {
            checkpoint,
            candidates,
            successor,
        } = &ssa.exceptional_state[fault]
        else {
            panic!("faulting store must retain the conditional UNKNOWN relation");
        };
        assert_eq!(
            candidates
                .iter()
                .map(|effect| effect.site)
                .collect::<Vec<_>>(),
            sites
        );
        assert_eq!(checkpoint, &ssa.entry_state[&BlockId(0)]);
        let token = successor[&MemoryClassId::WHOLE_SPACE];
        assert!(matches!(
            ssa.values[token.0 as usize],
            MemoryTokenSite::UnknownIfNonFaulting { site, class: MemoryClassId::WHOLE_SPACE }
                if site == *fault
        ));
        assert!(sites
            .iter()
            .all(|effect| ssa.writes[effect][&MemoryClassId::WHOLE_SPACE] != token));
    }
    println!(
        "{} exceptional CFG edges retain all {} candidate stores",
        sites.len(),
        sites.len()
    );
}

fn check_load_fault_cfg(
    decode: &DecodeContext<NoDecodeState>,
    _proof_path: Option<&std::path::Path>,
    _validation_path: Option<&std::path::Path>,
    _known_bits_path: Option<&std::path::Path>,
) {
    use architectura::ir::{
        register_view, BlockId, Node, RegisterSsa, ReplayCapability, SsaDefSite, SsaIncoming,
    };

    // LD4 {V31.D, V0.D, V1.D, V2.D}[1], [X2], #32.
    let word = 0x4dffa45f;
    let (function, sites) = fault_cfg(decode, &ARM64_MANIFEST, word, |node| {
        matches!(node, Node::Load { .. })
    });
    assert_eq!(sites.len(), 4);
    assert!(function
        .replay_requirements()
        .contains(ReplayCapability::UnknownRegisterExceptionalState));
    let file = &ARM64_MANIFEST.register_file;
    let base = register_view(regmap::gpr(2, 64), file).parent;
    let destinations = [31, 0, 1, 2].map(|reg| register_view(vector(reg), file).parent);
    let state = RegisterSsa::build(&function, &ARM64_MANIFEST).unwrap();
    assert_eq!(
        state.entry_state[&BlockId(0)][&base],
        state.entry_state[&BlockId(1)][&base]
    );
    assert_ne!(
        state.entry_state[&BlockId(0)][&base],
        state.exit_state[&BlockId(0)][&base]
    );
    let phis = &state.phis[&BlockId(1)];
    assert_eq!(phis.len(), destinations.len());
    for phi in phis {
        assert!(destinations.contains(&phi.reg));
        assert_eq!(phi.inputs.len(), sites.len());
        for (incoming, value) in &phi.inputs {
            let SsaIncoming::Edge(edge) = incoming else {
                panic!("expected exceptional edge")
            };
            assert_eq!(
                state.values[value.0 as usize].site,
                SsaDefSite::PreciseLoadFault(edge.site.unwrap())
            );
        }
    }

    #[cfg(feature = "symex")]
    {
        use architectura::ir::UnknownReason;
        use architectura::symex::{build_symbolic_program, FreshReason, SymbolicBlockId};
        let mut program = build_symbolic_program(&function, &ARM64_MANIFEST).unwrap();
        let entry = &program.blocks()[&SymbolicBlockId::Block(BlockId(0))];
        let routes: Vec<_> = entry.exceptional.values().flatten().collect();
        assert_eq!(routes.len(), sites.len());
        for route in routes {
            assert_eq!(
                route
                    .arguments
                    .assignments
                    .iter()
                    .filter(|assignment| destinations.contains(&assignment.reg))
                    .count(),
                destinations.len(),
            );
            for assignment in &route.arguments.assignments {
                if destinations.contains(&assignment.reg) {
                    assert!(entry.fresh_values.iter().any(|value| {
                        value.value == assignment.argument
                            && value.reason
                                == FreshReason::RegisterUnknown(UnknownReason::PreciseLoadFault {
                                    site: route.edge.site,
                                })
                    }));
                } else {
                    let parameter = entry
                        .parameters
                        .iter()
                        .find(|parameter| parameter.reg == assignment.reg)
                        .unwrap();
                    assert_eq!(assignment.argument, parameter.value);
                }
            }
        }
        observe_symbolic_load_faults(
            &mut program,
            &sites,
            base,
            &destinations,
            _proof_path,
            _validation_path,
            _known_bits_path,
        );
    }
    println!("All four load fault edges retain X2 and define fresh V31, V0, V1 and V2 values");
}

#[cfg(feature = "symex")]
fn observe_symbolic_load_faults(
    program: &mut architectura::symex::SymbolicProgram,
    sites: &[architectura::ir::EventSite],
    base: architectura::ir::ParentReg,
    destinations: &[architectura::ir::ParentReg],
    _proof_path: Option<&std::path::Path>,
    _validation_path: Option<&std::path::Path>,
    _known_bits_path: Option<&std::path::Path>,
) {
    use architectura::symex::{
        execute_with_context, EffectDecision, EffectPolicy, ExceptionalTransition, ExecutionConfig,
        ExecutionContext, ExprArena, ExprId, ExprView, IntrinsicCall, IntrinsicDecision,
        IntrinsicPolicy, MemoryLoad, MemoryLoadDecision, MemoryPolicy, MemoryStore,
        MemoryStoreDecision, PathExit, PolicyError, SymbolicStateDelta, UnsupportedCallPolicy,
    };

    struct FaultAt(usize);
    impl MemoryPolicy for FaultAt {
        type State = usize;
        fn initial_state(&self) -> Self::State {
            0
        }
        fn load(
            &self,
            arena: &mut ExprArena,
            prior: &mut usize,
            load: MemoryLoad<'_>,
        ) -> Result<MemoryLoadDecision, PolicyError> {
            assert!(load.request.aarch64_structured_load_destinations.is_some());
            if *prior == self.0 {
                return Ok(MemoryLoadDecision::Fault { kind: Some(FAULT) });
            }
            *prior += 1;
            Ok(MemoryLoadDecision::Value(
                arena.constant(&[0x5a], load.request.data_width_bits)?,
            ))
        }
        fn store(
            &self,
            _arena: &mut ExprArena,
            _state: &mut usize,
            _store: MemoryStore<'_>,
        ) -> Result<MemoryStoreDecision, PolicyError> {
            unreachable!("load probe")
        }
    }

    struct Transfer(ExprId);
    impl IntrinsicPolicy<FaultAt> for Transfer {
        type State = ();
        fn initial_state(&self) -> Self::State {}
        fn invoke(
            &self,
            _memory: &FaultAt,
            arena: &mut ExprArena,
            memory_state: &mut usize,
            _state: &mut Self::State,
            call: IntrinsicCall<'_>,
        ) -> Result<IntrinsicDecision, PolicyError> {
            let values = match call.descriptor.identity.name.as_str() {
                STRUCTURED_SIMD_ACCESS => {
                    assert_eq!(*memory_state, 0);
                    assert_eq!(arena.constant_u64(call.arguments[0])?, Some(0));
                    Vec::new()
                }
                "aarch64.simd.write_extent" => {
                    assert_eq!(*memory_state, 0);
                    vec![self.0]
                }
                "aarch64.simd.structure.postindex_address" => {
                    assert_eq!(*memory_state, 4);
                    let [base, offset] = call.arguments else {
                        panic!("expected base and offset for the post-index calculation");
                    };
                    assert_eq!(arena.constant_u64(*offset)?, Some(32));
                    // This proof uses ordinary wrapping address arithmetic with CPA disabled.
                    vec![arena.binary(architectura_core::BinOp::Add, *base, *offset)?]
                }
                name => panic!("unexpected intrinsic {name}"),
            };
            Ok(IntrinsicDecision::Results(values))
        }
    }

    impl EffectPolicy<FaultAt> for Transfer {
        type State = ();
        fn initial_state(&self) -> Self::State {}
        fn exceptional_transition(
            &self,
            _memory: &FaultAt,
            _arena: &mut ExprArena,
            _memory_state: &mut usize,
            _state: &mut Self::State,
            transition: ExceptionalTransition<'_>,
        ) -> Result<EffectDecision, PolicyError> {
            assert!(transition.memory.known_visible.is_empty());
            Ok(EffectDecision::Applied)
        }
    }

    let active_vl = program.arena_mut().named_symbol("active_vl", 16).unwrap();
    for (index, site) in sites.iter().enumerate() {
        let context = ExecutionContext::new(
            ExecutionConfig::default(),
            FaultAt(index),
            Transfer(active_vl),
            UnsupportedCallPolicy,
            Transfer(active_vl),
        );
        let report = execute_with_context(program, &context, &Default::default());
        let [path] = report.paths.as_slice() else {
            panic!("expected exactly one path")
        };
        assert!(
            matches!(path.exit, PathExit::Return { target: None }),
            "{path:?}"
        );
        assert_eq!(path.exceptional[0].edge.site, *site);
        let SymbolicStateDelta::Complete { registers } = &path.state_delta else {
            panic!("exception handler must return a complete output state");
        };
        assert!(!registers.contains_key(&base));
        assert_eq!(registers.len(), destinations.len());
        for reg in destinations {
            let delta = &registers[reg];
            assert_ne!(delta.before, delta.after);
            assert_eq!(program.arena().bits(delta.after.unwrap()).unwrap(), 2048);
            assert!(matches!(
                program.arena().view(delta.after.unwrap()),
                Ok(ExprView::Symbol(_))
            ));
        }
    }

    // On ordinary retirement, the low lane is preserved, the loaded high
    // lane is replaced, and the rest of the active extent vanishes.
    // The single instruction-scoped choice controls every inactive limb.
    let execution = ExecutionConfig::default();
    let context = ExecutionContext::new(
        execution,
        FaultAt(usize::MAX),
        Transfer(active_vl),
        UnsupportedCallPolicy,
        Transfer(active_vl),
    );
    let choice_index = program.arena().choice_count();
    let report = execute_with_context(program, &context, &Default::default());
    let [path] = report.paths.as_slice() else {
        panic!("expected exactly one path");
    };
    assert!(
        matches!(path.exit, PathExit::Return { target: None }),
        "{path:?}"
    );
    assert!(path.exceptional.is_empty());
    let SymbolicStateDelta::Complete { registers } = &path.state_delta else {
        panic!("load must return a complete output state");
    };
    assert_eq!(program.arena().choice_count(), choice_index + 1);
    let arena = program.arena_mut();
    let zero_upper = arena
        .choice_expr(architectura_core::ChoiceId(choice_index as u32))
        .unwrap();
    let original = std::array::from_fn::<_, 32, _>(|index| 0xfedc_ba98_7654_0000 | index as u64);
    let initial = arena.constant(&original, 2048).unwrap();
    for reg in destinations {
        let delta = &registers[reg];
        for extent in [128, 512, 2048] {
            let vl = arena.imm(extent, 16).unwrap();
            for zero in [false, true] {
                let condition = arena.imm(u64::from(zero), 1).unwrap();
                let result = arena
                    .substitute_pairs(
                        delta.after.unwrap(),
                        [
                            (delta.before.unwrap(), initial),
                            (zero_upper, condition),
                            (active_vl, vl),
                        ],
                    )
                    .unwrap();
                let mut expected = original;
                expected[1] = 0x5a;
                let zero_end = if zero { 32 } else { (extent / 64) as usize };
                expected[2..zero_end].fill(0);
                assert_eq!(
                    arena.constant_limbs(result).unwrap(),
                    Some(expected.as_slice())
                );
            }
        }
    }
    #[cfg(feature = "serde")]
    if let Some(output) = _known_bits_path {
        use architectura::symex::{ExprFactDb, ExprValueDefinedness};

        let db = ExprFactDb::default();
        let extent = arena.imm(512, 16).unwrap();
        let mut records = Vec::new();
        for (index, destination) in destinations.iter().enumerate() {
            let value = registers[destination].after.unwrap();
            let fixed_extent = arena
                .substitute_pairs(value, [(active_vl, extent)])
                .unwrap();
            let cases = [
                ("unconditional", db.known_bits(arena, value).unwrap()),
                (
                    "zero_upper",
                    db.known_bits_under(arena, value, zero_upper, true)
                        .unwrap()
                        .unwrap(),
                ),
                (
                    "keep_upper_at_512",
                    db.known_bits_under(arena, fixed_extent, zero_upper, false)
                        .unwrap()
                        .unwrap(),
                ),
            ];
            for (case, facts) in cases {
                assert_eq!(facts.width(), 2048);
                assert_eq!(facts.definedness, ExprValueDefinedness::AlwaysDefined);
                assert!(facts.contains_choice);
                records.push(serde_json::json!({
                    "register": index,
                    "case": case,
                    "known_zero": facts.known_zero_limbs(),
                    "known_one": facts.known_one_limbs(),
                }));
            }
        }
        std::fs::write(output, serde_json::to_vec(&records).unwrap()).unwrap();
    }
    #[cfg(feature = "serde")]
    if let Some(output) = _proof_path {
        use architectura::symex::{
            ProofObligationArtifact, ProofObligationBuilder, ProofObligationLimits, ProofOutputKind,
        };
        let limits = ProofObligationLimits::default();
        let mut builder = ProofObligationBuilder::from_program_path(program, path);
        let mut register_output = |name: String, term| {
            builder.output(ProofOutputKind::Named(name), term).unwrap();
            builder.definedness_of(term).unwrap();
        };
        register_output("zero_upper".into(), zero_upper);
        register_output("active_vl".into(), active_vl);
        register_output("base_before".into(), registers[&base].before.unwrap());
        register_output("base_after".into(), registers[&base].after.unwrap());
        for (index, destination) in destinations.iter().enumerate() {
            let delta = &registers[destination];
            register_output(format!("z{index}_before"), delta.before.unwrap());
            register_output(format!("z{index}_after"), delta.after.unwrap());
        }
        let proof = builder.build(&limits).unwrap();
        let artifact = ProofObligationArtifact::new(proof, &limits).unwrap();
        std::fs::write(output, artifact.to_json(&limits).unwrap()).unwrap();
    }
    #[cfg(feature = "serde")]
    if let Some(output) = _validation_path {
        use architectura::symex::{
            InstructionValidationArtifact, InstructionValidationIdentity,
            InstructionValidationLimits, InstructionValidationObligation,
        };
        let limits = InstructionValidationLimits::default();
        let identity = InstructionValidationIdentity::new(
            "architectura",
            "aarch64",
            "LD4",
            "full-z-register-lane-load",
        )
        .with_bytes(0x4dffa45fu32.to_le_bytes());
        let validation = InstructionValidationObligation::from_program_path(
            program, path, identity, execution, &limits,
        )
        .unwrap();
        let artifact = InstructionValidationArtifact::new(validation, &limits).unwrap();
        std::fs::write(output, artifact.to_json(&limits).unwrap()).unwrap();
    }
    println!("Symbolic LD4 replay verifies full Z storage for fault and ordinary retirement");
}

#[cfg(all(feature = "symex", feature = "serde"))]
fn check_wide_counterexample(
    validation: &std::path::Path,
    model: &std::path::Path,
) -> io::Result<()> {
    use architectura::symex::{
        ConcolicValue, ExpressionOperator, ExpressionOperatorCount,
        InstructionCounterexampleArtifact, InstructionCounterexampleError,
        InstructionCounterexampleLimits, InstructionCounterexampleModel,
        InstructionCounterexampleTermValue, InstructionValidationArtifact, ProofTermOp,
    };
    use architectura_core::BinOp;

    let limits = InstructionCounterexampleLimits::default();
    let validation = InstructionValidationArtifact::load_json(
        &std::fs::read_to_string(validation)?,
        &limits.validation,
    )
    .unwrap();
    let mut model: InstructionCounterexampleModel =
        serde_json::from_slice(&std::fs::read(model)?).unwrap();
    let artifact =
        InstructionCounterexampleArtifact::new(&validation, model.clone(), &limits).unwrap();
    let encoded = artifact.to_json(&validation, &limits).unwrap();
    let loaded =
        InstructionCounterexampleArtifact::load_json(&encoded, &validation, &limits).unwrap();
    let imported = loaded.import(&validation, &limits).unwrap();
    let ron = artifact.to_ron(&validation, &limits).unwrap();
    let loaded_ron =
        InstructionCounterexampleArtifact::load_ron(&ron, &validation, &limits).unwrap();
    assert_eq!(loaded_ron.import(&validation, &limits).unwrap(), imported);
    let [claim] = imported.claims.as_slice() else {
        panic!("expected a single Z3 claim");
    };
    assert_eq!(claim.actual.bits(), 2048);
    assert_eq!(claim.expected.bits(), 2048);
    assert_eq!(claim.actual.limbs()[..31], claim.expected.limbs()[..31]);
    assert_eq!(
        claim.actual.limbs()[31] ^ claim.expected.limbs()[31],
        1 << 63
    );

    let mut unsupported = validation.clone();
    let wide_operation = unsupported
        .payload
        .proof
        .terms
        .iter_mut()
        .find_map(|term| match &mut term.op {
            ProofTermOp::Binary {
                op: op @ BinOp::And,
                ..
            } if term.bits == 2048 => Some(op),
            _ => None,
        })
        .unwrap();
    *wide_operation = BinOp::Mul;

    // Keep the modified artifact canonical so that replay reaches the unsupported operator.
    let operators = &mut unsupported.payload.proof.statistics.operators;
    for row in operators.iter_mut() {
        if row.operator == ExpressionOperator::Binary(BinOp::And) {
            row.count -= 1;
        }
    }
    operators.retain(|row| row.count != 0);
    let multiply = ExpressionOperator::Binary(BinOp::Mul);
    if let Some(row) = operators.iter_mut().find(|row| row.operator == multiply) {
        row.count += 1;
    } else {
        operators.push(ExpressionOperatorCount {
            operator: multiply,
            count: 1,
        });
        operators.sort_by_key(|row| row.operator.stable_name());
    }
    let rejected = InstructionCounterexampleArtifact::new(&unsupported, model.clone(), &limits);
    assert!(
        matches!(
            &rejected,
            Err(InstructionCounterexampleError::Invalid { field: "model.terms", reason })
                if reason.contains("Mul does not support 2048 bits")
        ),
        "{rejected:?}"
    );

    let assignment = model
        .terms
        .iter_mut()
        .find(|value| value.term == claim.term)
        .unwrap();
    assignment.value = InstructionCounterexampleTermValue::Value(claim.expected.clone());
    assert!(matches!(
        InstructionCounterexampleArtifact::new(&validation, model.clone(), &limits),
        Err(InstructionCounterexampleError::Invalid { field: "model.terms", reason })
            if reason.contains("does not equal exact DAG evaluation")
    ));
    model
        .terms
        .iter_mut()
        .find(|value| value.term == claim.term)
        .unwrap()
        .value = InstructionCounterexampleTermValue::Value(
        ConcolicValue::try_new(512, claim.actual.limbs()).unwrap(),
    );
    assert!(matches!(
        InstructionCounterexampleArtifact::new(&validation, model, &limits),
        Err(InstructionCounterexampleError::Invalid { field: "model.terms", reason })
            if reason.contains("expected 2048")
    ));
    println!("Exact counterexample re-import retained bit 2047 and rejected corrupted or truncated assignments");
    Ok(())
}

#[cfg(feature = "symex")]
fn check_wide_register_algebra() {
    use architectura::symex::{
        ExprArena, ExprFactDb, ExprFactError, ExprFactResource, ExprValueDefinedness,
    };
    use architectura_core::{BinOp, CmpOp};

    let mut arena = ExprArena::default();
    let bits = 641;
    let value = arena.named_symbol("wide", bits).unwrap();
    let amount = arena.named_symbol("shift", bits).unwrap();
    let shifted = arena.binary(BinOp::LShr, value, amount).unwrap();
    let window = arena.trunc(shifted, 16).unwrap();
    let mut words = [u64::MAX; 11];
    words[10] = 0;
    words[8] = 0x45;
    let input = arena.constant(&words, bits).unwrap();
    let cross_limb = arena.imm(504, bits).unwrap();
    let window = arena
        .substitute_pairs(window, [(value, input), (amount, cross_limb)])
        .unwrap();
    assert_eq!(arena.constant_u64(window).unwrap(), Some(0x45ff));
    assert_eq!(
        ExprFactDb::default()
            .facts(&arena, window)
            .unwrap()
            .constant_limbs(),
        Some([0x45ff].as_slice())
    );

    let limit = arena.imm(u64::from(bits), bits).unwrap();
    let db = ExprFactDb::default();
    let shift_out_of_range = arena.compare(CmpOp::UGe, amount, limit).unwrap();
    let when_in_range = db
        .known_bits_under(&arena, shifted, shift_out_of_range, false)
        .unwrap()
        .unwrap();
    assert_eq!(
        when_in_range.definedness,
        ExprValueDefinedness::AlwaysDefined
    );
    let when_out_of_range = db
        .known_bits_under(&arena, shifted, shift_out_of_range, true)
        .unwrap()
        .unwrap();
    assert_eq!(
        when_out_of_range.definedness,
        ExprValueDefinedness::NeverDefined
    );
    assert!(when_out_of_range
        .known_zero_limbs()
        .iter()
        .all(|limb| *limb == 0));
    assert!(when_out_of_range
        .known_one_limbs()
        .iter()
        .all(|limb| *limb == 0));
    assert!(when_out_of_range.constant_limbs().is_none());
    assert_eq!(
        db.known_bits(&arena, shifted).unwrap().definedness,
        ExprValueDefinedness::MayBeInvalid
    );
    assert!(matches!(
        ExprFactDb::with_budgets(1, 100).known_bits(&arena, shifted),
        Err(ExprFactError::LimitExceeded {
            resource: ExprFactResource::Nodes,
            ..
        })
    ));
    let mut top = [0; 11];
    top[10] = 1;
    let top = arena.constant(&top, bits).unwrap();
    let with_top_bit = arena.binary(BinOp::Or, value, top).unwrap();
    let facts = db.known_bits(&arena, with_top_bit).unwrap();
    assert_eq!(facts.known_zero_limbs()[10], 0);
    assert_eq!(facts.known_one_limbs()[10], 1);
    let bad = arena
        .substitute_pairs(shifted, [(value, input), (amount, limit)])
        .unwrap();
    assert!(arena.may_be_invalid(bad).unwrap());
    assert_eq!(arena.constant_limbs(bad).unwrap(), None);
    let zero = arena.zero(bits).unwrap();
    let never = arena.zero(1).unwrap();
    let strict = arena.select(never, bad, zero).unwrap();
    assert!(arena.may_be_invalid(strict).unwrap());
    assert_eq!(arena.constant_limbs(strict).unwrap(), None);

    let one = arena.one(bits).unwrap();
    let sum = arena.binary(BinOp::Add, input, one).unwrap();
    assert_eq!(arena.constant_limbs(sum).unwrap().unwrap()[7..9], [0, 0x46]);
    let recovered = arena.binary(BinOp::Sub, sum, one).unwrap();
    let equal = arena.compare(CmpOp::Eq, input, recovered).unwrap();
    assert_eq!(arena.constant_u64(equal).unwrap(), Some(1));
    let mut top = [0; 11];
    top[10] = 1;
    let negative = arena.constant(&top, bits).unwrap();
    let signed = arena.compare(CmpOp::SLt, negative, zero).unwrap();
    let unsigned = arena.compare(CmpOp::UGt, negative, zero).unwrap();
    assert_eq!(arena.constant_u64(signed).unwrap(), Some(1));
    assert_eq!(arena.constant_u64(unsigned).unwrap(), Some(1));
}

struct PageCrossingStore {
    image: ConcreteEnvironment,
    commit_accessible_byte: bool,
}

impl RegisterEnvironment for PageCrossingStore {
    fn read_register(&mut self, register: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        self.image.read_register(register)
    }

    fn write_register(
        &mut self,
        register: RegisterDesc,
        value: &BitVector,
        policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.image.write_register(register, value, policy)
    }
}

impl MemoryEnvironment for PageCrossingStore {
    fn memory_store_progress_bound(
        &self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<u16>, EnvironmentError> {
        assert_eq!(address.low_u64(), BASE - 1);
        assert_eq!(request.data_width_bits, 16);
        assert_eq!(request.structured_store_member.unwrap().index, 0);
        assert_eq!(value.low_u64(), 0x3412);
        Ok(self.commit_accessible_byte.then_some(1))
    }

    fn load_memory(
        &mut self,
        _address: &BitVector,
        _request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        unreachable!("store probe")
    }

    fn store_memory(
        &mut self,
        _address: &BitVector,
        _value: &BitVector,
        _request: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        Err(EnvironmentError::architectural_memory_fault(
            FAULT,
            MemoryAccessKind::Store,
            1,
        ))
    }

    fn store_memory_progress(
        &mut self,
        address: &BitVector,
        _value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<MemoryStoreProgress, EnvironmentError> {
        let mut fragment = request.clone();
        fragment.data_width_bits = 8;
        fragment.structured_store_member = None;
        let previous =
            self.image
                .store_memory(address, &BitVector::from_u64(0x12, 8).unwrap(), &fragment)?;
        Ok(MemoryStoreProgress {
            writes: vec![MemoryWriteFragment {
                offset_bytes: 0,
                width_bits: 8,
                previous,
                aarch64_asimd_access: None,
            }],
            fault: Some(EnvironmentError::architectural_memory_fault(
                FAULT,
                MemoryAccessKind::Store,
                1,
            )),
        })
    }
}

impl ChoiceEnvironment for PageCrossingStore {
    fn choose(
        &mut self,
        _spec: ChoiceSpec,
        _context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        unreachable!("store probe")
    }
}

impl OpaqueEnvironment for PageCrossingStore {
    fn opaque_effect_bound(
        &self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Option<usize>, EnvironmentError> {
        self.image.opaque_effect_bound(invocation)
    }

    fn invoke_opaque_with_effects(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<OpaqueResult, EnvironmentError> {
        self.image.invoke_opaque_with_effects(invocation)
    }

    fn invoke_opaque(
        &mut self,
        _invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        unreachable!("store probe")
    }
}

impl FloatingPointEnvironment for PageCrossingStore {
    fn evaluate_fp(
        &mut self,
        _request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        unreachable!("store probe")
    }
}

fn check_faulting_element(decode: &DecodeContext<NoDecodeState>) {
    // ST3 {V0.8H, V1.8H, V2.8H}, [X2], #48.
    let word = 0x4c9f4440;
    let base = BitVector::from_u64(BASE - 1, 64).unwrap();
    let base_reg = regmap::gpr(2, 64);
    let mut image = ConcreteEnvironment::new()
        .with_arm64_bindings(Bindings::configured(128, 128, 0, SIMD_ALLOWED, None).unwrap());
    image.set_register(base_reg, base.clone()).unwrap();
    for r in 0..3 {
        let value = BitVector::from_u64(0x3412, 128).unwrap();
        image.set_register(vector(r), value).unwrap();
    }
    image
        .initialize_memory_bytes(AddrSpace::Data, &base, &[0x55])
        .unwrap();
    let mut outcomes = Vec::new();
    for commit_accessible_byte in [false, true] {
        let mut env = PageCrossingStore {
            image: image.clone(),
            commit_accessible_byte,
        };
        let mut emitter = ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
        let lifted = lift(decode, &ARM64_MANIFEST, word, &mut emitter);
        let run = emitter.finish_vm(lifted);
        assert!(matches!(
            run.completion,
            Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind == FAULT
        ));
        let expected = if commit_accessible_byte { 0x12 } else { 0x55 };
        assert_eq!(
            env.image.memory_byte(AddrSpace::Data, &base),
            Some(expected)
        );
        assert_eq!(env.image.register(base_reg), Some(&base));
        assert_eq!(
            run.outcome.state_delta.memory.len(),
            usize::from(commit_accessible_byte)
        );
        if commit_accessible_byte {
            let (request, writes, completed) = run
                .outcome
                .events
                .iter()
                .find_map(|event| match event {
                    ExecutionEvent::MemoryStoreProgress {
                        request,
                        writes,
                        completed,
                        ..
                    } => Some((request, writes, completed)),
                    _ => None,
                })
                .unwrap();
            assert!(!completed);
            assert_eq!(request.structured_store_member.unwrap().count, 24);
            assert_eq!(writes[0].request.data_width_bits, 8);
            assert!(writes[0].request.structured_store_member.is_none());
            assert_eq!(writes[0].value.low_u64(), u64::from(expected));
        }
        assert!(
            matches!(&run.visible_state, ArchitecturallyVisibleState::Aarch64StructuredStoreFault {
            base: fault_base, request, ..
        } if fault_base == &base && request.structured_store_member.unwrap().index == 0)
        );
        outcomes.push(run.visible_state);
    }
    assert_eq!(outcomes[0], outcomes[1]);
    println!("Both page-crossing store profiles use the same architectural fault relation");
}

fn observe_access(
    decode: &DecodeContext<NoDecodeState>,
    output: &mut impl Write,
    word: u32,
    flags: u8,
) -> io::Result<()> {
    let misaligned = flags & 4 != 0;
    let streaming = flags & 8 != 0;
    let uses_sp = word >> 5 & 31 == 31;
    let base = BASE + u64::from(misaligned);
    let base_reg = regmap::gpr(word >> 5 & 31, 64);
    let permissions =
        if flags & 1 == 0 { SIMD_ALLOWED } else { 0 } | if flags & 16 != 0 { 1 << 3 } else { 0 };
    let mut bindings = Bindings::configured(128, 128, 1 << 1, permissions, Some(ACCESS)).unwrap();
    // The native probe denies FP at EL3 through CPTR_EL3.TFP.
    bindings.simd_access_syndrome = Some(0x1fe0_0000);
    let mut image = ConcreteEnvironment::new()
        .with_arm64_bindings(bindings)
        .with_arm64_memory(MemoryPolicy {
            endian: MemoryEndian::Little,
            enforce_sp_alignment: flags & 2 != 0,
            enforce_zt_alignment: false,
            address_mask: u64::MAX,
            mops: None,
        })
        .unwrap();
    image
        .set_register(base_reg, BitVector::from_u64(base, 64).unwrap())
        .unwrap();
    image
        .set_register(regmap::gpr(3, 64), BitVector::from_u64(73, 64).unwrap())
        .unwrap();
    image
        .set_register(
            regmap::REG_STREAMING,
            BitVector::from_u64(u64::from(streaming), 1).unwrap(),
        )
        .unwrap();
    for member in 0..4 {
        let r = (word + member) & 31;
        image
            .set_register(vector(r), BitVector::from_u64(0x5a, 128).unwrap())
            .unwrap();
        image
            .set_register(
                regmap::scalable_vector(r),
                BitVector::from_u64(0x5a, 2048).unwrap(),
            )
            .unwrap();
    }
    image
        .initialize_memory_bytes(
            AddrSpace::Data,
            &BitVector::from_u64(base, 64).unwrap(),
            &[0x88; 64],
        )
        .unwrap();
    let ordinal = if flags & 32 != 0 { 1 } else { usize::MAX };
    let injection = NthMemoryFault::new(
        NonZeroUsize::new(ordinal).unwrap(),
        MemoryAccessFilter::Any,
        FAULT,
    );
    let mut env = FaultInjectingEnvironment::new(image, injection);
    let mut emitter = ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
    let lifted = lift(decode, &ARM64_MANIFEST, word, &mut emitter);
    let run = emitter.finish_vm(lifted);
    assert!(
        matches!(run.outcome.events.first(), Some(ExecutionEvent::Opaque {
        descriptor, arguments, ..
    }) if descriptor.identity.name == STRUCTURED_SIMD_ACCESS && arguments[0].low_u64() == u64::from(uses_sp))
    );
    let (syndrome, data_abort) = match run.completion {
        Ok(ReferenceCompletion::Control(_)) => (0, false),
        Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind == FAULT => (0, true),
        Ok(ReferenceCompletion::ArchitecturalExit(exit)) => {
            assert_eq!(run.outcome.state_delta, StateDelta::default());
            assert_eq!(run.outcome.events.len(), 1);
            assert_eq!(
                run.visible_state,
                ArchitecturallyVisibleState::Exact(StateDelta::default())
            );
            let syndrome = run
                .trace
                .iter()
                .find_map(|event| match event {
                    ReferenceTraceEvent::FaultWithValue { kind, value } if *kind == exit.kind => {
                        assert_eq!(value.bits(), 32);
                        Some(value.low_u64())
                    }
                    _ => None,
                })
                .expect("probe guest provided an AArch64 syndrome");
            (syndrome, false)
        }
        other => panic!("{word:08x}, flags {flags}: {other:?}"),
    };
    let writeback = env.read_register(base_reg).unwrap().low_u64() - base;
    writeln!(
        output,
        "{word:08x} {flags} {syndrome:08x} {writeback} {}",
        u8::from(data_abort)
    )
}

fn observe_cpa(
    decode: &DecodeContext<NoDecodeState>,
    output: &mut impl Write,
    word: u32,
    base: u64,
    index: u64,
    flags: u8,
) -> io::Result<()> {
    use architectura::arm64::{
        unprivileged::{DirectPermissions, ExceptionLevel},
        CpaLevel, CpaPolicy,
    };
    use architectura::reference::{
        aarch64_asimd_access::{
            AsimdMemoryAccess, AsimdMemoryAttributes, AsimdMemoryMapping, AsimdMemoryPolicy,
            AsimdTagCheckMode, StreamingTagChecks,
        },
        aarch64_guest::State,
    };

    fn translate(access: AsimdMemoryAccess) -> Result<AsimdMemoryMapping, EnvironmentError> {
        // The probe's translation regime rejects CPA's mismatched high bits.
        if (access.logical_address >> 55 ^ access.logical_address >> 54) & 1 != 0 {
            return Err(EnvironmentError::architectural_memory_fault(
                FAULT,
                access.kind,
                1,
            ));
        }
        Ok(AsimdMemoryMapping {
            backing_address: BASE + (access.logical_address & 63),
            permissions: DirectPermissions {
                ap: 1,
                serves_el0: true,
                ..Default::default()
            }
            .data(),
            attributes: AsimdMemoryAttributes::Normal {
                tag_check: AsimdTagCheckMode::Ignore,
            },
        })
    }

    let cpa = CpaPolicy::from_sctlr2(CpaLevel::Cpa2, u64::from(flags & 1) << 9, false, false)
        .with_checked_address_increment(flags & 2 != 0);
    let mut services = State::default();
    services.cpa = Some(cpa);
    let mut env = ConcreteEnvironment::new()
        .with_arm64_bindings(Bindings::configured(128, 128, 0, SIMD_ALLOWED, None).unwrap())
        .with_arm64_services(services)
        .with_arm64_asimd_memory(AsimdMemoryPolicy {
            access_el: ExceptionLevel::El1,
            streaming_tag_checks: StreamingTagChecks::Check,
            translate,
        });
    let base_reg = regmap::gpr((word >> 5) & 31, 64);
    for (register, value) in [(base_reg, base), (regmap::gpr(2, 64), index)] {
        env.set_register(register, BitVector::from_u64(value, 64).unwrap())
            .unwrap();
    }
    for register in [0, 1, 31] {
        env.set_register(vector(register), BitVector::from_u64(0x5a, 128).unwrap())
            .unwrap();
        env.set_register(
            regmap::scalable_vector(register),
            BitVector::from_u64(0x5a, sve::MAX_VL_BITS).unwrap(),
        )
        .unwrap();
    }
    env.initialize_memory_bytes(
        AddrSpace::Data,
        &BitVector::from_u64(BASE, 64).unwrap(),
        &[0x5a; 72],
    )
    .unwrap();
    let mut emitter = ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
    let lifted = lift(decode, &ARM64_MANIFEST, word, &mut emitter);
    let report = emitter.finish_vm(lifted);
    let status = match report.completion {
        Ok(ReferenceCompletion::Control(_)) => 1,
        Ok(ReferenceCompletion::ArchitecturalExit(_)) => 0,
        other => panic!("{word:08x}, base {base:#x}, flags {flags}: {other:?}"),
    };
    let writeback = report
        .outcome
        .state_delta
        .registers
        .iter()
        .find(|write| write.register == base_reg)
        .map_or_else(
            || "-".to_owned(),
            |write| format!("{:016x}", write.value.low_u64()),
        );
    let mut accesses = Vec::new();
    let mut writeback_address = None;
    for event in &report.outcome.events {
        let (address, request) = match event {
            ExecutionEvent::MemoryLoad {
                address, request, ..
            } => (address, request),
            ExecutionEvent::MemoryStore(delta) => (&delta.address, &delta.request),
            ExecutionEvent::MemoryStoreProgress {
                address,
                request,
                completed: true,
                ..
            } => (address, request),
            ExecutionEvent::Opaque { descriptor, .. }
                if descriptor.identity.name == "aarch64.simd.structure.postindex_address" =>
            {
                assert!(status == 1 && writeback_address.is_none());
                writeback_address = Some(accesses.len());
                continue;
            }
            ExecutionEvent::RegisterWrite(write) if write.register == base_reg => {
                assert_eq!(writeback_address, Some(accesses.len()));
                continue;
            }
            _ => continue,
        };
        assert!(writeback_address.is_none());
        let offset = request
            .aarch64_asimd_access
            .unwrap()
            .structured_offset_bytes
            .unwrap();
        accesses.push(format!("{offset}:{:016x}:ok", address.low_u64()));
    }
    for event in &report.trace {
        if let ReferenceTraceEvent::MemoryFault {
            address, request, ..
        } = event
        {
            let offset = request
                .aarch64_asimd_access
                .unwrap()
                .structured_offset_bytes
                .unwrap();
            accesses.push(format!("{offset}:{:016x}:fault", address.low_u64()));
        }
    }
    writeln!(
        output,
        "{word:08x},{base:016x},{index:016x},{flags},{},{writeback},{}",
        status,
        accesses.join(";")
    )
}

fn main() -> io::Result<()> {
    let limits = ResourceLimits::STANDARD;
    let features = EnabledFeatures::try_from_iter(
        (0..ARM64_MANIFEST.extensions.len()).map(|i| DecodeFeature(i as u16)),
        &limits,
    )
    .unwrap();
    let decode =
        DecodeContext::for_manifest(&ARM64_MANIFEST, A64, features, NoDecodeState, &limits)
            .unwrap();
    let mode = std::env::args().nth(1);
    if mode.as_deref() == Some("--fault-cfg") {
        check_fault_cfg(&decode);
        check_load_fault_cfg(&decode, None, None, None);
        check_faulting_element(&decode);
        #[cfg(feature = "symex")]
        check_wide_register_algebra();
        return Ok(());
    }
    #[cfg(all(feature = "symex", feature = "serde"))]
    if mode.as_deref() == Some("--wide-proof") {
        let path = std::env::args_os()
            .nth(2)
            .expect("expected output path for the proof");
        let validation = std::env::args_os().nth(3);
        let known_bits = std::env::args_os().nth(4);
        check_load_fault_cfg(
            &decode,
            Some(std::path::Path::new(&path)),
            validation.as_deref().map(std::path::Path::new),
            known_bits.as_deref().map(std::path::Path::new),
        );
        check_wide_register_algebra();
        return Ok(());
    }
    #[cfg(all(feature = "symex", feature = "serde"))]
    if mode.as_deref() == Some("--import-wide-counterexample") {
        let validation = std::env::args_os()
            .nth(2)
            .expect("expected path to instruction validation");
        let model = std::env::args_os()
            .nth(3)
            .expect("expected path to the solver model");
        return check_wide_counterexample(
            std::path::Path::new(&validation),
            std::path::Path::new(&model),
        );
    }
    let mut output = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line = line?;
        let fields = line.split_whitespace().collect::<Vec<_>>();
        if mode.as_deref() == Some("--cpa") {
            let [word, base, index, flags] = fields.as_slice() else {
                panic!("expected word, base, index and CPA flags")
            };
            observe_cpa(
                &decode,
                &mut output,
                u32::from_str_radix(word, 16).unwrap(),
                u64::from_str_radix(base, 16).unwrap(),
                u64::from_str_radix(index, 16).unwrap(),
                flags.parse().unwrap(),
            )?;
            continue;
        }
        if mode.as_deref() == Some("--access") {
            let [word, flags] = fields.as_slice() else {
                panic!("expected word and control flags")
            };
            observe_access(
                &decode,
                &mut output,
                u32::from_str_radix(word, 16).unwrap(),
                flags.parse().unwrap(),
            )?;
            continue;
        }
        let [word, fault, initial] = fields.as_slice() else {
            panic!("expected word, fault ordinal, and initial byte offset");
        };
        observe(
            &decode,
            &mut output,
            u32::from_str_radix(word, 16).unwrap(),
            fault.parse().unwrap(),
            initial.parse().unwrap(),
        )?;
    }
    output.flush()
}
