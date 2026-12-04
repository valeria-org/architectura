//! Execute checked MOPS stages and verify their reference memory trace.
use architectura::arm64::{
    self,
    decode::{sem_index, Farm64Decoder},
    guest::{Bindings, FEATURE_NAMES},
    mops::StagePolicy,
    ordering::{mops::MopsMemoryOrdering, Access, DirectOrderingCause},
    regmap,
    release_scope::ProgramPoint,
    A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    aarch64_guest::{MemoryPolicy, State},
    BitVector, ChoiceEnvironment, ConcreteEnvironment, EnvironmentError, ExecutionConfig,
    ExecutionEvent, ExecutionSession, FloatingPointEnvironment, FloatingPointRequest,
    MemoryAccessKind, MemoryEnvironment, ObservedOpaqueResult, OpaqueEnvironment, OpaqueInvocation,
    ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig, ReferenceExecution,
    RegisterEnvironment,
};
use architectura_core::{
    AddrSpace, BinaryMode, ChoiceContext, ChoiceSpec, DecodeContext, DecodeFeature, Decoder,
    EnabledFeatures, FaultClass, FaultKind, FaultTrigger, InsnView, LiftCtx, MemoryAccessRequest,
    MemoryEndian, NoDecodeState, NoState, RegisterDesc, RegisterWritePolicy, ResourceLimits,
};

const BASE: u64 = 0x4000;
const COPY_FORWARD: [u32; 3] = [0x19010440, 0x19410440, 0x19810440];
const COPY: [u32; 3] = [0x1d010440, 0x1d410440, 0x1d810440];
const SET: [u32; 3] = [0x19c10440, 0x19c14440, 0x19c18440];
const FAULT: FaultKind = FaultKind::new("probe.mops.abort", FaultTrigger::Page, FaultClass::Fault);

fn bv(value: u64, bits: u16) -> BitVector {
    BitVector::from_u64(value, bits).unwrap()
}

fn setup(destination: u64, source: u64, count: u64) -> (ConcreteEnvironment, Bindings, State) {
    let mops = FEATURE_NAMES
        .iter()
        .position(|name| *name == "MOPS")
        .unwrap();
    let bindings = Bindings::configured(128, 128, 1 << mops, 0, None).unwrap();
    let mut guest = State::default();
    guest.memory = Some(MemoryPolicy {
        endian: MemoryEndian::Little,
        enforce_sp_alignment: false,
        enforce_zt_alignment: false,
        address_mask: 0x00ff_ffff_ffff_ffff,
        mops: Some(StagePolicy {
            option_a: true,
            forward_nonoverlap: true,
            pre_bytes: 5,
            post_bytes: 3,
            block_bytes: 4,
            zero_size_check: false,
            stage_zero_size_check: false,
        }),
    });
    let mut image = ConcreteEnvironment::new();
    for (reg, value) in [destination, source, count].into_iter().enumerate() {
        image
            .set_register(regmap::gpr(reg as u32, 64), bv(value, 64))
            .unwrap();
    }
    for flag in [regmap::N, regmap::Z, regmap::C, regmap::V] {
        image.set_register(regmap::flag(flag), bv(0, 1)).unwrap();
    }
    image
        .initialize_memory_bytes(AddrSpace::Data, &bv(BASE, 64), &(0..80).collect::<Vec<_>>())
        .unwrap();
    (image, bindings, guest)
}

fn execute<E: architectura::reference::ReferenceEnvironment>(
    decode: &DecodeContext<NoDecodeState>,
    env: &mut E,
    word: u32,
    config: ReferenceEmitterConfig,
) -> ReferenceExecution {
    let pc = 0x1000;
    let insn = Farm64Decoder
        .decode(&word.to_le_bytes(), pc, decode)
        .unwrap()
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(insn.instruction()).unwrap().get())];
    let mut emitter = ReferenceEmitter::new(env, config);
    let result = arm64::lift_checked(
        &mut LiftCtx {
            emitter: &mut emitter,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: arm64::profile_of(A64).unwrap(),
            insn_va: pc,
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        },
        &insn,
        entry,
    );
    emitter.finish_vm(result)
}

fn verify_trace(
    execution: &ReferenceExecution,
    copy: bool,
    instruction: usize,
    export: bool,
) -> (usize, usize, usize) {
    let stages: Vec<_> = execution
        .outcome
        .events
        .iter()
        .filter_map(|event| match event {
            ExecutionEvent::Opaque {
                descriptor,
                memory_trace,
                execution,
                ..
            } if descriptor.identity.name == "aarch64.mops.memory_stage" => Some((
                event,
                *execution,
                memory_trace
                    .as_ref()
                    .expect("built-in memory stage must retain its trace"),
            )),
            _ => None,
        })
        .collect();
    let &[(event, invocation, trace)] = stages.as_slice() else {
        panic!("expected one checked stage");
    };
    let at = ProgramPoint { pe: 0, instruction };
    let ordering = MopsMemoryOrdering::from_event(at, event);
    assert_eq!(ordering.is_some(), copy);
    let points = ordering.map(|ordering| ordering.access_points().collect::<Vec<_>>());
    if export {
        println!(
            "stage,{instruction},{copy},{},{}",
            invocation.0,
            trace.accesses.len()
        );
    }
    assert_eq!(
        execution.outcome.stats.opaque_memory_accesses,
        trace.accesses.len()
    );
    let mut read_count = 0;
    let mut write_count = 0;
    let mut edge_count = 0;
    for (after, access) in trace.accesses.iter().enumerate() {
        if export {
            println!(
                "access,{instruction},{after},{:?},{},{:?},{:x},{:x},{}",
                access.kind,
                access.outcome.is_ok(),
                access.request.address_space,
                access.virtual_address.low_u64(),
                access.logical_address.low_u64(),
                access.transfer_offset,
            );
        }
        assert_eq!(access.request.data_width_bits, 8);
        assert_eq!(
            access.logical_address.low_u64() & 0x00ff_ffff_ffff_ffff,
            access.virtual_address.low_u64()
        );
        match (&access.kind, &access.outcome) {
            (MemoryAccessKind::Load, Ok(_)) => read_count += 1,
            (MemoryAccessKind::Store, Ok(written)) => {
                write_count += 1;
                let source = trace.accesses.iter().find(|read| {
                    read.kind == MemoryAccessKind::Load
                        && read.transfer_offset == access.transfer_offset
                });
                if copy {
                    assert_eq!(source.unwrap().outcome.as_ref().unwrap(), written);
                } else {
                    assert!(source.is_none());
                }
            }
            _ => {}
        }
        if let Some((ordering, points)) = ordering.zip(points.as_ref()) {
            assert_eq!(points[after].instruction, at);
            assert_eq!(points[after].execution, invocation);
            assert_eq!(points[after].access_index, after);
            let effect = ordering.memory_effect(points[after]);
            assert_eq!(effect.is_some(), access.outcome.is_ok());
            if let Some(effect) = effect {
                assert_eq!(effect.point, at);
                match (effect.access, access.kind) {
                    (Access::Read(request), MemoryAccessKind::Load)
                    | (Access::Write(request), MemoryAccessKind::Store) => {
                        assert_eq!(request, &access.request);
                    }
                    _ => panic!("wrong MOPS memory effect"),
                }
            }
        }
        for (before, prior) in trace.accesses.iter().enumerate() {
            let expected = copy
                && prior.kind == MemoryAccessKind::Load
                && access.kind == MemoryAccessKind::Store
                && prior.outcome.is_ok()
                && access.outcome.is_ok()
                && prior.virtual_address == access.virtual_address;
            assert_eq!(trace.intrinsic_order(before, after), expected);
            let projected = ordering
                .zip(points.as_ref())
                .and_then(|(ordering, points)| {
                    let mut other = points[after];
                    other.instruction.instruction += 1;
                    assert_eq!(ordering.direct_cause(points[before], other), None);
                    other = points[after];
                    other.instruction.pe += 1;
                    assert_eq!(ordering.direct_cause(points[before], other), None);
                    other = points[after];
                    other.execution.0 += 1;
                    assert_eq!(ordering.direct_cause(points[before], other), None);
                    other = points[after];
                    other.access_index = trace.accesses.len();
                    assert_eq!(ordering.direct_cause(points[before], other), None);
                    ordering.direct_cause(points[before], points[after])
                });
            assert_eq!(
                projected,
                expected.then_some(DirectOrderingCause::MopsSameVirtualAddress)
            );
            if export && projected.is_some() {
                println!("edge,{instruction},{before},{after}");
            }
            edge_count += usize::from(expected);
        }
    }
    assert_eq!(execution.outcome.stats.memory_reads, read_count);
    assert_eq!(execution.outcome.state_delta.memory.len(), write_count);
    (read_count, write_count, edge_count)
}

// An embedding that aliases two pre-translation virtual ranges to one byte
// image and can inject a data abort at a specific attempted read or write.
struct Guest {
    image: ConcreteEnvironment,
    bindings: Bindings,
    services: State,
    attempts: usize,
    fail_at: usize,
}

impl Guest {
    fn translate(
        &mut self,
        address: &BitVector,
        access: MemoryAccessKind,
    ) -> Result<BitVector, EnvironmentError> {
        self.attempts += 1;
        if self.attempts == self.fail_at {
            return Err(EnvironmentError::architectural_memory_fault(
                FAULT,
                access,
                self.attempts,
            ));
        }
        Ok(bv(address.low_u64() & 0xffff, 64))
    }
}

impl RegisterEnvironment for Guest {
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

impl MemoryEnvironment for Guest {
    fn load_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        let address = self.translate(address, MemoryAccessKind::Load)?;
        self.image.load_memory(&address, request)
    }
    fn store_memory(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        let address = self.translate(address, MemoryAccessKind::Store)?;
        self.image.store_memory(&address, value, request)
    }
}

impl ChoiceEnvironment for Guest {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        self.image.choose(spec, context)
    }
}

impl FloatingPointEnvironment for Guest {
    fn evaluate_fp(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.image.evaluate_fp(request)
    }
}

impl OpaqueEnvironment for Guest {
    fn opaque_effect_bound(
        &self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Option<usize>, EnvironmentError> {
        Ok(self.services.effect_bound(invocation))
    }
    fn opaque_memory_trace_bound(&self, invocation: OpaqueInvocation<'_>) -> Option<usize> {
        self.services.memory_trace_bound(invocation)
    }
    fn invoke_opaque_observed(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<ObservedOpaqueResult, EnvironmentError> {
        let mut services = std::mem::take(&mut self.services);
        let bindings = self.bindings.clone();
        let result = services.invoke_observed(self, &bindings, invocation);
        self.services = services;
        result?.ok_or_else(|| {
            EnvironmentError::unsupported("probe MOPS service", "unknown service contract")
        })
    }
    fn invoke_opaque(
        &mut self,
        _invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        unreachable!("probe uses observed service results")
    }
}

fn guest(destination: u64, source: u64, fail_at: usize) -> Guest {
    let (image, bindings, services) = setup(destination, source, 5);
    Guest {
        image,
        bindings,
        services,
        attempts: 0,
        fail_at,
    }
}

fn main() {
    let export = std::env::args().nth(1).as_deref() == Some("--ordering-edges");
    let limits = ResourceLimits::STANDARD;
    let features = EnabledFeatures::try_from_iter(
        (0..ARM64_MANIFEST.extensions.len()).map(|i| DecodeFeature(i as u16)),
        &limits,
    )
    .unwrap();
    let decode =
        DecodeContext::for_manifest(&ARM64_MANIFEST, A64, features, NoDecodeState, &limits)
            .unwrap();
    let cases = [
        (48, 16, 13, COPY_FORWARD),
        (16, 19, 13, COPY_FORWARD),
        (19, 16, 13, COPY),
        (16, 19, 13, COPY),
        (16, 16, 13, COPY),
        (48, 16, 0, COPY_FORWARD),
        (17, 0, 13, SET),
    ];
    let mut ordered = 0;
    let mut instruction = 0;
    for (destination, source, count, words) in cases {
        let copy = words != SET;
        let source_value = if copy { BASE + source } else { 0x5a };
        let (image, bindings, state) = setup(BASE + destination, source_value, count);
        let mut env = image
            .with_arm64_bindings(bindings)
            .with_arm64_services(state);
        for word in words {
            let run = execute(&decode, &mut env, word, Default::default());
            assert!(
                matches!(run.completion, Ok(ReferenceCompletion::Control(_))),
                "{run:?}"
            );
            ordered += verify_trace(&run, copy, instruction, export).2;
            instruction += 1;
        }
        let mut expected = (0..80).collect::<Vec<_>>();
        let before = expected.clone();
        let span = destination as usize..(destination + count) as usize;
        if copy {
            expected[span].copy_from_slice(&before[source as usize..(source + count) as usize]);
        } else {
            expected[span].fill(0x5a);
        }
        for (offset, expected) in expected.into_iter().enumerate() {
            assert_eq!(
                env.memory_byte(AddrSpace::Data, &bv(BASE + offset as u64, 64)),
                Some(expected)
            );
        }
        let backward = words == COPY && source < destination && destination < source + count;
        let progress = if backward { 0 } else { count };
        assert_eq!(
            env.read_register(regmap::gpr(0, 64)).unwrap().low_u64(),
            BASE + destination + progress,
        );
        if copy {
            assert_eq!(
                env.read_register(regmap::gpr(1, 64)).unwrap().low_u64(),
                BASE + source + progress,
            );
        }
        assert_eq!(env.read_register(regmap::gpr(2, 64)).unwrap().low_u64(), 0);
        for flag in [regmap::N, regmap::Z, regmap::C, regmap::V] {
            assert_eq!(env.read_register(regmap::flag(flag)).unwrap().low_u64(), 0);
        }
    }
    assert!(ordered > 0);
    println!("21 checked P/M/E stages retain {ordered} same-VA edges");

    let mut aliases = guest(BASE, BASE + 0x10000, 0);
    let run = execute(&decode, &mut aliases, COPY_FORWARD[0], Default::default());
    assert!(matches!(
        run.completion,
        Ok(ReferenceCompletion::Control(_))
    ));
    assert_eq!(verify_trace(&run, true, instruction, export), (5, 5, 0));
    instruction += 1;
    let stage = run
        .outcome
        .events
        .iter()
        .find_map(|event| match event {
            ExecutionEvent::Opaque {
                descriptor,
                memory_trace: Some(_),
                ..
            } => Some(descriptor.clone()),
            _ => None,
        })
        .unwrap();
    let mut tags = guest(BASE, BASE | (1 << 56), 0);
    let run = execute(&decode, &mut tags, COPY_FORWARD[0], Default::default());
    assert!(matches!(
        run.completion,
        Ok(ReferenceCompletion::Control(_))
    ));
    assert_eq!(verify_trace(&run, true, instruction, export), (5, 5, 5));
    let mut reversed = run
        .outcome
        .events
        .iter()
        .find(|event| {
            MopsMemoryOrdering::from_event(ProgramPoint { pe: 0, instruction }, event).is_some()
        })
        .unwrap()
        .clone();
    let ExecutionEvent::Opaque {
        memory_trace: Some(trace),
        ..
    } = &mut reversed
    else {
        unreachable!("checked copy trace")
    };
    trace.accesses.reverse();
    let matching = |kind| {
        trace
            .accesses
            .iter()
            .position(|access| access.kind == kind && access.virtual_address.low_u64() == BASE)
            .unwrap()
    };
    let source = matching(MemoryAccessKind::Load);
    let target = matching(MemoryAccessKind::Store);
    assert!(source > target);
    let view =
        MopsMemoryOrdering::from_event(ProgramPoint { pe: 0, instruction }, &reversed).unwrap();
    let points: Vec<_> = view.access_points().collect();
    assert_eq!(
        view.direct_cause(points[source], points[target]),
        Some(DirectOrderingCause::MopsSameVirtualAddress),
    );
    instruction += 1;

    let mut faulting = guest(BASE, BASE, 3);
    let run = execute(&decode, &mut faulting, COPY_FORWARD[0], Default::default());
    assert!(
        matches!(run.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind == FAULT)
    );
    assert_eq!(verify_trace(&run, true, instruction, export), (2, 2, 2));
    instruction += 1;
    assert_eq!(run.outcome.stats.opaque_memory_accesses, 5);

    let mut faulting_write = guest(BASE, BASE, 6);
    let run = execute(
        &decode,
        &mut faulting_write,
        COPY_FORWARD[0],
        Default::default(),
    );
    assert!(matches!(
        run.completion,
        Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind == FAULT
    ));
    assert_eq!(verify_trace(&run, true, instruction, export), (4, 1, 1));

    let mut bounded = guest(BASE, BASE, 0);
    let mut config = ReferenceEmitterConfig::default();
    config.execution.max_events = 16;
    let run = execute(&decode, &mut bounded, COPY_FORWARD[0], config);
    assert!(run.completion.is_err());
    assert_eq!(bounded.attempts, 0, "{run:?}");

    // The public service boundary must also refuse malformed host input that
    // did not come through the program's quota calculation.
    for (word, quota, block, revision) in [
        (0x1dc10440, 1, 16, 0),
        (COPY_FORWARD[0], 1, 0, 0),
        (COPY_FORWARD[0], 17, 4, 0),
        (COPY_FORWARD[0], 1, 4, 1),
    ] {
        let mut malformed = guest(BASE, BASE, 0);
        malformed
            .services
            .memory
            .as_mut()
            .unwrap()
            .mops
            .as_mut()
            .unwrap()
            .block_bytes = block;
        let args = [
            bv(u64::from(word), 32),
            bv(BASE, 64),
            bv(BASE, 64),
            bv(16, 64),
            bv(0, 1),
            bv(1, 1),
            bv(quota, 64),
            bv(0, 64),
        ];
        let mut descriptor = stage.clone();
        descriptor.identity.revision = revision;
        let mut session = ExecutionSession::new(&mut malformed, ExecutionConfig::STANDARD);
        assert!(session
            .invoke_opaque(architectura_core::OpaqueExecutionId(0), &descriptor, &args)
            .is_err());
        assert!(session.finish().state_delta.memory.is_empty());
        assert_eq!(malformed.attempts, 0);
    }
    println!("Verified same-PA aliases, pointer-tag normalization, fault progress, and preflight admission");
}
