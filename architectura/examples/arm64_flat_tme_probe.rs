//! Behavioral probe for the opt-in AArch64 flat TME profile.
//!
//! Arm DDI0617 A.a §§ B1.2–B1.5, B1.9, B2.1, and B4 govern the
//! expected effects. Ruby MESI_Three_Level_HTM in gem5 24.1.0.1 agreed on
//! sampled commit/forwarding, depths, abort status, continuation, X20, SP,
//! and restored RAM. Gem5 incorrectly kept speculative NZCV after both
//! aborts. This probe expects Arm's pre-TSTART NZCV checkpoint instead.
use architectura::arm64::{
    ordering::observation::{
        ObservationCandidate, ObservationCause, ObservationEdge, ObservationEvent, ObservationId,
        ObservationKind, ObservationLocation, VisibilityViolation,
        tme::{CommitInterval, TransactionCause, Verdict},
    },
    regmap::gpr,
    release_scope::ProgramPoint,
};
use architectura::reference::{
    ExecutionEvent, ExecutionOutcome,
    aarch64_flat_tme::{CommittedByte, FlatTme, Registers, Step, StepError},
};
use architectura_core::{FaultTrigger, ResourceLimits};

const PC: u64 = 0x4000;
const RAM: u64 = 0x8000;
const TSTART: u32 = 0xd523_3060;
const TTEST: u32 = 0xd523_3160;
const TCOMMIT: u32 = 0xd503_307f;
const TCANCEL: u32 = 0xd460_0000;
const UDF: u32 = 0;
const BRK: u32 = 0xd420_0000;
const DMB_SY: u32 = 0xd503_3fbf;
const DSB_SY: u32 = 0xd503_3f9f;
const SUB_SP_16: u32 = 0xd100_43ff;
const MSR_NZCV_XZR: u32 = 0xd51b_421f;
const MRS_NZCV_X23: u32 = 0xd53b_4217;
const CBNZ_X9_PLUS_8: u32 = 0xb500_0049;
const CNCL_RETRY_REASON: u64 = 0x18123;
const ERR: u64 = 1 << 19;
const SIZE: u64 = 1 << 20;
const NEST: u64 = 1 << 21;
const DBG: u64 = 1 << 22;

fn mov(rd: u32, imm: u16) -> u32 {
    0xd280_0000 | u32::from(imm) << 5 | rd
}

fn ldr(rt: u32, offset: u32) -> u32 {
    0xf940_0000 | (offset / 8) << 10 | 19 << 5 | rt
}

fn str(rt: u32, offset: u32) -> u32 {
    0xf900_0000 | (offset / 8) << 10 | 19 << 5 | rt
}

fn strb(rt: u32, offset: u32) -> u32 {
    0x3900_0000 | offset << 10 | 19 << 5 | rt
}

fn cancel(imm: u16) -> u32 {
    TCANCEL | u32::from(imm) << 5
}

fn registers() -> Registers {
    let mut x = [0; 31];
    x[9] = 0x77;
    x[19] = RAM;
    x[20] = 0x56;
    x[23] = 0x5a;
    Registers {
        x,
        sp: 0x20_0000,
        nzcv: 0xa000_0000,
    }
}

fn machine(initial: [u64; 2], writable: bool) -> (FlatTme, Vec<u8>) {
    let mut image = vec![0; 65 * 64];
    for (bytes, word) in image[..16].chunks_exact_mut(8).zip(initial) {
        bytes.copy_from_slice(&word.to_le_bytes());
    }
    let pe = FlatTme::new(RAM, image.clone(), writable, PC, registers()).unwrap();
    (pe, image)
}

fn speculative(pe: &mut FlatTme, word: u32, depth: u8) -> Option<Box<ExecutionOutcome>> {
    let pc = pe.pc();
    let step = pe.step(word).unwrap();
    let Step::Speculative {
        depth: observed,
        observation,
    } = step
    else {
        panic!("word {word:08x}, PC {pc:#x}, expected speculative depth {depth}, got {step:?}");
    };
    assert_eq!((observed, pe.depth(), pe.pc()), (depth, depth, pc + 4));
    observation
}

fn retired(pe: &mut FlatTme, word: u32) {
    let pc = pe.pc();
    let step = pe.step(word).unwrap();
    assert!(matches!(step, Step::Retired { .. }), "{word:08x}: {step:?}");
    assert_eq!((pe.depth(), pe.pc()), (0, pc + 4));
}

fn committed(pe: &mut FlatTme) -> Box<[CommittedByte]> {
    let pc = pe.pc();
    let step = pe.step(TCOMMIT).unwrap();
    let Step::Committed { writes } = step else {
        panic!("outer TCOMMIT at {pc:#x}: {step:?}");
    };
    assert_eq!((pe.depth(), pe.pc()), (0, pc + 4));
    writes
}

fn aborted(pe: &mut FlatTme, word: u32, status: u64, trigger: Option<FaultTrigger>) {
    let step = pe.step(word).unwrap();
    let Step::Aborted {
        status: actual,
        suppressed_fault,
    } = step
    else {
        panic!("expected abort for {word:08x}: {step:?}");
    };
    assert_eq!(actual, status);
    assert_eq!(suppressed_fault.map(|fault| fault.trigger), trigger);
    assert_eq!((pe.depth(), pe.pc()), (0, PC + 4));
}

fn check_group(writes: &[CommittedByte], original: &[u8], final_bytes: &[u8]) {
    assert_eq!(writes.len(), final_bytes.len());
    for (offset, write) in writes.iter().enumerate() {
        assert_eq!(write.address, RAM + offset as u64);
        assert_eq!(write.previous, original[offset]);
        assert_eq!(write.value, final_bytes[offset]);
    }
}

fn forwarding(pe: &mut FlatTme, word: u32, depth: u8, value: u64) {
    let outcome = speculative(pe, word, depth).expect("ordinary scalar load observation");
    assert!(
        outcome.events.iter().any(|event| matches!(
            event,
            ExecutionEvent::MemoryLoad { value: observed, .. } if observed.low_u64() == value
        )),
        "{word:08x}: {:?}",
        outcome.events
    );
}

fn ordinary_and_outer_commit() {
    let (mut pe, mut image) = machine([0, 0], true);
    retired(&mut pe, mov(2, 0x31));
    retired(&mut pe, str(2, 0));
    image[0] = 0x31;
    assert_eq!(pe.bytes(), image);
    retired(&mut pe, ldr(3, 0));
    assert_eq!(pe.registers().x[3], 0x31);

    speculative(&mut pe, TSTART | 9, 1);
    // The branch reads the working X9, which TSTART set to zero. The public
    // committed snapshot still holds the pre-TSTART value at that point.
    let pc = pe.pc();
    assert!(matches!(
        pe.step(CBNZ_X9_PLUS_8).unwrap(),
        Step::Speculative { depth: 1, .. }
    ));
    assert_eq!(pe.pc(), pc + 4);
    assert_eq!(pe.registers().x[9], 0x77);
    speculative(&mut pe, mov(2, 0x32), 1);
    speculative(&mut pe, str(2, 0), 1);
    forwarding(&mut pe, ldr(4, 0), 1, 0x32);
    assert_eq!(pe.bytes(), image);
    assert_eq!(pe.registers().x[4], 0);
    let writes = committed(&mut pe);
    check_group(&writes, &image, &0x32u64.to_le_bytes());
    image[0] = 0x32;
    assert_eq!(pe.bytes(), image);
    assert_eq!((pe.registers().x[4], pe.registers().x[9]), (0x32, 0));
}

fn nested_commit_and_group() {
    let (mut pe, image) = machine([0, 0], true);
    speculative(&mut pe, TSTART | 9, 1);
    speculative(&mut pe, TTEST | 10, 1);
    speculative(&mut pe, mov(2, 0x31), 1);
    speculative(&mut pe, str(2, 0), 1);
    speculative(&mut pe, TSTART | 15, 2);
    speculative(&mut pe, TTEST | 11, 2);
    speculative(&mut pe, mov(3, 0x32), 2);
    speculative(&mut pe, str(3, 8), 2);
    forwarding(&mut pe, ldr(4, 0), 2, 0x31);
    forwarding(&mut pe, ldr(5, 8), 2, 0x32);
    speculative(&mut pe, TCOMMIT, 1);
    speculative(&mut pe, TTEST | 12, 1);
    assert_eq!(pe.bytes(), image);
    assert_eq!(&pe.registers().x[10..=12], &[0, 0, 0]);
    // One byte is written twice. Outer publication reports that address once,
    // with its final little-endian value and original committed byte.
    speculative(&mut pe, mov(6, 0xaa), 1);
    speculative(&mut pe, strb(6, 1), 1);
    forwarding(&mut pe, ldr(7, 0), 1, 0xaa31);
    assert_eq!(pe.bytes(), image);
    let writes = committed(&mut pe);
    retired(&mut pe, TTEST | 13);
    assert_eq!(&pe.registers().x[10..=13], &[1, 2, 1, 0]);
    assert_eq!(&pe.registers().x[4..=5], &[0x31, 0x32]);
    assert_eq!(pe.registers().x[7], 0xaa31);
    let expected = [0xaa31u64.to_le_bytes(), 0x32u64.to_le_bytes()].concat();
    check_group(&writes, &image, &expected);
    assert_eq!(&pe.bytes()[..16], expected);
    assert_eq!(&pe.bytes()[16..], &image[16..]);

    speculative(&mut pe, TSTART | 9, 1);
    assert!(committed(&mut pe).is_empty());
}

fn speculative_nzcv(pe: &mut FlatTme, depth: u8, value: u64) {
    let execution = speculative(pe, MRS_NZCV_X23, depth).expect("NZCV read observation");
    assert!(
        execution
            .state_delta
            .registers
            .iter()
            .any(|write| { write.register == gpr(23, 64) && write.value.low_u64() == value })
    );
}

fn stage_abort_changes(pe: &mut FlatTme, depth: u8) {
    speculative_nzcv(pe, depth, 0xa000_0000);
    for word in [
        mov(20, 0xff),
        mov(9, 0xdd),
        mov(2, 0x91),
        mov(3, 0x92),
        str(2, 0),
        str(3, 8),
        SUB_SP_16,
        MSR_NZCV_XZR,
    ] {
        speculative(pe, word, depth);
    }
    speculative_nzcv(pe, depth, 0);
    forwarding(pe, ldr(4, 0), depth, 0x91);
    forwarding(pe, ldr(5, 8), depth, 0x92);
}

fn check_rollback(pe: &FlatTme, image: &[u8], updated_x9: Option<u64>) {
    let mut expected = registers();
    if let Some(value) = updated_x9 {
        expected.x[9] = value;
    }
    assert_eq!(pe.registers().x, expected.x);
    assert_eq!(pe.registers().sp, expected.sp);
    assert_eq!(pe.registers().nzcv, expected.nzcv);
    assert_eq!(pe.bytes(), image);
}

fn rollback_cases() {
    for nested in [false, true] {
        for (word, status, trigger) in [
            (cancel(0x8123), CNCL_RETRY_REASON, None),
            (UDF, ERR, Some(FaultTrigger::Undefined)),
        ] {
            let (mut pe, image) = machine([0x31, 0x32], true);
            speculative(&mut pe, TSTART | 9, 1);
            let depth = if nested {
                speculative(&mut pe, TSTART | 15, 2);
                2
            } else {
                1
            };
            stage_abort_changes(&mut pe, depth);
            check_rollback(&pe, &image, None);
            aborted(&mut pe, word, status, trigger);
            check_rollback(&pe, &image, Some(status));
            retired(&mut pe, MRS_NZCV_X23);
            assert_eq!(pe.registers().x[23], 0xa000_0000);
            retired(&mut pe, TTEST | 10);
            assert_eq!(pe.registers().x[10], 0);
        }
    }
}

fn xzr_and_nesting_limit() {
    let (mut pe, image) = machine([0x31, 0x32], true);
    speculative(&mut pe, TSTART | 31, 1);
    speculative(&mut pe, TTEST | 31, 1);
    stage_abort_changes(&mut pe, 1);
    aborted(&mut pe, cancel(1), 0x10001, None);
    check_rollback(&pe, &image, None);
    speculative(&mut pe, TSTART | 31, 1);
    speculative(&mut pe, TTEST | 31, 1);
    assert!(committed(&mut pe).is_empty());
    check_rollback(&pe, &image, None);

    let (mut pe, image) = machine([0x31, 0x32], true);
    speculative(&mut pe, TSTART | 9, 1);
    speculative(&mut pe, mov(2, 0x91), 1);
    speculative(&mut pe, str(2, 0), 1);
    for depth in 2..=u8::MAX {
        speculative(&mut pe, TSTART | 15, depth);
    }
    speculative(&mut pe, TTEST | 10, u8::MAX);
    aborted(&mut pe, TSTART | 15, NEST, None);
    check_rollback(&pe, &image, Some(NEST));
}

fn unsupported_and_fault_admission() {
    let (mut pe, image) = machine([0x31, 0x32], true);
    speculative(&mut pe, TSTART | 9, 1);
    speculative(&mut pe, mov(2, 0x99), 1);
    speculative(&mut pe, str(2, 0), 1);
    let pc = pe.pc();
    // DMB is permitted architecturally. This deliberately narrower profile
    // stops the host at the unsupported instruction without aborting the PE.
    assert!(matches!(pe.step(DMB_SY), Err(StepError::OutOfProfile { word }) if word == DMB_SY));
    assert_eq!((pe.pc(), pe.depth()), (pc, 1));
    check_rollback(&pe, &image, None);
    forwarding(&mut pe, ldr(4, 0), 1, 0x99);
    assert_eq!(committed(&mut pe).len(), 8);
    assert_eq!(pe.bytes()[0], 0x99);
    assert_eq!(pe.registers().x[4], 0x99);

    for (word, status, trigger) in [
        (DSB_SY, ERR, FaultTrigger::Privileged),
        (BRK, DBG, FaultTrigger::Software),
    ] {
        let (mut pe, image) = machine([0x31, 0x32], true);
        speculative(&mut pe, TSTART | 9, 1);
        stage_abort_changes(&mut pe, 1);
        aborted(&mut pe, word, status, Some(trigger));
        check_rollback(&pe, &image, Some(status));
    }

    let (mut pe, image) = machine([0x31, 0x32], false);
    speculative(&mut pe, TSTART | 9, 1);
    forwarding(&mut pe, ldr(4, 0), 1, 0x31);
    aborted(&mut pe, str(4, 0), ERR, Some(FaultTrigger::Page));
    check_rollback(&pe, &image, Some(ERR));

    let (mut pe, image) = machine([0x31, 0x32], true);
    speculative(&mut pe, TSTART | 9, 1);
    speculative(&mut pe, mov(2, 0x99), 1);
    for granule in 0..64 {
        speculative(&mut pe, str(2, granule * 64), 1);
    }
    aborted(&mut pe, str(2, 64 * 64), SIZE, Some(FaultTrigger::Page));
    check_rollback(&pe, &image, Some(SIZE));
}

fn shared_ordering_projection() {
    use ObservationKind::{ExplicitRead, ExplicitWrite};
    let point = |pe, instruction| ProgramPoint { pe, instruction };
    let event = |point, address, kind, value| ObservationEvent {
        point,
        location: ObservationLocation::Data(address),
        kind,
        value,
        single_copy_atomic: None,
    };
    let edge = |before, after| ObservationEdge::new(ObservationId(before), ObservationId(after));
    let intervals = [CommitInterval {
        start: point(0, 0),
        commit: point(0, 3),
    }];
    let repeated_read = [
        event(None, RAM, ExplicitWrite, 0),
        event(Some(point(0, 1)), RAM, ExplicitRead, 0),
        event(Some(point(1, 0)), RAM, ExplicitWrite, 1),
        event(Some(point(0, 2)), RAM, ExplicitRead, 1),
    ];
    let candidate = ObservationCandidate {
        events: &repeated_read,
        coherence: &[ObservationId(0), ObservationId(2)],
        reads_from: &[edge(0, 1), edge(2, 3)],
        atomic_pairs: &[],
        hardware_required: &[],
    };
    let limits = ResourceLimits::STANDARD;
    let graph = candidate
        .analyze_flat_tme(&intervals, None, &limits)
        .unwrap();
    assert!(matches!(
        graph.verdict,
        Verdict::TransactionalObservationCycle(_)
    ));
    assert!(graph.observations.iter().any(|entry| {
        entry.edge == edge(3, 2)
            && entry.cause
                == (TransactionCause::ObservedBySourceMember {
                    transaction: 0,
                    observation: edge(1, 2),
                    origin: ObservationCause::ExternalFromRead,
                })
    }));
    assert!(graph.observations.iter().any(|entry| {
        entry.edge == edge(2, 1)
            && entry.cause
                == (TransactionCause::ObservedByTargetMember {
                    transaction: 0,
                    observation: edge(2, 3),
                    origin: ObservationCause::ExternalReadsFrom,
                })
    }));
    let one_read = ObservationCandidate {
        events: &repeated_read[..3],
        reads_from: &[edge(0, 1)],
        ..candidate
    };
    let graph = one_read
        .analyze_flat_tme(&intervals, None, &limits)
        .unwrap();
    assert!(matches!(graph.verdict, Verdict::Consistent));

    let empty_commit = [
        event(None, RAM, ExplicitWrite, 0),
        event(None, RAM + 1, ExplicitWrite, 0),
        event(Some(point(0, 0)), RAM, ExplicitWrite, 1),
        event(Some(point(0, 3)), RAM + 1, ExplicitRead, 0),
        event(Some(point(1, 0)), RAM + 1, ExplicitWrite, 1),
        event(Some(point(1, 1)), RAM, ExplicitRead, 0),
    ];
    let candidate = ObservationCandidate {
        events: &empty_commit,
        coherence: &[
            ObservationId(0),
            ObservationId(1),
            ObservationId(2),
            ObservationId(4),
        ],
        reads_from: &[edge(1, 3), edge(0, 5)],
        atomic_pairs: &[],
        hardware_required: &[edge(4, 5)],
    };
    let interval = CommitInterval {
        start: point(0, 1),
        commit: point(0, 2),
    };
    let accepted_without_commit = candidate.analyze_flat_tme(&[], None, &limits).unwrap();
    assert!(matches!(
        accepted_without_commit.verdict,
        Verdict::Consistent
    ));
    let graph = candidate
        .analyze_flat_tme(&[interval], None, &limits)
        .unwrap();
    let Verdict::CommitBoundaryCycle(witness) = graph.verdict else {
        panic!(
            "expected a cycle through an empty committed interval: {:?}",
            graph.verdict
        );
    };
    assert_eq!(witness.anchor.edge, edge(2, 3));
    assert_eq!(
        witness.anchor.cause,
        TransactionCause::AcrossCommittedInterval(0)
    );
    assert!(graph.observations.is_empty());

    // Fixed synthetic histories distinguish ordering cycles from impossible
    // local read provenance. The prefix contains no later event on PE 1.
    let mut ordinary_cycle = empty_commit;
    ordinary_cycle[5].point = Some(point(1, 3));
    let accepted = ObservationCandidate {
        events: &ordinary_cycle[..5],
        reads_from: &[edge(1, 3)],
        hardware_required: &[edge(2, 3)],
        ..candidate
    };
    assert!(matches!(
        accepted
            .analyze_flat_tme(&[], None, &limits)
            .unwrap()
            .verdict,
        Verdict::Consistent
    ));
    let proposed = ObservationCandidate {
        events: &ordinary_cycle,
        hardware_required: &[edge(2, 3), edge(4, 5)],
        ..candidate
    };
    let interval = CommitInterval {
        start: point(1, 1),
        commit: point(1, 4),
    };
    assert!(matches!(
        proposed
            .analyze_flat_tme(&[interval], None, &limits)
            .unwrap()
            .verdict,
        Verdict::OrdinaryViolation(VisibilityViolation::OrderedBeforeCycle)
    ));

    let impossible_source = [
        event(None, RAM, ExplicitWrite, 0),
        event(Some(point(0, 1)), RAM, ExplicitWrite, 1),
        event(Some(point(0, 2)), RAM, ExplicitRead, 0),
    ];
    let invalid = ObservationCandidate {
        events: &impossible_source,
        coherence: &[ObservationId(0), ObservationId(1)],
        reads_from: &[edge(0, 2)],
        atomic_pairs: &[],
        hardware_required: &[],
    };
    let interval = CommitInterval {
        start: point(0, 0),
        commit: point(0, 3),
    };
    assert!(
        matches!(invalid.analyze_flat_tme(&[interval], None, &limits).unwrap().verdict,
        Verdict::OrdinaryViolation(VisibilityViolation::ReadBeforeLocalWrite(problem)) if problem == edge(2, 1))
    );
}

fn main() {
    ordinary_and_outer_commit();
    nested_commit_and_group();
    rollback_cases();
    xzr_and_nesting_limit();
    unsupported_and_fault_admission();
    shared_ordering_projection();
    println!("AArch64 flat TME behavioral checks passed");
}
