//! Directed observation witnesses for the Apple TSO Normal-memory profile.
use std::collections::BTreeSet;

use architectura::arm64::{
    ordering::{
        observation::{
            apple_tso::{
                AcquireKind, AcquireRead, CasRead, Cause, DmbOption, EvidenceError, FullDmb,
                LoadBarrier, LoadBarrierOption, LockKind, LockedAccess, MeasuredCause,
                MeasuredProjection, Projection, ACTLR_TSOEN,
            },
            ObservationCandidate, ObservationCause, ObservationEdge, ObservationError,
            ObservationEvent, ObservationGraph, ObservationId, ObservationKind,
            ObservationLocation, ObservationOrder, VisibilityViolation,
        },
        Access, MemoryEffect,
    },
    release_scope::ProgramPoint,
};
use architectura_core::{
    Aarch64DsbMaintenance, Aarch64DsbXs, AddrSpace, FenceAccess, FenceCompletion, FenceDomain,
    FenceKind, FenceRequest, FenceScope, MemoryAccessRequest, MemoryEndian, MemoryOrdering,
    ResourceLimits,
};
use ObservationKind::{ExplicitRead as R, ExplicitWrite as W};

const X: u64 = 0x1000;
const Y: u64 = 0x2000;
const LIMITS: ResourceLimits = ResourceLimits::STANDARD;
const DMB_SY: u32 = 0xd503_3fbf;
const DMB_ISH: u32 = 0xd503_3bbf;
const CASB: u32 = 0x08a0_7c20;
const CASALB: u32 = 0x08e0_fc20;
const SWPB: u32 = 0x3820_8020;
const LDADDB: u32 = 0x3820_0020;
const LDXR: u32 = 0xc85f_7c20;
const FULL: FenceRequest = FenceRequest::new(
    FenceKind::Memory,
    MemoryOrdering::AcquireRelease,
    FenceScope::System,
    FenceDomain::FullSystem,
    FenceAccess::ReadsAndWrites,
    FenceCompletion::OrderingOnly,
);

fn pt(pe: u32, instruction: usize) -> ProgramPoint {
    ProgramPoint { pe, instruction }
}

fn edge(before: usize, after: usize) -> ObservationEdge {
    ObservationEdge::new(ObservationId(before), ObservationId(after))
}

fn event(
    point: Option<ProgramPoint>,
    location: u64,
    kind: ObservationKind,
    value: u8,
) -> ObservationEvent {
    ObservationEvent {
        point,
        location: ObservationLocation::Data(location),
        kind,
        value,
        single_copy_atomic: None,
    }
}

fn candidate<'a>(
    events: &'a [ObservationEvent],
    coherence: &'a [ObservationId],
    reads_from: &'a [ObservationEdge],
    atomic_pairs: &'a [ObservationEdge],
    hardware_required: &'a [ObservationEdge],
) -> ObservationCandidate<'a> {
    ObservationCandidate {
        events,
        coherence,
        reads_from,
        atomic_pairs,
        hardware_required,
    }
}

fn analyze(
    candidate: &ObservationCandidate<'_>,
    modes: impl IntoIterator<Item = u32>,
    full_dmbs: &[FullDmb],
    locks: &[LockedAccess<'_>],
) -> Result<ObservationGraph, ObservationError> {
    analyze_profile(candidate, modes, full_dmbs, locks, None)
}

fn analyze_profile(
    candidate: &ObservationCandidate<'_>,
    modes: impl IntoIterator<Item = u32>,
    full_dmbs: &[FullDmb],
    locks: &[LockedAccess<'_>],
    measured: Option<&MeasuredProjection<'_>>,
) -> Result<ObservationGraph, ObservationError> {
    let tso_pes = modes.into_iter().collect::<BTreeSet<_>>();
    let normal_data = candidate
        .events
        .iter()
        .enumerate()
        .filter(|(_, event)| event.point.is_some())
        .map(|(index, _)| ObservationId(index))
        .collect::<Vec<_>>();
    let tso = Projection {
        tso_pes: &tso_pes,
        normal_data: &normal_data,
        completed_dmbs: full_dmbs,
        locked_accesses: locks,
    };
    match measured {
        Some(profile) => candidate.analyze_apple_m1_m2(&tso, profile, None, None, &LIMITS),
        None => candidate.analyze_apple_tso(&tso, None, None, &LIMITS),
    }
}

fn cause(
    graph: &ObservationGraph,
    before: usize,
    after: usize,
    expected: ObservationCause,
) -> bool {
    graph.edges().any(|entry| {
        entry
            == ObservationOrder {
                edge: edge(before, after),
                cause: expected,
            }
    })
}

fn check_mixed() {
    // Message passing with the second PE seeing Y=1 but X=0.
    let events = [
        event(None, X, W, 0),
        event(None, Y, W, 0),
        event(Some(pt(0, 0)), X, W, 1),
        event(Some(pt(0, 2)), Y, W, 1),
        event(Some(pt(1, 0)), Y, R, 1),
        event(Some(pt(1, 2)), X, R, 0),
    ];
    let coherence = [0, 1, 2, 3].map(ObservationId);
    let rf = [edge(3, 4), edge(0, 5)];
    let base = candidate(&events, &coherence, &rf, &[], &[]);
    let both = analyze(&base, [0, 1], &[], &[]).unwrap();
    assert_eq!(
        both.violation(),
        Some(VisibilityViolation::OrderedBeforeCycle)
    );
    assert!(cause(
        &both,
        2,
        3,
        ObservationCause::AppleTso(Cause::ProgramOrder)
    ));
    assert!(cause(
        &both,
        4,
        5,
        ObservationCause::AppleTso(Cause::ProgramOrder)
    ));
    assert!(cause(&both, 3, 4, ObservationCause::ExternalReadsFrom));
    assert!(!cause(
        &both,
        3,
        4,
        ObservationCause::AppleTso(Cause::ProgramOrder)
    ));

    let mixed = analyze(&base, [0], &[], &[]).unwrap();
    assert_eq!(mixed.violation(), None);
    assert!(!cause(
        &mixed,
        4,
        5,
        ObservationCause::AppleTso(Cause::ProgramOrder)
    ));
    let arm = base.analyze(&LIMITS).unwrap();
    let disabled = analyze(&base, [], &[], &[]).unwrap();
    assert_eq!(
        arm.edges().collect::<Vec<_>>(),
        disabled.edges().collect::<Vec<_>>()
    );
    assert_eq!(arm.violation(), disabled.violation());

    let arm_acquire = [edge(4, 5)];
    let with_arm = candidate(&events, &coherence, &rf, &[], &arm_acquire);
    let mixed_with_arm = analyze(&with_arm, [0], &[], &[]).unwrap();
    assert_eq!(
        mixed_with_arm.violation(),
        Some(VisibilityViolation::OrderedBeforeCycle)
    );
    assert!(cause(
        &mixed_with_arm,
        4,
        5,
        ObservationCause::HardwareRequired
    ));
}

fn check_store_buffering() {
    // Each PE reads the other location's initial value after its own store.
    let events = [
        event(None, X, W, 0),
        event(None, Y, W, 0),
        event(Some(pt(0, 0)), X, W, 1),
        event(Some(pt(0, 2)), Y, R, 0),
        event(Some(pt(1, 0)), Y, W, 1),
        event(Some(pt(1, 2)), X, R, 0),
    ];
    let coherence = [0, 1, 2, 4].map(ObservationId);
    let rf = [edge(1, 3), edge(0, 5)];
    let base = candidate(&events, &coherence, &rf, &[], &[]);
    let left = FullDmb::from_completion(pt(0, 1), DMB_SY, &FULL).unwrap();
    let right = FullDmb::from_completion(pt(1, 1), DMB_ISH, &FULL).unwrap();
    for word in [
        0xd503_33bf,
        0xd503_37bf,
        0xd503_39bf,
        0xd503_3abf,
        0xd503_3f9f,
    ] {
        assert!(FullDmb::from_completion(pt(0, 1), word, &FULL).is_none());
    }
    let plain = analyze(&base, [0, 1], &[], &[]).unwrap();
    assert_eq!(plain.violation(), None);
    assert!(!plain.ordered_before(ObservationId(2), ObservationId(3)));
    assert_eq!(
        analyze(&base, [0, 1], &[right], &[]).unwrap().violation(),
        None
    );
    let fenced = analyze(&base, [0, 1], &[left, right], &[]).unwrap();
    assert_eq!(
        fenced.violation(),
        Some(VisibilityViolation::OrderedBeforeCycle)
    );
    assert!(cause(
        &fenced,
        2,
        3,
        ObservationCause::AppleTso(Cause::FullDmb {
            barrier: pt(0, 1),
            option: DmbOption::Sy,
        })
    ));
    assert!(cause(
        &fenced,
        4,
        5,
        ObservationCause::AppleTso(Cause::FullDmb {
            barrier: pt(1, 1),
            option: DmbOption::Ish,
        })
    ));

    let cas_read = [ObservationId(3)];
    let fail = LockedAccess::from_witness(pt(0, 2), CASB, Some(false), &cas_read, &[]).unwrap();
    assert!(LockedAccess::from_witness(pt(0, 2), CASB, Some(true), &cas_read, &[]).is_none());
    assert!(LockedAccess::from_witness(pt(0, 2), LDXR, None, &cas_read, &[]).is_none());
    assert_eq!(
        analyze(&base, [1], &[right], &[fail]).unwrap().violation(),
        None
    );
    let cas = analyze(&base, [0, 1], &[right], &[fail]).unwrap();
    assert_eq!(
        cas.violation(),
        Some(VisibilityViolation::OrderedBeforeCycle)
    );
    let reason = ObservationCause::AppleTso(Cause::IntoLockedRead {
        instruction: pt(0, 2),
        operation: LockKind::CompareExchange { equal: false },
    });
    assert!(cause(&cas, 2, 3, reason));
    let arm_order = [edge(2, 3)];
    let with_arm = candidate(&events, &coherence, &rf, &[], &arm_order);
    let coincident = analyze(&with_arm, [0, 1], &[left, right], &[fail]).unwrap();
    assert!(cause(&coincident, 2, 3, reason));
    assert!(cause(&coincident, 2, 3, ObservationCause::HardwareRequired));
    assert!(cause(
        &coincident,
        2,
        3,
        ObservationCause::AppleTso(Cause::FullDmb {
            barrier: pt(0, 1),
            option: DmbOption::Sy,
        })
    ));
}

fn check_locked_write() {
    let mut events = [
        event(None, X, W, 0),
        event(None, Y, W, 0),
        event(Some(pt(0, 0)), X, R, 0),
        event(Some(pt(0, 0)), X, W, 1),
        event(Some(pt(0, 2)), Y, R, 0),
        event(Some(pt(1, 0)), Y, W, 1),
        event(Some(pt(1, 2)), X, R, 0),
    ];
    let coherence = [0, 1, 3, 5].map(ObservationId);
    let rf = [edge(0, 2), edge(1, 4), edge(0, 6)];
    let atomic_pairs = [edge(2, 3)];
    let reads = [ObservationId(2)];
    let writes = [ObservationId(3)];
    let right = FullDmb::from_completion(pt(1, 1), DMB_SY, &FULL).unwrap();
    let fail = LockedAccess::from_witness(pt(0, 0), CASB, Some(false), &reads, &writes).unwrap();
    let base = candidate(&events, &coherence, &rf, &atomic_pairs, &[]);
    assert!(matches!(
        analyze(&base, [0, 1], &[right], &[fail]),
        Err(ObservationError::AppleTso(EvidenceError::LockedAccess(_)))
    ));
    for (word, equal, operation) in [
        (SWPB, None, LockKind::Swap),
        (LDADDB, None, LockKind::Add),
        (CASB, Some(true), LockKind::CompareExchange { equal: true }),
    ] {
        let lock = LockedAccess::from_witness(pt(0, 0), word, equal, &reads, &writes).unwrap();
        let graph = analyze(&base, [0, 1], &[right], &[lock]).unwrap();
        assert_eq!(
            graph.violation(),
            Some(VisibilityViolation::OrderedBeforeCycle)
        );
        assert!(cause(&graph, 2, 3, ObservationCause::AtomicPair));
        assert!(cause(
            &graph,
            3,
            4,
            ObservationCause::AppleTso(Cause::OutOfLockedWrite {
                instruction: pt(0, 0),
                operation,
            })
        ));
        assert!(cause(
            &graph,
            2,
            4,
            ObservationCause::AppleTso(Cause::ProgramOrder)
        ));
        assert!(!cause(
            &graph,
            2,
            3,
            ObservationCause::AppleTso(Cause::ProgramOrder)
        ));
    }

    events[3].value = 0;
    let writeback = candidate(&events, &coherence, &rf, &atomic_pairs, &[]);
    let graph = analyze(&writeback, [0, 1], &[right], &[fail]).unwrap();
    assert!(cause(
        &graph,
        3,
        4,
        ObservationCause::AppleTso(Cause::OutOfLockedWrite {
            instruction: pt(0, 0),
            operation: LockKind::CompareExchange { equal: false },
        })
    ));

    events[3].point = Some(pt(0, 1));
    let exclusive = candidate(&events, &coherence, &rf, &atomic_pairs, &[]);
    let ll_sc = analyze(&exclusive, [0, 1], &[right], &[]).unwrap();
    assert_eq!(ll_sc.violation(), None);
    assert!(cause(&ll_sc, 2, 3, ObservationCause::AtomicPair));
    assert!(!ll_sc.ordered_before(ObservationId(3), ObservationId(4)));
}

fn check_profile_boundary() {
    let slot = ObservationLocation::AllocationTag(0x4000);
    let events = [
        ObservationEvent {
            location: slot,
            ..event(None, X, W, 0)
        },
        ObservationEvent {
            location: slot,
            ..event(Some(pt(0, 0)), X, ObservationKind::ImplicitTagRead, 0)
        },
    ];
    let coherence = [ObservationId(0)];
    let rf = [edge(0, 1)];
    let base = candidate(&events, &coherence, &rf, &[], &[]);
    assert!(base.analyze(&LIMITS).is_ok());
    assert!(matches!(
        analyze(&base, [0], &[], &[]),
        Err(ObservationError::AppleTso(EvidenceError::NormalData(
            ObservationId(1)
        )))
    ));
}

fn check_measured_order() {
    // The acquire reads X from the other PE. A1 still orders the earlier
    // local X store, and does not order that store before the acquire of Y.
    let events = [
        event(None, X, W, 0),
        event(None, Y, W, 0),
        event(Some(pt(0, 0)), X, W, 1),
        event(Some(pt(1, 0)), X, W, 2),
        event(Some(pt(0, 2)), X, R, 2),
        event(Some(pt(0, 3)), Y, R, 0),
        event(Some(pt(0, 4)), Y, W, 1),
    ];
    let coherence = [0, 1, 2, 3, 6].map(ObservationId);
    let rf = [edge(3, 4), edge(1, 5)];
    let base = candidate(&events, &coherence, &rf, &[], &[]);
    let acquire = |read, point, ordering| {
        let mut request = MemoryAccessRequest::new(AddrSpace::Data, 64, 8, 8, MemoryEndian::Little);
        request.ordering = ordering;
        AcquireRead::from_effect(
            ObservationId(read),
            MemoryEffect {
                point,
                access: Access::Read(&request),
            },
        )
    };
    assert!(acquire(4, pt(0, 2), MemoryOrdering::AcquireRelease).is_none());
    let dmb = FenceRequest {
        ordering: MemoryOrdering::Acquire,
        access: FenceAccess::Reads,
        ..FULL
    };
    let dsb = FenceRequest {
        completion: FenceCompletion::Aarch64DataSynchronization {
            maintenance: Aarch64DsbMaintenance::None,
            xs: Aarch64DsbXs::ByHcrxEl2,
        },
        ..dmb
    };
    assert!(LoadBarrier::from_completion(pt(0, 1), DMB_SY, &FULL).is_none());
    assert!(LoadBarrier::from_completion(pt(0, 1), 0xd503_3dbf, &dsb).is_none());
    assert!(LoadBarrier::from_completion(pt(0, 1), 0xd503_35bf, &dmb).is_none());
    assert!(LoadBarrier::from_completion(pt(0, 1), 0xd503_319f, &dsb).is_none());
    for (ordering, kind) in [
        (MemoryOrdering::Acquire, AcquireKind::Rcsc),
        (MemoryOrdering::AcquirePerLocation, AcquireKind::Rcpc),
    ] {
        let acquires = [
            acquire(4, pt(0, 2), ordering).unwrap(),
            acquire(5, pt(0, 3), ordering).unwrap(),
        ];
        for (word, request, option) in [
            (0xd503_3dbf, &dmb, LoadBarrierOption::DmbLd),
            (0xd503_39bf, &dmb, LoadBarrierOption::DmbIshld),
            (0xd503_3d9f, &dsb, LoadBarrierOption::DsbLd),
            (0xd503_399f, &dsb, LoadBarrierOption::DsbIshld),
        ] {
            let barriers = [LoadBarrier::from_completion(pt(0, 1), word, request).unwrap()];
            let profile = MeasuredProjection {
                acquire_reads: &acquires,
                load_barriers: &barriers,
                cas_reads: &[],
            };
            for modes in [&[][..], &[1][..], &[0][..], &[0, 1][..]] {
                let graph = analyze_profile(&base, modes.iter().copied(), &[], &[], Some(&profile))
                    .unwrap();
                let a1 = ObservationCause::AppleM1M2(MeasuredCause::SameLocationAcquire(kind));
                assert!(cause(&graph, 2, 4, a1));
                assert!(!cause(&graph, 2, 5, a1));
                assert!(!cause(&graph, 3, 4, a1));
                let a2 = ObservationCause::AppleM1M2(MeasuredCause::AcrossLoadBarrier {
                    barrier: pt(0, 1),
                    option,
                });
                assert!(cause(&graph, 2, 4, a2));
                assert!(cause(&graph, 2, 5, a2));
                assert!(cause(&graph, 2, 6, a2));
                assert!(!cause(&graph, 4, 6, a2));
                let a3 = ObservationCause::AppleM1M2(MeasuredCause::ReadBeforeWrite);
                assert!(cause(&graph, 4, 6, a3));
                assert_eq!(
                    cause(
                        &graph,
                        4,
                        6,
                        ObservationCause::AppleTso(Cause::ProgramOrder)
                    ),
                    modes.contains(&0),
                );
            }
        }
    }

    let wrong = [acquire(2, pt(0, 0), MemoryOrdering::Acquire).unwrap()];
    let profile = MeasuredProjection {
        acquire_reads: &wrong,
        load_barriers: &[],
        cas_reads: &[],
    };
    assert!(matches!(
        analyze_profile(&base, [], &[], &[], Some(&profile)),
        Err(ObservationError::AppleTso(EvidenceError::AcquireRead(
            ObservationId(2)
        )))
    ));
    let collision = [LoadBarrier::from_completion(pt(0, 2), 0xd503_3dbf, &dmb).unwrap()];
    let profile = MeasuredProjection {
        acquire_reads: &[],
        load_barriers: &collision,
        cas_reads: &[],
    };
    assert!(
        matches!(analyze_profile(&base, [], &[], &[], Some(&profile)),
        Err(ObservationError::AppleTso(EvidenceError::LoadBarrier(point))) if point == pt(0, 2))
    );
    assert!(analyze(&base, [0, 1], &[], &[])
        .unwrap()
        .edges()
        .all(|order| !matches!(order.cause, ObservationCause::AppleM1M2(_))));
}

fn check_measured_cas() {
    const Z: u64 = 0x3000;
    let mut events = [
        event(None, X, W, 0),
        event(None, Y, W, 0),
        event(None, Z, W, 0),
        event(Some(pt(0, 0)), X, W, 1),
        event(Some(pt(0, 1)), Z, R, 0),
        event(Some(pt(0, 1)), Z, W, 0),
        event(Some(pt(0, 2)), Y, R, 0),
        event(Some(pt(1, 0)), Y, W, 1),
        event(Some(pt(1, 2)), X, R, 0),
    ];
    let reads = [ObservationId(4)];
    let writes = [ObservationId(5)];
    let cas_reads = [CasRead::from_instruction(reads[0], pt(0, 1), CASALB).unwrap()];
    assert!(CasRead::from_instruction(reads[0], pt(0, 1), SWPB).is_none());
    let profile = MeasuredProjection {
        acquire_reads: &[],
        load_barriers: &[],
        cas_reads: &cas_reads,
    };
    let no_write =
        [LockedAccess::from_witness(pt(0, 1), CASALB, Some(false), &reads, &[]).unwrap()];
    let co = [0, 1, 2, 3, 5, 7].map(ObservationId);
    let rf = [edge(2, 4), edge(1, 6), edge(0, 8)];
    let read_only = candidate(&events[..5], &co[..4], &rf[..1], &[], &[]);
    assert_eq!(
        analyze(&read_only, [0], &[], &no_write)
            .unwrap()
            .violation(),
        None
    );
    for modes in [&[][..], &[0][..]] {
        let measured = analyze_profile(
            &read_only,
            modes.iter().copied(),
            &[],
            &no_write,
            Some(&profile),
        )
        .unwrap();
        assert_eq!(
            measured.violation(),
            Some(VisibilityViolation::AppleM1M2CasWithoutWriteback(reads[0]))
        );
    }
    assert!(matches!(
        analyze_profile(&read_only, [], &[], &[], Some(&profile)),
        Err(ObservationError::AppleTso(EvidenceError::CasRead(
            ObservationId(4)
        )))
    ));
    let another_encoding = [CasRead::from_instruction(reads[0], pt(0, 1), CASB).unwrap()];
    let wrong = MeasuredProjection {
        cas_reads: &another_encoding,
        ..profile
    };
    assert!(matches!(
        analyze_profile(&read_only, [], &[], &no_write, Some(&wrong)),
        Err(ObservationError::AppleTso(EvidenceError::CasRead(
            ObservationId(4)
        )))
    ));

    let writeback =
        [LockedAccess::from_witness(pt(0, 1), CASALB, Some(false), &reads, &writes).unwrap()];
    let pairs = [edge(4, 5)];
    let full_dmb = [FullDmb::from_completion(pt(1, 1), DMB_SY, &FULL).unwrap()];
    let base = candidate(&events, &co, &rf, &pairs, &[]);
    let independent = analyze_profile(&base, [1], &full_dmb, &writeback, Some(&profile)).unwrap();
    assert_eq!(independent.violation(), None);
    assert!(cause(&independent, 4, 5, ObservationCause::AtomicPair));
    assert!(!independent.ordered_before(ObservationId(3), ObservationId(6)));

    // The measured profile accepts the writeback phase. The ARM-mode
    // CASAL fence comes from the earlier-to-release and outgoing AL AMO
    // Arm edges, supplied here as explicitly resolved hardware edges.
    let arm = [edge(3, 5), edge(5, 6)];
    let completed = candidate(&events, &co, &rf, &pairs, &arm);
    let graph = analyze_profile(&completed, [1], &full_dmb, &writeback, Some(&profile)).unwrap();
    assert_eq!(
        graph.violation(),
        Some(VisibilityViolation::OrderedBeforeCycle)
    );
    assert!(cause(&graph, 3, 5, ObservationCause::HardwareRequired));
    assert!(cause(&graph, 5, 6, ObservationCause::HardwareRequired));
    assert!(!cause(
        &graph,
        5,
        6,
        ObservationCause::AppleTso(Cause::OutOfLockedWrite {
            instruction: pt(0, 1),
            operation: LockKind::CompareExchange { equal: false },
        })
    ));

    events[5].value = 1;
    let changed = candidate(&events, &co, &rf, &pairs, &[]);
    assert!(
        matches!(analyze_profile(&changed, [1], &full_dmb, &writeback, Some(&profile)),
        Err(ObservationError::AppleTso(EvidenceError::LockedAccess(point))) if point == pt(0, 1))
    );
}

fn main() {
    assert_eq!(ACTLR_TSOEN, 2);
    check_mixed();
    check_store_buffering();
    check_locked_write();
    check_profile_boundary();
    check_measured_order();
    check_measured_cas();
    println!("Apple TSO: mixed modes, preserved ordering, full DMB and LSE witnesses passed");
    println!("Apple M1/M2: measured ordering causes and CAS writeback passed");
}
