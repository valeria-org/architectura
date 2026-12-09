//! Checked execution of a fixed multi-PE flat TME trace.
//!
//! Arm DDI0617 A.a §B1.4 and C1. These scenarios exercise real encoded
//! steps and their fixed byte RF/CO witness within the shared owner.
use architectura::arm64::{
    ordering::observation::{
        ObservationKind, ObservationLocation,
        tme::{TransactionCause, Verdict},
    },
    release_scope::ProgramPoint,
};
use architectura::reference::{
    ExecutionEvent,
    aarch64_flat_tme::{
        Registers, Step,
        shared::{PeProgram, RejectedCandidate, SharedFlatTme, SharedStepError},
    },
};
use architectura_core::ResourceLimits;

const RAM: u64 = 0x8000;
const P0_CODE: u64 = 0x4000;
const P1_CODE: u64 = 0x5000;
const START: u32 = 0xd523_3069;
const NESTED: u32 = 0xd523_306a;
const COMMIT: u32 = 0xd503_307f;
const NOP: u32 = 0xd503_201f;
const MEM_RTRY: u64 = 0x28000;

fn ld(rb: u32, offset: u32) -> u32 {
    0x3940_0000 | offset << 10 | 19 << 5 | rb
}
fn st(rb: u32, offset: u32) -> u32 {
    0x3900_0000 | offset << 10 | 19 << 5 | rb
}

fn program(code: u64, words: &[u32], inputs: [u64; 3]) -> PeProgram {
    let mut x = [0; 31];
    x[1..4].copy_from_slice(&inputs);
    x[9] = 0x55;
    x[19] = RAM;
    x[20..=23].fill(0x77);
    PeProgram {
        code_base: code,
        entry: code,
        words: words.to_vec(),
        registers: Registers {
            x,
            sp: 0x20_0000,
            nzcv: 0xa000_0000,
        },
    }
}

fn machine(p0: &[u32], p1: &[u32], peer_value: u64) -> SharedFlatTme {
    SharedFlatTme::new(
        RAM,
        vec![0; 64],
        true,
        vec![
            program(P0_CODE, p0, [0x31, 0x32, 0x44]),
            program(P1_CODE, p1, [peer_value, 0, 0]),
        ],
        ResourceLimits::STANDARD,
    )
    .unwrap()
}

fn expect_spec(world: &mut SharedFlatTme, pe: u32, expected_depth: u8, loaded: Option<u64>) {
    let step = world.step(pe).unwrap();
    assert!(step.conflict.is_none());
    let Step::Speculative { depth, observation } = step.retirement else {
        panic!("expected speculative PE {pe}: {:?}", step.retirement);
    };
    assert_eq!(depth, expected_depth);
    assert_eq!(world.depth(pe), Some(depth));
    if let Some(expected) = loaded {
        let observations = observation.expect("checked load report");
        assert!(observations.events.iter().any(|event| matches!(
            event,
            ExecutionEvent::MemoryLoad { value, .. } if value.low_u64() == expected
        )));
    }
}

fn expect_retired(world: &mut SharedFlatTme, pe: u32) {
    let step = world.step(pe).unwrap();
    assert!(step.conflict.is_none());
    assert!(matches!(step.retirement, Step::Retired { .. }), "{step:?}");
}

fn expect_commit(world: &mut SharedFlatTme, pe: u32, expected: &[(u64, u8, u8)]) {
    let step = world.step(pe).unwrap();
    assert!(step.conflict.is_none());
    let Step::Committed { writes } = step.retirement else {
        panic!("expected PE {pe} outer commit: {:?}", step.retirement);
    };
    assert_eq!(writes.len(), expected.len());
    for (write, &triple) in writes.iter().zip(expected) {
        assert_eq!((write.address, write.previous, write.value), triple);
    }
    assert_eq!(world.depth(pe), Some(0));
}

fn expect_mem_abort(world: &mut SharedFlatTme) -> Box<RejectedCandidate> {
    let prior_events = world.history().candidate().events.to_vec();
    let prior_rf = world.history().candidate().reads_from.to_vec();
    let step = world.step(0).unwrap();
    assert!(
        matches!(
            step.retirement,
            Step::Aborted {
                status: MEM_RTRY,
                suppressed_fault: None
            }
        ),
        "{step:?}"
    );
    assert_eq!(world.depth(0), Some(0));
    assert_eq!(world.pc(0), Some(P0_CODE + 4));
    let registers = world.registers(0).unwrap();
    assert_eq!(registers.x[9], MEM_RTRY);
    assert_eq!(registers.x[20..=21], [0x77, 0x77]);
    assert_eq!(world.history().candidate().events, prior_events);
    assert_eq!(world.history().candidate().reads_from, prior_rf);
    let rejected = step.conflict.expect("architectural cycle witness");
    let Verdict::TransactionalObservationCycle(cycle) = &rejected.projection.verdict else {
        panic!("MEM cause lacks a transactional-observation cycle");
    };
    assert!(!cycle.return_path.is_empty());
    let transaction = match cycle.anchor.cause {
        TransactionCause::ObservedBySourceMember { transaction, .. }
        | TransactionCause::ObservedByTargetMember { transaction, .. } => transaction,
        _ => panic!("MEM cause reported with an ordinary boundary"),
    };
    assert_eq!(rejected.history.intervals()[transaction].start.pe, 0);
    rejected
}

fn grouped_sealing_and_forwarding() {
    let mut world = machine(
        &[
            START,
            st(1, 0),
            NESTED,
            st(2, 1),
            st(3, 0),
            COMMIT,
            ld(20, 0),
            COMMIT,
        ],
        &[ld(20, 0), ld(21, 1), ld(22, 0), ld(23, 1)],
        0,
    );
    for depth in [1, 1, 2, 2, 2] {
        expect_spec(&mut world, 0, depth, None);
    }
    assert_eq!(&world.bytes()[..2], &[0, 0]);
    expect_retired(&mut world, 1);
    expect_retired(&mut world, 1);
    assert_eq!(&world.registers(1).unwrap().x[20..=21], &[0, 0]);
    expect_spec(&mut world, 0, 1, None);
    expect_spec(&mut world, 0, 1, Some(0x44));
    assert_eq!(&world.bytes()[..2], &[0, 0]);
    expect_commit(&mut world, 0, &[(RAM, 0, 0x44), (RAM + 1, 0, 0x32)]);
    expect_retired(&mut world, 1);
    expect_retired(&mut world, 1);
    assert_eq!(&world.registers(1).unwrap().x[22..=23], &[0x44, 0x32]);
    let witness = world.history().candidate();
    let forwarded = witness
        .reads_from
        .iter()
        .find(|edge| {
            witness.events[edge.after.0].point
                == Some(ProgramPoint {
                    pe: 0,
                    instruction: 6,
                })
        })
        .expect("RF from final staged store");
    assert_eq!(
        witness.events[forwarded.before.0].point,
        Some(ProgramPoint {
            pe: 0,
            instruction: 4
        })
    );
    assert!(
        witness
            .events
            .iter()
            .any(|event| event.value == 0x31 && event.kind == ObservationKind::ExplicitWrite)
    );
    assert!(
        witness
            .reads_from
            .iter()
            .all(|edge| witness.events[edge.before.0].value != 0x31)
    );
}

fn repeated_read_conflict_with_exact_ids() {
    // Distinct write IDs are required even if both reads have value zero.
    for peer_value in [0x66, 0] {
        let mut world = machine(
            &[START, ld(20, 0), ld(21, 0), COMMIT],
            &[st(1, 0)],
            peer_value,
        );
        expect_spec(&mut world, 0, 1, None);
        expect_spec(&mut world, 0, 1, Some(0));
        expect_retired(&mut world, 1);
        expect_spec(&mut world, 0, 1, Some(peer_value));
        let rejected = expect_mem_abort(&mut world);
        assert_eq!(world.bytes()[0], peer_value as u8);
        let candidate = rejected.history.candidate();
        let sources: Vec<_> = candidate
            .reads_from
            .iter()
            .map(|edge| edge.before)
            .collect();
        assert_eq!(sources.len(), 2);
        assert_ne!(sources[0], sources[1]);
        assert_eq!(candidate.events[sources[0].0].point, None);
        assert_eq!(
            candidate.events[sources[1].0].point,
            Some(ProgramPoint {
                pe: 1,
                instruction: 0
            })
        );
    }
}

fn conflicting_overwrite_cannot_publish() {
    let mut world = machine(
        &[START, ld(20, 0), st(1, 0), COMMIT],
        &[st(1, 0), ld(20, 0)],
        0x66,
    );
    expect_spec(&mut world, 0, 1, None);
    expect_spec(&mut world, 0, 1, Some(0));
    expect_retired(&mut world, 1);
    expect_spec(&mut world, 0, 1, None);
    assert_eq!(world.bytes()[0], 0x66);
    let rejected = expect_mem_abort(&mut world);
    assert!(
        rejected
            .history
            .candidate()
            .events
            .iter()
            .any(|event| event.value == 0x31)
    );
    assert!(
        world
            .history()
            .candidate()
            .events
            .iter()
            .all(|event| event.value != 0x31)
    );
    expect_retired(&mut world, 1);
    assert_eq!(world.registers(1).unwrap().x[20], 0x66);
}

fn nonconflicting_version_changes() {
    // A changed reservation granule or even the same changed byte permits
    // this old read to be ordered before a peer's ordinary write.
    for offset in [0, 1] {
        let mut world = machine(&[START, ld(20, 0), COMMIT], &[st(1, offset)], 0x66);
        expect_spec(&mut world, 0, 1, None);
        expect_spec(&mut world, 0, 1, Some(0));
        expect_retired(&mut world, 1);
        expect_commit(&mut world, 0, &[]);
        assert_eq!(world.registers(0).unwrap().x[20], 0);
        assert_eq!(world.bytes()[offset as usize], 0x66);
    }
}

fn independently_pending_transactions() {
    let mut world = machine(&[START, st(1, 0), COMMIT], &[START, ld(20, 0), COMMIT], 0);
    expect_spec(&mut world, 0, 1, None);
    expect_spec(&mut world, 0, 1, None);
    expect_spec(&mut world, 1, 1, None);
    expect_spec(&mut world, 1, 1, Some(0));
    assert_eq!(world.history().candidate().events.len(), 64);
    expect_commit(&mut world, 0, &[(RAM, 0, 0x31)]);
    assert_eq!(world.depth(1), Some(1));
    assert_eq!(world.registers(1).unwrap().x[20], 0x77);
    assert_eq!(world.history().candidate().events.len(), 65);
    expect_commit(&mut world, 1, &[]);
    assert_eq!(world.registers(1).unwrap().x[20], 0);
    assert_eq!(world.history().intervals().len(), 2);

    let mut world = machine(
        &[START, st(1, 0), ld(20, 0), COMMIT],
        &[START, st(1, 1), COMMIT],
        0x99,
    );
    expect_spec(&mut world, 0, 1, None);
    expect_spec(&mut world, 0, 1, None);
    expect_spec(&mut world, 0, 1, Some(0x31));
    expect_spec(&mut world, 1, 1, None);
    expect_spec(&mut world, 1, 1, None);
    expect_commit(&mut world, 1, &[(RAM + 1, 0, 0x99)]);
    assert_eq!(&world.bytes()[..2], &[0, 0x99]);
    expect_commit(&mut world, 0, &[(RAM, 0, 0x31)]);
    assert_eq!(&world.bytes()[..2], &[0x31, 0x99]);
}

fn empty_commit_orders_real_effects() {
    let mut world = machine(&[st(1, 0), START, COMMIT, ld(20, 1)], &[NOP], 0);
    expect_retired(&mut world, 0);
    expect_spec(&mut world, 0, 1, None);
    expect_commit(&mut world, 0, &[]);
    let before_later_access = world.history();
    let projection = before_later_access
        .candidate()
        .analyze_flat_tme(
            before_later_access.intervals(),
            None,
            &ResourceLimits::STANDARD,
        )
        .unwrap();
    assert!(matches!(projection.verdict, Verdict::Consistent));
    assert_eq!(before_later_access.intervals().len(), 1);
    assert!(projection.boundaries.is_empty() && projection.observations.is_empty());

    expect_retired(&mut world, 0);
    let history = world.history();
    let candidate = history.candidate();
    let projection = candidate
        .analyze_flat_tme(history.intervals(), None, &ResourceLimits::STANDARD)
        .unwrap();
    assert!(matches!(projection.verdict, Verdict::Consistent));
    assert_eq!(history.intervals().len(), 1);
    assert!(projection.observations.is_empty());
    let selected = projection
        .boundaries
        .iter()
        .find(|order| matches!(order.cause, TransactionCause::AcrossCommittedInterval(0)))
        .expect("empty transaction added a barrier edge");
    assert_eq!(
        candidate.events[selected.edge.before.0].location,
        ObservationLocation::Data(RAM)
    );
    assert_eq!(
        candidate.events[selected.edge.after.0].location,
        ObservationLocation::Data(RAM + 1)
    );
}

fn refusal_preserves_the_pending_frame() {
    let mut world = machine(&[START, st(1, 0), st(20, 0)], &[NOP], 0);
    expect_spec(&mut world, 0, 1, None);
    expect_spec(&mut world, 0, 1, None);
    for _ in 0..2 {
        assert!(matches!(
            world.step(0),
            Err(SharedStepError::OutOfProfile { pe: 0, .. })
        ));
        assert_eq!((world.pc(0), world.depth(0)), (Some(P0_CODE + 8), Some(1)));
        assert_eq!(world.bytes()[0], 0);
        assert_eq!(world.history().candidate().events.len(), 64);
    }
}

fn history_limit_is_a_host_boundary() {
    let mut world = SharedFlatTme::new(
        RAM,
        vec![0; 64],
        true,
        vec![
            program(P0_CODE, &[START, ld(20, 0), COMMIT], [0; 3]),
            program(P1_CODE, &[NOP], [0; 3]),
        ],
        ResourceLimits {
            ir_events: 65,
            ..ResourceLimits::STANDARD
        },
    )
    .unwrap();
    expect_spec(&mut world, 0, 1, None);
    assert!(matches!(world.step(0), Err(SharedStepError::Limit(_))));
    assert_eq!((world.pc(0), world.depth(0)), (Some(P0_CODE + 4), Some(1)));
    assert_eq!(world.registers(0).unwrap().x[9], 0x55);
    assert_eq!(world.history().candidate().events.len(), 64);
}

fn main() {
    grouped_sealing_and_forwarding();
    repeated_read_conflict_with_exact_ids();
    conflicting_overwrite_cannot_publish();
    nonconflicting_version_changes();
    independently_pending_transactions();
    empty_commit_orders_real_effects();
    refusal_preserves_the_pending_frame();
    history_limit_is_a_host_boundary();
    println!("AArch64 shared flat TME checks passed");
}
