use architectura::reference::{
    compare_instruction_behaviors, BehaviorCaseIdentity, BehaviorComparisonUnknown,
    BehaviorCompletion, BehaviorSetCoverage, BehaviorSetLimits, BitVector, InstructionBehavior,
    InstructionBehaviorSet, MemoryDelta, ReferenceArchitecturalExit, ReferenceExitSource,
    StateDelta,
};
use architectura_core::{
    AddrSpace, BehaviorRelation, FaultKind, MemoryAccessRequest, MemoryEndian,
};

const CASE: BehaviorCaseIdentity = BehaviorCaseIdentity::new([0x42; 32]);

fn memory_behavior(value: u64) -> InstructionBehavior {
    InstructionBehavior {
        visible_state: StateDelta {
            registers: Vec::new(),
            reservation_clears: Vec::new(),
            reservation_establishes: Vec::new(),
            memory: vec![MemoryDelta {
                address: BitVector::from_u64(0x1000, 64).unwrap(),
                request: MemoryAccessRequest::new(AddrSpace::Data, 64, 64, 8, MemoryEndian::Little),
                previous: Some(BitVector::from_u64(0, 64).unwrap()),
                value: BitVector::from_u64(value, 64).unwrap(),
                aarch64_asimd_access: None,
            }],
        },
        choices: Vec::new(),
        events: Vec::new(),
        trace: Vec::new(),
        completion: BehaviorCompletion::Fault(ReferenceArchitecturalExit {
            kind: FaultKind::software("behavior-set.public-api"),
            source: ReferenceExitSource::UnconditionalFault,
            error_code: None,
        }),
    }
}

fn set(coverage: BehaviorSetCoverage, values: &[u64]) -> InstructionBehaviorSet {
    InstructionBehaviorSet::from_behaviors(
        CASE,
        coverage,
        values.iter().copied().map(memory_behavior).collect(),
        &BehaviorSetLimits::STANDARD,
    )
    .unwrap()
}

#[test]
fn public_comparator_retains_memory_and_requires_strict_partial_witnesses() {
    let exact = set(BehaviorSetCoverage::Complete, &[1]);
    let exact_superset = set(BehaviorSetCoverage::Complete, &[1, 2]);
    let observed_equal = set(BehaviorSetCoverage::Partial, &[1]);
    let observed_superset = set(BehaviorSetCoverage::Partial, &[1, 2]);

    let equivalent =
        compare_instruction_behaviors(&exact, &set(BehaviorSetCoverage::Complete, &[1]));
    assert_eq!(equivalent.case(), Some(CASE));
    assert_eq!(equivalent.relation(), BehaviorRelation::Equivalent);
    assert_eq!(equivalent.unknown_reason(), None);

    assert_eq!(
        compare_instruction_behaviors(&exact, &exact_superset).relation(),
        BehaviorRelation::LeftRefinesRight
    );
    assert_eq!(
        compare_instruction_behaviors(&exact, &observed_superset).relation(),
        BehaviorRelation::LeftRefinesRight
    );

    let incomplete = compare_instruction_behaviors(&exact, &observed_equal);
    assert_eq!(incomplete.relation(), BehaviorRelation::Unknown);
    assert_eq!(
        incomplete.unknown_reason(),
        Some(BehaviorComparisonUnknown::IncompleteEvidence)
    );
}
