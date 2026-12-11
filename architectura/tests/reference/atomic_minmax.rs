use architectura::core::{
    AddrSpace, AtomicAccess, AtomicDomain, AtomicOp, AtomicScope, AtomicUnit, Atomicity,
    DecodeTransitionIntent, IrEmitter, MemoryAccessRequest, MemoryEndian, MemoryEventContract,
    MemoryEventKind, MemoryOrdering, SemanticControl, SemanticFidelity,
};
use architectura::reference::{
    BitVector, ConcreteEnvironment, ReferenceBoundary, ReferenceEmitter, ReferenceEmitterConfig,
    ReferenceEmitterError, ReferenceValue,
};

const BASE: u64 = 0x1000;
const OPS: [AtomicOp; 4] = [
    AtomicOp::SMin,
    AtomicOp::SMax,
    AtomicOp::UMin,
    AtomicOp::UMax,
];

fn event(bits: u16) -> MemoryEventContract<ReferenceValue> {
    let mut request = MemoryAccessRequest::new(AddrSpace::Data, 64, bits, 8, MemoryEndian::Little);
    request.ordering = MemoryOrdering::AcquireRelease;
    request.atomicity = Atomicity::Atomic(AtomicAccess::single(
        AtomicUnit::Access,
        AtomicScope::System,
        AtomicDomain::FullSystem,
    ));
    MemoryEventContract::unconditional(request, MemoryEventKind::ReadModifyWrite).unwrap()
}

fn address(value: u64) -> BitVector {
    BitVector::from_u64(value, 64).unwrap()
}

#[test]
fn sequential_minmax_returns_old_value_and_stores_the_selected_operand() {
    for bits in [8, 16, 32, 64] {
        let sign = 1u64 << (bits - 1);
        let bytes = usize::from(bits / 8);
        for op in OPS {
            for (old, input) in [(sign, 1), (1, sign), (sign + 1, sign), (1, 2), (sign, sign)] {
                let mut env = ConcreteEnvironment::new();
                let mut memory = [0xa5; 10];
                memory[1..1 + bytes].copy_from_slice(&old.to_le_bytes()[..bytes]);
                env.initialize_memory_bytes(AddrSpace::Data, &address(BASE - 1), &memory)
                    .unwrap();
                let mut emitter = ReferenceEmitter::new(
                    &mut env,
                    ReferenceEmitterConfig {
                        sequential_atomics: true,
                        ..Default::default()
                    },
                );
                let ptr = emitter.imm(BASE, 64);
                let operand = emitter.imm(input, bits);
                let result = emitter.atomic_rmw(op, ptr, operand, event(bits));
                assert_eq!(emitter.first_error(), None, "{op:?} {bits}-bit");
                assert_eq!(
                    result.as_bitvector(),
                    Some(&BitVector::from_u64(old, bits).unwrap())
                );
                let control = SemanticControl::fallthrough(
                    DecodeTransitionIntent::Preserve,
                    SemanticFidelity::UNKNOWN,
                )
                .unwrap();
                let execution = emitter.finish_vm(Ok(control));
                assert!(execution.completion.is_ok());
                assert_eq!(execution.outcome.stats.memory_reads, 1);
                assert_eq!(execution.outcome.stats.memory_writes, 1);
                assert!(execution.outcome.state_delta.registers.is_empty());

                // Flipping the sign bit maps two's-complement order to unsigned order.
                let bias = if matches!(op, AtomicOp::SMin | AtomicOp::SMax) {
                    sign
                } else {
                    0
                };
                let (a, b) = (old ^ bias, input ^ bias);
                let selected = if matches!(op, AtomicOp::SMin | AtomicOp::UMin) {
                    a.min(b)
                } else {
                    a.max(b)
                } ^ bias;
                memory[1..1 + bytes].copy_from_slice(&selected.to_le_bytes()[..bytes]);
                for (i, expected) in memory.into_iter().enumerate() {
                    assert_eq!(
                        env.memory_byte(AddrSpace::Data, &address(BASE - 1 + i as u64)),
                        Some(expected),
                        "{op:?} {bits}-bit, old={old:#x} input={input:#x}"
                    );
                }
            }
        }
    }
}

#[test]
fn minmax_requires_explicit_sequential_atomics() {
    for op in OPS {
        let mut env = ConcreteEnvironment::new();
        let mut emitter = ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
        let ptr = emitter.imm(BASE, 64);
        let value = emitter.imm(1, 32);
        let result = emitter.atomic_rmw(op, ptr, value, event(32));
        assert!(result.as_bitvector().is_none());
        assert!(matches!(
            emitter.first_error(),
            Some(ReferenceEmitterError::Unsupported {
                boundary: ReferenceBoundary::AtomicReadModifyWrite,
                ..
            })
        ));
        assert_eq!(env.memory_byte(AddrSpace::Data, &address(BASE)), None);
    }
}
