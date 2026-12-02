//! Fault-reporting loads survive optimization, recording and RTL replay.
use std::num::NonZeroUsize;

use architectura::reference::{
    BitVector, ConcreteEnvironment, FaultInjectingEnvironment, NthMemoryFault, ReferenceEmitter,
    ReferenceEmitterConfig,
};
use architectura_core::{
    AddrSpace, DecodeTransitionIntent, DeterminismClass, FaultClass, FaultKind, FaultTrigger,
    IrEmitter, MemoryAccessRequest, MemoryEndian, ObservableFacets, RegisterDesc, SemanticControl,
    SemanticFidelity,
};

fn emit<E: IrEmitter>(e: &mut E) -> SemanticControl<E::Value> {
    let request = MemoryAccessRequest::new(AddrSpace::Data, 64, 8, 8, MemoryEndian::Little)
        .conventional_guarded_load();
    for (index, (address, guard)) in [(0xffff, 0), (0x1000, 1), (0x1000, 1)]
        .into_iter()
        .enumerate()
    {
        let address = e.imm(address, 64);
        let guard = e.imm(guard, 1);
        let (data, fault) = e.load_try(address, guard, request.clone());
        e.write_reg(RegisterDesc::physical(index as u32 * 2, 1, 8), data);
        e.write_reg(RegisterDesc::physical(index as u32 * 2 + 1, 1, 1), fault);
    }
    SemanticControl::fallthrough(
        DecodeTransitionIntent::Preserve,
        SemanticFidelity::exact(
            ObservableFacets::CONTROL
                .union(ObservableFacets::FAULTS)
                .union(ObservableFacets::REGISTERS)
                .union(ObservableFacets::MEMORY),
            DeterminismClass::Deterministic,
        ),
    )
    .unwrap()
}

#[test]
fn false_guard_fault_and_success_match_after_optimization_and_recording() {
    let mut rtl = architectura::ir::RtlEmitter::new();
    let control = emit(&mut rtl);
    let original = rtl.finish(control);
    original.validate().unwrap();
    let mut optimized = original.clone();
    optimized
        .optimize(architectura::ir::OptimizeConfig::default())
        .unwrap();
    for fragment in [&original, &optimized] {
        let mut recorder = architectura::record::ActionRecorder::new();
        let control = fragment.replay(&mut recorder).unwrap();
        let record = recorder.finish(control).unwrap();
        let wire = serde_json::to_string(&record).unwrap();
        let reloaded: architectura::record::RecordedInstruction =
            serde_json::from_str(&wire).unwrap();
        reloaded.validate().unwrap();
        assert_eq!(
            serde_json::to_value(&record).unwrap(),
            serde_json::to_value(&reloaded).unwrap()
        );

        let mut data = ConcreteEnvironment::new();
        data.initialize_memory_bytes(
            AddrSpace::Data,
            &BitVector::from_u64(0x1000, 64).unwrap(),
            &[0xa5],
        )
        .unwrap();
        let fault = FaultKind::new("test.first_fault", FaultTrigger::Page, FaultClass::Fault);
        let mut environment = FaultInjectingEnvironment::new(
            data,
            NthMemoryFault::loads(NonZeroUsize::new(1).unwrap(), fault),
        );
        let mut reference =
            ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
        let control = fragment.replay(&mut reference).unwrap();
        let execution = reference.finish_vm(Ok(control));
        assert!(execution.completion.is_ok());
        // The one-shot injector stops counting after its selected fault.
        assert_eq!(environment.selected_accesses(), 1);
        assert_eq!(
            execution
                .outcome
                .events
                .iter()
                .filter(|event| matches!(
                    event,
                    architectura::reference::ExecutionEvent::MemoryLoad { .. }
                ))
                .count(),
            1
        );
        let values = execution
            .outcome
            .state_delta
            .registers
            .iter()
            .map(|write| write.value.low_u64())
            .collect::<Vec<_>>();
        assert_eq!(values, [0, 0, 0, 1, 0xa5, 0]);
    }
}
