//! Typed Asem coverage for structured opaque system boundaries.

use architectura_core::vm::{ImmExprRef, MicroOpRef};
use architectura_core::{
    OpaqueControlBehavior, OpaqueFaultBehavior, OpaqueIntrinsicTemplateRef, OpaqueMemoryBehavior,
    OpaqueRegisterEffectKind, OpaqueRegisterTarget, ResourceLimits,
};

const SYSTEM: &str = r#"
language asem 1.0;
module test.opaque;

opaque intrinsic syscall_boundary {
    identity: "test.syscall";
    revision: 0;
    reason: external_environment;
    inputs: ();
    outputs: (control_target unknown, value unknown);
    registers: (all_flags conservative_clobber);
    memory: none;
    faults: unknown;
    control: indirect_jump output(0) mode dynamic;
    choices: none;
    volatile: true;
    fidelity: {
        coverage: opaque_dataflow;
        determinism: unknown;
        choice_kinds: ();
        facets: (external, ordering, flags, faults, control);
        approximation: unknown;
        evidence: (none);
        reasons: (opaque_primitive, missing_architectural_state, missing_flag_detail, missing_fault_detail);
    };
}

pattern SYSCALL {
    opaque (target, flags) = syscall_boundary() : bits<64>;
    finish fallthrough;
}
"#;

const MEMORY: &str = r#"
language asem 1.0;
module test.opaque_memory;

opaque intrinsic state_read {
    identity: "test.state_read";
    revision: 0;
    reason: external_environment;
    inputs: (address);
    outputs: ();
    registers: ();
    memory: events {
        event read {
            address: input(0);
            data: ();
            result: none;
            address_space: data;
            address_width: exact(64);
            data_width: exact(64);
            endian: little;
            class: normal_data;
            volatility: non_volatile;
            ordering: unordered;
            atomicity: non_atomic;
            may_fault: may_fault;
        }
    };
    faults: unknown;
    control: fall_through;
    choices: none;
    volatile: true;
    fidelity: {
        coverage: opaque_dataflow;
        determinism: unknown;
        choice_kinds: ();
        facets: (external, memory, faults, ordering);
        approximation: unknown;
        evidence: (none);
        reasons: (opaque_primitive, missing_architectural_state, missing_fault_detail);
    };
}

pattern READ_STATE {
    let address = const 4096 : bits<64>;
    opaque () = state_read(address) : bits<64>;
    finish fallthrough;
}
"#;

#[test]
fn opaque_invocation_preserves_joint_outputs_control_and_register_contract() {
    let unit = architectura_lang::compile("opaque.asem", SYSTEM)
        .unwrap_or_else(|diagnostics| panic!("must compile: {}", diagnostics.render()));
    let program = &unit.programs[0].program;
    let MicroOpRef::OpaqueIntrinsic {
        dsts,
        args,
        w,
        descriptor,
    } = program.ops()[0]
    else {
        panic!("expected a structured opaque invocation")
    };
    assert_eq!(dsts, &[0, 1]);
    assert!(args.is_empty());
    assert!(matches!(w, ImmExprRef::Lit(64)));

    let materialized = descriptor
        .materialize_with_limits(&[], &[64, 64], &ResourceLimits::STANDARD)
        .expect("opaque descriptor must validate");
    assert_eq!(materialized.identity.name, "test.syscall");
    assert!(materialized.volatile);
    assert!(matches!(materialized.memory, OpaqueMemoryBehavior::None));
    assert!(matches!(materialized.faults, OpaqueFaultBehavior::Unknown));
    assert!(matches!(
        materialized.control,
        OpaqueControlBehavior::IndirectJump {
            target: architectura_core::OpaqueValueRef::Output(0),
            mode: architectura_core::ModeSwitch::Dynamic,
        }
    ));
    assert!(matches!(
        materialized.registers.as_slice(),
        [architectura_core::OpaqueRegisterEffect {
            target: OpaqueRegisterTarget::AllFlags,
            effect: OpaqueRegisterEffectKind::ConservativeClobber,
        }]
    ));
    assert!(matches!(descriptor, OpaqueIntrinsicTemplateRef::Owned(_)));
}

#[test]
fn opaque_memory_event_and_rust_emission_are_preserved() {
    let unit = architectura_lang::compile("opaque_memory.asem", MEMORY)
        .unwrap_or_else(|diagnostics| panic!("must compile: {}", diagnostics.render()));
    let MicroOpRef::OpaqueIntrinsic {
        descriptor, args, ..
    } = unit.programs[0].program.ops()[1]
    else {
        panic!("expected a structured opaque memory invocation")
    };
    assert_eq!(args, &[0]);
    let materialized = descriptor
        .materialize_with_limits(&[64], &[], &ResourceLimits::STANDARD)
        .expect("opaque memory descriptor must validate");
    let OpaqueMemoryBehavior::Events(events) = materialized.memory else {
        panic!("expected one explicit memory event")
    };
    assert_eq!(events.len(), 1);
    assert_eq!(
        events[0].address,
        Some(architectura_core::OpaqueValueRef::Input(0))
    );
    assert_eq!(
        events[0].address_width,
        architectura_core::OpaqueBitWidth::Exact(64)
    );
    assert_eq!(
        events[0].data_width,
        architectura_core::OpaqueBitWidth::Exact(64)
    );
    assert_eq!(
        events[0].ordering,
        architectura_core::MemoryOrdering::Unordered
    );

    let rust = architectura_lang::compile_to_rust("opaque_memory.asem", MEMORY)
        .unwrap_or_else(|diagnostics| panic!("must emit: {}", diagnostics.render()));
    assert!(rust.contains("OpaqueIntrinsic {"), "{rust}");
    assert!(rust.contains("OpaqueMemoryBehaviorRef::Events"), "{rust}");
    assert!(rust.contains("OpaqueMemoryEventRef"), "{rust}");
}
