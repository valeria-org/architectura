use architectura_core::vm::{EffectSpecRef, MicroOpRef, TrapPayloadSpec};
use architectura_core::TrapImmediateRole;

#[path = "support/emitted.rs"]
mod emitted;

const SOURCE: &str = r##"
language asem 1.0;
module test.trap_payloads;

fault software_interrupt = "INT" trigger software class trap;
fault breakpoint = "#BP" trigger breakpoint class trap;
fault overflow = "#OF" trigger overflow class trap;
fault undefined = "#UD" trigger undefined class fault;

pattern INT {
    trap software_interrupt payload vector encoded_operand(0) : bits<8>;
}

pattern INT3 {
    trap breakpoint payload vector implicit(3) : bits<8>;
}

pattern INTO {
    let overflow_set = const 1 : bits<1>;
    trap overflow payload vector implicit(4) : bits<8> when overflow_set;
}

pattern PAYLOAD_FREE {
    trap undefined;
}
"##;

#[test]
fn trap_payloads_lower_on_unconditional_and_conditional_terminals() {
    let unit = architectura_lang::compile("trap_payloads.asem", SOURCE)
        .unwrap_or_else(|diagnostics| panic!("must compile:\n{}", diagnostics.render()));

    assert!(matches!(
        unit.programs[0].program.ops().last(),
        Some(MicroOpRef::Return(EffectSpecRef::Trap {
            payload: TrapPayloadSpec::EncodedOperand {
                role: TrapImmediateRole::Vector,
                operand: 0,
                bits: 8,
            },
            ..
        }))
    ));
    assert!(matches!(
        unit.programs[1].program.ops().last(),
        Some(MicroOpRef::Return(EffectSpecRef::Trap {
            payload: TrapPayloadSpec::Implicit {
                role: TrapImmediateRole::Vector,
                value: 3,
                bits: 8,
            },
            ..
        }))
    ));
    assert!(matches!(
        unit.programs[2].program.ops().last(),
        Some(MicroOpRef::Return(EffectSpecRef::ConditionalTrap {
            cond: 0,
            payload: TrapPayloadSpec::Implicit {
                role: TrapImmediateRole::Vector,
                value: 4,
                bits: 8,
            },
            ..
        }))
    ));
    assert!(matches!(
        unit.programs[3].program.ops().last(),
        Some(MicroOpRef::Return(EffectSpecRef::Trap {
            payload: TrapPayloadSpec::None,
            ..
        }))
    ));
}

#[test]
fn trap_payloads_emit_the_existing_core_format() {
    let rust = architectura_lang::compile_to_rust("trap_payloads.asem", SOURCE).unwrap();
    assert!(emitted::contains(&rust,
        "TrapPayloadSpec::EncodedOperand { role: architectura_core::TrapImmediateRole::Vector, operand: 0, bits: 8 }"
    ));
    assert!(emitted::contains(&rust,
        "TrapPayloadSpec::Implicit { role: architectura_core::TrapImmediateRole::Vector, value: 3, bits: 8 }"
    ));
    assert!(emitted::contains(&rust,
        "TrapPayloadSpec::Implicit { role: architectura_core::TrapImmediateRole::Vector, value: 4, bits: 8 }"
    ));
    assert!(emitted::contains(&rust, "TrapPayloadSpec::None"));
}

#[test]
fn trap_payloads_validate_roles_sources_widths_values_and_operand_indices() {
    for (payload, expected) in [
        (
            "payload selector implicit(3) : bits<8>",
            "unknown trap payload role `selector`",
        ),
        (
            "payload vector register(0) : bits<8>",
            "unknown trap payload source `register`",
        ),
        (
            "payload vector implicit(-1) : bits<8>",
            "an implicit trap payload cannot be negative",
        ),
        (
            "payload vector implicit(256) : bits<8>",
            "does not fit in 8 bits",
        ),
        (
            "payload vector implicit(3) : bits<0>",
            "does not fit in 0 bits",
        ),
        (
            "payload vector encoded_operand(256) : bits<8>",
            "trap payload operand index 256 is out of range",
        ),
    ] {
        let source = format!(
            "language asem 1.0; module bad; fault trap = \"T\" trigger software class trap; pattern BAD {{ trap trap {payload}; }}"
        );
        let diagnostics = architectura_lang::compile("bad_trap_payload.asem", &source)
            .expect_err("invalid trap payload must be rejected")
            .render();
        assert!(
            diagnostics.contains(expected),
            "missing {expected:?} for {payload:?}:\n{diagnostics}"
        );
    }
}

#[test]
fn exception_immediate_role_is_available_for_non_x86_software_traps() {
    let source = r#"
language asem 1.0;
module test.exception_immediate;
fault service = "SVC" trigger software class trap;
pattern SVC { trap service payload exception_immediate encoded_operand(0) : bits<16>; }
"#;
    let unit = architectura_lang::compile("exception_immediate.asem", source).unwrap();
    assert!(matches!(
        unit.programs[0].program.ops().last(),
        Some(MicroOpRef::Return(EffectSpecRef::Trap {
            payload: TrapPayloadSpec::EncodedOperand {
                role: TrapImmediateRole::ExceptionImmediate,
                operand: 0,
                bits: 16,
            },
            ..
        }))
    ));
}
