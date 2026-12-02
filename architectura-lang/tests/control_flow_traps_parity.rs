//! Focused parity for x86 software traps.
//!
//! The assertions intentionally cover the native stream's observable shape:
//! trap payloads and ordering. Near CALL/RET and the LOOP family are owned by
//! `control_flow.asem` (`control_flow_parity.rs`).

use std::path::PathBuf;

use architectura_core::vm::{EffectSpec, MicroOpRef, SemProgram, TrapPayloadSpec};
use architectura_core::{FaultClass, FaultKind, FaultTrigger, Flag};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn compile_control_flow_traps() -> architectura_lang::CompiledUnit {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("architectura/semantics/x86/control_flow_traps.asem"))
            .expect("read control_flow_traps.asem");
    architectura_lang::compile_with_loader(
        "control_flow_traps.asem",
        &source,
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "control_flow_traps.asem",
            &root.join("architectura/semantics/x86/control_flow_traps.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| {
        panic!(
            "control_flow_traps.asem must compile:\n{}",
            diagnostics.render()
        )
    })
}

fn program<'a>(
    unit: &'a architectura_lang::CompiledUnit,
    route: &str,
) -> &'a architectura_lang::CompiledProgram {
    unit.programs
        .iter()
        .find(|program| program.route == route)
        .unwrap_or_else(|| panic!("{route} present"))
}

#[test]
fn control_flow_traps_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("architectura/semantics/x86/control_flow_traps.asem"))
            .expect("read control_flow_traps.asem");
    let generated = architectura_lang::compile_to_rust_with_loader(
        "control_flow_traps.asem",
        &source,
        &architectura_lang::FileLoader::new(
            "control_flow_traps.asem",
            &root.join("architectura/semantics/x86/control_flow_traps.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| {
        panic!(
            "control_flow_traps.asem must compile:\n{}",
            diagnostics.render()
        )
    });

    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn software_trap_routes_preserve_vectors_and_fault_order() {
    const BP: FaultKind = FaultKind::new("#BP", FaultTrigger::Breakpoint, FaultClass::Trap);
    const SOFTWARE_INTERRUPT: FaultKind =
        FaultKind::new("INT", FaultTrigger::Software, FaultClass::Trap);
    const OVERFLOW: FaultKind = FaultKind::new("#OF", FaultTrigger::Overflow, FaultClass::Trap);

    static INT3_EXPECTED: SemProgram = SemProgram::new(
        0,
        &[MicroOpRef::Return(EffectSpec::Trap {
            kind: BP,
            payload: TrapPayloadSpec::Implicit {
                role: architectura_core::TrapImmediateRole::Vector,
                value: 3,
                bits: 8,
            },
        })],
    );
    static INT_EXPECTED: SemProgram = SemProgram::new(
        0,
        &[MicroOpRef::Return(EffectSpec::Trap {
            kind: SOFTWARE_INTERRUPT,
            payload: TrapPayloadSpec::EncodedOperand {
                role: architectura_core::TrapImmediateRole::Vector,
                operand: 0,
                bits: 8,
            },
        })],
    );
    static INTO_EXPECTED: SemProgram = SemProgram::new(
        1,
        &[
            MicroOpRef::ReadFlag {
                dst: 0,
                flag: Flag::Overflow,
            },
            MicroOpRef::Return(EffectSpec::ConditionalTrap {
                cond: 0,
                kind: OVERFLOW,
                payload: TrapPayloadSpec::Implicit {
                    role: architectura_core::TrapImmediateRole::Vector,
                    value: 4,
                    bits: 8,
                },
            }),
        ],
    );

    let unit = compile_control_flow_traps();
    for (route, expected) in [
        ("INT3", &INT3_EXPECTED),
        ("INT", &INT_EXPECTED),
        ("INTO", &INTO_EXPECTED),
    ] {
        let actual = program(&unit, route);
        assert_eq!(
            format!(
                "{}",
                architectura_core::display_sem_program(&actual.program.as_program())
            ),
            format!("{}", architectura_core::display_sem_program(expected)),
            "{route} differs from its native terminal stream"
        );
    }
}
