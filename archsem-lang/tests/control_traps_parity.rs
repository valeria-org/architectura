//! Exact Asem parity for the payload-free UD0/UD1/UD2 trap aliases.
//!
//! The vector-bearing INT, INT3, and INTO routes are covered by the separate
//! `control_flow_traps.asem` family now that typed terminal payloads exist.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{EffectSpec, MicroOpRef::*, TrapPayloadSpec};
use archsem_core::{FaultClass, FaultKind, FaultTrigger, SemProgram};

const UD: FaultKind = FaultKind::new("#UD", FaultTrigger::Undefined, FaultClass::Fault);

static UD_EXPECTED: SemProgram = SemProgram::new(
    0,
    &[Return(EffectSpec::Trap {
        kind: UD,
        payload: TrapPayloadSpec::None,
    })],
);

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn module_body(text: &str) -> String {
    let normalized = text.replace("\r\n", "\n");
    let offset = normalized
        .find("//!")
        .expect("generated module must contain a module doc comment");
    normalized[offset..].to_string()
}

#[test]
fn control_traps_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/control_traps.asem"))
        .expect("read control_traps.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/control_traps_programs.rs"))
            .expect("read control_traps_programs.rs");

    let generated = archsem_lang::compile_to_rust_with_loader(
        "control_traps.asem",
        &source,
        &archsem_lang::FileLoader::new(
            "control_traps.asem",
            &root.join("semantics/x86/control_traps.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| {
        panic!("control_traps.asem must compile:\n{}", diagnostics.render())
    });

    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "checked-in control_traps module differs from the Asem compiler output"
    );
}

#[test]
fn ud_aliases_match_the_handwritten_terminal_trap_stream() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/control_traps.asem"))
        .expect("read control_traps.asem");
    let unit = archsem_lang::compile_with_loader(
        "control_traps.asem",
        &source,
        &archsem_lang::RegisterEnv::new(),
        &archsem_lang::FileLoader::new(
            "control_traps.asem",
            &root.join("semantics/x86/control_traps.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| {
        panic!("control_traps.asem must compile:\n{}", diagnostics.render())
    });

    for route in ["UD0", "UD1", "UD2"] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(program.program.slot_count(), 0, "{route} operand slots");
        assert_eq!(program.program.ops().len(), 1, "{route} op count");

        let got = format!("{}", display_sem_program(&program.program.as_program()));
        let want = format!("{}", display_sem_program(&UD_EXPECTED));
        assert_eq!(got, want, "{route} is not the exact #UD terminal stream");
    }

    assert_eq!(unit.programs.len(), 3);
}
