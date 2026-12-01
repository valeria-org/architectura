//! Migration parity for the x86 LFENCE/SFENCE/MFENCE family.
//!
//! These programs preserve the exact two-op, zero-slot streams from
//! `archsem-x86/src/programs.rs`, including every typed fence request default.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{EffectSpec, FenceSpec, MicroOpRef::*};
use archsem_core::{
    FenceAccess, FenceCompletion, FenceDomain, FenceKind, FenceRequest, FenceScope, MemoryOrdering,
    SemProgram,
};

const LFENCE_REQUEST: FenceSpec = FenceSpec::Explicit(FenceRequest::new(
    FenceKind::Combined,
    MemoryOrdering::Acquire,
    FenceScope::System,
    FenceDomain::FullSystem,
    FenceAccess::Reads,
    FenceCompletion::CompleteAccesses,
));

const SFENCE_REQUEST: FenceSpec = FenceSpec::Explicit(FenceRequest::new(
    FenceKind::Memory,
    MemoryOrdering::Release,
    FenceScope::System,
    FenceDomain::FullSystem,
    FenceAccess::Writes,
    FenceCompletion::CompleteAccesses,
));

const MFENCE_REQUEST: FenceSpec = FenceSpec::Explicit(FenceRequest::new(
    FenceKind::Memory,
    MemoryOrdering::SequentiallyConsistent,
    FenceScope::System,
    FenceDomain::FullSystem,
    FenceAccess::ReadsAndWrites,
    FenceCompletion::CompleteAccesses,
));

static LFENCE_EXPECTED: SemProgram = SemProgram::new(
    0,
    &[
        Fence {
            request: LFENCE_REQUEST,
        },
        Return(EffectSpec::FallThrough),
    ],
);

static SFENCE_EXPECTED: SemProgram = SemProgram::new(
    0,
    &[
        Fence {
            request: SFENCE_REQUEST,
        },
        Return(EffectSpec::FallThrough),
    ],
);

static MFENCE_EXPECTED: SemProgram = SemProgram::new(
    0,
    &[
        Fence {
            request: MFENCE_REQUEST,
        },
        Return(EffectSpec::FallThrough),
    ],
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
        .expect("generated module must contain a `//!` module doc comment");
    normalized[offset..].to_string()
}

#[test]
fn fences_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("semantics/x86/fences.asem")).expect("read fences.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/fences_programs.rs"))
            .expect("read fences_programs.rs");

    let generated = archsem_lang::compile_to_rust("fences.asem", &source)
        .unwrap_or_else(|d| panic!("fences.asem must compile:\n{}", d.render()));

    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "checked-in fences module differs from the Asem compiler output"
    );
}

#[test]
fn each_program_is_the_exact_fence_structure() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("semantics/x86/fences.asem")).expect("read fences.asem");
    let unit = archsem_lang::compile("fences.asem", &source)
        .unwrap_or_else(|d| panic!("fences.asem must compile:\n{}", d.render()));

    for (route, expected) in [
        ("LFENCE", &LFENCE_EXPECTED),
        ("SFENCE", &SFENCE_EXPECTED),
        ("MFENCE", &MFENCE_EXPECTED),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(program.program.slot_count(), 0, "{route} n_slots");
        assert_eq!(program.program.ops().len(), 2, "{route} op count");

        let got = format!("{}", display_sem_program(&program.program.as_program()));
        let want = format!("{}", display_sem_program(expected));
        assert_eq!(got, want, "{route} is not the exact fence stream");
    }

    assert_eq!(unit.programs.len(), 3);
}
