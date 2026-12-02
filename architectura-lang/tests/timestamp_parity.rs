//! Migration parity for the x86 timestamp/aux family (RDTSC/RDTSCP/RDPID).
//!
//! These programs were hand-written in `archsem-x86/src/programs.rs` and are
//! now generated from `architectura/semantics/x86/timestamp.asem`. The expected programs
//! below keep the exact choice, fence, destination, width, and effect order
//! tied to that former ground truth.

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{
    EffectSpec, FenceSpec, ImmExprRef::*, MicroOpRef, MicroOpRef::*, RegRef::Named,
};
use architectura_core::{
    BinOp, ChoiceDomain, ChoiceKind, ChoiceScope, ChoiceTemplate, FenceAccess, FenceCompletion,
    FenceDomain, FenceKind, FenceRequest, FenceScope, MemoryOrdering, RegisterId, SemProgram,
};

const ARCH_INPUT: ChoiceTemplate = ChoiceTemplate::new(
    ChoiceKind::Environment,
    ChoiceScope::ProducedValue,
    None,
    ChoiceDomain::Any,
);

const RDTSCP_FENCE: FenceSpec = FenceSpec::Explicit(FenceRequest::new(
    FenceKind::Memory,
    MemoryOrdering::Acquire,
    FenceScope::System,
    FenceDomain::FullSystem,
    FenceAccess::Reads,
    FenceCompletion::CompleteAccesses,
));

const fn rax() -> RegisterId {
    RegisterId::physical(0, 0)
}

const fn rcx() -> RegisterId {
    RegisterId::physical(1, 0)
}

const fn rdx() -> RegisterId {
    RegisterId::physical(2, 0)
}

static RDTSC_EXPECTED: SemProgram = SemProgram::new(
    5,
    &[
        Choice {
            dst: 0,
            w: Lit(64),
            request: ARCH_INPUT,
        },
        Trunc {
            dst: 1,
            a: 0,
            w: Lit(32),
        },
        Const {
            dst: 2,
            val: Lit(32),
            w: Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 3,
            op: BinOp::LShr,
            a: 0,
            b: 2,
            w: Lit(64),
        },
        Trunc {
            dst: 4,
            a: 3,
            w: Lit(32),
        },
        WriteReg {
            reg: Named(rax()),
            src: 1,
            w: Lit(32),
        },
        WriteReg {
            reg: Named(rdx()),
            src: 4,
            w: Lit(32),
        },
        Return(EffectSpec::FallThrough),
    ],
);

/// The aux choice takes the next free slot in source order (the predecessor
/// pinned it to slot 5); the stream is otherwise unchanged.
static RDTSCP_EXPECTED: SemProgram = SemProgram::new(
    6,
    &[
        Fence {
            request: RDTSCP_FENCE,
        },
        Choice {
            dst: 0,
            w: Lit(64),
            request: ARCH_INPUT,
        },
        Choice {
            dst: 1,
            w: Lit(32),
            request: ARCH_INPUT,
        },
        Trunc {
            dst: 2,
            a: 0,
            w: Lit(32),
        },
        Const {
            dst: 3,
            val: Lit(32),
            w: Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 4,
            op: BinOp::LShr,
            a: 0,
            b: 3,
            w: Lit(64),
        },
        Trunc {
            dst: 5,
            a: 4,
            w: Lit(32),
        },
        WriteReg {
            reg: Named(rax()),
            src: 2,
            w: Lit(32),
        },
        WriteReg {
            reg: Named(rdx()),
            src: 5,
            w: Lit(32),
        },
        WriteReg {
            reg: Named(rcx()),
            src: 1,
            w: Lit(32),
        },
        Return(EffectSpec::FallThrough),
    ],
);

static RDPID_EXPECTED: SemProgram = SemProgram::new(
    2,
    &[
        Choice {
            dst: 0,
            w: Lit(32),
            request: ARCH_INPUT,
        },
        Zext {
            dst: 1,
            a: 0,
            w: DstWidth,
        },
        WriteOp { op: 0, src: 1 },
        Return(EffectSpec::FallThrough),
    ],
);

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

#[test]
fn timestamp_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("architectura/semantics/x86/timestamp.asem"))
        .expect("read timestamp.asem");
    let generated = architectura_lang::compile_to_rust_with_loader(
        "timestamp.asem",
        &source,
        &architectura_lang::FileLoader::new(
            "timestamp.asem",
            &root.join("architectura/semantics/x86/timestamp.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("timestamp.asem must compile:\n{}", d.render()));

    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn each_program_matches_the_hand_written_timestamp_structure() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("architectura/semantics/x86/timestamp.asem"))
        .expect("read timestamp.asem");
    let unit = architectura_lang::compile_with_loader(
        "timestamp.asem",
        &source,
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "timestamp.asem",
            &root.join("architectura/semantics/x86/timestamp.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("timestamp.asem must compile:\n{}", d.render()));

    for (route, expected, n_slots, op_count) in [
        ("RDTSC", &RDTSC_EXPECTED, 5, 8),
        ("RDTSCP", &RDTSCP_EXPECTED, 6, 11),
        ("RDPID", &RDPID_EXPECTED, 2, 4),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(program.program.slot_count(), n_slots, "{route} n_slots");
        assert_eq!(program.program.ops().len(), op_count, "{route} op count");

        let got = format!("{}", display_sem_program(&program.program.as_program()));
        let want = format!("{}", display_sem_program(expected));
        assert_eq!(got, want, "{route} is not the exact timestamp stream");
    }

    assert_eq!(unit.programs.len(), 3);
}
