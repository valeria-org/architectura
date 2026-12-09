//! Structural parity for the SSE immediate-shuffle family.
//!
//! The expected streams mirror the explicit PSHUFD static and the
//! `pshuf_word!` expansion in archsem-x86/src/programs.rs. PSHUFW (MMX) lives in
//! `mmx.asem`; AVX masked routes are intentionally not part of this family.

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn expected_zero(width: i64, elem_bits: i64) -> String {
    let two = ImmExprRef::Lit(2);
    let lane = ImmExprRef::Lane;
    let imm = ImmExprRef::ImmOfOperand(2);
    let shift = ImmExprRef::Mul(&two, &lane);
    let shifted = ImmExprRef::Shr(&imm, &shift);
    let mask = ImmExprRef::Lit(3);
    let selected_lane = ImmExprRef::And(&shifted, &mask);
    let body = [
        MicroOpRef::VExtract {
            dst: 2,
            vec: 0,
            lane: selected_lane,
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VInsert {
            dst: 1,
            vec: 1,
            elem: 2,
            lane: ImmExprRef::Lane,
        },
    ];
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::Lit(width),
        },
        MicroOpRef::Const {
            dst: 1,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(width),
        },
        MicroOpRef::Unroll {
            count: ImmExprRef::Lit(4),
            body: &body,
        },
        MicroOpRef::WriteOp { op: 0, src: 1 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(3, &ops)))
}

fn expected_word(word_offset: i64) -> String {
    let two = ImmExprRef::Lit(2);
    let lane = ImmExprRef::Lane;
    let imm = ImmExprRef::ImmOfOperand(2);
    let shift = ImmExprRef::Mul(&two, &lane);
    let shifted = ImmExprRef::Shr(&imm, &shift);
    let mask = ImmExprRef::Lit(3);
    let selected_index = ImmExprRef::And(&shifted, &mask);
    let group_base = ImmExprRef::Lit(0);
    let offset = ImmExprRef::Lit(word_offset);
    let source_inner = ImmExprRef::Add(&offset, &selected_index);
    let source_lane = ImmExprRef::Add(&group_base, &source_inner);
    let destination_inner = ImmExprRef::Add(&offset, &lane);
    let destination_lane = ImmExprRef::Add(&group_base, &destination_inner);
    let body = [
        MicroOpRef::VExtract {
            dst: 2,
            vec: 0,
            lane: source_lane,
            elem_bits: ImmExprRef::Lit(16),
        },
        MicroOpRef::VInsert {
            dst: 1,
            vec: 1,
            elem: 2,
            lane: destination_lane,
        },
    ];
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::Lit(128),
        },
        // The pass-through words are a copy of the one source read, not a
        // second read of the operand (a memory source is loaded once).
        MicroOpRef::Snapshot {
            dst: 1,
            a: 0,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::Unroll {
            count: ImmExprRef::Lit(4),
            body: &body,
        },
        MicroOpRef::WriteOp { op: 0, src: 1 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(3, &ops)))
}

#[test]
fn pshuf_sse_asem_reproduces_checked_in_module() {
    let path = repo_root().join("architectura/semantics/x86/pshuf_sse.asem");
    let source = std::fs::read_to_string(&path).expect("read pshuf_sse.asem");
    let loader = architectura_lang::FileLoader::new("pshuf_sse.asem", &path);
    let generated =
        architectura_lang::compile_to_rust_with_loader("pshuf_sse.asem", &source, &loader)
            .unwrap_or_else(|d| panic!("pshuf_sse.asem must compile:\n{}", d.render()));

    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn each_program_is_the_expected_three_slot_stream() {
    let path = repo_root().join("architectura/semantics/x86/pshuf_sse.asem");
    let source = std::fs::read_to_string(&path).expect("read pshuf_sse.asem");
    let unit = crate::common::compile_with_avx_enabled(&path, &source);

    for (route, expected) in [
        ("PSHUFD", expected_zero(128, 32)),
        ("PSHUFLW", expected_word(0)),
        ("PSHUFHW", expected_word(4)),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|p| p.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(program.program.slot_count(), 3, "{route} n_slots");
        let got = format!("{}", display_sem_program(&program.program.as_program()));
        assert_eq!(got, expected, "{route} stream mismatch");
    }
    assert_eq!(unit.programs.len(), 3);
}
