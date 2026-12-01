//! Exact parity for the single PSADBW family route.
//!
//! The expected stream mirrors the former 16-slot static in
//! archsem-x86/src/programs.rs: two 128-bit reads, byte-wise saturating
//! absolute differences, two 16-bit accumulators selected by the lane group,
//! and final word inserts at lanes 0 and 4.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use archsem_core::{BinOp, CmpOp};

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

fn expected_psadbw() -> String {
    let body = [
        MicroOpRef::VExtract {
            dst: 5,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(8),
        },
        MicroOpRef::VExtract {
            dst: 6,
            vec: 1,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(8),
        },
        MicroOpRef::BinOp {
            dst: 7,
            op: BinOp::SubSatU,
            a: 5,
            b: 6,
            w: ImmExprRef::Lit(8),
        },
        MicroOpRef::BinOp {
            dst: 8,
            op: BinOp::SubSatU,
            a: 6,
            b: 5,
            w: ImmExprRef::Lit(8),
        },
        MicroOpRef::BinOp {
            dst: 9,
            op: BinOp::Add,
            a: 7,
            b: 8,
            w: ImmExprRef::Lit(8),
        },
        MicroOpRef::Zext {
            dst: 10,
            a: 9,
            w: ImmExprRef::Lit(16),
        },
        MicroOpRef::Const {
            dst: 11,
            val: ImmExprRef::Lane,
            w: ImmExprRef::Lit(16),
        },
        MicroOpRef::Cmp {
            dst: 13,
            op: CmpOp::ULt,
            a: 11,
            b: 12,
        },
        MicroOpRef::BinOp {
            dst: 14,
            op: BinOp::Add,
            a: 3,
            b: 10,
            w: ImmExprRef::Lit(16),
        },
        MicroOpRef::BinOp {
            dst: 15,
            op: BinOp::Add,
            a: 4,
            b: 10,
            w: ImmExprRef::Lit(16),
        },
        MicroOpRef::Select {
            dst: 3,
            cond: 13,
            a: 14,
            b: 3,
        },
        MicroOpRef::Select {
            dst: 4,
            cond: 13,
            a: 4,
            b: 15,
        },
    ];
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 0,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::Const {
            dst: 3,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(16),
        },
        MicroOpRef::Const {
            dst: 4,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(16),
        },
        MicroOpRef::Const {
            dst: 12,
            val: ImmExprRef::Lit(8),
            w: ImmExprRef::Lit(16),
        },
        MicroOpRef::Unroll {
            count: ImmExprRef::Lit(16),
            body: &body,
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 3,
            lane: ImmExprRef::Lit(0),
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 4,
            lane: ImmExprRef::Lit(4),
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(16, &ops)))
}

#[test]
fn psadbw_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("semantics/x86/psadbw.asem")).expect("read psadbw.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/psadbw_programs.rs"))
            .expect("read psadbw_programs.rs");

    let generated = archsem_lang::compile_to_rust("psadbw.asem", &source)
        .unwrap_or_else(|d| panic!("psadbw.asem must compile:\n{}", d.render()));
    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "generated psadbw module diverges; regenerate with archsemc build --emit rust --write"
    );
}

#[test]
fn psadbw_is_the_exact_sixteen_slot_stream() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("semantics/x86/psadbw.asem")).expect("read psadbw.asem");
    let unit = archsem_lang::compile("psadbw.asem", &source)
        .unwrap_or_else(|d| panic!("psadbw.asem must compile:\n{}", d.render()));
    let program = unit
        .programs
        .iter()
        .find(|program| program.route == "PSADBW")
        .expect("PSADBW present");

    assert_eq!(program.program.slot_count(), 16);
    assert_eq!(
        format!("{}", display_sem_program(&program.program.as_program())),
        expected_psadbw(),
        "PSADBW stream mismatch"
    );
    assert_eq!(unit.programs.len(), 1);
}
