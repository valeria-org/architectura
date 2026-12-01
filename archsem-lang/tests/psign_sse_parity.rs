//! Structural parity for the PSIGNB/W/D and VPSIGNB/W/D family.
//!
//! The expected streams mirror the former `psign!` macro and statics in
//! `archsem-x86/src/programs.rs`, including the eleven-slot allocation,
//! signed comparisons, select ordering, and plain writeback.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use archsem_core::CmpOp;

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

fn expected<'a>(
    width: ImmExprRef<'a>,
    lanes: ImmExprRef<'a>,
    elem_bits: i64,
    op1: u8,
    op2: u8,
) -> String {
    let body = [
        MicroOpRef::VExtract {
            dst: 3,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VExtract {
            dst: 4,
            vec: 1,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::UnOp {
            dst: 6,
            op: archsem_core::UnOp::Neg,
            a: 3,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Cmp {
            dst: 7,
            op: CmpOp::SLt,
            a: 4,
            b: 5,
        },
        MicroOpRef::Cmp {
            dst: 8,
            op: CmpOp::Eq,
            a: 4,
            b: 5,
        },
        MicroOpRef::Select {
            dst: 9,
            cond: 7,
            a: 6,
            b: 3,
        },
        MicroOpRef::Select {
            dst: 10,
            cond: 8,
            a: 5,
            b: 9,
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 10,
            lane: ImmExprRef::Lane,
        },
    ];
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: op1,
            w: width,
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: op2,
            w: width,
        },
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(0),
            w: width,
        },
        MicroOpRef::Const {
            dst: 5,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Unroll {
            count: lanes,
            body: &body,
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(11, &ops)))
}

fn expected_sse(elem_bits: i64, lanes: i64) -> String {
    expected(
        ImmExprRef::Lit(128),
        ImmExprRef::Lit(lanes),
        elem_bits,
        0,
        1,
    )
}

fn expected_avx(elem_bits: i64, log2_lanes: i64) -> String {
    let width = ImmExprRef::OperandWidth(0);
    let log2 = ImmExprRef::Lit(log2_lanes);
    let lanes = ImmExprRef::Shr(&width, &log2);
    expected(width, lanes, elem_bits, 1, 2)
}

#[test]
fn psign_sse_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/psign_sse.asem"))
        .expect("read psign_sse.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/psign_sse_programs.rs"))
            .expect("read psign_sse_programs.rs");

    let generated = archsem_lang::compile_to_rust("psign_sse.asem", &source)
        .unwrap_or_else(|d| panic!("psign_sse.asem must compile:\n{}", d.render()));
    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "generated psign_sse module diverges; regenerate with archsemc build --emit rust --write"
    );
}

#[test]
fn each_route_is_the_exact_psign_structure() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/psign_sse.asem"))
        .expect("read psign_sse.asem");
    let unit = archsem_lang::compile("psign_sse.asem", &source)
        .unwrap_or_else(|d| panic!("psign_sse.asem must compile:\n{}", d.render()));

    for (route, expected) in [
        ("PSIGNB", expected_sse(8, 16)),
        ("PSIGNW", expected_sse(16, 8)),
        ("PSIGND", expected_sse(32, 4)),
        ("VPSIGNB", expected_avx(8, 3)),
        ("VPSIGNW", expected_avx(16, 4)),
        ("VPSIGND", expected_avx(32, 5)),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(program.program.slot_count(), 11, "{route} slot count");
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected,
            "{route} stream mismatch"
        );
    }
    assert_eq!(unit.programs.len(), 6);
}
