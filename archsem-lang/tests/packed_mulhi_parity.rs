//! Exact parity for the SSE widening packed-multiply family.
//!
//! The expected streams intentionally spell out the nine-slot PMULHW/
//! PMULHUW bodies and the six-slot PMULUDQ body from the former handwritten
//! definitions in `archsem-x86/src/programs.rs`.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use archsem_core::BinOp;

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

fn packed_mulhi(wide_op: BinOp) -> String {
    let body = [
        MicroOpRef::VExtract {
            dst: 3,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(16),
        },
        MicroOpRef::VExtract {
            dst: 4,
            vec: 1,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(16),
        },
        MicroOpRef::BinOp {
            dst: 5,
            op: wide_op,
            a: 3,
            b: 4,
            w: ImmExprRef::Lit(16),
        },
        MicroOpRef::BinOp {
            dst: 7,
            op: BinOp::LShr,
            a: 5,
            b: 6,
            w: ImmExprRef::Lit(32),
        },
        MicroOpRef::Trunc {
            dst: 8,
            a: 7,
            w: ImmExprRef::Lit(16),
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 8,
            lane: ImmExprRef::Lane,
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
            dst: 6,
            val: ImmExprRef::Lit(16),
            w: ImmExprRef::Lit(32),
        },
        MicroOpRef::Unroll {
            count: ImmExprRef::Lit(8),
            body: &body,
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(9, &ops)))
}

fn pmuludq() -> String {
    let body = [
        MicroOpRef::VExtract {
            dst: 3,
            vec: 0,
            lane: ImmExprRef::Mul(&ImmExprRef::Lane, &ImmExprRef::Lit(2)),
            elem_bits: ImmExprRef::Lit(32),
        },
        MicroOpRef::VExtract {
            dst: 4,
            vec: 1,
            lane: ImmExprRef::Mul(&ImmExprRef::Lane, &ImmExprRef::Lit(2)),
            elem_bits: ImmExprRef::Lit(32),
        },
        MicroOpRef::BinOp {
            dst: 5,
            op: BinOp::MulWideU,
            a: 3,
            b: 4,
            w: ImmExprRef::Lit(32),
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 5,
            lane: ImmExprRef::Lane,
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
        MicroOpRef::Unroll {
            count: ImmExprRef::Lit(2),
            body: &body,
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(6, &ops)))
}

#[test]
fn packed_mulhi_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/packed_mulhi.asem"))
        .expect("read packed_mulhi.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/packed_mulhi_programs.rs"))
            .expect("read packed_mulhi_programs.rs");

    let generated = archsem_lang::compile_to_rust("packed_mulhi.asem", &source)
        .unwrap_or_else(|d| panic!("packed_mulhi.asem must compile:\n{}", d.render()));
    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "generated packed_mulhi module diverges; regenerate with archsemc build --emit rust --write"
    );
}

#[test]
fn each_route_is_the_exact_packed_widening_multiply_structure() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/packed_mulhi.asem"))
        .expect("read packed_mulhi.asem");
    let unit = archsem_lang::compile("packed_mulhi.asem", &source)
        .unwrap_or_else(|d| panic!("packed_mulhi.asem must compile and verify:\n{}", d.render()));

    for (route, expected) in [
        ("PMULHW", packed_mulhi(BinOp::MulWideS)),
        ("PMULHUW", packed_mulhi(BinOp::MulWideU)),
        ("PMULUDQ", pmuludq()),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected,
            "{route} is not the expected packed widening-multiply stream"
        );
    }
    assert_eq!(unit.programs.len(), 3);
}
