//! Exact parity for the packed unsigned-average family.
//!
//! The expected streams intentionally spell out all twelve slots and every
//! lane-body micro-op from the former `packed_avg!` macro in programs.rs.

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

fn packed_avg(elem_bits: i64, wide_bits: i64, lanes: i64) -> String {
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
        MicroOpRef::Zext {
            dst: 5,
            a: 3,
            w: ImmExprRef::Lit(wide_bits),
        },
        MicroOpRef::Zext {
            dst: 6,
            a: 4,
            w: ImmExprRef::Lit(wide_bits),
        },
        MicroOpRef::BinOp {
            dst: 7,
            op: BinOp::Add,
            a: 5,
            b: 6,
            w: ImmExprRef::Lit(wide_bits),
        },
        MicroOpRef::BinOp {
            dst: 9,
            op: BinOp::Add,
            a: 7,
            b: 8,
            w: ImmExprRef::Lit(wide_bits),
        },
        MicroOpRef::BinOp {
            dst: 10,
            op: BinOp::LShr,
            a: 9,
            b: 8,
            w: ImmExprRef::Lit(wide_bits),
        },
        MicroOpRef::Trunc {
            dst: 11,
            a: 10,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 11,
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
            dst: 8,
            val: ImmExprRef::Lit(1),
            w: ImmExprRef::Lit(wide_bits),
        },
        MicroOpRef::Unroll {
            count: ImmExprRef::Lit(lanes),
            body: &body,
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(12, &ops)))
}

#[test]
fn packed_avg_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/packed_avg.asem"))
        .expect("read packed_avg.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/packed_avg_programs.rs"))
            .expect("read packed_avg_programs.rs");

    let generated = archsem_lang::compile_to_rust("packed_avg.asem", &source)
        .unwrap_or_else(|d| panic!("packed_avg.asem must compile:\n{}", d.render()));
    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "generated packed_avg module diverges; regenerate with archsemc build --emit rust --write"
    );
}

#[test]
fn each_route_is_the_exact_packed_average_structure() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/packed_avg.asem"))
        .expect("read packed_avg.asem");
    let unit = archsem_lang::compile("packed_avg.asem", &source)
        .unwrap_or_else(|d| panic!("packed_avg.asem must compile:\n{}", d.render()));

    for (route, expected) in [
        ("PAVGB", packed_avg(8, 16, 16)),
        ("PAVGW", packed_avg(16, 32, 8)),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected,
            "{route} is not the expected packed-average stream"
        );
    }
    assert_eq!(unit.programs.len(), 2);
}
