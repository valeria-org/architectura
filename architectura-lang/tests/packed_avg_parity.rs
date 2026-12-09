//! Exact parity for the packed unsigned-average family.
//!
//! The expected streams intentionally spell out all twelve slots and every
//! lane-body micro-op from the former `packed_avg!` macro in programs.rs.

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use architectura_core::BinOp;

mod common;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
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
    let path = repo_root().join("architectura/semantics/x86/packed_avg.asem");
    let source = std::fs::read_to_string(&path).expect("read packed_avg.asem");
    let name = "packed_avg.asem";
    let loader = architectura_lang::FileLoader::new(name, &path);
    let generated = architectura_lang::compile_to_rust_with_loader(name, &source, &loader)
        .unwrap_or_else(|d| panic!("{name} must compile:\n{}", d.render()));
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn each_route_is_the_exact_packed_average_structure() {
    let path = repo_root().join("architectura/semantics/x86/packed_avg.asem");
    let source = std::fs::read_to_string(&path).expect("read packed_avg.asem");
    let unit = common::compile_with_avx_enabled(&path, &source);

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
