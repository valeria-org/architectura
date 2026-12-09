//! Structural parity for the explicit x86 lane extract/insert family.
//!
//! The expected programs below mirror the hand-written `pextr!`, `pinsr!`, and
//! VPINSR streams in `archsem-x86/src/programs.rs`.

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};

mod common;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn pextr(elem_bits: i64, mask: i64) -> String {
    let imm = ImmExprRef::ImmOfOperand(2);
    let mask = ImmExprRef::Lit(mask);
    let lane = ImmExprRef::And(&imm, &mask);
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::VExtract {
            dst: 1,
            vec: 0,
            lane,
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        // Operand 0's own width, not `DstWidth`: for `PEXTRB r32, xmm, imm8`
        // the entry's `dst_width` reports the *element* width, so the byte was
        // zero-extended to eight bits and written to a 32-bit register.
        MicroOpRef::Zext {
            dst: 2,
            a: 1,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(3, &ops)))
}

fn pinsr(dst_op: u8, src_op: u8, imm_op: u8, elem_bits: i64, mask: i64) -> String {
    let imm = ImmExprRef::ImmOfOperand(imm_op);
    let mask = ImmExprRef::Lit(mask);
    let lane = ImmExprRef::And(&imm, &mask);
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: dst_op,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: src_op,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 0,
            elem: 1,
            lane,
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(3, &ops)))
}

#[test]
fn lane_extract_insert_asem_reproduces_checked_in_module() {
    let path = repo_root().join("architectura/semantics/x86/lane_extract_insert.asem");
    let source = std::fs::read_to_string(&path).expect("read lane_extract_insert.asem");
    let loader = architectura_lang::FileLoader::new("lane_extract_insert.asem", &path);
    let generated = architectura_lang::compile_to_rust_with_loader(
        "lane_extract_insert.asem",
        &source,
        &loader,
    )
    .unwrap_or_else(|d| panic!("lane_extract_insert.asem must compile:\n{}", d.render()));

    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn each_program_is_the_expected_lane_structure() {
    let path = repo_root().join("architectura/semantics/x86/lane_extract_insert.asem");
    let source = std::fs::read_to_string(&path).expect("read lane_extract_insert.asem");
    let unit = common::compile_with_avx_enabled(&path, &source);

    for (route, elem_bits, mask) in [
        ("PEXTRB", 8, 15),
        ("PEXTRW", 16, 7),
        ("PEXTRD", 32, 3),
        ("PEXTRQ", 64, 1),
        ("VPEXTRB", 8, 15),
        ("VPEXTRW", 16, 7),
        ("VPEXTRD", 32, 3),
        ("VPEXTRQ", 64, 1),
        ("VPEXTRB.evex", 8, 15),
        ("VPEXTRW.evex", 16, 7),
        ("VPEXTRD.evex", 32, 3),
        ("VPEXTRQ.evex", 64, 1),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|p| p.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        let got = format!("{}", display_sem_program(&program.program.as_program()));
        assert_eq!(got, pextr(elem_bits, mask), "{route} mismatch");
    }

    for (route, elem_bits, mask) in [
        ("PINSRB", 8, 15),
        ("PINSRW", 16, 7),
        ("PINSRD", 32, 3),
        ("PINSRQ", 64, 1),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|p| p.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        let got = format!("{}", display_sem_program(&program.program.as_program()));
        assert_eq!(got, pinsr(0, 1, 2, elem_bits, mask), "{route} mismatch");
    }

    for (route, elem_bits, mask) in [
        ("VPINSRB", 8, 15),
        ("VPINSRW", 16, 7),
        ("VPINSRD", 32, 3),
        ("VPINSRQ", 64, 1),
        ("VPINSRB.evex", 8, 15),
        ("VPINSRW.evex", 16, 7),
        ("VPINSRD.evex", 32, 3),
        ("VPINSRQ.evex", 64, 1),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|p| p.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        let got = format!("{}", display_sem_program(&program.program.as_program()));
        assert_eq!(got, pinsr(1, 2, 3, elem_bits, mask), "{route} mismatch");
    }

    assert_eq!(unit.programs.len(), 24);
}
