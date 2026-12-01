//! Structural parity for the explicit x86 lane extract/insert family.
//!
//! The expected programs below mirror the hand-written `pextr!`, `pinsr!`, and
//! VPINSR streams in `archsem-x86/src/programs.rs`.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};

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
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/lane_extract_insert.asem"))
        .expect("read lane_extract_insert.asem");
    let checked_in = std::fs::read_to_string(
        root.join("archsem-x86/src/generated/lane_extract_insert_programs.rs"),
    )
    .expect("read lane_extract_insert_programs.rs");

    let generated = archsem_lang::compile_to_rust("lane_extract_insert.asem", &source)
        .unwrap_or_else(|d| panic!("lane_extract_insert.asem must compile:\n{}", d.render()));

    let (generated_body, checked_body) = (module_body(&generated), module_body(&checked_in));
    assert_eq!(
        generated_body, checked_body,
        "generated lane extract/insert module diverges; regenerate with archsemc build --emit rust --write"
    );
}

#[test]
fn each_program_is_the_expected_lane_structure() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/lane_extract_insert.asem"))
        .expect("read lane_extract_insert.asem");
    let unit = archsem_lang::compile("lane_extract_insert.asem", &source)
        .unwrap_or_else(|d| panic!("lane_extract_insert.asem must compile:\n{}", d.render()));

    for (route, elem_bits, mask) in [
        ("PEXTRB", 8, 15),
        ("PEXTRW", 16, 7),
        ("PEXTRD", 32, 3),
        ("PEXTRQ", 64, 1),
        ("VPEXTRB", 8, 15),
        ("VPEXTRW", 16, 7),
        ("VPEXTRD", 32, 3),
        ("VPEXTRQ", 64, 1),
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
    ] {
        let program = unit
            .programs
            .iter()
            .find(|p| p.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        let got = format!("{}", display_sem_program(&program.program.as_program()));
        assert_eq!(got, pinsr(1, 2, 3, elem_bits, mask), "{route} mismatch");
    }

    assert_eq!(unit.programs.len(), 16);
}
