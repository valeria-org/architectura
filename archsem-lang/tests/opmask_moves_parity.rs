//! Exact parity for the AVX-512 mask/vector conversion family.
//!
//! The expected programs mirror `vpmov2m!` and `vpmovm2!` in
//! `archsem-x86/src/programs.rs`, including their slot counts, operand-width
//! expressions, per-lane unrolls, and final unmasked `WriteOp` operations.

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

fn expected_vpmov2m(elem_bits: i64, log2_lanes: i64, sign_bit: i64) -> String {
    let source_width = ImmExprRef::OperandWidth(1);
    // A `Lit` of a runtime value is not const-promotable, so it needs a
    // binding to outlive the statement on the 1.88 MSRV.
    let lane_shift = ImmExprRef::Lit(log2_lanes);
    let lane_count = ImmExprRef::Shr(&source_width, &lane_shift);
    let body = [
        MicroOpRef::VExtract {
            dst: 3,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::BinOp {
            dst: 4,
            op: BinOp::LShr,
            a: 3,
            b: 2,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Zext {
            dst: 5,
            a: 4,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Const {
            dst: 6,
            val: ImmExprRef::Lane,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 7,
            op: BinOp::Shl,
            a: 5,
            b: 6,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 1,
            op: BinOp::Or,
            a: 1,
            b: 7,
            w: ImmExprRef::Lit(64),
        },
    ];
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: source_width,
        },
        MicroOpRef::Const {
            dst: 1,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(sign_bit),
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Unroll {
            count: lane_count,
            body: &body,
        },
        MicroOpRef::WriteOp { op: 0, src: 1 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(8, &ops)))
}

fn expected_vpmovm2(elem_bits: i64, log2_lanes: i64) -> String {
    let destination_width = ImmExprRef::OperandWidth(0);
    // A `Lit` of a runtime value is not const-promotable, so it needs a
    // binding to outlive the statement on the 1.88 MSRV.
    let lane_shift = ImmExprRef::Lit(log2_lanes);
    let lane_count = ImmExprRef::Shr(&destination_width, &lane_shift);
    let body = [
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lane,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 3,
            op: BinOp::LShr,
            a: 0,
            b: 2,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Trunc {
            dst: 4,
            a: 3,
            w: ImmExprRef::Lit(1),
        },
        MicroOpRef::Sext {
            dst: 5,
            a: 4,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VInsert {
            dst: 1,
            vec: 1,
            elem: 5,
            lane: ImmExprRef::Lane,
        },
    ];
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Const {
            dst: 1,
            val: ImmExprRef::Lit(0),
            w: destination_width,
        },
        MicroOpRef::Unroll {
            count: lane_count,
            body: &body,
        },
        MicroOpRef::WriteOp { op: 0, src: 1 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(6, &ops)))
}

#[test]
fn opmask_moves_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/opmask_moves.asem"))
        .expect("read opmask_moves.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/opmask_moves_programs.rs"))
            .expect("read opmask_moves_programs.rs");

    let generated =
        archsem_lang::compile_to_rust("opmask_moves.asem", &source).unwrap_or_else(|diagnostics| {
            panic!("opmask_moves.asem must compile:\n{}", diagnostics.render())
        });

    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "generated opmask_moves module diverges; regenerate with archsemc build --emit rust --write"
    );
}

#[test]
fn each_route_preserves_the_handwritten_stream() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/opmask_moves.asem"))
        .expect("read opmask_moves.asem");
    let unit = archsem_lang::compile("opmask_moves.asem", &source)
        .unwrap_or_else(|diagnostics| panic!("must compile:\n{}", diagnostics.render()));

    for (route, elem_bits, log2_lanes, sign_bit) in [
        ("VPMOVB2M", 8, 3, 7),
        ("VPMOVW2M", 16, 4, 15),
        ("VPMOVD2M", 32, 5, 31),
        ("VPMOVQ2M", 64, 6, 63),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(program.program.slot_count(), 8, "{route} slot count");
        assert_eq!(program.program.ops().len(), 6, "{route} top-level op count");
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected_vpmov2m(elem_bits, log2_lanes, sign_bit),
            "{route} stream mismatch"
        );
    }

    for (route, elem_bits, log2_lanes) in [
        ("VPMOVM2B", 8, 3),
        ("VPMOVM2W", 16, 4),
        ("VPMOVM2D", 32, 5),
        ("VPMOVM2Q", 64, 6),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(program.program.slot_count(), 6, "{route} slot count");
        assert_eq!(program.program.ops().len(), 5, "{route} top-level op count");
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected_vpmovm2(elem_bits, log2_lanes),
            "{route} stream mismatch"
        );
    }

    assert_eq!(unit.programs.len(), 8);
}
