//! Structural parity for the immediate SIMD blend family.
//!
//! The expected streams mirror the former `blend_sse!` and `blend_avx!`
//! macros in archsem-x86/src/programs.rs, including seven allocated slots,
//! per-lane immediate selection, SSE plain writes, AVX masked writes, and the
//! 128-bit-lane immediate index used by VPBLENDW.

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

fn leaked(expr: ImmExprRef<'static>) -> &'static ImmExprRef<'static> {
    Box::leak(Box::new(expr))
}

fn lit(value: i64) -> &'static ImmExprRef<'static> {
    leaked(ImmExprRef::Lit(value))
}

fn immediate_bit(operand: u8, shift: &'static ImmExprRef<'static>) -> ImmExprRef<'static> {
    let immediate = leaked(ImmExprRef::ImmOfOperand(operand));
    let shifted = leaked(ImmExprRef::Shr(immediate, shift));
    ImmExprRef::And(shifted, lit(1))
}

fn expected_sse(elem_bits: i64, lanes: i64) -> String {
    let lane = leaked(ImmExprRef::Lane);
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
        MicroOpRef::Const {
            dst: 5,
            val: immediate_bit(2, lane),
            w: ImmExprRef::Lit(1),
        },
        MicroOpRef::Select {
            dst: 6,
            cond: 5,
            a: 4,
            b: 3,
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 6,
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
            count: ImmExprRef::Lit(lanes),
            body: &body,
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(7, &ops)))
}

fn expected_avx(elem_bits: i64, log2_lanes: i64, word_immediate_index: bool) -> String {
    let width = ImmExprRef::OperandWidth(0);
    let lanes = ImmExprRef::Shr(leaked(width), lit(log2_lanes));
    let shift = if word_immediate_index {
        let lane = leaked(ImmExprRef::Lane);
        leaked(ImmExprRef::And(lane, lit(7)))
    } else {
        leaked(ImmExprRef::Lane)
    };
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
        MicroOpRef::Const {
            dst: 5,
            val: immediate_bit(3, shift),
            w: ImmExprRef::Lit(1),
        },
        MicroOpRef::Select {
            dst: 6,
            cond: 5,
            a: 4,
            b: 3,
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 6,
            lane: ImmExprRef::Lane,
        },
    ];
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: width,
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 2,
            w: width,
        },
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(0),
            w: width,
        },
        MicroOpRef::Unroll {
            count: lanes,
            body: &body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: ImmExprRef::Shr(leaked(width), lit(log2_lanes)),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(7, &ops)))
}

#[test]
fn blend_sse_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/blend_sse.asem"))
        .expect("read blend_sse.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/blend_sse_programs.rs"))
            .expect("read blend_sse_programs.rs");

    let generated = archsem_lang::compile_to_rust("blend_sse.asem", &source)
        .unwrap_or_else(|d| panic!("blend_sse.asem must compile:\n{}", d.render()));

    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "generated blend_sse module diverges; regenerate with archsemc build --emit rust --write"
    );
}

#[test]
fn each_route_is_the_exact_seven_slot_blend_structure() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/blend_sse.asem"))
        .expect("read blend_sse.asem");
    let unit = archsem_lang::compile("blend_sse.asem", &source)
        .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));

    for (route, elem_bits, lanes) in [("PBLENDW", 16, 8), ("BLENDPS", 32, 4), ("BLENDPD", 64, 2)] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(program.program.slot_count(), 7, "{route} slot count");
        assert_eq!(program.program.ops().len(), 6, "{route} op count");
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected_sse(elem_bits, lanes),
            "{route} stream mismatch"
        );
    }

    for (route, elem_bits, log2_lanes, word_immediate_index) in [
        ("VPBLENDD", 32, 5, false),
        ("VBLENDPS", 32, 5, false),
        ("VBLENDPD", 64, 6, false),
        ("VPBLENDW", 16, 4, true),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(program.program.slot_count(), 7, "{route} slot count");
        assert_eq!(program.program.ops().len(), 6, "{route} op count");
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected_avx(elem_bits, log2_lanes, word_immediate_index),
            "{route} stream mismatch"
        );
    }

    assert_eq!(unit.programs.len(), 7);
}
