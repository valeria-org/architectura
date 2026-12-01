//! Structural parity for the PALIGNR/VPALIGNR byte-align family.
//!
//! The expected streams mirror the former `palignr!` macro and its two
//! statics in archsem-x86/src/programs.rs, including all 13 slots, immediate
//! lane arithmetic, source ordering, unsigned bounds checks, zero selects,
//! and the SSE versus AVX write forms.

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

fn leaked(expr: ImmExprRef<'static>) -> &'static ImmExprRef<'static> {
    Box::leak(Box::new(expr))
}

fn lit(value: i64) -> &'static ImmExprRef<'static> {
    leaked(ImmExprRef::Lit(value))
}

fn immediate_shift(operand: u8) -> ImmExprRef<'static> {
    ImmExprRef::Add(
        leaked(ImmExprRef::ImmOfOperand(operand)),
        leaked(ImmExprRef::And(leaked(ImmExprRef::Lane), lit(15))),
    )
}

fn byte_lane(operand: u8) -> ImmExprRef<'static> {
    ImmExprRef::Add(
        leaked(ImmExprRef::Sub(
            leaked(ImmExprRef::Lane),
            leaked(ImmExprRef::And(leaked(ImmExprRef::Lane), lit(15))),
        )),
        leaked(ImmExprRef::And(leaked(immediate_shift(operand)), lit(15))),
    )
}

fn expected(
    operand1: u8,
    operand2: u8,
    immediate: u8,
    width: ImmExprRef<'static>,
    avx: bool,
) -> String {
    let lane_count = if avx {
        ImmExprRef::Shr(leaked(width), lit(3))
    } else {
        ImmExprRef::Lit(16)
    };
    let body = [
        MicroOpRef::Const {
            dst: 3,
            val: immediate_shift(immediate),
            w: ImmExprRef::Lit(16),
        },
        MicroOpRef::VExtract {
            dst: 4,
            vec: 1,
            lane: byte_lane(immediate),
            elem_bits: ImmExprRef::Lit(8),
        },
        MicroOpRef::VExtract {
            dst: 5,
            vec: 0,
            lane: byte_lane(immediate),
            elem_bits: ImmExprRef::Lit(8),
        },
        MicroOpRef::Cmp {
            dst: 7,
            op: CmpOp::ULt,
            a: 3,
            b: 6,
        },
        MicroOpRef::Cmp {
            dst: 9,
            op: CmpOp::ULt,
            a: 3,
            b: 8,
        },
        MicroOpRef::Select {
            dst: 11,
            cond: 9,
            a: 5,
            b: 10,
        },
        MicroOpRef::Select {
            dst: 12,
            cond: 7,
            a: 4,
            b: 11,
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 12,
            lane: ImmExprRef::Lane,
        },
    ];

    // Loop-invariant constants live before the unroll now, in both encodings.
    let hoisted = [
        MicroOpRef::Const {
            dst: 6,
            val: ImmExprRef::Lit(16),
            w: ImmExprRef::Lit(16),
        },
        MicroOpRef::Const {
            dst: 8,
            val: ImmExprRef::Lit(32),
            w: ImmExprRef::Lit(16),
        },
        MicroOpRef::Const {
            dst: 10,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(8),
        },
    ];
    let mut ops = vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: operand1,
            w: width,
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: operand2,
            w: width,
        },
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(0),
            w: width,
        },
    ];
    ops.extend_from_slice(&hoisted);
    ops.push(MicroOpRef::Unroll {
        count: lane_count,
        body: &body,
    });
    if avx {
        ops.push(MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
            elem_bits: ImmExprRef::Lit(8),
            lanes: ImmExprRef::Shr(leaked(width), lit(3)),
        });
    } else {
        ops.push(MicroOpRef::WriteOp { op: 0, src: 2 });
    }
    ops.push(MicroOpRef::Return(EffectSpecRef::FallThrough));
    format!("{}", display_sem_program(&SemProgramRef::new(13, &ops)))
}

#[test]
fn palignr_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/palignr.asem"))
        .expect("read palignr.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/palignr_programs.rs"))
            .expect("read palignr_programs.rs");

    let generated = archsem_lang::compile_to_rust("palignr.asem", &source)
        .unwrap_or_else(|d| panic!("palignr.asem must compile:\n{}", d.render()));

    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "generated palignr module diverges; regenerate with archsemc build --emit rust --write"
    );
}

#[test]
fn palignr_routes_have_exact_thirteen_slot_streams() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/palignr.asem"))
        .expect("read palignr.asem");
    let unit = archsem_lang::compile("palignr.asem", &source)
        .unwrap_or_else(|d| panic!("palignr.asem must compile:\n{}", d.render()));

    let sse = unit
        .programs
        .iter()
        .find(|program| program.route == "PALIGNR")
        .expect("PALIGNR route present");
    assert_eq!(sse.program.slot_count(), 13);
    assert_eq!(
        format!("{}", display_sem_program(&sse.program.as_program())),
        expected(0, 1, 2, ImmExprRef::Lit(128), false),
        "PALIGNR stream mismatch"
    );

    let avx = unit
        .programs
        .iter()
        .find(|program| program.route == "VPALIGNR")
        .expect("VPALIGNR route present");
    let width = ImmExprRef::OperandWidth(0);
    assert_eq!(avx.program.slot_count(), 13);
    assert_eq!(
        format!("{}", display_sem_program(&avx.program.as_program())),
        expected(1, 2, 3, width, true),
        "VPALIGNR stream mismatch"
    );
}
