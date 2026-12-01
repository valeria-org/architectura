//! Exact stream parity for the polynomial carry-less multiply routes.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use archsem_core::{BinOp, UnOp};

type Expr = ImmExprRef<'static>;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn leak(expr: Expr) -> &'static Expr {
    Box::leak(Box::new(expr))
}

fn leak_ops(ops: Vec<MicroOpRef<'static>>) -> &'static [MicroOpRef<'static>] {
    Box::leak(ops.into_boxed_slice())
}

fn lit(value: i64) -> Expr {
    Expr::Lit(value)
}

fn lane() -> Expr {
    Expr::Lane
}

fn width() -> Expr {
    Expr::OperandWidth(0)
}

fn imm(operand: i64) -> Expr {
    Expr::ImmOfOperand(operand as u8)
}

fn add(a: Expr, b: Expr) -> Expr {
    Expr::Add(leak(a), leak(b))
}

fn mul(a: Expr, b: Expr) -> Expr {
    Expr::Mul(leak(a), leak(b))
}

fn and(a: Expr, b: Expr) -> Expr {
    Expr::And(leak(a), leak(b))
}

fn shr(a: Expr, b: Expr) -> Expr {
    Expr::Shr(leak(a), leak(b))
}

fn expected(op_width: Expr, lhs_op: u8, rhs_op: u8, imm_op: u8, count: Expr) -> String {
    let body = leak_ops(vec![
        MicroOpRef::VExtract {
            dst: 5,
            vec: 0,
            lane: add(
                mul(lit(2), shr(lane(), lit(6))),
                and(imm(imm_op as i64), lit(1)),
            ),
            elem_bits: lit(64),
        },
        MicroOpRef::VExtract {
            dst: 6,
            vec: 1,
            lane: add(
                mul(lit(2), shr(lane(), lit(6))),
                and(shr(imm(imm_op as i64), lit(4)), lit(1)),
            ),
            elem_bits: lit(64),
        },
        MicroOpRef::Zext {
            dst: 7,
            a: 5,
            w: lit(128),
        },
        MicroOpRef::Zext {
            dst: 8,
            a: 6,
            w: lit(128),
        },
        MicroOpRef::Const {
            dst: 9,
            val: and(lane(), lit(63)),
            w: lit(128),
        },
        MicroOpRef::BinOp {
            dst: 10,
            op: BinOp::Shl,
            a: 7,
            b: 9,
            w: lit(128),
        },
        MicroOpRef::BinOp {
            dst: 11,
            op: BinOp::LShr,
            a: 8,
            b: 9,
            w: lit(128),
        },
        MicroOpRef::BinOp {
            dst: 12,
            op: BinOp::And,
            a: 11,
            b: 3,
            w: lit(128),
        },
        // was a subtraction from a zero constant
        MicroOpRef::UnOp {
            dst: 13,
            op: UnOp::Neg,
            a: 12,
            w: lit(128),
        },
        MicroOpRef::BinOp {
            dst: 14,
            op: BinOp::And,
            a: 10,
            b: 13,
            w: lit(128),
        },
        MicroOpRef::VExtract {
            dst: 15,
            vec: 2,
            lane: shr(lane(), lit(6)),
            elem_bits: lit(128),
        },
        MicroOpRef::BinOp {
            dst: 16,
            op: BinOp::Xor,
            a: 15,
            b: 14,
            w: lit(128),
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 16,
            lane: shr(lane(), lit(6)),
        },
    ]);
    let ops = leak_ops(vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: lhs_op,
            w: op_width,
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: rhs_op,
            w: op_width,
        },
        MicroOpRef::Const {
            dst: 2,
            val: lit(0),
            w: op_width,
        },
        MicroOpRef::Const {
            dst: 3,
            val: lit(1),
            w: lit(128),
        },
        MicroOpRef::Unroll { count, body },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]);
    format!("{}", display_sem_program(&SemProgramRef::new(17, ops)))
}

fn module_body(text: &str) -> String {
    let normalized = text.replace("\r\n", "\n");
    normalized[normalized.find("//! ").expect("generated module header")..].to_string()
}

#[test]
fn checked_in_module_is_reproducible_from_asem() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/polynomial_crypto.asem"))
        .expect("read polynomial_crypto.asem");
    let checked_in = std::fs::read_to_string(
        root.join("archsem-x86/src/generated/polynomial_crypto_programs.rs"),
    )
    .expect("read polynomial_crypto_programs.rs");
    let generated = archsem_lang::compile_to_rust("polynomial_crypto.asem", &source)
        .unwrap_or_else(|d| panic!("polynomial_crypto.asem must compile:\n{}", d.render()));
    assert_eq!(module_body(&generated), module_body(&checked_in));
}

#[test]
fn pclmul_routes_preserve_exact_handwritten_streams() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/polynomial_crypto.asem"))
        .expect("read polynomial_crypto.asem");
    let unit = archsem_lang::compile("polynomial_crypto.asem", &source).unwrap_or_else(|d| {
        panic!(
            "polynomial_crypto.asem must compile and verify:\n{}",
            d.render()
        )
    });
    for (route, expected_stream, slots) in [
        ("PCLMULQDQ", expected(lit(128), 0, 1, 2, lit(64)), 17),
        (
            "VPCLMULQDQ",
            expected(width(), 1, 2, 3, shr(width(), lit(1))),
            17,
        ),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(program.program.slot_count(), slots, "{route} slot count");
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected_stream,
            "{route} differs from the exact handwritten stream"
        );
    }
    assert_eq!(unit.programs.len(), 2);
}
