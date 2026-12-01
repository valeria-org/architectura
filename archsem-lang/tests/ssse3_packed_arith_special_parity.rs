//! Exact structural parity for the explicit SSSE3/SSE2 packed arithmetic and
//! special-lane streams migrated from archsem-x86/src/programs.rs.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use archsem_core::{BinOp, CmpOp};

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
    ImmExprRef::Lit(value)
}

fn lane() -> Expr {
    ImmExprRef::Lane
}

fn width() -> Expr {
    ImmExprRef::OperandWidth(0)
}

fn add(a: Expr, b: Expr) -> Expr {
    ImmExprRef::Add(leak(a), leak(b))
}

fn sub(a: Expr, b: Expr) -> Expr {
    ImmExprRef::Sub(leak(a), leak(b))
}

fn mul(a: Expr, b: Expr) -> Expr {
    ImmExprRef::Mul(leak(a), leak(b))
}

fn and(a: Expr, b: Expr) -> Expr {
    ImmExprRef::And(leak(a), leak(b))
}

fn shl(a: Expr, b: Expr) -> Expr {
    ImmExprRef::Shl(leak(a), leak(b))
}

fn shr(a: Expr, b: Expr) -> Expr {
    ImmExprRef::Shr(leak(a), leak(b))
}

fn module_body(text: &str) -> String {
    let normalized = text.replace("\r\n", "\n");
    let offset = normalized
        .find("//!")
        .expect("generated module must contain a module doc comment");
    normalized[offset..].to_string()
}

fn expected_pmaddwd(vex: bool) -> String {
    let read_width = if vex { width() } else { lit(128) };
    let first_operand = if vex { 1 } else { 0 };
    let second_operand = if vex { 2 } else { 1 };
    let body = leak_ops(vec![
        MicroOpRef::VExtract {
            dst: 3,
            vec: 0,
            lane: mul(lane(), lit(2)),
            elem_bits: lit(16),
        },
        MicroOpRef::VExtract {
            dst: 4,
            vec: 1,
            lane: mul(lane(), lit(2)),
            elem_bits: lit(16),
        },
        MicroOpRef::VExtract {
            dst: 5,
            vec: 0,
            lane: add(mul(lane(), lit(2)), lit(1)),
            elem_bits: lit(16),
        },
        MicroOpRef::VExtract {
            dst: 6,
            vec: 1,
            lane: add(mul(lane(), lit(2)), lit(1)),
            elem_bits: lit(16),
        },
        MicroOpRef::BinOp {
            dst: 7,
            op: BinOp::MulWideS,
            a: 3,
            b: 4,
            w: lit(16),
        },
        MicroOpRef::BinOp {
            dst: 8,
            op: BinOp::MulWideS,
            a: 5,
            b: 6,
            w: lit(16),
        },
        MicroOpRef::BinOp {
            dst: 9,
            op: BinOp::Add,
            a: 7,
            b: 8,
            w: lit(32),
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 9,
            lane: lane(),
        },
    ]);
    let count = if vex { shr(width(), lit(5)) } else { lit(4) };
    let mut ops = vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: first_operand,
            w: read_width,
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: second_operand,
            w: read_width,
        },
        MicroOpRef::Const {
            dst: 2,
            val: lit(0),
            w: read_width,
        },
        MicroOpRef::Unroll { count, body },
    ];
    if vex {
        ops.push(MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
            elem_bits: lit(32),
            lanes: shr(width(), lit(5)),
        });
    } else {
        ops.push(MicroOpRef::WriteOp { op: 0, src: 2 });
    }
    ops.push(MicroOpRef::Return(EffectSpecRef::FallThrough));
    format!(
        "{}",
        display_sem_program(&SemProgramRef::new(10, leak_ops(ops)))
    )
}

fn pmaddubsw_body() -> &'static [MicroOpRef<'static>] {
    leak_ops(vec![
        MicroOpRef::VExtract {
            dst: 3,
            vec: 0,
            lane: mul(lane(), lit(2)),
            elem_bits: lit(8),
        },
        MicroOpRef::VExtract {
            dst: 4,
            vec: 0,
            lane: add(mul(lane(), lit(2)), lit(1)),
            elem_bits: lit(8),
        },
        MicroOpRef::VExtract {
            dst: 5,
            vec: 1,
            lane: mul(lane(), lit(2)),
            elem_bits: lit(8),
        },
        MicroOpRef::VExtract {
            dst: 6,
            vec: 1,
            lane: add(mul(lane(), lit(2)), lit(1)),
            elem_bits: lit(8),
        },
        MicroOpRef::Zext {
            dst: 7,
            a: 3,
            w: lit(32),
        },
        MicroOpRef::Sext {
            dst: 8,
            a: 5,
            w: lit(32),
        },
        MicroOpRef::BinOp {
            dst: 9,
            op: BinOp::Mul,
            a: 7,
            b: 8,
            w: lit(32),
        },
        MicroOpRef::Zext {
            dst: 10,
            a: 4,
            w: lit(32),
        },
        MicroOpRef::Sext {
            dst: 11,
            a: 6,
            w: lit(32),
        },
        MicroOpRef::BinOp {
            dst: 12,
            op: BinOp::Mul,
            a: 10,
            b: 11,
            w: lit(32),
        },
        MicroOpRef::BinOp {
            dst: 13,
            op: BinOp::Add,
            a: 9,
            b: 12,
            w: lit(32),
        },
        MicroOpRef::Cmp {
            dst: 16,
            op: CmpOp::SGt,
            a: 13,
            b: 14,
        },
        MicroOpRef::Select {
            dst: 17,
            cond: 16,
            a: 14,
            b: 13,
        },
        MicroOpRef::Cmp {
            dst: 18,
            op: CmpOp::SLt,
            a: 17,
            b: 15,
        },
        MicroOpRef::Select {
            dst: 19,
            cond: 18,
            a: 15,
            b: 17,
        },
        MicroOpRef::Trunc {
            dst: 20,
            a: 19,
            w: lit(16),
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 20,
            lane: lane(),
        },
    ])
}

fn expected_pmaddubsw(vex: bool) -> String {
    let read_width = if vex { width() } else { lit(128) };
    let first_operand = if vex { 1 } else { 0 };
    let second_operand = if vex { 2 } else { 1 };
    let count = if vex { shr(width(), lit(4)) } else { lit(8) };
    let mut ops = vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: first_operand,
            w: read_width,
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: second_operand,
            w: read_width,
        },
        MicroOpRef::Const {
            dst: 2,
            val: lit(0),
            w: read_width,
        },
        // Lane-independent saturation bounds, hoisted out of the loop.
        MicroOpRef::Const {
            dst: 14,
            val: lit(32767),
            w: lit(32),
        },
        MicroOpRef::Const {
            dst: 15,
            val: lit(-32768),
            w: lit(32),
        },
        MicroOpRef::Unroll {
            count,
            body: pmaddubsw_body(),
        },
    ];
    if vex {
        ops.push(MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
            elem_bits: lit(16),
            lanes: shr(width(), lit(4)),
        });
    } else {
        ops.push(MicroOpRef::WriteOp { op: 0, src: 2 });
    }
    ops.push(MicroOpRef::Return(EffectSpecRef::FallThrough));
    format!(
        "{}",
        display_sem_program(&SemProgramRef::new(21, leak_ops(ops)))
    )
}

fn ph_index(elem128: i64, log2_half: i64, mask: i64) -> Expr {
    add(
        mul(shr(lane(), lit(log2_half)), lit(elem128)),
        mul(lit(2), and(lane(), lit(mask))),
    )
}

fn ph_output(elem128: i64, log2_half: i64, mask: i64) -> Expr {
    add(
        mul(shr(lane(), lit(log2_half)), lit(elem128)),
        and(lane(), lit(mask)),
    )
}

/// The lane geometry of one horizontal add/sub route. Seven of the eight
/// fields are `i64`, so they are named rather than positional.
struct PhaddShape {
    op: BinOp,
    elem_bits: i64,
    elem128: i64,
    log2_half: i64,
    mask: i64,
    half: i64,
    log2_lanes: i64,
    output_log2: i64,
}

fn expected_phadd(vex: bool, request: PhaddShape) -> String {
    let PhaddShape {
        op,
        elem_bits,
        elem128,
        log2_half,
        mask,
        half,
        log2_lanes,
        output_log2,
    } = request;

    let read_width = if vex { width() } else { lit(128) };
    let first_operand = if vex { 1 } else { 0 };
    let second_operand = if vex { 2 } else { 1 };
    let body = leak_ops(vec![
        MicroOpRef::VExtract {
            dst: 3,
            vec: 0,
            lane: ph_index(elem128, log2_half, mask),
            elem_bits: lit(elem_bits),
        },
        MicroOpRef::VExtract {
            dst: 4,
            vec: 0,
            lane: add(ph_index(elem128, log2_half, mask), lit(1)),
            elem_bits: lit(elem_bits),
        },
        MicroOpRef::BinOp {
            dst: 5,
            op,
            a: 3,
            b: 4,
            w: lit(elem_bits),
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 5,
            lane: ph_output(elem128, log2_half, mask),
        },
        MicroOpRef::VExtract {
            dst: 3,
            vec: 1,
            lane: ph_index(elem128, log2_half, mask),
            elem_bits: lit(elem_bits),
        },
        MicroOpRef::VExtract {
            dst: 4,
            vec: 1,
            lane: add(ph_index(elem128, log2_half, mask), lit(1)),
            elem_bits: lit(elem_bits),
        },
        MicroOpRef::BinOp {
            dst: 5,
            op,
            a: 3,
            b: 4,
            w: lit(elem_bits),
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 5,
            lane: add(ph_output(elem128, log2_half, mask), lit(half)),
        },
    ]);
    let count = if vex {
        shr(width(), lit(log2_lanes))
    } else if elem_bits == 16 {
        lit(4)
    } else {
        lit(2)
    };
    let mut ops = vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: first_operand,
            w: read_width,
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: second_operand,
            w: read_width,
        },
        MicroOpRef::Const {
            dst: 2,
            val: lit(0),
            w: read_width,
        },
        MicroOpRef::Unroll { count, body },
    ];
    if vex {
        ops.push(MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
            elem_bits: lit(elem_bits),
            lanes: shr(width(), lit(output_log2)),
        });
    } else {
        ops.push(MicroOpRef::WriteOp { op: 0, src: 2 });
    }
    ops.push(MicroOpRef::Return(EffectSpecRef::FallThrough));
    format!(
        "{}",
        display_sem_program(&SemProgramRef::new(6, leak_ops(ops)))
    )
}

fn sat_index() -> Expr {
    add(
        sub(lane(), and(lane(), lit(7))),
        mul(lit(2), and(lane(), lit(3))),
    )
}

fn expected_phadd_sat(vex: bool, op: BinOp) -> String {
    let read_width = if vex { width() } else { lit(128) };
    let first_operand = if vex { 1 } else { 0 };
    let second_operand = if vex { 2 } else { 1 };
    let body = leak_ops(vec![
        MicroOpRef::VExtract {
            dst: 3,
            vec: 0,
            lane: sat_index(),
            elem_bits: lit(16),
        },
        MicroOpRef::VExtract {
            dst: 4,
            vec: 0,
            lane: add(sat_index(), lit(1)),
            elem_bits: lit(16),
        },
        MicroOpRef::BinOp {
            dst: 5,
            op,
            a: 3,
            b: 4,
            w: lit(16),
        },
        MicroOpRef::VExtract {
            dst: 6,
            vec: 1,
            lane: sat_index(),
            elem_bits: lit(16),
        },
        MicroOpRef::VExtract {
            dst: 7,
            vec: 1,
            lane: add(sat_index(), lit(1)),
            elem_bits: lit(16),
        },
        MicroOpRef::BinOp {
            dst: 8,
            op,
            a: 6,
            b: 7,
            w: lit(16),
        },
        MicroOpRef::Const {
            dst: 9,
            val: and(lane(), lit(4)),
            w: lit(16),
        },
        MicroOpRef::Cmp {
            dst: 11,
            op: CmpOp::Eq,
            a: 9,
            b: 10,
        },
        MicroOpRef::Select {
            dst: 12,
            cond: 11,
            a: 5,
            b: 8,
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 12,
            lane: lane(),
        },
    ]);
    let count = if vex { shr(width(), lit(4)) } else { lit(8) };
    let mut ops = vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: first_operand,
            w: read_width,
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: second_operand,
            w: read_width,
        },
        MicroOpRef::Const {
            dst: 2,
            val: lit(0),
            w: read_width,
        },
        MicroOpRef::Const {
            dst: 10,
            val: lit(0),
            w: lit(16),
        },
        MicroOpRef::Unroll { count, body },
    ];
    if vex {
        ops.push(MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
            elem_bits: lit(16),
            lanes: shr(width(), lit(4)),
        });
    } else {
        ops.push(MicroOpRef::WriteOp { op: 0, src: 2 });
    }
    ops.push(MicroOpRef::Return(EffectSpecRef::FallThrough));
    format!(
        "{}",
        display_sem_program(&SemProgramRef::new(13, leak_ops(ops)))
    )
}

fn expected_mulhrsw(vex: bool) -> String {
    let read_width = if vex { width() } else { lit(128) };
    let first_operand = if vex { 1 } else { 0 };
    let second_operand = if vex { 2 } else { 1 };
    let body = leak_ops(vec![
        MicroOpRef::VExtract {
            dst: 3,
            vec: 0,
            lane: lane(),
            elem_bits: lit(16),
        },
        MicroOpRef::VExtract {
            dst: 4,
            vec: 1,
            lane: lane(),
            elem_bits: lit(16),
        },
        MicroOpRef::BinOp {
            dst: 5,
            op: BinOp::MulWideS,
            a: 3,
            b: 4,
            w: lit(16),
        },
        MicroOpRef::BinOp {
            dst: 7,
            op: BinOp::AShr,
            a: 5,
            b: 6,
            w: lit(32),
        },
        MicroOpRef::BinOp {
            dst: 9,
            op: BinOp::Add,
            a: 7,
            b: 8,
            w: lit(32),
        },
        MicroOpRef::BinOp {
            dst: 10,
            op: BinOp::AShr,
            a: 9,
            b: 8,
            w: lit(32),
        },
        MicroOpRef::Trunc {
            dst: 11,
            a: 10,
            w: lit(16),
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 11,
            lane: lane(),
        },
    ]);
    let count = if vex { shr(width(), lit(4)) } else { lit(8) };
    let mut ops = vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: first_operand,
            w: read_width,
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: second_operand,
            w: read_width,
        },
        MicroOpRef::Const {
            dst: 2,
            val: lit(0),
            w: read_width,
        },
        MicroOpRef::Const {
            dst: 6,
            val: lit(14),
            w: lit(32),
        },
        MicroOpRef::Const {
            dst: 8,
            val: lit(1),
            w: lit(32),
        },
        MicroOpRef::Unroll { count, body },
    ];
    if vex {
        ops.push(MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
            elem_bits: lit(16),
            lanes: shr(width(), lit(4)),
        });
    } else {
        ops.push(MicroOpRef::WriteOp { op: 0, src: 2 });
    }
    ops.push(MicroOpRef::Return(EffectSpecRef::FallThrough));
    format!(
        "{}",
        display_sem_program(&SemProgramRef::new(12, leak_ops(ops)))
    )
}

fn expected_pshufb(vex: bool) -> String {
    let read_width = if vex { width() } else { lit(128) };
    let first_operand = if vex { 1 } else { 0 };
    let second_operand = if vex { 2 } else { 1 };
    let body_width = read_width;
    let body = leak_ops(vec![
        MicroOpRef::VExtract {
            dst: 3,
            vec: 1,
            lane: lane(),
            elem_bits: lit(8),
        },
        MicroOpRef::BinOp {
            dst: 5,
            op: BinOp::And,
            a: 3,
            b: 4,
            w: lit(8),
        },
        MicroOpRef::Zext {
            dst: 6,
            a: 5,
            w: body_width,
        },
        MicroOpRef::BinOp {
            dst: 8,
            op: BinOp::Shl,
            a: 6,
            b: 7,
            w: body_width,
        },
        MicroOpRef::Const {
            dst: 9,
            val: shl(sub(lane(), and(lane(), lit(15))), lit(3)),
            w: body_width,
        },
        MicroOpRef::BinOp {
            dst: 10,
            op: BinOp::Add,
            a: 8,
            b: 9,
            w: body_width,
        },
        MicroOpRef::BinOp {
            dst: 11,
            op: BinOp::LShr,
            a: 0,
            b: 10,
            w: body_width,
        },
        MicroOpRef::BinOp {
            dst: 13,
            op: BinOp::And,
            a: 11,
            b: 12,
            w: body_width,
        },
        MicroOpRef::Trunc {
            dst: 14,
            a: 13,
            w: lit(8),
        },
        MicroOpRef::BinOp {
            dst: 16,
            op: BinOp::And,
            a: 3,
            b: 15,
            w: lit(8),
        },
        MicroOpRef::Cmp {
            dst: 18,
            op: CmpOp::Eq,
            a: 16,
            b: 17,
        },
        MicroOpRef::Select {
            dst: 20,
            cond: 18,
            a: 14,
            b: 19,
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 20,
            lane: lane(),
        },
    ]);
    let count = if vex { shr(width(), lit(3)) } else { lit(16) };
    let mut ops = vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: first_operand,
            w: read_width,
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: second_operand,
            w: read_width,
        },
        MicroOpRef::Const {
            dst: 2,
            val: lit(0),
            w: read_width,
        },
        // Lane-independent constants, hoisted out of the loop in source order.
        MicroOpRef::Const {
            dst: 4,
            val: lit(15),
            w: lit(8),
        },
        MicroOpRef::Const {
            dst: 7,
            val: lit(3),
            w: body_width,
        },
        MicroOpRef::Const {
            dst: 12,
            val: lit(255),
            w: body_width,
        },
        MicroOpRef::Const {
            dst: 15,
            val: lit(128),
            w: lit(8),
        },
        MicroOpRef::Const {
            dst: 17,
            val: lit(0),
            w: lit(8),
        },
        MicroOpRef::Const {
            dst: 19,
            val: lit(0),
            w: lit(8),
        },
        MicroOpRef::Unroll { count, body },
    ];
    if vex {
        ops.push(MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
            elem_bits: lit(8),
            lanes: shr(width(), lit(3)),
        });
    } else {
        ops.push(MicroOpRef::WriteOp { op: 0, src: 2 });
    }
    ops.push(MicroOpRef::Return(EffectSpecRef::FallThrough));
    format!(
        "{}",
        display_sem_program(&SemProgramRef::new(21, leak_ops(ops)))
    )
}

#[test]
fn generated_module_matches_source() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("semantics/x86/ssse3_packed_arith_special.asem"))
            .expect("read ssse3_packed_arith_special.asem");
    let checked_in = std::fs::read_to_string(
        root.join("archsem-x86/src/generated/ssse3_packed_arith_special_programs.rs"),
    )
    .expect("read generated SSSE3 module");
    let generated = archsem_lang::compile_to_rust("ssse3_packed_arith_special.asem", &source)
        .unwrap_or_else(|d| panic!("source must compile:\n{}", d.render()));
    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "generated SSSE3 module diverges; regenerate with archsemc build --emit rust --write"
    );
}

#[test]
fn every_route_reproduces_the_handwritten_stream() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("semantics/x86/ssse3_packed_arith_special.asem"))
            .expect("read ssse3_packed_arith_special.asem");
    let unit = archsem_lang::compile("ssse3_packed_arith_special.asem", &source)
        .unwrap_or_else(|d| panic!("source must compile:\n{}", d.render()));
    assert_eq!(unit.programs.len(), 19);

    let expected = [
        ("PMADDWD", expected_pmaddwd(false)),
        ("VPMADDWD", expected_pmaddwd(true)),
        ("PMADDUBSW", expected_pmaddubsw(false)),
        ("VPMADDUBSW", expected_pmaddubsw(true)),
        (
            "PHADDW",
            expected_phadd(
                false,
                PhaddShape {
                    op: BinOp::Add,
                    elem_bits: 16,
                    elem128: 8,
                    log2_half: 2,
                    mask: 3,
                    half: 4,
                    log2_lanes: 2,
                    output_log2: 2,
                },
            ),
        ),
        (
            "PHADDD",
            expected_phadd(
                false,
                PhaddShape {
                    op: BinOp::Add,
                    elem_bits: 32,
                    elem128: 4,
                    log2_half: 1,
                    mask: 1,
                    half: 2,
                    log2_lanes: 1,
                    output_log2: 1,
                },
            ),
        ),
        (
            "PHSUBW",
            expected_phadd(
                false,
                PhaddShape {
                    op: BinOp::Sub,
                    elem_bits: 16,
                    elem128: 8,
                    log2_half: 2,
                    mask: 3,
                    half: 4,
                    log2_lanes: 2,
                    output_log2: 2,
                },
            ),
        ),
        (
            "PHSUBD",
            expected_phadd(
                false,
                PhaddShape {
                    op: BinOp::Sub,
                    elem_bits: 32,
                    elem128: 4,
                    log2_half: 1,
                    mask: 1,
                    half: 2,
                    log2_lanes: 1,
                    output_log2: 1,
                },
            ),
        ),
        (
            "VPHADDW",
            expected_phadd(
                true,
                PhaddShape {
                    op: BinOp::Add,
                    elem_bits: 16,
                    elem128: 8,
                    log2_half: 2,
                    mask: 3,
                    half: 4,
                    log2_lanes: 5,
                    output_log2: 4,
                },
            ),
        ),
        (
            "VPHADDD",
            expected_phadd(
                true,
                PhaddShape {
                    op: BinOp::Add,
                    elem_bits: 32,
                    elem128: 4,
                    log2_half: 1,
                    mask: 1,
                    half: 2,
                    log2_lanes: 6,
                    output_log2: 5,
                },
            ),
        ),
        (
            "VPHSUBW",
            expected_phadd(
                true,
                PhaddShape {
                    op: BinOp::Sub,
                    elem_bits: 16,
                    elem128: 8,
                    log2_half: 2,
                    mask: 3,
                    half: 4,
                    log2_lanes: 5,
                    output_log2: 4,
                },
            ),
        ),
        (
            "VPHSUBD",
            expected_phadd(
                true,
                PhaddShape {
                    op: BinOp::Sub,
                    elem_bits: 32,
                    elem128: 4,
                    log2_half: 1,
                    mask: 1,
                    half: 2,
                    log2_lanes: 6,
                    output_log2: 5,
                },
            ),
        ),
        ("PHADDSW", expected_phadd_sat(false, BinOp::AddSatS)),
        ("PHSUBSW", expected_phadd_sat(false, BinOp::SubSatS)),
        ("VPHADDSW", expected_phadd_sat(true, BinOp::AddSatS)),
        ("VPHSUBSW", expected_phadd_sat(true, BinOp::SubSatS)),
        ("PMULHRSW", expected_mulhrsw(false)),
        ("VPMULHRSW", expected_mulhrsw(true)),
        ("PSHUFB", expected_pshufb(false)),
    ];

    for (route, expected_stream) in expected {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} is present"));
        let actual = format!("{}", display_sem_program(&program.program.as_program()));
        assert_eq!(actual, expected_stream, "{route} stream mismatch");
    }
}
