//! Exact parity for PHMINPOSUW/VPHMINPOSUW and the MPSADBW family.
//!
//! The expected streams mirror the former handwritten programs in
//! archsem-x86/src/programs.rs: strict unsigned min selection, immediate
//! source-window selection, four-byte unsigned SAD accumulation, and the
//! width-dependent masked AVX/EVEX writes.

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

fn imm(operand: i64) -> Expr {
    ImmExprRef::ImmOfOperand(operand as u8)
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

fn expected_phminposuw() -> String {
    let body = leak_ops(vec![
        MicroOpRef::VExtract {
            dst: 3,
            vec: 0,
            lane: add(lane(), lit(1)),
            elem_bits: lit(16),
        },
        MicroOpRef::Cmp {
            dst: 4,
            op: CmpOp::ULt,
            a: 3,
            b: 1,
        },
        MicroOpRef::Const {
            dst: 5,
            val: add(lane(), lit(1)),
            w: lit(16),
        },
        MicroOpRef::Select {
            dst: 1,
            cond: 4,
            a: 3,
            b: 1,
        },
        MicroOpRef::Select {
            dst: 2,
            cond: 4,
            a: 5,
            b: 2,
        },
    ]);
    let ops = leak_ops(vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: lit(128),
        },
        MicroOpRef::VExtract {
            dst: 1,
            vec: 0,
            lane: lit(0),
            elem_bits: lit(16),
        },
        MicroOpRef::Const {
            dst: 2,
            val: lit(0),
            w: lit(16),
        },
        MicroOpRef::Unroll {
            count: lit(7),
            body,
        },
        MicroOpRef::Zext {
            dst: 6,
            a: 1,
            w: lit(128),
        },
        MicroOpRef::Zext {
            dst: 7,
            a: 2,
            w: lit(128),
        },
        MicroOpRef::Const {
            dst: 8,
            val: lit(16),
            w: lit(128),
        },
        MicroOpRef::BinOp {
            dst: 9,
            op: BinOp::Shl,
            a: 7,
            b: 8,
            w: lit(128),
        },
        MicroOpRef::BinOp {
            dst: 10,
            op: BinOp::Or,
            a: 6,
            b: 9,
            w: lit(128),
        },
        MicroOpRef::WriteOp { op: 0, src: 10 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]);
    format!("{}", display_sem_program(&SemProgramRef::new(11, ops)))
}

fn mpsad_s1_index(immediate: i64, j: i64) -> Expr {
    add(
        add(
            add(
                mul(shr(lane(), lit(3)), lit(16)),
                mul(
                    and(
                        shr(
                            imm(immediate),
                            add(mul(shr(lane(), lit(3)), lit(3)), lit(2)),
                        ),
                        lit(1),
                    ),
                    lit(4),
                ),
            ),
            and(lane(), lit(7)),
        ),
        lit(j),
    )
}

fn mpsad_s2_index(immediate: i64, j: i64) -> Expr {
    add(
        add(
            mul(shr(lane(), lit(3)), lit(16)),
            mul(
                and(
                    shr(imm(immediate), mul(shr(lane(), lit(3)), lit(3))),
                    lit(3),
                ),
                lit(4),
            ),
        ),
        lit(j),
    )
}

fn expected_mpsad_body(immediate: i64) -> &'static [MicroOpRef<'static>] {
    let mut body = vec![MicroOpRef::Const {
        dst: 3,
        val: lit(0),
        w: lit(16),
    }];
    for j in 0..4 {
        body.extend([
            MicroOpRef::VExtract {
                dst: 4,
                vec: 0,
                lane: mpsad_s1_index(immediate, j),
                elem_bits: lit(8),
            },
            MicroOpRef::VExtract {
                dst: 5,
                vec: 1,
                lane: mpsad_s2_index(immediate, j),
                elem_bits: lit(8),
            },
            MicroOpRef::BinOp {
                dst: 6,
                op: BinOp::SubSatU,
                a: 4,
                b: 5,
                w: lit(8),
            },
            MicroOpRef::BinOp {
                dst: 7,
                op: BinOp::SubSatU,
                a: 5,
                b: 4,
                w: lit(8),
            },
            MicroOpRef::BinOp {
                dst: 8,
                op: BinOp::Add,
                a: 6,
                b: 7,
                w: lit(8),
            },
            MicroOpRef::Zext {
                dst: 9,
                a: 8,
                w: lit(16),
            },
            MicroOpRef::BinOp {
                dst: 3,
                op: BinOp::Add,
                a: 3,
                b: 9,
                w: lit(16),
            },
        ]);
    }
    body.push(MicroOpRef::VInsert {
        dst: 2,
        vec: 2,
        elem: 3,
        lane: lane(),
    });
    leak_ops(body)
}

fn expected_mpsad_sse() -> String {
    let ops = leak_ops(vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 0,
            w: lit(128),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: lit(128),
        },
        MicroOpRef::Const {
            dst: 2,
            val: lit(0),
            w: lit(128),
        },
        MicroOpRef::Unroll {
            count: lit(8),
            body: expected_mpsad_body(2),
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]);
    format!("{}", display_sem_program(&SemProgramRef::new(10, ops)))
}

fn expected_mpsad_avx() -> String {
    let ops = leak_ops(vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: width(),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 2,
            w: width(),
        },
        MicroOpRef::Const {
            dst: 2,
            val: lit(0),
            w: width(),
        },
        MicroOpRef::Unroll {
            count: shr(width(), lit(4)),
            body: expected_mpsad_body(3),
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
            elem_bits: lit(16),
            lanes: shr(width(), lit(4)),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]);
    format!("{}", display_sem_program(&SemProgramRef::new(10, ops)))
}

fn dbp_source_dword() -> Expr {
    add(
        mul(shr(lane(), lit(2)), lit(4)),
        and(shr(imm(3), mul(and(lane(), lit(3)), lit(2))), lit(3)),
    )
}

fn dbp_source1_byte(j: i64) -> Expr {
    add(mul(sub(lane(), and(lane(), lit(1))), lit(2)), lit(j))
}

fn dbp_shuffled_byte(j: i64) -> Expr {
    add(
        add(
            mul(sub(lane(), and(lane(), lit(3))), lit(2)),
            and(lane(), lit(3)),
        ),
        lit(j),
    )
}

fn expected_dbp_body() -> &'static [MicroOpRef<'static>] {
    let mut body = vec![MicroOpRef::Const {
        dst: 4,
        val: lit(0),
        w: lit(16),
    }];
    for j in 0..4 {
        body.extend([
            MicroOpRef::VExtract {
                dst: 5,
                vec: 0,
                lane: dbp_source1_byte(j),
                elem_bits: lit(8),
            },
            MicroOpRef::VExtract {
                dst: 6,
                vec: 2,
                lane: dbp_shuffled_byte(j),
                elem_bits: lit(8),
            },
            MicroOpRef::BinOp {
                dst: 7,
                op: BinOp::SubSatU,
                a: 5,
                b: 6,
                w: lit(8),
            },
            MicroOpRef::BinOp {
                dst: 8,
                op: BinOp::SubSatU,
                a: 6,
                b: 5,
                w: lit(8),
            },
            MicroOpRef::BinOp {
                dst: 9,
                op: BinOp::Add,
                a: 7,
                b: 8,
                w: lit(8),
            },
            MicroOpRef::Zext {
                dst: 10,
                a: 9,
                w: lit(16),
            },
            MicroOpRef::BinOp {
                dst: 4,
                op: BinOp::Add,
                a: 4,
                b: 10,
                w: lit(16),
            },
        ]);
    }
    body.push(MicroOpRef::VInsert {
        dst: 3,
        vec: 3,
        elem: 4,
        lane: lane(),
    });
    leak_ops(body)
}

fn expected_vdbpsadbw() -> String {
    let shuffled_body = leak_ops(vec![
        MicroOpRef::VExtract {
            dst: 5,
            vec: 1,
            lane: dbp_source_dword(),
            elem_bits: lit(32),
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 5,
            lane: lane(),
        },
    ]);
    let ops = leak_ops(vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: width(),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 2,
            w: width(),
        },
        MicroOpRef::Const {
            dst: 2,
            val: lit(0),
            w: width(),
        },
        MicroOpRef::Const {
            dst: 3,
            val: lit(0),
            w: width(),
        },
        MicroOpRef::Unroll {
            count: shr(width(), lit(5)),
            body: shuffled_body,
        },
        MicroOpRef::Unroll {
            count: shr(width(), lit(4)),
            body: expected_dbp_body(),
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 3,
            elem_bits: lit(16),
            lanes: shr(width(), lit(4)),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]);
    format!("{}", display_sem_program(&SemProgramRef::new(11, ops)))
}

#[test]
fn checked_in_module_is_reproducible_from_asem() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/packed_special.asem"))
        .expect("read packed_special.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/packed_special_programs.rs"))
            .expect("read packed_special_programs.rs");
    let generated = archsem_lang::compile_to_rust("packed_special.asem", &source)
        .unwrap_or_else(|d| panic!("packed_special.asem must compile:\n{}", d.render()));
    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "generated packed-special module diverges; regenerate with archsemc build --emit rust --write"
    );
}

#[test]
fn packed_special_routes_preserve_exact_handwritten_streams() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/packed_special.asem"))
        .expect("read packed_special.asem");
    let unit = archsem_lang::compile("packed_special.asem", &source).unwrap_or_else(|d| {
        panic!(
            "packed_special.asem must compile and verify:\n{}",
            d.render()
        )
    });

    for (route, expected, slots) in [
        ("PHMINPOSUW", expected_phminposuw(), 11),
        ("VPHMINPOSUW", expected_phminposuw(), 11),
        ("MPSADBW", expected_mpsad_sse(), 10),
        ("VMPSADBW", expected_mpsad_avx(), 10),
        ("VDBPSADBW", expected_vdbpsadbw(), 11),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(program.program.slot_count(), slots, "{route} slot count");
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected,
            "{route} differs from the exact handwritten stream"
        );
    }
    assert_eq!(unit.programs.len(), 5);
}
