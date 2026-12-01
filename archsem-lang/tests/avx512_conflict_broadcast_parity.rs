//! Exact parity for the AVX-512 mask broadcast and conflict families.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use archsem_core::{BinOp, CmpOp, ReduceKind};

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
        .expect("generated module must contain a module doc comment");
    normalized[offset..].to_string()
}

fn lanes(log2_lanes: i64) -> ImmExprRef<'static> {
    ImmExprRef::Shr(
        Box::leak(Box::new(ImmExprRef::OperandWidth(0))),
        Box::leak(Box::new(ImmExprRef::Lit(log2_lanes))),
    )
}

fn leaked(expr: ImmExprRef<'static>) -> &'static ImmExprRef<'static> {
    Box::leak(Box::new(expr))
}

fn ops<const N: usize>(value: [MicroOpRef<'static>; N]) -> &'static [MicroOpRef<'static>] {
    Box::leak(Box::new(value))
}

fn expected_broadcast(read_bits: i64, elem_bits: i64, log2_lanes: i64) -> String {
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::Lit(read_bits),
        },
        MicroOpRef::Zext {
            dst: 1,
            a: 0,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VBroadcast {
            dst: 2,
            scalar: 1,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(3, &ops)))
}

fn expected_conflict(elem_bits: i64, log2_lanes: i64) -> String {
    let weight = ImmExprRef::Shl(leaked(ImmExprRef::Lit(1)), leaked(ImmExprRef::Lane));
    let earlier = ImmExprRef::Sub(
        leaked(ImmExprRef::Shl(
            leaked(ImmExprRef::Lit(1)),
            leaked(ImmExprRef::Lane),
        )),
        leaked(ImmExprRef::Lit(1)),
    );
    let first_body = ops([
        MicroOpRef::Const {
            dst: 3,
            val: weight,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 3,
            lane: ImmExprRef::Lane,
        },
    ]);
    let second_body = ops([
        MicroOpRef::VExtract {
            dst: 4,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VBroadcast {
            dst: 5,
            scalar: 4,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
        MicroOpRef::VecCompare {
            dst: 6,
            pred: CmpOp::Eq,
            a: 5,
            b: 0,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
        MicroOpRef::VecBinOp {
            dst: 7,
            op: BinOp::And,
            a: 6,
            b: 2,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
        MicroOpRef::VecReduce {
            dst: 8,
            kind: ReduceKind::Add,
            a: 7,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
        MicroOpRef::Const {
            dst: 9,
            val: earlier,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::BinOp {
            dst: 10,
            op: BinOp::And,
            a: 8,
            b: 9,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VInsert {
            dst: 1,
            vec: 1,
            elem: 10,
            lane: ImmExprRef::Lane,
        },
    ]);
    // VPCONFLICTD/Q take an EVEX embedded broadcast on their r/m source, so the
    // source read is a `static if has_broadcast` pair.
    let broadcast_body = ops([
        MicroOpRef::ReadOp {
            dst: 11,
            op: 1,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VBroadcast {
            dst: 0,
            scalar: 11,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
    ]);
    let plain_body = ops([MicroOpRef::ReadOp {
        dst: 0,
        op: 1,
        w: ImmExprRef::OperandWidth(0),
    }]);
    let outer = [
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then: broadcast_body,
            els: plain_body,
        },
        MicroOpRef::Const {
            dst: 1,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::Unroll {
            count: lanes(log2_lanes),
            body: first_body,
        },
        MicroOpRef::Unroll {
            count: lanes(log2_lanes),
            body: second_body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 1,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(12, &outer)))
}

#[test]
fn checked_in_module_is_reproducible_from_asem() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx512_conflict_broadcast.asem"))
        .expect("read avx512_conflict_broadcast.asem");
    let checked_in = std::fs::read_to_string(
        root.join("archsem-x86/src/generated/avx512_conflict_broadcast_programs.rs"),
    )
    .expect("read avx512_conflict_broadcast_programs.rs");

    let generated = archsem_lang::compile_to_rust("avx512_conflict_broadcast.asem", &source)
        .unwrap_or_else(|d| {
            panic!(
                "avx512_conflict_broadcast.asem must compile:\n{}",
                d.render()
            )
        });
    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "generated module diverges; regenerate with archsemc build --emit rust --write"
    );
}

#[test]
fn mask_broadcast_routes_match_handwritten_streams() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx512_conflict_broadcast.asem"))
        .expect("read avx512_conflict_broadcast.asem");
    let unit = archsem_lang::compile("avx512_conflict_broadcast.asem", &source)
        .unwrap_or_else(|d| panic!("Asem source must compile and verify:\n{}", d.render()));

    let mb2q = unit
        .programs
        .iter()
        .find(|program| program.route == "VPBROADCASTMB2Q")
        .expect("VPBROADCASTMB2Q present");
    assert_eq!(mb2q.program.slot_count(), 3);
    assert_eq!(mb2q.program.ops().len(), 5);
    assert_eq!(
        format!("{}", display_sem_program(&mb2q.program.as_program())),
        expected_broadcast(8, 64, 6)
    );

    let mw2d = unit
        .programs
        .iter()
        .find(|program| program.route == "VPBROADCASTMW2D")
        .expect("VPBROADCASTMW2D present");
    assert_eq!(mw2d.program.slot_count(), 3);
    assert_eq!(mw2d.program.ops().len(), 5);
    assert_eq!(
        format!("{}", display_sem_program(&mw2d.program.as_program())),
        expected_broadcast(16, 32, 5)
    );

    for (route, elem_bits, log2_lanes) in [("VPCONFLICTD", 32, 5), ("VPCONFLICTQ", 64, 6)] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .expect("VPCONFLICT route present");
        assert_eq!(program.program.slot_count(), 12);
        assert_eq!(program.program.ops().len(), 7);
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected_conflict(elem_bits, log2_lanes),
            "{route} diverges from the handwritten stream"
        );
    }

    // VPBROADCASTMB2Q/MW2D, VPCONFLICTD/Q, VP2INTERSECTD/Q.
    assert_eq!(unit.programs.len(), 6);
}
