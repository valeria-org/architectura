//! Exact Asem parity for the AVX-512 rotate and VBMI2 funnel-shift families.
//!
//! The expected streams below are transcribed from the four explicit macros
//! in `archsem-x86/src/programs.rs`. The source file is read-only ground truth
//! for this migration: every route checks its slot capacity, top-level op
//! count, and complete nested micro-op structure.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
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

fn expected_vprot(op: BinOp, elem_bits: i64, log2_lanes: i64, mask_bits: i64) -> String {
    // A `Lit` of a runtime value is not const-promotable, so the operands
    // of the lane count need bindings to outlive the statement on the 1.88
    // MSRV. Every use below shares them.
    let vector_width = ImmExprRef::OperandWidth(0);
    let lane_shift = ImmExprRef::Lit(log2_lanes);
    let lanes = ImmExprRef::Shr(&vector_width, &lane_shift);
    // VPROL/VPROR by immediate take an EVEX embedded broadcast on their r/m
    // source, so the source read is a `static if has_broadcast` pair.
    let broadcast_body: &'static [MicroOpRef<'static>] = Box::leak(Box::new([
        MicroOpRef::ReadOp {
            dst: 6,
            op: 1,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VBroadcast {
            dst: 0,
            scalar: 6,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: ImmExprRef::Shr(
                Box::leak(Box::new(ImmExprRef::OperandWidth(0))),
                Box::leak(Box::new(ImmExprRef::Lit(log2_lanes))),
            ),
        },
    ]));
    let plain_body: &'static [MicroOpRef<'static>] = Box::leak(Box::new([MicroOpRef::ReadOp {
        dst: 0,
        op: 1,
        w: ImmExprRef::OperandWidth(0),
    }]));
    let ops = [
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then: broadcast_body,
            els: plain_body,
        },
        MicroOpRef::Const {
            dst: 1,
            val: ImmExprRef::ImmOfOperand(2),
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Const {
            dst: 4,
            val: ImmExprRef::Lit(mask_bits),
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::BinOp {
            dst: 5,
            op: BinOp::And,
            a: 1,
            b: 4,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VBroadcast {
            dst: 2,
            scalar: 5,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes,
        },
        MicroOpRef::VecBinOp {
            dst: 3,
            op,
            a: 0,
            b: 2,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 3,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(7, &ops)))
}

fn expected_rotate_var(op: BinOp, elem_bits: i64, log2_lanes: i64, mask_bits: i64) -> String {
    // A `Lit` of a runtime value is not const-promotable, so the operands
    // of the lane count need bindings to outlive the statement on the 1.88
    // MSRV. Every use below shares them.
    let vector_width = ImmExprRef::OperandWidth(0);
    let lane_shift = ImmExprRef::Lit(log2_lanes);
    let lanes = ImmExprRef::Shr(&vector_width, &lane_shift);
    let then_body = [
        MicroOpRef::ReadOp {
            dst: 8,
            op: 2,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VBroadcast {
            dst: 1,
            scalar: 8,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes,
        },
    ];
    let else_body = [MicroOpRef::ReadOp {
        dst: 1,
        op: 2,
        w: ImmExprRef::OperandWidth(0),
    }];
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then: &then_body,
            els: &else_body,
        },
        MicroOpRef::Const {
            dst: 3,
            val: ImmExprRef::Lit(mask_bits),
            w: ImmExprRef::Lit(elem_bits),
        },
        // Mask every lane's count at once, then one packed rotate -- the shape
        // the immediate form already used. This was a per-lane
        // extract/extract/and/rotate/insert unroll.
        MicroOpRef::VBroadcast {
            dst: 4,
            scalar: 3,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes,
        },
        MicroOpRef::VecBinOp {
            dst: 5,
            op: BinOp::And,
            a: 1,
            b: 4,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes,
        },
        MicroOpRef::VecBinOp {
            dst: 2,
            op,
            a: 0,
            b: 5,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(9, &ops)))
}

fn expected_funnel_imm(left: bool, elem_bits: i64, log2_lanes: i64, mask_bits: i64) -> String {
    // One packed `VecFunnelShift`, where this used to be a per-lane
    // shift/shift/or/select unroll over a double-width concatenation.
    // A `Lit` of a runtime value is not const-promotable, so the operands
    // of the lane count need bindings to outlive the statement on the 1.88
    // MSRV. Every use below shares them.
    let vector_width = ImmExprRef::OperandWidth(0);
    let lane_shift = ImmExprRef::Lit(log2_lanes);
    let lanes = ImmExprRef::Shr(&vector_width, &lane_shift);
    let then_body = [
        MicroOpRef::ReadOp {
            dst: 17,
            op: 2,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VBroadcast {
            dst: 1,
            scalar: 17,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes,
        },
    ];
    let else_body = [MicroOpRef::ReadOp {
        dst: 1,
        op: 2,
        w: ImmExprRef::OperandWidth(0),
    }];
    let (hi, lo) = if left { (0, 1) } else { (1, 0) };
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then: &then_body,
            els: &else_body,
        },
        MicroOpRef::Const {
            dst: 3,
            val: ImmExprRef::ImmOfOperand(3),
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Const {
            dst: 4,
            val: ImmExprRef::Lit(mask_bits),
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::BinOp {
            dst: 5,
            op: BinOp::And,
            a: 3,
            b: 4,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VBroadcast {
            dst: 6,
            scalar: 5,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes,
        },
        MicroOpRef::VecFunnelShift {
            dst: 2,
            hi,
            lo,
            count: 6,
            left,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(18, &ops)))
}

fn expected_funnel_var(left: bool, elem_bits: i64, log2_lanes: i64, mask_bits: i64) -> String {
    // A `Lit` of a runtime value is not const-promotable, so the operands
    // of the lane count need bindings to outlive the statement on the 1.88
    // MSRV. Every use below shares them.
    let vector_width = ImmExprRef::OperandWidth(0);
    let lane_shift = ImmExprRef::Lit(log2_lanes);
    let lanes = ImmExprRef::Shr(&vector_width, &lane_shift);
    let then_body = [
        MicroOpRef::ReadOp {
            dst: 18,
            op: 2,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VBroadcast {
            dst: 2,
            scalar: 18,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes,
        },
    ];
    let else_body = [MicroOpRef::ReadOp {
        dst: 2,
        op: 2,
        w: ImmExprRef::OperandWidth(0),
    }];
    let (hi, lo) = if left { (0, 1) } else { (1, 0) };
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 0,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then: &then_body,
            els: &else_body,
        },
        MicroOpRef::Const {
            dst: 4,
            val: ImmExprRef::Lit(mask_bits),
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VBroadcast {
            dst: 5,
            scalar: 4,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes,
        },
        MicroOpRef::VecBinOp {
            dst: 6,
            op: BinOp::And,
            a: 2,
            b: 5,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes,
        },
        MicroOpRef::VecFunnelShift {
            dst: 3,
            hi,
            lo,
            count: 6,
            left,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 3,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(19, &ops)))
}

fn assert_route(
    unit: &archsem_lang::CompiledUnit,
    route: &str,
    slots: u16,
    op_count: usize,
    expected: String,
) {
    let program = unit
        .programs
        .iter()
        .find(|program| program.route == route)
        .unwrap_or_else(|| panic!("{route} present"));
    assert_eq!(program.program.slot_count(), slots, "{route} slot count");
    assert_eq!(program.program.ops().len(), op_count, "{route} op count");
    assert_eq!(
        format!("{}", display_sem_program(&program.program.as_program())),
        expected,
        "{route} stream mismatch"
    );
}

#[test]
fn checked_in_module_is_reproducible_from_asem() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_rotate_funnel.asem"))
        .expect("read avx_rotate_funnel.asem");
    let checked_in = std::fs::read_to_string(
        root.join("archsem-x86/src/generated/avx_rotate_funnel_programs.rs"),
    )
    .expect("read avx_rotate_funnel_programs.rs");

    let generated = archsem_lang::compile_to_rust("avx_rotate_funnel.asem", &source)
        .unwrap_or_else(|d| panic!("avx_rotate_funnel.asem must compile:\n{}", d.render()));

    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "generated AVX rotate/funnel module diverges; regenerate with archsemc build --emit rust --write"
    );
}

#[test]
fn every_route_is_the_exact_explicit_rotate_or_funnel_stream() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_rotate_funnel.asem"))
        .expect("read avx_rotate_funnel.asem");
    let unit = archsem_lang::compile("avx_rotate_funnel.asem", &source)
        .unwrap_or_else(|d| panic!("avx_rotate_funnel.asem must compile:\n{}", d.render()));

    let routes = [
        "VPROLD", "VPRORD", "VPROLQ", "VPRORQ", "VPROLVD", "VPRORVD", "VPROLVQ", "VPRORVQ",
        "VPSHLDW", "VPSHLDD", "VPSHLDQ", "VPSHRDW", "VPSHRDD", "VPSHRDQ", "VPSHLDVW", "VPSHLDVD",
        "VPSHLDVQ", "VPSHRDVW", "VPSHRDVD", "VPSHRDVQ",
    ];
    let actual_routes: Vec<_> = unit
        .programs
        .iter()
        .map(|program| program.route.as_str())
        .collect();
    assert_eq!(actual_routes, routes);

    for (route, op, elem_bits, log2_lanes, mask_bits) in [
        ("VPROLD", BinOp::Rol, 32, 5, 31),
        ("VPRORD", BinOp::Ror, 32, 5, 31),
        ("VPROLQ", BinOp::Rol, 64, 6, 63),
        ("VPRORQ", BinOp::Ror, 64, 6, 63),
    ] {
        assert_route(
            &unit,
            route,
            7,
            8,
            expected_vprot(op, elem_bits, log2_lanes, mask_bits),
        );
    }

    for (route, op, elem_bits, log2_lanes, mask_bits) in [
        ("VPROLVD", BinOp::Rol, 32, 5, 31),
        ("VPRORVD", BinOp::Ror, 32, 5, 31),
        ("VPROLVQ", BinOp::Rol, 64, 6, 63),
        ("VPRORVQ", BinOp::Ror, 64, 6, 63),
    ] {
        // Eight ops, up one from seven: the five-op lane unroll became a
        // broadcast plus two packed ops, so the top-level list is longer while
        // the emitted IR is far shorter.
        assert_route(
            &unit,
            route,
            9,
            8,
            expected_rotate_var(op, elem_bits, log2_lanes, mask_bits),
        );
    }

    for (route, left, elem_bits, log2_lanes, mask_bits) in [
        ("VPSHLDW", true, 16, 4, 15),
        ("VPSHLDD", true, 32, 5, 31),
        ("VPSHLDQ", true, 64, 6, 63),
        ("VPSHRDW", false, 16, 4, 15),
        ("VPSHRDD", false, 32, 5, 31),
        ("VPSHRDQ", false, 64, 6, 63),
    ] {
        // Nine ops, down from fourteen: the lane unroll is one packed
        // funnel shift.
        assert_route(
            &unit,
            route,
            18,
            9,
            expected_funnel_imm(left, elem_bits, log2_lanes, mask_bits),
        );
    }

    for (route, left, elem_bits, log2_lanes, mask_bits) in [
        ("VPSHLDVW", true, 16, 4, 15),
        ("VPSHLDVD", true, 32, 5, 31),
        ("VPSHLDVQ", true, 64, 6, 63),
        ("VPSHRDVW", false, 16, 4, 15),
        ("VPSHRDVD", false, 32, 5, 31),
        ("VPSHRDVQ", false, 64, 6, 63),
    ] {
        // Nine ops, down from ten, and the loop is gone entirely.
        assert_route(
            &unit,
            route,
            19,
            9,
            expected_funnel_var(left, elem_bits, log2_lanes, mask_bits),
        );
    }
}
