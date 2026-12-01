//! Exact parity for the AVX packed integer unary family.
//!
//! The expected streams mirror `avx_packed_unop!` in
//! `archsem-x86/src/programs.rs`: four slots, width-generic source and zero
//! accumulator, static per-lane `clz`/`popcnt`, and masked writeback.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use archsem_core::UnOp;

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

fn expected_avx_packed_unop(op: UnOp, elem_bits: i64, log2_lanes: i64) -> String {
    let width = ImmExprRef::OperandWidth(0);
    // A `Lit` of a runtime value is not const-promotable, so it needs a
    // binding to outlive the statement on the 1.88 MSRV.
    let lane_shift = ImmExprRef::Lit(log2_lanes);
    let lane_count = ImmExprRef::Shr(&width, &lane_shift);
    // The D/Q forms carry an EVEX embedded broadcast on their r/m source, so
    // the read is a `static if has_broadcast` pair. The B/W forms share the
    // template and simply never see EVEX.b set.
    let then_body = [
        MicroOpRef::ReadOp {
            dst: 2,
            op: 1,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VBroadcast {
            dst: 0,
            scalar: 2,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lane_count,
        },
    ];
    let else_body = [MicroOpRef::ReadOp {
        dst: 0,
        op: 1,
        w: width,
    }];
    // One packed `VecUnOp`, where this used to be a zero accumulator plus a
    // per-lane extract/unop/insert unroll.
    let ops = [
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then: &then_body,
            els: &else_body,
        },
        MicroOpRef::VecUnOp {
            dst: 1,
            op,
            a: 0,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lane_count,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 1,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lane_count,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(3, &ops)))
}

#[test]
fn avx_packed_unop_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_packed_unop.asem"))
        .expect("read avx_packed_unop.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/avx_packed_unop_programs.rs"))
            .expect("read avx_packed_unop_programs.rs");

    let generated = archsem_lang::compile_to_rust("avx_packed_unop.asem", &source).unwrap_or_else(
        |diagnostics| {
            panic!(
                "avx_packed_unop.asem must compile:\n{}",
                diagnostics.render()
            )
        },
    );

    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "generated avx_packed_unop module diverges; regenerate with archsemc build --emit rust --write"
    );
}

#[test]
fn each_route_preserves_unary_operation_width_and_lane_count() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_packed_unop.asem"))
        .expect("read avx_packed_unop.asem");
    let unit = archsem_lang::compile("avx_packed_unop.asem", &source)
        .unwrap_or_else(|diagnostics| panic!("must compile:\n{}", diagnostics.render()));

    for (route, op, elem_bits, log2_lanes) in [
        ("VPLZCNTD", UnOp::Clz, 32, 5),
        ("VPLZCNTQ", UnOp::Clz, 64, 6),
        ("VPOPCNTB", UnOp::Popcnt, 8, 3),
        ("VPOPCNTW", UnOp::Popcnt, 16, 4),
        ("VPOPCNTD", UnOp::Popcnt, 32, 5),
        ("VPOPCNTQ", UnOp::Popcnt, 64, 6),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        // Three slots and four ops: the lane unroll is a single packed op, and
        // the third slot holds the embedded-broadcast scalar read.
        assert_eq!(program.program.slot_count(), 3, "{route} slot count");
        assert_eq!(program.program.ops().len(), 4, "{route} top-level op count");
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected_avx_packed_unop(op, elem_bits, log2_lanes),
            "{route} stream mismatch"
        );
    }

    assert_eq!(unit.programs.len(), 6);
}
