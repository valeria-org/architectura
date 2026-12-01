//! Exact parity for the AVX-512 masked blend and block-broadcast streams.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn lanes(log2_lanes: i64) -> ImmExprRef<'static> {
    ImmExprRef::Shr(
        Box::leak(Box::new(ImmExprRef::OperandWidth(0))),
        Box::leak(Box::new(ImmExprRef::Lit(log2_lanes))),
    )
}

fn expected_blend(elem_bits: i64, log2_lanes: i64) -> String {
    // The D/Q and PS/PD forms take an EVEX embedded broadcast on their r/m
    // source, so that read is a `static if has_broadcast` pair. The B/W forms
    // share the template and simply never see EVEX.b set.
    let broadcast_body: &'static [MicroOpRef<'static>] = Box::leak(Box::new([
        MicroOpRef::ReadOp {
            dst: 2,
            op: 2,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VBroadcast {
            dst: 0,
            scalar: 2,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
    ]));
    let plain_body: &'static [MicroOpRef<'static>] = Box::leak(Box::new([MicroOpRef::ReadOp {
        dst: 0,
        op: 2,
        w: ImmExprRef::OperandWidth(0),
    }]));
    let ops = [
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then: broadcast_body,
            els: plain_body,
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::WriteOp { op: 0, src: 1 },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 0,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(3, &ops)))
}

fn expected_broadcast(block_bits: i64, block_log2: i64, elem_bits: i64, elem_log2: i64) -> String {
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::Lit(block_bits),
        },
        MicroOpRef::VBroadcast {
            dst: 1,
            scalar: 0,
            elem_bits: ImmExprRef::Lit(block_bits),
            lanes: lanes(block_log2),
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 1,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(elem_log2),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(2, &ops)))
}

fn load_unit() -> archsem_lang::CompiledUnit {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx512_blend_broadcast.asem"))
        .expect("read avx512_blend_broadcast.asem");
    archsem_lang::compile("avx512_blend_broadcast.asem", &source)
        .unwrap_or_else(|d| panic!("Asem source must compile and verify:\n{}", d.render()))
}

#[test]
fn checked_in_module_is_reproducible_from_asem() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx512_blend_broadcast.asem"))
        .expect("read avx512_blend_broadcast.asem");
    let checked_in = std::fs::read_to_string(
        root.join("archsem-x86/src/generated/avx512_blend_broadcast_programs.rs"),
    )
    .expect("read avx512_blend_broadcast_programs.rs");

    let generated = archsem_lang::compile_to_rust("avx512_blend_broadcast.asem", &source)
        .unwrap_or_else(|d| panic!("avx512_blend_broadcast.asem must compile:\n{}", d.render()));
    let normalize = |text: &str| {
        let text = text.replace("\r\n", "\n");
        text[text.find("//!").expect("generated module doc comment")..].to_string()
    };
    assert_eq!(
        normalize(&generated),
        normalize(&checked_in),
        "generated module diverges; regenerate with archsemc build --emit rust --write"
    );
}

#[test]
fn masked_blends_match_handwritten_streams() {
    let unit = load_unit();
    let expected = [
        ("VBLENDMPS", 32, 5),
        ("VBLENDMPD", 64, 6),
        ("VPBLENDMB", 8, 3),
        ("VPBLENDMW", 16, 4),
        ("VPBLENDMD", 32, 5),
        ("VPBLENDMQ", 64, 6),
    ];
    for (route, elem_bits, log2_lanes) in expected {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(program.program.slot_count(), 3, "{route} slots");
        assert_eq!(program.program.ops().len(), 5, "{route} ops");
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected_blend(elem_bits, log2_lanes),
            "{route} stream"
        );
    }
}

#[test]
fn block_broadcasts_match_handwritten_streams() {
    let unit = load_unit();
    let expected = [
        ("VBROADCASTF32X4", 128, 7, 32, 5),
        ("VBROADCASTI32X4", 128, 7, 32, 5),
        ("VBROADCASTF64X2", 128, 7, 64, 6),
        ("VBROADCASTI64X2", 128, 7, 64, 6),
        ("VBROADCASTF32X8", 256, 8, 32, 5),
        ("VBROADCASTI32X8", 256, 8, 32, 5),
        ("VBROADCASTF64X4", 256, 8, 64, 6),
        ("VBROADCASTI64X4", 256, 8, 64, 6),
    ];
    for (route, block_bits, block_log2, elem_bits, elem_log2) in expected {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(program.program.slot_count(), 2, "{route} slots");
        assert_eq!(program.program.ops().len(), 4, "{route} ops");
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected_broadcast(block_bits, block_log2, elem_bits, elem_log2),
            "{route} stream"
        );
    }
}
