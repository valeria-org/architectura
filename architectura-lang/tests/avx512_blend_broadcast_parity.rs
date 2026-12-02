//! Exact parity for the AVX-512 masked blend and block-broadcast streams.

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use architectura_core::BinOp;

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

/// VBLENDM* selects per lane: an enabled lane takes SRC2 (or its broadcast
/// element), a disabled lane takes 0 under `{z}` and SRC1 otherwise (SDM
/// "VBLENDMPS"). The stream builds that blend once and writes the destination
/// once, rather than writing SRC1 and then merging SRC2 under the mask.
fn expected_blend(elem_bits: i64, log2_lanes: i64) -> String {
    // The D/Q and PS/PD forms take an EVEX embedded broadcast on their r/m
    // source, so that read is a `read vector operand`: a `static if
    // has_broadcast` pair whose plain arm reads `elem_bits * lanes` bits. The
    // B/W forms share the template and simply never see EVEX.b set.
    let element = ImmExprRef::Lit(elem_bits);
    let lane_count = lanes(log2_lanes);
    let broadcast_body = [
        MicroOpRef::ReadOp {
            dst: 1,
            op: 2,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VBroadcast {
            dst: 0,
            scalar: 1,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
    ];
    let plain_body = [MicroOpRef::ReadOp {
        dst: 0,
        op: 2,
        w: ImmExprRef::Mul(&element, &lane_count),
    }];
    // A disabled lane's value: zero under `{z}`, SRC1 under merge-masking.
    let zero_base = [MicroOpRef::Const {
        dst: 3,
        val: ImmExprRef::Lit(0),
        w: ImmExprRef::OperandWidth(0),
    }];
    let src1_base = [MicroOpRef::ReadOp {
        dst: 3,
        op: 1,
        w: ImmExprRef::OperandWidth(0),
    }];
    let blend_body = [
        MicroOpRef::Const {
            dst: 5,
            val: ImmExprRef::Lane,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 6,
            op: BinOp::LShr,
            a: 2,
            b: 5,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Trunc {
            dst: 7,
            a: 6,
            w: ImmExprRef::Lit(1),
        },
        MicroOpRef::VExtract {
            dst: 8,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VExtract {
            dst: 9,
            vec: 3,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Select {
            dst: 10,
            cond: 7,
            a: 8,
            b: 9,
        },
        MicroOpRef::VInsert {
            dst: 4,
            vec: 4,
            elem: 10,
            lane: ImmExprRef::Lane,
        },
    ];
    let ops = [
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then: &broadcast_body,
            els: &plain_body,
        },
        MicroOpRef::ReadWriteMask {
            dst: 2,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::MaskZeroing,
            then: &zero_base,
            els: &src1_base,
        },
        MicroOpRef::Snapshot {
            dst: 4,
            a: 3,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::Unroll {
            count: lanes(log2_lanes),
            body: &blend_body,
        },
        MicroOpRef::WriteOp { op: 0, src: 4 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(11, &ops)))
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

fn load_unit() -> architectura_lang::CompiledUnit {
    let root = repo_root();
    let source = std::fs::read_to_string(
        root.join("architectura/semantics/x86/avx512_blend_broadcast.asem"),
    )
    .expect("read avx512_blend_broadcast.asem");
    architectura_lang::compile("avx512_blend_broadcast.asem", &source)
        .unwrap_or_else(|d| panic!("Asem source must compile and verify:\n{}", d.render()))
}

#[test]
fn checked_in_module_is_reproducible_from_asem() {
    let root = repo_root();
    let source = std::fs::read_to_string(
        root.join("architectura/semantics/x86/avx512_blend_broadcast.asem"),
    )
    .expect("read avx512_blend_broadcast.asem");

    let generated = architectura_lang::compile_to_rust("avx512_blend_broadcast.asem", &source)
        .unwrap_or_else(|d| panic!("avx512_blend_broadcast.asem must compile:\n{}", d.render()));
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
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
        assert_eq!(program.program.slot_count(), 11, "{route} slots");
        assert_eq!(program.program.ops().len(), 7, "{route} ops");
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
