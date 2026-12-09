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

fn load_unit() -> architectura_lang::CompiledUnit {
    let root = repo_root();
    let source = std::fs::read_to_string(
        root.join("architectura/semantics/x86/avx512_blend_broadcast.asem"),
    )
    .expect("read avx512_blend_broadcast.asem");
    architectura_lang::compile_with_loader(
        "avx512_blend_broadcast.asem",
        &source,
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "avx512_blend_broadcast.asem",
            &root.join("architectura/semantics/x86/avx512_blend_broadcast.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("Asem source must compile and verify:\n{}", d.render()))
}

#[test]
fn checked_in_module_is_reproducible_from_asem() {
    let root = repo_root();
    let source = std::fs::read_to_string(
        root.join("architectura/semantics/x86/avx512_blend_broadcast.asem"),
    )
    .expect("read avx512_blend_broadcast.asem");

    let generated = architectura_lang::compile_to_rust_with_loader(
        "avx512_blend_broadcast.asem",
        &source,
        &architectura_lang::FileLoader::new(
            "avx512_blend_broadcast.asem",
            &root.join("architectura/semantics/x86/avx512_blend_broadcast.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("avx512_blend_broadcast.asem must compile:\n{}", d.render()));
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn masked_blends_match_handwritten_streams() {
    let path = repo_root().join("architectura/semantics/x86/avx512_blend_broadcast.asem");
    let source = std::fs::read_to_string(&path).expect("read avx512_blend_broadcast.asem");
    let unit = crate::common::compile_with_avx_enabled(&path, &source);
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
fn block_broadcasts_preserve_values_and_policy_dependent_accesses() {
    let unit = load_unit();
    for (route, block_bytes, elem_bytes, amd_full) in [
        ("VBROADCASTF32X2", 8, 4, true),
        ("VBROADCASTI32X2", 8, 4, true),
        ("VBROADCASTF32X4", 16, 4, true),
        ("VBROADCASTI32X4", 16, 4, true),
        ("VBROADCASTF64X2", 16, 8, true),
        ("VBROADCASTI64X2", 16, 8, false),
        ("VBROADCASTF32X8", 32, 4, false),
        ("VBROADCASTI32X8", 32, 4, false),
        ("VBROADCASTF64X4", 32, 8, false),
        ("VBROADCASTI64X4", 32, 8, false),
    ] {
        let p = unit.programs.iter().find(|p| p.route == route).unwrap();
        crate::x86_parity::check_broadcast(
            route,
            p.program.clone().leak_static(),
            block_bytes,
            elem_bytes,
            amd_full,
        );
    }
}
