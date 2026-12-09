//! Migration parity for the packed narrowing/saturation family.
//!
//! These routes reproduce the former `pack_body!`, `pack_sse!`, and
//! `pack_avx!` streams from `archsem-x86/src/programs.rs`. The expected
//! programs below intentionally spell out every `MicroOpRef`, including the
//! 14-slot allocation (15 for the EVEX-broadcast VPACK{SS,US}DW routes), lane
//! mapping, signed bounds, and terminal write form. Slots follow the compiler's
//! lowest-free-slot allocation, so a broadcast route's scalar takes slot 1 and
//! every later slot moves up by one.

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use architectura_core::CmpOp;

mod common;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

/// `ImmExprRef` nests by reference, and a `Lit` of a runtime value is not
/// const-promotable, so these trees need process-lifetime storage to build on
/// the 1.88 MSRV. The other parity tests use the same idiom.
fn leak(expr: ImmExprRef<'static>) -> &'static ImmExprRef<'static> {
    Box::leak(Box::new(expr))
}

/// `$shift` moves every slot but the first source (slot 0) up: 1 for the
/// EVEX-broadcast routes, whose scalar claims slot 1 first, otherwise 0.
macro_rules! pack_body {
    (
        $in_eb:expr,
        $out_eb:expr,
        $half:expr,
        $half_mask:expr,
        $log2half:expr,
        $operand_mask:expr,
        $lower_bound:expr,
        $upper_bound:expr,
        $shift:expr
    ) => {
        [
            MicroOpRef::VExtract {
                dst: 3 + $shift,
                vec: 0,
                lane: ImmExprRef::Add(
                    leak(ImmExprRef::Shr(
                        leak(ImmExprRef::Sub(
                            leak(ImmExprRef::Lane),
                            leak(ImmExprRef::And(
                                leak(ImmExprRef::Lane),
                                leak(ImmExprRef::Lit($operand_mask)),
                            )),
                        )),
                        leak(ImmExprRef::Lit(1)),
                    )),
                    leak(ImmExprRef::And(
                        leak(ImmExprRef::Lane),
                        leak(ImmExprRef::Lit($half_mask)),
                    )),
                ),
                elem_bits: ImmExprRef::Lit($in_eb),
            },
            MicroOpRef::VExtract {
                dst: 4 + $shift,
                vec: 1 + $shift,
                lane: ImmExprRef::Add(
                    leak(ImmExprRef::Shr(
                        leak(ImmExprRef::Sub(
                            leak(ImmExprRef::Lane),
                            leak(ImmExprRef::And(
                                leak(ImmExprRef::Lane),
                                leak(ImmExprRef::Lit($operand_mask)),
                            )),
                        )),
                        leak(ImmExprRef::Lit(1)),
                    )),
                    leak(ImmExprRef::And(
                        leak(ImmExprRef::Lane),
                        leak(ImmExprRef::Lit($half_mask)),
                    )),
                ),
                elem_bits: ImmExprRef::Lit($in_eb),
            },
            MicroOpRef::Const {
                dst: 5 + $shift,
                val: ImmExprRef::Xor(
                    leak(ImmExprRef::Shr(
                        leak(ImmExprRef::And(
                            leak(ImmExprRef::Lane),
                            leak(ImmExprRef::Lit($half)),
                        )),
                        leak(ImmExprRef::Lit($log2half)),
                    )),
                    leak(ImmExprRef::Lit(1)),
                ),
                w: ImmExprRef::Lit(1),
            },
            MicroOpRef::Select {
                dst: 6 + $shift,
                cond: 5 + $shift,
                a: 3 + $shift,
                b: 4 + $shift,
            },
            MicroOpRef::Cmp {
                dst: 8 + $shift,
                op: CmpOp::SGt,
                a: 6 + $shift,
                b: 7 + $shift,
            },
            MicroOpRef::Select {
                dst: 9 + $shift,
                cond: 8 + $shift,
                a: 7 + $shift,
                b: 6 + $shift,
            },
            MicroOpRef::Cmp {
                dst: 11 + $shift,
                op: CmpOp::SLt,
                a: 9 + $shift,
                b: 10 + $shift,
            },
            MicroOpRef::Select {
                dst: 12 + $shift,
                cond: 11 + $shift,
                a: 10 + $shift,
                b: 9 + $shift,
            },
            MicroOpRef::Trunc {
                dst: 13 + $shift,
                a: 12 + $shift,
                w: ImmExprRef::Lit($out_eb),
            },
            MicroOpRef::VInsert {
                dst: 2 + $shift,
                vec: 2 + $shift,
                elem: 13 + $shift,
                lane: ImmExprRef::Lane,
            },
        ]
    };
}

/// The nine lane constants one PACK* route is built from. Named fields
/// because every one of them is an `i64`, so a positional swap between,
/// say, `half_mask` and `operand_mask` would silently build a different
/// expected program and still compile.
struct PackShape {
    in_eb: i64,
    out_eb: i64,
    half: i64,
    half_mask: i64,
    log2half: i64,
    operand_mask: i64,
    lower_bound: i64,
    upper_bound: i64,
    lanes: i64,
}

fn pack_sse(request: PackShape) -> String {
    let PackShape {
        in_eb,
        out_eb,
        half,
        half_mask,
        log2half,
        operand_mask,
        lower_bound,
        upper_bound,
        lanes,
    } = request;

    let body = pack_body!(
        in_eb,
        out_eb,
        half,
        half_mask,
        log2half,
        operand_mask,
        lower_bound,
        upper_bound,
        0
    );
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 0,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(128),
        },
        // Lane-independent saturation bounds, hoisted out of the loop.
        MicroOpRef::Const {
            dst: 7,
            val: ImmExprRef::Lit(upper_bound),
            w: ImmExprRef::Lit(in_eb),
        },
        MicroOpRef::Const {
            dst: 10,
            val: ImmExprRef::Lit(lower_bound),
            w: ImmExprRef::Lit(in_eb),
        },
        MicroOpRef::Unroll {
            count: ImmExprRef::Lit(lanes),
            body: &body,
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(14, &ops)))
}

/// The VEX sibling of [`PackShape`]: same nine-constant shape, except a
/// 256-bit route derives its lane count from `log2_out_eb` rather than
/// carrying `lanes` directly. Named fields for the same reason.
struct PackAvxShape {
    in_eb: i64,
    out_eb: i64,
    log2_out_eb: i64,
    half: i64,
    half_mask: i64,
    log2half: i64,
    operand_mask: i64,
    lower_bound: i64,
    upper_bound: i64,
    /// EVEX `{1toN}` routes (VPACK{SS,US}DW) read the rm source through a
    /// `has_broadcast` split that needs a fifteenth slot for the scalar; the
    /// scalar is allocated first, at slot 1.
    broadcast: bool,
}

fn pack_avx(request: PackAvxShape) -> String {
    let PackAvxShape {
        in_eb,
        out_eb,
        log2_out_eb,
        half,
        half_mask,
        log2half,
        operand_mask,
        lower_bound,
        upper_bound,
        broadcast,
    } = request;

    // The broadcast scalar claims slot 1, shifting every later slot up by one.
    let shift = u16::from(broadcast);
    let body = pack_body!(
        in_eb,
        out_eb,
        half,
        half_mask,
        log2half,
        operand_mask,
        lower_bound,
        upper_bound,
        shift
    );
    let lanes = ImmExprRef::Shr(
        leak(ImmExprRef::OperandWidth(0)),
        leak(ImmExprRef::Lit(log2_out_eb)),
    );
    let plain = [MicroOpRef::ReadOp {
        dst: 1 + shift,
        op: 2,
        w: ImmExprRef::OperandWidth(0),
    }];
    // EVEX `{1toN}`: one input-width element splat across the input lanes.
    let splat = [
        MicroOpRef::ReadOp {
            dst: 1,
            op: 2,
            w: ImmExprRef::Lit(in_eb),
        },
        MicroOpRef::VBroadcast {
            dst: 2,
            scalar: 1,
            elem_bits: ImmExprRef::Lit(in_eb),
            lanes: ImmExprRef::Shr(
                leak(ImmExprRef::OperandWidth(0)),
                leak(ImmExprRef::Add(
                    leak(ImmExprRef::Lit(log2_out_eb)),
                    leak(ImmExprRef::Lit(1)),
                )),
            ),
        },
    ];
    let src1 = if broadcast {
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then: &splat,
            els: &plain,
        }
    } else {
        plain[0]
    };
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::OperandWidth(0),
        },
        src1,
        MicroOpRef::Const {
            dst: 2 + shift,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        // Lane-independent saturation bounds, hoisted out of the loop.
        MicroOpRef::Const {
            dst: 7 + shift,
            val: ImmExprRef::Lit(upper_bound),
            w: ImmExprRef::Lit(in_eb),
        },
        MicroOpRef::Const {
            dst: 10 + shift,
            val: ImmExprRef::Lit(lower_bound),
            w: ImmExprRef::Lit(in_eb),
        },
        MicroOpRef::Unroll {
            count: lanes,
            body: &body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 2 + shift,
            elem_bits: ImmExprRef::Lit(out_eb),
            lanes,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    let slots = if broadcast { 15 } else { 14 };
    format!("{}", display_sem_program(&SemProgramRef::new(slots, &ops)))
}

#[test]
fn pack_sse_asem_reproduces_checked_in_module() {
    let path = repo_root().join("architectura/semantics/x86/pack_sse.asem");
    let source = std::fs::read_to_string(&path).expect("read pack_sse.asem");
    let loader = architectura_lang::FileLoader::new("pack_sse.asem", &path);
    let generated =
        architectura_lang::compile_to_rust_with_loader("pack_sse.asem", &source, &loader)
            .unwrap_or_else(|d| panic!("pack_sse.asem must compile:\n{}", d.render()));
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn each_route_is_the_exact_packed_narrowing_structure() {
    let path = repo_root().join("architectura/semantics/x86/pack_sse.asem");
    let source = std::fs::read_to_string(&path).expect("read pack_sse.asem");
    let unit = common::compile_with_avx_enabled(&path, &source);

    for (route, expected) in [
        (
            "PACKSSWB",
            pack_sse(PackShape {
                in_eb: 16,
                out_eb: 8,
                half: 8,
                half_mask: 7,
                log2half: 3,
                operand_mask: 15,
                lower_bound: -128,
                upper_bound: 127,
                lanes: 16,
            }),
        ),
        (
            "PACKSSDW",
            pack_sse(PackShape {
                in_eb: 32,
                out_eb: 16,
                half: 4,
                half_mask: 3,
                log2half: 2,
                operand_mask: 7,
                lower_bound: -32768,
                upper_bound: 32767,
                lanes: 8,
            }),
        ),
        (
            "PACKUSWB",
            pack_sse(PackShape {
                in_eb: 16,
                out_eb: 8,
                half: 8,
                half_mask: 7,
                log2half: 3,
                operand_mask: 15,
                lower_bound: 0,
                upper_bound: 255,
                lanes: 16,
            }),
        ),
        (
            "PACKUSDW",
            pack_sse(PackShape {
                in_eb: 32,
                out_eb: 16,
                half: 4,
                half_mask: 3,
                log2half: 2,
                operand_mask: 7,
                lower_bound: 0,
                upper_bound: 65535,
                lanes: 8,
            }),
        ),
        (
            "VPACKSSWB",
            pack_avx(PackAvxShape {
                in_eb: 16,
                out_eb: 8,
                log2_out_eb: 3,
                half: 8,
                half_mask: 7,
                log2half: 3,
                operand_mask: 15,
                lower_bound: -128,
                upper_bound: 127,
                broadcast: false,
            }),
        ),
        (
            "VPACKSSDW.evex",
            pack_avx(PackAvxShape {
                in_eb: 32,
                out_eb: 16,
                log2_out_eb: 4,
                half: 4,
                half_mask: 3,
                log2half: 2,
                operand_mask: 7,
                lower_bound: -32768,
                upper_bound: 32767,
                broadcast: true,
            }),
        ),
        (
            "VPACKUSWB",
            pack_avx(PackAvxShape {
                in_eb: 16,
                out_eb: 8,
                log2_out_eb: 3,
                half: 8,
                half_mask: 7,
                log2half: 3,
                operand_mask: 15,
                lower_bound: 0,
                upper_bound: 255,
                broadcast: false,
            }),
        ),
        (
            "VPACKUSDW.evex",
            pack_avx(PackAvxShape {
                in_eb: 32,
                out_eb: 16,
                log2_out_eb: 4,
                half: 4,
                half_mask: 3,
                log2half: 2,
                operand_mask: 7,
                lower_bound: 0,
                upper_bound: 65535,
                broadcast: true,
            }),
        ),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected,
            "{route} is not the expected packed narrowing stream"
        );
    }
    assert_eq!(unit.programs.len(), 12);
}
