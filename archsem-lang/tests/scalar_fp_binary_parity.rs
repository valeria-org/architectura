//! Migration parity for the scalar FP binary family.
//!
//! These programs were hand-written in `archsem-x86/src/programs.rs` (the
//! `scalar_fp!` macro). They are now generated from
//! `semantics/x86/scalar_fp_binary.asem`; the separate unary SQRT routes remain
//! hand-written because `FpUnary` has no Asem surface.
//!
//! Two gates: the checked-in generated module is exactly reproducible from
//! source, and every route is byte-identical to the six-slot lane-0 structure
//! of the original hand-written program.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, RegRef, SemProgramRef};
use archsem_core::{BinOp, FpCmp, FpOp};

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

/// The exact scalar FP binary program: read two 128-bit vectors, extract lane 0
/// from each, apply the FP operation at `elem_bits`, insert the result into the
/// destination vector's lane 0, write it back — and then accumulate the IEEE
/// exception status the operation raised into MXCSR's sticky flags.
///
/// The tail is the MXCSR fold. `FpExceptionFlags` orders its bits INVALID,
/// DIVIDE_BY_ZERO, OVERFLOW, UNDERFLOW, INEXACT, SUBNORMAL_INPUT; MXCSR orders
/// them IE, DE, ZE, OE, UE, PE. The permutation collapses to three masked
/// pieces — bit 0 stays, bits 1..4 shift up one, bit 5 shifts down four — and
/// the result is OR'd into MXCSR rather than replacing it, because the
/// architectural flags are sticky.
fn scalar_fp_binary(op: FpOp, elem_bits: i64) -> String {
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
        MicroOpRef::VExtract {
            dst: 2,
            vec: 0,
            lane: ImmExprRef::Lit(0),
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VExtract {
            dst: 3,
            vec: 1,
            lane: ImmExprRef::Lit(0),
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::FpBinOpEx {
            dst: 4,
            op,
            a: 2,
            b: 3,
            w: ImmExprRef::Lit(elem_bits),
            status: Some(5),
            round: archsem_core::RoundSrc::ControlReg(archsem_core::RegisterId::system(512, 0)),
        },
        MicroOpRef::VInsert {
            dst: 6,
            vec: 0,
            elem: 4,
            lane: ImmExprRef::Lit(0),
        },
        MicroOpRef::WriteOp { op: 0, src: 6 },
        // const 1, 4, 30, 32
        u32_const(7, 1),
        u32_const(8, 4),
        u32_const(9, 30),
        u32_const(10, 32),
        // INVALID stays at IE.
        u32_binop(11, BinOp::And, 5, 7),
        // DIVIDE_BY_ZERO..INEXACT shift up one, to ZE..PE.
        u32_binop(12, BinOp::And, 5, 9),
        u32_binop(12, BinOp::Shl, 12, 7),
        // SUBNORMAL_INPUT shifts down four, to DE.
        u32_binop(13, BinOp::And, 5, 10),
        u32_binop(13, BinOp::LShr, 13, 8),
        u32_binop(14, BinOp::Or, 11, 12),
        u32_binop(14, BinOp::Or, 14, 13),
        // Sticky: read, OR, write back.
        MicroOpRef::ReadReg {
            dst: 15,
            reg: RegRef::Named(archsem_core::RegisterId::system(512, 0)),
            w: ImmExprRef::Lit(32),
        },
        u32_binop(15, BinOp::Or, 15, 14),
        MicroOpRef::WriteReg {
            reg: RegRef::Named(archsem_core::RegisterId::system(512, 0)),
            src: 15,
            w: ImmExprRef::Lit(32),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(16, &ops)))
}

const fn u32_const(dst: u16, val: i64) -> MicroOpRef<'static> {
    MicroOpRef::Const {
        dst,
        val: ImmExprRef::Lit(val),
        w: ImmExprRef::Lit(32),
    }
}

const fn u32_binop(dst: u16, op: BinOp, a: u16, b: u16) -> MicroOpRef<'static> {
    MicroOpRef::BinOp {
        dst,
        op,
        a,
        b,
        w: ImmExprRef::Lit(32),
    }
}

/// The MXCSR.DAZ flush of one source lane: `value` becomes its signed zero in
/// slot `base + 4` when DAZ (slot 7) is set and its magnitude (masked by slot
/// 8) is below the smallest normal (slot 9).
fn daz_flush(value: u16, base: u16, elem_bits: i64) -> [MicroOpRef<'static>; 5] {
    let w = ImmExprRef::Lit(elem_bits);
    [
        MicroOpRef::BinOp {
            dst: base,
            op: BinOp::And,
            a: value,
            b: 8,
            w,
        },
        MicroOpRef::Cmp {
            dst: base + 1,
            op: archsem_core::CmpOp::ULt,
            a: base,
            b: 9,
        },
        MicroOpRef::BinOp {
            dst: base + 2,
            op: BinOp::And,
            a: base + 1,
            b: 7,
            w: ImmExprRef::Lit(1),
        },
        MicroOpRef::BinOp {
            dst: base + 3,
            op: BinOp::Xor,
            a: value,
            b: base,
            w,
        },
        MicroOpRef::Select {
            dst: base + 4,
            cond: base + 2,
            a: base + 3,
            b: value,
        },
    ]
}

/// x86 `MIN`/`MAX` are the asymmetric `(SRC1 OP SRC2) ? SRC1 : SRC2` form, not
/// `FpOp::Min`/`Max` (the NaN-propagating ARM contract), so SRC2 wins on NaN and
/// on a signed-zero tie. Both sources are first flushed under MXCSR.DAZ, so the
/// selected operand is the flushed one.
fn scalar_fp_minmax(pred: FpCmp, elem_bits: i64) -> String {
    let (magnitude, min_normal) = match elem_bits {
        32 => (
            ImmExprRef::Mask(&ImmExprRef::Sub(&ImmExprRef::Lit(32), &ImmExprRef::Lit(1))),
            ImmExprRef::Shl(&ImmExprRef::Lit(1), &ImmExprRef::Lit(23)),
        ),
        64 => (
            ImmExprRef::Mask(&ImmExprRef::Sub(&ImmExprRef::Lit(64), &ImmExprRef::Lit(1))),
            ImmExprRef::Shl(&ImmExprRef::Lit(1), &ImmExprRef::Lit(52)),
        ),
        other => panic!("no {other}-bit MIN/MAX"),
    };
    let mut ops = vec![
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
        MicroOpRef::VExtract {
            dst: 2,
            vec: 0,
            lane: ImmExprRef::Lit(0),
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VExtract {
            dst: 3,
            vec: 1,
            lane: ImmExprRef::Lit(0),
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        // MXCSR.DAZ is bit 6.
        MicroOpRef::ReadReg {
            dst: 4,
            reg: RegRef::Named(archsem_core::RegisterId::system(512, 0)),
            w: ImmExprRef::Lit(32),
        },
        u32_const(5, 6),
        u32_binop(6, BinOp::LShr, 4, 5),
        MicroOpRef::Trunc {
            dst: 7,
            a: 6,
            w: ImmExprRef::Lit(1),
        },
        MicroOpRef::Const {
            dst: 8,
            val: magnitude,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Const {
            dst: 9,
            val: min_normal,
            w: ImmExprRef::Lit(elem_bits),
        },
    ];
    // SRC1 lands in slot 14, SRC2 in slot 19.
    ops.extend(daz_flush(2, 10, elem_bits));
    ops.extend(daz_flush(3, 15, elem_bits));
    ops.extend([
        // MIN/MAX round nothing — they select an operand — but an sNaN operand
        // still raises IE, and the comparison is where the operands are
        // observed. Binding the compare's status is the whole architectural
        // exception result.
        MicroOpRef::FpCompare {
            dst: 20,
            status: Some(21),
            pred,
            a: 14,
            b: 19,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Select {
            dst: 22,
            cond: 20,
            a: 14,
            b: 19,
        },
        // `FpCmp` is a quiet vocabulary, so the `olt` status above reports
        // INVALID only for an sNaN operand. x86 MIN/MAX raise IE for any NaN,
        // so a second `uno` comparison supplies the QNaN half; its own status
        // is merged because both comparisons see the same operands.
        MicroOpRef::FpCompare {
            dst: 23,
            status: Some(24),
            pred: FpCmp::Uno,
            a: 14,
            b: 19,
            w: ImmExprRef::Lit(elem_bits),
        },
        u32_binop(21, BinOp::Or, 21, 24),
        MicroOpRef::Zext {
            dst: 25,
            a: 23,
            w: ImmExprRef::Lit(32),
        },
        // Merged into the neutral `raised` set rather than into the folded
        // MXCSR image: bit 0 is INVALID there and IE here, and the fold maps
        // bit 0 to bit 0, so the two placements are the same architecturally.
        // `raised` is the one the shared `accumulate_mxcsr_status` fragment can
        // see, which is why the term goes in before the expansion.
        u32_binop(21, BinOp::Or, 21, 25),
        MicroOpRef::VInsert {
            dst: 26,
            vec: 0,
            elem: 22,
            lane: ImmExprRef::Lit(0),
        },
        MicroOpRef::WriteOp { op: 0, src: 26 },
        // The MXCSR fold, with the unordered IE term already in `raised`.
        u32_const(27, 1),
        u32_const(28, 4),
        u32_const(29, 30),
        u32_const(30, 32),
        u32_binop(31, BinOp::And, 21, 27),
        u32_binop(32, BinOp::And, 21, 29),
        u32_binop(32, BinOp::Shl, 32, 27),
        u32_binop(33, BinOp::And, 21, 30),
        u32_binop(33, BinOp::LShr, 33, 28),
        u32_binop(34, BinOp::Or, 31, 32),
        u32_binop(34, BinOp::Or, 34, 33),
        MicroOpRef::ReadReg {
            dst: 35,
            reg: RegRef::Named(archsem_core::RegisterId::system(512, 0)),
            w: ImmExprRef::Lit(32),
        },
        u32_binop(35, BinOp::Or, 35, 34),
        MicroOpRef::WriteReg {
            reg: RegRef::Named(archsem_core::RegisterId::system(512, 0)),
            src: 35,
            w: ImmExprRef::Lit(32),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]);
    format!("{}", display_sem_program(&SemProgramRef::new(36, &ops)))
}

#[test]
fn scalar_fp_binary_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/scalar_fp_binary.asem"))
        .expect("read scalar_fp_binary.asem");
    let checked_in = std::fs::read_to_string(
        root.join("archsem-x86/src/generated/scalar_fp_binary_programs.rs"),
    )
    .expect("read scalar_fp_binary_programs.rs");

    let generated = archsem_lang::compile_to_rust_with_loader(
        "scalar_fp_binary.asem",
        &source,
        &archsem_lang::FileLoader::new(
            "scalar_fp_binary.asem",
            &root.join("semantics/x86/scalar_fp_binary.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("scalar_fp_binary.asem must compile:\n{}", d.render()));

    let (generated_body, checked_body) = (module_body(&generated), module_body(&checked_in));
    if generated_body != checked_body {
        let first_diff = generated_body
            .lines()
            .zip(checked_body.lines())
            .enumerate()
            .find(|(_, (a, b))| a != b);
        if let Some((line, (got, want))) = first_diff {
            panic!(
                "scalar FP binary module diverges at body line {}:\n  generated: {got:?}\n  checked-in: {want:?}",
                line + 1
            );
        }
        panic!(
            "scalar FP binary module length differs; regenerate with archsemc build --emit rust --write"
        );
    }
}

#[test]
fn each_program_is_the_hand_written_lane_zero_structure() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/scalar_fp_binary.asem"))
        .expect("read scalar_fp_binary.asem");
    let unit = archsem_lang::compile_with_loader(
        "scalar_fp_binary.asem",
        &source,
        &archsem_lang::RegisterEnv::new(),
        &archsem_lang::FileLoader::new(
            "scalar_fp_binary.asem",
            &root.join("semantics/x86/scalar_fp_binary.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));

    for (route, op, elem_bits) in [
        ("ADDSS", FpOp::Add, 32),
        ("ADDSD", FpOp::Add, 64),
        ("SUBSS", FpOp::Sub, 32),
        ("SUBSD", FpOp::Sub, 64),
        ("MULSS", FpOp::Mul, 32),
        ("MULSD", FpOp::Mul, 64),
        ("DIVSS", FpOp::Div, 32),
        ("DIVSD", FpOp::Div, 64),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        // 6 for the lane-0 value path, plus the status slot and the nine the
        // MXCSR fold binds.
        assert_eq!(program.program.slot_count(), 16, "{route} slot count");
        let got = format!("{}", display_sem_program(&program.program.as_program()));
        assert_eq!(
            got,
            scalar_fp_binary(op, elem_bits),
            "{route} is not the expected hand-written lane-0 structure"
        );
    }

    for (route, pred, elem_bits) in [
        ("MINSS", FpCmp::Olt, 32),
        ("MINSD", FpCmp::Olt, 64),
        ("MAXSS", FpCmp::Ogt, 32),
        ("MAXSD", FpCmp::Ogt, 64),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        // The DAZ prelude and both lane flushes, the compare-and-select value
        // path, both compare statuses, the unordered IE term, and the MXCSR fold.
        assert_eq!(program.program.slot_count(), 36, "{route} slot count");
        let got = format!("{}", display_sem_program(&program.program.as_program()));
        assert_eq!(
            got,
            scalar_fp_minmax(pred, elem_bits),
            "{route} is not the x86 asymmetric compare-and-select structure"
        );
    }

    assert_eq!(unit.programs.len(), 12);
}
