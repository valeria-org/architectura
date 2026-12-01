//! Migration parity for the SSE packed floating-point binary family.
//!
//! These programs were hand-written in `archsem-x86/src/programs.rs` using
//! the `packed_fp!` stream (with `ADDPS` written out explicitly). They are now
//! generated from `semantics/x86/packed_fp_binary.asem`. The separate
//! `SQRTPS`/`SQRTPD` routes remain hand-written because `FpUnary` has no Asem
//! surface.
//!
//! Two gates: the checked-in generated module is exactly reproducible from
//! source, and every route is byte-identical to the six-slot packed-lane
//! structure of the original hand-written program.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, RegRef, SemProgramRef};
use archsem_core::{BinOp, FpCmp, FpOp};

mod common;
use common::{daz_flush_packed, daz_prelude_packed};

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

/// The exact packed FP program: read two 128-bit vectors, apply one packed
/// `VecFpBinOp` over their lanes, and write the result back to operand 0.
/// This used to be a zero accumulator plus a per-lane extract/op/insert unroll.
fn packed_fp_binary(op: FpOp, elem_bits: i64, lanes: i64) -> String {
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
        MicroOpRef::VecFpBinOpEx {
            dst: 2,
            // One IEEE status for the whole vector: MXCSR has a single set of
            // six sticky bits, so the union across lanes is the only thing the
            // destination can hold.
            status: Some(3),
            op,
            a: 0,
            b: 1,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: ImmExprRef::Lit(lanes),
            round: archsem_core::RoundSrc::ControlReg(archsem_core::RegisterId::system(512, 0)),
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        // The MXCSR fold: bit 0 stays at IE, bits 1-4 shift up one to ZE..PE,
        // bit 5 shifts down four to DE, then OR into the sticky register.
        u32_const(4, 1),
        u32_const(5, 4),
        u32_const(6, 30),
        u32_const(7, 32),
        u32_binop(8, BinOp::And, 3, 4),
        u32_binop(9, BinOp::And, 3, 6),
        u32_binop(9, BinOp::Shl, 9, 4),
        u32_binop(10, BinOp::And, 3, 7),
        u32_binop(10, BinOp::LShr, 10, 5),
        u32_binop(11, BinOp::Or, 8, 9),
        u32_binop(11, BinOp::Or, 11, 10),
        MicroOpRef::ReadReg {
            dst: 12,
            reg: RegRef::Named(archsem_core::RegisterId::system(512, 0)),
            w: ImmExprRef::Lit(32),
        },
        u32_binop(12, BinOp::Or, 12, 11),
        MicroOpRef::WriteReg {
            reg: RegRef::Named(archsem_core::RegisterId::system(512, 0)),
            src: 12,
            w: ImmExprRef::Lit(32),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(13, &ops)))
}

/// x86 `MINP*`/`MAXP*` are the asymmetric per-lane `(SRC1 OP SRC2) ? SRC1 : SRC2`
/// form, not `FpOp::Min`/`Max` (the NaN-propagating ARM contract). The per-lane
/// `VecFpCompare` mask blends the two sources, so SRC2 wins on NaN and on a
/// signed-zero tie.
fn packed_fp_minmax(pred: FpCmp, elem_bits: i64, lanes: i64) -> String {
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
    ];
    // MXCSR.DAZ: both sources are flushed lane-wise (prelude in 2..=10, SRC1
    // into slot 15, SRC2 into slot 20) before the comparison selects.
    let (n, w) = (ImmExprRef::Lit(lanes), ImmExprRef::Lit(128));
    ops.extend(daz_prelude_packed(2, elem_bits, n, w));
    ops.extend(daz_flush_packed(0, 2, 11, elem_bits, n, w));
    ops.extend(daz_flush_packed(1, 2, 16, elem_bits, n, w));
    ops.extend([
        // MIN/MAX round nothing, but an sNaN operand still raises IE and the
        // comparison is where the lanes are observed, so the status is bound
        // here — one for the whole vector, the union across lanes.
        MicroOpRef::VecFpCompare {
            dst: 21,
            status: Some(22),
            pred,
            a: 15,
            b: 20,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: ImmExprRef::Lit(lanes),
        },
        // `FpCmp` is a quiet vocabulary, so the `olt` status reports INVALID only
        // for an sNaN lane. x86 MIN/MAX raise IE for any NaN, so a second `uno`
        // comparison supplies the QNaN half; its own status is merged because
        // both comparisons see the same lanes, and its mask is nonzero exactly
        // when some lane held a NaN.
        MicroOpRef::VecFpCompare {
            dst: 23,
            status: Some(24),
            pred: FpCmp::Uno,
            a: 15,
            b: 20,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: ImmExprRef::Lit(lanes),
        },
        u32_binop(22, BinOp::Or, 22, 24),
        MicroOpRef::Const {
            dst: 25,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::Cmp {
            dst: 26,
            op: archsem_core::CmpOp::Ne,
            a: 23,
            b: 25,
        },
        MicroOpRef::Zext {
            dst: 27,
            a: 26,
            w: ImmExprRef::Lit(32),
        },
        // Merged into the neutral `raised` set rather than into the folded
        // MXCSR image: bit 0 is INVALID there and IE here, and the fold maps
        // bit 0 to bit 0, so the two placements are the same architecturally.
        // `raised` is the one the shared `accumulate_mxcsr_status` fragment can
        // see, which is why the term goes in before the expansion.
        u32_binop(22, BinOp::Or, 22, 27),
        MicroOpRef::BinOp {
            dst: 28,
            op: BinOp::And,
            a: 15,
            b: 21,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::BinOp {
            dst: 29,
            op: BinOp::AndNot,
            a: 20,
            b: 21,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::BinOp {
            dst: 30,
            op: BinOp::Or,
            a: 28,
            b: 29,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::WriteOp { op: 0, src: 30 },
        // The MXCSR fold, with the unordered IE term already in `raised`.
        u32_const(31, 1),
        u32_const(32, 4),
        u32_const(33, 30),
        u32_const(34, 32),
        u32_binop(35, BinOp::And, 22, 31),
        u32_binop(36, BinOp::And, 22, 33),
        u32_binop(36, BinOp::Shl, 36, 31),
        u32_binop(37, BinOp::And, 22, 34),
        u32_binop(37, BinOp::LShr, 37, 32),
        u32_binop(38, BinOp::Or, 35, 36),
        u32_binop(38, BinOp::Or, 38, 37),
        MicroOpRef::ReadReg {
            dst: 39,
            reg: RegRef::Named(archsem_core::RegisterId::system(512, 0)),
            w: ImmExprRef::Lit(32),
        },
        u32_binop(39, BinOp::Or, 39, 38),
        MicroOpRef::WriteReg {
            reg: RegRef::Named(archsem_core::RegisterId::system(512, 0)),
            src: 39,
            w: ImmExprRef::Lit(32),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]);
    format!("{}", display_sem_program(&SemProgramRef::new(40, &ops)))
}

#[test]
fn packed_fp_binary_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/packed_fp_binary.asem"))
        .expect("read packed_fp_binary.asem");
    let checked_in = std::fs::read_to_string(
        root.join("archsem-x86/src/generated/packed_fp_binary_programs.rs"),
    )
    .expect("read packed_fp_binary_programs.rs");

    let generated = archsem_lang::compile_to_rust_with_loader(
        "packed_fp_binary.asem",
        &source,
        &archsem_lang::FileLoader::new(
            "packed_fp_binary.asem",
            &root.join("semantics/x86/packed_fp_binary.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("packed_fp_binary.asem must compile:\n{}", d.render()));

    let (generated_body, checked_body) = (module_body(&generated), module_body(&checked_in));
    if generated_body != checked_body {
        let first_diff = generated_body
            .lines()
            .zip(checked_body.lines())
            .enumerate()
            .find(|(_, (a, b))| a != b);
        if let Some((line, (got, want))) = first_diff {
            panic!(
                "packed FP binary module diverges at body line {}:\n  generated: {got:?}\n  checked-in: {want:?}",
                line + 1
            );
        }
        panic!(
            "packed FP binary module length differs; regenerate with archsemc build --emit rust --write"
        );
    }
}

#[test]
fn each_program_is_the_expected_packed_structure() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/packed_fp_binary.asem"))
        .expect("read packed_fp_binary.asem");
    let unit = archsem_lang::compile_with_loader(
        "packed_fp_binary.asem",
        &source,
        &archsem_lang::RegisterEnv::new(),
        &archsem_lang::FileLoader::new(
            "packed_fp_binary.asem",
            &root.join("semantics/x86/packed_fp_binary.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));

    for (route, op, elem_bits, lanes) in [
        ("ADDPS", FpOp::Add, 32, 4),
        ("ADDPD", FpOp::Add, 64, 2),
        ("SUBPS", FpOp::Sub, 32, 4),
        ("SUBPD", FpOp::Sub, 64, 2),
        ("MULPS", FpOp::Mul, 32, 4),
        ("MULPD", FpOp::Mul, 64, 2),
        ("DIVPS", FpOp::Div, 32, 4),
        ("DIVPD", FpOp::Div, 64, 2),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        // Three, down from six: the lane temporaries are gone.
        // 3 for the packed value path, plus the status slot and the nine the
        // MXCSR fold binds.
        assert_eq!(program.program.slot_count(), 13, "{route} slot count");
        let got = format!("{}", display_sem_program(&program.program.as_program()));
        assert_eq!(
            got,
            packed_fp_binary(op, elem_bits, lanes),
            "{route} is not the expected packed structure"
        );
    }

    for (route, pred, elem_bits, lanes) in [
        ("MINPS", FpCmp::Olt, 32, 4),
        ("MINPD", FpCmp::Olt, 64, 2),
        ("MAXPS", FpCmp::Ogt, 32, 4),
        ("MAXPD", FpCmp::Ogt, 64, 2),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        // The compare-and-blend value path, both compare statuses, the
        // unordered IE term, and the MXCSR fold.
        assert_eq!(program.program.slot_count(), 40, "{route} slot count");
        let got = format!("{}", display_sem_program(&program.program.as_program()));
        assert_eq!(
            got,
            packed_fp_minmax(pred, elem_bits, lanes),
            "{route} is not the x86 asymmetric compare-and-blend structure"
        );
    }

    assert_eq!(unit.programs.len(), 12);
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
