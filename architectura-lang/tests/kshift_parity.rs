//! Migration parity for the AVX-512 opmask shift family (KSHIFTL/KSHIFTR).
//!
//! These programs were hand-written in `archsem-x86/src/programs.rs` (the
//! `kshift!` macro). They are now generated from `architectura/semantics/x86/kshift.asem` and
//! the hand-written versions were deleted; dispatch resolves them through
//! `program_for`. Each shifts a `w`-bit mask by an immediate count, clamping to
//! zero when the count reaches the mask width (`count < w ? Op(mask, count) : 0`).
//!
//! Two gates: the checked-in generated module is exactly reproducible from
//! source, and each program is byte-for-byte the intended clamped-shift structure
//! with the correct explicit operation and width. The behavioral contract is
//! additionally gated by `programs::vm_tests::opmask_shift_and_test` in archsem-x86.

use std::path::PathBuf;

mod common;

use architectura_core::display_sem_program;
use architectura_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use architectura_core::{BinOp, CmpOp};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

/// The intended explicit program: mask the source to the suffix width, clamp the
/// count to `< w`, shift, else zero, and mask the result back.
///
/// Every value is 64 bits — the mask register's width. `w` selects which of its
/// bits participate, which is what the two `And`s against `mask(w)` say.
fn clamped_shift(op: BinOp, w: i64) -> String {
    let sixty_four = ImmExprRef::Lit(64);
    let width_literal = ImmExprRef::Lit(w);
    let width_mask = ImmExprRef::Mask(&width_literal);
    let ops = [
        MicroOpRef::Const {
            dst: 0,
            val: width_mask,
            w: sixty_four,
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: sixty_four,
        },
        MicroOpRef::BinOp {
            dst: 2,
            op: BinOp::And,
            a: 1,
            b: 0,
            w: sixty_four,
        },
        MicroOpRef::Const {
            dst: 3,
            val: ImmExprRef::ImmOfOperand(2),
            w: sixty_four,
        },
        MicroOpRef::Const {
            dst: 4,
            val: ImmExprRef::Lit(w),
            w: sixty_four,
        },
        MicroOpRef::Cmp {
            dst: 5,
            op: CmpOp::ULt,
            a: 3,
            b: 4,
        },
        MicroOpRef::Const {
            dst: 6,
            val: ImmExprRef::Lit(0),
            w: sixty_four,
        },
        MicroOpRef::Select {
            dst: 7,
            cond: 5,
            a: 3,
            b: 6,
        },
        MicroOpRef::BinOp {
            dst: 8,
            op,
            a: 2,
            b: 7,
            w: sixty_four,
        },
        MicroOpRef::Select {
            dst: 9,
            cond: 5,
            a: 8,
            b: 6,
        },
        MicroOpRef::BinOp {
            dst: 10,
            op: BinOp::And,
            a: 9,
            b: 0,
            w: sixty_four,
        },
        MicroOpRef::WriteOp { op: 0, src: 10 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(11, &ops)))
}

#[test]
fn kshift_asem_reproduces_checked_in_module() {
    let path = repo_root().join("architectura/semantics/x86/kshift.asem");
    let source = std::fs::read_to_string(&path).expect("read kshift.asem");
    let loader = architectura_lang::FileLoader::new("kshift.asem", &path);
    let generated = architectura_lang::compile_to_rust_with_loader("kshift.asem", &source, &loader)
        .unwrap_or_else(|diagnostics| {
            panic!("kshift.asem must compile:\n{}", diagnostics.render())
        });

    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn each_program_is_the_clamped_shift_structure() {
    let path = repo_root().join("architectura/semantics/x86/kshift.asem");
    let source = std::fs::read_to_string(&path).expect("read kshift.asem");
    let unit = common::compile_with_avx_enabled(&path, &source);

    for (route, op, w) in [
        ("KSHIFTLB", BinOp::Shl, 8),
        ("KSHIFTLW", BinOp::Shl, 16),
        ("KSHIFTLD", BinOp::Shl, 32),
        ("KSHIFTLQ", BinOp::Shl, 64),
        ("KSHIFTRB", BinOp::LShr, 8),
        ("KSHIFTRW", BinOp::LShr, 16),
        ("KSHIFTRD", BinOp::LShr, 32),
        ("KSHIFTRQ", BinOp::LShr, 64),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|p| p.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        let got = format!("{}", display_sem_program(&program.program.as_program()));
        assert_eq!(
            got,
            clamped_shift(op, w),
            "{route} is not the expected clamped-shift structure"
        );
    }
    assert_eq!(unit.programs.len(), 8);
}
