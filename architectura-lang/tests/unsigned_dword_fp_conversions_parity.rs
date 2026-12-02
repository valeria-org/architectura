//! Exact-stream parity for the six unsigned dword packed AVX conversions.
//!
//! The lane-by-lane EVEX conversion shapes are shared with the wide (qword)
//! unit and spelled out once in `common`.

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use architectura_core::RoundSrc;

mod common;
use common::{
    evex_broadcast_read, narrow_round, narrow_trunc, same_width_round, same_width_trunc, MXCSR,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn fp_to_u32(dst: u16, a: u16, status: Option<u16>, round: RoundSrc) -> MicroOpRef<'static> {
    MicroOpRef::FpToIntEx {
        dst,
        status,
        a,
        to: ImmExprRef::Lit(32),
        signed: false,
        round,
    }
}

fn u32_to_fp(dst: u16, a: u16, status: Option<u16>, round: RoundSrc) -> MicroOpRef<'static> {
    MicroOpRef::IntToFpEx {
        dst,
        status,
        a,
        to: ImmExprRef::Lit(32),
        signed: false,
        round,
    }
}

/// VCVTUDQ2PD: a dword widens to a double exactly, so this route rounds
/// nothing and folds nothing.
fn widen_exact() -> String {
    let body = [
        MicroOpRef::VExtract {
            dst: 3,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(32),
        },
        MicroOpRef::IntToFp {
            dst: 4,
            a: 3,
            to: ImmExprRef::Lit(64),
            signed: false,
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 4,
            lane: ImmExprRef::Lane,
        },
    ];
    let ops = [
        evex_broadcast_read(32, lanes0_6()),
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::Unroll {
            count: lanes0_6(),
            body: &body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
            elem_bits: ImmExprRef::Lit(64),
            lanes: lanes0_6(),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(5, &ops)))
}

fn lanes0_5() -> ImmExprRef<'static> {
    ImmExprRef::Shr(&ImmExprRef::OperandWidth(0), &ImmExprRef::Lit(5))
}

fn lanes0_6() -> ImmExprRef<'static> {
    ImmExprRef::Shr(&ImmExprRef::OperandWidth(0), &ImmExprRef::Lit(6))
}

/// The narrowing routes' lane count: operand 1's vector width, which stays the
/// whole source vector even when a `{1toN}` broadcast makes its memory operand
/// a single element.
fn lanes1_6() -> ImmExprRef<'static> {
    ImmExprRef::Shr(&ImmExprRef::OperandVectorWidth(1), &ImmExprRef::Lit(6))
}

#[test]
fn unsigned_dword_fp_conversions_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(
        root.join("architectura/semantics/x86/unsigned_dword_fp_conversions.asem"),
    )
    .expect("read unsigned_dword_fp_conversions.asem");
    let generated = architectura_lang::compile_to_rust_with_loader(
        "unsigned_dword_fp_conversions.asem",
        &source,
        &architectura_lang::FileLoader::new(
            "unsigned_dword_fp_conversions.asem",
            &root.join("architectura/semantics/x86/unsigned_dword_fp_conversions.asem"),
        ),
    )
    .unwrap_or_else(|d| {
        panic!(
            "unsigned_dword_fp_conversions.asem must compile:\n{}",
            d.render()
        )
    });
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn each_program_is_the_exact_handwritten_unsigned_dword_conversion_stream() {
    let root = repo_root();
    let source = std::fs::read_to_string(
        root.join("architectura/semantics/x86/unsigned_dword_fp_conversions.asem"),
    )
    .expect("read unsigned_dword_fp_conversions.asem");
    let unit = architectura_lang::compile_with_loader(
        "unsigned_dword_fp_conversions.asem",
        &source,
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "unsigned_dword_fp_conversions.asem",
            &root.join("architectura/semantics/x86/unsigned_dword_fp_conversions.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));

    let expected = [
        (
            "VCVTPS2UDQ",
            // `{er}` overrides only MXCSR.RC: DAZ still applies to the source.
            same_width_round(
                fp_to_u32,
                RoundSrc::EmbeddedWithControlReg(MXCSR),
                32,
                32,
                lanes0_5(),
            ),
        ),
        (
            "VCVTTPS2UDQ",
            same_width_trunc(fp_to_u32, 32, 32, lanes0_5()),
        ),
        (
            "VCVTPD2UDQ",
            narrow_round(
                fp_to_u32,
                RoundSrc::EmbeddedWithControlReg(MXCSR),
                lanes1_6(),
            ),
        ),
        ("VCVTTPD2UDQ", narrow_trunc(fp_to_u32, lanes1_6())),
        (
            "VCVTUDQ2PS",
            // An integer source has no denormal for DAZ to flush, so the
            // `{er}` arm names the embedded RC alone.
            same_width_round(u32_to_fp, RoundSrc::Embedded, 32, 32, lanes0_5()),
        ),
        ("VCVTUDQ2PD", widen_exact()),
    ];

    for (route, expected) in expected {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        let got = format!("{}", display_sem_program(&program.program.as_program()));
        assert_eq!(got, expected, "{route} is not the exact handwritten stream");
    }
    assert_eq!(unit.programs.len(), 6);
}
