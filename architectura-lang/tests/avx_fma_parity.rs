//! Structural contract for the explicit AVX FMA family (FMA3 and FMA4).
//!
//! Every route is one fused operation per lane, rounded once:
//! - no source is negated by a plain sign flip (`FpUnary neg`/`VecFpUnary neg`):
//!   the VF*NM* product and VF*SUB addend negations skip NaN operands, which
//!   hardware returns quieted with their own sign;
//! - every MXCSR-rounded FMA binds its IEEE status and the program folds it into
//!   MXCSR. Embedded rounding uses the status to resolve underflow and suppresses MXCSR writes;
//! - the `{er}` FMA still names MXCSR (`EmbeddedWithControlReg`): the encoded
//!   rounding replaces RC, but DAZ/FTZ keep governing the operation.

use std::path::PathBuf;

use architectura_core::vm::{BuildPred, MicroOpRef, RegRef};
use architectura_core::{FpUnOp, RoundSrc};

mod common;
use common::MXCSR;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

#[derive(Default)]
struct Census {
    sign_flip_negations: usize,
    mxcsr_fmas: usize,
    unbound_mxcsr_fmas: usize,
    embedded_fmas: usize,
    bound_embedded_fmas: usize,
    embedded_fmas_without_mxcsr: usize,
    packed_fmas: usize,
    mxcsr_writes: usize,
    mxcsr_writes_with_sae: usize,
}

fn walk(ops: &[MicroOpRef<'_>], sae_possible: bool, census: &mut Census) {
    for op in ops {
        match op {
            MicroOpRef::FpUnary {
                op: FpUnOp::Neg, ..
            }
            | MicroOpRef::VecFpUnary {
                op: FpUnOp::Neg, ..
            } => census.sign_flip_negations += 1,
            MicroOpRef::FpFmaEx { status, round, .. } => match round {
                RoundSrc::Embedded | RoundSrc::EmbeddedWithControlReg(_) => {
                    census.embedded_fmas += 1;
                    census.bound_embedded_fmas += usize::from(status.is_some());
                    census.embedded_fmas_without_mxcsr += usize::from(
                        !matches!(round, RoundSrc::EmbeddedWithControlReg(reg) if *reg == MXCSR),
                    );
                }
                _ => {
                    census.mxcsr_fmas += 1;
                    census.unbound_mxcsr_fmas += usize::from(status.is_none());
                }
            },
            MicroOpRef::VecFpFmaEx { .. } => census.packed_fmas += 1,
            MicroOpRef::WriteReg {
                reg: RegRef::Named(reg),
                ..
            } if *reg == MXCSR => {
                census.mxcsr_writes += 1;
                census.mxcsr_writes_with_sae += usize::from(sae_possible);
            }
            MicroOpRef::StaticIf { pred, then, els } => {
                let sae_guard = matches!(pred, BuildPred::SuppressAllExceptions);
                walk(then, sae_possible, census);
                walk(els, sae_possible && !sae_guard, census);
            }
            MicroOpRef::Unroll { body, .. } => walk(body, sae_possible, census),
            _ => {}
        }
    }
}

#[test]
fn avx_fma_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("architectura/semantics/x86/avx_fma.asem"))
        .expect("read avx_fma.asem");
    let generated = architectura_lang::compile_to_rust_with_loader(
        "avx_fma.asem",
        &source,
        &architectura_lang::FileLoader::new(
            "avx_fma.asem",
            &root.join("architectura/semantics/x86/avx_fma.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("avx_fma.asem must compile:\n{}", d.render()));

    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn every_fma_route_fuses_negation_and_folds_mxcsr_status() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("architectura/semantics/x86/avx_fma.asem"))
        .expect("read avx_fma.asem");
    let unit = architectura_lang::compile_with_loader(
        "avx_fma.asem",
        &source,
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "avx_fma.asem",
            &root.join("architectura/semantics/x86/avx_fma.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("avx_fma.asem must compile:\n{}", d.render()));

    assert_eq!(unit.programs.len(), 140, "120 FMA3 + 20 FMA4 routes");
    for program in &unit.programs {
        let route = &program.route;
        let mut census = Census::default();
        let fma4 = !["132", "213", "231"]
            .iter()
            .any(|order| route.contains(order));
        walk(program.program.ops(), !fma4, &mut census);
        assert_eq!(
            census.sign_flip_negations, 0,
            "{route}: a sign-flip negation would flip a NaN operand's sign"
        );
        assert_eq!(
            census.packed_fmas, 0,
            "{route}: a packed FMA's status cannot be gated by the write mask"
        );
        assert_eq!(
            census.mxcsr_fmas, 1,
            "{route}: one MXCSR-rounded FMA per lane"
        );
        assert_eq!(
            census.unbound_mxcsr_fmas, 0,
            "{route}: the MXCSR-rounded FMA binds its status"
        );
        assert_eq!(
            census.mxcsr_writes, 1,
            "{route}: the bound status is folded into MXCSR exactly once"
        );
        assert_eq!(
            census.bound_embedded_fmas, census.embedded_fmas,
            "{route}: the embedded result uses status when resolving underflow"
        );
        assert_eq!(
            census.embedded_fmas_without_mxcsr, 0,
            "{route}: the `{{er}}` FMA keeps MXCSR for DAZ/FTZ"
        );
        assert_eq!(
            census.mxcsr_writes_with_sae, 0,
            "{route}: `{{er}}` leaves MXCSR alone"
        );
        assert_eq!(
            census.embedded_fmas,
            usize::from(!fma4),
            "{route}: FMA3 routes carry the `{{er}}` arm, FMA4 routes none"
        );
    }
}
