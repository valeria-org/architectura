//! Structural contract for the explicit AVX FMA family (FMA3 and FMA4).
//!
//! Every route is one fused operation per lane, rounded once:
//! - no source is negated by a plain sign flip (`FpUnary neg`/`VecFpUnary neg`):
//!   the VF*NM* product and VF*SUB addend negations skip NaN operands, which
//!   hardware returns quieted with their own sign;
//! - every MXCSR-rounded FMA binds its IEEE status and the program folds it into
//!   MXCSR, while the `{er}` (implied SAE) arm binds none and leaves MXCSR alone.

use std::path::PathBuf;

use archsem_core::vm::{BuildPred, MicroOpRef, RegRef};
use archsem_core::{FpUnOp, RoundSrc};

mod common;
use common::MXCSR;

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

#[derive(Default)]
struct Census {
    sign_flip_negations: usize,
    mxcsr_fmas: usize,
    unbound_mxcsr_fmas: usize,
    embedded_fmas: usize,
    bound_embedded_fmas: usize,
    packed_fmas: usize,
    mxcsr_writes: usize,
    mxcsr_writes_in_embedded_arm: usize,
}

fn walk(ops: &[MicroOpRef<'_>], in_embedded_arm: bool, census: &mut Census) {
    for op in ops {
        match op {
            MicroOpRef::FpUnary {
                op: FpUnOp::Neg, ..
            }
            | MicroOpRef::VecFpUnary {
                op: FpUnOp::Neg, ..
            } => census.sign_flip_negations += 1,
            MicroOpRef::FpFmaEx { status, round, .. } => match round {
                RoundSrc::Embedded => {
                    census.embedded_fmas += 1;
                    census.bound_embedded_fmas += usize::from(status.is_some());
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
                census.mxcsr_writes_in_embedded_arm += usize::from(in_embedded_arm);
            }
            MicroOpRef::StaticIf { pred, then, els } => {
                let embedded = matches!(pred, BuildPred::HasEmbeddedRounding);
                walk(then, in_embedded_arm || embedded, census);
                walk(els, in_embedded_arm, census);
            }
            MicroOpRef::Unroll { body, .. } => walk(body, in_embedded_arm, census),
            _ => {}
        }
    }
}

#[test]
fn avx_fma_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_fma.asem"))
        .expect("read avx_fma.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/avx_fma_programs.rs"))
            .expect("read avx_fma_programs.rs");

    let generated = archsem_lang::compile_to_rust_with_loader(
        "avx_fma.asem",
        &source,
        &archsem_lang::FileLoader::new("avx_fma.asem", &root.join("semantics/x86/avx_fma.asem")),
    )
    .unwrap_or_else(|d| panic!("avx_fma.asem must compile:\n{}", d.render()));

    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "generated avx_fma module diverges; regenerate with archsemc build --emit rust --write"
    );
}

#[test]
fn every_fma_route_fuses_negation_and_folds_mxcsr_status() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_fma.asem"))
        .expect("read avx_fma.asem");
    let unit = archsem_lang::compile_with_loader(
        "avx_fma.asem",
        &source,
        &archsem_lang::RegisterEnv::new(),
        &archsem_lang::FileLoader::new("avx_fma.asem", &root.join("semantics/x86/avx_fma.asem")),
    )
    .unwrap_or_else(|d| panic!("avx_fma.asem must compile:\n{}", d.render()));

    assert_eq!(unit.programs.len(), 80, "60 FMA3 + 20 FMA4 routes");
    for program in &unit.programs {
        let route = &program.route;
        let mut census = Census::default();
        walk(program.program.ops(), false, &mut census);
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
            census.bound_embedded_fmas, 0,
            "{route}: `{{er}}` implies SAE and raises nothing"
        );
        assert_eq!(
            census.mxcsr_writes_in_embedded_arm, 0,
            "{route}: `{{er}}` leaves MXCSR alone"
        );
        let fma4 = !["132", "213", "231"]
            .iter()
            .any(|order| route.contains(order));
        assert_eq!(
            census.embedded_fmas,
            usize::from(!fma4),
            "{route}: FMA3 routes carry the `{{er}}` arm, FMA4 routes none"
        );
    }
}
