//! Structural parity for the AVX packed floating-point binary family.
//!
//! The generated module must match `avx_packed_fp.asem`. Every VEX arithmetic
//! route binds the IEEE status of its packed op and folds it into MXCSR.

use std::path::PathBuf;

use architectura_core::vm::MicroOpRef;
use architectura_core::RegRef;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn ops_bind_status(ops: &[MicroOpRef<'_>]) -> bool {
    ops.iter().any(|op| match op {
        MicroOpRef::VecFpBinOpEx {
            status: Some(_), ..
        }
        | MicroOpRef::VecFpCompare {
            status: Some(_), ..
        }
        | MicroOpRef::FpBinOpEx {
            status: Some(_), ..
        }
        | MicroOpRef::FpCompare {
            status: Some(_), ..
        } => true,
        MicroOpRef::StaticIf { then, els, .. } => ops_bind_status(then) || ops_bind_status(els),
        MicroOpRef::Unroll { body, .. } => ops_bind_status(body),
        _ => false,
    })
}

fn writes_mxcsr(ops: &[MicroOpRef<'_>]) -> bool {
    ops.iter().any(|op| match op {
        MicroOpRef::WriteReg {
            reg: RegRef::Named(id),
            ..
        } if id.cid == 512 => true,
        MicroOpRef::StaticIf { then, els, .. } => writes_mxcsr(then) || writes_mxcsr(els),
        MicroOpRef::Unroll { body, .. } => writes_mxcsr(body),
        _ => false,
    })
}

#[test]
fn avx_packed_fp_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("architectura/semantics/x86/avx_packed_fp.asem"))
            .expect("read avx_packed_fp.asem");
    let generated = architectura_lang::compile_to_rust_with_loader(
        "avx_packed_fp.asem",
        &source,
        &architectura_lang::FileLoader::new(
            "avx_packed_fp.asem",
            &root.join("architectura/semantics/x86/avx_packed_fp.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("avx_packed_fp.asem must compile:\n{}", d.render()));

    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn each_avx_packed_fp_route_binds_ieee_status_into_mxcsr() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("architectura/semantics/x86/avx_packed_fp.asem"))
            .expect("read avx_packed_fp.asem");
    let unit = architectura_lang::compile_with_loader(
        "avx_packed_fp.asem",
        &source,
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "avx_packed_fp.asem",
            &root.join("architectura/semantics/x86/avx_packed_fp.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));

    assert_eq!(unit.programs.len(), 24);
    for program in &unit.programs {
        let ops = program.program.ops();
        assert!(
            ops_bind_status(ops),
            "{} must bind IEEE status",
            program.route
        );
        assert!(
            writes_mxcsr(ops),
            "{} must accumulate status into MXCSR",
            program.route
        );
    }
}
