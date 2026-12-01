//! Structural parity for the AVX packed floating-point binary family.
//!
//! The generated module must match `avx_packed_fp.asem`. Every VEX arithmetic
//! route binds the IEEE status of its packed op and folds it into MXCSR.

use std::path::PathBuf;

use archsem_core::vm::MicroOpRef;
use archsem_core::RegRef;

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
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_packed_fp.asem"))
        .expect("read avx_packed_fp.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/avx_packed_fp_programs.rs"))
            .expect("read avx_packed_fp_programs.rs");

    let generated = archsem_lang::compile_to_rust_with_loader(
        "avx_packed_fp.asem",
        &source,
        &archsem_lang::FileLoader::new(
            "avx_packed_fp.asem",
            &root.join("semantics/x86/avx_packed_fp.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("avx_packed_fp.asem must compile:\n{}", d.render()));

    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "generated avx_packed_fp module diverges; regenerate with archsemc build --emit rust --write"
    );
}

#[test]
fn each_avx_packed_fp_route_binds_ieee_status_into_mxcsr() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_packed_fp.asem"))
        .expect("read avx_packed_fp.asem");
    let unit = archsem_lang::compile_with_loader(
        "avx_packed_fp.asem",
        &source,
        &archsem_lang::RegisterEnv::new(),
        &archsem_lang::FileLoader::new(
            "avx_packed_fp.asem",
            &root.join("semantics/x86/avx_packed_fp.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));

    assert_eq!(unit.programs.len(), 12);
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
