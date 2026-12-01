//! Parity checks for the AMD FMA4 semantic routes.
//!
//! Three independent source operands, optional per-source negation, alternating
//! lane polarity, and scalar lane-0 replacement with the source-1 upper bits.
//! Negation is a sign flip of non-NaN operands only: hardware returns a NaN
//! source quieted with its own sign.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::FormMemoryFault;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn compiled() -> archsem_lang::CompiledUnit {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_fma.asem"))
        .expect("read avx_fma.asem");
    archsem_lang::compile_with_loader(
        "avx_fma.asem",
        &source,
        &archsem_lang::RegisterEnv::new(),
        &archsem_lang::FileLoader::new("avx_fma.asem", &root.join("semantics/x86/avx_fma.asem")),
    )
    .unwrap_or_else(|d| panic!("avx_fma.asem must compile:\n{}", d.render()))
}

#[test]
fn fma4_routes_and_forms_are_exhaustive() {
    let unit = compiled();
    let routes = [
        "VFMADDPS",
        "VFMADDPD",
        "VFMSUBPS",
        "VFMSUBPD",
        "VFNMADDPS",
        "VFNMADDPD",
        "VFNMSUBPS",
        "VFNMSUBPD",
        "VFMADDSUBPS",
        "VFMADDSUBPD",
        "VFMSUBADDPS",
        "VFMSUBADDPD",
        "VFMADDSS",
        "VFMADDSD",
        "VFMSUBSS",
        "VFMSUBSD",
        "VFNMADDSS",
        "VFNMADDSD",
        "VFNMSUBSS",
        "VFNMSUBSD",
    ];
    assert_eq!(unit.programs.len(), 80, "60 existing FMA3 + 20 FMA4 routes");
    assert_eq!(
        unit.forms.len(),
        292,
        "96 VEX FMA3 + 132 EVEX FMA3 + 64 FMA4 forms"
    );

    for route in routes {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("missing FMA4 route {route}"));
        let rendered = format!("{}", display_sem_program(&program.program.as_program()));
        assert!(
            rendered.contains("FpFma"),
            "{route} must fuse multiply-add: {rendered}"
        );
        assert!(rendered.contains("ReadOp"), "{route} must read all sources");
        assert!(rendered.contains("WriteOp"), "{route} must write operand 0");

        assert!(
            !rendered.contains("FpUnary") && !rendered.contains("VecFpUnOp"),
            "{route} must not negate by an unconditional sign flip: {rendered}"
        );
        if route.starts_with("VFN") || route.starts_with("VFMSUB") || route.starts_with("VFMADDSUB")
        {
            assert!(
                rendered.contains("Xor") && rendered.contains("UGt"),
                "{route} must flip the sign of non-NaN operands only"
            );
        }
        if route.ends_with("SS") || route.ends_with("SD") {
            assert!(
                rendered.contains("VInsert"),
                "{route} must preserve scalar upper lanes"
            );
        } else if route.starts_with("VFMADDSUB") || route.starts_with("VFMSUBADD") {
            assert!(
                rendered.contains("LaneEven"),
                "{route} must preserve lane alternation"
            );
        }
    }

    let fma4_forms = unit
        .forms
        .iter()
        .filter(|form| {
            form.descriptor
                .features
                .iter()
                .any(|feature| feature == "fma4")
        })
        .collect::<Vec<_>>();
    assert_eq!(fma4_forms.len(), 64);
    for form in fma4_forms {
        assert!(
            form.descriptor.decoder.contains("_xmm_") || form.descriptor.decoder.contains("_ymm_")
        );
        assert_eq!(form.extensions.memory_effects.len(), 1);
        assert!(matches!(
            form.extensions.memory_effects[0].fault,
            FormMemoryFault::MayFault
        ));
    }
}

#[test]
fn fma4_generated_module_is_reproducible() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_fma.asem"))
        .expect("read avx_fma.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/avx_fma_programs.rs"))
            .expect("read generated avx_fma module");
    let generated = archsem_lang::compile_to_rust_with_loader(
        "avx_fma.asem",
        &source,
        &archsem_lang::FileLoader::new("avx_fma.asem", &root.join("semantics/x86/avx_fma.asem")),
    )
    .unwrap_or_else(|d| panic!("avx_fma.asem must compile:\n{}", d.render()));
    let normalize = |text: &str| {
        let text = text.replace("\r\n", "\n");
        text[text.find("//!").expect("generated module doc comment")..].to_string()
    };
    assert_eq!(normalize(&generated), normalize(&checked_in));
}
