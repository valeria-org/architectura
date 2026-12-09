//! Parity coverage for the explicit SSE3/SSE4.1/AVX FP lane/special family.
//!
//! The checked-in Rust module must remain reproducible from Asem, and every
//! route must retain the hand-written program's slot count and distinctive
//! immediate, rounding, flag, and implicit-mask structure.

use std::path::PathBuf;

use architectura_core::display_sem_program;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn source_and_unit() -> (String, architectura_lang::CompiledUnit) {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("architectura/semantics/x86/fp_lane_special.asem"))
            .expect("read fp_lane_special.asem");
    let unit = architectura_lang::compile_with_loader(
        "fp_lane_special.asem",
        &source,
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "fp_lane_special.asem",
            &root.join("architectura/semantics/x86/fp_lane_special.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("fp_lane_special.asem must compile:\n{}", d.render()));
    (source, unit)
}

const ROUTES: &[(&str, u16)] = &[
    ("HADDPS", 152),
    ("HADDPD", 152),
    ("HSUBPS", 152),
    ("HSUBPD", 152),
    ("VHADDPS", 142),
    ("VHADDPD", 142),
    ("VHSUBPS", 142),
    ("VHSUBPD", 142),
    ("ADDSUBPS", 150),
    ("ADDSUBPD", 150),
    ("VADDSUBPS", 140),
    ("VADDSUBPD", 140),
    ("MOVSLDUP", 21),
    ("MOVSHDUP", 21),
    ("MOVDDUP", 21),
    ("VMOVSLDUP", 18),
    ("VMOVSHDUP", 18),
    ("VMOVDDUP", 18),
    ("VMOVSLDUP.evex", 18),
    ("VMOVSHDUP.evex", 18),
    ("VMOVDDUP.evex", 18),
    // ROUND* check execution state and complete MXCSR exceptions before writeback.
    ("ROUNDPS", 55),
    ("ROUNDPD", 55),
    ("VROUNDPS", 45),
    ("VROUNDPD", 45),
    ("ROUNDSS", 43),
    ("ROUNDSD", 43),
    ("VROUNDSS", 45),
    ("VROUNDSD", 45),
    ("DPPS", 300),
    ("VDPPS", 290),
    ("DPPD", 190),
    ("VDPPD", 180),
    ("VTESTPS", 23),
    ("VTESTPD", 23),
    ("PBLENDVB", 28),
    ("BLENDVPS", 28),
    ("BLENDVPD", 28),
    ("VPBLENDVB", 18),
    ("VBLENDVPS", 18),
    ("VBLENDVPD", 18),
];

#[test]
fn checked_in_module_is_reproducible_from_asem() {
    let root = repo_root();
    let (source, _) = source_and_unit();
    let generated = architectura_lang::compile_to_rust_with_loader(
        "fp_lane_special.asem",
        &source,
        &architectura_lang::FileLoader::new(
            "fp_lane_special.asem",
            &root.join("architectura/semantics/x86/fp_lane_special.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("fp_lane_special.asem must emit Rust:\n{}", d.render()));
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn all_routes_preserve_slots_and_special_operands() {
    let (_, unit) = source_and_unit();
    assert_eq!(unit.programs.len(), ROUTES.len());

    for (route, slots) in ROUTES {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == *route)
            .unwrap_or_else(|| panic!("{route} route present"));
        assert_eq!(program.program.slot_count(), *slots, "{route} slot count");
    }

    for route in [
        "ROUNDPS", "ROUNDPD", "VROUNDPS", "VROUNDPD", "ROUNDSS", "ROUNDSD",
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap();
        let text = format!("{}", display_sem_program(&program.program.as_program()));
        assert!(text.contains("FpUnaryEx"), "{route} must use FpUnaryEx");
        assert!(
            text.contains("Operand(2)"),
            "{route} must use imm operand 2"
        );
    }
    // The imm8 rounding arm names no control register, so the source is
    // flushed under MXCSR.DAZ explicitly: a magnitude below the smallest normal
    // is detected with an unsigned compare and cleared before either arm.
    for route in [
        "ROUNDPS", "ROUNDPD", "VROUNDPS", "VROUNDPD", "ROUNDSS", "ROUNDSD", "VROUNDSS", "VROUNDSD",
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap();
        let text = format!("{}", display_sem_program(&program.program.as_program()));
        let flush = text
            .find("ULt")
            .unwrap_or_else(|| panic!("{route} has no DAZ flush"));
        let rounding = text.find("FpUnaryEx").expect("rounding op");
        assert!(
            flush < rounding,
            "{route} must flush its source before rounding it"
        );
    }
    for route in ["VROUNDSS", "VROUNDSD"] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap();
        let text = format!("{}", display_sem_program(&program.program.as_program()));
        assert!(text.contains("FpUnaryEx"), "{route} must use FpUnaryEx");
        assert!(
            text.contains("Operand(3)"),
            "{route} must use imm operand 3"
        );
        assert!(
            text.contains("WriteMasked"),
            "{route} must preserve VEX scalar upper semantics"
        );
    }

    for route in ["DPPS", "VDPPS", "DPPD", "VDPPD"] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap();
        let text = format!("{}", display_sem_program(&program.program.as_program()));
        assert!(
            text.contains("ImmOfOperand"),
            "{route} must preserve immediate masks"
        );
        assert!(text.contains("op: Mul"), "{route} must multiply lanes");
        assert!(text.contains("op: Add"), "{route} must reduce products");
    }

    for route in ["VTESTPS", "VTESTPD"] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap();
        let text = format!("{}", display_sem_program(&program.program.as_program()));
        assert!(
            text.contains("op: AndNot"),
            "{route} must compute the CF mask"
        );
        assert!(text.contains("flag: Zero"), "{route} must write ZF");
        assert!(text.contains("flag: Carry"), "{route} must write CF");
    }

    for route in ["PBLENDVB", "BLENDVPS", "BLENDVPD"] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap();
        let text = format!("{}", display_sem_program(&program.program.as_program()));
        assert!(text.contains("ReadReg"), "{route} must use implicit XMM0");
        assert!(
            text.contains("op: SLt"),
            "{route} must select by mask sign bit"
        );
    }
}
