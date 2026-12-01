//! Parity coverage for the explicit SSE3/SSE4.1/AVX FP lane/special family.
//!
//! The checked-in Rust module must remain reproducible from Asem, and every
//! route must retain the hand-written program's slot count and distinctive
//! immediate, rounding, flag, and implicit-mask structure.

use std::path::PathBuf;

use archsem_core::display_sem_program;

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
        .expect("generated module must contain a module doc comment");
    normalized[offset..].to_string()
}

fn source_and_unit() -> (String, archsem_lang::CompiledUnit) {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/fp_lane_special.asem"))
        .expect("read fp_lane_special.asem");
    let unit = archsem_lang::compile_with_loader(
        "fp_lane_special.asem",
        &source,
        &archsem_lang::RegisterEnv::new(),
        &archsem_lang::FileLoader::new(
            "fp_lane_special.asem",
            &root.join("semantics/x86/fp_lane_special.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("fp_lane_special.asem must compile:\n{}", d.render()));
    (source, unit)
}

const ROUTES: &[(&str, u16)] = &[
    ("HADDPS", 17),
    ("HADDPD", 17),
    ("HSUBPS", 17),
    ("HSUBPD", 17),
    ("VHADDPS", 17),
    ("VHADDPD", 17),
    ("VHSUBPS", 17),
    ("VHSUBPD", 17),
    ("ADDSUBPS", 17),
    ("ADDSUBPD", 17),
    ("VADDSUBPS", 17),
    ("VADDSUBPD", 17),
    ("MOVSLDUP", 3),
    ("MOVSHDUP", 3),
    ("MOVDDUP", 3),
    ("VMOVSLDUP", 3),
    ("VMOVSHDUP", 3),
    ("VMOVDDUP", 3),
    // ROUND* add the MXCSR.DAZ flush of their source ahead of the rounding split.
    ("ROUNDPS", 28),
    ("ROUNDPD", 28),
    ("VROUNDPS", 28),
    ("VROUNDPD", 28),
    ("ROUNDSS", 28),
    ("ROUNDSD", 28),
    ("VROUNDSS", 28),
    ("VROUNDSD", 28),
    ("DPPS", 27),
    ("VDPPS", 27),
    ("DPPD", 23),
    ("VDPPD", 23),
    ("VTESTPS", 15),
    ("VTESTPD", 15),
    ("PBLENDVB", 10),
    ("BLENDVPS", 10),
    ("BLENDVPD", 10),
    ("VPBLENDVB", 10),
    ("VBLENDVPS", 10),
    ("VBLENDVPD", 10),
];

#[test]
fn checked_in_module_is_reproducible_from_asem() {
    let root = repo_root();
    let (source, _) = source_and_unit();
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/fp_lane_special_programs.rs"))
            .expect("read generated fp_lane_special module");
    let generated = archsem_lang::compile_to_rust_with_loader(
        "fp_lane_special.asem",
        &source,
        &archsem_lang::FileLoader::new(
            "fp_lane_special.asem",
            &root.join("semantics/x86/fp_lane_special.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("fp_lane_special.asem must emit Rust:\n{}", d.render()));
    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "generated FP lane/special module diverges; regenerate with archsemc build --emit rust --write"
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
