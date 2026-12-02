use iced_x86::{Code, OpCodeOperandKind};

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_scalar {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/scalar_shifts_bitops_programs.rs"
    ));
}

const EXPECTED_FIXED_IMMEDIATE_ONE: &[&str] = &[
    "Rcl_rm16_1",
    "Rcl_rm32_1",
    "Rcl_rm64_1",
    "Rcl_rm8_1",
    "Rcr_rm16_1",
    "Rcr_rm32_1",
    "Rcr_rm64_1",
    "Rcr_rm8_1",
    "Rol_rm16_1",
    "Rol_rm32_1",
    "Rol_rm64_1",
    "Rol_rm8_1",
    "Ror_rm16_1",
    "Ror_rm32_1",
    "Ror_rm64_1",
    "Ror_rm8_1",
    "Sal_rm16_1",
    "Sal_rm32_1",
    "Sal_rm64_1",
    "Sal_rm8_1",
    "Sar_rm16_1",
    "Sar_rm32_1",
    "Sar_rm64_1",
    "Sar_rm8_1",
    "Shl_rm16_1",
    "Shl_rm32_1",
    "Shl_rm64_1",
    "Shl_rm8_1",
    "Shr_rm16_1",
    "Shr_rm32_1",
    "Shr_rm64_1",
    "Shr_rm8_1",
];

#[test]
fn report_fixed_immediate_one_decoder_forms_and_source_coverage() {
    let source_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("semantics/x86");
    let source = std::fs::read_dir(source_root)
        .expect("archsem-x86/semantics source directory")
        .filter_map(Result::ok)
        .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "asem"))
        .filter_map(|entry| std::fs::read_to_string(entry.path()).ok())
        .collect::<Vec<_>>()
        .join("\n");

    let mut fixed_one = Code::values()
        .filter(|code| {
            code.op_code()
                .op_kinds()
                .contains(&OpCodeOperandKind::imm8_const_1)
        })
        .map(|code| {
            let spelling = format!("{code:?}");
            let mnemonic = format!("{:?}", code.mnemonic()).to_uppercase();
            let sourced = source.contains(&format!("decoder \"{spelling}\""));
            (spelling, mnemonic, sourced)
        })
        .collect::<Vec<_>>();
    fixed_one.sort();

    let discovered = fixed_one
        .iter()
        .map(|(spelling, _, _)| spelling.as_str())
        .collect::<Vec<_>>();
    assert_eq!(discovered, EXPECTED_FIXED_IMMEDIATE_ONE);

    for (spelling, mnemonic, sourced) in &fixed_one {
        eprintln!(
            "fixed-immediate-1: {spelling} -> {mnemonic}; source_form={sourced}; generated_route={}",
            architectura::x86::programs::program_for(mnemonic).is_some()
        );
        assert!(
            sourced,
            "fixed-immediate-1 form {spelling} must be claimed by an ASEM form"
        );
        let form = generated_scalar::FORM_CATALOG
            .iter()
            .find(|form| form.decoder == spelling)
            .unwrap_or_else(|| panic!("generated form missing decoder {spelling}"));
        let constants = generated_scalar::form_immediate_constants_for(form.name)
            .unwrap_or_else(|| panic!("generated constant metadata missing for {}", form.name));
        assert_eq!(
            constants.len(),
            1,
            "{spelling}: expected one fixed immediate"
        );
        assert_eq!(
            constants[0].operand, 1,
            "{spelling}: fixed immediate operand"
        );
        assert_eq!(constants[0].value, 1, "{spelling}: fixed immediate value");
    }
}
