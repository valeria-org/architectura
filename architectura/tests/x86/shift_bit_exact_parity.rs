//! Structural parity for the generated scalar shift/rotate/bit programs.
//!
//! Dispatch is checked to resolve each mnemonic through the ASEM-generated module.

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_scalar {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/scalar_shifts_bitops_programs.rs"
    ));
}

use architectura_core::display_sem_program;

#[test]
fn generated_shift_rotate_bit_routes_match_legacy_streams() {
    for (mnemonic, generated) in [
        ("SHL", &generated_scalar::SHL),
        ("SAL", &generated_scalar::SAL),
        ("SHR", &generated_scalar::SHR),
        ("SAR", &generated_scalar::SAR),
        ("SHLD", &generated_scalar::SHLD),
        ("SHRD", &generated_scalar::SHRD),
        ("ROL", &generated_scalar::ROL),
        ("ROR", &generated_scalar::ROR),
        ("RCL", &generated_scalar::RCL),
        ("RCR", &generated_scalar::RCR),
        ("BT", &generated_scalar::BT),
    ] {
        assert_eq!(
            display_sem_program(architectura::x86::programs::program_for(mnemonic).unwrap())
                .to_string(),
            display_sem_program(generated).to_string(),
            "{mnemonic}: dispatch did not select the generated route"
        );
    }
}

#[test]
fn scalar_shift_catalog_contains_all_immediate_and_cl_forms() {
    let forms = generated_scalar::FORM_CATALOG;
    for mnemonic in ["SHL", "SHR", "SAR", "ROL", "ROR", "RCL", "RCR"] {
        for width in [8, 16, 32, 64] {
            assert!(
                forms.iter().any(|form| {
                    form.semantic == mnemonic && form.name.ends_with(&format!("RM{width}_IMM8"))
                }),
                "{mnemonic} {width}-bit immediate form missing"
            );
            assert!(
                forms.iter().any(|form| {
                    form.semantic == mnemonic && form.name.ends_with(&format!("RM{width}_CL"))
                }),
                "{mnemonic} {width}-bit CL form missing"
            );
        }
    }
}

#[test]
fn scalar_shift_catalog_contains_all_fixed_count_one_forms() {
    for mnemonic in ["SHL", "SAL", "SHR", "SAR", "ROL", "ROR", "RCL", "RCR"] {
        for width in [8, 16, 32, 64] {
            let name = format!("{mnemonic}_RM{width}_1");
            let form = generated_scalar::FORM_CATALOG
                .iter()
                .find(|form| form.name == name)
                .unwrap_or_else(|| panic!("{name}: fixed count-one form missing"));
            let constants = generated_scalar::form_immediate_constants_for(form.name)
                .unwrap_or_else(|| panic!("{name}: fixed immediate metadata missing"));
            assert_eq!(constants.len(), 1, "{name}: expected one fixed immediate");
            assert_eq!(constants[0].operand, 1, "{name}: fixed immediate operand");
            assert_eq!(constants[0].value, 1, "{name}: fixed immediate value");
        }
    }
}
