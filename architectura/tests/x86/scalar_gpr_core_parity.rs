//! Phase-2 migration checks for scalar GPR MOV/ADD/CMP.

#[test]
fn scalar_gpr_routes_are_generated_and_dispatchable() {
    for mnemonic in ["MOV", "ADD", "CMP"] {
        assert!(
            architectura::x86::programs::program_for(mnemonic).is_some(),
            "{mnemonic} must be shadowed by generated ASEM"
        );
    }
}
