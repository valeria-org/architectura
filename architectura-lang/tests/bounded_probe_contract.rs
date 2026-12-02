use architectura_core::vm::MicroOpRef;

const SOURCE: &str = r#"
language asem 1.0;
module x86.probe;

program PROBE route "PROBE" = bounded_probe();

template bounded_probe() {
    let base = const 0 : bits<64>;
    static for lane in 0 .. imm_of_operand(0) {
        let offset = const lane : bits<64>;
        let address = binop add(base, offset) : bits<64>;
        let observed = load(address) : bits<8>;
    }
    finish fallthrough;
}
"#;

#[test]
fn bounded_probe_body_uses_the_existing_finite_unroll_contract() {
    let unit = architectura_lang::compile("probe.asem", SOURCE)
        .expect("bounded probe source must compile");
    assert!(unit.programs[0]
        .program
        .as_program()
        .ops
        .iter()
        .any(|op| matches!(op, MicroOpRef::Unroll { .. })));
}
