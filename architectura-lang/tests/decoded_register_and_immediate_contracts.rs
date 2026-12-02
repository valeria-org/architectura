use architectura_core::vm::MicroOpRef;

#[path = "support/emitted.rs"]
mod emitted;

const SOURCE: &str = r#"
language asem 1.0;
module x86.residual_contracts;

template fixed_count() {
    let count = const 1 : bits<8>;
    finish fallthrough;
}

template decoded_write() {
    let value = const 0 : bits<32>;
    write decoded operand 0 <- value : bits<32> parent bits<64> zero_extend;
    finish fallthrough;
}

program INCSSPD route "INCSSPD" = fixed_count();
program RDSSPD route "RDSSPD" = decoded_write();

form INCSSPD_FIXED for INCSSPD {
    decoder "Incsspd_32bit";
    family legacy;
    modes(64);
    operand 0 read reg gpr : bits<64>;
    operand 1 read imm any : bits<8>;
    immediate operand 1 bits priority 0 constant 1;
}
"#;

#[test]
fn fixed_immediate_constants_are_parsed_lowered_and_emitted() {
    let unit = architectura_lang::compile("residual_contracts.asem", SOURCE)
        .expect("fixed immediate and decoded-register source must compile");
    let form = &unit.forms[0];
    assert_eq!(form.extensions.immediate_constants.len(), 1);
    assert_eq!(form.extensions.immediate_constants[0].operand, 1);
    assert_eq!(form.extensions.immediate_constants[0].value, 1);

    let generated = architectura_lang::compile_to_rust("residual_contracts.asem", SOURCE)
        .expect("source must emit");
    assert!(emitted::contains(
        &generated,
        "FORM_IMMEDIATE_CONSTANT_CATALOG"
    ));
    assert!(emitted::contains(
        &generated,
        "FormImmediateConstantRef { operand: 1, value: 1 }"
    ));
}

#[test]
fn decoded_register_write_carries_parent_policy_into_the_core_program() {
    let unit = architectura_lang::compile("residual_contracts.asem", SOURCE)
        .expect("decoded-register source must compile");
    let program = &unit.programs[1].program.as_program();
    assert!(program.ops.iter().any(|op| matches!(
        op,
        MicroOpRef::WriteReg {
            reg: architectura_core::RegRef::DecodedOperand {
                operand: 0,
                parent_bits: 64,
                extension: architectura_core::FormRegisterWriteExtension::ZeroExtend,
            },
            ..
        }
    )));
    let generated = architectura_lang::compile_to_rust("residual_contracts.asem", SOURCE)
        .expect("source must emit");
    assert!(emitted::contains(&generated, "RegRef::DecodedOperand"));
}
