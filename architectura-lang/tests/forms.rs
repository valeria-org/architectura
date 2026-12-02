//! ASEM form contracts are linked to semantic programs but remain separately
//! queryable by code-generation and lifting consumers.

use architectura_core::{
    FormDecoratorAvailability, FormOperandAccess, FormOperandKind, FormRegisterClass,
    FormRegisterWriteExtension, FormValueExtension,
};

const SOURCE: &str = r#"
language asem 1.0;
module x86.forms;

template finish_only() {
    finish fallthrough;
}

program MOV route "MOV" = finish_only();
program MOVSX route "MOVSX" = finish_only();
program EVEX_ADD route "EVEX_ADD" = finish_only();
program X87_ADD route "X87_ADD" = finish_only();
program ADD route "ADD" = finish_only();
program ATOMIC_ADD atomic route "ADD" = finish_only();
program VGATHER route "VGATHER" = finish_only();
program ADD_IMM route "ADD_IMM" = finish_only();

form MOV_RM64_R64 for MOV {
    decoder "Mov_rm64_r64";
    family legacy;
    modes(64);
    lowering copy;
    operand 0 write rm gpr : bits<64>;
    operand 1 read reg gpr : bits<64>;
}

form MOV_R32_R32 for MOV {
    decoder "Mov_r32_rm32";
    family legacy;
    modes(64);
    lowering copy;
    operand 0 write reg gpr : bits<32> parent bits<64> zero_extend;
    operand 1 read rm gpr : bits<32>;
}

form MOVSX_R64_RM8 for MOVSX {
    decoder "Movsx_r64_rm8";
    family legacy;
    modes(64);
    lowering copy;
    operand 0 write reg gpr : bits<64>;
    operand 1 read rm gpr : bits<8> value sign_extend to bits<64>;
}

form VADDPS_ZMM_ZMM_ZMMM512 for EVEX_ADD {
    decoder "EVEX_Vaddps_zmm_k1z_zmm_zmmm512b32";
    family evex;
    modes(64);
    features(AVX512F);
    lowering fp_alu;
    operand 0 write reg vector : bits<512>;
    operand 1 read reg vector : bits<512>;
    operand 2 read rm vector : bits<512>;
    mask operand 0 : bits<64> optional zeroing optional;
    sae optional;
    rounding(nearest, down, up, zero);
    evex_b rounding optional;
    implicit "MXCSR" state read_write;
}

form FADD_ST0_STI for X87_ADD {
    decoder "Fadd_st0_sti";
    family legacy;
    modes(16, 32, 64);
    lowering x87;
    operand 0 read_write reg x87 : bits<80>;
    operand 1 read reg x87 : bits<80>;
    fixed operand 0 "ST0";
}

form ADD_RM64_R64 for ADD {
    decoder "Add_rm64_r64";
    family legacy;
    modes(64);
    lowering alu_add;
    operand 0 read_write rm gpr : bits<64>;
    operand 1 read reg gpr : bits<64>;
    prefix lock forbidden;
}

form LOCK_ADD_RM64_R64 for ATOMIC_ADD {
    decoder "Add_rm64_r64";
    family legacy;
    modes(64);
    lowering atomic_rmw;
    operand 0 read_write mem any : bits<64>;
    operand 1 read reg gpr : bits<64>;
    prefix lock required;
    memory operand 0 read_write may_fault may_alias locked;
}

form VGATHERDPS_ZMM_VM32Z for VGATHER {
    decoder "EVEX_Vgatherdps_zmm_k1_vm32z";
    family evex;
    modes(64);
    features(AVX512F);
    lowering gather;
    operand 0 write reg vector : bits<512>;
    operand 1 read mem any : bits<32>;
    vsib operand 1 index bits<32> vector bits<512>;
    implicit "K1" reg read_write mask : bits<64>;
    upper_lanes operand 0 parent bits<512> zero;
    alternative operand 1 mem any : bits<32>;
    memory operand 1 read may_fault may_alias nonatomic;
    address operand 1 memory sizes(32, 64) override optional displacement bits<32>;
}

form ADD_RM64_IMM8 for ADD_IMM {
    decoder "Add_rm64_imm8";
    family legacy;
    modes(64);
    lowering alu_add;
    operand 0 read_write rm gpr : bits<64>;
    operand 1 read imm any : bits<8> value sign_extend to bits<64>;
    immediate operand 1 signed priority 0;
}
"#;

#[test]
fn forms_preserve_x86_operand_and_extension_contracts() {
    let unit = architectura_lang::compile("forms.asem", SOURCE).expect("forms must compile");
    assert_eq!(unit.forms.len(), 9);

    let zeroing_write = &unit.forms[1].descriptor.operands[0];
    assert_eq!(zeroing_write.kind, FormOperandKind::Register);
    // This particular form requires a register destination, unlike r/m64,r64.
    assert_eq!(
        zeroing_write.register_class,
        FormRegisterClass::GeneralPurpose
    );
    assert_eq!(zeroing_write.access, FormOperandAccess::Write);
    assert_eq!(
        zeroing_write
            .register_write
            .expect("parent effect")
            .extension,
        FormRegisterWriteExtension::ZeroExtend
    );

    let sign_extended_source = &unit.forms[2].descriptor.operands[1];
    assert_eq!(sign_extended_source.kind, FormOperandKind::RegisterOrMemory);
    assert_eq!(sign_extended_source.bits, 8);
    assert_eq!(sign_extended_source.value_bits, 64);
    assert_eq!(
        sign_extended_source.value_extension,
        FormValueExtension::SignExtend
    );
}

#[test]
fn extended_contracts_cover_evex_x87_prefix_and_vsib_gaps() {
    let unit = architectura_lang::compile("forms.asem", SOURCE).expect("forms must compile");

    let evex = &unit.forms[3].extensions;
    let mask = evex.mask.expect("EVEX mask");
    assert_eq!(mask.operand, 0);
    assert_eq!(mask.availability, FormDecoratorAvailability::Optional);
    assert_eq!(evex.embedded_rounding.len(), 4);
    assert!(matches!(
        evex.evex_b.expect("EVEX.b").meaning,
        architectura_core::FormEvexBMeaning::EmbeddedRounding
    ));
    assert_eq!(evex.implicit_operands[0].name, "MXCSR");

    let x87 = &unit.forms[4];
    assert_eq!(
        x87.descriptor.operands[0].register_class,
        FormRegisterClass::X87
    );
    assert_eq!(x87.extensions.fixed_operands[0].register, "ST0");

    let locked = &unit.forms[6].extensions;
    assert_eq!(
        locked.prefixes.lock,
        architectura_core::FormDecoratorAvailability::Required
    );

    let gather = &unit.forms[7].extensions;
    assert_eq!(gather.vsib[0].index_bits, 32);
    assert_eq!(gather.vsib[0].vector_bits, 512);
    assert_eq!(gather.addresses[0].address_sizes, [32, 64]);
    assert_eq!(gather.memory_effects.len(), 1);
    assert_eq!(
        gather.implicit_operands[0].register_class,
        FormRegisterClass::Mask
    );
    assert_eq!(unit.forms[8].extensions.immediates[0].priority, 0);
}

#[test]
fn package_preserves_extensions_and_prefix_qualified_decoder_candidates() {
    let unit = architectura_lang::compile("forms.asem", SOURCE).expect("forms must compile");
    let package = architectura_lang::package::build_package(&unit);
    let text = architectura_lang::package::encode(&package);
    let decoded = architectura_lang::package::decode(&text).expect("package must decode");

    assert_eq!(
        decoded.forms_for_decoder("Add_rm64_r64").count(),
        2,
        "ordinary and LOCK forms intentionally share one decoder code"
    );
    let evex_extensions = decoded
        .form_extensions_for_decoder("EVEX_Vaddps_zmm_k1z_zmm_zmmm512b32")
        .next()
        .expect("EVEX extension contract");
    assert_eq!(evex_extensions.embedded_rounding.len(), 4);
}

#[test]
fn generated_catalog_is_addressable_by_decoder_and_semantic_symbol() {
    let generated = architectura_lang::compile_to_rust("forms.asem", SOURCE).expect("renders");
    assert!(generated.contains("pub static FORM_CATALOG"), "{generated}");
    assert!(
        generated.contains("pub fn forms_for_decoder"),
        "{generated}"
    );
    assert!(
        generated.contains("pub fn forms_for_semantic"),
        "{generated}"
    );
    assert!(generated.contains("Movsx_r64_rm8"), "{generated}");
    assert!(
        generated.contains("FormValueExtension::SignExtend"),
        "{generated}"
    );
    assert!(
        generated.contains("FormRegisterWriteExtension::ZeroExtend"),
        "{generated}"
    );
    assert!(generated.contains("FORM_EXTENSION_CATALOG"), "{generated}");
    assert!(generated.contains("FormMaskDecorator"), "{generated}");
    assert!(generated.contains("FormVsibAddress"), "{generated}");
}

#[test]
fn invalid_extension_contract_is_rejected_at_source_build_time() {
    let source = SOURCE.replace("sign_extend to bits<64>", "sign_extend to bits<8>");
    let error = architectura_lang::compile("bad-forms.asem", &source).expect_err("must reject");
    assert!(
        error
            .render()
            .contains("invalid SignExtend value width 8 -> 8"),
        "{error}"
    );
}

#[test]
fn a_form_must_reference_a_routed_semantic_program() {
    let source = SOURCE.replace("for MOVSX", "for MISSING");
    let error = architectura_lang::compile("bad-forms.asem", &source).expect_err("must reject");
    assert!(
        error.render().contains("routed semantic program `MISSING`"),
        "{error}"
    );
}
