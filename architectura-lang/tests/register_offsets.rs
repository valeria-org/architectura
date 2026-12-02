//! Source-declared sub-register offsets, including x86's AH high byte.

use architectura_core::vm::{ImmExprRef, MicroOpRef, RegRef};
use architectura_core::{RegisterId, RegisterRole};

#[path = "support/emitted.rs"]
mod emitted;

const AH_PROGRAM: &str = r#"
language asem 1.0;
module x86.ah;
register AH = physical 0 arch 1 offset 8;

pattern AH_ROUND_TRIP {
    let value = read reg AH : bits<8>;
    write reg AH <- value : bits<8>;
    finish fallthrough;
}
"#;

#[test]
fn offset_register_lowers_for_read_and_write_at_width_eight() {
    let unit = architectura_lang::compile("ah.asem", AH_PROGRAM)
        .unwrap_or_else(|diagnostics| panic!("must compile:\n{}", diagnostics.render()));
    let ops = unit.programs[0].program.ops();
    assert!(matches!(
        ops[0],
        MicroOpRef::ReadReg {
            reg: RegRef::Named(RegisterId {
                cid: 0,
                arch: 1,
                offset: 8,
                role: RegisterRole::Physical,
            }),
            w: ImmExprRef::Lit(8),
            ..
        }
    ));
    assert!(matches!(
        ops[1],
        MicroOpRef::WriteReg {
            reg: RegRef::Named(RegisterId {
                cid: 0,
                arch: 1,
                offset: 8,
                role: RegisterRole::Physical,
            }),
            w: ImmExprRef::Lit(8),
            ..
        }
    ));
}

#[test]
fn offset_register_emits_at_offset_for_both_operations() {
    let rust = architectura_lang::compile_to_rust("ah.asem", AH_PROGRAM)
        .unwrap_or_else(|diagnostics| panic!("must emit:\n{}", diagnostics.render()));
    let register = "RegRef::Named(architectura_core::RegisterId::physical(0, 1).at_offset(8))";

    assert_eq!(emitted::count(&rust, register), 2, "{rust}");
}

#[test]
fn register_modifiers_accept_either_order() {
    let source = AH_PROGRAM.replace("arch 1 offset 8", "offset 8 arch 1");
    architectura_lang::compile("modifier-order.asem", &source)
        .unwrap_or_else(|diagnostics| panic!("must compile:\n{}", diagnostics.render()));
}

#[test]
fn invalid_duplicate_and_colliding_register_declarations_are_rejected() {
    let cases = [
        (
            "negative",
            "register AH = physical 0 offset -1;",
            "register bit offset -1 is out of range",
        ),
        (
            "too-large",
            "register AH = physical 0 offset 65536;",
            "register bit offset 65536 is out of range",
        ),
        (
            "duplicate-offset",
            "register AH = physical 0 offset 8 offset 16;",
            "duplicate `offset` in register declaration",
        ),
        (
            "duplicate-arch",
            "register AH = physical 0 arch 1 arch 2;",
            "duplicate `arch` in register declaration",
        ),
        (
            "name-collision",
            "register AH = physical 0 offset 8;\nregister AH = physical 1;",
            "register `AH` is already defined",
        ),
    ];

    for (name, declarations, expected) in cases {
        let source = format!(
            "language asem 1.0;\nmodule x86.invalid;\n{declarations}\npattern P {{ finish fallthrough; }}\n"
        );
        let error = architectura_lang::compile(&format!("{name}.asem"), &source)
            .expect_err("invalid register declaration must fail");
        let rendered = error.render();
        assert!(rendered.contains(expected), "{name}: {rendered}");
    }
}
