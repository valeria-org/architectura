//! Architecturally implementation-defined values via `choose`.
//!
//! Checks that `choose unspecified : bits<1>` lowers to `Choice` with the
//! canonical unspecified/produced-value template (the DIV undefined-flags
//! pattern), and that a correlating scope without a key is rejected.

use archsem_core::vm::EffectSpec;
use archsem_core::vm::ImmExprRef::Lit;
use archsem_core::vm::MicroOpRef::*;
use archsem_core::{ChoiceTemplate, Flag, SemProgram};

static UNDEFINED_FLAGS_EXPECTED: SemProgram = SemProgram::new(
    2,
    &[
        Choice {
            dst: 0,
            w: Lit(1),
            request: ChoiceTemplate::unspecified(),
        },
        WriteFlag {
            flag: Flag::Carry,
            src: 0,
        },
        Choice {
            dst: 1,
            w: Lit(1),
            request: ChoiceTemplate::unspecified(),
        },
        WriteFlag {
            flag: Flag::Overflow,
            src: 1,
        },
        Return(EffectSpec::FallThrough),
    ],
);

const SOURCE: &str = "language asem 1.0;\nmodule x86.uf;\n\
    pattern uf {\n\
    \x20 let cf = choose unspecified : bits<1>;\n\
    \x20 write flag carry <- cf;\n\
    \x20 let of = choose unspecified : bits<1>;\n\
    \x20 write flag overflow <- of;\n\
    \x20 finish fallthrough;\n\
    }\n";

#[test]
fn unspecified_choices_lower_to_produced_value_template() {
    let unit = archsem_lang::compile("uf.asem", SOURCE)
        .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));
    let program = &unit.programs[0];
    let got = format!(
        "{}",
        archsem_core::display_sem_program(&program.program.as_program())
    );
    let want = format!(
        "{}",
        archsem_core::display_sem_program(&UNDEFINED_FLAGS_EXPECTED)
    );
    assert_eq!(
        got, want,
        "choice structure diverges:\n--- asem ---\n{got}\n--- expected ---\n{want}"
    );
}

#[test]
fn correlating_scope_requires_a_key() {
    let source = "language asem 1.0;\nmodule t;\npattern p {\n  let v = choose environment scope machine_profile : bits<64>;\n  write operand 0 <- v;\n  finish fallthrough;\n}\n";
    let error = archsem_lang::compile("bad.asem", source).expect_err("machine_profile needs a key");
    assert!(
        error.render().contains("requires a correlation `key`"),
        "{}",
        error.render()
    );
}
