//! Integer division and the verifier's `NonZeroDivisor` partial-operation
//! obligation, surfaced through Asem.
//!
//! A `select(divisor == 0, 1, divisor)` sanitizer lets the canonical verifier
//! prove the divisor non-zero instruction-independently, discharging the
//! obligation. The same program with a raw divisor instead leaves the obligation
//! deferred (for per-instruction verification) — visible in the compiled
//! program's verification report.

use architectura_core::PartialOpRequirement;

const PRELUDE: &str = "language asem 1.0;\nmodule x86.divide;\nregister RAX = physical 0;\nregister RCX = physical 1;\n";

fn guarded() -> String {
    format!(
        "{PRELUDE}\
         pattern d {{\n\
         \x20 let dividend = read reg RAX : bits<64>;\n\
         \x20 let divisor  = read reg RCX : bits<64>;\n\
         \x20 let zero     = const 0 : bits<64>;\n\
         \x20 let is_zero  = cmp eq(divisor, zero);\n\
         \x20 let one      = const 1 : bits<64>;\n\
         \x20 let safe     = select(is_zero, one, divisor);\n\
         \x20 let quotient = binop udiv(dividend, safe) : bits<64>;\n\
         \x20 write reg RAX <- quotient : bits<64>;\n\
         \x20 finish fallthrough;\n\
         }}\n"
    )
}

fn unguarded() -> String {
    format!(
        "{PRELUDE}\
         pattern d {{\n\
         \x20 let dividend = read reg RAX : bits<64>;\n\
         \x20 let divisor  = read reg RCX : bits<64>;\n\
         \x20 let quotient = binop udiv(dividend, divisor) : bits<64>;\n\
         \x20 write reg RAX <- quotient : bits<64>;\n\
         \x20 finish fallthrough;\n\
         }}\n"
    )
}

#[test]
fn select_sanitizer_discharges_nonzero_divisor() {
    let unit = architectura_lang::compile("guarded.asem", &guarded())
        .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));
    let obligations = &unit.programs[0].program.report().obligations;
    assert!(
        obligations.is_empty(),
        "select-sanitized division should leave no obligations, got: {obligations:?}"
    );
}

#[test]
fn unguarded_division_leaves_nonzero_divisor_obligation() {
    // The instruction-independent verifier DEFERS (does not reject) an
    // unproven partial operation, so this still compiles.
    let unit = architectura_lang::compile("unguarded.asem", &unguarded())
        .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));
    let obligations = &unit.programs[0].program.report().obligations;
    assert!(
        obligations
            .iter()
            .any(|o| o.requirement == PartialOpRequirement::NonZeroDivisor && o.operation == "UDiv"),
        "raw division should defer a NonZeroDivisor obligation, got: {obligations:?}"
    );
}
