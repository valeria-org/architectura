//! The `flags` block: a symbolic expression per status flag.
//!
//! Two properties matter here. A block that spells out a canonical recipe must
//! compile to *exactly* the shared flag engine's micro-op, so `flags` is a
//! strict superset of `emit_flags` and the simplifier keeps seeing one canonical
//! shape. Anything else must expand to the derived-bit sequence with the
//! prior-value read ordered before the write it feeds.

use architectura_core::vm::MicroOpRef;
use architectura_core::{ArithKind, BinOp, CmpOp, Flag, UnOp};

/// Two spellings of the same ALU flag recipe: the canned engine and a `flags`
/// block. `ROLES` keeps the operand set (and therefore the slot numbering)
/// identical between them.
fn recipe_pair(engine_rule: &str, arms: &str) -> String {
    format!(
        r#"
language asem 1.0;
module test.flag_recipe;

pattern ENGINE {{
    let r = const 7 : bits<32>;
    let x = const 3 : bits<32>;
    let y = const 4 : bits<32>;
    emit_flags {engine_rule}(result: r, a: x, b: y) : bits<32>;
    finish fallthrough;
}}

pattern BLOCK {{
    let r = const 7 : bits<32>;
    let x = const 3 : bits<32>;
    let y = const 4 : bits<32>;
    flags over(result: r, a: x, b: y) : bits<32> {{
{arms}
    }}
    finish fallthrough;
}}
"#
    )
}

/// Compile a source that has an `ENGINE` and a `BLOCK` pattern and assert the
/// two emitted programs are op-for-op identical.
fn assert_recipe_matches(engine_rule: &str, arms: &str, expected: ArithKind) {
    let source = recipe_pair(engine_rule, arms);
    let unit = architectura_lang::compile("flag_recipe.asem", &source)
        .unwrap_or_else(|d| panic!("must compile and verify:\n{}", d.render()));

    let engine = unit.programs[0].program.ops();
    let block = unit.programs[1].program.ops();

    assert!(
        matches!(engine.last(), Some(MicroOpRef::Return(_))),
        "the engine spelling must still terminate"
    );
    assert!(
        engine
            .iter()
            .any(|op| matches!(op, MicroOpRef::EmitFlags { kind, .. } if *kind == expected)),
        "`emit_flags {engine_rule}` must lower to ArithKind::{expected:?}"
    );
    assert_eq!(
        format!("{engine:?}"),
        format!("{block:?}"),
        "a canonical `flags` block must lower identically to `emit_flags {engine_rule}`"
    );
}

#[test]
fn a_canonical_add_block_is_the_shared_flag_engine() {
    assert_recipe_matches(
        "add",
        "        zero <- zf;\n        sign <- sf;\n        parity <- pf;\n        \
         carry <- carry_add;\n        overflow <- overflow_add;\n        aux_carry <- aux_add;",
        ArithKind::Add,
    );
}

#[test]
fn a_canonical_sub_block_is_the_shared_flag_engine() {
    assert_recipe_matches(
        "sub",
        "        zero <- zf;\n        sign <- sf;\n        parity <- pf;\n        \
         carry <- carry_sub;\n        overflow <- overflow_sub;\n        aux_carry <- aux_sub;",
        ArithKind::Sub,
    );
}

#[test]
fn a_canonical_adc_block_is_the_shared_flag_engine() {
    assert_recipe_matches(
        "adc",
        "        zero <- zf;\n        sign <- sf;\n        parity <- pf;\n        \
         carry <- carry_adc;\n        overflow <- overflow_add;\n        aux_carry <- aux_add;",
        ArithKind::AddCarry,
    );
}

#[test]
fn a_canonical_sbb_block_is_the_shared_flag_engine() {
    assert_recipe_matches(
        "sbb",
        "        zero <- zf;\n        sign <- sf;\n        parity <- pf;\n        \
         carry <- carry_sbb;\n        overflow <- overflow_sub;\n        aux_carry <- aux_sub;",
        ArithKind::SubBorrow,
    );
}

#[test]
fn a_canonical_logic_block_is_the_shared_flag_engine() {
    assert_recipe_matches(
        "logic",
        "        zero <- zf;\n        sign <- sf;\n        parity <- pf;\n        \
         carry <- 0;\n        overflow <- 0;\n        aux_carry <- undefined;",
        ArithKind::Logic,
    );
}

/// Arm order is irrelevant: the block is a set of declarations, and the lowering
/// commits them in the engine's order.
#[test]
fn arm_order_does_not_change_the_lowering() {
    assert_recipe_matches(
        "add",
        "        aux_carry <- aux_add;\n        overflow <- overflow_add;\n        \
         carry <- carry_add;\n        parity <- pf;\n        sign <- sf;\n        zero <- zf;",
        ArithKind::Add,
    );
}

const UNDEFINED_ALL: &str = r#"
language asem 1.0;
module test.flag_undefined;

pattern DIV_UNDEFINED_FLAGS {
    flags { status <- undefined; }
    finish fallthrough;
}
"#;

/// The whole of `x86/undefined_flags.asem` in one line. Every flag gets its own
/// `unspecified` choice — a fresh symbol per flag, not a shared one and not a
/// poison value.
#[test]
fn a_group_arm_writes_every_status_flag_a_distinct_choice() {
    let unit = architectura_lang::compile("flag_undefined.asem", UNDEFINED_ALL)
        .unwrap_or_else(|d| panic!("must compile and verify:\n{}", d.render()));
    let ops = unit.programs[0].program.ops();

    let choices = ops
        .iter()
        .filter(|op| matches!(op, MicroOpRef::Choice { .. }))
        .count();
    let writes: Vec<Flag> = ops
        .iter()
        .filter_map(|op| match op {
            MicroOpRef::WriteFlag { flag, .. } => Some(*flag),
            _ => None,
        })
        .collect();

    assert_eq!(choices, 6, "each flag needs its own choice observation");
    assert_eq!(
        writes,
        vec![
            Flag::Zero,
            Flag::Sign,
            Flag::Parity,
            Flag::Carry,
            Flag::Overflow,
            Flag::AuxCarry,
        ],
        "flags commit in the shared engine's order"
    );
    assert!(
        !ops.iter()
            .any(|op| matches!(op, MicroOpRef::ReadFlag { .. })),
        "an `undefined` arm must not read the prior value"
    );
}

const GUARDED: &str = r#"
language asem 1.0;
module test.flag_guarded;

pattern SHIFT_TAIL {
    let source = const 9 : bits<32>;
    let count  = const 1 : bits<32>;
    let result = binop shl(source, count) : bits<32>;
    let zero32 = const 0 : bits<32>;
    let active = cmp ne(count, zero32);
    flags over(result: result, a: source, b: count) : bits<32> when active {
        zero      <- zf;
        sign      <- sf;
        parity    <- pf;
        carry     <- bit(source, 31);
        overflow  <- xor(sf, bit(source, 31));
        aux_carry <- undefined;
    }
    finish fallthrough;
}
"#;

/// A guarded block is the `select(cond, new, prior)` idiom the hand-written
/// shift programs spell out by hand. The prior-value read must be emitted before
/// the write it feeds, or the symbolic expression would refer to the flag's
/// post-write value.
#[test]
fn a_guarded_block_selects_each_flag_against_its_prior_value() {
    let unit = architectura_lang::compile("flag_guarded.asem", GUARDED)
        .unwrap_or_else(|d| panic!("must compile and verify:\n{}", d.render()));
    let ops = unit.programs[0].program.ops();

    for flag in [
        Flag::Zero,
        Flag::Sign,
        Flag::Parity,
        Flag::Carry,
        Flag::Overflow,
        Flag::AuxCarry,
    ] {
        let read = ops
            .iter()
            .position(|op| matches!(op, MicroOpRef::ReadFlag { flag: f, .. } if *f == flag))
            .unwrap_or_else(|| panic!("{flag:?} must read its prior value under a guard"));
        let write = ops
            .iter()
            .position(|op| matches!(op, MicroOpRef::WriteFlag { flag: f, .. } if *f == flag))
            .unwrap_or_else(|| panic!("{flag:?} must be written"));
        assert!(
            read < write,
            "{flag:?} must be read before this block writes it"
        );
    }

    assert_eq!(
        ops.iter()
            .filter(|op| matches!(op, MicroOpRef::Select { .. }))
            .count(),
        6,
        "every guarded arm merges against the prior value"
    );
}

/// PF must be built the way `Ctx::parity` builds it — mask at the operand width,
/// popcount, test the low bit — so an expansion-lowered PF and the engine's PF
/// are one expression rather than two shapes the simplifier cannot relate.
#[test]
fn parity_expands_to_the_shared_engines_shape() {
    let unit = architectura_lang::compile("flag_guarded.asem", GUARDED)
        .unwrap_or_else(|d| panic!("must compile and verify:\n{}", d.render()));
    let ops = unit.programs[0].program.ops();

    let popcount = ops
        .iter()
        .position(|op| {
            matches!(
                op,
                MicroOpRef::UnOp {
                    op: UnOp::Popcnt,
                    ..
                }
            )
        })
        .expect("PF is a popcount, not a bit-by-bit xor chain");
    assert!(
        ops[..popcount]
            .iter()
            .any(|op| matches!(op, MicroOpRef::BinOp { op: BinOp::And, .. })),
        "the popcount must be taken over a masked low byte"
    );
    assert!(
        ops[popcount..]
            .iter()
            .any(|op| matches!(op, MicroOpRef::Cmp { op: CmpOp::Eq, .. })),
        "even parity is the low popcount bit compared against zero"
    );
    assert!(
        !ops.iter()
            .any(|op| matches!(op, MicroOpRef::Trunc { w, .. } if format!("{w:?}").contains('8'))),
        "PF must mask at the operand width rather than truncating to bits<8>"
    );
}

/// Within a block, constants and role-derived primitives are pure and shared.
/// `GUARDED` names `sf` twice — once for the sign arm, once inside the OF
/// expression, which is x86's actual shift-overflow recipe — and needs `0` for
/// ZF and SF both. Materializing those twice would leave the symbolic expression
/// graph with redundant leaves the simplifier then has to relate.
#[test]
fn constants_and_derived_primitives_are_shared_within_a_block() {
    let unit = architectura_lang::compile("flag_guarded.asem", GUARDED)
        .unwrap_or_else(|d| panic!("must compile and verify:\n{}", d.render()));
    let ops = unit.programs[0].program.ops();

    // ZF is `Eq` and SF is `SLt`, both against a shared zero: one `SLt` total,
    // even though `sf` is named by two arms.
    assert_eq!(
        ops.iter()
            .filter(|op| matches!(op, MicroOpRef::Cmp { op: CmpOp::SLt, .. }))
            .count(),
        1,
        "`sf` named twice must be computed once"
    );
    // The block's own constants: 0 (ZF/SF), 0xff and 1 (PF), and 31 and 1 for
    // `bit(source, 31)` — with 1 shared between PF and the bit extraction.
    assert_eq!(
        ops.iter()
            .filter(|op| matches!(op, MicroOpRef::Const { .. }))
            .count(),
        7,
        "a duplicated constant means the per-block cache regressed"
    );
}

/// A binding named like a primitive is an ambiguity, not a shadowing rule. Left
/// silent, `zero <- zf;` next to `let zf = ...;` would compile and quietly mean
/// the derived bit rather than the author's value.
#[test]
fn a_binding_that_shadows_a_primitive_is_rejected() {
    let source = r#"
language asem 1.0;
module test.flag_shadow;

pattern SHADOWED {
    let r  = const 7 : bits<32>;
    let x  = const 3 : bits<32>;
    let y  = const 4 : bits<32>;
    let zf = cmp ne(x, y);
    flags over(result: r, a: x, b: y) : bits<32> {
        zero      <- zf;
        sign      <- sf;
        parity    <- pf;
        carry     <- 0;
        overflow  <- 0;
        aux_carry <- undefined;
    }
    finish fallthrough;
}
"#;
    let rendered = compile_error("flag_shadow.asem", source);
    assert!(
        rendered.contains("both a bound value"),
        "the diagnostic must name the ambiguity, got:\n{rendered}"
    );
}

/// `undefined` and `preserve` are resolved by the parser without consulting
/// scope, exactly as the derived primitives are, so a same-named binding has to
/// be rejected for the same reason. `preserve` is the dangerous half: the arm
/// emits no `WriteFlag` at all while still satisfying the block's coverage
/// check, so a flag the author explicitly assigned keeps its architectural prior
/// value — which is the bug class the coverage check exists to kill, reached
/// through a name rather than an omission.
#[test]
fn a_binding_that_shadows_a_flag_disposition_is_rejected() {
    for keyword in ["undefined", "preserve"] {
        let source = format!(
            r#"
language asem 1.0;
module test.flag_disposition_shadow;

pattern SHADOWED {{
    let x  = const 3 : bits<32>;
    let y  = const 4 : bits<32>;
    let cf = cmp ne(x, y);
    let {keyword} = const 0 : bits<1>;
    flags {{
        zero      <- cf;
        carry     <- cf;
        sign      <- {keyword};
        overflow  <- 0;
        aux_carry <- 0;
        parity    <- 0;
    }}
    finish fallthrough;
}}
"#
        );
        let rendered = compile_error("flag_disposition_shadow.asem", &source);
        assert!(
            rendered.contains("both a bound value")
                && rendered.contains("reserved flag disposition")
                && rendered.contains(keyword),
            "`{keyword}` shadowing must be rejected and named, got:\n{rendered}"
        );
    }
}

/// The collision rule is about *ambiguity*, not about the keywords themselves:
/// with no same-named binding in scope both dispositions stay legal.
#[test]
fn flag_dispositions_stay_legal_without_a_colliding_binding() {
    let source = r#"
language asem 1.0;
module test.flag_disposition_ok;

pattern PLAIN {
    let x  = const 3 : bits<32>;
    let y  = const 4 : bits<32>;
    let cf = cmp ne(x, y);
    flags {
        zero      <- cf;
        carry     <- cf;
        sign      <- undefined;
        overflow  <- preserve;
        aux_carry <- 0;
        parity    <- 0;
    }
    finish fallthrough;
}
"#;
    let unit = architectura_lang::compile("flag_disposition_ok.asem", source).unwrap_or_else(|d| {
        panic!(
            "dispositions must compile without a collision:\n{}",
            d.render()
        )
    });
    assert_eq!(unit.programs.len(), 1);
}

const LITERAL_ARMS: &str = r#"
language asem 1.0;
module test.flag_literals;

pattern CLEAR_MOST {
    let value = const 5 : bits<64>;
    let flag_in = cmp ne(value, value);
    flags {
        carry     <- flag_in;
        zero      <- 0;
        sign      <- 0;
        parity    <- 0;
        overflow  <- 0;
        aux_carry <- 0;
    }
    finish fallthrough;
}
"#;

/// Literal `0`/`1` arms must share one constant like every other constant in a
/// block. The hand-written form of this shape (`let clear = const 0 : bits<1>;`
/// then five writes) materialized exactly one, and five identical one-bit zeroes
/// would be a straight regression against it.
#[test]
fn repeated_literal_arms_share_one_constant() {
    let unit = architectura_lang::compile("flag_literals.asem", LITERAL_ARMS)
        .unwrap_or_else(|d| panic!("must compile and verify:\n{}", d.render()));
    let ops = unit.programs[0].program.ops();

    let zeroes = ops
        .iter()
        .filter(|op| {
            matches!(op, MicroOpRef::Const { val, w, .. }
            if format!("{val:?}") == "Lit(0)" && format!("{w:?}") == "Lit(1)")
        })
        .count();
    assert_eq!(
        zeroes, 1,
        "five `<- 0` arms must share one one-bit zero, found {zeroes}"
    );
    assert_eq!(
        ops.iter()
            .filter(|op| matches!(op, MicroOpRef::WriteFlag { .. }))
            .count(),
        6
    );
}

const RECIPE_WITH_OVERRIDE: &str = r#"
language asem 1.0;
module test.flag_recipe_arm;

pattern BZHI_SHAPED {
    let r = const 7 : bits<32>;
    let x = const 3 : bits<32>;
    let y = const 4 : bits<32>;
    let carry_out = cmp uge(x, y);
    flags over(result: r, a: x, b: y) : bits<32> {
        status <- logic;
        carry  <- carry_out;
    }
    finish fallthrough;
}
"#;

/// The shape a hand-written `emit_flags logic` + one deviating `write flag` had.
/// A recipe arm keeps the single canonical engine op and writes the override on
/// top of it — without it, one deviating flag forced the whole block into a
/// ~20-op derived-bit expansion.
#[test]
fn a_recipe_arm_keeps_the_engine_op_and_writes_overrides_after_it() {
    let unit = architectura_lang::compile("flag_recipe_arm.asem", RECIPE_WITH_OVERRIDE)
        .unwrap_or_else(|d| panic!("must compile and verify:\n{}", d.render()));
    let ops = unit.programs[0].program.ops();

    let engine = ops
        .iter()
        .position(|op| {
            matches!(
                op,
                MicroOpRef::EmitFlags {
                    kind: ArithKind::Logic,
                    ..
                }
            )
        })
        .expect("the recipe arm must lower to the shared flag engine");
    let write = ops
        .iter()
        .position(|op| {
            matches!(
                op,
                MicroOpRef::WriteFlag {
                    flag: Flag::Carry,
                    ..
                }
            )
        })
        .expect("the overriding arm must still write its flag");
    assert!(
        engine < write,
        "the override has to be written after the engine, or the engine would win"
    );

    // Exactly one flag is overridden, so exactly one explicit flag write.
    assert_eq!(
        ops.iter()
            .filter(|op| matches!(op, MicroOpRef::WriteFlag { .. }))
            .count(),
        1
    );
    // And no derived-bit expansion: no popcount for PF, the engine does it.
    assert!(
        !ops.iter().any(|op| matches!(
            op,
            MicroOpRef::UnOp {
                op: UnOp::Popcnt,
                ..
            }
        )),
        "PF must come from the engine, not from an expansion"
    );
}

/// A recipe arm satisfies coverage on its own — it writes every status flag.
#[test]
fn a_bare_recipe_arm_satisfies_coverage() {
    let source = r#"
language asem 1.0;
module test.flag_recipe_bare;

pattern LOGIC_ONLY {
    let r = const 7 : bits<32>;
    let x = const 3 : bits<32>;
    let y = const 4 : bits<32>;
    flags over(result: r, a: x, b: y) : bits<32> { status <- logic; }
    finish fallthrough;
}
"#;
    let unit = architectura_lang::compile("flag_recipe_bare.asem", source)
        .unwrap_or_else(|d| panic!("must compile and verify:\n{}", d.render()));
    let ops = unit.programs[0].program.ops();
    assert!(
        ops.iter().any(|op| matches!(
            op,
            MicroOpRef::EmitFlags {
                kind: ArithKind::Logic,
                ..
            }
        )),
        "a bare recipe arm is exactly `emit_flags logic`"
    );
    assert!(!ops
        .iter()
        .any(|op| matches!(op, MicroOpRef::WriteFlag { .. })));
}

/// The engine writes unconditionally, so a guarded recipe would be a lie.
#[test]
fn a_guarded_recipe_arm_is_rejected() {
    let source = r#"
language asem 1.0;
module test.flag_recipe_guarded;

pattern GUARDED_RECIPE {
    let r = const 7 : bits<32>;
    let x = const 3 : bits<32>;
    let y = const 4 : bits<32>;
    let active = cmp ne(x, y);
    flags over(result: r, a: x, b: y) : bits<32> when active { status <- logic; }
    finish fallthrough;
}
"#;
    let rendered = compile_error("flag_recipe_guarded.asem", source);
    assert!(rendered.contains("cannot be guarded"), "got:\n{rendered}");
}

const UNGUARDED_PRESERVE: &str = r#"
language asem 1.0;
module test.flag_preserve;

pattern KEEP_CARRY {
    let value = const 5 : bits<32>;
    let zero32 = const 0 : bits<32>;
    flags over(result: value, a: value, b: zero32) : bits<32> {
        zero      <- zf;
        sign      <- sf;
        parity    <- pf;
        carry     <- preserve;
        overflow  <- preserve;
        aux_carry <- preserve;
    }
    finish fallthrough;
}
"#;

/// A bare, unguarded `preserve` is the absence of an effect: no read, no select,
/// no write. Stating it is what distinguishes "deliberately untouched" from
/// "forgotten", which the coverage check then enforces.
#[test]
fn an_unguarded_preserve_emits_no_effect_at_all() {
    let unit = architectura_lang::compile("flag_preserve.asem", UNGUARDED_PRESERVE)
        .unwrap_or_else(|d| panic!("must compile and verify:\n{}", d.render()));
    let ops = unit.programs[0].program.ops();

    let writes: Vec<Flag> = ops
        .iter()
        .filter_map(|op| match op {
            MicroOpRef::WriteFlag { flag, .. } => Some(*flag),
            _ => None,
        })
        .collect();
    assert_eq!(writes, vec![Flag::Zero, Flag::Sign, Flag::Parity]);
    assert!(!ops
        .iter()
        .any(|op| matches!(op, MicroOpRef::ReadFlag { .. })));
    assert!(!ops.iter().any(|op| matches!(op, MicroOpRef::Select { .. })));
}

fn compile_error(name: &str, source: &str) -> String {
    match architectura_lang::compile(name, source) {
        Ok(_) => panic!("expected `{name}` to be rejected"),
        Err(diagnostics) => diagnostics.render(),
    }
}

/// The bug class this whole construct exists to kill: a flag that is never
/// mentioned silently keeps its prior value, which reads identically to an
/// intentional preserve and verifies clean today.
#[test]
fn an_unmentioned_flag_is_a_compile_error() {
    let source = r#"
language asem 1.0;
module test.flag_missing;

pattern MISSING_AF {
    let r = const 7 : bits<32>;
    let x = const 3 : bits<32>;
    let y = const 4 : bits<32>;
    flags over(result: r, a: x, b: y) : bits<32> {
        zero     <- zf;
        sign     <- sf;
        parity   <- pf;
        carry    <- carry_add;
        overflow <- overflow_add;
    }
    finish fallthrough;
}
"#;
    let rendered = compile_error("flag_missing.asem", source);
    assert!(
        rendered.contains("aux_carry"),
        "the diagnostic must name the omitted flag, got:\n{rendered}"
    );
}

/// An ARM64-shaped block opts down to NZCV, and then PF/AF are not required.
#[test]
fn a_covers_clause_narrows_the_required_flag_set() {
    let source = r#"
language asem 1.0;
module test.flag_nzcv;

pattern NZCV_ONLY {
    let r = const 7 : bits<32>;
    let x = const 3 : bits<32>;
    let y = const 4 : bits<32>;
    flags over(result: r, a: x, b: y) : bits<32> covers nzcv {
        zero     <- zf;
        sign     <- sf;
        carry    <- borrow_sub;
        overflow <- overflow_sub;
    }
    finish fallthrough;
}
"#;
    let unit = architectura_lang::compile("flag_nzcv.asem", source)
        .unwrap_or_else(|d| panic!("must compile and verify:\n{}", d.render()));
    let writes = unit.programs[0]
        .program
        .ops()
        .iter()
        .filter(|op| matches!(op, MicroOpRef::WriteFlag { .. }))
        .count();
    assert_eq!(writes, 4, "`covers nzcv` requires and writes four flags");
}

/// `carry_sub`'s polarity is the manifest's, not the language's. It is legal only
/// where recognition hands it to the shared engine; a general expansion would
/// silently pick x86's polarity and be wrong on ARM64.
#[test]
fn a_polarity_dependent_carry_outside_a_canonical_recipe_is_rejected() {
    let source = r#"
language asem 1.0;
module test.flag_polarity;

pattern MIXED {
    let r = const 7 : bits<32>;
    let x = const 3 : bits<32>;
    let y = const 4 : bits<32>;
    flags over(result: r, a: x, b: y) : bits<32> {
        zero      <- zf;
        sign      <- sf;
        parity    <- pf;
        carry     <- carry_sub;
        overflow  <- overflow_add;
        aux_carry <- aux_add;
    }
    finish fallthrough;
}
"#;
    let rendered = compile_error("flag_polarity.asem", source);
    assert!(
        rendered.contains("carry polarity"),
        "the diagnostic must explain why, got:\n{rendered}"
    );
    assert!(
        rendered.contains("borrow_sub"),
        "the diagnostic must offer the polarity-free alternative, got:\n{rendered}"
    );
}

#[test]
fn assigning_one_flag_twice_is_a_compile_error() {
    let source = r#"
language asem 1.0;
module test.flag_duplicate;

pattern TWICE {
    let r = const 7 : bits<32>;
    let x = const 3 : bits<32>;
    let y = const 4 : bits<32>;
    flags over(result: r, a: x, b: y) : bits<32> {
        zero      <- zf;
        zero      <- 1;
        sign      <- sf;
        parity    <- pf;
        carry     <- carry_add;
        overflow  <- overflow_add;
        aux_carry <- aux_add;
    }
    finish fallthrough;
}
"#;
    let rendered = compile_error("flag_duplicate.asem", source);
    assert!(rendered.contains("more than once"), "got:\n{rendered}");
}

/// A width-dependent primitive without an `over(..)` header has nothing to work
/// at, and says so instead of guessing.
#[test]
fn a_width_dependent_primitive_needs_the_roles_header() {
    let source = r#"
language asem 1.0;
module test.flag_no_roles;

pattern NO_ROLES {
    let value = const 5 : bits<32>;
    flags {
        carry <- bit(value, 3);
        rest  <- preserve;
    }
    finish fallthrough;
}
"#;
    let rendered = compile_error("flag_no_roles.asem", source);
    assert!(
        rendered.contains("over("),
        "the diagnostic must point at the missing header, got:\n{rendered}"
    );
}
