//! Hygienic (parameterized) fragments: parameters alias caller bindings,
//! outputs bind caller names, every other name is private to one expansion,
//! and an expansion's locals release their slots when it ends.

use architectura_core::vm::{ImmExprRef, MicroOpRef};

fn compile(body: &str) -> architectura_lang::CompiledUnit {
    let source = format!("language asem 1.0;\nmodule test.hygienic;\n{body}");
    architectura_lang::compile("hygienic.asem", &source)
        .unwrap_or_else(|error| panic!("must compile:\n{}", error.render()))
}

fn compile_error(body: &str) -> String {
    let source = format!("language asem 1.0;\nmodule test.hygienic;\n{body}");
    architectura_lang::compile("hygienic.asem", &source)
        .expect_err("must fail")
        .render()
}

fn assert_error(body: &str, message: &str) {
    let error = compile_error(body);
    assert!(
        error
            .lines()
            .any(|line| line.starts_with("hygienic.asem:") && line.contains(message)),
        "{error}"
    );
}

fn binop_dsts(ops: &[MicroOpRef<'_>]) -> Vec<(u16, u16, u16)> {
    ops.iter()
        .filter_map(|op| match op {
            MicroOpRef::BinOp { dst, a, b, .. } => Some((*dst, *a, *b)),
            _ => None,
        })
        .collect()
}

#[test]
fn a_fragment_expands_twice_in_one_scope_and_reuses_its_scratch_slot() {
    let unit = compile(
        r"
fragment double_add(x: bits<64>, y: bits<64>) -> (sum) {
    let twice = binop add(x, x) : bits<64>;
    let sum = binop add(twice, y) : bits<64>;
}

pattern P @slots(6) {
    let a = read operand 1 : bits<64>;
    let b = read operand 2 : bits<64>;
    expand double_add(a, b) -> (first);
    expand double_add(b, first) -> (second);
    write operand 0 <- second;
    finish fallthrough;
}
",
    );
    let ops = unit.programs[0].program.ops();
    // a=0, b=1; expansion 1: twice=2, first=3; twice released;
    // expansion 2: twice=2 again, second=4.
    assert_eq!(
        binop_dsts(ops),
        vec![(2, 0, 0), (3, 2, 1), (2, 1, 1), (4, 2, 3)]
    );
    assert!(ops
        .iter()
        .any(|op| matches!(op, MicroOpRef::WriteOp { src: 4, .. })));
}

#[test]
fn a_value_parameter_aliases_the_caller_binding_in_place() {
    let unit = compile(
        r"
fragment accumulate(acc: value, v: bits<64>) {
    let acc = binop add(acc, v) : bits<64>;
}

pattern P {
    let total = read operand 1 : bits<64>;
    let v = read operand 2 : bits<64>;
    expand accumulate(total, v);
    expand accumulate(total, v);
    write operand 0 <- total;
    finish fallthrough;
}
",
    );
    let ops = unit.programs[0].program.ops();
    assert_eq!(binop_dsts(ops), vec![(0, 0, 1), (0, 0, 1)]);
}

#[test]
fn a_typed_parameter_resolves_a_later_symbolic_width_argument() {
    let unit = compile(
        r"
fragment add_one(x: bits<W>, W: const) -> (out) {
    let one = const 1 : bits<W>;
    let out = binop add(x, one) : bits<W>;
}
pattern P {
    let x = read operand 0 : bits<dst_width>;
    let y = add_one(x, dst_width);
    write operand 0 <- y;
    finish fallthrough;
}
",
    );
    assert_eq!(binop_dsts(unit.programs[0].program.ops()), vec![(2, 0, 1)]);
}

#[test]
fn a_typed_fragment_argument_must_match_its_declared_width() {
    assert_error(
        r"
fragment use_value(x: bits<32>) { }
pattern P {
    let a = read operand 0 : bits<64>;
    expand use_value(a);
    finish fallthrough;
}
",
        "width",
    );
}

#[test]
fn a_read_only_parameter_cannot_be_rebound_through_another_fragment() {
    for write in [
        "let x = const 1 : bits<64>;",
        "expand produce() -> (x);",
        "expand overwrite(x);",
    ] {
        assert_error(
            &format!(
                r"
fragment produce() -> (out) {{ let out = const 1 : bits<64>; }}
fragment overwrite(y: value) {{ let y = const 1 : bits<64>; }}
fragment use_value(x: bits<64>) {{ {write} }}
pattern P {{
    let a = read operand 0 : bits<64>;
    expand use_value(a);
    finish fallthrough;
}}
",
            ),
            "read-only",
        );
    }
}

#[test]
fn an_inout_parameter_mutates_the_caller_without_a_copy() {
    let unit = compile(
        r"
fragment accumulate(acc: inout bits<64>, v: bits<64>) -> (out) {
    let acc = binop add(acc, v) : bits<64>;
    let out = binop xor(acc, v) : bits<64>;
}
fragment forward(acc: inout bits<64>, v: bits<64>) -> (out) {
    let out = accumulate(inout acc, v);
}
pattern P {
    let total = read operand 1 : bits<64>;
    let v = read operand 2 : bits<64>;
    expand forward(inout total, v) -> (first);
    let result = binop add(accumulate(inout total, first), total) : bits<64>;
    write operand 0 <- result;
    finish fallthrough;
}
",
    );
    let ops = unit.programs[0].program.ops();
    assert_eq!(
        binop_dsts(ops),
        vec![(0, 0, 1), (2, 0, 1), (0, 0, 2), (3, 0, 2), (4, 3, 0)]
    );
    assert!(!ops
        .iter()
        .any(|op| matches!(op, MicroOpRef::Snapshot { .. })));
}

#[test]
fn an_inout_parameter_cannot_be_resized() {
    assert_error(
        r"
fragment resize(x: inout bits<64>) {
    let x = trunc(x) : bits<32>;
}
pattern P {
    let a = read operand 0 : bits<64>;
    expand resize(inout a);
    finish fallthrough;
}
",
        "width",
    );
}

#[test]
fn an_inout_argument_marker_must_match_the_parameter() {
    for (kind, call) in [
        ("inout bits<64>", "expand pass(a) -> (out);"),
        ("inout bits<64>", "let out = pass(a);"),
        ("bits<64>", "expand pass(inout a) -> (out);"),
        ("value", "let out = pass(inout a);"),
    ] {
        assert_error(
            &format!(
                r"
fragment pass(x: {kind}) -> (out) {{ let out = snapshot(x) : bits<64>; }}
pattern P {{
    let a = read operand 0 : bits<64>;
    {call}
    write operand 0 <- out;
    finish fallthrough;
}}
",
            ),
            "inout",
        );
    }
}

#[test]
fn an_inout_argument_cannot_alias_another_argument() {
    assert_error(
        r"
fragment accumulate(x: inout bits<64>, y: bits<64>) {
    let x = binop add(x, y) : bits<64>;
}
pattern P {
    let a = read operand 0 : bits<64>;
    expand accumulate(inout a, a);
    finish fallthrough;
}
",
        "alias",
    );
}

#[test]
fn locals_may_repin_the_same_slot_each_expansion() {
    let unit = compile(
        r"
fragment scratch(x: bits<64>) -> (out) {
    let t @slot(5) = binop xor(x, x) : bits<64>;
    let out = binop or(t, x) : bits<64>;
}

pattern P @slots(8) {
    let a = read operand 1 : bits<64>;
    expand scratch(a) -> (r1);
    expand scratch(r1) -> (r2 @slot(7));
    write operand 0 <- r2;
    finish fallthrough;
}
",
    );
    let ops = unit.programs[0].program.ops();
    let dsts: Vec<u16> = binop_dsts(ops).into_iter().map(|(dst, _, _)| dst).collect();
    assert_eq!(dsts, vec![5, 1, 5, 7]);
}

#[test]
fn meta_operator_fault_and_register_parameters_substitute() {
    let unit = compile(
        r##"
register R9 = physical 9;
fault UD = "#UD" trigger undefined class fault;

fragment apply(x: bits<64>, op: binop, n: const, r: reg, k: fault) -> (out) {
    let c = const n : bits<64>;
    let out = binop op(x, c) : bits<64>;
    write reg r <- out : bits<64>;
    let zero = cmp eq(out, c);
    fault k when zero;
    static if n {
        let out = binop add(out, out) : bits<64>;
    }
}

pattern P {
    let a = read operand 1 : bits<64>;
    expand apply(a, xor, 3, R9, UD) -> (b);
    expand apply(b, and, 0, R9, UD) -> (c);
    write operand 0 <- c;
    finish fallthrough;
}
"##,
    );
    let ops = unit.programs[0].program.ops();
    let consts: Vec<i64> = ops
        .iter()
        .filter_map(|op| match op {
            MicroOpRef::Const {
                val: ImmExprRef::Lit(value),
                ..
            } => Some(*value),
            _ => None,
        })
        .collect();
    assert_eq!(consts, vec![3, 0]);
    let binops = ops
        .iter()
        .filter(|op| matches!(op, MicroOpRef::BinOp { .. }))
        .count();
    // xor + add (n = 3 takes the `static if`), then `and` alone (n = 0).
    assert_eq!(binops, 3);
}

#[test]
fn fragments_expand_fragments() {
    let unit = compile(
        r"
fragment inc(x: bits<64>) -> (y) {
    let one = const 1 : bits<64>;
    let y = binop add(x, one) : bits<64>;
}

fragment inc2(x: bits<64>) -> (z) {
    expand inc(x) -> (mid);
    expand inc(mid) -> (z);
}

pattern P {
    let a = read operand 1 : bits<64>;
    expand inc2(a) -> (b);
    write operand 0 <- b;
    finish fallthrough;
}
",
    );
    assert_eq!(binop_dsts(unit.programs[0].program.ops()).len(), 2);
}

#[test]
fn hygiene_and_arity_errors_are_reported() {
    let free_name = compile_error(
        r"
fragment f(x: bits<64>) {
    let y = binop add(x, outside) : bits<64>;
}
pattern P {
    let outside = read operand 1 : bits<64>;
    expand f(outside);
    finish fallthrough;
}
",
    );
    assert!(free_name.contains("unknown value `outside`"), "{free_name}");

    let arity = compile_error(
        r"
fragment f(x: bits<64>) {
    let y = binop add(x, x) : bits<64>;
}
pattern P {
    let a = read operand 1 : bits<64>;
    expand f(a, a);
    finish fallthrough;
}
",
    );
    assert!(
        arity.contains("takes 1 argument(s), but 2 were supplied"),
        "{arity}"
    );

    let unbound_output = compile_error(
        r"
fragment f(x: bits<64>) -> (out) {
    let y = binop add(x, x) : bits<64>;
}
pattern P {
    let a = read operand 1 : bits<64>;
    expand f(a) -> (b);
    finish fallthrough;
}
",
    );
    assert!(
        unbound_output.contains("did not bind the output"),
        "{unbound_output}"
    );

    let legacy_call = compile_error(
        r"
fragment f {
    let y = const 1 : bits<8>;
}
pattern P {
    expand f();
    finish fallthrough;
}
",
    );
    assert!(legacy_call.contains("takes no arguments"), "{legacy_call}");

    let local_escapes = compile_error(
        r"
fragment f(x: bits<64>) {
    let y = binop add(x, x) : bits<64>;
}
pattern P {
    let a = read operand 1 : bits<64>;
    expand f(a);
    write operand 0 <- y;
    finish fallthrough;
}
",
    );
    assert!(
        local_escapes.contains("unknown value `y`"),
        "{local_escapes}"
    );
}
