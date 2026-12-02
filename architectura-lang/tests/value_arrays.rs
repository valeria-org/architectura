//! Compile-time value arrays: `let x[r] = …;` binds one independent element
//! per constant index, `x[k]` reads it wherever a value name goes, re-binding
//! an element updates it in place, and a hygienic fragment takes a whole
//! array through an `array` parameter.

use architectura_core::limits::ResourceLimits;
use architectura_core::vm::{ImmExprRef, MicroOpRef};
use architectura_core::BinOp;
use architectura_lang::package;

const SOURCE: &str = r#"
language asem 1.0;
module test.arrays;

fragment pick(z: array, index: value, n: const) -> (picked) {
    let picked = snapshot(z[0]) : bits<64>;
    static for k in {1 .. n} {
        let number = const k : bits<8>;
        let hit = cmp eq(index, number);
        let picked = select(hit, z[k], picked);
    }
}

fragment twice(x: value) -> (out) {
    let doubled[0] = binop add(x, x) : bits<64>;
    let out = snapshot(doubled[0]) : bits<64>;
}

template arrays(count: width) {
    static for r in {0 .. count} {
        let old[r] = read operand r : bits<64>;
        let result[r] = snapshot(old[r]) : bits<64>;
    }
    static for r in {0 .. count} {
        let result[r] = binop add(result[r], old[sub(sub(count, 1), r)]) : bits<64>;
        static for lane in 0 .. 2 {
            let result[r] = binop xor(result[r], old[r]) : bits<64>;
        }
    }
    static if eq(count, 3) {
        let table[0] = snapshot(old[0]) : bits<64>;
    } else {
        let table[0] = snapshot(old[1]) : bits<64>;
        let table[1] = snapshot(old[0]) : bits<64>;
    }
    let selector = const 1 : bits<8>;
    expand pick(old, selector, count) -> (chosen);
    expand twice(table[0]) -> (out[0]);
    expand twice(result[add(0, 1)]) -> (out[1]);
    static for r in {0 .. count} {
        write operand r <- result[r];
    }
    write operand count <- chosen;
    write operand add(count, 1) <- out[1];
    finish fallthrough;
}

program ARRAYS3 route "ARRAYS3" = arrays(3);
program ARRAYS2 route "ARRAYS2" = arrays(2);
"#;

fn compile(
    source: &str,
) -> Result<architectura_lang::CompiledUnit, architectura_lang::Diagnostics> {
    architectura_lang::compile("arrays.asem", source)
}

fn ops<'a>(unit: &'a architectura_lang::CompiledUnit, symbol: &str) -> &'a [MicroOpRef<'static>] {
    unit.programs
        .iter()
        .find(|program| program.symbol == symbol)
        .unwrap_or_else(|| panic!("{symbol} compiled"))
        .program
        .ops()
}

#[test]
fn elements_are_independent_slots_updated_in_place() {
    let unit = compile(SOURCE).unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));
    let ops = ops(&unit, "ARRAYS3");
    // old[0..3] then result[0..3]: interleaved read/snapshot, each its own slot.
    let reads: Vec<(u16, u8)> = ops
        .iter()
        .filter_map(|op| match op {
            MicroOpRef::ReadOp { dst, op, .. } => Some((*dst, *op)),
            _ => None,
        })
        .collect();
    assert_eq!(reads, vec![(0, 0), (2, 1), (4, 2)], "{ops:?}");
    let MicroOpRef::Snapshot { dst: 1, a: 0, .. } = ops[1] else {
        panic!("result[0] = snapshot(old[0]): {:?}", ops[1]);
    };
    // result[r] += old[count - 1 - r], in place.
    assert!(
        matches!(
            ops[6],
            MicroOpRef::BinOp {
                dst: 1,
                op: BinOp::Add,
                a: 1,
                b: 4,
                ..
            }
        ),
        "{:?}",
        ops[6]
    );
    // Inside the range loop the element is still the same slot.
    let MicroOpRef::Unroll {
        count: ImmExprRef::Lit(2),
        body,
    } = ops[7]
    else {
        panic!("{:?}", ops[7]);
    };
    assert!(matches!(
        body[0],
        MicroOpRef::BinOp {
            dst: 1,
            op: BinOp::Xor,
            a: 1,
            b: 0,
            ..
        }
    ));
    // Element writes reach the right operands from the right slots.
    let writes: Vec<(u8, u16)> = ops
        .iter()
        .filter_map(|op| match op {
            MicroOpRef::WriteOp { op, src } => Some((*op, *src)),
            _ => None,
        })
        .collect();
    assert_eq!(&writes[..3], &[(0, 1), (1, 3), (2, 5)], "{ops:?}");
}

#[test]
fn array_parameter_aliases_the_callers_elements() {
    let unit = compile(SOURCE).unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));
    let ops = ops(&unit, "ARRAYS2");
    // `pick(old, …)` reads old[0] (slot 0) and selects old[1] (slot 2).
    assert!(ops
        .iter()
        .any(|op| matches!(op, MicroOpRef::Snapshot { a: 0, .. })));
    assert!(ops
        .iter()
        .any(|op| matches!(op, MicroOpRef::Select { a: 2, .. })));
}

#[test]
fn branch_local_elements_and_package_round_trip() {
    let unit = compile(SOURCE).unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));
    let names: Vec<&String> = unit.programs[0].slot_names.values().collect();
    assert!(
        names.iter().any(|name| name.as_str() == "old[2]"),
        "{names:?}"
    );
    let text = package::encode(&package::build_package(&unit));
    let loaded = package::load_package(&text, &ResourceLimits::STANDARD).expect("loads + verifies");
    assert_eq!(loaded.len(), unit.programs.len());
    architectura_lang::compile_to_rust("arrays.asem", SOURCE).expect("emits");
}

#[test]
fn index_must_fold_to_a_constant() {
    let source = SOURCE.replace(
        "let result[r] = binop xor(result[r], old[r]) : bits<64>;",
        "let result[r] = binop xor(result[r], old[lane]) : bits<64>;",
    );
    let error = compile(&source).expect_err("a lane index is not a constant");
    assert!(
        error
            .render()
            .contains("a value-array index must fold to a compile-time constant"),
        "{}",
        error.render()
    );
}

#[test]
fn unknown_element_is_an_unknown_value() {
    let source = SOURCE.replace(
        "write operand count <- chosen;",
        "write operand count <- old[7];",
    );
    let error = compile(&source).expect_err("old[7] is unbound");
    assert!(
        error.render().contains("unknown value `old[7]`"),
        "{}",
        error.render()
    );
}

#[test]
fn hygienic_fragment_cannot_see_caller_arrays_without_a_parameter() {
    let source = SOURCE.replace(
        "let picked = snapshot(z[0])",
        "let picked = snapshot(old[0])",
    );
    let error = compile(&source).expect_err("old is not visible inside the fragment");
    assert!(
        error.render().contains("unknown value `old[0]`"),
        "{}",
        error.render()
    );
}
