//! `fragment` / `expand`: sharing a statement sequence across programs.
//!
//! Asem has no inline templates — a `template` is a whole program — so a
//! statement sequence reused across programs had no way to be written once. The
//! MXCSR exception-status fold is what forced the issue: fourteen lines repeated
//! per template, twelve copies already, and the conversion families would have
//! needed roughly fifty.
//!
//! A fragment is spliced verbatim into the caller's scope. It has no parameters
//! — its free names resolve at the expansion site, so the interface is which
//! names it reads and ordinary name resolution enforces it.

const HEADER: &str = "language asem 1.0;\nmodule test.fragments;\n\n";

fn compile(body: &str) -> Result<architectura_lang::CompiledUnit, String> {
    architectura_lang::compile("test.asem", &format!("{HEADER}{body}"))
        .map_err(|diagnostics| diagnostics.render())
}

/// The basic contract: the spliced statements run in the caller's scope, and the
/// program is identical to one that wrote them out.
#[test]
fn an_expanded_fragment_lowers_exactly_as_if_written_inline() {
    let shared = compile(
        "
fragment double_it {
    let doubled = binop add(seed, seed) : bits<32>;
    write operand 0 <- doubled;
}

template t() {
    let seed = read operand 1 : bits<32>;
    expand double_it;
    finish fallthrough;
}

program T route \"T\" = t();
",
    )
    .expect("fragment unit compiles");

    let inline = compile(
        "
template t() {
    let seed = read operand 1 : bits<32>;
    let doubled = binop add(seed, seed) : bits<32>;
    write operand 0 <- doubled;
    finish fallthrough;
}

program T route \"T\" = t();
",
    )
    .expect("inline unit compiles");

    let render = |unit: &architectura_lang::CompiledUnit| {
        format!(
            "{}",
            architectura_core::display_sem_program(&unit.programs[0].program.as_program())
        )
    };
    assert_eq!(
        render(&shared),
        render(&inline),
        "an expanded fragment must lower to exactly the inline statements"
    );
}

/// The interface is enforced by ordinary name resolution: a fragment reading a
/// name the caller never bound is the same error as any other unbound name.
#[test]
fn expanding_where_a_name_the_fragment_reads_is_unbound_is_an_error() {
    let error = compile(
        "
fragment needs_seed {
    let doubled = binop add(seed, seed) : bits<32>;
    write operand 0 <- doubled;
}

template t() {
    expand needs_seed;
    finish fallthrough;
}

program T route \"T\" = t();
",
    )
    .expect_err("expanding without `seed` bound must fail");
    assert!(
        error.contains("seed"),
        "the diagnostic should name the unbound value: {error}"
    );
}

/// The safety property. Re-binding a name is a deliberate Asem feature — it
/// reuses the slot in place — but a fragment cannot know what its caller has
/// bound, so a splice that silently overwrote a caller's value would be exactly
/// the bug this construct could otherwise introduce.
#[test]
fn a_fragment_that_would_overwrite_a_caller_binding_is_rejected() {
    let error = compile(
        "
fragment binds_total {
    let total = binop add(seed, seed) : bits<32>;
    write operand 0 <- total;
}

template t() {
    let seed = read operand 1 : bits<32>;
    let total = read operand 2 : bits<32>;
    expand binds_total;
    finish fallthrough;
}

program T route \"T\" = t();
",
    )
    .expect_err("a fragment must not silently reuse a caller's slot");
    assert!(
        error.contains("total") && error.contains("already bound"),
        "the diagnostic should name the collision and say why: {error}"
    );
}

#[test]
fn expanding_an_unknown_fragment_is_an_error() {
    let error = compile(
        "
template t() {
    expand nope;
    finish fallthrough;
}

program T route \"T\" = t();
",
    )
    .expect_err("an unknown fragment must fail");
    assert!(
        error.contains("unknown fragment"),
        "unexpected diagnostic: {error}"
    );
}

#[test]
fn two_fragments_with_one_name_is_an_error() {
    let error = compile(
        "
fragment dup { let a = const 1 : bits<32>; }
fragment dup { let b = const 2 : bits<32>; }

template t() {
    finish fallthrough;
}

program T route \"T\" = t();
",
    )
    .expect_err("a duplicate fragment name must fail");
    assert!(
        error.contains("already defined"),
        "unexpected diagnostic: {error}"
    );
}
