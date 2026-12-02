//! Typed Asem spelling for the core `Fence` micro-op.

use architectura_core::vm::{EffectSpecRef, FenceSpec, MicroOpRef};
use architectura_core::{
    FenceAccess, FenceCompletion, FenceDomain, FenceKind, FenceRequest, FenceScope, MemoryOrdering,
};
use architectura_lang::ast::{FenceRequestKind, Item, Stmt};

#[path = "support/emitted.rs"]
mod emitted;

const SOURCE: &str = r#"
language asem 1.0;
module test.fence;

pattern RDTSCP {
    fence memory acquire reads;
    finish fallthrough;
}
"#;

const LFENCE_SOURCE: &str = r#"
language asem 1.0;
module test.lfence;

pattern LFENCE {
    fence combined acquire reads;
    finish fallthrough;
}
"#;

const RDTSCP_REQUEST: FenceRequest = FenceRequest::new(
    FenceKind::Memory,
    MemoryOrdering::Acquire,
    FenceScope::System,
    FenceDomain::FullSystem,
    FenceAccess::Reads,
    FenceCompletion::CompleteAccesses,
);

const LFENCE_REQUEST: FenceRequest = FenceRequest::new(
    FenceKind::Combined,
    MemoryOrdering::Acquire,
    FenceScope::System,
    FenceDomain::FullSystem,
    FenceAccess::Reads,
    FenceCompletion::CompleteAccesses,
);

#[test]
fn parser_builds_a_typed_fence_statement() {
    let tokens = architectura_lang::lexer::lex(SOURCE).expect("source must lex");
    let file = architectura_lang::parser::parse(&tokens).expect("source must parse");
    let Item::Pattern(pattern) = &file.items[0] else {
        panic!("expected a pattern");
    };
    let Stmt::Fence(fence) = &pattern.body[0] else {
        panic!("expected a typed fence statement");
    };

    let FenceRequestKind::Explicit {
        kind,
        ordering,
        access,
        ..
    } = &fence.request
    else {
        panic!("expected an explicit fence request");
    };
    assert_eq!(kind.node, FenceKind::Memory);
    assert_eq!(ordering.node, MemoryOrdering::Acquire);
    assert_eq!(access.node, FenceAccess::Reads);
}

#[test]
fn parser_builds_a_typed_combined_fence_statement() {
    let tokens = architectura_lang::lexer::lex(LFENCE_SOURCE).expect("source must lex");
    let file = architectura_lang::parser::parse(&tokens).expect("source must parse");
    let Item::Pattern(pattern) = &file.items[0] else {
        panic!("expected a pattern");
    };
    let Stmt::Fence(fence) = &pattern.body[0] else {
        panic!("expected a typed fence statement");
    };

    let FenceRequestKind::Explicit {
        kind,
        ordering,
        access,
        ..
    } = &fence.request
    else {
        panic!("expected an explicit fence request");
    };
    assert_eq!(kind.node, FenceKind::Combined);
    assert_eq!(ordering.node, MemoryOrdering::Acquire);
    assert_eq!(access.node, FenceAccess::Reads);
}

#[test]
fn lowering_uses_the_exact_rdtscp_fence_request() {
    let unit = architectura_lang::compile("fence.asem", SOURCE)
        .unwrap_or_else(|d| panic!("must compile and verify:\n{}", d.render()));

    assert!(matches!(
        unit.programs[0].program.ops(),
        [
            MicroOpRef::Fence {
                request: FenceSpec::Explicit(request),
            },
            MicroOpRef::Return(EffectSpecRef::FallThrough),
        ] if *request == RDTSCP_REQUEST
    ));
}

#[test]
fn lowering_uses_the_exact_lfence_request_and_defaults() {
    let unit = architectura_lang::compile("lfence.asem", LFENCE_SOURCE)
        .unwrap_or_else(|d| panic!("must compile and verify:\n{}", d.render()));

    assert!(matches!(
        unit.programs[0].program.ops(),
        [
            MicroOpRef::Fence {
                request: FenceSpec::Explicit(request),
            },
            MicroOpRef::Return(EffectSpecRef::FallThrough),
        ] if *request == LFENCE_REQUEST
    ));
}

#[test]
fn rust_emission_preserves_the_exact_fence_request() {
    let rust = architectura_lang::compile_to_rust("fence.asem", SOURCE)
        .unwrap_or_else(|d| panic!("must emit Rust:\n{}", d.render()));
    let expected = "Fence { request: architectura_core::vm::FenceSpec::Explicit(architectura_core::FenceRequest::new(architectura_core::FenceKind::Memory, architectura_core::MemoryOrdering::Acquire, architectura_core::FenceScope::System, architectura_core::FenceDomain::FullSystem, architectura_core::FenceAccess::Reads, architectura_core::FenceCompletion::CompleteAccesses)) },";

    assert!(emitted::contains(&rust, expected), "{rust}");
}

#[test]
fn rust_emission_preserves_the_combined_fence_kind() {
    let rust = architectura_lang::compile_to_rust("lfence.asem", LFENCE_SOURCE)
        .unwrap_or_else(|d| panic!("must emit Rust:\n{}", d.render()));
    let expected = "Fence { request: architectura_core::vm::FenceSpec::Explicit(architectura_core::FenceRequest::new(architectura_core::FenceKind::Combined, architectura_core::MemoryOrdering::Acquire, architectura_core::FenceScope::System, architectura_core::FenceDomain::FullSystem, architectura_core::FenceAccess::Reads, architectura_core::FenceCompletion::CompleteAccesses)) },";

    assert!(emitted::contains(&rust, expected), "{rust}");
}

#[test]
fn parser_rejects_untyped_fence_values() {
    let bad = SOURCE.replace("fence memory acquire reads", "fence memory consume reads");
    let tokens = architectura_lang::lexer::lex(&bad).expect("source must lex");
    let error = architectura_lang::parser::parse(&tokens).expect_err("unknown ordering must fail");

    assert!(
        error.message.contains("unknown fence ordering `consume`"),
        "{}",
        error.message
    );
}

#[test]
fn parser_rejects_unknown_fence_kinds() {
    let bad = SOURCE.replace("fence memory acquire reads", "fence mystery acquire reads");
    let tokens = architectura_lang::lexer::lex(&bad).expect("source must lex");
    let error = architectura_lang::parser::parse(&tokens).expect_err("unknown kind must fail");

    assert!(
        error.message.contains(
            "unknown fence kind `mystery`; expected `memory`, `combined`, `instruction_synchronization`, or `speculation`"
        ),
        "{}",
        error.message
    );
}
