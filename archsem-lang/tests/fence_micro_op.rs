//! Typed Asem spelling for the core `Fence` micro-op.

use archsem_core::vm::{EffectSpecRef, FenceSpec, MicroOpRef};
use archsem_core::{
    FenceAccess, FenceCompletion, FenceDomain, FenceKind, FenceRequest, FenceScope, MemoryOrdering,
};
use archsem_lang::ast::{FenceRequestKind, Item, Stmt};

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
    let tokens = archsem_lang::lexer::lex(SOURCE).expect("source must lex");
    let file = archsem_lang::parser::parse(&tokens).expect("source must parse");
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
    let tokens = archsem_lang::lexer::lex(LFENCE_SOURCE).expect("source must lex");
    let file = archsem_lang::parser::parse(&tokens).expect("source must parse");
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
    let unit = archsem_lang::compile("fence.asem", SOURCE)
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
    let unit = archsem_lang::compile("lfence.asem", LFENCE_SOURCE)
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
    let rust = archsem_lang::compile_to_rust("fence.asem", SOURCE)
        .unwrap_or_else(|d| panic!("must emit Rust:\n{}", d.render()));
    let expected = "Fence { request: archsem_core::vm::FenceSpec::Explicit(archsem_core::FenceRequest::new(archsem_core::FenceKind::Memory, archsem_core::MemoryOrdering::Acquire, archsem_core::FenceScope::System, archsem_core::FenceDomain::FullSystem, archsem_core::FenceAccess::Reads, archsem_core::FenceCompletion::CompleteAccesses)) },";

    assert!(rust.contains(expected), "{rust}");
}

#[test]
fn rust_emission_preserves_the_combined_fence_kind() {
    let rust = archsem_lang::compile_to_rust("lfence.asem", LFENCE_SOURCE)
        .unwrap_or_else(|d| panic!("must emit Rust:\n{}", d.render()));
    let expected = "Fence { request: archsem_core::vm::FenceSpec::Explicit(archsem_core::FenceRequest::new(archsem_core::FenceKind::Combined, archsem_core::MemoryOrdering::Acquire, archsem_core::FenceScope::System, archsem_core::FenceDomain::FullSystem, archsem_core::FenceAccess::Reads, archsem_core::FenceCompletion::CompleteAccesses)) },";

    assert!(rust.contains(expected), "{rust}");
}

#[test]
fn parser_rejects_untyped_fence_values() {
    let bad = SOURCE.replace("fence memory acquire reads", "fence memory consume reads");
    let tokens = archsem_lang::lexer::lex(&bad).expect("source must lex");
    let error = archsem_lang::parser::parse(&tokens).expect_err("unknown ordering must fail");

    assert!(
        error.message.contains("unknown fence ordering `consume`"),
        "{}",
        error.message
    );
}

#[test]
fn parser_rejects_unknown_fence_kinds() {
    let bad = SOURCE.replace("fence memory acquire reads", "fence mystery acquire reads");
    let tokens = archsem_lang::lexer::lex(&bad).expect("source must lex");
    let error = archsem_lang::parser::parse(&tokens).expect_err("unknown kind must fail");

    assert!(
        error.message.contains(
            "unknown fence kind `mystery`; expected `memory`, `combined`, `instruction_synchronization`, or `speculation`"
        ),
        "{}",
        error.message
    );
}
