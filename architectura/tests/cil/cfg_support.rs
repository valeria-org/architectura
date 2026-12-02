//! Whole-method CFG lifting through the generic driver, with exception
//! handlers as blocks and the table's clauses as exceptional edges.

use architectura::cil::cildec::HandlerKind;
use architectura::cil::{lift_method_cfg, CilModule, Route, CIL64};
use architectura::ir::{Completion, Terminator};
use architectura_core::{InsnView, ResourceLimits};

fn fixture(name: &str) -> Vec<u8> {
    let path = format!(
        "{}/tests/cil/fixtures/{name}.dll",
        env!("CARGO_MANIFEST_DIR")
    );
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"))
}

fn lifted(module: &CilModule<'_>, name: &str) -> architectura::cil::LiftedMethod {
    let rids = module.methods_named(name);
    assert_eq!(rids.len(), 1, "expected exactly one method named {name}");
    let body = module.method_body(rids[0], CIL64).expect("admitted");
    lift_method_cfg(module, &body, &ResourceLimits::STANDARD)
        .unwrap_or_else(|e| panic!("{name}: {e}"))
}

#[test]
fn a_straight_line_method_lifts_to_a_complete_function() {
    let bytes = fixture("Features");
    let module = CilModule::parse(&bytes).expect("parse");
    let lifted = lifted(&module, "Wide");
    assert_eq!(lifted.outcome.function.completion(), Completion::Complete);
    assert_eq!(lifted.unwind.edges, 0);
    assert!(lifted.unwind.missing_handlers.is_empty());
    assert!(lifted.outcome.stats.instructions >= 4);
}

#[test]
fn nested_finally_becomes_leave_chains_and_seeded_handler_blocks() {
    let bytes = fixture("Features");
    let module = CilModule::parse(&bytes).expect("parse");
    let lifted = lifted(&module, "NestedFinally");
    let function = &lifted.outcome.function;
    assert_eq!(function.completion(), Completion::Complete);

    // Both `finally` handlers are blocks of the function.
    let regions = lifted.function.exception_regions();
    assert_eq!(regions.len(), 2);
    for region in regions {
        assert!(matches!(region.clause.kind, HandlerKind::Finally));
        assert!(
            function
                .blocks()
                .values()
                .any(|block| block.start_address == region.handler),
            "handler at {:#x} is a block",
            region.handler
        );
    }
    assert!(lifted.unwind.missing_handlers.is_empty());

    // The `return total` inside both try blocks leaves through two
    // handlers: a leave call, a synthetic step, then the jump.
    let chain: Vec<&architectura::cil::CilInsn> = lifted
        .function
        .instructions()
        .iter()
        .filter(|i| matches!(i.route(), Route::LeaveCall | Route::Leave))
        .collect();
    assert!(chain
        .iter()
        .any(|i| i.route() == Route::LeaveCall && !i.is_synthetic()));
    assert!(chain
        .iter()
        .any(|i| i.route() == Route::LeaveCall && i.is_synthetic()));
    assert!(chain
        .iter()
        .any(|i| i.route() == Route::Leave && i.is_synthetic()));
    for step in chain.iter().filter(|i| i.is_synthetic()) {
        assert!(lifted.function.address_range().contains(&step.address()));
    }

    // A leave call is a call terminator whose continuation is the next step.
    let calls = function
        .blocks()
        .values()
        .filter(|block| matches!(block.terminator, Terminator::Call { .. }))
        .count();
    assert!(calls >= 2, "leave chains and the finally calls: {calls}");

    // Faulting events inside the try ranges have edges to the handlers.
    assert!(lifted.unwind.edges > 0);
    let with_edges = function
        .blocks()
        .values()
        .filter(|block| !block.exceptional_edges.is_empty())
        .count();
    assert!(with_edges > 0);
}

#[test]
fn filters_and_catches_get_exceptional_edges_from_throw() {
    let bytes = fixture("Features");
    let module = CilModule::parse(&bytes).expect("parse");
    let lifted = lifted(&module, "Filtered");
    let function = &lifted.outcome.function;
    assert_eq!(function.completion(), Completion::Complete);
    let regions = lifted.function.exception_regions();
    assert!(regions
        .iter()
        .any(|r| matches!(r.clause.kind, HandlerKind::Filter { .. })));
    assert!(regions
        .iter()
        .any(|r| matches!(r.clause.kind, HandlerKind::Catch(_))));
    assert!(regions
        .iter()
        .any(|r| matches!(r.clause.kind, HandlerKind::Finally)));
    assert!(lifted.unwind.missing_handlers.is_empty());

    // The `throw new ArgumentOutOfRangeException` block ends in a trap and
    // carries edges to every clause protecting it, innermost first.
    let throw_block = function
        .blocks()
        .values()
        .find(|block| matches!(block.terminator, Terminator::Trap { .. }))
        .expect("the throw is a trap terminator");
    let priorities: Vec<u16> = throw_block
        .exceptional_edges
        .iter()
        .filter(|edge| edge.site.event == architectura::ir::EventId::TERMINAL)
        .map(|edge| edge.priority.0)
        .collect();
    assert!(
        priorities.len() >= 2,
        "throw reaches the filter, the catch, and the finally: {priorities:?}"
    );
    assert_eq!(priorities[0], 0);
    assert!(throw_block
        .exceptional_edges
        .iter()
        .all(|edge| function.block(edge.target).is_some()));
}

#[test]
fn every_admitted_fixture_method_lifts_to_a_cfg() {
    let mut methods = 0;
    for name in ["Features", "IlFeatures"] {
        let bytes = fixture(name);
        let module = CilModule::parse(&bytes).expect("parse");
        for rid in module.methods() {
            let Ok(body) = module.method_body(rid, CIL64) else {
                continue;
            };
            let lifted = lift_method_cfg(&module, &body, &ResourceLimits::STANDARD)
                .unwrap_or_else(|e| panic!("{name}::{}: {e}", body.method.name));
            assert_eq!(
                lifted.outcome.function.completion(),
                Completion::Complete,
                "{name}::{}",
                body.method.name
            );
            assert!(
                lifted.unwind.missing_handlers.is_empty(),
                "{name}::{}",
                body.method.name
            );
            methods += 1;
        }
    }
    assert!(methods > 30, "lifted {methods} methods");
}
