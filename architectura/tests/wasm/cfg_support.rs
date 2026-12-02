//! Whole-function CFG lifting over hand-encoded modules.

use architectura::ir::{CfgTarget, Completion, Terminator};
use architectura::wasm::{lift_function_cfg, CfgError, WasmModule};
use architectura_core::ResourceLimits;

fn leb(mut value: u32, out: &mut Vec<u8>) {
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

fn section(id: u8, payload: Vec<u8>, out: &mut Vec<u8>) {
    out.push(id);
    leb(payload.len() as u32, out);
    out.extend(payload);
}

/// A module with one `(i32) -> i32` type, optionally one imported function
/// of that type, and one defined function per body (no locals).
fn module(import: bool, bodies: &[&[u8]]) -> Vec<u8> {
    let mut out = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
    section(1, vec![0x01, 0x60, 0x01, 0x7f, 0x01, 0x7f], &mut out);
    if import {
        let mut imports = vec![0x01];
        for name in [&b"env"[..], b"f"] {
            imports.push(name.len() as u8);
            imports.extend_from_slice(name);
        }
        imports.extend([0x00, 0x00]); // function, type 0
        section(2, imports, &mut out);
    }
    let mut functions = Vec::new();
    leb(bodies.len() as u32, &mut functions);
    functions.extend(std::iter::repeat_n(0x00, bodies.len()));
    section(3, functions, &mut out);
    let mut code = Vec::new();
    leb(bodies.len() as u32, &mut code);
    for body in bodies {
        let mut entry = vec![0x00]; // no local declarations
        entry.extend_from_slice(body);
        leb(entry.len() as u32, &mut code);
        code.extend(entry);
    }
    section(10, code, &mut out);
    out
}

fn successors(terminator: &Terminator) -> Vec<&CfgTarget> {
    match terminator {
        Terminator::Jump(target) => vec![target],
        Terminator::Branch {
            taken, fallthrough, ..
        } => vec![taken, fallthrough],
        Terminator::Call {
            target,
            continuation,
        } => std::iter::once(target).chain(continuation.iter()).collect(),
        _ => Vec::new(),
    }
}

#[test]
fn if_else_lifts_to_a_diamond() {
    // local.get 0 ; if (result i32) i32.const 1 else i32.const 2 end ; end
    let bytes = module(
        false,
        &[&[
            0x20, 0x00, 0x04, 0x7f, 0x41, 0x01, 0x05, 0x41, 0x02, 0x0b, 0x0b,
        ]],
    );
    let module = WasmModule::parse(&bytes).unwrap();
    let lifted = lift_function_cfg(&module, 0, &ResourceLimits::STANDARD).unwrap();
    let function = &lifted.outcome.function;
    assert_eq!(function.completion(), Completion::Complete);
    assert_eq!(lifted.mode, architectura::wasm::WASM32);
    let branches = function
        .blocks()
        .values()
        .filter(|block| matches!(block.terminator, Terminator::Branch { .. }))
        .count();
    assert_eq!(branches, 1, "the `if` is the only conditional");
    // Both arms reach the join; the join leaves through the final `end`.
    let exits: Vec<_> = function
        .blocks()
        .values()
        .flat_map(|block| successors(&block.terminator))
        .filter(|target| matches!(target, CfgTarget::Direct { .. }))
        .collect();
    assert!(!exits.is_empty(), "the body's end is the function exit");
}

#[test]
fn a_loop_has_a_back_edge() {
    // loop ; local.get 0 ; i32.const 1 ; i32.sub ; local.tee 0 ; br_if 0 ; end
    // local.get 0 ; end
    let bytes = module(
        false,
        &[&[
            0x03, 0x40, 0x20, 0x00, 0x41, 0x01, 0x6b, 0x22, 0x00, 0x0d, 0x00, 0x0b, 0x20, 0x00,
            0x0b,
        ]],
    );
    let module = WasmModule::parse(&bytes).unwrap();
    let lifted = lift_function_cfg(&module, 0, &ResourceLimits::STANDARD).unwrap();
    let function = &lifted.outcome.function;
    let starts: std::collections::BTreeMap<_, _> = function
        .blocks()
        .values()
        .map(|block| (block.id, block.start_address))
        .collect();
    let back_edge = function.blocks().values().any(|block| {
        successors(&block.terminator).into_iter().any(|target| {
            matches!(target, CfgTarget::Block { block: to, .. } if starts[to] <= block.start_address)
        })
    });
    assert!(back_edge, "br_if 0 inside a loop branches backwards");
}

#[test]
fn calls_exit_with_the_callee_index_and_imports_are_refused() {
    // Function 1 (after the import) calls function 0 (the import).
    // local.get 0 ; call 0 ; end
    let bytes = module(true, &[&[0x20, 0x00, 0x10, 0x00, 0x0b]]);
    let module = WasmModule::parse(&bytes).unwrap();
    assert!(matches!(
        lift_function_cfg(&module, 0, &ResourceLimits::STANDARD),
        Err(CfgError::Decode(_))
    ));
    let lifted = lift_function_cfg(&module, 1, &ResourceLimits::STANDARD).unwrap();
    let call = lifted
        .outcome
        .function
        .blocks()
        .values()
        .find_map(|block| match &block.terminator {
            Terminator::Call { target, .. } => Some(target.clone()),
            _ => None,
        })
        .expect("a call terminator");
    assert!(matches!(call, CfgTarget::Direct { va: 0, .. }), "{call:?}");
}
