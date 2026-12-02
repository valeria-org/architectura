//! A Wasm condition is an i32 and any non-zero value is true.
//!
//! `br_if`, `if`, and `select` once read their condition operand at one bit,
//! i.e. its lowest bit, so an even non-zero condition was false. Each case
//! below executes the lifted instruction with a condition of 2 through the
//! independent reference executor.

use architectura::reference::{
    BitVector, ConcreteEnvironment, ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig,
};
use architectura::wasm::{lift_with_limits, WasmModule, LOCAL_REGISTER_BASE, STACK_REGISTER_BASE};
use architectura_core::{
    BinaryMode, ControlDestination, ControlGuard, ControlTarget, ControlTransferInner, InsnView,
    LiftCtx, ModeProfile, NoState, RegisterDesc, ResourceLimits,
};

const WASM_ARCH: u8 = 4;

fn slot(base: u32, index: u32) -> RegisterDesc {
    RegisterDesc::physical(base + index, WASM_ARCH, 32)
}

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

/// A module with one `(i32) -> i32` function whose body is `code`.
fn module(code: &[u8]) -> WasmModule {
    let mut out = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
    let mut section = |id: u8, payload: Vec<u8>| {
        out.push(id);
        leb(payload.len() as u32, &mut out);
        out.extend(payload);
    };
    section(1, vec![0x01, 0x60, 0x01, 0x7f, 0x01, 0x7f]);
    section(3, vec![0x01, 0x00]);
    let mut entry = vec![0x00];
    entry.extend_from_slice(code);
    let mut payload = vec![0x01];
    leb(entry.len() as u32, &mut payload);
    payload.extend(entry);
    section(10, payload);
    WasmModule::parse(&out).unwrap()
}

/// Execute the instruction named `mnemonic` in `code` against `environment`.
fn execute(
    code: &[u8],
    mnemonic: &str,
    environment: &mut ConcreteEnvironment,
) -> architectura::reference::ConcreteControl {
    let module = module(code);
    let function = module.decode_function(0).unwrap();
    let insn = function
        .instructions()
        .iter()
        .find(|insn| insn.mnemonic_id().as_str() == mnemonic)
        .unwrap_or_else(|| panic!("no {mnemonic}"));
    let mut emitter = ReferenceEmitter::new(environment, ReferenceEmitterConfig::default());
    let mut state = NoState;
    let control = {
        let mut ctx = LiftCtx {
            emitter: &mut emitter,
            arch: &architectura::wasm::WASM_MANIFEST,
            mode: architectura::wasm::WASM32,
            profile: ModeProfile::flat(32),
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };
        lift_with_limits(&mut ctx, insn, &ResourceLimits::STANDARD)
    };
    match emitter.finish_vm(control).completion {
        Ok(ReferenceCompletion::Control(control)) => *control,
        other => panic!("{mnemonic} did not complete: {other:?}"),
    }
}

fn set(environment: &mut ConcreteEnvironment, reg: RegisterDesc, value: u64) {
    environment
        .set_register(reg, BitVector::from_u64(value, reg.bits).unwrap())
        .unwrap();
}

/// The address control continues at, resolving the concrete guards.
fn next(control: &architectura::reference::ConcreteControl, fallthrough: u64) -> u64 {
    let ControlTransferInner::Edges(edges) = control.inner() else {
        panic!("not an edge transfer: {control:?}");
    };
    for successor in edges.successors() {
        let taken = match successor.guard() {
            ControlGuard::Always => true,
            ControlGuard::When(value) => !value.is_zero(),
            ControlGuard::Unless(value) => value.is_zero(),
            other => panic!("unexpected guard {other:?}"),
        };
        if taken {
            return match successor.destination() {
                ControlDestination::Target(ControlTarget::Direct(address)) => *address,
                ControlDestination::Target(ControlTarget::NextInstruction) => fallthrough,
                other => panic!("unexpected destination {other:?}"),
            };
        }
    }
    panic!("no successor taken");
}

#[test]
fn select_treats_two_as_true() {
    // local.get 0 ; i32.const 10 ; i32.const 20 ; local.get 0 ; select ; ... end
    // The select sees stack slots [1]=10, [2]=20, [3]=condition.
    let code = [0x41, 0x0a, 0x41, 0x14, 0x20, 0x00, 0x1b, 0x0b];
    let mut environment = ConcreteEnvironment::new();
    set(&mut environment, slot(STACK_REGISTER_BASE, 0), 10);
    set(&mut environment, slot(STACK_REGISTER_BASE, 1), 20);
    set(&mut environment, slot(STACK_REGISTER_BASE, 2), 2);
    execute(&code, "SELECT_I32", &mut environment);
    let result = environment
        .register(slot(STACK_REGISTER_BASE, 0))
        .unwrap()
        .low_u64();
    assert_eq!(result, 10, "select(10, 20, 2) is 10");
}

#[test]
fn br_if_takes_the_branch_on_two() {
    // block ; local.get 0 ; br_if 0 ; i32.const 7 ; drop ; end ; local.get 0 ; end
    let code = [
        0x02, 0x40, 0x20, 0x00, 0x0d, 0x00, 0x41, 0x07, 0x1a, 0x0b, 0x20, 0x00, 0x0b,
    ];
    let mut environment = ConcreteEnvironment::new();
    set(&mut environment, slot(STACK_REGISTER_BASE, 0), 2);
    let module = module(&code);
    let function = module.decode_function(0).unwrap();
    let br_if = function
        .instructions()
        .iter()
        .find(|insn| insn.mnemonic_id().as_str() == "BR_IF")
        .unwrap();
    let fallthrough = br_if.next_address();
    let control = execute(&code, "BR_IF", &mut environment);
    assert_ne!(next(&control, fallthrough), fallthrough, "br_if 2 is taken");
}

#[test]
fn if_enters_the_then_arm_on_two() {
    // local.get 0 ; if ; i32.const 7 ; drop ; end ; local.get 0 ; end
    let code = [
        0x20, 0x00, 0x04, 0x40, 0x41, 0x07, 0x1a, 0x0b, 0x20, 0x00, 0x0b,
    ];
    let mut environment = ConcreteEnvironment::new();
    set(&mut environment, slot(STACK_REGISTER_BASE, 0), 2);
    let _ = slot(LOCAL_REGISTER_BASE, 0);
    let module = module(&code);
    let function = module.decode_function(0).unwrap();
    let if_insn = function
        .instructions()
        .iter()
        .find(|insn| insn.mnemonic_id().as_str().starts_with("IF"))
        .unwrap();
    let mnemonic = if_insn.mnemonic_id().as_str().to_string();
    let fallthrough = if_insn.next_address();
    let control = execute(&code, &mnemonic, &mut environment);
    assert_eq!(
        next(&control, fallthrough),
        fallthrough,
        "if 2 enters its then arm"
    );
}
