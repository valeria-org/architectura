#![cfg(feature = "emitter")]

use std::collections::HashMap;

#[path = "../src/emitter/fixtures.rs"]
mod fixtures;
use architectura::arm64::{regmap::gpr, ARM64_MANIFEST};
use architectura::core::*;
use architectura::ir::{register_view, ParentReg};
use architectura::reference::{
    BitVector, ConcreteEnvironment, ReferenceCompletion, ReferenceEmitter,
};
use architectura::symex::{self, PathExit, SymbolicOrigin};
use architectura::x86::X86_MANIFEST;
use bitwright::{BitVec, Context, Expr, SymbolKey, Width};
use fixtures::{allow, budget, lift, memory, parent};
use foreign_ir::emitter::{AccessFault, Effect, Emitter, Failure, State};
use foreign_ir::{Stop, Work};

fn next() -> Result<SemanticControl<Expr>, LiftError> {
    Ok(SemanticControl::fallthrough(
        DecodeTransitionIntent::Preserve,
        SemanticFidelity::exact(ObservableFacets::ALL, DeterminismClass::Deterministic),
    )
    .unwrap())
}

fn native(word: u32, x: u64, y: u64) -> HashMap<ParentReg, u64> {
    let mut program = fixtures::native_program(word);
    let mut bindings = HashMap::new();
    let symbols: Vec<_> = program.arena().symbol_ids().collect();
    for symbol in symbols {
        let expr = program.arena().symbol_expr(symbol).unwrap();
        let Some(local) = program.provenance().local(expr) else {
            continue;
        };
        for origin in local.origins {
            if let SymbolicOrigin::ArchitecturalInput { register, bits } = origin {
                let input = match register.cid {
                    1 => x,
                    2 => y,
                    _ => panic!("unexpected register {register:?}"),
                };
                bindings.insert(expr, program.arena_mut().constant(&[input], bits).unwrap());
            }
        }
    }
    let report = symex::execute(&mut program, &symex::ExecutionConfig::STANDARD, &bindings);
    assert_eq!(report.paths.len(), 1);
    let path = &report.paths[0];
    assert_eq!(path.exit, PathExit::Return { target: None });
    path.registers
        .iter()
        .map(|(reg, expr)| (*reg, program.arena().constant_u64(*expr).unwrap().unwrap()))
        .collect()
}

#[test]
fn decoded_arithmetic_matches_reference_and_native_including_flags() {
    for (mnemonic, word) in fixtures::ARITHMETIC {
        let mut cx = Context::new();
        let after = fixtures::direct(word, &mut cx);
        for (x, y) in [
            (0, 0),
            (u64::MAX, 1),
            (i64::MAX as u64, 1),
            (0x1234, 0x9567),
        ] {
            let mut env = ConcreteEnvironment::new();
            for (reg, value) in [(1, x), (2, y)] {
                env.set_register(gpr(reg, 64), BitVector::from_u64(value, 64).unwrap())
                    .unwrap();
            }
            let mut reference = ReferenceEmitter::new(&mut env, Default::default());
            let control = lift(word, &mut reference);
            let execution = reference.finish_vm(control);
            assert!(matches!(
                execution.completion,
                Ok(ReferenceCompletion::Control(_))
            ));
            let expected = native(word, x, y);
            assert!(expected.contains_key(&parent(gpr(0, 64))));
            assert_eq!(expected.len(), if mnemonic == "adds" { 7 } else { 3 });
            let model = [
                (SymbolKey::U64(1), BitVec::from_u64(Width::W64, x).unwrap()),
                (SymbolKey::U64(2), BitVec::from_u64(Width::W64, y).unwrap()),
            ];
            for (reg, bits) in expected {
                let concrete = env.register(RegisterDesc::new(reg.id, reg.bits)).unwrap();
                let result = cx.eval(&[after[&reg]], &model[..]).unwrap();
                assert_eq!(result[0].to_u64(), Some(concrete.low_u64()));
                assert_eq!(bits, concrete.low_u64());
            }
        }
    }
}

#[test]
fn indirect_branch_target_is_a_live_expression() {
    let mut cx = Context::new();
    let mut mem = memory();
    let mut state = State::new(mem.initial());
    let target = cx.fresh_symbol(Width::W64).unwrap();
    state.registers.insert(parent(gpr(1, 64)), target);
    let mut keep_going = |_: &Work| false;
    let mut b = budget(&mut keep_going);
    let mut emitter = Emitter::new(
        &mut cx,
        &mut b,
        &ARM64_MANIFEST.register_file,
        &mut mem,
        &allow,
        &state,
    )
    .unwrap();
    let control = lift(0xd61f_0020, &mut emitter); // BR X1
    let out = emitter.finish(control).unwrap();
    let edge = &out.control.edges().unwrap().successors()[0];
    assert_eq!(
        edge.destination(),
        &ControlDestination::Target(ControlTarget::Indirect(target))
    );
}

#[test]
fn flag_demand_suppresses_only_proven_dead_flags() {
    let mut cx = Context::new();
    let mut mem = memory();
    let mut state = State::new(mem.initial());
    for id in [1, 2] {
        state
            .registers
            .insert(parent(gpr(id, 64)), cx.fresh_symbol(Width::W64).unwrap());
    }
    let mut keep_going = |_: &Work| false;
    let mut b = budget(&mut keep_going);
    let mut emitter = Emitter::new(
        &mut cx,
        &mut b,
        &ARM64_MANIFEST.register_file,
        &mut mem,
        &allow,
        &state,
    )
    .unwrap();
    emitter.flags = FlagDemand::NONE;
    let control = lift(0xab02_0020, &mut emitter);
    let out = emitter.finish(control).unwrap();
    assert_eq!(out.events.len(), 1);
    assert!(matches!(out.events[0].effect, Effect::Write { reg, .. } if reg == gpr(0,64)));
}

#[test]
fn indexed_read_has_no_choice_and_observes_the_previous_instruction() {
    let mut cx = Context::new();
    let mut mem = memory();
    let mut state = State::new(mem.initial());
    let file = &ARM64_MANIFEST.register_file;
    let key = SymbolKey::U64(7);
    let index = cx.symbol(key.clone(), Width::W1).unwrap();
    let mut keep_going = |_: &Work| false;
    let mut b = budget(&mut keep_going);
    let mut first = Emitter::new(&mut cx, &mut b, file, &mut mem, &allow, &state).unwrap();
    first.begin_instruction();
    for i in [0, 1] {
        let value = first.imm(0xaaaa_aaaa_0000_1234 + u64::from(i), 64);
        first.write_reg(gpr(i, 64), value);
    }
    state = first.finish(next()).unwrap().normal_state();

    let mut second = Emitter::new(&mut cx, &mut b, file, &mut mem, &allow, &state).unwrap();
    second.begin_instruction();
    let bank = IndexedRegisterBank::new(gpr(0, 32).id, 2, 1, 32).unwrap();
    let word = second.read_indexed_register(bank, index);
    let result = second.finish(next()).unwrap();
    assert!(result.events.is_empty());
    for selected in [false, true] {
        let model = [(key.clone(), BitVec::from_bool(selected))];
        let value = cx.eval(&[word], &model[..]).unwrap();
        assert_eq!(value[0].to_u64(), Some(0x1234 + u64::from(selected)));
    }
}

#[test]
fn indexed_word_write_preserves_the_unselected_parent() {
    let mut cx = Context::new();
    let mut mem = memory();
    let mut state = State::new(mem.initial());
    let roots = [parent(gpr(0, 64)), parent(gpr(1, 64))];
    let initial = [0xaaaa_aaaa_0123_4567, 0x1122_3344_5566_7788];
    for (root, value) in roots.into_iter().zip(initial) {
        state
            .registers
            .insert(root, cx.constant_u64(Width::W64, value).unwrap());
    }
    let key = SymbolKey::U64(7);
    let index = cx.symbol(key.clone(), Width::W1).unwrap();
    let mut keep_going = |_: &Work| false;
    let mut b = budget(&mut keep_going);
    let mut e = Emitter::new(
        &mut cx,
        &mut b,
        &ARM64_MANIFEST.register_file,
        &mut mem,
        &allow,
        &state,
    )
    .unwrap();
    e.begin_instruction();
    let bank = IndexedRegisterBank::new(gpr(0, 32).id, 2, 1, 32).unwrap();
    let word = e.imm(0xface, 32);
    e.write_indexed_register(bank, index, word);
    let out = e.finish(next()).unwrap();
    let after = out.normal_state();
    let values = roots.map(|root| after.registers[&root]);
    for selector in [false, true] {
        let model = [(key.clone(), BitVec::from_bool(selector))];
        let result = cx.eval(&values, &model[..]).unwrap();
        let mut expected = initial;
        expected[usize::from(selector)] = 0xface;
        for (value, wanted) in result.iter().zip(expected) {
            assert_eq!(value.to_u64(), Some(wanted));
        }
    }
}

#[test]
fn high_byte_snapshot_merge_and_predicated_eax_write() {
    let mut cx = Context::new();
    let mut mem = memory();
    let mut state = State::new(mem.initial());
    let file = &X86_MANIFEST.register_file;
    let rax = RegisterDesc::physical(0, 0, 64);
    let root = register_view(rax, file).parent;
    let old = cx.constant_u64(Width::W64, 0xfeed_beef_9876_4321).unwrap();
    state.registers.insert(root, old);
    let cond = cx.symbol(SymbolKey::U64(7), Width::W1).unwrap();
    let mut keep_going = |_: &Work| false;
    let mut b = budget(&mut keep_going);
    let mut e = Emitter::new(&mut cx, &mut b, file, &mut mem, &allow, &state).unwrap();
    e.begin_instruction();
    let ah = RegisterDesc::new(rax.id.at_offset(8), 8);
    let read = e.reg(ah);
    let snapshot = e.snapshot(read, 8);
    let byte = e.imm(0xab, 8);
    e.write_reg(ah, byte);
    let dword = e.imm(0x5678, 32);
    e.write_reg_cond_with_policy(
        RegisterDesc::new(rax.id, 32),
        dword,
        cond,
        RegisterWritePolicy::Default,
    );
    let out = e.finish(next()).unwrap();
    let after = out.normal_state().registers[&root];
    for (flag, expected) in [(true, 0x5678), (false, 0xfeed_beef_9876_ab21)] {
        let values = cx
            .eval(
                &[snapshot, after],
                &[(SymbolKey::U64(7), BitVec::from_bool(flag))][..],
            )
            .unwrap();
        assert_eq!(values[0].to_u64(), Some(0x43));
        assert_eq!(values[1].to_u64(), Some(expected));
    }
}

const PAGE: FaultKind = FaultKind::new("page", FaultTrigger::Page, FaultClass::Fault);
const DIV: FaultKind = FaultKind::new("divide", FaultTrigger::DivByZero, FaultClass::Fault);
fn byte() -> MemoryAccessRequest {
    MemoryAccessRequest::new(AddrSpace::Data, 64, 8, 8, MemoryEndian::Little)
}

#[test]
fn guarded_faults_have_disjoint_edges_and_exact_checkpoint_visibility() {
    for transaction in [TransactionModel::Restartable, TransactionModel::Progressive] {
        let mut cx = Context::new();
        let mut mem = memory();
        let state = State::new(mem.initial());
        let access = cx.symbol(SymbolKey::U64(0), Width::W1).unwrap();
        let denied = cx.symbol(SymbolKey::U64(1), Width::W1).unwrap();
        let address = cx.constant_u64(Width::W64, 0xabcd).unwrap();
        let check = |_: &mut Context, _, addr, _: &MemoryAccessRequest| {
            assert_eq!(addr, address);
            Ok(Some(AccessFault {
                condition: denied,
                kind: PAGE,
                code: None,
            }))
        };
        let mut keep_going = |_: &Work| false;
        let mut b = budget(&mut keep_going);
        let mut e = Emitter::new(
            &mut cx,
            &mut b,
            &ARM64_MANIFEST.register_file,
            &mut mem,
            &check,
            &state,
        )
        .unwrap();
        e.begin_instruction();
        e.set_transaction_model(transaction);
        let reg = gpr(0, 64);
        let first = e.imm(1, 64);
        let second = e.imm(2, 64);
        e.write_reg(reg, first);
        e.commit_effects();
        e.write_reg(reg, second);
        let byte_value = e.imm(0x56, 8);
        e.store_cond(
            address,
            byte_value,
            access,
            byte().conventional_guarded_store(),
        );
        e.trap_if_with_error_code(denied, DIV, first);
        let out = e.finish(next()).unwrap();
        assert_eq!(out.failures.len(), 2);
        assert_eq!(out.failures[0].attempted, 4);
        assert_eq!(
            out.failures[0].committed,
            if transaction == TransactionModel::Restartable {
                2
            } else {
                3
            }
        );
        let Effect::Access { completed, .. } = out.events[3].effect else {
            panic!("missing store");
        };
        assert_eq!(out.events[3].guard, access);
        assert!(matches!(
            out.failures[0].reason,
            Failure::Fault { kind: PAGE, .. }
        ));
        assert!(
            matches!(out.failures[1].reason, Failure::Fault {kind: DIV, code: Some(x), ..} if x == first)
        );
        for index in 0..2 {
            let at_fault = out.fault_state(index).unwrap();
            let current = if transaction == TransactionModel::Restartable {
                first
            } else {
                second
            };
            assert_eq!(at_fault.registers[&parent(reg)], current);
        }
        let memory_byte = mem
            .load(&mut cx, out.normal_state().memory, address, 1)
            .unwrap();
        let roots = [
            out.normal,
            out.failures[0].guard,
            out.failures[1].guard,
            memory_byte,
            completed,
        ];
        for access in [true, false] {
            for denied in [true, false] {
                let model = [
                    (SymbolKey::U64(0), BitVec::from_bool(access)),
                    (SymbolKey::U64(1), BitVec::from_bool(denied)),
                ];
                let results = cx.eval(&roots, &model[..]).unwrap();
                assert_eq!(results[0], BitVec::from_bool(!denied));
                assert_eq!(results[1], BitVec::from_bool(access && denied));
                assert_eq!(results[2], BitVec::from_bool(!access && denied));
                assert_eq!(results[4], BitVec::from_bool(access && !denied));
                assert_eq!(
                    results[3].to_u64(),
                    Some(if access && !denied { 0x56 } else { 0 })
                );
            }
        }
    }
}

#[test]
fn suppression_read_through_and_memory_rollback() {
    let mut cx = Context::new();
    let mut mem = memory();
    let state = State::new(mem.initial());
    let mut keep_going = |_: &Work| false;
    let mut b = budget(&mut keep_going);
    let mut e = Emitter::new(
        &mut cx,
        &mut b,
        &ARM64_MANIFEST.register_file,
        &mut mem,
        &allow,
        &state,
    )
    .unwrap();
    e.begin_instruction();
    let disabled = e.imm(0, 1);
    let addr = e.imm(0x2000, 64);
    let a = e.imm(10, 8);
    let b2 = e.imm(11, 8);
    e.store(addr, a, byte());
    e.commit_effects();
    e.store_cond(addr, b2, disabled, byte().conventional_guarded_store());
    let zero = e.load_cond(addr, disabled, byte().conventional_guarded_load());
    let observed = e.load(addr, byte());
    e.store(addr, b2, byte());
    e.fault(PAGE);
    let out = e.finish(next()).unwrap();
    assert_eq!(out.events.len(), 4);
    assert_eq!(observed, a);
    assert_eq!(zero, cx.zero(Width::W8).unwrap());
    assert_eq!(out.normal, cx.zero(Width::W1).unwrap());
    let after = out.fault_state(0).unwrap();
    assert_eq!(mem.load(&mut cx, after.memory, addr, 1).unwrap(), a);
    assert_eq!(mem.load(&mut cx, state.memory, addr, 1).unwrap(), zero);
    assert_eq!(b.work.memory_ops, 3);
}

#[test]
fn choices_are_stable_only_within_the_declared_scope() {
    let mut cx = Context::new();
    let mut mem = memory();
    let mut state = State::new(mem.initial());
    let key = ChoiceKey(7);
    let instruction = ChoiceTemplate::new(
        ChoiceKind::Unspecified,
        ChoiceScope::InstructionExecution,
        Some(key),
        ChoiceDomain::Any,
    )
    .resolve(8);
    let persistent = ChoiceRequest {
        scope: ChoiceScope::ExecutionSession,
        ..instruction
    };
    let session = cx.fresh_symbol(Width::W8).unwrap();
    state
        .bindings
        .insert((persistent.scope, key), (persistent, session));
    let mut last = None;
    for _ in 0..2 {
        let mut keep_going = |_: &Work| false;
        let mut b = budget(&mut keep_going);
        let mut e = Emitter::new(
            &mut cx,
            &mut b,
            &ARM64_MANIFEST.register_file,
            &mut mem,
            &allow,
            &state,
        )
        .unwrap();
        e.predeclare_persistent_choices(&[persistent]).unwrap();
        e.begin_instruction();
        let x = e.choice(instruction);
        assert_eq!(x, e.choice(instruction));
        assert_ne!(last, Some(x));
        last = Some(x);
        assert_eq!(session, e.choice(persistent));
        let produced = ChoiceTemplate::unspecified().resolve(8);
        assert_ne!(e.choice(produced), e.choice(produced));
        let report = e.finish(next()).unwrap();
        assert_eq!(report.events.len(), 5);
    }
}

#[test]
fn unused_invalid_arithmetic_is_distinct_from_an_earlier_fault() {
    let mut cx = Context::new();
    let mut mem = memory();
    let state = State::new(mem.initial());
    let mut keep_going = |_: &Work| false;
    let mut b = budget(&mut keep_going);
    let mut e = Emitter::new(
        &mut cx,
        &mut b,
        &ARM64_MANIFEST.register_file,
        &mut mem,
        &allow,
        &state,
    )
    .unwrap();
    e.begin_instruction();
    let zero = e.imm(0, 8);
    e.binop(BinOp::UDiv, zero, zero, 8);
    e.fault(DIV);
    let out = e.finish(next()).unwrap();
    assert_eq!(out.normal, cx.zero(Width::W1).unwrap());
    assert_eq!(out.failures.len(), 1);
    assert_eq!(out.failures[0].reason, Failure::Invalid(BinOp::UDiv));
    assert!(out.fault_state(0).is_none());
}

#[test]
fn cancellation_and_errors_never_publish_the_staged_state() {
    let mut cx = Context::new();
    let mut mem = memory();
    let state = State::new(mem.initial());
    for expected in [
        Stop::MissingDefinition,
        Stop::Unsupported,
        Stop::Cancelled,
        Stop::Steps,
        Stop::Memory,
        Stop::Unresolved,
        Stop::Expressions,
    ] {
        let mut cancel = |work: &Work| expected == Stop::Cancelled && work.steps == 2;
        let mut b = budget(&mut cancel);
        if expected == Stop::Expressions {
            cx.set_max_nodes(cx.len() as u32);
        }
        if expected == Stop::Steps {
            b.limits.steps = 2;
        }
        if expected == Stop::Memory {
            b.limits.memory_ops = 0;
        }
        let mut e = Emitter::new(
            &mut cx,
            &mut b,
            &ARM64_MANIFEST.register_file,
            &mut mem,
            &allow,
            &state,
        )
        .unwrap();
        assert!(e.preflight_atomic_contract().is_err());
        assert!(e.preflight_fence_contract().is_err());
        e.begin_instruction();
        let addr = e.imm(0, 64);
        e.write_reg(gpr(0, 64), addr);
        if expected == Stop::MissingDefinition {
            e.reg(gpr(2, 64));
        }
        let control = match expected {
            Stop::Unresolved => Ok(SemanticControl::unresolved_return(
                UnresolvedControlTarget::new(UnresolvedControlReason::MissingTargetValue),
                SemanticFidelity::exact(ObservableFacets::ALL, DeterminismClass::Deterministic),
            )
            .unwrap()),
            Stop::Cancelled => next(),
            _ => {
                if expected == Stop::Expressions {
                    e.temp(64);
                }
                e.load(addr, byte());
                // A second failure cannot mask the original typed stop.
                e.intrinsic_value("unsupported", &[], 8);
                next()
            }
        };
        assert_eq!(e.finish(control).unwrap_err(), expected);
        assert!(state.registers.is_empty());
    }
}

#[test]
fn widening_multiply_and_zero_register_have_architectural_widths() {
    let mut cx = Context::new();
    let mut mem = memory();
    let state = State::new(mem.initial());
    let mut keep_going = |_: &Work| false;
    let mut b = budget(&mut keep_going);
    let mut e = Emitter::new(
        &mut cx,
        &mut b,
        &ARM64_MANIFEST.register_file,
        &mut mem,
        &allow,
        &state,
    )
    .unwrap();
    e.begin_instruction();
    let a = e.imm(255, 8);
    let product = e.binop(BinOp::MulWideU, a, a, 8);
    let wzr = gpr(architectura::arm64::regmap::XZR, 32);
    let word = e.imm(42, 32);
    e.write_reg(wzr, word);
    let zero = e.reg(wzr);
    let result = e.finish(next()).unwrap();
    assert!(result.events.is_empty());
    assert_eq!(product, cx.constant_u64(Width::W16, 65025).unwrap());
    assert_eq!(zero, cx.zero(Width::W32).unwrap());
}

fn x86_lift<E: IrEmitter>(
    bytes: &[u8],
    emitter: &mut E,
) -> Result<SemanticControl<E::Value>, LiftError> {
    use architectura::x86::{self, decode, LONG64, X86_SEMANTICS};
    let context = DecodeContext::for_manifest(
        &X86_MANIFEST,
        LONG64,
        EnabledFeatures::empty(),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .unwrap();
    let insn = decode::IcedX86Decoder
        .decode(bytes, 0x1000, &context)
        .unwrap()
        .instruction;
    let entry = lookup(
        X86_SEMANTICS,
        decode::sem_index(insn.instruction()).unwrap(),
    )
    .unwrap();
    let mut ctx = LiftCtx {
        emitter,
        arch: &X86_MANIFEST,
        mode: LONG64,
        profile: x86::profile_of(LONG64).unwrap(),
        insn_va: insn.address(),
        next_va: insn.next_address(),
        image: None,
        binary_mode: BinaryMode::Image,
        arch_state: &mut NoState,
    };
    x86::lift(&mut ctx, &insn, entry)
}

#[test]
fn decoded_x86_store_and_reload_match_concrete_bytes() {
    let mut cx = Context::new();
    let mut mem = memory();
    let mut state = State::new(mem.initial());
    let mut env = ConcreteEnvironment::new();
    let file = &X86_MANIFEST.register_file;
    let root = |reg| register_view(reg, file).parent;
    let rax = RegisterDesc::physical(0, 0, 64);
    let rcx = RegisterDesc::physical(1, 0, 64);
    let rdx = RegisterDesc::physical(2, 0, 64);
    for (reg, value) in [(rax, 0x1234_5678_90ab_cdef), (rcx, 0x2000)] {
        env.set_register(reg, BitVector::from_u64(value, 64).unwrap())
            .unwrap();
        state
            .registers
            .insert(root(reg), cx.constant_u64(Width::W64, value).unwrap());
    }
    // MOV [RCX], RAX followed by MOV RDX, [RCX].
    for bytes in [[0x48, 0x89, 0x01], [0x48, 0x8b, 0x11]] {
        let mut keep_going = |_: &Work| false;
        let mut b = budget(&mut keep_going);
        let mut e = Emitter::new(&mut cx, &mut b, file, &mut mem, &allow, &state).unwrap();
        let control = x86_lift(&bytes, &mut e);
        let result = e.finish(control).unwrap();
        assert!(result.failures.is_empty());
        state = result.normal_state();
        let mut reference = ReferenceEmitter::new(&mut env, Default::default());
        let control = x86_lift(&bytes, &mut reference);
        let result = reference.finish_vm(control);
        assert!(matches!(
            result.completion,
            Ok(ReferenceCompletion::Control(_))
        ));
    }
    for i in 0..8 {
        let addr = cx.constant_u64(Width::W64, 0x2000 + i).unwrap();
        let byte = mem.load(&mut cx, state.memory, addr, 1).unwrap();
        let concrete = env
            .memory_byte(
                AddrSpace::Data,
                &BitVector::from_u64(0x2000 + i, 64).unwrap(),
            )
            .unwrap();
        assert_eq!(byte, cx.constant_u64(Width::W8, concrete.into()).unwrap());
    }
    assert_eq!(
        state.registers[&root(rdx)],
        cx.constant_u64(Width::W64, env.register(rdx).unwrap().low_u64())
            .unwrap()
    );
}

#[test]
fn decoded_division_preserves_machine_choices_and_faults_before_writeback() {
    let mut cx = Context::new();
    let mut mem = memory();
    let mut state = State::new(mem.initial());
    let file = &X86_MANIFEST.register_file;
    let root = |id| register_view(RegisterDesc::physical(id, 0, 64), file).parent;
    let divisor = cx.symbol(SymbolKey::U64(0), Width::W64).unwrap();
    let dividend = cx.constant_u64(Width::W64, 73).unwrap();
    let zero = cx.zero(Width::W64).unwrap();
    state
        .registers
        .extend([(root(0), dividend), (root(1), divisor), (root(2), zero)]);
    // DIV_PRESERVES_STATUS and DIV_ZEN_STATUS in the x86 semantics.
    for (key, selected) in [(8714, 1), (8724, 0)] {
        let key = ChoiceKey(key);
        let scope = ChoiceScope::MachineProfile;
        let request = ChoiceTemplate::new(
            ChoiceKind::ImplementationDefined,
            scope,
            Some(key),
            ChoiceDomain::Any,
        )
        .resolve(1);
        state.bindings.insert(
            (scope, key),
            (request, cx.constant_u64(Width::W1, selected).unwrap()),
        );
    }
    let mut keep_going = |_: &Work| false;
    let mut b = budget(&mut keep_going);
    let mut e = Emitter::new(&mut cx, &mut b, file, &mut mem, &allow, &state).unwrap();
    let control = x86_lift(&[0x48, 0xf7, 0xf1], &mut e); // DIV RCX
    let out = e.finish(control).unwrap();
    let after = out.normal_state();
    let mut roots = vec![
        out.normal,
        after.registers[&root(0)],
        after.registers[&root(2)],
    ];
    roots.extend(out.failures.iter().map(|exit| exit.guard));
    for d in [0, 1, 7, 128, u64::MAX] {
        let values = cx
            .eval(
                &roots,
                &[(SymbolKey::U64(0), BitVec::from_u64(Width::W64, d).unwrap())][..],
            )
            .unwrap();
        assert_eq!(values[0], BitVec::from_bool(d != 0));
        let reached = values[3..]
            .iter()
            .enumerate()
            .filter(|(_, v)| !v.is_zero())
            .map(|(i, _)| i)
            .collect::<Vec<_>>();
        if d == 0 {
            assert_eq!(reached.len(), 1);
            let index = reached[0];
            assert!(
                matches!(out.failures[index].reason,Failure::Fault{kind,..} if kind.name=="#DE")
            );
            assert_eq!(out.fault_state(index).unwrap().registers, state.registers);
        } else {
            assert!(reached.is_empty());
            assert_eq!(values[1].to_u64(), 73u64.checked_div(d));
            assert_eq!(values[2].to_u64(), 73u64.checked_rem(d));
        }
    }
}

#[test]
fn terminal_trap_retains_payload_and_completed_registers() {
    let mut cx = Context::new();
    let mut mem = memory();
    let state = State::new(mem.initial());
    let mut keep_going = |_: &Work| false;
    let mut b = budget(&mut keep_going);
    let mut e = Emitter::new(
        &mut cx,
        &mut b,
        &ARM64_MANIFEST.register_file,
        &mut mem,
        &allow,
        &state,
    )
    .unwrap();
    e.begin_instruction();
    let value = e.imm(99, 64);
    e.write_reg(gpr(0, 64), value);
    let kind = FaultKind::software("break");
    let payload = TrapPayload::Immediate(
        TrapImmediate::try_new(
            TrapImmediateRole::ExceptionImmediate,
            7,
            16,
            TrapImmediateSource::EncodedOperand(0),
        )
        .unwrap(),
    );
    let control = SemanticControl::trap(
        ControlTrap::new(kind, payload),
        SemanticFidelity::exact(ObservableFacets::ALL, DeterminismClass::Deterministic),
    )
    .unwrap();
    let out = e.finish(Ok(control)).unwrap();
    assert_eq!(out.normal, cx.zero(Width::W1).unwrap());
    assert_eq!(out.failures.len(), 1);
    assert_eq!(
        out.failures[0].reason,
        Failure::Fault {
            kind,
            code: None,
            payload
        }
    );
    assert_eq!(
        out.fault_state(0).unwrap().registers[&parent(gpr(0, 64))],
        value
    );
}

#[cfg(feature = "typed-pcode")]
#[test]
fn raw_pcode_and_direct_symbolic_outputs_agree_for_all_arithmetic_inputs() {
    use architectura::pcode::{Language, PcodeEmitter};
    use foreign_ir::{
        solve,
        typed_pcode::{self, Bytes, Transfer},
    };

    let layout = Language::AARCH64_LE;
    for (name, word) in fixtures::ARITHMETIC {
        let mut cx = Context::new();
        cx.set_max_nodes(4096);
        let mut mem = memory();
        let initial = mem.initial();
        let mut keep_going = |_: &Work| false;
        let mut b = budget(&mut keep_going);
        b.limits.expressions = 4096;
        let mut bytes = Bytes::default();
        for index in [1, 2] {
            let input = cx.symbol(SymbolKey::U64(index.into()), Width::W64).unwrap();
            let reg = layout.register(gpr(index, 64)).unwrap();
            bytes.write(&mut cx, reg.offset, input).unwrap();
        }
        let direct = fixtures::direct(word, &mut cx);
        let mut exporter = PcodeEmitter::new(layout);
        let control = lift(word, &mut exporter).unwrap();
        let batch = exporter.finish(0x1000, 4, control).unwrap();
        let exits =
            typed_pcode::execute(&batch, bytes, &mut mem, initial, &mut cx, &mut b).unwrap();
        assert_eq!(exits.len(), 1);
        let exit = &exits[0];
        assert_eq!(exit.guard, cx.one(Width::W1).unwrap());
        assert_eq!(exit.transfer, Transfer::Fallthrough);
        assert_eq!(exit.next, cx.constant_u64(Width::W64, 0x1004).unwrap());
        assert_eq!(exit.memory, initial);
        assert!(exit.accesses.is_empty());
        let mut mismatch = cx.zero(Width::W1).unwrap();
        for (reg, expected) in direct {
            let loc = layout
                .register(RegisterDesc::new(reg.id, reg.bits))
                .unwrap();
            let actual = exit
                .registers
                .read(&mut cx, loc.offset, loc.size_bytes)
                .unwrap();
            // Compare the entire canonical flag byte, including the upper bits.
            let expected = cx.zext(expected, cx.width(actual).unwrap()).unwrap();
            let changed = cx.ne(actual, expected).unwrap();
            mismatch = cx.or(mismatch, changed).unwrap();
        }
        assert!(
            solve(&mut cx, mismatch, &mut b).unwrap().is_none(),
            "{name}"
        );
    }
}

#[test]
fn terminal_values_belong_to_the_job_and_lift_limits_keep_their_identity() {
    let mut other = Context::new();
    let alien = other.one(Width::W64).unwrap();
    let pred = other.bool(true).unwrap();
    let mut cx = Context::new();
    let mut mem = memory();
    let state = State::new(mem.initial());
    let fidelity = SemanticFidelity::exact(ObservableFacets::ALL, DeterminismClass::Deterministic);
    let preserve = DecodeTransitionIntent::Preserve;
    let now = ControlSchedule::InstructionBoundary;
    let direct = ControlTarget::Direct(0x1004);
    let limit = LimitExceeded::new(ResourceKind::ProgramOps, 15, 16);
    for (outcome, expected) in [
        (
            Err(LiftError::ResourceExhaustion(limit)),
            Stop::LiftLimit(limit),
        ),
        (
            Ok(
                SemanticControl::jump(ControlTarget::Indirect(alien), preserve, now, fidelity)
                    .unwrap(),
            ),
            Stop::Backend,
        ),
        (
            Ok(SemanticControl::branch(
                pred,
                direct.clone(),
                preserve,
                ControlTarget::NextInstruction,
                preserve,
                ControlDelayPlan::None,
                fidelity,
            )
            .unwrap()),
            Stop::Backend,
        ),
        (
            Ok(SemanticControl::call_target(
                direct.clone(),
                preserve,
                None,
                ControlLink::new(
                    ControlLinkValue::Computed(alien),
                    LinkTiming::BeforeTransfer,
                ),
                now,
                fidelity,
            )
            .unwrap()),
            Stop::Backend,
        ),
        (
            Ok(SemanticControl::call_target(
                direct,
                preserve,
                Some((ControlTarget::Indirect(alien), preserve, fidelity)),
                ControlLink::new(
                    ControlLinkValue::NextInstruction,
                    LinkTiming::BeforeTransfer,
                ),
                now,
                fidelity,
            )
            .unwrap()),
            Stop::Backend,
        ),
    ] {
        let mut poll = |_: &Work| false;
        let mut b = budget(&mut poll);
        let mut e = Emitter::new(
            &mut cx,
            &mut b,
            &ARM64_MANIFEST.register_file,
            &mut mem,
            &allow,
            &state,
        )
        .unwrap();
        e.begin_instruction();
        e.imm(42, 64);
        assert_eq!(e.finish(outcome).unwrap_err(), expected);
        assert_eq!(b.work.expressions, cx.len());
    }
}

#[test]
fn initialization_charges_even_an_exhausted_arena() {
    let mut cx = Context::new();
    cx.set_max_nodes(1);
    let mut mem = memory();
    let state = State::new(mem.initial());
    let mut poll = |_: &Work| false;
    let mut b = budget(&mut poll);
    let error = Emitter::new(
        &mut cx,
        &mut b,
        &ARM64_MANIFEST.register_file,
        &mut mem,
        &allow,
        &state,
    )
    .err();
    assert_eq!(error, Some(Stop::Expressions));
    assert_eq!(b.work.expressions, cx.len());
}
