//! What the authored semantics do, executed concretely through `archsem-ref`.
//!
//! Arithmetic is checked against `tests/data/arithmetic.txt`, generated with
//! Python's unbounded integers by `tools/gen_vectors.py`; everything else is
//! checked against the Yellow Paper case by case.

mod support;

use std::collections::BTreeSet;

use architectura::evm::route::all_routes;
use architectura::evm::{
    program_for, EvmCode, EvmFork, EvmFunction, EvmInsn, Route, EVM_CALLER, EVM_MSIZE,
    EVM_RETURNDATASIZE,
};
use support::{step, word, word_from_hex, word_to_hex, Env, Step, Word};

fn function(bytes: &[u8]) -> EvmFunction {
    EvmFunction::normalize(&EvmCode::parse(bytes, EvmFork::default()).expect("code"))
}

fn at(function: &EvmFunction, address: u64) -> &EvmInsn {
    function
        .instruction_at(address)
        .unwrap_or_else(|| panic!("no instruction at {address}"))
}

/// Runs the instruction at 0 of `bytes` on `stack` (top last).
fn run(bytes: &[u8], stack: &[Word]) -> (Step, Env) {
    let function = function(bytes);
    let mut env = Env::new(7);
    env.set_stack(stack);
    let step = step(&mut env, at(&function, 0));
    (step, env)
}

fn fault(name: &str) -> Step {
    Step::Fault(name.to_owned())
}

#[test]
fn every_route_has_a_program_and_every_program_a_route() {
    let routes: BTreeSet<String> = all_routes().iter().map(Route::to_string).collect();
    for route in &routes {
        assert!(program_for(route).is_some(), "no program for route {route}");
    }
    let root = env!("CARGO_MANIFEST_DIR");
    for file in ["scalar", "core", "external"] {
        let source = std::fs::read_to_string(format!("{root}/semantics/evm/{file}.asem"))
            .expect("semantics source");
        for line in source.lines().filter(|line| line.starts_with("program ")) {
            let route = line.split('"').nth(1).expect("program line names a route");
            assert!(
                routes.contains(route),
                "{file}.asem: {route} is not a Route"
            );
        }
    }
}

fn opcode(name: &str) -> u8 {
    match name {
        "ADD" => 0x01,
        "MUL" => 0x02,
        "SUB" => 0x03,
        "DIV" => 0x04,
        "SDIV" => 0x05,
        "MOD" => 0x06,
        "SMOD" => 0x07,
        "ADDMOD" => 0x08,
        "MULMOD" => 0x09,
        "EXP" => 0x0a,
        "SIGNEXTEND" => 0x0b,
        "LT" => 0x10,
        "GT" => 0x11,
        "SLT" => 0x12,
        "SGT" => 0x13,
        "EQ" => 0x14,
        "ISZERO" => 0x15,
        "AND" => 0x16,
        "OR" => 0x17,
        "XOR" => 0x18,
        "NOT" => 0x19,
        "BYTE" => 0x1a,
        "SHL" => 0x1b,
        "SHR" => 0x1c,
        "SAR" => 0x1d,
        "CLZ" => 0x1e,
        other => panic!("no opcode for {other}"),
    }
}

#[test]
fn arithmetic_matches_an_unbounded_integer_oracle() {
    let vectors = include_str!("data/arithmetic.txt");
    let mut checked = 0;
    let mut functions = std::collections::HashMap::new();
    for line in vectors.lines().filter(|line| !line.starts_with('#')) {
        let (left, expected) = line.split_once(" -> ").expect("vector line");
        let mut fields = left.split(' ');
        let name = fields.next().expect("opcode name");
        // Operands are listed top of stack first.
        let mut stack: Vec<Word> = fields.map(word_from_hex).collect();
        stack.reverse();
        let function = functions
            .entry(name)
            .or_insert_with(|| function(&[opcode(name)]));
        let mut env = Env::new(1);
        env.set_stack(&stack);
        let outcome = step(&mut env, at(function, 0));
        assert_eq!(outcome, Step::Next(1), "{line}");
        let result = env.stack();
        assert_eq!(result.len(), 1, "{line}: stack {result:?}");
        assert_eq!(word_to_hex(&result[0]), expected, "{line}");
        checked += 1;
    }
    assert!(checked > 3000, "only {checked} vectors");
}

#[test]
fn the_stack_bounds_fault_before_anything_is_read() {
    // ADD needs two words.
    assert_eq!(run(&[0x01], &[word(1)]).0, fault("evm.stack_underflow"));
    // POP on an empty stack.
    assert_eq!(run(&[0x50], &[]).0, fault("evm.stack_underflow"));
    // DUP16 needs sixteen, SWAP16 seventeen.
    assert_eq!(run(&[0x8f], &[word(0); 15]).0, fault("evm.stack_underflow"));
    assert_eq!(run(&[0x8f], &[word(0); 16]).0, Step::Next(1));
    assert_eq!(run(&[0x9f], &[word(0); 16]).0, fault("evm.stack_underflow"));
    // PUSH1 on a full stack overflows; on 1023 words it fits.
    assert_eq!(
        run(&[0x60, 1], &vec![word(0); 1024]).0,
        fault("evm.stack_overflow")
    );
    assert_eq!(run(&[0x60, 1], &vec![word(0); 1023]).0, Step::Next(2));
    // DUP1 on a full stack overflows too.
    assert_eq!(
        run(&[0x80], &vec![word(0); 1024]).0,
        fault("evm.stack_overflow")
    );
}

#[test]
fn stack_shuffles_move_the_right_words() {
    let words = [word(1), word(2), word(3), word(4)];
    let (outcome, env) = run(&[0x82], &words); // DUP3
    assert_eq!(outcome, Step::Next(1));
    assert_eq!(env.stack(), [word(1), word(2), word(3), word(4), word(2)]);
    let (_, env) = run(&[0x92], &words); // SWAP3
    assert_eq!(env.stack(), [word(4), word(2), word(3), word(1)]);
    let (_, env) = run(&[0x50], &words); // POP
    assert_eq!(env.stack(), [word(1), word(2), word(3)]);
}

#[test]
fn pair_routes_check_depth_before_access_and_commit_in_stack_order() {
    use architectura::reference::{ExecutionEvent, ReferenceCompletion};

    #[derive(Debug, PartialEq, Eq)]
    enum Effect {
        Read(u64),
        Write(u64),
        SetHeight(u64),
    }
    use Effect::*;

    let words = [word(3), word(7)];
    for opcode in [0x01, 0x03, 0x04, 0x90] {
        let code = function(&[opcode]);
        let insn = at(&code, 0);
        for depth in [1, 2] {
            let mut env = Env::new(7);
            env.set_stack(&words[..depth]);
            let execution = support::execute(&mut env, insn);
            let effects: Vec<_> = execution
                .outcome
                .events
                .iter()
                .filter_map(|event| match event {
                    ExecutionEvent::RegisterRead { .. } => None,
                    ExecutionEvent::MemoryLoad { address, .. } => Some(Read(address.low_u64())),
                    ExecutionEvent::MemoryStore(store) => Some(Write(store.address.low_u64())),
                    ExecutionEvent::RegisterWrite(write)
                        if write.register == architectura::evm::EVM_SP =>
                    {
                        Some(SetHeight(write.value.low_u64()))
                    }
                    other => panic!("unexpected stack effect: {other:?}"),
                })
                .collect();
            if depth == 1 {
                assert!(matches!(execution.completion,
                    Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind.name == "evm.stack_underflow"));
                assert!(effects.is_empty(), "{opcode:#x}: {effects:?}");
            } else {
                assert!(matches!(
                    execution.completion,
                    Ok(ReferenceCompletion::Control(_))
                ));
                let expected = if opcode == 0x90 {
                    // SWAP1 snapshots both words, then exchanges them without moving SP.
                    [Read(32), Read(0), Write(32), Write(0)]
                } else {
                    [Read(32), Read(0), Write(0), SetHeight(1)]
                };
                assert_eq!(effects, expected, "{opcode:#x}");
            }
        }
    }
}

#[test]
fn pushes_read_their_immediate_big_endian_and_a_truncated_push_is_zero_padded() {
    let (_, env) = run(&[0x61, 0x12, 0x34], &[]); // PUSH2 0x1234
    assert_eq!(env.stack(), [word(0x1234)]);
    let (_, env) = run(&[0x5f], &[word(9)]); // PUSH0
    assert_eq!(env.stack(), [word(9), word(0)]);
    // PUSH4 with two bytes left: 0xabcd0000.
    let (outcome, env) = run(&[0x63, 0xab, 0xcd], &[]);
    assert_eq!(env.stack(), [word(0xabcd_0000)]);
    // Execution continues past the end of the code, where it stops.
    assert_eq!(outcome, Step::Next(3));
    let mut push32 = vec![0x7f];
    push32.extend(1..=32);
    let (_, env) = run(&push32, &[]);
    assert_eq!(
        word_to_hex(&env.stack()[0]),
        "102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f20"
    );
}

#[test]
fn pc_and_codesize_are_what_the_decoder_knows() {
    // JUMPDEST; PC; CODESIZE
    let function = function(&[0x5b, 0x58, 0x38]);
    let mut env = Env::new(0);
    assert_eq!(step(&mut env, at(&function, 1)), Step::Next(2));
    assert_eq!(step(&mut env, at(&function, 2)), Step::Next(3));
    assert_eq!(env.stack(), [word(1), word(3)]);
}

#[test]
fn memory_is_big_endian_and_msize_grows_by_words() {
    // PUSH2 0xbeef; PUSH1 0x21; MSTORE; PUSH1 0x21; MLOAD; MSIZE
    let function = function(&[0x61, 0xbe, 0xef, 0x60, 0x21, 0x52, 0x60, 0x21, 0x51, 0x59]);
    let mut env = Env::new(0);
    let mut pc = 0;
    while pc < 10 {
        match step(&mut env, at(&function, pc)) {
            Step::Next(next) => pc = next,
            other => panic!("{other:?} at {pc}"),
        }
    }
    // The word lands at 0x21..0x41: its last two bytes are 0xbeef.
    assert_eq!(env.memory(0x3f, 2), [0xbe, 0xef]);
    assert_eq!(env.memory(0x21, 30), [0; 30]);
    // MSIZE covers 0x41 rounded up to a word.
    assert_eq!(env.stack(), [word(0xbeef), word(0x60)]);
    assert_eq!(env.reg(EVM_MSIZE), 0x60);

    // MSTORE8 writes the low byte only and grows memory to one word.
    let (_, env) = run(&[0x53], &[word(0x1234), word(5)]);
    assert_eq!(env.memory(4, 3), [0, 0x34, 0]);
    assert_eq!(env.reg(EVM_MSIZE), 0x20);
}

#[test]
fn memory_stack_contracts_commit_only_after_success() {
    use architectura::reference::{ExecutionEvent, ReferenceCompletion};

    use architectura::evm::{MEMORY_SPACE, STACK_SPACE};
    #[derive(Debug, PartialEq, Eq)]
    enum Access {
        Read(architectura_core::AddrSpace, u16),
        Write(architectura_core::AddrSpace, u16),
        Msize,
        Height,
    }
    use Access::*;
    for (opcode, pops) in [(0x51, 1), (0x52, 2), (0x53, 2)] {
        let code = function(&[opcode]);
        for (height, offset, expected_fault) in [
            (pops - 1, 0, Some("evm.stack_underflow")),
            (pops, 1 << 42, Some("evm.out_of_gas")),
            (pops, 0x21, None),
        ] {
            let mut words = vec![word(7); height];
            if let Some(top) = words.last_mut() {
                *top = word(offset);
            }
            let mut env = Env::new(0);
            env.set_stack(&words);
            let execution = support::execute(&mut env, at(&code, 0));
            let observed_fault = match &execution.completion {
                Ok(ReferenceCompletion::ArchitecturalExit(exit)) => Some(exit.kind.name),
                Ok(ReferenceCompletion::Control(_)) => None,
                other => panic!("unexpected completion: {other:?}"),
            };
            assert_eq!(observed_fault, expected_fault);
            let mut accesses = Vec::new();
            for event in &execution.outcome.events {
                match event {
                    ExecutionEvent::MemoryLoad { request, .. } => {
                        accesses.push(Read(request.address_space, request.data_width_bits))
                    }
                    ExecutionEvent::MemoryStore(w) => {
                        accesses.push(Write(w.request.address_space, w.request.data_width_bits))
                    }
                    ExecutionEvent::RegisterWrite(w) if w.register == EVM_MSIZE => {
                        accesses.push(Msize)
                    }
                    ExecutionEvent::RegisterWrite(w) if w.register == architectura::evm::EVM_SP => {
                        accesses.push(Height)
                    }
                    ExecutionEvent::RegisterRead { .. } => (),
                    other => panic!("unexpected event: {other:?}"),
                }
            }
            let mut expected = Vec::new();
            if height >= pops {
                expected.extend((0..pops).map(|_| Read(STACK_SPACE, 256)));
            }
            if expected_fault.is_none() {
                expected.push(Msize);
                if opcode == 0x51 {
                    expected.extend([Read(MEMORY_SPACE, 256), Write(STACK_SPACE, 256)]);
                } else {
                    expected.extend([
                        Write(MEMORY_SPACE, if opcode == 0x53 { 8 } else { 256 }),
                        Height,
                    ]);
                }
            }
            assert_eq!(accesses, expected, "opcode {opcode:#x}");
        }
    }
}

#[test]
fn unaffordable_memory_is_out_of_gas_but_empty_ranges_are_free() {
    let far = word(1 << 42);
    assert_eq!(run(&[0x51], &[far]).0, fault("evm.out_of_gas")); // MLOAD
    assert_eq!(run(&[0x52], &[word(1), far]).0, fault("evm.out_of_gas")); // MSTORE
    assert_eq!(
        run(
            &[0x51],
            &[word_from_hex("1000000000000000000000000000000000")]
        )
        .0,
        fault("evm.out_of_gas")
    );
    // RETURN(offset = 2^200, length = 0) touches no memory and halts.
    let (outcome, env) = run(
        &[0xf3],
        &[word(0), word_from_hex(&format!("1{}", "0".repeat(50)))],
    );
    assert_eq!(outcome, Step::Halt);
    assert_eq!(env.reg(EVM_MSIZE), 0);
    // RETURN(0, 2^42) is unaffordable.
    assert_eq!(run(&[0xf3], &[far, word(0)]).0, fault("evm.out_of_gas"));
}

#[test]
fn halts_stop_revert_and_invalid_end_the_call() {
    assert_eq!(run(&[0x00], &[]).0, Step::Halt);
    assert_eq!(run(&[0xf3], &[word(0), word(0)]).0, Step::Halt);
    assert_eq!(run(&[0xfd], &[word(0), word(0)]).0, fault("evm.revert"));
    assert_eq!(run(&[0xfe], &[]).0, fault("evm.invalid_instruction"));
    // An undefined byte, and PUSH0 before Shanghai.
    assert_eq!(run(&[0x0c], &[]).0, fault("evm.invalid_instruction"));
    let pre_shanghai =
        EvmFunction::normalize(&EvmCode::parse(&[0x5f], EvmFork::Paris).expect("code"));
    assert_eq!(
        step(&mut Env::new(0), at(&pre_shanghai, 0)),
        fault("evm.invalid_instruction")
    );
    // Code starting with 0xEF00 is legacy code whose first byte is undefined.
    assert_eq!(
        run(&[0xef, 0x00, 0x00], &[]).0,
        fault("evm.invalid_instruction")
    );
}

#[test]
fn jumps_dispatch_over_their_resolved_targets_and_nothing_else() {
    // PUSH1 1 (condition); PUSH1 6 (destination); JUMPI; STOP;
    // 6: JUMPDEST; PUSH1 0; JUMP; STOP; 0xb: JUMPDEST
    let bytes = [
        0x60, 0x01, 0x60, 0x06, 0x57, 0x00, 0x5b, 0x60, 0x00, 0x56, 0x00, 0x5b,
    ];
    let function = function(&bytes);
    let jumpi = at(&function, 4);
    assert_eq!(jumpi.route(), Route::JumpI { cases: 1 });
    // Condition nonzero, destination the resolved JUMPDEST.
    let mut env = Env::new(0);
    env.set_stack(&[word(1), word(6)]);
    assert_eq!(step(&mut env, jumpi), Step::Next(6));
    assert_eq!(env.sp(), 0);
    // Condition zero: fall through, whatever the destination.
    let mut env = Env::new(0);
    env.set_stack(&[word(0), word(0x999)]);
    assert_eq!(step(&mut env, jumpi), Step::Next(5));
    // A destination outside the resolved set goes to BAD_JUMP, which traps.
    let mut env = Env::new(0);
    env.set_stack(&[word(1), word(5)]);
    let bad = function.bad_jump_address();
    assert_eq!(step(&mut env, jumpi), Step::Next(bad));
    assert_eq!(
        step(&mut env, at(&function, bad)),
        fault("evm.bad_jump_destination")
    );
    // `PUSH1 0; JUMP`: 0 is not a JUMPDEST, so the jump has no target at all.
    let jump = at(&function, 9);
    assert_eq!(jump.route(), Route::Jump { cases: 0 });
    let mut env = Env::new(0);
    env.set_stack(&[word(0)]);
    assert_eq!(step(&mut env, jump), Step::Next(bad));
    // A destination whose high bits are set is not the JUMPDEST its low
    // bits name.
    let mut env = Env::new(0);
    env.set_stack(&[word(1), [6, 0, 0, 1]]);
    assert_eq!(step(&mut env, jumpi), Step::Next(bad));
}

#[test]
fn a_jump_with_more_targets_than_one_route_holds_chains() {
    // A computed destination (CALLDATALOAD) may be any of 100 JUMPDESTs.
    let mut bytes = vec![0x5f, 0x35, 0x56]; // PUSH0; CALLDATALOAD; JUMP
    let first = bytes.len() as u64;
    bytes.extend(std::iter::repeat_n(0x5b, 100)); // JUMPDEST x 100
    let function = function(&bytes);
    let jump = at(&function, 2);
    assert_eq!(jump.route(), Route::Jump { cases: 64 });
    assert!(!function.jump_targets()[&2].resolved);
    for target in [first, first + 63, first + 64, first + 99] {
        let mut env = Env::new(0);
        env.set_stack(&[word(target)]);
        let mut pc = 2;
        let mut hops = 0;
        loop {
            match step(&mut env, at(&function, pc)) {
                Step::Next(next) if next >= function.code_len() as u64 => {
                    assert!(
                        next != function.bad_jump_address(),
                        "{target} fell to BAD_JUMP"
                    );
                    pc = next;
                    hops += 1;
                }
                Step::Next(next) => {
                    assert_eq!(next, target);
                    break;
                }
                other => panic!("{other:?}"),
            }
        }
        assert_eq!(hops, usize::from(target >= first + 64), "{target}");
    }
    let mut env = Env::new(0);
    env.set_stack(&[word(1)]);
    assert_eq!(
        step(&mut env, jump),
        Step::Next(function.code_len() as u64 + 2)
    );
    let chained = at(&function, function.code_len() as u64 + 2);
    assert_eq!(chained.route(), Route::JumpMore { cases: 36 });
    assert_eq!(
        step(&mut env, chained),
        Step::Next(function.bad_jump_address())
    );
}

#[test]
fn context_registers_and_opaques_feed_the_stack() {
    let reads = function(&[0x33, 0x35, 0x54]); // CALLER; CALLDATALOAD; SLOAD
    let mut env = Env::new(3);
    env.set_reg_word(EVM_CALLER, &word_from_hex(&"ab".repeat(20)));
    assert_eq!(step(&mut env, at(&reads, 0)), Step::Next(1));
    assert_eq!(word_to_hex(&env.stack()[0]), "ab".repeat(20));
    // CALLDATALOAD reads call data through its opaque.
    env.set_stack(&[word(4)]);
    assert_eq!(step(&mut env, at(&reads, 1)), Step::Next(2));
    assert_eq!(env.opaques, ["evm.calldataload"]);
    // SSTORE then SLOAD of the same key round-trips.
    let store = function(&[0x55]);
    let mut env = Env::new(3);
    env.set_stack(&[word(0x77), word(5)]);
    assert_eq!(step(&mut env, at(&store, 0)), Step::Next(1));
    env.set_stack(&[word(5)]);
    assert_eq!(step(&mut env, at(&reads, 2)), Step::Next(3));
    assert_eq!(env.stack(), [word(0x77)]);
}

#[test]
fn calls_write_the_return_data_size_and_returndatacopy_checks_it() {
    // CALL with every word zero: succeeds in the test world, no data back.
    let (outcome, env) = run(&[0xf1], &[word(0); 7]);
    assert_eq!(outcome, Step::Next(1));
    assert_eq!(env.stack(), [word(1)]);
    assert_eq!(env.reg(EVM_RETURNDATASIZE), 0);
    // RETURNDATACOPY(dest 0, offset 0, length 1) with no return data faults.
    assert_eq!(
        run(&[0x3e], &[word(1), word(0), word(0)]).0,
        fault("evm.returndata_out_of_bounds")
    );
    // Length 0 at offset 0 is in bounds; at offset 1 it is not (EIP-211).
    assert_eq!(run(&[0x3e], &[word(0), word(0), word(0)]).0, Step::Next(1));
    assert_eq!(
        run(&[0x3e], &[word(0), word(1), word(0)]).0,
        fault("evm.returndata_out_of_bounds")
    );
    let mut env = Env::new(0);
    env.set_reg(EVM_RETURNDATASIZE, 8);
    env.set_stack(&[word(4), word(4), word(0)]);
    assert_eq!(step(&mut env, at(&function(&[0x3e]), 0)), Step::Next(1));
    // An offset + length that wraps 2^256 is out of bounds, not in them.
    let mut env = Env::new(0);
    env.set_reg(EVM_RETURNDATASIZE, 8);
    env.set_stack(&[word(2), [u64::MAX; 4], word(0)]);
    assert_eq!(
        step(&mut env, at(&function(&[0x3e]), 0)),
        fault("evm.returndata_out_of_bounds")
    );
}
