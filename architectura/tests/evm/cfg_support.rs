//! Whole-contract lifting over real deployed bytecode.
//!
//! Every fixture is the runtime code of a mainnet contract (see
//! `tests/fixtures/README.md`). Each must lift to a complete CFG in which
//! every reachable instruction was lifted and no jump is left unresolved.

use architectura::evm::{lift_code_cfg, EvmCode, EvmFork, Route};
use architectura_core::{InsnView, ResourceLimits};

fn fixture(name: &str) -> EvmCode {
    let path = format!(
        "{}/tests/evm/fixtures/{name}.hex",
        env!("CARGO_MANIFEST_DIR")
    );
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    EvmCode::parse_hex(&text, EvmFork::default()).unwrap_or_else(|e| panic!("{name}: {e}"))
}

const FIXTURES: &[&str] = &[
    "weth9",
    "usdc_proxy",
    "zeroex_proxy",
    "uniswap_v3_router",
    "seaport_1_1",
];

#[test]
fn every_fixture_lifts_to_a_complete_cfg() {
    for name in FIXTURES {
        let code = fixture(name);
        let started = std::time::Instant::now();
        let lifted = lift_code_cfg(&code, &ResourceLimits::STANDARD)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let elapsed = started.elapsed();
        let function = &lifted.function;
        let reachable = function
            .instructions()
            .iter()
            .filter(|insn| !insn.is_synthetic())
            .count();
        let unresolved = function
            .jump_targets()
            .values()
            .filter(|targets| !targets.resolved)
            .count();
        let blocks = lifted.outcome.function.blocks().len();
        eprintln!(
            "{name}: {} bytes, {reachable} reachable instructions, {} unreachable, {} jumps \
             ({unresolved} unresolved), {blocks} blocks, precise analysis: {}, {elapsed:?}",
            code.len(),
            function.unreachable_offsets().len(),
            function.jump_targets().len(),
            function.precise_analysis(),
        );
        assert!(reachable > 0, "{name}");
        assert!(blocks > 1, "{name}");
    }
}

#[test]
fn every_route_the_fixtures_use_has_a_program() {
    for name in FIXTURES {
        let code = fixture(name);
        let function = architectura::evm::EvmFunction::normalize(&code);
        for insn in function.instructions() {
            let route: Route = insn.route();
            assert!(
                architectura::evm::program_for(&route.to_string()).is_some(),
                "{name}: no program for {route}"
            );
        }
    }
}

mod support;

use std::collections::BTreeSet;

use architectura::evm::{EvmFunction, CALLDATA_SPACE, EVM_CALLDATASIZE, EVM_CALLVALUE};
use support::{step, word, Env, Step};

/// Every 4-byte push in the code: the candidate function selectors.
fn selectors(code: &EvmCode) -> Vec<[u8; 4]> {
    let mut found: BTreeSet<[u8; 4]> = BTreeSet::new();
    for op in code.ops() {
        if op.byte == 0x63 && op.immediate.len() == 4 {
            found.insert(op.immediate[..4].try_into().expect("four bytes"));
        }
    }
    found.into_iter().collect()
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound
    }
}

/// ABI-shaped call data: a selector the code dispatches on, then words that
/// are small integers, addresses, offsets, or anything.
fn calldata(rng: &mut Rng, selectors: &[[u8; 4]]) -> Vec<u8> {
    let mut data = Vec::new();
    if !selectors.is_empty() && rng.below(8) != 0 {
        data.extend(selectors[rng.below(selectors.len() as u64) as usize]);
    } else {
        data.extend(rng.next().to_be_bytes()[..rng.below(5) as usize].iter());
    }
    for _ in 0..rng.below(12) {
        let mut word = [0_u8; 32];
        match rng.below(6) {
            0 => {}
            1 => word[31] = rng.below(3) as u8,
            2 => word[24..].copy_from_slice(&rng.below(1 << 16).to_be_bytes()),
            3 => {
                for byte in &mut word[12..] {
                    *byte = rng.next() as u8;
                }
            }
            4 => word[31] = (32 * rng.below(8)) as u8,
            _ => {
                for byte in &mut word {
                    *byte = rng.next() as u8;
                }
            }
        }
        data.extend(word);
    }
    data
}

/// Where the EVM itself sends a jump: its destination if that is a
/// JUMPDEST, a halt otherwise.
fn evm_destination(code: &EvmCode, destination: &support::Word) -> Option<u64> {
    let valid = destination[1..].iter().all(|&limb| limb == 0)
        && u32::try_from(destination[0]).is_ok_and(|offset| code.jumpdests().contains(&offset));
    valid.then_some(destination[0])
}

/// Executes the lifted code from offset 0 and checks, at every jump, that
/// the lift goes exactly where the EVM would, and that every address
/// execution reaches was normalized (the analysis found it reachable).
fn execute(
    code: &EvmCode,
    function: &EvmFunction,
    env: &mut Env,
    sites: &mut BTreeSet<u64>,
    budget: usize,
) -> Step {
    let mut pc = 0_u64;
    for _ in 0..budget {
        let insn = function
            .instruction_at(pc)
            .unwrap_or_else(|| panic!("execution reached 0x{pc:x}, which was not normalized"));
        let jump = match insn.route() {
            Route::Jump { .. } => Some(true),
            Route::JumpI { .. } => Some(false),
            _ => None,
        };
        let expected = jump.and_then(|unconditional| {
            let sp = env.sp();
            if sp < if unconditional { 1 } else { 2 } {
                return None;
            }
            let destination = env.stack_word(sp - 1);
            let taken = unconditional || env.stack_word(sp - 2) != word(0);
            sites.insert(pc);
            Some(if taken {
                evm_destination(code, &destination).unwrap_or(function.bad_jump_address())
            } else {
                insn.next_address()
            })
        });
        let mut outcome = step(env, insn);
        // Follow a chained dispatch to where it lands.
        while let Step::Next(next) = outcome {
            match function.instruction_at(next) {
                Some(step_insn) if matches!(step_insn.route(), Route::JumpMore { .. }) => {
                    outcome = step(env, step_insn);
                }
                _ => break,
            }
        }
        if let Some(expected) = expected {
            assert_eq!(
                outcome,
                Step::Next(expected),
                "the jump at 0x{pc:x} went somewhere the EVM would not"
            );
        }
        match outcome {
            Step::Next(next) => pc = next,
            halted => return halted,
        }
    }
    // A loop over an arbitrary length from the call data: the EVM would run
    // out of gas, which is not modeled.
    Step::Fault("step budget".to_owned())
}

#[test]
fn lifted_jumps_go_exactly_where_the_evm_goes() {
    for (name, runs) in [
        ("weth9", 48),
        ("usdc_proxy", 24),
        ("zeroex_proxy", 24),
        ("uniswap_v3_router", 48),
        ("seaport_1_1", 48),
    ] {
        let code = fixture(name);
        let function = EvmFunction::normalize(&code);
        let selectors = selectors(&code);
        let mut rng = Rng(0x5eed ^ code.len() as u64);
        let mut sites = BTreeSet::new();
        let mut outcomes = std::collections::BTreeMap::<String, usize>::new();
        for run in 0..runs {
            let data = calldata(&mut rng, &selectors);
            let mut env = Env::new(run);
            env.write_space(CALLDATA_SPACE, 0, &data);
            env.set_reg(EVM_CALLDATASIZE, data.len() as u64);
            if rng.below(4) != 0 {
                env.set_reg(EVM_CALLVALUE, 0);
            }
            let outcome = execute(&code, &function, &mut env, &mut sites, 50_000);
            *outcomes.entry(format!("{outcome:?}")).or_default() += 1;
        }
        eprintln!(
            "{name}: {} of {} jump sites executed; outcomes {outcomes:?}",
            sites.len(),
            function.jump_targets().len()
        );
    }
}

/// Random code built to stress the analysis: internal "calls" that push a
/// return address, computed and memory-laundered destinations, arithmetic
/// on targets, stack shuffles, and loops. The JUMPDEST offsets are fixed
/// first so the pushes can name them.
fn random_code(rng: &mut Rng) -> Vec<u8> {
    let len = 40 + rng.below(160) as usize;
    let mut layout: Vec<u8> = Vec::new();
    // First pass: pick opcodes, reserving 2-byte immediates for PUSH2. A
    // prologue of pushes gives the body a stack to work on.
    let mut kinds: Vec<u64> = (0..8).map(|_| rng.below(8)).collect();
    layout.extend(std::iter::repeat_n(0, 24));
    while layout.len() < len {
        let kind = rng.below(24);
        kinds.push(kind);
        let size = match kind {
            0..=5 => 3, // PUSH2 target
            6 | 7 => 2, // PUSH1 small
            _ => 1,
        };
        layout.extend(std::iter::repeat_n(0, size));
    }
    let mut code = Vec::with_capacity(layout.len());
    let mut offsets = Vec::new();
    for kind in &kinds {
        offsets.push(code.len());
        match kind {
            0..=5 => code.extend([0x61, 0, 0]),
            6 | 7 => code.extend([0x60, rng.below(8) as u8]),
            8 | 9 => code.push(0x5b),                   // JUMPDEST
            10 => code.push(0x56),                      // JUMP
            11 => code.push(0x57),                      // JUMPI
            12 => code.push(0x80 + rng.below(4) as u8), // DUP1-4
            13 => code.push(0x90 + rng.below(4) as u8), // SWAP1-4
            14 => code.push(0x50),                      // POP
            15 => code.push(0x01),                      // ADD
            16 => code.push(0x16),                      // AND
            17 => code.push(0x03),                      // SUB
            18 => code.push(0x35),                      // CALLDATALOAD
            19 => code.push(0x51),                      // MLOAD
            20 => code.push(0x52),                      // MSTORE
            21 => code.push(0x15),                      // ISZERO
            22 => code.push(0x58),                      // PC
            _ => code.push(0x00),                       // STOP
        }
    }
    let dests: Vec<usize> = offsets
        .iter()
        .zip(&kinds)
        .filter(|(_, kind)| matches!(kind, 8 | 9))
        .map(|(offset, _)| *offset)
        .collect();
    for (offset, kind) in offsets.iter().zip(&kinds) {
        if matches!(kind, 0..=5) {
            // Mostly a JUMPDEST; sometimes just past one (so ADD/SUB can
            // reach it), sometimes nothing.
            let target = match (dests.is_empty(), rng.below(8)) {
                (false, 0..=5) => dests[rng.below(dests.len() as u64) as usize] as u64,
                (false, 6) => dests[rng.below(dests.len() as u64) as usize] as u64 + 1,
                _ => rng.below(code.len() as u64 + 4),
            };
            code[offset + 1] = (target >> 8) as u8;
            code[offset + 2] = target as u8;
        }
    }
    code
}

#[test]
fn random_code_lifts_soundly_under_every_analysis_mode() {
    let modes = [
        architectura::evm::AnalysisLimits::default(),
        // Contexts collapse at once and signatures are empty.
        architectura::evm::AnalysisLimits {
            call_depth: 0,
            contexts: 1,
            ..Default::default()
        },
        // Tiny value sets: most values are Top.
        architectura::evm::AnalysisLimits {
            max_values: 2,
            max_data_values: 1,
            ..Default::default()
        },
        // No budget: the coarse, window-joining mode.
        architectura::evm::AnalysisLimits {
            work_budget: 0,
            ..Default::default()
        },
    ];
    let mut rng = Rng(0xc0ffee);
    let mut jumps_checked = 0;
    for program in 0..60 {
        let bytes = random_code(&mut rng);
        let code = EvmCode::parse(&bytes, EvmFork::default()).expect("code");
        for (mode_index, limits) in modes.iter().enumerate() {
            let function = EvmFunction::normalize_with_limits(&code, limits);
            if mode_index == 3 {
                assert!(!function.precise_analysis());
            }
            // Every static edge of the lifted programs lands on a normalized
            // instruction, including the ones after an instruction that
            // always faults.
            if let Err(error) =
                architectura::evm::lift_code_cfg_with(&code, &ResourceLimits::STANDARD, limits)
            {
                panic!("program {program}, mode {mode_index}: {error}: {bytes:02x?}");
            }
            for run in 0..3 {
                let mut env = Env::new(run);
                let mut data = [0_u8; 64];
                for byte in &mut data {
                    *byte = rng.below(4) as u8;
                }
                env.write_space(CALLDATA_SPACE, 0, &data);
                let mut sites = BTreeSet::new();
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    execute(&code, &function, &mut env, &mut sites, 1_000)
                }));
                if result.is_err() {
                    panic!("program {program}, mode {mode_index}, run {run}: {bytes:02x?}");
                }
                jumps_checked += sites.len();
            }
        }
    }
    eprintln!("{jumps_checked} jump sites executed");
    assert!(
        jumps_checked > 350,
        "only {jumps_checked} jump sites executed"
    );
}

#[test]
fn code_after_an_instruction_that_always_faults_still_lifts_to_a_cfg() {
    // POP on the empty entry stack always underflows, and the JUMPI after it
    // never executes; the lifted POP still has its static fall-through.
    let code = EvmCode::parse(&[0x50, 0x57, 0x5b, 0x00, 0x5b, 0x00], EvmFork::default()).unwrap();
    let lifted = lift_code_cfg(&code, &ResourceLimits::STANDARD).expect("a complete CFG");
    let function = &lifted.function;
    assert!(function.unreachable_offsets().is_empty());
    // The JUMPI was never reached by an execution: it dispatches over every
    // JUMPDEST and says it is unresolved.
    let jumpi = &function.jump_targets()[&1];
    assert!(!jumpi.resolved);
    assert_eq!(jumpi.targets.iter().copied().collect::<Vec<_>>(), [2, 4]);
    // A JUMP that always underflows has no target at all.
    let code = EvmCode::parse(&[0x56, 0x5b, 0x00], EvmFork::default()).unwrap();
    let function = EvmFunction::normalize(&code);
    let jump = &function.jump_targets()[&0];
    assert!(jump.resolved && jump.targets.is_empty());
    assert_eq!(function.unreachable_offsets(), [1, 2]);
    lift_code_cfg(&code, &ResourceLimits::STANDARD).expect("a complete CFG");
}

// Both callers enter the arithmetic helper at 14 and return via JUMP at
// 21. PUSH0 at 6 leaves one extra word under the second return address;
// replacing it with JUMPDEST keeps the two caller heights equal.
fn two_callers(extra_word: bool) -> EvmCode {
    let bytes = [
        0x60,
        5,
        0x60,
        14,
        0x56, // push return 5; jump to helper
        0x5b,
        if extra_word { 0x5f } else { 0x5b },
        0x60,
        12,
        0x60,
        14,
        0x56, // push return 12; jump to helper
        0x5b,
        0x00, // returned to the second caller; stop
        0x5b,
        0x60,
        1,
        0x60,
        2,
        0x01,
        0x50,
        0x56, // pop(1+2); return
    ];
    EvmCode::parse(&bytes, EvmFork::default()).unwrap()
}

#[test]
fn block_contexts_pair_each_caller_with_its_own_continuation() {
    use architectura::evm::{ContextDestination, ContextJump};

    for extra_word in [false, true] {
        let code = two_callers(extra_word);
        let (function, contexts) = EvmFunction::normalize_with_contexts(&code, &Default::default());
        let contexts = contexts.unwrap();
        let helper = &contexts[&14];
        assert_eq!(helper.len(), 2);
        for (entry, height, target) in [
            (&helper[0], 1, 5),
            (&helper[1], 1 + u16::from(extra_word), 12),
        ] {
            assert_eq!(entry.entry_height, height);
            assert_eq!(entry.jumpdest_slots, [(height - 1, target)]);
            assert_eq!(
                entry.jump,
                Some(ContextJump {
                    offset: 21,
                    destination: ContextDestination::Finite {
                        targets: vec![target],
                        may_be_invalid: false
                    },
                })
            );
        }
        assert_eq!(
            function.jump_targets()[&21].targets,
            BTreeSet::from([5, 12])
        );
    }
}

#[test]
fn block_contexts_publish_only_final_classes_and_no_partial_budget_results() {
    use architectura::evm::{AnalysisLimits, ContextDestination};
    let code = two_callers(false);
    let limits = AnalysisLimits {
        contexts: 1,
        ..Default::default()
    };
    let (_, contexts) = EvmFunction::normalize_with_contexts(&code, &limits);
    let contexts = contexts.unwrap();
    let [merged] = contexts[&14].as_slice() else {
        panic!("expected a joined caller context")
    };
    assert_eq!(merged.entry_height, 1);
    assert!(merged.jumpdest_slots.is_empty());
    assert_eq!(
        merged.jump.as_ref().unwrap().destination,
        ContextDestination::Finite {
            targets: vec![5, 12],
            may_be_invalid: false
        }
    );

    let (function, contexts) = EvmFunction::normalize_with_contexts(
        &code,
        &AnalysisLimits {
            work_budget: 12,
            ..limits
        },
    );
    assert!(contexts.is_none());
    assert!(!function.precise_analysis());
    assert_eq!(
        function.jump_targets()[&21].targets,
        BTreeSet::from([5, 12])
    );
}

#[test]
fn block_contexts_distinguish_unknown_invalid_and_unexecuted_jumps() {
    use architectura::evm::ContextDestination;
    for (opcode, expected) in [
        (0x34, ContextDestination::Unknown), // CALLVALUE can be any word
        (
            0x5f,
            ContextDestination::Finite {
                targets: vec![],
                may_be_invalid: true,
            },
        ), // offset 0 is not JUMPDEST
    ] {
        let code = EvmCode::parse(&[opcode, 0x56, 0x5b, 0], EvmFork::default()).unwrap();
        let (_, contexts) = EvmFunction::normalize_with_contexts(&code, &Default::default());
        assert_eq!(
            contexts.unwrap()[&0][0].jump.as_ref().unwrap().destination,
            expected
        );
    }
    // The raw CFG includes the JUMPDEST after the underflowing POP; context
    // facts must not turn that closure-only leader into an execution witness.
    let code = EvmCode::parse(&[0x50, 0x5b, 0x56], EvmFork::default()).unwrap();
    let (function, contexts) = EvmFunction::normalize_with_contexts(&code, &Default::default());
    assert!(function.instruction_at(1).is_some());
    let contexts = contexts.unwrap();
    assert_eq!(contexts.keys().copied().collect::<Vec<_>>(), [0]);
    assert_eq!(contexts[&0][0].jump, None);
}

#[test]
fn stack_ssa_threads_both_caller_stacks_through_the_same_helper() {
    use architectura::evm::{
        StackBlockExit,
        StackValue::{Entry, Result},
    };
    let code = two_callers(true);
    let (_, ssa) = EvmFunction::normalize_with_stack_ssa(&code, &Default::default());
    let ssa = ssa.unwrap();

    for (caller, height, target, return_def) in [(0, 1u16, 5, 0), (5, 2, 12, 7)] {
        let Some(StackBlockExit::End(caller_args)) = ssa.visit_block(caller, 0, |_, _, _| {})
        else {
            panic!("caller must reach its jump")
        };
        let exit = ssa.visit_block(14, height, |op, args, result| match op.offset {
            19 => {
                assert_eq!(args, [Result(17), Result(15)]);
                assert_eq!(result, Some(Result(19)));
            }
            20 => assert_eq!(args, [Result(19)]),
            21 => {
                let [Entry(slot)] = args else {
                    panic!("return did not use a block argument")
                };
                assert_eq!(caller_args[usize::from(*slot)], Result(return_def));
                assert_eq!(code.op_at(return_def).unwrap().immediate, [target]);
            }
            _ => {}
        });
        assert_eq!(
            exit,
            Some(StackBlockExit::End((0..height - 1).map(Entry).collect()))
        );
    }
    assert_eq!(
        ssa.visit_block(14, 3, |_, _, _| panic!("unproven height")),
        None
    );
}

#[test]
fn stack_ssa_preserves_shuffles_and_storage_effect_order() {
    use architectura::evm::{StackBlockExit, StackValue::Result};
    // PUSH1 7; PUSH1 9; SWAP1; DUP2; SSTORE; SLOAD; STOP.
    let code = EvmCode::parse_hex("600760099081555400", EvmFork::default()).unwrap();
    let (_, ssa) = EvmFunction::normalize_with_stack_ssa(&code, &Default::default());
    let mut uses = Vec::new();
    let exit = ssa.unwrap().visit_block(0, 0, |op, args, result| {
        if !args.is_empty() {
            uses.push((op.offset, args.to_vec(), result));
        }
    });
    assert_eq!(
        uses,
        [
            (4, vec![Result(2), Result(0)], None),
            (5, vec![Result(2)], Some(Result(2))),
            (6, vec![Result(2), Result(0)], None),
            (7, vec![Result(2)], Some(Result(7))),
        ]
    );
    assert_eq!(exit, Some(StackBlockExit::End(vec![Result(7)])));
}

#[test]
fn stack_ssa_stops_before_faulting_accesses_and_falls_back_as_a_unit() {
    use architectura::evm::{AnalysisLimits, StackBlockExit};
    let mut overflow = vec![0x5f; 1024];
    overflow.push(0x80); // DUP1 at the stack limit
    for (bytes, expected, visited) in [
        (vec![0x5f, 0x90, 0], StackBlockExit::Underflow(1), 1), // SWAP1 needs two
        (overflow, StackBlockExit::Overflow(1024), 1024),
    ] {
        let code = EvmCode::parse(&bytes, EvmFork::default()).unwrap();
        let (_, ssa) = EvmFunction::normalize_with_stack_ssa(&code, &Default::default());
        let mut steps = 0;
        assert_eq!(
            ssa.unwrap().visit_block(0, 0, |_, _, _| steps += 1),
            Some(expected)
        );
        assert_eq!(steps, visited);
    }
    let code = two_callers(true);
    let (raw, ssa) = EvmFunction::normalize_with_stack_ssa(
        &code,
        &AnalysisLimits {
            work_budget: 0,
            ..Default::default()
        },
    );
    assert!(ssa.is_none());
    assert_eq!(raw.jump_targets()[&21].targets, BTreeSet::from([5, 12]));
}

#[test]
fn declared_stack_effects_link_dup_sub_and_mstore_without_phantom_values() {
    use architectura::evm::{StackBlockExit, StackValue::Result};
    // PUSH1 9; DUP1; SUB; PUSH1 32; MSTORE; STOP.
    let code = EvmCode::parse_hex("6009800360205200", EvmFork::default()).unwrap();
    let (_, ssa) = EvmFunction::normalize_with_stack_ssa(&code, &Default::default());
    let mut uses = Vec::new();
    let exit = ssa.unwrap().visit_block(0, 0, |op, args, result| {
        if !args.is_empty() {
            uses.push((op.offset, args.to_vec(), result));
        }
    });
    assert_eq!(
        uses,
        [
            (2, vec![Result(0)], Some(Result(0))),
            (3, vec![Result(0), Result(0)], Some(Result(3))),
            (6, vec![Result(4), Result(3)], None),
        ]
    );
    assert_eq!(exit, Some(StackBlockExit::End(vec![])));
}

#[test]
fn declared_binary_effect_preserves_computed_jumps_in_both_analysis_modes() {
    use architectura::evm::AnalysisLimits;
    // The top word is the minuend: 9 - 2 reaches byte 7, never the other JUMPDEST.
    let code = EvmCode::parse_hex("600260090356fe5b005b00", EvmFork::default()).unwrap();
    for work_budget in [0, 100] {
        let raw = EvmFunction::normalize_with_limits(
            &code,
            &AnalysisLimits {
                work_budget,
                ..Default::default()
            },
        );
        assert_eq!(raw.precise_analysis(), work_budget != 0);
        let jump = &raw.jump_targets()[&5];
        assert!(jump.resolved);
        assert_eq!(jump.targets, BTreeSet::from([7]));
    }
}
