//! Checked x86-64 prefix scan with a shared symbolic state across instructions.
#[path = "../src/meter/mod.rs"]
mod meter;

use std::hint::black_box;
use std::time::Instant;

use architectura::core::*;
use architectura::ir::register_view;
use architectura::reference::{
    BitVector, ConcreteEnvironment, ExecutionEvent, ReferenceCompletion, ReferenceEmitter,
};
use architectura::x86::{
    self,
    decode::{self, IcedInsn},
    regmap::{gpr, RAX, RCX, RDI, RSI},
    LONG64, X86_MANIFEST, X86_SEMANTICS,
};
use bitwright::{
    memory::{Endian as Order, Memory},
    BitVec, Context, Expr, SymbolKey, Width,
};
use foreign_ir::{
    emitter::{Effect, Emitter, State},
    solve, Budget, Limits, Work,
};

const BASE: u64 = 0x2000;
const TRIALS: usize = 11;
const SEEDS: [u64; 4] = [0, 1, u64::MAX, 0x9e37_79b9_7f4a_7c15];
const REGS: [u32; 4] = [RAX, RCX, RSI, RDI];

fn addr(word: usize) -> u64 {
    BASE + 8 * word as u64
}

fn kernel(words: usize) -> Vec<IcedInsn> {
    let decode = DecodeContext::for_manifest(
        &X86_MANIFEST,
        LONG64,
        EnabledFeatures::empty(),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .unwrap();
    let mut pc = 0x1000;
    let mut program = Vec::new();
    for i in 0..words {
        let disp = i32::try_from(8 * i).unwrap().to_le_bytes();
        let mut load = vec![0x48, 0x8b, 0x86]; // mov rax, [rsi + 8*i]
        load.extend(disp);
        let add = vec![0x48, 0x8d, 0x0c, 0x01]; // lea rcx, [rcx + rax]
        let mut store = vec![0x48, 0x89, 0x8f]; // mov [rdi + 8*i], rcx
        store.extend(disp);
        for bytes in [load, add, store] {
            let insn = decode::IcedX86Decoder
                .decode(&bytes, pc, &decode)
                .unwrap()
                .instruction;
            pc += bytes.len() as u64;
            assert_eq!(insn.next_address(), pc);
            program.push(insn);
        }
    }
    program
}

fn lift<E: IrEmitter>(
    insn: &IcedInsn,
    emitter: &mut E,
) -> Result<SemanticControl<E::Value>, LiftError> {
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
    x86::lift_checked(&mut ctx, insn, entry)
}

struct Run {
    cx: Context,
    ram: Memory,
    state: State,
    inputs: Vec<Expr>,
    trace: Vec<Expr>,
    work: Work,
    setup_nodes: usize,
}

fn budget(cancelled: &mut dyn FnMut(&Work) -> bool) -> Budget<'_> {
    Budget {
        limits: Limits {
            steps: 100_000,
            expressions: 100_000,
            memory_ops: 1024,
            visits: 1024,
            circuit_nodes: 500_000,
            ..Limits::default()
        },
        work: Work::default(),
        cancelled,
    }
}

fn root(id: u32) -> architectura::ir::ParentReg {
    register_view(gpr(id, 64), &X86_MANIFEST.register_file).parent
}

fn run(program: &[IcedInsn], offset: usize, checked: bool) -> Run {
    let mut keep_going = |_: &Work| false;
    let mut b = budget(&mut keep_going);
    let mut cx = Context::new();
    cx.set_max_nodes(b.limits.expressions);
    let mut ram = Memory::new("scan", Width::W64, Width::W8, Order::Little).zeroed();
    let mut state = State::new(ram.initial());
    let words = program.len() / 3;
    let inputs: Vec<_> = (0..=words)
        .map(|i| cx.symbol(SymbolKey::U64(i as u64), Width::W64).unwrap())
        .collect();
    state.registers.insert(root(RCX), inputs[0]);
    for (id, value) in [(RSI, BASE), (RDI, addr(offset))] {
        state
            .registers
            .insert(root(id), cx.constant_u64(Width::W64, value).unwrap());
    }
    for (i, &word) in inputs[1..].iter().enumerate() {
        let address = cx.constant_u64(Width::W64, addr(i)).unwrap();
        state.memory = ram.store(&mut cx, state.memory, address, word).unwrap();
    }
    let yes = cx.bool(true).unwrap();
    let setup_nodes = cx.len();
    let mut trace = Vec::with_capacity(words * 6);
    if checked {
        for (number, insn) in program.iter().enumerate() {
            let mut e = Emitter::new(
                &mut cx,
                &mut b,
                &X86_MANIFEST.register_file,
                &mut ram,
                &|_, _, _, _| Ok(None),
                &state,
            )
            .unwrap();
            let result = lift(insn, &mut e);
            let out = e
                .finish(result)
                .unwrap_or_else(|err| panic!("at {:#x}: {err:?}", insn.address()));
            assert_eq!(out.control.kind(), ControlTransferKind::Fallthrough);
            let edge = &out.control.edges().unwrap().successors()[0];
            assert_eq!(
                edge.destination(),
                &ControlDestination::Target(ControlTarget::NextInstruction)
            );
            assert_eq!(
                edge.context(),
                &SuccessorDecodeContext::Next(DecodeTransitionIntent::Preserve)
            );
            assert_eq!(out.events.len(), [2, 1, 1][number % 3]);
            assert!(out.failures.is_empty());
            assert_eq!(out.normal, yes);
            for event in &out.events {
                assert_eq!(event.guard, yes);
                match &event.effect {
                    Effect::Access {
                        kind,
                        address,
                        value,
                        completed,
                        request,
                        ..
                    } => {
                        assert_eq!(*completed, yes);
                        assert_eq!(request.data_width_bits, 64);
                        assert_eq!(request.endian, MemoryEndian::Little);
                        let want = match trace.len() % 6 {
                            0 => MemoryEventKind::Read,
                            4 => MemoryEventKind::Write,
                            _ => panic!("unexpected memory event"),
                        };
                        assert_eq!(*kind, want);
                        trace.extend([*address, *value]);
                    }
                    Effect::Write { reg, after, .. } => {
                        let want = match trace.len() % 6 {
                            2 => RAX,
                            3 => RCX,
                            _ => panic!("unexpected register write"),
                        };
                        assert_eq!(*reg, gpr(want, 64));
                        trace.push(*after);
                    }
                    other => panic!("unexpected effect {other:?}"),
                }
            }
            state = out.normal_state();
        }
        assert_eq!(b.work.visits as usize, program.len());
    } else {
        // Matched inputs, byte memory operations and outputs without decoding
        // or lifted instruction semantics. One host step per word.
        let mut sum = inputs[0];
        let mut last = cx.zero(Width::W64).unwrap();
        for i in 0..words {
            b.step(&cx).unwrap();
            let from = cx.constant_u64(Width::W64, addr(i)).unwrap();
            let to = cx.constant_u64(Width::W64, addr(i + offset)).unwrap();
            b.memory(&cx).unwrap();
            last = ram.load(&mut cx, state.memory, from, 8).unwrap();
            sum = cx.add(sum, last).unwrap();
            b.memory(&cx).unwrap();
            state.memory = ram.store(&mut cx, state.memory, to, sum).unwrap();
            trace.extend([from, last, last, sum, to, sum]);
        }
        state.registers.insert(root(RAX), last);
        state.registers.insert(root(RCX), sum);
        b.poll(&cx).unwrap();
    }
    assert_eq!(trace.len(), words * 6);
    assert_eq!(state.registers.len(), REGS.len());
    assert_eq!(b.work.memory_ops as usize, words * 2);
    Run {
        cx,
        ram,
        state,
        inputs,
        trace,
        work: b.work,
        setup_nodes,
    }
}

fn concrete(program: &[IcedInsn], offset: usize, seed: u64) -> (foreign_ir::Model, Vec<u64>) {
    let words = program.len() / 3;
    let mut env = ConcreteEnvironment::new();
    let bits = |v| BitVector::from_u64(v, 64).unwrap();
    for (id, value) in [(RCX, seed), (RSI, BASE), (RDI, addr(offset))] {
        env.set_register(gpr(id, 64), bits(value)).unwrap();
    }
    let values = std::iter::once(seed).chain((0..words).map(|i| {
        seed.rotate_left(i as u32)
            .wrapping_add((i as u64).wrapping_mul(0x0123_4567_89ab_cdef))
    }));
    let model: Vec<_> = values
        .enumerate()
        .map(|(i, v)| {
            if i != 0 {
                env.initialize_memory_bytes(AddrSpace::Data, &bits(addr(i - 1)), &v.to_le_bytes())
                    .unwrap();
            }
            (
                SymbolKey::U64(i as u64),
                BitVec::from_u64(Width::W64, v).unwrap(),
            )
        })
        .collect();
    let mut results = Vec::new();
    for insn in program {
        let mut e = ReferenceEmitter::new(&mut env, Default::default());
        let control = lift(insn, &mut e);
        let execution = e.finish_vm(control);
        assert!(
            matches!(execution.completion, Ok(ReferenceCompletion::Control(ref c)) if c.kind() == ControlTransferKind::Fallthrough)
        );
        for event in execution.outcome.events {
            match event {
                ExecutionEvent::RegisterRead { .. } => {}
                ExecutionEvent::RegisterWrite(delta) => results.push(delta.value.low_u64()),
                ExecutionEvent::MemoryLoad { address, value, .. } => {
                    results.extend([address.low_u64(), value.low_u64()])
                }
                ExecutionEvent::MemoryStore(d) => {
                    results.extend([d.address.low_u64(), d.value.low_u64()])
                }
                other => panic!("unexpected event {other:?}"),
            }
        }
    }
    results.extend(REGS.map(|id| env.register(gpr(id, 64)).unwrap().low_u64()));
    for i in 0..words + offset {
        let bytes = std::array::from_fn(|j| {
            env.memory_byte(AddrSpace::Data, &bits(addr(i) + j as u64))
                .unwrap()
        });
        results.push(u64::from_le_bytes(bytes));
    }
    (model, results)
}

// Independent word-array specification. Read the current word before updating
// the destination so overlapping buffers feed prior stores to later loads.
fn verify(run: Run, program: &[IcedInsn], offset: usize) -> Work {
    let Run {
        mut cx,
        mut ram,
        state,
        inputs,
        mut trace,
        ..
    } = run;
    let words = inputs.len() - 1;
    let mut array = inputs[1..].to_vec();
    let zero = cx.zero(Width::W64).unwrap();
    array.resize(words + offset, zero);
    let mut expected = Vec::new();
    let mut sum = inputs[0];
    let mut last = zero;
    for i in 0..words {
        last = array[i];
        sum = cx.add(sum, last).unwrap();
        array[i + offset] = sum;
        expected.extend([
            cx.constant_u64(Width::W64, addr(i)).unwrap(),
            last,
            last,
            sum,
            cx.constant_u64(Width::W64, addr(i + offset)).unwrap(),
            sum,
        ]);
    }
    trace.extend(REGS.map(|id| state.registers[&root(id)]));
    expected.extend([
        last,
        sum,
        cx.constant_u64(Width::W64, BASE).unwrap(),
        cx.constant_u64(Width::W64, addr(offset)).unwrap(),
    ]);
    for (i, value) in array.into_iter().enumerate() {
        let address = cx.constant_u64(Width::W64, addr(i)).unwrap();
        trace.push(ram.load(&mut cx, state.memory, address, 8).unwrap());
        expected.push(value);
    }
    assert_eq!(trace.len(), expected.len());
    let mut mismatch = cx.bool(false).unwrap();
    for (&a, b) in trace.iter().zip(expected) {
        let different = cx.ne(a, b).unwrap();
        mismatch = cx.or(mismatch, different).unwrap();
    }
    let mut keep_going = |_: &Work| false;
    let mut b = budget(&mut keep_going);
    assert!(solve(&mut cx, mismatch, &mut b).unwrap().is_none());
    for seed in SEEDS {
        let (model, reference) = concrete(program, offset, seed);
        if offset == 1 {
            // Negative control. A stale version would load the original second
            // input instead of the first store. Every replay distinguishes it.
            assert_ne!(reference[7], model[2].1.to_u64().unwrap());
        }
        let actual: Vec<_> = cx
            .eval(&trace, &model[..])
            .unwrap()
            .iter()
            .map(|v| v.to_u64().unwrap())
            .collect();
        assert_eq!(actual, reference);
    }
    b.work
}

fn main() {
    println!("words,layout,route,instructions,trial,latency_ns,allocations,peak_bytes,visits,steps,memory_ops,setup_nodes,execution_nodes,proof_nodes,proof_slices,proof_conflicts,proof_propagations,replays");
    for words in [4, 16, 64, 256] {
        let code = kernel(words);
        let cases = [("in_place", 0), ("overlap", 1), ("separate", words)];
        let stats = cases.map(|(_, offset)| {
            [false, true].map(|checked| {
                let sample = run(&code, offset, checked);
                let work = sample.work;
                let setup = sample.setup_nodes;
                let proof = verify(sample, &code, offset);
                let (measured, heap) = meter::measure(|| run(&code, offset, checked));
                assert_eq!(measured.work, work);
                (work, setup, heap, proof)
            })
        });
        for trial in 0..TRIALS {
            for i in 0..cases.len() {
                let idx = (i + trial) % cases.len();
                let (name, offset) = cases[idx];
                for checked in [trial % 2 == 0, trial % 2 != 0] {
                    let route = if checked { "machine" } else { "ram" };
                    let (work, setup, heap, proof) = stats[idx][usize::from(checked)];
                    let start = Instant::now();
                    let sample = black_box(run(black_box(&code), offset, checked));
                    let ns = start.elapsed().as_nanos();
                    assert_eq!(sample.work, work);
                    println!(
                        "{words},{name},{route},{},{trial},{ns},{},{},{},{},{},{setup},{},{},{},{},{},{}",
                        code.len(),
                        heap.calls,
                        heap.peak,
                        work.visits,
                        work.steps,
                        work.memory_ops,
                        work.expressions - setup,
                        proof.circuit_nodes,
                        proof.slices,
                        proof.conflicts,
                        proof.propagations,
                        SEEDS.len()
                    );
                }
            }
        }
    }
}

#[test]
fn short_scan_replays_all_three_layouts() {
    let code = kernel(4);
    for offset in [0, 1, 4] {
        for checked in [true, false] {
            verify(run(&code, offset, checked), &code, offset);
        }
    }
}
