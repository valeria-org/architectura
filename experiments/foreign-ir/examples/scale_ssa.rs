//! Scaling with independent stream length, loop depth and symbolic choices.
#[path = "../src/meter/mod.rs"]
mod meter;

use foreign_ir::{
    borrowed::{
        compare, fixtures::Program, interpret, Block, Decision, Edge, End::*, Input, Inst::*, Mode,
        Timings,
    },
    Limits, Stop,
};
use std::hint::black_box;
use std::time::Instant;

const MODES: [Mode; 3] = [Mode::Handwritten, Mode::Eager, Mode::Lazy];
const ARGS: [u8; 3] = [0, 1, 2];

fn finish() -> Block {
    Block {
        code: vec![],
        end: Return(0, ARGS),
    }
}

// Each block folds 16 samples into two rolling accumulators. The optional
// diagnostic checksum is computed from the same samples in both graphs.
fn stream(samples: usize, diagnostic: bool) -> Program {
    let mut blocks = Vec::new();
    for block in 0..samples / 16 {
        let mut code = vec![];
        let [mut x, mut y, mut sum] = ARGS;
        for i in 0..16 {
            let k = 3 + code.len() as u8;
            let sample = ((16 * block + i) * 73 + 19) as u8;
            code.extend([
                Const(sample),
                Xor(x, k),
                Add(k + 1, y),
                Add(y, k + 2),
                Add(sum, k + 2),
                Xor(k + 4, k + 3),
            ]);
            [x, y, sum] = [k + 2, k + 3, k + 5];
        }
        let args = [x, y, if diagnostic { sum } else { 2 }];
        blocks.push(Block {
            code,
            end: Jump(Edge(block + 1, args)),
        });
    }
    blocks.push(finish());
    Program {
        blocks,
        successor: None,
    }
}

// A fixed-size packet of fresh input bytes each visit. Both accumulator
// arguments are rebound simultaneously on the back edge.
fn packets(rounds: u8) -> Program {
    let mut code = vec![];
    let mut value = 0;
    for _ in 0..32 {
        let k = 3 + code.len() as u8;
        code.extend([Choice(7), Add(value, k)]);
        value = k + 1;
    }
    let k = 3 + code.len() as u8;
    code.extend([Const(1), Add(2, k), Const(rounds), Less(k + 1, k + 2)]);
    let args = [1, value, k + 1];
    let end = If(k + 3, Edge(0, args), Edge(1, args));
    Program {
        blocks: vec![Block { code, end }, finish()],
        successor: None,
    }
}

// Every iteration introduces one independent binary choice, with a swap
// on the selected arm. The two paths join before the loop latch.
fn routing(rounds: u8) -> Program {
    let branch = Block {
        code: vec![Choice(4), Const(1), And(3, 4)],
        end: If(5, Edge(1, ARGS), Edge(2, ARGS)),
    };
    let swap = Block {
        code: vec![],
        end: Jump(Edge(3, [1, 0, 2])),
    };
    let keep = Block {
        code: vec![],
        end: Jump(Edge(3, ARGS)),
    };
    let latch = Block {
        code: vec![Const(1), Add(2, 3), Const(rounds), Less(4, 5)],
        end: If(6, Edge(0, [0, 1, 4]), Edge(4, [0, 1, 4])),
    };
    Program {
        blocks: vec![branch, swap, keep, latch, finish()],
        successor: None,
    }
}

// Compare two separately allocated graphs with reversed commutative
// operands. The regression test also checks seeded return mutations.
fn counterpart(original: &Program) -> Program {
    let mut right = original.clone();
    for inst in right.blocks.iter_mut().flat_map(|b| &mut b.code) {
        if let Add(x, y) | Xor(x, y) | And(x, y) = inst {
            std::mem::swap(x, y);
        }
    }
    right
}

fn capacity() -> Limits {
    Limits {
        steps: 500_000,
        expressions: 250_000,
        visits: 10_000,
        memory_ops: 4096,
        circuit_nodes: 250_000,
        solver_slices: 128,
    }
}

fn validate(left: &Program, right: &Program) {
    for seed in [0u8, 1, 127, 255] {
        let mut input = Input {
            x: seed,
            d: seed ^ 91,
            ..Input::default()
        };
        for epoch in 0..8 {
            input
                .choices
                .insert((5 << 32) + epoch, seed.rotate_left(epoch as u32));
            input
                .choices
                .insert((8 << 32) + epoch, seed.wrapping_add(epoch as u8));
        }
        let run = |p: &Program| interpret(p.graph(), &input, capacity().visits).unwrap();
        assert_eq!(run(left), run(right));
    }
}

fn sample(name: &str, n: usize, left: Program) {
    let right = counterpart(&left);
    validate(&left, &right);
    let mut modes = MODES;
    for trial in 0..3 {
        for mode in modes {
            let run = |t: &mut Timings| {
                compare(
                    black_box(left.graph()),
                    black_box(right.graph()),
                    mode,
                    capacity(),
                    |_| false,
                    t,
                )
            };
            let job = || run(&mut Timings::default());
            let expected = job();
            let result = match expected.decision {
                Decision::Equal => "equal".to_string(),
                Decision::Unknown(
                    s @ (Stop::Search | Stop::Circuit | Stop::Steps | Stop::Expressions),
                ) => format!("{s:?}"),
                other => panic!("{name} {n} {mode:?} {other:?}"),
            };
            let mut timings = Timings {
                enabled: true,
                ..Default::default()
            };
            assert_eq!(run(&mut timings), expected);
            let (_, heap) = meter::measure(|| assert_eq!(job(), expected));
            assert_eq!(heap.live, 0);
            let mut ns = [0; 7];
            for time in &mut ns {
                let start = Instant::now();
                assert_eq!(job(), expected);
                *time = start.elapsed().as_nanos();
            }
            ns.sort_unstable();
            let w = expected.work;
            println!(
                "{name},{n},{mode:?},{trial},{result},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
                ns[3],
                heap.calls,
                heap.peak,
                w.steps,
                w.visits,
                w.forks,
                w.expressions,
                timings.lowered,
                w.questions,
                w.circuit_nodes,
                w.slices,
                w.conflicts,
                w.propagations,
                timings.execution.as_nanos(),
                timings.proof.as_nanos()
            );
        }
        modes.rotate_left(1);
    }
}

fn main() {
    println!("fixture,size,mode,trial,result,median_ns,allocations,peak_bytes,steps,visits,forks,expressions,lowered,questions,circuit_nodes,slices,conflicts,propagations,execution_probe_ns,proof_probe_ns");
    for n in [64, 512, 4096] {
        sample("payload", n, stream(n, false));
        sample("diagnostic", n, stream(n, true));
    }
    for n in [8, 32, 128] {
        sample("packets", n, packets(n as u8));
    }
    for n in [2, 4, 6, 8] {
        sample("routing", n, routing(n as u8));
    }
}

#[test]
fn scaled_graphs_detect_a_wrong_return_and_respect_small_budgets() {
    for left in [stream(64, false), stream(64, true), packets(8), routing(3)] {
        let mut right = counterpart(&left);
        validate(&left, &right);
        let run = |p: &Program, mode, budget| {
            compare(
                left.graph(),
                p.graph(),
                mode,
                budget,
                |_| false,
                &mut Timings::default(),
            )
            .decision
        };
        for mode in MODES {
            assert_eq!(run(&right, mode, capacity()), Decision::Equal);
            let small = Limits {
                steps: 10,
                ..foreign_ir::borrowed::limits()
            };
            assert_eq!(run(&right, mode, small), Decision::Unknown(Stop::Steps));
        }
        *right.blocks.last_mut().unwrap() = Block {
            code: vec![Const(1), Xor(0, 3)],
            end: Return(0, [4, 1, 2]),
        };
        for mode in MODES {
            assert!(matches!(
                run(&right, mode, capacity()),
                Decision::Different(_)
            ));
        }
    }
}
