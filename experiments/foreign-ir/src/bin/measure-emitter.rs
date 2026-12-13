//! One cold symbolic job per instruction. Include decoding, input setup,
//! lifting, execution and destruction. Never use wall time as a CI gate.
#[path = "../emitter/fixtures.rs"]
mod fixtures;
#[path = "../meter/mod.rs"]
mod meter;

use std::hint::black_box;
use std::time::Instant;

use architectura::symex::{self, PathExit};
use bitwright::Context;

const BATCHES: usize = 21;
const RUNS: usize = 16;

fn run(word: u32, direct: bool, expected: usize) -> usize {
    if direct {
        let mut cx = Context::new();
        cx.set_max_nodes(4096);
        let registers = fixtures::direct(word, &mut cx);
        assert_eq!(black_box(&registers).len(), expected);
        cx.len()
    } else {
        let mut program = fixtures::native_program(word);
        let report = symex::execute(
            &mut program,
            &symex::ExecutionConfig::STANDARD,
            &Default::default(),
        );
        let paths = black_box(&report.paths);
        assert_eq!(paths.len(), 1);
        assert_eq!(paths[0].exit, PathExit::Return { target: None });
        assert_eq!(paths[0].registers.len(), expected);
        program.arena().len()
    }
}

fn main() {
    println!("instruction,route,batch,jobs,total_ns,allocations_per_job,peak_bytes_per_job,arena_nodes_per_job");
    for (name, word) in fixtures::ARITHMETIC {
        let expected = if name == "adds" { 7 } else { 3 };
        let samples = [false, true].map(|direct| {
            run(word, direct, expected);
            meter::measure(|| run(word, direct, expected))
        });
        for batch in 0..BATCHES {
            for direct in [batch % 2 == 0, batch % 2 == 1] {
                let route = if direct { "direct" } else { "native" };
                let (nodes, heap) = samples[usize::from(direct)];
                let start = Instant::now();
                for _ in 0..RUNS {
                    assert_eq!(run(black_box(word), direct, expected), nodes);
                }
                let ns = start.elapsed().as_nanos();
                println!(
                    "{name},{route},{batch},{RUNS},{ns},{},{},{nodes}",
                    heap.calls, heap.peak
                );
            }
        }
    }
}
