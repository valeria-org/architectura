//! Two passes over a record buffer using the typed raw P-Code reader.
#[path = "../src/meter/mod.rs"]
mod meter;

use architectura::pcode::{InstructionBatch, Language, Opcode, PcodeOp, Space, Varnode};
use bitwright::{
    memory::{Endian, Memory},
    BitVec, Context, Expr, SymbolKey, Width,
};
use foreign_ir::{
    typed_pcode::{execute, Access, Bytes, Transfer},
    Budget, Limits, Work,
};
use std::hint::black_box;
use std::time::Instant;

const BASE: u64 = 0x8000;
const PATCH: u32 = 0xa5bc_0000;
const SAMPLES: [u64; 4] = [0, u64::MAX, 0x0123_4567_89ab_cdef, 0x0000_ffff_ffff_fff8];
const TRIALS: usize = 7;

fn batches(n: usize, patch: u64, reversed: bool) -> Vec<InstructionBatch> {
    use Opcode::*;
    let k = |x| Varnode::new(Space::Const, x, 8);
    let x = |i: u64| Varnode::new(Space::Register, 0x4000 + 8 * i, 8);
    let ram = Varnode::new(Space::Const, Language::AARCH64_LE.ram_space_id.into(), 4);
    let [a, b, v] = [0, 8, 16].map(|i| Varnode::new(Space::Unique, i, 8));
    let op = |opcode, output, args: &[Varnode]| PcodeOp {
        opcode,
        output,
        inputs: args.iter().copied().collect(),
    };
    let mut code = Vec::with_capacity(n * 2);
    for write in [true, false] {
        for i in 0..n as u64 {
            let mut ops = vec![
                op(IntAdd, Some(a), &[x(0), k(16 * i)]),
                op(
                    IntAdd,
                    Some(b),
                    &[x(0), k(16 * i + if write { patch } else { 8 })],
                ),
            ];
            if write {
                let tag = Varnode::new(Space::Const, u64::from(PATCH) + i, 4);
                ops.push(op(IntAdd, Some(v), &[x(1), k(i)]));
                ops.push(op(Store, None, &[ram, a, v]));
                ops.push(op(Store, None, &[ram, b, tag]));
                if reversed && i == 0 {
                    ops.swap(3, 4);
                }
            } else {
                for address in [a, b] {
                    ops.push(op(Load, Some(v), &[ram, address]));
                    ops.push(op(IntAdd, Some(x(2)), &[x(2), v]));
                }
            }
            code.push(InstructionBatch {
                address: 0x1000 + 4 * code.len() as u64,
                length: 4,
                ops,
            });
        }
    }
    code
}

struct Run {
    cx: Context,
    trace: Vec<Access>,
    sum: Expr,
    work: Work,
}

fn run(code: &[InstructionBatch]) -> Run {
    let mut cx = Context::new();
    let mut budget = Budget {
        limits: Limits {
            steps: 8192,
            visits: 1024,
            memory_ops: 1024,
            expressions: 65536,
            ..Limits::default()
        },
        work: Work::default(),
        cancelled: &mut |_| false,
    };
    cx.set_max_nodes(budget.limits.expressions);
    let mut ram = Memory::new("buf", Width::W64, Width::W8, Endian::Little).zeroed();
    let mut version = ram.initial();
    let offset = cx
        .symbol(SymbolKey::U64(0), Width::new(6).unwrap())
        .unwrap();
    let offset = cx.zext(offset, Width::W64).unwrap();
    let base = cx.constant_u64(Width::W64, BASE).unwrap();
    let start = cx.add(base, offset).unwrap();
    let seed = cx.symbol(SymbolKey::U64(1), Width::W64).unwrap();
    let zero = cx.zero(Width::W64).unwrap();
    let mut regs = Bytes::default();
    for (i, value) in [start, seed, zero].into_iter().enumerate() {
        regs.write(&mut cx, 0x4000 + 8 * i as u64, value).unwrap();
    }
    let mut trace = Vec::with_capacity(code.len() * 2);
    for (i, batch) in code.iter().enumerate() {
        let mut exits = execute(batch, regs, &mut ram, version, &mut cx, &mut budget).unwrap();
        assert_eq!(exits.len(), 1);
        let exit = exits.pop().unwrap();
        assert_eq!(exit.transfer, Transfer::Fallthrough);
        assert!(cx.as_const(exit.guard).unwrap().unwrap().is_ones());
        assert_eq!(
            cx.as_const(exit.next).unwrap().unwrap().to_u64(),
            Some(batch.address + 4)
        );
        assert_eq!(version != exit.memory, i < code.len() / 2);
        version = exit.memory;
        regs = exit.registers;
        trace.extend(exit.accesses);
    }
    let sum = regs.read(&mut cx, 0x4010, 8).unwrap();
    budget.poll(&cx).unwrap();
    assert_eq!(budget.work.memory_ops as usize, code.len() * 2);
    Run {
        cx,
        trace,
        sum,
        work: budget.work,
    }
}

// Independent byte model. Record every address and payload, followed by
// the checksum. The read pass covers both halves of every record.
fn reference(n: usize, patch: usize, offset: usize, seed: u64, reversed: bool) -> Vec<u64> {
    let mut bytes = vec![0u8; 16 * n + 63];
    let mut expected = Vec::new();
    for i in 0..n {
        let pos = offset + 16 * i;
        let item = seed.wrapping_add(i as u64);
        let tag = PATCH + i as u32;
        let mut writes = [(pos, item, 8), (pos + patch, u64::from(tag), 4)];
        if reversed && i == 0 {
            writes.reverse();
        }
        for (addr, value, len) in writes {
            bytes[addr..addr + len].copy_from_slice(&value.to_le_bytes()[..len]);
            expected.extend([BASE + addr as u64, value]);
        }
    }
    let mut sum = 0u64;
    for addr in (offset..offset + n * 16).step_by(8) {
        let value = u64::from_le_bytes(bytes[addr..addr + 8].try_into().unwrap());
        expected.extend([BASE + addr as u64, value]);
        sum = sum.wrapping_add(value);
    }
    expected.push(sum);
    expected
}

fn verify(mut job: Run, n: usize, patch: usize, reversed: bool) {
    assert_eq!(job.trace.len(), 4 * n);
    let mut outputs = Vec::new();
    for (i, access) in job.trace.into_iter().enumerate() {
        let (addr, value) = match access {
            Access::Store(a, v) if i < 2 * n => (a, v),
            Access::Load(a, v) if i >= 2 * n => (a, v),
            _ => panic!("wrong access kind at index {i}"),
        };
        assert_eq!(job.cx.width(addr).unwrap(), Width::W64);
        // Only the first pair of stores is exchanged in the mutant.
        let narrow = i < 2 * n && (i % 2 == 1) != (reversed && i < 2);
        assert_eq!(
            job.cx.width(value).unwrap(),
            if narrow { Width::W32 } else { Width::W64 }
        );
        outputs.extend([addr, value]);
    }
    outputs.push(job.sum);
    for offset in 0..64 {
        for seed in SAMPLES {
            let inputs = [
                (
                    SymbolKey::U64(0),
                    BitVec::from_u64(Width::new(6).unwrap(), offset).unwrap(),
                ),
                (
                    SymbolKey::U64(1),
                    BitVec::from_u64(Width::W64, seed).unwrap(),
                ),
            ];
            let result = job.cx.eval(&outputs, &inputs[..]).unwrap();
            let actual: Vec<_> = result.iter().map(|x| x.to_u64().unwrap()).collect();
            assert_eq!(actual, reference(n, patch, offset as usize, seed, reversed));
            if reversed {
                let original = reference(n, patch, offset as usize, seed, false);
                assert_ne!(actual[..4], original[..4]);
                assert_eq!(actual[4 * n..] != original[4 * n..], patch == 2);
                assert_eq!(actual.last() != original.last(), patch == 2);
            }
        }
    }
}

fn main() {
    println!("records,bytes,layout,batches,ops,trial,elapsed_ns,allocations,peak_bytes,steps,visits,memory_ops,expressions,checked_inputs,detected_mutants");
    for n in [4, 16, 64, 256] {
        for (patch, layout) in [(2, "overlap"), (10, "disjoint")] {
            let code = batches(n, patch, false);
            let fixture = run(&code);
            let expected = fixture.work;
            verify(fixture, n, patch as usize, false);
            verify(run(&batches(n, patch, true)), n, patch as usize, true);
            let job = || {
                let result = black_box(run(black_box(&code)));
                assert_eq!(result.work, expected);
            };
            let (_, heap) = meter::measure(job);
            assert_eq!(heap.live, 0);
            let ops = code.iter().map(|batch| batch.ops.len()).sum::<usize>();
            for trial in 1..=TRIALS {
                let start = Instant::now();
                job();
                let ns = start.elapsed().as_nanos();
                println!(
                    "{n},{},{layout},{},{ops},{trial},{ns},{},{},{},{},{},{},{},1",
                    16 * n,
                    code.len(),
                    heap.calls,
                    heap.peak,
                    expected.steps,
                    expected.visits,
                    expected.memory_ops,
                    expected.expressions,
                    64 * SAMPLES.len()
                );
            }
        }
    }
}

#[test]
fn reordered_stores_are_observable_even_when_the_bytes_match() {
    for patch in [2, 10] {
        for reversed in [false, true] {
            verify(
                run(&batches(4, patch, reversed)),
                4,
                patch as usize,
                reversed,
            );
        }
    }
}
