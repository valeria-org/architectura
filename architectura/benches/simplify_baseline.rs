use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use architectura::ir::{Fragment, RtlEmitter};
use architectura::simplify::{SimplifyConfig, SimplifyContext, SimplifyOutcome};
use architectura_core::{BinOp, ControlEffect, IrEmitter, RegisterDesc, UnOp};

struct CountingAllocator;

static ALLOCATION_CALLS: AtomicU64 = AtomicU64::new(0);
static ALLOCATED_BYTES: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATION_CALLS.fetch_add(1, Ordering::Relaxed);
        ALLOCATED_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        // SAFETY: this allocator forwards the unchanged layout to `System`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: `pointer` was returned by `System` for the same layout.
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCATION_CALLS.fetch_add(1, Ordering::Relaxed);
        ALLOCATED_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        // SAFETY: this allocator forwards the unchanged layout to `System`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATION_CALLS.fetch_add(1, Ordering::Relaxed);
        ALLOCATED_BYTES.fetch_add(new_size as u64, Ordering::Relaxed);
        // SAFETY: `pointer` and `layout` came from `System`; `new_size` is
        // forwarded unchanged.
        unsafe { System.realloc(pointer, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

#[derive(Clone, Copy)]
struct Metrics {
    elapsed_ns: u128,
    allocation_calls: u64,
    allocated_bytes: u64,
    input_nodes: usize,
    output_nodes: usize,
    node_visits: usize,
    reductions: usize,
}

fn register(cid: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(cid, 0xfe, bits)
}

fn scalar_fragment() -> Fragment {
    let mut emitter = RtlEmitter::new();
    let mut value = emitter.reg(register(0, 64));
    for _ in 0..128 {
        let zero = emitter.imm(0, 64);
        let added = emitter.binop(BinOp::Add, value, zero, 64);
        let equal = emitter.compare(architectura_core::CmpOp::Eq, added, added);
        value = emitter.select(equal, added, added);
    }
    emitter.write_reg(register(1, 64), value);
    emitter.finish_legacy(ControlEffect::FallThrough)
}

fn vector_lane_fragment() -> Fragment {
    let mut emitter = RtlEmitter::new();
    for lane in 0..64 {
        let value = emitter.reg(register(0x100 + lane, 8));
        let zero = emitter.imm(0, 8);
        let saturated = emitter.binop(BinOp::AddSatU, value, zero, 8);
        let all_ones = emitter.imm(u8::MAX.into(), 8);
        let masked = emitter.binop(BinOp::And, saturated, all_ones, 8);
        emitter.write_reg(register(0x200 + lane, 8), masked);
    }
    emitter.finish_legacy(ControlEffect::FallThrough)
}

fn crypto_arx_fragment() -> Fragment {
    let mut emitter = RtlEmitter::new();
    let mut a = emitter.reg(register(0x300, 32));
    let mut b = emitter.reg(register(0x301, 32));
    let mut c = emitter.reg(register(0x302, 32));
    let mut d = emitter.reg(register(0x303, 32));
    for round in 0..80_u64 {
        let count = emitter.imm((round % 31) + 1, 32);
        let zero = emitter.imm(0, 32);
        let sum = emitter.binop(BinOp::Add, a, b, 32);
        let rotated = emitter.binop(BinOp::Rol, sum, count, 32);
        let restored = emitter.binop(BinOp::Ror, rotated, count, 32);
        let xored = emitter.binop(BinOp::Xor, c, zero, 32);
        let next = emitter.binop(BinOp::Add, restored, xored, 32);
        a = b;
        b = c;
        c = d;
        d = next;
    }
    emitter.write_reg(register(0x310, 32), a);
    emitter.write_reg(register(0x311, 32), b);
    emitter.write_reg(register(0x312, 32), c);
    emitter.write_reg(register(0x313, 32), d);
    emitter.finish_legacy(ControlEffect::FallThrough)
}

fn large_generated_fragment() -> Fragment {
    let mut emitter = RtlEmitter::new();
    let mut roots = Vec::with_capacity(4_000);
    for index in 0..4_000_u32 {
        let value = emitter.reg(register(0x400 + (index % 16), 64));
        let salt = emitter.reg(register(0x500 + (index % 16), 64));
        let zero = emitter.imm(0, 64);
        let added = emitter.binop(BinOp::Add, value, zero, 64);
        let negated = emitter.unop(UnOp::Neg, added, 64);
        let restored = emitter.unop(UnOp::Neg, negated, 64);
        let salted = emitter.binop(BinOp::Add, restored, salt, 64);
        roots.push(emitter.binop(BinOp::Sub, salted, salt, 64));
    }
    let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
    fragment.external_roots = roots;
    fragment
}

fn run_once(input: &Fragment) -> Metrics {
    let mut fragment = input.clone();
    ALLOCATION_CALLS.store(0, Ordering::Relaxed);
    ALLOCATED_BYTES.store(0, Ordering::Relaxed);

    let start = Instant::now();
    let mut context = SimplifyContext::new(SimplifyConfig {
        max_iterations: 512,
        max_node_visits: input.nodes.len().saturating_mul(64).max(65_536),
        ..SimplifyConfig::default()
    });
    let report = context
        .simplify_fragment(&mut fragment)
        .expect("benchmark fragment must simplify");
    let elapsed_ns = start.elapsed().as_nanos();
    assert_eq!(report.outcome, SimplifyOutcome::Complete);

    let metrics = Metrics {
        elapsed_ns,
        allocation_calls: ALLOCATION_CALLS.load(Ordering::Relaxed),
        allocated_bytes: ALLOCATED_BYTES.load(Ordering::Relaxed),
        input_nodes: input.nodes.len(),
        output_nodes: fragment.nodes.len(),
        node_visits: report.stats.nodes_visited,
        reductions: report.stats.nodes_aliased
            + report.stats.nodes_replaced
            + report.stats.dead_nodes_eliminated,
    };
    black_box(fragment);
    metrics
}

fn benchmark(name: &str, input: Fragment) {
    input.validate().expect("benchmark input validates");
    let _warmup = run_once(&input);
    let mut samples = (0..9).map(|_| run_once(&input)).collect::<Vec<_>>();
    samples.sort_by_key(|sample| sample.elapsed_ns);
    let median = samples[samples.len() / 2];
    let reduction_ratio = if median.input_nodes == 0 {
        0.0
    } else {
        (median.input_nodes - median.output_nodes) as f64 / median.input_nodes as f64
    };
    println!(
        "{{\"case\":\"{name}\",\"median_ns\":{},\"allocation_calls\":{},\"allocated_bytes\":{},\"input_nodes\":{},\"output_nodes\":{},\"node_visits\":{},\"reductions\":{},\"reduction_ratio\":{reduction_ratio:.6}}}",
        median.elapsed_ns,
        median.allocation_calls,
        median.allocated_bytes,
        median.input_nodes,
        median.output_nodes,
        median.node_visits,
        median.reductions,
    );
}

fn main() {
    // `cargo test --all-targets` executes harness-free benches in the debug
    // profile. Keep that gate as a quick functional smoke check; only
    // `cargo bench` publishes the optimized median-of-nine measurements.
    if cfg!(debug_assertions) {
        let input = scalar_fragment();
        input.validate().expect("benchmark smoke input validates");
        let metrics = run_once(&input);
        assert!(metrics.output_nodes < metrics.input_nodes);
        return;
    }

    benchmark("scalar_mutation", scalar_fragment());
    benchmark("vector_lanes_64x8", vector_lane_fragment());
    benchmark("crypto_arx_80_rounds", crypto_arx_fragment());
    benchmark("large_generated_4000", large_generated_fragment());
}
