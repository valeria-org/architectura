use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::{BTreeSet, HashMap};
use std::env;
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use architectura::ir::{
    BasicBlock, BlockId, BlockValue, Fragment, Function, RtlEmitter, Terminator,
};
use architectura::record::ActionRecorder;
use architectura::simplify::{SimplifyConfig, SimplifyContext, SimplifyOutcome};
use architectura::symex::{
    build_symbolic_program_with_budget, execute, ExecutionConfig, PathBudgets, PathExit,
};
use architectura::x86::decode::{sem_index, IcedX86Decoder};
use architectura::x86::{profile_of, LONG64, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::vm::ImmExprRef::{Lane, Lit};
use architectura_core::vm::MicroOpRef::{
    BinOp as VmBinOp, Const, ReadOp, Return, Unroll, VExtract, VInsert, WriteOp,
};
use architectura_core::vm::{EffectSpec, SemProgram};
use architectura_core::{
    lookup, run_program_with_limits, BinOp, BinaryMode, ChoiceTemplate, ControlEffect,
    DecodeContext, DecodeFeature, Decoder, EnabledFeatures, FlowClass, InsnView, IrEmitter,
    LiftCtx, NoDecodeState, NoState, OperandView, RegisterDesc, ResourceLimits, SemEntry, UnOp,
};
use archsem_examples::{toy_cfg_block, TOY_MANIFEST, TOY_REGISTER};
use serde::Deserialize;

struct CountingAllocator;

static ALLOCATION_CALLS: AtomicU64 = AtomicU64::new(0);
static ALLOCATED_BYTES: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATION_CALLS.fetch_add(1, Ordering::Relaxed);
        ALLOCATED_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        // SAFETY: the unchanged layout is forwarded to the system allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: `pointer` was allocated by `System` with this layout.
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCATION_CALLS.fetch_add(1, Ordering::Relaxed);
        ALLOCATED_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        // SAFETY: the unchanged layout is forwarded to the system allocator.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATION_CALLS.fetch_add(1, Ordering::Relaxed);
        ALLOCATED_BYTES.fetch_add(new_size as u64, Ordering::Relaxed);
        // SAFETY: `pointer` and `layout` came from `System`; the new size is
        // forwarded unchanged.
        unsafe { System.realloc(pointer, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

const BASELINE_JSON: &str = include_str!("../baselines/semantics_pipeline.json");
const BASELINE_SCHEMA: &str = "archsem-performance-baseline";
const BASELINE_SCHEMA_MAJOR: u32 = 1;
const WORKLOAD_REVISION: u32 = 2;

const DECODE_REPETITIONS: u64 = 64;
const VM_REPETITIONS: u64 = 32;
const RTL_OUTPUTS: u64 = 256;
const REPLAY_REPETITIONS: u64 = 32;
const SYMEX_REPETITIONS: u64 = 8;
const BENCHMARK_SAMPLES: usize = 7;

const X86_CORPUS: &[&[u8]] = &[
    &[0x48, 0x01, 0xd8],       // ADD RAX, RBX
    &[0x48, 0x31, 0xc0],       // XOR RAX, RAX
    &[0x48, 0x0f, 0xaf, 0xc3], // IMUL RAX, RBX
    &[0x48, 0x8b, 0x43, 0x08], // MOV RAX, [RBX+8]
    &[0x48, 0xd3, 0xc0],       // ROL RAX, CL
    &[0xc5, 0xf1, 0xfe, 0xc2], // VPADDD XMM0, XMM1, XMM2
];

static VM_PROGRAM: SemProgram = SemProgram::new(
    5,
    &[
        ReadOp {
            dst: 0,
            op: 0,
            w: Lit(512),
        },
        Const {
            dst: 1,
            val: Lit(0),
            w: Lit(512),
        },
        Unroll {
            count: Lit(64),
            body: &[
                VExtract {
                    dst: 2,
                    vec: 0,
                    lane: Lane,
                    elem_bits: Lit(8),
                },
                Const {
                    dst: 3,
                    val: Lit(1),
                    w: Lit(8),
                },
                VmBinOp {
                    dst: 4,
                    op: BinOp::Add,
                    a: 2,
                    b: 3,
                    w: Lit(8),
                },
                VInsert {
                    dst: 1,
                    vec: 1,
                    elem: 4,
                    lane: Lane,
                },
            ],
        },
        WriteOp { op: 1, src: 1 },
        Return(EffectSpec::FallThrough),
    ],
);
static VM_ENTRY: SemEntry = SemEntry::native("BENCH_VM");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    DecodeLift,
    VmInterpret,
    RtlBuild,
    Optimize,
    Replay,
    BoundedSymex,
}

impl Stage {
    const ALL: [Self; 6] = [
        Self::DecodeLift,
        Self::VmInterpret,
        Self::RtlBuild,
        Self::Optimize,
        Self::Replay,
        Self::BoundedSymex,
    ];

    const fn name(self) -> &'static str {
        match self {
            Self::DecodeLift => "decode_lift",
            Self::VmInterpret => "vm_interpret",
            Self::RtlBuild => "rtl_build",
            Self::Optimize => "optimize",
            Self::Replay => "replay",
            Self::BoundedSymex => "bounded_symex",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WorkMetrics {
    items: u64,
    work_units: u64,
    output_units: u64,
    checksum: u64,
}

#[derive(Clone, Copy, Debug)]
struct Sample {
    metrics: WorkMetrics,
    elapsed_ns: u128,
    allocation_calls: u64,
    allocated_bytes: u64,
}

#[derive(Debug, Deserialize)]
struct BaselineFile {
    schema: String,
    schema_major: u32,
    workload_revision: u32,
    stages: Vec<StageBaseline>,
}

#[derive(Debug, Deserialize)]
struct StageBaseline {
    name: String,
    expected_items: u64,
    min_work_units: u64,
    max_work_units: u64,
    min_output_units: u64,
    max_output_units: u64,
    expected_checksum: String,
    max_allocation_calls: u64,
    max_allocated_bytes: u64,
}

#[derive(Clone, Copy)]
struct VmBenchInsn;

impl InsnView for VmBenchInsn {
    fn operand_count(&self) -> usize {
        2
    }

    fn operand(&self, index: usize) -> OperandView {
        let cid = match index {
            0 => architectura::x86::regmap::VEC_BASE,
            1 => architectura::x86::regmap::VEC_BASE + 1,
            _ => panic!("VM benchmark operand {index} is out of bounds"),
        };
        OperandView::Register(RegisterDesc::physical(
            cid,
            architectura::x86::regmap::ARCH,
            512,
        ))
    }

    fn operand_width(&self) -> u16 {
        512
    }

    fn vector_shape(&self) -> Option<(u16, u16)> {
        Some((8, 64))
    }

    fn flow_control(&self) -> FlowClass {
        FlowClass::Sequential
    }

    fn byte_len(&self) -> usize {
        4
    }

    fn address(&self) -> u64 {
        0x4000
    }

    fn next_address(&self) -> u64 {
        0x4004
    }
}

struct Workloads {
    decode_context: DecodeContext<NoDecodeState>,
    vm_expansion_ops: u64,
    optimize_input: Fragment,
    replay_input: Fragment,
    symex_function: Function,
}

impl Workloads {
    fn new() -> Self {
        let decode_context = DecodeContext::for_manifest(
            &X86_MANIFEST,
            LONG64,
            EnabledFeatures::try_from_iter(
                (0..X86_MANIFEST.extensions.len()).map(|id| {
                    DecodeFeature(u16::try_from(id).expect("x86 extension count fits u16"))
                }),
                &ResourceLimits::STANDARD,
            )
            .expect("x86 feature set is bounded"),
            NoDecodeState,
            &ResourceLimits::STANDARD,
        )
        .expect("x86 decode context is valid");
        let vm_expansion_ops = VM_PROGRAM
            .verify_for_insn(&VmBenchInsn, &VM_ENTRY)
            .expect("VM benchmark program verifies concretely")
            .expansion_ops;
        let optimize_input = build_redundant_fragment();
        let replay_input = optimize_for_replay(&optimize_input);
        let symex_function = build_symex_function();
        Self {
            decode_context,
            vm_expansion_ops,
            optimize_input,
            replay_input,
            symex_function,
        }
    }

    fn run(&self, stage: Stage) -> WorkMetrics {
        match stage {
            Stage::DecodeLift => self.decode_lift(),
            Stage::VmInterpret => self.vm_interpret(),
            Stage::RtlBuild => self.rtl_build(),
            Stage::Optimize => self.optimize(),
            Stage::Replay => self.replay(),
            Stage::BoundedSymex => self.bounded_symex(),
        }
    }

    fn decode_lift(&self) -> WorkMetrics {
        let mut checksum = fnv_start();
        let mut actions = 0_u64;
        for repetition in 0..DECODE_REPETITIONS {
            for (case, bytes) in X86_CORPUS.iter().enumerate() {
                let ordinal = repetition * X86_CORPUS.len() as u64 + case as u64;
                let address = 0x1000 + ordinal * 16;
                let instruction = IcedX86Decoder
                    .decode(bytes, address, &self.decode_context)
                    .expect("benchmark x86 instruction decodes")
                    .instruction;
                let index = sem_index(instruction.instruction())
                    .expect("benchmark x86 instruction has a semantic row");
                let entry = lookup(X86_SEMANTICS, index).expect("semantic index remains valid");
                let mut recorder = ActionRecorder::new();
                let mut state = NoState;
                let control = {
                    let mut context = LiftCtx {
                        emitter: &mut recorder,
                        arch: &X86_MANIFEST,
                        mode: LONG64,
                        profile: profile_of(LONG64).expect("long mode profile"),
                        insn_va: instruction.address(),
                        next_va: instruction.next_address(),
                        image: None,
                        binary_mode: BinaryMode::Image,
                        arch_state: &mut state,
                    };
                    architectura::x86::lift_with_limits(
                        &mut context,
                        &instruction,
                        entry,
                        &ResourceLimits::STANDARD,
                    )
                    .expect("benchmark x86 semantics lift")
                };
                let emitted = recorder.actions.len() as u64;
                actions += emitted;
                checksum = fnv_mix(checksum, u64::from(index.get()));
                checksum = fnv_mix(checksum, bytes.len() as u64);
                checksum = fnv_mix(checksum, emitted);
                black_box((control, recorder));
            }
        }
        let items = DECODE_REPETITIONS * X86_CORPUS.len() as u64;
        WorkMetrics {
            items,
            work_units: items + actions,
            output_units: actions,
            checksum,
        }
    }

    fn vm_interpret(&self) -> WorkMetrics {
        let instruction = VmBenchInsn;
        let mut checksum = fnv_start();
        let mut actions = 0_u64;
        for _ in 0..VM_REPETITIONS {
            let mut recorder = ActionRecorder::new();
            let mut state = NoState;
            let control = {
                let mut context = LiftCtx {
                    emitter: &mut recorder,
                    arch: &X86_MANIFEST,
                    mode: LONG64,
                    profile: profile_of(LONG64).expect("long mode profile"),
                    insn_va: instruction.address(),
                    next_va: instruction.next_address(),
                    image: None,
                    binary_mode: BinaryMode::Image,
                    arch_state: &mut state,
                };
                run_program_with_limits(
                    &VM_PROGRAM,
                    &mut context,
                    &instruction,
                    &VM_ENTRY,
                    &ResourceLimits::STANDARD,
                )
                .expect("VM benchmark program interprets")
            };
            let emitted = recorder.actions.len() as u64;
            actions += emitted;
            checksum = fnv_mix(checksum, emitted);
            black_box((control, recorder));
        }
        WorkMetrics {
            items: VM_REPETITIONS,
            work_units: self.vm_expansion_ops * VM_REPETITIONS,
            output_units: actions,
            checksum,
        }
    }

    fn rtl_build(&self) -> WorkMetrics {
        let fragment = build_redundant_fragment();
        let nodes = fragment.nodes.len() as u64;
        let events = fragment.events().count() as u64;
        let checksum = fnv_mix(fnv_mix(fnv_start(), nodes), events);
        black_box(fragment);
        WorkMetrics {
            items: RTL_OUTPUTS,
            work_units: nodes,
            output_units: events,
            checksum,
        }
    }

    fn optimize(&self) -> WorkMetrics {
        let mut fragment = self.optimize_input.clone();
        let input_nodes = fragment.nodes.len();
        let mut context = SimplifyContext::new(SimplifyConfig {
            max_iterations: 64,
            max_node_visits: input_nodes.saturating_mul(16),
            ..SimplifyConfig::default()
        });
        let report = context
            .simplify_fragment(&mut fragment)
            .expect("benchmark RTL simplifies within its budget");
        assert_eq!(report.outcome, SimplifyOutcome::Complete);
        let output_nodes = fragment.nodes.len() as u64;
        let reductions = report.stats.nodes_aliased
            + report.stats.nodes_replaced
            + report.stats.dead_nodes_eliminated;
        let mut checksum = fnv_start();
        checksum = fnv_mix(checksum, input_nodes as u64);
        checksum = fnv_mix(checksum, output_nodes);
        checksum = fnv_mix(checksum, report.stats.iterations as u64);
        checksum = fnv_mix(checksum, reductions as u64);
        let nodes_visited = report.stats.nodes_visited as u64;
        black_box((fragment, report));
        WorkMetrics {
            items: RTL_OUTPUTS,
            work_units: nodes_visited,
            output_units: output_nodes,
            checksum,
        }
    }

    fn replay(&self) -> WorkMetrics {
        let mut checksum = fnv_start();
        let mut replayed_events = 0_u64;
        for _ in 0..REPLAY_REPETITIONS {
            let mut recorder = ActionRecorder::new();
            let control = self
                .replay_input
                .replay(&mut recorder)
                .expect("optimized benchmark RTL replays");
            let record = recorder
                .finish(control)
                .expect("replayed benchmark record is complete");
            record
                .validate()
                .expect("replayed benchmark record validates");
            let events = record.events().len() as u64;
            replayed_events += events;
            checksum = fnv_mix(checksum, events);
            black_box(record);
        }
        WorkMetrics {
            items: REPLAY_REPETITIONS,
            work_units: self.replay_input.nodes.len() as u64 * REPLAY_REPETITIONS,
            output_units: replayed_events,
            checksum,
        }
    }

    fn bounded_symex(&self) -> WorkMetrics {
        let mut checksum = fnv_start();
        let mut steps = 0_u64;
        let mut paths = 0_u64;
        for _ in 0..SYMEX_REPETITIONS {
            let mut program =
                build_symbolic_program_with_budget(&self.symex_function, &TOY_MANIFEST, 8 * 1024)
                    .expect("benchmark CFG lowers to bounded symbolic form");
            let config = ExecutionConfig {
                paths: PathBudgets {
                    max_steps_per_path: 64,
                    max_paths: 16,
                    max_block_visits_per_path: 2,
                },
                ..ExecutionConfig::default()
            };
            let report = execute(&mut program, &config, &HashMap::new());
            assert_eq!(report.paths.len(), 8);
            assert!(report
                .paths
                .iter()
                .all(|path| matches!(path.exit, PathExit::Return { .. })));
            assert_eq!(report.stats.budget_exits, 0);
            steps += report.stats.steps as u64;
            paths += report.stats.paths_completed as u64;
            checksum = fnv_mix(checksum, report.stats.steps as u64);
            checksum = fnv_mix(checksum, report.stats.forks as u64);
            checksum = fnv_mix(checksum, report.stats.paths_completed as u64);
            black_box(report);
        }
        WorkMetrics {
            items: SYMEX_REPETITIONS,
            work_units: steps,
            output_units: paths,
            checksum,
        }
    }
}

fn register(cid: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(cid, 0xfe, bits)
}

fn build_redundant_fragment() -> Fragment {
    let mut emitter = RtlEmitter::new();
    for index in 0..RTL_OUTPUTS as u32 {
        let value = emitter.reg(register(index % 16, 64));
        let salt = emitter.reg(register(0x100 + index % 16, 64));
        let zero = emitter.imm(0, 64);
        let added = emitter.binop(BinOp::Add, value, zero, 64);
        let negated = emitter.unop(UnOp::Neg, added, 64);
        let restored = emitter.unop(UnOp::Neg, negated, 64);
        let xored = emitter.binop(BinOp::Xor, restored, zero, 64);
        let salted = emitter.binop(BinOp::Add, xored, salt, 64);
        let unsalted = emitter.binop(BinOp::Sub, salted, salt, 64);
        let equal = emitter.compare(architectura_core::CmpOp::Eq, unsalted, unsalted);
        let selected = emitter.select(equal, unsalted, unsalted);
        emitter.write_reg(register(0x1000 + index, 64), selected);
    }
    let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
    fragment
        .validate()
        .expect("generated benchmark RTL validates");
    fragment
}

fn optimize_for_replay(input: &Fragment) -> Fragment {
    let mut fragment = input.clone();
    let mut context = SimplifyContext::new(SimplifyConfig {
        max_iterations: 64,
        max_node_visits: input.nodes.len().saturating_mul(16),
        ..SimplifyConfig::default()
    });
    let report = context
        .simplify_fragment(&mut fragment)
        .expect("replay fixture simplifies");
    assert_eq!(report.outcome, SimplifyOutcome::Complete);
    fragment.validate().expect("optimized replay RTL validates");
    fragment
}

fn branch_block(id: u32, taken: u32, fallthrough: u32) -> BasicBlock {
    let mut emitter = RtlEmitter::new();
    let mut value = emitter.reg(TOY_REGISTER);
    for round in 0..8_u64 {
        let addend = emitter.imm(u64::from(id) + round + 1, 64);
        value = emitter.binop(BinOp::Add, value, addend, 64);
    }
    emitter.write_reg(TOY_REGISTER, value);
    let condition = emitter.choice(ChoiceTemplate::unspecified().resolve(1));
    let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
    let mut block = BasicBlock::new(BlockId(id), 0x8000 + u64::from(id) * 0x10);
    block.fragments.push(fragment);
    block.terminator = Terminator::Branch {
        condition: Some(BlockValue {
            fragment: 0,
            value: condition,
        }),
        taken: toy_cfg_block(BlockId(taken)).expect("toy taken edge materializes"),
        fallthrough: toy_cfg_block(BlockId(fallthrough))
            .expect("toy fallthrough edge materializes"),
    };
    block
}

fn return_block(id: u32) -> BasicBlock {
    let mut emitter = RtlEmitter::new();
    let input = emitter.reg(TOY_REGISTER);
    let zero = emitter.imm(0, 64);
    let value = emitter.binop(BinOp::Add, input, zero, 64);
    emitter.write_reg(TOY_REGISTER, value);
    let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
    let mut block = BasicBlock::new(BlockId(id), 0x8000 + u64::from(id) * 0x10);
    block.fragments.push(fragment);
    block.terminator = Terminator::Return { target: None };
    block
}

fn build_symex_function() -> Function {
    let mut function = Function::new(BlockId(0));
    for block in [
        branch_block(0, 1, 2),
        branch_block(1, 3, 4),
        branch_block(2, 5, 6),
        branch_block(3, 7, 8),
        branch_block(4, 9, 10),
        branch_block(5, 11, 12),
        branch_block(6, 13, 14),
        return_block(7),
        return_block(8),
        return_block(9),
        return_block(10),
        return_block(11),
        return_block(12),
        return_block(13),
        return_block(14),
    ] {
        assert!(function.insert_block(block).is_none());
    }
    function
        .mark_complete()
        .expect("benchmark CFG is complete and valid");
    function
}

fn fnv_start() -> u64 {
    0xcbf2_9ce4_8422_2325
}

fn fnv_mix(mut hash: u64, value: u64) -> u64 {
    for byte in value.to_le_bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    hash
}

fn reset_allocations() {
    ALLOCATION_CALLS.store(0, Ordering::Relaxed);
    ALLOCATED_BYTES.store(0, Ordering::Relaxed);
}

fn sample(workloads: &Workloads, stage: Stage) -> Sample {
    reset_allocations();
    let start = Instant::now();
    let metrics = workloads.run(stage);
    let elapsed_ns = start.elapsed().as_nanos();
    Sample {
        metrics,
        elapsed_ns,
        allocation_calls: ALLOCATION_CALLS.load(Ordering::Relaxed),
        allocated_bytes: ALLOCATED_BYTES.load(Ordering::Relaxed),
    }
}

fn baseline() -> BaselineFile {
    let baseline: BaselineFile =
        serde_json::from_str(BASELINE_JSON).expect("performance baseline JSON is valid");
    assert_eq!(baseline.schema, BASELINE_SCHEMA);
    assert_eq!(baseline.schema_major, BASELINE_SCHEMA_MAJOR);
    assert_eq!(baseline.workload_revision, WORKLOAD_REVISION);
    let names = baseline
        .stages
        .iter()
        .map(|stage| stage.name.as_str())
        .collect::<BTreeSet<_>>();
    assert_eq!(names.len(), Stage::ALL.len());
    for stage in Stage::ALL {
        assert!(
            names.contains(stage.name()),
            "missing {} baseline",
            stage.name()
        );
    }
    baseline
}

fn assert_baseline(stage: Stage, sample: &Sample, baseline: &BaselineFile) {
    let expected = baseline
        .stages
        .iter()
        .find(|entry| entry.name == stage.name())
        .expect("stage baseline exists");
    let metrics = sample.metrics;
    assert_eq!(
        metrics.items,
        expected.expected_items,
        "{} workload cardinality changed",
        stage.name()
    );
    assert!(
        (expected.min_work_units..=expected.max_work_units).contains(&metrics.work_units),
        "{} work units {} outside reviewed range {}..={}",
        stage.name(),
        metrics.work_units,
        expected.min_work_units,
        expected.max_work_units
    );
    assert!(
        (expected.min_output_units..=expected.max_output_units).contains(&metrics.output_units),
        "{} output units {} outside reviewed range {}..={}",
        stage.name(),
        metrics.output_units,
        expected.min_output_units,
        expected.max_output_units
    );
    assert_eq!(
        format!("{:016x}", metrics.checksum),
        expected.expected_checksum,
        "{} deterministic workload checksum changed",
        stage.name()
    );
    assert!(
        sample.allocation_calls <= expected.max_allocation_calls,
        "{} allocation calls {} exceed reviewed ceiling {}",
        stage.name(),
        sample.allocation_calls,
        expected.max_allocation_calls
    );
    assert!(
        sample.allocated_bytes <= expected.max_allocated_bytes,
        "{} allocated bytes {} exceed reviewed ceiling {}",
        stage.name(),
        sample.allocated_bytes,
        expected.max_allocated_bytes
    );
}

fn print_sample(stage: Stage, mode: &str, sample: &Sample) {
    let per_item = sample.elapsed_ns as f64 / sample.metrics.items.max(1) as f64;
    println!(
        "{{\"schema\":\"archsem-performance-measurement\",\"stage\":\"{}\",\"mode\":\"{mode}\",\"elapsed_ns\":{},\"ns_per_item\":{per_item:.3},\"items\":{},\"work_units\":{},\"output_units\":{},\"checksum\":\"{:016x}\",\"allocation_calls\":{},\"allocated_bytes\":{}}}",
        stage.name(),
        sample.elapsed_ns,
        sample.metrics.items,
        sample.metrics.work_units,
        sample.metrics.output_units,
        sample.metrics.checksum,
        sample.allocation_calls,
        sample.allocated_bytes,
    );
}

fn check(workloads: &Workloads) {
    let baseline = baseline();
    for stage in Stage::ALL {
        // As `benchmark` does: process-wide one-time setup (such as bitwright's rule corpus,
        // built on first use) is not the stage's work.
        black_box(sample(workloads, stage));
        let measured = sample(workloads, stage);
        assert_baseline(stage, &measured, &baseline);
        print_sample(stage, "check", &measured);
    }
}

fn calibrate(workloads: &Workloads) {
    for stage in Stage::ALL {
        print_sample(stage, "calibrate", &sample(workloads, stage));
    }
}

fn benchmark(workloads: &Workloads) {
    let baseline = baseline();
    for stage in Stage::ALL {
        black_box(sample(workloads, stage));
        let mut samples = (0..BENCHMARK_SAMPLES)
            .map(|_| sample(workloads, stage))
            .collect::<Vec<_>>();
        let metrics = samples[0].metrics;
        assert!(samples.iter().all(|sample| sample.metrics == metrics));
        samples.sort_by_key(|sample| sample.elapsed_ns);
        let median = samples[samples.len() / 2];
        assert_baseline(stage, &median, &baseline);
        print_sample(stage, "benchmark", &median);
    }
}

fn main() {
    let arguments = env::args().skip(1).collect::<Vec<_>>();
    for argument in &arguments {
        assert!(
            matches!(argument.as_str(), "--bench" | "--check" | "--calibrate"),
            "unknown benchmark argument {argument}"
        );
    }
    let workloads = Workloads::new();
    if arguments.iter().any(|argument| argument == "--calibrate") {
        calibrate(&workloads);
    } else if cfg!(debug_assertions) || arguments.iter().any(|argument| argument == "--check") {
        check(&workloads);
    } else {
        benchmark(&workloads);
    }
}
