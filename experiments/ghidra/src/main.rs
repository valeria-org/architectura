//! Generate independent, concrete one-instruction comparisons. The wire format
//! belongs to this experiment alone. Instruction bytes are little endian. Wire integers are big endian.
use architectura::arm64::{
    self,
    decode::{
        conditional_branch_metadata, sem_index, ConditionalBranchPredicate, Farm64Decoder, FarmInsn,
    },
    regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::core::{
    AddrSpace, BinaryMode, CmpOp, ControlDelayPlan, ControlDestination, ControlGuard,
    ControlTarget, DecodeContext, DecodeTransitionIntent, Decoder, EnabledFeatures, FaultClass,
    FaultKind, FaultTrigger, FlowClass, IndexedRegisterBank, InsnView, IrEmitter, LiftCtx,
    LiftError, MemoryAccessRequest, MemoryEndian, NoDecodeState, NoState, ResourceLimits,
    SemanticControl, SemanticFidelity, ValidatedInsn,
};
use architectura::pcode::{InstructionBatch, Language, PcodeEmitter, Space, Varnode};
use architectura::reference::{
    aarch64_guest::MemoryPolicy, BitVector, ConcreteControl, ConcreteEnvironment, ExecutionEvent,
    FaultInjectingEnvironment, MemoryAccessKind, NthMemoryFault, ReferenceCompletion,
    ReferenceEmitter, ReferenceEmitterConfig, ReferenceTraceEvent,
};
use std::hint::black_box;
use std::io::{self, Write};
use std::num::NonZeroUsize;
use std::time::Instant;

const PC: u64 = 0x1000;
const DATA: u64 = 0x2000;
const ABORT: FaultKind = FaultKind::new("data_abort", FaultTrigger::Page, FaultClass::Fault);
const TRIALS: u32 = 64;
const MEM: [u8; 16] = *b"0123456789ABCDEF";

// Zero word identifies independent callback tests with no machine encoding.
#[derive(Clone, Copy, Debug)]
enum Input {
    Word(u32),
    GuardedLoad,
    GuardedStore,
    GuardedParent,
    Snapshot,
    Narrow,
    Ordered,
}

fn emit<E: IrEmitter>(
    e: &mut E,
    input: Input,
    decoded: Option<&FarmInsn>,
) -> Result<SemanticControl<E::Value>, LiftError> {
    let x = |n| regmap::gpr(n, 64);
    let request = || MemoryAccessRequest::new(AddrSpace::Data, 64, 8, 8, MemoryEndian::Little);
    if let Some(insn) = decoded {
        let mut ctx = LiftCtx {
            emitter: e,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: arm64::profile_of(A64).unwrap(),
            insn_va: PC,
            next_va: PC + 4,
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        };
        let native = insn.instruction();
        if let Some(index) = sem_index(native) {
            return arm64::lift_checked(&mut ctx, insn, &ARM64_SEMANTICS[usize::from(index.get())]);
        }
        // Pure branch edges are decoder metadata, outside the semantic table.
        let validated = ValidatedInsn::new(
            ctx.arch,
            ctx.mode,
            &ctx.profile,
            insn,
            &ResourceLimits::STANDARD,
        )?;
        validated.validate_lift_addresses(ctx.insn_va, ctx.next_va)?;
        ctx.emitter.begin_instruction();
        let same = DecodeTransitionIntent::Preserve;
        if let Some(branch) = conditional_branch_metadata(native) {
            let pred = match branch.predicate {
                ConditionalBranchPredicate::Flags(c) => ctx.eval_cond(c),
                ConditionalBranchPredicate::Zero {
                    value_operand,
                    taken_when_zero,
                } => {
                    let i = usize::from(value_operand);
                    let width = ctx.operand_bits(&validated, i);
                    let value = ctx.read_operand(&validated, i, width);
                    let zero = ctx.emitter.imm(0, width);
                    ctx.emitter.compare(
                        if taken_when_zero {
                            CmpOp::Eq
                        } else {
                            CmpOp::Ne
                        },
                        value,
                        zero,
                    )
                }
                _ => panic!("unhandled fixture predicate"),
            };
            return Ok(SemanticControl::branch(
                pred,
                ControlTarget::Direct(branch.taken),
                same,
                ControlTarget::Direct(branch.fallthrough),
                same,
                ControlDelayPlan::None,
                SemanticFidelity::UNKNOWN,
            )
            .unwrap());
        }
        assert_eq!(insn.flow_control(), FlowClass::UnconditionalBranch);
        return Ok(SemanticControl::jump(
            ControlTarget::Direct(native.near_branch_target()),
            same,
            architectura::core::ControlSchedule::InstructionBoundary,
            SemanticFidelity::UNKNOWN,
        )
        .unwrap());
    }
    e.begin_instruction();
    match input {
        Input::GuardedLoad => {
            let addr = e.reg(x(1));
            let pred = e.reg(regmap::flag(regmap::Z));
            let value = e.load_cond(addr, pred, request().conventional_guarded_load());
            let wide = e.zext(value, 64);
            e.write_reg(x(0), wide);
        }
        Input::GuardedStore => {
            let addr = e.reg(x(1));
            let pred = e.reg(regmap::flag(regmap::Z));
            let value = e.imm(255, 8);
            e.store_cond(addr, value, pred, request().conventional_guarded_store());
        }
        Input::GuardedParent => {
            let pred = e.reg(regmap::flag(regmap::Z));
            let small = e.imm(0x87654321, 32);
            e.write_reg_cond_with_parent(
                regmap::gpr(0, 32),
                small,
                pred,
                64,
                architectura::core::FormRegisterWriteExtension::ZeroExtend,
            );
        }
        Input::Snapshot => {
            let old = e.reg(x(1));
            let new = e.reg(x(2));
            e.write_reg(x(1), new);
            e.write_reg(x(2), old);
        }
        Input::Narrow => {
            let n = e.reg(x(2));
            let tiny = e.trunc(n, 5);
            let wide = e.sext(tiny, 64);
            e.write_reg(x(0), wide);
        }
        Input::Ordered => {
            let addr = e.reg(x(1));
            let old = e.load(addr.clone(), request());
            let inc = e.imm(1, 8);
            let value = e.binop(architectura::core::BinOp::Add, old, inc, 8);
            e.store(addr, value, request());
        }
        Input::Word(_) => unreachable!(),
    }
    Ok(
        SemanticControl::fallthrough(DecodeTransitionIntent::Preserve, SemanticFidelity::UNKNOWN)
            .unwrap(),
    )
}

fn next_pc(control: &ConcreteControl) -> u64 {
    let edge = if let Some(call) = control.call() {
        call.target()
    } else {
        control
            .edges()
            .unwrap()
            .successors()
            .iter()
            .find(|e| match e.guard() {
                ControlGuard::Always => true,
                ControlGuard::When(pred) => !pred.is_zero(),
                ControlGuard::Unless(pred) => pred.is_zero(),
                _ => panic!("unexpected guard"),
            })
            .unwrap()
    };
    match edge.destination() {
        ControlDestination::Target(ControlTarget::Direct(addr)) => *addr,
        ControlDestination::Target(ControlTarget::Indirect(v)) => v.low_u64(),
        ControlDestination::Target(ControlTarget::NextInstruction) => PC + 4,
        _ => panic!("unexpected destination"),
    }
}

struct Sample {
    word: u32,
    inject: bool,
    initial: [u64; 36],
    expected: [u64; 36],
    pc: u64,
    fault: bool,
    accesses: Vec<(bool, u64, u16)>,
    memory: [u8; 16],
    batch: InstructionBatch,
}

fn sample(
    input: Input,
    seed: u64,
    inject: bool,
    decode: &DecodeContext<NoDecodeState>,
) -> (Sample, u128) {
    let (word, decoded) = match input {
        Input::Word(word) => (
            word,
            Some(
                Farm64Decoder
                    .decode(&word.to_le_bytes(), PC, decode)
                    .unwrap()
                    .instruction,
            ),
        ),
        _ => (0, None),
    };
    let export = || {
        let mut sink = PcodeEmitter::new(Language::AARCH64_LE);
        let control = emit(&mut sink, input, decoded.as_ref())
            .unwrap_or_else(|e| panic!("{input:x?}: {e:?}"));
        if matches!(input, Input::GuardedParent) {
            let bank = IndexedRegisterBank::new(regmap::gpr(3, 32).id, 2, 1, 32).unwrap();
            let index = sink.reg(regmap::flag(regmap::Z));
            let value = sink.imm(0xdead_beef, 32);
            sink.write_indexed_register(bank, index, value);
        }
        sink.finish(PC, 4, control)
            .unwrap_or_else(|e| panic!("{input:x?}: {e}"))
    };
    let batch = export();
    let start = Instant::now();
    for _ in 0..TRIALS {
        black_box(export());
    }
    let nanos = start.elapsed().as_nanos();

    let mut env = ConcreteEnvironment::new()
        .with_arm64_memory(MemoryPolicy {
            endian: MemoryEndian::Little,
            enforce_sp_alignment: false,
            enforce_zt_alignment: false,
            address_mask: u64::MAX,
            mops: None,
        })
        .unwrap();
    let bv = |value, bits| BitVector::from_u64(value, bits).unwrap();
    let mut initial = std::array::from_fn(|i| (i as u64 + 1) * 0x0102_0304_0506_0708);
    initial[0] = if seed == 0 { 0 } else { u64::MAX };
    initial[1] = DATA;
    initial[2] = if seed == 0 {
        0x7fff_ffff_ffff_fff0
    } else {
        u64::MAX
    };
    initial[30] = 0x3000;
    for (i, v) in initial[..32].iter().enumerate() {
        for bits in [8, 16, 32, 64] {
            env.set_register(regmap::gpr(i as u32, bits), bv(*v, bits))
                .unwrap();
        }
    }
    // Exercise both EQ outcomes and distinguish Z from every other flag.
    let nzcv = if seed == 0 {
        [0, 1, 1, 0]
    } else {
        [0, 0, 1, 1]
    };
    initial[32..].copy_from_slice(&nzcv);
    for (i, v) in nzcv.iter().enumerate() {
        env.set_register(regmap::flag(regmap::N + i as u32), bv(*v, 1))
            .unwrap();
    }
    env.initialize_memory_bytes(AddrSpace::Data, &bv(DATA, 64), &MEM)
        .unwrap();
    let injection = NthMemoryFault::any(
        NonZeroUsize::new(if inject { 1 } else { usize::MAX }).unwrap(),
        ABORT,
    );
    let mut env = FaultInjectingEnvironment::new(env, injection);
    let mut reference = ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
    let control = emit(&mut reference, input, decoded.as_ref());
    if matches!(input, Input::GuardedParent) {
        // Select a concrete destination independently of the scatter expansion.
        let value = reference.imm(0xdead_beef, 32);
        reference.write_reg_with_parent(
            regmap::gpr(3 + nzcv[1] as u32, 32),
            value,
            64,
            architectura::core::FormRegisterWriteExtension::ZeroExtend,
        );
    }
    let execution = reference.finish_vm(control);
    let (pc, fault) = match execution
        .completion
        .unwrap_or_else(|e| panic!("{input:x?}: {e:?}"))
    {
        ReferenceCompletion::Control(c) => (next_pc(&c), false),
        ReferenceCompletion::ArchitecturalExit(e) if e.kind == ABORT => (PC, true),
        other => panic!("unexpected completion {other:?}"),
    };
    let mut accesses = vec![];
    for event in execution.outcome.events {
        match event {
            ExecutionEvent::MemoryLoad {
                address, request, ..
            } => accesses.push((true, address.low_u64(), request.data_width_bits / 8)),
            ExecutionEvent::MemoryStore(d) => {
                accesses.push((false, d.address.low_u64(), d.request.data_width_bits / 8))
            }
            _ => {}
        }
    }
    for event in execution.trace {
        if let ReferenceTraceEvent::MemoryFault {
            access,
            address,
            request,
            ..
        } = event
        {
            accesses.push((
                access == MemoryAccessKind::Load,
                address.low_u64(),
                request.data_width_bits / 8,
            ));
        }
    }
    assert_eq!(accesses.len(), env.selected_accesses());
    let env = env.into_inner();
    let expected = std::array::from_fn(|i| {
        let reg = if i < 32 {
            regmap::gpr(i as u32, 64)
        } else {
            regmap::flag(regmap::N + (i - 32) as u32)
        };
        env.register(reg).unwrap().low_u64()
    });
    let memory = std::array::from_fn(|i| {
        env.memory_byte(AddrSpace::Data, &bv(DATA + i as u64, 64))
            .unwrap()
    });
    (
        Sample {
            word,
            inject,
            initial,
            expected,
            pc,
            fault,
            accesses,
            memory,
            batch,
        },
        nanos,
    )
}

fn node(w: &mut Vec<u8>, v: Varnode) {
    let space = match v.space {
        Space::Const => 0,
        Space::Register => 1,
        Space::Unique => 2,
        Space::Ram => 3,
    };
    w.extend([space, v.size_bytes]);
    w.extend(v.offset.to_be_bytes());
}

fn serialize(samples: &[Sample]) -> Vec<u8> {
    let mut w = Vec::from(*b"APC1");
    w.extend((samples.len() as u32).to_be_bytes());
    w.extend(DATA.to_be_bytes());
    w.extend(MEM);
    for s in samples {
        w.extend(s.batch.address.to_be_bytes());
        w.push(s.batch.length);
        w.extend(s.word.to_le_bytes());
        w.push(u8::from(s.inject));
        for v in s.initial.iter().chain(&s.expected) {
            w.extend(v.to_be_bytes());
        }
        w.extend(s.pc.to_be_bytes());
        w.push(u8::from(s.fault));
        w.extend(s.memory);
        w.push(u8::try_from(s.accesses.len()).unwrap());
        for (read, address, size) in &s.accesses {
            w.push(u8::from(*read));
            w.extend(address.to_be_bytes());
            w.push(u8::try_from(*size).unwrap());
        }
        w.extend(u16::try_from(s.batch.ops.len()).unwrap().to_be_bytes());
        for op in &s.batch.ops {
            w.extend([
                op.opcode as u8,
                u8::from(op.output.is_some()),
                u8::try_from(op.inputs.len()).unwrap(),
            ]);
            for v in op.output.iter().chain(&op.inputs) {
                node(&mut w, *v);
            }
        }
    }
    w
}

fn main() -> io::Result<()> {
    let decode = DecodeContext::for_manifest(
        &ARM64_MANIFEST,
        A64,
        EnabledFeatures::empty(),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .unwrap();
    let mut samples = Vec::new();
    let mut export_ns = 0;
    let mut add = |input, inject| {
        for seed in [0, 1] {
            let (s, ns) = sample(input, seed, inject, &decode);
            samples.push(s);
            export_ns += ns;
        }
    };
    for word in [
        0x0b020020, // ADD W0, W1, W2
        0xab020020, // ADDS X0, X1, X2
        0xcb020021, // SUB X1, X1, X2
        0xca020020, // EOR X0, X1, X2
        0x9a820020, // CSEL X0, X1, X2, EQ
        0xb4000080, // CBZ X0, +16
        0x54000080, // B.EQ +16
        0x14000004, // B +16
        0xd61f0020, // BR X1
        0x94000004, // BL +16
        0xd63f0020, // BLR X1
        0xd65f03c0, // RET
    ] {
        add(Input::Word(word), false);
    }
    for inject in [false, true] {
        for word in [0xf9400420, 0x39402020, 0xf9000420, 0x39002020] {
            // LDR, LDRB, STR, STRB
            add(Input::Word(word), inject);
        }
        add(Input::GuardedLoad, inject);
        add(Input::GuardedStore, inject);
    }
    for input in [
        Input::GuardedParent,
        Input::Snapshot,
        Input::Narrow,
        Input::Ordered,
    ] {
        add(input, false);
    }
    assert_eq!(samples.len(), 56);
    let start = Instant::now();
    for _ in 0..TRIALS {
        black_box(serialize(&samples));
    }
    let wire_ns = start.elapsed().as_nanos();
    let count = u128::from(TRIALS) * samples.len() as u128;
    eprintln!(
        "batches={} trials={TRIALS} export_ns={} encode_ns={}",
        samples.len(),
        export_ns / count,
        wire_ns / count
    );
    io::stdout().lock().write_all(&serialize(&samples))
}
