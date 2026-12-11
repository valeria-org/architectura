#![allow(dead_code)]

//! Differential equivalence for `.asem` flag tails rewritten as `flags` blocks.
//!
//! Rewriting a flag tail as a `flags` block deliberately changes the emitted
//! program: the block normalizes flag commit order and shares constants and
//! derived bits across arms. So the slot-exact `*_parity.rs` streams cannot
//! survive the rewrite, and text comparison stops being the right check.
//!
//! What has to survive is the *semantics*. Each family keeps a frozen copy of
//! the program as generated before its rewrite, under `tests/baselines/`. This
//! suite executes baseline and current side by side with the independent
//! reference emitter over the same concrete inputs and requires:
//!
//! 1. the same flag-effect set, per flag, with the same certainty and the same
//!    determinate/undefined split (`architectura_core::infer_program_effects`), and
//! 2. identical destination and determinate flag values on every input vector.
//!
//! Architecturally undefined flags are compared structurally only — their value
//! is a choice observation, and requiring two programs to pick the same one
//! would be asserting something the architecture does not promise.

use std::collections::{BTreeMap, BTreeSet};

use architectura::reference::{
    BitVector, ConcreteEnvironment, ExecutionConfig as ReferenceExecutionConfig, ExecutionEvent,
    ReferenceEmitter, ReferenceEmitterConfig,
};
use architectura::x86::regmap;
use architectura_core::vm::MicroOpRef;
use architectura_core::{
    infer_program_effects, AddrSpace, ArithKind, DecodedImmediate, DeterminismClass, Flag,
    FlowClass, InsnView, MemoryView, ObservableFacets, OperandView, ProgramFlagEffectKind,
    ProgramFlagTarget, RegisterDesc, SemEntry, SemProgram, SemanticFidelity,
};
use archsem_conformance::{run_program_case_with_limits, CORE_LIMITS};

// Sized for the widest program this suite executes rather than the narrowest:
// see `FLAG_LIMITS` for why exhausting a budget mid-program is the one outcome
// worth never comparing. A cap only ever turns a real result into a failure, so
// headroom here cannot mask a difference.
const REFERENCE_LIMITS: ReferenceExecutionConfig = ReferenceExecutionConfig {
    max_steps: 65_536,
    max_events: 4_096,
    max_state_deltas: 1_024,
    max_choice_cache_entries: 256,
    // Headroom for programs that cross an opaque boundary; the concrete
    // environment refuses every unsupplied intrinsic, so a cap here can only turn
    // a result into a failure, never mask a difference.
    max_opaque_invocations: 8,
    max_opaque_outputs: 32,
};

/// Every conceptual x86 status flag, paired with its storage index.
const STATUS_FLAGS: [(Flag, u32); 6] = [
    (Flag::Carry, regmap::CF),
    (Flag::Parity, regmap::PF),
    (Flag::AuxCarry, regmap::AF),
    (Flag::Zero, regmap::ZF),
    (Flag::Sign, regmap::SF),
    (Flag::Overflow, regmap::OF),
];

/// A scalar GPR instruction shape: N register operands, all at one width.
#[derive(Clone)]
pub struct ScalarInsn {
    pub operands: Vec<OperandView>,
    pub width: u16,
}

impl InsnView for ScalarInsn {
    fn operand_count(&self) -> usize {
        self.operands.len()
    }

    fn operand(&self, index: usize) -> OperandView {
        self.operands[index].clone()
    }

    fn operand_width(&self) -> u16 {
        self.width
    }

    fn flow_control(&self) -> FlowClass {
        FlowClass::Sequential
    }

    // `run_program_case` pins the lift context to 0x1000/0x1001, and the VM
    // rejects a decoded instruction whose own extent disagrees.
    fn byte_len(&self) -> usize {
        1
    }

    fn address(&self) -> u64 {
        0x1000
    }

    fn next_address(&self) -> u64 {
        0x1001
    }
}

/// One family's shape: how many register operands, at what width, and which
/// operand index the program writes its result to.
#[derive(Clone, Copy)]
pub struct Shape {
    pub operands: usize,
    pub width: u16,
    pub destination: usize,
}

/// Decoded operands are allocated from `R8` upward, clear of every
/// architecturally implicit x86 register.
///
/// `regmap::RAX == 0`, so allocating operand 0 at `gpr(0, _)` put the first
/// decoded operand in the same physical cell as the accumulator. For a family
/// that reads `RAX` implicitly (MUL/DIV) that silently aliased an input onto an
/// operand; and because `execute` only initialized the operand registers, `RDX`
/// was left uninitialized and the program could not run at all. Starting at `R8`
/// keeps the two disjoint.
const OPERAND_BASE: u32 = 8;

impl Shape {
    /// A distinct GPR per operand, so an aliasing bug cannot hide a difference.
    pub fn insn(self) -> ScalarInsn {
        let operands = (0..self.operands)
            .map(|index| OperandView::Register(self.register(index)))
            .collect();
        ScalarInsn {
            operands,
            width: self.width,
        }
    }

    pub fn register(self, index: usize) -> RegisterDesc {
        regmap::gpr(OPERAND_BASE + index as u32, self.width)
    }
}

/// What one execution produced.
#[derive(Debug, PartialEq, Eq)]
pub struct Outcome {
    /// How the program finished, architecturally: a fall-through, a branch, or a
    /// fault. A rewrite must not change which inputs fault, and this is the field
    /// that says so.
    ///
    /// This holds only *successful* completions. `ReferenceCompletionError` is
    /// documented in the reference emitter as never representing an architectural
    /// outcome — "architectural faults are not execution errors and therefore
    /// remain distinct from `ReferenceCompletionError`" — so an `Err` here means
    /// the oracle could not run the program, and `completion_summary` refuses to
    /// turn one into a comparable value.
    pub completion: String,
    pub destination: Option<u64>,
    /// Which flags the program actually wrote, observed from the reference
    /// emitter's register-write events.
    ///
    /// This is separate from `flags` on purpose. A flag that stops being written
    /// keeps whatever value it had, so a value-only comparison cannot see the
    /// difference — and neither can the declared-effect comparison, because a
    /// flag left unwritten simply has no effect entry to disagree with. That is
    /// the exact bug class the `flags` construct exists to prevent, so the
    /// harness has to observe writes directly.
    pub written: BTreeSet<&'static str>,
    /// Determinate flag values only; undefined flags are excluded by the caller.
    pub flags: BTreeMap<&'static str, Option<u64>>,
}

/// Summarize how an execution finished, refusing to compare a failure to run.
///
/// This is the guard that two separate vacuity incidents needed and did not have.
/// `ReferenceCompletionError` is never an architectural outcome — the reference
/// emitter's own documentation says so, keeping architectural faults on the `Ok`
/// side — so an `Err` means the oracle stopped early: an unsupported boundary, an
/// exhausted budget, a value it could not produce. When that happened, *both*
/// baseline and current stopped at the same place having written no flags, and a
/// comparison of the two errors reported success while proving nothing:
///
/// - `comis`: `ConcreteEnvironment::evaluate_fp` had no FP support, so all eight
///   COMISS/COMISD tests compared one `Unsupported { FloatingPoint }` against
///   another. Fixed by `HostFpEnvironment` supplying real comparisons.
/// - `pcmpstr`: the four programs expand past `CORE_LIMITS`' 1024 ops, so both
///   sides died at op 1024. Fixed by `FLAG_LIMITS`.
///
/// Both were found by hand. Neither would survive this function, which is the
/// point of putting it here rather than fixing the third case the same way.
fn completion_summary(
    name: &str,
    execution: &architectura::reference::ReferenceExecution,
) -> String {
    match &execution.completion {
        Ok(completion) => format!("{completion:?}"),
        Err(error) => panic!("{}", oracle_limitation_message(name, &error.to_string())),
    }
}

/// The explanation attached to a refusal to compare a failure to run.
fn oracle_limitation_message(name: &str, error: &str) -> String {
    format!(
        "{name}: the reference oracle could not run this program — {error}\n\
         \n\
         This is a limit of the harness, not an architectural outcome, and it must \
         not be compared as one: baseline and current would both stop here, agree \
         on having failed identically, and the test would pass having proved \
         nothing about the flags.\n\
         \n\
         Fix the harness (supply the missing capability, or raise FLAG_LIMITS) or \
         report the family as needing harness work. Do not weaken this guard, and \
         do not fall back to comparing the error text."
    )
}

/// The program the x86 package currently dispatches for a mnemonic.
pub fn current(mnemonic: &str) -> &'static SemProgram {
    architectura::x86::programs::program_for(mnemonic)
        .unwrap_or_else(|| panic!("{mnemonic} has no generated program"))
}

/// The program the x86 package dispatches for a `LOCK`-sensitive mnemonic. These
/// live behind a separate dispatcher from the ordinary one, and resolving an
/// atomic mnemonic through `current` silently returns the *non*-atomic program.
pub fn current_atomic(mnemonic: &str) -> &'static SemProgram {
    architectura::x86::programs::atomic_program_for(mnemonic)
        .unwrap_or_else(|| panic!("{mnemonic} has no generated atomic program"))
}

pub fn fidelity() -> SemanticFidelity {
    SemanticFidelity::exact(
        ObservableFacets::REGISTERS.union(ObservableFacets::CONTROL),
        DeterminismClass::Deterministic,
    )
}

/// `CORE_LIMITS` with room for the widest programs in the ISA.
///
/// The shared corpus budget allows 1024 expansion ops, and the packed string
/// compares need roughly five thousand: they unroll a 16×16 comparison grid per
/// aggregation. Under the corpus budget those programs stop at op 1024 with a
/// `ResourceExhaustion` completion having written no flags at all — and since a
/// completion is a *compared* outcome here, baseline and current would agree on
/// having both failed identically and every test would pass while proving
/// nothing. Running out of budget is a property of the harness, not of the
/// semantics, so this suite raises the ceiling instead of comparing wreckage.
/// The same holds for the program's static size: the machine-profile flag tails
/// put two-operand `IMUL` past the corpus' 256 program ops.
const FLAG_LIMITS: architectura_core::ResourceLimits = architectura_core::ResourceLimits {
    program_ops: 4_096,
    expansion_ops: 65_536,
    ir_values: 65_536,
    ir_events: 16_384,
    dependency_edges: 262_144,
    ..CORE_LIMITS
};

fn reference_config() -> ReferenceEmitterConfig {
    ReferenceEmitterConfig {
        execution: REFERENCE_LIMITS,
        control_limits: FLAG_LIMITS,
        choice_context: architectura_core::ChoiceContext {
            instruction_execution: 0x1000,
            session: 1,
            machine_profile: 1,
            observation: 0,
        },
        sequential_atomics: true,
        opaque_expansion: architectura_core::OpaqueExpansion::NONE,
    }
}

pub fn flag_label(flag: Flag) -> &'static str {
    match flag {
        Flag::Carry => "carry",
        Flag::Parity => "parity",
        Flag::AuxCarry => "aux_carry",
        Flag::Zero => "zero",
        Flag::Sign => "sign",
        Flag::Overflow => "overflow",
        _ => "other",
    }
}

/// The status flag an effect target names, whether as a conceptual flag or as
/// that flag's 1-bit storage cell.
///
/// A `flags` block writes the conceptual flag, while a guarded `write reg ZF`
/// (the machine-profile tails of MUL/IMUL/DIV/IDIV) writes its storage. Both
/// are the same architectural flag, and `ProgramEffectSummary::flag_effects_mask`
/// projects them identically; reporting the second as anonymous storage would
/// hide which flag a program writes.
fn status_flag(target: ProgramFlagTarget) -> Option<Flag> {
    match target {
        ProgramFlagTarget::Conceptual(flag) => Some(flag),
        ProgramFlagTarget::Storage(register) => STATUS_FLAGS
            .iter()
            .find(|(_, storage)| regmap::flag(*storage) == register)
            .map(|(flag, _)| *flag),
        _ => None,
    }
}

/// The flag effects a program declares, keyed by conceptual flag. Two programs
/// that agree here write the same flags, under the same conditions, with the
/// same determinate/undefined split.
pub fn flag_effects(
    name: &'static str,
    program: &'static SemProgram,
) -> BTreeMap<&'static str, Vec<String>> {
    let entry = SemEntry::nop(name).fidelity(fidelity()).program(program);
    let summary = infer_program_effects(program, &entry)
        .expect("effect inference stays within the standard resource policy");

    let mut effects: BTreeMap<&'static str, Vec<String>> = BTreeMap::new();
    for effect in &summary.flag_effects {
        // Reads are ordering detail, not an architectural effect: a guarded arm
        // reads the prior value where the hand-written form may have hoisted it.
        if effect.kind == ProgramFlagEffectKind::Read {
            continue;
        }
        let label = match (status_flag(effect.target), effect.target) {
            (Some(flag), _) => flag_label(flag),
            (None, ProgramFlagTarget::AllFlags) => "all_flags",
            (None, _) => "storage",
        };
        effects
            .entry(label)
            .or_default()
            .push(format!("{:?}/{:?}", effect.kind, effect.certainty));
    }
    for kinds in effects.values_mut() {
        kinds.sort();
        kinds.dedup();
    }
    effects
}

/// Flags whose value the program actually determines, as opposed to leaving
/// architecturally undefined.
pub fn determinate_flags(name: &'static str, program: &'static SemProgram) -> Vec<Flag> {
    let entry = SemEntry::nop(name).fidelity(fidelity()).program(program);
    let summary = infer_program_effects(program, &entry)
        .expect("effect inference stays within the standard resource policy");
    STATUS_FLAGS
        .iter()
        .filter(|(flag, _)| {
            summary.flag_effects.iter().any(|effect| {
                status_flag(effect.target) == Some(*flag)
                    && effect.kind == ProgramFlagEffectKind::Write
            })
        })
        .map(|(flag, _)| *flag)
        .collect()
}

/// Execute one program against concrete operand and flag inputs.
pub fn execute(
    name: &'static str,
    program: &'static SemProgram,
    shape: Shape,
    operands: &[u64],
    flags_in: u64,
    observed: &[Flag],
) -> Outcome {
    execute_with_registers(name, program, shape, operands, &[], flags_in, observed)
}

/// [`execute`], with `registers` written over the seeded GPR file and the
/// operands, for a family whose implicit inputs need chosen rather than hashed
/// values (DIV/IDIV's dividend: a hashed `RDX` overflows the quotient on
/// nearly every input).
pub fn execute_with_registers(
    name: &'static str,
    program: &'static SemProgram,
    shape: Shape,
    operands: &[u64],
    registers: &[(RegisterDesc, u64)],
    flags_in: u64,
    observed: &[Flag],
) -> Outcome {
    let insn = shape.insn();
    let mut environment = HostFpEnvironment::new();

    // Seed the whole general-purpose file at every scalar width, so a program
    // that reads an architecturally implicit register (MUL/DIV's `RAX`/`RDX`
    // accumulator pair, at both the operand width and twice it) finds an
    // initialized cell. Values are derived from the input vector so they still
    // vary across it, and they are identical for baseline and current — which is
    // all the comparison needs. Operands are written afterwards and win.
    for index in 0..16u32 {
        for bits in [8u16, 16, 32, 64] {
            let seed = operands
                .iter()
                .fold(u64::from(index).wrapping_mul(0x9e37_79b9), |acc, value| {
                    acc.rotate_left(7) ^ value
                });
            let masked = if bits >= 64 {
                seed
            } else {
                seed & ((1u64 << bits) - 1)
            };
            let _ = environment.inner_mut().set_register(
                regmap::gpr(index, bits),
                BitVector::from_u64(masked, bits).expect("seed fits its width"),
            );
        }
    }

    for (index, value) in operands.iter().enumerate() {
        environment
            .inner_mut()
            .set_register(
                shape.register(index),
                BitVector::from_u64(*value, shape.width).expect("operand fits its width"),
            )
            .expect("a GPR is a settable concrete register");
    }
    for (register, value) in registers {
        environment
            .inner_mut()
            .set_register(
                *register,
                BitVector::from_u64(*value, register.bits).expect("preset fits its register"),
            )
            .expect("a GPR is a settable concrete register");
    }
    for (position, (_, storage)) in STATUS_FLAGS.iter().enumerate() {
        let bit = (flags_in >> position) & 1;
        environment
            .inner_mut()
            .set_register(
                regmap::flag(*storage),
                BitVector::from_u64(bit, 1).expect("a flag is one bit"),
            )
            .expect("a flag is a settable concrete register");
    }

    let mut emitter = ReferenceEmitter::new(&mut environment, reference_config());
    let control =
        run_program_case_with_limits(name, program, fidelity(), &insn, &mut emitter, &FLAG_LIMITS);
    let execution = emitter.finish_vm(control);
    // A fault is an outcome, not a harness failure: DIV/IDIV legitimately raise
    // #DE on a zero divisor. What must not change is *whether* a given input
    // faults, so the completion shape is part of what gets compared.
    let completion = completion_summary(name, &execution);

    let mut written = BTreeSet::new();
    for event in &execution.outcome.events {
        if let ExecutionEvent::RegisterWrite(delta) = event {
            for (flag, storage) in STATUS_FLAGS {
                if delta.register == regmap::flag(storage) {
                    written.insert(flag_label(flag));
                }
            }
        }
    }

    let destination = environment
        .inner()
        .register(shape.register(shape.destination))
        .map(|value| value.low_u64());
    let flags = observed
        .iter()
        .map(|flag| {
            let storage = STATUS_FLAGS
                .iter()
                .find(|(candidate, _)| candidate == flag)
                .map(|(_, storage)| *storage)
                .expect("observed flags are x86 status flags");
            (
                flag_label(*flag),
                environment
                    .inner()
                    .register(regmap::flag(storage))
                    .map(|value| value.low_u64()),
            )
        })
        .collect();

    Outcome {
        completion,
        destination,
        written,
        flags,
    }
}

/// The flag-write multiset and choice count a program contains, walking into
/// `StaticIf` and `Unroll` bodies so width-branched and unrolled tails count.
///
/// This is the structural counterpart to `Outcome::written`, for programs the
/// concrete harness cannot execute (implicit-register reads, fault paths). It
/// catches the one bug class the declared-effect comparison cannot: a flag that
/// stops being written keeps its prior value, and an absent write has no effect
/// entry to disagree with.
/// The flags `Ctx::emit_flags` writes for one `ArithKind`. `Other` writes none.
fn engine_flags(kind: ArithKind) -> &'static [Flag] {
    const ALL: [Flag; 6] = [
        Flag::Zero,
        Flag::Sign,
        Flag::Parity,
        Flag::Carry,
        Flag::Overflow,
        Flag::AuxCarry,
    ];
    match kind {
        ArithKind::Other => &[],
        _ => &ALL,
    }
}

pub fn flag_write_shape(program: &'static SemProgram) -> (BTreeMap<&'static str, usize>, usize) {
    fn walk(
        ops: &[MicroOpRef<'_>],
        writes: &mut BTreeMap<&'static str, usize>,
        choices: &mut usize,
    ) {
        for op in ops {
            match op {
                MicroOpRef::WriteFlag { flag, .. } => {
                    *writes.entry(flag_label(*flag)).or_default() += 1;
                }
                // The shared flag engine writes its whole flag set in one op, so
                // a program driven by `emit_flags` has no explicit `WriteFlag`
                // at all. Counting only explicit writes reported such a program
                // as touching nothing.
                MicroOpRef::EmitFlags { kind, .. } => {
                    for flag in engine_flags(*kind) {
                        *writes.entry(flag_label(*flag)).or_default() += 1;
                    }
                }
                // Entry-driven: the flag set comes from the dispatch entry, not
                // the program, so it cannot be resolved here. Recorded as an
                // opaque marker — equal between two programs that both have it,
                // and unequal against one that does not.
                MicroOpRef::EmitFlagsEntry { .. } => {
                    *writes.entry("entry_driven").or_default() += 1;
                }
                MicroOpRef::Choice { .. } => *choices += 1,
                MicroOpRef::StaticIf { then, els, .. } => {
                    walk(then, writes, choices);
                    walk(els, writes, choices);
                }
                MicroOpRef::Unroll { body, .. } => walk(body, writes, choices),
                _ => {}
            }
        }
    }

    let mut writes = BTreeMap::new();
    let mut choices = 0usize;
    walk(program.ops, &mut writes, &mut choices);
    (writes, choices)
}

/// Structural equivalence for a program the concrete harness cannot execute.
/// Weaker than `assert_semantics_preserved` — it proves the same flags are still
/// written the same number of times with the same number of choice
/// observations, not that determinate values agree — so use it only where
/// execution is genuinely impossible, and say so at the call site.
pub fn assert_flag_writes_preserved(
    name: &'static str,
    baseline: &'static SemProgram,
    current: &'static SemProgram,
) {
    assert_eq!(
        flag_effects(name, baseline),
        flag_effects(name, current),
        "{name}: the rewritten program declares different flag effects"
    );
    let (before_writes, before_choices) = flag_write_shape(baseline);
    let (after_writes, after_choices) = flag_write_shape(current);
    assert_eq!(
        before_writes, after_writes,
        "{name}: the rewritten program writes a different set of flags"
    );
    assert_eq!(
        before_choices, after_choices,
        "{name}: the rewritten program makes a different number of choice observations"
    );
    assert!(
        !before_writes.is_empty(),
        "{name}: no flag writes at all — this case would prove nothing"
    );
}

// ───────────────────────── memory-operand shape ─────────────────────────

/// The address a memory operand resolves to, and the register holding it.
const MEMORY_BASE_REGISTER: u32 = 15;
const MEMORY_ADDRESS: u64 = 0x4000;

/// A scalar shape whose last operand is `[R15]` rather than a register.
///
/// Read-modify-write families (`LOCK BTS [mem], r`, `XADD`, the atomic ALU) take
/// a memory destination, so their flag tails cannot be reached through the
/// register-only `Shape`. The backing memory is initialized from the input
/// vector, so it varies across the sweep exactly like a register operand does.
#[derive(Clone, Copy)]
pub struct MemoryShape {
    /// Total operand count, including the trailing memory operand.
    pub operands: usize,
    pub width: u16,
    /// Mask the register operands to this many bits before seeding them.
    ///
    /// `BT`/`BTS`/`BTR`/`BTC` with a memory destination and a *register* bit index
    /// do not truncate that index: the byte offset is `index / 8`, so a swept
    /// 64-bit value addresses memory astronomically far from the mapped window and
    /// the access lands on an uninitialized cell. Masking to 6 bits sweeps the
    /// index across exactly the 64 bit positions inside the operand, which is the
    /// full range that CF's definition distinguishes.
    ///
    /// This narrows the sweep deliberately, and only for the operand it applies to.
    /// It is `None` for every family whose register operands are ordinary data.
    pub index_mask_bits: Option<u16>,
}

impl MemoryShape {
    /// The memory operand is **operand 0**: x86 read-modify-write forms take the
    /// memory destination first (`BTS [mem], r`), and the semantic programs
    /// verify that operand 0 is a memory operand on their memory branch.
    pub fn insn(self) -> ScalarInsn {
        let mut operands = vec![OperandView::Memory(MemoryView::base(
            regmap::gpr(MEMORY_BASE_REGISTER, 64),
            self.width,
        ))];
        operands.extend((1..self.operands).map(|index| {
            OperandView::Register(regmap::gpr(OPERAND_BASE + index as u32, self.width))
        }));
        ScalarInsn {
            operands,
            width: self.width,
        }
    }
}

/// Execute a memory-operand program, returning the same `Outcome` shape as
/// `execute` with the memory cell standing in for the destination.
pub fn execute_memory(
    name: &'static str,
    program: &'static SemProgram,
    shape: MemoryShape,
    operands: &[u64],
    memory: u64,
    flags_in: u64,
    observed: &[Flag],
) -> Outcome {
    try_execute_memory(name, program, shape, operands, memory, flags_in, observed)
        .unwrap_or_else(|error| panic!("{}", oracle_limitation_message(name, &error)))
}

/// [`execute_memory`], but reporting an oracle limitation instead of panicking.
///
/// Only for asserting that a limitation is *still* the reason a family cannot be
/// executed — see `flag_migration_atomic_bitops.rs`. Never use this to compare
/// two failures to each other.
pub fn try_execute_memory(
    name: &'static str,
    program: &'static SemProgram,
    shape: MemoryShape,
    operands: &[u64],
    memory: u64,
    flags_in: u64,
    observed: &[Flag],
) -> Result<Outcome, String> {
    let insn = shape.insn();
    let mut environment = HostFpEnvironment::new();

    for index in 0..16u32 {
        for bits in [8u16, 16, 32, 64] {
            let _ = environment.inner_mut().set_register(
                regmap::gpr(index, bits),
                BitVector::from_u64(0, bits).expect("zero fits its width"),
            );
        }
    }
    // Operand 0 is the memory cell, so register operands start at index 1.
    for (index, value) in operands.iter().enumerate().skip(1) {
        let seeded = match shape.index_mask_bits {
            Some(bits) if bits < 64 => *value & ((1u64 << bits) - 1),
            _ => *value,
        };
        let _ = environment.inner_mut().set_register(
            regmap::gpr(OPERAND_BASE + index as u32, shape.width),
            BitVector::from_u64(seeded, shape.width).expect("operand fits its width"),
        );
    }
    environment
        .inner_mut()
        .set_register(
            regmap::gpr(MEMORY_BASE_REGISTER, 64),
            BitVector::from_u64(MEMORY_ADDRESS, 64).expect("an address fits 64 bits"),
        )
        .expect("the base register is settable");

    let bytes = usize::from(shape.width / 8).max(1);
    // Generously sized so a wider-than-operand access still lands in mapped
    // memory rather than reporting an uninitialized cell.
    let mut image = vec![0u8; bytes * 4];
    for (offset, byte) in memory.to_le_bytes().iter().take(bytes).enumerate() {
        image[offset] = *byte;
    }
    environment
        .inner_mut()
        .initialize_memory_bytes(
            AddrSpace::Data,
            &BitVector::from_u64(MEMORY_ADDRESS, 64).expect("an address fits 64 bits"),
            &image,
        )
        .expect("data memory is initializable");

    for (position, (_, storage)) in STATUS_FLAGS.iter().enumerate() {
        let bit = (flags_in >> position) & 1;
        environment
            .inner_mut()
            .set_register(
                regmap::flag(*storage),
                BitVector::from_u64(bit, 1).expect("a flag is one bit"),
            )
            .expect("a flag is a settable concrete register");
    }

    let mut emitter = ReferenceEmitter::new(&mut environment, reference_config());
    let control =
        run_program_case_with_limits(name, program, fidelity(), &insn, &mut emitter, &FLAG_LIMITS);
    let execution = emitter.finish_vm(control);
    let completion = match &execution.completion {
        Ok(completion) => format!("{completion:?}"),
        Err(error) => return Err(format!("{error}")),
    };

    let mut written = BTreeSet::new();
    for event in &execution.outcome.events {
        if let ExecutionEvent::RegisterWrite(delta) = event {
            for (flag, storage) in STATUS_FLAGS {
                if delta.register == regmap::flag(storage) {
                    written.insert(flag_label(flag));
                }
            }
        }
    }

    // The memory cell is this shape's destination.
    let address = BitVector::from_u64(MEMORY_ADDRESS, 64).expect("an address fits 64 bits");
    let destination = environment
        .inner()
        .memory_byte(AddrSpace::Data, &address)
        .map(u64::from);

    let flags = observed
        .iter()
        .map(|flag| {
            let storage = STATUS_FLAGS
                .iter()
                .find(|(candidate, _)| candidate == flag)
                .map(|(_, storage)| *storage)
                .expect("observed flags are x86 status flags");
            (
                flag_label(*flag),
                environment
                    .inner()
                    .register(regmap::flag(storage))
                    .map(|value| value.low_u64()),
            )
        })
        .collect();

    Ok(Outcome {
        completion,
        destination,
        written,
        flags,
    })
}

/// The memory-operand counterpart of `assert_semantics_preserved`.
pub fn assert_memory_semantics_preserved(
    name: &'static str,
    baseline: &'static SemProgram,
    current: &'static SemProgram,
    shape: MemoryShape,
) {
    assert_eq!(
        flag_effects(name, baseline),
        flag_effects(name, current),
        "{name}: the rewritten program declares different flag effects"
    );
    let observed = determinate_flags(name, baseline);
    assert_eq!(
        observed,
        determinate_flags(name, current),
        "{name}: the rewritten program determines a different set of flags"
    );
    assert!(
        !observed.is_empty(),
        "{name}: no determinate flags — this case would prove nothing"
    );

    let register_shape = Shape {
        operands: shape.operands,
        width: shape.width,
        destination: 0,
    };
    for vector in input_vectors(register_shape, 64) {
        for memory in [0u64, 1, u64::MAX, 0x5555_5555_5555_5555] {
            for flags_in in [0u64, 0b11_1111] {
                let before =
                    execute_memory(name, baseline, shape, &vector, memory, flags_in, &observed);
                let after =
                    execute_memory(name, current, shape, &vector, memory, flags_in, &observed);
                assert_eq!(
                    before, after,
                    "{name}: operands {vector:x?}, memory {memory:#x}, incoming flags                      {flags_in:#08b} produce different architectural state after the rewrite"
                );
            }
        }
    }
}

// ───────────────────────── vector-operand shape ─────────────────────────

/// Vector operands are allocated from `XMM2` upward, leaving `XMM0`/`XMM1` free
/// for any implicit use (`PCMPISTRI` reads an implicit `XMM0` mask in some
/// forms).
const VECTOR_OPERAND_BASE: u32 = 2;

/// A shape whose operands are vector registers rather than GPRs.
///
/// Flag-producing SIMD instructions (`PTEST`, `COMISS`, `PCMPISTRI`, the opmask
/// tests) take vector or mask operands, so their flag tails are unreachable
/// through the GPR `Shape`. Each operand is filled across its whole width from
/// the input vector, so the high limbs vary too — a `PTEST` whose flags depended
/// only on the low 64 bits would otherwise look equivalent to one that read the
/// full 128.
#[derive(Clone, Copy)]
pub struct VectorShape {
    pub operands: usize,
    /// Trailing `imm8` operands, decoded after the register operands.
    ///
    /// `PCMPESTRI` and friends read `imm_of_operand(2)` — a control byte that
    /// selects the data format, the aggregation operation, and the polarity. The
    /// flags are a *function of that byte*: with no immediate operand supplied,
    /// every `operand_imm_bit` test takes the same branch and the whole family
    /// collapses onto one degenerate path whose flags never vary. The immediate
    /// is therefore swept like a register operand rather than pinned.
    pub immediates: usize,
    /// Operand width in bits: 128 for XMM, 256 for YMM, 64 for an opmask.
    pub width: u16,
}

impl VectorShape {
    /// Build the decoded instruction. `immediates` supplies one value per
    /// declared immediate operand; only the low 8 bits of each are encoded.
    pub fn insn(self, immediates: &[u64]) -> ScalarInsn {
        assert_eq!(
            immediates.len(),
            self.immediates,
            "one value per declared immediate operand"
        );
        let mut operands: Vec<OperandView> = (0..self.operands)
            .map(|index| OperandView::Register(self.register(index)))
            .collect();
        for value in immediates {
            operands.push(OperandView::Immediate(
                DecodedImmediate::try_from_u64(value & 0xff, 8).expect("an imm8 fits in 8 bits"),
            ));
        }
        ScalarInsn {
            operands,
            width: self.width,
        }
    }

    pub fn register(self, index: usize) -> RegisterDesc {
        RegisterDesc::physical(
            regmap::VEC_BASE + VECTOR_OPERAND_BASE + index as u32,
            regmap::ARCH,
            self.width,
        )
    }
}

/// Fill `bits` wide from one seed, rotating it per limb.
///
/// Rotation only — deliberately no mixing constant. `input_vectors` picks
/// boundary seeds (`0`, all-ones, the sign bit) precisely because they make
/// flags interesting, and rotation preserves all of them: seed `0` gives an
/// all-zero operand and all-ones gives all-ones, while any other value still
/// differs limb to limb so a program reading only the low 64 bits is
/// distinguishable from one reading the full width. An XOR mix here would turn
/// every boundary value into an ordinary-looking one and quietly delete the
/// edge-case half of the sweep.
fn wide_value(seed: u64, bits: u16) -> BitVector {
    let limbs = usize::from(bits.div_ceil(64)).max(1);
    let mut values: Vec<u64> = (0..limbs)
        .map(|limb| seed.rotate_left((limb as u32).wrapping_mul(17)))
        .collect();
    // Widths that are not a multiple of 64 need the top limb canonicalized —
    // `BitVector` rejects set bits above `bits`. Every shape used a multiple of 64
    // until the x87 slots arrived at 80.
    if !bits.is_multiple_of(64)
        && let Some(last) = values.last_mut()
    {
        *last &= (1u64 << (bits % 64)) - 1;
    }
    BitVector::from_limbs(bits, &values).expect("limbs match the requested width")
}

/// Execute a vector-operand program against concrete inputs.
///
/// `inputs` carries one value per operand: the first `shape.operands` seed the
/// vector registers, and any trailing entries are the `imm8` control bytes.
pub fn execute_vector(
    name: &'static str,
    program: &'static SemProgram,
    shape: VectorShape,
    inputs: &[u64],
    flags_in: u64,
    observed: &[Flag],
) -> Outcome {
    let (operands, immediates) = inputs.split_at(shape.operands);
    let insn = shape.insn(immediates);
    let mut environment = HostFpEnvironment::new();

    // Seed a generous span of vector registers so an implicit operand read still
    // finds an initialized cell, then write the real operands over the top.
    for index in 0..8u32 {
        let _ = environment.inner_mut().set_register(
            RegisterDesc::physical(regmap::VEC_BASE + index, regmap::ARCH, shape.width),
            wide_value(u64::from(index).wrapping_mul(0x1234_5678), shape.width),
        );
    }
    for (index, value) in operands.iter().enumerate() {
        environment
            .inner_mut()
            .set_register(shape.register(index), wide_value(*value, shape.width))
            .expect("a vector register is a settable concrete register");
    }
    // MXCSR: the FP families accumulate their IEEE status into its sticky
    // exception flags, so the register has to be a readable cell or the program
    // stops at the read — which is a harness limit and not an outcome, and this
    // file refuses to compare those. Seeded to the power-on value (all
    // exceptions masked, round-to-nearest, flags clear) so the *flags* under
    // comparison are unaffected by it.
    let _ = environment.inner_mut().set_register(
        RegisterDesc::new(
            architectura_core::RegisterId::system(regmap::MXCSR, regmap::ARCH),
            32,
        ),
        BitVector::from_u64(0x1F80, 32).expect("MXCSR is 32 bits"),
    );
    seed_simd_state(environment.inner_mut());
    // GPRs too: some of these families write an index or a mask to a GPR, and
    // the explicit-length string compares (`PCMPESTRI`/`PCMPESTRM`) *read* their
    // two lengths from `EAX`/`EDX`.
    //
    // Those two cannot be seeded from the vector hash. `pcmpestri.pdf` defines
    // ZF as "absolute-value of EDX is < 16 (8)" and SF as the same test on EAX,
    // and a hash lands in that window essentially never: measured over the 96
    // sweep vectors, `|EDX| < 16` held on *zero* of them, so ZF was 0 on both
    // sides of every differential comparison — a green test comparing two runs
    // that never exercised the flag. Verified by mutation: hard-wiring ZF to 0
    // in the current program left the suite green.
    //
    // RAX and RDX are therefore drawn from an explicit table of lengths chosen
    // around the saturation boundary, both signs, still varied across the sweep
    // by the same seed. Every other GPR keeps the hash.
    const LENGTHS: [u64; 12] = [
        0,
        1,
        7,
        8,
        15,
        16,
        17,
        (-1i64) as u64,
        (-8i64) as u64,
        (-16i64) as u64,
        (-17i64) as u64,
        0x8000_0000,
    ];
    for index in 0..16u32 {
        for bits in [8u16, 16, 32, 64] {
            let seed = inputs
                .iter()
                .fold(u64::from(index).wrapping_mul(0x9e37_79b9), |acc, value| {
                    acc.rotate_left(7) ^ value
                });
            let seed = if index == regmap::RAX || index == regmap::RDX {
                LENGTHS[(seed % LENGTHS.len() as u64) as usize]
            } else {
                seed
            };
            let masked = if bits >= 64 {
                seed
            } else {
                seed & ((1u64 << bits) - 1)
            };
            let _ = environment.inner_mut().set_register(
                regmap::gpr(index, bits),
                BitVector::from_u64(masked, bits).expect("seed fits its width"),
            );
        }
    }
    for (position, (_, storage)) in STATUS_FLAGS.iter().enumerate() {
        let bit = (flags_in >> position) & 1;
        environment
            .inner_mut()
            .set_register(
                regmap::flag(*storage),
                BitVector::from_u64(bit, 1).expect("a flag is one bit"),
            )
            .expect("a flag is a settable concrete register");
    }

    let mut emitter = ReferenceEmitter::new(&mut environment, reference_config());
    let control =
        run_program_case_with_limits(name, program, fidelity(), &insn, &mut emitter, &FLAG_LIMITS);
    let execution = emitter.finish_vm(control);
    let completion = completion_summary(name, &execution);

    let mut written = BTreeSet::new();
    for event in &execution.outcome.events {
        if let ExecutionEvent::RegisterWrite(delta) = event {
            for (flag, storage) in STATUS_FLAGS {
                if delta.register == regmap::flag(storage) {
                    written.insert(flag_label(flag));
                }
            }
        }
    }

    let destination = environment
        .inner()
        .register(shape.register(0))
        .map(|value| value.low_u64());
    let flags = observed
        .iter()
        .map(|flag| {
            let storage = STATUS_FLAGS
                .iter()
                .find(|(candidate, _)| candidate == flag)
                .map(|(_, storage)| *storage)
                .expect("observed flags are x86 status flags");
            (
                flag_label(*flag),
                environment
                    .inner()
                    .register(regmap::flag(storage))
                    .map(|value| value.low_u64()),
            )
        })
        .collect();

    Outcome {
        completion,
        destination,
        written,
        flags,
    }
}

/// The vector-operand counterpart of `assert_semantics_preserved`.
pub fn assert_vector_semantics_preserved(
    name: &'static str,
    baseline: &'static SemProgram,
    current: &'static SemProgram,
    shape: VectorShape,
) {
    assert_eq!(
        flag_effects(name, baseline),
        flag_effects(name, current),
        "{name}: the rewritten program declares different flag effects"
    );
    let observed = determinate_flags(name, baseline);
    assert_eq!(
        observed,
        determinate_flags(name, current),
        "{name}: the rewritten program determines a different set of flags"
    );
    assert!(
        !observed.is_empty(),
        "{name}: no determinate flags — this case would prove nothing"
    );

    // The immediates ride along in the same sweep vector, so `input_vectors`
    // varies them exactly as it varies a register operand.
    let register_shape = Shape {
        operands: shape.operands + shape.immediates,
        width: 64,
        destination: 0,
    };
    for vector in input_vectors(register_shape, 96) {
        for flags_in in [0u64, 0b11_1111, 0b01_0101] {
            let before = execute_vector(name, baseline, shape, &vector, flags_in, &observed);
            let after = execute_vector(name, current, shape, &vector, flags_in, &observed);
            assert_eq!(
                before, after,
                "{name}: operands {vector:x?} with incoming flags {flags_in:#08b}                  produce different architectural state after the rewrite"
            );
        }
    }
}

// ───────────────────────── opmask-operand shape ─────────────────────────

/// Opmask operands are allocated from `K1` upward. `K0` is left alone: it is the
/// "no mask" encoding and some forms treat it specially.
const OPMASK_OPERAND_BASE: u32 = 1;

/// A shape whose operands are AVX-512 opmask registers.
///
/// Opmasks are a **separate register bank** from the vector file
/// (`regmap::K_BASE == 0x90`, `regmap::VEC_BASE == 0x100`), so `VectorShape`
/// would address entirely different cells: the harness would drive XMM registers
/// while the program read and wrote K registers, and the comparison would be
/// between two programs that had both done nothing.
#[derive(Clone, Copy)]
pub struct OpmaskShape {
    pub operands: usize,
    /// Mask width in bits: 8/16/32/64 for the B/W/D/Q forms.
    pub width: u16,
}

impl OpmaskShape {
    pub fn insn(self) -> ScalarInsn {
        let operands = (0..self.operands)
            .map(|index| OperandView::Register(self.register(index)))
            .collect();
        ScalarInsn {
            operands,
            width: self.width,
        }
    }

    pub fn register(self, index: usize) -> RegisterDesc {
        RegisterDesc::physical(
            regmap::K_BASE + OPMASK_OPERAND_BASE + index as u32,
            regmap::ARCH,
            self.width,
        )
    }
}

/// Execute an opmask-operand program against concrete inputs.
pub fn execute_opmask(
    name: &'static str,
    program: &'static SemProgram,
    shape: OpmaskShape,
    operands: &[u64],
    flags_in: u64,
    observed: &[Flag],
) -> Outcome {
    let insn = shape.insn();
    let mut environment = HostFpEnvironment::new();

    for index in 0..8u32 {
        let _ = environment.inner_mut().set_register(
            RegisterDesc::physical(regmap::K_BASE + index, regmap::ARCH, shape.width),
            BitVector::from_u64(0, shape.width).expect("zero fits the mask width"),
        );
    }
    let mask = if shape.width >= 64 {
        u64::MAX
    } else {
        (1u64 << shape.width) - 1
    };
    for (index, value) in operands.iter().enumerate() {
        environment
            .inner_mut()
            .set_register(
                shape.register(index),
                BitVector::from_u64(*value & mask, shape.width).expect("operand fits the mask"),
            )
            .expect("an opmask is a settable concrete register");
    }
    for (position, (_, storage)) in STATUS_FLAGS.iter().enumerate() {
        let bit = (flags_in >> position) & 1;
        environment
            .inner_mut()
            .set_register(
                regmap::flag(*storage),
                BitVector::from_u64(bit, 1).expect("a flag is one bit"),
            )
            .expect("a flag is a settable concrete register");
    }
    // The opmask instructions are VEX-encoded AVX-512 operations, and like the
    // vector families they check the OS-enabled state before running.
    seed_simd_state(environment.inner_mut());

    let mut emitter = ReferenceEmitter::new(&mut environment, reference_config());
    let control =
        run_program_case_with_limits(name, program, fidelity(), &insn, &mut emitter, &FLAG_LIMITS);
    let execution = emitter.finish_vm(control);
    let completion = completion_summary(name, &execution);

    let mut written = BTreeSet::new();
    for event in &execution.outcome.events {
        if let ExecutionEvent::RegisterWrite(delta) = event {
            for (flag, storage) in STATUS_FLAGS {
                if delta.register == regmap::flag(storage) {
                    written.insert(flag_label(flag));
                }
            }
        }
    }

    let destination = environment
        .inner()
        .register(shape.register(0))
        .map(|value| value.low_u64());
    let flags = observed
        .iter()
        .map(|flag| {
            let storage = STATUS_FLAGS
                .iter()
                .find(|(candidate, _)| candidate == flag)
                .map(|(_, storage)| *storage)
                .expect("observed flags are x86 status flags");
            (
                flag_label(*flag),
                environment
                    .inner()
                    .register(regmap::flag(storage))
                    .map(|value| value.low_u64()),
            )
        })
        .collect();

    Outcome {
        completion,
        destination,
        written,
        flags,
    }
}

/// The opmask-operand counterpart of `assert_semantics_preserved`.
pub fn assert_opmask_semantics_preserved(
    name: &'static str,
    baseline: &'static SemProgram,
    current: &'static SemProgram,
    shape: OpmaskShape,
) {
    assert_eq!(
        flag_effects(name, baseline),
        flag_effects(name, current),
        "{name}: the rewritten program declares different flag effects"
    );
    let observed = determinate_flags(name, baseline);
    assert_eq!(
        observed,
        determinate_flags(name, current),
        "{name}: the rewritten program determines a different set of flags"
    );
    assert!(
        !observed.is_empty(),
        "{name}: no determinate flags — this case would prove nothing"
    );

    let register_shape = Shape {
        operands: shape.operands,
        width: shape.width,
        destination: 0,
    };
    for vector in input_vectors(register_shape, 96) {
        for flags_in in [0u64, 0b11_1111, 0b01_0101] {
            let before = execute_opmask(name, baseline, shape, &vector, flags_in, &observed);
            let after = execute_opmask(name, current, shape, &vector, flags_in, &observed);
            assert_eq!(
                before, after,
                "{name}: operands {vector:x?} with incoming flags {flags_in:#08b}                  produce different architectural state after the rewrite"
            );
        }
    }
}

/// Enable SSE, SIMD exceptions, and the AVX/AVX-512 state the flag families
/// check before they run (`avx_require_state`, `sse_require_state`): CR0.EM/TS
/// clear, CR4.OSFXSR/OSXMMEXCPT/OSXSAVE set, and XCR0 enabling x87, SSE, AVX
/// and the three AVX-512 components. Without them the first control-register
/// read stops the oracle, which this file refuses to compare.
fn seed_simd_state(environment: &mut ConcreteEnvironment) {
    for (register, value) in [
        (regmap::CR_BASE, 0),
        (regmap::CR_BASE + 4, (1 << 9) | (1 << 10) | (1 << 18)),
        (regmap::XCR0, 0xe7),
    ] {
        environment
            .set_register(
                regmap::system(register, 64),
                BitVector::from_u64(value, 64).expect("a control register is 64 bits"),
            )
            .expect("a control register is a settable concrete register");
    }
}

// ───────────────────────── floating point ─────────────────────────

/// A `ConcreteEnvironment` with floating-point comparison supplied by the host.
///
/// `archsem-ref` deliberately refuses to evaluate FP: it treats FP as an explicit
/// environment boundary rather than shipping a second, possibly-divergent
/// implementation of the architecture's arithmetic. That is the right call for the
/// crate, but it means `ReferenceEmitter::fp_compare` turns every FP compare into
/// an "unavailable" value — and a differential test between two programs that
/// both produce nothing passes while proving nothing. (Eight COMISS equivalence
/// tests did exactly that before a sensitivity guard caught it.)
///
/// This hook exists to make the *comparison* discriminating, not to define the
/// architecture's FP semantics. Both sides of every comparison run through the
/// identical host implementation, so any difference in outcome is attributable to
/// the program under test. Only `Compare` is implemented; every other request
/// still returns the crate's error, so an unimplemented case fails loudly instead
/// of silently degrading to a non-result.
pub struct HostFpEnvironment {
    inner: ConcreteEnvironment,
}

impl HostFpEnvironment {
    pub fn new() -> Self {
        Self {
            inner: ConcreteEnvironment::new(),
        }
    }

    pub fn inner(&self) -> &ConcreteEnvironment {
        &self.inner
    }

    pub fn inner_mut(&mut self) -> &mut ConcreteEnvironment {
        &mut self.inner
    }
}

impl architectura::reference::RegisterEnvironment for HostFpEnvironment {
    fn read_register(
        &mut self,
        register: RegisterDesc,
    ) -> Result<BitVector, architectura::reference::EnvironmentError> {
        self.inner.read_register(register)
    }

    fn write_register(
        &mut self,
        register: RegisterDesc,
        value: &BitVector,
        policy: architectura_core::RegisterWritePolicy,
    ) -> Result<Option<BitVector>, architectura::reference::EnvironmentError> {
        self.inner.write_register(register, value, policy)
    }
}

impl architectura::reference::MemoryEnvironment for HostFpEnvironment {
    fn load_memory(
        &mut self,
        address: &BitVector,
        request: &architectura_core::MemoryAccessRequest,
    ) -> Result<BitVector, architectura::reference::EnvironmentError> {
        self.inner.load_memory(address, request)
    }

    fn store_memory(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &architectura_core::MemoryAccessRequest,
    ) -> Result<Option<BitVector>, architectura::reference::EnvironmentError> {
        self.inner.store_memory(address, value, request)
    }
}

impl architectura::reference::ChoiceEnvironment for HostFpEnvironment {
    fn choose(
        &mut self,
        spec: architectura_core::ChoiceSpec,
        context: architectura_core::ChoiceContext,
    ) -> Result<BitVector, architectura::reference::EnvironmentError> {
        self.inner.choose(spec, context)
    }
}

impl architectura::reference::OpaqueEnvironment for HostFpEnvironment {
    fn invoke_opaque(
        &mut self,
        invocation: architectura::reference::OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, architectura::reference::EnvironmentError> {
        self.inner.invoke_opaque(invocation)
    }
}

/// Whether a bit pattern is a signalling NaN in its format.
///
/// IEEE 754-2019 §6.2.1: a NaN is quiet when the most significant bit of the
/// trailing significand is set, and signalling when it is clear (and the rest of
/// the trailing significand is nonzero, which is what separates it from an
/// infinity).
fn is_signaling_nan(bits: u16, value: &BitVector) -> bool {
    let (exponent_mask, quiet_bit, payload_mask) = match bits {
        32 => (0x7F80_0000u64, 0x0040_0000u64, 0x003F_FFFFu64),
        64 => (
            0x7FF0_0000_0000_0000u64,
            0x0008_0000_0000_0000u64,
            0x0007_FFFF_FFFF_FFFFu64,
        ),
        _ => return false,
    };
    let raw = value.low_u64();
    raw & exponent_mask == exponent_mask && raw & quiet_bit == 0 && raw & payload_mask != 0
}

impl architectura::reference::FloatingPointEnvironment for HostFpEnvironment {
    /// The comparison result plus its IEEE status.
    ///
    /// `FpCmp` is the quiet vocabulary, so the only exception a comparison
    /// raises here is Invalid on a signalling NaN operand — IEEE 754-2019 §5.11.
    /// x86's signalling predicates are built in the program as a quiet compare
    /// plus an unordered term, so this stays the quiet answer and needs no
    /// per-predicate table.
    fn evaluate_fp_with_status(
        &mut self,
        request: &architectura::reference::FloatingPointRequest,
    ) -> Result<(BitVector, u32), architectura::reference::EnvironmentError> {
        use architectura::reference::FloatingPointRequest as Request;
        let Request::Compare {
            left, right, bits, ..
        } = request
        else {
            // Anything else, this harness does not model; refusing is the
            // contract, and a zero status would be a claim it cannot support.
            return Err(architectura::reference::EnvironmentError::unsupported(
                "floating point",
                "this harness models the IEEE status for comparisons only",
            ));
        };
        let value = self.evaluate_fp(request)?;
        let invalid = is_signaling_nan(*bits, left) || is_signaling_nan(*bits, right);
        let status = if invalid {
            architectura_core::FpExceptionFlags::INVALID.bits()
        } else {
            0
        };
        Ok((value, status))
    }

    fn evaluate_fp(
        &mut self,
        request: &architectura::reference::FloatingPointRequest,
    ) -> Result<BitVector, architectura::reference::EnvironmentError> {
        use architectura::reference::FloatingPointRequest as Request;
        use architectura_core::FpCmp;

        let Request::Compare {
            predicate,
            left,
            right,
            bits,
        } = request
        else {
            return self.inner.evaluate_fp(request);
        };

        // Compare in the host's f32/f64. `partial_cmp` returns `None` exactly when
        // either operand is NaN, which is the ordered/unordered distinction the
        // predicates are defined over.
        let ordering = match bits {
            32 => {
                let l = f32::from_bits(left.low_u64() as u32);
                let r = f32::from_bits(right.low_u64() as u32);
                l.partial_cmp(&r)
            }
            64 => {
                let l = f64::from_bits(left.low_u64());
                let r = f64::from_bits(right.low_u64());
                l.partial_cmp(&r)
            }
            _ => return self.inner.evaluate_fp(request),
        };

        use std::cmp::Ordering;
        let result = match predicate {
            FpCmp::Oeq => ordering == Some(Ordering::Equal),
            FpCmp::One => matches!(ordering, Some(Ordering::Less | Ordering::Greater)),
            FpCmp::Olt => ordering == Some(Ordering::Less),
            FpCmp::Ole => matches!(ordering, Some(Ordering::Less | Ordering::Equal)),
            FpCmp::Ogt => ordering == Some(Ordering::Greater),
            FpCmp::Oge => matches!(ordering, Some(Ordering::Greater | Ordering::Equal)),
            FpCmp::Ord => ordering.is_some(),
            FpCmp::Uno => ordering.is_none(),
            FpCmp::Ueq => ordering.is_none() || ordering == Some(Ordering::Equal),
            FpCmp::Une => ordering != Some(Ordering::Equal),
            _ => return self.inner.evaluate_fp(request),
        };
        Ok(BitVector::from_u64(u64::from(result), 1).expect("a comparison is one bit"))
    }
}

// ───────────────────────── stack shape ─────────────────────────

/// Where the seeded stack lives.
const STACK_ADDRESS: u64 = 0x8000;

/// A shape for instructions with **no decoded operands** that address memory
/// through the implicit stack pointer (`PUSHF`/`POPF` and their D/Q forms).
///
/// `MemoryShape` does not fit: it supplies a decoded `[R15]` memory operand,
/// whereas these programs read `RegRef::StackPointer` and load or store through
/// it. The value on the stack is what `POPF` turns into flags, so it is swept
/// like an operand would be.
#[derive(Clone, Copy)]
pub struct StackShape {
    /// Transfer width in bits: 16/32/64 for the plain/D/Q forms.
    pub width: u16,
}

impl StackShape {
    pub fn insn(self) -> ScalarInsn {
        ScalarInsn {
            operands: Vec::new(),
            width: self.width,
        }
    }
}

/// Execute a stack-addressing program with `stacked` sitting at the stack
/// pointer.
pub fn execute_stack(
    name: &'static str,
    program: &'static SemProgram,
    shape: StackShape,
    stacked: u64,
    flags_in: u64,
    observed: &[Flag],
) -> Outcome {
    let insn = shape.insn();
    let mut environment = HostFpEnvironment::new();

    for index in 0..16u32 {
        for bits in [8u16, 16, 32, 64] {
            let _ = environment.inner_mut().set_register(
                regmap::gpr(index, bits),
                BitVector::from_u64(0, bits).expect("zero fits its width"),
            );
        }
    }
    // The stack pointer must point at mapped memory, and RSP is a 64-bit cell.
    environment
        .inner_mut()
        .set_register(
            regmap::gpr(regmap::RSP, 64),
            BitVector::from_u64(STACK_ADDRESS, 64).expect("an address fits 64 bits"),
        )
        .expect("the stack pointer is settable");

    // `POPF` reads and rewrites `RFLAGS_CONTROL` — the non-condition-code portion
    // of RFLAGS — because the stacked image carries DF/IF/TF alongside the six
    // status flags. Leaving it uninitialized made the concrete environment refuse
    // the read, so every POPF execution stopped at that op having written no
    // flags at all. Seeded from the stacked value so it varies across the sweep
    // rather than pinning one control word.
    environment
        .inner_mut()
        .set_register(
            regmap::system(regmap::RFLAGS_CONTROL, 64),
            BitVector::from_u64(stacked.rotate_left(23), 64).expect("a control word fits 64 bits"),
        )
        .expect("a system register is settable");

    // `POPF` also reads the `CS` selector: the current privilege level lives in
    // its low two bits and decides whether the stacked `IF`/`IOPL` may be applied.
    // Seeded at CPL 0 across all six selectors, so the privileged path is the one
    // exercised and the selector is never the reason a program cannot run.
    for index in 0..6u32 {
        let _ = environment.inner_mut().set_register(
            regmap::system(regmap::SEG_BASE + index, 16),
            BitVector::from_u64(0, 16).expect("a selector fits 16 bits"),
        );
    }

    // Generously sized: a push writes below the seeded pointer and a pop reads at
    // it, so map a window on both sides.
    let bytes = usize::from(shape.width / 8).max(1);
    let mut image = vec![0u8; bytes * 8];
    for (offset, byte) in stacked.to_le_bytes().iter().take(bytes).enumerate() {
        image[bytes * 4 + offset] = *byte;
    }
    environment
        .inner_mut()
        .initialize_memory_bytes(
            AddrSpace::Data,
            &BitVector::from_u64(STACK_ADDRESS - (bytes * 4) as u64, 64)
                .expect("an address fits 64 bits"),
            &image,
        )
        .expect("data memory is initializable");

    for (position, (_, storage)) in STATUS_FLAGS.iter().enumerate() {
        let bit = (flags_in >> position) & 1;
        environment
            .inner_mut()
            .set_register(
                regmap::flag(*storage),
                BitVector::from_u64(bit, 1).expect("a flag is one bit"),
            )
            .expect("a flag is a settable concrete register");
    }

    let mut emitter = ReferenceEmitter::new(&mut environment, reference_config());
    let control =
        run_program_case_with_limits(name, program, fidelity(), &insn, &mut emitter, &FLAG_LIMITS);
    let execution = emitter.finish_vm(control);
    let completion = completion_summary(name, &execution);

    let mut written = BTreeSet::new();
    for event in &execution.outcome.events {
        if let ExecutionEvent::RegisterWrite(delta) = event {
            for (flag, storage) in STATUS_FLAGS {
                if delta.register == regmap::flag(storage) {
                    written.insert(flag_label(flag));
                }
            }
        }
    }

    // The stack pointer is this shape's observable destination: a push or pop
    // adjusts it, and getting that wrong is as much a regression as a flag.
    let destination = environment
        .inner()
        .register(regmap::gpr(regmap::RSP, 64))
        .map(|value| value.low_u64());
    let flags = observed
        .iter()
        .map(|flag| {
            let storage = STATUS_FLAGS
                .iter()
                .find(|(candidate, _)| candidate == flag)
                .map(|(_, storage)| *storage)
                .expect("observed flags are x86 status flags");
            (
                flag_label(*flag),
                environment
                    .inner()
                    .register(regmap::flag(storage))
                    .map(|value| value.low_u64()),
            )
        })
        .collect();

    Outcome {
        completion,
        destination,
        written,
        flags,
    }
}

/// The stack-shape counterpart of `assert_semantics_preserved`.
pub fn assert_stack_semantics_preserved(
    name: &'static str,
    baseline: &'static SemProgram,
    current: &'static SemProgram,
    shape: StackShape,
) {
    assert_eq!(
        flag_effects(name, baseline),
        flag_effects(name, current),
        "{name}: the rewritten program declares different flag effects"
    );
    let observed = determinate_flags(name, baseline);
    assert_eq!(
        observed,
        determinate_flags(name, current),
        "{name}: the rewritten program determines a different set of flags"
    );
    assert!(
        !observed.is_empty(),
        "{name}: no determinate flags — this case would prove nothing"
    );

    let mut state = 0x1234_5678_9abc_def0u64;
    let mut stacked = vec![0u64, u64::MAX, 0x2c5, 0x0202, 0x8d5];
    while stacked.len() < 48 {
        stacked.push(next_random(&mut state));
    }
    for value in stacked {
        for flags_in in [0u64, 0b11_1111, 0b01_0101] {
            let before = execute_stack(name, baseline, shape, value, flags_in, &observed);
            let after = execute_stack(name, current, shape, value, flags_in, &observed);
            assert_eq!(
                before, after,
                "{name}: stacked {value:#x} with incoming flags {flags_in:#08b}                  produce different architectural state after the rewrite"
            );
        }
    }
}

fn next_random(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// Input vectors: the boundary values that make carry, sign, and parity
/// interesting, then pseudo-random fill.
pub fn input_vectors(shape: Shape, count: usize) -> Vec<Vec<u64>> {
    let mask = if shape.width >= 64 {
        u64::MAX
    } else {
        (1u64 << shape.width) - 1
    };
    let edges: [u64; 8] = [
        0,
        1,
        mask,
        mask ^ 1,
        1u64 << (shape.width - 1),
        (1u64 << (shape.width - 1)) - 1,
        0x55555555_55555555 & mask,
        0xff & mask,
    ];

    let mut vectors = Vec::new();
    for a in edges {
        for b in edges {
            vectors.push(
                (0..shape.operands)
                    .map(|index| if index % 2 == 0 { a } else { b })
                    .collect(),
            );
        }
    }
    let mut state = 0x2545_f491_4f6c_dd1d;
    while vectors.len() < count {
        vectors.push(
            (0..shape.operands)
                .map(|_| next_random(&mut state) & mask)
                .collect(),
        );
    }
    vectors
}

/// The whole contract: same declared flag effects, and same observable values on
/// every input vector for everything the program actually determines.
pub fn assert_semantics_preserved(
    name: &'static str,
    baseline: &'static SemProgram,
    current: &'static SemProgram,
    shape: Shape,
) {
    assert_eq!(
        flag_effects(name, baseline),
        flag_effects(name, current),
        "{name}: the rewritten program declares different flag effects"
    );

    let observed = determinate_flags(name, baseline);
    assert_eq!(
        observed,
        determinate_flags(name, current),
        "{name}: the rewritten program determines a different set of flags"
    );
    assert!(
        !observed.is_empty(),
        "{name}: no determinate flags — this case would prove nothing"
    );

    for vector in input_vectors(shape, 96) {
        for flags_in in [0u64, 0b11_1111, 0b01_0101] {
            let before = execute(name, baseline, shape, &vector, flags_in, &observed);
            let after = execute(name, current, shape, &vector, flags_in, &observed);
            assert_eq!(
                before, after,
                "{name}: operands {vector:x?} with incoming flags {flags_in:#08b} \
                 produce different architectural state after the rewrite"
            );
        }
    }
}

/// `assert_semantics_preserved` narrowed to a caller-chosen set of flags.
///
/// Used where a *deliberate* semantic correction made some flag architecturally
/// undefined that the pre-rewrite baseline had pinned to a determinate value.
/// Comparing those flags would assert exactly the behaviour that was corrected,
/// so the caller passes only the flags the instruction actually defines. The
/// written-flag set is still compared in full: a correction may change what a
/// flag is written with, never whether it is clobbered.
pub fn assert_semantics_preserved_over(
    name: &'static str,
    baseline: &'static SemProgram,
    current: &'static SemProgram,
    shape: Shape,
    defined: &[Flag],
) {
    assert_eq!(
        determinate_flags(name, baseline),
        determinate_flags(name, current),
        "{name}: the correction must not change which flags are written"
    );
    assert!(
        !defined.is_empty(),
        "{name}: no compared flags — this case would prove nothing"
    );

    for vector in input_vectors(shape, 96) {
        for flags_in in [0u64, 0b11_1111, 0b01_0101] {
            let before = execute(name, baseline, shape, &vector, flags_in, defined);
            let after = execute(name, current, shape, &vector, flags_in, defined);
            assert_eq!(
                before, after,
                "{name}: operands {vector:x?} with incoming flags {flags_in:#08b} \
                 produce different destination or defined-flag state after the rewrite"
            );
        }
    }
}
