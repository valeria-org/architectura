//! The x86-64 instruction forms of a real-world user-mode corpus, each checked
//! end to end: one representative encoding per form (iced `Code`, decoded
//! operand kinds, and the prefix the occurrence carried) decodes to exactly
//! that form, lifts through the checked path into valid RTL, and its
//! register-bit facts hold on the independent `archsem-ref` evaluator.
//!
//! The fact check executes every form from zero, all-ones, equal-operand and
//! random register states and an address-derived memory, then again after
//! randomizing every input bit the analysis reports undemanded. Both runs must
//! agree on the completion (including which fault ends the instruction), the
//! memory writes, and every demanded register result, and every written value
//! must satisfy its reported known bits and unsigned range. This runs under
//! full demand and with every written flag dropped. A REP form is analysed as
//! its root, body and latch together and executed whole, for counts 0 to 4.
//!
//! Forms iced marks CPL-0-only must also lift with an exception path: the
//! corpus executes them in user mode for the fault they raise.

#[path = "support/x86_corpus_forms.rs"]
mod corpus;
#[path = "support/x86_reference.rs"]
mod reference;

use architectura::ir::{Fragment, Node, RtlEmitter};
use architectura::reference::ReferenceExecution;
use architectura::simplify::{
    OutputDemand, RegisterBitAnalysis, RegisterReadDemand, RepeatBitAnalysis,
};
use architectura::x86::decode::{sem_index, IcedX86Decoder};
use architectura::x86::{profile_of, regmap, LONG64, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    lookup, BinaryMode, ControlTransferKind, DecodeContext, DecodeFeature, Decoder,
    EnabledFeatures, InsnView, LiftCtx, NoDecodeState, NoState, RegisterDesc, RegisterRole,
    ResourceLimits,
};
use iced_x86::{Code, Encoder, Instruction, OpCodeOperandKind, OpKind, Register, RepPrefixKind};
use reference::{check_write_facts, execute, execute_instruction, lift_repeat, FactCoverage, Rng};

/// Executions per demand and form.
const TRIALS: usize = 12;

fn code_named(name: &str) -> Code {
    Code::values()
        .find(|code| format!("{code:?}").eq_ignore_ascii_case(name))
        .unwrap_or_else(|| panic!("{name} is not an iced Code"))
}

fn op_kind_named(name: &str) -> OpKind {
    let normalized = |text: &str| text.replace('_', "").to_ascii_lowercase();
    OpKind::values()
        .find(|kind| normalized(&format!("{kind:?}")) == normalized(name))
        .unwrap_or_else(|| panic!("{name} is not an iced OpKind"))
}

/// A register of the class `kind` names. Each operand slot gets its own
/// register so no two explicit operands alias.
fn register_for(kind: OpCodeOperandKind, slot: usize) -> Register {
    use Register as R;
    let name = format!("{kind:?}");
    let fixed = match name.as_str() {
        "al" => Some(R::AL),
        "cl" => Some(R::CL),
        "ax" => Some(R::AX),
        "dx" => Some(R::DX),
        "eax" => Some(R::EAX),
        "rax" => Some(R::RAX),
        "st0" => Some(R::ST0),
        "sti_opcode" => Some(R::ST2),
        "seg_reg" => Some(R::DS),
        "cr_reg" => Some(R::CR0),
        "dr_reg" => Some(R::DR0),
        _ => None,
    };
    if let Some(register) = fixed {
        return register;
    }
    let bank: [Register; 4] = if name.starts_with("r8_") {
        [R::DL, R::BL, R::SIL, R::DIL]
    } else if name.starts_with("r16_") {
        [R::DX, R::BX, R::SI, R::DI]
    } else if name.starts_with("r32_") {
        [R::EDX, R::EBX, R::ESI, R::EDI]
    } else if name.starts_with("r64_") {
        [R::RDX, R::RBX, R::RSI, R::RDI]
    } else if name.starts_with("xmm") {
        [R::XMM2, R::XMM3, R::XMM4, R::XMM5]
    } else if name.starts_with("mm_") {
        [R::MM2, R::MM3, R::MM4, R::MM5]
    } else {
        panic!("no register class for operand kind {name}")
    };
    bank[slot % bank.len()]
}

/// The string forms, which iced builds from the address size alone.
fn string_instruction(code: Code) -> Instruction {
    let name = format!("{code:?}").to_ascii_lowercase();
    let (segment, rep) = (Register::None, RepPrefixKind::None);
    let built = match name.split('_').next().unwrap() {
        "movsb" => Instruction::with_movsb(64, segment, rep),
        "movsd" => Instruction::with_movsd(64, segment, rep),
        "movsq" => Instruction::with_movsq(64, segment, rep),
        "cmpsb" => Instruction::with_cmpsb(64, segment, rep),
        "cmpsd" => Instruction::with_cmpsd(64, segment, rep),
        "lodsb" => Instruction::with_lodsb(64, segment, rep),
        "lodsw" => Instruction::with_lodsw(64, segment, rep),
        "lodsd" => Instruction::with_lodsd(64, segment, rep),
        "outsb" => Instruction::with_outsb(64, segment, rep),
        "outsd" => Instruction::with_outsd(64, segment, rep),
        "stosb" => Instruction::with_stosb(64, rep),
        "stosd" => Instruction::with_stosd(64, rep),
        "scasb" => Instruction::with_scasb(64, rep),
        "scasd" => Instruction::with_scasd(64, rep),
        "insb" => Instruction::with_insb(64, rep),
        "insd" => Instruction::with_insd(64, rep),
        other => panic!("no string constructor for {other}"),
    };
    built.expect("valid string instruction")
}

/// One representative encoding of a corpus form: `[r8+r9*4+0x40]` for a
/// memory operand, 5 for an immediate (1 for the fixed-one shifts), and the
/// occurrence's prefix byte in front.
fn encode(code: Code, kinds: &[&str], prefix: &str) -> Vec<u8> {
    let mut insn = if kinds
        .iter()
        .any(|kind| kind.contains("rsi") || kind.contains("rdi"))
    {
        string_instruction(code)
    } else if kinds == ["near_branch64"] {
        Instruction::with_branch(code, 0x1040).expect("valid branch")
    } else {
        let mut insn = Instruction::default();
        for (slot, kind) in kinds.iter().enumerate() {
            let operand = slot as u32;
            let op_kind = op_kind_named(kind);
            insn.set_op_kind(operand, op_kind);
            match op_kind {
                OpKind::Register => insn
                    .set_op_register(operand, register_for(code.op_code().op_kind(operand), slot)),
                OpKind::Memory => match code.op_code().op_kind(operand) {
                    OpCodeOperandKind::mem_offs => {
                        insn.set_memory_displacement64(0x2000);
                        insn.set_memory_displ_size(8);
                    }
                    OpCodeOperandKind::seg_rBX_al => {
                        insn.set_memory_base(Register::RBX);
                        insn.set_memory_index(Register::AL);
                    }
                    _ => {
                        insn.set_memory_base(Register::R8);
                        insn.set_memory_index(Register::R9);
                        insn.set_memory_index_scale(4);
                        insn.set_memory_displacement64(0x40);
                        insn.set_memory_displ_size(1);
                    }
                },
                OpKind::Immediate64 => insn.set_immediate64(0x8877_6655_4433_2211),
                OpKind::Immediate8_2nd => insn.set_immediate8_2nd(0),
                OpKind::Immediate16 => insn.set_immediate16(0x20),
                _ => {
                    let value = if format!("{code:?}").ends_with("_1") {
                        1
                    } else {
                        5
                    };
                    insn.try_set_immediate_i32(operand, value)
                        .expect("immediate fits its operand");
                }
            }
        }
        insn
    };
    insn.set_code(code);
    let mut encoder = Encoder::new(64);
    encoder
        .encode(&insn, 0x1000)
        .unwrap_or_else(|error| panic!("{code:?}: {error}"));
    let mut bytes = encoder.take_buffer();
    let prefix = match prefix {
        "" => return bytes,
        "lock" => 0xf0,
        "rep" => 0xf3,
        "repne" => 0xf2,
        "es" => 0x26,
        "cs" => 0x2e,
        "ss" => 0x36,
        "ds" => 0x3e,
        "fs" => 0x64,
        "gs" => 0x65,
        other => panic!("unknown prefix {other}"),
    };
    bytes.insert(0, prefix);
    bytes
}

/// A corpus form, encoded and lifted.
struct Form {
    name: String,
    code: Code,
    bytes: Vec<u8>,
    fragment: Fragment,
}

fn lift(name: &str, kinds: &str, prefix: &str) -> Form {
    let code = code_named(name);
    let kinds: Vec<&str> = kinds.split(',').filter(|kind| !kind.is_empty()).collect();
    let bytes = encode(code, &kinds, prefix);
    let label = format!("{name} {} {prefix} ({bytes:02x?})", kinds.join(","));

    let native = iced_x86::Decoder::with_ip(64, &bytes, 0x1000, 0).decode();
    assert_eq!(native.code(), code, "{label}: decodes to its own form");
    assert_eq!(native.len(), bytes.len(), "{label}: decodes every byte");
    let decoded_kinds: Vec<OpKind> = (0..native.op_count()).map(|i| native.op_kind(i)).collect();
    let wanted: Vec<OpKind> = kinds.iter().map(|kind| op_kind_named(kind)).collect();
    assert_eq!(
        decoded_kinds, wanted,
        "{label}: decodes to its operand kinds"
    );
    match prefix {
        "lock" => assert!(native.has_lock_prefix(), "{label}"),
        "rep" => assert!(native.has_rep_prefix(), "{label}"),
        "repne" => assert!(native.has_repne_prefix(), "{label}"),
        _ => {}
    }

    let context = DecodeContext::for_manifest(
        &X86_MANIFEST,
        LONG64,
        EnabledFeatures::try_from_iter(
            (0..X86_MANIFEST.extensions.len()).map(|id| DecodeFeature(id as u16)),
            &ResourceLimits::STANDARD,
        )
        .unwrap(),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .unwrap();
    let insn = IcedX86Decoder
        .decode(&bytes, 0x1000, &context)
        .unwrap_or_else(|error| panic!("{label}: {error:?}"))
        .instruction;
    let index = sem_index(insn.instruction()).unwrap_or_else(|| panic!("{label}: no row"));
    let entry = lookup(X86_SEMANTICS, index).expect("valid index");
    let mut emitter = RtlEmitter::new();
    let mut state = NoState;
    let control = {
        let mut ctx = LiftCtx {
            emitter: &mut emitter,
            arch: &X86_MANIFEST,
            mode: LONG64,
            profile: profile_of(LONG64).unwrap(),
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };
        architectura::x86::lift(&mut ctx, &insn, entry)
            .unwrap_or_else(|error| panic!("{label}: checked lift refused: {error}"))
    };
    let fragment = emitter.finish(control);
    fragment
        .validate()
        .unwrap_or_else(|error| panic!("{label}: invalid RTL: {error:?}"));
    Form {
        name: label,
        code,
        bytes,
        fragment,
    }
}

fn forms() -> impl Iterator<Item = Form> {
    corpus::CORPUS_FORMS
        .iter()
        .map(|(name, kinds, prefix)| lift(name, kinds, prefix))
}

#[test]
fn every_corpus_form_decodes_and_lifts_to_valid_rtl() {
    assert_eq!(forms().count(), corpus::CORPUS_FORMS.len());
}

/// Whether the fragment has a path that ends the instruction in an exception:
/// a fault or trap node, a faulting opaque boundary, or a trap terminal.
/// Ordinary memory accesses do not count; every form with a memory operand
/// has those.
fn has_exception_site(fragment: &Fragment) -> bool {
    fragment.nodes.iter().any(|node| match node {
        Node::Fault { .. } | Node::TrapIf { .. } => true,
        Node::Intrinsic { descriptor, .. } | Node::IntrinsicMulti { descriptor, .. } => {
            descriptor.as_ref().may_fault()
        }
        _ => false,
    }) || matches!(
        fragment.control.kind(),
        ControlTransferKind::Trap | ControlTransferKind::ConditionalTrap
    )
}

/// iced marks the forms that only execute at CPL 0. A user-mode consumer
/// sees each of them raise an exception (or leave to a monitor), so the lifted
/// RTL must carry that path rather than a plain fall-through.
#[test]
fn cpl0_only_corpus_forms_expose_their_exception() {
    let (privileged, silent): (Vec<Form>, Vec<Form>) = forms()
        .filter(|form| !form.code.op_code().cpl3())
        .partition(|form| has_exception_site(&form.fragment));
    let silent: Vec<&str> = silent.iter().map(|form| form.name.as_str()).collect();
    assert!(
        silent.is_empty(),
        "CPL-0-only forms lift without an exception path: {silent:#?}"
    );
    assert!(!privileged.is_empty(), "the corpus has CPL-0-only forms");
}

/// The value written to `register` keeps only the bits `demand` observes.
fn written_mask(demand: &OutputDemand, register: RegisterDesc) -> Vec<u64> {
    let mut mask = vec![0; usize::from(register.bits).div_ceil(64)];
    for bit in 0..register.bits {
        let parent_bit = usize::from(register.id.offset + bit);
        let demanded = demand.register_mask(register.id).is_none_or(|parent| {
            parent
                .get(parent_bit / 64)
                .is_some_and(|limb| limb & (1 << (parent_bit % 64)) != 0)
        });
        if demanded {
            mask[usize::from(bit) / 64] |= 1 << (bit % 64);
        }
    }
    mask
}

fn observed(
    execution: &ReferenceExecution,
    demand: &OutputDemand,
) -> Vec<(RegisterDesc, Vec<u64>)> {
    execution
        .outcome
        .state_delta
        .registers
        .iter()
        .filter_map(|delta| {
            let mask = written_mask(demand, delta.register);
            mask.iter().any(|limb| *limb != 0).then(|| {
                let value = delta
                    .value
                    .limbs()
                    .iter()
                    .zip(&mask)
                    .map(|(limb, mask)| limb & mask)
                    .collect();
                (delta.register, value)
            })
        })
        .collect()
}

/// A register state for trial `trial`: all zero, all ones, every register
/// equal, or random.
fn state(reads: &[RegisterDesc], trial: usize, rng: &mut Rng) -> Vec<(RegisterDesc, Vec<u64>)> {
    let shared = rng.limbs(512);
    reads
        .iter()
        .map(|register| {
            let bits = register.bits;
            let limbs = usize::from(bits).div_ceil(64);
            let mut value = match trial {
                0 => vec![0; limbs],
                1 => vec![u64::MAX; limbs],
                2 => shared[..limbs].to_vec(),
                _ => rng.limbs(bits),
            };
            if !bits.is_multiple_of(64) {
                *value.last_mut().unwrap() &= (1 << (bits % 64)) - 1;
            }
            (*register, value)
        })
        .collect()
}

/// The demands every form is checked under: full, and every flag the form
/// writes dropped.
fn demands(fragments: &[&Fragment]) -> [OutputDemand; 2] {
    let mut no_flags = OutputDemand::all();
    for node in fragments.iter().flat_map(|fragment| &fragment.nodes) {
        if let Node::WriteReg { reg, .. } | Node::WriteRegCond { reg, .. } = node
            && reg.id.role == RegisterRole::Flag
        {
            no_flags.drop_register(reg.id);
        }
    }
    [OutputDemand::all(), no_flags]
}

/// `base` with every undemanded bit of every read register randomized.
fn flip_undemanded(
    base: &[(RegisterDesc, Vec<u64>)],
    reads: &[RegisterReadDemand],
    rng: &mut Rng,
    flipped_bits: &mut u64,
) -> Vec<(RegisterDesc, Vec<u64>)> {
    base.iter()
        .zip(reads)
        .map(|((register, limbs), read)| {
            let noise = rng.limbs(register.bits);
            let limbs = limbs
                .iter()
                .zip(noise)
                .zip(read.demanded.limbs())
                .map(|((value, noise), demanded)| {
                    let change = noise & !demanded;
                    *flipped_bits += u64::from(change.count_ones());
                    value ^ change
                })
                .collect();
            (*register, limbs)
        })
        .collect()
}

fn assert_same_outcome(
    name: &str,
    demand: &OutputDemand,
    reads: &[RegisterReadDemand],
    left: &ReferenceExecution,
    right: &ReferenceExecution,
) {
    assert_eq!(
        format!("{:?}", left.completion),
        format!("{:?}", right.completion),
        "{name}: the completion changed with undemanded bits ({demand:?})"
    );
    assert_eq!(
        left.outcome.state_delta.memory, right.outcome.state_delta.memory,
        "{name}: memory writes changed with undemanded bits ({demand:?})"
    );
    assert_eq!(
        observed(left, demand),
        observed(right, demand),
        "{name}: demanded register results changed ({demand:?})\nreads: {reads:?}"
    );
}

fn check_bit_facts(form: &Form, rng: &mut Rng, coverage: &mut FactCoverage) -> u64 {
    if form.fragment.control.repeat().is_some() {
        return check_repeat_bit_facts(form, rng);
    }
    let name = &form.name;
    let fragment = &form.fragment;
    let analysis = RegisterBitAnalysis::new(fragment.clone())
        .unwrap_or_else(|error| panic!("{name}: no register-bit facts: {error}"));
    let full = analysis.effects(&OutputDemand::all());
    let mut flipped_bits = 0;
    for demand in demands(&[fragment]) {
        let effects = analysis.effects(&demand);
        let reads: Vec<RegisterDesc> = effects.reads.iter().map(|read| read.register).collect();
        for trial in 0..TRIALS {
            let (memory, choice) = (rng.next(), rng.next());
            let base = state(&reads, trial, rng);
            let flipped = flip_undemanded(&base, &effects.reads, rng, &mut flipped_bits);
            let left = execute(fragment, &base, memory, choice);
            let right = execute(fragment, &flipped, memory, choice);
            check_write_facts(name, fragment, &full, &left, coverage);
            check_write_facts(name, fragment, &full, &right, coverage);
            assert_same_outcome(
                name,
                &demand,
                &effects.reads,
                &left.execution,
                &right.execution,
            );
        }
    }
    flipped_bits
}

/// A REP form is analysed as its root, body and latch together, and checked
/// by running the whole instruction, every iteration, for counts 0 to 4.
fn check_repeat_bit_facts(form: &Form, rng: &mut Rng) -> u64 {
    let name = &form.name;
    let (root, body, latch) = lift_repeat(&form.bytes);
    let demands = demands(&[&root, &body, &latch]);
    let analysis = RepeatBitAnalysis::new(root, body, latch)
        .unwrap_or_else(|error| panic!("{name}: no register-bit facts: {error}"));
    let mut flipped_bits = 0;
    for demand in demands {
        let effects = analysis.effects(&demand);
        let reads: Vec<RegisterDesc> = effects.reads.iter().map(|read| read.register).collect();
        for trial in 0..TRIALS {
            let (memory, choice) = (rng.next(), rng.next());
            let mut base = state(&reads, trial, rng);
            for (register, limbs) in &mut base {
                if register.id.role == RegisterRole::Physical && register.id.cid == regmap::RCX {
                    limbs.fill(0);
                    limbs[0] = (trial % 5) as u64;
                }
            }
            let flipped = flip_undemanded(&base, &effects.reads, rng, &mut flipped_bits);
            let (left, left_iterations) = execute_instruction(&form.bytes, &base, memory, choice);
            let (right, right_iterations) =
                execute_instruction(&form.bytes, &flipped, memory, choice);
            assert!(left_iterations.is_some(), "{name}: the repetition ends");
            assert_eq!(
                left_iterations, right_iterations,
                "{name}: the iteration count changed with undemanded bits ({demand:?})"
            );
            assert_same_outcome(name, &demand, &effects.reads, &left, &right);
        }
    }
    flipped_bits
}

#[test]
fn corpus_bit_facts_hold_on_the_reference_evaluator() {
    let mut rng = Rng(0x5851_f42d_4c95_7f2d);
    let mut coverage = FactCoverage::default();
    let mut flipped_bits = 0;
    for form in forms() {
        flipped_bits += check_bit_facts(&form, &mut rng, &mut coverage);
    }
    assert!(flipped_bits > 0, "the check must randomize undemanded bits");
    assert!(
        coverage.values > 10_000 && coverage.known_bits > 0 && coverage.ranged > 0,
        "the fact check must cover written values with known bits and ranges"
    );
}
