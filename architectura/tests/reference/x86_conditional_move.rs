//! Concrete execution of the integer `CMOVcc` family.
//!
//! `CMOVcc` had only structural coverage before this file: a parity test pinning
//! the Asem source's four-slot select structure, and
//! `flag_demand_tests` proving the ZF read survives demand narrowing. Neither
//! can see a wrong *predicate* — both sides of a parity test are generated from
//! the same condition evaluator.
//!
//! The predicate sweep here is **exhaustive** over the five status flags every
//! `cc` can name (CF, PF, ZF, SF, OF) crossed with all sixteen conditions,
//! checked against predicates written out from the Intel SDM's `cc` table rather
//! than derived from `architectura_core::Cond`.
//!
//! Two `CMOVcc` properties are invisible to `ConcreteEnvironment`, which models
//! exact register cells and no sub-register aliasing, so they are checked on the
//! structures the rest of the pipeline consumes:
//!
//! * a 32-bit `CMOVcc` zeroes bits 63:32 of its destination *even when the
//!   condition is false* (SDM: `ELSE IF OperandSize = 32 THEN DEST[63:32] = 0`),
//!   which is the register view the IR stage derives from the emitted write; and
//! * the memory source is loaded unconditionally, so an untaken `CMOVcc` still
//!   faults on a bad address.

use architectura::ir::{register_view, WriteKind};
use architectura::record::{ActionRecorder, SemanticAction};
use architectura::reference::{
    BitVector, ConcreteEnvironment, ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig,
};
use architectura::x86::decode::{sem_index, IcedX86Decoder};
use architectura::x86::{profile_of, regmap, LONG64, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    lookup, BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, GuardPolicy,
    InsnView, LiftCtx, NoDecodeState, NoState, RegisterWritePolicy, ResourceLimits,
};

/// The five status flags a `cc` can name. DF and AF are never read by a `cc`;
/// AF is seeded and re-checked so a stray flag write would show up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Flags {
    carry: bool,
    parity: bool,
    zero: bool,
    sign: bool,
    overflow: bool,
}

impl Flags {
    /// The `index`-th of the 32 flag combinations.
    fn from_index(index: u8) -> Flags {
        Flags {
            carry: index & 1 != 0,
            parity: index & 2 != 0,
            zero: index & 4 != 0,
            sign: index & 8 != 0,
            overflow: index & 16 != 0,
        }
    }
}

/// One row of the `cc` table: mnemonic, second opcode byte, and the predicate
/// transcribed from the SDM rather than derived from the model's evaluator.
type Condition = (&'static str, u8, fn(Flags) -> bool);

const CONDITIONS: &[Condition] = &[
    ("CMOVO", 0x40, |f| f.overflow),
    ("CMOVNO", 0x41, |f| !f.overflow),
    ("CMOVB", 0x42, |f| f.carry),
    ("CMOVAE", 0x43, |f| !f.carry),
    ("CMOVE", 0x44, |f| f.zero),
    ("CMOVNE", 0x45, |f| !f.zero),
    ("CMOVBE", 0x46, |f| f.carry || f.zero),
    ("CMOVA", 0x47, |f| !f.carry && !f.zero),
    ("CMOVS", 0x48, |f| f.sign),
    ("CMOVNS", 0x49, |f| !f.sign),
    ("CMOVP", 0x4a, |f| f.parity),
    ("CMOVNP", 0x4b, |f| !f.parity),
    ("CMOVL", 0x4c, |f| f.sign != f.overflow),
    ("CMOVGE", 0x4d, |f| f.sign == f.overflow),
    ("CMOVLE", 0x4e, |f| f.zero || f.sign != f.overflow),
    ("CMOVG", 0x4f, |f| !f.zero && f.sign == f.overflow),
];

/// AF is not in any `cc`; seeding it true makes a spurious clear visible.
const SEED_AUX: bool = true;

fn decode_context() -> DecodeContext<NoDecodeState> {
    DecodeContext::for_manifest(
        &X86_MANIFEST,
        LONG64,
        EnabledFeatures::try_from_iter(
            (0..X86_MANIFEST.extensions.len()).map(|id| {
                DecodeFeature(u16::try_from(id).expect("x86 extension catalog fits u16"))
            }),
            &ResourceLimits::STANDARD,
        )
        .expect("all x86 extensions form a valid feature set"),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .expect("long64 decode context")
}

/// `CMOVcc RAX, RBX` at `bits`: REX.W for 64, the operand-size prefix for 16.
fn encoding(opcode: u8, bits: u16) -> Vec<u8> {
    match bits {
        64 => vec![0x48, 0x0f, opcode, 0xc3],
        32 => vec![0x0f, opcode, 0xc3],
        16 => vec![0x66, 0x0f, opcode, 0xc3],
        other => panic!("no CMOVcc form at {other} bits"),
    }
}

fn flag_of(environment: &ConcreteEnvironment, cid: u32) -> bool {
    environment
        .register(regmap::flag(cid))
        .expect("flag was seeded")
        .low_u64()
        != 0
}

struct Outcome {
    destination: u64,
    flags: Flags,
    aux: bool,
}

/// Run one `CMOVcc RAX, RBX` over seeded operands and flags.
fn execute(bytes: &[u8], bits: u16, destination_in: u64, source: u64, flags: Flags) -> Outcome {
    let instruction = IcedX86Decoder
        .decode(bytes, 0x1000, &decode_context())
        .unwrap_or_else(|error| panic!("{bytes:02x?} did not decode: {error}"))
        .instruction;
    let entry = lookup(
        X86_SEMANTICS,
        sem_index(instruction.instruction()).expect("decoded form has a semantic row"),
    )
    .expect("decoder semantic index is in range");

    let destination = regmap::gpr(regmap::RAX, bits);
    let source_reg = regmap::gpr(regmap::RBX, bits);
    let mut environment = ConcreteEnvironment::new();
    environment
        .set_register(
            destination,
            BitVector::from_u64(destination_in, bits).expect("destination seed"),
        )
        .expect("destination width");
    environment
        .set_register(
            source_reg,
            BitVector::from_u64(source, bits).expect("source seed"),
        )
        .expect("source width");
    if bits == 32 {
        environment
            .set_register(
                regmap::gpr(regmap::RAX, 64),
                BitVector::from_u64(destination_in, 64).expect("parent destination"),
            )
            .expect("32-bit destination parent");
        environment
            .set_register(
                regmap::gpr(regmap::RBX, 64),
                BitVector::from_u64(source, 64).expect("parent source"),
            )
            .expect("32-bit source parent");
    }
    for (cid, value) in [
        (regmap::CF, flags.carry),
        (regmap::PF, flags.parity),
        (regmap::ZF, flags.zero),
        (regmap::SF, flags.sign),
        (regmap::OF, flags.overflow),
        (regmap::AF, SEED_AUX),
    ] {
        environment
            .set_register(
                regmap::flag(cid),
                BitVector::from_u64(u64::from(value), 1).expect("flag bit"),
            )
            .expect("flags are one bit wide");
    }

    let mut emitter = ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
    let mut state = NoState;
    let control = {
        let mut context = LiftCtx {
            emitter: &mut emitter,
            arch: &X86_MANIFEST,
            mode: LONG64,
            profile: profile_of(LONG64).expect("long64 profile"),
            insn_va: instruction.address(),
            next_va: instruction.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };
        architectura::x86::lift(&mut context, &instruction, entry)
    };
    let execution = emitter.finish_vm(control);
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{bytes:02x?} crossed a reference boundary: {:?}",
        execution.completion
    );

    Outcome {
        destination: environment
            .register(if bits == 32 {
                regmap::gpr(regmap::RAX, 64)
            } else {
                destination
            })
            .expect("destination readable")
            .low_u64(),
        flags: Flags {
            carry: flag_of(&environment, regmap::CF),
            parity: flag_of(&environment, regmap::PF),
            zero: flag_of(&environment, regmap::ZF),
            sign: flag_of(&environment, regmap::SF),
            overflow: flag_of(&environment, regmap::OF),
        },
        aux: flag_of(&environment, regmap::AF),
    }
}

/// Record the action stream of one instruction lifted through the crate's own
/// dispatch.
fn actions(bytes: &[u8]) -> Vec<SemanticAction> {
    let instruction = IcedX86Decoder
        .decode(bytes, 0x1000, &decode_context())
        .expect("decodes")
        .instruction;
    let entry = lookup(
        X86_SEMANTICS,
        sem_index(instruction.instruction()).expect("decoded form has a semantic row"),
    )
    .expect("decoder semantic index is in range");
    let mut recorder = ActionRecorder::new();
    let mut state = NoState;
    {
        let mut context = LiftCtx {
            emitter: &mut recorder,
            arch: &X86_MANIFEST,
            mode: LONG64,
            profile: profile_of(LONG64).expect("long64 profile"),
            insn_va: instruction.address(),
            next_va: instruction.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };
        architectura::x86::lift(&mut context, &instruction, entry).expect("lifts");
    }
    recorder.actions
}

/// Every condition against every combination of the flags a `cc` can read.
#[test]
fn every_condition_selects_per_the_sdm_predicate_table() {
    const DESTINATION: u64 = 0x0123_4567_89ab_cdef;
    const SOURCE: u64 = 0xfedc_ba98_7654_3210;

    for &(mnemonic, opcode, predicate) in CONDITIONS {
        let bytes = encoding(opcode, 64);
        for index in 0..32u8 {
            let flags = Flags::from_index(index);
            let outcome = execute(&bytes, 64, DESTINATION, SOURCE, flags);
            let expected = if predicate(flags) {
                SOURCE
            } else {
                DESTINATION
            };
            assert_eq!(
                outcome.destination,
                expected,
                "{mnemonic} with {flags:?} must {} its source",
                if predicate(flags) { "take" } else { "reject" }
            );
            assert_eq!(
                outcome.flags, flags,
                "{mnemonic} must leave the status flags alone"
            );
            assert_eq!(outcome.aux, SEED_AUX, "{mnemonic} must not touch AF");
        }
    }
}

fn mask(bits: u16) -> u64 {
    if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

/// The taken and untaken paths at each encodable operand size, on the exact
/// register cell. Sub-register aliasing is checked separately below.
#[test]
fn each_operand_size_moves_its_own_width() {
    for bits in [16u16, 32, 64] {
        let destination = 0x0123_4567_89ab_cdef & mask(bits);
        let source = 0xfedc_ba98_7654_3210 & mask(bits);
        let taken = execute(
            &encoding(0x44, bits),
            bits,
            destination,
            source,
            Flags::from_index(4),
        );
        assert_eq!(taken.destination, source, "taken CMOVE at {bits} bits");
        let untaken = execute(
            &encoding(0x44, bits),
            bits,
            destination,
            source,
            Flags::from_index(0),
        );
        assert_eq!(
            untaken.destination, destination,
            "untaken CMOVE at {bits} bits"
        );
    }
}

/// The single destination write of a `CMOVcc`, as `(descriptor, policy)`.
fn destination_write(bytes: &[u8]) -> (architectura_core::RegisterDesc, RegisterWritePolicy) {
    let writes: Vec<_> = actions(bytes)
        .into_iter()
        .filter_map(|action| match action {
            SemanticAction::WriteReg { reg, policy, .. } => Some((reg, policy)),
            _ => None,
        })
        .collect();
    assert_eq!(writes.len(), 1, "CMOVcc writes exactly its destination");
    writes[0]
}

/// SDM: a 32-bit `CMOVcc` clears `DEST[63:32]` on *both* paths. `write_dst`
/// applies `WriteRules::gpr_zero_extend_to`, so the emitted write is already
/// the 64-bit parent.
#[test]
fn thirty_two_bit_destinations_zero_the_upper_half_on_both_paths() {
    let (reg, policy) = destination_write(&encoding(0x44, 32));
    assert_eq!(policy, RegisterWritePolicy::Default);
    assert_eq!(reg.bits, 64);
    assert_eq!(
        register_view(reg, &X86_MANIFEST.register_file).write,
        WriteKind::Replace,
        "a 32-bit CMOVcc write is the zero-extended 64-bit parent"
    );

    let (reg, _) = destination_write(&encoding(0x44, 16));
    assert_eq!(
        register_view(reg, &X86_MANIFEST.register_file).write,
        WriteKind::Merge,
        "a 16-bit CMOVcc must preserve the upper bits of its parent"
    );

    let (reg, _) = destination_write(&encoding(0x44, 64));
    assert_eq!(
        register_view(reg, &X86_MANIFEST.register_file).write,
        WriteKind::Replace,
    );
}

/// SDM: the source operand may be read whether or not the condition holds, so an
/// untaken `CMOVcc` still faults on a bad address. The load must therefore be
/// unguarded, and the condition must apply only to the value.
#[test]
fn a_memory_source_is_loaded_unconditionally() {
    // CMOVE EAX, [RBX]
    let stream = actions(&[0x0f, 0x44, 0x03]);
    let loads: Vec<_> = stream
        .iter()
        .filter_map(|action| match action {
            SemanticAction::Load { request, .. } => Some(request),
            _ => None,
        })
        .collect();
    assert_eq!(loads.len(), 1, "one load for the memory source");
    assert_eq!(
        loads[0].guard,
        GuardPolicy::Unconditional,
        "an untaken CMOVcc still reads (and can fault on) its memory source"
    );
    assert_eq!(loads[0].data_width_bits, 32);
    assert!(
        stream
            .iter()
            .any(|action| matches!(action, SemanticAction::Select { .. })),
        "the condition selects the value, not the access"
    );
    assert!(
        !stream
            .iter()
            .any(|action| matches!(action, SemanticAction::Store { .. })),
        "CMOVcc never writes memory"
    );
}
