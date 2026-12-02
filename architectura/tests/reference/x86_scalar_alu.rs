//! Concrete execution of the x86 scalar GPR ALU family.
//!
//! `SUB`/`ADC`/`SBB`/`AND`/`OR`/`XOR`/`TEST`/`INC`/`DEC`/`NEG`/`NOT` moved from
//! the shared `Pattern::BinaryRmw`/`Test`/`IncDec`/`Unary` templates to
//! `archsem-x86/semantics/scalar_alu.asem`. A structural parity test cannot see a wrong
//! flag formula, and two of these routes have a flag contract that is easy to
//! lose in translation:
//!
//! * `INC`/`DEC` **preserve** CF. The shared template did that by reading CF
//!   before the flag engine and writing it back after; an ASEM `flags` block has
//!   to reproduce both halves, because the engine's recipe writes CF
//!   unconditionally.
//! * `NOT` writes **no** flags at all, unlike every other `Pattern::Unary` row.
//!
//! Every case below is checked against a model computed in `i128`/`u128`, where
//! nothing wraps, and the 8-bit sweeps are exhaustive over both operands.

use architectura::reference::{
    BitVector, ConcreteEnvironment, ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig,
};
use architectura::x86::decode::{sem_index, IcedX86Decoder};
use architectura::x86::{profile_of, regmap, LONG64, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    lookup, BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, InsnView, LiftCtx,
    NoDecodeState, NoState, ResourceLimits,
};

#[macro_use]
#[path = "support/shard.rs"]
mod shard;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Flags {
    carry: bool,
    overflow: bool,
    zero: bool,
    sign: bool,
    aux: bool,
    parity: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Outcome {
    destination: u64,
    flags: Flags,
}

/// Seeded before every execution, so "left untouched" is distinguishable from
/// "written to this value" for each flag independently.
const SEED: bool = true;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    Sub,
    Adc,
    Sbb,
    And,
    Or,
    Xor,
    Test,
    Inc,
    Dec,
    Neg,
    Not,
}

impl Op {
    fn mnemonic(self) -> &'static str {
        match self {
            Op::Sub => "SUB",
            Op::Adc => "ADC",
            Op::Sbb => "SBB",
            Op::And => "AND",
            Op::Or => "OR",
            Op::Xor => "XOR",
            Op::Test => "TEST",
            Op::Inc => "INC",
            Op::Dec => "DEC",
            Op::Neg => "NEG",
            Op::Not => "NOT",
        }
    }

    /// `RAX, RBX` (or the single-operand `RAX`) at `bits`, as machine code.
    ///
    /// The decoded mnemonic is asserted against [`Op::mnemonic`] before
    /// execution, so a mistyped opcode fails loudly instead of quietly
    /// measuring some other instruction.
    fn encoding(self, bits: u16) -> Vec<u8> {
        // ModRM for `r/m = RAX/AL, reg = RBX/BL` (11 011 000) and, for the
        // single-operand group-3/5 opcodes, the /digit in the reg field.
        let (opcode8, opcode) = match self {
            Op::Sub => (0x28, 0x29),
            Op::Adc => (0x10, 0x11),
            Op::Sbb => (0x18, 0x19),
            Op::And => (0x20, 0x21),
            Op::Or => (0x08, 0x09),
            Op::Xor => (0x30, 0x31),
            Op::Test => (0x84, 0x85),
            Op::Inc | Op::Dec => (0xFE, 0xFF),
            Op::Neg | Op::Not => (0xF6, 0xF7),
        };
        let modrm = match self {
            Op::Inc => 0xC0,
            Op::Dec => 0xC8,
            Op::Not => 0xD0,
            Op::Neg => 0xD8,
            _ => 0xD8,
        };
        let mut bytes = Vec::new();
        if bits == 16 {
            bytes.push(0x66);
        }
        if bits == 64 {
            bytes.push(0x48);
        }
        bytes.push(if bits == 8 { opcode8 } else { opcode });
        bytes.push(modrm);
        bytes
    }
}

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

fn flag(environment: &ConcreteEnvironment, cid: u32) -> bool {
    environment
        .register(regmap::flag(cid))
        .expect("flag was written or seeded")
        .low_u64()
        != 0
}

fn execute(op: Op, bits: u16, a: u64, b: u64, carry_in: bool) -> Outcome {
    let bytes = op.encoding(bits);
    let instruction = IcedX86Decoder
        .decode(&bytes, 0x1000, &decode_context())
        .unwrap_or_else(|error| panic!("{bytes:02x?} did not decode: {error}"))
        .instruction;
    let entry = lookup(
        X86_SEMANTICS,
        sem_index(instruction.instruction()).expect("decoded form has a semantic row"),
    )
    .expect("decoder semantic index is in range");
    assert_eq!(
        entry.mnemonic,
        op.mnemonic(),
        "{bytes:02x?} at {bits} bits decoded as {}, not {}",
        entry.mnemonic,
        op.mnemonic()
    );

    let destination = regmap::gpr(regmap::RAX, bits);
    let source = regmap::gpr(regmap::RBX, bits);
    let mut environment = ConcreteEnvironment::new();
    environment
        .set_register(
            destination,
            BitVector::from_u64(a, bits).expect("operand a"),
        )
        .expect("destination width");
    environment
        .set_register(source, BitVector::from_u64(b, bits).expect("operand b"))
        .expect("source width");
    if bits == 32 {
        environment
            .set_register(
                regmap::gpr(regmap::RAX, 64),
                BitVector::from_u64(a, 64).expect("parent a"),
            )
            .expect("32-bit writes observe the 64-bit parent");
        environment
            .set_register(
                regmap::gpr(regmap::RBX, 64),
                BitVector::from_u64(b, 64).expect("parent b"),
            )
            .expect("32-bit source parent");
    }
    for (cid, value) in [
        (regmap::CF, carry_in),
        (regmap::OF, SEED),
        (regmap::ZF, SEED),
        (regmap::SF, SEED),
        (regmap::AF, SEED),
        (regmap::PF, SEED),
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
        "{} crossed a reference boundary: {:?}",
        op.mnemonic(),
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
            .low_u64()
            & mask(bits),
        flags: Flags {
            carry: flag(&environment, regmap::CF),
            overflow: flag(&environment, regmap::OF),
            zero: flag(&environment, regmap::ZF),
            sign: flag(&environment, regmap::SF),
            aux: flag(&environment, regmap::AF),
            parity: flag(&environment, regmap::PF),
        },
    }
}

fn mask(bits: u16) -> u64 {
    if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

fn sign_extend(value: u64, bits: u16) -> i128 {
    let shift = 128 - i32::from(bits);
    (i128::from(value) << shift) >> shift
}

fn parity(result: u64) -> bool {
    (result & 0xFF).count_ones().is_multiple_of(2)
}

fn aux(a: u64, b: u64, result: u64) -> bool {
    ((a ^ b ^ result) >> 4) & 1 != 0
}

/// The independent model, in 128-bit arithmetic so nothing wraps.
fn model(op: Op, bits: u16, a: u64, b: u64, carry_in: bool) -> Outcome {
    let m = mask(bits);
    let (a, b) = (a & m, b & m);
    let sign_bit = 1u64 << (bits - 1);

    // `(destination, a_role, b_role)` — the two values the architectural flag
    // relation is defined over, which are not always the encoded operands:
    // INC/DEC use a literal one, and NEG subtracts from a zero left-hand side.
    let (result, lhs, rhs, carry, overflow): (u64, u64, u64, Option<bool>, bool) = match op {
        Op::Sub | Op::Sbb => {
            let c = u128::from(op == Op::Sbb && carry_in);
            let wide = u128::from(a).wrapping_sub(u128::from(b)).wrapping_sub(c);
            let result = (wide as u64) & m;
            let signed = sign_extend(a, bits) - sign_extend(b, bits) - c as i128;
            (
                result,
                a,
                b,
                Some(u128::from(a) < u128::from(b) + c),
                signed != sign_extend(result, bits),
            )
        }
        Op::Adc => {
            let c = u128::from(carry_in);
            let wide = u128::from(a) + u128::from(b) + c;
            let result = (wide as u64) & m;
            let signed = sign_extend(a, bits) + sign_extend(b, bits) + c as i128;
            (
                result,
                a,
                b,
                Some(wide > u128::from(m)),
                signed != sign_extend(result, bits),
            )
        }
        Op::And | Op::Test => (a & b, a, b, Some(false), false),
        Op::Or => (a | b, a, b, Some(false), false),
        Op::Xor => (a ^ b, a, b, Some(false), false),
        Op::Inc => {
            let result = a.wrapping_add(1) & m;
            // CF is *preserved*, which the `None` records.
            (result, a, 1, None, a & m == m >> 1)
        }
        Op::Dec => {
            let result = a.wrapping_sub(1) & m;
            (result, a, 1, None, a & m == sign_bit)
        }
        Op::Neg => {
            let result = 0u64.wrapping_sub(a) & m;
            let signed = -sign_extend(a, bits);
            (
                result,
                0,
                a,
                Some(a != 0),
                signed != sign_extend(result, bits),
            )
        }
        Op::Not => (!a & m, a, 0, None, false),
    };

    // NOT writes no flags; TEST writes flags but no destination.
    let destination = if op == Op::Test { a } else { result };
    if op == Op::Not {
        return Outcome {
            destination,
            flags: Flags {
                carry: carry_in,
                overflow: SEED,
                zero: SEED,
                sign: SEED,
                aux: SEED,
                parity: SEED,
            },
        };
    }

    Outcome {
        destination,
        flags: Flags {
            carry: carry.unwrap_or(carry_in),
            overflow,
            zero: result == 0,
            sign: result & sign_bit != 0,
            // AND/OR/XOR/TEST leave AF architecturally undefined; the caller
            // masks it out rather than the model pretending to know it.
            aux: aux(lhs, rhs, result),
            parity: parity(result),
        },
    }
}

/// AF is architecturally undefined after the logical operations, so it is not
/// part of their equivalence claim.
fn comparable(op: Op, outcome: Outcome) -> Outcome {
    let mut outcome = outcome;
    if matches!(op, Op::And | Op::Or | Op::Xor | Op::Test) {
        outcome.flags.aux = false;
    }
    outcome
}

fn check(op: Op, bits: u16, a: u64, b: u64, carry_in: bool) {
    let got = comparable(op, execute(op, bits, a, b, carry_in));
    let want = comparable(op, model(op, bits, a, b, carry_in));
    assert_eq!(
        got,
        want,
        "{} at {bits} bits: a={a:#x} b={b:#x} cf_in={carry_in}",
        op.mnemonic()
    );
}

const EVERY_OP: [Op; 11] = [
    Op::Sub,
    Op::Adc,
    Op::Sbb,
    Op::And,
    Op::Or,
    Op::Xor,
    Op::Test,
    Op::Inc,
    Op::Dec,
    Op::Neg,
    Op::Not,
];

sharded_tests!(every_scalar_alu_route_is_exhaustively_correct_at_eight_bits;
    part_0, part_1, part_2,
);
fn every_scalar_alu_route_is_exhaustively_correct_at_eight_bits(mut shard: shard::Shard) {
    for op in EVERY_OP {
        for a in 0..=0xFFu64 {
            if !shard.take() {
                continue;
            }
            for b in 0..=0xFFu64 {
                for carry_in in [false, true] {
                    check(op, 8, a, b, carry_in);
                }
            }
        }
    }
}

#[test]
fn every_scalar_alu_route_is_correct_on_the_wide_boundaries() {
    for op in EVERY_OP {
        for bits in [16u16, 32, 64] {
            let m = mask(bits);
            let sign_bit = 1u64 << (bits - 1);
            let corners = [
                0,
                1,
                2,
                m,
                m - 1,
                sign_bit,
                sign_bit - 1,
                sign_bit + 1,
                m >> 1,
                0x5555_5555_5555_5555 & m,
                0xAAAA_AAAA_AAAA_AAAA & m,
            ];
            for a in corners {
                for b in corners {
                    for carry_in in [false, true] {
                        check(op, bits, a, b, carry_in);
                    }
                }
            }
        }
    }
}

/// The contract that separates `INC`/`DEC` from `ADD`/`SUB`: CF keeps whatever
/// value it had, at every width and from either starting value, while the other
/// five flags are still recomputed.
#[test]
fn inc_and_dec_leave_the_carry_flag_exactly_as_they_found_it() {
    for op in [Op::Inc, Op::Dec] {
        for bits in [8u16, 16, 32, 64] {
            for carry_in in [false, true] {
                for a in [0u64, 1, 2, 0x7F, 0x80, mask(bits), mask(bits) - 1] {
                    let outcome = execute(op, bits, a & mask(bits), 0, carry_in);
                    assert_eq!(
                        outcome.flags.carry,
                        carry_in,
                        "{} at {bits} bits with a={a:#x} changed CF from {carry_in}",
                        op.mnemonic()
                    );
                }
            }
        }
    }
}

/// `NOT` is the one `Pattern::Unary` row with no flag behaviour at all.
#[test]
fn not_writes_no_flags() {
    for bits in [8u16, 16, 32, 64] {
        for carry_in in [false, true] {
            for a in [0u64, 1, mask(bits), 0x5555_5555_5555_5555 & mask(bits)] {
                let outcome = execute(Op::Not, bits, a, 0, carry_in);
                assert_eq!(outcome.destination, !a & mask(bits));
                assert_eq!(
                    outcome.flags,
                    Flags {
                        carry: carry_in,
                        overflow: SEED,
                        zero: SEED,
                        sign: SEED,
                        aux: SEED,
                        parity: SEED,
                    },
                    "NOT at {bits} bits with a={a:#x} disturbed a flag"
                );
            }
        }
    }
}

/// `TEST` sets flags from `a & b` without writing the destination.
#[test]
fn test_sets_flags_without_writing_its_destination() {
    for bits in [8u16, 16, 32, 64] {
        for a in [0u64, 1, 0x80, mask(bits)] {
            for b in [0u64, 1, 0x80, mask(bits)] {
                let (a, b) = (a & mask(bits), b & mask(bits));
                let outcome = execute(Op::Test, bits, a, b, false);
                assert_eq!(outcome.destination, a, "TEST wrote its destination");
                assert_eq!(outcome.flags.zero, a & b == 0);
                assert!(!outcome.flags.carry && !outcome.flags.overflow);
            }
        }
    }
}
