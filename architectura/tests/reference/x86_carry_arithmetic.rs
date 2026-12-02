//! Concrete execution of the x86 carry-propagating arithmetic family.
//!
//! `ADC`/`SBB` fold the incoming carry into both the result *and* the carry
//! out, which is what makes them easy to get subtly wrong. The single-step
//! `result <u a` carry test that suffices for `ADD` is incorrect for `ADC`:
//! with `b` all-ones and `CF_in` set, `result == a` while a carry did occur.
//! `archsem-core` handles this with a two-step recipe (`ArithKind::AddCarry`
//! and `SubBorrow` in `ctx.rs`), and those recipes had no executable coverage
//! at all before this file — only structural parity tests, which compare one
//! generated stream to another and cannot see a wrong formula.
//!
//! The 8-bit cases here are **exhaustive**: every operand pair against every
//! carry-in, checked against a model computed in `i128`/`u128` where no
//! wrapping can hide a mistake. Since the flag formulas are width-generic,
//! exhausting one width exercises every path in them; the wider widths then
//! re-check the specific corners where a width-dependent mistake would show.

use architectura::reference::{
    BitVector, ConcreteEnvironment, ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig,
};
use architectura::x86::decode::{sem_index, IcedX86Decoder};
use architectura::x86::{profile_of, regmap, LONG64, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    lookup, BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, InsnView, LiftCtx,
    NoDecodeState, NoState, ResourceLimits,
};

/// The six x86 status flags an arithmetic instruction defines.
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
    result: u64,
    flags: Flags,
}

/// Flags seeded before execution, chosen so a flag left untouched is
/// distinguishable from one written to either value.
const SEED_OTHER_FLAGS: bool = true;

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

/// Decode `bytes`, run it over `a`/`b`/`carry_in`, and report the destination
/// and the resulting flags.
fn execute(bytes: &[u8], bits: u16, a: u64, b: u64, carry_in: bool) -> Outcome {
    execute_seeded(bytes, bits, a, b, carry_in, SEED_OTHER_FLAGS)
}

/// As [`execute`], but seeding `OF` too. `ADOX` takes its addend from `OF`
/// rather than `CF`, so the two carry inputs have to be set independently.
fn execute_seeded(
    bytes: &[u8],
    bits: u16,
    a: u64,
    b: u64,
    carry_in: bool,
    overflow_in: bool,
) -> Outcome {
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
            .expect("32-bit destination parent");
        environment
            .set_register(
                regmap::gpr(regmap::RBX, 64),
                BitVector::from_u64(b, 64).expect("parent b"),
            )
            .expect("32-bit source parent");
    }
    for (cid, value) in [
        (regmap::CF, carry_in),
        (regmap::OF, overflow_in),
        (regmap::ZF, SEED_OTHER_FLAGS),
        (regmap::SF, SEED_OTHER_FLAGS),
        (regmap::AF, SEED_OTHER_FLAGS),
        (regmap::PF, SEED_OTHER_FLAGS),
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
        result: environment
            .register(if bits == 32 {
                regmap::gpr(regmap::RAX, 64)
            } else {
                destination
            })
            .expect("destination written")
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

/// The independent model, computed in 128-bit arithmetic so nothing wraps.
fn model(add: bool, bits: u16, a: u64, b: u64, carry_in: bool) -> Outcome {
    let m = mask(bits);
    let (a, b) = (a & m, b & m);
    let c = u128::from(carry_in);
    let unsigned = if add {
        u128::from(a) + u128::from(b) + c
    } else {
        // Wrapping difference in a wide type; the borrow is tested separately.
        (u128::from(a)).wrapping_sub(u128::from(b)).wrapping_sub(c)
    };
    let result = (unsigned as u64) & m;

    let carry = if add {
        unsigned > u128::from(m)
    } else {
        u128::from(a) < u128::from(b) + c
    };
    let signed = if add {
        sign_extend(a, bits) + sign_extend(b, bits) + c as i128
    } else {
        sign_extend(a, bits) - sign_extend(b, bits) - c as i128
    };
    let half = 1i128 << (bits - 1);
    Outcome {
        result,
        flags: Flags {
            carry,
            overflow: signed >= half || signed < -half,
            zero: result == 0,
            sign: (result >> (bits - 1)) & 1 == 1,
            // Carry out of bit 3, which is exactly the low nibble of a^b^r.
            aux: ((a ^ b ^ result) >> 4) & 1 == 1,
            parity: (result as u8).count_ones().is_multiple_of(2),
        },
    }
}

/// `(mnemonic, encoding, width)` for the register-to-register forms.
const ADC_FORMS: &[(&str, &[u8], u16)] = &[
    ("adc al, bl", &[0x10, 0xd8], 8),
    ("adc ax, bx", &[0x66, 0x11, 0xd8], 16),
    ("adc eax, ebx", &[0x11, 0xd8], 32),
    ("adc rax, rbx", &[0x48, 0x11, 0xd8], 64),
];

const SBB_FORMS: &[(&str, &[u8], u16)] = &[
    ("sbb al, bl", &[0x18, 0xd8], 8),
    ("sbb ax, bx", &[0x66, 0x19, 0xd8], 16),
    ("sbb eax, ebx", &[0x19, 0xd8], 32),
    ("sbb rax, rbx", &[0x48, 0x19, 0xd8], 64),
];

#[test]
fn adc_and_sbb_are_exhaustively_correct_at_eight_bits() {
    for (add, (name, bytes, bits)) in [(true, ADC_FORMS[0]), (false, SBB_FORMS[0])] {
        assert_eq!(bits, 8);
        for a in 0..=u8::MAX {
            for b in 0..=u8::MAX {
                for carry_in in [false, true] {
                    let (a, b) = (u64::from(a), u64::from(b));
                    assert_eq!(
                        execute(bytes, bits, a, b, carry_in),
                        model(add, bits, a, b, carry_in),
                        "{name}: a={a:#04x} b={b:#04x} carry_in={carry_in}"
                    );
                }
            }
        }
    }
}

/// Values chosen so every carry and overflow boundary is hit at each width:
/// zero, one, the signed extremes, and the all-ones pattern that makes the
/// naive one-step carry test fail.
fn corners(bits: u16) -> Vec<u64> {
    let m = mask(bits);
    let high = 1u64 << (bits - 1);
    vec![0, 1, 2, high - 1, high, high + 1, m - 1, m]
}

#[test]
fn adc_and_sbb_are_correct_at_every_width_on_the_carry_boundaries() {
    for (add, forms) in [(true, ADC_FORMS), (false, SBB_FORMS)] {
        for &(name, bytes, bits) in forms {
            for a in corners(bits) {
                for b in corners(bits) {
                    for carry_in in [false, true] {
                        assert_eq!(
                            execute(bytes, bits, a, b, carry_in),
                            model(add, bits, a, b, carry_in),
                            "{name}: a={a:#x} b={b:#x} carry_in={carry_in}"
                        );
                    }
                }
            }
        }
    }
}

/// The case a one-step carry-out test gets wrong: `b` all-ones with a carry in
/// leaves the result equal to `a`, so `result <u a` reports no carry when one
/// certainly occurred. Called out separately from the sweeps above because it
/// is the specific defect the two-step recipe exists to prevent.
#[test]
fn adc_reports_the_carry_out_when_the_result_equals_the_destination() {
    for &(name, bytes, bits) in ADC_FORMS {
        let m = mask(bits);
        for a in [0, 1, 0x5a & m, m] {
            let outcome = execute(bytes, bits, a, m, true);
            assert_eq!(
                outcome.result, a,
                "{name}: a + all_ones + 1 wraps back to a"
            );
            assert!(
                outcome.flags.carry,
                "{name}: a={a:#x} + all-ones + carry must set CF even though the \
                 result is unchanged"
            );
        }
    }
}

/// The borrow counterpart: `a == b` with a borrow in yields all-ones and must
/// set CF, which a one-step `a <u b` test misses.
#[test]
fn sbb_reports_the_borrow_out_when_the_operands_are_equal() {
    for &(name, bytes, bits) in SBB_FORMS {
        let m = mask(bits);
        for value in [0, 1, 0x5a & m, m] {
            let outcome = execute(bytes, bits, value, value, true);
            assert_eq!(outcome.result, m, "{name}: a - a - 1 is all ones");
            assert!(
                outcome.flags.carry,
                "{name}: a={value:#x} minus itself with a borrow in must set CF"
            );
        }
    }
}

// ── ADCX / ADOX ──────────────────────────────────────────────────────────
//
// The ADX pair exists so two carry chains can be interleaved without either
// disturbing the other: ADCX carries through CF and ADOX through OF, and each
// leaves *every* other status flag exactly as it found it. That preservation
// is the whole point of the instructions, and it comes from a different
// mechanism than the sweeps above -- an explicit `rest <- preserve` in the
// source rather than the shared flag engine -- so it is checked separately.

const ADCX_FORMS: &[(&str, &[u8], u16)] = &[
    ("adcx eax, ebx", &[0x66, 0x0f, 0x38, 0xf6, 0xc3], 32),
    ("adcx rax, rbx", &[0x66, 0x48, 0x0f, 0x38, 0xf6, 0xc3], 64),
];

const ADOX_FORMS: &[(&str, &[u8], u16)] = &[
    ("adox eax, ebx", &[0xf3, 0x0f, 0x38, 0xf6, 0xc3], 32),
    ("adox rax, rbx", &[0xf3, 0x48, 0x0f, 0x38, 0xf6, 0xc3], 64),
];

/// `a + b + addend`, and whether it carried out of the width.
fn wide_add(bits: u16, a: u64, b: u64, addend: bool) -> (u64, bool) {
    let m = mask(bits);
    let sum = u128::from(a & m) + u128::from(b & m) + u128::from(addend);
    ((sum as u64) & m, sum > u128::from(m))
}

#[test]
fn adcx_carries_through_cf_and_leaves_every_other_flag_alone() {
    for &(name, bytes, bits) in ADCX_FORMS {
        for a in corners(bits) {
            for b in corners(bits) {
                for carry_in in [false, true] {
                    let (expected, expected_carry) = wide_add(bits, a, b, carry_in);
                    let outcome = execute(bytes, bits, a, b, carry_in);
                    assert_eq!(
                        outcome.result, expected,
                        "{name}: a={a:#x} b={b:#x} carry_in={carry_in}"
                    );
                    assert_eq!(
                        outcome.flags.carry, expected_carry,
                        "{name}: a={a:#x} b={b:#x} carry_in={carry_in}: CF"
                    );
                    assert_eq!(
                        outcome.flags,
                        Flags {
                            carry: expected_carry,
                            overflow: SEED_OTHER_FLAGS,
                            zero: SEED_OTHER_FLAGS,
                            sign: SEED_OTHER_FLAGS,
                            aux: SEED_OTHER_FLAGS,
                            parity: SEED_OTHER_FLAGS,
                        },
                        "{name}: a={a:#x} b={b:#x} carry_in={carry_in}: ADCX must \
                         write CF and preserve OF/ZF/SF/AF/PF"
                    );
                }
            }
        }
    }
}

#[test]
fn adox_carries_through_of_and_leaves_every_other_flag_alone() {
    for &(name, bytes, bits) in ADOX_FORMS {
        for a in corners(bits) {
            for b in corners(bits) {
                for overflow_in in [false, true] {
                    let (expected, expected_overflow) = wide_add(bits, a, b, overflow_in);
                    // CF is seeded to the opposite of the OF chain, so an
                    // implementation that read or wrote the wrong flag shows up.
                    let outcome = execute_seeded(bytes, bits, a, b, !overflow_in, overflow_in);
                    assert_eq!(
                        outcome.result, expected,
                        "{name}: a={a:#x} b={b:#x} overflow_in={overflow_in}"
                    );
                    assert_eq!(
                        outcome.flags,
                        Flags {
                            carry: !overflow_in,
                            overflow: expected_overflow,
                            zero: SEED_OTHER_FLAGS,
                            sign: SEED_OTHER_FLAGS,
                            aux: SEED_OTHER_FLAGS,
                            parity: SEED_OTHER_FLAGS,
                        },
                        "{name}: a={a:#x} b={b:#x} overflow_in={overflow_in}: ADOX \
                         must write OF and preserve CF/ZF/SF/AF/PF"
                    );
                }
            }
        }
    }
}

/// The two chains must be independent: interleaving ADCX and ADOX over the
/// same registers has to behave as two separate carry chains, which is the
/// reason the ADX pair exists.
#[test]
fn the_adcx_and_adox_chains_do_not_disturb_each_other() {
    let bits = 64u16;
    let all_ones = mask(bits);
    // Each instruction on its own would carry out; neither may consume or
    // clobber the other's flag.
    let adcx = execute_seeded(ADCX_FORMS[1].1, bits, all_ones, 0, true, false);
    assert_eq!(adcx.result, 0, "ADCX: all-ones + 0 + CF wraps");
    assert!(adcx.flags.carry, "ADCX: CF carries out");
    assert!(!adcx.flags.overflow, "ADCX: OF must survive untouched");

    let adox = execute_seeded(ADOX_FORMS[1].1, bits, all_ones, 0, false, true);
    assert_eq!(adox.result, 0, "ADOX: all-ones + 0 + OF wraps");
    assert!(adox.flags.overflow, "ADOX: OF carries out");
    assert!(!adox.flags.carry, "ADOX: CF must survive untouched");
}

// ── LOCK ADC / LOCK SBB ──────────────────────────────────────────────────
//
// The locked forms are the subtlest members of the family. The atomic event
// owns the only memory write and returns the *pre-update* value, so the
// architectural result the flags describe has to be reconstructed from that
// pre-value rather than read back. An error there would leave the memory
// update correct while the flags describe a different sum, which is precisely
// the kind of defect no structural parity test can see.

const LOCKED_FORMS: &[(&str, &[u8], bool)] = &[
    ("lock adc [rax], rbx", &[0xf0, 0x48, 0x11, 0x18], true),
    ("lock sbb [rax], rbx", &[0xf0, 0x48, 0x19, 0x18], false),
];

const LOCKED_ADDRESS: u64 = 0x2000;

/// Run one locked form over a memory destination, returning the updated memory
/// word and the resulting flags.
fn execute_locked(bytes: &[u8], memory: u64, operand: u64, carry_in: bool) -> Outcome {
    use architectura_core::AddrSpace;

    let instruction = IcedX86Decoder
        .decode(bytes, 0x1000, &decode_context())
        .unwrap_or_else(|error| panic!("{bytes:02x?} did not decode: {error}"))
        .instruction;
    let entry = lookup(
        X86_SEMANTICS,
        sem_index(instruction.instruction()).expect("decoded form has a semantic row"),
    )
    .expect("decoder semantic index is in range");

    let mut environment = ConcreteEnvironment::new();
    environment
        .set_register(
            regmap::gpr(regmap::RAX, 64),
            BitVector::from_u64(LOCKED_ADDRESS, 64).expect("address"),
        )
        .expect("RAX holds the address");
    environment
        .set_register(
            regmap::gpr(regmap::RBX, 64),
            BitVector::from_u64(operand, 64).expect("operand"),
        )
        .expect("RBX holds the operand");
    environment
        .initialize_memory_bytes(
            AddrSpace::Data,
            &BitVector::from_u64(LOCKED_ADDRESS, 64).expect("address"),
            &memory.to_le_bytes(),
        )
        .expect("destination memory is writable");
    for (cid, value) in [
        (regmap::CF, carry_in),
        (regmap::OF, SEED_OTHER_FLAGS),
        (regmap::ZF, SEED_OTHER_FLAGS),
        (regmap::SF, SEED_OTHER_FLAGS),
        (regmap::AF, SEED_OTHER_FLAGS),
        (regmap::PF, SEED_OTHER_FLAGS),
    ] {
        environment
            .set_register(
                regmap::flag(cid),
                BitVector::from_u64(u64::from(value), 1).expect("flag bit"),
            )
            .expect("flags are one bit wide");
    }

    // The locked path refuses without this, by design: it asserts that no other
    // agent observes memory, which makes load-modify-store exact for a
    // single-threaded oracle.
    let config = ReferenceEmitterConfig {
        sequential_atomics: true,
        ..ReferenceEmitterConfig::default()
    };
    let mut emitter = ReferenceEmitter::new(&mut environment, config);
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

    let mut stored = [0u8; 8];
    for (offset, byte) in stored.iter_mut().enumerate() {
        *byte = environment
            .memory_byte(
                AddrSpace::Data,
                &BitVector::from_u64(LOCKED_ADDRESS + offset as u64, 64).expect("address"),
            )
            .expect("the locked update wrote every destination byte");
    }

    Outcome {
        result: u64::from_le_bytes(stored),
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

#[test]
fn the_locked_forms_agree_with_the_register_forms_on_result_and_flags() {
    for &(name, bytes, add) in LOCKED_FORMS {
        for memory in corners(64) {
            for operand in corners(64) {
                for carry_in in [false, true] {
                    assert_eq!(
                        execute_locked(bytes, memory, operand, carry_in),
                        model(add, 64, memory, operand, carry_in),
                        "{name}: memory={memory:#x} operand={operand:#x} \
                         carry_in={carry_in}"
                    );
                }
            }
        }
    }
}

/// The locked path reconstructs its result from the atomic pre-value, so the
/// case where the reconstruction and the memory update could disagree is worth
/// pinning on its own: a carry-in that makes the stored word wrap back to what
/// it already held.
#[test]
fn the_locked_result_used_for_flags_matches_what_was_actually_stored() {
    let all_ones = mask(64);
    let outcome = execute_locked(LOCKED_FORMS[0].1, 0x1234_5678_9abc_def0, all_ones, true);
    assert_eq!(
        outcome.result, 0x1234_5678_9abc_def0,
        "adding all-ones with a carry leaves memory unchanged"
    );
    assert!(
        outcome.flags.carry,
        "the reconstructed result must still report the carry out"
    );
    assert!(
        !outcome.flags.zero,
        "ZF must describe the stored word, not the atomic pre-value delta"
    );
}

// ── differential against the executing CPU ───────────────────────────────
//
// The model above was written from the same reading of the SDM used to review
// the implementation, so on its own it cannot rule out both sharing a
// misconception. On an x86-64 host the processor settles it: these run the
// real instruction and compare every flag against what archsem produced.

#[cfg(target_arch = "x86_64")]
mod hardware {
    use super::*;

    // RFLAGS bit positions. Bit 1 reads as one and must be set when restoring.
    const RFLAGS_RESERVED_ONE: u64 = 1 << 1;
    const RFLAGS_CF: u64 = 1 << 0;
    const RFLAGS_PF: u64 = 1 << 2;
    const RFLAGS_AF: u64 = 1 << 4;
    const RFLAGS_ZF: u64 = 1 << 6;
    const RFLAGS_SF: u64 = 1 << 7;
    const RFLAGS_OF: u64 = 1 << 11;

    /// The seed the archsem side uses for every flag other than the carry
    /// input, so preserved flags are comparable.
    fn seeded_rflags(carry_in: bool, overflow_in: bool) -> u64 {
        let mut flags = RFLAGS_RESERVED_ONE;
        if SEED_OTHER_FLAGS {
            flags |= RFLAGS_PF | RFLAGS_AF | RFLAGS_ZF | RFLAGS_SF;
        }
        if carry_in {
            flags |= RFLAGS_CF;
        }
        if overflow_in {
            flags |= RFLAGS_OF;
        }
        flags
    }

    fn decode_rflags(rflags: u64) -> Flags {
        Flags {
            carry: rflags & RFLAGS_CF != 0,
            overflow: rflags & RFLAGS_OF != 0,
            zero: rflags & RFLAGS_ZF != 0,
            sign: rflags & RFLAGS_SF != 0,
            aux: rflags & RFLAGS_AF != 0,
            parity: rflags & RFLAGS_PF != 0,
        }
    }

    macro_rules! run_on_hardware {
        ($mnemonic:literal, $a:expr, $b:expr, $flags_in:expr) => {{
            let mut value: u64 = $a;
            let flags_out: u64;
            // SAFETY: register-only arithmetic on caller-supplied values. The
            // stack use is balanced (one push per pop) and declared by omitting
            // `nostack`; flags are clobbered, which is the default assumption.
            unsafe {
                core::arch::asm!(
                    "push {flags_in}",
                    "popfq",
                    concat!($mnemonic, " {value}, {operand}"),
                    "pushfq",
                    "pop {flags_out}",
                    value = inout(reg) value,
                    operand = in(reg) $b,
                    flags_in = in(reg) $flags_in,
                    flags_out = out(reg) flags_out,
                );
            }
            Outcome { result: value, flags: decode_rflags(flags_out) }
        }};
    }

    #[test]
    fn adc_and_sbb_match_the_processor() {
        for a in corners(64) {
            for b in corners(64) {
                for carry_in in [false, true] {
                    let flags_in = seeded_rflags(carry_in, SEED_OTHER_FLAGS);
                    let adc = run_on_hardware!("adc", a, b, flags_in);
                    assert_eq!(
                        execute(ADC_FORMS[3].1, 64, a, b, carry_in),
                        adc,
                        "adc rax, rbx: a={a:#x} b={b:#x} carry_in={carry_in}"
                    );
                    let sbb = run_on_hardware!("sbb", a, b, flags_in);
                    assert_eq!(
                        execute(SBB_FORMS[3].1, 64, a, b, carry_in),
                        sbb,
                        "sbb rax, rbx: a={a:#x} b={b:#x} carry_in={carry_in}"
                    );
                }
            }
        }
    }

    #[test]
    fn adcx_and_adox_match_the_processor() {
        if !std::arch::is_x86_feature_detected!("adx") {
            eprintln!("skipping: this processor does not implement ADX");
            return;
        }
        for a in corners(64) {
            for b in corners(64) {
                for carry_in in [false, true] {
                    // ADCX chains through CF and must leave OF alone; ADOX is
                    // the mirror image. Seed the other flag to the opposite
                    // value so a swapped read or write cannot go unnoticed.
                    let adcx_flags = seeded_rflags(carry_in, !carry_in);
                    assert_eq!(
                        execute_seeded(ADCX_FORMS[1].1, 64, a, b, carry_in, !carry_in),
                        run_on_hardware!("adcx", a, b, adcx_flags),
                        "adcx rax, rbx: a={a:#x} b={b:#x} carry_in={carry_in}"
                    );
                    let adox_flags = seeded_rflags(!carry_in, carry_in);
                    assert_eq!(
                        execute_seeded(ADOX_FORMS[1].1, 64, a, b, !carry_in, carry_in),
                        run_on_hardware!("adox", a, b, adox_flags),
                        "adox rax, rbx: a={a:#x} b={b:#x} overflow_in={carry_in}"
                    );
                }
            }
        }
    }
}
