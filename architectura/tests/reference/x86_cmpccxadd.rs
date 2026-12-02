//! Concrete execution of `CMPccXADD` through its one first-class atomic event.
//!
//! The lifted program performs the whole locked read-modify-write as a single
//! `AtomicRmw` whose `CompareAdd` condition is the decoded predicate. The
//! reference oracle models no concurrent agent, so the single-instruction
//! harness asserts `sequential_atomics`, which makes the event's load/store
//! specialization exact. Every result is checked against an independent model
//! written from the ISE pseudocode: EFLAGS from `CMP tmp1, srcdest2`, the
//! condition read off those flags (not off the neutral relation the event
//! uses), memory `tmp1 + src3` or `tmp1`, and `srcdest2 := tmp1`.

use architectura::reference::{
    BitVector, ConcreteEnvironment, ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig,
};
use architectura::x86::decode::{sem_index, IcedX86Decoder};
use architectura::x86::{profile_of, regmap, LONG64, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    lookup, AddrSpace, BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures,
    InsnView, LiftCtx, NoDecodeState, NoState, ResourceLimits,
};

const DATA: u64 = 0x4000;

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

#[derive(Debug, PartialEq, Eq)]
struct Outcome {
    memory: u64,
    rax: u64,
    flags: Flags,
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
struct Flags {
    cf: bool,
    pf: bool,
    af: bool,
    zf: bool,
    sf: bool,
    of: bool,
}

enum Run {
    Completed(Outcome),
    Faulted,
}

/// Execute `cmp<cc>xadd [rbx], eax/rax, ecx/rcx` with `rbx = address`.
fn execute(cc: u8, bits: u16, address: u64, memory: u64, rax: u64, rcx: u64) -> Run {
    let vex2 = if bits == 64 { 0xf1 } else { 0x71 };
    let bytes = [0xc4, 0xe2, vex2, 0xe0 + cc, 0x03];
    let instruction = IcedX86Decoder
        .decode(&bytes, 0x1000, &decode_context())
        .unwrap_or_else(|error| panic!("{bytes:02x?} did not decode: {error}"))
        .instruction;
    let entry = lookup(
        X86_SEMANTICS,
        sem_index(instruction.instruction()).expect("decoded form has a semantic row"),
    )
    .expect("decoder semantic index is in range");
    assert_eq!(entry.mnemonic, "CMPccXADD");

    let mut environment = ConcreteEnvironment::new();
    for id in 0..16u32 {
        let value = match id {
            regmap::RBX => address,
            regmap::RAX => rax,
            regmap::RCX => rcx,
            _ => 0,
        };
        // The concrete environment keys cells by (register, width), so seed the
        // 32-bit view consistently for the 32-bit forms.
        environment
            .set_register(
                regmap::gpr(id, 64),
                BitVector::from_u64(value, 64).expect("gpr seed"),
            )
            .expect("a GPR is settable");
        environment
            .set_register(
                regmap::gpr(id, 32),
                BitVector::from_u64(value & 0xffff_ffff, 32).expect("gpr seed"),
            )
            .expect("a GPR is settable");
    }
    // Every status flag starts at the inverse of a plausible result so a
    // missing write is visible.
    for cid in [
        regmap::CF,
        regmap::PF,
        regmap::AF,
        regmap::ZF,
        regmap::SF,
        regmap::OF,
    ] {
        environment
            .set_register(regmap::flag(cid), BitVector::from_u64(1, 1).unwrap())
            .expect("a flag is settable");
    }
    environment
        .initialize_memory_bytes(
            AddrSpace::Data,
            &BitVector::from_u64(address & !7, 64).expect("address"),
            &[0u8; 16],
        )
        .expect("mapped memory is writable");
    environment
        .initialize_memory_bytes(
            AddrSpace::Data,
            &BitVector::from_u64(address, 64).expect("address"),
            &memory.to_le_bytes()[..usize::from(bits / 8)],
        )
        .expect("mapped memory is writable");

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
    }
    .unwrap_or_else(|error| panic!("CMPccXADD was refused: {error:?}"));
    let execution = emitter.finish_vm(Ok(control));
    match execution.completion {
        Ok(ReferenceCompletion::Control(_)) => {}
        Ok(ReferenceCompletion::ArchitecturalExit(_)) => return Run::Faulted,
        other => panic!("CMPccXADD crossed a reference boundary: {other:?}"),
    }

    let mut value = 0u64;
    for index in 0..u64::from(bits / 8) {
        let byte = environment
            .memory_byte(
                AddrSpace::Data,
                &BitVector::from_u64(address + index, 64).expect("address"),
            )
            .expect("memory written");
        value |= u64::from(byte) << (8 * index);
    }
    let flag = |cid: u32| {
        environment
            .register(regmap::flag(cid))
            .expect("flag readable")
            .low_u64()
            != 0
    };
    Run::Completed(Outcome {
        memory: value,
        rax: environment
            .register(regmap::gpr(regmap::RAX, 64))
            .expect("RAX readable")
            .low_u64(),
        flags: Flags {
            cf: flag(regmap::CF),
            pf: flag(regmap::PF),
            af: flag(regmap::AF),
            zf: flag(regmap::ZF),
            sf: flag(regmap::SF),
            of: flag(regmap::OF),
        },
    })
}

/// The ISE operation, through the EFLAGS of `CMP tmp1, srcdest2` and the
/// architectural `cc` table — independent of `compare_add_condition_holds`.
fn model(cc: u8, bits: u16, memory: u64, rax: u64, rcx: u64) -> Outcome {
    let mask = if bits == 64 {
        u64::MAX
    } else {
        (1 << bits) - 1
    };
    let sign = 1u64 << (bits - 1);
    let (tmp1, src2, src3) = (memory & mask, rax & mask, rcx & mask);
    let difference = tmp1.wrapping_sub(src2) & mask;
    let flags = Flags {
        cf: tmp1 < src2,
        pf: (difference & 0xff).count_ones() % 2 == 0,
        af: (tmp1 ^ src2 ^ difference) & 0x10 != 0,
        zf: difference == 0,
        sf: difference & sign != 0,
        of: (tmp1 ^ src2) & (tmp1 ^ difference) & sign != 0,
    };
    let taken = match cc {
        0x0 => flags.of,
        0x1 => !flags.of,
        0x2 => flags.cf,
        0x3 => !flags.cf,
        0x4 => flags.zf,
        0x5 => !flags.zf,
        0x6 => flags.cf || flags.zf,
        0x7 => !flags.cf && !flags.zf,
        0x8 => flags.sf,
        0x9 => !flags.sf,
        0xa => flags.pf,
        0xb => !flags.pf,
        0xc => flags.sf != flags.of,
        0xd => flags.sf == flags.of,
        0xe => flags.zf || flags.sf != flags.of,
        0xf => !flags.zf && flags.sf == flags.of,
        _ => unreachable!(),
    };
    let stored = if taken {
        tmp1.wrapping_add(src3) & mask
    } else {
        tmp1
    };
    Outcome {
        memory: stored,
        // A 32-bit destination register is zero-extended.
        rax: tmp1,
        flags,
    }
}

const SAMPLES: &[(u64, u64, u64)] = &[
    (5, 5, 1),
    (5, 7, 3),
    (7, 5, 0x10),
    (0, 0, 0),
    (0x8000_0000_0000_0000, 1, 9),
    (0x7fff_ffff_ffff_ffff, 0xffff_ffff_ffff_ffff, 2),
    (0x8000_0000, 1, 0x7fff_ffff),
    (0x7fff_ffff, 0xffff_ffff, 1),
    (0x1234_5678_9abc_def0, 0x0fed_cba9_8765_4321, 0x1111),
    (0xff, 0x100, 0xffff_ffff_ffff_ffff),
    (3, 0, 4),
];

/// Every condition, at both widths, over operand pairs that put each of CF,
/// ZF, SF, OF and PF both ways.
#[test]
fn every_condition_matches_the_architectural_model_at_both_widths() {
    for cc in 0..16u8 {
        for bits in [32u16, 64] {
            for &(memory, rax, rcx) in SAMPLES {
                let expected = model(cc, bits, memory, rax, rcx);
                match execute(cc, bits, DATA, memory, rax, rcx) {
                    Run::Completed(actual) => assert_eq!(
                        actual, expected,
                        "cc={cc:#x} bits={bits} memory={memory:#x} rax={rax:#x} rcx={rcx:#x}"
                    ),
                    Run::Faulted => panic!("aligned CMPccXADD faulted (cc={cc:#x})"),
                }
            }
        }
    }
}

/// Both outcomes of the comparison happen for some sample of every condition,
/// so the table above really exercises the add and the no-add path.
#[test]
fn the_samples_reach_both_outcomes_of_every_condition() {
    for cc in 0..16u8 {
        for bits in [32u16, 64] {
            let mask = if bits == 64 {
                u64::MAX
            } else {
                (1 << bits) - 1
            };
            let outcomes: Vec<bool> = SAMPLES
                .iter()
                .filter(|&&(_, _, rcx)| rcx & mask != 0)
                .map(|&(memory, rax, rcx)| {
                    model(cc, bits, memory, rax, rcx).memory != memory & mask
                })
                .collect();
            assert!(
                outcomes.contains(&true) && outcomes.contains(&false),
                "cc={cc:#x} bits={bits}"
            );
        }
    }
}

/// A memory operand that is not naturally aligned raises #GP(0) before any
/// access; an aligned one at the same base completes.
#[test]
fn a_misaligned_operand_faults_before_the_locked_access() {
    for (bits, offset) in [(32u16, 2u64), (64, 4), (64, 1)] {
        assert!(
            matches!(execute(0x4, bits, DATA + offset, 5, 5, 1), Run::Faulted),
            "bits={bits} offset={offset}"
        );
    }
    assert!(matches!(
        execute(0x4, 64, DATA + 8, 5, 5, 1),
        Run::Completed(_)
    ));
}
