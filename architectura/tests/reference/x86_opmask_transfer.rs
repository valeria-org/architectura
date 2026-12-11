//! Concrete execution of the AVX-512 opmask transfer and 64-bit logic routes.
//!
//! `KMOVB`/`KMOVW`/`KMOVD` name a transfer *width*, but iced reports every K
//! register as 64 bits wide. The shared `Pattern::Move` template read the source
//! at the instruction's operand width, so `KMOVB eax, k1` read 32 live bits out
//! of `k1` — correct only as long as nothing had ever set a bit above 7 in it.
//! A preceding `KMOVQ k1, rax` does exactly that, and the pair below is the case
//! that separates the two readings.

use architectura::reference::{
    BitVector, ConcreteEnvironment, ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig,
};
use architectura::x86::decode::{sem_index, IcedX86Decoder};
use architectura::x86::{profile_of, regmap, LONG64, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    lookup, BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, InsnView, LiftCtx,
    NoDecodeState, NoState, RegisterDesc, ResourceLimits,
};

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

fn mask(index: u32) -> RegisterDesc {
    RegisterDesc::physical(regmap::K_BASE + index, regmap::ARCH, 64)
}

/// Seed every mask register and `RAX`/`RBX`, lift `bytes`, and hand back the
/// environment.
fn run(
    bytes: &[u8],
    masks: &[(u32, u64)],
    gprs: &[(u32, u16, u64)],
) -> (ConcreteEnvironment, &'static str) {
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
    // Opmask instructions need CR4.OSXSAVE and the AVX-512 XCR0 components.
    for (cid, value) in [
        (regmap::CR_BASE, 0),
        (regmap::CR_BASE + 4, 1 << 18),
        (regmap::XCR0, 0xe7),
    ] {
        environment
            .set_register(
                regmap::system(cid, 64),
                BitVector::from_u64(value, 64).unwrap(),
            )
            .unwrap();
    }
    for index in 0..8u32 {
        environment
            .set_register(mask(index), BitVector::from_u64(0, 64).expect("mask seed"))
            .expect("a mask register is settable");
    }
    for (index, value) in masks {
        environment
            .set_register(
                mask(*index),
                BitVector::from_u64(*value, 64).expect("mask seed"),
            )
            .expect("a mask register is settable");
    }
    for (id, bits, value) in gprs {
        environment
            .set_register(
                regmap::gpr(*id, *bits),
                BitVector::from_u64(*value, *bits).expect("gpr seed"),
            )
            .expect("a GPR is settable");
        if *bits == 32 {
            environment
                .set_register(
                    regmap::gpr(*id, 64),
                    BitVector::from_u64(*value, 64).expect("parent seed"),
                )
                .expect("32-bit GPR parent");
        }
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
        "{} ({bytes:02x?}) crossed a reference boundary: {:?}",
        entry.mnemonic,
        execution.completion
    );
    (environment, entry.mnemonic)
}

fn read_mask(environment: &ConcreteEnvironment, index: u32) -> u64 {
    environment
        .register(mask(index))
        .expect("mask register readable")
        .low_u64()
}

fn read_gpr(environment: &ConcreteEnvironment, id: u32, bits: u16) -> u64 {
    let stored = if bits == 32 { 64 } else { bits };
    let value = environment
        .register(regmap::gpr(id, stored))
        .expect("GPR readable")
        .low_u64();
    if bits == 32 {
        value & 0xFFFF_FFFF
    } else {
        value
    }
}

/// The case the shared template got wrong: with every bit of `k1` set, each
/// `KMOV` width must deliver exactly its own bits and no more.
#[test]
fn kmov_to_a_gpr_delivers_only_the_bits_its_suffix_names() {
    let all_ones = u64::MAX;
    // The destination width is the encoding's, so each case reads back the cell
    // the instruction actually wrote: `r32` for B/W/D, `r64` for Q.
    for (bytes, mnemonic, destination_bits, expected) in [
        // KMOVB eax, k1
        (
            &[0xC5u8, 0xF9, 0x93, 0xC1][..],
            "KMOVB",
            32u16,
            0x0000_00FFu64,
        ),
        // KMOVW eax, k1
        (&[0xC5, 0xF8, 0x93, 0xC1][..], "KMOVW", 32, 0x0000_FFFF),
        // KMOVD eax, k1
        (&[0xC5, 0xFB, 0x93, 0xC1][..], "KMOVD", 32, 0xFFFF_FFFF),
        // KMOVQ rax, k1
        (
            &[0xC4, 0xE1, 0xFB, 0x93, 0xC1][..],
            "KMOVQ",
            64,
            0xFFFF_FFFF_FFFF_FFFF,
        ),
    ] {
        let (environment, decoded) = run(
            bytes,
            &[(1, all_ones)],
            &[(regmap::RAX, destination_bits, 0)],
        );
        assert_eq!(decoded, mnemonic, "{bytes:02x?} decoded as {decoded}");
        assert_eq!(
            read_gpr(&environment, regmap::RAX, destination_bits),
            expected,
            "{mnemonic} from an all-ones k1"
        );
    }
}

/// The mirror direction: a `KMOV` into a mask register takes only its own bits
/// from the GPR and clears the rest of the mask.
#[test]
fn kmov_into_a_mask_clears_the_bits_above_its_width() {
    for (bytes, mnemonic, expected) in [
        // KMOVB k1, eax
        (
            &[0xC5u8, 0xF9, 0x92, 0xC8][..],
            "KMOVB",
            0x0000_0000_0000_00FFu64,
        ),
        // KMOVW k1, eax
        (
            &[0xC5, 0xF8, 0x92, 0xC8][..],
            "KMOVW",
            0x0000_0000_0000_FFFF,
        ),
        // KMOVD k1, eax
        (
            &[0xC5, 0xFB, 0x92, 0xC8][..],
            "KMOVD",
            0x0000_0000_FFFF_FFFF,
        ),
    ] {
        // k1 starts all-ones, so a failure to clear is visible as leftover bits.
        let (environment, decoded) = run(
            bytes,
            &[(1, u64::MAX)],
            &[
                (regmap::RAX, 64, u64::MAX),
                (regmap::RAX, 32, u32::MAX.into()),
            ],
        );
        assert_eq!(decoded, mnemonic, "{bytes:02x?} decoded as {decoded}");
        assert_eq!(
            read_mask(&environment, 1),
            expected,
            "{mnemonic} into k1 left bits above its width set"
        );
    }
}

/// The 64-bit opmask logic routes, which `opmask_q.asem` now owns alongside
/// `KANDNQ`.
#[test]
fn the_sixty_four_bit_opmask_logic_routes_compute_their_operation() {
    let lhs = 0xF0F0_F0F0_F0F0_F0F0u64;
    let rhs = 0x00FF_00FF_00FF_00FFu64;
    for (bytes, mnemonic, expected) in [
        // KANDQ k1, k2, k3
        (&[0xC4u8, 0xE1, 0xEC, 0x41, 0xCB][..], "KANDQ", lhs & rhs),
        // KORQ k1, k2, k3
        (&[0xC4, 0xE1, 0xEC, 0x45, 0xCB][..], "KORQ", lhs | rhs),
        // KXORQ k1, k2, k3
        (&[0xC4, 0xE1, 0xEC, 0x47, 0xCB][..], "KXORQ", lhs ^ rhs),
        // KXNORQ k1, k2, k3
        (&[0xC4, 0xE1, 0xEC, 0x46, 0xCB][..], "KXNORQ", !(lhs ^ rhs)),
        // KADDQ k1, k2, k3
        (
            &[0xC4, 0xE1, 0xEC, 0x4A, 0xCB][..],
            "KADDQ",
            lhs.wrapping_add(rhs),
        ),
    ] {
        let (environment, decoded) = run(bytes, &[(2, lhs), (3, rhs)], &[]);
        assert_eq!(decoded, mnemonic, "{bytes:02x?} decoded as {decoded}");
        assert_eq!(
            read_mask(&environment, 1),
            expected,
            "{mnemonic} of {lhs:#x} and {rhs:#x}"
        );
    }

    // KNOTQ k1, k2
    let (environment, decoded) = run(&[0xC4, 0xE1, 0xF8, 0x44, 0xCA], &[(2, lhs)], &[]);
    assert_eq!(decoded, "KNOTQ", "KNOTQ encoding decoded as {decoded}");
    assert_eq!(read_mask(&environment, 1), !lhs);
}
