//! Concrete execution of the `PMOVMSKB`/`VPMOVMSKB` byte-sign-mask family.
//!
//! Every encoding is decoded from real bytes, so these run the whole
//! decode → form → semantic-program path rather than a hand-built operand
//! list. The comparand is an independent model written from the instruction
//! description — bit `i` of the destination is the most-significant bit of
//! source byte `i` — not a second reading of the semantic program.
//!
//! Two properties are checked that a same-width XMM-only case cannot see: the
//! MMX source produces an eight-bit mask, because the lane count follows the
//! source operand width; and every bit above the mask is zeroed rather than
//! merged with what the destination held.
//!
//! The destination is read back at its encoded width. The 32-bit encodings'
//! zero-extension into the 64-bit parent is a register-write contract carried
//! by the form descriptor, not something this environment models: it keys
//! registers by `(id, width)` and so has no `EAX`-inside-`RAX` aliasing to
//! observe. `archsem-x86`'s `move_mask_form_catalog` asserts that contract.

use architectura::reference::{
    insert_element, BitVector, ConcreteEnvironment, ReferenceCompletion, ReferenceEmitter,
    ReferenceEmitterConfig,
};
use architectura::x86::decode::{sem_index, IcedX86Decoder};
use architectura::x86::{profile_of, regmap, LONG64, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    lookup, BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, InsnView, LiftCtx,
    NoDecodeState, NoState, RegisterDesc, ResourceLimits,
};

/// Which register bank holds the source operand of one encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SourceBank {
    /// Legacy `MM0`..`MM7`, always 64 bits wide. `MMn` is the low 64 bits of
    /// x87 physical register `Rn` (SDM Vol. 1 §9.5), which is where
    /// `archsem-x86/semantics/mmx.asem` reads it.
    Mmx,
    /// `XMM`/`YMM`, whose width is the encoding's vector length.
    Vector,
}

#[derive(Clone, Copy, Debug)]
struct MaskCase {
    name: &'static str,
    bytes: &'static [u8],
    mnemonic: &'static str,
    bank: SourceBank,
    /// Architectural index within `bank`.
    source_index: u32,
    source_bits: u16,
    /// Encoded destination width; 32 must still zero the 64-bit parent.
    destination_bits: u16,
}

const CASES: &[MaskCase] = &[
    MaskCase {
        name: "pmovmskb eax, mm0",
        bytes: &[0x0f, 0xd7, 0xc0],
        mnemonic: "PMOVMSKB",
        bank: SourceBank::Mmx,
        source_index: 0,
        source_bits: 64,
        destination_bits: 32,
    },
    MaskCase {
        name: "pmovmskb rax, mm0",
        bytes: &[0x48, 0x0f, 0xd7, 0xc0],
        mnemonic: "PMOVMSKB",
        bank: SourceBank::Mmx,
        source_index: 0,
        source_bits: 64,
        destination_bits: 64,
    },
    MaskCase {
        name: "pmovmskb eax, xmm1",
        bytes: &[0x66, 0x0f, 0xd7, 0xc1],
        mnemonic: "PMOVMSKB",
        bank: SourceBank::Vector,
        source_index: 1,
        source_bits: 128,
        destination_bits: 32,
    },
    MaskCase {
        name: "pmovmskb rax, xmm1",
        bytes: &[0x66, 0x48, 0x0f, 0xd7, 0xc1],
        mnemonic: "PMOVMSKB",
        bank: SourceBank::Vector,
        source_index: 1,
        source_bits: 128,
        destination_bits: 64,
    },
    MaskCase {
        name: "vpmovmskb eax, xmm1",
        bytes: &[0xc5, 0xf9, 0xd7, 0xc1],
        mnemonic: "VPMOVMSKB",
        bank: SourceBank::Vector,
        source_index: 1,
        source_bits: 128,
        destination_bits: 32,
    },
    MaskCase {
        name: "vpmovmskb rax, xmm1",
        bytes: &[0xc4, 0xe1, 0xf9, 0xd7, 0xc1],
        mnemonic: "VPMOVMSKB",
        bank: SourceBank::Vector,
        source_index: 1,
        source_bits: 128,
        destination_bits: 64,
    },
    MaskCase {
        name: "vpmovmskb eax, ymm1",
        bytes: &[0xc5, 0xfd, 0xd7, 0xc1],
        mnemonic: "VPMOVMSKB",
        bank: SourceBank::Vector,
        source_index: 1,
        source_bits: 256,
        destination_bits: 32,
    },
    MaskCase {
        name: "vpmovmskb rax, ymm1",
        bytes: &[0xc4, 0xe1, 0xfd, 0xd7, 0xc1],
        mnemonic: "VPMOVMSKB",
        bank: SourceBank::Vector,
        source_index: 1,
        source_bits: 256,
        destination_bits: 64,
    },
];

/// A poison value in the destination before execution. Every bit of it must be
/// gone afterwards: the low bits because the mask overwrites them, the high
/// bits because the semantics zero rather than merge.
const DESTINATION_POISON: u64 = 0xdead_beef_feed_face;

/// `DESTINATION_POISON` truncated to one encoded destination width.
fn poison(bits: u16) -> u64 {
    DESTINATION_POISON & (u64::MAX >> (64 - bits))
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

/// The storage of the source: `MMn` is `Rn[63:0]` of the 80-bit x87
/// register, whose exponent field here is all ones (as after an MMX write).
fn source_register(case: MaskCase) -> RegisterDesc {
    match case.bank {
        SourceBank::Mmx => {
            RegisterDesc::physical(regmap::ST_BASE + case.source_index, regmap::ARCH, 80)
        }
        SourceBank::Vector => RegisterDesc::physical(
            regmap::VEC_BASE + case.source_index,
            regmap::ARCH,
            case.source_bits,
        ),
    }
}

fn source_value(case: MaskCase, bytes: &[u8]) -> BitVector {
    let value = packed(bytes);
    match case.bank {
        SourceBank::Mmx => {
            BitVector::from_limbs(80, &[value.low_u64(), 0xffff]).expect("80-bit x87 image")
        }
        SourceBank::Vector => value,
    }
}

/// Source bytes spanning both sign-bit states, including the boundary values
/// `0x7f`/`0x80`, and varying per lane so a mask assembled in the wrong lane
/// order cannot pass.
fn source_bytes(lanes: usize) -> Vec<u8> {
    let seeds: [u8; 8] = [0x00, 0x80, 0x7f, 0xff, 0x01, 0xfe, 0x40, 0xc0];
    (0..lanes)
        .map(|lane| seeds[lane % seeds.len()].rotate_left((lane / seeds.len()) as u32))
        .collect()
}

fn packed(values: &[u8]) -> BitVector {
    let mut result =
        BitVector::zero((values.len() * 8) as u16).expect("packed byte vector has a valid width");
    for (lane, &value) in values.iter().enumerate() {
        let element = BitVector::from_u64(u64::from(value), 8).expect("byte element");
        result = insert_element(&result, &element, lane as u32).expect("lane lies in the vector");
    }
    result
}

/// The independent model: bit `i` is the sign bit of source byte `i`.
fn expected_mask(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .enumerate()
        .filter(|(_, byte)| **byte & 0x80 != 0)
        .map(|(lane, _)| 1u64 << lane)
        .fold(0, |mask, bit| mask | bit)
}

/// Decode, lift, and execute one encoding; return the full 64-bit `RAX`.
fn execute(case: MaskCase, bytes: &[u8]) -> u64 {
    let instruction = IcedX86Decoder
        .decode(case.bytes, 0x1000, &decode_context())
        .unwrap_or_else(|error| panic!("{} did not decode: {error}", case.name))
        .instruction;
    let entry = lookup(
        X86_SEMANTICS,
        sem_index(instruction.instruction())
            .unwrap_or_else(|| panic!("{} has no semantic-table identity", case.name)),
    )
    .expect("decoder semantic index is in range");
    assert_eq!(
        entry.mnemonic, case.mnemonic,
        "{}: decoded to an unexpected semantic row",
        case.name
    );

    let destination = regmap::gpr(regmap::RAX, case.destination_bits);
    let mut environment = ConcreteEnvironment::new();
    // MMX needs CR0.EM/TS clear, legacy SSE CR4.OSFXSR, and VEX CR4.OSXSAVE
    // with the SSE and AVX XCR0 components.
    for (cid, value) in [
        (regmap::CR_BASE, 0),
        (regmap::CR_BASE + 4, (1 << 9) | (1 << 18)),
        (regmap::XCR0, 7),
    ] {
        environment
            .set_register(
                regmap::system(cid, 64),
                BitVector::from_u64(value, 64).unwrap(),
            )
            .unwrap();
    }
    environment
        .set_register(
            destination,
            BitVector::from_u64(poison(case.destination_bits), case.destination_bits)
                .expect("poison fits the encoded destination width"),
        )
        .expect("poison width matches the destination register");
    if case.destination_bits == 32 {
        environment
            .set_register(
                regmap::gpr(regmap::RAX, 64),
                BitVector::from_u64(poison(32), 64).expect("parent poison"),
            )
            .expect("32-bit destination parent");
    }
    environment
        .set_register(source_register(case), source_value(case, bytes))
        .expect("source value matches the source register width");
    if case.bank == SourceBank::Mmx {
        // An MMX instruction first checks FCW/FSW for a pending unmasked x87
        // exception (#MF) and then mirrors the reset TOP into FSW[13:11]:
        // start from the FNINIT state, which has none pending.
        for (cid, value) in [(regmap::FPCW, 0x037f), (regmap::FPSW, 0)] {
            environment
                .set_register(
                    RegisterDesc::physical(cid, regmap::ARCH, 16),
                    BitVector::from_u64(value, 16).expect("16-bit x87 control word"),
                )
                .expect("x87 control words are 16 bits");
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
        "{} crossed a reference boundary: {:?}",
        case.name,
        execution.completion
    );

    environment
        .register(if case.destination_bits == 32 {
            regmap::gpr(regmap::RAX, 64)
        } else {
            destination
        })
        .unwrap_or_else(|| panic!("{} did not write its destination", case.name))
        .low_u64()
        & if case.destination_bits == 32 {
            0xFFFF_FFFF
        } else {
            u64::MAX
        }
}

#[test]
fn every_encoding_packs_the_byte_sign_bits_into_the_destination() {
    for &case in CASES {
        let lanes = usize::from(case.source_bits) / 8;
        let bytes = source_bytes(lanes);
        let expected = expected_mask(&bytes);
        assert_eq!(
            expected.count_ones() as usize,
            bytes.iter().filter(|byte| **byte & 0x80 != 0).count(),
            "{}: the model itself must set one bit per negative lane",
            case.name
        );
        assert_eq!(
            execute(case, &bytes),
            expected,
            "{}: mask over {bytes:02x?}",
            case.name
        );
    }
}

#[test]
fn the_mask_width_follows_the_source_and_leaves_the_rest_of_the_destination_zero() {
    for &case in CASES {
        let lanes = usize::from(case.source_bits) / 8;
        // Every byte negative: the result is exactly the low `lanes` bits set,
        // which pins both the lane count and the absence of any merge with the
        // poison already in the destination.
        let result = execute(case, &vec![0xffu8; lanes]);
        assert_eq!(
            result,
            (1u64 << lanes) - 1,
            "{}: an all-negative source must set exactly {lanes} bits",
            case.name
        );
        assert_eq!(
            result >> lanes,
            0,
            "{}: every bit above the mask must be zero rather than merged",
            case.name
        );
        // And the converse: no negative lane leaves a fully zeroed destination.
        assert_eq!(
            execute(case, &vec![0x7fu8; lanes]),
            0,
            "{}: an all-non-negative source must clear the destination",
            case.name
        );
    }
}

#[test]
fn every_encoding_writes_its_destination_rather_than_leaving_it_alone() {
    for &case in CASES {
        let lanes = usize::from(case.source_bits) / 8;
        // The poison has both set and clear bits inside every mask width, so a
        // program that never wrote would be caught for either source pattern.
        for fill in [0xffu8, 0x00] {
            assert_ne!(
                execute(case, &vec![fill; lanes]),
                poison(case.destination_bits),
                "{}: the destination still holds its pre-execution value",
                case.name
            );
        }
    }
}
