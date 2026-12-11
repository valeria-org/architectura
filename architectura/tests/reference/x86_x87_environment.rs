//! Concrete execution of the default FLDENV/FRSTOR routes (generated from
//! `archsem-x86/semantics/x87_state_image.asem`) through the reference interpreter, in
//! 32-bit protected mode and 64-bit mode, for both protected-mode image sizes.
//!
//! The expected state is a direct transcription of the Intel SDM Vol. 1
//! §8.1.10/§8.1.11 image layouts and the FLDENV/FRSTOR operation: FCW/FSW/FTW
//! from the image (TOP from FSW 13:11, only empty-vs-non-empty from FTW, the
//! other tags classified from the register contents), FIP/FCS/FOP/FDP/FDS from
//! their fields, and ST(i) into physical register (TOP + i) mod 8.

use architectura::reference::{
    BitVector, ConcreteEnvironment, ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig,
};
use architectura::x86::decode::{sem_index, IcedX86Decoder};
use architectura::x86::{profile_of, regmap, LONG64, PROT32, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    lookup, AddrSpace, BinaryMode, CpuMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures,
    InsnView, LiftCtx, NoDecodeState, NoState, RegisterDesc, ResourceLimits,
};

const IMAGE: u64 = 0x2000;

fn decode_context(mode: CpuMode) -> DecodeContext<NoDecodeState> {
    DecodeContext::for_manifest(
        &X86_MANIFEST,
        mode,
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
    .expect("decode context")
}

fn system(cid: u32, bits: u16) -> RegisterDesc {
    regmap::system(cid, bits)
}
fn physical(cid: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(cid, regmap::ARCH, bits)
}

fn f80(exponent: u128, significand: u128) -> u128 {
    (exponent << 64) | significand
}

/// SDM tag classification of a non-empty register.
fn classify(value: u128) -> u16 {
    let exponent = (value >> 64) & 0x7fff;
    let significand = value as u64;
    if exponent == 0 && significand == 0 {
        1
    } else if exponent == 0 || exponent == 0x7fff || significand >> 63 == 0 {
        2
    } else {
        0
    }
}

struct Image {
    cw: u16,
    sw: u16,
    tw: u16,
    ip: u32,
    cs: u16,
    op: u16,
    dp: u32,
    ds: u16,
    st: [u128; 8],
}

fn image() -> Image {
    Image {
        cw: 0x027b,             // PC=10, RC=00, ZE unmasked (bit 2 clear)
        sw: 0x0004 | (3 << 11), // ZE flag, condition codes clear, TOP=3
        // ST(0..7) under TOP=3 land in R3..R7,R0..R2. Mark R1 empty only.
        tw: 0x000c,
        ip: 0x8765_4321,
        cs: 0x001b,
        op: 0x05e9,
        dp: 0x0bad_f00d,
        ds: 0x0023,
        st: [
            f80(0x3fff, 0x8000_0000_0000_0000), // 1.0
            0,                                  // +0
            f80(0x7fff, 0xc000_0000_0000_0000), // QNaN
            f80(0, 0x0000_0000_0000_0001),      // denormal
            f80(0x4000, 0x4000_0000_0000_0000), // unnormal
            f80(0xbffe, 0x8000_0000_0000_0000), // -0.5
            f80(0x7fff, 0x8000_0000_0000_0000), // infinity
            f80(0x1234, 0xffff_ffff_ffff_ffff),
        ],
    }
}

fn encode(image: &Image, wide: bool, registers: bool) -> Vec<u8> {
    let mut bytes = Vec::new();
    if wide {
        for word in [image.cw, image.sw, image.tw] {
            bytes.extend(u32::from(word).to_le_bytes());
        }
        bytes.extend(image.ip.to_le_bytes());
        bytes.extend((u32::from(image.cs) | (u32::from(image.op) << 16)).to_le_bytes());
        bytes.extend(image.dp.to_le_bytes());
        bytes.extend(u32::from(image.ds).to_le_bytes());
    } else {
        for word in [
            image.cw,
            image.sw,
            image.tw,
            image.ip as u16,
            image.cs,
            image.dp as u16,
            image.ds,
        ] {
            bytes.extend(word.to_le_bytes());
        }
    }
    if registers {
        for value in image.st {
            bytes.extend(&value.to_le_bytes()[..10]);
        }
    }
    bytes
}

fn execute(mode: CpuMode, code: &[u8], wide: bool, registers: bool) {
    let instruction = IcedX86Decoder
        .decode(code, 0x1000, &decode_context(mode))
        .expect("decodes")
        .instruction;
    let entry = lookup(X86_SEMANTICS, sem_index(instruction.instruction()).unwrap()).unwrap();
    let image = image();
    let address_bits = profile_of(mode).unwrap().addr_bits;

    let mut environment = ConcreteEnvironment::new();
    environment
        .initialize_memory_bytes(
            AddrSpace::Data,
            &BitVector::from_u64(IMAGE, address_bits).unwrap(),
            &encode(&image, wide, registers),
        )
        .unwrap();
    // Current register contents (read by FLDENV's tag recomputation).
    let current: [u128; 8] = core::array::from_fn(|n| f80(0x3fff + n as u128, 1 << 63));
    for (n, value) in current.iter().enumerate() {
        environment
            .set_register(
                physical(regmap::ST_BASE + n as u32, 80),
                BitVector::from_u128(*value, 80).unwrap(),
            )
            .unwrap();
    }
    // FLDENV/FRSTOR are waiting instructions: they first test the current
    // FSW against the current FCW for a pending unmasked exception. The
    // FNINIT state (all masked, no flags) has none.
    for (cid, value) in [(regmap::FPCW, 0x037f), (regmap::FPSW, 0)] {
        environment
            .set_register(physical(cid, 16), BitVector::from_u64(value, 16).unwrap())
            .unwrap();
    }
    environment
        .set_register(
            system(regmap::FPU_POINTER_BITS, 8),
            BitVector::from_u64(64, 8).unwrap(),
        )
        .unwrap();
    // The x87 unit is available (CR0.EM/TS clear) and reports native #MF
    // (CR0.NE set).
    environment
        .set_register(
            system(regmap::CR_BASE, 64),
            BitVector::from_u64(0x8005_0033, 64).unwrap(),
        )
        .unwrap();

    let mut emitter = ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
    let mut state = NoState;
    let control = {
        let mut context = LiftCtx {
            emitter: &mut emitter,
            arch: &X86_MANIFEST,
            mode,
            profile: profile_of(mode).unwrap(),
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
        "{code:02x?}: {:?}",
        execution.completion
    );

    let read = |register: RegisterDesc| {
        let value = environment
            .register(register)
            .unwrap_or_else(|| panic!("{register:?} written"));
        let limbs = value.limbs();
        u128::from(limbs[0]) | (u128::from(limbs.get(1).copied().unwrap_or(0)) << 64)
    };

    let top = u128::from((image.sw >> 11) & 7);
    let physical_values: [u128; 8] = if registers {
        core::array::from_fn(|p| image.st[(p + 8 - top as usize) & 7])
    } else {
        current
    };
    let mut tags = 0u16;
    for (p, value) in physical_values.iter().enumerate() {
        let tag = if (image.tw >> (2 * p)) & 3 == 3 {
            3
        } else {
            classify(*value)
        };
        tags |= tag << (2 * p);
    }
    // ZE is unmasked and set: ES and B summarize it.
    let sw = u128::from(image.sw) | 0x8080;
    let (ip, dp) = if wide {
        (u128::from(image.ip), u128::from(image.dp))
    } else {
        (u128::from(image.ip as u16), u128::from(image.dp as u16))
    };
    for (register, expected) in [
        (physical(regmap::FPCW, 16), u128::from(image.cw | 0x40)),
        (physical(regmap::FPSW, 16), sw),
        (physical(regmap::FPTW, 16), u128::from(tags)),
        (physical(regmap::X87_TOP, 3), top),
        (system(regmap::FPU_IP, 64), ip),
        (system(regmap::FPU_DP, 64), dp),
        (system(regmap::FPU_CS, 16), u128::from(image.cs)),
        (system(regmap::FPU_DS, 16), u128::from(image.ds)),
        (system(regmap::FPU_POINTER_KNOWN_BITS, 8), 64),
    ] {
        assert_eq!(read(register), expected, "{code:02x?}: {register:?}");
    }
    if wide {
        assert_eq!(read(system(regmap::FPU_OP, 16)), u128::from(image.op));
    }
    for (p, value) in physical_values.iter().enumerate() {
        assert_eq!(
            read(physical(regmap::ST_BASE + p as u32, 80)),
            *value,
            "{code:02x?}: R{p}"
        );
    }
}

#[test]
fn protected_mode_fldenv_and_frstor_restore_the_sdm_image() {
    // fldenv/frstor [0x2000], 32-bit and 16-bit operand size.
    execute(PROT32, &[0xd9, 0x25, 0x00, 0x20, 0x00, 0x00], true, false);
    execute(PROT32, &[0xdd, 0x25, 0x00, 0x20, 0x00, 0x00], true, true);
    execute(
        PROT32,
        &[0x66, 0xd9, 0x25, 0x00, 0x20, 0x00, 0x00],
        false,
        false,
    );
    execute(
        PROT32,
        &[0x66, 0xdd, 0x25, 0x00, 0x20, 0x00, 0x00],
        false,
        true,
    );
}

#[test]
fn long_mode_fldenv_and_frstor_use_the_same_protected_mode_image() {
    // fldenv/frstor [0x2000] through a SIB absolute address.
    execute(
        LONG64,
        &[0xd9, 0x24, 0x25, 0x00, 0x20, 0x00, 0x00],
        true,
        false,
    );
    execute(
        LONG64,
        &[0xdd, 0x24, 0x25, 0x00, 0x20, 0x00, 0x00],
        true,
        true,
    );
    execute(
        LONG64,
        &[0x66, 0xdd, 0x24, 0x25, 0x00, 0x20, 0x00, 0x00],
        false,
        true,
    );
}
