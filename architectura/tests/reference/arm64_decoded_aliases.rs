//! Concrete regression checks for AArch64 forms whose decoded shape differs
//! from their architectural dataflow: PC-relative literal loads, register-form
//! aliases that omit a zero register (`NEG`/`MVN`/`CMP`/`CMN`/`TST`), `CINV`'s
//! printed condition, and 32-bit `UXTX`/`SXTX` extended-register arithmetic.
//!
//! Every case decodes the real instruction word at 0x1000 and executes it.
#![cfg(feature = "arm64-guest")]

use architectura::arm64::{
    decode::{self, Farm64Decoder, FarmInsn},
    profile_of, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    BitVector, ConcreteEnvironment, ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig,
};
use architectura_core::{
    AddrSpace, BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, InsnView,
    LiftCtx, NoDecodeState, NoState, ResourceLimits,
};

const FLAG_CIDS: [u32; 4] = [regmap::N, regmap::Z, regmap::C, regmap::V];

fn context() -> DecodeContext<NoDecodeState> {
    DecodeContext::for_manifest(
        &ARM64_MANIFEST,
        A64,
        EnabledFeatures::try_from_iter(
            (0..ARM64_MANIFEST.extensions.len()).map(|i| DecodeFeature(i as u16)),
            &ResourceLimits::STANDARD,
        )
        .unwrap(),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .unwrap()
}

fn decoded(word: u32) -> FarmInsn {
    Farm64Decoder
        .decode(&word.to_le_bytes(), 0x1000, &context())
        .unwrap_or_else(|error| panic!("{word:08x} decodes: {error:?}"))
        .instruction
}

/// Set both the X and W views of a general register (or SP) to `value`.
fn set_gpr(environment: &mut ConcreteEnvironment, register: u32, value: u64) {
    environment
        .set_register(
            regmap::gpr(register, 32),
            BitVector::from_u64(value & u64::from(u32::MAX), 32).unwrap(),
        )
        .unwrap();
    environment
        .set_register(
            regmap::gpr(register, 64),
            BitVector::from_u64(value, 64).unwrap(),
        )
        .unwrap();
}

fn set_flags(environment: &mut ConcreteEnvironment, nzcv: u8) {
    for (i, cid) in FLAG_CIDS.into_iter().enumerate() {
        environment
            .set_register(
                regmap::flag(cid),
                BitVector::from_u64(u64::from((nzcv >> (3 - i)) & 1), 1).unwrap(),
            )
            .unwrap();
    }
}

fn flags(environment: &ConcreteEnvironment) -> u8 {
    FLAG_CIDS.into_iter().fold(0, |flags, cid| {
        let flag = environment
            .register(regmap::flag(cid))
            .unwrap_or_else(|| panic!("flag {cid:#x} was not written"))
            .low_u64() as u8;
        (flags << 1) | flag
    })
}

fn x(environment: &ConcreteEnvironment, register: u32) -> u64 {
    environment
        .register(regmap::gpr(register, 64))
        .unwrap_or_else(|| panic!("X{register} has no value"))
        .low_u64()
}

fn execute(word: u32, environment: &mut ConcreteEnvironment) {
    let insn = decoded(word);
    let index = decode::sem_index(insn.instruction())
        .unwrap_or_else(|| panic!("{word:08x} has a semantic row"));
    let entry = &ARM64_SEMANTICS[usize::from(index.get())];
    let mut state = NoState;
    let mut emitter = ReferenceEmitter::new(environment, ReferenceEmitterConfig::default());
    let control = {
        let mut context = LiftCtx {
            emitter: &mut emitter,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: profile_of(A64).expect("A64 profile"),
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };
        architectura::arm64::lift(&mut context, &insn, entry)
    };
    let execution = emitter.finish_vm(control);
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{word:08x} crossed a reference boundary: {:?}",
        execution.completion
    );
}

fn mask(bits: u16) -> u64 {
    u64::MAX >> (64 - bits)
}

fn sign_extend(value: u64, bits: u16) -> i128 {
    i128::from(((value << (64 - bits)) as i64) >> (64 - bits))
}

/// Arm `AddWithCarry`: the `bits`-wide result and its NZCV nibble.
fn add_with_carry(x: u64, y: u64, carry: bool, bits: u16) -> (u64, u8) {
    let (x, y) = (x & mask(bits), y & mask(bits));
    let unsigned = u128::from(x) + u128::from(y) + u128::from(carry);
    let signed = sign_extend(x, bits) + sign_extend(y, bits) + i128::from(carry);
    let result = (unsigned as u64) & mask(bits);
    let n = (result >> (bits - 1)) & 1;
    let z = u64::from(result == 0);
    let c = u64::from(u128::from(result) != unsigned);
    let v = u64::from(sign_extend(result, bits) != signed);
    (result, ((n << 3) | (z << 2) | (c << 1) | v) as u8)
}

fn sub_flags(x: u64, y: u64, bits: u16) -> (u64, u8) {
    add_with_carry(x, !y, true, bits)
}

#[test]
fn load_literals_read_memory_at_the_pc_relative_address() {
    for (word, address, stored, expected) in [
        // LDR X0, #8: eight bytes from 0x1008, not the address itself.
        (
            0x5800_0040_u32,
            0x1008_u64,
            0x1122_3344_5566_7788_u64,
            0x1122_3344_5566_7788_u64,
        ),
        // LDR X0, #-4.
        (
            0x58FF_FFE0,
            0x0FFC,
            0x0BAD_F00D_DEAD_BEEF,
            0x0BAD_F00D_DEAD_BEEF,
        ),
        // LDR W0, #8: four bytes, zero-extended into X0.
        (0x1800_0040, 0x1008, 0x8899_AABB_CCDD_EEFF, 0xCCDD_EEFF),
        // LDRSW X0, #8: four bytes, sign-extended.
        (
            0x9800_0040,
            0x1008,
            0x0000_0000_8000_0001,
            0xFFFF_FFFF_8000_0001,
        ),
    ] {
        let mut environment = ConcreteEnvironment::new();
        set_gpr(&mut environment, 0, 0x5A5A_5A5A_5A5A_5A5A);
        environment
            .initialize_memory_bytes(
                AddrSpace::Data,
                &BitVector::from_u64(address, 64).unwrap(),
                &stored.to_le_bytes(),
            )
            .unwrap();
        execute(word, &mut environment);
        assert_eq!(x(&environment, 0), expected, "{word:08x}");
    }
}

#[test]
fn negate_and_invert_aliases_apply_the_rm_shift() {
    let x1 = 0x0123_4567_89AB_CDEF_u64;
    for (word, source, expected) in [
        // NEG X0, X1, LSL #4 == SUB X0, XZR, X1, LSL #4.
        (0xCB01_13E0_u32, x1, 0_u64.wrapping_sub(x1 << 4)),
        // NEG W0, W1, LSR #3.
        (
            0x4B41_0FE0,
            0x8000_0010,
            0_u64.wrapping_sub(0x8000_0010 >> 3) & mask(32),
        ),
        // MVN W0, W1, ASR #2 == ORN W0, WZR, W1, ASR #2.
        (0x2AA1_0BE0, 0x8000_0004, !0xE000_0001_u64 & mask(32)),
    ] {
        let mut environment = ConcreteEnvironment::new();
        set_gpr(&mut environment, 0, u64::MAX);
        set_gpr(&mut environment, 1, source);
        execute(word, &mut environment);
        assert_eq!(x(&environment, 0), expected, "{word:08x}");
    }

    // NEGS W0, W1, ASR #3 keeps working through the same canonical shape.
    let mut environment = ConcreteEnvironment::new();
    set_gpr(&mut environment, 1, 0x8000_0000);
    set_flags(&mut environment, 0);
    execute(0x6B81_0FE0, &mut environment);
    let (result, nzcv) = sub_flags(0, 0xF000_0000, 32);
    assert_eq!(x(&environment, 0), result);
    assert_eq!(flags(&environment), nzcv);
}

#[test]
fn compare_and_test_aliases_apply_shifts_and_extends_to_rm() {
    // (word, Rn register, Rn, Rm, effective Rm, add?, bits)
    for (word, rn_register, rn, rm, operand, add, bits) in [
        // CMP X1, X2, LSL #12.
        (
            0xEB02_303F_u32,
            1,
            0x5000_u64,
            5_u64,
            5_u64 << 12,
            false,
            64_u16,
        ),
        // CMN W1, W2, LSL #3.
        (0x2B02_0C3F, 1, 0xFFFF_FFF8, 1, 8, true, 32),
        // CMP X1, W2, UXTW #2: the upper half of X2 is not part of Rm.
        (
            0xEB22_483F,
            1,
            0x4_0000_0000,
            0xFFFF_FFFF_8000_0000,
            0x8000_0000 << 2,
            false,
            64,
        ),
        // CMN X1, W2, SXTH #3.
        (
            0xAB22_AC3F,
            1,
            0x4_0000,
            0x8000,
            0xFFFF_FFFF_FFFF_8000 << 3,
            true,
            64,
        ),
        // CMP SP, W2, SXTW: Rn is the stack pointer.
        (
            0xEB22_C3FF,
            regmap::SP,
            0x1000,
            0xFFFF_F000,
            0xFFFF_FFFF_FFFF_F000,
            false,
            64,
        ),
        // CMP WSP, W2, UXTB #1.
        (
            0x6B22_07FF,
            regmap::SP,
            0x200,
            0x1_0080,
            0x80 << 1,
            false,
            32,
        ),
    ] {
        let mut environment = ConcreteEnvironment::new();
        set_gpr(&mut environment, rn_register, rn);
        set_gpr(&mut environment, 2, rm);
        set_flags(&mut environment, 0b1001);
        execute(word, &mut environment);
        let (_, nzcv) = if add {
            add_with_carry(rn, operand, false, bits)
        } else {
            sub_flags(rn, operand, bits)
        };
        assert_eq!(flags(&environment), nzcv, "{word:08x}");
        assert_eq!(x(&environment, rn_register), rn, "{word:08x} keeps Rn");
    }

    // TST X1, X2, ROR #5: bit 4 rotates into the sign bit, so N=1 and Z=0
    // (an unshifted AND would be zero). Logical forms clear C and V.
    let mut environment = ConcreteEnvironment::new();
    set_gpr(&mut environment, 1, 0x8000_0000_0000_0000);
    set_gpr(&mut environment, 2, 0x10);
    set_flags(&mut environment, 0b0111);
    execute(0xEAC2_143F, &mut environment);
    assert_eq!(flags(&environment), 0b1000);
}

#[test]
fn cinv_inverts_rn_when_the_printed_condition_holds() {
    // (word, bits) for CINV X0, X1, EQ and CINV W0, W1, EQ.
    for (word, bits) in [(0xDA81_1020_u32, 64_u16), (0x5A81_1020, 32)] {
        let source = 0x0000_1234_u64;
        for (nzcv, expected) in [
            (0b0100, !source & mask(bits)), // Z=1: EQ holds
            (0b0000, source),               // Z=0
        ] {
            let mut environment = ConcreteEnvironment::new();
            set_gpr(&mut environment, 0, u64::MAX);
            set_gpr(&mut environment, 1, source);
            set_flags(&mut environment, nzcv);
            execute(word, &mut environment);
            assert_eq!(x(&environment, 0), expected, "{word:08x} nzcv={nzcv:04b}");
        }
    }
}

#[test]
fn w_extended_register_uxtx_and_sxtx_shift_wm() {
    // (word, W1, X2, expected X0, flags for the S form)
    for (word, w1, x2, expected, nzcv) in [
        // ADD W0, W1, W2, UXTX: the upper half of X2 is not read.
        (
            0x0B22_6020_u32,
            0xFFFF_FFF0_u64,
            0xDEAD_BEEF_0000_0020_u64,
            0x10_u64,
            None,
        ),
        // ADD W0, W1, W2, SXTX #3: bits shifted out of W are discarded.
        (0x0B22_EC20, 1, 0x2000_0001, 9, None),
        // SUB W0, W1, W2, SXTX.
        (0x4B22_E020, 0, 1, 0xFFFF_FFFF, None),
        // SUBS W0, W1, W2, UXTX #1.
        (0x6B22_6420, 2, 1, 0, Some(sub_flags(2, 2, 32).1)),
    ] {
        let mut environment = ConcreteEnvironment::new();
        set_gpr(&mut environment, 0, u64::MAX);
        set_gpr(&mut environment, 1, w1);
        set_gpr(&mut environment, 2, x2);
        set_flags(&mut environment, 0b1001);
        execute(word, &mut environment);
        assert_eq!(x(&environment, 0), expected, "{word:08x}");
        if let Some(nzcv) = nzcv {
            assert_eq!(flags(&environment), nzcv, "{word:08x}");
        }
    }
}

#[test]
fn decoded_alias_rows_match_their_base_encodings() {
    // A shift-free alias must still resolve to the same row as its base.
    for (word, row) in [
        (0xCB01_03E0_u32, "SUB"), // NEG X0, X1
        (0xEB02_003F, "SUBS"),    // CMP X1, X2
        (0xEA02_003F, "ANDS"),    // TST X1, X2
        (0xAA21_03E0, "ORN"),     // MVN X0, X1
    ] {
        let insn = decoded(word);
        let index = decode::sem_index(insn.instruction()).unwrap();
        assert_eq!(ARM64_SEMANTICS[usize::from(index.get())].mnemonic, row);
        assert_eq!(insn.operand_count(), 3);
    }
}
