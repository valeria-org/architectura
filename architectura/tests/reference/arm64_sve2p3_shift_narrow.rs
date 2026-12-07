//! The SVE2.3 two-register saturating shift narrows into bytes
//! (`SQSHRN`/`UQSHRN`/`SQSHRUN`/`SQRSHRN`/`UQRSHRN`/`SQRSHRUN Zd.B,
//! {Zn.H-Zn+1.H}, #imm`) resolve their vector length through the
//! `aarch64.sve.v23.access` guest binding. Each case decodes the real word,
//! executes it through the AArch64 guest bindings and checks every byte lane
//! against an independent interleaved narrow.
#![cfg(feature = "arm64-guest")]

use architectura::arm64::guest::{Bindings, FEATURE_NAMES};
use architectura::arm64::{
    decode::{self, Farm64Decoder},
    profile_of, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    BitVector, ConcreteEnvironment, ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig,
};
use architectura_core::{
    BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, InsnView, LiftCtx,
    NoDecodeState, NoState, OperandView, ResourceLimits,
};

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

/// `(signed input, signed output, rounding)` for each byte-narrow mnemonic.
fn form(mnemonic: &str) -> Option<(bool, bool, bool)> {
    Some(match mnemonic {
        "sqshrn" => (true, true, false),
        "uqshrn" => (false, false, false),
        "sqshrun" => (true, false, false),
        "sqrshrn" => (true, true, true),
        "uqrshrn" => (false, false, true),
        "sqrshrun" => (true, false, true),
        _ => return None,
    })
}

fn narrow(value: u16, shift: u32, (signed_in, signed_out, rounding): (bool, bool, bool)) -> u8 {
    let x = if signed_in {
        i64::from(value as i16)
    } else {
        i64::from(value)
    };
    let x = (x + if rounding { 1 << (shift - 1) } else { 0 }) >> shift;
    let (lo, hi) = if signed_out { (-128, 127) } else { (0, 255) };
    x.clamp(lo, hi) as u8
}

#[test]
fn sve2p3_byte_shift_narrows_execute_through_the_guest_binding() {
    let ctx = context();
    let vl = 256_u16;
    let mut seen = std::collections::BTreeSet::new();
    // Bits 22,20:16 = 0b0_1101: a halfword source, shift 16 - 13 = 3; also
    // 0b0_1000 (shift 8) and 0b0_1111 (shift 1). Bits 15:10 select the form.
    for field in [0b01101_u32, 0b01000, 0b01111] {
        for opc in 0..64_u32 {
            let word = 0x45a0_0000 | (field << 16) | (opc << 10) | (4 << 5) | 1;
            let Ok(decoded) = Farm64Decoder.decode(&word.to_le_bytes(), 0x1000, &ctx) else {
                continue;
            };
            let insn = decoded.instruction;
            let Some(kind) = form(insn.mnemonic_name()) else {
                continue;
            };
            let registers: Vec<_> = (0..insn.operand_count())
                .filter_map(|i| match insn.operand(i) {
                    OperandView::Register(desc) => Some(desc),
                    _ => None,
                })
                .collect();
            let shift = (0..insn.operand_count())
                .find_map(|i| match insn.operand(i) {
                    OperandView::Immediate(imm) => Some(imm.limbs()[0] as u32),
                    _ => None,
                })
                .unwrap();
            let [dst, first, second] = registers[..] else {
                panic!("{word:08x}: {registers:?}");
            };
            if decode::sem_index(insn.instruction()).is_none() {
                continue;
            }
            seen.insert(insn.mnemonic_name().to_string());

            let features = u64::MAX >> (u64::BITS as usize - FEATURE_NAMES.len());
            let bindings = Bindings::configured(vl, vl, features, 0b101_1111, None).unwrap();
            let mut environment = ConcreteEnvironment::new().with_arm64_bindings(bindings);
            let mut seed = u64::from(word) | 1;
            let mut next = || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            };
            let mut sources = Vec::new();
            for desc in [dst, first, second] {
                let limbs: Vec<u64> = (0..desc.bits / 64).map(|_| next()).collect();
                environment
                    .set_register(desc, BitVector::from_limbs(desc.bits, &limbs).unwrap())
                    .unwrap();
                sources.push(limbs);
            }
            for (register, value) in [(regmap::REG_STREAMING, 1), (regmap::REG_ZA_ENABLED, 1)] {
                environment
                    .set_register(register, BitVector::from_u64(value, 1).unwrap())
                    .unwrap();
            }

            let index = decode::sem_index(insn.instruction()).unwrap();
            let entry = &ARM64_SEMANTICS[usize::from(index.get())];
            let mut state = NoState;
            let mut emitter =
                ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
            let control = {
                let mut lift = LiftCtx {
                    emitter: &mut emitter,
                    arch: &ARM64_MANIFEST,
                    mode: A64,
                    profile: profile_of(A64).unwrap(),
                    insn_va: insn.address(),
                    next_va: insn.next_address(),
                    image: None,
                    binary_mode: BinaryMode::Image,
                    arch_state: &mut state,
                };
                architectura::arm64::lift(&mut lift, &insn, entry)
            };
            let execution = emitter.finish_vm(control);
            assert!(
                matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
                "{word:08x} {}: {:?}",
                insn.mnemonic_name(),
                execution.completion
            );

            let half = |limbs: &[u64], j: usize| (limbs[j / 4] >> (16 * (j % 4))) as u16;
            let result = environment.register(dst).unwrap().limbs().to_vec();
            for i in 0..usize::from(vl / 8) {
                let source = if i % 2 == 0 { &sources[1] } else { &sources[2] };
                let expected = narrow(half(source, i / 2), shift, kind);
                let actual = (result[i / 8] >> (8 * (i % 8))) as u8;
                assert_eq!(
                    actual,
                    expected,
                    "{word:08x} {} #{shift} lane {i}",
                    insn.mnemonic_name()
                );
            }
        }
    }
    assert_eq!(
        seen.into_iter().collect::<Vec<_>>(),
        ["sqrshrn", "sqrshrun", "sqshrn", "sqshrun", "uqrshrn", "uqshrn"]
    );
}
