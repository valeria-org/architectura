//! Concrete execution of the x86 decimal-adjust family and SALC
//! (`archsem-x86/semantics/bcd.asem`) in 32-bit protected mode.
//!
//! Every lifted route is executed through the reference interpreter and
//! compared against a direct Rust transcription of the Intel SDM Vol. 2A
//! pseudocode. AAA/AAS sweep every AX value with every AF/CF input; DAA/DAS
//! sweep every AL with every AF/CF; AAM sweeps every AL with every base
//! (including the #DE base 0); AAD sweeps every AX for a set of bases and every
//! base for a set of AX values. Flags the SDM leaves undefined are not compared.

use architectura::reference::{
    BitVector, ConcreteEnvironment, ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig,
};
use architectura::x86::decode::{sem_index, IcedX86Decoder};
use architectura::x86::{profile_of, regmap, PROT32, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    lookup, BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, InsnView, LiftCtx,
    NoDecodeState, NoState, ResourceLimits, SemEntry,
};

/// Seeded into every flag before execution, so an untouched flag is visible.
const SEED: bool = true;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct Flags {
    carry: Option<bool>,
    aux: Option<bool>,
    sign: Option<bool>,
    zero: Option<bool>,
    parity: Option<bool>,
    overflow: Option<bool>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    /// The accumulator after the instruction (AX, or AL zero-extended for the
    /// AL-only routes) and the flags the SDM defines for it.
    Done {
        accumulator: u16,
        flags: Flags,
    },
    DivideError,
}

fn decode_context() -> DecodeContext<NoDecodeState> {
    DecodeContext::for_manifest(
        &X86_MANIFEST,
        PROT32,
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
    .expect("prot32 decode context")
}

fn parity(value: u8) -> bool {
    value.count_ones().is_multiple_of(2)
}

fn szp(al: u8) -> (Option<bool>, Option<bool>, Option<bool>) {
    (Some(al & 0x80 != 0), Some(al == 0), Some(parity(al)))
}

// ── SDM Vol. 2A pseudocode ──────────────────────────────────────────────────

fn sdm_aaa(ax: u16, af: bool) -> Outcome {
    let al = ax as u8;
    let (ax, adjust) = if (al & 0x0F) > 9 || af {
        (ax.wrapping_add(0x106), true)
    } else {
        (ax, false)
    };
    Outcome::Done {
        accumulator: ax & 0xFF0F,
        flags: Flags {
            carry: Some(adjust),
            aux: Some(adjust),
            ..Flags::default()
        },
    }
}

fn sdm_aas(ax: u16, af: bool) -> Outcome {
    let al = ax as u8;
    let (ax, adjust) = if (al & 0x0F) > 9 || af {
        let ax = ax.wrapping_sub(6);
        let ah = ((ax >> 8) as u8).wrapping_sub(1);
        ((u16::from(ah) << 8) | (ax & 0xFF), true)
    } else {
        (ax, false)
    };
    Outcome::Done {
        accumulator: ax & 0xFF0F,
        flags: Flags {
            carry: Some(adjust),
            aux: Some(adjust),
            ..Flags::default()
        },
    }
}

fn sdm_daa(al: u8, af: bool, cf: bool) -> Outcome {
    let old_al = al;
    let old_cf = cf;
    let mut al = al;
    let af_out;
    // The SDM also sets `CF <- old_CF OR carry` here, but the second step
    // assigns CF on both of its arms, so that intermediate value is dead.
    if (al & 0x0F) > 9 || af {
        al = al.wrapping_add(6);
        af_out = true;
    } else {
        af_out = false;
    }
    let cf = if old_al > 0x99 || old_cf {
        al = al.wrapping_add(0x60);
        true
    } else {
        false
    };
    let (sign, zero, parity) = szp(al);
    Outcome::Done {
        accumulator: u16::from(al),
        flags: Flags {
            carry: Some(cf),
            aux: Some(af_out),
            sign,
            zero,
            parity,
            overflow: None,
        },
    }
}

fn sdm_das(al: u8, af: bool, cf: bool) -> Outcome {
    let old_al = al;
    let old_cf = cf;
    let mut al = al;
    let mut cf = false;
    let af_out;
    if (al & 0x0F) > 9 || af {
        let (difference, borrow) = al.overflowing_sub(6);
        al = difference;
        cf = old_cf || borrow;
        af_out = true;
    } else {
        af_out = false;
    }
    if old_al > 0x99 || old_cf {
        al = al.wrapping_sub(0x60);
        cf = true;
    }
    let (sign, zero, parity) = szp(al);
    Outcome::Done {
        accumulator: u16::from(al),
        flags: Flags {
            carry: Some(cf),
            aux: Some(af_out),
            sign,
            zero,
            parity,
            overflow: None,
        },
    }
}

fn sdm_aam(ax: u16, base: u8) -> Outcome {
    if base == 0 {
        return Outcome::DivideError;
    }
    let al = ax as u8;
    let ah = al / base;
    let al = al % base;
    let (sign, zero, parity) = szp(al);
    Outcome::Done {
        accumulator: (u16::from(ah) << 8) | u16::from(al),
        flags: Flags {
            sign,
            zero,
            parity,
            ..Flags::default()
        },
    }
}

fn sdm_aad(ax: u16, base: u8) -> Outcome {
    let al = ax as u8;
    let ah = (ax >> 8) as u8;
    let al = al.wrapping_add(ah.wrapping_mul(base));
    let (sign, zero, parity) = szp(al);
    Outcome::Done {
        accumulator: u16::from(al),
        flags: Flags {
            sign,
            zero,
            parity,
            ..Flags::default()
        },
    }
}

fn sdm_salc(cf: bool) -> Outcome {
    Outcome::Done {
        accumulator: if cf { 0xFF } else { 0x00 },
        flags: Flags::default(),
    }
}

// ── Lifted execution ────────────────────────────────────────────────────────

struct Route {
    instruction: architectura::x86::decode::IcedInsn,
    entry: &'static SemEntry,
    /// Width of the accumulator image the route writes: 8 (AL) or 16 (AX).
    width: u16,
}

fn route(bytes: &[u8], mnemonic: &str, width: u16) -> Route {
    let instruction = IcedX86Decoder
        .decode(bytes, 0x1000, &decode_context())
        .unwrap_or_else(|error| panic!("{bytes:02x?} did not decode: {error}"))
        .instruction;
    let entry = lookup(
        X86_SEMANTICS,
        sem_index(instruction.instruction()).expect("decoded form has a semantic row"),
    )
    .expect("decoder semantic index is in range");
    assert_eq!(entry.mnemonic, mnemonic, "{bytes:02x?}");
    Route {
        instruction,
        entry,
        width,
    }
}

fn flag(environment: &ConcreteEnvironment, cid: u32) -> bool {
    environment
        .register(regmap::flag(cid))
        .expect("flag was written or seeded")
        .low_u64()
        != 0
}

/// Run `route` with AX = `ax` and the given AF/CF, observing the flags `model`
/// defines (an undefined flag in the model is not read back).
fn execute(route: &Route, ax: u16, af: bool, cf: bool, model: &Outcome) -> Outcome {
    let mut environment = ConcreteEnvironment::new();
    // The concrete environment keys registers by exact width, so seed every
    // accumulator view the routes read with one consistent value.
    for (bits, value) in [
        (8u16, u64::from(ax & 0xFF)),
        (16, u64::from(ax)),
        (32, 0xDEAD_0000 | u64::from(ax)),
    ] {
        environment
            .set_register(
                regmap::gpr(regmap::RAX, bits),
                BitVector::from_u64(value, bits).expect("accumulator seed"),
            )
            .expect("accumulator width");
    }
    for (cid, value) in [
        (regmap::CF, cf),
        (regmap::AF, af),
        (regmap::OF, SEED),
        (regmap::ZF, SEED),
        (regmap::SF, SEED),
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
            mode: PROT32,
            profile: profile_of(PROT32).expect("prot32 profile"),
            insn_va: route.instruction.address(),
            next_va: route.instruction.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };
        architectura::x86::lift(&mut context, &route.instruction, route.entry)
    };
    let execution = emitter.finish_vm(control);
    match execution.completion {
        Ok(ReferenceCompletion::Control(_)) => {}
        Ok(ReferenceCompletion::ArchitecturalExit(exit)) => {
            assert_eq!(exit.kind.name, "#DE", "{}", route.entry.mnemonic);
            // The fault precedes every architectural write.
            assert_eq!(
                environment
                    .register(regmap::gpr(regmap::RAX, 16))
                    .map(BitVector::low_u64),
                Some(u64::from(ax))
            );
            return Outcome::DivideError;
        }
        other => panic!("{} did not complete: {other:?}", route.entry.mnemonic),
    }
    // The 32-bit view is never written: only AL/AX are architectural outputs.
    assert_eq!(
        environment
            .register(regmap::gpr(regmap::RAX, 32))
            .map(BitVector::low_u64),
        Some(0xDEAD_0000 | u64::from(ax)),
        "{} wrote beyond AX",
        route.entry.mnemonic
    );
    let accumulator = environment
        .register(regmap::gpr(regmap::RAX, route.width))
        .expect("accumulator readable")
        .low_u64() as u16;
    let Outcome::Done { flags: defined, .. } = model else {
        unreachable!("faulting models return early")
    };
    let observe = |defined: Option<bool>, cid| defined.map(|_| flag(&environment, cid));
    Outcome::Done {
        accumulator,
        flags: Flags {
            carry: observe(defined.carry, regmap::CF),
            aux: observe(defined.aux, regmap::AF),
            sign: observe(defined.sign, regmap::SF),
            zero: observe(defined.zero, regmap::ZF),
            parity: observe(defined.parity, regmap::PF),
            overflow: observe(defined.overflow, regmap::OF),
        },
    }
}

fn check(route: &Route, ax: u16, af: bool, cf: bool, model: Outcome) {
    let observed = execute(route, ax, af, cf, &model);
    assert_eq!(
        observed, model,
        "{} with AX={ax:#06x} AF={af} CF={cf}",
        route.entry.mnemonic
    );
}

const FLAG_INPUTS: [(bool, bool); 4] = [(false, false), (false, true), (true, false), (true, true)];

#[test]
fn aaa_matches_the_sdm_over_every_ax_and_flag_input() {
    let route = route(&[0x37], "AAA", 16);
    for ax in 0..=u16::MAX {
        for (af, cf) in FLAG_INPUTS {
            check(&route, ax, af, cf, sdm_aaa(ax, af));
        }
    }
}

#[test]
fn aas_matches_the_sdm_over_every_ax_and_flag_input() {
    let route = route(&[0x3f], "AAS", 16);
    for ax in 0..=u16::MAX {
        for (af, cf) in FLAG_INPUTS {
            check(&route, ax, af, cf, sdm_aas(ax, af));
        }
    }
}

#[test]
fn daa_and_das_match_the_sdm_over_every_al_and_flag_input() {
    let daa = route(&[0x27], "DAA", 8);
    let das = route(&[0x2f], "DAS", 8);
    for al in 0..=u8::MAX {
        // AH must not influence or be touched by the AL-only routes.
        let ax = 0x5A00 | u16::from(al);
        for (af, cf) in FLAG_INPUTS {
            check(&daa, ax, af, cf, sdm_daa(al, af, cf));
            check(&das, ax, af, cf, sdm_das(al, af, cf));
        }
    }
}

#[test]
fn aam_matches_the_sdm_for_every_al_and_base_including_divide_error() {
    for base in 0..=u8::MAX {
        let route = route(&[0xd4, base], "AAM", 16);
        for al in 0..=u8::MAX {
            let ax = 0xA500 | u16::from(al);
            check(&route, ax, false, false, sdm_aam(ax, base));
        }
    }
}

#[test]
fn aad_matches_the_sdm_for_every_ax_and_every_base() {
    for base in [0u8, 1, 2, 10, 16, 0x7F, 0x80, 0xFF] {
        let route = route(&[0xd5, base], "AAD", 16);
        for ax in 0..=u16::MAX {
            check(&route, ax, true, true, sdm_aad(ax, base));
        }
    }
    for base in 0..=u8::MAX {
        let route = route(&[0xd5, base], "AAD", 16);
        for ax in [0x0000u16, 0x0109, 0x0909, 0x1234, 0x80FF, 0xFFFF] {
            check(&route, ax, false, false, sdm_aad(ax, base));
        }
    }
}

#[test]
fn salc_materializes_cf_into_al_and_preserves_every_flag() {
    let route = route(&[0xd6], "SALC", 8);
    for (af, cf) in FLAG_INPUTS {
        for ax in [0x0000u16, 0x1234, 0xFFFF] {
            // Every flag is defined as *preserved*: observe all of them.
            let observed = execute(
                &route,
                ax,
                af,
                cf,
                &Outcome::Done {
                    accumulator: 0,
                    flags: Flags {
                        carry: Some(cf),
                        aux: Some(af),
                        sign: Some(SEED),
                        zero: Some(SEED),
                        parity: Some(SEED),
                        overflow: Some(SEED),
                    },
                },
            );
            let Outcome::Done { accumulator, .. } = sdm_salc(cf) else {
                unreachable!()
            };
            assert_eq!(
                observed,
                Outcome::Done {
                    accumulator,
                    flags: Flags {
                        carry: Some(cf),
                        aux: Some(af),
                        sign: Some(SEED),
                        zero: Some(SEED),
                        parity: Some(SEED),
                        overflow: Some(SEED),
                    },
                },
                "SALC with CF={cf}"
            );
        }
    }
}
