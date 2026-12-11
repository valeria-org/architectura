use super::reference;
use architectura::ir::{Fragment, Node};
use architectura::simplify::{
    simplify_fragment, OutputDemand, RegisterBitAnalysis, RegisterBitEffects,
};
use architectura::x86::regmap::{self, flag, gpr};
use architectura_core::RegisterDesc;

fn effects(fragment: &Fragment) -> RegisterBitEffects {
    RegisterBitAnalysis::new(fragment.clone())
        .unwrap()
        .effects(&OutputDemand::all())
}

#[track_caller]
fn both(bytes: &[u8], check: impl Fn(&Fragment, &RegisterBitEffects, bool)) {
    let mut fragment = reference::lift(bytes);
    check(&fragment, &effects(&fragment), false);
    simplify_fragment(&mut fragment).unwrap();
    check(&fragment, &effects(&fragment), true);
}

fn xmm(index: u32) -> RegisterDesc {
    gpr(regmap::VEC_BASE + index, 128)
}

fn mask(limbs: &[u64]) -> u128 {
    assert!(limbs.len() <= 2);
    limbs
        .iter()
        .rev()
        .fold(0, |acc, &limb| (acc << 64) | u128::from(limb))
}

#[track_caller]
fn reads(effects: &RegisterBitEffects, expected: &[(RegisterDesc, u128)]) {
    let live: Vec<_> = effects
        .reads
        .iter()
        .filter(|r| !r.demanded.is_empty())
        .map(|r| (r.register, mask(r.demanded.limbs())))
        .collect();
    assert_eq!(live.len(), expected.len(), "demanded registers: {live:?}");
    for pair in expected {
        assert!(live.contains(pair), "expected {pair:?} in {live:?}");
    }
}

/// The control bits every legacy SSE form checks before it runs
/// (`sse_require_state`): CR0.EM and CR4.OSFXSR clear raise #UD, CR0.TS raises
/// #NM. Those three bits are a real input of each such form, so they are
/// demanded next to its data, and only those bits.
fn sse_state() -> [(RegisterDesc, u128); 2] {
    [
        (regmap::system(regmap::CR_BASE, 64), 0b1100),
        (regmap::system(regmap::CR_BASE + 4, 64), 1 << 9),
    ]
}

/// [`reads`] for a legacy SSE form: its data reads plus [`sse_state`].
#[track_caller]
fn sse_reads(effects: &RegisterBitEffects, expected: &[(RegisterDesc, u128)]) {
    let mut all = sse_state().to_vec();
    all.extend_from_slice(expected);
    reads(effects, &all);
}

/// Whether the only registers `fragment` still reads are SSE control state.
fn reads_only_sse_state(fragment: &Fragment) -> bool {
    let state = sse_state().map(|(register, _)| register);
    fragment
        .nodes
        .iter()
        .all(|n| !matches!(n, Node::ReadReg { reg, .. } if !state.contains(reg)))
}

#[track_caller]
fn write(effects: &RegisterBitEffects, reg: RegisterDesc, zero: u128, one: u128) {
    let facts = &effects
        .writes
        .iter()
        .find(|w| w.register == reg)
        .unwrap_or_else(|| panic!("missing write to {reg:?}"))
        .facts;
    assert!(!facts.may_be_invalid);
    let known = facts.known;
    for i in 0..usize::from(reg.bits).div_ceil(64) {
        assert_eq!(
            known.known_zero_limb(i),
            Some((zero >> (64 * i)) as u64),
            "{reg:?} zeros"
        );
        assert_eq!(
            known.known_one_limb(i),
            Some((one >> (64 * i)) as u64),
            "{reg:?} ones"
        );
    }
}

const SIGNS: u128 = 0x80000000_80000000_80000000_80000000;
const LOW16: u128 = u16::MAX as u128;
const LOW32: u128 = u32::MAX as u128;
const LOW64: u128 = u64::MAX as u128;

#[test]
fn shift_align_and_selector_precision() {
    for (bytes, destination) in [
        (&[0x66, 0x0f, 0x71, 0xd7, 0x40][..], xmm(7)), // psrlw
        (&[0x66, 0x0f, 0x71, 0xf7, 0x10], xmm(7)),     // psllw
        (&[0x66, 0x0f, 0x73, 0xf8, 0x10], xmm(0)),     // pslldq
        (&[0x66, 0x0f, 0x73, 0xd8, 0x20], xmm(0)),     // psrldq
        (&[0x66, 0x0f, 0x3a, 0x0f, 0xc1, 0x20], xmm(0)), // palignr
    ] {
        both(bytes, |_, e, _| {
            sse_reads(e, &[]);
            write(e, destination, u128::MAX, 0);
        });
    }
    both(&[0x66, 0x0f, 0x72, 0xe7, 0x40], |_, e, _| {
        // psrad
        sse_reads(e, &[(xmm(7), SIGNS)]);
        write(e, xmm(7), 0, 0);
    });
    both(&[0x66, 0x0f, 0x3a, 0x16, 0xf6, 8], |_, e, _| {
        // pextrd
        sse_reads(e, &[(xmm(6), LOW32)]);
        write(e, gpr(regmap::RSI, 64), LOW64 ^ LOW32, 0);
    });
    both(&[0x66, 0x48, 0x0f, 0x3a, 0x16, 0xc8, 0x40], |_, e, _| {
        // pextrq
        sse_reads(e, &[(xmm(1), LOW64)]);
        write(e, gpr(regmap::RAX, 64), 0, 0);
    });
    both(&[0x66, 0x0f, 0x3a, 0x22, 0xc0, 8], |_, e, _| {
        // pinsrd
        sse_reads(e, &[(xmm(0), !LOW32), (gpr(regmap::RAX, 32), LOW32)]);
        write(e, xmm(0), 0, 0);
    });
    both(&[0x66, 0x0f, 0x3a, 0x42, 0xc1, 0x2d], |_, e, simplified| {
        // mpsadbw
        let mut low = reference::lift(&[0x66, 0x0f, 0x3a, 0x42, 0xc1, 5]);
        if simplified {
            simplify_fragment(&mut low).unwrap();
        }
        let low = effects(&low);
        assert_eq!(e.reads, low.reads);
        assert_eq!(e.writes, low.writes);
        write(e, xmm(0), 0xf800_f800_f800_f800_f800_f800_f800_f800, 0);
    });
}

#[test]
fn move_and_shuffle_precision() {
    both(&[0x66, 0x49, 0x0f, 0x6e, 0xfb], |_, e, _| {
        // movq
        sse_reads(e, &[(gpr(regmap::R11, 64), LOW64)]);
        write(e, xmm(7), !LOW64, 0);
    });
    both(&[0xf3, 0x0f, 0x70, 0xf7, 0x40], |_, e, _| {
        // pshufhw
        sse_reads(e, &[(xmm(7), (1 << 96) - 1)]);
        write(e, xmm(6), 0, 0);
    });
    both(&[0x0f, 0x50, 0xc6], |_, e, _| {
        // movmskps
        sse_reads(e, &[(xmm(6), SIGNS)]);
        write(e, gpr(regmap::RAX, 64), LOW64 ^ 0xf, 0);
    });
    both(&[0x8b, 0xc0], |_, e, _| {
        // mov eax,eax
        reads(e, &[(gpr(regmap::RAX, 32), LOW32)]);
        write(e, gpr(regmap::RAX, 64), LOW64 ^ LOW32, 0);
    });
    both(&[0x4c, 0x0f, 0xb7, 0xc1], |_, e, _| {
        // movzx r8,cx
        reads(e, &[(gpr(regmap::RCX, 16), LOW16)]);
        write(e, gpr(8, 64), LOW64 ^ LOW16, 0);
    });
}

#[test]
fn scalar_zeroing_and_comparison_flags() {
    for (bytes, writes_rax, unspecified_af) in [
        (&[0x31, 0xc0][..], true, true),     // xor eax,eax
        (&[0x48, 0x29, 0xc0], true, false),  // sub rax,rax
        (&[0x48, 0x39, 0xc0], false, false), // cmp rax,rax
    ] {
        both(bytes, |fragment, e, simplified| {
            reads(e, &[]);
            let rax = gpr(regmap::RAX, 64);
            assert_eq!(e.writes.iter().any(|w| w.register == rax), writes_rax);
            if writes_rax {
                write(e, rax, LOW64, 0);
            }
            if simplified {
                assert!(!fragment
                    .nodes
                    .iter()
                    .any(|n| matches!(n, Node::ReadReg { .. })));
            }
            for id in [regmap::ZF, regmap::PF] {
                write(e, flag(id), 0, 1);
            }
            for id in [regmap::CF, regmap::SF, regmap::OF] {
                write(e, flag(id), 1, 0);
            }
            write(e, flag(regmap::AF), u128::from(!unspecified_af), 0);
            let af = e
                .writes
                .iter()
                .find(|w| w.register == flag(regmap::AF))
                .unwrap();
            assert_eq!(af.facts.choice_dependent, unspecified_af);
        });
    }
}

#[test]
fn packed_same_operand_precision() {
    for (bytes, dest, one) in [
        (&[0x66, 0x0f, 0xef, 0xf6][..], xmm(6), 0),     // pxor
        (&[0x66, 0x0f, 0xfa, 0xf6], xmm(6), 0),         // psubd
        (&[0x66, 0x0f, 0x64, 0xf6], xmm(6), 0),         // pcmpgtb
        (&[0x66, 0x0f, 0xdf, 0xf6], xmm(6), 0),         // pandn
        (&[0x45, 0x0f, 0x55, 0xc9], xmm(9), 0),         // andnps
        (&[0x66, 0x0f, 0x76, 0xff], xmm(7), u128::MAX), // pcmpeqd
    ] {
        both(bytes, |fragment, e, simplified| {
            sse_reads(e, &[]);
            write(e, dest, !one, one);
            if simplified {
                assert!(reads_only_sse_state(fragment));
            }
        });
    }
    both(&[0x66, 0x0f, 0x38, 0x17, 0xf6], |_, e, _| {
        // ptest
        sse_reads(e, &[(xmm(6), u128::MAX)]);
        write(e, flag(regmap::CF), 0, 1);
        write(e, flag(regmap::ZF), 0, 0);
    });
}

#[test]
fn idempotent_writes_reuse_the_register_read() {
    for (bytes, reg, demand, sse) in [
        (&[0x66, 0x0f, 0xea, 0xf6][..], xmm(6), u128::MAX, true), // pminsw
        (&[0x48, 0x21, 0xc0], gpr(regmap::RAX, 64), LOW64, false), // and
    ] {
        both(bytes, |fragment, e, simplified| {
            if sse {
                sse_reads(e, &[(reg, demand)]);
            } else {
                reads(e, &[(reg, demand)]);
            }
            write(e, reg, 0, 0);
            if simplified {
                let value = reference::written_values(fragment)
                    .into_iter()
                    .find(|(r, _)| *r == reg)
                    .unwrap()
                    .1;
                assert!(
                    fragment.nodes.iter().any(
                        |n| matches!(n, Node::ReadReg {dst, reg: r} if *dst == value && *r == reg)
                    ),
                    "{:x?}: {:#?}",
                    bytes,
                    fragment.nodes
                );
            }
        });
    }
}
