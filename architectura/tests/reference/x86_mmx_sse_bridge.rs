//! Concrete execution of the MMX rows that cross into SSE state or memory:
//! PSHUFW, MASKMOVQ, MOVQ2DQ/MOVDQ2Q and the CVT*PI/PI2* conversions, all
//! authored in `archsem-x86/semantics/mmx.asem`.
//!
//! Each case decodes real bytes and compares against a model written here from
//! the SDM: lane selection, byte-masked stores, MXCSR rounding and status, the
//! integer indefinite value, and which forms make the x87→MMX transition
//! (CVTPI2PS/CVTPI2PD with a memory source do not).

mod x86_mmx_support;

use x86_mmx_support::{
    assert_mmx_state, assert_x87_untouched, run, Setup, MXCSR_DEFAULT, START_EXPONENT,
};

const MXCSR_TOWARD_ZERO: u32 = MXCSR_DEFAULT | (3 << 13);
const MXCSR_IE: u32 = 1 << 0;
const MXCSR_PE: u32 = 1 << 5;
const INDEFINITE: u32 = 0x8000_0000;

fn words(value: u64) -> [u64; 4] {
    std::array::from_fn(|i| (value >> (16 * i)) & 0xffff)
}
fn dwords(a: u32, b: u32) -> u64 {
    u64::from(a) | (u64::from(b) << 32)
}
fn f32s(a: f32, b: f32) -> u64 {
    dwords(a.to_bits(), b.to_bits())
}
fn f64s(a: f64, b: f64) -> u128 {
    u128::from(a.to_bits()) | (u128::from(b.to_bits()) << 64)
}

#[test]
fn pshufw_selects_words_by_immediate() {
    let src = 0x4444_3333_2222_1111;
    for imm in [0x00u8, 0x1b, 0x93, 0xe4, 0xff, 0x4e] {
        let want = (0..4).fold(0u64, |acc, i| {
            acc | (words(src)[usize::from((imm >> (2 * i)) & 3)] << (16 * i))
        });
        for modrm in [0xca, 0x0e] {
            let mut setup = Setup::new();
            setup.mm2 = if modrm == 0xca { src } else { !src };
            setup.memory[..8].copy_from_slice(&src.to_le_bytes());
            let out = run("PSHUFW", &[0x0f, 0x70, modrm, imm], &setup);
            assert_eq!(
                out.mm1,
                (want, 0xffff),
                "pshufw imm={imm:#04x} modrm={modrm:#04x}"
            );
            assert_mmx_state("PSHUFW", &out);
        }
    }
}

#[test]
fn maskmovq_stores_only_bytes_whose_mask_sign_is_set() {
    let mut setup = Setup::new();
    setup.mm1 = 0x8877_6655_4433_2211;
    setup.mm2 = 0x80ff_007f_8100_01fe;
    let out = run("MASKMOVQ", &[0x0f, 0xf7, 0xca], &setup);
    let mut want = setup.memory;
    for (i, byte) in want.iter_mut().enumerate().take(8) {
        if (setup.mm2 >> (8 * i + 7)) & 1 == 1 {
            *byte = (setup.mm1 >> (8 * i)) as u8;
        }
    }
    assert_eq!(out.memory, want);
    assert_eq!(
        out.mm1,
        (setup.mm1, START_EXPONENT),
        "MASKMOVQ writes no register"
    );
    assert_eq!(
        &want[..8],
        &[0x11, 0xee, 0xee, 0x44, 0xee, 0xee, 0x77, 0x88]
    );
    assert_mmx_state("MASKMOVQ", &out);
}

#[test]
fn movq2dq_zero_extends_and_movdq2q_takes_the_low_quadword() {
    let setup = Setup::new();
    let out = run("MOVQ2DQ", &[0xf3, 0x0f, 0xd6, 0xca], &setup);
    assert_eq!(out.xmm1, u128::from(setup.mm2));
    assert_mmx_state("MOVQ2DQ", &out);

    let out = run("MOVDQ2Q", &[0xf2, 0x0f, 0xd6, 0xca], &setup);
    assert_eq!(out.mm1, (setup.xmm2 as u64, 0xffff));
    assert_mmx_state("MOVDQ2Q", &out);
}

fn i32_to_f32_toward_zero(x: i32) -> f32 {
    let f = x as f32;
    if f64::from(f).abs() > f64::from(x).abs() {
        f32::from_bits(f.to_bits() - 1)
    } else {
        f
    }
}

#[test]
fn cvtpi2ps_rounds_under_mxcsr_and_keeps_the_upper_half() {
    // 16777217 = 2^24 + 1 is inexact in binary32; -16777219 rounds away
    // differently under nearest-even and toward-zero.
    let cases: [(i32, i32); 3] = [(1, -2), (16_777_217, -16_777_219), (i32::MAX, i32::MIN)];
    for (a, b) in cases {
        let src = dwords(a as u32, b as u32);
        for mxcsr in [MXCSR_DEFAULT, MXCSR_TOWARD_ZERO] {
            let convert = |x: i32| {
                if mxcsr == MXCSR_DEFAULT {
                    x as f32
                } else {
                    i32_to_f32_toward_zero(x)
                }
            };
            let inexact = [a, b].iter().any(|&x| i64::from(x) != convert(x) as i64);
            for modrm in [0xca, 0x0e] {
                let mut setup = Setup::new();
                setup.mxcsr = mxcsr;
                setup.mm2 = if modrm == 0xca { src } else { !src };
                setup.memory[..8].copy_from_slice(&src.to_le_bytes());
                let out = run("CVTPI2PS", &[0x0f, 0x2a, modrm], &setup);
                let want =
                    (setup.xmm1 & !u128::from(u64::MAX)) | u128::from(f32s(convert(a), convert(b)));
                assert_eq!(out.xmm1, want, "cvtpi2ps {a} {b} mxcsr={mxcsr:#x}");
                assert_eq!(
                    out.mxcsr,
                    mxcsr | if inexact { MXCSR_PE } else { 0 },
                    "cvtpi2ps {a} {b}: MXCSR status"
                );
                if modrm == 0xca {
                    assert_mmx_state("CVTPI2PS", &out);
                } else {
                    assert_x87_untouched("CVTPI2PS m64", &out);
                }
            }
        }
    }
}

#[test]
fn cvtpi2pd_is_exact_and_overwrites_the_destination() {
    let (a, b) = (i32::MIN, 123_456_789);
    let src = dwords(a as u32, b as u32);
    for modrm in [0xca, 0x0e] {
        let mut setup = Setup::new();
        setup.mm2 = if modrm == 0xca { src } else { !src };
        setup.memory[..8].copy_from_slice(&src.to_le_bytes());
        let out = run("CVTPI2PD", &[0x66, 0x0f, 0x2a, modrm], &setup);
        assert_eq!(out.xmm1, f64s(f64::from(a), f64::from(b)));
        assert_eq!(out.mxcsr, MXCSR_DEFAULT, "exact conversion raises nothing");
        if modrm == 0xca {
            assert_mmx_state("CVTPI2PD", &out);
        } else {
            assert_x87_untouched("CVTPI2PD m64", &out);
        }
    }
}

/// SDM CVT(T)PS2PI / CVT(T)PD2PI: round per mode, indefinite on NaN or
/// overflow (with IE), PE when inexact.
fn to_int(x: f64, truncate: bool, mxcsr: u32) -> (u32, u32) {
    let rounded = if truncate || (mxcsr >> 13) & 3 == 3 {
        x.trunc()
    } else {
        x.round_ties_even()
    };
    if x.is_nan() || !(-2_147_483_648.0..2_147_483_648.0).contains(&rounded) {
        (INDEFINITE, MXCSR_IE)
    } else {
        (
            rounded as i32 as u32,
            if rounded == x { 0 } else { MXCSR_PE },
        )
    }
}

#[test]
fn cvtps2pi_and_cvttps2pi_round_and_produce_the_indefinite_integer() {
    let pairs: [(f32, f32); 5] = [
        (2.5, -2.5),
        (1.5, -0.75),
        (3e9, -3e9),
        (f32::NAN, 7.0),
        (-2_147_483_648.0, 2_147_483_520.0),
    ];
    for (a, b) in pairs {
        for (mnemonic, opcode, truncate) in [("CVTPS2PI", 0x2d, false), ("CVTTPS2PI", 0x2c, true)] {
            for mxcsr in [MXCSR_DEFAULT, MXCSR_TOWARD_ZERO] {
                let (ra, fa) = to_int(f64::from(a), truncate, mxcsr);
                let (rb, fb) = to_int(f64::from(b), truncate, mxcsr);
                let src = f32s(a, b);
                for modrm in [0xca, 0x0e] {
                    let mut setup = Setup::new();
                    setup.mxcsr = mxcsr;
                    setup.xmm2 = if modrm == 0xca {
                        u128::from(src) | (0xdead_u128 << 64)
                    } else {
                        0
                    };
                    setup.memory[..8].copy_from_slice(&src.to_le_bytes());
                    let out = run(mnemonic, &[0x0f, opcode, modrm], &setup);
                    assert_eq!(
                        out.mm1,
                        (dwords(ra, rb), 0xffff),
                        "{mnemonic} {a} {b} mxcsr={mxcsr:#x}"
                    );
                    assert_eq!(out.mxcsr, mxcsr | fa | fb, "{mnemonic} {a} {b}: MXCSR");
                    assert_mmx_state(mnemonic, &out);
                }
            }
        }
    }
}

#[test]
fn cvtpd2pi_and_cvttpd2pi_convert_both_doubles() {
    let pairs: [(f64, f64); 4] = [
        (2.5, -3.5),
        (2_147_483_647.4, -2_147_483_648.6),
        (1e10, f64::NAN),
        (-0.4, 0.6),
    ];
    for (a, b) in pairs {
        for (mnemonic, opcode, truncate) in [("CVTPD2PI", 0x2d, false), ("CVTTPD2PI", 0x2c, true)] {
            for mxcsr in [MXCSR_DEFAULT, MXCSR_TOWARD_ZERO] {
                let (ra, fa) = to_int(a, truncate, mxcsr);
                let (rb, fb) = to_int(b, truncate, mxcsr);
                let src = f64s(a, b);
                for modrm in [0xca, 0x0e] {
                    let mut setup = Setup::new();
                    setup.mxcsr = mxcsr;
                    setup.xmm2 = if modrm == 0xca { src } else { 0 };
                    setup.memory = src.to_le_bytes();
                    let out = run(mnemonic, &[0x66, 0x0f, opcode, modrm], &setup);
                    assert_eq!(
                        out.mm1,
                        (dwords(ra, rb), 0xffff),
                        "{mnemonic} {a} {b} mxcsr={mxcsr:#x}"
                    );
                    assert_eq!(out.mxcsr, mxcsr | fa | fb, "{mnemonic} {a} {b}: MXCSR");
                    assert_mmx_state(mnemonic, &out);
                }
            }
        }
    }
}
