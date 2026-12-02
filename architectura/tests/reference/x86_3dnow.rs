//! Concrete execution of the 3DNow! (`0F 0F modrm imm8`) rows authored in
//! `archsem-x86/semantics/mmx.asem`.
//!
//! Every case decodes real bytes, runs through the reference interpreter, and
//! compares against a model written here from the AMD 3DNow! Technology
//! Manual (24504) and AMD64 APM Vol. 5: per-lane arithmetic, lane order,
//! conversion truncation and saturation, and the x87 side effects of MMX use
//! (TOP := 0, every tag valid, exponent field of the written register all
//! ones; FEMMS empties every tag).

mod x86_mmx_support;

use x86_mmx_support::{assert_mmx_state, run, Setup, START_EXPONENT, START_FSW};

/// ModRM `mm1, mm2`.
const REG_FORM: u8 = 0xca;
/// ModRM `mm1, [rsi]`.
const MEM_FORM: u8 = 0x0e;

/// Run both the register and the memory form and check each against `want`.
fn check(mnemonic: &str, suffix: u8, dst: u64, src: u64, want: u64) {
    for modrm in [REG_FORM, MEM_FORM] {
        let bytes = [0x0f, 0x0f, modrm, suffix];
        let mut setup = Setup::new();
        setup.mm1 = dst;
        setup.memory[..8].copy_from_slice(&src.to_le_bytes());
        setup.mm2 = if modrm == REG_FORM { src } else { !src };
        let out = run(mnemonic, &bytes, &setup);
        assert_eq!(
            out.mm1.0, want,
            "{mnemonic} {bytes:02x?}: dst={dst:#018x} src={src:#018x} got {:#018x} want {want:#018x}",
            out.mm1.0
        );
        assert_eq!(
            out.mm1.1, 0xffff,
            "{mnemonic}: MMX write sets exponent to all ones"
        );
        assert_eq!(
            out.mm2,
            (setup.mm2, START_EXPONENT),
            "{mnemonic}: MM2 untouched"
        );
        assert_mmx_state(mnemonic, &out);
    }
}

fn lanes<const N: usize>(value: u64) -> [u64; N] {
    let bits = 64 / N;
    let mask = if bits == 64 {
        u64::MAX
    } else {
        (1 << bits) - 1
    };
    std::array::from_fn(|i| (value >> (i * bits)) & mask)
}
fn pack<const N: usize>(lanes: [u64; N]) -> u64 {
    let bits = 64 / N;
    let mask = if bits == 64 {
        u64::MAX
    } else {
        (1 << bits) - 1
    };
    lanes
        .iter()
        .enumerate()
        .fold(0, |acc, (i, l)| acc | ((l & mask) << (i * bits)))
}
fn f32s(a: f32, b: f32) -> u64 {
    pack([u64::from(a.to_bits()), u64::from(b.to_bits())])
}

/// Signed i32 → f32 rounded toward zero (3DNow! conversions truncate).
fn i32_to_f32_trunc(x: i32) -> u32 {
    let exact = f64::from(x);
    let mut f = x as f32;
    if f64::from(f).abs() > exact.abs() {
        f = f32::from_bits(f.to_bits() - 1);
    }
    f.to_bits()
}

/// f32 → integer of `bits`, truncating, saturating; |x| < 1 → 0.
fn f32_to_int_sat(x: u32, bits: u32) -> u32 {
    let v = f64::from(f32::from_bits(x)).trunc();
    let max = f64::from((1u32 << (bits - 1)) - 1);
    let min = -max - 1.0;
    (v.clamp(min, max) as i64) as u32
}

const WORD_SEEDS: [u64; 6] = [
    0x8000_7fff_0001_ffff,
    0x7fff_8000_ff00_00ff,
    0x1234_edcb_8001_7ffe,
    0x0000_0000_8000_8000,
    0xfedc_ba98_7654_3210,
    0x0123_4567_89ab_cdef,
];

#[test]
fn pavgusb_rounds_each_unsigned_byte_up() {
    for &a in &WORD_SEEDS {
        for &b in &WORD_SEEDS {
            let want = pack(std::array::from_fn::<u64, 8, _>(|i| {
                (lanes::<8>(a)[i] + lanes::<8>(b)[i] + 1) >> 1
            }));
            check("PAVGUSB", 0xbf, a, b, want);
        }
    }
}

#[test]
fn pmulhrw_rounds_the_signed_high_word() {
    for &a in &WORD_SEEDS {
        for &b in &WORD_SEEDS {
            let want = pack(std::array::from_fn::<u64, 4, _>(|i| {
                let x = i64::from(lanes::<4>(a)[i] as u16 as i16);
                let y = i64::from(lanes::<4>(b)[i] as u16 as i16);
                (((x * y + 0x8000) >> 16) as u64) & 0xffff
            }));
            check("PMULHRW", 0xb7, a, b, want);
        }
    }
    // 0x4000 * 0x0001 = 0x4000: below the rounding threshold → 0;
    // 0x4000 * 0x0002 = 0x8000: exactly half → rounds up to 1.
    check("PMULHRW", 0xb7, 0x4000_4000, 0x0002_0001, 0x0001_0000);
}

#[test]
fn pswapd_exchanges_the_doublewords() {
    for &b in &WORD_SEEDS {
        check("PSWAPD", 0xbb, 0xdead_beef_feed_face, b, b.rotate_left(32));
    }
}

#[test]
fn pi2fd_truncates_each_signed_doubleword() {
    let values: [i32; 8] = [
        0,
        1,
        -1,
        i32::MAX,
        i32::MIN,
        0x0100_0001,
        -0x0100_0003,
        16_777_217,
    ];
    for pair in values.chunks(2) {
        let src = pack([u64::from(pair[0] as u32), u64::from(pair[1] as u32)]);
        let want = pack([
            u64::from(i32_to_f32_trunc(pair[0])),
            u64::from(i32_to_f32_trunc(pair[1])),
        ]);
        check("PI2FD", 0x0d, 0, src, want);
    }
    // i32::MAX truncates to 2^31 - 128, not nearest 2^31.
    assert_eq!(f32::from_bits(i32_to_f32_trunc(i32::MAX)), 2_147_483_520.0);
}

#[test]
fn pi2fw_converts_the_low_signed_word_of_each_doubleword() {
    for &src in &WORD_SEEDS {
        let want = pack(std::array::from_fn::<u64, 2, _>(|i| {
            let word = lanes::<2>(src)[i] as u16 as i16;
            u64::from(f32::from(word).to_bits())
        }));
        check("PI2FW", 0x0c, 0, src, want);
    }
}

const FLOAT_SEEDS: [f32; 12] = [
    0.0, -0.0, 0.75, -0.999, 1.5, -1.5, 2.5e9, -2.5e9, 32767.9, -32768.5, 40000.0, -40000.0,
];

#[test]
fn pf2id_truncates_and_saturates() {
    for pair in FLOAT_SEEDS.chunks(2) {
        let src = f32s(pair[0], pair[1]);
        let want = pack([
            u64::from(f32_to_int_sat(pair[0].to_bits(), 32)),
            u64::from(f32_to_int_sat(pair[1].to_bits(), 32)),
        ]);
        check("PF2ID", 0x1d, 0, src, want);
    }
    check(
        "PF2ID",
        0x1d,
        0,
        f32s(3e9, -3e9),
        pack([0x7fff_ffff, 0x8000_0000]),
    );
}

#[test]
fn pf2iw_saturates_to_sign_extended_words() {
    for pair in FLOAT_SEEDS.chunks(2) {
        let src = f32s(pair[0], pair[1]);
        let want = pack([
            u64::from(f32_to_int_sat(pair[0].to_bits(), 16)),
            u64::from(f32_to_int_sat(pair[1].to_bits(), 16)),
        ]);
        check("PF2IW", 0x1c, 0, src, want);
    }
    check(
        "PF2IW",
        0x1c,
        0,
        f32s(40000.0, -40000.0),
        pack([0x7fff, 0xffff_8000]),
    );
}

#[test]
fn pfadd_pfsub_pfmul_operate_per_lane() {
    let a = f32s(1.5, -3.25);
    let b = f32s(0.25, 8.0);
    check("PFADD", 0x9e, a, b, f32s(1.75, 4.75));
    check("PFSUB", 0x9a, a, b, f32s(1.25, -11.25));
    check("PFSUBR", 0xaa, a, b, f32s(-1.25, 11.25));
    check("PFMUL", 0xb4, a, b, f32s(0.375, -26.0));
    check("PFMAX", 0xa4, a, b, f32s(1.5, 8.0));
    check("PFMIN", 0x94, a, b, f32s(0.25, -3.25));
}

#[test]
fn pfacc_family_reduces_destination_into_low_and_source_into_high() {
    let a = f32s(1.5, -3.25);
    let b = f32s(0.25, 8.0);
    check("PFACC", 0xae, a, b, f32s(-1.75, 8.25));
    check("PFNACC", 0x8a, a, b, f32s(4.75, -7.75));
    check("PFPNACC", 0x8e, a, b, f32s(4.75, 8.25));
}

#[test]
fn pfcmp_produces_lane_masks() {
    let a = f32s(1.5, -3.25);
    let b = f32s(1.5, 8.0);
    check("PFCMPEQ", 0xb0, a, b, pack([0xffff_ffff, 0]));
    check("PFCMPGE", 0x90, a, b, pack([0xffff_ffff, 0]));
    check("PFCMPGT", 0xa0, a, b, pack([0, 0]));
    check("PFCMPGT", 0xa0, b, a, pack([0, 0xffff_ffff]));
}

#[test]
fn femms_empties_every_tag() {
    let setup = Setup::new();
    let out = run("FEMMS", &[0x0f, 0x0e], &setup);
    assert_eq!(out.tags, 0xffff, "FEMMS marks every register empty");
    assert_eq!(
        out.fsw,
        (START_FSW & !(7 << 11)) | (out.top << 11),
        "FEMMS keeps FSW's TOP field equal to TOP"
    );
    assert_eq!(
        out.mm1,
        (setup.mm1, START_EXPONENT),
        "FEMMS leaves register contents alone"
    );
}
