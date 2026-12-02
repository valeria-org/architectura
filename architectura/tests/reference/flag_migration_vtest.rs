//! Architectural flag oracle for x86 `VTESTPS` / `VTESTPD`.
//!
//! Unlike the other files here this is not a migration-parity test: there is no
//! frozen baseline for this family, and the only coverage it had was three
//! substring assertions on a `Display` rendering of the program
//! (`archsem-lang/tests/fp_lane_special_parity.rs`) — `contains("op: AndNot")`,
//! `contains("flag: Zero")`, `contains("flag: Carry")`. Those cannot tell
//! `CF = (SRC AND NOT DEST)` from the reversed `CF = (DEST AND NOT SRC)`,
//! because both render as `op: AndNot`, and they say nothing at all about
//! OF/SF/AF/PF. Reversed `andnot` operands are not hypothetical: that is the
//! bug that was found and fixed in `KTEST`.
//!
//! `vtestps.pdf` / `vtestpd.pdf`, Operation (VTESTPS, 128-bit):
//!   TEMP[127:0] := SRC[127:0] AND DEST[127:0]
//!   IF (TEMP[31] = TEMP[63] = TEMP[95] = TEMP[127] = 0) THEN ZF := 1 ELSE ZF := 0
//!   TEMP[127:0] := SRC[127:0] AND NOT DEST[127:0]
//!   IF (TEMP[31] = TEMP[63] = TEMP[95] = TEMP[127] = 0) THEN CF := 1 ELSE CF := 0
//!   AF := OF := PF := SF := 0
//! Only the per-element *sign bits* participate. Operand 0 is `DEST`
//! (ModRM:reg), operand 1 is `SRC` (ModRM:r/m).

#[path = "support/flag_differential.rs"]
mod harness;

use architectura_core::Flag;
use harness::{current, execute_vector, VectorShape};

const OBSERVED: [Flag; 6] = [
    Flag::Zero,
    Flag::Carry,
    Flag::Sign,
    Flag::Overflow,
    Flag::AuxCarry,
    Flag::Parity,
];

/// The harness widens a `u64` seed into an operand by rotating it per limb.
/// Mirrored here so the expected sign-bit pattern is derived from the same
/// operand the program actually sees, while the ZF/CF *formulas* below stay
/// independent of the implementation under test.
fn limbs(seed: u64, bits: u16) -> Vec<u64> {
    let count = usize::from(bits.div_ceil(64)).max(1);
    (0..count)
        .map(|limb| seed.rotate_left((limb as u32).wrapping_mul(17)))
        .collect()
}

/// The sign bit of every `elem_bits`-wide lane of the widened operand, low lane
/// first.
fn lane_signs(seed: u64, width: u16, elem_bits: u32) -> Vec<bool> {
    let limbs = limbs(seed, width);
    let lanes = u32::from(width) / elem_bits;
    (0..lanes)
        .map(|lane| {
            let bit = u64::from(lane * elem_bits + elem_bits - 1);
            let limb = (bit / 64) as usize;
            (limbs[limb] >> (bit % 64)) & 1 == 1
        })
        .collect()
}

fn expected(dest: u64, src: u64, width: u16, elem_bits: u32) -> (u64, u64) {
    let d = lane_signs(dest, width, elem_bits);
    let s = lane_signs(src, width, elem_bits);
    // ZF := no lane has (SRC AND DEST) set in its sign bit.
    let zf = u64::from(!d.iter().zip(&s).any(|(a, b)| *a && *b));
    // CF := no lane has (SRC AND NOT DEST) set in its sign bit.
    let cf = u64::from(!d.iter().zip(&s).any(|(a, b)| !*a && *b));
    (zf, cf)
}

fn check(name: &'static str, width: u16, elem_bits: u32) {
    let shape = VectorShape {
        operands: 2,
        immediates: 0,
        width,
    };
    let seeds: [u64; 8] = [
        0x0000_0000_0000_0000,
        0xffff_ffff_ffff_ffff,
        0x8000_0000_8000_0000,
        0x0000_0000_8000_0000,
        0x7fff_ffff_7fff_ffff,
        0x0f0f_0f0f_0f0f_0f0f,
        0xf0f0_f0f0_f0f0_f0f0,
        0x1234_5678_9abc_def0,
    ];

    let mut seen_zf = std::collections::BTreeSet::new();
    let mut seen_cf = std::collections::BTreeSet::new();

    for &dest in &seeds {
        for &src in &seeds {
            let (zf, cf) = expected(dest, src, width, elem_bits);
            let outcome = execute_vector(name, current(name), shape, &[dest, src], 0, &OBSERVED);
            let flag = |n: &str| outcome.flags.get(n).copied().flatten();
            assert_eq!(
                flag("zero"),
                Some(zf),
                "{name} ZF (dest={dest:#018x} src={src:#018x}): ZF is set when no lane \
                 has both sign bits set"
            );
            assert_eq!(
                flag("carry"),
                Some(cf),
                "{name} CF (dest={dest:#018x} src={src:#018x}): CF is (SRC AND NOT DEST) \
                 over sign bits — a reversed `andnot` fails exactly here"
            );
            for cleared in ["sign", "overflow", "aux_carry", "parity"] {
                assert_eq!(
                    flag(cleared),
                    Some(0),
                    "{name} {cleared}: \"AF := OF := PF := SF := 0\""
                );
                assert!(
                    outcome.written.contains(cleared),
                    "{name} must *write* {cleared}; an unwritten flag keeps its prior \
                     value and would read as 0 only by accident"
                );
            }
            seen_zf.insert(zf);
            seen_cf.insert(cf);
        }
    }

    // Without this the assertions above could all be comparing a constant.
    assert_eq!(
        seen_zf.len(),
        2,
        "{name}: the sweep must reach both ZF states"
    );
    assert_eq!(
        seen_cf.len(),
        2,
        "{name}: the sweep must reach both CF states"
    );
}

#[test]
fn vtestps_matches_the_documented_sign_bit_formulas() {
    check("VTESTPS", 128, 32);
    check("VTESTPS", 256, 32);
}

#[test]
fn vtestpd_matches_the_documented_sign_bit_formulas() {
    check("VTESTPD", 128, 64);
    check("VTESTPD", 256, 64);
}
