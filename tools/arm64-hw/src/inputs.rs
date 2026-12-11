// Each case is random-access by seed. Batch boundaries and replay never change it.
const EDGES: &[u64] = &[
    0,
    1,
    2,
    u64::MAX,
    u64::MAX - 1,
    i64::MIN as u64,
    i64::MAX as u64,
    31,
    32,
    63,
    64,
    127,
    128,
    255,
    256,
    0x7fff_ffff,
    0x8000_0000,
    0xffff_ffff,
    (1 << 53) - 1,
    1 << 53,
    (1 << 53) + 1,
    0xffe0_0000_0000_0000,
];
const FLOATS32: &[u32] = &[
    0,
    0x8000_0000,
    1,
    0x007f_ffff,
    0x0080_0000,
    0x3f80_0000,
    0x3f80_0001,
    0xbf80_0000,
    0x3f00_0000,
    0x7f7f_ffff,
    0x7f80_0000,
    0xff80_0000,
    0x7fc0_0001,
    0x7f80_0001,
];
const FLOATS64: &[u64] = &[
    0,
    1 << 63,
    1,
    (1 << 52) - 1,
    1 << 52,
    1f64.to_bits(),
    (-1f64).to_bits(),
    1f64.to_bits() + 1,
    0.5f64.to_bits(),
    f64::MAX.to_bits(),
    f64::INFINITY.to_bits(),
    f64::NEG_INFINITY.to_bits(),
    0x7ff8_0000_0000_0001,
    0x7ff0_0000_0000_0001,
];

fn next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

pub fn input(word: u32, seed: u64) -> [u64; 12] {
    let mut state = seed ^ (u64::from(word) << 32);
    let mut values = std::array::from_fn(|_| next(&mut state));
    for (index, value) in values[..9].iter_mut().enumerate() {
        let bits = *value;
        *value = match seed % 8 {
            0 => EDGES[((seed / 8).wrapping_add(index as u64) % EDGES.len() as u64) as usize],
            1 => 1u64 << (bits % 64),
            2 if index >= 3 => FLOATS64[bits as usize % FLOATS64.len()],
            3 if index >= 3 => {
                let low = FLOATS32[bits as u32 as usize % FLOATS32.len()];
                let high = FLOATS32[(bits >> 32) as usize % FLOATS32.len()];
                u64::from(high) << 32 | u64::from(low)
            }
            4 => EDGES[bits as usize % EDGES.len()],
            _ => bits,
        };
    }
    if seed % 8 == 5 {
        values[2] = values[1];
        values[7] = values[5];
        values[8] = values[6];
    }
    // CAS[B/H] W0/W2 and CAS X0/X2, [X1]: size and acquire/release bits vary.
    if word & !0xc040_8000 == 0x08a0_7c22 && seed & 1 == 0 {
        values[0] = values[3]; // Take the successful compare-and-swap path.
    }
    // Bits 27:26 expose the additional Apple adjust/parity flags on a
    // system with EnAPFLG enabled. Baseline runs only seed NZCV.
    static APFLG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let apple_flags = APFLG.get_or_init(|| std::env::var("ARM64_HW_APFLG").as_deref() == Ok("1"));
    values[9] &= if *apple_flags {
        0xfc00_0000
    } else {
        0xf000_0000
    };
    // The M5 profile adds AHP, FZ16, EBF and the AFP controls NEP, AH and FIZ.
    values[10] &= if crate::m5_fp_profile() {
        0x07c8_2007
    } else {
        0x03c0_0000
    };
    values[11] &= 0x0800_009f; // QC, IDC and cumulative arithmetic exceptions.
    if seed & 1 == 0 {
        values[11] = 0; // Observe newly raised exceptions, including QC.
    }
    values
}
