//! Concrete execution of the Knights Corner special floating-point routes
//! (`archsem-x86/semantics/knc_fp_special.asem`): VGMAX*/VGMIN*/VGMAXABSPS,
//! VFIXUPNANP*, VGETEXPP*, VGETMANTP*, VRNDFXPNTP*, VSCALEPS — special values,
//! denormals under MXCSR.DAZ/FZ, write masking, and MXCSR flags.

#[path = "support/knc.rs"]
mod knc;

use iced_x86::{Code, Instruction, MemoryOperand, MvexRegMemConv, Register, RoundingControl};
use knc::{encode, Machine, Outcome, KNC_MXCSR};

const IE: u32 = 1 << 0;
const DE: u32 = 1 << 1;
const OE: u32 = 1 << 3;
const UE: u32 = 1 << 4;
const PE: u32 = 1 << 5;
const DAZ: u32 = 1 << 6;
const FZ: u32 = 1 << 15;
const RC_DOWN: u32 = 1 << 13;

const QNAN32: u32 = 0x7FC0_1234;
const SNAN32: u32 = 0x7F80_0321;
const DENORM32: u32 = 0x0000_0003;
const NEG_DENORM32: u32 = 0x8000_0005;
const INF32: u32 = 0x7F80_0000;
const NEG_INF32: u32 = 0xFF80_0000;
const INDEFINITE32: u32 = 0xFFC0_0000;

const QNAN64: u64 = 0x7FF8_0000_0000_0042;
const SNAN64: u64 = 0x7FF0_0000_0000_0042;
const INF64: u64 = 0x7FF0_0000_0000_0000;
const NEG_INF64: u64 = 0xFFF0_0000_0000_0000;
const INDEFINITE64: u64 = 0xFFF8_0000_0000_0000;

fn f(x: f32) -> u32 {
    x.to_bits()
}

fn d(x: f64) -> u64 {
    x.to_bits()
}

fn lanes32(values: &[u32]) -> [u32; 16] {
    std::array::from_fn(|lane| values.get(lane).copied().unwrap_or(0))
}

/// `code zmm1{k}, zmm2, zmm3` (register source, optional decorator).
fn binary(code: Code, mask: Register, rounding: Option<RoundingControl>, sae: bool) -> Vec<u8> {
    let mut instruction =
        Instruction::with3(code, Register::ZMM1, Register::ZMM2, Register::ZMM3).unwrap();
    instruction.set_op_mask(mask);
    if let Some(rounding) = rounding {
        instruction.set_rounding_control(rounding);
    }
    if sae {
        instruction.set_suppress_all_exceptions(true);
    }
    if rounding.is_none() && !sae {
        // With no swizzle iced emits `MVEX.EH = 1` (the `{rn}` form); `{dcba}`
        // is the plain EH = 0 register source.
        instruction.set_mvex_reg_mem_conv(MvexRegMemConv::RegSwizzleNone);
    }
    encode(&instruction)
}

/// `code zmm1{k}, zmm2, [rax]{conv}`.
fn binary_memory(code: Code, mask: Register, conv: MvexRegMemConv) -> Vec<u8> {
    let mut instruction = Instruction::with3(
        code,
        Register::ZMM1,
        Register::ZMM2,
        MemoryOperand::with_base(Register::RAX),
    )
    .unwrap();
    instruction.set_op_mask(mask);
    instruction.set_mvex_reg_mem_conv(conv);
    encode(&instruction)
}

/// `code zmm1{k}, zmm2` (one-source form without an immediate).
fn unary(code: Code, mask: Register, sae: bool) -> Vec<u8> {
    let mut instruction = Instruction::with2(code, Register::ZMM1, Register::ZMM2).unwrap();
    instruction.set_op_mask(mask);
    if sae {
        instruction.set_suppress_all_exceptions(true);
    } else {
        instruction.set_mvex_reg_mem_conv(MvexRegMemConv::RegSwizzleNone);
    }
    encode(&instruction)
}

/// `code zmm1{k}, zmm2, imm8`.
fn unary_imm(code: Code, mask: Register, imm: u32) -> Vec<u8> {
    let mut instruction = Instruction::with3(code, Register::ZMM1, Register::ZMM2, imm).unwrap();
    instruction.set_op_mask(mask);
    instruction.set_mvex_reg_mem_conv(MvexRegMemConv::RegSwizzleNone);
    encode(&instruction)
}

/// `code zmm1{k}, [rax]{conv}` (one-source memory form).
fn unary_memory(code: Code, conv: MvexRegMemConv) -> Vec<u8> {
    let mut instruction = Instruction::with2(
        code,
        Register::ZMM1,
        MemoryOperand::with_base(Register::RAX),
    )
    .unwrap();
    instruction.set_mvex_reg_mem_conv(conv);
    encode(&instruction)
}

// ── VGMAX / VGMIN / VGMAXABS ────────────────────────────────────────────

/// KNC ISA FpMax/FpMin (pp. 334, 342): -0 < +0, NaN yields the other operand,
/// two NaNs yield the first source unchanged.
#[test]
fn vgmaxps_vgminps_follow_fpmax_fpmin() {
    let a = [
        f(1.0),
        f(-0.0),
        f(0.0),
        QNAN32,
        f(3.0),
        SNAN32,
        NEG_INF32,
        INF32,
        f(-2.0),
        f(7.5),
        QNAN32,
        f(-1.0),
    ];
    let b = [
        f(2.0),
        f(0.0),
        f(-0.0),
        f(3.0),
        QNAN32,
        QNAN32,
        f(5.0),
        f(-1.0),
        f(-3.0),
        f(7.5),
        SNAN32,
        NEG_INF32,
    ];
    let max = [
        f(2.0),
        f(0.0),
        f(0.0),
        f(3.0),
        f(3.0),
        SNAN32,
        f(5.0),
        INF32,
        f(-2.0),
        f(7.5),
        QNAN32,
        f(-1.0),
    ];
    let min = [
        f(1.0),
        f(-0.0),
        f(-0.0),
        f(3.0),
        f(3.0),
        SNAN32,
        NEG_INF32,
        f(-1.0),
        f(-3.0),
        f(7.5),
        QNAN32,
        NEG_INF32,
    ];
    for (code, expected, name) in [
        (Code::MVEX_Vgmaxps_zmm_k1_zmm_zmmmt, max, "KNC_VGMAXPS"),
        (Code::MVEX_Vgminps_zmm_k1_zmm_zmmmt, min, "KNC_VGMINPS"),
    ] {
        let mut machine = Machine::new();
        machine.set_zmm_u32(1, [0xDEAD_BEEF; 16]);
        machine.set_zmm_u32(2, lanes32(&a));
        machine.set_zmm_u32(3, lanes32(&b));
        assert_eq!(
            machine.run_ok(&binary(code, Register::None, None, false)),
            name
        );
        let mut want = lanes32(&expected);
        // Lanes 12..15 are 0 vs 0.
        for lane in want.iter_mut().skip(expected.len()) {
            *lane = 0;
        }
        assert_eq!(machine.zmm_u32(1), want, "{name}");
        // sNaN operands (lanes 5 and 10) raise #I; no denormal anywhere.
        assert_eq!(machine.mxcsr(), KNC_MXCSR | IE, "{name}");
    }
}

/// Table 6.22: #D for a denormal operand only when no NaN is present; #I has
/// priority with an sNaN; masked-off elements raise nothing and merge.
#[test]
fn vgmaxps_denormal_flags_and_masking() {
    let run = |a: [u32; 16], b: [u32; 16], k: u64, mxcsr: u32| {
        let mut machine = Machine::new();
        machine.set_mxcsr(mxcsr);
        machine.set_zmm_u32(1, [0x1111_1111; 16]);
        machine.set_zmm_u32(2, a);
        machine.set_zmm_u32(3, b);
        machine.set_k(1, k);
        machine.run_ok(&binary(
            Code::MVEX_Vgmaxps_zmm_k1_zmm_zmmmt,
            Register::K1,
            None,
            false,
        ));
        (machine.zmm_u32(1), machine.mxcsr())
    };
    // normal vs denormal: #D, result is the larger (the denormal over -1).
    let (out, mxcsr) = run(lanes32(&[f(-1.0)]), lanes32(&[DENORM32]), 1, KNC_MXCSR);
    assert_eq!(out[0], DENORM32);
    assert_eq!(out[1], 0x1111_1111, "masked-off element merges");
    assert_eq!(mxcsr, KNC_MXCSR | DE);
    // QNaN vs denormal: the denormal is returned, no flag.
    let (out, mxcsr) = run(lanes32(&[QNAN32]), lanes32(&[DENORM32]), 1, KNC_MXCSR);
    assert_eq!(out[0], DENORM32);
    assert_eq!(mxcsr, KNC_MXCSR);
    // sNaN vs denormal: #I only.
    let (_, mxcsr) = run(lanes32(&[SNAN32]), lanes32(&[DENORM32]), 1, KNC_MXCSR);
    assert_eq!(mxcsr, KNC_MXCSR | IE);
    // DAZ: the denormal is a zero of its sign; max(-denormal, +0) = +0, no #D.
    let (out, mxcsr) = run(lanes32(&[NEG_DENORM32]), lanes32(&[0]), 1, KNC_MXCSR | DAZ);
    assert_eq!(out[0], 0);
    assert_eq!(mxcsr, KNC_MXCSR | DAZ);
    // An sNaN in a masked-off element raises nothing.
    let (_, mxcsr) = run(
        lanes32(&[f(1.0), SNAN32]),
        lanes32(&[f(2.0), f(2.0)]),
        1,
        KNC_MXCSR,
    );
    assert_eq!(mxcsr, KNC_MXCSR);
}

/// VGMAXPD/VGMINPD with a `{1to8}` memory broadcast and the 8-bit mask.
#[test]
fn vgmaxpd_vgminpd_broadcast_memory() {
    let a = [
        d(1.0),
        d(-0.0),
        QNAN64,
        SNAN64,
        NEG_INF64,
        d(4.0),
        d(-9.0),
        d(2.5),
    ];
    for (code, expected, name) in [
        (
            Code::MVEX_Vgmaxpd_zmm_k1_zmm_zmmmt,
            [
                d(2.5),
                d(2.5),
                d(2.5),
                d(2.5),
                d(2.5),
                d(4.0),
                d(2.5),
                d(2.5),
            ],
            "KNC_VGMAXPD",
        ),
        (
            Code::MVEX_Vgminpd_zmm_k1_zmm_zmmmt,
            [
                d(1.0),
                d(-0.0),
                d(2.5),
                d(2.5),
                NEG_INF64,
                d(2.5),
                d(-9.0),
                d(2.5),
            ],
            "KNC_VGMINPD",
        ),
    ] {
        let mut machine = Machine::new();
        machine.set_gpr(0, 0x8000);
        machine.write_memory(0x8000, &2.5f64.to_le_bytes());
        machine.set_zmm_u64(1, [7; 8]);
        machine.set_zmm_u64(2, a);
        machine.set_k(2, 0x7F);
        let bytes = binary_memory(code, Register::K2, MvexRegMemConv::MemConvBroadcast1);
        assert_eq!(machine.run_ok(&bytes), name);
        let mut want = expected;
        want[7] = 7;
        assert_eq!(machine.zmm_u64(1), want, "{name}");
        assert_eq!(machine.mxcsr(), KNC_MXCSR | IE, "{name}: lane 3 is an sNaN");
    }
}

/// VGMAXABSPS: max of |a|, |b|; two NaNs -> |first| (Table 4.1); a denormal
/// beside a NaN reports #D per the declared choice key 9178.
#[test]
fn vgmaxabsps_absolute_maximum_and_choice() {
    let a = [
        f(-3.0),
        f(2.0),
        0xFFC0_0001,
        QNAN32,
        NEG_INF32,
        f(-0.0),
        QNAN32,
    ];
    let b = [
        f(1.0),
        f(-5.0),
        0xFF80_0002,
        f(-4.0),
        f(1.0),
        f(0.0),
        DENORM32,
    ];
    let expected = [f(3.0), f(5.0), 0x7FC0_0001, f(4.0), INF32, 0, DENORM32];
    for (choice, flags) in [(0u64, IE), (1, IE | DE)] {
        let mut machine = Machine::new();
        machine.set_choice(9178, choice);
        machine.set_zmm_u32(2, lanes32(&a));
        machine.set_zmm_u32(3, lanes32(&b));
        assert_eq!(
            machine.run_ok(&binary(
                Code::MVEX_Vgmaxabsps_zmm_k1_zmm_zmmmt,
                Register::None,
                None,
                false
            )),
            "KNC_VGMAXABSPS"
        );
        assert_eq!(machine.zmm_u32(1), lanes32(&expected));
        // Lane 2's second operand is an sNaN (#I); lane 6 is QNaN + denormal.
        assert_eq!(machine.mxcsr(), KNC_MXCSR | flags, "choice {choice}");
    }
}

/// `{sae}` on the register form suppresses every flag (KNC ISA §4.1.1).
#[test]
fn vgminps_sae_suppresses_flags() {
    let mut machine = Machine::new();
    machine.set_zmm_u32(2, lanes32(&[SNAN32, DENORM32]));
    machine.set_zmm_u32(3, lanes32(&[f(1.0), f(1.0)]));
    machine.run_ok(&binary(
        Code::MVEX_Vgminps_zmm_k1_zmm_zmmmt,
        Register::None,
        None,
        true,
    ));
    assert_eq!(machine.zmm_u32(1)[0], f(1.0));
    assert_eq!(machine.zmm_u32(1)[1], DENORM32);
    assert_eq!(machine.mxcsr(), KNC_MXCSR);
}

// ── VFIXUPNANPS / VFIXUPNANPD ───────────────────────────────────────────

fn table(tokens: [u32; 6]) -> u32 {
    tokens
        .iter()
        .enumerate()
        .fold(0, |acc, (class, token)| acc | (token << (3 * class)))
}

/// Class -inf 0, <0 1, -0 2, +0 3, >0 4, +inf 5; tokens 0..7 per KNC ISA p. 197.
#[test]
fn vfixupnanps_tokens_classes_and_nan_passthrough() {
    let mut machine = Machine::new();
    let sources = [
        NEG_INF32,
        f(-2.0),
        f(-0.0),
        f(0.0),
        f(3.0),
        INF32,
        QNAN32,
        SNAN32,
        NEG_DENORM32,
        DENORM32,
        f(5.0),
        f(5.0),
        f(5.0),
        f(5.0),
        f(5.0),
        f(5.0),
    ];
    // Lane n's table routes its class to token (n % 8): 0 keep, 1 -inf, 2 -0,
    // 3 +0, 4 +inf, 5 QNaN indefinite, 6 NMAX, 7 -NMAX.
    let tables: [u32; 16] = std::array::from_fn(|lane| table([lane as u32 % 8; 6]));
    machine.set_zmm_u32(1, [0x0BAD_F00D; 16]);
    machine.set_zmm_u32(2, sources);
    machine.set_zmm_u32(3, tables);
    assert_eq!(
        machine.run_ok(&binary(
            Code::MVEX_Vfixupnanps_zmm_k1_zmm_zmmmt,
            Register::None,
            None,
            false
        )),
        "KNC_VFIXUPNANPS"
    );
    let token_value = |token: u32, old: u32| match token {
        0 => old,
        1 => NEG_INF32,
        2 => 0x8000_0000,
        3 => 0,
        4 => INF32,
        5 => INDEFINITE32,
        6 => 0x7F7F_FFFF,
        _ => 0xFF7F_FFFF,
    };
    let expected: [u32; 16] = std::array::from_fn(|lane| match lane {
        6 => QNAN32,
        7 => SNAN32 | 0x0040_0000,
        _ => token_value(lane as u32 % 8, 0x0BAD_F00D),
    });
    assert_eq!(machine.zmm_u32(1), expected);
    assert_eq!(
        machine.mxcsr(),
        KNC_MXCSR | IE,
        "only the sNaN flags; no #D"
    );

    // The class selects the token: one table, distinct per class.
    let mut machine = Machine::new();
    let t = table([1, 6, 2, 3, 7, 4]);
    machine.set_zmm_u32(
        2,
        lanes32(&[
            NEG_INF32,
            f(-2.0),
            f(-0.0),
            f(0.0),
            f(3.0),
            INF32,
            NEG_DENORM32,
            DENORM32,
        ]),
    );
    machine.set_zmm_u32(3, [t; 16]);
    machine.run_ok(&binary(
        Code::MVEX_Vfixupnanps_zmm_k1_zmm_zmmmt,
        Register::None,
        None,
        false,
    ));
    let out = machine.zmm_u32(1);
    assert_eq!(
        &out[..8],
        &[
            NEG_INF32,
            0x7F7F_FFFF,
            0x8000_0000,
            0,
            0xFF7F_FFFF,
            INF32,
            0x7F7F_FFFF,
            0xFF7F_FFFF
        ]
    );
    // DAZ: denormals classify as zeros of their sign.
    let mut machine = Machine::new();
    machine.set_mxcsr(KNC_MXCSR | DAZ);
    machine.set_zmm_u32(2, lanes32(&[NEG_DENORM32, DENORM32]));
    machine.set_zmm_u32(3, [t; 16]);
    machine.run_ok(&binary(
        Code::MVEX_Vfixupnanps_zmm_k1_zmm_zmmmt,
        Register::None,
        None,
        false,
    ));
    assert_eq!(&machine.zmm_u32(1)[..2], &[0x8000_0000, 0]);
}

/// VFIXUPNANPD with a `{4to8}` table broadcast and write masking.
#[test]
fn vfixupnanpd_broadcast_table_and_mask() {
    let mut machine = Machine::new();
    let t1 = u64::from(table([4, 4, 4, 4, 4, 4]));
    let t2 = u64::from(table([5, 5, 5, 5, 5, 5]));
    let t3 = u64::from(table([6, 6, 6, 6, 6, 6]));
    let t4 = u64::from(table([0, 0, 0, 0, 0, 0]));
    let mut bytes = Vec::new();
    for t in [t1, t2, t3, t4] {
        bytes.extend_from_slice(&t.to_le_bytes());
    }
    machine.set_gpr(0, 0x8000);
    machine.write_memory(0x8000, &bytes);
    machine.set_zmm_u64(1, [9; 8]);
    machine.set_zmm_u64(
        2,
        [
            d(1.0),
            d(-1.0),
            d(0.0),
            d(2.0),
            SNAN64,
            d(-0.0),
            INF64,
            NEG_INF64,
        ],
    );
    machine.set_k(1, 0b0111_1111);
    assert_eq!(
        machine.run_ok(&binary_memory(
            Code::MVEX_Vfixupnanpd_zmm_k1_zmm_zmmmt,
            Register::K1,
            MvexRegMemConv::MemConvBroadcast4
        )),
        "KNC_VFIXUPNANPD"
    );
    assert_eq!(
        machine.zmm_u64(1),
        [
            INF64,
            INDEFINITE64,
            0x7FEF_FFFF_FFFF_FFFF,
            9,
            SNAN64 | (1 << 51),
            INDEFINITE64,
            0x7FEF_FFFF_FFFF_FFFF,
            9
        ]
    );
    assert_eq!(machine.mxcsr(), KNC_MXCSR | IE);
}

// ── VGETEXPPS / VGETEXPPD ───────────────────────────────────────────────

/// GetExp: floor(log2|x|) as a float; Table 6.18 specials; denormals are
/// normalized (#D) unless DAZ.
#[test]
fn vgetexpps_exponents_specials_and_denormals() {
    let mut machine = Machine::new();
    machine.set_zmm_u32(1, [0x5555_5555; 16]);
    machine.set_zmm_u32(
        2,
        lanes32(&[
            f(1.0 / 16.0),
            f(1.0),
            f(3.0),
            f(-1000.0),
            1,
            0x007F_FFFF,
            f(0.0),
            f(-0.0),
            INF32,
            NEG_INF32,
            QNAN32,
            SNAN32,
            f(f32::MAX),
            f(f32::MIN_POSITIVE),
            f(1.5),
            f(0.75),
        ]),
    );
    machine.set_k(3, 0xFFFF);
    assert_eq!(
        machine.run_ok(&unary(
            Code::MVEX_Vgetexpps_zmm_k1_zmmmt,
            Register::K3,
            false
        )),
        "KNC_VGETEXPPS"
    );
    assert_eq!(
        machine.zmm_u32(1),
        [
            0xC080_0000,
            f(0.0),
            f(1.0),
            f(9.0),
            f(-149.0),
            f(-127.0),
            NEG_INF32,
            NEG_INF32,
            INF32,
            INF32,
            QNAN32,
            SNAN32 | 0x0040_0000,
            f(127.0),
            f(-126.0),
            f(0.0),
            f(-1.0),
        ]
    );
    assert_eq!(machine.mxcsr(), KNC_MXCSR | IE | DE);

    let mut machine = Machine::new();
    machine.set_mxcsr(KNC_MXCSR | DAZ);
    machine.set_zmm_u32(2, lanes32(&[1, f(2.0)]));
    machine.run_ok(&unary(
        Code::MVEX_Vgetexpps_zmm_k1_zmmmt,
        Register::None,
        false,
    ));
    assert_eq!(&machine.zmm_u32(1)[..2], &[NEG_INF32, f(1.0)]);
    assert_eq!(machine.mxcsr(), KNC_MXCSR | DAZ, "DAZ suppresses #D");
}

#[test]
fn vgetexppd_exponents() {
    let mut machine = Machine::new();
    machine.set_zmm_u64(
        2,
        [
            1,
            d(1e300),
            d(-0.5),
            d(0.0),
            NEG_INF64,
            SNAN64,
            d(f64::MIN_POSITIVE),
            d(1024.0),
        ],
    );
    machine.set_k(1, 0b1011_1111);
    machine.set_zmm_u64(1, [3; 8]);
    assert_eq!(
        machine.run_ok(&unary(
            Code::MVEX_Vgetexppd_zmm_k1_zmmmt,
            Register::K1,
            false
        )),
        "KNC_VGETEXPPD"
    );
    assert_eq!(
        machine.zmm_u64(1),
        [
            d(-1074.0),
            d(996.0),
            d(-1.0),
            NEG_INF64,
            INF64,
            SNAN64 | (1 << 51),
            3,
            d(10.0)
        ]
    );
    assert_eq!(machine.mxcsr(), KNC_MXCSR | IE | DE);
}

/// A memory `{float16}` source up-converts exactly before GetExp.
#[test]
fn vgetexpps_float16_memory_source() {
    let mut machine = Machine::new();
    let halves: [u16; 16] = std::array::from_fn(|lane| 0x3C00 + ((lane as u16) << 10)); // 2^lane
    let bytes: Vec<u8> = halves.iter().flat_map(|half| half.to_le_bytes()).collect();
    machine.set_gpr(0, 0x8000);
    machine.write_memory(0x8000, &bytes);
    machine.run_ok(&unary_memory(
        Code::MVEX_Vgetexpps_zmm_k1_zmmmt,
        MvexRegMemConv::MemConvFloat16,
    ));
    let expected: [u32; 16] = std::array::from_fn(|lane| f(lane as f32));
    assert_eq!(machine.zmm_u32(1), expected);
    assert_eq!(machine.mxcsr(), KNC_MXCSR);
}

// ── VGETMANTPS / VGETMANTPD ─────────────────────────────────────────────

fn getmant32(imm: u32, inputs: &[u32]) -> ([u32; 16], u32) {
    let mut machine = Machine::new();
    machine.set_zmm_u32(2, lanes32(inputs));
    machine.run_ok(&unary_imm(
        Code::MVEX_Vgetmantps_zmm_k1_zmmmt_imm8,
        Register::None,
        imm,
    ));
    (machine.zmm_u32(1), machine.mxcsr())
}

/// Intervals [1,2), [1/2,2), [1/2,1), [3/4,3/2) and the sign controls.
#[test]
fn vgetmantps_intervals_and_sign_control() {
    // 12 = 1.5 * 2^3 (odd exponent), 10 = 1.25 * 2^3, 5 = 1.25 * 2^2.
    let inputs = [
        f(12.0),
        f(10.0),
        f(5.0),
        f(-12.0),
        INF32,
        NEG_INF32,
        f(0.0),
        f(-0.0),
        QNAN32,
    ];
    let (out, mxcsr) = getmant32(0x00, &inputs);
    assert_eq!(
        &out[..9],
        &[
            f(1.5),
            f(1.25),
            f(1.25),
            f(-1.5),
            INF32,
            NEG_INF32,
            0,
            0x8000_0000,
            QNAN32
        ]
    );
    assert_eq!(mxcsr, KNC_MXCSR);
    let (out, _) = getmant32(0x01, &inputs);
    assert_eq!(&out[..4], &[f(0.75), f(0.625), f(1.25), f(-0.75)]);
    let (out, _) = getmant32(0x02, &inputs);
    assert_eq!(&out[..4], &[f(0.75), f(0.625), f(0.625), f(-0.75)]);
    let (out, _) = getmant32(0x03, &inputs);
    assert_eq!(&out[..4], &[f(0.75), f(1.25), f(1.25), f(-0.75)]);
    // sc = 01: sign forced positive.
    let (out, mxcsr) = getmant32(0x04, &inputs);
    assert_eq!(
        &out[..8],
        &[f(1.5), f(1.25), f(1.25), f(1.5), INF32, INF32, 0, 0]
    );
    assert_eq!(mxcsr, KNC_MXCSR);
    // sc = 1x: negative sources (incl. -0, -inf) are QNaN indefinite with #I.
    let (out, mxcsr) = getmant32(0x08, &inputs);
    assert_eq!(
        &out[..9],
        &[
            f(1.5),
            f(1.25),
            f(1.25),
            INDEFINITE32,
            INF32,
            INDEFINITE32,
            0,
            INDEFINITE32,
            QNAN32
        ]
    );
    assert_eq!(mxcsr, KNC_MXCSR | IE);
}

/// Denormals are normalized (#D); sNaN raises #I; DAZ makes a zero.
#[test]
fn vgetmantps_denormals_and_nans() {
    // 3 * 2^-149 = 1.5 * 2^-148.
    let (out, mxcsr) = getmant32(0x00, &[DENORM32, 1, SNAN32]);
    assert_eq!(&out[..3], &[f(1.5), f(1.0), SNAN32 | 0x0040_0000]);
    assert_eq!(mxcsr, KNC_MXCSR | IE | DE);
    let mut machine = Machine::new();
    machine.set_mxcsr(KNC_MXCSR | DAZ);
    machine.set_zmm_u32(2, lanes32(&[NEG_DENORM32]));
    machine.run_ok(&unary_imm(
        Code::MVEX_Vgetmantps_zmm_k1_zmmmt_imm8,
        Register::None,
        0,
    ));
    assert_eq!(machine.zmm_u32(1)[0], 0x8000_0000);
    assert_eq!(machine.mxcsr(), KNC_MXCSR | DAZ);
}

#[test]
fn vgetmantpd_intervals_and_denormal() {
    let mut machine = Machine::new();
    machine.set_zmm_u64(
        2,
        [d(12.0), d(-10.0), 3, SNAN64, d(-0.0), INF64, d(0.1), d(1.0)],
    );
    assert_eq!(
        machine.run_ok(&unary_imm(
            Code::MVEX_Vgetmantpd_zmm_k1_zmmmt_imm8,
            Register::None,
            0x01
        )),
        "KNC_VGETMANTPD"
    );
    // 0.1 = 1.6 * 2^-4 (even): [1/2,2) keeps 1.6; 1.0 keeps 1.0.
    assert_eq!(
        machine.zmm_u64(1),
        [
            d(0.75),
            d(-0.625),
            d(0.75),
            SNAN64 | (1 << 51),
            d(-0.0),
            INF64,
            d(1.6),
            d(1.0)
        ]
    );
    assert_eq!(machine.mxcsr(), KNC_MXCSR | IE | DE);
}

// ── VRNDFXPNTPS / VRNDFXPNTPD ───────────────────────────────────────────

/// Independent reference: round x to a multiple of 2^-adjust in `mode`.
fn rndfxpnt_ref(x: f32, mode: u32, adjust: i32) -> f32 {
    let scaled = f64::from(x) * 2f64.powi(adjust);
    let rounded = match mode {
        0 => scaled.round_ties_even(),
        1 => scaled.floor(),
        2 => scaled.ceil(),
        _ => scaled.trunc(),
    };
    let out = (rounded / 2f64.powi(adjust)) as f32;
    if out == 0.0 {
        f32::from_bits(x.to_bits() & 0x8000_0000)
    } else {
        out
    }
}

#[test]
fn vrndfxpntps_modes_and_exponent_adjustments() {
    let inputs = [
        2.5f32,
        3.5,
        -2.5,
        2.1,
        -2.7,
        1.1,
        -0.3,
        0.3,
        1e30,
        -7.0,
        0.5,
        1.03125,
        123.456,
        -0.0001,
        16777215.0,
        0.999_999_9,
    ];
    let adjustments = [0, 4, 5, 8, 16, 24, 31, 32];
    for mode in 0..4u32 {
        for (index, adjust) in adjustments.iter().enumerate() {
            let imm = mode | ((index as u32) << 4);
            let mut machine = Machine::new();
            machine.set_zmm_u32(2, std::array::from_fn(|lane| f(inputs[lane])));
            assert_eq!(
                machine.run_ok(&unary_imm(
                    Code::MVEX_Vrndfxpntps_zmm_k1_zmmmt_imm8,
                    Register::None,
                    imm
                )),
                "KNC_VRNDFXPNTPS"
            );
            let expected: [u32; 16] =
                std::array::from_fn(|lane| f(rndfxpnt_ref(inputs[lane], mode, *adjust)));
            assert_eq!(machine.zmm_u32(1), expected, "mode {mode} expadj {adjust}");
            let inexact = (0..16)
                .any(|lane| f64::from(f32::from_bits(expected[lane])) != f64::from(inputs[lane]));
            let want = if inexact { KNC_MXCSR | PE } else { KNC_MXCSR };
            assert_eq!(machine.mxcsr(), want, "mode {mode} expadj {adjust}");
        }
    }
}

#[test]
fn vrndfxpntps_specials_denormals_and_reserved_immediate() {
    let mut machine = Machine::new();
    machine.set_zmm_u32(
        2,
        lanes32(&[
            QNAN32,
            SNAN32,
            INF32,
            NEG_INF32,
            f(-0.0),
            DENORM32,
            NEG_DENORM32,
        ]),
    );
    // Round up: +denormal -> 1, -denormal -> -0.
    machine.run_ok(&unary_imm(
        Code::MVEX_Vrndfxpntps_zmm_k1_zmmmt_imm8,
        Register::None,
        0x02,
    ));
    assert_eq!(
        &machine.zmm_u32(1)[..7],
        &[
            QNAN32,
            SNAN32 | 0x0040_0000,
            INF32,
            NEG_INF32,
            0x8000_0000,
            f(1.0),
            0x8000_0000
        ]
    );
    assert_eq!(
        machine.mxcsr(),
        KNC_MXCSR | IE | PE,
        "no #D for VRNDFXPNT (Table C.1)"
    );
    // DAZ: denormals are zeros, exact.
    let mut machine = Machine::new();
    machine.set_mxcsr(KNC_MXCSR | DAZ);
    machine.set_zmm_u32(2, lanes32(&[DENORM32]));
    machine.run_ok(&unary_imm(
        Code::MVEX_Vrndfxpntps_zmm_k1_zmmmt_imm8,
        Register::None,
        0x02,
    ));
    assert_eq!(machine.zmm_u32(1)[0], 0);
    assert_eq!(machine.mxcsr(), KNC_MXCSR | DAZ);
    // imm8[7] = 1 is reserved and must #UD before any state change.
    let mut machine = Machine::new();
    machine.set_zmm_u32(1, [0x4242_4242; 16]);
    machine.set_zmm_u32(2, [f(2.5); 16]);
    let (_, outcome) = machine.run(&unary_imm(
        Code::MVEX_Vrndfxpntps_zmm_k1_zmmmt_imm8,
        Register::None,
        0x80,
    ));
    assert!(matches!(outcome, Outcome::Stopped(_)), "{outcome:?}");
    assert_eq!(machine.zmm_u32(1), [0x4242_4242; 16]);
}

#[test]
fn vrndfxpntpd_modes() {
    let mut machine = Machine::new();
    machine.set_zmm_u64(
        2,
        [
            d(2.5),
            d(-2.5),
            d(1.0 / 3.0),
            d(1e300),
            SNAN64,
            d(4.0e-320),
            d(-1.75),
            d(0.0),
        ],
    );
    machine.set_k(1, 0xFF);
    // Round to nearest with expadj 2^4 (60.4 fixed point).
    machine.run_ok(&unary_imm(
        Code::MVEX_Vrndfxpntpd_zmm_k1_zmmmt_imm8,
        Register::K1,
        0x10,
    ));
    assert_eq!(
        machine.zmm_u64(1),
        [
            d(2.5),
            d(-2.5),
            d(5.0 / 16.0),
            d(1e300),
            SNAN64 | (1 << 51),
            0,
            d(-1.75),
            0
        ]
    );
    assert_eq!(machine.mxcsr(), KNC_MXCSR | IE | PE);
    // Round down, no adjustment.
    let mut machine = Machine::new();
    machine.set_zmm_u64(
        2,
        [
            d(2.5),
            d(-2.5),
            d(1.0 / 3.0),
            d(1e300),
            d(-4.0e-320),
            d(4503599627370495.5),
            d(-1.75),
            d(7.0),
        ],
    );
    machine.run_ok(&unary_imm(
        Code::MVEX_Vrndfxpntpd_zmm_k1_zmmmt_imm8,
        Register::None,
        0x01,
    ));
    assert_eq!(
        machine.zmm_u64(1),
        [
            d(2.0),
            d(-3.0),
            d(0.0),
            d(1e300),
            d(-1.0),
            d(4503599627370495.0),
            d(-2.0),
            d(7.0)
        ]
    );
    assert_eq!(machine.mxcsr(), KNC_MXCSR | PE);
}

// ── VSCALEPS ────────────────────────────────────────────────────────────

fn vscaleps(
    xs: &[u32],
    ns: &[i32],
    mxcsr: u32,
    rounding: Option<RoundingControl>,
) -> ([u32; 16], u32) {
    let mut machine = Machine::new();
    machine.set_mxcsr(mxcsr);
    machine.set_zmm_u32(2, lanes32(xs));
    machine.set_zmm_u32(
        3,
        std::array::from_fn(|lane| ns.get(lane).copied().unwrap_or(0) as u32),
    );
    assert_eq!(
        machine.run_ok(&binary(
            Code::MVEX_Vscaleps_zmm_k1_zmm_zmmmt,
            Register::None,
            rounding,
            false
        )),
        "KNC_VSCALEPS"
    );
    (machine.zmm_u32(1), machine.mxcsr())
}

#[test]
fn vscaleps_exact_scaling_and_specials() {
    let (out, mxcsr) = vscaleps(
        &[
            f(1.5),
            f(-3.0),
            f(1.0),
            INF32,
            f(-0.0),
            QNAN32,
            DENORM32,
            1,
            f(1.0),
        ],
        &[3, -2, 127, -1000, 5, 7, 23, 149, i32::MIN],
        KNC_MXCSR,
        None,
    );
    assert_eq!(
        &out[..9],
        &[
            f(12.0),
            f(-0.75),
            f(f32::from_bits(0x7F00_0000)),
            INF32,
            0x8000_0000,
            QNAN32,
            f(3.0 * 2f32.powi(-126)),
            f(1.0),
            0
        ]
    );
    // DENORM32 input raises #D; 2^-2^31 underflows (#U, #P).
    assert_eq!(mxcsr, KNC_MXCSR | DE | UE | PE);
}

/// Overflow and gradual underflow round once, by MXCSR.RC or the static
/// override; FZ flushes tiny results.
#[test]
fn vscaleps_rounding_overflow_underflow_and_ftz() {
    // 1.5 * 2^-149 is half-way between 2^-149 and 2^-148: nearest-even 2^-148.
    let (out, mxcsr) = vscaleps(
        &[f(1.5), f(1.0), f(1.0)],
        &[-149, 128, -126],
        KNC_MXCSR,
        None,
    );
    assert_eq!(&out[..3], &[2, INF32, 0x0080_0000]);
    assert_eq!(mxcsr, KNC_MXCSR | OE | UE | PE);
    // Round down via MXCSR.RC.
    let (out, _) = vscaleps(
        &[f(1.5), f(1.0), f(-1.5)],
        &[-149, 128, -149],
        KNC_MXCSR | RC_DOWN,
        None,
    );
    assert_eq!(&out[..3], &[1, 0x7F7F_FFFF, 0x8000_0002]);
    // {rz} override ignores MXCSR.RC and still reports flags without SAE.
    let (out, mxcsr) = vscaleps(
        &[f(1.5), f(-1.0)],
        &[-149, 300],
        KNC_MXCSR,
        Some(RoundingControl::RoundTowardZero),
    );
    assert_eq!(&out[..2], &[1, 0xFF7F_FFFF]);
    assert_eq!(mxcsr, KNC_MXCSR | OE | UE | PE);
    // FZ: a tiny result (even an exact one) is a zero of its sign.
    let (out, mxcsr) = vscaleps(
        &[f(1.0), f(-1.0), f(1.0)],
        &[-130, -140, -126],
        KNC_MXCSR | FZ,
        None,
    );
    assert_eq!(&out[..3], &[0, 0x8000_0000, 0x0080_0000]);
    assert_eq!(mxcsr, KNC_MXCSR | FZ | UE | PE);
    // {ru-sae}: rounding without flags.
    let mut machine = Machine::new();
    machine.set_zmm_u32(2, lanes32(&[f(1.0)]));
    machine.set_zmm_u32(3, lanes32(&[(-200i32) as u32]));
    machine.run_ok(&binary(
        Code::MVEX_Vscaleps_zmm_k1_zmm_zmmmt,
        Register::None,
        Some(RoundingControl::RoundUp),
        true,
    ));
    assert_eq!(machine.zmm_u32(1)[0], 1);
    assert_eq!(machine.mxcsr(), KNC_MXCSR);
}

/// The Si32 exponent operand up-converts from memory (`{sint8}`).
#[test]
fn vscaleps_sint8_exponents_from_memory() {
    let mut machine = Machine::new();
    let exponents: [i8; 16] = std::array::from_fn(|lane| lane as i8 - 8);
    machine.set_gpr(0, 0x8000);
    machine.write_memory(0x8000, &exponents.map(|e| e as u8));
    machine.set_zmm_u32(2, [f(3.0); 16]);
    machine.set_k(4, 0x00FF);
    machine.set_zmm_u32(1, [1; 16]);
    machine.run_ok(&binary_memory(
        Code::MVEX_Vscaleps_zmm_k1_zmm_zmmmt,
        Register::K4,
        MvexRegMemConv::MemConvSint8,
    ));
    let expected: [u32; 16] = std::array::from_fn(|lane| {
        if lane < 8 {
            f(3.0 * 2f32.powi(lane as i32 - 8))
        } else {
            1
        }
    });
    assert_eq!(machine.zmm_u32(1), expected);
    assert_eq!(machine.mxcsr(), KNC_MXCSR);
}
