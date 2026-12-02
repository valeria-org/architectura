//! Concrete execution of the Knights Corner MVEX conversion and estimate
//! routes (`archsem-x86/semantics/knc_convert.asem`): VCVTPS2PD, VCVTPD2PS,
//! VCVTDQ2PD, VCVTUDQ2PD, the six VCVTFXPNT* fixed-point conversions and the
//! VEXP223PS/VLOG2PS/VRCP23PS/VRSQRT23PS estimates (KNC ISA 327364-001
//! chapter 6 and Appendix C).

#[path = "support/knc.rs"]
mod knc;

use std::cell::RefCell;
use std::rc::Rc;

use architectura::reference::BitVector;
use iced_x86::{Code, Instruction, MemoryOperand, MvexRegMemConv, Register, RoundingControl};
use knc::{encode, Machine, Outcome, KNC_MXCSR};

// MXCSR sticky flags and controls (KNC ISA Table 2.15).
const IE: u32 = 1 << 0;
const DE: u32 = 1 << 1;
const ZE: u32 = 1 << 2;
const OE: u32 = 1 << 3;
const UE: u32 = 1 << 4;
const PE: u32 = 1 << 5;
const DAZ: u32 = 1 << 6;
const RC_UP: u32 = 2 << 13;
const RC_ZERO: u32 = 3 << 13;
const FZ: u32 = 1 << 15;

const INT_MIN: u32 = 0x8000_0000;
const INT_MAX: u32 = 0x7FFF_FFFF;
const UINT_MAX: u32 = 0xFFFF_FFFF;
const QNAN32: u32 = 0x7FC0_0000;
const SNAN32: u32 = 0x7F80_0001;
const CANONICAL_NAN32: u32 = 0xFFC0_0000;
const POS_INF32: u32 = 0x7F80_0000;
const NEG_INF32: u32 = 0xFF80_0000;
const BASE: u64 = 0x8000;

#[derive(Clone, Copy)]
enum Src {
    Reg,
    Mem,
}

/// `zmm1 {k}, zmm2 | [rax] [, imm8]` with MVEX decorators.
struct Op {
    code: Code,
    src: Src,
    imm: Option<u32>,
    mask: Register,
    conv: Option<MvexRegMemConv>,
    round: Option<(RoundingControl, bool)>,
}

impl Op {
    fn new(code: Code) -> Self {
        Self {
            code,
            src: Src::Reg,
            imm: None,
            mask: Register::None,
            conv: None,
            round: None,
        }
    }
    fn imm(mut self, imm: u32) -> Self {
        self.imm = Some(imm);
        self
    }
    fn mem(mut self) -> Self {
        self.src = Src::Mem;
        self
    }
    fn mask(mut self, mask: Register) -> Self {
        self.mask = mask;
        self
    }
    fn conv(mut self, conv: MvexRegMemConv) -> Self {
        self.conv = Some(conv);
        self
    }
    /// `MVEX.EH = 1` register form: static rounding and/or SAE.
    fn round(mut self, rc: RoundingControl, sae: bool) -> Self {
        self.round = Some((rc, sae));
        self
    }
    fn bytes(&self) -> Vec<u8> {
        let memory = MemoryOperand::with_base(Register::RAX);
        let mut instruction = match (self.src, self.imm) {
            (Src::Reg, None) => Instruction::with2(self.code, Register::ZMM1, Register::ZMM2),
            (Src::Mem, None) => Instruction::with2(self.code, Register::ZMM1, memory),
            (Src::Reg, Some(imm)) => {
                Instruction::with3(self.code, Register::ZMM1, Register::ZMM2, imm)
            }
            (Src::Mem, Some(imm)) => Instruction::with3(self.code, Register::ZMM1, memory, imm),
        }
        .unwrap();
        instruction.set_op_mask(self.mask);
        if let Some(conv) = self.conv {
            instruction.set_mvex_reg_mem_conv(conv);
        } else if matches!(self.src, Src::Reg) && self.round.is_none() {
            // iced encodes a register form with no swizzle as `MVEX.EH = 1`,
            // which is the `{rn}` static-rounding form. `{dcba}` is EH = 0.
            instruction.set_mvex_reg_mem_conv(MvexRegMemConv::RegSwizzleNone);
        }
        if let Some((rc, sae)) = self.round {
            instruction.set_rounding_control(rc);
            instruction.set_suppress_all_exceptions(sae);
        }
        encode(&instruction)
    }
}

fn machine(mxcsr: u32) -> Machine {
    let mut machine = Machine::new();
    machine.set_mxcsr(mxcsr);
    machine.set_gpr(0, BASE);
    machine
}

fn run(machine: &mut Machine, op: &Op, row: &str) {
    assert_eq!(machine.run_ok(&op.bytes()), row);
}

fn f32s(values: [f32; 16]) -> [u32; 16] {
    values.map(f32::to_bits)
}

fn f64s(values: [f64; 8]) -> [u64; 8] {
    values.map(f64::to_bits)
}

fn bytes_of_u32(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// imm8 of a VCVTFXPNT float->int conversion: rounding imm8[1:0], exponent
/// adjustment selector imm8[6:4].
fn fxpnt_imm(expadj: u32, rc: u32) -> u32 {
    (expadj << 4) | rc
}

const RN: u32 = 0;
const RD: u32 = 1;
const RU: u32 = 2;
const RZ: u32 = 3;

fn round_with(rc: u32, value: f64) -> f64 {
    match rc {
        RN => value.round_ties_even(),
        RD => value.floor(),
        RU => value.ceil(),
        _ => value.trunc(),
    }
}

// ── VCVTFXPNTPS2DQ / PS2UDQ ──────────────────────────────────────────────

/// imm8[1:0] selects rn/rd/ru/rz (p.169) regardless of MXCSR.RC, and an
/// inexact in-range result raises Precision only.
#[test]
fn fxpnt_ps2dq_immediate_rounding_modes() {
    let inputs: [f32; 16] = [
        2.5, -2.5, 1.5, -1.5, 0.3, -0.3, 7.0, -7.0, 2.75, -2.75, 100.5, -100.5, 0.0, -0.0, 1e9,
        -1e9,
    ];
    for rc in [RN, RD, RU, RZ] {
        // MXCSR.RC is round-up throughout: the immediate must win.
        let mut machine = machine(KNC_MXCSR | RC_UP);
        machine.set_zmm_u32(2, f32s(inputs));
        run(
            &mut machine,
            &Op::new(Code::MVEX_Vcvtfxpntps2dq_zmm_k1_zmmmt_imm8).imm(fxpnt_imm(0, rc)),
            "KNC_VCVTFXPNTPS2DQ",
        );
        let expected = inputs.map(|x| round_with(rc, f64::from(x)) as i32 as u32);
        assert_eq!(machine.zmm_u32(1), expected, "rc {rc}");
        assert_eq!(machine.mxcsr(), KNC_MXCSR | RC_UP | PE, "rc {rc}");
    }
}

/// The exponent adjustment multiplies by 2^0, 2^4, 2^5, 2^8, 2^16, 2^24,
/// 2^31, 2^32 before the conversion (pp.169-174); 0.75 * 2^32 overflows
/// int32 (saturating with Invalid) but fits uint32.
#[test]
fn fxpnt_ps2dq_and_ps2udq_exponent_adjustment() {
    let shifts = [0u32, 4, 5, 8, 16, 24, 31, 32];
    for (selector, shift) in shifts.into_iter().enumerate() {
        let scaled = 0.75 * 2f64.powi(shift as i32);
        for (code, row, unsigned) in [
            (
                Code::MVEX_Vcvtfxpntps2dq_zmm_k1_zmmmt_imm8,
                "KNC_VCVTFXPNTPS2DQ",
                false,
            ),
            (
                Code::MVEX_Vcvtfxpntps2udq_zmm_k1_zmmmt_imm8,
                "KNC_VCVTFXPNTPS2UDQ",
                true,
            ),
        ] {
            let mut machine = machine(KNC_MXCSR);
            machine.set_zmm_u32(2, [0.75f32.to_bits(); 16]);
            run(
                &mut machine,
                &Op::new(code).imm(fxpnt_imm(selector as u32, RZ)),
                row,
            );
            let limit = if unsigned {
                f64::from(UINT_MAX)
            } else {
                f64::from(INT_MAX)
            };
            let (value, flags) = if scaled.trunc() > limit {
                (if unsigned { UINT_MAX } else { INT_MAX }, IE)
            } else if scaled.fract() != 0.0 {
                (scaled.trunc() as u32, PE)
            } else {
                (scaled as u32, 0)
            };
            assert_eq!(machine.zmm_u32(1), [value; 16], "{row} expadj 2^{shift}");
            assert_eq!(machine.mxcsr(), KNC_MXCSR | flags, "{row} expadj 2^{shift}");
        }
    }
}

/// NaN -> 0, +-inf and out-of-range -> INT_MAX/INT_MIN (Table 6.7), each with
/// Invalid and without Precision (Table C.2); the Table C.3 boundaries
/// 2^31 - 1ulp and -2^31 are in range.
#[test]
fn fxpnt_ps2dq_out_of_range_and_nan_saturate() {
    let inputs: [u32; 16] = [
        QNAN32,
        SNAN32,
        POS_INF32,
        NEG_INF32,
        3e9f32.to_bits(),
        (-3e9f32).to_bits(),
        2147483648f32.to_bits(),
        (-2147483648f32).to_bits(),
        0x4EFF_FFFF, // 2^31 - 1ulp
        0xFFC0_1234, // negative qNaN
        0.0f32.to_bits(),
        (-0.0f32).to_bits(),
        5.0f32.to_bits(),
        (-5.0f32).to_bits(),
        1e20f32.to_bits(),
        (-1e20f32).to_bits(),
    ];
    let mut machine = machine(KNC_MXCSR);
    machine.set_zmm_u32(2, inputs);
    run(
        &mut machine,
        &Op::new(Code::MVEX_Vcvtfxpntps2dq_zmm_k1_zmmmt_imm8).imm(fxpnt_imm(0, RN)),
        "KNC_VCVTFXPNTPS2DQ",
    );
    assert_eq!(
        machine.zmm_u32(1),
        [
            0,
            0,
            INT_MAX,
            INT_MIN,
            INT_MAX,
            INT_MIN,
            INT_MAX,
            INT_MIN,
            2147483520,
            0,
            0,
            0,
            5,
            (-5i32) as u32,
            INT_MAX,
            INT_MIN,
        ]
    );
    assert_eq!(machine.mxcsr(), KNC_MXCSR | IE);
}

/// Table C.3 for float32 -> uint32: -0.5 is valid under rn (rounds to 0,
/// Precision) but -0.5 - 1ulp is not; under rd any negative non-zero is out
/// of range while -0.0 is valid; 2^32 - 1ulp is the largest valid input.
#[test]
fn fxpnt_ps2udq_valid_range_boundaries() {
    let cases: [(u32, u32, u32, u32); 9] = [
        // (rc, input, result, flags)
        (RN, 0xBF00_0000, 0, PE),
        (RN, 0xBF00_0001, 0, IE),
        (RN, 0x4F7F_FFFF, 0xFFFF_FF00, 0),
        (RN, 0x4F80_0000, UINT_MAX, IE),
        (RN, NEG_INF32, 0, IE),
        (RN, SNAN32, 0, IE),
        (RD, 0x8000_0000, 0, 0),
        (RD, (-1e-10f32).to_bits(), 0, IE),
        (RU, 0xBF7F_FFFF, 0, PE),
    ];
    for (rc, input, result, flags) in cases {
        let mut machine = machine(KNC_MXCSR);
        machine.set_zmm_u32(2, [input; 16]);
        run(
            &mut machine,
            &Op::new(Code::MVEX_Vcvtfxpntps2udq_zmm_k1_zmmmt_imm8).imm(fxpnt_imm(0, rc)),
            "KNC_VCVTFXPNTPS2UDQ",
        );
        assert_eq!(machine.zmm_u32(1), [result; 16], "rc {rc} input {input:#x}");
        assert_eq!(
            machine.mxcsr(),
            KNC_MXCSR | flags,
            "rc {rc} input {input:#x}"
        );
    }
}

/// Masked-off elements merge and raise nothing, even when out of range or
/// NaN; a register swizzle selects the source elements; {sae} suppresses
/// the flags of the enabled elements.
#[test]
fn fxpnt_ps2dq_masking_swizzle_and_sae() {
    let mut source = [1.25f32.to_bits(); 16];
    source[0] = SNAN32;
    source[1] = 2.5f32.to_bits();
    let mut machine = machine(KNC_MXCSR);
    machine.set_zmm_u32(1, [0xDEAD_BEEF; 16]);
    machine.set_zmm_u32(2, source);
    machine.set_k(3, 0xFFFE); // element 0 (the sNaN) disabled
    run(
        &mut machine,
        &Op::new(Code::MVEX_Vcvtfxpntps2dq_zmm_k1_zmmmt_imm8)
            .imm(fxpnt_imm(0, RU))
            .mask(Register::K3),
        "KNC_VCVTFXPNTPS2DQ",
    );
    let mut expected = [2u32; 16];
    expected[0] = 0xDEAD_BEEF;
    expected[1] = 3;
    assert_eq!(machine.zmm_u32(1), expected);
    assert_eq!(
        machine.mxcsr(),
        KNC_MXCSR | PE,
        "the disabled sNaN raises nothing"
    );

    // {cdab} swaps elements 0 and 1: element 1 now converts the sNaN.
    let mut machine = self::machine(KNC_MXCSR);
    machine.set_zmm_u32(1, [0xDEAD_BEEF; 16]);
    machine.set_zmm_u32(2, source);
    machine.set_k(3, 0xFFFE);
    run(
        &mut machine,
        &Op::new(Code::MVEX_Vcvtfxpntps2dq_zmm_k1_zmmmt_imm8)
            .imm(fxpnt_imm(0, RU))
            .mask(Register::K3)
            .conv(MvexRegMemConv::RegSwizzleCdab),
        "KNC_VCVTFXPNTPS2DQ",
    );
    assert_eq!(machine.zmm_u32(1)[..2], [0xDEAD_BEEF, 0]);
    assert_eq!(machine.mxcsr(), KNC_MXCSR | IE | PE);

    // {sae}: same results, no flags.
    let mut machine = self::machine(KNC_MXCSR);
    machine.set_zmm_u32(2, source);
    run(
        &mut machine,
        &Op::new(Code::MVEX_Vcvtfxpntps2dq_zmm_k1_zmmmt_imm8)
            .imm(fxpnt_imm(0, RU))
            .round(RoundingControl::None, true),
        "KNC_VCVTFXPNTPS2DQ",
    );
    assert_eq!(machine.zmm_u32(1)[..3], [0, 3, 2]);
    assert_eq!(machine.mxcsr(), KNC_MXCSR);
}

/// Sf32 memory up-conversions feed the conversion: {float16} raises Invalid
/// for an enabled sNaN half (Table C.2), {uint16} and {1to16} are exact.
#[test]
fn fxpnt_ps2dq_memory_up_conversions() {
    let mut halves = [0x3E00u16; 16]; // 1.5
    halves[2] = 0x7C01; // sNaN
    halves[3] = 0xC500; // -5.0
    let mut machine = machine(KNC_MXCSR);
    machine.write_memory(
        BASE,
        &halves
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    run(
        &mut machine,
        &Op::new(Code::MVEX_Vcvtfxpntps2dq_zmm_k1_zmmmt_imm8)
            .mem()
            .conv(MvexRegMemConv::MemConvFloat16)
            .imm(fxpnt_imm(1, RZ)), // * 2^4
        "KNC_VCVTFXPNTPS2DQ",
    );
    let mut expected = [24u32; 16];
    expected[2] = 0;
    expected[3] = (-80i32) as u32;
    assert_eq!(machine.zmm_u32(1), expected);
    assert_eq!(machine.mxcsr(), KNC_MXCSR | IE);

    let words: Vec<u8> = (0..16u16).flat_map(|i| (i * 1000).to_le_bytes()).collect();
    let mut machine = self::machine(KNC_MXCSR);
    machine.write_memory(BASE, &words);
    run(
        &mut machine,
        &Op::new(Code::MVEX_Vcvtfxpntps2udq_zmm_k1_zmmmt_imm8)
            .mem()
            .conv(MvexRegMemConv::MemConvUint16)
            .imm(fxpnt_imm(0, RN)),
        "KNC_VCVTFXPNTPS2UDQ",
    );
    assert_eq!(machine.zmm_u32(1), std::array::from_fn(|i| i as u32 * 1000));
    assert_eq!(machine.mxcsr(), KNC_MXCSR);

    let mut machine = self::machine(KNC_MXCSR);
    machine.write_memory(BASE, &(-2.5f32).to_bits().to_le_bytes());
    run(
        &mut machine,
        &Op::new(Code::MVEX_Vcvtfxpntps2dq_zmm_k1_zmmmt_imm8)
            .mem()
            .conv(MvexRegMemConv::MemConvBroadcast1)
            .imm(fxpnt_imm(0, RD)),
        "KNC_VCVTFXPNTPS2DQ",
    );
    assert_eq!(machine.zmm_u32(1), [(-3i32) as u32; 16]);
    assert_eq!(machine.mxcsr(), KNC_MXCSR | PE);
}

/// MXCSR.DAZ (Table C.3) zeroes a denormal input before the conversion.
#[test]
fn fxpnt_ps2dq_daz() {
    let denormal = 0x8000_0001u32; // -min denormal
    for (mxcsr, result, flags) in [(KNC_MXCSR, (-1i32) as u32, PE), (KNC_MXCSR | DAZ, 0, 0)] {
        let mut machine = machine(mxcsr);
        machine.set_zmm_u32(2, [denormal; 16]);
        run(
            &mut machine,
            &Op::new(Code::MVEX_Vcvtfxpntps2dq_zmm_k1_zmmmt_imm8).imm(fxpnt_imm(0, RD)),
            "KNC_VCVTFXPNTPS2DQ",
        );
        assert_eq!(machine.zmm_u32(1), [result; 16], "mxcsr {mxcsr:#x}");
        assert_eq!(machine.mxcsr(), mxcsr | flags, "mxcsr {mxcsr:#x}");
    }
}

/// imm8 bit 7 of the exponent-adjustment field is "reserved *must UD*" and
/// the {sint8} Sf32 load-op selector is reserved (Table 2.4).
#[test]
fn fxpnt_reserved_encodings_raise_ud() {
    for code in [
        Code::MVEX_Vcvtfxpntps2dq_zmm_k1_zmmmt_imm8,
        Code::MVEX_Vcvtfxpntps2udq_zmm_k1_zmmmt_imm8,
        Code::MVEX_Vcvtfxpntdq2ps_zmm_k1_zmmmt_imm8,
        Code::MVEX_Vcvtfxpntudq2ps_zmm_k1_zmmmt_imm8,
    ] {
        let mut machine = machine(KNC_MXCSR);
        machine.set_zmm_u32(1, [7; 16]);
        let (_, outcome) = machine.run(&Op::new(code).imm(0x80).bytes());
        assert!(
            matches!(&outcome, Outcome::Stopped(detail) if detail.contains("#UD")),
            "{code:?}: {outcome:?}"
        );
        assert_eq!(machine.zmm_u32(1), [7; 16]);
    }
    let mut machine = machine(KNC_MXCSR);
    machine.write_memory(BASE, &[1; 16]);
    let (_, outcome) = machine.run(
        &Op::new(Code::MVEX_Vcvtfxpntps2dq_zmm_k1_zmmmt_imm8)
            .mem()
            .conv(MvexRegMemConv::MemConvSint8)
            .imm(0)
            .bytes(),
    );
    assert!(
        matches!(&outcome, Outcome::Stopped(detail) if detail.contains("#UD")),
        "{outcome:?}"
    );
}

// ── VCVTFXPNTPD2DQ / PD2UDQ ──────────────────────────────────────────────

/// Eight results land in the low half under the low mask byte; the upper
/// half is zeroed regardless of the mask (p.161). Table C.3 float64 -> int32
/// ranges: rn admits -2^31 - 0.5 (ties to even) but not 2^31 - 0.5.
#[test]
fn fxpnt_pd2dq_low_half_mask_and_ranges() {
    let inputs = [
        -2147483648.5,
        -2147483649.0,
        2147483647.4,
        2147483647.5,
        f64::NAN,
        1.5,
        -1.5,
        f64::NEG_INFINITY,
    ];
    let mut machine = machine(KNC_MXCSR);
    machine.set_zmm_u32(1, [0xDEAD_BEEF; 16]);
    machine.set_zmm_u64(2, f64s(inputs));
    machine.set_k(2, 0xFFBF); // element 6 disabled; bits 8..15 are not mask bits here
    run(
        &mut machine,
        &Op::new(Code::MVEX_Vcvtfxpntpd2dq_zmm_k1_zmmmt_imm8)
            .imm(fxpnt_imm(0, RN))
            .mask(Register::K2),
        "KNC_VCVTFXPNTPD2DQ",
    );
    let mut expected = [0u32; 16];
    expected[..8].copy_from_slice(&[
        INT_MIN,
        INT_MIN,
        INT_MAX,
        INT_MAX,
        0,
        2,
        0xDEAD_BEEF,
        INT_MIN,
    ]);
    assert_eq!(machine.zmm_u32(1), expected);
    assert_eq!(machine.mxcsr(), KNC_MXCSR | IE | PE);
}

/// Float64 -> uint32 under ru: -1.0 + 1ulp rounds to 0 (valid), -1.0 does
/// not; 2^32 - 1.0 is the largest valid input (Table C.3).
#[test]
fn fxpnt_pd2udq_round_up_ranges() {
    let inputs = [
        -0.9,
        -1.0,
        4294967294.5,
        4294967295.0,
        4294967295.5,
        0.0,
        17.25,
        f64::INFINITY,
    ];
    let mut machine = machine(KNC_MXCSR);
    machine.set_zmm_u64(2, f64s(inputs));
    run(
        &mut machine,
        &Op::new(Code::MVEX_Vcvtfxpntpd2udq_zmm_k1_zmmmt_imm8).imm(fxpnt_imm(0, RU)),
        "KNC_VCVTFXPNTPD2UDQ",
    );
    let mut expected = [0u32; 16];
    expected[..8].copy_from_slice(&[0, 0, UINT_MAX, UINT_MAX, UINT_MAX, 0, 18, UINT_MAX]);
    assert_eq!(machine.zmm_u32(1), expected);
    assert_eq!(machine.mxcsr(), KNC_MXCSR | IE | PE);
}

/// MXCSR.DAZ for float64 sources, and the {1to8} broadcast.
#[test]
fn fxpnt_pd2udq_daz_and_broadcast() {
    let denormal = (-f64::from_bits(1)).to_bits();
    for (mxcsr, result, flags) in [(KNC_MXCSR, 0, IE), (KNC_MXCSR | DAZ, 0, 0)] {
        let mut machine = machine(mxcsr);
        machine.write_memory(BASE, &denormal.to_le_bytes());
        run(
            &mut machine,
            &Op::new(Code::MVEX_Vcvtfxpntpd2udq_zmm_k1_zmmmt_imm8)
                .mem()
                .conv(MvexRegMemConv::MemConvBroadcast1)
                .imm(fxpnt_imm(0, RD)),
            "KNC_VCVTFXPNTPD2UDQ",
        );
        let mut expected = [0u32; 16];
        expected[..8].fill(result);
        assert_eq!(machine.zmm_u32(1), expected, "mxcsr {mxcsr:#x}");
        assert_eq!(machine.mxcsr(), mxcsr | flags, "mxcsr {mxcsr:#x}");
    }
}

// ── VCVTFXPNTDQ2PS / UDQ2PS ──────────────────────────────────────────────

/// Rounding follows MXCSR.RC (no static mode), then the result is divided by
/// the exponent-adjustment power of two exactly (pp.157, 177).
#[test]
fn fxpnt_dq2ps_and_udq2ps_rounding_and_exponent_adjustment() {
    for (mxcsr, expected) in [(KNC_MXCSR, 16777216.0f32), (KNC_MXCSR | RC_UP, 16777218.0)] {
        let mut machine = machine(mxcsr);
        machine.set_zmm_u32(2, [16777217; 16]);
        run(
            &mut machine,
            &Op::new(Code::MVEX_Vcvtfxpntdq2ps_zmm_k1_zmmmt_imm8).imm(0),
            "KNC_VCVTFXPNTDQ2PS",
        );
        assert_eq!(machine.zmm_u32(1), [expected.to_bits(); 16]);
        assert_eq!(machine.mxcsr(), mxcsr | PE);
    }
    // 16.16 fixed point (selector 4): 0x0001_8000 is 1.5; -0x0001_8000 is -1.5.
    let mut machine = machine(KNC_MXCSR);
    let mut source = [0x0001_8000u32; 16];
    source[1] = (-0x0001_8000i32) as u32;
    machine.set_zmm_u32(2, source);
    run(
        &mut machine,
        &Op::new(Code::MVEX_Vcvtfxpntdq2ps_zmm_k1_zmmmt_imm8).imm(4 << 4),
        "KNC_VCVTFXPNTDQ2PS",
    );
    let mut expected = [1.5f32.to_bits(); 16];
    expected[1] = (-1.5f32).to_bits();
    assert_eq!(machine.zmm_u32(1), expected);
    assert_eq!(machine.mxcsr(), KNC_MXCSR);

    // 0.32 fixed point (selector 7): 0xFFFF_FFFF rounds to 2^32 first (Precision).
    let mut machine = self::machine(KNC_MXCSR);
    let mut source = [0x8000_0000u32; 16];
    source[0] = UINT_MAX;
    machine.set_zmm_u32(2, source);
    run(
        &mut machine,
        &Op::new(Code::MVEX_Vcvtfxpntudq2ps_zmm_k1_zmmmt_imm8).imm(7 << 4),
        "KNC_VCVTFXPNTUDQ2PS",
    );
    let mut expected = [0.5f32.to_bits(); 16];
    expected[0] = 1.0f32.to_bits();
    assert_eq!(machine.zmm_u32(1), expected);
    assert_eq!(machine.mxcsr(), KNC_MXCSR | PE);
}

/// Si32 memory {uint8} up-conversion, masking, and {sae}.
#[test]
fn fxpnt_dq2ps_memory_mask_and_sae() {
    let mut machine = machine(KNC_MXCSR);
    machine.set_zmm_u32(1, [0xDEAD_BEEF; 16]);
    machine.write_memory(BASE, &(0..16u8).map(|i| i * 16).collect::<Vec<_>>());
    machine.set_k(5, 0x7FFF);
    run(
        &mut machine,
        &Op::new(Code::MVEX_Vcvtfxpntudq2ps_zmm_k1_zmmmt_imm8)
            .mem()
            .conv(MvexRegMemConv::MemConvUint8)
            .imm(1 << 4) // / 2^4
            .mask(Register::K5),
        "KNC_VCVTFXPNTUDQ2PS",
    );
    let mut expected: [u32; 16] = std::array::from_fn(|i| (i as f32).to_bits());
    expected[15] = 0xDEAD_BEEF;
    assert_eq!(machine.zmm_u32(1), expected);
    assert_eq!(machine.mxcsr(), KNC_MXCSR);

    let mut machine = self::machine(KNC_MXCSR);
    machine.set_zmm_u32(2, [16777217; 16]);
    run(
        &mut machine,
        &Op::new(Code::MVEX_Vcvtfxpntdq2ps_zmm_k1_zmmmt_imm8)
            .imm(0)
            .round(RoundingControl::None, true),
        "KNC_VCVTFXPNTDQ2PS",
    );
    assert_eq!(machine.zmm_u32(1), [16777216.0f32.to_bits(); 16]);
    assert_eq!(machine.mxcsr(), KNC_MXCSR, "{{sae}} suppresses Precision");
}

// ── VCVTPD2PS ────────────────────────────────────────────────────────────

/// MXCSR.RC rounds unless an EH=1 static mode overrides it; eight results
/// in the low half, upper half zeroed, disabled elements merged.
#[test]
fn vcvtpd2ps_rounding_mask_and_upper_half() {
    let x = 1.0 + 2f64.powi(-30);
    for (mxcsr, round, expected) in [
        (KNC_MXCSR, None, 1.0f32),
        (KNC_MXCSR | RC_UP, None, 1.0 + f32::EPSILON),
        (
            KNC_MXCSR,
            Some(RoundingControl::RoundUp),
            1.0 + f32::EPSILON,
        ),
        (
            KNC_MXCSR | RC_UP,
            Some(RoundingControl::RoundToNearest),
            1.0,
        ),
    ] {
        let mut machine = machine(mxcsr);
        machine.set_zmm_u32(1, [0xDEAD_BEEF; 16]);
        machine.set_zmm_u64(2, [x.to_bits(); 8]);
        machine.set_k(1, 0x00FE);
        let mut op = Op::new(Code::MVEX_Vcvtpd2ps_zmm_k1_zmmmt).mask(Register::K1);
        if let Some(rc) = round {
            op = op.round(rc, false);
        }
        run(&mut machine, &op, "KNC_VCVTPD2PS");
        let mut lanes = [0u32; 16];
        lanes[..8].fill(expected.to_bits());
        lanes[0] = 0xDEAD_BEEF;
        assert_eq!(machine.zmm_u32(1), lanes, "mxcsr {mxcsr:#x} {round:?}");
        assert_eq!(machine.mxcsr(), mxcsr | PE, "mxcsr {mxcsr:#x} {round:?}");
    }
    // {rn-sae}: same rounding, no flags.
    let mut machine = machine(KNC_MXCSR);
    machine.set_zmm_u64(2, [x.to_bits(); 8]);
    run(
        &mut machine,
        &Op::new(Code::MVEX_Vcvtpd2ps_zmm_k1_zmmmt).round(RoundingControl::RoundUp, true),
        "KNC_VCVTPD2PS",
    );
    assert_eq!(machine.zmm_u32(1)[0], (1.0 + f32::EPSILON).to_bits());
    assert_eq!(machine.mxcsr(), KNC_MXCSR);
}

/// Overflow per rounding mode (Table C.4): rn -> inf, rz -> FLT_MAX, both
/// with Overflow and Precision; sNaN quietens keeping the leading
/// significand bits (Table 6.9) with Invalid.
#[test]
fn vcvtpd2ps_overflow_and_nan() {
    for (mxcsr, expected) in [
        (KNC_MXCSR, POS_INF32),
        (KNC_MXCSR | RC_ZERO, f32::MAX.to_bits()),
    ] {
        let mut machine = machine(mxcsr);
        machine.set_zmm_u64(2, [1e300f64.to_bits(); 8]);
        run(
            &mut machine,
            &Op::new(Code::MVEX_Vcvtpd2ps_zmm_k1_zmmmt),
            "KNC_VCVTPD2PS",
        );
        assert_eq!(machine.zmm_u32(1)[..8], [expected; 8], "mxcsr {mxcsr:#x}");
        assert_eq!(machine.mxcsr(), mxcsr | OE | PE, "mxcsr {mxcsr:#x}");
    }
    let mut machine = machine(KNC_MXCSR);
    machine.set_zmm_u64(2, [0x7FF4_0000_0000_0000; 8]);
    run(
        &mut machine,
        &Op::new(Code::MVEX_Vcvtpd2ps_zmm_k1_zmmmt),
        "KNC_VCVTPD2PS",
    );
    assert_eq!(machine.zmm_u32(1)[..8], [0x7FE0_0000; 8]);
    assert_eq!(machine.mxcsr(), KNC_MXCSR | IE);
}

/// A tiny result is denormal with Underflow and Precision, or flushed to a
/// signed zero under MXCSR.FZ; a denormal float64 input raises Denormal
/// unless MXCSR.DAZ zeroes it.
#[test]
fn vcvtpd2ps_underflow_ftz_and_daz() {
    for (mxcsr, expected, flags) in [
        (KNC_MXCSR, (1e-40f64 as f32).to_bits(), UE | PE),
        (KNC_MXCSR | FZ, 0, UE | PE),
    ] {
        let mut machine = machine(mxcsr);
        machine.set_zmm_u64(2, [1e-40f64.to_bits(); 8]);
        run(
            &mut machine,
            &Op::new(Code::MVEX_Vcvtpd2ps_zmm_k1_zmmmt),
            "KNC_VCVTPD2PS",
        );
        assert_eq!(machine.zmm_u32(1)[..8], [expected; 8], "mxcsr {mxcsr:#x}");
        assert_eq!(machine.mxcsr(), mxcsr | flags, "mxcsr {mxcsr:#x}");
    }
    let mut flushed = machine(KNC_MXCSR | FZ);
    flushed.set_zmm_u64(2, [(-1e-40f64).to_bits(); 8]);
    run(
        &mut flushed,
        &Op::new(Code::MVEX_Vcvtpd2ps_zmm_k1_zmmmt),
        "KNC_VCVTPD2PS",
    );
    assert_eq!(flushed.zmm_u32(1)[..8], [0x8000_0000; 8]);

    let denormal = f64::from_bits(0x0000_0000_0000_1000).to_bits();
    for (mxcsr, flags) in [(KNC_MXCSR, DE | UE | PE), (KNC_MXCSR | DAZ, 0)] {
        let mut machine = machine(mxcsr);
        machine.set_zmm_u64(2, [denormal; 8]);
        run(
            &mut machine,
            &Op::new(Code::MVEX_Vcvtpd2ps_zmm_k1_zmmmt),
            "KNC_VCVTPD2PS",
        );
        assert_eq!(machine.zmm_u32(1)[..8], [0; 8], "mxcsr {mxcsr:#x}");
        assert_eq!(machine.mxcsr(), mxcsr | flags, "mxcsr {mxcsr:#x}");
    }
}

// ── VCVTPS2PD ────────────────────────────────────────────────────────────

/// Exact widening of the low eight float32 elements; sNaN -> quiet with
/// Invalid, denormal -> exact with Denormal unless DAZ zeroes it.
#[test]
fn vcvtps2pd_widens_low_half_with_status() {
    let denormal = 0x0000_0010u32;
    let mut source = [0u32; 16];
    source[..8].copy_from_slice(&[
        1.5f32.to_bits(),
        SNAN32,
        denormal,
        (-2.25f32).to_bits(),
        POS_INF32,
        0x8000_0000,
        3.0f32.to_bits(),
        4.0f32.to_bits(),
    ]);
    source[8..].fill(SNAN32); // upper half is never read
    for (mxcsr, denormal_result, flags) in [
        (
            KNC_MXCSR,
            f64::from(f32::from_bits(denormal)).to_bits(),
            IE | DE,
        ),
        (KNC_MXCSR | DAZ, 0, IE),
    ] {
        let mut machine = machine(mxcsr);
        machine.set_zmm_u64(1, [0xDEAD; 8]);
        machine.set_zmm_u32(2, source);
        machine.set_k(6, 0xFF7F); // element 7 disabled
        run(
            &mut machine,
            &Op::new(Code::MVEX_Vcvtps2pd_zmm_k1_zmmmt).mask(Register::K6),
            "KNC_VCVTPS2PD",
        );
        assert_eq!(
            machine.zmm_u64(1),
            [
                1.5f64.to_bits(),
                0x7FF8_0000_2000_0000,
                denormal_result,
                (-2.25f64).to_bits(),
                f64::INFINITY.to_bits(),
                (-0.0f64).to_bits(),
                3.0f64.to_bits(),
                0xDEAD,
            ],
            "mxcsr {mxcsr:#x}"
        );
        assert_eq!(machine.mxcsr(), mxcsr | flags, "mxcsr {mxcsr:#x}");
    }
}

/// The half-size source: {cdab} swizzles the full register before the low
/// half is used, memory {4to8} repeats one 128-bit block, {sae} suppresses.
#[test]
fn vcvtps2pd_swizzle_broadcast_and_sae() {
    let source: [u32; 16] = std::array::from_fn(|i| (i as f32).to_bits());
    let mut machine = machine(KNC_MXCSR);
    machine.set_zmm_u32(2, source);
    run(
        &mut machine,
        &Op::new(Code::MVEX_Vcvtps2pd_zmm_k1_zmmmt).conv(MvexRegMemConv::RegSwizzleCdab),
        "KNC_VCVTPS2PD",
    );
    assert_eq!(
        machine.zmm_u64(1),
        f64s([1.0, 0.0, 3.0, 2.0, 5.0, 4.0, 7.0, 6.0])
    );

    let mut machine = self::machine(KNC_MXCSR);
    machine.write_memory(
        BASE,
        &bytes_of_u32(&f32s(std::array::from_fn(|i| 10.0 + i as f32))[..4]),
    );
    run(
        &mut machine,
        &Op::new(Code::MVEX_Vcvtps2pd_zmm_k1_zmmmt)
            .mem()
            .conv(MvexRegMemConv::MemConvBroadcast4),
        "KNC_VCVTPS2PD",
    );
    assert_eq!(
        machine.zmm_u64(1),
        f64s([10.0, 11.0, 12.0, 13.0, 10.0, 11.0, 12.0, 13.0])
    );

    let mut machine = self::machine(KNC_MXCSR);
    machine.set_zmm_u32(2, [SNAN32; 16]);
    run(
        &mut machine,
        &Op::new(Code::MVEX_Vcvtps2pd_zmm_k1_zmmmt).round(RoundingControl::None, true),
        "KNC_VCVTPS2PD",
    );
    assert_eq!(machine.zmm_u64(1), [0x7FF8_0000_2000_0000; 8]);
    assert_eq!(machine.mxcsr(), KNC_MXCSR, "{{sae}} suppresses Invalid");
}

// ── VCVTDQ2PD / VCVTUDQ2PD ───────────────────────────────────────────────

/// Exact int32/uint32 -> float64 of a half-size source: the low eight
/// register elements, a 32-byte {8to8} memory block, or a broadcast.
#[test]
fn vcvtdq2pd_and_vcvtudq2pd_half_sources() {
    let mut source = [0u32; 16];
    source[..8].copy_from_slice(&[0, 1, UINT_MAX, INT_MIN, INT_MAX, 12345, 0x8000_0001, 7]);
    source[8..].fill(0xAAAA_AAAA);
    for (code, row, signed) in [
        (Code::MVEX_Vcvtdq2pd_zmm_k1_zmmmt, "KNC_VCVTDQ2PD", true),
        (Code::MVEX_Vcvtudq2pd_zmm_k1_zmmmt, "KNC_VCVTUDQ2PD", false),
    ] {
        let convert = |v: u32| {
            if signed {
                f64::from(v as i32)
            } else {
                f64::from(v)
            }
        };
        let mut machine = machine(KNC_MXCSR);
        machine.set_zmm_u64(1, [0xDEAD; 8]);
        machine.set_zmm_u32(2, source);
        machine.set_k(7, 0x00F7); // element 3 disabled
        run(&mut machine, &Op::new(code).mask(Register::K7), row);
        let mut expected: [u64; 8] = std::array::from_fn(|i| convert(source[i]).to_bits());
        expected[3] = 0xDEAD;
        assert_eq!(machine.zmm_u64(1), expected, "{row}");
        assert_eq!(machine.mxcsr(), KNC_MXCSR, "{row} raises nothing");

        // {8to8}: exactly 32 bytes are read; the bytes after them are unset.
        let mut machine = self::machine(KNC_MXCSR);
        machine.write_memory(BASE, &bytes_of_u32(&source[..8]));
        run(&mut machine, &Op::new(code).mem(), row);
        assert_eq!(
            machine.zmm_u64(1),
            std::array::from_fn(|i| convert(source[i]).to_bits()),
            "{row} memory"
        );

        let mut machine = self::machine(KNC_MXCSR);
        machine.write_memory(BASE, &UINT_MAX.to_le_bytes());
        run(
            &mut machine,
            &Op::new(code).mem().conv(MvexRegMemConv::MemConvBroadcast1),
            row,
        );
        assert_eq!(
            machine.zmm_u64(1),
            [convert(UINT_MAX).to_bits(); 8],
            "{row} {{1to8}}"
        );
    }
}

// ── Estimates ────────────────────────────────────────────────────────────

/// Answer the estimate boundary with lane i = `marker + i` (or `marker`
/// verbatim when `fixed`), recording each identity.
fn install_estimate(machine: &mut Machine, marker: u32, fixed: bool) -> Rc<RefCell<Vec<String>>> {
    let calls = Rc::new(RefCell::new(Vec::new()));
    let log = Rc::clone(&calls);
    machine.set_opaque_oracle(move |name, arguments| {
        if !name.starts_with("x86.knc.v") {
            return None;
        }
        assert_eq!(arguments.len(), 1);
        assert_eq!(arguments[0].bits(), 512);
        log.borrow_mut().push(name.to_owned());
        let lane = |i: u32| u64::from(if fixed { marker } else { marker + i });
        let limbs: Vec<u64> = (0..8)
            .map(|i| lane(2 * i) | (lane(2 * i + 1) << 32))
            .collect();
        Some(vec![BitVector::from_limbs(512, &limbs).unwrap()])
    });
    calls
}

const MARKER: u32 = 0x3FC0_0000; // 1.5, an ordinary estimate value

fn run_estimate(
    code: Code,
    row: &str,
    source: [u32; 16],
    mask: u64,
    sae: bool,
) -> (Machine, Vec<String>) {
    let mut machine = machine(KNC_MXCSR);
    let calls = install_estimate(&mut machine, MARKER, false);
    machine.set_zmm_u32(1, [0xDEAD_BEEF; 16]);
    machine.set_zmm_u32(2, source);
    machine.set_k(1, mask);
    let mut op = Op::new(code).mask(Register::K1);
    if sae {
        op = op.round(RoundingControl::None, true);
    }
    run(&mut machine, &op, row);
    let calls = calls.borrow().clone();
    (machine, calls)
}

/// VRCP23PS (Table 6.26): NaN quietens (#I on sNaN), +-inf -> +-0, +-0 and
/// denormals -> +-inf (#Z), 2^n -> 2^-n exactly (2^-127 flushed), else the
/// estimate; a disabled sNaN element merges and raises nothing.
#[test]
fn vrcp23ps_special_values_estimate_and_merge() {
    let source = [
        QNAN32,
        SNAN32,
        POS_INF32,
        NEG_INF32,
        0,
        0x8000_0000,
        0x0000_0001,
        4.0f32.to_bits(),
        0x7F00_0000, // 2^127
        3.0f32.to_bits(),
        0x0080_0000, // 2^-126
        (-8.0f32).to_bits(),
        (-3.0f32).to_bits(),
        SNAN32, // disabled
        1.0f32.to_bits(),
        5.0f32.to_bits(),
    ];
    let (machine, calls) = run_estimate(
        Code::MVEX_Vrcp23ps_zmm_k1_zmmmt,
        "KNC_VRCP23PS",
        source,
        0xDFFF,
        false,
    );
    assert_eq!(calls, ["x86.knc.vrcp23ps"]);
    assert_eq!(
        machine.zmm_u32(1),
        [
            QNAN32,
            0x7FC0_0001,
            0,
            0x8000_0000,
            POS_INF32,
            NEG_INF32,
            POS_INF32,
            0.25f32.to_bits(),
            0,
            MARKER + 9,
            0x7E80_0000,
            (-0.125f32).to_bits(),
            MARKER + 12,
            0xDEAD_BEEF,
            1.0f32.to_bits(),
            MARKER + 15,
        ]
    );
    assert_eq!(machine.mxcsr(), KNC_MXCSR | IE | ZE);
}

/// VRSQRT23PS (Table 6.29): +0 -> +inf, -0 and negative denormals -> -inf
/// (#Z), negatives and -inf -> canonical NaN (#I), +inf -> +0, 2^2n -> 2^-n.
#[test]
fn vrsqrt23ps_special_values_and_estimate() {
    let source = [
        0,
        0x8000_0000,
        0x8000_0005,
        (-1.0f32).to_bits(),
        NEG_INF32,
        POS_INF32,
        4.0f32.to_bits(),
        16.0f32.to_bits(),
        0.25f32.to_bits(),
        2.0f32.to_bits(),
        SNAN32,
        QNAN32,
        1.0f32.to_bits(),
        0x0080_0000, // 2^-126 -> 2^63
        3.0f32.to_bits(),
        0x0000_0100, // denormal -> +inf
    ];
    let (machine, calls) = run_estimate(
        Code::MVEX_Vrsqrt23ps_zmm_k1_zmmmt,
        "KNC_VRSQRT23PS",
        source,
        0xFFFF,
        false,
    );
    assert_eq!(calls, ["x86.knc.vrsqrt23ps"]);
    assert_eq!(
        machine.zmm_u32(1),
        [
            POS_INF32,
            NEG_INF32,
            NEG_INF32,
            CANONICAL_NAN32,
            CANONICAL_NAN32,
            0,
            0.5f32.to_bits(),
            0.25f32.to_bits(),
            2.0f32.to_bits(),
            MARKER + 9,
            0x7FC0_0001,
            QNAN32,
            1.0f32.to_bits(),
            0x5F00_0000,
            MARKER + 14,
            POS_INF32,
        ]
    );
    assert_eq!(machine.mxcsr(), KNC_MXCSR | IE | ZE);
}

/// VLOG2PS (Table 6.25): 2^n -> n exactly, +-0 and denormals -> -inf (#Z),
/// negatives -> canonical NaN (#I), +inf -> +inf; {sae} suppresses flags.
#[test]
fn vlog2ps_special_values_estimate_and_sae() {
    let source = [
        1.0f32.to_bits(),
        8.0f32.to_bits(),
        0.125f32.to_bits(),
        0x0080_0000,
        0x7F00_0000,
        0,
        0x8000_0001,
        (-2.0f32).to_bits(),
        NEG_INF32,
        POS_INF32,
        QNAN32,
        SNAN32,
        3.0f32.to_bits(),
        0x8000_0000,
        0.75f32.to_bits(),
        2.0f32.to_bits(),
    ];
    let expected = [
        0,
        3.0f32.to_bits(),
        (-3.0f32).to_bits(),
        (-126.0f32).to_bits(),
        127.0f32.to_bits(),
        NEG_INF32,
        NEG_INF32,
        CANONICAL_NAN32,
        CANONICAL_NAN32,
        POS_INF32,
        QNAN32,
        0x7FC0_0001,
        MARKER + 12,
        NEG_INF32,
        MARKER + 14,
        1.0f32.to_bits(),
    ];
    let (machine, calls) = run_estimate(
        Code::MVEX_Vlog2ps_zmm_k1_zmmmt,
        "KNC_VLOG2PS",
        source,
        0xFFFF,
        false,
    );
    assert_eq!(calls, ["x86.knc.vlog2ps"]);
    assert_eq!(machine.zmm_u32(1), expected);
    assert_eq!(machine.mxcsr(), KNC_MXCSR | IE | ZE);

    let (machine, _) = run_estimate(
        Code::MVEX_Vlog2ps_zmm_k1_zmmmt,
        "KNC_VLOG2PS",
        source,
        0xFFFF,
        true,
    );
    assert_eq!(machine.zmm_u32(1), expected);
    assert_eq!(machine.mxcsr(), KNC_MXCSR, "{{sae}} suppresses every flag");
}

/// VEXP223PS (Table 6.10): 8.24 fixed-point input; MIN_INT -> +0, MAX_INT ->
/// +inf (#O), integral n -> 2^n exactly (flushed below 2^-126), else the
/// estimate; disabled elements merge.
#[test]
fn vexp223ps_special_values_estimate_and_merge() {
    let fixed = |n: i32| (n << 24) as u32;
    let source = [
        0,
        fixed(3),
        fixed(-3),
        INT_MIN,
        INT_MAX,
        fixed(-127),
        fixed(-126),
        fixed(127),
        0x0080_0000, // 0.5
        fixed(1) | 1,
        INT_MAX, // disabled
        fixed(10),
        fixed(-1),
        0xFFFF_FFFF, // -2^-24
        fixed(64),
        fixed(-64),
    ];
    let (machine, calls) = run_estimate(
        Code::MVEX_Vexp223ps_zmm_k1_zmmmt,
        "KNC_VEXP223PS",
        source,
        0xFBFF,
        false,
    );
    assert_eq!(calls, ["x86.knc.vexp223ps"]);
    assert_eq!(
        machine.zmm_u32(1),
        [
            1.0f32.to_bits(),
            8.0f32.to_bits(),
            0.125f32.to_bits(),
            0,
            POS_INF32,
            0,
            0x0080_0000,
            0x7F00_0000,
            MARKER + 8,
            MARKER + 9,
            0xDEAD_BEEF,
            1024.0f32.to_bits(),
            0.5f32.to_bits(),
            MARKER + 13,
            0x5F80_0000,
            0x1F80_0000,
        ]
    );
    assert_eq!(machine.mxcsr(), KNC_MXCSR | OE);
}

/// "Flush Tiny Results To Zero: YES": a tiny estimate becomes a zero of its
/// sign, without any flag.
#[test]
fn estimates_flush_tiny_results() {
    for (code, row) in [
        (Code::MVEX_Vrcp23ps_zmm_k1_zmmmt, "KNC_VRCP23PS"),
        (Code::MVEX_Vexp223ps_zmm_k1_zmmmt, "KNC_VEXP223PS"),
    ] {
        let mut machine = machine(KNC_MXCSR);
        install_estimate(&mut machine, 0x8000_0123, true); // negative denormal estimate
        machine.set_zmm_u32(2, [0x7E80_0001; 16]); // ordinary (non-integral, not a power of two)
        run(&mut machine, &Op::new(code), row);
        assert_eq!(machine.zmm_u32(1), [0x8000_0000; 16], "{row}");
        assert_eq!(machine.mxcsr(), KNC_MXCSR, "{row}");
    }
}

/// VCVTFXPNT(U)DQ2PS register forms with `MVEX.EH = 1` round by `SSS[1:0]`
/// (KNC ISA pp. 157, 177), which iced does not decode; the adapter recovers it
/// from the bytes. iced's encoder cannot emit it either, so the bytes are
/// patched: P2 (byte 3 after `62`) bits 6:4 are SSS, bit 7 is EH.
#[test]
fn fxpnt_dq2ps_static_rounding_comes_from_the_encoded_sss() {
    // 2^24 + 1 is a tie: rn (to even), rd and rz give 2^24, ru gives 2^24 + 2.
    let source = 16_777_217u32;
    for (code, row) in [
        (
            Code::MVEX_Vcvtfxpntdq2ps_zmm_k1_zmmmt_imm8,
            "KNC_VCVTFXPNTDQ2PS",
        ),
        (
            Code::MVEX_Vcvtfxpntudq2ps_zmm_k1_zmmmt_imm8,
            "KNC_VCVTFXPNTUDQ2PS",
        ),
    ] {
        let mut base = Instruction::with3(code, Register::ZMM1, Register::ZMM2, 0).unwrap();
        base.set_mvex_reg_mem_conv(MvexRegMemConv::RegSwizzleNone);
        let plain = encode(&base);
        assert_eq!(plain[0], 0x62);
        assert_eq!(plain[3] & 0xF0, 0, "{row}: EH = 0, SSS = 000");
        for (sss, mxcsr, expected, flags) in [
            // EH = 0: MXCSR.RC (up) rounds.
            (None, KNC_MXCSR | RC_UP, 16_777_218.0f32, PE),
            // EH = 1 {rd}: overrides MXCSR.RC = up.
            (Some(0b001), KNC_MXCSR | RC_UP, 16_777_216.0, PE),
            // EH = 1 {ru}: overrides MXCSR.RC = nearest.
            (Some(0b010), KNC_MXCSR, 16_777_218.0, PE),
            // EH = 1 {rz-sae}: rounds toward zero, reports nothing.
            (Some(0b111), KNC_MXCSR | RC_UP, 16_777_216.0, 0),
        ] {
            let mut bytes = plain.clone();
            if let Some(sss) = sss {
                bytes[3] |= 0x80 | (sss << 4);
            }
            let mut machine = machine(mxcsr);
            machine.set_zmm_u32(2, [source; 16]);
            assert_eq!(machine.run_ok(&bytes), row);
            assert_eq!(
                machine.zmm_u32(1),
                [expected.to_bits(); 16],
                "{row} sss {sss:?}"
            );
            assert_eq!(machine.mxcsr(), mxcsr | flags, "{row} sss {sss:?}");
        }
    }
}
