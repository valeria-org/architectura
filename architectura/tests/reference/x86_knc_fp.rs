//! Concrete execution of the Knights Corner MVEX floating-point routes
//! (`archsem-x86/semantics/knc_fp.asem`): arithmetic, fused multiply-add, blend and
//! compare, including static rounding, `{sae}`, write-mask-gated MXCSR status
//! and the `{float16}` up-conversion.
//!
//! FP requests are answered by an oracle of this file installed on the shared
//! KNC machine, built on `architectura::reference::softfloat::fused_multiply_add` (single
//! rounding, x86 MXCSR RC/DAZ/FZ, first-NaN-in-operand-order propagation).

#[path = "support/knc.rs"]
mod knc;

use architectura::reference::softfloat::{
    fused_multiply_add, FloatFormat, FmaSigns, FpControl, NanPropagation, Rounding, SubnormalPolicy,
};
use architectura::reference::FloatingPointRequest;
use architectura_core::{FpCmp, FpExceptionFlags, FpOp, ImmExprRef, MicroOpRef, RoundMode};
use iced_x86::{Code, Instruction, MemoryOperand, MvexRegMemConv, Register, RoundingControl};
use knc::{encode, Machine, KNC_MXCSR};

const IE: u32 = 1 << 0;
const DE: u32 = 1 << 1;
const PE: u32 = 1 << 5;
const UE: u32 = 1 << 4;
const MXCSR_FLAGS: u32 = 0x3F;
const RC_ZERO: u32 = 3 << 13;

// ── FP oracle ────────────────────────────────────────────────────────────

fn control(round: RoundMode, mxcsr: u32) -> Option<FpControl> {
    let round = match round {
        RoundMode::Dynamic => match (mxcsr >> 13) & 3 {
            0 => Rounding::NearestEven,
            1 => Rounding::TowardNegative,
            2 => Rounding::TowardPositive,
            _ => Rounding::TowardZero,
        },
        RoundMode::Nearest => Rounding::NearestEven,
        RoundMode::Down => Rounding::TowardNegative,
        RoundMode::Up => Rounding::TowardPositive,
        RoundMode::Zero => Rounding::TowardZero,
        _ => return None,
    };
    Some(FpControl {
        round,
        subnormal: SubnormalPolicy {
            flush_inputs: mxcsr & (1 << 6) != 0,
            flush_outputs: mxcsr & (1 << 15) != 0,
        },
        nan: NanPropagation::IN_ORDER,
    })
}

fn format_of(bits: u16) -> Option<FloatFormat> {
    match bits {
        32 => Some(FloatFormat::BINARY32),
        64 => Some(FloatFormat::BINARY64),
        _ => None,
    }
}

fn is_nan(bits: u16, x: u64) -> bool {
    match bits {
        32 => f32::from_bits(x as u32).is_nan(),
        _ => f64::from_bits(x).is_nan(),
    }
}

fn is_snan(bits: u16, x: u64) -> bool {
    let quiet = if bits == 32 { 1u64 << 22 } else { 1u64 << 51 };
    is_nan(bits, x) && x & quiet == 0
}

fn is_subnormal(bits: u16, x: u64) -> bool {
    match bits {
        32 => f32::from_bits(x as u32).is_subnormal(),
        _ => f64::from_bits(x).is_subnormal(),
    }
}

fn to_f64(bits: u16, x: u64) -> f64 {
    match bits {
        32 => f64::from(f32::from_bits(x as u32)),
        _ => f64::from_bits(x),
    }
}

fn one(bits: u16) -> u64 {
    if bits == 32 {
        u64::from(1.0f32.to_bits())
    } else {
        1.0f64.to_bits()
    }
}

/// An independent IEEE oracle for the requests these routes make: add, sub,
/// mul and FMA through `softfloat::fused_multiply_add` (one rounding, MXCSR
/// RC/DAZ/FZ), x86 quiet compares, exact int -> float32.
fn oracle(request: &FloatingPointRequest, mxcsr: u32) -> Option<(u64, u32)> {
    match request {
        FloatingPointRequest::Binary {
            op,
            left,
            right,
            bits,
            round,
        } => {
            let format = format_of(*bits)?;
            let control = control(*round, mxcsr)?;
            let (a, b) = (left.low_u64(), right.low_u64());
            let (value, flags) = match op {
                FpOp::Add => fused_multiply_add(format, a, one(*bits), b, FmaSigns::ADD, control),
                FpOp::Sub => {
                    fused_multiply_add(format, a, one(*bits), b, FmaSigns::SUBTRACT, control)
                }
                // A zero addend carrying the product's sign leaves every
                // product, including an exact zero, unchanged.
                FpOp::Mul => {
                    let zero = (a ^ b) & (1u64 << (*bits - 1));
                    fused_multiply_add(format, a, b, zero, FmaSigns::ADD, control)
                }
                _ => return None,
            };
            Some((value, flags.bits()))
        }
        FloatingPointRequest::FusedMultiplyAdd {
            left,
            right,
            addend,
            bits,
            round,
        } => {
            let (value, flags) = fused_multiply_add(
                format_of(*bits)?,
                left.low_u64(),
                right.low_u64(),
                addend.low_u64(),
                FmaSigns::ADD,
                control(*round, mxcsr)?,
            );
            Some((value, flags.bits()))
        }
        FloatingPointRequest::Compare {
            predicate,
            left,
            right,
            bits,
        } => {
            let daz = mxcsr & (1 << 6) != 0;
            let (a, b) = (left.low_u64(), right.low_u64());
            let mut flags = 0;
            if is_snan(*bits, a) || is_snan(*bits, b) {
                flags |= FpExceptionFlags::INVALID.bits();
            }
            if !daz && (is_subnormal(*bits, a) || is_subnormal(*bits, b)) {
                flags |= FpExceptionFlags::SUBNORMAL_INPUT.bits();
            }
            let value = |x: u64| {
                if daz && is_subnormal(*bits, x) {
                    0.0
                } else {
                    to_f64(*bits, x)
                }
            };
            let (x, y) = (value(a), value(b));
            let unordered = x.is_nan() || y.is_nan();
            let result = match predicate {
                FpCmp::Oeq => !unordered && x == y,
                FpCmp::Olt => !unordered && x < y,
                FpCmp::Ole => !unordered && x <= y,
                FpCmp::Uno => unordered,
                FpCmp::Une => unordered || x != y,
                FpCmp::Ord => !unordered,
                _ => return None,
            };
            Some((u64::from(result), flags))
        }
        FloatingPointRequest::FromInteger {
            value,
            to_bits: 32,
            signed,
            ..
        } => {
            let raw = value.low_u64();
            let real = if *signed {
                f64::from(raw as u32 as i32)
            } else {
                f64::from(raw as u32)
            };
            let single = real as f32;
            assert_eq!(f64::from(single), real, "exact integer conversion");
            Some((u64::from(single.to_bits()), 0))
        }
        _ => None,
    }
}

fn new_machine() -> Machine {
    let mut machine = Machine::new();
    machine.set_fp_oracle(oracle);
    machine
}

/// Run one KNC instruction; returns the row mnemonic and whether it completed.
fn run(machine: &mut Machine, bytes: &[u8]) -> (&'static str, bool) {
    let (mnemonic, outcome) = machine.run(bytes);
    (mnemonic, matches!(outcome, knc::Outcome::Completed))
}

fn run_ok(machine: &mut Machine, bytes: &[u8]) -> &'static str {
    machine.run_ok(bytes)
}

// ── instruction builders ─────────────────────────────────────────────────

#[derive(Clone, Copy)]
enum Src {
    Reg,
    Mem,
}

struct Op {
    code: Code,
    src: Src,
    mask: Register,
    conv: Option<MvexRegMemConv>,
    round: Option<(RoundingControl, bool)>,
}

impl Op {
    fn new(code: Code) -> Self {
        Self {
            code,
            src: Src::Reg,
            mask: Register::None,
            conv: None,
            round: None,
        }
    }
    fn mem(mut self) -> Self {
        self.src = Src::Mem;
        self
    }
    fn mask(mut self, k: Register) -> Self {
        self.mask = k;
        self
    }
    fn conv(mut self, conv: MvexRegMemConv) -> Self {
        self.conv = Some(conv);
        self
    }
    fn round(mut self, rc: RoundingControl, sae: bool) -> Self {
        self.round = Some((rc, sae));
        self
    }
    /// `zmm1 {k}, zmm2, zmm3 | [rax]`.
    fn bytes(&self) -> Vec<u8> {
        let mut instruction = match self.src {
            Src::Reg => {
                Instruction::with3(self.code, Register::ZMM1, Register::ZMM2, Register::ZMM3)
            }
            Src::Mem => Instruction::with3(
                self.code,
                Register::ZMM1,
                Register::ZMM2,
                MemoryOperand::with_base(Register::RAX),
            ),
        }
        .unwrap();
        self.decorate(&mut instruction);
        encode(&instruction)
    }
    /// `k2 {k}, zmm1, zmm3 | [rax], imm8`.
    fn compare_bytes(&self, imm: u32) -> Vec<u8> {
        let mut instruction = match self.src {
            Src::Reg => {
                Instruction::with4(self.code, Register::K2, Register::ZMM1, Register::ZMM3, imm)
            }
            Src::Mem => Instruction::with4(
                self.code,
                Register::K2,
                Register::ZMM1,
                MemoryOperand::with_base(Register::RAX),
                imm,
            ),
        }
        .unwrap();
        self.decorate(&mut instruction);
        encode(&instruction)
    }
    fn decorate(&self, instruction: &mut Instruction) {
        instruction.set_op_mask(self.mask);
        if let Some(conv) = self.conv {
            instruction.set_mvex_reg_mem_conv(conv);
        } else if matches!(self.src, Src::Reg) && self.round.is_none() {
            // With no swizzle iced emits `MVEX.EH = 1` with SSS = 000, the
            // `{rn}` static-rounding form; the plain `{dcba}` source is EH = 0.
            instruction.set_mvex_reg_mem_conv(MvexRegMemConv::RegSwizzleNone);
        }
        if let Some((rc, sae)) = self.round {
            instruction.set_rounding_control(rc);
            instruction.set_suppress_all_exceptions(sae);
        }
    }
}

fn f32s(values: [f32; 16]) -> [u32; 16] {
    values.map(f32::to_bits)
}

fn splat(value: f32) -> [u32; 16] {
    [value.to_bits(); 16]
}

fn f64s(values: [f64; 8]) -> [u64; 8] {
    values.map(f64::to_bits)
}

const SNAN32: u32 = 0x7F80_0001;
const QNAN32: u32 = 0x7FC0_0000;

// ── arithmetic ───────────────────────────────────────────────────────────

/// Disabled elements merge and raise nothing even with sNaN operands (KNC
/// ISA §2.1.2); enabled elements compute and fold their status.
#[test]
fn vaddps_masked_lanes_merge_and_raise_nothing() {
    let mut machine = new_machine();
    machine.set_zmm_u32(1, splat(-7.0));
    let mut lhs = splat(1.5);
    lhs[1] = SNAN32;
    lhs[3] = SNAN32;
    machine.set_zmm_u32(2, lhs);
    machine.set_zmm_u32(3, splat(2.25));
    machine.set_k(4, 0xFFF5); // lanes 1 and 3 disabled
    let mnemonic = run_ok(
        &mut machine,
        &Op::new(Code::MVEX_Vaddps_zmm_k1_zmm_zmmmt)
            .mask(Register::K4)
            .bytes(),
    );
    assert_eq!(mnemonic, "KNC_VADDPS");
    let expected: [u32; 16] = std::array::from_fn(|lane| {
        if lane == 1 || lane == 3 {
            (-7.0f32).to_bits()
        } else {
            3.75f32.to_bits()
        }
    });
    assert_eq!(machine.zmm_u32(1), expected);
    assert_eq!(
        machine.mxcsr(),
        KNC_MXCSR,
        "no flag from a disabled sNaN lane"
    );

    // Enabling lane 3 raises Invalid and yields the quieted sNaN.
    machine.set_k(4, 0xFFFD);
    run_ok(
        &mut machine,
        &Op::new(Code::MVEX_Vaddps_zmm_k1_zmm_zmmmt)
            .mask(Register::K4)
            .bytes(),
    );
    assert_eq!(machine.zmm_u32(1)[3], SNAN32 | 0x0040_0000);
    assert_eq!(machine.mxcsr(), KNC_MXCSR | IE);
}

/// `{rz}` overrides MXCSR.RC and still raises Precision; MXCSR.RC rounds the
/// memory form; `{rn-sae}` rounds without touching MXCSR.
#[test]
fn vaddps_static_rounding_versus_mxcsr_and_sae() {
    let one = 1.0f32;
    let small = 3.0 * 2f32.powi(-25); // 0.75 ulp of 1.0
    let up = f32::from_bits(one.to_bits() + 1);
    let setup = |machine: &mut Machine| {
        machine.set_zmm_u32(2, splat(one));
        machine.set_zmm_u32(3, splat(small));
    };

    let mut machine = new_machine();
    setup(&mut machine);
    run_ok(
        &mut machine,
        &Op::new(Code::MVEX_Vaddps_zmm_k1_zmm_zmmmt).bytes(),
    );
    assert_eq!(machine.zmm_u32(1), splat(up), "MXCSR round-to-nearest");
    assert_eq!(machine.mxcsr(), KNC_MXCSR | PE);

    let mut machine = new_machine();
    setup(&mut machine);
    run_ok(
        &mut machine,
        &Op::new(Code::MVEX_Vaddps_zmm_k1_zmm_zmmmt)
            .round(RoundingControl::RoundTowardZero, false)
            .bytes(),
    );
    assert_eq!(machine.zmm_u32(1), splat(one), "{{rz}} overrides MXCSR.RC");
    assert_eq!(
        machine.mxcsr(),
        KNC_MXCSR | PE,
        "{{rz}} without SAE still flags"
    );

    let mut machine = new_machine();
    setup(&mut machine);
    machine.set_mxcsr(KNC_MXCSR | RC_ZERO);
    run_ok(
        &mut machine,
        &Op::new(Code::MVEX_Vaddps_zmm_k1_zmm_zmmmt)
            .round(RoundingControl::RoundToNearest, true)
            .bytes(),
    );
    assert_eq!(
        machine.zmm_u32(1),
        splat(up),
        "{{rn-sae}} rounds to nearest"
    );
    assert_eq!(
        machine.mxcsr(),
        KNC_MXCSR | RC_ZERO,
        "{{rn-sae}} folds nothing"
    );

    // Memory source: MXCSR.RC = RZ applies.
    let mut machine = new_machine();
    machine.set_zmm_u32(2, splat(one));
    machine.set_gpr(0, 0x8000);
    machine.write_memory(0x8000, &small.to_le_bytes());
    machine.set_mxcsr(KNC_MXCSR | RC_ZERO);
    run_ok(
        &mut machine,
        &Op::new(Code::MVEX_Vaddps_zmm_k1_zmm_zmmmt)
            .mem()
            .conv(MvexRegMemConv::MemConvBroadcast1)
            .bytes(),
    );
    assert_eq!(machine.zmm_u32(1), splat(one));
    assert_eq!(machine.mxcsr(), KNC_MXCSR | RC_ZERO | PE);

    // Register source, EH = 0: MXCSR.RC = RZ rounds; the same register form
    // with EH = 1 SSS = 000 is `{rn}` and ignores MXCSR.RC.
    let mut machine = new_machine();
    setup(&mut machine);
    machine.set_mxcsr(KNC_MXCSR | RC_ZERO);
    let plain = Op::new(Code::MVEX_Vaddps_zmm_k1_zmm_zmmmt).bytes();
    assert_eq!(plain[3] & 0x80, 0, "the default register form is EH = 0");
    run_ok(&mut machine, &plain);
    assert_eq!(
        machine.zmm_u32(1),
        splat(one),
        "EH = 0 register form rounds by MXCSR.RC"
    );
    assert_eq!(machine.mxcsr(), KNC_MXCSR | RC_ZERO | PE);

    let mut machine = new_machine();
    setup(&mut machine);
    machine.set_mxcsr(KNC_MXCSR | RC_ZERO);
    let rn = Op::new(Code::MVEX_Vaddps_zmm_k1_zmm_zmmmt)
        .round(RoundingControl::RoundToNearest, false)
        .bytes();
    assert_eq!(rn[3] & 0xF0, 0x80, "{{rn}} is EH = 1, SSS = 000");
    run_ok(&mut machine, &rn);
    assert_eq!(
        machine.zmm_u32(1),
        splat(up),
        "{{rn}} overrides MXCSR.RC = RZ"
    );
    assert_eq!(
        machine.mxcsr(),
        KNC_MXCSR | RC_ZERO | PE,
        "{{rn}} without SAE flags"
    );
}

/// The `{float16}` up-conversion (Table C.2: Invalid on an sNaN only) is one
/// status-bound `fp_convert` binary16 -> binary32 per element inside the
/// `{float16}` arm of every Sf32 route, and no other arm converts. Checked on
/// the lifted programs: the reference interpreter cannot execute a
/// rounding-free `fp_convert` status yet (it reaches archsem-ref as the
/// default `fp.convert` opaque intrinsic, whose input width is unknown).
#[test]
fn float16_conversion_is_status_bound_per_element() {
    fn walk(ops: &[MicroOpRef<'_>], in_float16: bool, inside: &mut usize, outside: &mut usize) {
        for op in ops {
            match op {
                MicroOpRef::StaticIf { pred, then, els } => {
                    let float16 = format!("{pred:?}").contains("Float16");
                    walk(then, in_float16 || float16, inside, outside);
                    walk(els, in_float16, inside, outside);
                }
                MicroOpRef::Unroll { body, .. } => walk(body, in_float16, inside, outside),
                MicroOpRef::FpConvert {
                    status, from, to, ..
                } => {
                    assert!(status.is_some(), "float16 conversion binds its status");
                    assert!(
                        matches!(from, ImmExprRef::Lit(16)) && matches!(to, ImmExprRef::Lit(32))
                    );
                    if in_float16 {
                        *inside += 1;
                    } else {
                        *outside += 1;
                    }
                }
                _ => {}
            }
        }
    }
    for mnemonic in [
        "KNC_VADDPS",
        "KNC_VADDNPS",
        "KNC_VSUBRPS",
        "KNC_VMULPS",
        "KNC_VADDSETSPS",
        "KNC_VFMADD132PS",
        "KNC_VFNMSUB231PS",
        "KNC_VBLENDMPS",
        "KNC_VCMPPS",
    ] {
        let program = architectura::x86::programs::program_for(mnemonic).expect("KNC program");
        let (mut inside, mut outside) = (0, 0);
        walk(program.ops, false, &mut inside, &mut outside);
        assert_eq!((inside, outside), (16, 0), "{mnemonic}");
    }
    for mnemonic in [
        "KNC_VADDPD",
        "KNC_VFMADD233PS",
        "KNC_VBLENDMPD",
        "KNC_VCMPPD",
    ] {
        let program = architectura::x86::programs::program_for(mnemonic).expect("KNC program");
        let (mut inside, mut outside) = (0, 0);
        walk(program.ops, false, &mut inside, &mut outside);
        assert_eq!((inside, outside), (0, 0), "{mnemonic} has no conversion");
    }
}

/// Integer up-conversions are exact and raise nothing.
#[test]
fn integer_up_conversions_are_exact() {
    // {uint16} and {sint16} convert exactly and silently.
    let ints: [u16; 16] =
        std::array::from_fn(|lane| (lane as u16).wrapping_mul(4099).wrapping_add(0x8001));
    let bytes: Vec<u8> = ints.iter().flat_map(|v| v.to_le_bytes()).collect();
    for (conv, element) in [
        (
            MvexRegMemConv::MemConvUint16,
            Box::new(|v: u16| f32::from(v)) as Box<dyn Fn(u16) -> f32>,
        ),
        (
            MvexRegMemConv::MemConvSint16,
            Box::new(|v: u16| f32::from(v as i16)),
        ),
    ] {
        let mut machine = new_machine();
        machine.set_gpr(0, 0x8000);
        machine.write_memory(0x8000, &bytes);
        machine.set_zmm_u32(2, splat(0.5));
        run_ok(
            &mut machine,
            &Op::new(Code::MVEX_Vaddps_zmm_k1_zmm_zmmmt)
                .mem()
                .conv(conv)
                .bytes(),
        );
        let expected: [u32; 16] = std::array::from_fn(|lane| (element(ints[lane]) + 0.5).to_bits());
        assert_eq!(machine.zmm_u32(1), expected, "{conv:?}");
        assert_eq!(machine.mxcsr(), KNC_MXCSR);
    }
}

/// `{sint8}` is reserved for Sf32 load-op forms (KNC ISA Table 2.4): #UD.
#[test]
fn sint8_load_op_conversion_is_reserved() {
    let mut machine = new_machine();
    machine.set_gpr(0, 0x8000);
    machine.write_memory(0x8000, &[0; 64]);
    machine.set_zmm_u32(1, splat(9.0));
    let (_, completed) = run(
        &mut machine,
        &Op::new(Code::MVEX_Vaddps_zmm_k1_zmm_zmmmt)
            .mem()
            .conv(MvexRegMemConv::MemConvSint8)
            .bytes(),
    );
    assert!(!completed);
    assert_eq!(machine.zmm_u32(1), splat(9.0));
}

/// VADDN: (-a) + (-b) rounded once; exact-zero signs follow KNC ISA Table 6.2,
/// and a NaN result is the quieted source NaN, not its negation.
#[test]
fn vaddnps_zero_signs_and_nan_source() {
    let cases = [
        (0.0f32, 0.0f32, -0.0f32, -0.0f32),
        (0.0, -0.0, 0.0, -0.0),
        (-0.0, 0.0, 0.0, -0.0),
        (-0.0, -0.0, 0.0, 0.0),
        (1.5, -1.5, 0.0, -0.0),
        (1.0, 2.0, -3.0, -3.0),
    ];
    for (round, rd) in [(None, false), (Some(RoundingControl::RoundDown), true)] {
        let mut machine = new_machine();
        let mut a = [0u32; 16];
        let mut b = [0u32; 16];
        for (lane, (x, y, _, _)) in cases.iter().enumerate() {
            a[lane] = x.to_bits();
            b[lane] = y.to_bits();
        }
        a[8] = SNAN32 | 0x8000_0000;
        b[9] = QNAN32;
        machine.set_zmm_u32(2, a);
        machine.set_zmm_u32(3, b);
        let mut op = Op::new(Code::MVEX_Vaddnps_zmm_k1_zmm_zmmmt);
        if let Some(rc) = round {
            op = op.round(rc, false);
        }
        assert_eq!(run_ok(&mut machine, &op.bytes()), "KNC_VADDNPS");
        let result = machine.zmm_u32(1);
        for (lane, (_, _, nearest, down)) in cases.iter().enumerate() {
            let expected = if rd { down } else { nearest };
            assert_eq!(result[lane], expected.to_bits(), "lane {lane} rd={rd}");
        }
        assert_eq!(
            result[8],
            SNAN32 | 0x8040_0000,
            "source sNaN quieted, sign kept"
        );
        assert_eq!(result[9], QNAN32, "source qNaN, sign kept");
        assert_eq!(machine.mxcsr() & IE, IE);
    }
}

/// VSUBR: zmm1 <- Sf(zmm3) - zmm2; VSUB and VMUL on float64 with {4to8}.
#[test]
fn vsubr_vsub_vmul_operand_order() {
    let mut machine = new_machine();
    machine.set_zmm_u32(2, splat(10.0));
    machine.set_zmm_u32(3, splat(4.0));
    run_ok(
        &mut machine,
        &Op::new(Code::MVEX_Vsubrps_zmm_k1_zmm_zmmmt).bytes(),
    );
    assert_eq!(machine.zmm_u32(1), splat(-6.0));
    run_ok(
        &mut machine,
        &Op::new(Code::MVEX_Vsubps_zmm_k1_zmm_zmmmt).bytes(),
    );
    assert_eq!(machine.zmm_u32(1), splat(6.0));

    let mut machine = new_machine();
    machine.set_gpr(0, 0x8000);
    let block: Vec<u8> = [1.0f64, -2.0, 0.5, 3.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    machine.write_memory(0x8000, &block);
    machine.set_zmm_u64(2, f64s([3.0, 3.0, 3.0, 3.0, 5.0, 5.0, 5.0, 5.0]));
    machine.set_zmm_u64(1, f64s([9.0; 8]));
    machine.set_k(5, 0x7F);
    run_ok(
        &mut machine,
        &Op::new(Code::MVEX_Vmulpd_zmm_k1_zmm_zmmmt)
            .mem()
            .conv(MvexRegMemConv::MemConvBroadcast4)
            .mask(Register::K5)
            .bytes(),
    );
    assert_eq!(
        machine.zmm_u64(1),
        f64s([3.0, -6.0, 1.5, 9.0, 5.0, -10.0, 2.5, 9.0])
    );
}

/// VADDPD swizzles 64-bit elements within 256-bit blocks.
#[test]
fn vaddpd_register_swizzle_cdab() {
    let mut machine = new_machine();
    machine.set_zmm_u64(2, f64s([0.0; 8]));
    machine.set_zmm_u64(3, f64s([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]));
    run_ok(
        &mut machine,
        &Op::new(Code::MVEX_Vaddpd_zmm_k1_zmm_zmmmt)
            .conv(MvexRegMemConv::RegSwizzleCdab)
            .bytes(),
    );
    assert_eq!(
        machine.zmm_u64(1),
        f64s([1.0, 0.0, 3.0, 2.0, 5.0, 4.0, 7.0, 6.0])
    );
}

/// VADDSETSPS writes the sum and the sum's sign bits into k1 for enabled
/// elements; disabled bits stay 0; k0 is #UD.
#[test]
fn vaddsetsps_sets_sign_mask() {
    let mut machine = new_machine();
    machine.set_zmm_u32(1, splat(42.0));
    machine.set_zmm_u32(2, f32s(std::array::from_fn(|lane| lane as f32 - 8.0)));
    machine.set_zmm_u32(
        3,
        f32s(std::array::from_fn(
            |lane| if lane == 8 { -0.0 } else { 0.5 },
        )),
    );
    machine.set_k(3, 0xF0F0 | (1 << 8));
    let op = Op::new(Code::MVEX_Vaddsetsps_zmm_k1_zmm_zmmmt).mask(Register::K3);
    assert_eq!(run_ok(&mut machine, &op.bytes()), "KNC_VADDSETSPS");
    // Lanes 4..7 are negative sums (-3.5..-0.5), lane 8 is 0 + -0 = +0.
    assert_eq!(machine.k(3), 0x00F0);
    let result = machine.zmm_u32(1);
    assert_eq!(f32::from_bits(result[4]), -3.5);
    assert_eq!(result[8], 0.0f32.to_bits());
    assert_eq!(f32::from_bits(result[0]), 42.0);
}

#[test]
fn vaddsetsps_round_down_zero_sign_and_k0_ud() {
    let mut machine = new_machine();
    machine.set_zmm_u32(2, splat(1.0));
    machine.set_zmm_u32(3, splat(-1.0));
    machine.set_k(3, 0x0101);
    run_ok(
        &mut machine,
        &Op::new(Code::MVEX_Vaddsetsps_zmm_k1_zmm_zmmmt)
            .mask(Register::K3)
            .round(RoundingControl::RoundDown, false)
            .bytes(),
    );
    assert_eq!(machine.zmm_u32(1)[0], (-0.0f32).to_bits());
    assert_eq!(machine.k(3), 0x0101, "-0 has its sign bit set");

    // iced refuses to encode VADDSETSPS without a write mask; clearing
    // MVEX.kkk by hand gives the k0 form, which must not complete (#UD).
    let mut bytes = Op::new(Code::MVEX_Vaddsetsps_zmm_k1_zmm_zmmmt)
        .mask(Register::K3)
        .bytes();
    bytes[3] &= !7;
    let mut decoder = iced_x86::Decoder::with_ip(64, &bytes, 0x1000, iced_x86::DecoderOptions::KNC);
    if decoder.decode().code() != Code::INVALID {
        let mut machine = new_machine();
        machine.set_zmm_u32(1, splat(7.0));
        let (_, completed) = run(&mut machine, &bytes);
        assert!(!completed, "k0 write mask is #UD");
        assert_eq!(machine.zmm_u32(1), splat(7.0));
    }
}

// ── fused multiply-add ───────────────────────────────────────────────────

/// One rounding: (1 + 2^-12)^2 - (1 + 2^-11) is exactly 2^-24 fused, 0 if the
/// product were rounded first.
#[test]
fn vfmadd_is_single_rounding() {
    let a = 1.0 + 2f32.powi(-12);
    let c = -(1.0 + 2f32.powi(-11));
    let mut machine = new_machine();
    // 231: zmm2 * zmm3 + zmm1.
    machine.set_zmm_u32(2, splat(a));
    machine.set_zmm_u32(3, splat(a));
    machine.set_zmm_u32(1, splat(c));
    let bytes = Op::new(Code::MVEX_Vfmadd231ps_zmm_k1_zmm_zmmmt).bytes();
    assert_eq!(run_ok(&mut machine, &bytes), "KNC_VFMADD231PS");
    assert_eq!(machine.zmm_u32(1), splat(2f32.powi(-24)));
    assert_eq!(machine.mxcsr(), KNC_MXCSR, "exact");
}

/// Operand roles of 132/213/231 and the sign placement of VFMSUB/VFNMADD/
/// VFNMSUB, including an exact-zero result under round-down.
#[test]
fn fma_forms_operand_roles_and_signs() {
    // zmm1 = 2, zmm2 = 3, zmm3 = 5.
    let cases: [(Code, f32); 8] = [
        (Code::MVEX_Vfmadd132ps_zmm_k1_zmm_zmmmt, 2.0 * 5.0 + 3.0),
        (Code::MVEX_Vfmadd213ps_zmm_k1_zmm_zmmmt, 3.0 * 2.0 + 5.0),
        (Code::MVEX_Vfmadd231ps_zmm_k1_zmm_zmmmt, 3.0 * 5.0 + 2.0),
        (Code::MVEX_Vfmsub132ps_zmm_k1_zmm_zmmmt, 2.0 * 5.0 - 3.0),
        (Code::MVEX_Vfmsub213ps_zmm_k1_zmm_zmmmt, 3.0 * 2.0 - 5.0),
        (Code::MVEX_Vfnmadd231ps_zmm_k1_zmm_zmmmt, -(3.0 * 5.0) + 2.0),
        (Code::MVEX_Vfnmsub132ps_zmm_k1_zmm_zmmmt, -(2.0 * 5.0) - 3.0),
        (Code::MVEX_Vfnmsub213ps_zmm_k1_zmm_zmmmt, -(3.0 * 2.0) - 5.0),
    ];
    for (code, expected) in cases {
        let mut machine = new_machine();
        machine.set_zmm_u32(1, splat(2.0));
        machine.set_zmm_u32(2, splat(3.0));
        machine.set_zmm_u32(3, splat(5.0));
        run_ok(&mut machine, &Op::new(code).bytes());
        assert_eq!(machine.zmm_u32(1), splat(expected), "{code:?}");
    }

    // -(a*b) + c with a*b == c exactly: +0 in RN, -0 in RD (§4.6.1.3).
    for (round, expected) in [(None, 0.0f32), (Some(RoundingControl::RoundDown), -0.0)] {
        let mut machine = new_machine();
        machine.set_zmm_u32(1, splat(6.0)); // 231 addend
        machine.set_zmm_u32(2, splat(2.0));
        machine.set_zmm_u32(3, splat(3.0));
        let mut op = Op::new(Code::MVEX_Vfnmadd231ps_zmm_k1_zmm_zmmmt);
        if let Some(rc) = round {
            op = op.round(rc, false);
        }
        run_ok(&mut machine, &op.bytes());
        assert_eq!(machine.zmm_u32(1), splat(expected), "{round:?}");
    }

    // VFNMSUB231PD: -(zmm2 * zmm3) - zmm1, and -(+0 * +0) - (+0) = -0.
    let mut machine = new_machine();
    machine.set_zmm_u64(1, f64s([1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]));
    machine.set_zmm_u64(2, f64s([2.0, 0.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]));
    machine.set_zmm_u64(3, f64s([4.0, 0.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0]));
    assert_eq!(
        run_ok(
            &mut machine,
            &Op::new(Code::MVEX_Vfnmsub231pd_zmm_k1_zmm_zmmmt).bytes()
        ),
        "KNC_VFNMSUB231PD"
    );
    assert_eq!(
        machine.zmm_u64(1),
        f64s([-9.0, -0.0, -9.0, -9.0, -9.0, -9.0, -9.0, -9.0])
    );
}

/// NaN results follow KNC ISA Table 4.4: the first NaN among multiplicand,
/// multiplier, addend in page order, quieted, never negated.
#[test]
fn fma_nan_source_order_and_sign() {
    // VFNMADD132PS: -(zmm1 * zmm3) + zmm2.
    let negative_snan = SNAN32 | 0x8000_0000;
    let mut machine = new_machine();
    let mut z1 = splat(1.0);
    let mut z2 = splat(1.0);
    let mut z3 = splat(1.0);
    z1[0] = negative_snan; // multiplicand only
    z2[1] = QNAN32 | 5; // addend only
    z3[1] = QNAN32 | 9; // multiplier wins over addend
    z2[2] = QNAN32 | 7; // addend only
    machine.set_zmm_u32(1, z1);
    machine.set_zmm_u32(2, z2);
    machine.set_zmm_u32(3, z3);
    run_ok(
        &mut machine,
        &Op::new(Code::MVEX_Vfnmadd132ps_zmm_k1_zmm_zmmmt).bytes(),
    );
    let result = machine.zmm_u32(1);
    assert_eq!(result[0], negative_snan | 0x0040_0000);
    assert_eq!(result[1], QNAN32 | 9);
    assert_eq!(result[2], QNAN32 | 7);
    assert_eq!(f32::from_bits(result[3]), 0.0);
    assert_eq!(machine.mxcsr(), KNC_MXCSR | IE);

    // Invalid on non-NaN operands gives QNaN Indefinite: inf * 0 (§4.6.1.2).
    let mut machine = new_machine();
    machine.set_zmm_u32(1, splat(f32::INFINITY));
    machine.set_zmm_u32(2, splat(1.0));
    machine.set_zmm_u32(3, splat(0.0));
    run_ok(
        &mut machine,
        &Op::new(Code::MVEX_Vfnmadd132ps_zmm_k1_zmm_zmmmt).bytes(),
    );
    assert_eq!(machine.zmm_u32(1), [0xFFC0_0000; 16]);
}

/// VFMADD233PS: zmm2[n] * t3[base+1] + t3[base] per 4-element block, with
/// {4to16} memory and `{ru}` static rounding.
#[test]
fn vfmadd233ps_scale_and_bias() {
    let mut machine = new_machine();
    let t3: [f32; 16] = std::array::from_fn(|lane| (lane as f32) + 1.0);
    machine.set_zmm_u32(2, f32s(std::array::from_fn(|lane| lane as f32)));
    machine.set_zmm_u32(3, f32s(t3));
    assert_eq!(
        run_ok(
            &mut machine,
            &Op::new(Code::MVEX_Vfmadd233ps_zmm_k1_zmm_zmmmt).bytes()
        ),
        "KNC_VFMADD233PS"
    );
    let expected: [u32; 16] = std::array::from_fn(|lane| {
        let base = lane & !3;
        (lane as f32 * t3[base + 1] + t3[base]).to_bits()
    });
    assert_eq!(machine.zmm_u32(1), expected);

    let mut machine = new_machine();
    machine.set_gpr(0, 0x8000);
    let block: Vec<u8> = [0.5f32, 3.0, 99.0, 99.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    machine.write_memory(0x8000, &block);
    machine.set_zmm_u32(2, splat(2.0));
    run_ok(
        &mut machine,
        &Op::new(Code::MVEX_Vfmadd233ps_zmm_k1_zmm_zmmmt)
            .mem()
            .conv(MvexRegMemConv::MemConvBroadcast4)
            .bytes(),
    );
    assert_eq!(machine.zmm_u32(1), splat(6.5));

    // {ru}: 1 * (1 + 2^-23) + 2^-30 rounds up to 1 + 2^-22.
    let mut machine = new_machine();
    let scale = 1.0 + 2f32.powi(-23);
    machine.set_zmm_u32(2, splat(1.0));
    machine.set_zmm_u32(
        3,
        f32s(std::array::from_fn(|lane| {
            if lane % 4 == 1 {
                scale
            } else {
                2f32.powi(-30)
            }
        })),
    );
    run_ok(
        &mut machine,
        &Op::new(Code::MVEX_Vfmadd233ps_zmm_k1_zmm_zmmmt)
            .round(RoundingControl::RoundUp, false)
            .bytes(),
    );
    assert_eq!(machine.zmm_u32(1), splat(1.0 + 2f32.powi(-22)));
    assert_eq!(machine.mxcsr(), KNC_MXCSR | PE);
}

/// A tiny result under FZ flushes to zero and raises underflow + precision;
/// `{rd-sae}` keeps MXCSR untouched.
#[test]
fn vmulps_flush_to_zero_and_sae() {
    let tiny = 2f32.powi(-70);
    let mut machine = new_machine();
    machine.set_zmm_u32(2, splat(tiny));
    machine.set_zmm_u32(3, splat(tiny));
    machine.set_mxcsr(KNC_MXCSR | (1 << 15));
    run_ok(
        &mut machine,
        &Op::new(Code::MVEX_Vmulps_zmm_k1_zmm_zmmmt).bytes(),
    );
    assert_eq!(machine.zmm_u32(1), splat(0.0));
    assert_eq!(machine.mxcsr() & MXCSR_FLAGS, UE | PE);

    let mut machine = new_machine();
    machine.set_zmm_u32(2, splat(tiny));
    machine.set_zmm_u32(3, splat(tiny));
    run_ok(
        &mut machine,
        &Op::new(Code::MVEX_Vmulps_zmm_k1_zmm_zmmmt)
            .round(RoundingControl::RoundDown, true)
            .bytes(),
    );
    // 2^-140 is the subnormal with only mantissa bit 9 set. Not
    // `2f32.powi(-140)`: unoptimized builds evaluate that at run time as
    // 1 / 2^140, which overflows to infinity and yields 0.
    assert_eq!(
        machine.zmm_u32(1),
        splat(f32::from_bits(1 << 9)),
        "no FZ: exact subnormal"
    );
    assert_eq!(machine.mxcsr(), KNC_MXCSR);
}

// ── blend ────────────────────────────────────────────────────────────────

/// The mask selects (1: source, 0: zmm2) for every element; k0 takes the
/// whole source; nothing is raised.
#[test]
fn vblendm_selects_by_mask() {
    let mut machine = new_machine();
    machine.set_zmm_u32(1, splat(99.0));
    machine.set_zmm_u32(2, splat(1.0));
    machine.set_zmm_u32(3, splat(2.0));
    machine.set_k(6, 0x00FF);
    assert_eq!(
        run_ok(
            &mut machine,
            &Op::new(Code::MVEX_Vblendmps_zmm_k1_zmm_zmmmt)
                .mask(Register::K6)
                .bytes()
        ),
        "KNC_VBLENDMPS"
    );
    let expected: [u32; 16] =
        std::array::from_fn(|lane| if lane < 8 { 2.0f32 } else { 1.0 }.to_bits());
    assert_eq!(machine.zmm_u32(1), expected);
    run_ok(
        &mut machine,
        &Op::new(Code::MVEX_Vblendmps_zmm_k1_zmm_zmmmt).bytes(),
    );
    assert_eq!(machine.zmm_u32(1), splat(2.0));
    assert_eq!(machine.mxcsr(), KNC_MXCSR);

    let mut machine = new_machine();
    machine.set_zmm_u64(2, f64s([1.0; 8]));
    machine.set_zmm_u64(3, f64s([2.0; 8]));
    machine.set_k(6, 0xF0A5);
    run_ok(
        &mut machine,
        &Op::new(Code::MVEX_Vblendmpd_zmm_k1_zmm_zmmmt)
            .mask(Register::K6)
            .bytes(),
    );
    let expected: [f64; 8] =
        std::array::from_fn(|lane| if 0xA5 & (1 << lane) != 0 { 2.0 } else { 1.0 });
    assert_eq!(machine.zmm_u64(1), f64s(expected));
}

// ── compare ──────────────────────────────────────────────────────────────

/// Every IMM8[2:0] predicate of Table 6.3 over ordered, equal, QNaN and SNaN
/// pairs, with Invalid signalled exactly as the table says and disabled
/// elements writing 0 and raising nothing.
#[test]
fn vcmpps_predicates_and_signalling() {
    // lane: 0: 1<2, 1: 2>1, 2: 1==1, 3: qNaN vs 1, 4: sNaN vs 1, 5: -0 == +0.
    let mut lhs = splat(0.0);
    let mut rhs = splat(0.0);
    let pairs = [(1.0f32, 2.0f32), (2.0, 1.0), (1.0, 1.0)];
    for (lane, (a, b)) in pairs.iter().enumerate() {
        lhs[lane] = a.to_bits();
        rhs[lane] = b.to_bits();
    }
    lhs[3] = QNAN32;
    rhs[3] = 1.0f32.to_bits();
    lhs[4] = SNAN32;
    rhs[4] = 1.0f32.to_bits();
    lhs[5] = (-0.0f32).to_bits();
    // (imm, expected bits over lanes 0..=5, lanes 6..15 are 0 vs 0 equal)
    let equal_rest = 0xFFC0u64;
    let cases: [(u32, u64); 8] = [
        (0, 0b100100 | equal_rest), // eq
        (1, 0b000001),              // lt
        (2, 0b100101 | equal_rest), // le
        (3, 0b011000),              // unord
        (4, 0b011011),              // neq
        (5, 0b111110 | equal_rest), // nlt
        (6, 0b011010),              // nle
        (7, 0b100111 | equal_rest), // ord
    ];
    for (imm, expected) in cases {
        let signalling = matches!(imm, 1 | 2 | 5 | 6);
        // All lanes enabled.
        let mut machine = new_machine();
        machine.set_zmm_u32(1, lhs);
        machine.set_zmm_u32(3, rhs);
        machine.set_k(2, 0xDEAD);
        assert_eq!(
            run_ok(
                &mut machine,
                &Op::new(Code::MVEX_Vcmpps_kr_k1_zmm_zmmmt_imm8).compare_bytes(imm)
            ),
            "KNC_VCMPPS"
        );
        assert_eq!(machine.k(2), expected, "imm {imm}");
        // sNaN always invalid; qNaN only for the signalling predicates.
        assert_eq!(machine.mxcsr(), KNC_MXCSR | IE, "imm {imm}");

        // Only the qNaN lane enabled: Invalid iff signalling.
        let mut machine = new_machine();
        machine.set_zmm_u32(1, lhs);
        machine.set_zmm_u32(3, rhs);
        machine.set_k(7, 1 << 3);
        run_ok(
            &mut machine,
            &Op::new(Code::MVEX_Vcmpps_kr_k1_zmm_zmmmt_imm8)
                .mask(Register::K7)
                .compare_bytes(imm),
        );
        assert_eq!(machine.k(2), expected & (1 << 3), "imm {imm} masked");
        assert_eq!(machine.mxcsr() & IE != 0, signalling, "imm {imm} qNaN");
    }

    // A disabled sNaN element raises nothing.
    let mut machine = new_machine();
    machine.set_zmm_u32(1, lhs);
    machine.set_zmm_u32(3, rhs);
    machine.set_k(7, !(1u64 << 4) & 0xFFFF & !(1 << 3));
    run_ok(
        &mut machine,
        &Op::new(Code::MVEX_Vcmpps_kr_k1_zmm_zmmmt_imm8)
            .mask(Register::K7)
            .compare_bytes(0),
    );
    assert_eq!(machine.mxcsr(), KNC_MXCSR);
    assert_eq!(machine.k(2), 0b100100 | equal_rest);
}

/// VCMPPD: k2[15:8] = 0, denormal raises DE unless DAZ, `{sae}` suppresses.
#[test]
fn vcmppd_denormal_and_sae() {
    let denormal = f64::from_bits(1);
    let mut machine = new_machine();
    machine.set_zmm_u64(1, f64s([denormal, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]));
    machine.set_zmm_u64(3, f64s([0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]));
    run_ok(
        &mut machine,
        &Op::new(Code::MVEX_Vcmppd_kr_k1_zmm_zmmmt_imm8).compare_bytes(0),
    );
    assert_eq!(machine.k(2), 0xFE);
    assert_eq!(machine.mxcsr(), KNC_MXCSR | DE);

    machine.set_mxcsr(KNC_MXCSR | (1 << 6));
    run_ok(
        &mut machine,
        &Op::new(Code::MVEX_Vcmppd_kr_k1_zmm_zmmmt_imm8).compare_bytes(0),
    );
    assert_eq!(machine.k(2), 0xFF, "DAZ: denormal equals zero");
    assert_eq!(machine.mxcsr(), KNC_MXCSR | (1 << 6));

    let mut machine = new_machine();
    let mut lhs = f64s([1.0; 8]);
    lhs[2] = 0x7FF0_0000_0000_0001; // sNaN
    machine.set_zmm_u64(1, lhs);
    machine.set_zmm_u64(3, f64s([1.0; 8]));
    run_ok(
        &mut machine,
        &Op::new(Code::MVEX_Vcmppd_kr_k1_zmm_zmmmt_imm8)
            .round(RoundingControl::None, true)
            .compare_bytes(1),
    );
    assert_eq!(machine.k(2), 0);
    assert_eq!(machine.mxcsr(), KNC_MXCSR, "{{sae}} suppresses Invalid");
}
