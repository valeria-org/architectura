//! Concrete execution of the Knights Corner vector moves
//! (`archsem-x86/semantics/knc_move.asem`): aligned loads with up-conversion and
//! register swizzles, stores with down-conversion (rounding, saturation range,
//! NaN and MXCSR flags), broadcasts, No-Read / non-globally-ordered stores,
//! and the VLOADUNPACK*/VPACKSTORE* L/H stream pairs.

#[path = "support/knc.rs"]
mod knc;

use iced_x86::{Code, Instruction, MemoryOperand, MvexRegMemConv, Register};
use knc::{encode, Machine, Outcome, KNC_MXCSR};

const IE: u32 = 1 << 0;
const DE: u32 = 1 << 1;
const OE: u32 = 1 << 3;
const UE: u32 = 1 << 4;
const PE: u32 = 1 << 5;
/// MXCSR.RC = round down.
const RC_DOWN: u32 = 1 << 13;

fn lanes(f: impl Fn(u32) -> u32) -> [u32; 16] {
    std::array::from_fn(|lane| f(lane as u32))
}

fn qlanes(f: impl Fn(u64) -> u64) -> [u64; 8] {
    std::array::from_fn(|lane| f(lane as u64))
}

fn f(value: f32) -> u32 {
    value.to_bits()
}

/// `code zmm1 {mask}, [base]` or `code [base] {mask}, zmm1` (`store`), with an
/// optional SSS conversion selector and eviction hint.
fn mem_form(
    code: Code,
    store: bool,
    base: Register,
    mask: Register,
    conv: Option<MvexRegMemConv>,
    hint: bool,
) -> Vec<u8> {
    let memory = MemoryOperand::with_base(base);
    let mut instruction = if store {
        Instruction::with2(code, memory, Register::ZMM1)
    } else {
        Instruction::with2(code, Register::ZMM1, memory)
    }
    .unwrap();
    instruction.set_op_mask(mask);
    if let Some(conv) = conv {
        instruction.set_mvex_reg_mem_conv(conv);
    }
    instruction.set_is_mvex_eviction_hint(hint);
    encode(&instruction)
}

fn load(code: Code, mask: Register, conv: Option<MvexRegMemConv>) -> Vec<u8> {
    mem_form(code, false, Register::RAX, mask, conv, false)
}

fn store(code: Code, mask: Register, conv: Option<MvexRegMemConv>) -> Vec<u8> {
    mem_form(code, true, Register::RAX, mask, conv, false)
}

fn reg_form(code: Code, mask: Register, conv: MvexRegMemConv) -> Vec<u8> {
    let mut instruction = Instruction::with2(code, Register::ZMM1, Register::ZMM2).unwrap();
    instruction.set_op_mask(mask);
    instruction.set_mvex_reg_mem_conv(conv);
    encode(&instruction)
}

fn le32(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks(4)
        .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
        .collect()
}

fn assert_stopped(outcome: Outcome) {
    assert!(matches!(outcome, Outcome::Stopped(_)), "{outcome:?}");
}

// ───────────────────────────── loads ─────────────────────────────

/// VMOVAPS zmm1 {k}, zmm2 applies the Sf32 register swizzle (KNC ISA Table
/// 2.2) and merges the masked-off elements.
#[test]
fn vmovaps_register_form_swizzles_and_merges() {
    let cases: [(MvexRegMemConv, [u32; 4]); 4] = [
        (MvexRegMemConv::RegSwizzleNone, [0, 1, 2, 3]),
        (MvexRegMemConv::RegSwizzleCdab, [1, 0, 3, 2]),
        (MvexRegMemConv::RegSwizzleDacb, [1, 2, 0, 3]),
        (MvexRegMemConv::RegSwizzleDddd, [3, 3, 3, 3]),
    ];
    for (conv, pattern) in cases {
        let mut machine = Machine::new();
        machine.set_zmm_u32(1, lanes(|_| 0xDEAD_BEEF));
        machine.set_zmm_u32(2, lanes(|lane| 100 * lane));
        machine.set_k(2, 0x7FFE);
        let mnemonic = machine.run_ok(&reg_form(
            Code::MVEX_Vmovaps_zmm_k1_zmmmt,
            Register::K2,
            conv,
        ));
        assert_eq!(mnemonic, "KNC_VMOVAPS");
        let expected = lanes(|lane| {
            if 0x7FFE & (1 << lane) != 0 {
                100 * ((lane & !3) + pattern[(lane & 3) as usize])
            } else {
                0xDEAD_BEEF
            }
        });
        assert_eq!(machine.zmm_u32(1), expected, "{conv:?}");
        assert_eq!(machine.mxcsr(), KNC_MXCSR, "a swizzle raises nothing");
    }
}

/// VMOVAPD zmm1, zmm2 {badc} swaps 64-bit element pairs two apart within each
/// 4-element block (Table 2.3).
#[test]
fn vmovapd_register_form_swizzles_64_bit_blocks() {
    let mut machine = Machine::new();
    machine.set_zmm_u64(2, qlanes(|lane| 0x1111_0000_0000_0000 * (lane + 1)));
    machine.run_ok(&reg_form(
        Code::MVEX_Vmovapd_zmm_k1_zmmmt,
        Register::None,
        MvexRegMemConv::RegSwizzleBadc,
    ));
    let source = qlanes(|lane| 0x1111_0000_0000_0000 * (lane + 1));
    assert_eq!(
        machine.zmm_u64(1),
        qlanes(|lane| source[(lane ^ 2) as usize])
    );
}

/// UpConvLoadf32 (Table 2.9): float16 is exact and raises Invalid only for an
/// sNaN in an enabled element; integer sources convert exactly and silently.
#[test]
fn vmovaps_load_up_converts_each_source_type() {
    let base = 0x8000u64;
    // float16: 1.0, -2.0, +inf, smallest subnormal, qNaN, sNaN, 0.5, ...
    let halves: [u16; 16] = [
        0x3C00, 0xC000, 0x7C00, 0x0001, 0x7E00, 0x7D00, 0x3800, 0x8000, 0x3C00, 0x3C00, 0x3C00,
        0x3C00, 0x3C00, 0x3C00, 0x3C00, 0x7D00,
    ];
    let expected_f16: [u32; 16] = [
        f(1.0),
        f(-2.0),
        f(f32::INFINITY),
        0x3380_0000,
        0x7FC0_0000,
        0x7FE0_0000,
        f(0.5),
        0x8000_0000,
        f(1.0),
        f(1.0),
        f(1.0),
        f(1.0),
        f(1.0),
        f(1.0),
        f(1.0),
        0x7FE0_0000,
    ];
    let bytes: Vec<u8> = halves.iter().flat_map(|half| half.to_le_bytes()).collect();
    // Lane 15's sNaN is masked off; lane 5's is enabled.
    for (mask, ie) in [(0x7FFFu64, IE), (0x7FDF, 0)] {
        let mut machine = Machine::new();
        machine.set_gpr(0, base);
        machine.write_memory(base, &bytes);
        machine.set_zmm_u32(1, lanes(|_| 0x5555_5555));
        machine.set_k(1, mask);
        machine.run_ok(&load(
            Code::MVEX_Vmovaps_zmm_k1_zmmmt,
            Register::K1,
            Some(MvexRegMemConv::MemConvFloat16),
        ));
        let expected = lanes(|lane| {
            if mask & (1 << lane) != 0 {
                expected_f16[lane as usize]
            } else {
                0x5555_5555
            }
        });
        assert_eq!(machine.zmm_u32(1), expected, "mask {mask:#x}");
        assert_eq!(machine.mxcsr(), KNC_MXCSR | ie, "mask {mask:#x}");
    }

    let raw: Vec<u8> = (0..32u8)
        .map(|b| b.wrapping_mul(29).wrapping_add(0x83))
        .collect();
    let u16_at =
        |lane: u32| u16::from_le_bytes([raw[2 * lane as usize], raw[2 * lane as usize + 1]]);
    type Expect<'a> = Box<dyn Fn(u32) -> f32 + 'a>;
    let cases: [(MvexRegMemConv, Expect<'_>); 4] = [
        (
            MvexRegMemConv::MemConvUint8,
            Box::new(|lane| f32::from(raw[lane as usize])),
        ),
        (
            MvexRegMemConv::MemConvSint8,
            Box::new(|lane| f32::from(raw[lane as usize] as i8)),
        ),
        (
            MvexRegMemConv::MemConvUint16,
            Box::new(move |lane| f32::from(u16_at(lane))),
        ),
        (
            MvexRegMemConv::MemConvSint16,
            Box::new(move |lane| f32::from(u16_at(lane) as i16)),
        ),
    ];
    for (conv, element) in cases {
        let mut machine = Machine::new();
        machine.set_gpr(0, base);
        machine.write_memory(base, &raw);
        machine.run_ok(&load(
            Code::MVEX_Vmovaps_zmm_k1_zmmmt,
            Register::None,
            Some(conv),
        ));
        assert_eq!(
            machine.zmm_u32(1),
            lanes(|lane| f(element(lane))),
            "{conv:?}"
        );
        assert_eq!(machine.mxcsr(), KNC_MXCSR, "{conv:?} raises nothing");
    }
}

/// UpConvLoadi32: zero/sign extension of 8/16-bit sources.
#[test]
fn vmovdqa32_load_up_converts_integers() {
    let base = 0x8000u64;
    let raw: Vec<u8> = (0..32u8)
        .map(|b| b.wrapping_mul(53).wrapping_add(0x91))
        .collect();
    let u16_at =
        |lane: u32| u16::from_le_bytes([raw[2 * lane as usize], raw[2 * lane as usize + 1]]);
    type Expect<'a> = Box<dyn Fn(u32) -> u32 + 'a>;
    let cases: [(Option<MvexRegMemConv>, Expect<'_>); 5] = [
        (
            None,
            Box::new(|lane| {
                u32::from_le_bytes(raw[4 * lane as usize % 32..][..4].try_into().unwrap())
            }),
        ),
        (
            Some(MvexRegMemConv::MemConvUint8),
            Box::new(|lane| u32::from(raw[lane as usize])),
        ),
        (
            Some(MvexRegMemConv::MemConvSint8),
            Box::new(|lane| raw[lane as usize] as i8 as i32 as u32),
        ),
        (
            Some(MvexRegMemConv::MemConvUint16),
            Box::new(move |lane| u32::from(u16_at(lane))),
        ),
        (
            Some(MvexRegMemConv::MemConvSint16),
            Box::new(move |lane| u16_at(lane) as i16 as i32 as u32),
        ),
    ];
    for (conv, element) in cases {
        let mut machine = Machine::new();
        machine.set_gpr(0, base);
        let mut memory = raw.clone();
        memory.extend_from_slice(&raw);
        machine.write_memory(base, &memory);
        machine.run_ok(&load(
            Code::MVEX_Vmovdqa32_zmm_k1_zmmmt,
            Register::None,
            conv,
        ));
        let expected = lanes(element);
        assert_eq!(machine.zmm_u32(1), expected, "{conv:?}");
    }
}

/// Broadcast loads up-convert 1 or 4 elements, then replicate (KNC ISA
/// §2.2.2: {aaaa aaaa aaaa aaaa} and {dcba dcba dcba dcba}).
#[test]
fn broadcasts_replicate_one_or_four_converted_elements() {
    let base = 0x8000u64;
    let raw: Vec<u8> = (0..64u8)
        .map(|b| b.wrapping_mul(71).wrapping_add(0x17))
        .collect();
    let dword = |offset: usize| u32::from_le_bytes(raw[offset..offset + 4].try_into().unwrap());
    let word = |offset: usize| u16::from_le_bytes(raw[offset..offset + 2].try_into().unwrap());
    type Expect<'a> = Box<dyn Fn(u32) -> u32 + 'a>;
    let cases: [(Code, Option<MvexRegMemConv>, Expect<'_>); 6] = [
        (
            Code::MVEX_Vbroadcastss_zmm_k1_mt,
            None,
            Box::new(|_| dword(0)),
        ),
        (
            Code::MVEX_Vbroadcastss_zmm_k1_mt,
            Some(MvexRegMemConv::MemConvUint8),
            Box::new(|_| f(f32::from(raw[0]))),
        ),
        (
            Code::MVEX_Vbroadcastf32x4_zmm_k1_mt,
            None,
            Box::new(|lane| dword(4 * (lane as usize & 3))),
        ),
        (
            Code::MVEX_Vbroadcastf32x4_zmm_k1_mt,
            Some(MvexRegMemConv::MemConvSint16),
            Box::new(|lane| f(f32::from(word(2 * (lane as usize & 3)) as i16))),
        ),
        (
            Code::MVEX_Vpbroadcastd_zmm_k1_mt,
            Some(MvexRegMemConv::MemConvSint8),
            Box::new(|_| raw[0] as i8 as i32 as u32),
        ),
        (
            Code::MVEX_Vbroadcasti32x4_zmm_k1_mt,
            Some(MvexRegMemConv::MemConvUint16),
            Box::new(|lane| u32::from(word(2 * (lane as usize & 3)))),
        ),
    ];
    for (code, conv, element) in cases {
        let mut machine = Machine::new();
        machine.set_gpr(0, base);
        machine.write_memory(base, &raw);
        machine.set_zmm_u32(1, lanes(|_| 0x0BAD_F00D));
        machine.set_k(4, 0xF0F3);
        machine.run_ok(&load(code, Register::K4, conv));
        let expected = lanes(|lane| {
            if 0xF0F3 & (1 << lane) != 0 {
                element(lane)
            } else {
                0x0BAD_F00D
            }
        });
        assert_eq!(machine.zmm_u32(1), expected, "{code:?} {conv:?}");
    }

    // {float16} {4to16}: the sNaN in element 2 raises Invalid because lanes
    // 2, 6, 10 and 14 replicate it and lane 6 is enabled.
    let halves: [u16; 4] = [0x3C00, 0x4000, 0x7D00, 0xBC00];
    let bytes: Vec<u8> = halves.iter().flat_map(|half| half.to_le_bytes()).collect();
    let converted = [f(1.0), f(2.0), 0x7FE0_0000, f(-1.0)];
    for (mask, ie) in [(0x0040u64, IE), (0xBBBB, 0)] {
        let mut machine = Machine::new();
        machine.set_gpr(0, base);
        machine.write_memory(base, &bytes);
        machine.set_k(4, mask);
        machine.run_ok(&load(
            Code::MVEX_Vbroadcastf32x4_zmm_k1_mt,
            Register::K4,
            Some(MvexRegMemConv::MemConvFloat16),
        ));
        let expected = lanes(|lane| {
            if mask & (1 << lane) != 0 {
                converted[(lane & 3) as usize]
            } else {
                0
            }
        });
        assert_eq!(machine.zmm_u32(1), expected);
        assert_eq!(machine.mxcsr(), KNC_MXCSR | ie, "mask {mask:#x}");
    }

    let quad = |offset: usize| u64::from_le_bytes(raw[offset..offset + 8].try_into().unwrap());
    type Expect64<'a> = Box<dyn Fn(u64) -> u64 + 'a>;
    let cases64: [(Code, Expect64<'_>); 4] = [
        (Code::MVEX_Vbroadcastsd_zmm_k1_mt, Box::new(|_| quad(0))),
        (Code::MVEX_Vpbroadcastq_zmm_k1_mt, Box::new(|_| quad(0))),
        (
            Code::MVEX_Vbroadcastf64x4_zmm_k1_mt,
            Box::new(|lane| quad(8 * (lane as usize & 3))),
        ),
        (
            Code::MVEX_Vbroadcasti64x4_zmm_k1_mt,
            Box::new(|lane| quad(8 * (lane as usize & 3))),
        ),
    ];
    for (code, element) in cases64 {
        let mut machine = Machine::new();
        machine.set_gpr(0, base);
        machine.write_memory(base, &raw);
        machine.set_zmm_u64(1, qlanes(|_| 7));
        machine.set_k(5, 0b1011_0110);
        machine.run_ok(&load(code, Register::K5, None));
        let expected = qlanes(|lane| {
            if 0b1011_0110 & (1 << lane) != 0 {
                element(lane)
            } else {
                7
            }
        });
        assert_eq!(machine.zmm_u64(1), expected, "{code:?}");
    }
}

/// 64-bit loads and stores move eight quadwords under the low mask byte.
#[test]
fn vmovapd_and_vmovdqa64_memory_forms() {
    let base = 0x8000u64;
    let raw: Vec<u8> = (0..64u8).map(|b| b ^ 0xA5).collect();
    let quad = |lane: u64| u64::from_le_bytes(raw[8 * lane as usize..][..8].try_into().unwrap());
    for code in [
        Code::MVEX_Vmovapd_zmm_k1_zmmmt,
        Code::MVEX_Vmovdqa64_zmm_k1_zmmmt,
    ] {
        let mut machine = Machine::new();
        machine.set_gpr(0, base);
        machine.write_memory(base, &raw);
        machine.set_zmm_u64(1, qlanes(|_| 3));
        machine.set_k(1, 0xFF3C);
        machine.run_ok(&load(code, Register::K1, None));
        assert_eq!(
            machine.zmm_u64(1),
            qlanes(|lane| if 0x3C & (1 << lane) != 0 {
                quad(lane)
            } else {
                3
            }),
            "{code:?}"
        );
    }
    for code in [Code::MVEX_Vmovapd_mt_k1_zmm, Code::MVEX_Vmovdqa64_mt_k1_zmm] {
        let mut machine = Machine::new();
        machine.set_gpr(0, base);
        machine.write_memory(base, &[0xEE; 64]);
        machine.set_zmm_u64(1, qlanes(|lane| 0x0101_0101_0101_0101 * (lane + 1)));
        machine.set_k(1, 0x81);
        machine.run_ok(&store(code, Register::K1, None));
        let mut expected = vec![0xEE; 64];
        expected[..8].copy_from_slice(&0x0101_0101_0101_0101u64.to_le_bytes());
        expected[56..].copy_from_slice(&0x0808_0808_0808_0808u64.to_le_bytes());
        assert_eq!(machine.memory(base, 64), expected, "{code:?}");
    }
}

// ───────────────────────────── stores ─────────────────────────────

/// A masked store writes only the enabled elements: masked-off bytes keep
/// their contents (KNC ISA §2.1.2, §4.5.4).
#[test]
fn masked_stores_leave_masked_off_bytes_untouched() {
    let base = 0x9000u64;
    for code in [Code::MVEX_Vmovaps_mt_k1_zmm, Code::MVEX_Vmovdqa32_mt_k1_zmm] {
        let mut machine = Machine::new();
        machine.set_gpr(0, base);
        machine.write_memory(base, &[0xEE; 64]);
        machine.set_zmm_u32(1, lanes(|lane| 0x1000_0000 + lane));
        machine.set_k(6, 0x00F0);
        machine.run_ok(&store(code, Register::K6, None));
        let words = le32(&machine.memory(base, 64));
        let expected: Vec<u32> = (0..16)
            .map(|lane| {
                if (4..8).contains(&lane) {
                    0x1000_0000 + lane
                } else {
                    0xEEEE_EEEE
                }
            })
            .collect();
        assert_eq!(words, expected, "{code:?}");
    }
}

/// float32 -> float16 DownConv: MXCSR.RC rounding, overflow to infinity,
/// gradual underflow, quieted NaN, and the Invalid / Denormal / Overflow /
/// Underflow / Precision flags of the enabled elements only.
#[test]
fn vmovaps_store_down_converts_to_float16() {
    let base = 0x9000u64;
    let cases: [(u32, u16, u32); 8] = [
        (f(1.0), 0x3C00, 0),
        (f(65504.0), 0x7BFF, 0),
        (0x477F_F000, 0x7C00, OE | PE), // 65520.0 overflows under RN (Table C.4)
        (0x3F80_1000, 0x3C00, PE),      // 1 + 2^-11 ties to even
        (0x3380_0000, 0x0001, 0),       // 2^-24: exact subnormal, no underflow
        (0x3300_0000, 0x0000, UE | PE), // 2^-25 ties to even zero
        (0x7FA0_0000, 0x7F00, IE),      // sNaN quieted
        (0x0000_0001, 0x0000, DE | UE | PE), // float32 denormal input
    ];
    for (input, output, flags) in cases {
        let mut machine = Machine::new();
        machine.set_gpr(0, base);
        machine.write_memory(base, &[0xEE; 32]);
        // Lane 3 holds the case; lane 9 a masked-off sNaN that must not raise.
        machine.set_zmm_u32(
            1,
            lanes(|lane| match lane {
                3 => input,
                9 => 0x7FA0_0000,
                _ => f(2.0),
            }),
        );
        machine.set_k(1, 0xFDFF);
        machine.run_ok(&store(
            Code::MVEX_Vmovaps_mt_k1_zmm,
            Register::K1,
            Some(MvexRegMemConv::MemConvFloat16),
        ));
        let memory = machine.memory(base, 32);
        for lane in 0..16 {
            let half = u16::from_le_bytes([memory[2 * lane], memory[2 * lane + 1]]);
            let expected = match lane {
                3 => output,
                9 => 0xEEEE,
                _ => 0x4000,
            };
            assert_eq!(half, expected, "input {input:#x} lane {lane}");
        }
        assert_eq!(machine.mxcsr(), KNC_MXCSR | flags, "input {input:#x}");
    }

    // Round-down applies MXCSR.RC: 1 + 2^-11 -> 1.0, -(1 + 2^-11) -> -(1 + 2^-10).
    let mut machine = Machine::new();
    machine.set_gpr(0, base);
    machine.write_memory(base, &[0; 32]);
    machine.set_mxcsr(KNC_MXCSR | RC_DOWN);
    machine.set_zmm_u32(
        1,
        lanes(|lane| {
            if lane % 2 == 0 {
                0x3F80_1000
            } else {
                0xBF80_1000
            }
        }),
    );
    machine.run_ok(&store(
        Code::MVEX_Vmovaps_mt_k1_zmm,
        Register::None,
        Some(MvexRegMemConv::MemConvFloat16),
    ));
    let memory = machine.memory(base, 32);
    for lane in 0..16 {
        let half = u16::from_le_bytes([memory[2 * lane], memory[2 * lane + 1]]);
        assert_eq!(
            half,
            if lane % 2 == 0 { 0x3C00 } else { 0xBC01 },
            "lane {lane}"
        );
    }
    assert_eq!(machine.mxcsr(), KNC_MXCSR | RC_DOWN | PE);
}

/// float32 -> uint8/sint8/uint16/sint16 DownConv: MXCSR.RC rounding, the
/// in-range rule (Table C.3 bounds for RN), Invalid for NaN / out-of-range
/// values whose stored byte is an unspecified choice, Precision only for
/// in-range non-integers, never Denormal.
#[test]
fn vmovaps_store_down_converts_to_integers() {
    let base = 0x9000u64;
    let choice = 0xA5A5u64;
    // (conv, element bytes, [(input, Some(expected) | None for invalid, flags)])
    type Case = (MvexRegMemConv, usize, Vec<(f32, Option<u16>, u32)>);
    let cases: Vec<Case> = vec![
        (
            MvexRegMemConv::MemConvUint8,
            1,
            vec![
                (3.5, Some(4), PE),
                (2.5, Some(2), PE),
                (-0.5, Some(0), PE),                          // Table C.3 min, RN
                (f32::from_bits(0x437F_7FFF), Some(255), PE), // 255.5 - 1ulp
                (255.5, None, IE),
                (-1.0, None, IE),
                (f32::NAN, None, IE),
                (200.0, Some(200), 0),
                (f32::from_bits(1), Some(0), PE), // denormal: no DE
            ],
        ),
        (
            MvexRegMemConv::MemConvSint8,
            1,
            vec![
                (-128.5, Some(0x80), PE), // ties to even -128 (Table C.3 min)
                (-129.0, None, IE),
                (127.0, Some(127), 0),
                (127.5, None, IE),
                (-3.25, Some(0xFD), PE),
            ],
        ),
        (
            MvexRegMemConv::MemConvUint16,
            2,
            vec![
                (65535.0, Some(0xFFFF), 0),
                (65535.5, None, IE),
                (1.75, Some(2), PE),
            ],
        ),
        (
            MvexRegMemConv::MemConvSint16,
            2,
            vec![
                (-32768.0, Some(0x8000), 0),
                (32767.5, None, IE),
                (-0.75, Some(0xFFFF), PE),
            ],
        ),
    ];
    for (conv, size, values) in cases {
        for (input, output, flags) in values {
            let mut machine = Machine::new();
            machine.set_gpr(0, base);
            machine.write_memory(base, &[0xEE; 32]);
            machine.set_default_choice(choice);
            // Lane 5 holds the case; masked-off lane 6 holds a NaN.
            machine.set_zmm_u32(
                1,
                lanes(|lane| match lane {
                    5 => f(input),
                    6 => 0x7FC0_0000,
                    _ => f(1.0),
                }),
            );
            machine.set_k(2, 0xFFBF);
            machine.run_ok(&store(
                Code::MVEX_Vmovaps_mt_k1_zmm,
                Register::K2,
                Some(conv),
            ));
            let memory = machine.memory(base, 16 * size);
            let element = |lane: usize| {
                let mut value = 0u16;
                for byte in 0..size {
                    value |= u16::from(memory[lane * size + byte]) << (8 * byte);
                }
                value
            };
            let fill = if size == 1 { 0xEE } else { 0xEEEE };
            let width_mask = if size == 1 { 0xFF } else { 0xFFFF };
            for lane in 0..16 {
                let expected = match lane {
                    5 => output.unwrap_or(choice as u16 & width_mask),
                    6 => fill,
                    _ => 1,
                };
                assert_eq!(element(lane), expected, "{conv:?} {input} lane {lane}");
            }
            assert_eq!(machine.mxcsr(), KNC_MXCSR | flags, "{conv:?} {input}");
        }
    }

    // Directed rounding: RC = down sends 2.7 to 2 and -0.2 out of uint8 range.
    let mut machine = Machine::new();
    machine.set_gpr(0, base);
    machine.write_memory(base, &[0; 16]);
    machine.set_mxcsr(KNC_MXCSR | RC_DOWN);
    machine.set_zmm_u32(1, lanes(|lane| if lane == 0 { f(-0.2) } else { f(2.7) }));
    machine.run_ok(&store(
        Code::MVEX_Vmovaps_mt_k1_zmm,
        Register::None,
        Some(MvexRegMemConv::MemConvUint8),
    ));
    let memory = machine.memory(base, 16);
    assert_eq!(
        memory[0], 0,
        "the default choice answers the invalid element"
    );
    assert!(memory[1..].iter().all(|&byte| byte == 2));
    assert_eq!(machine.mxcsr(), KNC_MXCSR | RC_DOWN | IE | PE);
}

/// Di32 DownConv stores in-range values exactly; an out-of-range value is an
/// unspecified choice. Integer stores never touch MXCSR.
#[test]
fn vmovdqa32_store_down_converts_integers() {
    let base = 0x9000u64;
    let choice = 0x5Au64;
    let cases: [(MvexRegMemConv, usize, u32, Option<u16>); 6] = [
        (MvexRegMemConv::MemConvUint8, 1, 255, Some(255)),
        (MvexRegMemConv::MemConvUint8, 1, 256, None),
        (
            MvexRegMemConv::MemConvSint8,
            1,
            (-128i32) as u32,
            Some(0x80),
        ),
        (MvexRegMemConv::MemConvSint8, 1, 128, None),
        (MvexRegMemConv::MemConvUint16, 2, 0x8000_0000, None),
        (
            MvexRegMemConv::MemConvSint16,
            2,
            (-32768i32) as u32,
            Some(0x8000),
        ),
    ];
    for (conv, size, input, output) in cases {
        let mut machine = Machine::new();
        machine.set_gpr(0, base);
        machine.write_memory(base, &[0xEE; 32]);
        machine.set_default_choice(choice);
        machine.set_zmm_u32(1, lanes(|lane| if lane == 2 { input } else { 7 }));
        machine.run_ok(&store(
            Code::MVEX_Vmovdqa32_mt_k1_zmm,
            Register::None,
            Some(conv),
        ));
        let memory = machine.memory(base, 16 * size);
        let element = |lane: usize| {
            (0..size).fold(0u16, |value, byte| {
                value | (u16::from(memory[lane * size + byte]) << (8 * byte))
            })
        };
        assert_eq!(
            element(2),
            output.unwrap_or(choice as u16),
            "{conv:?} {input:#x}"
        );
        assert!(
            (0..16)
                .filter(|&lane| lane != 2)
                .all(|lane| element(lane) == 7),
            "{conv:?}"
        );
        assert_eq!(machine.mxcsr(), KNC_MXCSR, "{conv:?}");
    }
}

/// VMOVNRAP*/VMOVNRNGOAP* store like VMOVAP*, record the No-Read hint, and
/// the NGO forms declare their weak ordering at the destination.
#[test]
fn no_read_and_non_globally_ordered_stores() {
    let base = 0x9000u64;
    let cases = [
        (Code::MVEX_Vmovnraps_m_k1_zmm, false, false),
        (Code::MVEX_Vmovnrngoaps_m_k1_zmm, true, false),
        (Code::MVEX_Vmovnrapd_m_k1_zmm, false, true),
        (Code::MVEX_Vmovnrngoapd_m_k1_zmm, true, true),
    ];
    for (code, ngo, quad) in cases {
        let mut machine = Machine::new();
        machine.set_gpr(0, base);
        machine.write_memory(base, &[0xEE; 64]);
        machine.set_zmm_u32(1, lanes(|lane| 0xC0DE_0000 + lane));
        machine.set_k(3, 0x0F0F);
        machine.run_ok(&store(code, Register::K3, None));
        let words = le32(&machine.memory(base, 64));
        let enabled = |word: u32| {
            if quad {
                0x0F0F & (1 << (word / 2)) != 0 && word / 2 < 8
            } else {
                0x0F0F & (1 << word) != 0
            }
        };
        let expected: Vec<u32> = (0..16)
            .map(|word| {
                if enabled(word) {
                    0xC0DE_0000 + word
                } else {
                    0xEEEE_EEEE
                }
            })
            .collect();
        assert_eq!(words, expected, "{code:?}");
        let names: Vec<&str> = machine
            .opaque_log()
            .iter()
            .map(|(name, _)| name.as_str())
            .collect();
        let mut expected_names = Vec::new();
        if ngo {
            expected_names.push("x86.knc.non_globally_ordered_store");
        }
        expected_names.push("x86.knc.no_read_hint");
        assert_eq!(names, expected_names, "{code:?}");
        assert!(machine.opaque_log().iter().all(|(_, args)| args == &[base]));
    }
}

/// MVEX.EH = 1 on a memory operand is the eviction hint, recorded at the
/// operand address, for loads, stores and stream forms alike.
#[test]
fn eviction_hint_is_recorded_on_memory_forms() {
    let base = 0x8040u64;
    for (code, store) in [
        (Code::MVEX_Vmovaps_zmm_k1_zmmmt, false),
        (Code::MVEX_Vmovdqa32_mt_k1_zmm, true),
        (Code::MVEX_Vloadunpackld_zmm_k1_mt, false),
        (Code::MVEX_Vpackstorehpd_mt_k1_zmm, true),
    ] {
        let mut machine = Machine::new();
        machine.set_gpr(0, base);
        machine.write_memory(0x8000, &[1; 192]);
        machine.run_ok(&mem_form(
            code,
            store,
            Register::RAX,
            Register::None,
            None,
            true,
        ));
        assert_eq!(
            machine.opaque_log(),
            &[("x86.knc.eviction_hint".to_owned(), vec![base])],
            "{code:?}"
        );
    }
}

// ───────────────────────────── stream forms ─────────────────────────────

/// `vloadunpackl* v {k}, [m]` + `vloadunpackh* v {k}, [m + 64]` loads the
/// element stream at an element-aligned m (the manual's unaligned-load
/// idiom): L takes the elements before the boundary, H the rest.
#[test]
fn loadunpack_pairs_reconstruct_unaligned_vectors() {
    let line = 0x8000u64;
    let raw: Vec<u8> = (0..128u8)
        .map(|b| b.wrapping_mul(13).wrapping_add(5))
        .collect();
    for (low, high, offset) in [
        (
            Code::MVEX_Vloadunpackld_zmm_k1_mt,
            Code::MVEX_Vloadunpackhd_zmm_k1_mt,
            20usize,
        ),
        (
            Code::MVEX_Vloadunpacklps_zmm_k1_mt,
            Code::MVEX_Vloadunpackhps_zmm_k1_mt,
            4,
        ),
    ] {
        let mut machine = Machine::new();
        machine.write_memory(line, &raw);
        machine.set_gpr(0, line + offset as u64);
        machine.set_gpr(3, line + offset as u64 + 64);
        machine.set_zmm_u32(1, lanes(|_| 0xFFFF_FFFF));
        machine.run_ok(&load(low, Register::None, None));
        let split = (64 - offset) / 4;
        let after_low = machine.zmm_u32(1);
        let expected = le32(&raw[offset..offset + 64]);
        for lane in 0..16 {
            let want = if lane < split {
                expected[lane]
            } else {
                0xFFFF_FFFF
            };
            assert_eq!(after_low[lane], want, "{low:?} lane {lane}");
        }
        machine.run_ok(&mem_form(
            high,
            false,
            Register::RBX,
            Register::None,
            None,
            false,
        ));
        assert_eq!(machine.zmm_u32(1).to_vec(), expected, "{high:?}");
    }

    for (low, high, offset) in [
        (
            Code::MVEX_Vloadunpacklq_zmm_k1_mt,
            Code::MVEX_Vloadunpackhq_zmm_k1_mt,
            24usize,
        ),
        (
            Code::MVEX_Vloadunpacklpd_zmm_k1_mt,
            Code::MVEX_Vloadunpackhpd_zmm_k1_mt,
            56,
        ),
    ] {
        let mut machine = Machine::new();
        machine.write_memory(line, &raw);
        machine.set_gpr(0, line + offset as u64);
        machine.set_gpr(3, line + offset as u64 + 64);
        machine.run_ok(&load(low, Register::None, None));
        machine.run_ok(&mem_form(
            high,
            false,
            Register::RBX,
            Register::None,
            None,
            false,
        ));
        let expected: Vec<u64> = raw[offset..offset + 64]
            .chunks(8)
            .map(|chunk| u64::from_le_bytes(chunk.try_into().unwrap()))
            .collect();
        assert_eq!(machine.zmm_u64(1).to_vec(), expected, "{low:?}/{high:?}");
    }
}

/// The mask selects which destination elements receive consecutive stream
/// elements; conversions apply per element ({uint8}: one byte each).
#[test]
fn loadunpack_expands_converted_stream_into_enabled_elements() {
    let line = 0x8000u64;
    let raw: Vec<u8> = (0..128u8).map(|b| b.wrapping_add(0x80)).collect();
    // Stream at 0x803C: bytes 0x3C..0x3F are before the boundary (L), the
    // rest after it (H). Mask 0x5555 enables the even elements.
    let mut machine = Machine::new();
    machine.write_memory(line, &raw);
    machine.set_gpr(0, line + 0x3C);
    machine.set_gpr(3, line + 0x3C + 64);
    machine.set_zmm_u32(1, lanes(|_| 9));
    machine.set_k(1, 0x5555);
    machine.run_ok(&mem_form(
        Code::MVEX_Vloadunpacklps_zmm_k1_mt,
        false,
        Register::RAX,
        Register::K1,
        Some(MvexRegMemConv::MemConvSint8),
        false,
    ));
    let stream = |k: usize| f(f32::from(raw[0x3C + k] as i8));
    let after_low = machine.zmm_u32(1);
    for (lane, &got) in after_low.iter().enumerate() {
        let want = if lane % 2 == 0 && lane / 2 < 4 {
            stream(lane / 2)
        } else {
            9
        };
        assert_eq!(got, want, "L lane {lane}");
    }
    machine.run_ok(&mem_form(
        Code::MVEX_Vloadunpackhps_zmm_k1_mt,
        false,
        Register::RBX,
        Register::K1,
        Some(MvexRegMemConv::MemConvSint8),
        false,
    ));
    assert_eq!(
        machine.zmm_u32(1),
        lanes(|lane| if lane % 2 == 0 {
            stream(lane as usize / 2)
        } else {
            9
        })
    );
}

/// An H form at a 64-byte-aligned address accesses no memory at all (the
/// line is left uninitialized here, so any access would stop the run).
#[test]
fn aligned_loadunpack_high_touches_no_memory() {
    let mut machine = Machine::new();
    machine.write_memory(0x8000, &[0x11; 64]);
    machine.set_gpr(0, 0x8040);
    machine.set_zmm_u32(1, lanes(|lane| lane));
    machine.run_ok(&load(
        Code::MVEX_Vloadunpackhd_zmm_k1_mt,
        Register::None,
        None,
    ));
    assert_eq!(machine.zmm_u32(1), lanes(|lane| lane));
    // The L form at the same address reads that whole line.
    let mut machine = Machine::new();
    machine.write_memory(0x8000, &[0x11; 64]);
    machine.set_gpr(0, 0x8000);
    machine.run_ok(&load(
        Code::MVEX_Vloadunpackld_zmm_k1_mt,
        Register::None,
        None,
    ));
    assert_eq!(machine.zmm_u32(1), lanes(|_| 0x1111_1111));
}

/// `vpackstorel* [m] {k}, v` + `vpackstoreh* [m + 64] {k}, v` stores the
/// packed stream at an element-aligned m and nothing else.
#[test]
fn packstore_pairs_write_unaligned_vectors_exactly() {
    let line = 0x9000u64;
    for (low, high, offset, quad) in [
        (
            Code::MVEX_Vpackstoreld_mt_k1_zmm,
            Code::MVEX_Vpackstorehd_mt_k1_zmm,
            20usize,
            false,
        ),
        (
            Code::MVEX_Vpackstorelps_mt_k1_zmm,
            Code::MVEX_Vpackstorehps_mt_k1_zmm,
            60,
            false,
        ),
        (
            Code::MVEX_Vpackstorelq_mt_k1_zmm,
            Code::MVEX_Vpackstorehq_mt_k1_zmm,
            8,
            true,
        ),
        (
            Code::MVEX_Vpackstorelpd_mt_k1_zmm,
            Code::MVEX_Vpackstorehpd_mt_k1_zmm,
            40,
            true,
        ),
    ] {
        let mut machine = Machine::new();
        machine.write_memory(line, &[0xEE; 192]);
        machine.set_gpr(0, line + offset as u64);
        machine.set_gpr(3, line + offset as u64 + 64);
        machine.set_zmm_u32(1, lanes(|lane| 0xAB00_0000 | (lane * 0x0101)));
        let vector: Vec<u8> = machine
            .zmm_u32(1)
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect();
        machine.run_ok(&store(low, Register::None, None));
        let after_low = machine.memory(line, 192);
        let boundary = 64;
        for (index, &byte) in after_low.iter().enumerate() {
            let want = if index >= offset && index < boundary {
                vector[index - offset]
            } else {
                0xEE
            };
            assert_eq!(byte, want, "{low:?} byte {index}");
        }
        machine.run_ok(&mem_form(
            high,
            true,
            Register::RBX,
            Register::None,
            None,
            false,
        ));
        let after = machine.memory(line, 192);
        for (index, &byte) in after.iter().enumerate() {
            let want = if index >= offset && index < offset + 64 {
                vector[index - offset]
            } else {
                0xEE
            };
            assert_eq!(byte, want, "{high:?} byte {index} (quad {quad})");
        }
    }
}

/// The mask selects the elements packed into the stream, and DownConv
/// applies per stored element ({uint16}: two bytes each).
#[test]
fn packstore_packs_enabled_elements_with_down_conversion() {
    let line = 0x9000u64;
    let mut machine = Machine::new();
    machine.write_memory(line, &[0xEE; 192]);
    // Stream at 0x903A: 3 uint16 elements fit before the boundary.
    machine.set_gpr(0, line + 0x3A);
    machine.set_gpr(3, line + 0x3A + 64);
    machine.set_zmm_u32(1, lanes(|lane| 1000 + lane));
    machine.set_k(7, 0xA5C3);
    let enabled: Vec<u32> = (0..16).filter(|lane| 0xA5C3 & (1 << lane) != 0).collect();
    for (code, base) in [
        (Code::MVEX_Vpackstoreld_mt_k1_zmm, Register::RAX),
        (Code::MVEX_Vpackstorehd_mt_k1_zmm, Register::RBX),
    ] {
        machine.run_ok(&mem_form(
            code,
            true,
            base,
            Register::K7,
            Some(MvexRegMemConv::MemConvUint16),
            false,
        ));
    }
    let memory = machine.memory(line, 192);
    for (index, &byte) in memory.iter().enumerate() {
        let stream_byte = index.checked_sub(0x3A).filter(|&b| b < 2 * enabled.len());
        let want = match stream_byte {
            Some(b) => ((1000 + enabled[b / 2]) as u16).to_le_bytes()[b % 2],
            None => 0xEE,
        };
        assert_eq!(byte, want, "byte {index:#x}");
    }
    assert_eq!(machine.mxcsr(), KNC_MXCSR);
}

/// VPACKSTORELPS {float16} raises flags only for elements it stores: an sNaN
/// that falls past the boundary belongs to the H form.
#[test]
fn packstore_flags_come_only_from_stored_elements() {
    let line = 0x9000u64;
    let mut machine = Machine::new();
    machine.write_memory(line, &[0; 192]);
    machine.set_gpr(0, line + 0x3C); // two float16 elements fit before the boundary
    machine.set_gpr(3, line + 0x3C + 64);
    machine.set_zmm_u32(
        1,
        lanes(|lane| if lane == 5 { 0x7FA0_0000 } else { f(1.0) }),
    );
    machine.run_ok(&store(
        Code::MVEX_Vpackstorelps_mt_k1_zmm,
        Register::None,
        Some(MvexRegMemConv::MemConvFloat16),
    ));
    assert_eq!(machine.mxcsr(), KNC_MXCSR);
    machine.run_ok(&mem_form(
        Code::MVEX_Vpackstorehps_mt_k1_zmm,
        true,
        Register::RBX,
        Register::None,
        Some(MvexRegMemConv::MemConvFloat16),
        false,
    ));
    assert_eq!(machine.mxcsr(), KNC_MXCSR | IE);
    assert_eq!(machine.memory(line + 0x3C + 10, 2), 0x7F00u16.to_le_bytes());
}

// ───────────────────────────── alignment ─────────────────────────────

/// #GP(0) when the operand is not aligned to the bytes it accesses (after
/// conversion for stores, before for loads; element-wise for the stream
/// forms), before any state changes.
#[test]
fn misaligned_operands_fault_before_any_effect() {
    let cases = [
        (Code::MVEX_Vmovaps_zmm_k1_zmmmt, false, None, 0x8004u64),
        (
            Code::MVEX_Vmovaps_zmm_k1_zmmmt,
            false,
            Some(MvexRegMemConv::MemConvUint8),
            0x8008,
        ),
        (
            Code::MVEX_Vbroadcastss_zmm_k1_mt,
            false,
            Some(MvexRegMemConv::MemConvUint16),
            0x8001,
        ),
        (
            Code::MVEX_Vmovaps_mt_k1_zmm,
            true,
            Some(MvexRegMemConv::MemConvFloat16),
            0x8010,
        ),
        (Code::MVEX_Vloadunpackld_zmm_k1_mt, false, None, 0x8002),
        (Code::MVEX_Vpackstorelq_mt_k1_zmm, true, None, 0x8004),
    ];
    for (code, store, conv, address) in cases {
        let mut machine = Machine::new();
        machine.write_memory(0x8000, &[0x77; 192]);
        machine.set_gpr(0, address);
        machine.set_zmm_u32(1, lanes(|lane| lane));
        let (_, outcome) = machine.run(&mem_form(
            code,
            store,
            Register::RAX,
            Register::None,
            conv,
            false,
        ));
        assert_stopped(outcome);
        assert_eq!(machine.zmm_u32(1), lanes(|lane| lane), "{code:?}");
        assert_eq!(machine.memory(0x8000, 192), vec![0x77; 192], "{code:?}");
    }
    // Element alignment suffices for the stream forms.
    let mut machine = Machine::new();
    machine.write_memory(0x8000, &[0x77; 128]);
    machine.set_gpr(0, 0x8004);
    machine.run_ok(&load(
        Code::MVEX_Vloadunpackld_zmm_k1_mt,
        Register::None,
        None,
    ));
}
