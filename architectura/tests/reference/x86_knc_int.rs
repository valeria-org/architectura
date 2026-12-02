//! Concrete execution of the Knights Corner MVEX integer routes
//! (`archsem-x86/semantics/knc_int.asem`), including the shared SwizzUpConv stage.

#[path = "support/knc.rs"]
mod knc;

use iced_x86::{Code, Instruction, MemoryOperand, MvexRegMemConv, Register};
use knc::{encode, Machine};

fn lanes(f: impl Fn(u32) -> u32) -> [u32; 16] {
    std::array::from_fn(|lane| f(lane as u32))
}

fn vpaddd(source: Option<MvexRegMemConv>, memory: bool, mask: Register) -> Vec<u8> {
    let mut instruction = if memory {
        Instruction::with3(
            Code::MVEX_Vpaddd_zmm_k1_zmm_zmmmt,
            Register::ZMM1,
            Register::ZMM2,
            MemoryOperand::with_base(Register::RAX),
        )
    } else {
        Instruction::with3(
            Code::MVEX_Vpaddd_zmm_k1_zmm_zmmmt,
            Register::ZMM1,
            Register::ZMM2,
            Register::ZMM3,
        )
    }
    .unwrap();
    instruction.set_op_mask(mask);
    if let Some(conv) = source {
        instruction.set_mvex_reg_mem_conv(conv);
    }
    encode(&instruction)
}

/// Each register swizzle permutes within every 4-element block exactly as KNC
/// ISA Table 2.2 states (`dcba` -> `cdab`, `badc`, `dacb`, `aaaa`..`dddd`).
#[test]
fn vpaddd_register_swizzles_permute_within_each_block() {
    // Source element i holds 100 * i, so the result names the source lane.
    let cases: [(MvexRegMemConv, [u32; 4]); 8] = [
        (MvexRegMemConv::RegSwizzleNone, [0, 1, 2, 3]),
        (MvexRegMemConv::RegSwizzleCdab, [1, 0, 3, 2]),
        (MvexRegMemConv::RegSwizzleBadc, [2, 3, 0, 1]),
        (MvexRegMemConv::RegSwizzleDacb, [1, 2, 0, 3]),
        (MvexRegMemConv::RegSwizzleAaaa, [0, 0, 0, 0]),
        (MvexRegMemConv::RegSwizzleBbbb, [1, 1, 1, 1]),
        (MvexRegMemConv::RegSwizzleCccc, [2, 2, 2, 2]),
        (MvexRegMemConv::RegSwizzleDddd, [3, 3, 3, 3]),
    ];
    for (conv, pattern) in cases {
        let mut machine = Machine::new();
        machine.set_zmm_u32(2, lanes(|_| 7));
        machine.set_zmm_u32(3, lanes(|lane| 100 * lane));
        assert_eq!(
            machine.run_ok(&vpaddd(Some(conv), false, Register::None)),
            "KNC_VPADDD"
        );
        let expected = lanes(|lane| 7 + 100 * ((lane & !3) + pattern[(lane & 3) as usize]));
        assert_eq!(machine.zmm_u32(1), expected, "{conv:?}");
    }
}

/// Memory sources up-convert or broadcast before the add, and the write mask
/// merges the masked-off destination elements.
#[test]
fn vpaddd_memory_conversions_and_merge_masking() {
    let base = 0x8000u64;
    let bytes: Vec<u8> = (0..64u8)
        .map(|b| b.wrapping_mul(37).wrapping_add(0x80))
        .collect();
    let dword = |offset: usize| u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
    type Expect<'a> = Box<dyn Fn(u32) -> u32 + 'a>;
    let cases: [(Option<MvexRegMemConv>, Expect<'_>); 7] = [
        (None, Box::new(|lane| dword(4 * lane as usize))),
        (
            Some(MvexRegMemConv::MemConvBroadcast1),
            Box::new(|_| dword(0)),
        ),
        (
            Some(MvexRegMemConv::MemConvBroadcast4),
            Box::new(|lane| dword(4 * (lane & 3) as usize)),
        ),
        (
            Some(MvexRegMemConv::MemConvUint8),
            Box::new(|lane| u32::from(bytes[lane as usize])),
        ),
        (
            Some(MvexRegMemConv::MemConvSint8),
            Box::new(|lane| bytes[lane as usize] as i8 as i32 as u32),
        ),
        (
            Some(MvexRegMemConv::MemConvUint16),
            Box::new(|lane| {
                u32::from(u16::from_le_bytes([
                    bytes[2 * lane as usize],
                    bytes[2 * lane as usize + 1],
                ]))
            }),
        ),
        (
            Some(MvexRegMemConv::MemConvSint16),
            Box::new(|lane| {
                i16::from_le_bytes([bytes[2 * lane as usize], bytes[2 * lane as usize + 1]]) as i32
                    as u32
            }),
        ),
    ];
    for (conv, element) in cases {
        let mut machine = Machine::new();
        machine.set_gpr(0, base);
        machine.write_memory(base, &bytes);
        machine.set_zmm_u32(1, lanes(|_| 0xDEAD_BEEF));
        machine.set_zmm_u32(2, lanes(|lane| lane));
        machine.set_k(3, 0x8F03);
        machine.run_ok(&vpaddd(conv, true, Register::K3));
        let expected = lanes(|lane| {
            if 0x8F03u32 & (1 << lane) != 0 {
                lane.wrapping_add(element(lane))
            } else {
                0xDEAD_BEEF
            }
        });
        assert_eq!(machine.zmm_u32(1), expected, "{conv:?}");
    }
}

/// A memory source misaligned for the bytes it actually reads raises #GP(0)
/// before any register is written (KNC ISA §2.2.1): `{uint8}` reads 16 bytes.
#[test]
fn vpaddd_misaligned_converted_source_faults() {
    let mut machine = Machine::new();
    machine.set_gpr(0, 0x8008);
    machine.write_memory(0x8000, &[0; 64]);
    machine.set_zmm_u32(1, lanes(|_| 5));
    let (_, outcome) = machine.run(&vpaddd(
        Some(MvexRegMemConv::MemConvUint8),
        true,
        Register::None,
    ));
    assert!(matches!(outcome, knc::Outcome::Stopped(_)), "{outcome:?}");
    assert_eq!(machine.zmm_u32(1), lanes(|_| 5));
    // `{1to16}` reads 4 bytes, so a 4-aligned address is legal.
    let mut machine = Machine::new();
    machine.set_gpr(0, 0x8004);
    machine.write_memory(0x8000, &[1; 64]);
    machine.run_ok(&vpaddd(
        Some(MvexRegMemConv::MemConvBroadcast1),
        true,
        Register::None,
    ));
    assert_eq!(machine.zmm_u32(1), lanes(|_| 0x0101_0101));
}

// ── Shared helpers for the remaining KNC integer routes ───────────────────

const MEM: u64 = 0x8000;

fn lanes64(f: impl Fn(u32) -> u64) -> [u64; 8] {
    std::array::from_fn(|lane| f(lane as u32))
}

/// Deterministic, sign-varied test data.
fn data(seed: u32) -> [u32; 16] {
    let mut state = seed.wrapping_mul(0x9E37_79B9) ^ 0x5bd1_e995;
    let mut out = [0u32; 16];
    for (lane, slot) in out.iter_mut().enumerate() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        *slot = match lane % 5 {
            0 => state,
            1 => state >> 20,
            2 => 0u32.wrapping_sub(state >> 24),
            3 => 0x8000_0000 | (state >> 8),
            _ => state & 0xFFFF,
        };
    }
    out
}

fn memory_bytes() -> Vec<u8> {
    (0..64u8)
        .map(|b| b.wrapping_mul(53).wrapping_add(0x91))
        .collect()
}

fn finish(mut instruction: Instruction, mask: Register, conv: Option<MvexRegMemConv>) -> Vec<u8> {
    instruction.set_op_mask(mask);
    if let Some(conv) = conv {
        instruction.set_mvex_reg_mem_conv(conv);
    }
    encode(&instruction)
}

fn mem() -> MemoryOperand {
    MemoryOperand::with_base(Register::RAX)
}

/// Swizzle of a sixteen-element register source (KNC ISA Table 2.2).
fn swizzle32(v: [u32; 16], conv: MvexRegMemConv) -> [u32; 16] {
    let pattern: [u32; 4] = match conv {
        MvexRegMemConv::RegSwizzleCdab => [1, 0, 3, 2],
        MvexRegMemConv::RegSwizzleBadc => [2, 3, 0, 1],
        MvexRegMemConv::RegSwizzleDacb => [1, 2, 0, 3],
        MvexRegMemConv::RegSwizzleAaaa => [0, 0, 0, 0],
        MvexRegMemConv::RegSwizzleBbbb => [1, 1, 1, 1],
        MvexRegMemConv::RegSwizzleCccc => [2, 2, 2, 2],
        MvexRegMemConv::RegSwizzleDddd => [3, 3, 3, 3],
        _ => [0, 1, 2, 3],
    };
    lanes(|lane| v[((lane & !3) + pattern[(lane & 3) as usize]) as usize])
}

fn swizzle64(v: [u64; 8], conv: MvexRegMemConv) -> [u64; 8] {
    let pattern: [u32; 4] = match conv {
        MvexRegMemConv::RegSwizzleCdab => [1, 0, 3, 2],
        MvexRegMemConv::RegSwizzleBadc => [2, 3, 0, 1],
        MvexRegMemConv::RegSwizzleDacb => [1, 2, 0, 3],
        MvexRegMemConv::RegSwizzleAaaa => [0, 0, 0, 0],
        MvexRegMemConv::RegSwizzleBbbb => [1, 1, 1, 1],
        MvexRegMemConv::RegSwizzleCccc => [2, 2, 2, 2],
        MvexRegMemConv::RegSwizzleDddd => [3, 3, 3, 3],
        _ => [0, 1, 2, 3],
    };
    lanes64(|lane| v[((lane & !3) + pattern[(lane & 3) as usize]) as usize])
}

/// Si32 memory up-conversion of `bytes` (KNC ISA Table 2.5).
fn upconv32(bytes: &[u8], conv: Option<MvexRegMemConv>) -> [u32; 16] {
    let dword = |i: usize| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap());
    let word = |i: usize| u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
    lanes(|lane| {
        let l = lane as usize;
        match conv {
            None => dword(l),
            Some(MvexRegMemConv::MemConvBroadcast1) => dword(0),
            Some(MvexRegMemConv::MemConvBroadcast4) => dword(l & 3),
            Some(MvexRegMemConv::MemConvUint8) => u32::from(bytes[l]),
            Some(MvexRegMemConv::MemConvSint8) => bytes[l] as i8 as i32 as u32,
            Some(MvexRegMemConv::MemConvUint16) => u32::from(word(l)),
            Some(MvexRegMemConv::MemConvSint16) => word(l) as i16 as i32 as u32,
            Some(other) => panic!("not an Si32 conversion: {other:?}"),
        }
    })
}

fn merge(mask: u64, new: [u32; 16], old: [u32; 16]) -> [u32; 16] {
    lanes(|lane| {
        if mask & (1 << lane) != 0 {
            new[lane as usize]
        } else {
            old[lane as usize]
        }
    })
}

/// One Si32 source shape: register (optionally swizzled) or memory (optionally converted).
#[derive(Clone, Copy, Debug)]
enum Source {
    Reg(MvexRegMemConv),
    Mem(Option<MvexRegMemConv>),
}

const SOURCES: [Source; 4] = [
    Source::Reg(MvexRegMemConv::RegSwizzleNone),
    Source::Reg(MvexRegMemConv::RegSwizzleDacb),
    Source::Mem(Some(MvexRegMemConv::MemConvSint16)),
    Source::Mem(Some(MvexRegMemConv::MemConvUint8)),
];

fn source_value(machine: &mut Machine, source: Source, reg: u32) -> [u32; 16] {
    let bytes = memory_bytes();
    machine.set_gpr(0, MEM);
    machine.write_memory(MEM, &bytes);
    match source {
        Source::Reg(conv) => swizzle32(machine.zmm_u32(reg), conv),
        Source::Mem(conv) => upconv32(&bytes, conv),
    }
}

fn source_conv(source: Source) -> Option<MvexRegMemConv> {
    match source {
        Source::Reg(conv) => Some(conv),
        Source::Mem(conv) => conv,
    }
}

/// `zmm1{k3} <- f(zmm2, Si32(zmm3/m))` for every source shape.
fn check_i32_binop(code: Code, mnemonic: &str, f: impl Fn(u32, u32) -> u32) {
    for source in SOURCES {
        let mut machine = Machine::new();
        machine.set_zmm_u32(1, data(1));
        machine.set_zmm_u32(2, data(2));
        machine.set_zmm_u32(3, data(3));
        machine.set_k(3, 0xB5E7);
        let src = source_value(&mut machine, source, 3);
        let instruction = match source {
            Source::Reg(_) => {
                Instruction::with3(code, Register::ZMM1, Register::ZMM2, Register::ZMM3)
            }
            Source::Mem(_) => Instruction::with3(code, Register::ZMM1, Register::ZMM2, mem()),
        }
        .unwrap();
        let bytes = finish(instruction, Register::K3, source_conv(source));
        assert_eq!(machine.run_ok(&bytes), mnemonic);
        let a = data(2);
        let expected = merge(
            0xB5E7,
            lanes(|l| f(a[l as usize], src[l as usize])),
            data(1),
        );
        assert_eq!(machine.zmm_u32(1), expected, "{mnemonic} {source:?}");
    }
}

/// Element-wise arithmetic, logic, multiply and min/max (KNC ISA pages
/// VPSUBD, VPSUBRD, VPANDD, VPANDND, VPORD, VPXORD, VPMULLD, VPMULHD,
/// VPMULHUD, VPMINSD, VPMINUD, VPMAXSD, VPMAXUD).
#[test]
fn knc_i32_elementwise_binops() {
    check_i32_binop(Code::MVEX_Vpsubd_zmm_k1_zmm_zmmmt, "KNC_VPSUBD", |a, b| {
        a.wrapping_sub(b)
    });
    check_i32_binop(
        Code::MVEX_Vpsubrd_zmm_k1_zmm_zmmmt,
        "KNC_VPSUBRD",
        |a, b| b.wrapping_sub(a),
    );
    check_i32_binop(Code::MVEX_Vpandd_zmm_k1_zmm_zmmmt, "KNC_VPANDD", |a, b| {
        a & b
    });
    check_i32_binop(
        Code::MVEX_Vpandnd_zmm_k1_zmm_zmmmt,
        "KNC_VPANDND",
        |a, b| !a & b,
    );
    check_i32_binop(Code::MVEX_Vpord_zmm_k1_zmm_zmmmt, "KNC_VPORD", |a, b| a | b);
    check_i32_binop(Code::MVEX_Vpxord_zmm_k1_zmm_zmmmt, "KNC_VPXORD", |a, b| {
        a ^ b
    });
    check_i32_binop(
        Code::MVEX_Vpmulld_zmm_k1_zmm_zmmmt,
        "KNC_VPMULLD",
        |a, b| a.wrapping_mul(b),
    );
    check_i32_binop(
        Code::MVEX_Vpmulhd_zmm_k1_zmm_zmmmt,
        "KNC_VPMULHD",
        |a, b| ((i64::from(a as i32) * i64::from(b as i32)) >> 32) as u32,
    );
    check_i32_binop(
        Code::MVEX_Vpmulhud_zmm_k1_zmm_zmmmt,
        "KNC_VPMULHUD",
        |a, b| ((u64::from(a) * u64::from(b)) >> 32) as u32,
    );
    check_i32_binop(
        Code::MVEX_Vpminsd_zmm_k1_zmm_zmmmt,
        "KNC_VPMINSD",
        |a, b| (a as i32).min(b as i32) as u32,
    );
    check_i32_binop(
        Code::MVEX_Vpminud_zmm_k1_zmm_zmmmt,
        "KNC_VPMINUD",
        |a, b| a.min(b),
    );
    check_i32_binop(
        Code::MVEX_Vpmaxsd_zmm_k1_zmm_zmmmt,
        "KNC_VPMAXSD",
        |a, b| (a as i32).max(b as i32) as u32,
    );
    check_i32_binop(
        Code::MVEX_Vpmaxud_zmm_k1_zmm_zmmmt,
        "KNC_VPMAXUD",
        |a, b| a.max(b),
    );
    // Variable shifts: counts above 31 (including "negative" ones) zero or sign-fill.
    let shl = |a: u32, b: u32| if b < 32 { a << b } else { 0 };
    let shr = |a: u32, b: u32| if b < 32 { a >> b } else { 0 };
    let sar = |a: u32, b: u32| ((a as i32) >> b.min(31)) as u32;
    check_i32_binop(Code::MVEX_Vpsllvd_zmm_k1_zmm_zmmmt, "KNC_VPSLLVD", shl);
    check_i32_binop(Code::MVEX_Vpsrlvd_zmm_k1_zmm_zmmmt, "KNC_VPSRLVD", shr);
    check_i32_binop(Code::MVEX_Vpsravd_zmm_k1_zmm_zmmmt, "KNC_VPSRAVD", sar);
}

/// Variable shifts with in-range counts in every lane (the binop data above
/// mostly exercises the out-of-range arm).
#[test]
fn knc_variable_shifts_in_range_counts() {
    type Shift = fn(u32, u32) -> u32;
    let cases: [(Code, &str, Shift); 3] = [
        (
            Code::MVEX_Vpsllvd_zmm_k1_zmm_zmmmt,
            "KNC_VPSLLVD",
            |a, b| a << b,
        ),
        (
            Code::MVEX_Vpsrlvd_zmm_k1_zmm_zmmmt,
            "KNC_VPSRLVD",
            |a, b| a >> b,
        ),
        (
            Code::MVEX_Vpsravd_zmm_k1_zmm_zmmmt,
            "KNC_VPSRAVD",
            |a, b| ((a as i32) >> b) as u32,
        ),
    ];
    for (code, mnemonic, f) in cases {
        let mut machine = Machine::new();
        let values = lanes(|lane| 0x8765_4321u32.rotate_left(lane));
        let counts = lanes(|lane| [0, 1, 7, 31][(lane & 3) as usize]);
        machine.set_zmm_u32(2, values);
        machine.set_zmm_u32(3, counts);
        let instruction =
            Instruction::with3(code, Register::ZMM1, Register::ZMM2, Register::ZMM3).unwrap();
        let bytes = finish(
            instruction,
            Register::None,
            Some(MvexRegMemConv::RegSwizzleBadc),
        );
        assert_eq!(machine.run_ok(&bytes), mnemonic);
        let counts = swizzle32(counts, MvexRegMemConv::RegSwizzleBadc);
        assert_eq!(
            machine.zmm_u32(1),
            lanes(|l| f(values[l as usize], counts[l as usize])),
            "{mnemonic}"
        );
    }
}

/// VPMADD231D: zmm1 <- zmm2 * Si32 + zmm1; VPMADD233D: zmm2 * t3[base+1] + t3[base]
/// with only the identity and {4to16} source forms.
#[test]
fn knc_integer_multiply_add() {
    check_i32_madd231();
    for source in [
        Source::Reg(MvexRegMemConv::RegSwizzleNone),
        Source::Mem(None),
        Source::Mem(Some(MvexRegMemConv::MemConvBroadcast4)),
    ] {
        let mut machine = Machine::new();
        machine.set_zmm_u32(1, data(4));
        machine.set_zmm_u32(2, data(5));
        machine.set_zmm_u32(3, data(6));
        machine.set_k(1, 0x7FFE);
        let t3 = source_value(&mut machine, source, 3);
        let instruction = match source {
            Source::Reg(_) => Instruction::with3(
                Code::MVEX_Vpmadd233d_zmm_k1_zmm_zmmmt,
                Register::ZMM1,
                Register::ZMM2,
                Register::ZMM3,
            ),
            Source::Mem(_) => Instruction::with3(
                Code::MVEX_Vpmadd233d_zmm_k1_zmm_zmmmt,
                Register::ZMM1,
                Register::ZMM2,
                mem(),
            ),
        }
        .unwrap();
        let bytes = finish(instruction, Register::K1, source_conv(source));
        assert_eq!(machine.run_ok(&bytes), "KNC_VPMADD233D");
        let a = data(5);
        let new = lanes(|l| {
            let base = (l & !3) as usize;
            a[l as usize]
                .wrapping_mul(t3[base + 1])
                .wrapping_add(t3[base])
        });
        assert_eq!(
            machine.zmm_u32(1),
            merge(0x7FFE, new, data(4)),
            "{source:?}"
        );
    }
}

fn check_i32_madd231() {
    for source in SOURCES {
        let mut machine = Machine::new();
        machine.set_zmm_u32(1, data(7));
        machine.set_zmm_u32(2, data(8));
        machine.set_zmm_u32(3, data(9));
        machine.set_k(2, 0xF00F);
        let src = source_value(&mut machine, source, 3);
        let instruction = match source {
            Source::Reg(_) => Instruction::with3(
                Code::MVEX_Vpmadd231d_zmm_k1_zmm_zmmmt,
                Register::ZMM1,
                Register::ZMM2,
                Register::ZMM3,
            ),
            Source::Mem(_) => Instruction::with3(
                Code::MVEX_Vpmadd231d_zmm_k1_zmm_zmmmt,
                Register::ZMM1,
                Register::ZMM2,
                mem(),
            ),
        }
        .unwrap();
        let bytes = finish(instruction, Register::K2, source_conv(source));
        assert_eq!(machine.run_ok(&bytes), "KNC_VPMADD231D");
        let (a, c) = (data(8), data(7));
        let new = lanes(|l| {
            a[l as usize]
                .wrapping_mul(src[l as usize])
                .wrapping_add(c[l as usize])
        });
        assert_eq!(machine.zmm_u32(1), merge(0xF00F, new, c), "{source:?}");
    }
}

/// Immediate shifts of Si32(zmm2/m) (KNC ISA VPSLLD/VPSRLD/VPSRAD): counts
/// above 31 give 0 / the sign fill.
#[test]
fn knc_immediate_shifts() {
    type Shift = fn(u32, u32) -> u32;
    let cases: [(Code, &str, Shift); 3] = [
        (Code::MVEX_Vpslld_zmm_k1_zmmmt_imm8, "KNC_VPSLLD", |a, n| {
            if n < 32 {
                a << n
            } else {
                0
            }
        }),
        (Code::MVEX_Vpsrld_zmm_k1_zmmmt_imm8, "KNC_VPSRLD", |a, n| {
            if n < 32 {
                a >> n
            } else {
                0
            }
        }),
        (Code::MVEX_Vpsrad_zmm_k1_zmmmt_imm8, "KNC_VPSRAD", |a, n| {
            ((a as i32) >> n.min(31)) as u32
        }),
    ];
    for (code, mnemonic, f) in cases {
        for count in [0u32, 5, 31, 32, 200] {
            for source in SOURCES {
                let mut machine = Machine::new();
                machine.set_zmm_u32(1, data(10));
                machine.set_zmm_u32(2, data(11));
                machine.set_k(4, 0x3CC3);
                let src = source_value(&mut machine, source, 2);
                let instruction = match source {
                    Source::Reg(_) => {
                        Instruction::with3(code, Register::ZMM1, Register::ZMM2, count)
                    }
                    Source::Mem(_) => Instruction::with3(code, Register::ZMM1, mem(), count),
                }
                .unwrap();
                let bytes = finish(instruction, Register::K4, source_conv(source));
                assert_eq!(machine.run_ok(&bytes), mnemonic);
                let new = lanes(|l| f(src[l as usize], count));
                assert_eq!(
                    machine.zmm_u32(1),
                    merge(0x3CC3, new, data(10)),
                    "{mnemonic} {count} {source:?}"
                );
            }
        }
    }
}

/// Int64 logic over Si64 sources (Table 2.3 swizzles, {1to8}, {4to8}) under
/// the low eight mask bits.
#[test]
fn knc_i64_logic() {
    type Logic = fn(u64, u64) -> u64;
    let cases: [(Code, &str, Logic); 4] = [
        (Code::MVEX_Vpandq_zmm_k1_zmm_zmmmt, "KNC_VPANDQ", |a, b| {
            a & b
        }),
        (
            Code::MVEX_Vpandnq_zmm_k1_zmm_zmmmt,
            "KNC_VPANDNQ",
            |a, b| !a & b,
        ),
        (Code::MVEX_Vporq_zmm_k1_zmm_zmmmt, "KNC_VPORQ", |a, b| a | b),
        (Code::MVEX_Vpxorq_zmm_k1_zmm_zmmmt, "KNC_VPXORQ", |a, b| {
            a ^ b
        }),
    ];
    let bytes = memory_bytes();
    let qword = |i: usize| u64::from_le_bytes(bytes[8 * i..8 * i + 8].try_into().unwrap());
    let old = lanes64(|l| 0x1111_1111_1111_1111 * u64::from(l + 1));
    let lhs = lanes64(|l| 0xF0F0_3C3C_A5A5_0FF0u64.rotate_left(7 * l));
    let reg = lanes64(|l| 0x0123_4567_89AB_CDEFu64.rotate_right(5 * l) ^ u64::from(l));
    let shapes: [(Source, [u64; 8]); 5] = [
        (Source::Reg(MvexRegMemConv::RegSwizzleNone), reg),
        (
            Source::Reg(MvexRegMemConv::RegSwizzleBadc),
            swizzle64(reg, MvexRegMemConv::RegSwizzleBadc),
        ),
        (
            Source::Reg(MvexRegMemConv::RegSwizzleDacb),
            swizzle64(reg, MvexRegMemConv::RegSwizzleDacb),
        ),
        (
            Source::Mem(Some(MvexRegMemConv::MemConvBroadcast1)),
            lanes64(|_| qword(0)),
        ),
        (
            Source::Mem(Some(MvexRegMemConv::MemConvBroadcast4)),
            lanes64(|l| qword((l & 3) as usize)),
        ),
    ];
    for (code, mnemonic, f) in cases {
        for (source, src) in shapes {
            let mut machine = Machine::new();
            machine.set_gpr(0, MEM);
            machine.write_memory(MEM, &bytes);
            machine.set_zmm_u64(1, old);
            machine.set_zmm_u64(2, lhs);
            machine.set_zmm_u64(3, reg);
            machine.set_k(5, 0xFF5A);
            let instruction = match source {
                Source::Reg(_) => {
                    Instruction::with3(code, Register::ZMM1, Register::ZMM2, Register::ZMM3)
                }
                Source::Mem(_) => Instruction::with3(code, Register::ZMM1, Register::ZMM2, mem()),
            }
            .unwrap();
            let encoded = finish(instruction, Register::K5, source_conv(source));
            assert_eq!(machine.run_ok(&encoded), mnemonic);
            let expected = lanes64(|l| {
                if 0x5A & (1 << l) != 0 {
                    f(lhs[l as usize], src[l as usize])
                } else {
                    old[l as usize]
                }
            });
            assert_eq!(machine.zmm_u64(1), expected, "{mnemonic} {source:?}");
        }
    }
}

fn run_k_dest(
    code: Code,
    imm: Option<u32>,
    source: Source,
    mask: Register,
    mask_value: u64,
) -> (Machine, [u32; 16], [u32; 16]) {
    let mut machine = Machine::new();
    let lhs = lanes(|l| [5u32, 0xFFFF_FFF0, 0x8000_0000, 7][(l & 3) as usize].wrapping_add(l / 4));
    let reg = lanes(|l| {
        [5u32, 3, 0x7FFF_FFFF, 0xFFFF_FFF0][((l + l / 4) & 3) as usize].wrapping_add(l / 4)
    });
    machine.set_zmm_u32(1, lhs);
    machine.set_zmm_u32(2, reg);
    machine.set_k(2, 0xFFFF_FFFF_FFFF_FFFF);
    machine.set_k(6, mask_value);
    let src = source_value(&mut machine, source, 2);
    let instruction = match (source, imm) {
        (Source::Reg(_), None) => {
            Instruction::with3(code, Register::K2, Register::ZMM1, Register::ZMM2)
        }
        (Source::Mem(_), None) => Instruction::with3(code, Register::K2, Register::ZMM1, mem()),
        (Source::Reg(_), Some(imm)) => {
            Instruction::with4(code, Register::K2, Register::ZMM1, Register::ZMM2, imm)
        }
        (Source::Mem(_), Some(imm)) => {
            Instruction::with4(code, Register::K2, Register::ZMM1, mem(), imm)
        }
    }
    .unwrap();
    let bytes = finish(instruction, mask, source_conv(source));
    machine.run_ok(&bytes);
    (machine, lhs, src)
}

fn pack(mask: u64, f: impl Fn(usize) -> bool) -> u64 {
    (0..16).filter(|&l| f(l)).fold(0u64, |k, l| k | (1 << l)) & mask & 0xFFFF
}

/// Compares and tests into k2 under k1: disabled elements are 0 (not
/// merged), bits 63:16 are 0, every VPCMPD/VPCMPUD immediate including the
/// ignored IMM8[7:3].
#[test]
fn knc_compare_into_mask() {
    type Predicate = fn(u32, u32) -> bool;
    let fixed: [(Code, Predicate); 4] = [
        (Code::MVEX_Vpcmpeqd_kr_k1_zmm_zmmmt, |a, b| a == b),
        (Code::MVEX_Vpcmpgtd_kr_k1_zmm_zmmmt, |a, b| {
            (a as i32) > (b as i32)
        }),
        (Code::MVEX_Vpcmpltd_kr_k1_zmm_zmmmt, |a, b| {
            (a as i32) < (b as i32)
        }),
        (Code::MVEX_Vptestmd_kr_k1_zmm_zmmmt, |a, b| a & b != 0),
    ];
    for (mask, mask_value) in [
        (Register::K6, 0xFFFF_0000_9F3Cu64),
        (Register::None, u64::MAX),
    ] {
        for source in SOURCES {
            for (code, f) in fixed {
                let (machine, a, b) = run_k_dest(code, None, source, mask, mask_value);
                let expected = pack(mask_value, |l| f(a[l], b[l]));
                assert_eq!(machine.k(2), expected, "{code:?} {source:?} {mask:?}");
            }
            for imm in 0u32..8 {
                for high in [0u32, 0xF8] {
                    let signed: Option<fn(i32, i32) -> bool> = match imm {
                        0 => Some(|a, b| a == b),
                        1 => Some(|a, b| a < b),
                        2 => Some(|a, b| a <= b),
                        4 => Some(|a, b| a != b),
                        5 => Some(|a, b| a >= b),
                        6 => Some(|a, b| a > b),
                        _ => None,
                    };
                    let unsigned: Option<fn(u32, u32) -> bool> = match imm {
                        0 => Some(|a, b| a == b),
                        1 => Some(|a, b| a < b),
                        2 => Some(|a, b| a <= b),
                        4 => Some(|a, b| a != b),
                        5 => Some(|a, b| a >= b),
                        6 => Some(|a, b| a > b),
                        _ => None,
                    };
                    let (machine, a, b) = run_k_dest(
                        Code::MVEX_Vpcmpd_kr_k1_zmm_zmmmt_imm8,
                        Some(imm | high),
                        source,
                        mask,
                        mask_value,
                    );
                    match signed {
                        Some(f) => assert_eq!(
                            machine.k(2),
                            pack(mask_value, |l| f(a[l] as i32, b[l] as i32)),
                            "vpcmpd {imm} {source:?}"
                        ),
                        // Reserved selector: unspecified enabled bits, disabled bits 0.
                        None => assert_eq!(
                            machine.k(2) & !(mask_value & 0xFFFF),
                            0,
                            "vpcmpd reserved {imm}"
                        ),
                    }
                    let (machine, a, b) = run_k_dest(
                        Code::MVEX_Vpcmpud_kr_k1_zmm_zmmmt_imm8,
                        Some(imm | high),
                        source,
                        mask,
                        mask_value,
                    );
                    match unsigned {
                        Some(f) => assert_eq!(
                            machine.k(2),
                            pack(mask_value, |l| f(a[l], b[l])),
                            "vpcmpud {imm} {source:?}"
                        ),
                        None => assert_eq!(
                            machine.k(2) & !(mask_value & 0xFFFF),
                            0,
                            "vpcmpud reserved {imm}"
                        ),
                    }
                }
            }
        }
    }
}

/// VPBLENDMD/VPBLENDMQ select Si32/Si64 where k1 is set (or there is no
/// mask) and zmm2 elsewhere: every element is written.
#[test]
fn knc_blend_by_mask() {
    for (mask, mask_value) in [(Register::K7, 0x1234u64), (Register::None, u64::MAX)] {
        for source in SOURCES {
            let mut machine = Machine::new();
            machine.set_zmm_u32(1, data(20));
            machine.set_zmm_u32(2, data(21));
            machine.set_zmm_u32(3, data(22));
            machine.set_k(7, mask_value);
            let src = source_value(&mut machine, source, 3);
            let code = Code::MVEX_Vpblendmd_zmm_k1_zmm_zmmmt;
            let instruction = match source {
                Source::Reg(_) => {
                    Instruction::with3(code, Register::ZMM1, Register::ZMM2, Register::ZMM3)
                }
                Source::Mem(_) => Instruction::with3(code, Register::ZMM1, Register::ZMM2, mem()),
            }
            .unwrap();
            assert_eq!(
                machine.run_ok(&finish(instruction, mask, source_conv(source))),
                "KNC_VPBLENDMD"
            );
            assert_eq!(
                machine.zmm_u32(1),
                merge(mask_value, src, data(21)),
                "{source:?} {mask:?}"
            );
        }
        let mut machine = Machine::new();
        let reg = lanes64(|l| 0xABCD_0000_0000_0000 | u64::from(l));
        let lhs = lanes64(|l| 0x1000 + u64::from(l));
        machine.set_zmm_u64(1, lanes64(|_| 0xDEAD));
        machine.set_zmm_u64(2, lhs);
        machine.set_zmm_u64(3, reg);
        machine.set_k(7, mask_value);
        let instruction = Instruction::with3(
            Code::MVEX_Vpblendmq_zmm_k1_zmm_zmmmt,
            Register::ZMM1,
            Register::ZMM2,
            Register::ZMM3,
        )
        .unwrap();
        let bytes = finish(instruction, mask, Some(MvexRegMemConv::RegSwizzleCdab));
        assert_eq!(machine.run_ok(&bytes), "KNC_VPBLENDMQ");
        let src = swizzle64(reg, MvexRegMemConv::RegSwizzleCdab);
        let expected = lanes64(|l| {
            if mask_value & (1 << l) != 0 {
                src[l as usize]
            } else {
                lhs[l as usize]
            }
        });
        assert_eq!(machine.zmm_u64(1), expected, "{mask:?}");
    }
}

/// VPERMD, VPSHUFD, VPERMF32X4 and VALIGND (no SwizzUpConv) on register and
/// memory sources under a merge mask.
#[test]
fn knc_permutes() {
    let bytes = memory_bytes();
    let memory = upconv32(&bytes, None);
    for memory_form in [false, true] {
        let table = data(30);
        // VPERMD: index = zmm2[n] & 15.
        let mut machine = Machine::new();
        machine.set_gpr(0, MEM);
        machine.write_memory(MEM, &bytes);
        machine.set_zmm_u32(1, data(31));
        let controls = lanes(|l| (l * 7 + 3) | (0xABC0 << 4));
        machine.set_zmm_u32(2, controls);
        machine.set_zmm_u32(3, table);
        machine.set_k(1, 0xEEEE);
        let src = if memory_form { memory } else { table };
        let instruction = if memory_form {
            Instruction::with3(
                Code::MVEX_Vpermd_zmm_k1_zmm_zmmmt,
                Register::ZMM1,
                Register::ZMM2,
                mem(),
            )
        } else {
            Instruction::with3(
                Code::MVEX_Vpermd_zmm_k1_zmm_zmmmt,
                Register::ZMM1,
                Register::ZMM2,
                Register::ZMM3,
            )
        }
        .unwrap();
        assert_eq!(
            machine.run_ok(&finish(instruction, Register::K1, None)),
            "KNC_VPERMD"
        );
        let new = lanes(|l| src[(controls[l as usize] & 15) as usize]);
        assert_eq!(
            machine.zmm_u32(1),
            merge(0xEEEE, new, data(31)),
            "vpermd mem={memory_form}"
        );

        for imm in [0x1Bu32, 0xE4, 0x4E, 0x93] {
            // VPSHUFD
            let mut machine = Machine::new();
            machine.set_gpr(0, MEM);
            machine.write_memory(MEM, &bytes);
            machine.set_zmm_u32(1, data(32));
            machine.set_zmm_u32(2, table);
            machine.set_k(1, 0x0FF0);
            let instruction = if memory_form {
                Instruction::with3(
                    Code::MVEX_Vpshufd_zmm_k1_zmmmt_imm8,
                    Register::ZMM1,
                    mem(),
                    imm,
                )
            } else {
                Instruction::with3(
                    Code::MVEX_Vpshufd_zmm_k1_zmmmt_imm8,
                    Register::ZMM1,
                    Register::ZMM2,
                    imm,
                )
            }
            .unwrap();
            assert_eq!(
                machine.run_ok(&finish(instruction, Register::K1, None)),
                "KNC_VPSHUFD"
            );
            let new = lanes(|l| src[(4 * (l >> 2) + ((imm >> (2 * (l & 3))) & 3)) as usize]);
            assert_eq!(
                machine.zmm_u32(1),
                merge(0x0FF0, new, data(32)),
                "vpshufd {imm:#x}"
            );

            // VPERMF32X4
            let mut machine = Machine::new();
            machine.set_gpr(0, MEM);
            machine.write_memory(MEM, &bytes);
            machine.set_zmm_u32(1, data(33));
            machine.set_zmm_u32(2, table);
            machine.set_k(1, 0xF0F1);
            let instruction = if memory_form {
                Instruction::with3(
                    Code::MVEX_Vpermf32x4_zmm_k1_zmmmt_imm8,
                    Register::ZMM1,
                    mem(),
                    imm,
                )
            } else {
                Instruction::with3(
                    Code::MVEX_Vpermf32x4_zmm_k1_zmmmt_imm8,
                    Register::ZMM1,
                    Register::ZMM2,
                    imm,
                )
            }
            .unwrap();
            assert_eq!(
                machine.run_ok(&finish(instruction, Register::K1, None)),
                "KNC_VPERMF32X4"
            );
            let new = lanes(|l| src[(4 * ((imm >> (2 * (l >> 2))) & 3) + (l & 3)) as usize]);
            assert_eq!(
                machine.zmm_u32(1),
                merge(0xF0F1, new, data(33)),
                "vpermf32x4 {imm:#x}"
            );
        }

        // VALIGND: SHIFT = imm8[3:0] (0x13 shifts by 3).
        for imm in [0u32, 1, 5, 15, 0x13] {
            let mut machine = Machine::new();
            machine.set_gpr(0, MEM);
            machine.write_memory(MEM, &bytes);
            let high = data(34);
            machine.set_zmm_u32(1, data(35));
            machine.set_zmm_u32(2, high);
            machine.set_zmm_u32(3, table);
            machine.set_k(1, 0xBFFD);
            let instruction = if memory_form {
                Instruction::with4(
                    Code::MVEX_Valignd_zmm_k1_zmm_zmmmt_imm8,
                    Register::ZMM1,
                    Register::ZMM2,
                    mem(),
                    imm,
                )
            } else {
                Instruction::with4(
                    Code::MVEX_Valignd_zmm_k1_zmm_zmmmt_imm8,
                    Register::ZMM1,
                    Register::ZMM2,
                    Register::ZMM3,
                    imm,
                )
            }
            .unwrap();
            assert_eq!(
                machine.run_ok(&finish(instruction, Register::K1, None)),
                "KNC_VALIGND"
            );
            let shift = imm & 15;
            let new = lanes(|l| {
                let index = (l + shift) as usize;
                if index < 16 {
                    src[index]
                } else {
                    high[index - 16]
                }
            });
            assert_eq!(
                machine.zmm_u32(1),
                merge(0xBFFD, new, data(35)),
                "valignd {imm:#x} mem={memory_form}"
            );
        }
    }
}

/// Carry/borrow into k2 (KNC ISA VPADCD, VPADDSETCD, VPSBBD, VPSBBRD,
/// VPSUBSETBD, VPSUBRSETBD): k2 is the carry-in where the page reads it and
/// the carry/borrow-out for every enabled element; disabled elements keep
/// both their zmm1 element and their k2 bit.
#[test]
fn knc_carry_and_borrow_into_mask() {
    type Step = fn(u32, u32, u32) -> (u32, bool);
    let cases: [(Code, &str, Step); 6] = [
        (
            Code::MVEX_Vpadcd_zmm_k1_kr_zmmmt,
            "KNC_VPADCD",
            |d, s, c| {
                let wide = u64::from(d) + u64::from(s) + u64::from(c);
                (wide as u32, wide >> 32 != 0)
            },
        ),
        (
            Code::MVEX_Vpaddsetcd_zmm_k1_kr_zmmmt,
            "KNC_VPADDSETCD",
            |d, s, _| {
                let (r, c) = d.overflowing_add(s);
                (r, c)
            },
        ),
        (
            Code::MVEX_Vpsbbd_zmm_k1_kr_zmmmt,
            "KNC_VPSBBD",
            |d, s, c| {
                let wide = i64::from(d) - i64::from(c) - i64::from(s);
                (wide as u32, wide < 0)
            },
        ),
        (
            Code::MVEX_Vpsbbrd_zmm_k1_kr_zmmmt,
            "KNC_VPSBBRD",
            |d, s, c| {
                let wide = i64::from(s) - i64::from(c) - i64::from(d);
                (wide as u32, wide < 0)
            },
        ),
        (
            Code::MVEX_Vpsubsetbd_zmm_k1_kr_zmmmt,
            "KNC_VPSUBSETBD",
            |d, s, _| d.overflowing_sub(s),
        ),
        (
            Code::MVEX_Vpsubrsetbd_zmm_k1_kr_zmmmt,
            "KNC_VPSUBRSETBD",
            |d, s, _| s.overflowing_sub(d),
        ),
    ];
    let old = lanes(|l| [0xFFFF_FFFFu32, 0, 5, 0x8000_0000][(l & 3) as usize].wrapping_add(l / 8));
    let reg = lanes(|l| [1u32, 0, 5, 0x8000_0000, 0xFFFF_FFFF][(l % 5) as usize]);
    for (code, mnemonic, step) in cases {
        for source in [
            Source::Reg(MvexRegMemConv::RegSwizzleNone),
            Source::Reg(MvexRegMemConv::RegSwizzleCdab),
            Source::Mem(Some(MvexRegMemConv::MemConvSint8)),
            Source::Mem(Some(MvexRegMemConv::MemConvBroadcast1)),
        ] {
            for (mask, mask_value) in [(Register::K3, 0x00FF_7BDEu64), (Register::None, u64::MAX)] {
                let carry_in = 0xA5C3u64;
                let mut machine = Machine::new();
                machine.set_zmm_u32(1, old);
                machine.set_zmm_u32(3, reg);
                machine.set_k(2, carry_in);
                machine.set_k(3, mask_value);
                let src = source_value(&mut machine, source, 3);
                let instruction = match source {
                    Source::Reg(_) => {
                        Instruction::with3(code, Register::ZMM1, Register::K2, Register::ZMM3)
                    }
                    Source::Mem(_) => Instruction::with3(code, Register::ZMM1, Register::K2, mem()),
                }
                .unwrap();
                assert_eq!(
                    machine.run_ok(&finish(instruction, mask, source_conv(source))),
                    mnemonic
                );
                let enabled = mask_value & 0xFFFF;
                let mut zmm = old;
                let mut k = carry_in & !enabled;
                for l in 0..16 {
                    if enabled & (1 << l) != 0 {
                        let (r, c) = step(old[l], src[l], ((carry_in >> l) & 1) as u32);
                        zmm[l] = r;
                        k |= u64::from(c) << l;
                    }
                }
                assert_eq!(machine.zmm_u32(1), zmm, "{mnemonic} {source:?} {mask:?}");
                assert_eq!(machine.k(2), k & 0xFFFF, "{mnemonic} {source:?} {mask:?}");
            }
        }
    }
}

/// The carry operand may name the write-mask register itself: the mask is
/// read before the carry-out replaces it.
#[test]
fn knc_carry_mask_aliases_write_mask() {
    let mut machine = Machine::new();
    machine.set_zmm_u32(1, lanes(|_| 0xFFFF_FFFF));
    machine.set_zmm_u32(3, lanes(|l| l & 1));
    machine.set_k(4, 0x00F3);
    let instruction = Instruction::with3(
        Code::MVEX_Vpadcd_zmm_k1_kr_zmmmt,
        Register::ZMM1,
        Register::K4,
        Register::ZMM3,
    )
    .unwrap();
    assert_eq!(
        machine.run_ok(&finish(instruction, Register::K4, None)),
        "KNC_VPADCD"
    );
    // Enabled lanes add 0xFFFFFFFF + (l & 1) + 1 (carry-in = enabled bit).
    let expected = merge(0x00F3, lanes(|l| l & 1), lanes(|_| 0xFFFF_FFFF));
    assert_eq!(machine.zmm_u32(1), expected);
    assert_eq!(machine.k(4), 0x00F3);
}

/// VPADDSETSD: zmm1{k1} <- zmm2 + Si32; k1[n] <- sign of each enabled sum,
/// disabled k1 bits stay 0.
#[test]
fn knc_add_set_sign_into_write_mask() {
    for source in SOURCES {
        let mut machine = Machine::new();
        machine.set_zmm_u32(1, data(40));
        machine.set_zmm_u32(2, data(41));
        machine.set_zmm_u32(3, data(42));
        machine.set_k(5, 0x0000_0001_6DB6);
        let src = source_value(&mut machine, source, 3);
        let code = Code::MVEX_Vpaddsetsd_zmm_k1_zmm_zmmmt;
        let instruction = match source {
            Source::Reg(_) => {
                Instruction::with3(code, Register::ZMM1, Register::ZMM2, Register::ZMM3)
            }
            Source::Mem(_) => Instruction::with3(code, Register::ZMM1, Register::ZMM2, mem()),
        }
        .unwrap();
        assert_eq!(
            machine.run_ok(&finish(instruction, Register::K5, source_conv(source))),
            "KNC_VPADDSETSD"
        );
        let a = data(41);
        let sums = lanes(|l| a[l as usize].wrapping_add(src[l as usize]));
        assert_eq!(
            machine.zmm_u32(1),
            merge(0x6DB6, sums, data(40)),
            "{source:?}"
        );
        assert_eq!(
            machine.k(5),
            pack(0x6DB6, |l| sums[l] >> 31 != 0),
            "{source:?}"
        );
    }
}
