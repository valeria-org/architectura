//! Concrete execution of the Knights Corner VSIB gather, scatter and
//! gather/scatter-prefetch routes (`archsem-x86/semantics/knc_gather.asem`).
//!
//! SELECT_SUBSET is the declared choice keyed 9192 (gathers), 9193 (scatters)
//! and 9194 (prefetches); scripting it to all ones selects the whole write
//! mask, while the unscripted default (zero) selects only the guaranteed least
//! significant active element.

#[path = "support/knc.rs"]
mod knc;

use iced_x86::{Code, Instruction, MemoryOperand, MvexRegMemConv, Register};
use knc::{encode, Machine, Outcome};

const GATHER_KEY: u64 = 9192;
const SCATTER_KEY: u64 = 9193;
const PREFETCH_KEY: u64 = 9194;
const MXCSR_IE: u32 = 1 << 0;
const MXCSR_PE: u32 = 1 << 5;

/// `[rax + zmm2*scale + disp]`.
fn vsib(scale: u32, displacement: i64) -> MemoryOperand {
    MemoryOperand::with_base_index_scale_displ_size(
        Register::RAX,
        Register::ZMM2,
        scale,
        displacement,
        if displacement == 0 { 0 } else { 1 },
    )
}

fn gather(code: Code, conv: Option<MvexRegMemConv>, scale: u32) -> Vec<u8> {
    let mut instruction = Instruction::with2(code, Register::ZMM1, vsib(scale, 0)).unwrap();
    instruction.set_op_mask(Register::K1);
    if let Some(conv) = conv {
        instruction.set_mvex_reg_mem_conv(conv);
    }
    encode(&instruction)
}

fn scatter(code: Code, conv: Option<MvexRegMemConv>, scale: u32) -> Vec<u8> {
    let mut instruction = Instruction::with2(code, vsib(scale, 0), Register::ZMM1).unwrap();
    instruction.set_op_mask(Register::K1);
    if let Some(conv) = conv {
        instruction.set_mvex_reg_mem_conv(conv);
    }
    encode(&instruction)
}

fn prefetch(code: Code, eviction_hint: bool) -> Vec<u8> {
    let mut instruction = Instruction::with1(code, vsib(4, 0)).unwrap();
    instruction.set_op_mask(Register::K1);
    instruction.set_is_mvex_eviction_hint(eviction_hint);
    encode(&instruction)
}

fn lanes(f: impl Fn(u32) -> u32) -> [u32; 16] {
    std::array::from_fn(|lane| f(lane as u32))
}

fn dword(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

const BASE: u64 = 0x9000;

/// 256 bytes of distinct data around `BASE` (from `BASE - 128`).
fn seeded_memory(machine: &mut Machine) -> Vec<u8> {
    let bytes: Vec<u8> = (0..256u32).map(|b| (b * 29 + 7) as u8).collect();
    machine.write_memory(BASE - 128, &bytes);
    bytes
}

/// Lane i gathers dword index `15 - 2i` (negative for i > 7) scaled by 4:
/// address BASE + 4*(15 - 2i), so the signed index really is sign-extended.
fn index_lanes() -> [u32; 16] {
    lanes(|lane| (15 - 2 * lane as i32) as u32)
}

fn gather_machine(k1: u64) -> (Machine, Vec<u8>) {
    let mut machine = Machine::new();
    let bytes = seeded_memory(&mut machine);
    machine.set_gpr(0, BASE);
    machine.set_zmm_u32(2, index_lanes());
    machine.set_zmm_u32(1, lanes(|lane| 0xdead_0000 | lane));
    machine.set_k(1, k1);
    (machine, bytes)
}

fn gathered_dword(bytes: &[u8], lane: u32) -> u32 {
    let offset = 128 + 4 * (15 - 2 * lane as i64);
    dword(bytes, offset as usize)
}

/// Full mask, the whole mask selected: every element is loaded through its
/// sign-extended scaled index and k1 ends all zero (KNC ISA p.484).
#[test]
fn vpgatherdd_full_mask_gathers_every_element_and_clears_k1() {
    let (mut machine, bytes) = gather_machine(0xffff);
    machine.set_choice(GATHER_KEY, 0xffff);
    let mnemonic = machine.run_ok(&gather(Code::MVEX_Vpgatherdd_zmm_k1_mvt, None, 4));
    assert_eq!(mnemonic, "KNC_VPGATHERDD");
    assert_eq!(
        machine.zmm_u32(1),
        lanes(|lane| gathered_dword(&bytes, lane))
    );
    assert_eq!(machine.k(1), 0);
}

/// Masked-off elements are neither loaded nor written (their destination
/// element merges) and their k1 bits stay set... trivially, since they are
/// clear; active elements are loaded and cleared.
#[test]
fn vpgatherdd_partial_mask_merges_inactive_elements() {
    let k1 = 0b1010_0110_0101_1001u64;
    let (mut machine, bytes) = gather_machine(k1);
    machine.set_choice(GATHER_KEY, 0xffff);
    machine.run_ok(&gather(Code::MVEX_Vpgatherdd_zmm_k1_mvt, None, 4));
    let expected = lanes(|lane| {
        if k1 >> lane & 1 == 1 {
            gathered_dword(&bytes, lane)
        } else {
            0xdead_0000 | lane
        }
    });
    assert_eq!(machine.zmm_u32(1), expected);
    assert_eq!(machine.k(1), 0);
}

/// SELECT_SUBSET: the least significant active element is always processed,
/// further ones only as the declared choice selects, and exactly the
/// processed elements' k1 bits are cleared. The `vpgatherdd ..; jknzd` loop
/// therefore converges with the minimal choice in popcount(k1) executions.
#[test]
fn vpgatherdd_subset_clears_only_processed_mask_bits() {
    let k1 = 0b1100_0000_1011_0100u64;
    // Choice 0b0100_0000_1000_0001: bit 0 is not in k1, bit 7 and bit 14 are;
    // the lowest active element (2) is always included.
    let (mut machine, bytes) = gather_machine(k1);
    machine.set_choice(GATHER_KEY, 0b0100_0000_1000_0001);
    machine.run_ok(&gather(Code::MVEX_Vpgatherdd_zmm_k1_mvt, None, 4));
    let processed = 0b0100_0000_1000_0100u64;
    assert_eq!(machine.k(1), k1 & !processed);
    let expected = lanes(|lane| {
        if processed >> lane & 1 == 1 {
            gathered_dword(&bytes, lane)
        } else {
            0xdead_0000 | lane
        }
    });
    assert_eq!(machine.zmm_u32(1), expected);

    // Minimal subset (unscripted choice = 0): one element per execution.
    let (mut machine, bytes) = gather_machine(k1);
    let encoding = gather(Code::MVEX_Vpgatherdd_zmm_k1_mvt, None, 4);
    let mut executions = 0;
    while machine.k(1) != 0 {
        let before = machine.k(1);
        machine.run_ok(&encoding);
        assert_eq!(
            machine.k(1),
            before & (before - 1),
            "only the lowest bit clears"
        );
        executions += 1;
    }
    assert_eq!(executions, k1.count_ones());
    let expected = lanes(|lane| {
        if k1 >> lane & 1 == 1 {
            gathered_dword(&bytes, lane)
        } else {
            0xdead_0000 | lane
        }
    });
    assert_eq!(machine.zmm_u32(1), expected);
}

/// Ui32 {sint8}: one byte per element, sign-extended; the element address is
/// the unscaled-by-conversion VSIB address (scale 1 here).
#[test]
fn vpgatherdd_sint8_upconverts_each_element() {
    let mut machine = Machine::new();
    let bytes = seeded_memory(&mut machine);
    machine.set_gpr(0, BASE);
    machine.set_zmm_u32(2, lanes(|lane| (lane as i32 * 3 - 20) as u32));
    machine.set_k(1, 0xffff);
    machine.set_choice(GATHER_KEY, 0xffff);
    machine.run_ok(&gather(
        Code::MVEX_Vpgatherdd_zmm_k1_mvt,
        Some(MvexRegMemConv::MemConvSint8),
        1,
    ));
    let expected = lanes(|lane| {
        let offset = (128 + lane as i64 * 3 - 20) as usize;
        bytes[offset] as i8 as i32 as u32
    });
    assert_eq!(machine.zmm_u32(1), expected);
}

/// Uf32 {uint16} converts exactly to float32 and raises nothing; {float16}
/// converts exactly, quiets an sNaN and raises Invalid only for a processed
/// element (Table C.2).
#[test]
fn vgatherdps_upconversions_and_float16_invalid() {
    let halves: [u16; 16] = [
        0x3c00, 0xc000, 0x7c00, 0x0001, 0x7d00, 0x3555, 0x8000, 0x7bff, 0x4248, 0x0400, 0xfc00,
        0x3800, 0x5640, 0x1234, 0x7e00, 0xabcd,
    ];
    let expected_f32 = |half: u16| -> u32 {
        // binary16 -> binary32, exact (sNaN quieted).
        let sign = u32::from(half >> 15) << 31;
        let exponent = u32::from((half >> 10) & 0x1f);
        let fraction = u32::from(half & 0x3ff);
        match exponent {
            0x1f => {
                sign | 0x7f80_0000 | (fraction << 13) | if fraction != 0 { 0x40_0000 } else { 0 }
            }
            0 if fraction == 0 => sign,
            0 => {
                let shift = fraction.leading_zeros() - 21;
                let normalized = (fraction << shift) & 0x3ff;
                sign | ((127 - 15 + 1 - shift) << 23) | (normalized << 13)
            }
            _ => sign | ((exponent + 127 - 15) << 23) | (fraction << 13),
        }
    };
    let setup = |mask: u64| {
        let mut machine = Machine::new();
        let bytes: Vec<u8> = halves.iter().flat_map(|half| half.to_le_bytes()).collect();
        machine.write_memory(BASE, &bytes);
        machine.set_gpr(0, BASE);
        machine.set_zmm_u32(2, lanes(|lane| lane));
        machine.set_zmm_u32(1, lanes(|_| 0x1111_1111));
        machine.set_k(1, mask);
        machine.set_choice(GATHER_KEY, 0xffff);
        machine
    };

    let mut machine = setup(0xffff);
    let mnemonic = machine.run_ok(&gather(
        Code::MVEX_Vgatherdps_zmm_k1_mvt,
        Some(MvexRegMemConv::MemConvFloat16),
        2,
    ));
    assert_eq!(mnemonic, "KNC_VGATHERDPS");
    assert_eq!(
        machine.zmm_u32(1),
        lanes(|lane| expected_f32(halves[lane as usize]))
    );
    assert_eq!(
        machine.zmm_u32(1)[4],
        0x7fe0_0000,
        "sNaN 0x7d00 is returned quieted"
    );
    assert_eq!(
        machine.mxcsr() & 0x3f,
        MXCSR_IE,
        "only Invalid, for the sNaN"
    );
    assert_eq!(machine.k(1), 0);

    // The sNaN element (4) masked off: no Invalid.
    let mut machine = setup(0xffff & !(1 << 4));
    machine.run_ok(&gather(
        Code::MVEX_Vgatherdps_zmm_k1_mvt,
        Some(MvexRegMemConv::MemConvFloat16),
        2,
    ));
    assert_eq!(machine.mxcsr() & 0x3f, 0);
    assert_eq!(machine.zmm_u32(1)[4], 0x1111_1111);

    // {uint16}: exact integer conversion, no flags.
    let mut machine = setup(0xffff);
    machine.run_ok(&gather(
        Code::MVEX_Vgatherdps_zmm_k1_mvt,
        Some(MvexRegMemConv::MemConvUint16),
        2,
    ));
    assert_eq!(
        machine.zmm_u32(1),
        lanes(|lane| (f32::from(halves[lane as usize])).to_bits())
    );
    assert_eq!(machine.mxcsr() & 0x3f, 0);
}

/// An active element whose address is not aligned to its size in memory
/// raises #GP(0); elements before it in the processed subset have completed
/// (destination element written, k1 bit cleared), and the same misaligned
/// element masked off raises nothing.
#[test]
fn vpgatherdd_misaligned_active_element_faults() {
    let setup = |k1: u64| {
        let mut machine = Machine::new();
        let bytes = seeded_memory(&mut machine);
        machine.set_gpr(0, BASE);
        // Element 3 has byte offset 13: misaligned for a 4-byte element.
        machine.set_zmm_u32(2, lanes(|lane| if lane == 3 { 13 } else { 4 * lane }));
        machine.set_zmm_u32(1, lanes(|lane| 0xdead_0000 | lane));
        machine.set_k(1, k1);
        machine.set_choice(GATHER_KEY, 0xffff);
        (machine, bytes)
    };
    let encoding = gather(Code::MVEX_Vpgatherdd_zmm_k1_mvt, None, 1);

    let (mut machine, bytes) = setup(0b1001);
    let (_, outcome) = machine.run(&encoding);
    assert!(matches!(outcome, Outcome::Stopped(_)), "{outcome:?}");
    assert!(format!("{outcome:?}").contains("GP"), "{outcome:?}");
    assert_eq!(machine.zmm_u32(1)[0], dword(&bytes, 128));
    assert_eq!(machine.zmm_u32(1)[3], 0xdead_0003);
    assert_eq!(machine.k(1), 0b1000, "element 0 completed before the fault");

    let (mut machine, bytes) = setup(0b0001);
    machine.run_ok(&encoding);
    assert_eq!(machine.zmm_u32(1)[0], dword(&bytes, 128));
    assert_eq!(machine.k(1), 0);

    // {uint16} reads two bytes: offset 13 is misaligned, offset 14 is not.
    let (mut machine, _) = setup(0b1000);
    let (_, outcome) = machine.run(&gather(
        Code::MVEX_Vpgatherdd_zmm_k1_mvt,
        Some(MvexRegMemConv::MemConvUint16),
        1,
    ));
    assert!(matches!(outcome, Outcome::Stopped(_)), "{outcome:?}");
}

/// Eight 64-bit elements; after the loop k1[15:8] is cleared (p.487).
#[test]
fn vpgatherdq_gathers_qwords_and_clears_upper_mask_byte() {
    let mut machine = Machine::new();
    let bytes = seeded_memory(&mut machine);
    machine.set_gpr(0, BASE);
    machine.set_zmm_u32(2, lanes(|lane| (lane as i32 - 4) as u32));
    machine.set_zmm_u64(1, [0x5555; 8]);
    machine.set_k(1, 0xff5a);
    machine.set_choice(GATHER_KEY, 0xff);
    let mnemonic = machine.run_ok(&gather(Code::MVEX_Vpgatherdq_zmm_k1_mvt, None, 8));
    assert_eq!(mnemonic, "KNC_VPGATHERDQ");
    let qword = |lane: usize| {
        let offset = (128 + (lane as i64 - 4) * 8) as usize;
        u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
    };
    let expected: [u64; 8] = std::array::from_fn(|lane| {
        if 0x5a >> lane & 1 == 1 {
            qword(lane)
        } else {
            0x5555
        }
    });
    assert_eq!(machine.zmm_u64(1), expected);
    assert_eq!(machine.k(1), 0);
}

/// Di32 {uint16}: in-range elements store their low 16 bits; masked-off
/// elements leave memory untouched; k1 cleared for processed elements.
#[test]
fn vpscatterdd_downconverts_and_skips_masked_off_elements() {
    let mut machine = Machine::new();
    machine.write_memory(BASE, &[0xee; 64]);
    machine.set_gpr(0, BASE);
    machine.set_zmm_u32(2, lanes(|lane| 2 * lane));
    machine.set_zmm_u32(1, lanes(|lane| 0x1000 + 0x111 * lane));
    let k1 = 0b0110_1001_1100_0011u64;
    machine.set_k(1, k1);
    machine.set_choice(SCATTER_KEY, 0xffff);
    let mnemonic = machine.run_ok(&scatter(
        Code::MVEX_Vpscatterdd_mvt_k1_zmm,
        Some(MvexRegMemConv::MemConvUint16),
        1,
    ));
    assert_eq!(mnemonic, "KNC_VPSCATTERDD");
    let memory = machine.memory(BASE, 64);
    for lane in 0..16usize {
        let stored = u16::from_le_bytes([memory[2 * lane], memory[2 * lane + 1]]);
        if k1 >> lane & 1 == 1 {
            assert_eq!(stored, 0x1000 + 0x111 * lane as u16, "lane {lane}");
        } else {
            assert_eq!(stored, 0xeeee, "masked-off lane {lane} untouched");
        }
    }
    assert_eq!(&memory[32..], &[0xee; 32]);
    assert_eq!(machine.k(1), 0);

    // An out-of-range element's stored value is the declared unspecified choice.
    let mut machine = Machine::new();
    machine.write_memory(BASE, &[0; 4]);
    machine.set_gpr(0, BASE);
    machine.set_zmm_u32(2, lanes(|lane| lane));
    machine.set_zmm_u32(1, lanes(|lane| if lane == 0 { 300 } else { 7 }));
    machine.set_k(1, 0b11);
    machine.set_choice(SCATTER_KEY, 0xffff);
    machine.set_default_choice(0x5a);
    machine.run_ok(&scatter(
        Code::MVEX_Vpscatterdd_mvt_k1_zmm,
        Some(MvexRegMemConv::MemConvUint8),
        1,
    ));
    assert_eq!(machine.memory(BASE, 2), vec![0x5a, 7]);
}

/// Df32: {float16} narrows under MXCSR.RC with IEEE flags; {sint8} rounds
/// under MXCSR.RC, raises Precision for an in-range non-integer and Invalid
/// (with an unspecified stored byte) out of range. Masked-off elements store
/// nothing and raise nothing.
#[test]
fn vscatterdps_downconversions_and_flags() {
    let run = |values: [f32; 4], mask: u64, conv: MvexRegMemConv, mxcsr: u32| {
        let mut machine = Machine::new();
        machine.write_memory(BASE, &[0xee; 16]);
        machine.set_gpr(0, BASE);
        machine.set_zmm_u32(2, lanes(|lane| lane));
        machine.set_zmm_u32(
            1,
            lanes(|lane| values.get(lane as usize).copied().unwrap_or(0.0).to_bits()),
        );
        machine.set_k(1, mask);
        machine.set_choice(SCATTER_KEY, 0xffff);
        machine.set_default_choice(0x77);
        machine.set_mxcsr(mxcsr);
        let scale = if conv == MvexRegMemConv::MemConvFloat16 {
            2
        } else {
            1
        };
        let mnemonic = machine.run_ok(&scatter(
            Code::MVEX_Vscatterdps_mvt_k1_zmm,
            Some(conv),
            scale,
        ));
        assert_eq!(mnemonic, "KNC_VSCATTERDPS");
        machine
    };

    // {float16}: 1.0, -2.5, 1/3 (inexact), 65520 (overflow to +inf under RN).
    let machine = run(
        [1.0, -2.5, 1.0 / 3.0, 65520.0],
        0b1111,
        MvexRegMemConv::MemConvFloat16,
        knc::KNC_MXCSR,
    );
    let memory = machine.memory(BASE, 8);
    let halves: Vec<u16> = memory
        .chunks(2)
        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
        .collect();
    assert_eq!(halves, vec![0x3c00, 0xc100, 0x3555, 0x7c00]);
    let overflow = 1 << 3;
    assert_eq!(machine.mxcsr() & 0x3f, overflow | MXCSR_PE);

    // Same values, the inexact/overflowing elements masked off: no flags.
    let machine = run(
        [1.0, -2.5, 1.0 / 3.0, 65520.0],
        0b0011,
        MvexRegMemConv::MemConvFloat16,
        knc::KNC_MXCSR,
    );
    assert_eq!(machine.mxcsr() & 0x3f, 0);
    assert_eq!(machine.memory(BASE + 4, 4), vec![0xee; 4]);

    // {sint8} under round-down: -1.5 -> -2 (Precision), 127.0 exact,
    // 200.0 out of range (Invalid, unspecified byte), lane 3 masked off.
    let round_down = knc::KNC_MXCSR | (1 << 13);
    let machine = run(
        [-1.5, 127.0, 200.0, 5.0],
        0b0111,
        MvexRegMemConv::MemConvSint8,
        round_down,
    );
    assert_eq!(machine.memory(BASE, 4), vec![0xfe, 0x7f, 0x77, 0xee]);
    assert_eq!(machine.mxcsr() & 0x3f, MXCSR_IE | MXCSR_PE);
}

/// 64-bit scatters store whole qwords in ascending element order, so a later
/// element overwrites an earlier one at the same address (p.595), and
/// k1[15:8] is cleared.
#[test]
fn vscatterdpd_overlapping_elements_store_in_element_order() {
    let mut machine = Machine::new();
    machine.write_memory(BASE, &[0; 64]);
    machine.set_gpr(0, BASE);
    machine.set_zmm_u32(2, lanes(|lane| if lane == 5 { 1 } else { lane }));
    machine.set_zmm_u64(
        1,
        std::array::from_fn(|lane| 0x1111_1111_1111_1111 * (lane as u64 + 1)),
    );
    machine.set_k(1, 0xff_ff);
    machine.set_choice(SCATTER_KEY, 0xff);
    let mnemonic = machine.run_ok(&scatter(Code::MVEX_Vscatterdpd_mvt_k1_zmm, None, 8));
    assert_eq!(mnemonic, "KNC_VSCATTERDPD");
    let qword =
        |index: u64| u64::from_le_bytes(machine.memory(BASE + 8 * index, 8).try_into().unwrap());
    assert_eq!(
        qword(1),
        0x6666_6666_6666_6666,
        "element 5 overwrote element 1"
    );
    assert_eq!(qword(0), 0x1111_1111_1111_1111);
    assert_eq!(qword(7), 0x8888_8888_8888_8888);
    assert_eq!(qword(5), 0);
    assert_eq!(machine.k(1), 0);
}

/// Misaligned active scatter element: #GP(0) before it stores; the
/// down-converted size decides (uint8 needs no alignment).
#[test]
fn vpscatterdd_misaligned_active_element_faults() {
    let setup = || {
        let mut machine = Machine::new();
        machine.write_memory(BASE, &[0; 16]);
        machine.set_gpr(0, BASE);
        machine.set_zmm_u32(2, lanes(|lane| if lane == 0 { 3 } else { 8 }));
        machine.set_zmm_u32(1, lanes(|_| 0x0102_0304));
        machine.set_k(1, 0b1);
        machine.set_choice(SCATTER_KEY, 0xffff);
        machine
    };
    let mut machine = setup();
    let (_, outcome) = machine.run(&scatter(Code::MVEX_Vpscatterdd_mvt_k1_zmm, None, 1));
    assert!(matches!(outcome, Outcome::Stopped(_)), "{outcome:?}");
    assert_eq!(machine.memory(BASE, 16), vec![0; 16]);
    assert_eq!(machine.k(1), 1);

    let mut machine = setup();
    machine.set_zmm_u32(1, lanes(|_| 0x44));
    machine.run_ok(&scatter(
        Code::MVEX_Vpscatterdd_mvt_k1_zmm,
        Some(MvexRegMemConv::MemConvUint8),
        1,
    ));
    assert_eq!(machine.memory(BASE + 3, 1), vec![0x44]);
    assert_eq!(machine.k(1), 0);
}

fn processed_prefetches(machine: &Machine, identity: &str) -> Vec<(u64, u64)> {
    machine
        .opaque_log()
        .iter()
        .filter(|(name, arguments)| name == identity && arguments[1] == 1)
        .map(|(_, arguments)| (arguments[0], arguments[2]))
        .collect()
}

/// VGATHERPF0DPS / VSCATTERPF1DPS: one cache-line fetch event per processed
/// element (request: bit 0 L2, bit 1 exclusive, bit 2 EH), the processed
/// elements' k1 bits cleared, never a fault even for an unmapped address.
#[test]
fn gather_and_scatter_prefetches_fetch_processed_elements_and_clear_k1() {
    let mut machine = Machine::new();
    machine.set_gpr(0, BASE);
    machine.set_zmm_u32(2, lanes(|lane| 16 * lane + 1));
    machine.set_k(1, 0b1000_0000_0001_0110);
    machine.set_choice(PREFETCH_KEY, 0b1000_0000_0001_0000);
    let mnemonic = machine.run_ok(&prefetch(Code::MVEX_Vgatherpf0dps_mvt_k1, false));
    assert_eq!(mnemonic, "KNC_VGATHERPF0DPS");
    assert_eq!(
        processed_prefetches(&machine, "x86.knc.vsib_prefetch"),
        vec![(BASE + 4 * 17, 0), (BASE + 4 * 65, 0), (BASE + 4 * 241, 0)]
    );
    assert_eq!(machine.k(1), 0b100);

    let mut machine = Machine::new();
    machine.set_gpr(0, BASE);
    machine.set_zmm_u32(2, lanes(|lane| lane));
    machine.set_k(1, 0b110);
    let mnemonic = machine.run_ok(&prefetch(Code::MVEX_Vscatterpf1dps_mvt_k1, true));
    assert_eq!(mnemonic, "KNC_VSCATTERPF1DPS");
    // Minimal subset: only element 1; L2 | exclusive | EH.
    assert_eq!(
        processed_prefetches(&machine, "x86.knc.vsib_prefetch"),
        vec![(BASE + 4, 0b111)]
    );
    assert_eq!(machine.k(1), 0b100);
}

/// The *HINT forms hint every active element and change nothing, including
/// the write mask (p.306): the DPD form covers eight elements.
#[test]
fn prefetch_hints_leave_the_write_mask_alone() {
    let mut machine = Machine::new();
    machine.set_gpr(0, BASE);
    machine.set_zmm_u32(2, lanes(|lane| lane));
    machine.set_k(1, 0xff81);
    let mnemonic = machine.run_ok(&prefetch(Code::MVEX_Vgatherpf0hintdpd_mvt_k1, false));
    assert_eq!(mnemonic, "KNC_VGATHERPF0HINTDPD");
    assert_eq!(
        processed_prefetches(&machine, "x86.knc.vsib_prefetch_hint"),
        vec![(BASE, 0), (BASE + 4 * 7, 0)]
    );
    assert_eq!(machine.k(1), 0xff81);

    let mut machine = Machine::new();
    machine.set_gpr(0, BASE);
    machine.set_zmm_u32(2, lanes(|lane| lane));
    machine.set_k(1, 0x8001);
    let mnemonic = machine.run_ok(&prefetch(Code::MVEX_Vscatterpf0hintdps_mvt_k1, false));
    assert_eq!(mnemonic, "KNC_VSCATTERPF0HINTDPS");
    assert_eq!(
        processed_prefetches(&machine, "x86.knc.vsib_prefetch_hint"),
        vec![(BASE, 1), (BASE + 4 * 15, 1)]
    );
    assert_eq!(machine.k(1), 0x8001);
}

/// Every gather/scatter/prefetch row decodes under KNC and lifts to its own
/// program (no refusal).
#[test]
fn every_row_routes_to_its_program() {
    let cases: [(Vec<u8>, &str); 16] = [
        (
            gather(Code::MVEX_Vpgatherdd_zmm_k1_mvt, None, 4),
            "KNC_VPGATHERDD",
        ),
        (
            gather(Code::MVEX_Vpgatherdq_zmm_k1_mvt, None, 8),
            "KNC_VPGATHERDQ",
        ),
        (
            gather(Code::MVEX_Vgatherdps_zmm_k1_mvt, None, 4),
            "KNC_VGATHERDPS",
        ),
        (
            gather(Code::MVEX_Vgatherdpd_zmm_k1_mvt, None, 8),
            "KNC_VGATHERDPD",
        ),
        (
            scatter(Code::MVEX_Vpscatterdd_mvt_k1_zmm, None, 4),
            "KNC_VPSCATTERDD",
        ),
        (
            scatter(Code::MVEX_Vpscatterdq_mvt_k1_zmm, None, 8),
            "KNC_VPSCATTERDQ",
        ),
        (
            scatter(Code::MVEX_Vscatterdps_mvt_k1_zmm, None, 4),
            "KNC_VSCATTERDPS",
        ),
        (
            scatter(Code::MVEX_Vscatterdpd_mvt_k1_zmm, None, 8),
            "KNC_VSCATTERDPD",
        ),
        (
            prefetch(Code::MVEX_Vgatherpf0hintdps_mvt_k1, false),
            "KNC_VGATHERPF0HINTDPS",
        ),
        (
            prefetch(Code::MVEX_Vgatherpf0hintdpd_mvt_k1, false),
            "KNC_VGATHERPF0HINTDPD",
        ),
        (
            prefetch(Code::MVEX_Vgatherpf0dps_mvt_k1, false),
            "KNC_VGATHERPF0DPS",
        ),
        (
            prefetch(Code::MVEX_Vgatherpf1dps_mvt_k1, false),
            "KNC_VGATHERPF1DPS",
        ),
        (
            prefetch(Code::MVEX_Vscatterpf0hintdps_mvt_k1, false),
            "KNC_VSCATTERPF0HINTDPS",
        ),
        (
            prefetch(Code::MVEX_Vscatterpf0hintdpd_mvt_k1, false),
            "KNC_VSCATTERPF0HINTDPD",
        ),
        (
            prefetch(Code::MVEX_Vscatterpf0dps_mvt_k1, false),
            "KNC_VSCATTERPF0DPS",
        ),
        (
            prefetch(Code::MVEX_Vscatterpf1dps_mvt_k1, false),
            "KNC_VSCATTERPF1DPS",
        ),
    ];
    for (encoding, row) in cases {
        let mut machine = Machine::new();
        machine.write_memory(BASE, &[0; 256]);
        machine.set_gpr(0, BASE);
        machine.set_k(1, 1);
        assert_eq!(machine.run_ok(&encoding), row);
        assert_eq!(
            machine.k(1) & 1,
            u64::from(!row.contains("HINT")) ^ 1,
            "{row}"
        );
    }
}
