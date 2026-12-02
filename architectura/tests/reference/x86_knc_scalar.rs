//! Concrete execution of the Knights Corner KNC-VEX mask, mask-branch,
//! bit-count and cache-hint routes (`archsem-x86/semantics/knc_scalar.asem`).

#[path = "support/knc.rs"]
mod knc;

use architectura::reference::BitVector;
use architectura::x86::regmap;
use architectura_core::{ControlDestination, ControlGuard, ControlTarget};
use iced_x86::{Code, Instruction, MemoryOperand, OpKind, Register};
use knc::{encode, Machine, Outcome};

const FLAGS: [(u32, &str); 6] = [
    (regmap::CF, "CF"),
    (regmap::PF, "PF"),
    (regmap::AF, "AF"),
    (regmap::ZF, "ZF"),
    (regmap::SF, "SF"),
    (regmap::OF, "OF"),
];

fn set_all_flags(machine: &mut Machine, value: u64) {
    for (cid, _) in FLAGS {
        machine
            .env
            .set_register(regmap::flag(cid), BitVector::from_u64(value, 1).unwrap())
            .unwrap();
    }
}

fn flag(machine: &Machine, cid: u32) -> u64 {
    machine
        .env
        .register(regmap::flag(cid))
        .expect("flag readable")
        .low_u64()
}

/// Asserts ZF and CF, and that PF, AF, SF and OF were cleared.
fn assert_flags(machine: &Machine, zf: u64, cf: u64, context: &str) {
    assert_eq!(flag(machine, regmap::ZF), zf, "ZF {context}");
    assert_eq!(flag(machine, regmap::CF), cf, "CF {context}");
    for cid in [regmap::PF, regmap::AF, regmap::SF, regmap::OF] {
        let name = FLAGS.iter().find(|(c, _)| *c == cid).unwrap().1;
        assert_eq!(flag(machine, cid), 0, "{name} {context}");
    }
}

/// The reference environment keeps each register width as an exact cell. An
/// r32 read takes the 32-bit cell, and an r32 write lands zero-extended in
/// the 64-bit parent cell (the x86 write policy), so seed both and read the
/// result back from the parent, as `x86_opmask_transfer.rs` does.
fn set_gpr32(machine: &mut Machine, index: u32, value: u32) {
    machine
        .env
        .set_register(
            regmap::gpr(index, 32),
            BitVector::from_u64(u64::from(value), 32).unwrap(),
        )
        .unwrap();
    machine.set_gpr(index, u64::from(value));
}

fn gpr32(machine: &Machine, index: u32) -> u64 {
    let parent = machine.gpr(index);
    assert_eq!(
        parent >> 32,
        0,
        "an r32 write zero-extends into the 64-bit register"
    );
    parent
}

fn two_regs(code: Code, op0: Register, op1: Register) -> Vec<u8> {
    encode(&Instruction::with2(code, op0, op1).unwrap())
}

/// Every two-operand mask op computes on the 16-bit KNC mask and writes the
/// result zero-extended, whatever the k cells held above bit 15
/// (KNC ISA pp. 79-104).
#[test]
fn mask_ops_compute_on_16_bits_and_zero_upper_bits() {
    let k1 = 0xFFFF_0000_1234_C3A5u64;
    let k2 = 0x8000_7777_0000_5A0Fu64;
    let (a, b) = (k1 & 0xFFFF, k2 & 0xFFFF);
    let cases: [(Code, &str, u64); 10] = [
        (Code::VEX_KNC_Kand_kr_kr, "KNC_KAND", a & b),
        (Code::VEX_KNC_Kandn_kr_kr, "KNC_KANDN", !a & b & 0xFFFF),
        (Code::VEX_KNC_Kandnr_kr_kr, "KNC_KANDNR", a & !b & 0xFFFF),
        (Code::VEX_KNC_Kor_kr_kr, "KNC_KOR", a | b),
        (Code::VEX_KNC_Kxor_kr_kr, "KNC_KXOR", a ^ b),
        (Code::VEX_KNC_Kxnor_kr_kr, "KNC_KXNOR", !(a ^ b) & 0xFFFF),
        (Code::VEX_KNC_Knot_kr_kr, "KNC_KNOT", !b & 0xFFFF),
        (
            Code::VEX_KNC_Kmerge2l1h_kr_kr,
            "KNC_KMERGE2L1H",
            ((b & 0xFF) << 8) | (a >> 8),
        ),
        (
            Code::VEX_KNC_Kmerge2l1l_kr_kr,
            "KNC_KMERGE2L1L",
            ((b & 0xFF) << 8) | (a & 0xFF),
        ),
        (Code::VEX_KNC_Kmov_kr_kr, "KNC_KMOV", b),
    ];
    for (code, row, expected) in cases {
        let mut machine = Machine::new();
        machine.set_k(1, k1);
        machine.set_k(2, k2);
        let mnemonic = machine.run_ok(&two_regs(code, Register::K1, Register::K2));
        assert_eq!(mnemonic, row);
        assert_eq!(machine.k(1), expected, "{row}");
        assert_eq!(machine.k(2), k2, "{row} source untouched");
    }
}

/// KXNOR k1, k1 sets k1 to 0xFFFF regardless of its contents (KNC ISA p. 103).
#[test]
fn kxnor_same_register_sets_all_sixteen_bits() {
    let mut machine = Machine::new();
    machine.set_k(4, 0xDEAD_BEEF_0000_1234);
    machine.run_ok(&two_regs(
        Code::VEX_KNC_Kxnor_kr_kr,
        Register::K4,
        Register::K4,
    ));
    assert_eq!(machine.k(4), 0xFFFF);
}

/// KMOV r32, k writes the 16-bit mask zero-extended; KMOV k, r32 takes
/// r32[15:0] (KNC ISA p. 95).
#[test]
fn kmov_gpr_forms() {
    let mut machine = Machine::new();
    set_gpr32(&mut machine, 0, 0xFFFF_FFFF);
    machine.set_k(3, 0xABCD_0000_0000_8421);
    assert_eq!(
        machine.run_ok(&two_regs(
            Code::VEX_KNC_Kmov_r32_kr,
            Register::EAX,
            Register::K3
        )),
        "KNC_KMOV"
    );
    assert_eq!(gpr32(&machine, 0), 0x8421);

    let mut machine = Machine::new();
    set_gpr32(&mut machine, 1, 0x9ABC_DEF0);
    machine.set_k(5, 0xFFFF_FFFF_FFFF_FFFF);
    machine.run_ok(&two_regs(
        Code::VEX_KNC_Kmov_kr_r32,
        Register::K5,
        Register::ECX,
    ));
    assert_eq!(machine.k(5), 0xDEF0);
}

/// KORTEST: ZF iff (k1 | k2) == 0, CF iff (k1 | k2) == 0xFFFF on the 16-bit
/// masks; OF, SF, AF and PF cleared (KNC ISA p. 101).
#[test]
fn kortest_sets_zf_cf_and_clears_the_rest() {
    let cases: [(u64, u64, u64, u64); 5] = [
        (0, 0, 1, 0),
        (0xFF00, 0x00FF, 0, 1),
        (0x0001, 0, 0, 0),
        // Bits above 15 are not part of the KNC mask.
        (0xFFFF_0000, 0x1_0000, 1, 0),
        (0xFFFF, 0xFFFF_FFFF, 0, 1),
    ];
    for (k1, k2, zf, cf) in cases {
        for initial in [0, 1] {
            let mut machine = Machine::new();
            set_all_flags(&mut machine, initial);
            machine.set_k(1, k1);
            machine.set_k(2, k2);
            assert_eq!(
                machine.run_ok(&two_regs(
                    Code::VEX_KNC_Kortest_kr_kr,
                    Register::K1,
                    Register::K2
                )),
                "KNC_KORTEST"
            );
            assert_flags(&machine, zf, cf, &format!("{k1:#x} | {k2:#x}"));
            assert_eq!((machine.k(1), machine.k(2)), (k1, k2));
        }
    }
}

/// KCONCATH/KCONCATL pack k1:k2 into the high/low 32 bits of r64 and zero the
/// rest (KNC ISA pp. 85, 87).
#[test]
fn kconcat_packs_masks_into_r64() {
    for (code, row, expected) in [
        (
            Code::VEX_KNC_Kconcath_r64_kr_kr,
            "KNC_KCONCATH",
            0x1234_ABCD_0000_0000u64,
        ),
        (
            Code::VEX_KNC_Kconcatl_r64_kr_kr,
            "KNC_KCONCATL",
            0x0000_0000_1234_ABCDu64,
        ),
    ] {
        let mut machine = Machine::new();
        machine.set_gpr(0, 0x5555_5555_5555_5555);
        machine.set_k(1, 0xFFFF_0000_0000_1234);
        machine.set_k(2, 0x0F0F_0000_0000_ABCD);
        let bytes =
            encode(&Instruction::with3(code, Register::RAX, Register::K1, Register::K2).unwrap());
        assert_eq!(machine.run_ok(&bytes), row);
        assert_eq!(machine.gpr(0), expected, "{row}");
    }
}

/// KEXTRACT selects the 16-bit field imm8[1:0] of r64 (KNC ISA p. 89); the
/// upper immediate bits are ignored.
#[test]
fn kextract_selects_field_by_imm_low_bits() {
    let source = 0x4444_3333_2222_1111u64;
    for (imm, expected) in [
        (0, 0x1111u64),
        (1, 0x2222),
        (2, 0x3333),
        (3, 0x4444),
        (0xFE, 0x3333),
    ] {
        let mut machine = Machine::new();
        machine.set_gpr(3, source);
        machine.set_k(6, 0xFFFF_FFFF_FFFF_FFFF);
        let bytes = encode(
            &Instruction::with3(
                Code::VEX_KNC_Kextract_kr_r64_imm8,
                Register::K6,
                Register::RBX,
                imm,
            )
            .unwrap(),
        );
        assert_eq!(machine.run_ok(&bytes), "KNC_KEXTRACT");
        assert_eq!(machine.k(6), expected, "imm {imm:#x}");
    }
}

fn mask_branch(code: Code, mask: Register, target: u64) -> Vec<u8> {
    let mut instruction = Instruction::default();
    instruction.set_code(code);
    instruction.set_op0_kind(OpKind::Register);
    instruction.set_op0_register(mask);
    instruction.set_op1_kind(OpKind::NearBranch64);
    instruction.set_near_branch64(target);
    encode(&instruction)
}

/// The address control actually transfers to: the destination of the one
/// successor whose concrete guard holds.
fn next_pc(machine: &mut Machine, bytes: &[u8]) -> (&'static str, u64) {
    let next_va = 0x1000 + bytes.len() as u64;
    let (mnemonic, control) = machine.run_control(bytes);
    let successors = control.edges().expect("branch edges").successors();
    let mut taken = successors
        .iter()
        .filter(|successor| match successor.guard() {
            ControlGuard::Always => true,
            ControlGuard::When(value) => value.low_u64() != 0,
            ControlGuard::Unless(value) => value.low_u64() == 0,
            other => panic!("{mnemonic}: unsupported guard {other:?}"),
        });
    let successor = taken.next().expect("one successor holds");
    assert!(
        taken.next().is_none(),
        "{mnemonic}: exactly one successor holds"
    );
    let pc = match successor.destination() {
        ControlDestination::Target(ControlTarget::NextInstruction) => next_va,
        ControlDestination::Target(ControlTarget::Direct(address)) => *address,
        other => panic!("{mnemonic}: unexpected destination {other:?}"),
    };
    (mnemonic, pc)
}

/// JKZD branches iff k[15:0] == 0 and JKNZD iff it is not, to RIP + rel
/// (rel8 and rel32 forms, forward and backward); otherwise control falls
/// through (KNC ISA pp. 73-77). Bits above 15 never affect the condition.
#[test]
fn mask_branches_take_the_decoded_target_only_on_their_condition() {
    let forms = [
        (Code::VEX_KNC_Jkzd_kr_rel8_64, "KNC_JKZD", true, 0x1040u64),
        (Code::VEX_KNC_Jkzd_kr_rel8_64, "KNC_JKZD", true, 0x0FF0),
        (
            Code::VEX_KNC_Jkzd_kr_rel32_64,
            "KNC_JKZD",
            true,
            0x0012_3450,
        ),
        (Code::VEX_KNC_Jknzd_kr_rel8_64, "KNC_JKNZD", false, 0x1070),
        (
            Code::VEX_KNC_Jknzd_kr_rel32_64,
            "KNC_JKNZD",
            false,
            0x0000_0800,
        ),
    ];
    for (code, row, on_zero, target) in forms {
        let bytes = mask_branch(code, Register::K2, target);
        let next_va = 0x1000 + bytes.len() as u64;
        for (k, is_zero) in [
            (0u64, true),
            (0x0001, false),
            (0x8000, false),
            (0xFFFF_0000, true),
        ] {
            let mut machine = Machine::new();
            machine.set_k(2, k);
            let (mnemonic, pc) = next_pc(&mut machine, &bytes);
            assert_eq!(mnemonic, row);
            let expected = if is_zero == on_zero { target } else { next_va };
            assert_eq!(pc, expected, "{row} k={k:#x} target={target:#x}");
            assert_eq!(machine.k(2), k);
        }
    }
}

/// POPCNT, TZCNT and LZCNT values and flags, including a zero source
/// (KNC ISA Appendix A): ZF from the result (POPCNT: the source), CF for a
/// zero source, PF/OF/AF/SF cleared. r32 results zero the upper GPR half.
#[test]
fn popcnt_tzcnt_lzcnt_values_and_flags() {
    struct Case {
        code: Code,
        row: &'static str,
        dst: Register,
        src: Register,
        source: u64,
        result: u64,
        zf: u64,
        cf: u64,
    }
    let case = |code, row, wide: bool, source, result, zf, cf| Case {
        code,
        row,
        dst: if wide { Register::RAX } else { Register::EAX },
        src: if wide { Register::RCX } else { Register::ECX },
        source,
        result,
        zf,
        cf,
    };
    let cases = [
        case(
            Code::VEX_KNC_Popcnt_r32_r32,
            "KNC_POPCNT",
            false,
            0xFFFF_FFFF_0000_00F1,
            5,
            0,
            0,
        ),
        case(
            Code::VEX_KNC_Popcnt_r32_r32,
            "KNC_POPCNT",
            false,
            0xFFFF_FFFF_0000_0000,
            0,
            1,
            0,
        ),
        case(
            Code::VEX_KNC_Popcnt_r64_r64,
            "KNC_POPCNT",
            true,
            0xFFFF_FFFF_0000_00F1,
            37,
            0,
            0,
        ),
        case(Code::VEX_KNC_Popcnt_r64_r64, "KNC_POPCNT", true, 0, 0, 1, 0),
        case(
            Code::VEX_KNC_Tzcnt_r32_r32,
            "KNC_TZCNT",
            false,
            0x0000_0000_0000_0050,
            4,
            0,
            0,
        ),
        case(
            Code::VEX_KNC_Tzcnt_r32_r32,
            "KNC_TZCNT",
            false,
            0x0000_0000_0000_0001,
            0,
            1,
            0,
        ),
        case(
            Code::VEX_KNC_Tzcnt_r32_r32,
            "KNC_TZCNT",
            false,
            0x0000_0001_0000_0000,
            32,
            0,
            1,
        ),
        case(
            Code::VEX_KNC_Tzcnt_r64_r64,
            "KNC_TZCNT",
            true,
            0x0000_0001_0000_0000,
            32,
            0,
            0,
        ),
        case(Code::VEX_KNC_Tzcnt_r64_r64, "KNC_TZCNT", true, 0, 64, 0, 1),
        case(
            Code::VEX_KNC_Lzcnt_r32_r32,
            "KNC_LZCNT",
            false,
            0x0000_0000_0001_0000,
            15,
            0,
            0,
        ),
        case(
            Code::VEX_KNC_Lzcnt_r32_r32,
            "KNC_LZCNT",
            false,
            0x0000_0000_8000_0000,
            0,
            1,
            0,
        ),
        case(
            Code::VEX_KNC_Lzcnt_r32_r32,
            "KNC_LZCNT",
            false,
            0xFFFF_FFFF_0000_0000,
            32,
            0,
            1,
        ),
        case(
            Code::VEX_KNC_Lzcnt_r64_r64,
            "KNC_LZCNT",
            true,
            0x0000_0000_0001_0000,
            47,
            0,
            0,
        ),
        case(
            Code::VEX_KNC_Lzcnt_r64_r64,
            "KNC_LZCNT",
            true,
            0x8000_0000_0000_0000,
            0,
            1,
            0,
        ),
        case(Code::VEX_KNC_Lzcnt_r64_r64, "KNC_LZCNT", true, 0, 64, 0, 1),
    ];
    for Case {
        code,
        row,
        dst,
        src,
        source,
        result,
        zf,
        cf,
    } in cases
    {
        let wide = dst == Register::RAX;
        for initial in [0, 1] {
            let mut machine = Machine::new();
            set_all_flags(&mut machine, initial);
            if wide {
                machine.set_gpr(0, 0xDEAD_BEEF_DEAD_BEEF);
                machine.set_gpr(1, source);
            } else {
                set_gpr32(&mut machine, 0, 0xDEAD_BEEF);
                set_gpr32(&mut machine, 1, source as u32);
            }
            assert_eq!(machine.run_ok(&two_regs(code, dst, src)), row);
            let context = format!("{row} {dst:?} <- {source:#x}");
            let written = if wide {
                machine.gpr(0)
            } else {
                gpr32(&machine, 0)
            };
            assert_eq!(written, result, "{context}");
            assert_flags(&machine, zf, cf, &context);
        }
    }
}

/// TZCNTI starts the search at bit DEST + 1 (bit 0 for a negative DEST);
/// DEST >= OSIZE - 1 or no set bit in range gives OSIZE with CF = 1; ZF from
/// the result (KNC ISA Appendix A, "TZCNTI").
#[test]
fn tzcnti_resumes_search_after_dest() {
    let r32 = |dest: i32, source: u32, result: u64, zf: u64, cf: u64| {
        (false, dest as u32 as u64, u64::from(source), result, zf, cf)
    };
    let r64 = |dest: i64, source: u64, result: u64, zf: u64, cf: u64| {
        (true, dest as u64, source, result, zf, cf)
    };
    let cases = [
        r32(-1, 0b1, 0, 1, 0),
        r32(i32::MIN, 0b1000, 3, 0, 0),
        r32(0, 0b101, 2, 0, 0),
        r32(1, 0b101, 2, 0, 0),
        r32(2, 0b101, 32, 0, 1),
        r32(-7, 0, 32, 0, 1),
        r32(29, 0x8000_0000, 31, 0, 0),
        r32(30, 0x8000_0000, 31, 0, 0),
        r32(31, 0xFFFF_FFFF, 32, 0, 1),
        r32(i32::MAX, 0xFFFF_FFFF, 32, 0, 1),
        r64(-1, 1 << 40, 40, 0, 0),
        r64(40, 1 << 40, 64, 0, 1),
        r64(62, 1 << 63, 63, 0, 0),
        r64(63, u64::MAX, 64, 0, 1),
        r64(i64::MAX, u64::MAX, 64, 0, 1),
    ];
    for (wide, dest, source, result, zf, cf) in cases {
        let (code, dst, src) = if wide {
            (Code::VEX_KNC_Tzcnti_r64_r64, Register::RAX, Register::RCX)
        } else {
            (Code::VEX_KNC_Tzcnti_r32_r32, Register::EAX, Register::ECX)
        };
        for initial in [0, 1] {
            let mut machine = Machine::new();
            set_all_flags(&mut machine, initial);
            if wide {
                machine.set_gpr(0, dest);
                machine.set_gpr(1, source);
            } else {
                set_gpr32(&mut machine, 0, dest as u32);
                set_gpr32(&mut machine, 1, source as u32);
            }
            assert_eq!(machine.run_ok(&two_regs(code, dst, src)), "KNC_TZCNTI");
            let context = format!("{dst:?}={dest:#x} src={source:#x}");
            let written = if wide {
                machine.gpr(0)
            } else {
                gpr32(&machine, 0)
            };
            assert_eq!(written, result, "{context}");
            assert_flags(&machine, zf, cf, &context);
        }
    }
}

fn assert_reaches_opaque_boundary(bytes: &[u8], row: &str) {
    let mut machine = Machine::new();
    machine.set_gpr(0, 0x8000);
    set_gpr32(&mut machine, 0, 0x8000);
    let (mnemonic, outcome) = machine.run(bytes);
    assert_eq!(mnemonic, row);
    // The route lifts and runs through its external cache/thread boundary
    // (an output-free hint completes; a hook-requiring invocation stops at
    // the concrete environment's missing opaque hook). Nothing else may stop
    // it: in particular no memory is read, since none is mapped.
    if let Outcome::Stopped(reason) = outcome {
        assert!(
            reason.contains("opaque invocation"),
            "{row} stopped before its opaque boundary: {reason}"
        );
    }
    assert_eq!(machine.gpr(0), 0x8000, "{row} has no register effect");
    assert_eq!(gpr32(&machine, 0), 0x8000, "{row} has no register effect");
}

/// Every VEX and MVEX prefetch/evict encoding lifts to its own cache-hint
/// event (KNC ISA Appendix A); none reads memory or faults on an unmapped
/// address.
#[test]
fn prefetch_and_evict_lift_to_cache_hint_events() {
    let memory = || MemoryOperand::with_base_displ(Register::RAX, 0x40);
    let forms = [
        (Code::VEX_KNC_Vprefetchnta_m8, "KNC_VPREFETCHNTA"),
        (Code::VEX_KNC_Vprefetch0_m8, "KNC_VPREFETCH0"),
        (Code::VEX_KNC_Vprefetch1_m8, "KNC_VPREFETCH1"),
        (Code::VEX_KNC_Vprefetch2_m8, "KNC_VPREFETCH2"),
        (Code::VEX_KNC_Vprefetchenta_m8, "KNC_VPREFETCHENTA"),
        (Code::VEX_KNC_Vprefetche0_m8, "KNC_VPREFETCHE0"),
        (Code::VEX_KNC_Vprefetche1_m8, "KNC_VPREFETCHE1"),
        (Code::VEX_KNC_Vprefetche2_m8, "KNC_VPREFETCHE2"),
        (Code::VEX_KNC_Clevict0_m8, "KNC_CLEVICT0"),
        (Code::VEX_KNC_Clevict1_m8, "KNC_CLEVICT1"),
        (Code::MVEX_Vprefetchnta_m, "KNC_VPREFETCHNTA"),
        (Code::MVEX_Vprefetch0_m, "KNC_VPREFETCH0"),
        (Code::MVEX_Vprefetch1_m, "KNC_VPREFETCH1"),
        (Code::MVEX_Vprefetch2_m, "KNC_VPREFETCH2"),
        (Code::MVEX_Vprefetchenta_m, "KNC_VPREFETCHENTA"),
        (Code::MVEX_Vprefetche0_m, "KNC_VPREFETCHE0"),
        (Code::MVEX_Vprefetche1_m, "KNC_VPREFETCHE1"),
        (Code::MVEX_Vprefetche2_m, "KNC_VPREFETCHE2"),
        (Code::MVEX_Clevict0_m, "KNC_CLEVICT0"),
        (Code::MVEX_Clevict1_m, "KNC_CLEVICT1"),
    ];
    for (code, row) in forms {
        let bytes = encode(&Instruction::with1(code, memory()).unwrap());
        assert_reaches_opaque_boundary(&bytes, row);
    }
}

/// DELAY r32/r64 lifts to its thread-stall boundary (KNC ISA Appendix A).
#[test]
fn delay_lifts_to_thread_stall_boundary() {
    for (code, reg) in [
        (Code::VEX_KNC_Delay_r32, Register::EAX),
        (Code::VEX_KNC_Delay_r64, Register::RAX),
    ] {
        let bytes = encode(&Instruction::with1(code, reg).unwrap());
        assert_reaches_opaque_boundary(&bytes, "KNC_DELAY");
    }
}

/// SPFLT's "#UD if the processor model does not implement SPFLT" is the
/// machine-profile choice (key 9150); the concrete environment resolves an
/// unconstrained choice to 0 (not implemented), so the instruction raises
/// #UD before its MSR write.
#[test]
fn spflt_unimplemented_model_raises_ud() {
    for (code, reg) in [
        (Code::VEX_KNC_Spflt_r32, Register::EAX),
        (Code::VEX_KNC_Spflt_r64, Register::RAX),
    ] {
        let bytes = encode(&Instruction::with1(code, reg).unwrap());
        let mut machine = Machine::new();
        machine.set_gpr(0, 1);
        set_gpr32(&mut machine, 0, 1);
        let (mnemonic, outcome) = machine.run(&bytes);
        assert_eq!(mnemonic, "KNC_SPFLT");
        match outcome {
            Outcome::Stopped(reason) => assert!(reason.contains("#UD"), "{reason}"),
            Outcome::Completed => panic!("SPFLT completed without its boundary"),
        }
    }
}
