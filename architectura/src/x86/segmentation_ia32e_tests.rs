//! Concrete tests of the architectural segmentation model's fault error
//! codes, IA-32e system structures, IDT delivery, fast system calls and the
//! native near-CALL limit check (helpers in [`crate::x86::segmentation_tests`]).
use crate::x86::segmentation_tests::{
    cache, final_value, gate, lift, loads, protected, real, seg_desc, stores, target, CODE_AR,
    DATA_AR, GDT, TSS_OLD,
};
use crate::x86::test_probe::{Event, Probe, FLAG_KEY};
use crate::x86::{regmap, LONG64, PROT32, REAL16};
use architectura_core::{ControlDestination, SemanticControl};

/// A 16-byte IA-32e system descriptor (LDT, TSS, call/interrupt gate halves
/// are built by the callers).
fn sys16(base: u64, limit: u32, access: u8) -> (u64, u64) {
    (seg_desc(base as u32, limit, access, 0), base >> 32)
}

/// A 16-byte 64-bit call/interrupt gate.
fn gate16(selector: u16, offset: u64, access: u8, ist: u8) -> (u64, u64) {
    (
        (offset & 0xffff)
            | (u64::from(selector) << 16)
            | (u64::from(ist) << 32)
            | (u64::from(access) << 40)
            | (((offset >> 16) & 0xffff) << 48),
        offset >> 32,
    )
}

/// Choice keys of `semantics/x86/segmentation_arch.asem`: a selector pushed
/// into a wider slot zero-fills (8602), IA-32e LLDT checks the upper type
/// (8702), Intel SYSRET loads the flat SS cache (8703), and the MSR
/// environment inputs (`"MSR"` in bits 63:40 above the index).
const FAR_SELECTOR_PUSH_ZERO_FILLS: u64 = 8602;
const LLDT_CHECKS_UPPER_TYPE: u64 = 8702;
const SYSRET_LOADS_SS_CACHE: u64 = 8703;
const MSR_KEY_BASE: u64 = 0x4d53_5200_0000_0000;

const TSS64: u64 = 0x7000;
const CODE64_AR: u128 = 0xa09b;

/// IA-32e mode at CPL 0 on top of [`protected`]'s GDT, with entries
/// 58 ring-0 64-bit code, 60 ring-3 64-bit code, 68 a 16-byte LDT
/// descriptor based at 1_2345_0000h, 78 a 16-byte available 64-bit TSS at
/// 7000h (TR), 88 a 16-byte ring-3 64-bit call gate to
/// 58:FFFF800000001000h. RSP0 = 9000h, IST1 = A008h.
fn long_mode() -> Probe {
    let mut probe = protected();
    let r = &mut probe.registers;
    r.insert(regmap::EFER_LMA, 1);
    r.insert(regmap::MAX_LINEAR_ADDRESS_BITS, 48);
    r.insert(regmap::CR_BASE, 0x8000_0001);
    r.insert(regmap::TR, 0x78);
    r.insert(regmap::TR_BASE, u128::from(TSS64));
    r.insert(regmap::TR_LIMIT, 0x67);
    r.insert(regmap::TR_ATTR, 0x8b);
    cache(&mut probe, 1, 0x58, 0, 0xffff_ffff, CODE64_AR);
    probe.write_memory(GDT + 0x58, u128::from(seg_desc(0, 0xfffff, 0x9b, 0xa)), 8);
    probe.write_memory(GDT + 0x60, u128::from(seg_desc(0, 0xfffff, 0xfb, 0xa)), 8);
    let (low, high) = sys16(0x1_2345_0000, 0xfff, 0x82);
    probe.write_memory(GDT + 0x68, u128::from(low), 8);
    probe.write_memory(GDT + 0x70, u128::from(high), 8);
    let (low, high) = sys16(TSS64, 0x67, 0x89);
    probe.write_memory(GDT + 0x78, u128::from(low), 8);
    probe.write_memory(GDT + 0x80, u128::from(high), 8);
    let (low, high) = gate16(0x58, 0xffff_8000_0000_1000, 0xec, 0);
    probe.write_memory(GDT + 0x88, u128::from(low), 8);
    probe.write_memory(GDT + 0x90, u128::from(high), 8);
    probe.write_memory(TSS64 + 4, 0x9000, 8);
    probe.write_memory(TSS64 + 0x24, 0xa008, 8);
    probe.keyed_choices.insert(FAR_SELECTOR_PUSH_ZERO_FILLS, 1);
    probe
}

/// Move to CPL 3 in 64-bit code with a ring-3 stack at 8000h.
fn user64(probe: &mut Probe) {
    cache(probe, 1, 0x63, 0, 0xffff_ffff, 0xa0fb);
    cache(probe, 2, 0x4b, 0, 0xffff_ffff, 0xc0f3);
    probe.registers.insert(regmap::RSP, 0x8000);
}

fn store_at(probe: &Probe, at: u64) -> Option<(u16, Option<u128>)> {
    stores(probe)
        .into_iter()
        .rev()
        .find(|&(a, ..)| a == at)
        .map(|(_, bits, value)| (bits, value))
}

fn is_trap(control: &SemanticControl<crate::x86::test_probe::V>) -> bool {
    control
        .edges()
        .map(|e| e.successors())
        .unwrap_or_default()
        .iter()
        .any(|s| matches!(s.destination(), ControlDestination::Trap(_)))
}

// ── fault error codes ───────────────────────────────────────────────────────

#[test]
fn segment_faults_carry_their_error_codes() {
    // Not present: #NP(selector).
    let mut probe = protected();
    probe.registers.insert(regmap::RAX, 0x20);
    lift(&mut probe, PROT32, &[0x8e, 0xd8]).unwrap(); // mov ds, ax
    assert_eq!(probe.fired_codes.first(), Some(&("#NP", Some(0x20))));
    // Beyond the GDT limit: #GP(selector), RPL masked off, TI kept.
    let mut probe = protected();
    probe.registers.insert(regmap::RAX, 0x103);
    lift(&mut probe, PROT32, &[0x8e, 0xd8]).unwrap();
    assert_eq!(probe.fired_codes.first(), Some(&("#GP", Some(0x100))));
    // A limit violation of an ordinary access: #GP(0).
    let mut probe = protected();
    cache(&mut probe, 3, 0x10, 0, 0xfff, DATA_AR);
    probe.registers.insert(regmap::RBX, 0x2000);
    lift(&mut probe, PROT32, &[0x8b, 0x03]).unwrap(); // mov eax, [ebx]
    assert_eq!(probe.fired_codes, vec![("#GP", Some(0))]);
    // A stack limit violation: #SS(0).
    let mut probe = protected();
    cache(&mut probe, 2, 0x10, 0, 0xfff, DATA_AR);
    probe.registers.insert(regmap::RSP, 0x2000);
    lift(&mut probe, PROT32, &[0x50]).unwrap(); // push eax
    assert_eq!(probe.fired_codes, vec![("#SS", Some(0))]);
}

// ── IA-32e system structures ────────────────────────────────────────────────

#[test]
fn long_mode_lldt_and_ltr_use_16_byte_descriptors() {
    // LLDT in 64-bit mode: the LDT base takes bits 63:32 from the
    // descriptor's second half.
    let mut probe = long_mode();
    probe.keyed_choices.insert(LLDT_CHECKS_UPPER_TYPE, 1);
    probe.registers.insert(regmap::RAX, 0x68);
    lift(&mut probe, LONG64, &[0x0f, 0x00, 0xd0]).unwrap(); // lldt ax
    assert!(probe.fired.is_empty(), "{:?}", probe.fired);
    assert_eq!(final_value(&probe, regmap::LDTR_BASE), Some(0x1_2345_0000));
    assert_eq!(final_value(&probe, regmap::LDTR_LIMIT), Some(0xfff));
    // LLDT uses an 8-byte descriptor in both legacy and compatibility modes.
    for lma in [0, 1] {
        let mut probe = long_mode();
        probe.registers.insert(regmap::EFER_LMA, lma);
        cache(&mut probe, 1, 0x08, 0, 0xffff_ffff, CODE_AR);
        probe.registers.insert(regmap::RAX, 0x68);
        lift(&mut probe, PROT32, &[0x0f, 0x00, 0xd0]).unwrap();
        assert!(probe.fired.is_empty(), "{:?}", probe.fired);
        assert_eq!(final_value(&probe, regmap::LDTR_BASE), Some(0x2345_0000));
    }

    // LTR in 64-bit mode: an available 64-bit TSS is marked busy.
    let mut probe = long_mode();
    probe.registers.insert(regmap::TR, 0);
    probe.registers.insert(regmap::RAX, 0x78);
    lift(&mut probe, LONG64, &[0x0f, 0x00, 0xd8]).unwrap(); // ltr ax
    assert!(probe.fired.is_empty(), "{:?}", probe.fired);
    assert_eq!(
        final_value(&probe, regmap::TR_BASE),
        Some(u128::from(TSS64))
    );
    assert_eq!(store_at(&probe, GDT + 0x7d), Some((8, Some(0x8b))));
    // A legacy 8-byte TSS descriptor followed by a nonzero-type entry (the
    // call gate at 38h) is #GP(selector) in IA-32e mode.
    let mut probe = long_mode();
    probe.registers.insert(regmap::RAX, 0x30);
    lift(&mut probe, LONG64, &[0x0f, 0x00, 0xd8]).unwrap();
    assert_eq!(probe.fired_codes.first(), Some(&("#GP", Some(0x30))));
}

#[test]
fn long_mode_call_gate_switches_to_the_64_bit_tss_stack() {
    let mut probe = long_mode();
    user64(&mut probe);
    probe.registers.insert(regmap::RAX, 0x3000);
    probe.write_memory(0x3000, 0, 4);
    probe.write_memory(0x3004, 0x8b, 2);
    let control = lift(&mut probe, LONG64, &[0xff, 0x18]).unwrap(); // call far [rax]
    assert!(probe.fired.is_empty(), "{:?}", probe.fired);
    assert_eq!(target(&control), Some(0xffff_8000_0000_1000));
    // Old SS, RSP, CS, RIP in 8-byte slots below RSP0.
    assert_eq!(store_at(&probe, 0x8ff8), Some((16, Some(0x4b))));
    assert_eq!(store_at(&probe, 0x8ff0), Some((64, Some(0x8000))));
    assert_eq!(store_at(&probe, 0x8fe8), Some((16, Some(0x63))));
    assert_eq!(store_at(&probe, 0x8fe0), Some((64, Some(0x1002))));
    assert_eq!(final_value(&probe, regmap::RSP), Some(0x8fe0));
    // SS is a null selector with RPL 0, unusable; CS is the gate's at CPL 0.
    assert_eq!(final_value(&probe, regmap::SEG_BASE + 2), Some(0));
    assert_eq!(
        final_value(&probe, regmap::SEG_ATTR_BASE + 2),
        Some(0x1_0000)
    );
    assert_eq!(final_value(&probe, regmap::SEG_BASE + 1), Some(0x58));
}

#[test]
fn iretq_in_64_bit_mode_always_pops_ss_and_rsp() {
    let mut probe = long_mode();
    probe.registers.insert(regmap::RSP, 0x8000);
    probe.write_memory(0x8000, 0x2000, 8);
    probe.write_memory(0x8008, 0x58, 8);
    probe.write_memory(0x8010, 0x202, 8);
    probe.write_memory(0x8018, 0x7000, 8);
    probe.write_memory(0x8020, 0x10, 8);
    let control = lift(&mut probe, LONG64, &[0x48, 0xcf]).unwrap(); // iretq
    assert!(probe.fired.is_empty(), "{:?}", probe.fired);
    assert_eq!(target(&control), Some(0x2000));
    assert_eq!(final_value(&probe, regmap::RSP), Some(0x7000));
    assert_eq!(final_value(&probe, regmap::SEG_BASE + 2), Some(0x10));
    // NT set is #GP(0) in IA-32e mode.
    let mut probe = long_mode();
    probe
        .registers
        .insert(regmap::RFLAGS_CONTROL, 2 | (1 << 14));
    lift(&mut probe, LONG64, &[0x48, 0xcf]).unwrap();
    assert_eq!(probe.fired_codes.first(), Some(&("#GP", Some(0))));
}

// ── IDT delivery ─────────────────────────────────────────────────────────────

#[test]
fn real_mode_int_uses_the_ivt() {
    let mut probe = real();
    probe.registers.insert(regmap::IDTR_BASE, 0);
    probe.registers.insert(regmap::IDTR_LIMIT, 0x3ff);
    probe.registers.insert(regmap::RFLAGS_CONTROL, 2 | (1 << 9));
    probe.write_memory(0x84, 0x2000_1234, 4);
    let control = lift(&mut probe, REAL16, &[0xcd, 0x21]).unwrap();
    assert!(probe.fired.is_empty(), "{:?}", probe.fired);
    assert_eq!(target(&control), Some(0x1234));
    assert_eq!(final_value(&probe, regmap::SEG_BASE + 1), Some(0x2000));
    assert_eq!(store_at(&probe, 0xfffe), Some((16, Some(0x202))));
    assert_eq!(store_at(&probe, 0xfffa), Some((16, Some(0x1002))));
    // IF cleared.
    let flags = final_value(&probe, regmap::RFLAGS_CONTROL).unwrap();
    assert_eq!(flags & (1 << 9), 0);
}

/// [`protected`] with an IDT at 4000h: vector 80h a DPL-3 32-bit interrupt
/// gate to 08:00401000, vector 81h a DPL-0 one.
fn with_idt(mut probe: Probe) -> Probe {
    probe.registers.insert(regmap::IDTR_BASE, 0x4000);
    probe.registers.insert(regmap::IDTR_LIMIT, 0x7ff);
    probe.write_memory(
        0x4000 + 0x80 * 8,
        u128::from(gate(0x08, 0x0040_1000, 0xee, 0)),
        8,
    );
    probe.write_memory(
        0x4000 + 0x81 * 8,
        u128::from(gate(0x08, 0x0040_1000, 0x8e, 0)),
        8,
    );
    probe.keyed_choices.insert(FAR_SELECTOR_PUSH_ZERO_FILLS, 1);
    probe
}

#[test]
fn protected_int_through_interrupt_gates() {
    // Same privilege: EFLAGS, CS, EIP on the current stack.
    let mut probe = with_idt(protected());
    let control = lift(&mut probe, PROT32, &[0xcd, 0x80]).unwrap();
    assert!(probe.fired.is_empty(), "{:?}", probe.fired);
    assert_eq!(target(&control), Some(0x40_1000));
    assert_eq!(store_at(&probe, 0x7ff8), Some((16, Some(0x08))));
    assert_eq!(store_at(&probe, 0x7ff4), Some((32, Some(0x1002))));
    assert_eq!(final_value(&probe, regmap::RSP), Some(0x7ff4));

    // From CPL 3: SS0:ESP0 from the TSS, old SS:ESP pushed there.
    let mut probe = with_idt(protected());
    cache(&mut probe, 1, 0x43, 0, 0xffff_ffff, 0xc0fb);
    cache(&mut probe, 2, 0x4b, 0, 0xffff_ffff, 0xc0f3);
    probe.write_memory(TSS_OLD + 4, 0x9000, 4);
    probe.write_memory(TSS_OLD + 8, 0x10, 2);
    let control = lift(&mut probe, PROT32, &[0xcd, 0x80]).unwrap();
    assert!(probe.fired.is_empty(), "{:?}", probe.fired);
    assert_eq!(target(&control), Some(0x40_1000));
    assert_eq!(store_at(&probe, 0x8ffc), Some((16, Some(0x4b))));
    assert_eq!(store_at(&probe, 0x8ff8), Some((32, Some(0x8000))));
    assert_eq!(store_at(&probe, 0x8ff0), Some((16, Some(0x43))));
    assert_eq!(store_at(&probe, 0x8fec), Some((32, Some(0x1002))));
    assert_eq!(final_value(&probe, regmap::SEG_BASE + 2), Some(0x10));
    assert_eq!(final_value(&probe, regmap::SEG_BASE + 1), Some(0x08));
    assert_eq!(final_value(&probe, regmap::RSP), Some(0x8fec));

    // A DPL-0 gate from CPL 3 is #GP(vector * 8 + 2).
    let mut probe = with_idt(protected());
    cache(&mut probe, 1, 0x43, 0, 0xffff_ffff, 0xc0fb);
    lift(&mut probe, PROT32, &[0xcd, 0x81]).unwrap();
    assert_eq!(
        probe.fired_codes.first(),
        Some(&("#GP", Some(0x81 * 8 + 2)))
    );
    // INT1 reports EXT on nested faults: an empty (invalid-type) vector 1
    // is #GP(vector * 8 + 2 + 1).
    let mut probe = with_idt(protected());
    probe.write_memory(0x4008, 0, 8);
    lift(&mut probe, PROT32, &[0xf1]).unwrap();
    assert_eq!(probe.fired_codes.first(), Some(&("#GP", Some(8 + 3))));
}

#[test]
fn into_and_bound_deliver_only_when_raised() {
    let mut probe = with_idt(protected());
    probe.registers.insert(FLAG_KEY | regmap::OF, 0);
    let control = lift(&mut probe, PROT32, &[0xce]).unwrap(); // into
    assert_eq!(target(&control), Some(0x1001));
    assert!(stores(&probe).is_empty());
    // BOUND out of range: #BR delivered with the BOUND's own address saved
    // and RF set in the pushed image.
    probe = with_idt(protected());
    probe.write_memory(
        0x4000 + 5 * 8,
        u128::from(gate(0x08, 0x0040_2000, 0x8e, 0)),
        8,
    );
    probe.registers.insert(regmap::RBX, 0x3000);
    probe.write_memory(0x3000, 0x0000_0010_0000_0000, 8);
    probe.registers.insert(regmap::RAX, 0x20);
    let control = lift(&mut probe, PROT32, &[0x62, 0x03]).unwrap(); // bound eax, [ebx]
    assert!(probe.fired.is_empty(), "{:?}", probe.fired);
    assert_eq!(target(&control), Some(0x40_2000));
    assert_eq!(store_at(&probe, 0x7ff4), Some((32, Some(0x1000))));
    let (_, flags) = store_at(&probe, 0x7ffc).unwrap();
    assert_eq!(flags.unwrap() & (1 << 16), 1 << 16);
}

#[test]
fn long_mode_int_uses_16_byte_gates_and_the_ist() {
    let mut probe = long_mode();
    user64(&mut probe);
    probe.registers.insert(regmap::IDTR_BASE, 0x4000);
    probe.registers.insert(regmap::IDTR_LIMIT, 0xfff);
    let (low, high) = gate16(0x58, 0xffff_8000_0000_2000, 0xee, 1);
    probe.write_memory(0x4000 + 0x80 * 16, u128::from(low), 8);
    probe.write_memory(0x4000 + 0x80 * 16 + 8, u128::from(high), 8);
    let control = lift(&mut probe, LONG64, &[0xcd, 0x80]).unwrap();
    assert!(probe.fired.is_empty(), "{:?}", probe.fired);
    assert_eq!(target(&control), Some(0xffff_8000_0000_2000));
    // IST1 (A008h) aligned down to A000h; SS, RSP, RFLAGS, CS, RIP.
    assert_eq!(store_at(&probe, 0x9ff8), Some((16, Some(0x4b))));
    assert_eq!(store_at(&probe, 0x9ff0), Some((64, Some(0x8000))));
    assert_eq!(store_at(&probe, 0x9fe0), Some((16, Some(0x63))));
    assert_eq!(store_at(&probe, 0x9fd8), Some((64, Some(0x1002))));
    assert_eq!(final_value(&probe, regmap::RSP), Some(0x9fd8));
    assert_eq!(final_value(&probe, regmap::SEG_BASE + 1), Some(0x58));
    assert_eq!(final_value(&probe, regmap::SEG_BASE + 2), Some(0));
}

#[test]
fn flat_model_keeps_int_as_a_trap_terminal() {
    let mut probe = Probe::default();
    let control = lift(&mut probe, PROT32, &[0xcd, 0x80]).unwrap();
    assert!(is_trap(&control));
    assert!(stores(&probe).is_empty());
}

// ── fast system calls ───────────────────────────────────────────────────────

#[test]
fn sysenter_and_syscall_load_fixed_flat_caches() {
    let mut probe = protected();
    cache(&mut probe, 1, 0x43, 0, 0xffff_ffff, 0xc0fb);
    probe.registers.insert(regmap::RFLAGS_CONTROL, 2 | (1 << 9));
    probe.keyed_choices.insert(MSR_KEY_BASE | 0x174, 0x08);
    probe.keyed_choices.insert(MSR_KEY_BASE | 0x175, 0x9000);
    probe.keyed_choices.insert(MSR_KEY_BASE | 0x176, 0x40_1000);
    let control = lift(&mut probe, PROT32, &[0x0f, 0x34]).unwrap();
    assert!(probe.fired.is_empty(), "{:?}", probe.fired);
    assert_eq!(target(&control), Some(0x40_1000));
    assert_eq!(final_value(&probe, regmap::SEG_BASE + 1), Some(0x08));
    assert_eq!(final_value(&probe, regmap::SEG_ATTR_BASE + 1), Some(0xc09b));
    assert_eq!(final_value(&probe, regmap::SEG_BASE + 2), Some(0x10));
    assert_eq!(final_value(&probe, regmap::SEG_ATTR_BASE + 2), Some(0xc093));
    assert_eq!(
        final_value(&probe, regmap::SEG_LIMIT_BASE + 2),
        Some(0xffff_ffff)
    );
    assert_eq!(final_value(&probe, regmap::RSP), Some(0x9000));

    // 64-bit SYSCALL: CS/SS from STAR[47:32], a 64-bit CS.
    let mut probe = long_mode();
    user64(&mut probe);
    probe.keyed_choices.insert(MSR_KEY_BASE | 0xc000_0080, 1);
    probe
        .keyed_choices
        .insert(MSR_KEY_BASE | 0xc000_0081, 0x0023_0010_0000_0000);
    probe
        .keyed_choices
        .insert(MSR_KEY_BASE | 0xc000_0082, 0xffff_8000_0000_3000);
    probe
        .keyed_choices
        .insert(MSR_KEY_BASE | 0xc000_0084, 0x200);
    let control = lift(&mut probe, LONG64, &[0x0f, 0x05]).unwrap();
    assert!(probe.fired.is_empty(), "{:?}", probe.fired);
    assert_eq!(target(&control), Some(0xffff_8000_0000_3000));
    assert_eq!(final_value(&probe, regmap::SEG_BASE + 1), Some(0x10));
    assert_eq!(final_value(&probe, regmap::SEG_ATTR_BASE + 1), Some(0xa09b));
    assert_eq!(final_value(&probe, regmap::SEG_BASE + 2), Some(0x18));
    assert_eq!(final_value(&probe, regmap::RCX), Some(0x1002));

    // SYSRET under AMD's choice loads only the SS selector.
    let mut probe = long_mode();
    probe.keyed_choices.insert(MSR_KEY_BASE | 0xc000_0080, 1);
    probe
        .keyed_choices
        .insert(MSR_KEY_BASE | 0xc000_0081, 0x0023_0010_0000_0000);
    probe.keyed_choices.insert(SYSRET_LOADS_SS_CACHE, 0);
    probe.registers.insert(regmap::RCX, 0x40_0000);
    probe.registers.insert(11, 0x202);
    let control = lift(&mut probe, LONG64, &[0x48, 0x0f, 0x07]).unwrap(); // sysretq
    assert!(probe.fired.is_empty(), "{:?}", probe.fired);
    assert_eq!(target(&control), Some(0x40_0000));
    assert_eq!(final_value(&probe, regmap::SEG_BASE + 1), Some(0x33));
    assert_eq!(final_value(&probe, regmap::SEG_ATTR_BASE + 1), Some(0xa0fb));
    assert_eq!(final_value(&probe, regmap::SEG_BASE + 2), Some(0x2b));
    assert_eq!(
        final_value(&probe, regmap::SEG_ATTR_BASE + 2),
        Some(DATA_AR)
    );
}

// ── native near CALL ────────────────────────────────────────────────────────

#[test]
fn native_call_route_checks_the_code_segment_limit() {
    for (target, faults) in [(0x800u128, false), (0x2000, true)] {
        let mut probe = protected();
        probe.native_stack_effects = true;
        cache(&mut probe, 1, 0x08, 0, 0xfff, CODE_AR);
        probe.registers.insert(regmap::RAX, target);
        lift(&mut probe, PROT32, &[0xff, 0xd0]).unwrap(); // call eax
        assert!(stores(&probe).is_empty());
        assert_eq!(probe.fired == vec!["#GP"], faults, "{target:#x}");
    }
    // A direct target past the limit.
    let mut probe = protected();
    probe.native_stack_effects = true;
    cache(&mut probe, 1, 0x08, 0, 0xfff, CODE_AR);
    lift(&mut probe, PROT32, &[0xe8, 0x00, 0x10, 0x00, 0x00]).unwrap();
    assert_eq!(probe.fired, vec!["#GP"]);
    let _ = loads(&probe);
    let _ = Event::Require;
}

#[test]
fn inner_ring_call_gate_copies_its_parameters_and_respects_a_16_bit_new_stack() {
    let mut probe = protected();
    cache(&mut probe, 1, 0x43, 0, 0xffff_ffff, 0xc0fb);
    cache(&mut probe, 2, 0x4b, 0, 0xffff_ffff, 0xc0f3);
    probe.keyed_choices.insert(FAR_SELECTOR_PUSH_ZERO_FILLS, 1);
    // A ring-3 gate copying two doublewords.
    probe.write_memory(GDT + 0x38, u128::from(gate(0x08, 0x0040_2000, 0xec, 2)), 8);
    probe.write_memory(0x8000, 0x1111_1111, 4);
    probe.write_memory(0x8004, 0x2222_2222, 4);
    // SS0:ESP0 = 10h:0001_9000h; SS 10h made a 16-bit (B = 0) stack.
    probe.write_memory(GDT + 0x10, u128::from(seg_desc(0, 0xfffff, 0x92, 0x8)), 8);
    probe.write_memory(TSS_OLD + 4, 0x1_9000, 4);
    probe.write_memory(TSS_OLD + 8, 0x10, 2);
    let control = lift(
        &mut probe,
        PROT32,
        &[0x9a, 0x00, 0x00, 0x00, 0x00, 0x3b, 0x00],
    )
    .unwrap();
    assert!(probe.fired.is_empty(), "{:?}", probe.fired);
    assert_eq!(target(&control), Some(0x0040_2000));
    // With B clear the pushes use SP: SS at 8FFCh, ESP, then the
    // parameters in their original order, then CS:EIP.
    assert_eq!(store_at(&probe, 0x8ffc), Some((16, Some(0x4b))));
    assert_eq!(store_at(&probe, 0x8ff8), Some((32, Some(0x8000))));
    assert_eq!(store_at(&probe, 0x8ff4), Some((32, Some(0x2222_2222))));
    assert_eq!(store_at(&probe, 0x8ff0), Some((32, Some(0x1111_1111))));
    assert_eq!(store_at(&probe, 0x8fec), Some((16, Some(0x43))));
    assert_eq!(store_at(&probe, 0x8fe8), Some((32, Some(0x1007))));
    // ESP[31:16] of the TSS value is kept with B clear.
    assert_eq!(final_value(&probe, regmap::RSP), Some(0x1_8fe8));
}
