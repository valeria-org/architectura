//! Concrete tests of the opt-in architectural segmentation model and of the
//! flat default it leaves unchanged. Lifts run through the public
//! [`crate::x86::lift`] boundary into the folding [`Probe`], with segment caches,
//! descriptor tables and memory seeded per test.
use crate::x86::test_probe::{Event, Probe, FLAG_KEY, V};
use crate::x86::{regmap, PROT32, REAL16};
use architectura_core::{
    BinaryMode, ControlDestination, ControlTarget, CpuMode, LiftCtx, LiftError, NoState,
    SegmentationModel, SemanticControl,
};

pub(crate) const GDT: u64 = 0x1000;
pub(crate) const TSS_OLD: u64 = 0x5000;
pub(crate) const TSS_NEW: u64 = 0x6000;

pub(crate) fn seg_desc(base: u32, limit: u32, access: u8, flags: u8) -> u64 {
    u64::from(limit & 0xffff)
        | (u64::from(base & 0x00ff_ffff) << 16)
        | (u64::from(access) << 40)
        | (u64::from((limit >> 16) & 0xf) << 48)
        | (u64::from(flags & 0xf) << 52)
        | (u64::from(base >> 24) << 56)
}

pub(crate) fn gate(selector: u16, offset: u32, access: u8, params: u8) -> u64 {
    u64::from(offset & 0xffff)
        | (u64::from(selector) << 16)
        | (u64::from(params) << 32)
        | (u64::from(access) << 40)
        | (u64::from(offset >> 16) << 48)
}

/// Flat 4 GiB cache attributes (VMX layout) for a data or code segment.
pub(crate) const DATA_AR: u128 = 0xc093;
pub(crate) const CODE_AR: u128 = 0xc09b;

pub(crate) fn cache(probe: &mut Probe, i: u32, selector: u128, base: u128, limit: u128, ar: u128) {
    let r = &mut probe.registers;
    r.insert(regmap::SEG_BASE + i, selector);
    let base_cid = match i {
        4 => regmap::FS_BASE,
        5 => regmap::GS_BASE,
        _ => regmap::SEG_CACHE_BASE + i,
    };
    r.insert(base_cid, base);
    r.insert(regmap::SEG_LIMIT_BASE + i, limit);
    r.insert(regmap::SEG_ATTR_BASE + i, ar);
}

/// Legacy protected mode at CPL 0 with flat segments and a GDT at 1000h:
/// 08 ring-0 code, 10 ring-0 data (not accessed), 18 ring-3 data, 20 data
/// not present, 28 busy 32-bit TSS at 5000h (TR), 30 available 32-bit TSS
/// at 6000h, 38 ring-3 call gate to 08:00402000, 40 ring-3 code, 48 ring-3
/// data, 50 ring-0 code readable.
pub(crate) fn protected() -> Probe {
    let mut probe = Probe {
        segmentation: SegmentationModel::Architectural,
        ..Probe::default()
    };
    for (i, selector, ar) in [
        (0, 0x10, DATA_AR),
        (1, 0x08, CODE_AR),
        (2, 0x10, DATA_AR),
        (3, 0x10, DATA_AR),
        (4, 0x10, DATA_AR),
        (5, 0x10, DATA_AR),
    ] {
        cache(&mut probe, i, selector, 0, 0xffff_ffff, ar);
    }
    let r = &mut probe.registers;
    r.insert(regmap::CR_BASE, 1);
    r.insert(regmap::CR_BASE + 4, 0);
    r.insert(regmap::CR_BASE + 3, 0);
    r.insert(regmap::RFLAGS_CONTROL, 2);
    r.insert(regmap::EFER_LMA, 0);
    r.insert(regmap::A20M, 0);
    r.insert(regmap::GDTR_BASE, u128::from(GDT));
    r.insert(regmap::GDTR_LIMIT, 0xff);
    r.insert(regmap::LDTR, 0);
    r.insert(regmap::LDTR_BASE, 0);
    r.insert(regmap::LDTR_LIMIT, 0);
    r.insert(regmap::LDTR_ATTR, 0x1_0000);
    r.insert(regmap::TR, 0x28);
    r.insert(regmap::TR_BASE, u128::from(TSS_OLD));
    r.insert(regmap::TR_LIMIT, 0x67);
    r.insert(regmap::TR_ATTR, 0x8b);
    r.insert(regmap::NMI_BLOCKED, 0);
    for cid in 0..8 {
        r.insert(cid, 0);
        r.insert(FLAG_KEY | cid, 0);
    }
    r.insert(regmap::RSP, 0x8000);
    let entries = [
        0,
        seg_desc(0, 0xfffff, 0x9b, 0xc),
        seg_desc(0, 0xfffff, 0x92, 0xc),
        seg_desc(0, 0xfffff, 0xf2, 0xc),
        seg_desc(0, 0xfffff, 0x12, 0xc),
        seg_desc(TSS_OLD as u32, 0x67, 0x8b, 0),
        seg_desc(TSS_NEW as u32, 0x67, 0x89, 0),
        gate(0x08, 0x0040_2000, 0xec, 0),
        seg_desc(0, 0xfffff, 0xfb, 0xc),
        seg_desc(0, 0xfffff, 0xf3, 0xc),
        seg_desc(0, 0xfffff, 0x9a, 0xc),
    ];
    for (n, entry) in entries.into_iter().enumerate() {
        probe.write_memory(GDT + 8 * n as u64, u128::from(entry), 8);
    }
    probe
}

/// Real-address mode with DS/ES/SS/CS at selector 0 (base 0, limit FFFFh).
pub(crate) fn real() -> Probe {
    let mut probe = Probe {
        segmentation: SegmentationModel::Architectural,
        ..Probe::default()
    };
    for i in 0..6 {
        cache(&mut probe, i, 0, 0, 0xffff, 0x93);
    }
    let r = &mut probe.registers;
    r.insert(regmap::CR_BASE, 0);
    r.insert(regmap::CR_BASE + 4, 0);
    r.insert(regmap::RFLAGS_CONTROL, 2);
    r.insert(regmap::A20M, 0);
    r.insert(regmap::NMI_BLOCKED, 0);
    for cid in 0..8 {
        r.insert(cid, 0);
        r.insert(FLAG_KEY | cid, 0);
    }
    probe
}

pub(crate) fn lift(
    probe: &mut Probe,
    mode: CpuMode,
    bytes: &[u8],
) -> Result<SemanticControl<V>, LiftError> {
    let bitness = if mode == PROT32 {
        32
    } else if mode == crate::x86::LONG64 {
        64
    } else {
        16
    };
    let decoded =
        iced_x86::Decoder::with_ip(bitness, bytes, 0x1000, iced_x86::DecoderOptions::NONE).decode();
    assert_eq!(decoded.len(), bytes.len(), "{bytes:02x?} decodes whole");
    let insn = crate::x86::decode::IcedInsn::try_from(decoded).unwrap();
    let index = crate::x86::decode::sem_index(insn.instruction()).expect("table row");
    let entry = architectura_core::lookup(crate::x86::X86_SEMANTICS, index).unwrap();
    let mut state = NoState;
    let mut ctx = LiftCtx {
        emitter: probe,
        arch: &crate::x86::X86_MANIFEST,
        mode,
        profile: crate::x86::profile_of(mode).unwrap(),
        insn_va: 0x1000,
        next_va: 0x1000 + bytes.len() as u64,
        image: None,
        binary_mode: BinaryMode::Image,
        arch_state: &mut state,
    };
    crate::x86::lift(&mut ctx, &insn, entry)
}

pub(crate) fn loads(probe: &Probe) -> Vec<(u64, u16, u16)> {
    probe
        .events
        .iter()
        .filter_map(|e| match *e {
            Event::Load {
                addr,
                addr_bits,
                bits,
            } => Some((addr.expect("known address"), addr_bits, bits)),
            _ => None,
        })
        .collect()
}

pub(crate) fn stores(probe: &Probe) -> Vec<(u64, u16, Option<u128>)> {
    probe
        .events
        .iter()
        .filter_map(|e| match *e {
            Event::Store {
                addr, bits, value, ..
            } => Some((addr.expect("known address"), bits, value)),
            _ => None,
        })
        .collect()
}

pub(crate) fn final_value(probe: &Probe, cid: u32) -> Option<u128> {
    probe.written(cid).expect("register written")
}

pub(crate) fn target(control: &SemanticControl<V>) -> Option<u128> {
    let mut found = None;
    for successor in control.edges().map(|e| e.successors()).unwrap_or_default() {
        if let ControlDestination::Target(ControlTarget::Indirect(v)) = successor.destination() {
            found = v.known;
        }
    }
    if let Some(call) = control.call()
        && let ControlDestination::Target(ControlTarget::Indirect(v)) = call.target().destination()
    {
        found = v.known;
    }
    found
}

// ── flat default ─────────────────────────────────────────────────────────────

#[test]
fn flat_model_leaves_addresses_and_segment_loads_unchanged() {
    // REAL16 `mov ax, [bx]` under the default model: the 16-bit offset,
    // zero-extended to the 32-bit linear width, is the address, and no
    // hidden-cache register is read or written.
    let mut probe = Probe::default();
    probe.registers.insert(regmap::RBX, 0x10);
    lift(&mut probe, REAL16, &[0x8b, 0x07]).unwrap();
    assert_eq!(loads(&probe), vec![(0x10, 32, 16)]);
    assert!(probe.fired.is_empty());
    // The offset still wraps at the 16-bit address size: `mov ax, [bx+2]`
    // with BX = FFFFh reads offset 0001h, not 10001h.
    let mut probe = Probe::default();
    probe.registers.insert(regmap::RBX, 0xffff);
    lift(&mut probe, REAL16, &[0x8b, 0x47, 0x02]).unwrap();
    assert_eq!(loads(&probe), vec![(0x1, 32, 16)]);
    // MOV DS keeps the flat route: only the selector is written.
    let mut probe = Probe::default();
    probe.registers.insert(regmap::RAX, 0x10);
    let _ = lift(&mut probe, PROT32, &[0x8e, 0xd8]);
    assert!(!probe.events.iter().any(|e| matches!(
        e,
        Event::WriteReg { cid, .. } if (regmap::SEG_CACHE_BASE..=regmap::EFER_LMA).contains(cid)
    )));
}

// ── address formation ────────────────────────────────────────────────────────

#[test]
fn protected_accesses_add_the_base_and_check_the_limit() {
    let mut probe = protected();
    cache(&mut probe, 3, 0x10, 0x2_0000, 0xfff, DATA_AR);
    probe.registers.insert(regmap::RBX, 0x100);
    lift(&mut probe, PROT32, &[0x8b, 0x03]).unwrap();
    assert_eq!(loads(&probe), vec![(0x2_0100, 32, 32)]);
    assert!(probe.fired.is_empty());

    // The last byte of a dword at FFEh is past the limit: #GP(0).
    let mut probe = protected();
    cache(&mut probe, 3, 0x10, 0x2_0000, 0xfff, DATA_AR);
    probe.registers.insert(regmap::RBX, 0xffe);
    lift(&mut probe, PROT32, &[0x8b, 0x03]).unwrap();
    assert_eq!(probe.fired, vec!["#GP"]);

    // A write to a read-only data segment: #GP(0).
    let mut probe = protected();
    cache(&mut probe, 3, 0x10, 0, 0xffff_ffff, 0xc091);
    lift(&mut probe, PROT32, &[0x89, 0x03]).unwrap();
    assert_eq!(probe.fired, vec!["#GP"]);

    // An unusable (null-loaded) segment: #GP(0).
    let mut probe = protected();
    cache(&mut probe, 0, 0, 0, 0, 0x1_0000);
    lift(&mut probe, PROT32, &[0x26, 0x8b, 0x03]).unwrap();
    assert_eq!(probe.fired, vec!["#GP"]);
}

#[test]
fn expand_down_segments_accept_only_offsets_above_the_limit() {
    for (offset, faults) in [(0x800u128, true), (0x2000, false), (0xffff_fffe, true)] {
        let mut probe = protected();
        // Expand-down writable accessed data, B = 1, limit FFFh.
        cache(&mut probe, 3, 0x10, 0, 0xfff, 0x4097);
        probe.registers.insert(regmap::RBX, offset);
        lift(&mut probe, PROT32, &[0x8b, 0x03]).unwrap();
        assert_eq!(!probe.fired.is_empty(), faults, "{offset:#x}");
    }
}

#[test]
fn stack_accesses_raise_the_stack_fault() {
    let mut probe = protected();
    cache(&mut probe, 2, 0x10, 0x3_0000, 0xfff, DATA_AR);
    probe.registers.insert(regmap::RSP, 0x100);
    lift(&mut probe, PROT32, &[0x50]).unwrap();
    assert_eq!(stores(&probe), vec![(0x3_00fc, 32, Some(0))]);
    assert!(probe.fired.is_empty());

    let mut probe = protected();
    cache(&mut probe, 2, 0x10, 0x3_0000, 0xfff, DATA_AR);
    probe.registers.insert(regmap::RSP, 0x2000);
    lift(&mut probe, PROT32, &[0x50]).unwrap();
    assert_eq!(probe.fired, vec!["#SS"]);
}

#[test]
fn real_mode_linear_addresses_follow_the_base_and_a20() {
    let mut probe = real();
    cache(&mut probe, 3, 0x1234, 0x1_2340, 0xffff, 0x93);
    probe.registers.insert(regmap::RBX, 0x10);
    lift(&mut probe, REAL16, &[0x8b, 0x07]).unwrap();
    assert_eq!(loads(&probe), vec![(0x1_2350, 32, 16)]);

    // FFFF:0020 is 100010h; with A20M# asserted bit 20 is cleared.
    for (a20m, linear) in [(0u128, 0x10_0010u64), (1, 0x10)] {
        let mut probe = real();
        cache(&mut probe, 3, 0xffff, 0xf_fff0, 0xffff, 0x93);
        probe.registers.insert(regmap::RBX, 0x20);
        probe.registers.insert(regmap::A20M, a20m);
        lift(&mut probe, REAL16, &[0x8b, 0x07]).unwrap();
        assert_eq!(loads(&probe), vec![(linear, 32, 16)]);
    }

    // Real-mode limits still apply (FFFFh): a word at FFFFh faults.
    let mut probe = real();
    probe.registers.insert(regmap::RBX, 0xffff);
    lift(&mut probe, REAL16, &[0x8b, 0x07]).unwrap();
    assert_eq!(probe.fired, vec!["#GP"]);
}

// ── segment loads ───────────────────────────────────────────────────────────

#[test]
fn protected_mov_ds_fetches_checks_and_marks_the_descriptor_accessed() {
    let mut probe = protected();
    probe.registers.insert(regmap::RAX, 0x10);
    lift(&mut probe, PROT32, &[0x8e, 0xd8]).unwrap();
    assert!(probe.fired.is_empty(), "{:?}", probe.fired);
    assert_eq!(loads(&probe), vec![(GDT + 0x10, 64, 64)]);
    assert_eq!(stores(&probe), vec![(GDT + 0x15, 8, Some(0x93))]);
    assert_eq!(final_value(&probe, regmap::SEG_BASE + 3), Some(0x10));
    assert_eq!(final_value(&probe, regmap::SEG_CACHE_BASE + 3), Some(0));
    assert_eq!(
        final_value(&probe, regmap::SEG_LIMIT_BASE + 3),
        Some(0xffff_ffff)
    );
    assert_eq!(final_value(&probe, regmap::SEG_ATTR_BASE + 3), Some(0xc093));
}

#[test]
fn protected_segment_load_faults() {
    for (selector, fault) in [
        (0x20u128, "#NP"), // not present
        (0x13, "#GP"),     // RPL 3 > DPL 0
        (0x08, "#GP"),     // execute/read code is loadable... but 08 is readable
        (0x100, "#GP"),    // beyond the GDT limit
        (0x28, "#GP"),     // a TSS is not a data segment
    ] {
        let mut probe = protected();
        probe.registers.insert(regmap::RAX, selector);
        lift(&mut probe, PROT32, &[0x8e, 0xd8]).unwrap();
        if selector == 0x08 {
            // Readable code is a valid DS target.
            assert!(probe.fired.is_empty(), "{selector:#x}: {:?}", probe.fired);
        } else {
            assert_eq!(probe.fired.first(), Some(&fault), "{selector:#x}");
        }
    }
    // A null DS selector loads an unusable segment without a memory access.
    let mut probe = protected();
    lift(&mut probe, PROT32, &[0x8e, 0xd8]).unwrap();
    assert!(probe.fired.is_empty());
    assert!(loads(&probe).is_empty());
    assert_eq!(
        final_value(&probe, regmap::SEG_ATTR_BASE + 3),
        Some(0x1_0000)
    );
    // A null SS selector faults.
    let mut probe = protected();
    lift(&mut probe, PROT32, &[0x8e, 0xd0]).unwrap();
    assert_eq!(probe.fired.first(), Some(&"#GP"));
    // SS must be writable data at DPL = CPL: ring-3 data at CPL 0 faults.
    let mut probe = protected();
    probe.registers.insert(regmap::RAX, 0x18);
    lift(&mut probe, PROT32, &[0x8e, 0xd0]).unwrap();
    assert_eq!(probe.fired.first(), Some(&"#GP"));
}

#[test]
fn real_mode_segment_loads_set_selector_and_base_only() {
    let mut probe = real();
    // A 4 GiB limit left by protected mode ("unreal" mode).
    cache(&mut probe, 3, 0, 0, 0xffff_ffff, 0xc093);
    probe.registers.insert(regmap::RAX, 0x1234);
    lift(&mut probe, REAL16, &[0x8e, 0xd8]).unwrap();
    assert_eq!(final_value(&probe, regmap::SEG_BASE + 3), Some(0x1234));
    assert_eq!(
        final_value(&probe, regmap::SEG_CACHE_BASE + 3),
        Some(0x1_2340)
    );
    // Limit and attributes stay as cached ("unreal" mode is preserved).
    assert_eq!(
        probe.registers.get(&(regmap::SEG_LIMIT_BASE + 3)),
        Some(&0xffff_ffff)
    );
    assert_eq!(
        probe.registers.get(&(regmap::SEG_ATTR_BASE + 3)),
        Some(&0xc093)
    );
    assert!(loads(&probe).is_empty());
}

#[test]
fn far_pointer_loads_load_the_segment_and_the_offset() {
    let mut probe = protected();
    probe.write_memory(0x3000, 0x0010_1234_5678, 6);
    probe.registers.insert(regmap::RBX, 0x3000);
    lift(&mut probe, PROT32, &[0xc5, 0x03]).unwrap(); // lds eax, [ebx]
    assert!(probe.fired.is_empty(), "{:?}", probe.fired);
    assert_eq!(final_value(&probe, regmap::SEG_BASE + 3), Some(0x10));
    assert_eq!(final_value(&probe, regmap::RAX), Some(0x1234_5678));
}

// ── descriptor tables ───────────────────────────────────────────────────────

#[test]
fn lgdt_and_sgdt_are_exact() {
    let mut probe = protected();
    probe.write_memory(0x3000, 0x1234_5678_0027, 6);
    lift(
        &mut probe,
        PROT32,
        &[0x0f, 0x01, 0x15, 0x00, 0x30, 0x00, 0x00],
    )
    .unwrap();
    assert!(probe.fired.is_empty());
    assert_eq!(final_value(&probe, regmap::GDTR_BASE), Some(0x1234_5678));
    assert_eq!(final_value(&probe, regmap::GDTR_LIMIT), Some(0x27));
    // A 16-bit operand size loads a 24-bit base.
    let mut probe = protected();
    probe.write_memory(0x3000, 0x1234_5678_0027, 6);
    lift(
        &mut probe,
        PROT32,
        &[0x66, 0x0f, 0x01, 0x15, 0x00, 0x30, 0x00, 0x00],
    )
    .unwrap();
    assert_eq!(final_value(&probe, regmap::GDTR_BASE), Some(0x34_5678));
    // CPL 3: #GP(0).
    let mut probe = protected();
    probe.registers.insert(regmap::SEG_BASE + 1, 0x43);
    lift(
        &mut probe,
        PROT32,
        &[0x0f, 0x01, 0x15, 0x00, 0x30, 0x00, 0x00],
    )
    .unwrap();
    assert_eq!(probe.fired, vec!["#GP"]);
    // SGDT stores limit then the 32-bit base.
    let mut probe = protected();
    lift(
        &mut probe,
        PROT32,
        &[0x0f, 0x01, 0x05, 0x00, 0x40, 0x00, 0x00],
    )
    .unwrap();
    assert_eq!(
        stores(&probe),
        vec![(0x4000, 48, Some((u128::from(GDT) << 16) | 0xff))]
    );
}

#[test]
fn lar_lsl_verr_verw_report_through_zf() {
    let mut probe = protected();
    probe.registers.insert(regmap::RAX, 0x10);
    lift(&mut probe, PROT32, &[0x66, 0x0f, 0x02, 0xc0]).unwrap(); // lar ax, ax
    assert_eq!(final_value(&probe, regmap::RAX), Some(0x9200));
    assert_eq!(final_value(&probe, FLAG_KEY | regmap::ZF), Some(1));
    let mut probe = protected();
    probe.registers.insert(regmap::RAX, 0x10);
    lift(&mut probe, PROT32, &[0x0f, 0x03, 0xc0]).unwrap(); // lsl eax, eax
    assert_eq!(final_value(&probe, regmap::RAX), Some(0xffff_ffff));
    // VERW of an execute/read code segment: not writable.
    let mut probe = protected();
    probe.registers.insert(regmap::RAX, 0x08);
    lift(&mut probe, PROT32, &[0x0f, 0x00, 0xe8]).unwrap();
    assert_eq!(final_value(&probe, FLAG_KEY | regmap::ZF), Some(0));
    // A null selector is never accessible.
    let mut probe = protected();
    lift(&mut probe, PROT32, &[0x0f, 0x00, 0xe0]).unwrap(); // verr ax
    assert_eq!(final_value(&probe, FLAG_KEY | regmap::ZF), Some(0));
}

// ── far transfers and task switches ─────────────────────────────────────────

#[test]
fn far_call_to_a_code_segment_pushes_cs_and_eip() {
    let mut probe = protected();
    // call far 0008:00401000
    let control = lift(
        &mut probe,
        PROT32,
        &[0x9a, 0x00, 0x10, 0x40, 0x00, 0x08, 0x00],
    )
    .unwrap();
    assert!(probe.fired.is_empty(), "{:?}", probe.fired);
    let pushed = stores(&probe);
    assert!(pushed.contains(&(0x7ffc, 16, Some(0x08))), "{pushed:x?}");
    assert!(pushed.contains(&(0x7ff8, 32, Some(0x1007))), "{pushed:x?}");
    assert_eq!(final_value(&probe, regmap::RSP), Some(0x7ff8));
    assert_eq!(final_value(&probe, regmap::SEG_BASE + 1), Some(0x08));
    assert_eq!(target(&control), Some(0x0040_1000));
}

#[test]
fn call_gate_to_an_inner_ring_switches_stacks_through_the_tss() {
    let mut probe = protected();
    // CPL 3: CS = 43h (ring-3 code), SS = 4Bh (ring-3 data), ESP = 8000h.
    cache(&mut probe, 1, 0x43, 0, 0xffff_ffff, 0xc0fb);
    cache(&mut probe, 2, 0x4b, 0, 0xffff_ffff, 0xc0f3);
    // TSS: ESP0 = 9000h, SS0 = 10h.
    probe.write_memory(TSS_OLD + 4, 0x9000, 4);
    probe.write_memory(TSS_OLD + 8, 0x10, 2);
    // call far 003B:0 through the ring-3 call gate (RPL 3).
    let control = lift(
        &mut probe,
        PROT32,
        &[0x9a, 0x00, 0x00, 0x00, 0x00, 0x3b, 0x00],
    )
    .unwrap();
    assert!(probe.fired.is_empty(), "{:?}", probe.fired);
    let pushed = stores(&probe);
    for expected in [
        (0x8ffc, 16, Some(0x4b)),
        (0x8ff8, 32, Some(0x8000)),
        (0x8ff4, 16, Some(0x43)),
        (0x8ff0, 32, Some(0x1007)),
    ] {
        assert!(pushed.contains(&expected), "{expected:x?} in {pushed:x?}");
    }
    assert_eq!(final_value(&probe, regmap::SEG_BASE + 2), Some(0x10));
    assert_eq!(final_value(&probe, regmap::RSP), Some(0x8ff0));
    assert_eq!(final_value(&probe, regmap::SEG_BASE + 1), Some(0x08));
    assert_eq!(target(&control), Some(0x0040_2000));
}

#[test]
fn far_jump_to_a_tss_switches_tasks() {
    let mut probe = protected();
    // The incoming task: EIP 1234h, flat ring-0 segments, no LDT.
    probe.write_memory(TSS_NEW + 0x20, 0x1234, 4);
    probe.write_memory(TSS_NEW + 0x24, 0x2, 4);
    probe.write_memory(TSS_NEW + 0x28, 0xaaaa, 4); // EAX
    for (i, selector) in [0x10u128, 0x08, 0x10, 0x10, 0x10, 0x10]
        .into_iter()
        .enumerate()
    {
        probe.write_memory(TSS_NEW + 0x48 + 4 * i as u64, selector, 2);
    }
    probe.write_memory(TSS_NEW + 0x60, 0, 2);
    probe.write_memory(TSS_NEW + 0x64, 0, 2);
    // jmp far 0030:0
    let control = lift(
        &mut probe,
        PROT32,
        &[0xea, 0x00, 0x00, 0x00, 0x00, 0x30, 0x00],
    )
    .unwrap();
    assert!(probe.fired.is_empty(), "{:?}", probe.fired);
    let stored = stores(&probe);
    // The outgoing EIP is the next instruction, saved in the old TSS.
    assert!(
        stored.contains(&(TSS_OLD + 0x20, 32, Some(0x1007))),
        "{stored:x?}"
    );
    // Old TSS not busy (89h), new TSS busy (8Bh).
    assert!(stored.contains(&(GDT + 0x2d, 8, Some(0x89))), "{stored:x?}");
    assert!(stored.contains(&(GDT + 0x35, 8, Some(0x8b))), "{stored:x?}");
    assert_eq!(final_value(&probe, regmap::TR), Some(0x30));
    assert_eq!(
        final_value(&probe, regmap::TR_BASE),
        Some(u128::from(TSS_NEW))
    );
    assert_eq!(final_value(&probe, regmap::RAX), Some(0xaaaa));
    assert_eq!(final_value(&probe, regmap::CR_BASE).map(|v| v & 8), Some(8));
    assert_eq!(target(&control), Some(0x1234));
}

// ── RETF / IRET ─────────────────────────────────────────────────────────────

#[test]
fn real_mode_iret_pops_ip_cs_and_flags() {
    let mut probe = real();
    probe.registers.insert(regmap::RSP, 0x100);
    probe.write_memory(0x100, 0x1234, 2);
    probe.write_memory(0x102, 0x2000, 2);
    probe.write_memory(0x104, 0x0202, 2);
    let control = lift(&mut probe, REAL16, &[0xcf]).unwrap();
    assert!(probe.fired.is_empty(), "{:?}", probe.fired);
    assert_eq!(final_value(&probe, regmap::SEG_BASE + 1), Some(0x2000));
    assert_eq!(
        final_value(&probe, regmap::SEG_CACHE_BASE + 1),
        Some(0x2_0000)
    );
    assert_eq!(final_value(&probe, regmap::RSP), Some(0x106));
    assert_eq!(
        final_value(&probe, regmap::RFLAGS_CONTROL).map(|v| v & 0x200),
        Some(0x200)
    );
    assert_eq!(target(&control), Some(0x1234));
}

#[test]
fn protected_iret_same_and_outer_privilege() {
    // Same privilege: EIP, CS, EFLAGS.
    let mut probe = protected();
    probe.write_memory(0x8000, 0x0040_1000, 4);
    probe.write_memory(0x8004, 0x08, 4);
    probe.write_memory(0x8008, 0x202, 4);
    let control = lift(&mut probe, PROT32, &[0xcf]).unwrap();
    assert!(probe.fired.is_empty(), "{:?}", probe.fired);
    assert_eq!(final_value(&probe, regmap::RSP), Some(0x800c));
    assert_eq!(target(&control), Some(0x0040_1000));
    assert_eq!(final_value(&probe, regmap::NMI_BLOCKED), Some(0));

    // Outer privilege: CS 43h, then ESP and SS 4Bh; DS (ring-0 data) is nulled.
    let mut probe = protected();
    probe.write_memory(0x8000, 0x0040_1000, 4);
    probe.write_memory(0x8004, 0x43, 4);
    probe.write_memory(0x8008, 0x202, 4);
    probe.write_memory(0x800c, 0x7000, 4);
    probe.write_memory(0x8010, 0x4b, 4);
    let control = lift(&mut probe, PROT32, &[0xcf]).unwrap();
    assert!(probe.fired.is_empty(), "{:?}", probe.fired);
    assert_eq!(final_value(&probe, regmap::SEG_BASE + 1), Some(0x43));
    assert_eq!(final_value(&probe, regmap::SEG_BASE + 2), Some(0x4b));
    assert_eq!(final_value(&probe, regmap::RSP), Some(0x7000));
    assert_eq!(final_value(&probe, regmap::SEG_BASE + 3), Some(0));
    assert_eq!(
        final_value(&probe, regmap::SEG_ATTR_BASE + 3),
        Some(0x1_0000)
    );
    assert_eq!(target(&control), Some(0x0040_1000));

    // Returning to a more privileged level is #GP(sel).
    let mut probe = protected();
    cache(&mut probe, 1, 0x43, 0, 0xffff_ffff, 0xc0fb);
    probe.write_memory(0x8000, 0x0040_1000, 4);
    probe.write_memory(0x8004, 0x08, 4);
    probe.write_memory(0x8008, 0x202, 4);
    lift(&mut probe, PROT32, &[0xcf]).unwrap();
    assert_eq!(probe.fired.first(), Some(&"#GP"));
}

#[test]
fn iret_with_nt_returns_to_the_linked_task() {
    let mut probe = protected();
    probe
        .registers
        .insert(regmap::RFLAGS_CONTROL, 2 | (1 << 14));
    // The current TSS links back to 30h, which is marked busy.
    probe.write_memory(TSS_OLD, 0x30, 2);
    probe.write_memory(
        GDT + 0x30,
        u128::from(seg_desc(TSS_NEW as u32, 0x67, 0x8b, 0)),
        8,
    );
    probe.write_memory(TSS_NEW + 0x20, 0x4321, 4);
    probe.write_memory(TSS_NEW + 0x24, 0x2, 4);
    for (i, selector) in [0x10u128, 0x08, 0x10, 0x10, 0x10, 0x10]
        .into_iter()
        .enumerate()
    {
        probe.write_memory(TSS_NEW + 0x48 + 4 * i as u64, selector, 2);
    }
    probe.write_memory(TSS_NEW + 0x60, 0, 2);
    probe.write_memory(TSS_NEW + 0x64, 0, 2);
    let control = lift(&mut probe, PROT32, &[0xcf]).unwrap();
    assert!(probe.fired.is_empty(), "{:?}", probe.fired);
    assert_eq!(final_value(&probe, regmap::TR), Some(0x30));
    // Nothing was popped from the stack.
    assert!(!loads(&probe)
        .iter()
        .any(|&(at, ..)| (0x8000..0x8010).contains(&at)));
    // The outgoing task is marked not busy.
    assert!(stores(&probe).contains(&(GDT + 0x2d, 8, Some(0x89))));
    assert_eq!(target(&control), Some(0x4321));
}

#[test]
fn retf_to_the_same_level_pops_eip_and_cs() {
    let mut probe = protected();
    probe.write_memory(0x8000, 0x0040_1000, 4);
    probe.write_memory(0x8004, 0x08, 4);
    let control = lift(&mut probe, PROT32, &[0xca, 0x08, 0x00]).unwrap(); // retf 8
    assert!(probe.fired.is_empty(), "{:?}", probe.fired);
    assert_eq!(final_value(&probe, regmap::RSP), Some(0x8010));
    assert_eq!(target(&control), Some(0x0040_1000));
}

// ── x87/SSE state images in real-address mode ───────────────────────────────

#[test]
fn real_mode_fxrstor_reads_the_segment_relative_image() {
    let mut probe = real();
    cache(&mut probe, 3, 0x1000, 0x1_0000, 0xffff, 0x93);
    probe.registers.insert(regmap::RBX, 0x200);
    lift(&mut probe, REAL16, &[0x0f, 0xae, 0x0f]).unwrap(); // fxrstor [bx]
    assert!(probe.fired.is_empty(), "{:?}", probe.fired);
    let read = loads(&probe);
    assert!(!read.is_empty());
    assert!(read
        .iter()
        .all(|&(at, bits, _)| (0x1_0200..0x1_0400).contains(&at) && bits == 32));

    // Under the flat model the image is at the 16-bit offset, addressed at
    // the 32-bit linear width.
    let mut probe = Probe::default();
    probe.registers.insert(regmap::RBX, 0x200);
    lift(&mut probe, REAL16, &[0x0f, 0xae, 0x0f]).unwrap();
    let read = loads(&probe);
    assert!(!read.is_empty());
    assert!(
        read.iter()
            .all(|&(at, bits, _)| (0x200..0x400).contains(&at) && bits == 32),
        "{read:x?}"
    );

    // An image crossing the real-mode limit faults before any read.
    let mut probe = real();
    probe.registers.insert(regmap::RBX, 0xff00);
    lift(&mut probe, REAL16, &[0x0f, 0xae, 0x0f]).unwrap();
    assert_eq!(probe.fired.first(), Some(&"#GP"));
}

#[test]
fn implicit_string_and_frame_accesses_use_their_architectural_segments() {
    // movsb: DS:[ESI] -> ES:[EDI].
    let mut probe = protected();
    cache(&mut probe, 3, 0x10, 0x1_0000, 0xffff_ffff, DATA_AR);
    cache(&mut probe, 0, 0x10, 0x2_0000, 0xffff_ffff, DATA_AR);
    probe.registers.insert(regmap::RSI, 0x10);
    probe.registers.insert(regmap::RDI, 0x20);
    lift(&mut probe, PROT32, &[0xa4]).unwrap();
    assert_eq!(loads(&probe), vec![(0x1_0010, 32, 8)]);
    assert_eq!(
        stores(&probe)
            .into_iter()
            .map(|(at, ..)| at)
            .collect::<Vec<_>>(),
        vec![0x2_0020]
    );
    // A segment override applies to the source only.
    let mut probe = protected();
    cache(&mut probe, 4, 0x10, 0x4_0000, 0xffff_ffff, DATA_AR);
    cache(&mut probe, 0, 0x10, 0x2_0000, 0xffff_ffff, DATA_AR);
    probe.registers.insert(regmap::RSI, 0x10);
    probe.registers.insert(regmap::RDI, 0x20);
    lift(&mut probe, PROT32, &[0x64, 0xa4]).unwrap();
    assert_eq!(loads(&probe), vec![(0x4_0010, 32, 8)]);
    // leave: [EBP] is stack-segment relative.
    let mut probe = protected();
    cache(&mut probe, 2, 0x10, 0x3_0000, 0xffff_ffff, DATA_AR);
    probe.registers.insert(regmap::RBP, 0x100);
    lift(&mut probe, PROT32, &[0xc9]).unwrap();
    assert_eq!(loads(&probe), vec![(0x3_0100, 32, 32)]);
}

#[test]
fn near_transfers_check_the_code_segment_limit() {
    for (target, faults) in [(0x800u128, false), (0x2000, true)] {
        let mut probe = protected();
        cache(&mut probe, 1, 0x08, 0, 0xfff, CODE_AR);
        probe.registers.insert(regmap::RAX, target);
        lift(&mut probe, PROT32, &[0xff, 0xe0]).unwrap(); // jmp eax
        assert_eq!(probe.fired == vec!["#GP"], faults, "{target:#x}");
    }
    // Real mode: a direct jump past FFFFh (IP-relative wrap aside) faults
    // against a 16-bit limit cut to 0FFFh.
    let mut probe = real();
    cache(&mut probe, 1, 0, 0, 0x0fff, 0x9b);
    lift(&mut probe, REAL16, &[0xe9, 0x00, 0x10]).unwrap(); // jmp +1000h
    assert_eq!(probe.fired, vec!["#GP"]);
}

// ── register-addressed vendor and system instructions ───────────────────────

fn opaque_args(probe: &Probe, name: &str) -> Vec<Option<u128>> {
    probe
        .events
        .iter()
        .find_map(|event| match event {
            Event::Opaque { name: n, args } if n == name => Some(args.clone()),
            _ => None,
        })
        .unwrap_or_else(|| panic!("{name} boundary called"))
}

/// Whether the boundary named `name` declares a read of segment `i`'s cached
/// limit (the state it needs for the checks it keeps) and the segment fault.
fn boundary_owns_segment(probe: &Probe, name: &str, i: u32) -> bool {
    let descriptor = probe
        .opaque_descriptors
        .iter()
        .find(|d| d.identity.name == name)
        .unwrap_or_else(|| panic!("{name} descriptor"));
    let reads_limit = descriptor.registers.iter().any(|effect| {
        matches!(
            effect.target,
            architectura_core::OpaqueRegisterTarget::Slice(reg) if reg.id.cid == regmap::SEG_LIMIT_BASE + i
        ) && effect.effect == architectura_core::OpaqueRegisterEffectKind::Read
    });
    let faults = match &descriptor.faults {
        architectura_core::OpaqueFaultBehavior::May(faults) => faults.iter().any(|f| {
            f.kind.name == "#GP" && f.kind.trigger == architectura_core::FaultTrigger::Privileged
        }),
        _ => false,
    };
    reads_limit && faults
}

#[test]
fn padlock_rep_xstore_stores_through_es_ignoring_overrides() {
    // Zhaoxin REP XSTORE (choice 9393 set): one random byte per iteration at
    // ES:[EDI]. A DS override is ignored (VIA guide ch. 2).
    for bytes in [
        &[0xf3, 0x0f, 0xa7, 0xc0][..],
        &[0x3e, 0xf3, 0x0f, 0xa7, 0xc0],
    ] {
        let mut probe = protected();
        probe.keyed_choices.insert(9393, 1);
        cache(&mut probe, 0, 0x10, 0x2_0000, 0xffff, DATA_AR);
        cache(&mut probe, 3, 0x10, 0x5_0000, 0xffff, DATA_AR);
        probe.registers.insert(regmap::RCX, 4);
        probe.registers.insert(regmap::RDI, 0x100);
        lift_rep_iteration(&mut probe, PROT32, bytes);
        assert_eq!(
            stores(&probe).first().map(|s| (s.0, s.1)),
            Some((0x2_0100, 8))
        );
        assert!(probe.fired.is_empty(), "{:?}", probe.fired);
    }
    // EDI past ES's limit: #GP(0).
    let mut probe = protected();
    probe.keyed_choices.insert(9393, 1);
    cache(&mut probe, 0, 0x10, 0x2_0000, 0xff, DATA_AR);
    probe.registers.insert(regmap::RCX, 4);
    probe.registers.insert(regmap::RDI, 0x100);
    lift_rep_iteration(&mut probe, PROT32, &[0xf3, 0x0f, 0xa7, 0xc0]);
    assert_eq!(probe.fired, vec!["#GP"]);
    // Real mode: ES * 16 + DI.
    let mut probe = real();
    probe.keyed_choices.insert(9393, 1);
    cache(&mut probe, 0, 0x1000, 0x1_0000, 0xffff, 0x93);
    probe.registers.insert(regmap::RCX, 1);
    probe.registers.insert(regmap::RDI, 0x10);
    lift_rep_iteration(&mut probe, REAL16, &[0xf3, 0x0f, 0xa7, 0xc0]);
    assert_eq!(
        stores(&probe).first().map(|s| (s.0, s.1)),
        Some((0x1_0010, 8))
    );
    assert!(probe.fired.is_empty());
}

#[test]
fn padlock_rep_xcrypt_engine_receives_checked_es_linear_addresses() {
    // REP XCRYPTECB: control word EDX, key EBX, source ESI, destination EDI,
    // all ES-relative; ECX = 2 blocks.
    let run = |limit: u128, count: u128| {
        let mut probe = protected();
        cache(&mut probe, 0, 0x10, 0x1_0000, limit, DATA_AR);
        cache(&mut probe, 3, 0x10, 0x7_0000, 0xffff_ffff, DATA_AR);
        probe.registers.insert(regmap::RDX, 0x400);
        probe.registers.insert(regmap::RBX, 0x300);
        probe.registers.insert(regmap::RSI, 0x100);
        probe.registers.insert(regmap::RDI, 0x200);
        probe.registers.insert(regmap::RCX, count);
        lift(&mut probe, PROT32, &[0xf3, 0x0f, 0xa7, 0xc8]).unwrap();
        probe
    };
    let probe = run(0x21f, 2);
    assert_eq!(
        opaque_args(&probe, "x86.padlock.xcryptecb"),
        vec![
            Some(0x1_0400),
            Some(0x1_0300),
            Some(0x1_0100),
            Some(0x1_0200),
            Some(2)
        ]
    );
    assert!(probe.fired.is_empty(), "{:?}", probe.fired);
    // The control word and key are read only when EFLAGS[30] is clear, so
    // their checks stay with the engine, which declares ES's state.
    assert!(boundary_owns_segment(&probe, "x86.padlock.xcryptecb", 0));
    // A third destination block ends at 22Fh, past the limit: #GP(0) before
    // the engine runs.
    let probe = run(0x21f, 3);
    assert_eq!(probe.fired, vec!["#GP"]);
    // No block: nothing is checked.
    let probe = run(0x1f, 0);
    assert!(probe.fired.is_empty(), "{:?}", probe.fired);
}

#[test]
fn padlock_rep_xsha_checks_the_message_and_digest_extents() {
    // REP XSHA1, ES:[ESI] message, ES:[EDI] digest; ES limit 13Fh.
    let run = |eax: u128, ecx: u128| {
        let mut probe = protected();
        cache(&mut probe, 0, 0x10, 0x3_0000, 0x13f, DATA_AR);
        probe.registers.insert(regmap::RAX, eax);
        probe.registers.insert(regmap::RCX, ecx);
        probe.registers.insert(regmap::RSI, 0x100);
        probe.registers.insert(regmap::RDI, 0);
        lift(&mut probe, PROT32, &[0xf3, 0x0f, 0xa6, 0xc8]).unwrap();
        probe
    };
    // Padding mode: 40h bytes end exactly at the limit.
    let probe = run(0, 0x40);
    assert_eq!(
        opaque_args(&probe, "x86.padlock.xsha1"),
        vec![Some(0x3_0100), Some(0x3_0000), Some(0), Some(0x40)]
    );
    assert!(probe.fired.is_empty(), "{:?}", probe.fired);
    for (eax, ecx) in [(0, 0x41), (0xffff_ffff, 2)] {
        assert_eq!(run(eax, ecx).fired, vec!["#GP"], "{eax:#x} {ecx:#x}");
    }
    // Resumed padding mode: only ECX - EAX bytes remain.
    assert!(run(0x10, 0x50).fired.is_empty());
    // Block mode, one 64-byte block.
    assert!(run(0xffff_ffff, 1).fired.is_empty());
}

#[test]
fn monitor_and_clzero_address_ds_honoring_overrides() {
    let monitor = |probe: &mut Probe, bytes: &[u8]| {
        probe
            .opaque_outputs
            .insert("x86.wait.context".into(), vec![0]);
        lift(probe, PROT32, bytes).unwrap();
    };
    // MONITOR: DS:[EAX], checked as a byte load.
    let mut probe = protected();
    cache(&mut probe, 3, 0x10, 0x5000, 0xffff, DATA_AR);
    cache(&mut probe, 4, 0x10, 0x9000, 0xffff, DATA_AR);
    probe.registers.insert(regmap::RAX, 0x10);
    monitor(&mut probe, &[0x0f, 0x01, 0xc8]);
    assert_eq!(opaque_args(&probe, "x86.wait.monitor")[2], Some(0x5010));
    assert!(probe.fired.is_empty());
    let mut probe = protected();
    cache(&mut probe, 4, 0x10, 0x9000, 0xffff, DATA_AR);
    probe.registers.insert(regmap::RAX, 0x10);
    monitor(&mut probe, &[0x64, 0x0f, 0x01, 0xc8]);
    assert_eq!(opaque_args(&probe, "x86.wait.monitor")[2], Some(0x9010));
    let mut probe = protected();
    cache(&mut probe, 3, 0x10, 0x5000, 0xffff, DATA_AR);
    probe.registers.insert(regmap::RAX, 0x1_0000);
    monitor(&mut probe, &[0x0f, 0x01, 0xc8]);
    assert_eq!(probe.fired, vec!["#GP"]);

    // CLZERO with 64-byte lines (choice 9250 = 3): a store of the entire
    // line containing DS:[EAX].
    let run = |prefix: Option<u8>, limit: u128| {
        let mut probe = protected();
        probe.keyed_choices.insert(9250, 3);
        cache(&mut probe, 3, 0x10, 0x1_0000, limit, DATA_AR);
        cache(&mut probe, 5, 0x10, 0x2_0000, limit, DATA_AR);
        probe.registers.insert(regmap::RAX, 0x1234);
        let mut bytes = prefix.into_iter().collect::<Vec<_>>();
        bytes.extend([0x0f, 0x01, 0xfc]);
        lift(&mut probe, PROT32, &bytes).unwrap();
        probe
    };
    let probe = run(None, 0xffff);
    assert_eq!(stores(&probe), vec![(0x1_1200, 512, Some(0))]);
    assert!(probe.fired.is_empty());
    let probe = run(Some(0x65), 0xffff);
    assert_eq!(stores(&probe), vec![(0x2_1200, 512, Some(0))]);
    // The line's upper half is past a limit of 121Fh.
    let probe = run(None, 0x121f);
    assert_eq!(probe.fired, vec!["#GP"]);
}

#[test]
fn movdir64b_stores_through_es_and_loads_through_the_operand_segment() {
    // movdir64b eax, [ebx]: destination ES:[EAX], source DS:[EBX].
    let mut probe = protected();
    cache(&mut probe, 0, 0x10, 0x2_0001, 0xffff, DATA_AR);
    cache(&mut probe, 3, 0x10, 0x5_0000, 0xffff, DATA_AR);
    // ES produces a 64-byte-aligned address from the unaligned offset.
    probe.registers.insert(regmap::RAX, 0x3f);
    probe.registers.insert(regmap::RBX, 0x80);
    lift(&mut probe, PROT32, &[0x66, 0x0f, 0x38, 0xf8, 0x03]).unwrap();
    assert_eq!(loads(&probe), vec![(0x5_0080, 32, 512)]);
    assert_eq!(opaque_args(&probe, "x86.movdir64b")[0], Some(0x2_0040));
    assert!(probe.fired.is_empty());
    // The 64-byte destination ends past ES's limit of 7Eh.
    let mut probe = protected();
    cache(&mut probe, 0, 0x10, 0x2_0000, 0x7e, DATA_AR);
    probe.registers.insert(regmap::RAX, 0x40);
    probe.registers.insert(regmap::RBX, 0x80);
    lift(&mut probe, PROT32, &[0x66, 0x0f, 0x38, 0xf8, 0x03]).unwrap();
    assert_eq!(probe.fired, vec!["#GP"]);
}

#[test]
fn flat_model_hands_register_addressed_boundaries_raw_offsets() {
    // Under the default model the XCRYPT engine and MONITOR receive the
    // register values and their descriptors declare no segment state.
    let mut probe = Probe::default();
    probe.registers.insert(regmap::RDX, 0x400);
    probe.registers.insert(regmap::RBX, 0x300);
    probe.registers.insert(regmap::RSI, 0x100);
    probe.registers.insert(regmap::RDI, 0x200);
    probe.registers.insert(regmap::RCX, 2);
    lift(&mut probe, PROT32, &[0xf3, 0x0f, 0xa7, 0xc8]).unwrap();
    assert_eq!(
        opaque_args(&probe, "x86.padlock.xcryptecb"),
        vec![Some(0x400), Some(0x300), Some(0x100), Some(0x200), Some(2)]
    );
    assert!(!boundary_owns_segment(&probe, "x86.padlock.xcryptecb", 0));
    let mut probe = Probe::default();
    probe.registers.insert(regmap::RAX, 0x10);
    lift(&mut probe, PROT32, &[0x0f, 0x01, 0xc8]).unwrap();
    assert_eq!(opaque_args(&probe, "x86.monitor")[0], Some(0x10));
    assert!(probe.fired.is_empty());
}

/// [`lift`], then one iteration of the REP body it returns, into the same probe.
fn lift_rep_iteration(probe: &mut Probe, mode: CpuMode, bytes: &[u8]) {
    let bitness = if mode == PROT32 { 32 } else { 16 };
    let decoded =
        iced_x86::Decoder::with_ip(bitness, bytes, 0x1000, iced_x86::DecoderOptions::NONE).decode();
    let insn = crate::x86::decode::IcedInsn::try_from(decoded).unwrap();
    let index = crate::x86::decode::sem_index(insn.instruction()).expect("table row");
    let entry = architectura_core::lookup(crate::x86::X86_SEMANTICS, index).unwrap();
    let mut state = NoState;
    let mut ctx = LiftCtx {
        emitter: probe,
        arch: &crate::x86::X86_MANIFEST,
        mode,
        profile: crate::x86::profile_of(mode).unwrap(),
        insn_va: 0x1000,
        next_va: 0x1000 + bytes.len() as u64,
        image: None,
        binary_mode: BinaryMode::Image,
        arch_state: &mut state,
    };
    let control = crate::x86::lift(&mut ctx, &insn, entry).unwrap();
    let body = control.repeat().expect("REP form").body();
    let (program, carried) = (body.body, body.entry);
    architectura_core::run_program(program, &mut ctx, &insn, &carried).expect("REP body runs");
}

// ── found by the LDT host differential (archsem-ref x86_host_cpu_fuzz_32) ────

#[test]
fn read_modify_write_destinations_need_a_writable_segment_before_the_read() {
    // add [ebx], eax on a read-only DS: the destination's first access (the
    // read) already requires a writable segment, so #GP(0) precedes it (the
    // host faults #GP even when the read would page-fault).
    let mut probe = protected();
    cache(&mut probe, 3, 0x10, 0x2_0000, 0xfff, 0x4091);
    probe.registers.insert(regmap::RBX, 0x100);
    lift(&mut probe, PROT32, &[0x01, 0x03]).unwrap();
    // Both the read's and the write's check fault.
    assert_eq!(probe.fired, vec!["#GP", "#GP"]);
    // A pure read of the same operand (cmp [ebx], eax) is allowed.
    let mut probe = protected();
    cache(&mut probe, 3, 0x10, 0x2_0000, 0xfff, 0x4091);
    probe.registers.insert(regmap::RBX, 0x100);
    lift(&mut probe, PROT32, &[0x39, 0x03]).unwrap();
    assert!(probe.fired.is_empty(), "{:?}", probe.fired);
    assert_eq!(loads(&probe), vec![(0x2_0100, 32, 32)]);
}

#[test]
fn leave_with_a_16_bit_stack_segment_copies_bp_into_sp_only() {
    // SS.B = 0: SP <- BP, then POP EBP from SS:SP; ESP[31:16] is preserved.
    let mut probe = protected();
    cache(&mut probe, 2, 0x10, 0x3_0000, 0xffff_ffff, 0x8093);
    probe.registers.insert(regmap::RSP, 0x1234_5678);
    probe.registers.insert(regmap::RBP, 0xabcd_0100);
    probe.write_memory(0x3_0100, 0xdead_beef, 4);
    lift(&mut probe, PROT32, &[0xc9]).unwrap();
    assert!(probe.fired.is_empty(), "{:?}", probe.fired);
    assert_eq!(loads(&probe), vec![(0x3_0100, 32, 32)]);
    assert_eq!(final_value(&probe, regmap::RSP), Some(0x1234_0104));
    assert_eq!(final_value(&probe, regmap::RBP), Some(0xdead_beef));
}
