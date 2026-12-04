//! Export the checked TLBI-after scope relation for resolved stage-1 leaves.

use architectura::arm64::{
    ordering::{
        observation::{ObservationEvent, ObservationId, ObservationKind, ObservationLocation},
        translation_scope::{
            eligible_pairs, ScopedDescriptorRead, ScopedRecipient, ScopedTlbi,
            TranslationScopeError,
        },
        Barrier,
    },
    release_scope::ProgramPoint,
    tlbi::{
        AddressRange, BroadcastState, Completion, DomainRegisters, DomainWidths, EntryContext,
        RangeResolution, Recipient, Regime, SecurityState, Tlbi,
    },
};
use architectura_core::{
    Aarch64DsbMaintenance, Aarch64DsbXs, FenceAccess, FenceCompletion, FenceDomain, FenceKind,
    FenceRequest, FenceScope, MemoryOrdering, ResourceLimits,
};
use std::io::{self, Write};

const VA: u64 = 0x100000;
const ASID: u128 = 0x5a << 48;
const PAGE: u128 = (VA >> 12) as u128;
const RANGE: u128 = ASID | (1 << 46) | (3 << 37) | PAGE;
const FORMS: &[(&str, u32, u128)] = &[
    ("vae_is", 0xd5088320, ASID | PAGE),
    ("vae_is_nxs", 0xd5089320, ASID | PAGE),
    ("vae_local", 0xd5088720, ASID | PAGE),
    ("vae_os", 0xd5088120, ASID | PAGE),
    ("vaa_is", 0xd5088360, PAGE),
    ("vale_is_level3", 0xd50883a0, ASID | PAGE | (7 << 44)),
    ("vale_is_level2", 0xd50883a0, ASID | PAGE | (6 << 44)),
    ("aside_is", 0xd5088340, ASID | 2),
    ("vmall_is", 0xd508831f, 0),
    ("range_is", 0xd5088220, RANGE),
    ("range_noeffect", 0xd5088220, RANGE),
    ("ipa_is", 0xd50c8020, PAGE),
];

fn point(pe: u32, instruction: usize) -> ProgramPoint {
    ProgramPoint { pe, instruction }
}

fn event(
    point: ProgramPoint,
    kind: ObservationKind,
    location: ObservationLocation,
) -> ObservationEvent {
    ObservationEvent {
        point: Some(point),
        location,
        kind,
        value: 0,
        single_copy_atomic: None,
    }
}

fn barriers() -> [Option<Barrier>; 8] {
    let fence = |pe, instruction, access, completion| {
        Barrier::from_request(
            point(pe, instruction),
            &FenceRequest::new(
                FenceKind::Memory,
                MemoryOrdering::SequentiallyConsistent,
                FenceScope::System,
                FenceDomain::InnerShareable,
                access,
                completion,
            ),
        )
    };
    let dsb = FenceCompletion::Aarch64DataSynchronization {
        maintenance: Aarch64DsbMaintenance::InnerShareable,
        xs: Aarch64DsbXs::ByHcrxEl2,
    };
    let full = FenceAccess::ReadsAndWrites;
    [
        None,
        fence(0, 9, full, dsb),
        fence(0, 10, full, dsb),
        fence(1, 11, full, dsb),
        fence(0, 11, full, FenceCompletion::OrderingOnly),
        fence(0, 11, FenceAccess::Reads, dsb),
        fence(0, 11, FenceAccess::Writes, dsb),
        fence(0, 11, full, dsb),
    ]
}

pub fn report(out: &mut impl Write) -> io::Result<()> {
    let mut events = vec![event(
        point(0, 10),
        ObservationKind::TranslationInvalidation,
        ObservationLocation::NonMemory,
    )];
    let mut descriptors = Vec::new();
    for (pe, instruction, va, asid, xs) in [
        (0, 7, VA, Some(0x5a), false),
        (1, 7, VA, Some(0x5a), false),
        (1, 17, VA, Some(0x5a), true),
        (0, 17, VA, Some(0x5a), true),
        (1, 7, VA + 4096, Some(0x5a), false),
        (1, 7, VA + 8192, Some(0x5a), false),
        (1, 7, VA, Some(0x5b), false),
        (1, 7, VA, None, false),
        (1, 17, VA, None, false),
        (1, 17, VA + 4096, None, false),
    ] {
        let start = ObservationId(events.len());
        descriptors.push(ScopedDescriptorRead {
            descriptor_start: start,
            virtual_address: va,
            asid,
            xs,
        });
        for offset in 0..8 {
            events.push(event(
                point(pe, instruction),
                ObservationKind::TranslationTableRead,
                ObservationLocation::Data(0xc8_0000 + offset),
            ));
        }
    }
    let barriers = barriers();
    for &(form, word, operand) in FORMS {
        let instruction = Tlbi::from_word(word).unwrap();
        let range = match form {
            "range_is" => RangeResolution::Resolved(AddressRange::new(VA, VA + 8192).unwrap()),
            "range_noeffect" => RangeResolution::NoRequiredEffect,
            _ => RangeResolution::NotSupplied,
        };
        for flags in 0u16..128 {
            let flag = |bit: u32| flags & (1u16 << bit) != 0;
            let selection = instruction
                .entry_selection(
                    operand,
                    EntryContext {
                        security: SecurityState::NonSecure,
                        regime: Regime::El1And0,
                        vmid: 44,
                        use_vmid: flag(6),
                        secure_el2_enabled: false,
                        ttl_implemented: true,
                        lpa2: false,
                        tlbid_implemented: true,
                        pa_bits: 48,
                        vmalls12_stage1_only: false,
                        gpt_granule: None,
                    },
                    range,
                )
                .unwrap();
            let delivery = instruction
                .resolve_delivery(
                    operand,
                    BroadcastState {
                        current_el: if form == "ipa_is" { 2 } else { 1 },
                        el2_enabled: true,
                        tlbid_implemented: true,
                        hcr_el2_fb: flag(0),
                        effective_hcrx_el2_fnb: flag(1),
                        ..BroadcastState::default()
                    },
                    DomainRegisters {
                        widths: DomainWidths::from_tlbididr(4 | (4 << 32)).unwrap(),
                        ..DomainRegisters::default()
                    },
                    flag(2),
                    None,
                )
                .unwrap();
            let invalidations = [ScopedTlbi {
                id: ObservationId(0),
                selection,
                delivery,
            }];
            let recipients = [ScopedRecipient {
                invalidation: ObservationId(0),
                reader_pe: 1,
                recipient: Recipient {
                    inner_shareable: flag(3),
                    outer_shareable: true,
                    shares_if_cnp: flag(4),
                    in_domain: flag(5),
                    ..Recipient::default()
                },
            }];
            if form == "vaa_is" && flags == 8 {
                let check = |events: &[ObservationEvent],
                             descriptors: &[ScopedDescriptorRead],
                             recipients: &[ScopedRecipient],
                             limits: &ResourceLimits| {
                    eligible_pairs(
                        events,
                        &invalidations,
                        descriptors,
                        recipients,
                        barriers[7].as_slice(),
                        limits,
                    )
                };
                let limits = ResourceLimits::STANDARD;
                let mut split = events.clone();
                split[2].point = Some(point(2, 7));
                assert!(matches!(
                    check(&split, &descriptors, &recipients, &limits),
                    Err(TranslationScopeError::InvalidDescriptor(ObservationId(1)))
                ));
                assert!(matches!(
                    check(&events, &descriptors, &[], &limits),
                    Err(TranslationScopeError::MissingRecipient { reader_pe: 1, .. })
                ));
                assert!(matches!(
                    check(
                        &events,
                        &descriptors,
                        &[recipients[0], recipients[0]],
                        &limits
                    ),
                    Err(TranslationScopeError::InvalidRecipient { reader_pe: 1, .. })
                ));
                assert!(matches!(
                    check(
                        &events,
                        &[descriptors[0], descriptors[0]],
                        &recipients,
                        &limits
                    ),
                    Err(TranslationScopeError::InvalidDescriptor(ObservationId(1)))
                ));
                let mut limits = limits;
                limits.expansion_ops = 0;
                assert!(matches!(
                    check(&events, &descriptors, &recipients, &limits),
                    Err(TranslationScopeError::Limit(_))
                ));
                writeln!(out, "scope-boundaries,5")?;
            }
            for (barrier, completed) in barriers.iter().enumerate() {
                let pairs = eligible_pairs(
                    &events,
                    &invalidations,
                    &descriptors,
                    &recipients,
                    completed.as_slice(),
                    &ResourceLimits::STANDARD,
                )
                .unwrap();
                let mut mask = 0u16;
                for pair in pairs {
                    assert_eq!(pair.invalidation, ObservationId(0));
                    mask |= 1 << ((pair.descriptor_start.0 - 1) / 8);
                }
                let completion = u8::from(delivery.completion == Completion::XsZero);
                writeln!(out, "scope,{form},{flags},{barrier},{mask},{completion}")?;
            }
        }
    }
    out.flush()
}
