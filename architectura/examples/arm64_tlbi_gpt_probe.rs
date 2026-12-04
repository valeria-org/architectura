//! Export the effects of decoded PA invalidations for comparison with Arm's requirements.
use architectura::arm64::tlbi::{
    AccessState, AddressRange, BroadcastState, CachedBlock, Completion, Delivery, DescriptorWidth,
    Domain, DomainRegisters, EntrySelection, GptEntry, GptFaultChannel, GptFaultDeadline,
    GptFaultSource, GptRecipientGranule, GptSmmuInvalidation, Granule, Operation, RangeResolution,
    Recipient, Regime, SecurityState, Stage, Tlbi, TranslationCache, TranslationEntry,
    TranslationState, XsEntryPolicy, FEATURE_RME,
};
use architectura_core::{
    Aarch64DsbMaintenance as Maintenance, Aarch64DsbState, Aarch64DsbXs as Xs, EnabledFeatures,
    FenceCompletion, ResourceLimits,
};
use std::io::{self, Write};

const FORMS: [u32; 4] = [0xd50e_879f, 0xd50e_819f, 0xd50e_8460, 0xd50e_84e0];
const BASES: [u64; 2] = [0, 0x4040_0000];
const PGS: [Option<Granule>; 4] = [
    Some(Granule::K4),
    Some(Granule::K64),
    Some(Granule::K16),
    None,
];
const FENCES: [(Maintenance, Xs); 5] = [
    (Maintenance::OuterShareable, Xs::ByHcrxEl2),
    (Maintenance::InnerShareable, Xs::ByHcrxEl2),
    (Maintenance::None, Xs::ByHcrxEl2),
    (Maintenance::OuterShareable, Xs::XsZero),
    (Maintenance::NonShareable, Xs::ByHcrxEl2),
];

fn select(
    tlbi: Tlbi,
    features: &EnabledFeatures,
    pgs: Option<Granule>,
    operand: u128,
) -> (EntrySelection, Delivery) {
    let access = AccessState {
        current_el: 3,
        ..AccessState::default()
    };
    let context = tlbi
        .resolve_access(features, access)
        .translation_context(
            tlbi,
            features,
            access,
            TranslationState {
                lower_el_security: SecurityState::NonSecure,
                host_el0: false,
                host_el2: false,
                vmid: 0,
                ttl_implemented: false,
                lpa2: false,
                pa_bits: 56,
                gpt_granule: pgs,
            },
        )
        .unwrap();
    let selection = tlbi
        .entry_selection(
            operand,
            context,
            RangeResolution::FromOperand(Default::default()),
        )
        .unwrap();
    let delivery = tlbi
        .resolve_delivery(
            operand,
            BroadcastState {
                current_el: 3,
                tlbid_implemented: true,
                ..BroadcastState::default()
            },
            DomainRegisters::default(),
            true,
            None,
        )
        .unwrap();
    assert_eq!(delivery.domain, Domain::All);
    assert_eq!(delivery.completion, Completion::All);
    if tlbi.operation() == Operation::GptRange && (pgs.is_none() || ((operand >> 44) & 31) >= 10) {
        let override_range = RangeResolution::Resolved(AddressRange::new(0, 0x1000).unwrap());
        let issuer = Recipient {
            issuer: true,
            ..Recipient::default()
        };
        assert!(!tlbi
            .entry_selection(operand, context, override_range)
            .unwrap()
            .requires_pe(delivery, issuer));
    }
    (selection, delivery)
}

fn gpt_entries(base: u64) -> [GptEntry; 5] {
    [
        (0, 12, Granule::K4, false),
        (0x1000, 12, Granule::K4, false),
        (0, 12, Granule::K4, true),
        (0x1000, 21, Granule::K16, false),
        (0x4000_0000, 16, Granule::K64, false),
    ]
    .map(|(offset, bits, granule, table)| GptEntry {
        block: CachedBlock::new(base + offset, bits).unwrap(),
        granule,
        table,
    })
}

fn translation(slot: usize, gpt: Option<GptEntry>, gpc_controls_cached: bool) -> TranslationEntry {
    TranslationEntry {
        security: SecurityState::Realm,
        regime: Regime::El1And0,
        stage: Stage::Combined,
        vmid: Some(7),
        asid: None,
        ipa_space: SecurityState::Realm,
        input: CachedBlock::new(0x8000 + (slot as u64) * 0x1000, 12).unwrap(),
        granule: Granule::K4,
        descriptor_width: DescriptorWidth::Bits64,
        level: 3,
        table: false,
        xs: true,
        stage2_write: false,
        gpt,
        gpc_controls_cached,
    }
}

fn mutation_mask(initial: &TranslationCache, cache: &TranslationCache) -> u16 {
    let mut mask = 0;
    for (slot, entry) in initial.gpt.iter().enumerate() {
        mask |= u16::from(!cache.gpt.contains(entry)) << slot;
    }
    for (slot, entry) in initial.translations.iter().enumerate() {
        mask |= u16::from(!cache.translations.contains(entry)) << (slot + initial.gpt.len());
    }
    mask | (u16::from(!cache.gpc_controls_cached) << 12)
}

fn fault_mask(received: GptSmmuInvalidation, entries: [GptEntry; 5]) -> u64 {
    let sources = entries
        .map(GptFaultSource::Entry)
        .into_iter()
        .chain([GptFaultSource::ControlRegisters]);
    let mut mask = 0;
    for (index, (maintenance, xs)) in FENCES.into_iter().enumerate() {
        let fence = FenceCompletion::Aarch64DataSynchronization { maintenance, xs };
        let issuer = Aarch64DsbState {
            xs_implemented: true,
            current_el: 3,
            hcrx_el2_enabled: true,
            hcrx_el2_fnxs: true,
        };
        for (slot, source) in sources.clone().enumerate() {
            for (channel, deadline) in [
                (
                    GptFaultChannel::RootFaultRegister,
                    GptFaultDeadline::IssuerDsb,
                ),
                (
                    GptFaultChannel::EventQueue,
                    GptFaultDeadline::CmdSyncAfterIssuerDsb,
                ),
            ] {
                let result = received.fault_deadline(source, channel, fence, issuer);
                let bit = match result {
                    Some(observed) => {
                        assert_eq!(observed, deadline);
                        1
                    }
                    None => 0,
                };
                let channel_bit = usize::from(channel == GptFaultChannel::EventQueue);
                mask |= bit << (index * 12 + slot * 2 + channel_bit);
            }
        }
    }
    mask
}

fn main() -> io::Result<()> {
    let features =
        EnabledFeatures::try_from_iter([FEATURE_RME], &ResourceLimits::STANDARD).unwrap();
    let mut out = io::BufWriter::new(io::stdout().lock());
    for (base_index, base) in BASES.into_iter().enumerate() {
        let entries = gpt_entries(base);
        let initial = TranslationCache {
            translations: entries
                .into_iter()
                .enumerate()
                .map(|(slot, entry)| translation(slot, Some(entry), false))
                .chain([translation(5, None, true), translation(6, None, false)])
                .collect(),
            gpt: entries.to_vec(),
            gpc_controls_cached: true,
        };
        for word in FORMS {
            let tlbi = Tlbi::from_word(word).unwrap();
            for (sender, pgs) in PGS.into_iter().enumerate() {
                for size in 0..32u128 {
                    let operand = (size << 44) | u128::from(base >> 12);
                    let (selection, delivery) = select(tlbi, &features, pgs, operand);
                    for (receiver, granule) in PGS
                        .map(GptRecipientGranule::Configured)
                        .into_iter()
                        .chain([GptRecipientGranule::FromEntries])
                        .enumerate()
                    {
                        for topology in 0..4 {
                            let recipient = Recipient {
                                issuer: topology == 0,
                                inner_shareable: topology == 1 || topology == 3,
                                outer_shareable: topology >= 2,
                                gpt_granule: granule,
                                ..Recipient::default()
                            };
                            let mut pe_cache = initial.clone();
                            let pe_required = selection.requires_pe(delivery, recipient);
                            selection.apply(
                                delivery,
                                recipient,
                                XsEntryPolicy::Keep,
                                &mut pe_cache,
                            );
                            let pe_mask = mutation_mask(&initial, &pe_cache);
                            for root_idr0 in 0..8 {
                                let received =
                                    selection.receive_gpt_smmu(delivery, recipient, root_idr0);
                                let (smmu_mask, deadlines) = received.map_or((0, 0), |received| {
                                    let mut cache = initial.clone();
                                    received.apply(&mut cache);
                                    (
                                        mutation_mask(&initial, &cache),
                                        fault_mask(received, entries),
                                    )
                                });
                                writeln!(out, "{word:08x},{base_index},{sender},{size},{receiver},{topology},{root_idr0},{},{pe_mask:04x},{},{smmu_mask:04x},{deadlines:015x}",
                                    u8::from(pe_required), u8::from(received.is_some()))?;
                            }
                        }
                    }
                }
            }
        }
    }
    out.flush()
}
