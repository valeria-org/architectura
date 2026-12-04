//! Export required PE delivery and received Secure SMMU effects.
use architectura::arm64::tlbi::{
    AccessState, AddressRange, BroadcastState, CachedBlock, Completion, Delivery, DescriptorWidth,
    Domain, DomainRegisters, EntrySelection, Granule, MixedSecureEl2, Operation, RangeResolution,
    Recipient, Regime, ReservedRtChoice, SecureSmmu, SecureSmmuInvalidation, SecurityState,
    SmmuBroadcastControls, SmmuTranslation, SmmuVmid, Stage, Tlbi, TranslationCache,
    TranslationEntry, TranslationState, XsEntryPolicy, FEATURE_D128, FEATURE_RME, FEATURE_TLBID,
    FEATURE_TLBIOS, FEATURE_TLBIRANGE, FEATURE_TLBIW,
};
use architectura::arm64::ARM64_FEATURE_XS;
use architectura_core::{EnabledFeatures, ResourceLimits};
use std::io::{self, Write};

const VMALL: u32 = 0xd508_831f;
const FORMS: &[(&str, u32)] = &[
    ("all", 0xd50c_839f), // ALLE1IS
    ("vmall", VMALL),
    ("nxs", VMALL | 0x1000),
    ("fnxs", VMALL),
    ("va", 0xd508_8320),    // VAE1IS
    ("vaa", 0xd508_8360),   // VAAE1IS
    ("asid", 0xd508_8340),  // ASIDE1IS
    ("range", 0xd508_8220), // RVAE1IS
    ("ipa", 0xd50c_8020),   // IPAS2E1IS
    ("both", 0xd50c_83df),  // VMALLS12E1IS
    ("dirty", 0xd50c_825f), // VMALLWS2E1IS
    ("local", 0xd508_871f), // VMALLE1
];
const TAGS: [Option<u16>; 8] = [
    None,
    Some(0),
    Some(1),
    Some(44),
    Some(45),
    Some(48),
    Some(0x12c),
    Some(0x12d),
];

fn select(
    tlbi: Tlbi,
    features: &EnabledFeatures,
    security: SecurityState,
    issuer_el2: bool,
    vmid: u16,
    fnxs: bool,
) -> Option<(EntrySelection, Delivery)> {
    let access = AccessState {
        current_el: if fnxs { 1 } else { 3 },
        el2_enabled: issuer_el2,
        ..AccessState::default()
    };
    let context = tlbi.resolve_access(features, access).translation_context(
        tlbi,
        features,
        access,
        TranslationState {
            lower_el_security: security,
            host_el0: false,
            host_el2: false,
            vmid,
            ttl_implemented: true,
            lpa2: false,
            pa_bits: 56,
            gpt_granule: Some(Granule::K4),
        },
    )?;
    let operand = (17 << 48) | (1 << 46); // ASID 17, 4 KiB for range forms.
    let operand = if matches!(
        tlbi.operation(),
        Operation::RangeVa | Operation::RangeVaAllAsids | Operation::RangeIpa
    ) {
        operand
    } else {
        operand & !(1 << 46)
    };
    let range = RangeResolution::Resolved(AddressRange::new(0, 0x2000).unwrap());
    let selection = tlbi.entry_selection(operand, context, range).unwrap();
    let delivery = tlbi
        .resolve_delivery(
            operand,
            BroadcastState {
                current_el: access.current_el,
                el2_enabled: issuer_el2,
                ..BroadcastState::default()
            },
            DomainRegisters::default(),
            fnxs,
            Some(ReservedRtChoice::UseZeroRegister),
        )
        .unwrap();
    Some((selection, delivery))
}

fn recipient(bits: u8) -> Recipient {
    Recipient {
        issuer: bits & 1 != 0,
        inner_shareable: bits & 2 != 0,
        outer_shareable: bits & 4 != 0,
        shares_if_cnp: bits & 8 != 0,
        in_domain: bits & 16 != 0,
        secure_el2_enabled: bits & 32 != 0,
        ..Recipient::default()
    }
}

fn entry(stage: Stage, vmid: Option<u16>) -> TranslationEntry {
    TranslationEntry {
        security: SecurityState::Secure,
        regime: Regime::El1And0,
        stage,
        vmid,
        asid: Some(17),
        ipa_space: SecurityState::Secure,
        input: CachedBlock::new(0, 12).unwrap(),
        granule: Granule::K4,
        descriptor_width: DescriptorWidth::Bits64,
        level: 3,
        table: false,
        xs: true,
        stage2_write: true,
        gpt: None,
        gpc_controls_cached: false,
    }
}

fn write_pe_cases(out: &mut impl Write, features: &EnabledFeatures) -> io::Result<()> {
    for pair in [0, 0x0040_0000] {
        for nxs in [0, 0x1000] {
            for op1 in 0..8 {
                for crm_op2 in 0..128 {
                    let word = 0xd508_8000 | pair | nxs | op1 << 16 | crm_op2 << 5;
                    let Some(tlbi) = Tlbi::from_word(word) else {
                        continue;
                    };
                    for mode in 0..4 {
                        let security = if mode & 1 == 0 {
                            SecurityState::NonSecure
                        } else {
                            SecurityState::Secure
                        };
                        let Some((selection, mut delivery)) =
                            select(tlbi, features, security, mode & 2 != 0, 0, false)
                        else {
                            writeln!(out, "pe,{word:08x},{mode},-,0,0")?;
                            continue;
                        };
                        let mut masks = [0u64; 2];
                        for (restricted, mask) in masks.iter_mut().enumerate() {
                            delivery.domain = if restricted == 0 {
                                Domain::All
                            } else {
                                Domain::Identifier(1.try_into().unwrap())
                            };
                            for bits in 0..64 {
                                *mask |=
                                    u64::from(selection.requires_pe(delivery, recipient(bits)))
                                        << bits;
                            }
                        }
                        writeln!(
                            out,
                            "pe,{word:08x},{mode},{:?},{:016x},{:016x}",
                            delivery.broadcast, masks[0], masks[1]
                        )?;
                    }
                }
            }
        }
    }
    for local in [false, true] {
        let word = if local { 0xd508_871f } else { VMALL };
        let tlbi = Tlbi::from_word(word).unwrap();
        for sender in [false, true] {
            for receiver in [false, true] {
                for vmid in [0u16, 44] {
                    let (selection, delivery) =
                        select(tlbi, features, SecurityState::Secure, sender, vmid, false).unwrap();
                    for opt in [false, true] {
                        let peer = Recipient {
                            inner_shareable: true,
                            outer_shareable: true,
                            secure_el2_enabled: receiver,
                            mixed_secure_el2: if opt {
                                MixedSecureEl2::InvalidateVmidZero
                            } else {
                                MixedSecureEl2::Keep
                            },
                            ..Recipient::default()
                        };
                        let mut cache = TranslationCache {
                            translations: vec![entry(
                                Stage::First,
                                receiver.then_some(if sender { vmid } else { 0 }),
                            )],
                            ..TranslationCache::default()
                        };
                        let mutations =
                            selection.apply(delivery, peer, XsEntryPolicy::Invalidate, &mut cache);
                        writeln!(
                            out,
                            "policy,{},{},{},{vmid},{},{},{}",
                            u8::from(local),
                            u8::from(sender),
                            u8::from(receiver),
                            u8::from(opt),
                            u8::from(selection.requires_pe(delivery, peer)),
                            mutations.translations_invalidated
                        )?;
                    }
                }
            }
        }
    }
    Ok(())
}

fn smmu_effects(received: SecureSmmuInvalidation) -> (u64, u64) {
    let mut evict = 0;
    let mut clear_write = 0;
    let mut index = 0;
    let mut cache = Vec::new();
    for stage in [Stage::First, Stage::Second, Stage::Combined] {
        for tag in TAGS {
            for private_asid in [false, true] {
                cache.push(SmmuTranslation {
                    translation: entry(stage, tag),
                    private_asid,
                });
                let effects = received.apply(&mut cache);
                evict |= (effects.translations_invalidated as u64) << index;
                clear_write |= (effects.stage2_write_removed as u64) << index;
                index += 1;
                cache.clear();
            }
        }
    }
    (evict, clear_write)
}

fn write_smmu_cases(out: &mut impl Write, features: &EnabledFeatures) -> io::Result<()> {
    for &(name, word) in FORMS {
        let insn = Tlbi::from_word(word).unwrap();
        for issuer_el2 in [false, true] {
            for vmid in [0, 44, 0x12c] {
                let selection = select(
                    insn,
                    features,
                    SecurityState::Secure,
                    issuer_el2,
                    vmid,
                    name == "fnxs",
                );
                for flags in 0..128u8 {
                    let bit = |index: u8| flags & (1u8 << index) != 0;
                    for vmw in 0..8 {
                        let smmu = SecureSmmu {
                            broadcast: SmmuBroadcastControls {
                                btm: bit(0),
                                ptm: bit(1),
                                receive_with_ptm: bit(2),
                            },
                            stage1: bit(3),
                            sel2: bit(4),
                            vmid: SmmuVmid::from_controls(bit(5), bit(6), vmw << 6),
                        };
                        let received = selection.and_then(|(selection, delivery)| {
                            selection.receive_secure_smmu(
                                delivery,
                                Recipient {
                                    inner_shareable: true,
                                    outer_shareable: true,
                                    ..Recipient::default()
                                },
                                smmu,
                            )
                        });
                        let Some(received) = received else {
                            writeln!(
                                out,
                                "smmu,{name},{},{vmid},{flags},{vmw},0,0,0",
                                u8::from(issuer_el2)
                            )?;
                            continue;
                        };
                        let waits = u8::from(received.required_before_dsb(Completion::All))
                            | u8::from(received.required_before_dsb(Completion::XsZero)) << 1;
                        let (evict, clear_write) = smmu_effects(received);
                        writeln!(out, "smmu,{name},{},{vmid},{flags},{vmw},{},{evict:012x},{clear_write:012x}",
                            u8::from(issuer_el2), waits | 4)?;
                    }
                }
            }
        }
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let features = EnabledFeatures::try_from_iter(
        [
            ARM64_FEATURE_XS,
            FEATURE_D128,
            FEATURE_RME,
            FEATURE_TLBID,
            FEATURE_TLBIOS,
            FEATURE_TLBIRANGE,
            FEATURE_TLBIW,
        ],
        &ResourceLimits::STANDARD,
    )
    .unwrap();
    let mut out = io::BufWriter::new(io::stdout().lock());
    write_pe_cases(&mut out, &features)?;
    write_smmu_cases(&mut out, &features)
}
