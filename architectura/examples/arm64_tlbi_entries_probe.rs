//! Export cache mutations produced by the AArch64 TLBI entry selector.
#[path = "support/arm64_tlbi_ordering_scope.rs"]
mod ordering_scope;

use architectura::arm64::tlbi::{
    AddressRange, BroadcastState, CachedBlock, Delivery, DescriptorWidth, DomainRegisters,
    EntryContext, EntrySelection, GptEntry, Granule, OperandRangeConfig, Operation,
    RangeResolution, Recipient, Regime, ReservedRtChoice, SecurityState, Stage, Tlbi,
    TranslationCache, TranslationEntry, XsEntryPolicy,
};
use std::io::{self, Write};

const ASID: u128 = 0x5a << 48;
const PAGE: u128 = 0x202;
const SINGLE_HINT: u128 = 7 << 44;
const RANGE_HINT: u128 = (1 << 46) | (3 << 37) | 0x201;
const GPT_RANGE: u128 = (1 << 44) | 0x200;
const IPA_NS: u128 = 1 << 63;
const PAIR_D64: u128 = 1 << 32;

const FORMS: &[(&str, u32, u128)] = &[
    ("all", 0xd50c_871f, 0), // ALLE2
    ("asid", 0xd508_8340, ASID),
    ("va", 0xd508_8320, ASID | PAGE),
    ("va_nxs", 0xd508_9320, ASID | PAGE),
    ("va_fnxs", 0xd508_8320, ASID | PAGE),
    ("va_unbanked", 0xd508_8320, ASID | PAGE),
    ("va_level", 0xd508_8320, ASID | PAGE | SINGLE_HINT),
    ("va_last", 0xd508_83a0, ASID | PAGE),
    ("va_reserved_ttl", 0xd508_8320, ASID | PAGE | (4 << 44)),
    ("va_lpa2_ttl", 0xd508_8320, ASID | PAGE | (4 << 44)),
    ("vaa", 0xd508_8360, ASID | PAGE),
    ("pair_va", 0xd548_8320, ASID | SINGLE_HINT | (PAGE << 64)),
    (
        "pair_va_d64",
        0xd548_8320,
        ASID | SINGLE_HINT | (PAGE << 64) | PAIR_D64,
    ),
    ("range_va", 0xd508_8220, ASID | RANGE_HINT),
    ("range_va_last", 0xd508_82a0, ASID | RANGE_HINT),
    ("range_vaa", 0xd508_8260, ASID | RANGE_HINT),
    ("range_va_zero_tg", 0xd508_8220, ASID),
    ("range_va_no_effect", 0xd508_8220, ASID | RANGE_HINT),
    (
        "range_pair_va",
        0xd548_8220,
        ASID | (RANGE_HINT & !0x201) | (0x201 << 64),
    ),
    ("ipa", 0xd50c_8020, PAGE),
    ("ipa_high", 0xd50c_8020, PAGE | (1 << 38)),
    ("ipa_last", 0xd50c_80a0, PAGE),
    ("ipa_ns_secure", 0xd50c_8020, PAGE | IPA_NS),
    ("range_ipa", 0xd50c_8040, RANGE_HINT),
    ("range_ipa_last", 0xd50c_80c0, RANGE_HINT),
    ("vmall", 0xd508_831f, 0),
    ("vmalls12", 0xd50c_83df, 0),
    ("vmalls12_fallback", 0xd50c_83df, 0),
    ("dirty", 0xd50c_825f, 0),
    ("gpt_all", 0xd50e_819f, 0),
    ("gpt_range", 0xd50e_8460, GPT_RANGE),
    ("gpt_last", 0xd50e_84e0, GPT_RANGE),
];

fn hint_match_mask(selector: EntrySelection, delivery: Delivery, ipa: bool) -> u64 {
    let mut matched = 0;
    let mut index = 0;
    let mut cache = TranslationCache::default();
    for (granule, granule_bits) in [(Granule::K4, 12), (Granule::K16, 14), (Granule::K64, 16)] {
        for descriptor_width in [DescriptorWidth::Bits64, DescriptorWidth::Bits128] {
            for level in -1..=3 {
                for table in [false, true] {
                    cache.translations.push(TranslationEntry {
                        security: SecurityState::NonSecure,
                        regime: Regime::El1And0,
                        stage: if ipa { Stage::Second } else { Stage::First },
                        vmid: Some(44),
                        asid: Some(0x5a),
                        ipa_space: SecurityState::NonSecure,
                        input: CachedBlock::new(0, granule_bits).unwrap(),
                        granule,
                        descriptor_width,
                        level,
                        table,
                        xs: false,
                        stage2_write: false,
                        gpt: None,
                        gpc_controls_cached: false,
                    });
                    let mutations = selector.apply(
                        delivery,
                        Recipient {
                            issuer: true,
                            ..Recipient::default()
                        },
                        XsEntryPolicy::Keep,
                        &mut cache,
                    );
                    matched |= (mutations.translations_invalidated as u64) << index;
                    index += 1;
                    cache.translations.clear();
                }
            }
        }
    }
    matched
}

fn write_hint_cases(out: &mut impl Write, word: u32, instruction: Tlbi) -> io::Result<()> {
    use Operation::*;
    let ipa = matches!(instruction.operation(), Ipa | RangeIpa);
    let ranged = match instruction.operation() {
        RangeVa | RangeVaAllAsids | RangeIpa => true,
        Va | VaAllAsids | Ipa => false,
        _ => return Ok(()),
    };
    for profile in 0u8..16 {
        let context = EntryContext {
            security: SecurityState::NonSecure,
            regime: Regime::El1And0,
            vmid: 44,
            use_vmid: true,
            secure_el2_enabled: false,
            ttl_implemented: profile & 1 != 0,
            lpa2: profile & 2 != 0,
            tlbid_implemented: profile & 4 != 0,
            pa_bits: 56,
            vmalls12_stage1_only: false,
            gpt_granule: None,
        };
        let delivery = instruction
            .resolve_delivery(
                ASID,
                BroadcastState {
                    current_el: if ipa { 2 } else { 1 },
                    tlbid_implemented: context.tlbid_implemented,
                    ..BroadcastState::default()
                },
                DomainRegisters::default(),
                false,
                None,
            )
            .unwrap();
        let ttl64 = u128::from(profile & 8 != 0) << 32;
        // For range encodings, the high two bits of the probe index are TG.
        // Address geometry and alignment are exercised by the range probe.
        for hint in 0u128..16 {
            let hint_bits = if ranged {
                (hint >> 2) << 46 | (hint & 3) << 37
            } else {
                hint << 44
            };
            let selector = instruction
                .entry_selection(
                    ASID | hint_bits | if instruction.paired() { ttl64 } else { 0 },
                    context,
                    RangeResolution::Resolved(AddressRange::new(0, 0x20000).unwrap()),
                )
                .unwrap();
            let mask = hint_match_mask(selector, delivery, ipa);
            writeln!(out, "hint,{word:08x},{profile},{hint},{mask:015x}")?;
        }
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let mut output = io::BufWriter::new(io::stdout().lock());
    if std::env::args().nth(1).as_deref() == Some("--ordering-scope") {
        return ordering_scope::report(&mut output);
    }
    for pair in [0, 0x0040_0000] {
        for nxs in [0, 0x1000] {
            for op1 in 0..8 {
                for crm_op2 in 0..128 {
                    let word = 0xd508_8000 | pair | nxs | op1 << 16 | crm_op2 << 5;
                    if let Some(tlbi) = Tlbi::from_word(word) {
                        writeln!(
                            output,
                            "qualifier,{word:08x},{}",
                            u8::from(tlbi.last_level_only())
                        )?;
                        write_hint_cases(&mut output, word, tlbi)?;
                    }
                }
            }
        }
    }
    for &(case, word, operand) in FORMS {
        let context = EntryContext {
            security: if case == "ipa_ns_secure" {
                SecurityState::Secure
            } else {
                SecurityState::NonSecure
            },
            regime: if matches!(case, "all" | "va_unbanked") {
                Regime::El2
            } else {
                Regime::El1And0
            },
            vmid: 44,
            use_vmid: !matches!(case, "va_unbanked" | "vmalls12_fallback"),
            secure_el2_enabled: case == "ipa_ns_secure",
            ttl_implemented: true,
            lpa2: case == "va_lpa2_ttl",
            tlbid_implemented: case == "pair_va_d64",
            pa_bits: if case == "ipa_high" { 40 } else { 52 },
            vmalls12_stage1_only: case == "vmalls12_fallback",
            gpt_granule: Some(Granule::K4),
        };
        let instruction = Tlbi::from_word(word).unwrap_or_else(|| panic!("{case}: {word:08x}"));
        let selection_range = match case {
            "range_va_no_effect" => RangeResolution::NoRequiredEffect,
            _ => RangeResolution::FromOperand(OperandRangeConfig::default()),
        };
        let selector = instruction
            .entry_selection(operand, context, selection_range)
            .unwrap();
        let current_el = match case {
            "gpt_all" | "gpt_range" | "gpt_last" | "vmalls12_fallback" => 3,
            "all" | "va_unbanked" | "ipa" | "ipa_high" | "ipa_last" | "ipa_ns_secure"
            | "range_ipa" | "range_ipa_last" | "vmalls12" | "dirty" => 2,
            _ => 1,
        };
        let delivery = instruction
            .resolve_delivery(
                operand,
                BroadcastState {
                    current_el,
                    tlbid_implemented: context.tlbid_implemented,
                    ..BroadcastState::default()
                },
                DomainRegisters::default(),
                case == "va_fnxs",
                Some(ReservedRtChoice::UseZeroRegister),
            )
            .unwrap();
        writeln!(
            output,
            "form,{case},{word:08x},{operand:032x},{:?},{:?}",
            instruction.operation(),
            delivery.completion
        )?;
        for (stage_id, stage) in [Stage::First, Stage::Second, Stage::Combined]
            .into_iter()
            .enumerate()
        {
            for (tag, (vmid, asid)) in [
                (Some(44), None),
                (Some(44), Some(0x5a)),
                (Some(44), Some(0x15)),
                (Some(2), Some(0x5a)),
                (None, Some(0x5a)),
            ]
            .into_iter()
            .enumerate()
            {
                for (location, (address, block_bits)) in [
                    (0x20_2000, 12),
                    (0x20_1000, 12),
                    (0x20_3000, 12),
                    (0x20_0000, 21),
                    ((1 << 50) | 0x20_2000, 12),
                ]
                .into_iter()
                .enumerate()
                {
                    let input = CachedBlock::new(address, block_bits).unwrap();
                    for (shape, (granule, descriptor_width, level, table)) in [
                        (Granule::K4, DescriptorWidth::Bits64, 3, false),
                        (Granule::K4, DescriptorWidth::Bits128, 3, false),
                        (Granule::K16, DescriptorWidth::Bits64, 3, false),
                        (Granule::K4, DescriptorWidth::Bits64, 2, false),
                        (Granule::K4, DescriptorWidth::Bits64, 2, true),
                        (Granule::K4, DescriptorWidth::Bits64, 3, true),
                        (Granule::K4, DescriptorWidth::Bits64, 0, false),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let gpt = GptEntry {
                            block: input,
                            granule,
                            table,
                        };
                        for (owner, (security, regime, ipa_space)) in [
                            (
                                SecurityState::NonSecure,
                                Regime::El1And0,
                                SecurityState::NonSecure,
                            ),
                            (SecurityState::Realm, Regime::El1And0, SecurityState::Realm),
                            (
                                SecurityState::NonSecure,
                                Regime::El2,
                                SecurityState::NonSecure,
                            ),
                            (
                                SecurityState::NonSecure,
                                Regime::El2And0,
                                SecurityState::NonSecure,
                            ),
                            (
                                SecurityState::Secure,
                                Regime::El1And0,
                                SecurityState::NonSecure,
                            ),
                            (
                                SecurityState::Secure,
                                Regime::El1And0,
                                SecurityState::Secure,
                            ),
                        ]
                        .into_iter()
                        .enumerate()
                        {
                            for flags in 0..4 {
                                let entry = TranslationEntry {
                                    security,
                                    regime,
                                    stage,
                                    vmid,
                                    asid,
                                    ipa_space,
                                    input,
                                    granule,
                                    descriptor_width,
                                    level,
                                    table,
                                    xs: flags & 1 != 0,
                                    stage2_write: true,
                                    gpt: Some(gpt),
                                    gpc_controls_cached: false,
                                };
                                let mut cache = TranslationCache {
                                    translations: vec![entry],
                                    gpt: vec![gpt],
                                    ..TranslationCache::default()
                                };
                                let xs = if flags & 2 == 0 {
                                    XsEntryPolicy::Keep
                                } else {
                                    XsEntryPolicy::Invalidate
                                };
                                let mutations = selector.apply(
                                    delivery,
                                    Recipient {
                                        issuer: true,
                                        ..Recipient::default()
                                    },
                                    xs,
                                    &mut cache,
                                );
                                assert_eq!(
                                    cache.translations.len(),
                                    1 - mutations.translations_invalidated
                                );
                                assert_eq!(cache.gpt.len(), 1 - mutations.gpt_invalidated);
                                if mutations.stage2_write_removed != 0 {
                                    assert!(!cache.translations[0].stage2_write);
                                }
                                let result = mutations.translations_invalidated
                                    | mutations.stage2_write_removed << 1
                                    | mutations.gpt_invalidated << 2;
                                writeln!(output, "entry,{case},{stage_id},{tag},{location},{shape},{owner},{flags},{result}")?;
                            }
                        }
                    }
                }
            }
        }
    }
    output.flush()
}
