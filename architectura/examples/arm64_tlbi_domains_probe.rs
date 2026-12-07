//! Export compiled TLBI delivery decisions and exercise the guest binding.
use architectura::arm64::decode::{sem_index, Farm64Decoder};
use architectura::arm64::tlbi::{
    AccessState, Broadcast, BroadcastState, CachedBlock, Completion, DeliveryError,
    DescriptorWidth, Domain, DomainRegisters, DomainWidths, GptEntry, GptRecipientGranule, Granule,
    OperandRangeConfig, RangeResolution, Recipient, Regime, ReservedRtChoice, SecureSmmu,
    SecurityState, SmmuBroadcastControls, SmmuTranslation, Stage, Tlbi, TranslationCache,
    TranslationEntry, TranslationState, XsEntryPolicy, FEATURE_D128, FEATURE_RME, FEATURE_TLBID,
    FEATURE_TLBIOS, FEATURE_TLBIRANGE,
};
use architectura::arm64::{self, A64, ARM64_MANIFEST, ARM64_SEMANTICS};
use architectura::reference::aarch64_guest::{
    ExtensionBinding, GuestEnvironment, PreparedTlbi, State, TlbiInvocation, TlbiPolicy,
};
use architectura::reference::{
    BitVector, ConcreteEnvironment, EnvironmentError, ExecutionEvent, OpaqueInvocation,
    OpaqueResult, ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig, StateDelta,
};
use architectura_core::{
    BinaryMode, DecodeContext, Decoder, EnabledFeatures, InsnView, LiftCtx, NoDecodeState, NoState,
    ResourceLimits,
};
use std::io::{self, Write};

const OUTER: u32 = 0xd508_8100; // TLBI VMALLE1OS, X0
const INNER: u32 = 0xd508_8300; // TLBI VMALLE1IS, X0
const LOCAL: u32 = 0xd508_8700; // TLBI VMALLE1, X0
const PAIR_OUTER: u32 = 0xd548_8120; // TLBIP VAE1OS, X0, X1
const RANGE: u32 = 0xd508_8220; // TLBI RVAE1IS, X0
const RANGE_OPERAND: u64 = 0x0000_4000_000c_0001;
const VA_INNER: u32 = 0xd508_8320; // TLBI VAE1IS, X0
const LEVEL2_OPERAND: u64 = 0x1234_6000_000c_0002;
const GPA_OUTER: u32 = 0xd50e_8180; // TLBI PAALLOS
const GPA_RANGE: u32 = 0xd50e_8460; // TLBI RPAOS, X0
const GPA_PAGE: u64 = 0x4040_0000;
const VA_OUTER: u32 = 0xd508_8120; // TLBI VAE1OS, X0
const LOW: u64 = 0x1234_5678_9abc_0167;
const HIGH: u64 = 0xfedc_ba98_7654_3210;

const TABLE: [u64; 4] = [
    0x7f6a_725d_654c_5331,
    0x4eed_3fcc_2eab_198a,
    0xffe6_e8c4_c2a2_ae80,
    0x967e_845a_7138_5e16,
];

fn operand_low(scenario: u8) -> u64 {
    match scenario {
        2 | 3 => RANGE_OPERAND,
        6 | 7 => LEVEL2_OPERAND,
        8 => 0,
        9 => GPA_PAGE >> 12,
        10 => (GPA_PAGE >> 12) | (1 << 48),
        _ => LOW,
    }
}

#[allow(clippy::ptr_arg)]
fn exercise_binding(
    state: &mut Vec<u8>,
    _env: &mut dyn GuestEnvironment,
    invocation: OpaqueInvocation<'_>,
) -> Result<OpaqueResult, EnvironmentError> {
    let input = TlbiInvocation::decode(invocation)?.expect("TLBI intrinsic");
    let scenario = state[0];
    let paired = matches!(scenario, 1 | 4);
    let ranged = matches!(scenario, 2 | 3);
    let page_entry = ranged || scenario >= 6;
    assert_eq!(input.pc, 0x1000);
    assert_eq!(input.instruction.paired(), paired);
    assert_eq!(
        input.operand,
        u128::from(operand_low(scenario)) | if paired { u128::from(HIGH) << 64 } else { 0 }
    );
    let prepared = input.prepare(TlbiPolicy {
        features: &probe_features(scenario),
        access: AccessState {
            current_el: if matches!(scenario, 5 | 9 | 10) { 3 } else { 1 },
            el2_enabled: !matches!(scenario, 5 | 8),
            hcr_el2: if scenario == 3 { 1 << 54 } else { 0 },
            evt2_implemented: true,
            fgt_enabled: scenario == 4,
            hfgitr_el2: 1 << 19,
            ..AccessState::default()
        },
        translation: TranslationState {
            lower_el_security: if scenario == 8 {
                SecurityState::Secure
            } else {
                SecurityState::NonSecure
            },
            host_el0: false,
            host_el2: false,
            vmid: 44,
            ttl_implemented: scenario != 6,
            lpa2: false,
            pa_bits: 56,
            gpt_granule: (scenario >= 9).then_some(Granule::K4),
        },
        broadcast: BroadcastState::default(),
        domains: DomainRegisters {
            widths: DomainWidths::from_tlbididr(8 | (16 << 32) | (4 << 40)).unwrap(),
            virtual_outer: Some(&TABLE),
            ..DomainRegisters::default()
        },
        effective_fnxs: false,
        reserved_rt: None,
        range: RangeResolution::FromOperand(OperandRangeConfig::default()),
    });
    let complete = OpaqueResult {
        outputs: vec![],
        effects: Some(StateDelta::default()),
        fault: None,
    };
    let prepared = match prepared {
        Err(
            fault @ (EnvironmentError::ArchitecturalFault { .. }
            | EnvironmentError::ArchitecturalValueFault { .. }),
        ) => {
            return Ok(OpaqueResult {
                fault: Some(fault),
                ..complete
            });
        }
        other => other?,
    };
    if scenario == 5 {
        assert!(prepared.is_none());
        return Ok(complete);
    }
    let prepared = prepared.expect("admitted TLBI");
    if scenario == 8 {
        check_secure_recipients(prepared);
        return Ok(complete);
    }
    if scenario >= 9 {
        check_gpt_recipient(prepared, scenario == 9);
        return Ok(complete);
    }
    let delivery = prepared.delivery;
    if page_entry {
        assert_eq!(delivery.broadcast, Broadcast::InnerShareable);
        assert_eq!(delivery.domain, Domain::All);
    } else {
        assert_eq!(delivery.broadcast, Broadcast::OuterShareableWithoutInner);
        assert!(matches!(delivery.domain, Domain::Identifier(id) if id.get() == 0x4eed));
    }
    let matching = TranslationEntry {
        security: SecurityState::NonSecure,
        regime: Regime::El1And0,
        stage: Stage::Combined,
        vmid: Some(44),
        asid: (!ranged).then_some(0x1234),
        ipa_space: SecurityState::NonSecure,
        input: CachedBlock::new(
            if page_entry {
                0xc0002000
            } else {
                (HIGH & ((1 << 44) - 1)) << 12
            },
            if page_entry { 12 } else { 28 },
        )
        .unwrap(),
        granule: Granule::K4,
        descriptor_width: if page_entry {
            DescriptorWidth::Bits64
        } else {
            DescriptorWidth::Bits128
        },
        level: if page_entry { 3 } else { 1 },
        table: false,
        xs: false,
        stage2_write: true,
        gpt: None,
        gpc_controls_cached: false,
    };
    let unrelated = if page_entry {
        TranslationEntry {
            input: CachedBlock::new(0xc0003000, 12).unwrap(),
            ..matching
        }
    } else {
        TranslationEntry {
            vmid: Some(45),
            ..matching
        }
    };
    let mut cache = TranslationCache {
        translations: vec![matching, unrelated],
        ..TranslationCache::default()
    };
    let affected = prepared.selection.apply(
        delivery,
        Recipient {
            inner_shareable: page_entry,
            outer_shareable: true,
            in_domain: true,
            ..Recipient::default()
        },
        XsEntryPolicy::Keep,
        &mut cache,
    );
    if scenario == 7 {
        assert_eq!(affected.translations_invalidated, 0);
        assert_eq!(cache.translations, [matching, unrelated]);
    } else {
        assert_eq!(affected.translations_invalidated, 1);
        assert_eq!(cache.translations, [unrelated]);
    }
    Ok(complete)
}

fn check_secure_recipients(prepared: PreparedTlbi) {
    let peer = Recipient {
        inner_shareable: true,
        secure_el2_enabled: true,
        ..Recipient::default()
    };
    assert!(prepared.delivery.requires_recipient(peer));
    assert!(!prepared.selection.requires_pe(prepared.delivery, peer));
    let translation = |vmid| SmmuTranslation {
        translation: TranslationEntry {
            security: SecurityState::Secure,
            regime: Regime::El1And0,
            stage: Stage::First,
            vmid: Some(vmid),
            asid: None,
            ipa_space: SecurityState::Secure,
            input: CachedBlock::new(0xc0000000, 12).unwrap(),
            granule: Granule::K4,
            descriptor_width: DescriptorWidth::Bits64,
            level: 3,
            table: false,
            xs: false,
            stage2_write: false,
            gpt: None,
            gpc_controls_cached: false,
        },
        private_asid: false,
    };
    let mut device_entries = vec![translation(0), translation(44)];
    let invalidation = prepared
        .selection
        .receive_secure_smmu(
            prepared.delivery,
            peer,
            SecureSmmu {
                broadcast: SmmuBroadcastControls {
                    btm: true,
                    ..SmmuBroadcastControls::default()
                },
                stage1: true,
                sel2: true,
                ..SecureSmmu::default()
            },
        )
        .expect("Secure stage 1 broadcast");
    assert!(invalidation.required_before_dsb(Completion::All));
    assert!(!invalidation.required_before_dsb(Completion::XsZero));
    assert_eq!(
        invalidation
            .apply(&mut device_entries)
            .translations_invalidated,
        1
    );
    assert_eq!(device_entries, [translation(44)]);
}

fn check_gpt_recipient(prepared: PreparedTlbi, valid: bool) {
    let PreparedTlbi {
        selection,
        delivery,
    } = prepared;
    assert_eq!(delivery.broadcast, Broadcast::OuterShareable);
    let same_pgs = Recipient {
        outer_shareable: true,
        gpt_granule: GptRecipientGranule::Configured(Some(Granule::K4)),
        ..Recipient::default()
    };
    let other_pgs = Recipient {
        gpt_granule: GptRecipientGranule::Configured(Some(Granule::K64)),
        ..same_pgs
    };
    assert_eq!(selection.requires_pe(delivery, same_pgs), valid);
    assert!(!selection.requires_pe(delivery, other_pgs));
    assert!(selection.receive_gpt_smmu(delivery, other_pgs, 3).is_none());
    let device = selection.receive_gpt_smmu(delivery, same_pgs, 3);
    assert_eq!(device.is_some(), valid);
    if let Some(device) = device {
        let entries = [GPA_PAGE, GPA_PAGE + 4096].map(|address| GptEntry {
            block: CachedBlock::new(address, 12).unwrap(),
            granule: Granule::K4,
            table: false,
        });
        let mut cache = TranslationCache {
            gpt: entries.to_vec(),
            ..TranslationCache::default()
        };
        assert_eq!(device.apply(&mut cache).gpt_invalidated, 1);
        assert_eq!(cache.gpt, [entries[1]]);
    }
}

fn probe_features(scenario: u8) -> EnabledFeatures {
    if scenario >= 9 {
        return EnabledFeatures::try_from_iter([FEATURE_RME], &ResourceLimits::STANDARD).unwrap();
    }
    if scenario >= 6 {
        return EnabledFeatures::default();
    }
    EnabledFeatures::try_from_iter(
        [
            FEATURE_D128,
            FEATURE_TLBID,
            FEATURE_TLBIOS,
            FEATURE_TLBIRANGE,
        ],
        &ResourceLimits::STANDARD,
    )
    .unwrap()
}

fn checked_guest_lift(word: u32, scenario: u8, esr: Option<u64>) {
    let pair = matches!(scenario, 1 | 4);
    let limits = ResourceLimits::STANDARD;
    let context = DecodeContext::for_manifest(
        &ARM64_MANIFEST,
        A64,
        probe_features(scenario),
        NoDecodeState,
        &limits,
    )
    .unwrap();
    let instruction = Farm64Decoder
        .decode(&word.to_le_bytes(), 0x1000, &context)
        .unwrap()
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(instruction.instruction()).unwrap().get())];
    let (identity, inputs) = if pair {
        ("aarch64.system.tlbip.binding", vec![32, 128, 64, 64, 64])
    } else {
        ("aarch64.system.tlbi.state", vec![32, 64, 64])
    };
    let mut guest = State::default();
    guest.extensions.insert(
        (identity.to_owned(), 0),
        ExtensionBinding {
            inputs,
            outputs: vec![],
            max_mutations: 0,
            state: vec![scenario],
            execute: exercise_binding,
        },
    );
    let mut env = ConcreteEnvironment::new()
        .with_arm64_bindings(arm64::guest::Bindings::configured(128, 128, 0, 0, None).unwrap())
        .with_arm64_services(guest);
    for (reg, value) in [(0, operand_low(scenario)), (1, HIGH)] {
        env.set_register(
            arm64::regmap::gpr(reg, 64),
            BitVector::from_u64(value, 64).unwrap(),
        )
        .unwrap();
    }
    let mut emitter = ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
    let result = arm64::lift_checked(
        &mut LiftCtx {
            emitter: &mut emitter,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: arm64::profile_of(A64).unwrap(),
            insn_va: instruction.address(),
            next_va: instruction.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        },
        &instruction,
        entry,
    );
    let trace = emitter.finish_vm(result);
    if let Some(esr) = esr {
        assert!(matches!(
            trace.completion,
            Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind.name == "aarch64.tlbi.trap_el2"
        ));
        assert!(trace.outcome.events.iter().any(|event| matches!(
            event,
            ExecutionEvent::Opaque {
                fault: Some(EnvironmentError::ArchitecturalValueFault { value, .. }),
                ..
            } if value.low_u64() == esr
        )));
        assert!(trace.outcome.state_delta.registers.is_empty());
        assert!(trace.outcome.state_delta.memory.is_empty());
    } else {
        assert!(
            matches!(trace.completion, Ok(ReferenceCompletion::Control(_))),
            "{:?}",
            trace.completion
        );
    }
}

fn main() -> io::Result<()> {
    checked_guest_lift(OUTER, 0, None);
    checked_guest_lift(PAIR_OUTER, 1, None);
    checked_guest_lift(RANGE, 2, None);
    checked_guest_lift(RANGE, 3, Some(0x6212_2004));
    checked_guest_lift(PAIR_OUTER, 4, Some(0x5212_2002));
    checked_guest_lift(0xd50c_8020, 5, None);
    checked_guest_lift(VA_INNER, 6, None);
    checked_guest_lift(VA_INNER, 7, None);
    checked_guest_lift(INNER | 31, 8, None);
    checked_guest_lift(GPA_RANGE, 9, None);
    checked_guest_lift(GPA_RANGE, 10, None);
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(out, "bindings,11")?;
    for pair in [0, 0x0040_0000] {
        for nxs in [0, 0x1000] {
            for op1 in 0..8 {
                for crm_op2 in 0..128 {
                    for rt in 0..32 {
                        let word = 0xd508_8000 | pair | nxs | op1 << 16 | crm_op2 << 5 | rt;
                        if let Some(tlbi) = Tlbi::from_word(word) {
                            writeln!(
                                out,
                                "rt,{word:08x},{},{}",
                                u8::from(tlbi.requires_reserved_rt_choice(false)),
                                u8::from(tlbi.requires_reserved_rt_choice(true))
                            )?;
                        }
                    }
                }
            }
        }
    }
    for physical in 0u64..=31 {
        for virtual_bits in 0u64..=31 {
            let value = physical | (virtual_bits << 8);
            let inner = DomainWidths::from_tlbididr(value);
            let outer = DomainWidths::from_tlbididr(value << 32);
            assert_eq!(inner.is_some(), outer.is_some());
            writeln!(
                out,
                "width,{physical},{virtual_bits},{}",
                u8::from(inner.is_some())
            )?;
            if inner.is_none() {
                continue;
            }
            for (case, word, el, flags) in [
                (0, INNER, 1, 1),
                (1, INNER, 1, 3),
                (2, OUTER, 1, 3),
                (3, OUTER, 2, 3),
                (4, OUTER, 3, 3),
                (5, INNER, 0, 7),
                (6, LOCAL, 1, 11),
                (7, INNER, 1, 27),
                (8, INNER, 1, 19),
                (9, OUTER, 1, 35),
                (10, VA_OUTER, 1, 3),
                (11, PAIR_OUTER, 1, 3),
                (12, GPA_OUTER, 3, 35),
                (13, INNER, 1, 0),
                (14, LOCAL, 1, 1),
                (15, INNER | 31, 1, 3),
                (16, OUTER, 1, 1),
                (17, INNER, 0, 3),
            ] {
                // Outer operations have an independently configured inner width.
                let idr = if matches!(case, 2 | 3 | 4 | 9 | 10 | 11 | 12 | 16) {
                    (value << 32) | 7
                } else {
                    value
                };
                let registers = DomainRegisters {
                    widths: DomainWidths::from_tlbididr(idr).unwrap(),
                    hcr_el2_tge: flags & 4 != 0,
                    virtual_inner: (flags & 2 != 0).then_some(&TABLE),
                    virtual_outer: (flags & 2 != 0).then_some(&TABLE),
                };
                let state = BroadcastState {
                    current_el: el,
                    el2_enabled: true,
                    tlbid_implemented: flags & 1 != 0,
                    hcr_el2_fb: flags & 8 != 0,
                    effective_hcrx_el2_fnb: flags & 16 != 0,
                    outer_excludes_inner: flags & 32 != 0,
                    // This legacy input must have no effect when registers resolve the domain.
                    outer_domain_exceeds_inner_width: true,
                };
                let tlbi = Tlbi::from_word(word).unwrap();
                for low in 0u128..32 {
                    let input = low | 0xabc0;
                    let choice = Some(ReservedRtChoice::UseZeroRegister);
                    let delivery = tlbi
                        .resolve_delivery(input, state, registers, false, choice)
                        .unwrap();
                    let mut recipients = 0u32;
                    for peer in 0..32 {
                        let affected = delivery.requires_recipient(Recipient {
                            issuer: peer & 1 != 0,
                            inner_shareable: peer & 2 != 0,
                            outer_shareable: peer & 4 != 0,
                            shares_if_cnp: peer & 8 != 0,
                            in_domain: peer & 16 != 0,
                            ..Recipient::default()
                        });
                        recipients |= u32::from(affected) << peer;
                    }
                    let domain = match delivery.domain {
                        Domain::All => 0,
                        Domain::Identifier(id) => id.get(),
                    };
                    writeln!(out, "delivery,{physical},{virtual_bits},{case},{input:04x},{:?},{domain},{recipients:08x}",
                        delivery.broadcast)?;
                }
            }
        }
    }
    let reserved = Tlbi::from_word(LOCAL).unwrap();
    let decide = |choice| {
        reserved.resolve_delivery(
            7,
            BroadcastState::default(),
            DomainRegisters::default(),
            false,
            choice,
        )
    };
    assert_eq!(decide(None), Err(DeliveryError::ReservedRtChoiceRequired));
    assert_eq!(
        decide(Some(ReservedRtChoice::Undefined)),
        Err(DeliveryError::Undefined)
    );
    assert_eq!(
        decide(Some(ReservedRtChoice::UseZeroRegister))
            .unwrap()
            .domain,
        Domain::All
    );
    out.flush()
}
