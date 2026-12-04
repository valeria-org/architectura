//! Export the compiled TLBI access predicates, cache contexts, and syndromes.
use architectura::arm64::tlbi::{
    AccessDecision, AccessState, Operation, Regime, Scope, SecurityState, Tlbi, TranslationState,
    FEATURE_D128, FEATURE_RME, FEATURE_TLBID, FEATURE_TLBIOS, FEATURE_TLBIRANGE, FEATURE_TLBIW,
};
use architectura::arm64::ARM64_FEATURE_XS;
use architectura_core::{EnabledFeatures, ResourceLimits};
use std::io::{self, Write};

fn state(tlbi: Tlbi, el: u8, bits: u16) -> AccessState {
    let bit = |index: u8| bits & (1u16 << index) != 0;
    let (scope_bit, suppress_bit) = match tlbi.encoded_scope() {
        Scope::Local => (55, 32), // An unrelated scope bit for a local instruction.
        Scope::InnerShareable => (54, 33),
        Scope::OuterShareable => (55, 34),
    };
    AccessState {
        current_el: el,
        el2_enabled: bit(0),
        hcr_el2: (u64::from(bit(1)) << 25) | (u64::from(bit(2)) << scope_bit),
        hcrx_el2: (u64::from(bit(3)) << suppress_bit) | (u64::from(bit(10)) << 4),
        hfgitr_el2: if bit(6) {
            tlbi.fine_grained_trap_bit().map_or(0, |bit| 1u64 << bit)
        } else {
            1 << (tlbi.fine_grained_trap_bit().unwrap_or(0) ^ 1)
        },
        evt2_implemented: bit(12),
        fgt_enabled: bit(7),
        hcx_implemented: bit(8),
        hcrx_enabled: bit(9),
        effective_nv: bit(11),
        effective_nvtge: bit(4),
        virtual_tge: bit(5),
        el3_fine_grained_trap: el == 3 && bit(1),
        invalid_el1_security: el == 3 && bit(2),
    }
}

fn decision(result: AccessDecision) -> char {
    match result {
        AccessDecision::Undefined => 'U',
        AccessDecision::NoEffect => 'N',
        AccessDecision::Trap(trap) if trap.target_el == 2 => 'T',
        AccessDecision::Trap(trap) if trap.target_el == 3 => 'X',
        AccessDecision::Trap(_) => unreachable!(),
        AccessDecision::Execute => 'E',
        AccessDecision::ExecuteStage1Only => 'S',
    }
}

fn context(tlbi: Tlbi, features: &EnabledFeatures, access: AccessState, bits: u16) -> char {
    let Some(ctx) = tlbi.resolve_access(features, access).translation_context(
        tlbi,
        features,
        access,
        TranslationState {
            lower_el_security: SecurityState::NonSecure,
            host_el0: access.current_el >= 2 && bits & 8 != 0,
            host_el2: access.current_el >= 2 && bits & 16 != 0,
            vmid: 44,
            ttl_implemented: true,
            lpa2: false,
            pa_bits: 56,
            gpt_granule: None,
        },
    ) else {
        return '-';
    };
    if matches!(tlbi.operation(), Operation::GptAll | Operation::GptRange) {
        return 'G';
    }
    let regime = match ctx.regime {
        Regime::El1And0 => 0,
        Regime::El2And0 => 1,
        Regime::El2 => 2,
        Regime::El3And0 => 3,
        Regime::El3 => 4,
    };
    let security = match ctx.security {
        SecurityState::NonSecure => 0,
        SecurityState::Secure => 1,
        SecurityState::Realm => 2,
        SecurityState::Root => 3,
    };
    let use_vmid = u8::from(tlbi.operation() != Operation::All && ctx.use_vmid);
    char::from(b'A' + 8 * regime + 2 * security + use_vmid)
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
    let base = EnabledFeatures::default();
    let mut out = io::BufWriter::new(io::stdout().lock());
    for pair in [0, 0x0040_0000] {
        for nxs in [0, 0x1000] {
            for op1 in 0..8 {
                for crm_op2 in 0..128 {
                    let word = 0xd508_8000 | pair | nxs | op1 << 16 | crm_op2 << 5;
                    let Some(tlbi) = Tlbi::from_word(word) else {
                        continue;
                    };
                    let bit = tlbi.fine_grained_trap_bit().map_or(-1, i16::from);
                    writeln!(out, "bit,{word:08x},{bit}")?;
                    for (el, count) in [(0, 1), (1, 8192), (2, 32), (3, 32)] {
                        let outcomes: String = (0..count)
                            .map(|bits| {
                                decision(tlbi.resolve_access(&features, state(tlbi, el, bits)))
                            })
                            .collect();
                        let reduced: String = [0, count - 1]
                            .into_iter()
                            .map(|bits| decision(tlbi.resolve_access(&base, state(tlbi, el, bits))))
                            .collect();
                        writeln!(out, "access,{word:08x},{el},{outcomes},{reduced}")?;
                        if el != 1 {
                            let contexts: String = (0..count)
                                .map(|bits| context(tlbi, &features, state(tlbi, el, bits), bits))
                                .collect();
                            writeln!(out, "context,{word:08x},{el},{contexts}")?;
                        }
                    }
                    for rt in 0..32 {
                        let Some(with_rt) = Tlbi::from_word(word | rt) else {
                            continue;
                        };
                        let AccessDecision::Trap(trap) = with_rt.resolve_access(
                            &features,
                            AccessState {
                                current_el: 3,
                                el3_fine_grained_trap: true,
                                ..AccessState::default()
                            },
                        ) else {
                            unreachable!()
                        };
                        assert_eq!(trap.target_el, 3);
                        writeln!(out, "esr,{:08x},{:08x}", word | rt, trap.esr)?;
                    }
                }
            }
        }
    }
    Ok(())
}
