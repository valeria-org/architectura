//! Export the checked TLBI decoder and ordering rules for comparison with Arm.
use architectura::arm64::decode::{sem_index, Farm64Decoder, FarmInsn};
use architectura::arm64::tlbi::{
    BroadcastState, Completion, Operation, Tlbi, FEATURE_D128, FEATURE_RME, FEATURE_TLBID,
    FEATURE_TLBIOS, FEATURE_TLBIRANGE, FEATURE_TLBIW,
};
use architectura::arm64::{self, A64, ARM64_FEATURE_XS, ARM64_MANIFEST, ARM64_SEMANTICS};
use architectura::record::ActionRecorder;
use architectura_core::{
    BinaryMode, DecodeContext, Decoder, EnabledFeatures, InsnView, LiftCtx, NoDecodeState, NoState,
    OperandView, ResourceLimits,
};
use std::io::{self, Write};

const FEATURES: [architectura_core::DecodeFeature; 7] = [
    ARM64_FEATURE_XS,
    FEATURE_TLBIOS,
    FEATURE_TLBIRANGE,
    FEATURE_TLBIW,
    FEATURE_TLBID,
    FEATURE_D128,
    FEATURE_RME,
];

fn checked_lift(word: u32, instruction: &FarmInsn, tlbi: Tlbi) {
    let expected = if tlbi.paired() { "TLBIP" } else { "TLBI" };
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(instruction.instruction()).unwrap().get())];
    assert_eq!(entry.mnemonic, expected);
    if tlbi.operation() != Operation::GptAll {
        let OperandView::Register(reg) = instruction.operand(1) else {
            panic!("{word:#010x} lost the source operand");
        };
        let rt = if tlbi.rt() == 31 {
            arm64::regmap::XZR
        } else {
            u32::from(tlbi.rt())
        };
        assert_eq!(reg, arm64::regmap::gpr(rt, 64));
        if tlbi.paired() {
            let OperandView::Register(hi) = instruction.operand(2) else {
                panic!("{word:#010x} lost the high source register");
            };
            let high = if tlbi.rt() >= 30 {
                arm64::regmap::XZR
            } else {
                rt + 1
            };
            assert_eq!(hi, arm64::regmap::gpr(high, 64));
        }
    }
    let mut recorder = ActionRecorder::new();
    let control = arm64::lift_checked(
        &mut LiftCtx {
            emitter: &mut recorder,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: arm64::profile_of(A64).unwrap(),
            insn_va: instruction.address(),
            next_va: instruction.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        },
        instruction,
        entry,
    )
    .unwrap_or_else(|error| panic!("{word:#010x}: {error}"));
    let record = recorder.finish(control).unwrap();
    let identity = if tlbi.paired() {
        "aarch64.system.tlbip.binding"
    } else {
        "aarch64.system.tlbi.state"
    };
    assert_eq!(
        record
            .semantic_actions()
            .filter_map(|action| action.intrinsic_descriptor())
            .filter(|descriptor| descriptor.identity.name == identity)
            .count(),
        1,
        "{word:#010x}"
    );
}

fn main() -> io::Result<()> {
    let contexts = (0..128)
        .map(|mask| {
            let enabled = EnabledFeatures::try_from_iter(
                FEATURES
                    .into_iter()
                    .enumerate()
                    .filter_map(|(bit, feature)| (mask >> bit & 1 != 0).then_some(feature)),
                &ResourceLimits::STANDARD,
            )
            .unwrap();
            DecodeContext::for_manifest(
                &ARM64_MANIFEST,
                A64,
                enabled,
                NoDecodeState,
                &ResourceLimits::STANDARD,
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let mut output = io::BufWriter::new(io::stdout().lock());
    for pair_bits in [0, 0x0040_0000] {
        for xs_bits in [0, 0x1000] {
            for op1 in 0..8 {
                for crm_op2 in 0..128 {
                    let base = 0xd508_8000 | pair_bits | xs_bits | op1 << 16 | crm_op2 << 5;
                    for rt in 0..32 {
                        let word: u32 = base | rt;
                        let bytes = word.to_le_bytes();
                        let decoded = Farm64Decoder.decode(&bytes, 0x1000, &contexts[127]);
                        writeln!(output, "word,{word:08x},{}", u8::from(decoded.is_ok()))?;
                        let Ok(decoded) = decoded else { continue };
                        let tlbi = decoded.instruction.tlbi().unwrap();
                        checked_lift(word, &decoded.instruction, tlbi);
                        if rt != 0 {
                            continue;
                        }
                        let gate = contexts.iter().enumerate().fold(0u128, |mask, (bit, ctx)| {
                            mask | (u128::from(Farm64Decoder.decode(&bytes, 0x1000, ctx).is_ok())
                                << bit)
                        });
                        let mut completion = 0u8;
                        let mut broadcasts = String::new();
                        for el in 0..4 {
                            for fnxs in [false, true] {
                                completion |=
                                    u8::from(tlbi.completion(el, fnxs) == Completion::XsZero)
                                        << (el * 2 + u8::from(fnxs));
                            }
                            for flags in 0..64 {
                                let state = BroadcastState {
                                    current_el: el,
                                    el2_enabled: flags & 1 != 0,
                                    tlbid_implemented: flags & 2 != 0,
                                    hcr_el2_fb: flags & 4 != 0,
                                    effective_hcrx_el2_fnb: flags & 8 != 0,
                                    outer_excludes_inner: flags & 16 != 0,
                                    outer_domain_exceeds_inner_width: flags & 32 != 0,
                                };
                                use arm64::tlbi::Broadcast::*;
                                broadcasts.push(match tlbi.broadcast(state) {
                                    Local => 'L',
                                    InnerShareable => 'I',
                                    ForcedInnerShareable => 'F',
                                    InnerShareableCnp => 'C',
                                    OuterShareable => 'O',
                                    OuterShareableWithoutInner => 'X',
                                });
                            }
                        }
                        writeln!(
                            output,
                            "form,{word:08x},{},{:?},{:?},{},{gate:032x},{completion:02x},{broadcasts}",
                            tlbi.operation_name(),
                            tlbi.operation(),
                            tlbi.encoded_scope(),
                            u8::from(tlbi.has_domain_operand()),
                        )?;
                    }
                }
            }
        }
    }
    output.flush()
}
