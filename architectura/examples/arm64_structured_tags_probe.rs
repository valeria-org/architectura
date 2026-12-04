//! Report structured ASIMD permissions, tag faults and writeback.

use architectura::arm64::{
    self,
    address_dependency::AddressDependencyRules,
    decode::{sem_index, Farm64Decoder},
    guest::Bindings,
    ordering::{Access, Barrier, DirectOrderingCause, MemoryEffect, OrderingProjection},
    regmap,
    release_scope::{ProgramPoint, ReleaseScopes},
    unprivileged::{DirectPermissions, ExceptionLevel},
    A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    aarch64_asimd_access::{
        AsimdMemoryAccess, AsimdMemoryAttributes, AsimdMemoryMapping, AsimdMemoryPolicy,
        AsimdStructuredMemoryControls, AsimdTagCheckControls, AsimdTagFaultRegister,
        AsimdTagFaultSynchronization, StreamingTagChecks,
    },
    aarch64_guest::ALLOCATION_TAG_SPACE,
    Aarch64AsimdObservation, ArchitecturallyVisibleState, BitVector, EnvironmentError,
    ExecutionEvent, ExecutionOutcome, ReferenceCompletion, ReferenceEmitter,
    ReferenceEmitterConfig, ReferenceTraceEvent,
};
use architectura_core::{
    AddrSpace, BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, FenceRequest,
    InsnView, LiftCtx, MemoryEndian, NoDecodeState, NoState, RegisterDesc, ResourceLimits,
};
use std::io::{self, BufRead, Write};

const BASE: u64 = 0x4000;
const PAN_BASE: u64 = 0x5000;
const TAG_FAULT: &str = "aarch64.asimd.tag_check";
const PAN_FAULT: &str = "aarch64.asimd.permission";

fn bv(value: u64, bits: u16) -> BitVector {
    BitVector::from_u64(value, bits).unwrap()
}

fn transferred_byte(value: &BitVector, index: u16) -> u8 {
    (value.limbs()[usize::from(index / 8)] >> (index % 8 * 8)) as u8
}

fn translate<const TCF: u64, const ASYNC: bool, const HOST: bool>(
    access: AsimdMemoryAccess,
) -> Result<AsimdMemoryMapping, EnvironmentError> {
    // Both virtual ranges alias to the same physical backing.
    let backing_address = access.logical_address & 0x007f_ffff_ffff_ffff;
    let controls = AsimdTagCheckControls {
        sctlr_el1: TCF << 40 | if HOST { 0 } else { TCF << 38 },
        sctlr_el2: TCF << 40 | if HOST { TCF << 38 } else { 0 },
        sctlr_el3: TCF << 40,
        el0_in_el2_host: HOST,
        asynchronous: ASYNC,
        asymmetric: TCF == 3,
    };
    Ok(AsimdMemoryMapping {
        backing_address,
        permissions: DirectPermissions {
            ap: 1,
            serves_el0: true,
            pan: access.descriptor.pan_applies && backing_address >= PAN_BASE,
            ..Default::default()
        }
        .data(),
        attributes: AsimdMemoryAttributes::Normal {
            tag_check: controls.mode_for(access.access_el, access.kind)?,
        },
    })
}

fn fence(decode: &DecodeContext<NoDecodeState>, word: u32) -> FenceRequest {
    Farm64Decoder
        .decode(&word.to_le_bytes(), 0, decode)
        .unwrap()
        .instruction
        .fence_request()
        .unwrap()
}

fn synchronize_status(
    decode: &DecodeContext<NoDecodeState>,
    image: &mut architectura::reference::ConcreteEnvironment,
    flags: u16,
) -> u8 {
    let mut bits = 0;
    for (offset, register) in [
        AsimdTagFaultRegister::Tfsre0El1,
        AsimdTagFaultRegister::TfsrEl1,
        AsimdTagFaultRegister::TfsrEl2,
        AsimdTagFaultRegister::TfsrEl3,
    ]
    .into_iter()
    .enumerate()
    {
        let before = image.arm64_asimd_tag_fault_status(register);
        assert_eq!(
            before,
            if flags & 8192 != 0 && register == AsimdTagFaultRegister::TfsrEl1 {
                2
            } else {
                0
            }
        );
        for event in [
            AsimdTagFaultSynchronization::Fence(fence(decode, 0xd503_3dbf)), // DMB LD
            AsimdTagFaultSynchronization::Fence(fence(decode, 0xd503_3e9f)), // DSB ST
            AsimdTagFaultSynchronization::ExceptionEntry { itfsb: false },
        ] {
            image.synchronize_arm64_asimd_tag_faults(register, event);
            assert_eq!(image.arm64_asimd_tag_fault_status(register), before);
        }
        let event = if flags & 4096 != 0 {
            AsimdTagFaultSynchronization::ExceptionEntry { itfsb: true }
        } else if flags & 8192 != 0 {
            AsimdTagFaultSynchronization::Fence(fence(decode, 0xd503_3f9f)) // DSB SY
        } else {
            AsimdTagFaultSynchronization::Fence(fence(decode, 0xd503_3d9f)) // DSB LD
        };
        image.synchronize_arm64_asimd_tag_faults(register, event);
        let after = image.arm64_asimd_tag_fault_status(register);
        image.synchronize_arm64_asimd_tag_faults(register, event);
        assert_eq!(image.arm64_asimd_tag_fault_status(register), after);
        image.set_arm64_asimd_tag_fault_status(register, 0);
        image.synchronize_arm64_asimd_tag_faults(register, event);
        assert_eq!(image.arm64_asimd_tag_fault_status(register), 0);
        bits |= after << (offset * 2);
    }
    bits
}

fn observe(
    decode: &DecodeContext<NoDecodeState>,
    output: &mut impl Write,
    word: u32,
    flags: u16,
    observed: bool,
) -> io::Result<()> {
    let streaming = flags & 1 != 0;
    let suppress = flags & 2 != 0;
    let match_tags = flags & 4 != 0;
    let mixed = flags & 8 != 0;
    let pan = flags & 16 != 0;
    let unaligned = flags & 32 != 0;
    let mode = (flags >> 6) & 7;
    let access_el = match (flags >> 9) & 3 {
        0 => ExceptionLevel::El1,
        1 => ExceptionLevel::El0,
        2 => ExceptionLevel::El2,
        _ => ExceptionLevel::El3,
    };
    let upper_va = flags & 2048 != 0;
    let granule_base = if pan { PAN_BASE } else { BASE };
    let backing_base = granule_base + if unaligned { 15 } else { 0 };
    let logical_tag = if match_tags { 2 } else { 1 };
    let logical_base = backing_base | u64::from(logical_tag) << 56 | u64::from(upper_va) << 55;
    let first_tag = if mixed { logical_tag } else { 2 };
    let other_tag = if mixed { logical_tag ^ 1 } else { 2 };
    let rn = word >> 5 & 31;
    let base_reg = regmap::gpr(rn, 64);
    let rm = word >> 16 & 31;

    // FEAT_SME, SIMD permission, and Full A64 enabled by the guest.
    let bindings = Bindings::configured(128, 128, 1 << 1, (1 << 2) | (1 << 3), None).unwrap();
    let mut image = architectura::reference::ConcreteEnvironment::new()
        .with_arm64_bindings(bindings)
        .with_arm64_asimd_memory(AsimdMemoryPolicy {
            access_el,
            streaming_tag_checks: if suppress {
                StreamingTagChecks::Suppress
            } else {
                StreamingTagChecks::Check
            },
            translate: match mode {
                0 => translate::<1, true, false>,
                1 => translate::<2, true, false>,
                2 => translate::<3, true, false>,
                3 => translate::<0, true, false>,
                4 => translate::<2, false, false>,
                5 => translate::<2, true, true>,
                _ => panic!("unknown TCF variant"),
            },
        });
    if observed && flags & 4096 != 0 {
        image = image.with_arm64_asimd_access_controls(AsimdStructuredMemoryControls::default());
    }
    if flags & 8192 != 0 {
        image.set_arm64_asimd_tag_fault_status(AsimdTagFaultRegister::TfsrEl1, 2);
    }
    image.set_register(base_reg, bv(logical_base, 64)).unwrap();
    if word & (1 << 23) != 0 && rm != 31 && rm != rn {
        image.set_register(regmap::gpr(rm, 64), bv(73, 64)).unwrap();
    }
    image
        .set_register(regmap::REG_STREAMING, bv(u64::from(streaming), 1))
        .unwrap();
    for member in 0..4 {
        let r = (word + member) & 31;
        let vector = RegisterDesc::physical(regmap::VEC_BASE + r, regmap::ARCH, 128);
        image.set_register(vector, bv(0xa5, 128)).unwrap();
        image
            .set_register(regmap::scalable_vector(r), bv(0xa5, 2048))
            .unwrap();
    }
    image
        .initialize_memory_bytes(AddrSpace::Data, &bv(backing_base, 64), &[0x7f; 64])
        .unwrap();
    for granule in 0..4 {
        if observed && granule == 0 && flags & 16384 != 0 {
            continue;
        }
        image
            .initialize_memory_bytes(
                ALLOCATION_TAG_SPACE,
                &bv(granule_base + 16 * granule, 64),
                &[if observed && granule == 0 && flags & 32768 != 0 {
                    16
                } else if granule == 0 {
                    first_tag
                } else {
                    other_tag
                }],
            )
            .unwrap();
    }

    let instruction = Farm64Decoder
        .decode(&word.to_le_bytes(), 0, decode)
        .unwrap()
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(instruction.instruction()).unwrap().get())];
    let mut emitter = ReferenceEmitter::new(&mut image, ReferenceEmitterConfig::default());
    let body = arm64::lift_checked(
        &mut LiftCtx {
            emitter: &mut emitter,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: arm64::profile_of(A64).unwrap(),
            insn_va: 0,
            next_va: 4,
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        },
        &instruction,
        entry,
    );
    let run = emitter.finish_vm(body);
    if observed {
        let status = match &run.completion {
            Ok(ReferenceCompletion::Control(_)) => "ok",
            Ok(ReferenceCompletion::ArchitecturalExit(exit)) => exit.kind.name,
            Err(_) => "unsupported",
            _ => panic!("unexpected completion"),
        };
        writeln!(output, "result,{word:08x},{flags},{status}")?;
        return report_observations(decode, output, &run.outcome);
    }
    let status = match run.completion {
        Ok(ReferenceCompletion::Control(_)) => "ok",
        Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind.name == TAG_FAULT => "tag",
        Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind.name == PAN_FAULT => "pan",
        other => panic!("{word:08x}, flags {flags}: {other:?}"),
    };
    let store = word & 0x0040_0000 == 0;
    let mut offset = "-".to_owned();
    let mut count = 0;
    let tagchecked = rn != 31 || word & 0x0080_0000 != 0;
    for event in &run.outcome.events {
        let request = match event {
            ExecutionEvent::MemoryLoad { request, value, .. } => {
                for byte in 0..value.bits() / 8 {
                    assert_eq!(transferred_byte(value, byte), 0x7f);
                }
                request
            }
            ExecutionEvent::MemoryStore(delta) => {
                let backing = delta.address.low_u64() & 0x007f_ffff_ffff_ffff;
                let bytes = delta.value.bits() / 8;
                for byte in 0..bytes {
                    let index = if delta.request.endian == MemoryEndian::Big {
                        bytes - byte - 1
                    } else {
                        byte
                    };
                    assert_eq!(
                        image.memory_byte(AddrSpace::Data, &bv(backing + u64::from(byte), 64)),
                        Some(transferred_byte(&delta.value, index)),
                    );
                }
                &delta.request
            }
            _ => continue,
        };
        let descriptor = request.aarch64_asimd_access.unwrap();
        assert_eq!(descriptor.tagchecked, tagchecked);
        assert!(descriptor.pan_applies);
        count += 1;
    }
    for event in &run.trace {
        if let ReferenceTraceEvent::MemoryFault {
            address, request, ..
        } = event
        {
            let descriptor = request.aarch64_asimd_access.unwrap();
            assert_eq!(descriptor.tagchecked, tagchecked);
            assert!(descriptor.pan_applies);
            // The observed fault is still at the original tagged VA.
            offset = (address.low_u64() - logical_base).to_string();
        }
    }
    if store && status != "ok" {
        let ArchitecturallyVisibleState::Aarch64StructuredStoreFault { base, .. } =
            &run.visible_state
        else {
            panic!("expected structured store fault footprint");
        };
        assert_eq!(base.low_u64(), logical_base);
    }
    let writeback = image.register(base_reg).unwrap().low_u64() - logical_base;
    let asynchronous = synchronize_status(decode, &mut image, flags);
    writeln!(
        output,
        "{word:08x} {flags} {status} {writeback} {offset} {count} {asynchronous}"
    )
}

fn report_observations(
    decode: &DecodeContext<NoDecodeState>,
    output: &mut impl Write,
    outcome: &ExecutionOutcome,
) -> io::Result<()> {
    let point = |instruction| ProgramPoint { pe: 0, instruction };
    let scopes = ReleaseScopes::default();
    let projection = OrderingProjection {
        address_dependencies: AddressDependencyRules::ConcurrencyModel,
        release_scopes: &scopes,
    };
    let dmb = Barrier::from_request(point(1), &fence(decode, 0xd503_3dbf)).unwrap();
    let dsb = Barrier::from_request(point(1), &fence(decode, 0xd503_3d9f)).unwrap();
    for (index, attempt) in outcome.arm64_asimd_memory_attempts.iter().enumerate() {
        writeln!(
            output,
            "attempt,{index},{},{:?},{},{:x},{}",
            attempt.preceding_events,
            attempt.kind,
            attempt.request.data_width_bits,
            attempt.address.low_u64(),
            attempt.error.is_some(),
        )?;
        let following = MemoryEffect {
            point: point(2),
            access: Access::Read(&attempt.request),
        };
        for observation in &attempt.observations {
            match observation {
                Aarch64AsimdObservation::Tag {
                    unit,
                    backing_granule,
                    logical_tag,
                    outcome,
                } => {
                    let mut dmb_edge = false;
                    let mut dsb_edge = false;
                    if let Some(tag) = observation.implicit_tag_read(point(0)) {
                        for cause in projection.direct_causes(tag, following, false, [dmb, dsb]) {
                            dmb_edge |= matches!(cause, DirectOrderingCause::ThroughDmb(_));
                            dsb_edge |= matches!(cause, DirectOrderingCause::ThroughDsb(_));
                        }
                    }
                    writeln!(output, "tag,{},{:x},{:x},{backing_granule:x},{logical_tag},{outcome:?},{dmb_edge},{dsb_edge}",
                        unit.offset_bytes, unit.effective_address, unit.backing_address,
                    )?;
                }
                Aarch64AsimdObservation::Data { unit, width_bits } => {
                    writeln!(
                        output,
                        "data,{},{:x},{:x},{width_bits}",
                        unit.offset_bytes, unit.effective_address, unit.backing_address,
                    )?;
                }
            }
        }
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let observed = std::env::args().nth(1).as_deref() == Some("--observations");
    let limits = ResourceLimits::STANDARD;
    let features = EnabledFeatures::try_from_iter(
        (0..ARM64_MANIFEST.extensions.len()).map(|i| DecodeFeature(i as u16)),
        &limits,
    )
    .unwrap();
    let decode =
        DecodeContext::for_manifest(&ARM64_MANIFEST, A64, features, NoDecodeState, &limits)
            .unwrap();
    let mut output = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line = line?;
        let fields = line.split_whitespace().collect::<Vec<_>>();
        let [word, flags] = fields.as_slice() else {
            panic!("expected an instruction word and probe flags");
        };
        observe(
            &decode,
            &mut output,
            u32::from_str_radix(word, 16).unwrap(),
            flags.parse().unwrap(),
            observed,
        )?;
    }
    output.flush()
}
