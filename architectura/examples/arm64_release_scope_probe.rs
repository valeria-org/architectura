//! Export scope filtering and barrier contracts from checked A64 lifts.
use architectura::arm64::address_dependency::AddressDependencyRules;
use architectura::arm64::decode::{sem_index, Farm64Decoder};
use architectura::arm64::ordering::{
    Access, Barrier, DirectOrderingCause, MemoryEffect, OrderingProjection,
};
use architectura::arm64::release_acquire::{direct_causes, DataAccess};
use architectura::arm64::release_scope::{
    BarrierScopeMatch, OrderingCause, ProcessorTrace, ProgramPoint, ReleaseScopeHint,
    ReleaseScopes, ScopeError, ScopeInstruction,
};
use architectura::arm64::{self, A64, ARM64_FEATURE_XS, ARM64_MANIFEST, ARM64_SEMANTICS};
use architectura::record::{ActionRecorder, RecordedInstruction, SemanticAction};
use architectura_core::{
    Aarch64DsbState, BinaryMode, DecodeContext, DecodeFeature, Decoder, DecoderFailureKind,
    EnabledFeatures, FenceAccess, FenceCompletion, FenceDomain, FenceKind, FenceRequest,
    FenceScope, InsnView, LiftCtx, MemoryEventKind, NoDecodeState, NoState, ResourceLimits,
};
use std::io::{self, Write};

#[path = "support/arm64_observation.rs"]
mod observation;

const SLBND: u32 = 0xd503_271f;
const SRLS: u32 = 0xd503_26df;
const NOP: u32 = 0xd503_201f;
const STR: u32 = 0xf900_0001;
const STLR: u32 = 0xc89f_fc01;
const DMB: u32 = 0xd503_3fbf;
const DSB: u32 = 0xd503_3f9f;

fn lift(word: u32, decode: &DecodeContext<NoDecodeState>) -> RecordedInstruction {
    let instruction = Farm64Decoder
        .decode(&word.to_le_bytes(), 0x1000, decode)
        .unwrap()
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(instruction.instruction()).unwrap().get())];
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
        &instruction,
        entry,
    )
    .unwrap_or_else(|error| panic!("{word:08x}: {error}"));
    recorder.finish(control).unwrap()
}

fn barrier_request(record: &RecordedInstruction) -> Option<&FenceRequest> {
    let mut fences = record.semantic_actions().filter_map(|action| match action {
        SemanticAction::Fence { request } => Some(request),
        _ => None,
    });
    let fence = fences.next();
    assert!(fences.next().is_none());
    fence
}

fn report_dsb(decode: &DecodeContext<NoDecodeState>, output: &mut impl Write) -> io::Result<()> {
    let without_xs = DecodeContext::for_manifest(
        &ARM64_MANIFEST,
        A64,
        EnabledFeatures::try_from_iter(
            (0..ARM64_MANIFEST.extensions.len())
                .map(|index| DecodeFeature(index as u16))
                .filter(|&feature| feature != ARM64_FEATURE_XS),
            &ResourceLimits::STANDARD,
        )
        .unwrap(),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .unwrap();
    for (word, explicit_nxs, option) in (0..16)
        .map(|option| (0xd503_309f | option << 8, false, option))
        .chain((0..4).map(|option| (0xd503_323f | option << 10, true, option)))
    {
        let record = lift(word, decode);
        let profile_check = Farm64Decoder.decode(&word.to_le_bytes(), 0x1000, &without_xs);
        if explicit_nxs {
            let error = profile_check.err().expect("explicit DSB nXS requires XS");
            assert_eq!(error.kind, DecoderFailureKind::InvalidEncoding);
            assert!(error.detail.unwrap().ends_with("feature xs"));
        } else {
            assert!(profile_check.is_ok());
        }
        let fence = barrier_request(&record);
        if !explicit_nxs && matches!(option, 0 | 4) {
            assert!(fence.is_none(), "SSBB/PSSBB are speculation barriers");
            writeln!(output, "dsb-alias,{option}")?;
            continue;
        }
        let fence = fence.unwrap();
        assert_eq!(fence.kind, FenceKind::Memory);
        assert_eq!(fence.scope, FenceScope::System);
        assert_eq!(fence.domain, FenceDomain::FullSystem);
        let FenceCompletion::Aarch64DataSynchronization { maintenance, xs } = fence.completion
        else {
            panic!("missing AArch64 DSB completion policy");
        };
        for el in 0..4 {
            for state in 0..8 {
                let result = xs.resolve(Aarch64DsbState {
                    current_el: el,
                    xs_implemented: state & 1 != 0,
                    hcrx_el2_enabled: state & 2 != 0,
                    hcrx_el2_fnxs: state & 4 != 0,
                });
                writeln!(
                    output,
                    "dsb,{},{option},{el},{state},{:?},{:?},{maintenance:?},{xs:?},{result:?}",
                    u8::from(explicit_nxs),
                    fence.access,
                    fence.ordering,
                )?;
            }
        }
    }

    for option in 0..16 {
        let record = lift(0xd503_30df | option << 8, decode);
        let fence = barrier_request(&record).unwrap();
        assert_eq!(fence.kind, FenceKind::InstructionSynchronization);
        assert_eq!(fence.scope, FenceScope::Core);
        assert_eq!(fence.domain, FenceDomain::NonShareable);
        assert_eq!(fence.access, FenceAccess::InstructionFetch);
        assert_eq!(
            fence.completion,
            FenceCompletion::SynchronizeInstructionStream
        );
        writeln!(output, "isb,{option}")?;
    }
    Ok(())
}

fn report_release_acquire(
    decode: &DecodeContext<NoDecodeState>,
    output: &mut impl Write,
) -> io::Result<()> {
    let lifted = [
        ("LDR", 0xf940_0001),
        ("STR", STR),
        ("LDAR", 0xc8df_fc01),
        ("LDAPR", 0xf8bf_c001),
        ("STLR", STLR),
        ("LDLAR", 0xc8df_7c01),
        ("STLLR", 0xc89f_7c01),
    ]
    .map(|(name, word)| (name, lift(word, decode)));
    let scope_words = [NOP, SLBND, NOP, SRLS, STLR];
    let instructions =
        scope_words.map(|word| ScopeInstruction::from_record(word, &lift(word, decode), true));
    let scoped_release = ReleaseScopes::resolve(&[ProcessorTrace {
        pe: 0,
        instructions: &instructions,
        scopes: &[BarrierScopeMatch {
            boundary: 1,
            scope_release: 3,
        }],
    }])
    .unwrap();
    let unscoped = ReleaseScopes::default();
    let point = |pe, instruction| ProgramPoint { pe, instruction };
    let project = |at, record: &RecordedInstruction| {
        let mut accesses = record.semantic_actions().filter_map(|action| match action {
            SemanticAction::Load { request, .. } => Some((MemoryEventKind::Read, request)),
            SemanticAction::Store { request, .. } => Some((MemoryEventKind::Write, request)),
            _ => None,
        });
        let (kind, request) = accesses.next().unwrap();
        assert!(accesses.next().is_none());
        DataAccess::from_request(at, kind, request)
    };
    for (from, record) in &lifted {
        for (to, next) in &lifted {
            for (name, before, after, scope) in [
                ("po", point(0, 0), point(0, 4), &unscoped),
                ("reverse", point(0, 4), point(0, 0), &unscoped),
                ("same", point(0, 0), point(0, 0), &unscoped),
                ("cross", point(0, 0), point(1, 4), &unscoped),
                ("out-of-scope", point(0, 0), point(0, 4), &scoped_release),
                ("in-scope", point(0, 2), point(0, 4), &scoped_release),
            ] {
                if matches!(name, "out-of-scope" | "in-scope") && *to != "STLR" {
                    continue;
                }
                write!(output, "{name},{from},{to}")?;
                if let Some((before, after)) = project(before, record).zip(project(after, next)) {
                    for cause in direct_causes(before, after, scope) {
                        write!(output, ",{cause:?}")?;
                    }
                } else {
                    write!(output, ",out-of-model")?;
                }
                writeln!(output)?;
            }
        }
    }
    Ok(())
}

fn report_ordering_projection(
    decode: &DecodeContext<NoDecodeState>,
    output: &mut impl Write,
) -> io::Result<()> {
    let lifted = [
        ("LDR", 0xf940_0001),
        ("LDR-XZR", 0xf940_001f),
        ("LDAR", 0xc8df_fc01),
        ("LDAPR", 0xf8bf_c001),
        ("LDNP", 0xa840_0801),
        ("STR", STR),
        ("STLR", STLR),
        ("SWP-XZR", 0xf821_801f),
        ("SWP-X2", 0xf821_8002),
    ]
    .map(|(name, word)| (name, lift(word, decode)));
    let mut accesses = vec![("tag", Access::ImplicitTagRead)];
    for (name, record) in &lifted {
        for action in record.semantic_actions() {
            match action {
                SemanticAction::Load { request, .. } => {
                    accesses.push((name, Access::Read(request)))
                }
                SemanticAction::Store { request, .. } => {
                    accesses.push((name, Access::Write(request)))
                }
                SemanticAction::AtomicRmw { event, .. } if *name == "SWP-XZR" => accesses.extend([
                    ("SWP-XZR-read", Access::Read(event.request())),
                    ("SWP-XZR-write", Access::Write(event.request())),
                ]),
                SemanticAction::AtomicRmw { event, .. } => {
                    accesses.push(("SWP-X2-read", Access::Read(event.request())));
                }
                _ => {}
            }
        }
    }
    let point = |pe, instruction| ProgramPoint { pe, instruction };
    let barrier = |at, word| {
        let record = lift(word, decode);
        Barrier::from_request(at, barrier_request(&record).unwrap()).unwrap()
    };
    let barriers = [
        ("none", None),
        ("DMB-full", Some(barrier(point(0, 4), DMB))),
        ("DMB-ld", Some(barrier(point(0, 4), DMB - 0x200))),
        ("DMB-st", Some(barrier(point(0, 4), DMB - 0x100))),
        ("DSB-full", Some(barrier(point(0, 4), DSB))),
        ("DSB-ld", Some(barrier(point(0, 4), DSB - 0x200))),
        ("DSB-st", Some(barrier(point(0, 4), DSB - 0x100))),
        ("DSB-nXS", Some(barrier(point(0, 4), 0xd503_323f))),
    ];
    let report = |output: &mut dyn Write, causes: Vec<DirectOrderingCause>| {
        for cause in causes {
            match cause {
                DirectOrderingCause::AddressDependency => write!(output, ",addr")?,
                DirectOrderingCause::Dependency(reason) => write!(output, ",{reason:?}")?,
                DirectOrderingCause::ReleaseAcquire(reason) => write!(output, ",{reason:?}")?,
                DirectOrderingCause::ThroughDmb(at) => write!(output, ",dmb@{}", at.instruction)?,
                DirectOrderingCause::ThroughDsb(at) => write!(output, ",dsb@{}", at.instruction)?,
                DirectOrderingCause::MopsSameVirtualAddress => write!(output, ",mops")?,
            }
        }
        writeln!(output)
    };
    let unscoped = ReleaseScopes::default();
    let projection = OrderingProjection {
        address_dependencies: AddressDependencyRules::ConcurrencyModel,
        release_scopes: &unscoped,
    };
    for &(from, before) in &accesses {
        for &(to, after) in &accesses {
            for (name, fence) in barriers {
                write!(output, "matrix,{from},{to},{name}")?;
                report(
                    output,
                    projection.direct_causes(
                        MemoryEffect {
                            point: point(0, 0),
                            access: before,
                        },
                        MemoryEffect {
                            point: point(0, 6),
                            access: after,
                        },
                        false,
                        fence,
                    ),
                )?;
            }
        }
    }
    let selected = |name| accesses.iter().find(|&(key, _)| *key == name).unwrap().1;
    let scope_words = [NOP, SLBND, NOP, SRLS, DMB, DSB, NOP];
    let instructions =
        scope_words.map(|word| ScopeInstruction::from_record(word, &lift(word, decode), true));
    let scoped = ReleaseScopes::resolve(&[ProcessorTrace {
        pe: 0,
        instructions: &instructions,
        scopes: &[BarrierScopeMatch {
            boundary: 1,
            scope_release: 3,
        }],
    }])
    .unwrap();
    let both = [
        barrier(point(0, 4), DMB - 0x200),
        barrier(point(0, 5), DSB - 0x200),
    ];
    for (profile, rules) in [
        ("cat", AddressDependencyRules::ConcurrencyModel),
        ("reference", AddressDependencyRules::InstructionReference),
    ] {
        for (case, first, before, last, after, scope, fences) in [
            (
                "dependency",
                "LDR",
                point(0, 0),
                "LDNP",
                point(0, 6),
                &unscoped,
                &both[0..0],
            ),
            (
                "rcpc",
                "LDAPR",
                point(0, 0),
                "LDNP",
                point(0, 6),
                &unscoped,
                &both[0..0],
            ),
            (
                "rcsc",
                "LDAR",
                point(0, 0),
                "LDNP",
                point(0, 6),
                &unscoped,
                &both[0..0],
            ),
            (
                "barriers",
                "LDR",
                point(0, 0),
                "LDNP",
                point(0, 6),
                &unscoped,
                &both[..],
            ),
            (
                "scope-exclude",
                "LDR",
                point(0, 0),
                "LDNP",
                point(0, 6),
                &scoped,
                &both[..],
            ),
            (
                "scope-include",
                "LDR",
                point(0, 2),
                "LDNP",
                point(0, 6),
                &scoped,
                &both[..],
            ),
            (
                "write",
                "LDR",
                point(0, 0),
                "STR",
                point(0, 6),
                &unscoped,
                &both[0..0],
            ),
            (
                "tag",
                "LDR",
                point(0, 0),
                "tag",
                point(0, 6),
                &unscoped,
                &both[0..0],
            ),
            (
                "reverse",
                "LDAR",
                point(0, 6),
                "LDNP",
                point(0, 0),
                &unscoped,
                &both[..],
            ),
            (
                "cross",
                "LDAR",
                point(0, 0),
                "LDNP",
                point(1, 6),
                &unscoped,
                &both[..],
            ),
            (
                "same",
                "LDAR",
                point(0, 6),
                "LDNP",
                point(0, 6),
                &unscoped,
                &both[..],
            ),
            (
                "outside",
                "LDR",
                point(0, 0),
                "LDNP",
                point(0, 4),
                &unscoped,
                &both[..],
            ),
        ] {
            write!(output, "composition,{profile},{case}")?;
            report(
                output,
                OrderingProjection {
                    address_dependencies: rules,
                    release_scopes: scope,
                }
                .direct_causes(
                    MemoryEffect {
                        point: before,
                        access: selected(first),
                    },
                    MemoryEffect {
                        point: after,
                        access: selected(last),
                    },
                    true,
                    fences.iter().copied(),
                ),
            )?;
        }
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let limits = ResourceLimits::STANDARD;
    let features = EnabledFeatures::try_from_iter(
        (0..ARM64_MANIFEST.extensions.len()).map(|index| DecodeFeature(index as u16)),
        &limits,
    )
    .unwrap();
    let decode =
        DecodeContext::for_manifest(&ARM64_MANIFEST, A64, features, NoDecodeState, &limits)
            .unwrap();
    let role = |word, enabled| ScopeInstruction::from_record(word, &lift(word, &decode), enabled);
    let mut output = io::BufWriter::new(io::stdout().lock());
    match std::env::args().nth(1).as_deref() {
        Some("--release-acquire") => return report_release_acquire(&decode, &mut output),
        Some("--ordering-projection") => return report_ordering_projection(&decode, &mut output),
        Some("--observation") => return observation::report(&decode, &mut output),
        Some("--observation-search") => return observation::report_search(&decode, &mut output),
        _ => {}
    }
    for option in 0..16 {
        let word = 0xd503_30bf | option << 8;
        let record = lift(word, &decode);
        assert_eq!(
            ScopeInstruction::from_record(word, &record, true),
            ScopeInstruction::Dmb
        );
        let fence = barrier_request(&record).unwrap();
        assert_eq!(fence.scope, FenceScope::System);
        assert_eq!(fence.domain, FenceDomain::FullSystem);
        assert_eq!(fence.completion, FenceCompletion::OrderingOnly);
        let access = match fence.access {
            FenceAccess::ReadsAndWrites => 0,
            FenceAccess::Reads => 1,
            FenceAccess::Writes => 2,
            _ => panic!("invalid DMB access {fence:?}"),
        };
        writeln!(output, "dmb,{option},{access},{:?}", fence.ordering)?;
    }
    report_dsb(&decode, &mut output)?;

    assert_eq!(role(SLBND, false), ScopeInstruction::Other);
    assert_eq!(role(SRLS, false), ScopeInstruction::Other);
    assert_eq!(role(SRLS | 0x20, false), ScopeInstruction::Other);
    assert_eq!(role(DSB, true), ScopeInstruction::Other);
    assert_eq!(role(0xc8df_fc01, true), ScopeInstruction::Other); // LDAR
    assert_eq!(role(0xc800_fc01, true), ScopeInstruction::Release); // STLXR
    assert_eq!(role(0xf87f_9000, true), ScopeInstruction::Release); // STL64B
    let match_at = |boundary, scope_release| BarrierScopeMatch {
        boundary,
        scope_release,
    };
    for (words, enabled, association) in [
        ([SLBND, SRLS, DSB], true, match_at(0, 1)),
        ([SLBND, SRLS, NOP], true, match_at(0, 1)),
        ([SLBND, SRLS, STLR], false, match_at(0, 1)),
        ([SLBND, NOP, STLR], true, match_at(0, 1)),
    ] {
        let instructions = words.map(|word| role(word, enabled));
        let trace = ProcessorTrace {
            pe: 0,
            instructions: &instructions,
            scopes: &[association],
        };
        let rejected = ReleaseScopes::resolve(&[trace]);
        assert!(
            matches!(
                rejected,
                Err(ScopeError::InvalidBoundary(_)
                    | ScopeError::InvalidScopeRelease(_)
                    | ScopeError::InvalidTarget(_))
            ),
            "{rejected:?}"
        );
    }

    let word_targets = [STLR, DMB];
    for (target_kind, target_word) in word_targets.into_iter().enumerate() {
        for stream in [false, true] {
            let hint = SRLS | (u32::from(stream) << 5);
            assert_eq!(
                role(hint, true),
                ScopeInstruction::Hint(ReleaseScopeHint::Release {
                    store_shared_stream: stream
                })
            );
            let instructions = [STR, SLBND, STR, SLBND, STR, hint, target_word, STR, DMB]
                .map(|word| role(word, true));
            for boundary in [-1, 1, 3] {
                let mut candidates = Vec::new();
                if boundary >= 0 {
                    candidates.push(match_at(boundary as usize, 5));
                }
                let scope = ReleaseScopes::resolve(&[ProcessorTrace {
                    pe: 0,
                    instructions: &instructions,
                    scopes: &candidates,
                }])
                .unwrap();
                for before_pe in 0..2 {
                    for after_pe in 0..2 {
                        for before in 0..instructions.len() {
                            for after in 0..instructions.len() {
                                let before_point = ProgramPoint {
                                    pe: before_pe,
                                    instruction: before,
                                };
                                let after_point = ProgramPoint {
                                    pe: after_pe,
                                    instruction: after,
                                };
                                for (cause_id, cause) in [
                                    (0, OrderingCause::PriorToRelease),
                                    (
                                        1,
                                        OrderingCause::ThroughDmb(ProgramPoint {
                                            pe: 0,
                                            instruction: 6,
                                        }),
                                    ),
                                    (
                                        2,
                                        OrderingCause::ThroughDmb(ProgramPoint {
                                            pe: 0,
                                            instruction: 8,
                                        }),
                                    ),
                                    (
                                        3,
                                        OrderingCause::ThroughDmb(ProgramPoint {
                                            pe: 1,
                                            instruction: 6,
                                        }),
                                    ),
                                    (4, OrderingCause::Other),
                                ] {
                                    let retained = scope.retains(before_point, after_point, cause);
                                    writeln!(output, "edge,{target_kind},{},{boundary},{before_pe},{before},{after_pe},{after},{cause_id},{}", u8::from(stream), u8::from(retained))?;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    output.flush()
}
