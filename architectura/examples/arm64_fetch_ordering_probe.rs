//! Export the checked fetch, exception, and cache-maintenance projection.

use architectura::arm64::{
    decode::{conditional_branch_metadata, Farm64Decoder},
    ordering::{dependencies::EffectPoint, fetch::*},
    release_scope::ProgramPoint,
    A64, ARM64_MANIFEST,
};
use architectura_core::{
    DecodeContext, DecodeFeature, Decoder, EnabledFeatures, InsnView, NoDecodeState, ResourceLimits,
};

fn main() {
    let limits = ResourceLimits::STANDARD;
    let features = EnabledFeatures::try_from_iter(
        (0..ARM64_MANIFEST.extensions.len()).map(|i| DecodeFeature(i as u16)),
        &limits,
    )
    .unwrap();
    let context =
        DecodeContext::for_manifest(&ARM64_MANIFEST, A64, features, NoDecodeState, &limits)
            .unwrap();
    let decode = |word: u32| {
        Farm64Decoder
            .decode(&word.to_le_bytes(), 0, &context)
            .unwrap()
            .instruction
    };
    let isb =
        InstructionBoundary::from_request(&decode(0xd503_3fdf).fence_request().unwrap()).unwrap();
    assert!(
        InstructionBoundary::from_request(&decode(0xd503_3f9f).fence_request().unwrap()).is_none()
    );
    assert!(conditional_branch_metadata(decode(0xb400_0041).instruction()).is_some());

    let id = |pe, instruction, effect| EffectPoint {
        instruction: ProgramPoint { pe, instruction },
        effect,
    };
    let contexts = [
        ("isb", id(0, 4, 0), isb),
        ("svc", id(0, 5, 0), InstructionBoundary::SupervisorCallEntry),
        (
            "exception",
            id(0, 6, 0),
            InstructionBoundary::OtherExceptionEntry,
        ),
        ("eret", id(0, 7, 0), InstructionBoundary::ExceptionReturn),
        ("remote-isb", id(1, 2, 0), isb),
    ];
    let effects = [
        ("fetch", id(0, 0, 0), FetchEvent::InstructionRead),
        ("decision", id(0, 0, 1), FetchEvent::Decision),
        ("selected", id(0, 0, 2), FetchEvent::Other),
        ("derived", id(0, 0, 3), FetchEvent::ExplicitRead),
        ("fetch-next", id(0, 1, 0), FetchEvent::InstructionRead),
        ("data-read", id(0, 1, 1), FetchEvent::ExplicitRead),
        ("other-decision", id(0, 1, 2), FetchEvent::Decision),
        ("data-write", id(0, 2, 0), FetchEvent::ExplicitWrite),
        ("branch", id(0, 3, 0), FetchEvent::ConditionalBranch),
        ("next-read", id(0, 8, 0), FetchEvent::ExplicitRead),
        ("later-fetch", id(0, 8, 1), FetchEvent::InstructionRead),
        ("ic", id(1, 0, 0), FetchEvent::InvalidateInstructionCache),
        ("remote-fetch", id(1, 3, 0), FetchEvent::InstructionRead),
        ("remote-read", id(1, 3, 1), FetchEvent::ExplicitRead),
        ("w", id(2, 0, 0), FetchEvent::ExplicitWrite),
        ("dc", id(2, 1, 0), FetchEvent::CleanDataToPou),
        (
            "ic-before-fetch",
            id(1, 1, 0),
            FetchEvent::InvalidateInstructionCache,
        ),
        ("dc-before-write", id(2, 2, 0), FetchEvent::CleanDataToPou),
        ("hu", id(2, 3, 0), FetchEvent::HardwareUpdate),
    ];
    let endpoints = effects
        .iter()
        .map(|(name, point, _)| (*name, *point))
        .chain(contexts.iter().map(|(name, point, _)| (*name, *point)))
        .collect::<Vec<_>>();
    let point = |name| endpoints.iter().find(|(key, _)| *key == name).unwrap().1;
    let name = |point| endpoints.iter().find(|(_, id)| *id == point).unwrap().0;
    let edge = |before, after| FetchEdge {
        before: point(before),
        after: point(after),
    };
    let intrinsic_data = [edge("fetch", "decision"), edge("selected", "derived")];
    let intrinsic_control = [
        edge("decision", "selected"),
        edge("other-decision", "data-read"),
    ];
    let ifb_dependencies = [
        IfbDependency {
            edge: edge("data-read", "branch"),
            kind: IfbDependencyKind::Control,
        },
        IfbDependency {
            edge: edge("data-read", "branch"),
            kind: IfbDependencyKind::PickControl,
        },
        IfbDependency {
            edge: edge("data-read", "data-write"),
            kind: IfbDependencyKind::Address,
        },
        IfbDependency {
            edge: edge("data-read", "data-write"),
            kind: IfbDependencyKind::PickAddress,
        },
    ];
    let dsb = [
        edge("ic", "remote-isb"),
        edge("ic", "remote-read"),
        edge("data-write", "svc"),
    ];
    let ic = [
        edge("fetch-next", "ic"),
        edge("ic-before-fetch", "fetch-next"),
    ];
    let dc = [
        edge("w", "dc"),
        edge("dc-before-write", "w"),
        edge("hu", "dc"),
    ];
    let co = [edge("fetch-next", "w"), edge("fetch-next", "hu")];
    for (name, point, effect) in effects {
        println!(
            "effect,{name},{},{},{},{effect:?}",
            point.instruction.pe, point.instruction.instruction, point.effect
        );
    }
    for (name, point, boundary) in contexts {
        println!(
            "effect,{name},{},{},{},{boundary:?}",
            point.instruction.pe, point.instruction.instruction, point.effect
        );
    }
    for (kind, relations) in [
        ("data", intrinsic_data.as_slice()),
        ("control", intrinsic_control.as_slice()),
        ("dsb", dsb.as_slice()),
        ("ic", ic.as_slice()),
        ("dc", dc.as_slice()),
        ("ca", co.as_slice()),
    ] {
        for relation in relations {
            println!(
                "relation,{kind},{},{}",
                name(relation.before),
                name(relation.after)
            );
        }
    }
    for dependency in ifb_dependencies {
        println!(
            "relation,{:?},{},{}",
            dependency.kind,
            name(dependency.edge.before),
            name(dependency.edge.after)
        );
    }

    let clidr = (1 << 27) | (1 << 24) | (1 << 21);
    for (label, ctr, clidr) in [
        ("clean-invalidate", 0, clidr),
        ("invalidate", 1 << 28, clidr),
        ("coherent", 3 << 28, clidr),
        ("effective-loc", 0, clidr & !(7 << 24)),
        ("effective-unification", 0, 1 << 24),
        ("unsupported", 2 << 28, clidr),
    ] {
        println!(
            "cache,{label},{ctr},{clidr},{:?}",
            CacheCoherence::from_registers(ctr, clidr)
        );
    }
    for bits in 0..8 {
        let mmfr0 = u64::from(bits & 4 != 0) << 44;
        let sctlr = u64::from(bits & 2 != 0) << 22 | u64::from(bits & 1 != 0) << 11;
        let synchronization = ContextSynchronization::from_registers(mmfr0, sctlr).unwrap();
        for (name, _, kind) in contexts {
            println!(
                "context,{bits},{name},{},{}",
                synchronization.synchronizes_context(kind),
                synchronization.is_instruction_fetch_barrier(kind)
            );
        }
        let events = || {
            effects.iter().map(|(_, p, k)| (*p, *k)).chain(
                contexts
                    .iter()
                    .map(|(_, p, k)| (*p, FetchEvent::ContextBoundary(*k, synchronization))),
            )
        };
        for cache in [
            CacheCoherence::CleanAndInvalidate,
            CacheCoherence::Invalidate,
            CacheCoherence::Coherent,
        ] {
            let projection = FetchProjection::new(
                events(),
                FetchRelations {
                    intrinsic_data: &intrinsic_data,
                    intrinsic_control: &intrinsic_control,
                    ifb_dependencies: &ifb_dependencies,
                    dsb_ordered_before: &dsb,
                    ic_after: &ic,
                    dc_after: &dc,
                    coherence_after: &co,
                },
                cache,
            )
            .unwrap();
            for &(from, before) in &endpoints {
                for &(to, after) in &endpoints {
                    for cause in projection.direct_causes(before, after).unwrap() {
                        print!("edge,{bits},{cache:?},{from},{to},");
                        match cause {
                            FetchCause::ProgramOrder => println!("f-ob"),
                            FetchCause::Intrinsic {
                                decision,
                                data_after_control,
                            } => println!(
                                "f-ib,{},{}",
                                name(decision),
                                data_after_control.map_or("-", name)
                            ),
                            FetchCause::InstructionBarrier {
                                barrier,
                                dependency,
                            } => match dependency {
                                Some(dependency) => println!(
                                    "ifb,{}, {:?},{}",
                                    name(barrier),
                                    dependency.kind,
                                    name(dependency.edge.after)
                                ),
                                None => println!("ifb,{},DSB,-", name(barrier)),
                            },
                            FetchCause::InstructionCacheHazard { later_fetch, via } => match via {
                                InstructionCacheHazardVia::Dsb(invalidate) => {
                                    println!("ic-ob,{},DSB,{}", name(later_fetch), name(invalidate))
                                }
                                InstructionCacheHazardVia::InstructionBarrier {
                                    invalidate,
                                    barrier,
                                } => println!(
                                    "ic-ob,{},IFB,{},{}",
                                    name(later_fetch),
                                    name(invalidate),
                                    name(barrier)
                                ),
                                InstructionCacheHazardVia::CoherenceAfter => {
                                    println!("ic-ob,{},CA", name(later_fetch))
                                }
                            },
                            FetchCause::InstructionCacheCoherence { fetch, write } => {
                                println!("ic-ca,{},{}", name(fetch), name(write))
                            }
                            FetchCause::InstructionCacheObservation => println!("ic-after"),
                            FetchCause::DataCacheObservation => println!("dc-after"),
                        }
                    }
                }
            }
        }
    }
}
