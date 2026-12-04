//! Export the resolved dependency projection of a small A64 execution graph.

use architectura::arm64::{
    self,
    address_dependency::AddressDependencyRules,
    decode::{conditional_branch_metadata, sem_index, ConditionalBranchPredicate, Farm64Decoder},
    ordering::{
        dependencies::{
            DependencyCause, DependencyError, DependencyProjection, EffectPoint, Provenance,
        },
        Access, DirectOrderingCause,
    },
    release_scope::ProgramPoint,
    A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::record::{ActionRecorder, RecordedInstruction, SemanticAction};
use architectura_core::{
    BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, InsnView, LiftCtx,
    MemoryAccessClass, NoDecodeState, NoState, ResourceLimits,
};

fn lift(word: u32, decode: &DecodeContext<NoDecodeState>) -> RecordedInstruction {
    let instruction = Farm64Decoder
        .decode(&word.to_le_bytes(), 0, decode)
        .unwrap()
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(
        sem_index(instruction.instruction())
            .unwrap_or_else(|| panic!("missing lift for {word:08x}"))
            .get(),
    )];
    let mut emitter = ActionRecorder::new();
    let control = arm64::lift_checked(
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
    )
    .unwrap();
    emitter.finish(control).unwrap()
}

fn access(record: &RecordedInstruction) -> Access<'_> {
    let mut effects = record.semantic_actions().filter_map(|action| match action {
        SemanticAction::Load { request, .. } => Some(Access::Read(request)),
        SemanticAction::Store { request, .. } => Some(Access::Write(request)),
        _ => None,
    });
    let effect = effects.next().unwrap();
    assert!(effects.next().is_none());
    effect
}

fn main() {
    let limits = ResourceLimits::STANDARD;
    let features = EnabledFeatures::try_from_iter(
        (0..ARM64_MANIFEST.extensions.len()).map(|i| DecodeFeature(i as u16)),
        &limits,
    )
    .unwrap();
    let decode =
        DecodeContext::for_manifest(&ARM64_MANIFEST, A64, features, NoDecodeState, &limits)
            .unwrap();
    let load = lift(0xf940_0001, &decode);
    let store = lift(0xf900_0001, &decode);
    let non_temporal = lift(0xa840_0801, &decode);
    let branch_instruction = Farm64Decoder
        .decode(&0xb400_0041_u32.to_le_bytes(), 0, &decode)
        .unwrap()
        .instruction;
    assert!(matches!(
        conditional_branch_metadata(branch_instruction.instruction())
            .unwrap()
            .predicate,
        ConditionalBranchPredicate::Zero {
            value_operand: 0,
            taken_when_zero: true
        },
    ));
    let (read, write, ldnp) = (access(&load), access(&store), access(&non_temporal));
    let tag = Access::ImplicitTagRead;
    let Access::Write(data_request) = write else {
        unreachable!("checked STR")
    };
    let mut tag_request = data_request.clone();
    tag_request.class = MemoryAccessClass::Tag;
    let tag_write = Access::Write(&tag_request);
    let point = |pe, instruction, effect| EffectPoint {
        instruction: ProgramPoint { pe, instruction },
        effect,
    };
    let effects = [
        ("source", point(0, 0, 0), read, 1 << 0),
        ("sibling", point(0, 0, 1), read, 1 << 9),
        ("prior-tag", point(0, 0, 2), tag, 1 << 11),
        ("read", point(0, 2, 0), read, 1 << 1),
        ("ldnp", point(0, 2, 1), ldnp, 1 << 2),
        ("addr-tag", point(0, 2, 2), tag, 1 << 11),
        ("addr-write", point(0, 3, 0), write, 1 << 3),
        ("data-write", point(0, 3, 1), write, 1 << 4),
        ("wide-write", point(0, 3, 2), write, (1 << 6) | (1 << 7)),
        ("tag-before", point(0, 3, 3), tag_write, 1 << 11),
        ("data-read", point(0, 4, 0), read, 1 << 4),
        ("override", point(0, 4, 1), write, 1 << 4),
        ("partial-overlap", point(0, 4, 2), write, 1 << 7),
        ("addr-read", point(0, 6, 0), read, 1 << 3),
        ("overridden-read", point(0, 6, 1), read, 1 << 4),
        ("narrow-read", point(0, 6, 2), read, 1 << 6),
        ("tag-read", point(0, 6, 3), tag, 1 << 11),
        ("tag-write", point(0, 7, 0), tag_write, 1 << 11),
        ("later-write", point(0, 7, 1), write, 1 << 4),
        ("cross-read", point(1, 6, 0), read, 1 << 3),
        ("cross-write", point(1, 7, 0), write, 1 << 4),
    ];
    let id = |name| effects.iter().find(|&(key, ..)| *key == name).unwrap().1;
    let name = |point| effects.iter().find(|(_, key, ..)| *key == point).unwrap().0;
    let location = |point| effects.iter().find(|(_, key, ..)| *key == point).unwrap().3;
    let overlaps = |from, to| location(from) & location(to) != 0;
    let branch = point(0, 5, 0).instruction;
    let provenance = [
        Provenance::Address {
            read: id("source"),
            access: id("read"),
        },
        Provenance::Address {
            read: id("source"),
            access: id("ldnp"),
        },
        Provenance::Address {
            read: id("source"),
            access: id("addr-tag"),
        },
        Provenance::Address {
            read: id("source"),
            access: id("addr-write"),
        },
        Provenance::Address {
            read: id("source"),
            access: id("wide-write"),
        },
        Provenance::Address {
            read: id("source"),
            access: id("tag-before"),
        },
        Provenance::Address {
            read: id("source"),
            access: id("cross-write"),
        },
        Provenance::Address {
            read: id("source"),
            access: id("sibling"),
        },
        Provenance::Address {
            read: id("prior-tag"),
            access: id("read"),
        },
        Provenance::Data {
            read: id("source"),
            write: id("data-write"),
        },
        Provenance::Data {
            read: id("source"),
            write: id("read"),
        },
        Provenance::Data {
            read: id("sibling"),
            write: id("addr-write"),
        },
        Provenance::Data {
            read: id("sibling"),
            write: id("cross-write"),
        },
        Provenance::Control {
            read: id("source"),
            branch,
        },
        Provenance::Control {
            read: id("source"),
            branch: point(1, 5, 0).instruction,
        },
    ];
    for (name, point, access, _) in effects {
        let kind = match access {
            Access::Read(_) => "read",
            Access::Write(_) => "write",
            Access::ImplicitTagRead => "tag",
        };
        println!(
            "effect,{name},{},{},{},{kind}",
            point.instruction.pe, point.instruction.instruction, point.effect
        );
    }
    for source in effects {
        for target in effects {
            if overlaps(source.1, target.1) {
                println!("loc,{},{}", source.0, target.0);
            }
        }
    }
    for cause in provenance {
        match cause {
            Provenance::Address { read, access } => {
                println!("provenance,addr,{},{}", name(read), name(access))
            }
            Provenance::Data { read, write } => {
                println!("provenance,data,{},{}", name(read), name(write))
            }
            Provenance::Control { read, branch } => println!(
                "provenance,ctrl,{},{},{}",
                name(read),
                branch.pe,
                branch.instruction
            ),
        }
    }
    for (label, profile) in [
        ("cat", AddressDependencyRules::ConcurrencyModel),
        ("reference", AddressDependencyRules::InstructionReference),
    ] {
        let inputs = effects.map(|(_, point, access, _)| (point, access));
        assert!(matches!(
            DependencyProjection::new(profile, [inputs[0], inputs[0]], []),
            Err(DependencyError::DuplicateEffect(_))
        ));
        assert!(matches!(
            DependencyProjection::new(profile, [inputs[0]], [provenance[0]]),
            Err(DependencyError::MissingEffect(_))
        ));
        let projection = DependencyProjection::new(profile, inputs, provenance).unwrap();
        for (from, before, _, _) in effects {
            assert_eq!(
                projection.memory_effect(before).unwrap().point,
                before.instruction
            );
            for (to, after, _, _) in effects {
                if projection
                    .local_read_successor(before, after, &overlaps)
                    .unwrap()
                {
                    println!("lmrs,{label},{from},{to}");
                }
                for cause in projection.direct_causes(before, after, &overlaps).unwrap() {
                    print!("edge,{label},{from},{to},");
                    match cause {
                        DirectOrderingCause::AddressDependency => println!("addr"),
                        DirectOrderingCause::Dependency(DependencyCause::Data) => println!("data"),
                        DirectOrderingCause::Dependency(DependencyCause::ControlThroughBranch(
                            branch,
                        )) => println!("ctrl,{},{}", branch.pe, branch.instruction),
                        DirectOrderingCause::Dependency(DependencyCause::AddressThenWrite(via)) => {
                            println!("addr-w,{}", name(via))
                        }
                        DirectOrderingCause::Dependency(
                            DependencyCause::LocalMemoryWriteSuccessor,
                        ) => println!("lmws"),
                        DirectOrderingCause::Dependency(DependencyCause::AddressThenLocalRead(
                            via,
                        )) => println!("addr-lmrs,{}", name(via)),
                        DirectOrderingCause::Dependency(DependencyCause::DataThenLocalRead(
                            via,
                        )) => println!("data-lmrs,{}", name(via)),
                        _ => panic!("unexpected dependency cause {cause:?}"),
                    }
                }
            }
        }
    }
}
