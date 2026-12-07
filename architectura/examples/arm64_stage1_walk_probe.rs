//! Verify the live stage-1 scalar load path and its descriptor provenance.

use architectura::{
    arm64::{
        self,
        decode::{sem_index, Farm64Decoder},
        guest::Bindings,
        ordering::observation::{
            append_stage1_walk, ObservationCandidate, ObservationCause, ObservationEdge,
            ObservationEvent, ObservationId, ObservationKind, ObservationLocation,
            TranslationProjection,
        },
        regmap::gpr,
        release_scope::ProgramPoint,
        A64, ARM64_MANIFEST, ARM64_SEMANTICS,
    },
    reference::{
        aarch64_guest::MemoryPolicy,
        aarch64_walk::{
            Stage1Access, Stage1AccessLevel, Stage1Context, Stage1Walk, Stage1WalkError,
            Stage1WalkTrace,
        },
        BitVector, ConcreteEnvironment, ExecutionConfig, ExecutionEvent, ExecutionLimit,
        ExecutionSession, ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig,
        ReferenceError, ReferenceExecution,
    },
};
use architectura_core::{
    AddrSpace, BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, LiftCtx,
    MemoryEndian, NoDecodeState, NoState, ResourceLimits,
};
use std::collections::BTreeMap;

const TABLES: [u64; 4] = [0x10000, 0x11000, 0x12000, 0x13000];
const PAGE: u64 = 0x40a00000;
const BLOCK_2: u64 = 0x40800000;
const BLOCK_1: u64 = 0x40000000;
const HIGH: u64 = 1 << 40;
const ASID: u16 = 0x42;
const LOAD: u32 = 0xf940_0043; // LDR X3, [X2].
const FAULT: u64 = 1 << 63;

fn bv(value: u64) -> BitVector {
    BitVector::from_u64(value, 64).unwrap()
}

fn execute(
    decode: &DecodeContext<NoDecodeState>,
    environment: &mut ConcreteEnvironment,
    address: u64,
) -> ReferenceExecution {
    environment.set_register(gpr(2, 64), bv(address)).unwrap();
    let instruction = Farm64Decoder
        .decode(&LOAD.to_le_bytes(), 0, decode)
        .unwrap()
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(instruction.instruction()).unwrap().get())];
    let mut emitter = ReferenceEmitter::new(environment, ReferenceEmitterConfig::default());
    let lifted = arm64::lift_checked(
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
    emitter.finish_vm(lifted)
}

fn write(environment: &mut ConcreteEnvironment, address: u64, contents: [u8; 8]) {
    environment
        .initialize_memory_bytes(AddrSpace::Data, &bv(address), &contents)
        .unwrap();
}

fn table_bytes(value: u64, endian: MemoryEndian) -> [u8; 8] {
    if endian == MemoryEndian::Big {
        value.to_be_bytes()
    } else {
        value.to_le_bytes()
    }
}

fn environment(
    level: Stage1AccessLevel,
    endian: MemoryEndian,
    hierarchical: bool,
) -> ConcreteEnvironment {
    let walk = Stage1Walk::new(
        Stage1Context {
            table_base: TABLES[0],
            asid: ASID,
        },
        40,
        endian,
        hierarchical,
    )
    .unwrap();
    let mut environment = ConcreteEnvironment::new()
        .with_arm64_bindings(Bindings::configured(128, 128, 0, 0, None).unwrap())
        .with_arm64_stage1_load_walk(walk, level)
        .with_arm64_memory(MemoryPolicy {
            endian,
            address_mask: u64::MAX,
            mops: None,
            enforce_sp_alignment: false,
            enforce_zt_alignment: false,
        })
        .unwrap();
    for table in TABLES {
        environment
            .initialize_memory_bytes(AddrSpace::Data, &bv(table), &[0; 4096])
            .unwrap();
    }
    for (level, index, descriptor) in [
        (0, 0, TABLES[1] | 3),
        (1, 0, TABLES[2] | 3),
        (1, 2, BLOCK_1 | 0x701),
        (2, 0, TABLES[3] | 3),
        (2, 1, BLOCK_2 | 0x701),
        (2, 3, HIGH | 3),
        (3, 256, PAGE | 0x703),
        (3, 257, PAGE | 0x303),
        (3, 259, PAGE | 0x701),
        (3, 260, HIGH | 0x703),
        (3, 261, PAGE | 0x7c3),
    ] {
        write(
            &mut environment,
            TABLES[level] + index * 8,
            table_bytes(descriptor, endian),
        );
    }
    for (address, value) in [
        (PAGE, 0x101u64),
        (BLOCK_2, 0x202),
        (BLOCK_1, 0x303),
        (0x100000, 0xbad),
    ] {
        write(
            &mut environment,
            address + 0x128,
            table_bytes(value, endian),
        );
    }
    environment
}

fn observe(
    decode: &DecodeContext<NoDecodeState>,
    environment: &mut ConcreteEnvironment,
    va: u64,
    expected_pa: Option<u64>,
    expected_reads: &[u64],
) -> u64 {
    let execution = execute(decode, environment, va);
    let attempts = &execution.outcome.arm64_translation_attempts;
    assert_eq!(attempts.len(), 1, "{va:x}: {:?}", execution.completion);
    assert!(execution.outcome.arm64_asimd_memory_attempts.is_empty());
    let attempt = &attempts[0];
    assert_eq!(attempt.walk.virtual_address, va);
    assert_eq!(
        attempt.walk.context,
        Stage1Context {
            table_base: TABLES[0],
            asid: ASID
        }
    );
    assert_eq!(attempt.walk.reads.len(), expected_reads.len());
    for (level, (read, &expected_address)) in
        attempt.walk.reads.iter().zip(expected_reads).enumerate()
    {
        assert_eq!(read.level, level as u8);
        assert_eq!(read.physical_address, expected_address);
    }
    match (expected_pa, attempt.walk.outcome, &execution.completion) {
        (Some(pa), Ok(translation), Ok(ReferenceCompletion::Control(_))) => {
            assert_eq!(translation.physical_address, pa);
            assert_eq!(translation.level as usize + 1, expected_reads.len());
            assert!(attempt.error.is_none());
            let ExecutionEvent::MemoryLoad { address, value, .. } =
                &execution.outcome.events[attempt.preceding_events]
            else {
                panic!("{va:x}: {:?}", execution.outcome.events)
            };
            assert_eq!(address.low_u64(), va);
            assert_eq!(execution.outcome.stats.memory_reads, 1);
            let bytes = if attempt.request.endian == MemoryEndian::Big {
                value.low_u64().to_be_bytes()
            } else {
                value.low_u64().to_le_bytes()
            };
            verify_ordering(&attempt.walk, Some((pa, bytes)));
            value.low_u64()
        }
        (
            None,
            Err(Stage1WalkError::Fault(fault)),
            Ok(ReferenceCompletion::ArchitecturalExit(_)),
        ) => {
            assert!(attempt.error.is_some());
            assert!(execution.outcome.state_delta.registers.is_empty());
            assert!(execution
                .outcome
                .events
                .iter()
                .all(|e| !matches!(e, ExecutionEvent::MemoryLoad { .. })));
            verify_ordering(&attempt.walk, None);
            FAULT | u64::from(fault.dfsc())
        }
        actual => panic!("{va:x}: {actual:?}"),
    }
}

fn verify_ordering(walk: &Stage1WalkTrace, read: Option<(u64, [u8; 8])>) {
    let point = ProgramPoint {
        pe: 0,
        instruction: 1,
    };
    let mut effects = Vec::new();
    let mut translated = Vec::new();
    if let Some((pa, bytes)) = read {
        for (index, value) in bytes.into_iter().enumerate() {
            translated.push(ObservationId(index));
            effects.push(ObservationEvent {
                point: Some(point),
                location: ObservationLocation::Data(pa + index as u64),
                kind: ObservationKind::ExplicitRead,
                value,
                single_copy_atomic: Some(0),
            });
        }
    }
    let mut intrinsic = Vec::new();
    let limits = ResourceLimits::STANDARD;
    let descriptor_read_groups = append_stage1_walk(
        walk,
        point,
        &translated,
        &mut effects,
        &mut intrinsic,
        &limits,
    )
    .unwrap();
    let target_count = translated.len().max(1);
    assert_eq!(effects.len(), target_count + 8 * walk.reads.len());
    assert_eq!(intrinsic.len(), target_count * 8 * walk.reads.len());
    assert_eq!(descriptor_read_groups.len(), walk.reads.len());
    for (index, group) in descriptor_read_groups.iter().enumerate() {
        assert_eq!(group.first, ObservationId(target_count + index * 8));
    }
    for (descriptor, emitted) in walk
        .reads
        .iter()
        .zip(effects[target_count..].as_chunks::<8>().0)
    {
        for (index, effect) in emitted.iter().enumerate() {
            assert_eq!(effect.value, descriptor.bytes[index]);
            assert_eq!(
                effect.location,
                ObservationLocation::Data(descriptor.physical_address + index as u64)
            );
        }
    }
    let mut sources = BTreeMap::new();
    let mut coherence = Vec::new();
    let mut reads_from = Vec::new();
    for target in 0..effects.len() {
        let event = effects[target];
        if event.location == ObservationLocation::NonMemory {
            continue;
        }
        let source = *sources.entry(event.location).or_insert_with(|| {
            let id = ObservationId(effects.len());
            effects.push(ObservationEvent {
                point: None,
                kind: ObservationKind::ExplicitWrite,
                single_copy_atomic: None,
                ..event
            });
            coherence.push(id);
            id
        });
        reads_from.push(ObservationEdge::new(source, ObservationId(target)));
    }
    let projection = TranslationProjection {
        intrinsic: &intrinsic,
        descriptor_read_groups: &descriptor_read_groups,
        invalidation_order: &[],
        low_order_aliases: &[],
        same_translation_context: &[],
        instruction_fetch_barriers: &[],
        ets2: false,
        ets3: false,
        break_before_make: None,
    };
    let graph = ObservationCandidate {
        events: &effects,
        coherence: &coherence,
        reads_from: &reads_from,
        atomic_pairs: &[],
        hardware_required: &[],
    }
    .analyze_translated(&projection, None, &limits)
    .unwrap();
    assert!(graph.violation().is_none());
    assert_eq!(
        graph
            .edges()
            .filter(|edge| edge.cause == ObservationCause::TranslationIntrinsic)
            .count(),
        intrinsic.len()
    );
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
    let [l0, l1, l2, l3] = TABLES;
    let level = Stage1AccessLevel::El1 { pan: false };
    let mode = std::env::args().nth(1);
    let endian = if mode.as_deref() == Some("--big") {
        MemoryEndian::Big
    } else {
        MemoryEndian::Little
    };
    let mut env = environment(level, endian, true);
    for (va, physical, reads, result) in [
        (
            0x100128,
            Some(PAGE + 0x128),
            vec![l0, l1, l2, l3 + 0x800],
            0x101,
        ),
        (0x200128, Some(BLOCK_2 + 0x128), vec![l0, l1, l2 + 8], 0x202),
        (0x80000128, Some(BLOCK_1 + 0x128), vec![l0, l1 + 16], 0x303),
        (0x101128, None, vec![l0, l1, l2, l3 + 0x808], FAULT | 0x0b),
        (0x102128, None, vec![l0, l1, l2, l3 + 0x810], FAULT | 0x07),
        (0x103128, None, vec![l0, l1, l2, l3 + 0x818], FAULT | 0x07),
        (0x400128, None, vec![l0, l1, l2 + 16], FAULT | 0x06),
        (0xc0000128, None, vec![l0, l1 + 24], FAULT | 0x05),
        (0x8000000128, None, vec![l0 + 8], FAULT | 0x04),
        (0x1000000100128, None, vec![], FAULT | 0x04),
        (0x104128, None, vec![l0, l1, l2, l3 + 0x820], FAULT | 0x03),
        (0x600128, None, vec![l0, l1, l2 + 24], FAULT | 0x02),
        (
            0x105128,
            Some(PAGE + 0x128),
            vec![l0, l1, l2, l3 + 0x828],
            0x101,
        ),
    ] {
        let actual = observe(&decode, &mut env, va, physical, &reads);
        assert_eq!(actual, result);
        println!("{actual:016x}");
    }

    // A changed physical leaf is visible to the next cold walk.
    let new_descriptor = BLOCK_2 | 0xf0f;
    write(&mut env, l3 + 0x800, table_bytes(new_descriptor, endian));
    let execution = execute(&decode, &mut env, 0x100128);
    let walk = &execution.outcome.arm64_translation_attempts[0].walk;
    assert_eq!(walk.access, Stage1Access::Read(level));
    assert_eq!(walk.reads.last().unwrap().descriptor, new_descriptor);
    assert_eq!(
        walk.reads.last().unwrap().bytes,
        table_bytes(new_descriptor, endian)
    );
    let translation = walk.outcome.unwrap();
    assert!(translation.non_global);
    assert_eq!(translation.attr_index, 3);
    assert_eq!(translation.physical_address, BLOCK_2 + 0x128);
    assert_eq!(
        observe(
            &decode,
            &mut env,
            0x100128,
            Some(BLOCK_2 + 0x128),
            &[l0, l1, l2, l3 + 0x800]
        ),
        0x202
    );

    let mut big = environment(level, MemoryEndian::Big, true);
    assert_eq!(
        observe(
            &decode,
            &mut big,
            0x100128,
            Some(PAGE + 0x128),
            &[l0, l1, l2, l3 + 0x800]
        ),
        0x101
    );
    let execution = execute(&decode, &mut big, 0x100128);
    let descriptor = execution.outcome.arm64_translation_attempts[0].walk.reads[3];
    assert_eq!(descriptor.descriptor, PAGE | 0x703);
    assert_eq!(descriptor.bytes, descriptor.descriptor.to_be_bytes());
    let mut user = environment(Stage1AccessLevel::El0, MemoryEndian::Little, true);
    assert_eq!(
        observe(
            &decode,
            &mut user,
            0x100128,
            None,
            &[l0, l1, l2, l3 + 0x800]
        ),
        FAULT | 0x0f
    );
    assert_eq!(
        observe(
            &decode,
            &mut user,
            0x105128,
            Some(PAGE + 0x128),
            &[l0, l1, l2, l3 + 0x828]
        ),
        0x101
    );
    write(&mut user, l0, (TABLES[1] | (1 << 61) | 3).to_le_bytes());
    assert_eq!(
        observe(
            &decode,
            &mut user,
            0x105128,
            None,
            &[l0, l1, l2, l3 + 0x828]
        ),
        FAULT | 0x0f
    );
    let mut pan = environment(
        Stage1AccessLevel::El1 { pan: true },
        MemoryEndian::Little,
        true,
    );
    let blocked = observe(&decode, &mut pan, 0x105128, None, &[l0, l1, l2, l3 + 0x828]);
    assert_eq!(blocked, FAULT | 0x0f);
    write(&mut pan, l0, (TABLES[1] | (1 << 61) | 3).to_le_bytes());
    let allowed = observe(
        &decode,
        &mut pan,
        0x105128,
        Some(PAGE + 0x128),
        &[l0, l1, l2, l3 + 0x828],
    );
    assert_eq!(allowed, 0x101);
    if mode.as_deref() == Some("--pan") {
        println!("{blocked:016x}");
        println!("{allowed:016x}");
    }

    // The limit is reserved before attempting any descriptor reads.
    let access = execute(&decode, &mut env, 0x100128);
    let request = &access.outcome.arm64_translation_attempts[0].request;
    let mut bounded = ExecutionSession::new(
        &mut env,
        ExecutionConfig {
            max_events: 4,
            ..ExecutionConfig::STANDARD
        },
    );
    assert!(matches!(
        bounded.load_memory(&bv(0x100128), request),
        Err(ReferenceError::LimitExceeded {
            resource: ExecutionLimit::Events,
            limit: 4
        })
    ));
    assert!(bounded.finish().arm64_translation_attempts.is_empty());

    // A missing physical cell is an adapter boundary with the real prefix.
    write(&mut env, l0, table_bytes(0x30003, endian));
    let unavailable = execute(&decode, &mut env, 0x100128);
    assert!(unavailable.completion.is_err());
    let walk = &unavailable.outcome.arm64_translation_attempts[0].walk;
    assert_eq!(walk.reads.len(), 1);
    assert_eq!(walk.reads[0].descriptor, 0x30003);
    assert_eq!(
        walk.outcome,
        Err(Stage1WalkError::DescriptorUnavailable {
            level: 1,
            physical_address: 0x30000
        })
    );
}
