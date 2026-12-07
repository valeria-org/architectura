//! Execute A64 LDTR/STTR through the checked lift and Normal memory adapter.
use architectura::arm64::decode::{sem_index, Farm64Decoder};
use architectura::arm64::unprivileged::{AccessControls, DirectPermissions, ExceptionLevel};
use architectura::arm64::{
    self, regmap, CpaLevel, CpaPolicy, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::aarch64_guest::{MemoryPolicy, State};
use architectura::reference::aarch64_memory::{
    NormalAccessMapping, UnprivilegedAccess, UnprivilegedMemoryPolicy,
};
use architectura::reference::{
    BitVector, ConcreteEnvironment, EnvironmentError, ExecutionEvent, ReferenceCompletion,
    ReferenceEmitter, ReferenceEmitterConfig, ReferenceTraceEvent, RegisterEnvironment,
};
use architectura_core::{
    AddrSpace, BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, FaultClass,
    FaultKind, FaultTrigger, InsnView, LiftCtx, MemoryEndian, MemoryOrdering,
    MemoryPrivilegePolicy, NoDecodeState, NoState, ResourceLimits,
};
use std::io::{self, Write};

const BACKING: u64 = 0x4000;
const BLOCK: u64 = 0x200000;
const VALUE: u64 = 0x8877665544332280;
const SENTINEL: u64 = 0x9999;
const STORE: u64 = 0xfedcba9876543210;
const LEVELS: [ExceptionLevel; 4] = [
    ExceptionLevel::El0,
    ExceptionLevel::El1,
    ExceptionLevel::El2,
    ExceptionLevel::El3,
];

fn bv(v: u64, bits: u16) -> BitVector {
    BitVector::from_u64(v, bits).unwrap()
}

fn direct(access: UnprivilegedAccess, pan: bool, serves_el0: bool) -> NormalAccessMapping {
    let ap = (access.logical_address / BLOCK - 1) as u8;
    assert!(ap < 4);
    NormalAccessMapping {
        backing_address: BACKING,
        stage1: DirectPermissions {
            ap,
            pan,
            serves_el0,
            ..DirectPermissions::default()
        }
        .data(),
    }
}

fn permit(access: UnprivilegedAccess) -> Result<NormalAccessMapping, EnvironmentError> {
    Ok(direct(access, false, true))
}

fn with_pan(access: UnprivilegedAccess) -> Result<NormalAccessMapping, EnvironmentError> {
    Ok(direct(access, true, true))
}

fn without_el0(access: UnprivilegedAccess) -> Result<NormalAccessMapping, EnvironmentError> {
    Ok(direct(access, false, false))
}

fn abort(access: UnprivilegedAccess) -> Result<NormalAccessMapping, EnvironmentError> {
    Err(EnvironmentError::architectural_memory_fault(
        FaultKind::new("probe.translation", FaultTrigger::Page, FaultClass::Fault),
        access.kind,
        1,
    ))
}

fn unconditional(_: UnprivilegedAccess) -> Result<NormalAccessMapping, EnvironmentError> {
    Ok(NormalAccessMapping {
        backing_address: BACKING,
        stage1: DirectPermissions {
            ap: 1,
            serves_el0: true,
            ..DirectPermissions::default()
        }
        .data(),
    })
}

fn no_translation(_: UnprivilegedAccess) -> Result<NormalAccessMapping, EnvironmentError> {
    panic!("a preceding alignment fault should suppress translation")
}

#[allow(clippy::too_many_arguments)]
fn observe(
    decode: &DecodeContext<NoDecodeState>,
    out: &mut impl Write,
    mode: usize,
    ap: i64,
    word: u32,
    base: u64,
    policy: UnprivilegedMemoryPolicy,
    cpa: CpaPolicy,
    sp_align: bool,
    endian: MemoryEndian,
) -> io::Result<()> {
    let mut state = State::default();
    state.cpa = Some(cpa);
    let mut env = ConcreteEnvironment::new()
        .with_arm64_services(state)
        .with_arm64_unprivileged_memory(policy)
        .with_arm64_memory(MemoryPolicy {
            endian,
            enforce_sp_alignment: sp_align,
            enforce_zt_alignment: false,
            address_mask: u64::MAX,
            mops: None,
        })
        .unwrap();
    let load = word >> 22 & 3 != 0;
    let base_reg = regmap::gpr(word >> 5 & 31, 64);
    let x0 = regmap::gpr(0, 64);
    let initial = if load { SENTINEL } else { STORE };
    env.set_register(base_reg, bv(base, 64)).unwrap();
    env.set_register(x0, bv(initial, 64)).unwrap();
    env.set_register(regmap::gpr(0, 32), bv(initial & u64::from(u32::MAX), 32))
        .unwrap();
    env.initialize_memory_bytes(AddrSpace::Data, &bv(BACKING, 64), &VALUE.to_le_bytes())
        .unwrap();

    let insn = Farm64Decoder
        .decode(&word.to_le_bytes(), 0x1000, decode)
        .unwrap()
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(insn.instruction()).unwrap().get())];
    let mut emitter = ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
    let lifted = arm64::lift_checked(
        &mut LiftCtx {
            emitter: &mut emitter,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: arm64::profile_of(A64).unwrap(),
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        },
        &insn,
        entry,
    );
    let report = emitter.finish_vm(lifted);
    let fault = match report
        .completion
        .unwrap_or_else(|error| panic!("{word:08x}: {error:?}"))
    {
        ReferenceCompletion::Control(_) => "-",
        ReferenceCompletion::ArchitecturalExit(exit) => {
            assert!(report.outcome.state_delta.registers.is_empty());
            assert!(report.outcome.state_delta.memory.is_empty());
            exit.kind.name
        }
        other => panic!("{word:08x}: {other:?}"),
    };
    let mut prepared = None;
    let mut admitted = false;
    let mut tagchecked = None;
    for event in &report.outcome.events {
        let (address, request) = match event {
            ExecutionEvent::Opaque {
                descriptor,
                arguments,
                outputs,
                ..
            } if descriptor.identity.name == "aarch64.memory.unprivileged.address" => {
                assert_eq!(arguments[0].low_u64(), base);
                tagchecked = Some(arguments[2].is_zero());
                prepared = outputs.first().map(BitVector::low_u64);
                continue;
            }
            ExecutionEvent::MemoryLoad {
                address, request, ..
            } => (address, request),
            ExecutionEvent::MemoryStore(delta) => (&delta.address, &delta.request),
            _ => continue,
        };
        assert_eq!(Some(address.low_u64()), prepared);
        assert_eq!(request.ordering, MemoryOrdering::Unordered);
        assert_eq!(request.privilege, MemoryPrivilegePolicy::Unprivileged);
        assert_eq!(request.endian, endian);
        admitted = true;
    }
    for event in report.trace {
        if let ReferenceTraceEvent::MemoryFault {
            address, request, ..
        } = event
        {
            assert_eq!(Some(address.low_u64()), prepared);
            assert_eq!(request.privilege, MemoryPrivilegePolicy::Unprivileged);
            assert_eq!(request.endian, endian);
        }
    }
    assert_eq!(env.read_register(base_reg).unwrap().low_u64(), base);
    let reg = env.read_register(x0).unwrap().low_u64();
    let bytes = std::array::from_fn(|i| {
        env.memory_byte(AddrSpace::Data, &bv(BACKING + i as u64, 64))
            .unwrap()
    });
    writeln!(
        out,
        "lift,{mode},{ap},{word:08x},{base:016x},{},{fault},{:016x},{reg:016x},{:016x},{},{},{}",
        policy.access.access_el() as u8,
        prepared.unwrap_or(0),
        u64::from_le_bytes(bytes),
        u8::from(admitted),
        u8::from(tagchecked.unwrap()),
        u8::from(endian == MemoryEndian::Big)
    )
}

fn plans(out: &mut impl Write) -> io::Result<()> {
    for current_el in LEVELS {
        for state in 0..8u8 {
            let access = AccessControls {
                current_el,
                uao: state & 1 != 0,
                virtual_el2_permissions: state & 2 != 0,
                el0_is_host: state & 4 != 0,
            }
            .access_el();
            for ap in 0..4 {
                for ap_table in 0..4 {
                    for flags in 0..16u8 {
                        let perms = DirectPermissions {
                            ap,
                            ap_table,
                            serves_el0: flags & 1 != 0,
                            dirty_modifier: flags & 2 != 0,
                            pan: flags & 4 != 0,
                            enhanced_pan_execute: flags & 8 != 0,
                        }
                        .data();
                        writeln!(
                            out,
                            "plan,{},{state},{ap},{ap_table},{flags},{},{},{}",
                            current_el as u8,
                            access as u8,
                            u8::from(perms.allows(access, false)),
                            u8::from(perms.allows(access, true))
                        )?;
                    }
                }
            }
        }
    }
    Ok(())
}

const FORMS: [u32; 13] = [
    0x38400820, 0x78400820, 0xb8400820, 0xf8400820, 0x38800820, 0x38c00820, 0x78800820, 0x78c00820,
    0xb8800820, 0x38000820, 0x78000820, 0xb8000820, 0xf8000820,
];
fn with_offset(word: u32, offset: i64, sp: bool) -> u32 {
    (word & !(31 << 5)) | (if sp { 31 } else { 1 } << 5) | ((offset as u32 & 511) << 12)
}

fn main() -> io::Result<()> {
    let features = EnabledFeatures::try_from_iter(
        (0..ARM64_MANIFEST.extensions.len()).map(|n| DecodeFeature(n as u16)),
        &ResourceLimits::STANDARD,
    )
    .unwrap();
    let decode = DecodeContext::for_manifest(
        &ARM64_MANIFEST,
        A64,
        features,
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .unwrap();
    let mut out = io::BufWriter::new(io::stdout().lock());
    plans(&mut out)?;
    let le = MemoryEndian::Little;
    for mode in 0..8 {
        let policy = UnprivilegedMemoryPolicy {
            access: AccessControls {
                current_el: if mode >= 5 {
                    ExceptionLevel::El2
                } else {
                    ExceptionLevel::El1
                },
                uao: matches!(mode, 1 | 3 | 7),
                virtual_el2_permissions: mode == 4,
                el0_is_host: mode >= 6,
            },
            el0_cpa: CpaPolicy::default(),
            enforce_data_alignment: false,
            translate: match mode {
                2 | 3 => with_pan,
                5 => without_el0,
                _ => permit,
            },
        };
        for ap in 0..=4 {
            let sp = ap == 4;
            let base = if sp {
                2 * BLOCK + 1
            } else {
                (ap as u64 + 1) * BLOCK + 8
            };
            for word in [0xf8400820, 0xf8000820] {
                observe(
                    &decode,
                    &mut out,
                    mode,
                    ap,
                    with_offset(word, if sp { -1 } else { -8 }, sp),
                    base,
                    policy,
                    CpaPolicy::default(),
                    true,
                    le,
                )?;
            }
        }
    }
    for mode in 8..=9 {
        for flags in 0..4 {
            let cpa = CpaPolicy::from_sctlr2(CpaLevel::Cpa2, (flags as u64) << 9, false, false);
            let policy = UnprivilegedMemoryPolicy {
                access: AccessControls {
                    current_el: ExceptionLevel::El1,
                    uao: mode == 9,
                    ..AccessControls::default()
                },
                el0_cpa: CpaPolicy::from_sctlr2(CpaLevel::Cpa2, (flags as u64) << 9, true, false),
                enforce_data_alignment: false,
                translate: abort,
            };
            for word in [0xf8400820, 0xf8000820] {
                observe(
                    &decode,
                    &mut out,
                    mode,
                    flags,
                    with_offset(word, 8, false),
                    0x20ff_ffff_ffff_fff8,
                    policy,
                    cpa,
                    true,
                    le,
                )?;
            }
        }
    }
    let policy = UnprivilegedMemoryPolicy {
        access: AccessControls {
            current_el: ExceptionLevel::El1,
            ..AccessControls::default()
        },
        el0_cpa: CpaPolicy::default(),
        enforce_data_alignment: false,
        translate: unconditional,
    };
    for word in FORMS {
        for offset in -256..=255 {
            for endian in [le, MemoryEndian::Big] {
                observe(
                    &decode,
                    &mut out,
                    10,
                    offset,
                    with_offset(word, offset, false),
                    0x8000,
                    policy,
                    CpaPolicy::default(),
                    false,
                    endian,
                )?;
            }
        }
    }
    for word in [0xf8400820, 0xf8000820] {
        let policy = UnprivilegedMemoryPolicy {
            enforce_data_alignment: true,
            translate: no_translation,
            ..policy
        };
        observe(
            &decode,
            &mut out,
            11,
            0,
            word,
            0x8001,
            policy,
            CpaPolicy::default(),
            false,
            le,
        )?;
    }
    let policy = UnprivilegedMemoryPolicy {
        translate: permit,
        ..policy
    };
    for ap in [0, 1] {
        for word in [0xf8400820, 0xf8000820] {
            observe(
                &decode,
                &mut out,
                12,
                ap,
                word | 31,
                (ap as u64 + 1) * BLOCK,
                policy,
                CpaPolicy::default(),
                false,
                le,
            )?;
        }
    }
    out.flush()
}
