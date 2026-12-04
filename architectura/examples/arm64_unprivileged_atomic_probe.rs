//! Execute A64 FEAT_LSUI atomics through the checked lift.
use architectura::arm64::decode::{sem_index, Farm64Decoder};
use architectura::arm64::guest::{Bindings, FEATURE_NAMES};
use architectura::arm64::pair_memory::{PairMemoryPolicy, ScaGranule};
use architectura::arm64::unprivileged::{AccessControls, DataPermissions, ExceptionLevel};
use architectura::arm64::{self, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS};
use architectura::reference::aarch64_guest::MemoryPolicy;
use architectura::reference::aarch64_memory::{
    NormalAccessMapping, UnprivilegedAccess, UnprivilegedMemoryPolicy,
};
use architectura::reference::{
    AtomicMemoryOperation, BitVector, ConcreteEnvironment, EnvironmentError, ExecutionEvent,
    ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig, ReferenceTraceEvent,
    RegisterEnvironment,
};
use architectura_core::{
    AddrSpace, Atomicity, BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures,
    InsnView, LiftCtx, MemoryEndian, MemoryPrivilegePolicy, NoDecodeState, NoState, ResourceLimits,
};
use std::cell::Cell;
use std::io::{self, Write};
use std::num::NonZeroU64;

const BASE: u64 = 0x11000;
const REMAP: u64 = 0x80000;
const INITIAL: [u8; 16] = [
    0xf5, 0x00, 0xed, 0xfe, 0x00, 0x00, 0x80, 0x80, 0x67, 0xab, 0xff, 0x51, 0x7f, 0xc0, 0x11, 0x91,
];
const SOURCE: u64 = 0xfedc_ba98_7654_3210;
const HIGH_SOURCE: u64 = 0x1234_5678_aabb_ccdd;
const INITIAL_RESULT: u64 = 0xbdec_037c_4000_0004;
thread_local! { static ACCESS: Cell<Option<UnprivilegedAccess>> = const { Cell::new(None) }; }

fn mapping(access: UnprivilegedAccess, permissions: DataPermissions) -> NormalAccessMapping {
    ACCESS.with(|record| assert!(record.replace(Some(access)).is_none()));
    NormalAccessMapping {
        backing_address: access.logical_address ^ REMAP,
        stage1: permissions,
    }
}

fn permit(access: UnprivilegedAccess) -> Result<NormalAccessMapping, EnvironmentError> {
    Ok(mapping(
        access,
        DataPermissions {
            privileged_read: true,
            privileged_write: true,
            unprivileged_read: true,
            unprivileged_write: true,
        },
    ))
}

fn deny_read(access: UnprivilegedAccess) -> Result<NormalAccessMapping, EnvironmentError> {
    Ok(mapping(
        access,
        DataPermissions {
            privileged_read: true,
            privileged_write: true,
            unprivileged_read: false,
            unprivileged_write: true,
        },
    ))
}

fn deny_write(access: UnprivilegedAccess) -> Result<NormalAccessMapping, EnvironmentError> {
    Ok(mapping(
        access,
        DataPermissions {
            privileged_read: true,
            privileged_write: true,
            unprivileged_read: true,
            unprivileged_write: false,
        },
    ))
}

fn bv(v: u64, bits: u16) -> BitVector {
    BitVector::from_u64(v, bits).unwrap()
}

fn set_reg(env: &mut ConcreteEnvironment, reg: u32, value: u64) {
    if reg != 31 {
        env.set_register(regmap::gpr(reg, 64), bv(value, 64))
            .unwrap();
        env.set_register(regmap::gpr(reg, 32), bv(value & 0xffff_ffff, 32))
            .unwrap();
    }
}

fn number(bytes: &[u8], big: bool) -> u64 {
    if big {
        bytes.iter().fold(0, |v, byte| (v << 8) | u64::from(*byte))
    } else {
        bytes
            .iter()
            .rev()
            .fold(0, |v, byte| (v << 8) | u64::from(*byte))
    }
}

#[derive(Clone, Copy)]
struct Case {
    word: u32,
    offset: u64,
    granule: u64,
    flags: u8,
    permissions: u8,
}

fn observe(
    decode: &DecodeContext<NoDecodeState>,
    out: &mut impl Write,
    case: Case,
) -> io::Result<()> {
    let Case {
        word,
        offset,
        granule,
        flags,
        permissions,
    } = case;
    let big = flags & 1 != 0;
    let matched = flags & 2 != 0;
    let rewrite = flags & 4 != 0;
    let enabled = flags & 8 == 0;
    let privileged = flags & 16 != 0;
    let endian = if big {
        MemoryEndian::Big
    } else {
        MemoryEndian::Little
    };
    let feature = FEATURE_NAMES.iter().position(|&n| n == "LSUI").unwrap();
    let mut env = ConcreteEnvironment::new()
        .with_arm64_bindings(
            Bindings::configured(128, 128, u64::from(enabled) << feature, 0, None).unwrap(),
        )
        .with_arm64_pair_memory(PairMemoryPolicy {
            granule: match granule {
                0 => ScaGranule::NoLse2,
                1 => ScaGranule::Unbounded,
                bytes => ScaGranule::Bytes(NonZeroU64::new(bytes).unwrap()),
            },
            ..PairMemoryPolicy::default()
        })
        .with_arm64_failed_cas_writeback(rewrite)
        .with_arm64_unprivileged_memory(UnprivilegedMemoryPolicy {
            access: AccessControls {
                current_el: ExceptionLevel::El1,
                uao: privileged,
                ..AccessControls::default()
            },
            el0_cpa: Default::default(),
            enforce_data_alignment: flags & 32 != 0,
            translate: match permissions {
                0 => permit,
                1 => deny_read,
                _ => deny_write,
            },
        })
        .with_arm64_memory(MemoryPolicy {
            endian,
            address_mask: u64::MAX,
            enforce_sp_alignment: true,
            enforce_zt_alignment: false,
            mops: None,
        })
        .unwrap();
    let comparison = matches!(word >> 24, 0x49 | 0xc9);
    let pair = comparison && word >> 31 == 0;
    let bits = if pair {
        128
    } else if comparison || word >> 30 & 1 != 0 {
        64
    } else {
        32
    };
    let width = usize::from(bits / 8);
    let rs = word >> 16 & 31;
    let rt = word & 31;
    let rn = word >> 5 & 31;
    let target = BASE + offset;
    let expected_low = if matched {
        number(&INITIAL[..8], big)
    } else {
        INITIAL_RESULT
    };
    if comparison {
        set_reg(&mut env, rs, expected_low);
        if pair {
            set_reg(&mut env, rs + 1, number(&INITIAL[8..], big));
            set_reg(&mut env, rt + 1, HIGH_SOURCE);
        }
        set_reg(&mut env, rt, SOURCE);
    } else {
        set_reg(&mut env, rt, INITIAL_RESULT);
        set_reg(&mut env, rs, SOURCE);
    }
    if rn == 31 {
        env.set_register(regmap::REG_SP, bv(target, 64)).unwrap();
    } else {
        set_reg(&mut env, rn, target);
    }
    let backing = bv(target ^ REMAP, 64);
    env.initialize_memory_bytes(AddrSpace::Data, &backing, &INITIAL[..width])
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
        .unwrap_or_else(|e| panic!("{word:08x}: {e:?}"))
    {
        ReferenceCompletion::Control(_) => "-",
        ReferenceCompletion::ArchitecturalExit(exit) => {
            assert!(report.outcome.state_delta.registers.is_empty());
            assert!(report.outcome.state_delta.memory.is_empty());
            exit.kind.name
        }
        other => panic!("{word:08x}: {other:?}"),
    };
    let mut ordering = "-".to_owned();
    let mut fail_ordering = "-".to_owned();
    let mut writes = 0;
    for event in &report.outcome.events {
        match event {
            ExecutionEvent::MemoryAtomic {
                address,
                request,
                descriptor,
                operation,
                write,
                ..
            } => {
                assert_eq!(ordering, "-");
                assert_eq!(address.low_u64(), target);
                assert_eq!(request.privilege, MemoryPrivilegePolicy::Unprivileged);
                assert_eq!(request.endian, endian);
                assert_eq!(request.data_width_bits, bits);
                assert!(matches!(request.atomicity, Atomicity::Atomic(_)));
                assert_eq!(
                    comparison,
                    matches!(operation, AtomicMemoryOperation::CompareExchange { .. })
                );
                ordering = format!("{:?}", request.ordering);
                fail_ordering = format!("{:?}", descriptor.compare_exchange_failure_ordering);
                writes = u8::from(write.is_some());
            }
            ExecutionEvent::MemoryLoad { .. } | ExecutionEvent::MemoryStore(_) => {
                panic!("{word:08x}: compound access was decomposed");
            }
            _ => {}
        }
    }
    for event in report.trace {
        if let ReferenceTraceEvent::MemoryFault {
            address, request, ..
        } = event
        {
            assert_eq!(address.low_u64(), target);
            assert_eq!(request.privilege, MemoryPrivilegePolicy::Unprivileged);
            assert!(matches!(request.atomicity, Atomicity::Atomic(_)));
        }
    }
    let access_el = ACCESS.with(|record| record.take()).map_or(-1, |access| {
        assert_eq!(access.width, bits);
        assert_eq!(access.logical_address, target);
        assert_eq!(
            access.kind,
            architectura::reference::MemoryAccessKind::Store
        );
        access.access_el as i8
    });
    let read = |env: &mut ConcreteEnvironment, r| {
        if r == 31 {
            0
        } else {
            env.read_register(regmap::gpr(r, 64)).unwrap().low_u64()
        }
    };
    let result = read(&mut env, if comparison { rs } else { rt });
    let high = if pair { read(&mut env, rs + 1) } else { 0 };
    let bytes: String = (0..width)
        .map(|i| {
            format!(
                "{:02x}",
                env.memory_byte(AddrSpace::Data, &bv((target ^ REMAP) + i as u64, 64))
                    .unwrap()
            )
        })
        .collect();
    writeln!(out, "{word:08x},{offset},{granule},{flags},{permissions},{access_el},{fault},{ordering},{fail_ordering},{writes},{result:016x},{high:016x},{bytes}")
}

fn main() -> io::Result<()> {
    let features = EnabledFeatures::try_from_iter(
        (0..ARM64_MANIFEST.extensions.len()).map(|index| DecodeFeature(index as u16)),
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
    let mut words = Vec::new();
    for width in 0..2 {
        for operation in [0, 1, 3, 8] {
            for order in 0..4 {
                words.push(0x1920_0443 | width << 30 | operation << 12 | order << 22);
            }
        }
    }
    for order in 0..4 {
        let ar = (order & 2) << 21 | (order & 1) << 15;
        words.push(0xc981_7c43 | ar);
        words.push(0x4980_7c44 | ar);
    }
    let mut out = io::BufWriter::new(io::stdout().lock());
    for word in words {
        for flags in 0..8 {
            for (granule, offsets) in [(0, 0..16), (16, 0..16), (32, 0..32), (1, 0..16)] {
                for offset in offsets {
                    observe(
                        &decode,
                        &mut out,
                        Case {
                            word,
                            offset,
                            granule,
                            flags,
                            permissions: 0,
                        },
                    )?;
                }
            }
            for (permissions, control) in [(0, 8), (1, 0), (1, 16), (2, 0), (2, 16), (0, 32)] {
                observe(
                    &decode,
                    &mut out,
                    Case {
                        word,
                        offset: u64::from(control == 32),
                        granule: 16,
                        flags: flags | control,
                        permissions,
                    },
                )?;
            }
            for (word, offset) in [
                ((word & !(31 << 5)) | 31 << 5, 1),
                ((word & !(31 << 5)) | 31 << 5, 0),
            ] {
                observe(
                    &decode,
                    &mut out,
                    Case {
                        word,
                        offset,
                        granule: 16,
                        flags,
                        permissions: 0,
                    },
                )?;
            }
            if word >> 24 == 0xc9 {
                observe(
                    &decode,
                    &mut out,
                    Case {
                        word: word | 31 << 16,
                        offset: 0,
                        granule: 0,
                        flags,
                        permissions: 0,
                    },
                )?;
            } else if word >> 24 == 0x49 {
                observe(
                    &decode,
                    &mut out,
                    Case {
                        word: word | 30 << 16,
                        offset: 0,
                        granule: 0,
                        flags,
                        permissions: 0,
                    },
                )?;
            } else {
                observe(
                    &decode,
                    &mut out,
                    Case {
                        word: word | 31,
                        offset: 0,
                        granule: 0,
                        flags,
                        permissions: 0,
                    },
                )?;
            }
        }
    }
    Ok(())
}
