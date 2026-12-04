//! Execute A64 FEAT_LSUI exclusives and observe the reservation lifecycle.
use architectura::arm64::decode::{sem_index, Farm64Decoder};
use architectura::arm64::guest::{Bindings, FEATURE_NAMES};
use architectura::arm64::pair_memory::{PairMemoryPolicy, ScaGranule};
use architectura::arm64::unprivileged::{AccessControls, DataPermissions, ExceptionLevel};
use architectura::arm64::{self, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS};
use architectura::reference::aarch64_guest::MemoryPolicy;
use architectura::reference::aarch64_memory::{
    ExclusiveAddressMatch, ExclusiveMemoryPolicy, NormalAccessMapping, UnprivilegedAccess,
    UnprivilegedMemoryPolicy,
};
use architectura::reference::{
    BitVector, ChoiceEnvironment, ConcreteEnvironment, EnvironmentError, ExclusiveStoreEffect,
    ExecutionEvent, FloatingPointEnvironment, FloatingPointRequest, MemoryEnvironment,
    OpaqueEnvironment, OpaqueInvocation, OpaqueResult, ReferenceCompletion, ReferenceEmitter,
    ReferenceEmitterConfig, RegisterEnvironment,
};
use architectura_core::{
    AddrSpace, BinaryMode, ChoiceContext, ChoiceSpec, DecodeContext, DecodeFeature, Decoder,
    EnabledFeatures, FaultClass, FaultKind, FaultTrigger, InsnView, LiftCtx, MemoryAccessRequest,
    MemoryEndian, MemoryOrdering, MemoryPrivilegePolicy, NoDecodeState, NoState, RegisterDesc,
    RegisterWritePolicy, ReservationAction, ReservationId, ResourceLimits,
};
use std::io::{self, Write};
use std::num::NonZeroU64;

const BASE: u64 = 0x11000;
const ALIAS: u64 = 0x12000;
const READ_ONLY: u64 = 0x13000;
const UNMAPPED: u64 = 0x14000;
const BACKING: u64 = 0x80000;
const DATA: u64 = 0xfedc_ba98_7654_3210;
const INITIAL: [u8; 16] = *b"12345678abcdefgh";
const SENTINEL: u64 = 0xfedc_a987_8000_0055;
const CLREX: u32 = 0xd503_3f5f;

fn bv(v: u64, bits: u16) -> BitVector {
    BitVector::from_u64(v, bits).unwrap()
}

fn map_access(access: UnprivilegedAccess) -> Result<NormalAccessMapping, EnvironmentError> {
    let page = access.logical_address & !0xfff;
    if page == UNMAPPED {
        return Err(EnvironmentError::architectural_memory_fault(
            FaultKind::new("probe.translation", FaultTrigger::Page, FaultClass::Fault),
            access.kind,
            1,
        ));
    }
    assert!(matches!(page, BASE | ALIAS | READ_ONLY), "{access:?}");
    Ok(NormalAccessMapping {
        backing_address: BACKING + access.logical_address % 4096,
        stage1: DataPermissions {
            privileged_read: true,
            privileged_write: true,
            unprivileged_read: true,
            unprivileged_write: page != READ_ONLY,
        },
    })
}

fn remap_access(access: UnprivilegedAccess) -> Result<NormalAccessMapping, EnvironmentError> {
    let mut mapping = map_access(access)?;
    mapping.backing_address += 0x1000;
    Ok(mapping)
}

struct Selected {
    env: ConcreteEnvironment,
    data_choice: u8,
    base_choice: u8,
}

impl RegisterEnvironment for Selected {
    fn read_register(&mut self, r: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        self.env.read_register(r)
    }

    fn write_register(
        &mut self,
        r: RegisterDesc,
        v: &BitVector,
        p: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.env.write_register(r, v, p)
    }
}

impl MemoryEnvironment for Selected {
    fn memory_endian(&self, r: &MemoryAccessRequest) -> MemoryEndian {
        self.env.memory_endian(r)
    }

    fn supports_unprivileged_exclusives(&self) -> bool {
        self.env.supports_unprivileged_exclusives()
    }

    fn load_unprivileged_exclusive(
        &mut self,
        a: &BitVector,
        r: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.env.load_unprivileged_exclusive(a, r)
    }

    fn store_unprivileged_exclusive(
        &mut self,
        a: &BitVector,
        v: &BitVector,
        r: &MemoryAccessRequest,
    ) -> Result<ExclusiveStoreEffect, EnvironmentError> {
        self.env.store_unprivileged_exclusive(a, v, r)
    }

    fn preflight_reservation_clear(&self, id: ReservationId) -> Result<(), EnvironmentError> {
        self.env.preflight_reservation_clear(id)
    }

    fn clear_reservation(&mut self, id: ReservationId) -> Result<(), EnvironmentError> {
        self.env.clear_reservation(id)
    }

    fn load_memory(
        &mut self,
        a: &BitVector,
        r: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.env.load_memory(a, r)
    }

    fn store_memory(
        &mut self,
        a: &BitVector,
        v: &BitVector,
        r: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.env.store_memory(a, v, r)
    }
}

impl ChoiceEnvironment for Selected {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        _: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        let value = match spec.request.correlation.map(|key| key.0) {
            Some(0x4136_3454_5844_4154) => u64::from(self.data_choice),
            Some(0x4136_3454_5842_4153) => u64::from(self.base_choice),
            None => BASE,
            key => panic!("unexpected choice {key:?}"),
        };
        Ok(bv(value, spec.request.bits))
    }
}

impl OpaqueEnvironment for Selected {
    fn opaque_effect_bound(
        &self,
        i: OpaqueInvocation<'_>,
    ) -> Result<Option<usize>, EnvironmentError> {
        self.env.opaque_effect_bound(i)
    }

    fn invoke_opaque_with_effects(
        &mut self,
        i: OpaqueInvocation<'_>,
    ) -> Result<OpaqueResult, EnvironmentError> {
        self.env.invoke_opaque_with_effects(i)
    }

    fn invoke_opaque(
        &mut self,
        i: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        self.env.invoke_opaque(i)
    }
}

impl FloatingPointEnvironment for Selected {
    fn evaluate_fp(&mut self, r: &FloatingPointRequest) -> Result<BitVector, EnvironmentError> {
        self.env.evaluate_fp(r)
    }
}

fn set_reg(env: &mut Selected, reg: u32, v: u64) {
    env.env
        .set_register(regmap::gpr(reg, 64), bv(v, 64))
        .unwrap();
    env.env
        .set_register(regmap::gpr(reg, 32), bv(v & u64::from(u32::MAX), 32))
        .unwrap();
}

fn read_reg(env: &mut Selected, reg: u32) -> u64 {
    if reg == 31 {
        0
    } else {
        env.read_register(regmap::gpr(reg, 64)).unwrap().low_u64()
    }
}

fn execute(
    env: &mut Selected,
    decode: &DecodeContext<NoDecodeState>,
    word: u32,
) -> (&'static str, usize, usize, usize) {
    let insn = Farm64Decoder
        .decode(&word.to_le_bytes(), 0x1000, decode)
        .unwrap()
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(insn.instruction()).unwrap().get())];
    let mut emitter = ReferenceEmitter::new(env, ReferenceEmitterConfig::default());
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
            assert!(report
                .outcome
                .state_delta
                .reservation_establishes
                .is_empty());
            assert!(report.outcome.state_delta.reservation_clears.is_empty());
            exit.kind.name
        }
        other => panic!("{word:08x}: {other:?}"),
    };
    for event in &report.outcome.events {
        match event {
            ExecutionEvent::MemoryLoadExclusive { mark, request, .. } => {
                assert!(word & (1 << 22) != 0);
                assert_eq!(
                    request.ordering,
                    if word & (1 << 15) != 0 {
                        MemoryOrdering::Acquire
                    } else {
                        MemoryOrdering::Relaxed
                    }
                );
                assert_eq!(request.privilege, MemoryPrivilegePolicy::Unprivileged);
                assert_eq!(
                    request.reservation,
                    ReservationAction::Establish(ReservationId(0))
                );
                assert_eq!(mark.width_bits, request.data_width_bits);
            }
            ExecutionEvent::MemoryStoreExclusive {
                request,
                descriptor,
                write,
                ..
            } => {
                assert_eq!(word & (1 << 22), 0);
                assert_eq!(
                    request.ordering,
                    if word & (1 << 15) != 0 {
                        MemoryOrdering::Release
                    } else {
                        MemoryOrdering::Relaxed
                    }
                );
                assert_eq!(request.privilege, MemoryPrivilegePolicy::Unprivileged);
                assert_eq!(
                    request.reservation,
                    ReservationAction::TestAndClear(ReservationId(0))
                );
                assert_eq!(
                    descriptor.false_status,
                    architectura_core::FalseStatusValue::Failure
                );
                assert_eq!(
                    write.is_some(),
                    report.outcome.state_delta.memory.len() == 1
                );
            }
            ExecutionEvent::MemoryStore(_) | ExecutionEvent::MemoryLoad { .. } => {
                panic!("{word:08x}: lost compound event")
            }
            _ => {}
        }
    }
    (
        fault,
        report.outcome.stats.reservation_establishes,
        report.outcome.stats.reservation_clears,
        report.outcome.stats.memory_writes,
    )
}

#[derive(Clone, Copy)]
struct Case {
    scenario: u8,
    mode: u8,
    flags: u8,
    granule: u16,
    size: u32,
    orders: u32,
    data_choice: u8,
    base_choice: u8,
}

fn observe(
    decode: &DecodeContext<NoDecodeState>,
    out: &mut impl Write,
    case: Case,
) -> io::Result<()> {
    let Case {
        scenario,
        mode,
        flags,
        granule,
        size,
        orders,
        data_choice,
        base_choice,
    } = case;
    let endian = if flags & 1 == 0 {
        MemoryEndian::Little
    } else {
        MemoryEndian::Big
    };
    let bit = FEATURE_NAMES.iter().position(|&n| n == "LSUI").unwrap();
    let mut core = ConcreteEnvironment::new()
        .with_arm64_bindings(
            Bindings::configured(128, 128, u64::from(scenario != 12) << bit, 0, None).unwrap(),
        )
        .with_arm64_pair_memory(PairMemoryPolicy {
            granule: if flags & 8 == 0 {
                ScaGranule::NoLse2
            } else {
                ScaGranule::Bytes(NonZeroU64::new(16).unwrap())
            },
            ..PairMemoryPolicy::default()
        })
        .with_arm64_unprivileged_memory(UnprivilegedMemoryPolicy {
            access: AccessControls {
                current_el: ExceptionLevel::El1,
                ..AccessControls::default()
            },
            el0_cpa: Default::default(),
            enforce_data_alignment: flags & 16 != 0,
            translate: map_access,
        })
        .with_arm64_memory(MemoryPolicy {
            endian,
            address_mask: u64::MAX,
            enforce_sp_alignment: true,
            enforce_zt_alignment: false,
            mops: None,
        })
        .unwrap()
        .with_arm64_exclusive_memory(ExclusiveMemoryPolicy {
            address_match: [
                ExclusiveAddressMatch::VirtualAndPhysical,
                ExclusiveAddressMatch::ExactPhysical,
                ExclusiveAddressMatch::PhysicalGranule,
            ][usize::from(mode)],
            reservation_granule_bytes: granule,
            faults_before_reservation: flags & 2 != 0,
            invalidate_on_local_store: flags & 4 != 0,
        })
        .unwrap();
    for backing in [BACKING, BACKING + 0x1000] {
        core.initialize_memory_bytes(AddrSpace::Data, &bv(backing, 64), &INITIAL)
            .unwrap();
    }
    let mut env = Selected {
        env: core,
        data_choice,
        base_choice,
    };
    let ld_addr = match scenario {
        10 | 13 => BASE + 1,
        20 => READ_ONLY,
        _ => BASE,
    };
    let ld_base = if scenario == 13 { 31 } else { 2 };
    set_reg(&mut env, ld_base, ld_addr);
    set_reg(&mut env, 1, SENTINEL);
    let lw = 0x895f_7c00
        | size << 30
        | (orders & 1) << 15
        | ld_base << 5
        | if scenario == 19 { 31 } else { 1 };
    let (ld_fault, marks, _, _) = if matches!(scenario, 5 | 6) {
        ("-", 0, 0, 0)
    } else {
        execute(&mut env, decode, lw)
    };
    let old = read_reg(&mut env, 1);
    match scenario {
        1 => {
            assert_eq!(execute(&mut env, decode, CLREX), ("-", 0, 1, 0));
        }
        4 => {
            let request = MemoryAccessRequest::new(AddrSpace::Data, 64, 8, 8, endian);
            env.env
                .store_memory(&bv(BACKING, 64), &bv(u64::from(INITIAL[0]), 8), &request)
                .unwrap();
        }
        8 => env
            .env
            .notify_arm64_external_exclusive_write(BACKING + 16, 1),
        9 => {
            env.env
                .arm64_unprivileged_memory_policy_mut()
                .unwrap()
                .translate = remap_access
        }
        11 => {
            set_reg(&mut env, 2, UNMAPPED);
            assert_eq!(
                execute(&mut env, decode, lw),
                ("probe.translation", 0, 0, 0)
            );
        }
        _ => {}
    }
    let (rn, rs, rt, target, st_size) = match scenario {
        2 => (2, 6, 5, BASE + 8, size),
        3 => (2, 6, 5, ALIAS, size),
        5 | 7 | 20 => (2, 6, 5, READ_ONLY, size),
        6 | 10 => (2, 6, 5, BASE + 1, size),
        13 => (31, 6, 5, BASE + 1, size),
        14 => (2, 5, 5, BASE, size),
        15 => (2, 2, 5, BASE, size),
        16 => (2, 2, 2, BASE, size),
        17 => (2, 31, 31, BASE, size),
        18 => (2, 6, 5, BASE, size ^ 1),
        _ => (2, 6, 5, BASE, size),
    };
    set_reg(&mut env, 6, SENTINEL);
    set_reg(&mut env, 5, DATA);
    set_reg(&mut env, rn, target);
    let word = 0x8900_7c00 | st_size << 30 | (orders & 2) << 14 | rn << 5 | rs << 16 | rt;
    let (st_fault, _, clears, writes) = execute(&mut env, decode, word);
    let result = read_reg(&mut env, rs);
    let bytes = |env: &Selected| -> String {
        (0..16)
            .map(|i| {
                format!(
                    "{:02x}",
                    env.env
                        .memory_byte(AddrSpace::Data, &bv(BACKING + i, 64))
                        .unwrap()
                )
            })
            .collect()
    };
    let first_bytes = bytes(&env);
    env.env
        .arm64_unprivileged_memory_policy_mut()
        .unwrap()
        .translate = map_access;
    set_reg(&mut env, 2, ld_addr);
    set_reg(&mut env, 5, DATA);
    set_reg(&mut env, 6, SENTINEL);
    let retry_word = 0x8906_7c45 | size << 30 | (orders & 2) << 14;
    let (retry_fault, _, retry_clear, retry_write) = execute(&mut env, decode, retry_word);
    let retry_result = read_reg(&mut env, 6);
    let last_bytes = bytes(&env);
    writeln!(out, "{scenario},{mode},{flags},{granule},{size},{orders},{data_choice},{base_choice},{ld_fault},{marks},{old:016x},{st_fault},{clears},{writes},{result:016x},{first_bytes},{retry_fault},{retry_clear},{retry_write},{retry_result:016x},{last_bytes}")
}

fn main() -> io::Result<()> {
    assert!(ConcreteEnvironment::new()
        .with_arm64_exclusive_memory(ExclusiveMemoryPolicy {
            reservation_granule_bytes: 8,
            ..ExclusiveMemoryPolicy::default()
        })
        .is_err());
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
    let mut out = io::BufWriter::new(io::stdout().lock());
    for mode in 0..3 {
        for flags in 0..32 {
            for granule in [4, 16, 64, 256, 2048] {
                for size in 0..2 {
                    for orders in 0..4 {
                        for scenario in (0..14).chain(18..21) {
                            observe(
                                &decode,
                                &mut out,
                                Case {
                                    scenario,
                                    mode,
                                    flags,
                                    granule,
                                    size,
                                    orders,
                                    data_choice: 0,
                                    base_choice: 0,
                                },
                            )?;
                        }
                    }
                }
            }
        }
        for flags in [2, 3] {
            for size in 0..2 {
                for orders in 0..4 {
                    for scenario in 14..18 {
                        for data_choice in 0..3 {
                            for base_choice in 0..3 {
                                observe(
                                    &decode,
                                    &mut out,
                                    Case {
                                        scenario,
                                        mode,
                                        flags,
                                        granule: 16,
                                        size,
                                        orders,
                                        data_choice,
                                        base_choice,
                                    },
                                )?;
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
