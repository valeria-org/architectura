//! Execute A64 FEAT_LSUI pairs through checked lifting and guest memory.
use architectura::arm64::decode::{sem_index, Farm64Decoder};
use architectura::arm64::guest::{Bindings, FEATURE_NAMES};
use architectura::arm64::pair_memory::{PairMemoryPolicy, ScaGranule, GPR_PAIR, SIMD_PAIR};
use architectura::arm64::unprivileged::{AccessControls, DirectPermissions, ExceptionLevel};
use architectura::arm64::{self, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS};
use architectura::reference::aarch64_guest::MemoryPolicy;
use architectura::reference::aarch64_memory::{
    NormalAccessMapping, UnprivilegedAccess, UnprivilegedMemoryPolicy,
};
use architectura::reference::{
    BitVector, ChoiceEnvironment, ConcreteEnvironment, EnvironmentError, ExecutionEvent,
    FloatingPointEnvironment, FloatingPointRequest, MemoryEnvironment, MemoryStoreProgress,
    OpaqueEnvironment, OpaqueInvocation, OpaqueResult, ReferenceCompletion, ReferenceEmitter,
    ReferenceEmitterConfig, ReferenceTraceEvent, RegisterEnvironment,
};
use architectura_core::{
    AddrSpace, Atomicity, BinaryMode, ChoiceContext, ChoiceSpec, DecodeContext, DecodeFeature,
    Decoder, EnabledFeatures, FaultClass, FaultKind, FaultTrigger, InsnView, LiftCtx,
    MemoryAccessRequest, MemoryEndian, MemoryOrdering, MemoryPrivilegePolicy, NoDecodeState,
    NoState, RegisterDesc, RegisterWritePolicy, ResourceLimits,
};
use std::io::{self, Write};
use std::num::NonZeroU64;

const BASE: u64 = 0x11000;
const BOUNDARY: u64 = 0x12000;
const REMAP: u64 = 0x80000;
const FIRST: [u64; 2] = [0x0102_0304_0506_0708, 0x1112_1314_1516_1718];
const SECOND: [u64; 2] = [0x2122_2324_2526_2728, 0x3132_3334_3536_3738];
const UNKNOWN: u64 = 0x7788;
const FP_TRAP: FaultKind = FaultKind::new("probe.fp", FaultTrigger::Privileged, FaultClass::Trap);

fn bv(value: u64, bits: u16) -> BitVector {
    BitVector::from_u64(value, bits).unwrap()
}

fn mapping(access: UnprivilegedAccess, ap: u8) -> NormalAccessMapping {
    NormalAccessMapping {
        backing_address: access.logical_address ^ REMAP,
        stage1: DirectPermissions {
            ap,
            serves_el0: true,
            ..DirectPermissions::default()
        }
        .data(),
    }
}

fn permit(access: UnprivilegedAccess) -> Result<NormalAccessMapping, EnvironmentError> {
    assert_eq!(access.access_el, ExceptionLevel::El0);
    Ok(mapping(access, 1))
}

fn boundary(access: UnprivilegedAccess) -> Result<NormalAccessMapping, EnvironmentError> {
    let ap = if access.logical_address >= BOUNDARY {
        assert_eq!(access.access_el, ExceptionLevel::El0);
        0
    } else {
        assert!(access.logical_address + u64::from(access.width / 8) <= BOUNDARY);
        1
    };
    Ok(mapping(access, ap))
}

fn unmapped_upper(access: UnprivilegedAccess) -> Result<NormalAccessMapping, EnvironmentError> {
    if access.logical_address >= BOUNDARY {
        Err(EnvironmentError::architectural_memory_fault(
            FaultKind::new("probe.translation", FaultTrigger::Page, FaultClass::Fault),
            access.kind,
            1,
        ))
    } else {
        boundary(access)
    }
}

fn privileged(access: UnprivilegedAccess) -> Result<NormalAccessMapping, EnvironmentError> {
    assert_eq!(access.access_el, ExceptionLevel::El1);
    Ok(mapping(access, 0))
}

struct Selected {
    inner: ConcreteEnvironment,
    writeback: u64,
    duplicate: u64,
}

impl RegisterEnvironment for Selected {
    fn read_register(&mut self, r: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        self.inner.read_register(r)
    }
    fn write_register(
        &mut self,
        r: RegisterDesc,
        value: &BitVector,
        policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.inner.write_register(r, value, policy)
    }
}

impl MemoryEnvironment for Selected {
    fn memory_endian(&self, r: &MemoryAccessRequest) -> MemoryEndian {
        self.inner.memory_endian(r)
    }
    fn load_memory(
        &mut self,
        a: &BitVector,
        r: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.inner.load_memory(a, r)
    }
    fn store_memory(
        &mut self,
        a: &BitVector,
        v: &BitVector,
        r: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.inner.store_memory(a, v, r)
    }
    fn memory_store_progress_bound(
        &self,
        a: &BitVector,
        v: &BitVector,
        r: &MemoryAccessRequest,
    ) -> Result<Option<u16>, EnvironmentError> {
        self.inner.memory_store_progress_bound(a, v, r)
    }
    fn store_memory_progress(
        &mut self,
        a: &BitVector,
        v: &BitVector,
        r: &MemoryAccessRequest,
    ) -> Result<MemoryStoreProgress, EnvironmentError> {
        self.inner.store_memory_progress(a, v, r)
    }
    fn preflight_guest_atomicity(
        &self,
        p: architectura_core::GuestAtomicityPolicy,
    ) -> Result<(), EnvironmentError> {
        self.inner.preflight_guest_atomicity(p)
    }
}

impl OpaqueEnvironment for Selected {
    fn opaque_effect_bound(
        &self,
        i: OpaqueInvocation<'_>,
    ) -> Result<Option<usize>, EnvironmentError> {
        self.inner.opaque_effect_bound(i)
    }
    fn invoke_opaque_with_effects(
        &mut self,
        i: OpaqueInvocation<'_>,
    ) -> Result<OpaqueResult, EnvironmentError> {
        self.inner.invoke_opaque_with_effects(i)
    }
    fn invoke_opaque(
        &mut self,
        i: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        self.inner.invoke_opaque(i)
    }
}

impl FloatingPointEnvironment for Selected {
    fn evaluate_fp(&mut self, r: &FloatingPointRequest) -> Result<BitVector, EnvironmentError> {
        self.inner.evaluate_fp(r)
    }
}

impl ChoiceEnvironment for Selected {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        _: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        let value = match spec.request.correlation.map(|key| key.0) {
            Some(0x4136_3454_4c57_424b | 0x4136_3454_5357_424b) => self.writeback,
            Some(0x4136_3454_4c52_5432) => self.duplicate,
            Some(0x5356_455a_4552_4f55) => 1,
            None => UNKNOWN,
            key => panic!("unexpected choice {key:?}"),
        };
        Ok(bv(value, spec.request.bits))
    }
}

#[derive(Clone, Copy)]
struct Case {
    word: u32,
    base: u64,
    mode: u8,
    big: bool,
    writeback: u64,
    duplicate: u64,
}

fn observe(
    decode: &DecodeContext<NoDecodeState>,
    out: &mut impl Write,
    case: Case,
) -> io::Result<()> {
    let Case {
        word,
        base,
        mode,
        big,
        writeback,
        duplicate,
    } = case;
    let simd = word >> 26 & 1 != 0;
    let bits = if simd { 128 } else { 64 };
    let endian = if big {
        MemoryEndian::Big
    } else {
        MemoryEndian::Little
    };
    let granule = if mode == 1 {
        ScaGranule::Bytes(NonZeroU64::new(16).unwrap())
    } else {
        ScaGranule::NoLse2
    };
    let translate = match mode {
        2 => boundary,
        3 => privileged,
        7 => unmapped_upper,
        _ => permit,
    };
    let feature = |name| {
        1 << FEATURE_NAMES
            .iter()
            .position(|&entry| entry == name)
            .unwrap()
    };
    let inner = ConcreteEnvironment::new()
        .with_arm64_bindings(
            Bindings::configured(
                128,
                128,
                (u64::from(mode != 4) * feature("LSUI"))
                    | (u64::from(mode != 8) * feature("AdvSIMD")),
                if mode == 5 { 0 } else { 4 },
                Some(FP_TRAP),
            )
            .unwrap(),
        )
        .with_arm64_pair_memory(PairMemoryPolicy {
            granule,
            ..PairMemoryPolicy::default()
        })
        .with_arm64_unprivileged_memory(UnprivilegedMemoryPolicy {
            access: AccessControls {
                current_el: ExceptionLevel::El1,
                uao: mode == 3,
                ..AccessControls::default()
            },
            el0_cpa: Default::default(),
            enforce_data_alignment: mode == 6,
            translate,
        })
        .with_arm64_memory(MemoryPolicy {
            endian,
            address_mask: u64::MAX,
            enforce_sp_alignment: true,
            enforce_zt_alignment: false,
            mops: None,
        })
        .unwrap();
    let mut env = Selected {
        inner,
        writeback,
        duplicate,
    };
    let rn = word >> 5 & 31;
    let data_reg = |r| {
        if simd {
            RegisterDesc::physical(regmap::VEC_BASE + r, regmap::ARCH, 128)
        } else {
            regmap::gpr(if r == 31 { regmap::XZR } else { r }, 64)
        }
    };
    let first = data_reg(word & 31);
    let second = data_reg(word >> 10 & 31);
    for (r, limbs) in [(first, FIRST), (second, SECOND)] {
        if r.id.cid != regmap::XZR {
            env.inner
                .set_register(
                    r,
                    BitVector::from_limbs(bits, &limbs[..usize::from(bits / 64)]).unwrap(),
                )
                .unwrap();
            if simd {
                let mut wide = [u64::MAX; 32];
                wide[..2].copy_from_slice(&limbs);
                env.inner
                    .set_register(
                        regmap::scalable_vector(r.id.cid - regmap::VEC_BASE),
                        BitVector::from_limbs(2048, &wide).unwrap(),
                    )
                    .unwrap();
            }
        }
    }
    let base_reg = regmap::gpr(rn, 64);
    env.inner.set_register(base_reg, bv(base, 64)).unwrap();
    let imm7 = i64::from((word << 10) as i32 >> 25);
    let target = if word >> 23 & 3 == 1 {
        base
    } else {
        base.wrapping_add_signed(imm7 * i64::from(bits / 8))
    };
    let bytes: Vec<_> = (0..bits / 4).map(|i| (i * 7 + 3) as u8).collect();
    for (offset, &byte) in bytes.iter().enumerate() {
        env.inner
            .initialize_memory_bytes(
                AddrSpace::Data,
                &bv((target + offset as u64) ^ REMAP, 64),
                &[byte],
            )
            .unwrap();
    }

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
        .unwrap_or_else(|e| panic!("{case_word:08x}: {e:?}", case_word = word))
    {
        ReferenceCompletion::Control(_) => "-",
        ReferenceCompletion::ArchitecturalExit(exit) => {
            assert!(report.outcome.state_delta.registers.is_empty());
            exit.kind.name
        }
        other => panic!("{word:08x}: {other:?}"),
    };
    let check = |address: &BitVector, request: &MemoryAccessRequest| {
        assert_eq!(address.low_u64(), target);
        assert_eq!(request.ordering, MemoryOrdering::Unordered);
        assert_eq!(request.privilege, MemoryPrivilegePolicy::Unprivileged);
        assert_eq!(request.endian, endian);
        assert_eq!(request.data_width_bits, bits * 2);
        assert_eq!(
            request.atomicity,
            Atomicity::GuestDefined {
                policy: if simd { SIMD_PAIR } else { GPR_PAIR },
                group: None
            }
        );
    };
    let mut descriptor = 0;
    let mut units = Vec::new();
    let mut loads = 0;
    for event in &report.outcome.events {
        match event {
            ExecutionEvent::Opaque {
                outputs,
                descriptor: opaque,
                ..
            } if opaque.identity.name == "aarch64.unprivileged_pair.setup" => {
                if let Some(value) = outputs.get(1) {
                    descriptor = value.low_u64();
                }
            }
            ExecutionEvent::MemoryLoad {
                address, request, ..
            } => {
                check(address, request);
                loads += 1;
            }
            ExecutionEvent::MemoryStoreProgress {
                address,
                request,
                writes,
                completed,
                ..
            } => {
                check(address, request);
                assert_eq!(*completed, fault == "-");
                for (i, write) in writes.iter().enumerate() {
                    assert_eq!(
                        write.address.low_u64(),
                        target + i as u64 * u64::from(write.request.data_width_bits / 8)
                    );
                    units.push((write.request.data_width_bits / 8).to_string());
                }
            }
            ExecutionEvent::MemoryStore(_) => panic!("compound store lost its transfer units"),
            _ => {}
        }
    }
    for event in report.trace {
        if let ReferenceTraceEvent::MemoryFault {
            address, request, ..
        } = event
        {
            check(&address, &request);
        }
    }
    let bytes: String = bytes
        .iter()
        .enumerate()
        .map(|(i, _)| {
            format!(
                "{:02x}",
                env.inner
                    .memory_byte(AddrSpace::Data, &bv((target + i as u64) ^ REMAP, 64))
                    .unwrap()
            )
        })
        .collect();
    let mut data = Vec::new();
    for r in [first, second] {
        let value = if r.id.cid == regmap::XZR {
            bv(0, bits)
        } else if simd {
            let wide = regmap::scalable_vector(r.id.cid - regmap::VEC_BASE);
            let value = env.read_register(wide).unwrap();
            BitVector::from_limbs(128, &value.limbs()[..2]).unwrap()
        } else {
            env.read_register(r).unwrap()
        };
        data.extend(value.limbs().iter().map(|limb| format!("{limb:016x}")));
    }
    let updated = env.read_register(base_reg).unwrap().low_u64();
    writeln!(out, "{word:08x},{base:016x},{mode},{},{writeback},{duplicate},{fault},{descriptor:03x},{updated:016x},{loads},{},{},{bytes}", u8::from(big), units.join("+"), data.join("+"))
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
    let mut out = io::BufWriter::new(io::stdout().lock());
    for big in [false, true] {
        for simd in 0..2 {
            for load in 0..2 {
                for index in 0..4 {
                    let word =
                        0xe800_0000 | simd << 26 | index << 23 | load << 22 | 1 << 10 | 2 << 5;
                    let width = if simd == 0 { 8 } else { 16 };
                    for imm7 in 0..128 {
                        observe(
                            &decode,
                            &mut out,
                            Case {
                                word: word | imm7 << 15,
                                base: BASE,
                                mode: 0,
                                big,
                                writeback: 0,
                                duplicate: 0,
                            },
                        )?;
                    }
                    for (mode, base) in [
                        (1, BASE),
                        (2, BOUNDARY - width),
                        (3, BASE),
                        (4, BASE),
                        (5, BASE),
                        (6, BASE + 1),
                        (8, BASE),
                    ] {
                        observe(
                            &decode,
                            &mut out,
                            Case {
                                word,
                                base,
                                mode,
                                big,
                                writeback: 0,
                                duplicate: 0,
                            },
                        )?;
                    }
                    observe(
                        &decode,
                        &mut out,
                        Case {
                            word: word | 2 << 15,
                            base: BOUNDARY - width - if index == 1 { 0 } else { 2 * width },
                            mode: 7,
                            big,
                            writeback: 0,
                            duplicate: 0,
                        },
                    )?;
                    for rn in [2, 31] {
                        for (first, second) in [(0, 0), (2, 0), (0, 2), (2, 2), (31, 31)] {
                            let word = (word & !0x7fff) | first | rn << 5 | second << 10 | 1 << 15;
                            for writeback in 0..4 {
                                for duplicate in 0..3 {
                                    observe(
                                        &decode,
                                        &mut out,
                                        Case {
                                            word,
                                            base: BASE,
                                            mode: 0,
                                            big,
                                            writeback,
                                            duplicate,
                                        },
                                    )?;
                                }
                            }
                        }
                    }
                    let word = (word & !(31 << 5)) | 31 << 5;
                    observe(
                        &decode,
                        &mut out,
                        Case {
                            word,
                            base: BASE + 8,
                            mode: 0,
                            big,
                            writeback: 0,
                            duplicate: 0,
                        },
                    )?;
                }
            }
        }
    }
    Ok(())
}
