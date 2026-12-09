//! Cold, 64-bit AT/PAR paths for guest-resolved AArch64 translation regimes.

#[path = "aarch64_at_attributes.rs"]
mod attributes;
#[path = "aarch64_rcw_translation.rs"]
pub mod rcw;
use super::{bv, contract, request, undef, write, GuestEnvironment};
use crate::arm64::regmap::{PAR_EL1, PAR_EL1_SELECTOR, REG_PAR_EL1};
use crate::reference::aarch64_walk::{
    stage2, Stage1Access, Stage1AccessLevel, Stage1PhysicalSpace, Stage1Walk, Stage1WalkError,
    TranslationFault, MAX_DESCRIPTOR_READS,
};
use crate::reference::{
    BitVector, EnvironmentError, MemoryAccessKind, OpaqueInvocation, OpaqueMemoryAccess,
    OpaqueMemoryOrder, OpaqueMemoryTrace, OpaqueResult, StateDelta,
};
use architectura_core::{
    AddrSpace, AlignmentUnit, AtomicAccess, AtomicDomain, AtomicScope, AtomicUnit, Atomicity,
    MemoryAccessClass, MemoryAccessRequest, MemoryAlignment, MemoryEndian, MemoryOrdering,
    OpaqueRegisterTarget,
};

/// Effective MAIR and memory-attribute choices for an AttrIndx.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Attributes {
    pub reported_encoding: u8,
    pub device_or_normal_noncacheable: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Policy {
    pub walk: Stage1Walk,
    pub attributes: [Attributes; 8],
    /// `Some` selects FEAT_PAN2 and supplies the current PSTATE.PAN value.
    pub pan2: Option<bool>,
    pub ats1a: bool,
    /// Chosen value for the architecturally arbitrary NS bit.
    pub nonsecure_par_ns: bool,
    pub success_implementation_bit: bool,
    pub fault_implementation_bits: u16,
}

/// A64 Non-secure EL2 outside host mode and with HCR_EL2.DC clear.
/// The guest resolves access traps and supplies a legal walk configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NestedPolicy {
    /// `None` selects HCR_EL2.VM=0, so ATS12 uses only stage 1.
    pub walk: Option<stage2::Walk>,
    /// Effective stage-1 MAIR encodings before combining with stage 2.
    pub mair: [u8; 8],
    /// Whether the guest implements FEAT_XS and reports the XS attribute in PAR.
    pub xs: bool,
    /// The implementation choice to apply EffectiveShareability at stage 1.
    pub stage1_effective_shareability: bool,
}

/// Stage-1 AT settings for the single-EL regimes. The guest admits the
/// operation after resolving feature, exception-level and trap controls.
#[derive(Clone, Copy, Debug, Default)]
pub struct PrivilegedPolicies {
    /// Non-secure EL2 outside host mode.
    pub nonsecure_el2: Option<Policy>,
    /// Secure EL3 on systems without FEAT_RME.
    pub secure_el3: Option<SecurePolicy>,
}

#[derive(Clone, Copy, Debug)]
pub struct SecurePolicy {
    pub stage1: Policy,
    /// Backing Secure physical address space. Non-secure fetches use `Data`.
    pub secure_space: AddrSpace,
}

#[derive(Clone, Copy)]
enum Regime {
    El10(Option<NestedPolicy>),
    El2,
    El3(AddrSpace),
}

impl Regime {
    fn nested(self) -> Option<NestedPolicy> {
        match self {
            Self::El10(nested) => nested,
            _ => None,
        }
    }
}

pub(super) struct Binding {
    op: Operation,
    policy: Policy,
    regime: Regime,
}

impl Binding {
    pub(super) fn decode(
        i: OpaqueInvocation<'_>,
        lower: Option<Policy>,
        upper: Option<Policy>,
        nested: Option<NestedPolicy>,
        privileged: PrivilegedPolicies,
    ) -> Option<Self> {
        if let Some(op) = Operation::decode(i, nested) {
            let policy = if matches!(op, Operation::ReadPar | Operation::WritePar) {
                lower
                    .or(upper)
                    .or(privileged.nonsecure_el2)
                    .or(privileged.secure_el3.map(|el3| el3.stage1))?
            } else if i.arguments.get(1)?.low_u64() & (1 << 55) != 0 {
                upper.or(lower)?
            } else {
                lower?
            };
            return Some(Self {
                op,
                policy,
                regime: Regime::El10(nested),
            });
        }
        if i.descriptor.identity.revision != 0
            || i.descriptor.identity.name.as_str() != "aarch64.system.at.state"
        {
            return None;
        }
        let word = i.arguments.first()?.low_u64() & !31;
        let privileged_access = Stage1AccessLevel::El1 { pan: false };
        let op = match word {
            0xd50c_7800 | 0xd50e_7800 => {
                Operation::Translate(Stage1Access::Read(privileged_access))
            }
            0xd50c_7820 | 0xd50e_7820 => {
                Operation::Translate(Stage1Access::Write(privileged_access))
            }
            0xd50c_7940 | 0xd50e_7940 => Operation::AnyAccess,
            _ => return None,
        };
        let (policy, regime) = if word & (1 << 17) == 0 {
            (privileged.nonsecure_el2?, Regime::El2)
        } else {
            let secure = privileged.secure_el3?;
            (secure.stage1, Regime::El3(secure.secure_space))
        };
        Some(Self { op, policy, regime })
    }

    pub(super) fn mutation_bound(&self) -> usize {
        self.op.mutation_bound()
    }

    pub(super) fn read_bound(&self) -> Option<usize> {
        self.op.read_bound(self.regime.nested())
    }

    pub(super) fn invoke<E: GuestEnvironment>(
        self,
        env: &mut E,
        i: OpaqueInvocation<'_>,
        observed: Option<&mut Option<OpaqueMemoryTrace>>,
    ) -> Result<OpaqueResult, EnvironmentError> {
        self.policy.invoke(env, i, self.op, self.regime, observed)
    }
}

#[derive(Clone, Copy)]
enum Operation {
    Translate(Stage1Access),
    Combined(Stage1Access),
    AnyAccess,
    Pan { write: bool },
    ReadPar,
    WritePar,
}

impl Operation {
    fn decode(i: OpaqueInvocation<'_>, nested: Option<NestedPolicy>) -> Option<Self> {
        if i.descriptor.identity.revision != 0 {
            return None;
        }
        let operand = i.arguments.first()?.low_u64();
        let el1 = Stage1AccessLevel::El1 { pan: false };
        let el0 = Stage1AccessLevel::El0;
        if operand == PAR_EL1_SELECTOR {
            if !i
                .descriptor
                .registers
                .iter()
                .any(|effect| effect.target == OpaqueRegisterTarget::Slice(REG_PAR_EL1))
            {
                return None;
            }
            return match i.descriptor.identity.name.as_str() {
                "arm.mrs" => Some(Self::ReadPar),
                "arm.msr" => Some(Self::WritePar),
                _ => None,
            };
        }
        match (i.descriptor.identity.name.as_str(), operand) {
            ("aarch64.system.at.state", word) => match word & !31 {
                0xd508_7800 => Some(Self::Translate(Stage1Access::Read(el1))),
                0xd508_7820 => Some(Self::Translate(Stage1Access::Write(el1))),
                0xd508_7840 => Some(Self::Translate(Stage1Access::Read(el0))),
                0xd508_7860 => Some(Self::Translate(Stage1Access::Write(el0))),
                0xd508_7900 => Some(Self::Pan { write: false }),
                0xd508_7920 => Some(Self::Pan { write: true }),
                0xd508_7940 => Some(Self::AnyAccess),
                0xd50c_7880 if nested.is_some() => Some(Self::Combined(Stage1Access::Read(el1))),
                0xd50c_78a0 if nested.is_some() => Some(Self::Combined(Stage1Access::Write(el1))),
                0xd50c_78c0 if nested.is_some() => Some(Self::Combined(Stage1Access::Read(el0))),
                0xd50c_78e0 if nested.is_some() => Some(Self::Combined(Stage1Access::Write(el0))),
                _ => None,
            },
            _ => None,
        }
    }

    fn mutation_bound(self) -> usize {
        usize::from(!matches!(self, Self::ReadPar))
    }

    fn read_bound(self, nested: Option<NestedPolicy>) -> Option<usize> {
        if matches!(self, Self::ReadPar | Self::WritePar) {
            return None;
        }
        let stage2 = nested
            .and_then(|policy| policy.walk)
            .map_or(0, stage2::Walk::max_descriptor_reads);
        let output = if matches!(self, Self::Combined(_)) {
            stage2
        } else {
            0
        };
        Some(MAX_DESCRIPTOR_READS * (1 + stage2) + output)
    }
}

impl Policy {
    fn invoke<E: GuestEnvironment>(
        self,
        env: &mut E,
        i: OpaqueInvocation<'_>,
        op: Operation,
        regime: Regime,
        observed: Option<&mut Option<OpaqueMemoryTrace>>,
    ) -> Result<OpaqueResult, EnvironmentError> {
        let mut delta = StateDelta::default();
        let mut outputs = Vec::new();
        let mut fault = None;
        match op {
            Operation::ReadPar => {
                contract(i, &[16], &[64])?;
                outputs.push(env.read_register(REG_PAR_EL1)?);
            }
            Operation::WritePar => {
                contract(i, &[16, 64], &[])?;
                write(env, &mut delta, PAR_EL1, 64, i.arguments[1].low_u64())?;
            }
            Operation::Translate(_)
            | Operation::Combined(_)
            | Operation::AnyAccess
            | Operation::Pan { .. } => {
                contract(i, &[32, 64, 64], &[])?;
                let mut trace = OpaqueMemoryTrace {
                    order: OpaqueMemoryOrder::None,
                    accesses: Vec::new(),
                };
                let access = match op {
                    Operation::Translate(access) | Operation::Combined(access) => Some(access),
                    // This direct-permission regime always permits privileged
                    // reads with PAN disabled. Both forms still check the AF.
                    Operation::AnyAccess => self
                        .ats1a
                        .then_some(Stage1Access::Read(Stage1AccessLevel::El1 { pan: false })),
                    Operation::Pan { write } => self.pan2.map(|pan| {
                        let level = Stage1AccessLevel::El1 { pan };
                        if write {
                            Stage1Access::Write(level)
                        } else {
                            Stage1Access::Read(level)
                        }
                    }),
                    _ => unreachable!(),
                };
                let par = access.map(|access| {
                    self.translate(
                        env,
                        i.arguments[1].low_u64(),
                        access,
                        regime,
                        matches!(op, Operation::Combined(_)),
                        &mut trace,
                    )
                });
                if let Some(observed) = observed {
                    *observed = Some(trace);
                }
                match par {
                    Some(Ok(par)) => write(env, &mut delta, PAR_EL1, 64, par)?,
                    Some(Err(error @ EnvironmentError::ArchitecturalMemoryFault { .. })) => {
                        // Synchronous external aborts can leave PAR arbitrary. Retain its value.
                        fault = Some(error);
                    }
                    Some(Err(error)) => return Err(error),
                    None => fault = Some(undef()),
                }
            }
        }
        Ok(OpaqueResult {
            outputs,
            effects: Some(delta),
            fault,
        })
    }

    fn translate<E: GuestEnvironment>(
        self,
        env: &mut E,
        va: u64,
        access: Stage1Access,
        regime: Regime,
        combined: bool,
        observed: &mut OpaqueMemoryTrace,
    ) -> Result<u64, EnvironmentError> {
        let stage1_fetch = descriptor_request(self.walk.descriptor_endian(), AddrSpace::Data);
        let secure_fetch = match regime {
            Regime::El3(space) => Some(descriptor_request(self.walk.descriptor_endian(), space)),
            _ => None,
        };
        let initial_space = if secure_fetch.is_some() {
            Stage1PhysicalSpace::Secure
        } else {
            Stage1PhysicalSpace::NonSecure
        };
        let nested = regime.nested();
        let stage2 = nested.and_then(|policy| policy.walk);
        let stage2_fetch =
            stage2.map(|walk| descriptor_request(walk.config().descriptor_endian, AddrSpace::Data));
        let mut intermediate_fault = None;
        let (walk, output_space) =
            self.walk
                .translate_mapped(va, access, initial_space, |ipa, space| {
                    let pa = match stage1_descriptor_address(
                        env,
                        observed,
                        va,
                        ipa,
                        stage2.zip(stage2_fetch.as_ref()),
                    ) {
                        Ok(pa) => pa,
                        Err(error) => {
                            intermediate_fault = Some(error);
                            return None;
                        }
                    };
                    let stage1_fetch = match space {
                        Stage1PhysicalSpace::Secure => {
                            secure_fetch.as_ref().expect("Secure walk request")
                        }
                        Stage1PhysicalSpace::NonSecure => &stage1_fetch,
                    };
                    fetch_descriptor(env, observed, stage1_fetch, va, pa).map(|bytes| (pa, bytes))
                });
        if let Some(error) = intermediate_fault {
            return self.stage2_error(error, true, observed);
        }
        match walk.outcome {
            Ok(translation) => {
                let leaf = walk
                    .reads
                    .last()
                    .expect("a successful cold walk has a leaf");
                let index = usize::from(translation.attr_index);
                let leaf_shareability = ((leaf.descriptor >> 8) & 3) as u8;
                if combined
                    && let Some((stage2, fetch)) = stage2.zip(stage2_fetch.as_ref())
                    && let Some(policy) = nested
                {
                    let access = match access {
                        Stage1Access::Read(_) => stage2::Access::Read,
                        Stage1Access::Write(_) => stage2::Access::Write,
                    };
                    let output =
                        match stage2.translate(translation.physical_address, access, |pa| {
                            fetch_descriptor(env, observed, fetch, va, pa)
                        }) {
                            Ok(output) => output,
                            Err(error) => return self.stage2_error(error, false, observed),
                        };
                    let (attr, sh) = attributes::combine(
                        policy.mair[index],
                        leaf_shareability,
                        policy.stage1_effective_shareability,
                        policy.xs,
                        output,
                        stage2.config(),
                    )
                    .ok_or_else(|| {
                        EnvironmentError::unsupported(
                            "AArch64 AT",
                            "unsupported stage-1 MAIR encoding",
                        )
                    })?;
                    return Ok(self.pack_success(
                        output.physical_address,
                        attr,
                        sh,
                        self.nonsecure_par_ns,
                    ));
                }
                let attrs = self.attributes[index];
                let shareability = if attrs.device_or_normal_noncacheable {
                    2
                } else {
                    leaf_shareability
                };
                if shareability == 1 {
                    return Err(EnvironmentError::unsupported(
                        "AArch64 AT",
                        "reserved leaf shareability",
                    ));
                }
                Ok(self.pack_success(
                    translation.physical_address,
                    attrs.reported_encoding,
                    shareability,
                    match regime {
                        Regime::El3(_) => output_space == Some(Stage1PhysicalSpace::NonSecure),
                        _ => self.nonsecure_par_ns,
                    },
                ))
            }
            Err(Stage1WalkError::Fault(fault)) => Ok(self.pack_fault(fault, false, false)),
            Err(Stage1WalkError::UpperRange) if !matches!(regime, Regime::El10(_)) => {
                Ok(self.pack_fault(TranslationFault::Translation { level: 0 }, false, false))
            }
            Err(error @ Stage1WalkError::DescriptorUnavailable { .. }) => {
                Err(descriptor_error(observed, error))
            }
            Err(error) => Err(EnvironmentError::unsupported(
                "AArch64 AT",
                format!("{error:?}"),
            )),
        }
    }

    fn stage2_error(
        self,
        error: stage2::WalkError,
        ptw: bool,
        observed: &OpaqueMemoryTrace,
    ) -> Result<u64, EnvironmentError> {
        match error {
            stage2::WalkError::Fault(fault) => Ok(self.pack_fault(fault, true, ptw)),
            stage2::WalkError::DescriptorUnavailable { .. } => {
                Err(descriptor_error(observed, error))
            }
            stage2::WalkError::ReservedAttributes(_) => Err(EnvironmentError::unsupported(
                "AArch64 AT",
                format!("{error:?}"),
            )),
        }
    }

    fn pack_success(self, pa: u64, attr: u8, shareability: u8, ns: bool) -> u64 {
        (u64::from(attr) << 56)
            | (pa & 0x000f_ffff_ffff_f000)
            | (1 << 11)
            | (u64::from(self.success_implementation_bit) << 10)
            | (u64::from(ns) << 9)
            | (u64::from(shareability) << 7)
    }

    fn pack_fault(self, fault: TranslationFault, stage2: bool, ptw: bool) -> u64 {
        (u64::from(self.fault_implementation_bits) << 48)
            | (1 << 11)
            | (u64::from(stage2) << 9)
            | (u64::from(ptw) << 8)
            | (u64::from(fault.dfsc()) << 1)
            | 1
    }
}

fn stage1_descriptor_address<E: GuestEnvironment>(
    env: &mut E,
    observed: &mut OpaqueMemoryTrace,
    va: u64,
    ipa: u64,
    stage2: Option<(stage2::Walk, &MemoryAccessRequest)>,
) -> Result<u64, stage2::WalkError> {
    match stage2 {
        Some((walk, fetch)) => walk
            .translate(ipa, stage2::Access::Stage1TableRead, |pa| {
                fetch_descriptor(env, observed, fetch, va, pa)
            })
            .map(|output| output.physical_address),
        None => Ok(ipa),
    }
}

fn descriptor_error(
    observed: &OpaqueMemoryTrace,
    walk_error: impl std::fmt::Debug,
) -> EnvironmentError {
    let outcome = observed.accesses.last().map(|access| &access.outcome);
    match outcome {
        Some(Err(error @ EnvironmentError::ArchitecturalMemoryFault { .. })) => error.clone(),
        _ => EnvironmentError::unsupported("AArch64 AT", format!("{walk_error:?}: {outcome:?}")),
    }
}

fn descriptor_request(endian: MemoryEndian, space: AddrSpace) -> MemoryAccessRequest {
    descriptor_access(8, endian, space, AtomicDomain::FullSystem)
}

fn descriptor_access(
    bytes: u16,
    endian: MemoryEndian,
    space: AddrSpace,
    domain: AtomicDomain,
) -> MemoryAccessRequest {
    let mut fetch = request(space, bytes * 8, endian, MemoryOrdering::Relaxed);
    fetch.class = MemoryAccessClass::PageTable;
    fetch.alignment = MemoryAlignment::AtLeast {
        boundary: bytes.into(),
        unit: AlignmentUnit::Byte,
    };
    fetch.atomicity = Atomicity::Atomic(AtomicAccess::single(
        AtomicUnit::Access,
        AtomicScope::System,
        domain,
    ));
    fetch
}

fn fetch_descriptor<E: GuestEnvironment>(
    env: &mut E,
    observed: &mut OpaqueMemoryTrace,
    request: &MemoryAccessRequest,
    va: u64,
    pa: u64,
) -> Option<[u8; 8]> {
    let value = fetch_descriptor_value(env, observed, request, va, pa)?;
    Some(if request.endian == MemoryEndian::Big {
        value.low_u64().to_be_bytes()
    } else {
        value.low_u64().to_le_bytes()
    })
}

fn fetch_descriptor_value<'trace, E: GuestEnvironment>(
    env: &mut E,
    observed: &'trace mut OpaqueMemoryTrace,
    request: &MemoryAccessRequest,
    va: u64,
    pa: u64,
) -> Option<&'trace BitVector> {
    let address = bv(pa, 64);
    let outcome = env.load_memory(&address, request);
    observed.accesses.push(OpaqueMemoryAccess {
        kind: MemoryAccessKind::Load,
        logical_address: bv(va, 64),
        virtual_address: address,
        request: request.clone(),
        transfer_offset: 0,
        outcome,
    });
    observed
        .accesses
        .last()?
        .outcome
        .as_ref()
        .ok()
        .filter(|value| value.bits() == request.data_width_bits)
}
