//! Joint translation for RCW in the cold Non-secure EL1&0 regime.

use super::{
    attributes, descriptor_access, descriptor_error, descriptor_request, fetch_descriptor,
    fetch_descriptor_value, stage1_descriptor_address, GuestEnvironment, NestedPolicy,
};
use crate::reference::aarch64_walk::{
    d128, stage2, RcwWalkError, Stage1AccessLevel, Stage1PhysicalSpace, Stage1Walk,
    Stage1WalkError, TranslationFault, MAX_DESCRIPTOR_READS,
};
use crate::reference::{BitVector, EnvironmentError, OpaqueMemoryTrace};
use architectura_core::{AddrSpace, AtomicDomain, FaultClass, FaultKind, FaultTrigger};

const TRANSLATION_ABORT: FaultKind = FaultKind::new(
    "aarch64.rcw.translation",
    FaultTrigger::Page,
    FaultClass::Fault,
);
const SURFACE: &str = "AArch64 translated RCW";

/// Cold direct-permission tables for an untagged scalar RCW access.
/// The guest resolves EL1&0 translation controls, disables TLB reuse and
/// hardware access/dirty updates, and supplies a single-agent memory image.
#[derive(Clone, Copy, Debug)]
pub struct Policy {
    pub lower: Stage1Walk,
    pub upper: Option<Stage1Walk>,
    pub access: Stage1AccessLevel,
    pub memory: NestedPolicy,
}

/// Cold stage-1 tables for an untagged paired RCW access.
/// Select only with effective D128, enabled stage 1 and disabled stage 2.
/// The guest supplies effective PIE banks and cache attributes and disables
/// permission overlays, hardware access/dirty updates and address tagging.
#[derive(Clone, Copy, Debug)]
pub struct D128Policy {
    pub lower: d128::Walk,
    pub upper: Option<d128::Walk>,
    pub access: Stage1AccessLevel,
    pub permissions: d128::Permissions,
    pub mair: [u8; 8],
    pub xs: bool,
}

#[derive(Clone, Copy)]
pub(in crate::reference) enum Translation {
    Scalar(Policy),
    D128(D128Policy),
}

impl Translation {
    pub(in crate::reference) fn access(self) -> Stage1AccessLevel {
        match self {
            Self::Scalar(policy) => policy.access,
            Self::D128(policy) => policy.access,
        }
    }

    pub(in crate::reference) fn translate<E: GuestEnvironment>(
        self,
        env: &mut E,
        va: u64,
        trace: &mut OpaqueMemoryTrace,
    ) -> Result<(u64, AtomicDomain), EnvironmentError> {
        match self {
            Self::Scalar(policy) => policy.translate(env, va, trace),
            Self::D128(policy) => policy.translate(env, va, trace),
        }
    }
}

/// Data Abort inputs from joint RCW translation. The exception owner uses
/// the original VA and, for stage-2 faults, the failing data or descriptor IPA.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Abort {
    pub virtual_address: u64,
    pub ipa: Option<u64>,
    pub status: TranslationFault,
    pub write: bool,
    pub stage1_walk: bool,
}

impl Abort {
    pub fn iss(self) -> u32 {
        u32::from(self.status.dfsc())
            | u32::from(self.write) << 6
            | u32::from(self.stage1_walk) << 7
    }

    fn into_error(self) -> EnvironmentError {
        self.into_error_with_iss2(0)
    }

    fn into_error_with_iss2(self, iss2: u32) -> EnvironmentError {
        let metadata =
            u64::from(self.iss()) | u64::from(self.ipa.is_some()) << 8 | u64::from(iss2) << 9;
        let payload = BitVector::from_limbs(
            192,
            &[self.virtual_address, self.ipa.unwrap_or(0), metadata],
        )
        .unwrap();
        EnvironmentError::architectural_fault_with_value(TRANSLATION_ABORT, payload)
    }

    pub fn from_error(error: &EnvironmentError) -> Option<Self> {
        Self::from_error_with_iss2(error).map(|(abort, _)| abort)
    }

    /// Decode the translation abort and additional ESR ISS2 inputs.
    pub fn from_error_with_iss2(error: &EnvironmentError) -> Option<(Self, u32)> {
        let EnvironmentError::ArchitecturalValueFault { kind, value } = error else {
            return None;
        };
        if *kind != TRANSLATION_ABORT || value.bits() != 192 {
            return None;
        }
        let [virtual_address, ipa, metadata] = value.limbs() else {
            return None;
        };
        let dfsc = (metadata & 0x3f) as u8;
        let level = dfsc & 3;
        let status = match dfsc >> 2 {
            0 => TranslationFault::AddressSize { level },
            1 => TranslationFault::Translation { level },
            2 => TranslationFault::AccessFlag { level },
            3 => TranslationFault::Permission { level },
            _ => return None,
        };
        Some((
            Self {
                virtual_address: *virtual_address,
                ipa: (metadata & 0x100 != 0).then_some(*ipa),
                status,
                write: metadata & 0x40 != 0,
                stage1_walk: metadata & 0x80 != 0,
            },
            (*metadata >> 9) as u32,
        ))
    }
}

impl Policy {
    pub(in crate::reference) fn prepare_trace_bound(self) -> usize {
        let stage2 = self
            .memory
            .walk
            .map_or(0, stage2::Walk::max_descriptor_reads);
        MAX_DESCRIPTOR_READS * (stage2 + 1) + stage2 + 1
    }

    pub(in crate::reference) fn translate<E: GuestEnvironment>(
        self,
        env: &mut E,
        va: u64,
        trace: &mut OpaqueMemoryTrace,
    ) -> Result<(u64, AtomicDomain), EnvironmentError> {
        let walk = if va & (1 << 55) == 0 {
            self.lower
        } else {
            self.upper.ok_or_else(|| {
                EnvironmentError::unsupported(SURFACE, "upper range is unconfigured")
            })?
        };
        let stage1_fetch = descriptor_request(walk.descriptor_endian(), AddrSpace::Data);
        let stage2_fetch = self
            .memory
            .walk
            .map(|walk| descriptor_request(walk.config().descriptor_endian, AddrSpace::Data));
        let nested = self.memory.walk.zip(stage2_fetch.as_ref());
        let mut intermediate_fault = None;
        let (reads, translated) =
            walk.translate_rcw_mapped(va, self.access, Stage1PhysicalSpace::NonSecure, |ipa, _| {
                let pa = match stage1_descriptor_address(env, trace, va, ipa, nested) {
                    Ok(pa) => pa,
                    Err(error) => {
                        intermediate_fault = Some((ipa, error));
                        return None;
                    }
                };
                fetch_descriptor(env, trace, &stage1_fetch, va, pa).map(|bytes| (pa, bytes))
            });
        if let Some((ipa, error)) = intermediate_fault {
            return Err(stage2_abort(
                va,
                ipa,
                true,
                RcwWalkError::Walk(error),
                trace,
            ));
        }
        let (translation, _) = translated.map_err(|error| stage1_abort(va, error, trace))?;
        let leaf = reads
            .last()
            .expect("joint translation recorded the stage-1 leaf");
        let shareability = ((leaf.descriptor >> 8) & 3) as u8;
        let mair = self.memory.mair[usize::from(translation.attr_index)];
        let ipa = translation.physical_address;
        let (pa, attr, shareability) = match nested {
            Some((walk, fetch)) => {
                let output = walk
                    .translate_rcw(ipa, |pa| fetch_descriptor(env, trace, fetch, va, pa))
                    .map_err(|error| stage2_abort(va, ipa, false, error, trace))?;
                let (attr, sh) = attributes::combine(
                    mair,
                    shareability,
                    self.memory.stage1_effective_shareability,
                    self.memory.xs,
                    output,
                    walk.config(),
                )
                .ok_or_else(|| {
                    EnvironmentError::unsupported(SURFACE, "unsupported MAIR encoding")
                })?;
                (output.physical_address, attr, sh)
            }
            None => (ipa, mair, shareability),
        };
        data_address(pa, attr, shareability, self.memory.xs)
    }
}

impl D128Policy {
    pub(in crate::reference) fn prepare_trace_bound(self) -> usize {
        self.lower
            .max_descriptor_reads()
            .max(self.upper.map_or(0, d128::Walk::max_descriptor_reads))
            + 1
    }

    fn translate<E: GuestEnvironment>(
        self,
        env: &mut E,
        va: u64,
        trace: &mut OpaqueMemoryTrace,
    ) -> Result<(u64, AtomicDomain), EnvironmentError> {
        let walk = if va & (1 << 55) == 0 {
            self.lower
        } else {
            self.upper.ok_or_else(|| {
                EnvironmentError::unsupported(SURFACE, "upper range is unconfigured")
            })?
        };
        let config = walk.config();
        let fetch = descriptor_access(
            16,
            config.descriptor_endian,
            AddrSpace::Data,
            config.descriptor_domain,
        );
        let output = walk
            .translate_rcw(va, self.access, self.permissions, |pa| {
                let value = fetch_descriptor_value(env, trace, &fetch, va, pa)?;
                let [low, high] = value.limbs() else {
                    return None;
                };
                Some(u128::from(*low) | (u128::from(*high) << 64))
            })
            .map_err(|error| match error {
                d128::Error::Walk(error) => stage1_abort(va, error, trace),
                d128::Error::DirtyBit { level } => Abort {
                    virtual_address: va,
                    ipa: None,
                    status: TranslationFault::Permission { level },
                    write: true,
                    stage1_walk: false,
                }
                .into_error_with_iss2(1 << 5),
            })?;
        let attr = self.mair[usize::from(output.attr_index)];
        data_address(output.physical_address, attr, output.shareability, self.xs)
    }
}

fn data_address(
    pa: u64,
    attr: u8,
    shareability: u8,
    xs: bool,
) -> Result<(u64, AtomicDomain), EnvironmentError> {
    if !attributes::write_back_shareable(attr, shareability, xs) {
        return Err(EnvironmentError::unsupported(
            SURFACE,
            "expected inner and outer write-back shareable Normal memory",
        ));
    }
    let domain = if shareability == 3 {
        AtomicDomain::InnerShareable
    } else {
        AtomicDomain::OuterShareable
    };
    Ok((pa, domain))
}

fn stage1_abort(
    va: u64,
    error: RcwWalkError<Stage1WalkError>,
    trace: &OpaqueMemoryTrace,
) -> EnvironmentError {
    let (status, write) = match error {
        RcwWalkError::Permission { level, write } => {
            (TranslationFault::Permission { level }, write)
        }
        RcwWalkError::Walk(Stage1WalkError::Fault(status)) => (status, false),
        RcwWalkError::Walk(error @ Stage1WalkError::DescriptorUnavailable { .. }) => {
            return descriptor_error(trace, error);
        }
        other => return EnvironmentError::unsupported(SURFACE, format!("{other:?}")),
    };
    Abort {
        virtual_address: va,
        ipa: None,
        status,
        write,
        stage1_walk: false,
    }
    .into_error()
}

fn stage2_abort(
    va: u64,
    ipa: u64,
    stage1_walk: bool,
    error: RcwWalkError<stage2::WalkError>,
    trace: &OpaqueMemoryTrace,
) -> EnvironmentError {
    let (status, write) = match error {
        RcwWalkError::Permission { level, write } => {
            (TranslationFault::Permission { level }, write)
        }
        RcwWalkError::Walk(stage2::WalkError::Fault(status)) => (status, false),
        RcwWalkError::Walk(error @ stage2::WalkError::DescriptorUnavailable { .. }) => {
            return descriptor_error(trace, error);
        }
        other => return EnvironmentError::unsupported(SURFACE, format!("{other:?}")),
    };
    Abort {
        virtual_address: va,
        ipa: Some(ipa),
        status,
        write,
        stage1_walk,
    }
    .into_error()
}
