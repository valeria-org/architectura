//! Runtime state required by scalable SVE and shared SME instruction programs.
//!
//! Predicate and FFR containers use the architectural maximum of 256 bits.
//! Their active prefix is determined at execution by this query, never by an
//! assumed 128-bit vector length. Guest access/trap policy stays explicit.
//!
//! The volatile revision-0 [`STATE_QUERY_ID`] intrinsic receives one 8-bit
//! [`AccessKind`] and returns one 16-bit vector length **in bits**. A guest
//! binding must complete the corresponding access check before returning.
//! [`ScalableState`] is a resolver for already selected effective lengths and
//! permission results; exception routing, EL trap priority, ZCR/SMCR selection
//! and feature discovery belong to the guest. It does not simulate them.
pub const STATE_QUERY_ID: &str = "aarch64.sve.vector_length";
pub const MAX_VL_BITS: u16 = 2048;
pub const MAX_PL_BITS: u16 = MAX_VL_BITS / 8;
pub const ZERO_UPPER_CHOICE_KEY: u64 = 0x5356_455a_4552_4f55;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// An effective scalable length, including every non-power-of-two length.
pub struct VectorLength(u16);
impl VectorLength {
    pub const fn new(bits: u16) -> Result<Self, ScalableStateError> {
        if bits >= 128 && bits <= MAX_VL_BITS && bits.is_multiple_of(128) {
            Ok(Self(bits))
        } else {
            Err(ScalableStateError::InvalidVectorLength)
        }
    }
    pub const fn bits(self) -> u16 {
        self.0
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum AccessKind {
    /// CheckSVEEnabled, followed by CurrentVL.
    Current = 0,
    /// CheckNonStreamingSVEEnabled, followed by CurrentVL.
    NonStreaming = 1,
    /// CheckSMEEnabled, followed by CurrentSVL (RDSVL).
    StreamingLength = 2,
    /// AES and PMULL128 use CheckSVEEnabled only with FEAT_SSVE_AES.
    StreamingAes = 3,
    /// SVE2.1 forms also provided by SME2; otherwise require streaming SVE.
    ScalableGroup = 5,
    /// FEXPA uses CheckSVEEnabled with FEAT_SSVE_FEXPA.
    StreamingFexpa = 4,
    /// SME2 multi-vector forms require streaming SVE.
    StreamingGroup = 6,
    /// SME2.2 multi-vector forms require streaming SVE.
    StreamingGroupV2 = 7,
    /// LUT operations permit streaming when SME2 is implemented.
    Lookup = 8,
    /// FP8 vector conversions use CheckSVEEnabled only with SME2.
    Fp8 = 9,
    /// Word/doubleword COMPACT uses CheckSVEEnabled only with SME2.2.
    Compact = 10,
    /// Byte/halfword COMPACT also requires SVE2.2 or SME2.2.
    CompactNarrow = 11,
    /// EXPAND requires SVE2.2 or SME2.2 at every element width.
    Expand = 12,
    /// BDEP, BEXT and BGRP require FEAT_SVE_BitPerm.
    BitPermute = 13,
    /// Gather PRFB/PRFH/PRFW/PRFD require FEAT_SVE before checking access.
    PrefetchGather = 14,
}
impl TryFrom<u8> for AccessKind {
    type Error = ScalableStateError;
    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Current),
            1 => Ok(Self::NonStreaming),
            2 => Ok(Self::StreamingLength),
            3 => Ok(Self::StreamingAes),
            4 => Ok(Self::StreamingFexpa),
            5 => Ok(Self::ScalableGroup),
            6 => Ok(Self::StreamingGroup),
            7 => Ok(Self::StreamingGroupV2),
            8 => Ok(Self::Lookup),
            9 => Ok(Self::Fp8),
            10 => Ok(Self::Compact),
            11 => Ok(Self::CompactNarrow),
            12 => Ok(Self::Expand),
            13 => Ok(Self::BitPermute),
            14 => Ok(Self::PrefetchGather),
            _ => Err(ScalableStateError::InvalidAccessKind),
        }
    }
}

/// Independently reported by ID_AA64ZFR0_EL1.BitPerm and ID_AA64SMFR0_EL1.SBitPerm.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BitPermuteFeatures {
    pub sve: bool,
    pub streaming: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// Guest-selected lengths and resolved access policy, with no implicit defaults.
pub struct ScalableState {
    pub non_streaming_vl: VectorLength,
    pub streaming_vl: VectorLength,
    pub streaming: bool,
    pub sve_implemented: bool,
    pub sme_implemented: bool,
    pub sve2p1_implemented: bool,
    pub sve2_implemented: bool,
    pub lut_implemented: bool,
    pub fp8_implemented: bool,
    pub sme2_implemented: bool,
    pub sme2p2_implemented: bool,
    pub ssve_aes_implemented: bool,
    pub ssve_fexpa_implemented: bool,
    /// Guest permission checks, including exception-level trap priorities.
    /// None requires a binding; false means the guest must deliver an access trap.
    pub sve_access: Option<bool>,
    pub sme_access: Option<bool>,
    /// IsFullA64Enabled: relevant only to restricted operations while streaming.
    pub full_a64_enabled: Option<bool>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalableStateError {
    InvalidVectorLength,
    InvalidStreamingVectorLength,
    InvalidAccessKind,
    MissingAccessBinding,
    MissingFullA64Binding,
    FeatureUnavailable,
    AccessTrap,
    NotStreaming,
    StreamingTrap,
}
impl core::fmt::Display for ScalableStateError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "SVE/SME state or guest access policy: {self:?}")
    }
}
impl core::error::Error for ScalableStateError {}
impl ScalableState {
    /// Access checks happen before any instruction dataflow or architectural write.
    pub fn vector_length(self, kind: AccessKind) -> Result<VectorLength, ScalableStateError> {
        self.vector_length_with_sve2p2(kind, false)
    }

    /// Supply the separately configured SVE2.2 capability for feature checks.
    pub fn vector_length_with_sve2p2(
        self,
        kind: AccessKind,
        sve2p2_implemented: bool,
    ) -> Result<VectorLength, ScalableStateError> {
        let kind = match kind {
            AccessKind::BitPermute => return Err(ScalableStateError::FeatureUnavailable),
            AccessKind::PrefetchGather if self.sve_implemented => AccessKind::NonStreaming,
            AccessKind::PrefetchGather => return Err(ScalableStateError::FeatureUnavailable),
            AccessKind::Compact | AccessKind::CompactNarrow | AccessKind::Expand => {
                if self.sme2p2_implemented {
                    AccessKind::Current
                } else if self.sve_implemented
                    && (kind == AccessKind::Compact || sve2p2_implemented)
                {
                    AccessKind::NonStreaming
                } else {
                    return Err(ScalableStateError::FeatureUnavailable);
                }
            }
            _ => kind,
        };
        let permission = |allowed: Option<bool>| match allowed {
            Some(true) => Ok(()),
            Some(false) => Err(ScalableStateError::AccessTrap),
            None => Err(ScalableStateError::MissingAccessBinding),
        };
        if kind == AccessKind::Fp8
            && (!self.fp8_implemented || !(self.sve2_implemented || self.sme2_implemented))
        {
            return Err(ScalableStateError::FeatureUnavailable);
        }
        if kind == AccessKind::Lookup
            && (!self.lut_implemented || !(self.sve2_implemented || self.sme2_implemented))
        {
            return Err(ScalableStateError::FeatureUnavailable);
        }
        if matches!(
            kind,
            AccessKind::StreamingGroup | AccessKind::StreamingGroupV2
        ) {
            if !self.sme_implemented
                || !self.sme2_implemented
                || (kind == AccessKind::StreamingGroupV2 && !self.sme2p2_implemented)
            {
                return Err(ScalableStateError::FeatureUnavailable);
            }
            permission(self.sme_access)?;
            if !self.streaming {
                return Err(ScalableStateError::NotStreaming);
            }
        }
        if kind == AccessKind::ScalableGroup && !self.sve2p1_implemented {
            if !self.sme_implemented || !self.sme2_implemented {
                return Err(ScalableStateError::FeatureUnavailable);
            }
            permission(self.sme_access)?;
            if !self.streaming {
                return Err(ScalableStateError::NotStreaming);
            }
        }
        if kind == AccessKind::StreamingLength || (self.sme_implemented && self.streaming) {
            if !self.sme_implemented {
                return Err(ScalableStateError::FeatureUnavailable);
            }
            permission(self.sme_access)?;
        } else if self.sme_implemented && !self.sve_implemented {
            permission(self.sme_access)?;
            return Err(ScalableStateError::NotStreaming);
        } else {
            if !self.sve_implemented {
                return Err(ScalableStateError::FeatureUnavailable);
            }
            permission(self.sve_access)?;
        }
        if kind == AccessKind::NonStreaming
            || (kind == AccessKind::StreamingAes && !self.ssve_aes_implemented)
            || (kind == AccessKind::StreamingFexpa && !self.ssve_fexpa_implemented)
            || (kind == AccessKind::Lookup && !self.sme2_implemented)
            || (kind == AccessKind::Fp8 && !self.sme2_implemented)
        {
            // These instructions themselves require FEAT_SVE, even if SME can
            // execute other instructions that use CheckSVEEnabled.
            if !self.sve_implemented {
                return Err(ScalableStateError::FeatureUnavailable);
            }
            if self.sme_implemented && self.streaming {
                match self.full_a64_enabled {
                    Some(true) => {}
                    Some(false) => return Err(ScalableStateError::StreamingTrap),
                    None => return Err(ScalableStateError::MissingFullA64Binding),
                }
            }
        }
        let selected =
            if kind == AccessKind::StreamingLength || (self.sme_implemented && self.streaming) {
                self.streaming_vl
            } else {
                self.non_streaming_vl
            };
        if (kind == AccessKind::StreamingLength || (self.sme_implemented && self.streaming))
            && !selected.bits().is_power_of_two()
        {
            return Err(ScalableStateError::InvalidStreamingVectorLength);
        }
        Ok(selected)
    }

    /// Resolve BDEP, BEXT and BGRP using the guest's optional feature bits.
    pub fn bit_permute_vector_length(
        self,
        features: BitPermuteFeatures,
    ) -> Result<VectorLength, ScalableStateError> {
        if !features.sve {
            return Err(ScalableStateError::FeatureUnavailable);
        }
        self.vector_length(if features.streaming {
            AccessKind::Current
        } else {
            AccessKind::NonStreaming
        })
    }

    /// Resolve COMPACT with an explicit SVE2.2 capability for its narrow forms.
    pub fn compact_vector_length(
        self,
        narrow: bool,
        sve2p2_implemented: bool,
    ) -> Result<VectorLength, ScalableStateError> {
        let kind = if narrow {
            AccessKind::CompactNarrow
        } else {
            AccessKind::Compact
        };
        self.vector_length_with_sve2p2(kind, sve2p2_implemented)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_lengths_are_validated_and_only_required_access_state_is_read() {
        for bits in 0..=u16::MAX {
            assert_eq!(
                VectorLength::new(bits).is_ok(),
                (128..=2048).contains(&bits) && bits % 128 == 0
            );
        }
        let mut s = ScalableState {
            non_streaming_vl: VectorLength::new(384).unwrap(),
            streaming_vl: VectorLength::new(1024).unwrap(),
            streaming: false,
            sve_implemented: true,
            sme_implemented: true,
            sve2p1_implemented: false,
            sve2_implemented: false,
            lut_implemented: false,
            fp8_implemented: false,
            sme2_implemented: false,
            sme2p2_implemented: false,
            ssve_aes_implemented: false,
            ssve_fexpa_implemented: false,
            sve_access: Some(true),
            sme_access: None,
            full_a64_enabled: None,
        };
        assert_eq!(s.vector_length(AccessKind::Current).unwrap().bits(), 384);
        assert_eq!(
            s.vector_length(AccessKind::StreamingLength),
            Err(ScalableStateError::MissingAccessBinding)
        );
        s.sme_access = Some(true);
        assert_eq!(
            s.vector_length(AccessKind::StreamingLength).unwrap().bits(),
            1024
        );
        s.streaming = true;
        s.sve_access = None;
        assert_eq!(s.vector_length(AccessKind::Current).unwrap().bits(), 1024);
        assert_eq!(
            s.vector_length(AccessKind::NonStreaming),
            Err(ScalableStateError::MissingFullA64Binding)
        );
        s.full_a64_enabled = Some(false);
        assert_eq!(
            s.vector_length(AccessKind::NonStreaming),
            Err(ScalableStateError::StreamingTrap)
        );
        s.full_a64_enabled = Some(true);
        assert_eq!(
            s.vector_length(AccessKind::NonStreaming).unwrap().bits(),
            1024
        );
        s.sve_implemented = false;
        s.streaming = false;
        assert_eq!(
            s.vector_length(AccessKind::Current),
            Err(ScalableStateError::NotStreaming)
        );
    }

    #[test]
    fn access_selection_and_failure_priority_cover_feature_mode_and_permission_combinations() {
        for raw in 0..=u8::MAX {
            assert_eq!(
                AccessKind::try_from(raw).is_ok(),
                raw <= AccessKind::PrefetchGather as u8
            );
        }
        for sve in [false, true] {
            for sme in [false, true] {
                for streaming in [false, true] {
                    for sve_access in [None, Some(false), Some(true)] {
                        for sme_access in [None, Some(false), Some(true)] {
                            for full in [None, Some(false), Some(true)] {
                                let s = ScalableState {
                                    non_streaming_vl: VectorLength::new(384).unwrap(),
                                    streaming_vl: VectorLength::new(1024).unwrap(),
                                    streaming,
                                    sve_implemented: sve,
                                    sme_implemented: sme,
                                    sve2p1_implemented: false,
                                    sve2_implemented: false,
                                    lut_implemented: false,
                                    fp8_implemented: false,
                                    sme2_implemented: false,
                                    sme2p2_implemented: false,
                                    ssve_aes_implemented: false,
                                    ssve_fexpa_implemented: false,
                                    sve_access,
                                    sme_access,
                                    full_a64_enabled: full,
                                };
                                // Independent decision table: select the architectural
                                // access function before considering restricted streaming.
                                for kind in [
                                    AccessKind::Current,
                                    AccessKind::NonStreaming,
                                    AccessKind::StreamingLength,
                                    AccessKind::PrefetchGather,
                                ] {
                                    let requires_non_streaming = matches!(
                                        kind,
                                        AccessKind::NonStreaming | AccessKind::PrefetchGather
                                    );
                                    let use_sme = kind == AccessKind::StreamingLength
                                        || (sme && (streaming || !sve));
                                    let feature = if use_sme { sme } else { sve };
                                    let permission = if use_sme { sme_access } else { sve_access };
                                    let expected = if !feature
                                        || (kind == AccessKind::PrefetchGather && !sve)
                                    {
                                        Err(ScalableStateError::FeatureUnavailable)
                                    } else if permission.is_none() {
                                        Err(ScalableStateError::MissingAccessBinding)
                                    } else if permission == Some(false) {
                                        Err(ScalableStateError::AccessTrap)
                                    } else if kind != AccessKind::StreamingLength
                                        && sme
                                        && !sve
                                        && !streaming
                                    {
                                        Err(ScalableStateError::NotStreaming)
                                    } else if requires_non_streaming && !sve {
                                        Err(ScalableStateError::FeatureUnavailable)
                                    } else if requires_non_streaming
                                        && sme
                                        && streaming
                                        && full.is_none()
                                    {
                                        Err(ScalableStateError::MissingFullA64Binding)
                                    } else if requires_non_streaming
                                        && sme
                                        && streaming
                                        && full == Some(false)
                                    {
                                        Err(ScalableStateError::StreamingTrap)
                                    } else {
                                        Ok(
                                            if kind == AccessKind::StreamingLength
                                                || (sme && streaming)
                                            {
                                                1024
                                            } else {
                                                384
                                            },
                                        )
                                    };
                                    assert_eq!(
                                        s.vector_length(kind).map(VectorLength::bits),
                                        expected,
                                        "{s:?} {kind:?}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
