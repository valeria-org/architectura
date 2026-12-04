//! RCpc instruction availability as encoded in ID_AA64ISAR1_EL1.LRCPC.
use super::{
    ARM64_FEATURE_LRCPC, ARM64_FEATURE_LRCPC2, ARM64_FEATURE_LRCPC3, ARM64_FEATURE_SVE_LRCPC,
};
use architectura_core::{DecodeFeature, EnabledFeatures};

/// The highest supported level. Each level includes the instruction forms
/// available at the previous levels, subject to their own FP or SIMD feature.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum RcpcLevel {
    #[default]
    None,
    Lrcpc,
    Lrcpc2,
    Lrcpc3,
    SveLrcpc,
}

impl RcpcLevel {
    /// Decode the ID register. Level 4 requires FEAT_SVE2p3.
    pub const fn from_isar1(value: u64, sve2p3: bool) -> Option<Self> {
        match value >> 20 & 15 {
            0 => Some(Self::None),
            1 => Some(Self::Lrcpc),
            2 => Some(Self::Lrcpc2),
            3 => Some(Self::Lrcpc3),
            4 if sve2p3 => Some(Self::SveLrcpc),
            _ => None,
        }
    }

    /// Add this single capability to an explicit A64 decode profile.
    pub const fn decode_feature(self) -> Option<DecodeFeature> {
        match self {
            Self::None => None,
            Self::Lrcpc => Some(ARM64_FEATURE_LRCPC),
            Self::Lrcpc2 => Some(ARM64_FEATURE_LRCPC2),
            Self::Lrcpc3 => Some(ARM64_FEATURE_LRCPC3),
            Self::SveLrcpc => Some(ARM64_FEATURE_SVE_LRCPC),
        }
    }

    pub fn from_features(features: &EnabledFeatures) -> Self {
        [Self::SveLrcpc, Self::Lrcpc3, Self::Lrcpc2, Self::Lrcpc]
            .into_iter()
            .find(|level| {
                level
                    .decode_feature()
                    .is_some_and(|id| features.contains(id))
            })
            .unwrap_or_default()
    }
}

/// Decoded LDAPUR/STLUR SIMD&FP fields needed by the guest memory service.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SimdUnscaled {
    pub load: bool,
    pub bits: u16,
    pub uses_sp: bool,
    pub offset: i16,
}

impl SimdUnscaled {
    pub const fn decode(word: u32) -> Option<Self> {
        const CLASS: u32 = 0x1d00_0800;
        const FIXED: u32 = 0x3f20_0c00;
        let size = word >> 30;
        let quadword = word & (1 << 23) != 0;
        if word & FIXED != CLASS || (quadword && size != 0) {
            return None;
        }
        let immediate = (word >> 12 & 0x1ff) as i16;
        Some(Self {
            load: word & (1 << 22) != 0,
            bits: if quadword { 128 } else { 8 << size },
            uses_sp: word >> 5 & 31 == 31,
            offset: (immediate << 7) >> 7,
        })
    }
}
