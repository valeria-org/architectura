//! Backend-independent executable bindings for architecture-owned guest queries
//! and numerical primitives. Policy is explicitly selected by the embedding
//! guest; unknown identities and revisions are never treated as no-ops.
use architectura_core::{OpaqueBitWidth, OpaqueIntrinsic};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BindingError {
    ContractMismatch,
    InvalidValue,
    Scalable(crate::arm64::sve::ScalableStateError),
    Storage(crate::arm64::sme_storage::StorageAccessError),
    AccessTrap,
    FeatureUnavailable,
    MissingPolicy,
}
impl core::fmt::Display for BindingError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "AArch64 guest binding: {self:?}")
    }
}
impl core::error::Error for BindingError {}

/// Effective inputs to Arm's AArch64_ChkFeat helper at the current EL.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChkfeatState {
    pub implemented: bool,
    /// FEAT_GCS is implemented and GCSEnabled(PSTATE.EL) is true.
    pub gcs_enabled: bool,
}

/// Effective policy after the guest has resolved EL/CPACR/CPTR/ZCR/SMCR trap
/// priorities. `None` denotes an unresolved policy, never permission granted.
#[derive(Clone, Debug)]
pub struct Bindings {
    pub features: u64,
    pub fpcr: u32,
    pub scalable: crate::arm64::sve::ScalableState,
    pub storage: crate::arm64::sme_storage::StorageAccess,
    pub simd_access: Option<bool>,
    /// Syndrome, if resolved by the guest, for a denied FP/AdvSIMD access.
    /// Routing can change the class, for example when HCR_EL2.TGE redirects
    /// an access trap to EL2 as an uncategorized exception.
    pub simd_access_syndrome: Option<u32>,
    pub simd_sve_enabled: bool,
    pub afp: bool,
    pub ebf16: bool,
    /// Separate SVE2.2 capability for byte and halfword COMPACT.
    pub sve2p2: bool,
    pub bit_permute: crate::arm64::sve::BitPermuteFeatures,
    pub chkfeat: ChkfeatState,
    pub sve2p3: bool,
    pub sme2p3: bool,
    /// Actual trap kind selected by the guest's EL/exception routing policy.
    pub access_fault: Option<architectura_core::FaultKind>,
}
/// Stable bit assignments for the scalar C ABI configuration surface.
pub const FEATURE_NAMES: &[&str] = &[
    "SVE",
    "SME",
    "SVE2",
    "SVE2p1",
    "SME2",
    "SME2p1",
    "SME2p2",
    "LUT",
    "LUTv2",
    "FP8",
    "SSVE_AES",
    "SSVE_FEXPA",
    "SME_I16I64",
    "SME_F16F16",
    "SME_F64F64",
    "SME_B16B16",
    "BF16",
    "SME_MOP4",
    "SME_TMOP",
    "SME_I16I32",
    "SME_F8F16",
    "SME_F8F32",
    "AFP",
    "EBF16",
    "SVE2p3",
    "SME2p3",
    "FP16",
    "F16F32DOT",
    "F16MM",
    "F16F32MM",
    "F32MM",
    "F64MM",
    "SVE_B16MM",
    "F8FMA",
    "F8DP2",
    "F8DP4",
    "F8MM4",
    "F8MM8",
    "SSVE_FP8FMA",
    "SSVE_FP8DOT2",
    "SSVE_FP8DOT4",
    "FPMR",
    "LRCPC3",
    "CMH",
    "MOPS",
    "MTE",
    "MOPS_GO",
    "S1POE2",
    "TEV",
    "APPLE_AMX",
    "GXF",
    "FHM",
    "AdvSIMD",
    "SVE_B16B16",
    "FAMINMAX",
    "RPRES",
    "LSCP",
    "SVE_AES2",
    "LSC64B",
    "SVE_LRCPC",
    "RLCS",
    "CFLT",
    "SVE_BFSCALE",
    "LSUI",
];
#[cfg(feature = "arm64")]
pub fn lscp_word(word: u32) -> Option<bool> {
    let bytes = word.to_le_bytes();
    let i = farm64::Decoder::new(&bytes, 0, farm64::DecoderOptions::NONE).decode();
    match i.code() {
        farm64::Code::LdapPair | farm64::Code::LdappPair => Some(true),
        farm64::Code::StlpPair => Some(false),
        _ => None,
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtomicForm {
    Rcw { bits: u16, kind: u8, soft: bool },
    Floating { bits: u16, bfloat: bool },
}
impl AtomicForm {
    pub(crate) const fn load_barrier_read_excluded(self, word: u32) -> bool {
        match self {
            Self::Rcw {
                bits: 64, kind: 0, ..
            } => word >> 16 & 31 == 31,
            Self::Rcw { bits: 64, .. } => word & 31 == 31,
            _ => false,
        }
    }
}
#[cfg(feature = "arm64")]
pub fn mte_memory_word(word: u32) -> Option<(u8, bool, bool)> {
    let bytes = word.to_le_bytes();
    let i = farm64::Decoder::new(&bytes, 0, farm64::DecoderOptions::NONE).decode();
    crate::arm64::mte_memory::guest_form(&i)
}
#[cfg(feature = "arm64")]
pub fn ls64_word(word: u32) -> Option<u8> {
    let bytes = word.to_le_bytes();
    let i = farm64::Decoder::new(&bytes, 0, farm64::DecoderOptions::NONE).decode();
    crate::arm64::ls64::guest_form(&i)
}
#[cfg(feature = "arm64")]
pub fn atomic_word(word: u32) -> Option<AtomicForm> {
    let bytes = word.to_le_bytes();
    let i = farm64::Decoder::new(&bytes, 0, farm64::DecoderOptions::NONE).decode();
    if let Some((bits, kind, soft)) = crate::arm64::rcw::guest_form(&i) {
        return Some(AtomicForm::Rcw { bits, kind, soft });
    }
    let (bits, bfloat) = crate::arm64::fp_atomic::guest_form(&i)?;
    Some(AtomicForm::Floating { bits, bfloat })
}
fn permission(p: Option<bool>) -> Result<(), BindingError> {
    match p {
        Some(true) => Ok(()),
        Some(false) => Err(BindingError::AccessTrap),
        None => Err(BindingError::MissingPolicy),
    }
}
fn shape(d: &OpaqueIntrinsic, inputs: &[u16], outputs: &[u16]) -> Result<(), BindingError> {
    if d.inputs.len() != inputs.len()
        || d.outputs.len() != outputs.len()
        || d.inputs
            .iter()
            .zip(inputs)
            .any(|(a, &b)| a.width != OpaqueBitWidth::Exact(b))
        || d.outputs.iter().zip(outputs).any(|(a, &b)| a.bits != b)
    {
        return Err(BindingError::ContractMismatch);
    }
    Ok(())
}
/// Pure numeric dispatch may be used without selecting any guest policy.
/// All arguments/results are at most 64 bits. Widths and selectors are checked
/// before numerical execution. `None` means a different guest service owns it.
pub fn numerical(d: &OpaqueIntrinsic, args: &[u64]) -> Result<Option<Vec<u64>>, BindingError> {
    let id = d.identity.name.as_str();
    if id == "aarch64.pauth.compute.impdef" {
        if d.identity.revision != 0 || args.len() != 7 {
            return Err(BindingError::ContractMismatch);
        }
        shape(d, &[1, 64, 64, 64, 64, 64, 1], &[64])?;
        validate_values(d, args)?;
        if args[0] == 0 {
            return Ok(Some(vec![0]));
        }
        return Ok(None);
    }
    if !matches!(
        id,
        "aarch64.fp.half.dot"
            | "aarch64.fp.half.multiply_add"
            | "aarch64.fp.bfloat.operation"
            | "aarch64.fp8.dot_add"
            | "aarch64.fp.atomic.operation"
    ) {
        return Ok(None);
    }
    if d.identity.revision != 0 || args.len() != d.inputs.len() {
        return Err(BindingError::ContractMismatch);
    }
    validate_values(d, args)?;
    if d.volatile
        || !d.registers.is_empty()
        || d.memory != architectura_core::OpaqueMemoryBehavior::None
        || d.faults != architectura_core::OpaqueFaultBehavior::None
        || d.control != architectura_core::OpaqueControlBehavior::FallThrough
    {
        return Err(BindingError::ContractMismatch);
    }
    let result = match id {
        "aarch64.fp.half.dot" => {
            shape(d, &[32, 32, 32], &[64])?;
            crate::arm64::fp_values::half_dot(args[0] as u32, args[1] as u32, args[2] as u32)
        }
        "aarch64.fp.half.multiply_add" => {
            shape(d, &[16, 32, 32, 16, 16], &[64])?;
            crate::arm64::fp_values::half_multiply_add(
                args[0] as u16,
                args[1] as u32,
                args[2] as u32,
                args[3] as u16,
                args[4] as u16,
            )
            .ok_or(BindingError::InvalidValue)?
        }
        "aarch64.fp.bfloat.operation" => {
            if args.len() != 6 {
                return Err(BindingError::ContractMismatch);
            }
            let (acc, source) = match args[0] {
                8 => (32, 32),
                9 => (32, 16),
                0..=7 | 10..=11 => (16, 16),
                _ => return Err(BindingError::InvalidValue),
            };
            shape(d, &[8, 16, 32, acc, source, source], &[64])?;
            crate::arm64::fp_values::bfloat_operation(
                args[0] as u8,
                args[1] as u16,
                args[2] as u32,
                args[3] as u32,
                args[4] as u32,
                args[5] as u32,
            )
            .ok_or(BindingError::InvalidValue)?
        }
        "aarch64.fp8.dot_add" => {
            if args.len() != 6 || d.outputs.len() != 1 || !matches!(args[0], 1 | 2 | 4 | 8) {
                return Err(BindingError::ContractMismatch);
            }
            let bits = d.outputs[0].bits;
            let source = args[0] as u16 * 8;
            shape(d, &[8, 32, 64, bits, source, source], &[bits])?;
            crate::arm64::fp_values::fp8_dot_add(
                bits,
                args[0] as u8,
                args[1] as u32,
                args[2],
                args[3] as u32,
                args[4],
                args[5],
            )
            .map_err(|_| BindingError::InvalidValue)? as u64
        }
        _ => {
            if args.len() != 5 || d.outputs.len() != 1 {
                return Err(BindingError::ContractMismatch);
            }
            let bits = d.outputs[0].bits;
            shape(d, &[8, 1, 32, bits, bits], &[bits])?;
            crate::arm64::fp_values::atomic_operation(
                args[0] as u8,
                args[1] != 0,
                bits,
                args[2] as u32,
                args[3],
                args[4],
            )
            .ok_or(BindingError::InvalidValue)?
        }
    };
    Ok(Some(vec![result]))
}
fn validate_values(d: &OpaqueIntrinsic, args: &[u64]) -> Result<(), BindingError> {
    for (input, &value) in d.inputs.iter().zip(args) {
        match input.width {
            OpaqueBitWidth::Exact(64) => {}
            OpaqueBitWidth::Exact(bits @ 1..=63) if value >> bits == 0 => {}
            _ => return Err(BindingError::InvalidValue),
        }
    }
    Ok(())
}
impl Bindings {
    /// Guest execution controls for the configured streaming state.
    pub fn effective_fpcr(&self, fpcr: u32) -> u32 {
        self.effective_fpcr_at(fpcr, self.scalable.streaming)
    }

    /// Guest execution controls with the live value of PSTATE.SM.
    pub fn effective_fpcr_at(&self, mut fpcr: u32, streaming: bool) -> u32 {
        if !self.afp {
            fpcr &= !7;
        }
        if self.fp_traps_suppressed(streaming) == Some(true) {
            fpcr &= !super::fp_exception::TRAP_ENABLE_MASK;
        }
        fpcr
    }

    /// Arm FPProcessException checks FEAT_SME, PSTATE.SM and IsFullA64Enabled.
    pub fn fp_traps_suppressed(&self, streaming: bool) -> Option<bool> {
        if self.scalable.sme_implemented && streaming {
            self.scalable.full_a64_enabled.map(|enabled| !enabled)
        } else {
            Some(false)
        }
    }
    /// Permissions bits: SVE, SME, SIMD, FA64, ZT0, halted, IsSVEEnabled.
    /// Both lengths and every permission/feature are explicit; no feature is
    /// implied by a newer feature's bit. SM is read from architectural storage.
    pub fn configured(
        vl: u16,
        svl: u16,
        features: u64,
        permissions: u8,
        access_fault: Option<architectura_core::FaultKind>,
    ) -> Result<Self, BindingError> {
        if features
            .checked_shr(FEATURE_NAMES.len() as u32)
            .unwrap_or(0)
            != 0
            || permissions & 128 != 0
        {
            return Err(BindingError::InvalidValue);
        }
        let vl = crate::arm64::sve::VectorLength::new(vl).map_err(BindingError::Scalable)?;
        let svl = crate::arm64::sve::VectorLength::new(svl).map_err(BindingError::Scalable)?;
        if !svl.bits().is_power_of_two() {
            return Err(BindingError::Scalable(
                crate::arm64::sve::ScalableStateError::InvalidStreamingVectorLength,
            ));
        }
        let f = |n: u32| features & (1u64 << n) != 0u64;
        let p = |n: u32| Some(permissions & (1u8 << n) != 0u8);
        Ok(Self {
            features,
            fpcr: 0,
            scalable: crate::arm64::sve::ScalableState {
                non_streaming_vl: vl,
                streaming_vl: svl,
                streaming: false,
                sve_implemented: f(0),
                sme_implemented: f(1),
                sve2_implemented: f(2),
                sve2p1_implemented: f(3),
                sme2_implemented: f(4),
                sme2p2_implemented: f(6),
                lut_implemented: f(7),
                fp8_implemented: f(9),
                ssve_aes_implemented: f(10),
                ssve_fexpa_implemented: f(11),
                sve_access: p(0),
                sme_access: p(1),
                full_a64_enabled: p(3),
            },
            storage: crate::arm64::sme_storage::StorageAccess {
                svl,
                sme_implemented: f(1),
                sme2_implemented: f(4),
                sme2p1_implemented: f(5),
                lut_v2_implemented: f(8),
                i16i64_implemented: f(12),
                f16f16_implemented: f(13),
                f64f64_implemented: f(14),
                b16b16_implemented: f(15),
                bf16_implemented: f(16),
                mop4_implemented: f(17),
                tmop_implemented: f(18),
                i16i32_implemented: f(19),
                f8f16_implemented: f(20),
                f8f32_implemented: f(21),
                allowed: p(1),
                zt0_allowed: p(4),
                halted: p(5),
            },
            simd_access: p(2),
            simd_access_syndrome: None,
            simd_sve_enabled: permissions & 64 != 0,
            afp: f(22),
            ebf16: f(23),
            sve2p2: false,
            bit_permute: crate::arm64::sve::BitPermuteFeatures::default(),
            chkfeat: ChkfeatState::default(),
            sve2p3: f(24),
            sme2p3: f(25),
            access_fault,
        })
    }
    /// Configure SVE2.2 independently of the scalar C ABI feature mask.
    pub fn with_sve2p2(mut self, implemented: bool) -> Self {
        self.sve2p2 = implemented;
        self
    }

    pub fn with_bit_permute(mut self, features: crate::arm64::sve::BitPermuteFeatures) -> Self {
        self.bit_permute = features;
        self
    }

    pub fn with_chkfeat(mut self, state: ChkfeatState) -> Self {
        self.chkfeat = state;
        self
    }

    pub fn has_feature(&self, name: &str) -> bool {
        match name {
            "SVE2p2" => return self.sve2p2,
            "SVE_BitPerm" => return self.bit_permute.sve,
            "SSVE_BitPerm" => return self.bit_permute.streaming,
            _ => {}
        }
        FEATURE_NAMES
            .iter()
            .position(|&candidate| candidate == name)
            .is_some_and(|bit| self.features & (1 << bit) != 0)
    }
    pub fn fault(&self, error: &BindingError) -> Option<architectura_core::FaultKind> {
        use crate::arm64::sme_storage::StorageAccessError as Z;
        use crate::arm64::sve::ScalableStateError as S;
        match error {
            BindingError::FeatureUnavailable
            | BindingError::Scalable(S::FeatureUnavailable)
            | BindingError::Storage(Z::Unavailable) => {
                Some(crate::arm64::programs::AARCH64_UNDEFINED_INSTRUCTION)
            }
            BindingError::AccessTrap
            | BindingError::Scalable(S::AccessTrap | S::NotStreaming | S::StreamingTrap)
            | BindingError::Storage(
                Z::AccessTrap | Z::InactiveZA | Z::NotStreaming | Z::NonDebug,
            ) => self.access_fault,
            _ => None,
        }
    }
    /// Resolve a known scalar query. Memory, system and exception-delivery
    /// services retain their complete descriptors for the guest's own runtime.
    pub fn invoke(
        &self,
        d: &OpaqueIntrinsic,
        args: &[u64],
    ) -> Result<Option<Vec<u64>>, BindingError> {
        if let Some(result) = numerical(d, args)? {
            return Ok(Some(result));
        }
        let id = d.identity.name.as_str();
        if !matches!(
            id,
            "aarch64.sve.vector_length"
                | "aarch64.simd.write_extent"
                | "aarch64.sme.storage_access"
                | "aarch64.sme.system_access"
                | "aarch64.sve.v23.access"
                | "aarch64.sme.luti6.access"
                | "aarch64.fp.bfloat.controls"
                | "aarch64.fp.bfloat.arithmetic.controls"
                | "aarch64.fp.sign.controls"
                | "aarch64.sve.fp.compare.controls"
                | "aarch64.fp.round.controls"
                | "aarch64.fp.minmax.underflow_enabled"
                | "aarch64.fp.estimate.increased_precision"
                | "aarch64.fp.bfloat.access"
                | "aarch64.fp.half.widening.access"
                | "aarch64.fp.matrix.access"
                | "aarch64.fp8.arithmetic.access"
                | "aarch64.fp8.access"
                | "aarch64.fp.scale.access"
                | "aarch64.fp.misc.access"
                | "aarch64.simd.lut.access"
                | "aarch64.sve.aes2.access"
                | "aarch64.sve.lrcpc.access"
                | "aarch64.release_scope.enabled"
                | "aarch64.release_scope.marker"
                | "aarch64.system.chkfeat.gcs_enabled"
        ) {
            return Ok(None);
        }
        if d.identity.revision != 0 || args.len() != d.inputs.len() {
            return Err(BindingError::ContractMismatch);
        }
        validate_values(d, args)?;
        let result = match id {
            "aarch64.system.chkfeat.gcs_enabled" => {
                shape(d, &[], &[1])?;
                u64::from(self.chkfeat.implemented && self.chkfeat.gcs_enabled)
            }
            "aarch64.sve.lrcpc.access" => {
                shape(d, &[], &[16])?;
                if !self.has_feature("SVE_LRCPC") {
                    return Err(BindingError::FeatureUnavailable);
                }
                let vl = self
                    .scalable
                    .vector_length(crate::arm64::sve::AccessKind::NonStreaming)
                    .map_err(BindingError::Scalable)?
                    .bits();
                if vl < 256 {
                    return Err(BindingError::FeatureUnavailable);
                }
                u64::from(vl)
            }
            "aarch64.release_scope.enabled" => {
                shape(d, &[], &[1])?;
                u64::from(self.has_feature("RLCS"))
            }
            "aarch64.release_scope.marker" => {
                shape(d, &[1, 2], &[])?;
                if crate::arm64::release_scope::ReleaseScopeHint::from_marker(args[1]).is_none() {
                    return Err(BindingError::InvalidValue);
                }
                // The concrete executor has one PE. A concurrency model
                // consumes this marker with arm64::release_scope.
                return Ok(Some(Vec::new()));
            }
            "aarch64.sve.aes2.access" => {
                shape(d, &[], &[])?;
                if !self.has_feature("SVE_AES2") {
                    return Err(BindingError::FeatureUnavailable);
                }
                return Ok(Some(Vec::new()));
            }
            "aarch64.fp.round.controls" => {
                shape(d, &[32], &[3])?;
                crate::arm64::fp_round::controls(
                    args[0] as u32,
                    Some(self.afp),
                    self.fp_traps_suppressed(self.scalable.streaming),
                )
                .map_err(|_| BindingError::MissingPolicy)? as u64
            }
            "aarch64.fp.minmax.underflow_enabled" => {
                shape(d, &[1], &[1])?;
                crate::arm64::fp_minmax::underflow_enabled(
                    args[0] != 0,
                    self.fp_traps_suppressed(self.scalable.streaming),
                )
                .map_err(|_| BindingError::MissingPolicy)? as u64
            }
            "aarch64.fp.estimate.increased_precision" => {
                shape(d, &[1], &[1])?;
                u64::from(args[0] != 0 && self.has_feature("RPRES"))
            }
            "aarch64.fp.sign.controls" => {
                shape(d, &[32], &[2])?;
                return Ok(Some(vec![crate::arm64::fp_sign::controls(
                    args[0] as u32,
                    Some(self.afp),
                    self.fp_traps_suppressed(self.scalable.streaming),
                )
                .map_err(|_| BindingError::MissingPolicy)?
                    as u64]));
            }
            "aarch64.sve.fp.compare.controls" => {
                shape(d, &[32], &[32])?;
                u64::from(if self.afp {
                    args[0] as u32
                } else {
                    args[0] as u32 & !7
                })
            }
            "aarch64.fp.bfloat.access" | "aarch64.fp.half.widening.access" => {
                shape(d, &[16], &[])?;
                let flags = args[0] as u16;
                if flags & !0x307 != 0 || flags & 7 == 0 {
                    return Err(BindingError::InvalidValue);
                }
                if id == "aarch64.fp.half.widening.access" {
                    if !(if flags & 256 != 0 {
                        self.has_feature("FHM")
                    } else {
                        self.scalable.sve2_implemented
                            || self.scalable.sme2_implemented && self.scalable.streaming
                    }) {
                        return Err(BindingError::FeatureUnavailable);
                    }
                } else {
                    if flags & 1 != 0 && !self.has_feature("BF16") {
                        return Err(BindingError::FeatureUnavailable);
                    }
                    if flags & 2 != 0 && !self.has_feature("SVE_B16B16") {
                        return Err(BindingError::FeatureUnavailable);
                    }
                    if flags & 4 != 0 && !self.has_feature("SVE_BFSCALE") {
                        return Err(BindingError::FeatureUnavailable);
                    }
                }
                self.check_simd_access()?;
                return Ok(Some(Vec::new()));
            }
            "aarch64.simd.lut.access" => {
                shape(d, &[8], &[])?;
                if !matches!(args[0], 2 | 4) {
                    return Err(BindingError::InvalidValue);
                }
                if !self.has_feature("AdvSIMD") || !self.has_feature("LUT") {
                    return Err(BindingError::FeatureUnavailable);
                }
                self.check_simd_access()?;
                return Ok(Some(Vec::new()));
            }
            "aarch64.fp8.access" => {
                shape(d, &[8], &[])?;
                if !self.has_feature("FPMR") || !self.has_feature("FP8") {
                    return Err(BindingError::FeatureUnavailable);
                }
                self.check_simd_access()?;
                match args[0] {
                    0 => {}
                    1 => {
                        self.scalable
                            .vector_length(crate::arm64::sve::AccessKind::Fp8)
                            .map_err(BindingError::Scalable)?;
                    }
                    2 => {
                        if !self.storage.f8f16_implemented {
                            return Err(BindingError::FeatureUnavailable);
                        }
                    }
                    _ => return Err(BindingError::InvalidValue),
                }
                return Ok(Some(Vec::new()));
            }
            "aarch64.fp8.arithmetic.access" => {
                shape(d, &[16, 1], &[16])?;
                let flags = args[0];
                let family = (flags & 255) as usize;
                let mode = flags >> 8 & 3;
                if family > 4 || mode > 2 || flags & !0xfff != 0 {
                    return Err(BindingError::InvalidValue);
                }
                if !self.has_feature("FPMR") {
                    return Err(BindingError::FeatureUnavailable);
                }
                self.check_simd_access()?;
                let feature = ["F8FMA", "F8DP2", "F8DP4", "F8MM4", "F8MM8"][family];
                let mut state = self.scalable;
                state.streaming = args[1] != 0;
                if mode == 2 {
                    if !(if flags & 2048 != 0 {
                        self.storage.f8f32_implemented
                    } else {
                        self.storage.f8f16_implemented
                    }) {
                        return Err(BindingError::FeatureUnavailable);
                    }
                    state
                        .vector_length(crate::arm64::sve::AccessKind::StreamingLength)
                        .map_err(BindingError::Scalable)?
                        .bits()
                        .into()
                } else {
                    if !self.has_feature(feature) {
                        return Err(BindingError::FeatureUnavailable);
                    }
                    if mode == 0 {
                        128
                    } else {
                        let kind = if family >= 3
                            || state.streaming
                                && !self.has_feature(
                                    ["SSVE_FP8FMA", "SSVE_FP8DOT2", "SSVE_FP8DOT4"][family],
                                ) {
                            crate::arm64::sve::AccessKind::NonStreaming
                        } else {
                            crate::arm64::sve::AccessKind::Current
                        };
                        state
                            .vector_length(kind)
                            .map_err(BindingError::Scalable)?
                            .bits()
                            .into()
                    }
                }
            }
            "aarch64.fp.matrix.access" => {
                shape(d, &[16, 16, 8, 1], &[16])?;
                let feature = match (args[0], args[1], args[2]) {
                    (16, 32, 2) => "F16F32DOT",
                    (16, 16, 0 | 1) => "F16MM",
                    (16, 32, 0 | 1) => "F16F32MM",
                    (32, 32, 1) => "F32MM",
                    (64, 64, 1) => "F64MM",
                    (16, 16, 3) => "SVE_B16MM",
                    _ => return Err(BindingError::InvalidValue),
                };
                if !self.has_feature(feature) {
                    return Err(BindingError::FeatureUnavailable);
                }
                self.check_simd_access()?;
                if matches!(args[2], 0 | 2) {
                    128
                } else {
                    let mut state = self.scalable;
                    state.streaming = args[3] != 0;
                    state
                        .vector_length(crate::arm64::sve::AccessKind::NonStreaming)
                        .map_err(BindingError::Scalable)?
                        .bits()
                        .into()
                }
            }
            "aarch64.fp.scale.access" => {
                shape(d, &[16], &[])?;
                let flags = args[0];
                let mode = flags >> 8;
                if mode > 2 || flags & !0x303 != 0 {
                    return Err(BindingError::InvalidValue);
                }
                if flags & 2 != 0 && !self.has_feature("FP8") {
                    return Err(BindingError::FeatureUnavailable);
                }
                if flags & 1 != 0
                    && !(if mode == 2 {
                        self.storage.b16b16_implemented
                    } else {
                        self.has_feature("SVE_B16B16")
                    })
                {
                    return Err(BindingError::FeatureUnavailable);
                }
                self.check_simd_access()?;
                return Ok(Some(Vec::new()));
            }
            "aarch64.fp.misc.access" => {
                shape(d, &[8, 16], &[])?;
                if !matches!(args[1], 16 | 32 | 64) || args[0] & !7 != 0 {
                    return Err(BindingError::InvalidValue);
                }
                if args[0] & 4 != 0 {
                    if !self.has_feature("FAMINMAX") || args[1] == 16 && !self.has_feature("FP16") {
                        return Err(BindingError::FeatureUnavailable);
                    }
                } else if args[0] & 1 != 0 {
                    if !self.sme2p3 {
                        return Err(BindingError::FeatureUnavailable);
                    }
                    self.scalable
                        .vector_length(crate::arm64::sve::AccessKind::StreamingGroup)
                        .map_err(BindingError::Scalable)?;
                } else if !(self.scalable.sve2_implemented
                    || self.scalable.sme2_implemented && self.scalable.streaming)
                {
                    return Err(BindingError::FeatureUnavailable);
                }
                self.check_simd_access()?;
                return Ok(Some(Vec::new()));
            }
            "aarch64.sve.vector_length" => {
                use crate::arm64::sve::AccessKind;
                shape(d, &[8], &[16])?;
                let kind = AccessKind::try_from(args[0] as u8).map_err(BindingError::Scalable)?;
                let length = if kind == AccessKind::BitPermute {
                    self.scalable.bit_permute_vector_length(self.bit_permute)
                } else {
                    self.scalable.vector_length_with_sve2p2(kind, self.sve2p2)
                };
                length.map_err(BindingError::Scalable)?.bits().into()
            }
            "aarch64.simd.write_extent" => {
                shape(d, &[], &[16])?;
                // IsSVEEnabled does not call CheckSVEEnabled and cannot trap.
                if !self.simd_sve_enabled {
                    128
                } else if self.scalable.streaming {
                    self.scalable.streaming_vl.bits().into()
                } else {
                    self.scalable.non_streaming_vl.bits().into()
                }
            }
            "aarch64.sme.system_access" => {
                shape(d, &[1, 2], &[1])?;
                crate::arm64::sme::SystemAccess {
                    sme_implemented: self.scalable.sme_implemented,
                    sme2_implemented: self.scalable.sme2_implemented,
                    allowed: self.scalable.sme_access,
                }
                .resolve()
                .map_err(BindingError::Scalable)? as u64
            }
            "aarch64.sme.storage_access" => {
                if args.len() != 3 {
                    return Err(BindingError::ContractMismatch);
                }
                let width = match d.inputs[0].width {
                    OpaqueBitWidth::Exact(w @ (8 | 16 | 32)) => w,
                    _ => return Err(BindingError::ContractMismatch),
                };
                shape(d, &[width, 1, 1], &[16])?;
                self.storage
                    .resolve_requirements(args[0] as u32, args[1] != 0, args[2] != 0)
                    .map_err(BindingError::Storage)?
                    .bits()
                    .into()
            }
            "aarch64.sve.v23.access" => {
                shape(d, &[32, 1], &[16])?;
                let mut state = self.scalable;
                state.streaming = args[1] != 0;
                if !(self.sve2p3 || self.sme2p3 && state.streaming) {
                    return Err(BindingError::FeatureUnavailable);
                }
                let _vl = state
                    .vector_length(crate::arm64::sve::AccessKind::Current)
                    .map_err(BindingError::Scalable)?
                    .bits();
                #[cfg(feature = "arm64")]
                {
                    let vl = _vl;
                    let bytes = (args[0] as u32).to_le_bytes();
                    let i = farm64::Decoder::new(&bytes, 0, farm64::DecoderOptions::NONE).decode();
                    match i.code() {
                        farm64::Code::SveLuti6B => {
                            state
                                .vector_length(crate::arm64::sve::AccessKind::NonStreaming)
                                .map_err(BindingError::Scalable)?;
                            if vl < 256 {
                                return Err(BindingError::FeatureUnavailable);
                            }
                        }
                        farm64::Code::SveLuti6H if vl < 512 => {
                            return Err(BindingError::FeatureUnavailable)
                        }
                        farm64::Code::SveLuti6H
                        | farm64::Code::SveAddqp
                        | farm64::Code::SveAddsubp
                        | farm64::Code::SveSubpPred
                        | farm64::Code::SveFcvtzsn
                        | farm64::Code::SveFcvtzun
                        | farm64::Code::SveShiftNarrowMulti => {}
                        _ => return Err(BindingError::ContractMismatch),
                    }
                    u64::from(vl)
                }
                #[cfg(not(feature = "arm64"))]
                {
                    return Err(BindingError::MissingPolicy);
                }
            }
            "aarch64.sme.luti6.access" => {
                shape(d, &[32, 1, 1], &[16])?;
                if !self.sme2p3 {
                    return Err(BindingError::FeatureUnavailable);
                }
                #[cfg(not(feature = "arm64"))]
                {
                    return Err(BindingError::MissingPolicy);
                }
                #[cfg(feature = "arm64")]
                {
                    let bytes = (args[0] as u32).to_le_bytes();
                    let i = farm64::Decoder::new(&bytes, 0, farm64::DecoderOptions::NONE).decode();
                    let zt = match i.code() {
                        farm64::Code::SmeLuti6Single | farm64::Code::SmeLuti6Zt => true,
                        farm64::Code::SmeLuti6 | farm64::Code::SmeLuti6Consec => false,
                        _ => return Err(BindingError::ContractMismatch),
                    };
                    let requirements = u32::from(
                        crate::arm64::sme_storage::REQUIRE_STREAMING
                            | crate::arm64::sme_storage::REQUIRE_SME2,
                    ) | if zt {
                        u32::from(crate::arm64::sme_storage::REQUIRE_ZT0)
                    } else {
                        0
                    };
                    let vl = self
                        .storage
                        .resolve_requirements(requirements, args[1] != 0, args[2] != 0)
                        .map_err(BindingError::Storage)?
                        .bits();
                    if !zt && vl < 512 {
                        return Err(BindingError::FeatureUnavailable);
                    }
                    vl.into()
                }
            }
            _ => {
                shape(d, &[32], &[32])?;
                let mut fpcr = args[0] as u32;
                if !self.afp {
                    fpcr &= !7;
                }
                if id == "aarch64.fp.bfloat.arithmetic.controls" && !self.ebf16 {
                    fpcr &= !(1 << 13);
                }
                if self.fp_traps_suppressed(self.scalable.streaming) != Some(false) {
                    fpcr &= !(1 << 11);
                }
                fpcr.into()
            }
        };
        Ok(Some(vec![result]))
    }
    pub fn check_simd_access(&self) -> Result<(), BindingError> {
        permission(self.simd_access)
    }

    /// Resolve the Advanced SIMD streaming check after checking FP access.
    pub(crate) fn check_streaming_simd(&self, streaming: bool) -> Result<(), BindingError> {
        if self.scalable.sme_implemented && streaming {
            match self.scalable.full_a64_enabled {
                Some(true) => Ok(()),
                Some(false) => Err(BindingError::Scalable(
                    crate::arm64::sve::ScalableStateError::StreamingTrap,
                )),
                None => Err(BindingError::MissingPolicy),
            }
        } else {
            Ok(())
        }
    }
}
