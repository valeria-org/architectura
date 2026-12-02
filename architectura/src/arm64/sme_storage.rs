//! SME ZA/ZT storage operations and their explicit access requirements.
//! The `aarch64.sme.storage_access` descriptor and its clamped-SVL prelude are
//! authored in `semantics/arm64/sme_common.asem`; this module keeps the guest
//! binding (`StorageAccess`) and decoded-form route selection.
use architectura_core::SemProgram;

pub const ACCESS_QUERY_ID: &str = "aarch64.sme.storage_access";
pub const ZERO_UPPER_CHOICE_KEY: u64 = 0x534d_455a_4552_4f55;
pub const REQUIRE_ZA: u8 = 1;
pub const REQUIRE_STREAMING: u8 = 2;
pub const REQUIRE_ZT0: u8 = 4;
pub const REQUIRE_DEBUG: u8 = 8;
pub const REQUIRE_LUT_V2: u8 = 16;
pub const REQUIRE_SME2P1: u8 = 32;
pub const REQUIRE_SME2: u8 = 64;
pub const REQUIRE_I16I64: u8 = 128;
pub const REQUIRE_F16F16: u16 = 256;
pub const REQUIRE_F64F64: u16 = 512;
pub const REQUIRE_B16B16: u16 = 1024;
pub const REQUIRE_HALF_FP: u16 = 2048;
pub const REQUIRE_F8F16: u16 = 4096;
pub const REQUIRE_BF16: u16 = 8192;
pub const REQUIRE_MOP4: u32 = 16384;
pub const REQUIRE_TMOP: u32 = 32768;
pub const REQUIRE_I16I32: u32 = 65536;
pub const REQUIRE_F8F32: u32 = 131072;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StorageAccess {
    pub svl: crate::arm64::sve::VectorLength,
    pub sme_implemented: bool,
    pub sme2_implemented: bool,
    pub lut_v2_implemented: bool,
    pub sme2p1_implemented: bool,
    pub i16i64_implemented: bool,
    pub f16f16_implemented: bool,
    pub f64f64_implemented: bool,
    pub b16b16_implemented: bool,
    pub bf16_implemented: bool,
    pub mop4_implemented: bool,
    pub tmop_implemented: bool,
    pub i16i32_implemented: bool,
    pub f8f16_implemented: bool,
    pub f8f32_implemented: bool,
    pub allowed: Option<bool>,
    pub zt0_allowed: Option<bool>,
    pub halted: Option<bool>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageAccessError {
    InvalidRequirements,
    Unavailable,
    MissingBinding,
    AccessTrap,
    InactiveZA,
    NotStreaming,
    NonDebug,
    InvalidSVL,
}
impl StorageAccess {
    pub fn resolve(
        self,
        requirements: u8,
        streaming: bool,
        za_enabled: bool,
    ) -> Result<crate::arm64::sve::VectorLength, StorageAccessError> {
        self.resolve_extended(u16::from(requirements), streaming, za_enabled)
    }
    pub fn resolve_extended(
        self,
        requirements: u16,
        streaming: bool,
        za_enabled: bool,
    ) -> Result<crate::arm64::sve::VectorLength, StorageAccessError> {
        self.resolve_requirements(u32::from(requirements), streaming, za_enabled)
    }
    pub fn resolve_requirements(
        self,
        requirements: u32,
        streaming: bool,
        za_enabled: bool,
    ) -> Result<crate::arm64::sve::VectorLength, StorageAccessError> {
        use StorageAccessError::*;
        if requirements & !0x3ffff != 0 {
            return Err(InvalidRequirements);
        }
        if !self.sme_implemented
            || requirements & u32::from(REQUIRE_SME2) != 0 && !self.sme2_implemented
            || requirements & u32::from(REQUIRE_I16I64) != 0 && !self.i16i64_implemented
            || requirements & u32::from(REQUIRE_ZT0) != 0 && !self.sme2_implemented
            || requirements & u32::from(REQUIRE_LUT_V2) != 0 && !self.lut_v2_implemented
            || requirements & u32::from(REQUIRE_SME2P1) != 0 && !self.sme2p1_implemented
            || requirements & u32::from(REQUIRE_F16F16) != 0 && !self.f16f16_implemented
            || requirements & u32::from(REQUIRE_F64F64) != 0 && !self.f64f64_implemented
            || requirements & u32::from(REQUIRE_B16B16) != 0 && !self.b16b16_implemented
            || requirements & u32::from(REQUIRE_BF16) != 0 && !self.bf16_implemented
            || requirements & REQUIRE_MOP4 != 0 && !self.mop4_implemented
            || requirements & REQUIRE_TMOP != 0 && !self.tmop_implemented
            || requirements & REQUIRE_I16I32 != 0 && !self.i16i32_implemented
            || requirements & REQUIRE_F8F32 != 0 && !self.f8f32_implemented
            || requirements & u32::from(REQUIRE_F8F16) != 0 && !self.f8f16_implemented
            || requirements & u32::from(REQUIRE_HALF_FP) != 0
                && !(self.f16f16_implemented || self.f8f16_implemented)
        {
            return Err(Unavailable);
        }
        if requirements & u32::from(REQUIRE_DEBUG) != 0 {
            match self.halted {
                None => return Err(MissingBinding),
                Some(false) => return Err(NonDebug),
                Some(true) => {}
            }
        }
        match self.allowed {
            None => return Err(MissingBinding),
            Some(false) => return Err(AccessTrap),
            Some(true) => {}
        }
        if requirements & u32::from(REQUIRE_STREAMING) != 0 && !streaming {
            return Err(NotStreaming);
        }
        if requirements & (u32::from(REQUIRE_ZA) | u32::from(REQUIRE_ZT0)) != 0 && !za_enabled {
            return Err(InactiveZA);
        }
        if requirements & u32::from(REQUIRE_ZT0) != 0 {
            match self.zt0_allowed {
                None => return Err(MissingBinding),
                Some(false) => return Err(AccessTrap),
                Some(true) => {}
            }
        }
        if !self.svl.bits().is_power_of_two() {
            return Err(InvalidSVL);
        }
        Ok(self.svl)
    }
}
/// Decoded-form selection for the generated `semantics/arm64/sme_storage.asem`
/// routes. Tile masks, offsets and slice registers are read by the programs;
/// only the encoding shape picks a route.
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    use farm64::Code;
    const INSERT: [&str; 8] = [
        "MOVT.zt0.x.0",
        "MOVT.zt0.x.1",
        "MOVT.zt0.x.2",
        "MOVT.zt0.x.3",
        "MOVT.zt0.x.4",
        "MOVT.zt0.x.5",
        "MOVT.zt0.x.6",
        "MOVT.zt0.x.7",
    ];
    const EXTRACT: [&str; 8] = [
        "MOVT.x.zt0.0",
        "MOVT.x.zt0.1",
        "MOVT.x.zt0.2",
        "MOVT.x.zt0.3",
        "MOVT.x.zt0.4",
        "MOVT.x.zt0.5",
        "MOVT.x.zt0.6",
        "MOVT.x.zt0.7",
    ];
    const VECTOR: [&str; 4] = [
        "MOVT.zt0.z.0",
        "MOVT.zt0.z.1",
        "MOVT.zt0.z.2",
        "MOVT.zt0.z.3",
    ];
    // ZERO ZA.D[Wv, off..]: insn<17:15> selects span and vector-group count.
    const ARRAY: [&str; 8] = [
        "ZERO.za.0",
        "ZERO.za.1",
        "ZERO.za.2",
        "ZERO.za.3",
        "ZERO.za.4",
        "ZERO.za.5",
        "ZERO.za.6",
        "ZERO.za.7",
    ];
    let index = (insn.word() >> 12) as usize;
    let route = match insn.code() {
        Code::SmeZeroMask => "ZERO.mask",
        Code::SmeZeroArray => ARRAY[(insn.word() >> 15) as usize & 7],
        Code::SmeZeroZt0 => "ZERO.zt0",
        Code::SmeMovtZt0X => INSERT[index & 7],
        Code::SmeMovtXZt0 => EXTRACT[index & 7],
        Code::SmeMovtZt0Z => VECTOR[index & 3],
        _ => return None,
    };
    crate::arm64::programs::sme_storage::program_for(route)
}
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    crate::arm64::programs::sme_storage::program_for(match name {
        "ZERO" => "ZERO.mask",
        "MOVT" => "MOVT.zt0.z.0",
        _ => return None,
    })
}
