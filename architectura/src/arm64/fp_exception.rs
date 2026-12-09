//! Ordered exception trace used by revision-1 reciprocal state boundaries.
//!
//! `FRECPX`, `FRECPE` and `FRSQRTE` pass their original source and this packed
//! trace. Each lane occupies 32 bits, in increasing lane order. Its four bytes
//! describe input-denormal processing, the primary exception, inexact, and an
//! unconditional underflow flag. The final stage is an FPSR update and cannot
//! trap, even with FPCR.UFE set. AH suppresses all four stages. FP16 lanes
//! never carry input-denormal (IDC) events: FPUnpack raises InputDenorm only
//! for single and double precision, and FZ16 flushes half inputs silently.
//! An eight-lane FP16 trace (256 bits) is validated as two four-lane groups.
//!
//! With no matching enabled exception, the boundary must preserve FPSR: the
//! program performs its sticky update explicitly after successful return.
//! Otherwise the boundary retains the guest's implementation-defined trapping
//! and accumulation policy, including SME state. No host policy is assumed.

use super::{
    gcs::exception_transition::{controls::Regime, EntryRequest, Vector},
    unprivileged::ExceptionLevel::{self, El0, El1, El2},
};

/// Version of the reciprocal unary and refinement `.effects` trace contracts.
/// Their identities select different validated layouts below.
pub const TRACE_REVISION: u32 = 1;
/// Architectural cumulative exception bits; QC and other FPSR bits are preserved.
pub const CUMULATIVE_MASK: u32 = 0x9f;
/// FPCR.{IDE, IXE, UFE, OFE, DZE, IOE}, at the FPSR flag positions plus eight.
pub const TRAP_ENABLE_MASK: u32 = CUMULATIVE_MASK << 8;

/// Trapped IEEE exceptions in the corresponding FPSR and ESR bit positions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrappedExceptions(u8);

impl TrappedExceptions {
    pub const fn from_bits(bits: u8) -> Option<Self> {
        if bits == 0 || bits & !(CUMULATIVE_MASK as u8) != 0 {
            None
        } else {
            Some(Self(bits))
        }
    }

    pub const fn bits(self) -> u8 {
        self.0
    }
}

/// A scalar exception always uses `Valid`. A vector implementation can
/// instead report TFV clear and an arbitrary value in the six cause fields.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SyndromeFlags {
    #[default]
    Valid,
    VectorUnknown(u8),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TrapEntry {
    pub flags: SyndromeFlags,
    /// Implementation's chosen value of the AArch64 UNKNOWN VECITR field.
    pub vecitr: u8,
    /// Optional choice for arbitrary FAR. None retains the old value.
    pub far: Option<u64>,
    pub zero_saved_btype: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrapEntryError {
    InvalidSyndromeFields,
    SourceWidth(ExceptionLevel),
    TargetWidth(ExceptionLevel),
}

impl TrapEntry {
    /// Route AArch64_FPTrappedException after the FP trace selects a trap.
    pub fn resolve(
        self,
        regime: Regime,
        source: ExceptionLevel,
        address: u64,
        trapped: TrappedExceptions,
    ) -> Result<(ExceptionLevel, EntryRequest), TrapEntryError> {
        if !regime.aarch64(source) {
            return Err(TrapEntryError::SourceWidth(source));
        }
        let target = match source {
            El0 if regime.el2_enabled && regime.hcr_tge => El2,
            El0 | El1 => El1,
            higher => higher,
        };
        if !regime.aarch64(target) {
            return Err(TrapEntryError::TargetWidth(target));
        }
        let (tfv, causes) = match self.flags {
            SyndromeFlags::Valid => (1, trapped.bits()),
            SyndromeFlags::VectorUnknown(value) => (0, value),
        };
        if self.vecitr > 7 || causes & !(CUMULATIVE_MASK as u8) != 0 {
            return Err(TrapEntryError::InvalidSyndromeFields);
        }
        let esr = (0x2c << 26)
            | (1 << 25)
            | (tfv << 23)
            | (u64::from(self.vecitr) << 8)
            | u64::from(causes);
        Ok((
            target,
            EntryRequest {
                vector: Vector::Synchronous,
                preferred_return: address,
                esr: Some(esr),
                far: self.far,
                zero_saved_btype: self.zero_saved_btype,
            },
        ))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExceptionStage {
    InputDenormal,
    Primary,
    Inexact,
    UnconditionalUnderflow,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExceptionEvent {
    pub lane: u8,
    pub stage: ExceptionStage,
    /// One architectural FPSR bit, rather than the neutral IEEE flag layout.
    pub flag: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidExceptionTrace;
impl core::fmt::Display for InvalidExceptionTrace {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("invalid reciprocal exception trace width or stage bits")
    }
}
impl core::error::Error for InvalidExceptionTrace {}

/// An enabled exception needs an explicit guest trap/accumulation adapter.
/// This identifies the first such trace event, without choosing when the guest
/// accumulates or traps. No register mutation occurs in the helper.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EnabledException(pub ExceptionEvent);
impl core::fmt::Display for EnabledException {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "enabled FP exception in lane {} at {:?} requires a guest trap policy",
            self.0.lane, self.0.stage
        )
    }
}
impl core::error::Error for EnabledException {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExceptionTrace {
    packed: u128,
    lanes: u8,
}
impl ExceptionTrace {
    /// Validate a scalar or two/four-lane trace, with 32 bits per lane.
    pub fn from_packed(packed: u128, lanes: u8) -> Result<Self, InvalidExceptionTrace> {
        if !matches!(lanes, 1 | 2 | 4) || (lanes < 4 && packed >> (32 * lanes) != 0) {
            return Err(InvalidExceptionTrace);
        }
        for lane in 0..lanes {
            let word = (packed >> (32 * lane)) as u32;
            let bytes = word.to_le_bytes();
            if !matches!(bytes[0], 0 | 0x80)
                || !matches!(bytes[1], 0 | 1 | 2 | 4)
                || !matches!(bytes[2], 0 | 0x10)
                || !matches!(bytes[3], 0 | 8)
            {
                return Err(InvalidExceptionTrace);
            }
        }
        Ok(Self { packed, lanes })
    }

    pub fn events(self) -> impl Iterator<Item = ExceptionEvent> {
        (0..self.lanes * 4).filter_map(move |index| {
            let flag = (self.packed >> (8 * index)) as u8;
            (flag != 0).then_some(ExceptionEvent {
                lane: index / 4,
                stage: [
                    ExceptionStage::InputDenormal,
                    ExceptionStage::Primary,
                    ExceptionStage::Inexact,
                    ExceptionStage::UnconditionalUnderflow,
                ][usize::from(index % 4)],
                flag,
            })
        })
    }

    pub fn raised(self) -> u32 {
        self.events()
            .fold(0, |flags, event| flags | u32::from(event.flag))
    }

    /// Compute the full ordinary sticky result. Reject any matching raw enable
    /// bit instead of guessing SME state or an implementation's trap policy.
    /// A guest adapter that suppresses trapping through SME must resolve that
    /// state explicitly before selecting its accumulation behavior.
    pub fn accumulate_untrapped(self, fpcr: u32, fpsr: u32) -> Result<u32, EnabledException> {
        for event in self.events() {
            if event.stage != ExceptionStage::UnconditionalUnderflow
                && fpcr & (u32::from(event.flag) << 8) != 0
            {
                return Err(EnabledException(event));
            }
        }
        Ok(fpsr | self.raised())
    }
}

/// Stages of revision-1 `aarch64.frecps/frsqrts.effects` boundaries.
/// Both operands are unpacked before NaN processing or finite rounding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefinementStage {
    FirstInputDenormal,
    SecondInputDenormal,
    Primary,
    Inexact,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RefinementEvent {
    pub lane: u8,
    pub stage: RefinementStage,
    pub flag: u8,
}
impl RefinementEvent {
    /// A primary-stage UFC is the FP16 `FZ16` output flush: it updates FPSR
    /// but never traps, even with FPCR.UFE set. Without FZ16 the same flag is
    /// the trappable underflow of an exact tiny result under UFE.
    pub fn is_unconditional(self, fpcr: u32) -> bool {
        self.stage == RefinementStage::Primary && self.flag == 8 && fpcr & (1 << 19) != 0
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EnabledRefinementException(pub RefinementEvent);
impl core::fmt::Display for EnabledRefinementException {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "enabled refinement FP exception in lane {} at {:?} requires a guest trap policy",
            self.0.lane, self.0.stage
        )
    }
}
impl core::error::Error for EnabledRefinementException {}

/// Three-argument refinement boundaries receive first source, second source,
/// and this trace. Each lane has two IDC bytes, IOC/OFC/UFC, then IXC. S/D
/// finite cancellation cannot produce a nonzero subnormal result: two
/// significands have at most 48/106 bits, so their residue near 2 or 3 exceeds
/// min-normal. FP16 (22-bit products) can: such a result is exact, so UFC is
/// raised only by the FZ16 output flush or, without FZ16, under FPCR.UFE.
/// FP16 lanes never carry IDC (FPUnpack raises InputDenorm for S/D only). No
/// DZC stage is possible. AH suppresses every stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RefinementTrace {
    packed: u128,
    lanes: u8,
}
impl RefinementTrace {
    pub fn from_packed(packed: u128, lanes: u8) -> Result<Self, InvalidExceptionTrace> {
        if !matches!(lanes, 1 | 2 | 4) || (lanes < 4 && packed >> (32 * lanes) != 0) {
            return Err(InvalidExceptionTrace);
        }
        for lane in 0..lanes {
            let bytes = ((packed >> (32 * lane)) as u32).to_le_bytes();
            if !matches!(bytes[0], 0 | 128)
                || !matches!(bytes[1], 0 | 128)
                || !matches!(bytes[2], 0 | 1 | 4 | 8)
                || !matches!(bytes[3], 0 | 16)
            {
                return Err(InvalidExceptionTrace);
            }
        }
        Ok(Self { packed, lanes })
    }
    pub fn events(self) -> impl Iterator<Item = RefinementEvent> {
        (0..self.lanes * 4).filter_map(move |index| {
            let flag = (self.packed >> (8 * index)) as u8;
            (flag != 0).then_some(RefinementEvent {
                lane: index / 4,
                stage: [
                    RefinementStage::FirstInputDenormal,
                    RefinementStage::SecondInputDenormal,
                    RefinementStage::Primary,
                    RefinementStage::Inexact,
                ][usize::from(index % 4)],
                flag,
            })
        })
    }
    pub fn raised(self) -> u32 {
        self.events()
            .fold(0, |flags, event| flags | u32::from(event.flag))
    }
    /// Preserve the guest's trap/accumulation choice for any matching enable.
    /// Without one, the typed program owns accumulation after the boundary.
    pub fn accumulate_untrapped(
        self,
        fpcr: u32,
        fpsr: u32,
    ) -> Result<u32, EnabledRefinementException> {
        for event in self.events() {
            if !event.is_unconditional(fpcr) && fpcr & (u32::from(event.flag) << 8) != 0 {
                return Err(EnabledRefinementException(event));
            }
        }
        Ok(fpsr | self.raised())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn trace_validation_rejects_reserved_bits_and_padding() {
        for lanes in [0, 3, 5, 255] {
            assert!(ExceptionTrace::from_packed(0, lanes).is_err());
        }
        for stage in 0..4 {
            let allowed: &[u8] = match stage {
                0 => &[0, 128],
                1 => &[0, 1, 2, 4],
                2 => &[0, 16],
                _ => &[0, 8],
            };
            for byte in 0..=255u8 {
                assert_eq!(
                    ExceptionTrace::from_packed(u128::from(byte) << (8 * stage), 1).is_ok(),
                    allowed.contains(&byte)
                );
            }
        }
        assert!(ExceptionTrace::from_packed(1 << 32, 1).is_err());
        assert!(ExceptionTrace::from_packed(8 << 120, 4).is_ok());
    }
    #[test]
    fn cumulative_flags_and_first_enabled_event_keep_lane_and_stage_order() {
        let t = ExceptionTrace::from_packed(0x0010_0480 | (0x0000_0100u128 << 32), 2).unwrap();
        assert_eq!(t.raised(), 0x95);
        assert_eq!(t.accumulate_untrapped(0, 0xa800_004a), Ok(0xa800_00df));
        let error = t.accumulate_untrapped(0x9100, 0).unwrap_err();
        assert_eq!(
            error.0,
            ExceptionEvent {
                lane: 0,
                stage: ExceptionStage::InputDenormal,
                flag: 0x80
            }
        );
        let error = t.accumulate_untrapped(0x0100, 0).unwrap_err();
        assert_eq!(
            error.0,
            ExceptionEvent {
                lane: 1,
                stage: ExceptionStage::Primary,
                flag: 1
            }
        );
    }
    #[test]
    fn unconditional_underflow_ignores_ufe_and_zero_trace_preserves_every_bit() {
        let t = ExceptionTrace::from_packed(0x0800_0000, 1).unwrap();
        assert_eq!(t.accumulate_untrapped(0x0800, 0x0800_0000), Ok(0x0800_0008));
        assert_eq!(
            ExceptionTrace::from_packed(0, 4)
                .unwrap()
                .accumulate_untrapped(u32::MAX, 0xf123_4567),
            Ok(0xf123_4567)
        );
    }

    #[test]
    fn refinement_trace_validates_each_stage_and_padding() {
        for lanes in [0, 3, 5, 255] {
            assert!(RefinementTrace::from_packed(0, lanes).is_err());
        }
        for stage in 0..4 {
            let allowed: &[u8] = match stage {
                0 | 1 => &[0, 128],
                2 => &[0, 1, 4, 8],
                _ => &[0, 16],
            };
            for byte in 0..=255u8 {
                assert_eq!(
                    RefinementTrace::from_packed(u128::from(byte) << (8 * stage), 1).is_ok(),
                    allowed.contains(&byte)
                );
            }
        }
        assert!(RefinementTrace::from_packed(1 << 32, 1).is_err());
        assert!(RefinementTrace::from_packed(16 << 120, 4).is_ok());
    }

    #[test]
    fn refinement_enabled_exceptions_keep_both_unpack_stages_and_lane_order() {
        let t = RefinementTrace::from_packed(0x1004_8080 | (0x0001_0000u128 << 32), 2).unwrap();
        assert_eq!(t.raised(), 0x95);
        assert_eq!(t.accumulate_untrapped(0, 0xa800_004a), Ok(0xa800_00df));
        for (enable, lane, stage) in [
            (0x8000, 0, RefinementStage::FirstInputDenormal),
            (0x0400, 0, RefinementStage::Primary),
            (0x1000, 0, RefinementStage::Inexact),
            (0x0100, 1, RefinementStage::Primary),
        ] {
            let error = t.accumulate_untrapped(enable, 0).unwrap_err();
            assert_eq!((error.0.lane, error.0.stage), (lane, stage));
        }
        let second = RefinementTrace::from_packed(0x8000, 1).unwrap();
        assert_eq!(
            second
                .accumulate_untrapped(0x8000, 128)
                .unwrap_err()
                .0
                .stage,
            RefinementStage::SecondInputDenormal
        );
        assert_eq!(
            RefinementTrace::from_packed(0, 4)
                .unwrap()
                .accumulate_untrapped(u32::MAX, 0xf123_4567),
            Ok(0xf123_4567)
        );
    }

    #[test]
    fn fp16_flush_underflow_is_sticky_only_under_fz16() {
        let t = RefinementTrace::from_packed(0x0008_0000, 1).unwrap();
        let fz16 = 1 << 19;
        assert_eq!(t.accumulate_untrapped(fz16 | 0x0800, 0x10), Ok(0x18));
        let error = t.accumulate_untrapped(0x0800, 0).unwrap_err();
        assert_eq!(error.0.stage, RefinementStage::Primary);
        assert_eq!(error.0.flag, 8);
    }
}
