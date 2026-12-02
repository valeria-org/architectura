//! Guest controls and ordered exception traces for fixed-width FRINT forms.
pub const CONTROL_QUERY_ID: &str = "aarch64.fp.round.controls";
pub const CONTROL_QUERY_REVISION: u32 = 0;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MissingRoundControl {
    Afp,
    MergeSuppression,
}
impl core::fmt::Display for MissingRoundControl {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Afp => "round-to-integral control requires guest FEAT_AFP",
            Self::MergeSuppression => "NEP requires guest SME streaming/full-A64 merge suppression",
        })
    }
}
impl core::error::Error for MissingRoundControl {}

/// Effective AH, IsMerging and FIZ occupy bits 0, 1 and 2 respectively.
/// Vector callers clear NEP; H callers also clear FIZ, which H ignores.
pub fn controls(
    fpcr: u32,
    afp: Option<bool>,
    suppressed: Option<bool>,
) -> Result<u8, MissingRoundControl> {
    if fpcr & 7 == 0 {
        return Ok(0);
    }
    if !afp.ok_or(MissingRoundControl::Afp)? {
        return Ok(0);
    }
    Ok(
        crate::arm64::fp_sign::controls(fpcr, Some(true), suppressed).map_err(|e| match e {
            crate::arm64::fp_sign::MissingSignControl::Afp => MissingRoundControl::Afp,
            crate::arm64::fp_sign::MissingSignControl::MergeSuppression => {
                MissingRoundControl::MergeSuppression
            }
        })? | ((fpcr as u8 & 1) << 2),
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoundStage {
    InputDenormal,
    Invalid,
    Inexact,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoundEvent {
    pub lane: u8,
    pub stage: RoundStage,
    pub flag: u8,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EnabledRoundException(pub RoundEvent);
impl core::fmt::Display for EnabledRoundException {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "enabled round-to-integral exception in lane {} at {:?} requires a guest trap policy",
            self.0.lane, self.0.stage
        )
    }
}
impl core::error::Error for EnabledRoundException {}

/// Revision-1 FRINT effects boundaries receive the source and this trace.
/// Each lane occupies two bytes: IDC, then IOC or IXC (mutually exclusive).
/// H never raises IDC. AH suppresses IDC, and leaves IOC/IXC enabled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoundTrace {
    packed: u128,
    lanes: u8,
}
impl RoundTrace {
    pub fn from_packed(
        packed: u128,
        lanes: u8,
    ) -> Result<Self, crate::arm64::fp_exception::InvalidExceptionTrace> {
        if !matches!(lanes, 1 | 2 | 4 | 8) || (lanes < 8 && packed >> (16 * lanes) != 0) {
            return Err(crate::arm64::fp_exception::InvalidExceptionTrace);
        }
        for lane in 0..lanes {
            let word = (packed >> (16 * lane)) as u16;
            if !matches!(word as u8, 0 | 128) || !matches!((word >> 8) as u8, 0 | 1 | 16) {
                return Err(crate::arm64::fp_exception::InvalidExceptionTrace);
            }
        }
        Ok(Self { packed, lanes })
    }
    pub fn events(self) -> impl Iterator<Item = RoundEvent> {
        (0..self.lanes * 2).filter_map(move |index| {
            let flag = (self.packed >> (8 * index)) as u8;
            (flag != 0).then_some(RoundEvent {
                lane: index / 2,
                stage: match flag {
                    128 => RoundStage::InputDenormal,
                    1 => RoundStage::Invalid,
                    _ => RoundStage::Inexact,
                },
                flag,
            })
        })
    }
    pub fn raised(self) -> u32 {
        self.events().fold(0, |flags, e| flags | u32::from(e.flag))
    }
    pub fn accumulate_untrapped(self, fpcr: u32, fpsr: u32) -> Result<u32, EnabledRoundException> {
        for event in self.events() {
            if fpcr & (u32::from(event.flag) << 8) != 0 {
                return Err(EnabledRoundException(event));
            }
        }
        Ok(fpsr | self.raised())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn controls_require_only_relevant_guest_bindings() {
        assert_eq!(controls(0, None, None), Ok(0));
        for c in 1..8 {
            assert_eq!(controls(c, None, None), Err(MissingRoundControl::Afp));
            assert_eq!(controls(c, Some(false), None), Ok(0));
            assert_eq!(
                controls(c, Some(true), Some(false)),
                Ok(((c >> 1) | ((c & 1) << 2)) as u8)
            );
            assert_eq!(
                controls(c, Some(true), Some(true)),
                Ok((((c >> 1) & 1) | ((c & 1) << 2)) as u8)
            );
        }
        assert_eq!(controls(1, Some(true), None), Ok(4));
        assert_eq!(controls(2, Some(true), None), Ok(1));
        assert_eq!(
            controls(4, Some(true), None),
            Err(MissingRoundControl::MergeSuppression)
        );
    }
    #[test]
    fn traces_reject_reserved_bits_padding_and_conflicting_final_events() {
        for lanes in [0, 3, 5, 255] {
            assert!(RoundTrace::from_packed(0, lanes).is_err());
        }
        for byte in 0..=255u8 {
            assert_eq!(
                RoundTrace::from_packed(u128::from(byte), 1).is_ok(),
                matches!(byte, 0 | 128)
            );
            assert_eq!(
                RoundTrace::from_packed(u128::from(byte) << 8, 1).is_ok(),
                matches!(byte, 0 | 1 | 16)
            );
        }
        assert!(RoundTrace::from_packed(1 << 16, 1).is_err());
        assert_eq!(
            RoundTrace::from_packed(0x1080 << 112, 8)
                .unwrap()
                .events()
                .last()
                .unwrap()
                .lane,
            7
        );
    }
    #[test]
    fn ordered_events_accumulate_and_each_matching_enable_stays_with_guest() {
        let trace = RoundTrace::from_packed(0x1000_0100_1080, 4).unwrap();
        let events: Vec<_> = trace.events().collect();
        assert_eq!(
            events.iter().map(|e| e.stage).collect::<Vec<_>>(),
            [
                RoundStage::InputDenormal,
                RoundStage::Inexact,
                RoundStage::Invalid,
                RoundStage::Inexact
            ]
        );
        assert_eq!(trace.accumulate_untrapped(0, 0xa8000000), Ok(0xa8000091));
        for flag in [1, 16, 128] {
            assert_eq!(
                trace.accumulate_untrapped(flag << 8, 0).unwrap_err().0.flag,
                flag as u8
            );
        }
        assert_eq!(trace.accumulate_untrapped(0x0e00, 0), Ok(0x91));
    }
}
