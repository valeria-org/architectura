//! Guest controls and ordered traces for FP min/max, pairwise, and reduction operations.
pub const UNDERFLOW_QUERY_ID: &str = "aarch64.fp.minmax.underflow_enabled";
/// Exact subnormal results raise underflow only when UFE is enabled and guest
/// SME streaming mode does not suppress exception trapping. The caller passes
/// the computed raw-UFE/subnormal predicate; false needs no guest binding.
pub fn underflow_enabled(
    candidate: bool,
    suppressed: Option<bool>,
) -> Result<bool, MissingUnderflowControl> {
    if !candidate {
        return Ok(false);
    }
    Ok(!suppressed.ok_or(MissingUnderflowControl)?)
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MissingUnderflowControl;
impl core::fmt::Display for MissingUnderflowControl {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(
            "exact subnormal underflow requires guest SME streaming/full-A64 trap suppression",
        )
    }
}
impl core::error::Error for MissingUnderflowControl {}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MinMaxStage {
    NumberFirstInputDenormal,
    NumberSecondInputDenormal,
    FirstInputDenormal,
    SecondInputDenormal,
    InvalidOperation,
    Underflow,
    Inexact,
    AlternativeInputDenormal,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MinMaxEvent {
    /// Operation index: output lane for elementwise/pairwise operations, or
    /// high-subtree-first postorder index for across-vector reductions.
    pub lane: u8,
    pub stage: MinMaxStage,
    pub flag: u8,
    pub unconditional: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MinMaxTrace {
    words: [u64; 8],
    lanes: u8,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidMinMaxTrace;
impl core::fmt::Display for InvalidMinMaxTrace {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("invalid FP min/max trace stages or padding")
    }
}
impl core::error::Error for InvalidMinMaxTrace {}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EnabledMinMaxException(pub MinMaxEvent);
impl core::fmt::Display for EnabledMinMaxException {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "enabled FP min/max exception in operation {} at {:?} requires a guest trap policy",
            self.0.lane, self.0.stage
        )
    }
}
impl core::error::Error for EnabledMinMaxException {}
impl MinMaxTrace {
    /// Each word records one binary operation, in architectural execution order.
    /// `lanes` is the active operation count (three/seven for FPReduce), and all
    /// remaining words must be zero.
    pub fn from_words(words: [u64; 8], lanes: u8) -> Result<Self, InvalidMinMaxTrace> {
        if !matches!(lanes, 1 | 2 | 3 | 4 | 7 | 8) {
            return Err(InvalidMinMaxTrace);
        }
        for (lane, word) in words.iter().enumerate() {
            if lane >= usize::from(lanes) && *word != 0 {
                return Err(InvalidMinMaxTrace);
            }
            for (stage, byte) in word.to_le_bytes().iter().enumerate() {
                let valid = match stage {
                    0..=3 | 7 => matches!(byte, 0 | 128),
                    4 => matches!(byte, 0 | 1),
                    5 => matches!(byte, 0 | 8 | 32),
                    6 => matches!(byte, 0 | 16),
                    _ => false,
                };
                if !valid {
                    return Err(InvalidMinMaxTrace);
                }
            }
        }
        Ok(Self { words, lanes })
    }
    pub fn events(self) -> impl Iterator<Item = MinMaxEvent> {
        (0..self.lanes).flat_map(move |lane| {
            self.words[lane as usize]
                .to_le_bytes()
                .into_iter()
                .enumerate()
                .filter_map(move |(stage, byte)| {
                    (byte != 0).then_some(MinMaxEvent {
                        lane,
                        stage: [
                            MinMaxStage::NumberFirstInputDenormal,
                            MinMaxStage::NumberSecondInputDenormal,
                            MinMaxStage::FirstInputDenormal,
                            MinMaxStage::SecondInputDenormal,
                            MinMaxStage::InvalidOperation,
                            MinMaxStage::Underflow,
                            MinMaxStage::Inexact,
                            MinMaxStage::AlternativeInputDenormal,
                        ][stage],
                        flag: if byte == 32 { 8 } else { byte },
                        unconditional: byte == 32,
                    })
                })
        })
    }
    pub fn raised(self) -> u32 {
        self.events().fold(0, |v, e| v | u32::from(e.flag))
    }
    pub fn accumulate_untrapped(self, fpcr: u32, fpsr: u32) -> Result<u32, EnabledMinMaxException> {
        for e in self.events() {
            if !e.unconditional && fpcr & (u32::from(e.flag) << 8) != 0 {
                return Err(EnabledMinMaxException(e));
            }
        }
        Ok(fpsr | self.raised())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reduction_traces_accept_three_or_seven_operations_and_validate_padding() {
        for count in [3, 7] {
            let mut words = [0; 8];
            words[0] = 1 << 32;
            words[count - 1] = 128 << 16;
            let trace = MinMaxTrace::from_words(words, count as u8).unwrap();
            assert_eq!(
                trace.events().map(|e| e.lane).collect::<Vec<_>>(),
                [0, count as u8 - 1]
            );
            assert_eq!(
                trace
                    .accumulate_untrapped((1 << 8) | (1 << 15), 0)
                    .unwrap_err()
                    .0
                    .lane,
                0
            );
            words[count] = 1 << 32;
            assert!(MinMaxTrace::from_words(words, count as u8).is_err());
        }
        for count in [0, 5, 6, 9] {
            assert!(MinMaxTrace::from_words([0; 8], count).is_err());
        }
    }
    #[test]
    fn trace_validation_orders_duplicate_unpack_and_distinguishes_direct_ufc() {
        for stage in 0..8 {
            for byte in 0..=255u64 {
                let valid = byte == 0
                    || match stage {
                        0..=3 | 7 => byte == 128,
                        4 => byte == 1,
                        5 => byte == 8 || byte == 32,
                        6 => byte == 16,
                        _ => false,
                    };
                let mut words = [0; 8];
                words[0] = byte << (stage * 8);
                assert_eq!(MinMaxTrace::from_words(words, 1).is_ok(), valid);
            }
        }
        let mut words = [0; 8];
        words[7] = 1 << 32;
        assert!(MinMaxTrace::from_words(words, 4).is_err());
        let trace = MinMaxTrace::from_words(words, 8).unwrap();
        assert_eq!(trace.accumulate_untrapped(1 << 8, 0).unwrap_err().0.lane, 7);
        words = [0; 8];
        words[0] = (32 << 40) | (16 << 48);
        let trace = MinMaxTrace::from_words(words, 1).unwrap();
        assert_eq!(trace.accumulate_untrapped(1 << 11, 0), Ok(24));
        assert_eq!(
            trace.accumulate_untrapped(1 << 12, 0).unwrap_err().0.stage,
            MinMaxStage::Inexact
        );
        assert_eq!(underflow_enabled(false, None), Ok(false));
        assert!(underflow_enabled(true, None).is_err());
        assert_eq!(underflow_enabled(true, Some(true)), Ok(false));
        assert_eq!(underflow_enabled(true, Some(false)), Ok(true));
    }
}
