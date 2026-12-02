//! Ordered traces for revision-1 scalar and SIMD FP comparison boundaries.
//!
//! The fourth argument is a 128-bit value with one 32-bit scalar trace and
//! zero padding. SIMD mask boundaries instead use a third, 256-bit argument
//! with eight 32-bit lane words. Each word retains first/second-input IDC, NaN IOC,
//! then FPProcessDenorms' AH IDC. A false predicate requires an empty trace.
//! Ordinary accumulation belongs to the typed program after this boundary;
//! matching raw enables require an explicit guest trap/SME policy.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompareStage {
    FirstInputDenormal,
    SecondInputDenormal,
    InvalidOperation,
    AlternativeInputDenormal,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompareEvent {
    pub stage: CompareStage,
    pub flag: u8,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidCompareTrace;
impl core::fmt::Display for InvalidCompareTrace {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("invalid FP compare trace stage bits or padding")
    }
}
/// Revision-1 SIMD mask comparison boundaries take a 256-bit trace with eight
/// 32-bit lane words. Scalar and short arrangements require zero padding.
/// Words retain the same four-stage layout as `CompareTrace`, in lane order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VectorCompareTrace {
    words: [u32; 8],
    lanes: u8,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VectorCompareEvent {
    pub lane: u8,
    pub event: CompareEvent,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EnabledVectorCompareException(pub VectorCompareEvent);
impl core::fmt::Display for EnabledVectorCompareException {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "enabled FP mask compare exception in lane {} at {:?} requires a guest trap policy",
            self.0.lane, self.0.event.stage
        )
    }
}
impl core::error::Error for EnabledVectorCompareException {}
impl VectorCompareTrace {
    pub fn from_words(words: [u32; 8], lanes: u8) -> Result<Self, InvalidCompareTrace> {
        if !matches!(lanes, 1 | 2 | 4 | 8) {
            return Err(InvalidCompareTrace);
        }
        for (lane, word) in words.iter().enumerate() {
            CompareTrace::from_packed(u128::from(*word))?;
            if lane >= usize::from(lanes) && *word != 0 {
                return Err(InvalidCompareTrace);
            }
        }
        Ok(Self { words, lanes })
    }
    pub fn events(self) -> impl Iterator<Item = VectorCompareEvent> {
        (0..self.lanes).flat_map(move |lane| {
            CompareTrace(self.words[usize::from(lane)])
                .events()
                .map(move |event| VectorCompareEvent { lane, event })
        })
    }
    pub fn raised(self) -> u32 {
        self.events()
            .fold(0, |flags, event| flags | u32::from(event.event.flag))
    }
    pub fn accumulate_untrapped(
        self,
        fpcr: u32,
        fpsr: u32,
    ) -> Result<u32, EnabledVectorCompareException> {
        for event in self.events() {
            if fpcr & (u32::from(event.event.flag) << 8) != 0 {
                return Err(EnabledVectorCompareException(event));
            }
        }
        Ok(fpsr | self.raised())
    }
}
impl core::error::Error for InvalidCompareTrace {}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EnabledCompareException(pub CompareEvent);
impl core::fmt::Display for EnabledCompareException {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "enabled FP compare exception at {:?} requires a guest trap policy",
            self.0.stage
        )
    }
}
impl core::error::Error for EnabledCompareException {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompareTrace(u32);
impl CompareTrace {
    pub fn from_packed(packed: u128) -> Result<Self, InvalidCompareTrace> {
        let bytes = (packed as u32).to_le_bytes();
        if packed >> 32 != 0
            || !matches!(bytes[0], 0 | 128)
            || !matches!(bytes[1], 0 | 128)
            || !matches!(bytes[2], 0 | 1)
            || !matches!(bytes[3], 0 | 128)
        {
            return Err(InvalidCompareTrace);
        }
        Ok(Self(packed as u32))
    }
    pub fn events(self) -> impl Iterator<Item = CompareEvent> {
        self.0
            .to_le_bytes()
            .into_iter()
            .enumerate()
            .filter_map(|(index, flag)| {
                (flag != 0).then_some(CompareEvent {
                    stage: [
                        CompareStage::FirstInputDenormal,
                        CompareStage::SecondInputDenormal,
                        CompareStage::InvalidOperation,
                        CompareStage::AlternativeInputDenormal,
                    ][index],
                    flag,
                })
            })
    }
    pub fn raised(self) -> u32 {
        self.events()
            .fold(0, |flags, event| flags | u32::from(event.flag))
    }
    pub fn accumulate_untrapped(
        self,
        fpcr: u32,
        fpsr: u32,
    ) -> Result<u32, EnabledCompareException> {
        for event in self.events() {
            if fpcr & (u32::from(event.flag) << 8) != 0 {
                return Err(EnabledCompareException(event));
            }
        }
        Ok(fpsr | self.raised())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn vector_padding_and_lane_stage_order_are_checked() {
        for lanes in [0, 3, 5, 7, 9, 255] {
            assert!(VectorCompareTrace::from_words([0; 8], lanes).is_err());
        }
        let mut words = [0; 8];
        words[7] = 1 << 16;
        assert!(VectorCompareTrace::from_words(words, 4).is_err());
        let trace = VectorCompareTrace::from_words(words, 8).unwrap();
        assert_eq!(trace.accumulate_untrapped(1 << 8, 0).unwrap_err().0.lane, 7);
        words[0] = 128;
        words[3] = 128 << 24;
        let trace = VectorCompareTrace::from_words(words, 8).unwrap();
        assert_eq!(
            trace.accumulate_untrapped(1 << 15, 0).unwrap_err().0.lane,
            0
        );
        assert_eq!(trace.raised(), 129);
        assert_eq!(trace.accumulate_untrapped(0, 0xa8000000), Ok(0xa8000081));
    }
    #[test]
    fn stage_validation_rejects_reserved_bits_and_padding() {
        for stage in 0..4 {
            for byte in 0..=255u32 {
                let valid = byte == 0 || byte == if stage == 2 { 1 } else { 128 };
                assert_eq!(
                    CompareTrace::from_packed(u128::from(byte) << (stage * 8)).is_ok(),
                    valid
                );
            }
        }
        assert!(CompareTrace::from_packed(1 << 32).is_err());
        assert!(CompareTrace::from_packed(1 << 127).is_err());
    }
    #[test]
    fn ordinary_accumulation_and_first_enabled_event_preserve_order() {
        let trace = CompareTrace::from_packed(0x80018080).unwrap();
        assert_eq!(trace.raised(), 129);
        assert_eq!(trace.accumulate_untrapped(0, 0xa8000000), Ok(0xa8000081));
        assert_eq!(
            trace.accumulate_untrapped(1 << 15, 0).unwrap_err().0.stage,
            CompareStage::FirstInputDenormal
        );
        assert_eq!(
            trace.accumulate_untrapped(1 << 8, 0).unwrap_err().0.stage,
            CompareStage::InvalidOperation
        );
        assert_eq!(
            CompareTrace::from_packed(0x80000000)
                .unwrap()
                .accumulate_untrapped(1 << 15, 0)
                .unwrap_err()
                .0
                .stage,
            CompareStage::AlternativeInputDenormal
        );
    }
}
