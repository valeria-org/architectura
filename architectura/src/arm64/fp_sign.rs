//! Guest controls for fixed-width FABS/FNEG sign operations.
pub const CONTROL_QUERY_ID: &str = "aarch64.fp.sign.controls";
pub const CONTROL_QUERY_REVISION: u32 = 0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MissingSignControl {
    Afp,
    MergeSuppression,
}
impl core::fmt::Display for MissingSignControl {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Afp => "FP sign control requires guest FEAT_AFP",
            Self::MergeSuppression => "NEP requires guest SME streaming/full-A64 merge suppression",
        })
    }
}
impl core::error::Error for MissingSignControl {}

/// Return effective AH in bit 0 and IsMerging in bit 1. For vectors, the
/// caller clears FPCR.NEP before invoking this helper. `merge_suppressed`
/// binds FEAT_SME && PSTATE.SM && !IsFullA64Enabled(), using guest state.
/// Unused controls need no binding; enabled controls never assume host state.
pub fn controls(
    fpcr: u32,
    afp: Option<bool>,
    merge_suppressed: Option<bool>,
) -> Result<u8, MissingSignControl> {
    if fpcr & 6 == 0 {
        return Ok(0);
    }
    if !afp.ok_or(MissingSignControl::Afp)? {
        return Ok(0);
    }
    let ah = (fpcr >> 1) as u8 & 1;
    let merge = if fpcr & 4 != 0 {
        !merge_suppressed.ok_or(MissingSignControl::MergeSuppression)?
    } else {
        false
    };
    Ok(ah | (u8::from(merge) << 1))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn required_bindings_follow_only_active_guest_controls() {
        for c in [0, 1, 1 << 24, 1 << 25, 1 << 26, !6] {
            assert_eq!(controls(c, None, None), Ok(0));
        }
        for c in [2, 4, 6] {
            assert_eq!(controls(c, None, None), Err(MissingSignControl::Afp));
            assert_eq!(controls(c, Some(false), None), Ok(0));
        }
        assert_eq!(controls(2, Some(true), None), Ok(1));
        for c in [4, 6] {
            assert_eq!(
                controls(c, Some(true), None),
                Err(MissingSignControl::MergeSuppression)
            );
            assert_eq!(
                controls(c, Some(true), Some(false)),
                Ok(((c >> 1) & 3) as u8)
            );
            assert_eq!(
                controls(c, Some(true), Some(true)),
                Ok(((c >> 1) & 1) as u8)
            );
        }
    }
}
