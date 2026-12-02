//! Guest precision binding for the integer-modeled FP estimate programs.

/// Asem opaque query, revision 0: one AH bit in, one defined precision bit out.
/// It has no register, memory, fault or control effects. The result is AH AND
/// guest FEAT_RPRES. D forms never invoke it; S forms invoke it once per instruction.
pub const PRECISION_QUERY_ID: &str = "aarch64.fp.estimate.increased_precision";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MissingRpresBinding;
impl core::fmt::Display for MissingRpresBinding {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("AH estimate precision requires an explicit guest FEAT_RPRES binding")
    }
}
impl core::error::Error for MissingRpresBinding {}

/// Resolve the query from guest state, never host CPU feature detection.
/// AH=0 needs no feature binding; AH=1 must explicitly select the guest's
/// baseline or increased precision. No default CPU capability is assumed.
pub fn increased_precision(
    ah: bool,
    guest_rpres: Option<bool>,
) -> Result<bool, MissingRpresBinding> {
    if !ah {
        Ok(false)
    } else {
        guest_rpres.ok_or(MissingRpresBinding)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn precision_is_bound_to_guest_state_and_only_required_for_ah() {
        for guest in [None, Some(false), Some(true)] {
            assert_eq!(increased_precision(false, guest), Ok(false));
        }
        assert_eq!(increased_precision(true, None), Err(MissingRpresBinding));
        assert_eq!(increased_precision(true, Some(false)), Ok(false));
        assert_eq!(increased_precision(true, Some(true)), Ok(true));
    }
}
