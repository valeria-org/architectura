//! Explicit library boundary for Lua's numeric power operation.
use crate::reference::EnvironmentError;
use flua::Version;

/// Target Lua 5.1/5.2 integral `lua_Number` scanner. The chunk records the
/// number width, but not the build's `lua_str2number` macro or locale.
/// Return `None` for text that is not numeric in that target profile.
pub type IntegralNumberStringFunction =
    fn(Version, u8, &[u8]) -> Result<Option<i64>, EnvironmentError>;

/// Target Lua 5.1/5.2 integral `luai_num*` operation. Inputs and output are
/// sign-extended to the chunk's 32- or 64-bit number width. The event is
/// `ScalarOp::method_event()` (6 add, 7 sub, 8 mul, 9 mod, 10 pow, 11 div,
/// 18 unary negation). Hosts own division by zero, overflow and power policy.
pub type IntegralArithmeticFunction =
    fn(Version, u8, u64, i64, i64) -> Result<i64, EnvironmentError>;

/// Binary64 input/output bits. A host can bind its target Lua library's power
/// implementation; backend errors stop before the instruction's result write.
/// Lua 5.4's exponent-two square bypasses this function and uses the inner FP
/// evaluator, as does its preceding exponent comparison.
pub type PowerFunction = fn(u64, u64) -> Result<u64, EnvironmentError>;

/// Target Lua 5.3/5.4 binary32 `powf` policy. Arguments and result are raw
/// binary32 bits; the host default follows its Rust/C math implementation.
pub type Power32Function = fn(u32, u32) -> Result<u32, EnvironmentError>;

/// The running host's Rust/C math implementation. Transcendental accuracy and
/// NaN payload/sign details follow that library, not a cross-platform oracle.
pub fn host_power(left: u64, right: u64) -> Result<u64, EnvironmentError> {
    Ok(f64::from_bits(left).powf(f64::from_bits(right)).to_bits())
}

pub fn host_power32(left: u32, right: u32) -> Result<u32, EnvironmentError> {
    Ok(f32::from_bits(left).powf(f32::from_bits(right)).to_bits())
}
