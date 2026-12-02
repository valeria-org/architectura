//! Explicit, replaceable number-to-string library boundary.
use super::RuntimeEnvironment;
use crate::reference::{BitVector, EnvironmentError, FloatingPointRequest, ReferenceEnvironment};
use architectura_core::RoundMode;
use flua::Version;

/// Input is a boxed i64 (tag 2) or binary64 (tag 3). Binary32 chunk values are
/// narrowed and widened by the target FP environment before this callback.
/// The binding owns locale, target format options and nonfinite spellings,
/// and must terminate.
pub type NumberStringFunction = fn(Version, u128) -> Result<Vec<u8>, EnvironmentError>;

/// Target `lua_number2str` for Lua 5.1/5.2 integral-number builds. The
/// bytecode header records the signed number width, but not `LUA_NUMBER_FMT`
/// or the target's varargs promotion and locale policy.
pub type IntegralNumberFormatFunction = fn(Version, u8, i64) -> Result<Vec<u8>, EnvironmentError>;

impl<E: ReferenceEnvironment> RuntimeEnvironment<'_, '_, E> {
    pub(super) fn integer_float_bits(
        &mut self,
        integer: i64,
        bits: u16,
        context: &'static str,
    ) -> Result<BitVector, EnvironmentError> {
        let result = self.inner.evaluate_fp(&FloatingPointRequest::FromInteger {
            value: BitVector::from_u64(integer as u64, 64).unwrap(),
            to_bits: bits,
            signed: true,
            round: RoundMode::Nearest,
        })?;
        if result.bits() != bits {
            return Err(EnvironmentError::failure(
                context,
                "integer-to-float conversion returned the wrong width",
            ));
        }
        Ok(result)
    }

    pub(super) fn unsigned_integer_to_float(
        &mut self,
        integer: u64,
        context: &'static str,
    ) -> Result<f64, EnvironmentError> {
        let result = self.inner.evaluate_fp(&FloatingPointRequest::FromInteger {
            value: BitVector::from_u64(integer, 64).unwrap(),
            to_bits: 64,
            signed: false,
            round: RoundMode::Nearest,
        })?;
        if result.bits() != 64 {
            return Err(EnvironmentError::failure(
                context,
                "unsigned integer-to-float conversion returned the wrong width",
            ));
        }
        Ok(f64::from_bits(result.low_u64()))
    }

    pub(super) fn integer_to_float(
        &mut self,
        integer: i64,
        bits: u16,
        context: &'static str,
    ) -> Result<f64, EnvironmentError> {
        let result = self.integer_float_bits(integer, bits, context)?;
        if bits == 32 {
            self.widen_binary32_bits(result.low_u64() as u32, context)
        } else {
            Ok(f64::from_bits(result.low_u64()))
        }
    }

    pub(super) fn binary32_bits(
        &mut self,
        number: f64,
        context: &'static str,
    ) -> Result<u32, EnvironmentError> {
        let narrowed = self.inner.evaluate_fp(&FloatingPointRequest::Convert {
            value: BitVector::from_u64(number.to_bits(), 64).unwrap(),
            from_bits: 64,
            to_bits: 32,
            round: RoundMode::Nearest,
        })?;
        if narrowed.bits() != 32 {
            return Err(EnvironmentError::failure(
                context,
                "binary32 conversion returned the wrong width",
            ));
        }
        Ok(narrowed.low_u64() as u32)
    }

    pub(super) fn widen_binary32_bits(
        &mut self,
        bits: u32,
        context: &'static str,
    ) -> Result<f64, EnvironmentError> {
        let widened = self.inner.evaluate_fp(&FloatingPointRequest::Convert {
            value: BitVector::from_u64(u64::from(bits), 32).unwrap(),
            from_bits: 32,
            to_bits: 64,
            round: RoundMode::Nearest,
        })?;
        if widened.bits() != 64 {
            return Err(EnvironmentError::failure(
                context,
                "binary64 conversion returned the wrong width",
            ));
        }
        Ok(f64::from_bits(widened.low_u64()))
    }

    pub(super) fn narrow_binary32_float(
        &mut self,
        number: f64,
        context: &'static str,
    ) -> Result<f64, EnvironmentError> {
        if self.runtime.module.header().number_size != 4 {
            return Ok(number);
        }
        let bits = self.binary32_bits(number, context)?;
        self.widen_binary32_bits(bits, context)
    }

    pub(super) fn format_number(&mut self, value: u128) -> Result<Vec<u8>, EnvironmentError> {
        let header = self.runtime.module.header();
        if !header.integral_numbers {
            let value = if header.number_size == 4 && value >> 64 == 3 {
                let number =
                    self.narrow_binary32_float(f64::from_bits(value as u64), "Lua number string")?;
                crate::lua::FLOAT_TAG | u128::from(number.to_bits())
            } else {
                value
            };
            return (self.number_string)(header.version, value);
        }
        if value >> 64 != 2 {
            return Err(EnvironmentError::failure(
                "Lua integral number string",
                "expected a boxed integral number",
            ));
        }
        let number = value as u64 as i64;
        if header.number_size == 4 && i32::try_from(number).is_err() {
            return Err(EnvironmentError::failure(
                "Lua integral number string",
                "number is outside the chunk width",
            ));
        }
        let formatter = self.integral_number_string.ok_or_else(|| {
            EnvironmentError::unsupported(
                "Lua integral number string",
                "target lua_number2str binding is required",
            )
        })?;
        formatter(header.version, header.number_size, number)
    }
}

/// C-locale, round-to-nearest/even %.14g; modern PUC floats receive the .0
/// suffix when appropriate. Nonfinite spelling is nan/-nan/inf/-inf, with
/// LuaJIT suppressing a NaN sign. Bind a target library for different policies.
pub fn c_locale_number_string(v: Version, value: u128) -> Result<Vec<u8>, EnvironmentError> {
    if value >> 64 == 2 {
        return Ok((value as u64 as i64).to_string().into_bytes());
    }
    if value >> 64 != 3 {
        return Err(EnvironmentError::failure(
            "Lua number string",
            "expected a boxed number",
        ));
    }
    let n = f64::from_bits(value as u64);
    if !n.is_finite() {
        return Ok(if n.is_nan() {
            if n.is_sign_negative() && !v.is_luajit() {
                b"-nan".to_vec()
            } else {
                b"nan".to_vec()
            }
        } else if n.is_sign_negative() {
            b"-inf".to_vec()
        } else {
            b"inf".to_vec()
        });
    }
    // Rust's decimal formatter rounds the exact binary input once. Select %g's
    // notation using the rounded exponent, including carry across a power of 10.
    let scientific = format!("{n:.13e}");
    let (mantissa, exponent) = scientific.split_once('e').unwrap();
    let exponent: i32 = exponent.parse().unwrap();
    let mantissa = mantissa.trim_end_matches('0').trim_end_matches('.');
    let mut result = if !(-4..14).contains(&exponent) {
        format!("{mantissa}e{exponent:+03}")
    } else {
        let negative = mantissa.starts_with('-');
        let digits = mantissa.trim_start_matches('-').replace('.', "");
        let point = exponent + 1;
        let mut result = if negative {
            "-".to_owned()
        } else {
            String::new()
        };
        if point <= 0 {
            result.push_str("0.");
            result.extend(std::iter::repeat_n('0', (-point) as usize));
            result.push_str(&digits);
        } else if point as usize >= digits.len() {
            result.push_str(&digits);
            result.extend(std::iter::repeat_n('0', point as usize - digits.len()));
        } else {
            result.push_str(&digits[..point as usize]);
            result.push('.');
            result.push_str(&digits[point as usize..]);
        }
        result
    };
    if matches!(v, Version::Lua53 | Version::Lua54)
        && result.bytes().all(|b| b == b'-' || b.is_ascii_digit())
    {
        result.push_str(".0");
    }
    Ok(result.into_bytes())
}
