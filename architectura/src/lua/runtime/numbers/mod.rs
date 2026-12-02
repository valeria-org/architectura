//! Numeric text library binding. LuaJIT's scanner/ASCII classes/scaling helper
//! are retained from valeria-org/lua-rs commit
//! 7d7be24e1bedd8e940c0eb2ddc808510b2dd2b99, under LUA_RS_LICENSE.txt.
use crate::reference::{
    BitVector, EnvironmentError, FloatingPointEnvironment, FloatingPointRequest,
};
use architectura_core::{FpOp, RoundMode};
use flua::Version;

#[allow(dead_code, clippy::all)]
mod chars;
#[allow(dead_code, clippy::all)]
mod jit;
#[allow(clippy::all)]
mod scaling;
use scaling::ldexp;
fn num2int_check(n: f64) -> Option<i32> {
    let i = n as i32;
    (f64::from(i) == n).then_some(i)
}

/// Returns a boxed integer/float, or None for invalid syntax. The target binding
/// owns locale, strtod/hex conversion policy and nonfinite payloads. It must
/// terminate, bound its own work and preserve the requested dialect's syntax.
pub type StringNumberFunction = fn(Version, &[u8]) -> Result<Option<u128>, EnvironmentError>;

/// Target scanner input for VM numeric-string coercion and `tonumber`'s
/// standard numeric-text path.
/// The callback owns syntax, locale, rounding and FP status. `dualnum` is true
/// for LuaJIT VM coercion and standard `tonumber` in an LJ_DUALNUM build.
#[derive(Clone, Copy, Debug)]
pub struct StringNumberInput<'a> {
    pub version: Version,
    pub number_size: u8,
    pub integer_size: u8,
    pub dualnum: bool,
    pub text: &'a [u8],
}

/// Status-aware target numeric-string scanner. Return a boxed integer or
/// float, or None for invalid syntax; downstream layout checks still apply.
pub type StringNumberWithFpFunction = for<'a> fn(
    &mut dyn FloatingPointEnvironment,
    StringNumberInput<'a>,
) -> Result<Option<u128>, EnvironmentError>;

/// Inputs for a target's explicit-base `tonumber` policy. `text` is the
/// validated string argument or the formatted numeric argument; the callback
/// owns locale, C integer width, overflow and target Lua-number construction.
#[derive(Clone, Copy, Debug)]
pub struct BaseNumberInput<'a> {
    pub version: Version,
    pub number_size: u8,
    pub integer_size: u8,
    pub luajit_dualnum: bool,
    pub text: &'a [u8],
    pub base: u32,
}

/// Target explicit-base parser for floating Lua 5.1/5.2, modern PUC Lua and
/// LuaJIT. Return a boxed number in the chunk's number layout, or `None` for
/// native `nil`. A binary32 Lua number must already be widened to its boxed
/// binary64 representation. Lua 5.1/5.2 integral-number builds use their
/// separate binding.
pub type BaseNumberFunction =
    for<'a> fn(BaseNumberInput<'a>) -> Result<Option<u128>, EnvironmentError>;

/// Target C-library and overflow policy for Lua 5.1/5.2 integral-number
/// `tonumber(s, base)`. The header gives the signed Lua_Number width but not
/// the target's `unsigned long` width or signed-overflow behavior.
pub type IntegralBaseNumberFunction =
    fn(Version, u8, &[u8], u32) -> Result<Option<i64>, EnvironmentError>;

/// C-locale nearest/even profile. 5.1 uses C99 syntax with canonical NaNs and
/// NUL termination; 5.2 rejects inf/nan; 5.3/5.4 first try signed decimal or
/// wrapping hexadecimal integers. JIT uses the supplied reference's scanner.
/// Binary32 chunks narrow this parser's binary64 result through the FP binding,
/// as stock Lua 5.1/5.2 `lua_str2number` uses `strtod` before assignment to
/// `lua_Number`. A custom `strtof` build needs a matching parser binding.
/// Bind a target library for other locales, 5.1 C89 fallbacks or NaN payloads.
pub fn c_locale_string_number(v: Version, source: &[u8]) -> Result<Option<u128>, EnvironmentError> {
    if source.len() > u32::MAX as usize {
        return Err(EnvironmentError::failure(
            "Lua numeric text",
            "input exceeds scanner range",
        ));
    }
    let source = if v == Version::Lua51 {
        source.split(|&b| b == 0).next().unwrap()
    } else {
        if source.contains(&0) {
            return Ok(None);
        }
        source
    };
    if v.is_luajit() {
        return Ok(jit::scan_num(source).map(|n| crate::lua::FLOAT_TAG | u128::from(n.to_bits())));
    }
    let mut source = source;
    while source.first().is_some_and(|&b| chars::isspace(b)) {
        source = &source[1..];
    }
    while source.last().is_some_and(|&b| chars::isspace(b)) {
        source = &source[..source.len() - 1];
    }
    if source.is_empty() {
        return Ok(None);
    }
    if matches!(v, Version::Lua53 | Version::Lua54)
        && let Some(n) = integer(source)
    {
        return Ok(Some(crate::lua::INTEGER_TAG | u128::from(n as u64)));
    }
    let (negative, unsigned) = match source.first() {
        Some(b'-') => (true, &source[1..]),
        Some(b'+') => (false, &source[1..]),
        _ => (false, source),
    };
    if v == Version::Lua51 {
        let nan_payload = unsigned.len() >= 5
            && unsigned[..4].eq_ignore_ascii_case(b"nan(")
            && unsigned.last() == Some(&b')')
            && unsigned[4..unsigned.len() - 1]
                .iter()
                .all(|b| b.is_ascii_alphanumeric() || *b == b'_');
        if unsigned.eq_ignore_ascii_case(b"nan") || nan_payload {
            return Ok(Some(
                crate::lua::FLOAT_TAG
                    | u128::from(f64::NAN.to_bits() | if negative { 1 << 63 } else { 0 }),
            ));
        }
    } else if source.iter().any(|b| matches!(b, b'n' | b'N')) {
        return Ok(None);
    }
    if unsigned.starts_with(b"0b") || unsigned.starts_with(b"0B") {
        return Ok(None);
    }
    let parsed = if unsigned.starts_with(b"0x") || unsigned.starts_with(b"0X") {
        hex_float(unsigned, negative)
    } else {
        std::str::from_utf8(source)
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
    };
    Ok(parsed.map(|n| crate::lua::FLOAT_TAG | u128::from(n.to_bits())))
}

/// LuaJIT `LJ_DUALNUM` string coercion. Its VM scanner requests `TOINT`,
/// retaining exact signed-32 values as integers while preserving negative zero.
/// This is distinct from `tonumber`, which requests a binary64 result.
pub fn c_locale_luajit_dualnum_string_number(
    v: Version,
    source: &[u8],
) -> Result<Option<u128>, EnvironmentError> {
    if !v.is_luajit() {
        return Err(EnvironmentError::failure(
            "LuaJIT dual-number text",
            "expected a LuaJIT dialect",
        ));
    }
    if source.len() > u32::MAX as usize {
        return Err(EnvironmentError::failure(
            "Lua numeric text",
            "input exceeds scanner range",
        ));
    }
    Ok(match jit::scan(source, jit::OPT_TOINT) {
        jit::StrScan::Int(n) => Some(crate::lua::INTEGER_TAG | u128::from(n as i64 as u64)),
        jit::StrScan::Num(n) => Some(crate::lua::FLOAT_TAG | u128::from(n.to_bits())),
        jit::StrScan::Error => None,
        other => unreachable!("LuaJIT number scanner returned {other:?}"),
    })
}

/// Parse the portable part of integral-number `tonumber(s, base)`. On a
/// target-dependent result, ask the embedding for its C-library/macro policy
/// after validating the complete input. Lua 5.1's negative `strtoul` result
/// is target-dependent even for small magnitudes.
pub(super) fn base_integer_integral(
    version: Version,
    width: u8,
    source: &[u8],
    base: u32,
    target: Option<IntegralBaseNumberFunction>,
) -> Result<Option<i64>, EnvironmentError> {
    debug_assert!(matches!(version, Version::Lua51 | Version::Lua52));
    debug_assert!(matches!(width, 4 | 8));
    debug_assert!((2..=36).contains(&base));
    let mut text = if version == Version::Lua51 {
        source.split(|&byte| byte == 0).next().unwrap_or_default()
    } else {
        source
    };
    while text.first().is_some_and(|&byte| base_space(byte)) {
        text = &text[1..];
    }
    let negative = match text.first() {
        Some(b'-') => {
            text = &text[1..];
            true
        }
        Some(b'+') => {
            text = &text[1..];
            false
        }
        _ => false,
    };
    if version == Version::Lua51
        && base == 16
        && text.len() > 2
        && text[0] == b'0'
        && matches!(text[1], b'x' | b'X')
        && base_digit(text[2]).is_some_and(|digit| digit < base)
    {
        text = &text[2..];
    }
    let mut digits = 0;
    let mut number = Some(0i64);
    while let Some(&byte) = text.first() {
        let Some(digit) = base_digit(byte).filter(|digit| *digit < base) else {
            break;
        };
        digits += 1;
        number = number
            .and_then(|value| value.checked_mul(i64::from(base)))
            .and_then(|value| value.checked_add(i64::from(digit)));
        text = &text[1..];
    }
    if digits == 0 || text.iter().any(|&byte| !base_space(byte)) {
        return Ok(None);
    }
    let limit = if width == 4 {
        i64::from(i32::MAX)
    } else {
        i64::MAX
    };
    if let Some(number) = number.filter(|&number| number <= limit)
        && (!negative || number == 0 || version == Version::Lua52)
    {
        return Ok(Some(if negative { -number } else { number }));
    }
    let target = target.ok_or_else(|| {
        EnvironmentError::unsupported(
            "Lua integral tonumber",
            "target explicit-base conversion binding is required for overflow or Lua 5.1 negative input",
        )
    })?;
    let result = target(version, width, source, base)?;
    if width == 4 && result.is_some_and(|number| i32::try_from(number).is_err()) {
        return Err(EnvironmentError::failure(
            "Lua integral tonumber",
            "target binding returned a value outside the chunk number width",
        ));
    }
    Ok(result)
}

/// C-locale base conversion used by the optional `tonumber` callback. PUC
/// 5.2 accumulates a float; 5.3/5.4 wrap at lua_Integer width; Lua 5.1 and
/// LuaJIT follow the x64 unsigned C-library profile.
pub(super) fn base_integer(
    fp: &mut dyn FloatingPointEnvironment,
    version: Version,
    source: &[u8],
    base: u32,
    number_size: u8,
    integer_size: u8,
    luajit_dualnum: bool,
) -> Result<Option<u128>, EnvironmentError> {
    debug_assert!((2..=36).contains(&base));
    if version.is_luajit() {
        let Some((unsigned, negative)) = jit::parse_int_base_raw(source, base) else {
            return Ok(None);
        };
        if luajit_dualnum && unsigned < 0x8000_0000 + u64::from(negative) {
            let integer = if negative {
                unsigned.wrapping_neg()
            } else {
                unsigned
            };
            return Ok(Some(crate::lua::INTEGER_TAG | u128::from(integer)));
        }
        let number = fp.evaluate_fp(&FloatingPointRequest::FromInteger {
            value: BitVector::from_u64(unsigned, 64).unwrap(),
            to_bits: 64,
            signed: false,
            round: RoundMode::Nearest,
        })?;
        if number.bits() != 64 {
            return Err(EnvironmentError::failure(
                "LuaJIT tonumber",
                "unsigned conversion returned the wrong width",
            ));
        }
        let bits = number.low_u64() ^ if negative { 1 << 63 } else { 0 };
        return Ok(Some(crate::lua::FLOAT_TAG | u128::from(bits)));
    }
    if version == Version::Lua52 {
        return base_integer_float(fp, source, base, u16::from(number_size) * 8);
    }
    let source = if version == Version::Lua51 {
        source.split(|&b| b == 0).next().unwrap_or_default()
    } else {
        source
    };
    let mut source = source;
    while source.first().is_some_and(|&byte| base_space(byte)) {
        source = &source[1..];
    }
    let negative = match source.first() {
        Some(b'-') => {
            source = &source[1..];
            true
        }
        Some(b'+') => {
            source = &source[1..];
            false
        }
        _ => false,
    };
    if version == Version::Lua51
        && base == 16
        && source.len() > 2
        && source[0] == b'0'
        && matches!(source[1], b'x' | b'X')
        && base_digit(source[2]).is_some_and(|digit| digit < base)
    {
        source = &source[2..];
    }
    let mut digits = 0;
    let mut number = 0u64;
    let mut overflowed = false;
    while let Some(&byte) = source.first() {
        let Some(digit) = base_digit(byte).filter(|digit| *digit < base) else {
            break;
        };
        digits += 1;
        if version == Version::Lua51 {
            let next = number
                .checked_mul(u64::from(base))
                .and_then(|n| n.checked_add(u64::from(digit)));
            overflowed |= next.is_none();
            number = next.unwrap_or(u64::MAX);
        } else {
            number = number
                .wrapping_mul(u64::from(base))
                .wrapping_add(u64::from(digit));
        }
        source = &source[1..];
    }
    if digits == 0 || source.iter().any(|&byte| !base_space(byte)) {
        return Ok(None);
    }
    if version == Version::Lua51 {
        let unsigned = if negative && !overflowed {
            number.wrapping_neg()
        } else {
            number
        };
        let bits = u16::from(number_size) * 8;
        let number = fp.evaluate_fp(&FloatingPointRequest::FromInteger {
            value: BitVector::from_u64(unsigned, 64).unwrap(),
            to_bits: bits,
            signed: false,
            round: RoundMode::Nearest,
        })?;
        if number.bits() != bits {
            return Err(EnvironmentError::failure(
                "Lua 5.1 tonumber",
                "unsigned conversion returned the wrong width",
            ));
        }
        let boxed = if bits == 32 {
            let wide = fp.evaluate_fp(&FloatingPointRequest::Convert {
                value: number,
                from_bits: 32,
                to_bits: 64,
                round: RoundMode::Nearest,
            })?;
            if wide.bits() != 64 {
                return Err(EnvironmentError::failure(
                    "Lua 5.1 tonumber",
                    "binary64 widening returned the wrong width",
                ));
            }
            wide.low_u64()
        } else {
            number.low_u64()
        };
        Ok(Some(crate::lua::FLOAT_TAG | u128::from(boxed)))
    } else {
        let number = if negative {
            number.wrapping_neg()
        } else {
            number
        };
        let number = if integer_size == 4 {
            i64::from(number as u32 as i32)
        } else {
            number as i64
        };
        Ok(Some(crate::lua::INTEGER_TAG | u128::from(number as u64)))
    }
}

/// Lua 5.2 `tonumber(s, base)` accumulates each digit in Lua_Number, so both
/// the multiply and add round at the chunk's target number width.
fn base_integer_float(
    fp: &mut dyn FloatingPointEnvironment,
    source: &[u8],
    base: u32,
    bits: u16,
) -> Result<Option<u128>, EnvironmentError> {
    debug_assert!((2..=36).contains(&base));
    debug_assert!(matches!(bits, 32 | 64));
    let mut source = source;
    while source.first().is_some_and(|&byte| base_space(byte)) {
        source = &source[1..];
    }
    let negative = match source.first() {
        Some(b'-') => {
            source = &source[1..];
            true
        }
        Some(b'+') => {
            source = &source[1..];
            false
        }
        _ => false,
    };
    let mut number = BitVector::from_u64(0, bits).unwrap();
    let mut digits = 0;
    while let Some(&byte) = source.first() {
        let Some(digit) = base_digit(byte).filter(|digit| *digit < base) else {
            break;
        };
        digits += 1;
        let radix = fp.evaluate_fp(&FloatingPointRequest::FromInteger {
            value: BitVector::from_u64(u64::from(base), 32).unwrap(),
            to_bits: bits,
            signed: true,
            round: RoundMode::Nearest,
        })?;
        if radix.bits() != bits {
            return Err(EnvironmentError::failure(
                "Lua tonumber",
                "radix conversion returned the wrong width",
            ));
        }
        number = fp.evaluate_fp(&FloatingPointRequest::Binary {
            op: FpOp::Mul,
            left: number,
            right: radix,
            bits,
            round: RoundMode::Nearest,
        })?;
        if number.bits() != bits {
            return Err(EnvironmentError::failure(
                "Lua tonumber",
                "multiplication returned the wrong width",
            ));
        }
        let digit = fp.evaluate_fp(&FloatingPointRequest::FromInteger {
            value: BitVector::from_u64(u64::from(digit), 32).unwrap(),
            to_bits: bits,
            signed: true,
            round: RoundMode::Nearest,
        })?;
        if digit.bits() != bits {
            return Err(EnvironmentError::failure(
                "Lua tonumber",
                "digit conversion returned the wrong width",
            ));
        }
        number = fp.evaluate_fp(&FloatingPointRequest::Binary {
            op: FpOp::Add,
            left: number,
            right: digit,
            bits,
            round: RoundMode::Nearest,
        })?;
        if number.bits() != bits {
            return Err(EnvironmentError::failure(
                "Lua tonumber",
                "addition returned the wrong width",
            ));
        }
        source = &source[1..];
    }
    if digits == 0 || source.iter().any(|&byte| !base_space(byte)) {
        return Ok(None);
    }
    if negative {
        number = BitVector::from_u64(number.low_u64() ^ (1u64 << (bits - 1)), bits).unwrap();
    }
    let boxed = if bits == 32 {
        let wide = fp.evaluate_fp(&FloatingPointRequest::Convert {
            value: number,
            from_bits: 32,
            to_bits: 64,
            round: RoundMode::Nearest,
        })?;
        if wide.bits() != 64 {
            return Err(EnvironmentError::failure(
                "Lua tonumber",
                "binary64 widening returned the wrong width",
            ));
        }
        wide.low_u64()
    } else {
        number.low_u64()
    };
    Ok(Some(crate::lua::FLOAT_TAG | u128::from(boxed)))
}

fn base_space(byte: u8) -> bool {
    matches!(byte, b' ' | b'\x0c' | b'\n' | b'\r' | b'\t' | b'\x0b')
}

fn base_digit(byte: u8) -> Option<u32> {
    Some(match byte {
        b'0'..=b'9' => u32::from(byte - b'0'),
        b'a'..=b'z' => u32::from(byte - b'a') + 10,
        b'A'..=b'Z' => u32::from(byte - b'A') + 10,
        _ => return None,
    })
}

fn integer(source: &[u8]) -> Option<i64> {
    let (negative, digits) = match source.first()? {
        b'-' => (true, &source[1..]),
        b'+' => (false, &source[1..]),
        _ => (false, source),
    };
    if digits.starts_with(b"0x") || digits.starts_with(b"0X") {
        if digits.len() == 2 {
            return None;
        }
        let mut value = 0u64;
        for &b in &digits[2..] {
            let digit = match b {
                b'0'..=b'9' => b - b'0',
                b'a'..=b'f' => b - b'a' + 10,
                b'A'..=b'F' => b - b'A' + 10,
                _ => return None,
            };
            value = value.wrapping_mul(16).wrapping_add(u64::from(digit));
        }
        Some(if negative {
            value.wrapping_neg()
        } else {
            value
        } as i64)
    } else if !digits.is_empty() && digits.iter().all(u8::is_ascii_digit) {
        std::str::from_utf8(source).ok()?.parse().ok()
    } else {
        None
    }
}

// C99 hexadecimal syntax, rounded using integer guard/sticky bits. Unlike JIT's
// lexical scanner, strtod does not reject a syntactically valid huge exponent.
fn hex_float(unsigned: &[u8], negative: bool) -> Option<f64> {
    let body = &unsigned[2..];
    let split = body.iter().position(|b| matches!(b, b'p' | b'P'));
    let (mantissa, exponent) = if let Some(split) = split {
        let text = &body[split + 1..];
        let (neg, digits) = match text.first()? {
            b'-' => (true, &text[1..]),
            b'+' => (false, &text[1..]),
            _ => (false, text),
        };
        if digits.is_empty() || !digits.iter().all(u8::is_ascii_digit) {
            return None;
        }
        let mut exponent = 0i64;
        for &b in digits {
            exponent = exponent
                .saturating_mul(10)
                .saturating_add(i64::from(b - b'0'));
        }
        (&body[..split], if neg { -exponent } else { exponent })
    } else {
        (body, 0)
    };
    let mut point = false;
    let mut before = 0i64;
    let mut digits = 0i64;
    let mut first = None;
    let mut kept = 0i64;
    let mut accumulator = 0u64;
    let mut sticky = false;
    for &b in mantissa {
        if b == b'.' {
            if point {
                return None;
            }
            point = true;
            continue;
        }
        let digit = match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            b'A'..=b'F' => b - b'A' + 10,
            _ => return None,
        };
        if !point {
            before += 1;
        }
        if first.is_none() && digit != 0 {
            first = Some(digits);
        }
        if first.is_some() {
            if kept < 16 {
                accumulator = (accumulator << 4) | u64::from(digit);
                kept += 1;
            } else {
                sticky |= digit != 0;
            }
        }
        digits += 1;
    }
    if digits == 0 {
        return None;
    }
    let sign = if negative { 1u64 << 63 } else { 0 };
    let Some(first) = first else {
        return Some(f64::from_bits(sign));
    };
    let scale = exponent.saturating_add(4 * (before - first - kept));
    let highest = i64::from(63 - accumulator.leading_zeros());
    let unbiased = scale.saturating_add(highest);
    if unbiased > 1023 {
        return Some(f64::from_bits(sign | 0x7ff0000000000000));
    }
    let shift = if unbiased >= -1022 {
        highest - 52
    } else {
        scale.saturating_add(1074).saturating_neg()
    };
    let rounded = if shift <= 0 {
        accumulator << (-shift as u32)
    } else if shift > 64 {
        0
    } else {
        let wide = u128::from(accumulator);
        let halfway = 1u128 << (shift - 1);
        let lost = wide & ((1u128 << shift) - 1);
        let retained = wide >> shift;
        (retained
            + u128::from(lost > halfway || (lost == halfway && (sticky || retained & 1 != 0))))
            as u64
    };
    let bits = if unbiased >= -1022 {
        (((unbiased + 1023) as u64) << 52) + (rounded - (1u64 << 52))
    } else {
        rounded
    };
    Some(f64::from_bits(sign | bits))
}
