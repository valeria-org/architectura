//! Core byte-oriented string library callbacks.
use super::*;
use crate::reference::{
    BitVector, EnvironmentError, FloatingPointEnvironment, FloatingPointRequest,
    ReferenceEnvironment,
};
use architectura_core::RoundMode;
use flua::Version;

/// Target C-locale byte conversion for PUC `string.lower`/`string.upper`.
/// `upper` selects the operation. LuaJIT uses its own ASCII mapping.
pub type StringCaseFunction = fn(u8, bool) -> u8;

/// Target Lua 5.1/5.2 `lua_number2integer` macro. The source is the chunk's
/// binary32 or binary64 Lua number, and `integer_bits` is the selected C
/// `lua_Integer` width. The binding owns rounding, invalid results and FP
/// status/traps; 32-bit results must be sign-extended to i64.
pub type LegacyIntegerConversionWithFp =
    fn(&mut dyn FloatingPointEnvironment, Version, BitVector, u16) -> Result<i64, EnvironmentError>;

pub(super) fn bad_argument<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    name: &str,
    index: usize,
    reason: &str,
) -> EnvironmentError {
    super::base::raise_text(
        e,
        format!("bad argument #{index} to 'string.{name}' ({reason})").as_bytes(),
        1,
    )
}

pub(super) fn checked_bytes<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
    index: usize,
    name: &str,
) -> Result<Vec<u8>, EnvironmentError> {
    let Some(&value) = args.get(index - 1) else {
        return Err(bad_argument(e, name, index, "string expected"));
    };
    e.runtime
        .heap
        .validate(value)
        .map_err(|error| e.object_error(error))?;
    match value >> 64 {
        4 => e
            .runtime
            .heap
            .string(value)
            .map(|s| s.to_vec())
            .map_err(|error| e.object_error(error)),
        2 | 3 => e.format_number(value),
        _ => Err(bad_argument(
            e,
            name,
            index,
            &format!(
                "string expected, got {}",
                std::str::from_utf8(super::base::type_name(value)).unwrap()
            ),
        )),
    }
}

pub(super) fn checked_integer<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
    index: usize,
    name: &str,
    narrow_legacy: bool,
) -> Result<i64, EnvironmentError> {
    let Some(&value) = args.get(index - 1) else {
        return Err(bad_argument(e, name, index, "number expected"));
    };
    e.runtime
        .heap
        .validate(value)
        .map_err(|error| e.object_error(error))?;
    let Some(number) = e.coerce_number(value, false)? else {
        return Err(bad_argument(
            e,
            name,
            index,
            &format!(
                "number expected, got {}",
                std::str::from_utf8(super::base::type_name(value)).unwrap()
            ),
        ));
    };
    let version = e.runtime.module.header().version;
    if version.is_luajit() {
        return if number >> 64 == 2 {
            Ok((number as u64 as i32) as i64)
        } else {
            e.jit_int32_from_float(f64::from_bits(number as u64))
                .map(i64::from)
        };
    }
    let float = if number >> 64 == 3 {
        let value = f64::from_bits(number as u64);
        Some(if e.runtime.module.header().number_size == 4 {
            let bits = e.binary32_bits(value, "Lua string integer")?;
            (
                e.widen_binary32_bits(bits, "Lua string integer")?,
                BitVector::from_u64(u64::from(bits), 32).unwrap(),
            )
        } else {
            (value, BitVector::from_u64(value.to_bits(), 64).unwrap())
        })
    } else {
        None
    };
    if matches!(version, Version::Lua51 | Version::Lua52) {
        let integer_bits = e
            .legacy_lua_integer_bits
            .unwrap_or(u16::from(e.runtime.module.header().size_t_size) * 8);
        let (low, high) = match integer_bits {
            32 => (f64::from(i32::MIN), 2147483648.0),
            64 => (-9223372036854775808.0, 9223372036854775808.0),
            _ => {
                return Err(EnvironmentError::unsupported(
                    "Lua legacy string integer",
                    "unsupported target lua_Integer width",
                ));
            }
        };
        let integer = if number >> 64 == 2 {
            let n = number as u64 as i64;
            if integer_bits == 32 {
                i64::from(n as i32)
            } else {
                n
            }
        } else {
            let (n, source) = float.unwrap();
            if let Some(convert) = e.legacy_lua_integer_conversion_with_fp {
                let integer = convert(&mut e.inner, version, source, integer_bits)?;
                if integer_bits == 32 && i32::try_from(integer).is_err() {
                    return Err(EnvironmentError::failure(
                        "Lua legacy string integer",
                        "target binding returned a value outside signed 32-bit range",
                    ));
                }
                integer
            } else if !n.is_finite() || !(low..high).contains(&n) {
                return Err(EnvironmentError::unsupported(
                    "Lua legacy string integer",
                    "out-of-range C numeric conversion requires a target profile",
                ));
            } else {
                target_string_integer(e, source, integer_bits)?
            }
        };
        return Ok(if narrow_legacy {
            (integer as i32) as i64
        } else {
            integer
        });
    }
    let width = e.runtime.module.header().integer_size;
    let integer = if number >> 64 == 2 {
        number as u64 as i64
    } else {
        let (n, source) = float.unwrap();
        let (low, high) = if width == 4 {
            (f64::from(i32::MIN), 2147483648.0)
        } else {
            (-9223372036854775808.0, 9223372036854775808.0)
        };
        if !n.is_finite() || n.trunc() != n || n < low || n >= high {
            return Err(bad_argument(
                e,
                name,
                index,
                "number has no integer representation",
            ));
        }
        target_string_integer(e, source, u16::from(width) * 8)?
    };
    if width == 4 && i32::try_from(integer).is_err() {
        return Err(bad_argument(
            e,
            name,
            index,
            "number has no integer representation",
        ));
    }
    Ok(integer)
}

fn target_string_integer<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    value: BitVector,
    integer_bits: u16,
) -> Result<i64, EnvironmentError> {
    let result = e.inner.evaluate_fp(&FloatingPointRequest::ToInteger {
        value,
        to_bits: integer_bits,
        signed: true,
        round: RoundMode::Zero,
    })?;
    if result.bits() != integer_bits {
        return Err(EnvironmentError::failure(
            "Lua string integer",
            "FP binding returned the wrong integer width",
        ));
    }
    Ok(if integer_bits == 32 {
        i64::from(result.low_u64() as u32 as i32)
    } else {
        result.low_u64() as i64
    })
}

pub(super) fn optional_integer<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
    index: usize,
    default: i64,
    name: &str,
) -> Result<i64, EnvironmentError> {
    if args.get(index - 1).is_none_or(|&value| value == 0) {
        Ok(default)
    } else {
        checked_integer(e, args, index, name, false)
    }
}

pub(super) fn relative_start(pos: i64, len: usize) -> i128 {
    if pos > 0 {
        i128::from(pos)
    } else if pos == 0 {
        1
    } else {
        (len as i128 + i128::from(pos) + 1).max(1)
    }
}

fn start_position(pos: i64, len: usize) -> usize {
    relative_start(pos, len).min(len as i128 + 1) as usize
}

fn end_position(pos: i64, len: usize) -> usize {
    let position = if pos >= 0 {
        i128::from(pos)
    } else {
        len as i128 + i128::from(pos) + 1
    };
    position.clamp(0, len as i128) as usize
}

fn intern_result<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    bytes: &[u8],
) -> Result<Vec<u128>, EnvironmentError> {
    e.runtime
        .heap
        .intern(bytes)
        .map(|value| vec![value])
        .map_err(|error| e.object_error(error))
}

fn len_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let bytes = checked_bytes(e, args, 1, "len")?;
    e.box_length(bytes.len() as u64).map(|value| vec![value])
}

fn sub_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let bytes = checked_bytes(e, args, 1, "sub")?;
    let start = checked_integer(e, args, 2, "sub", false)?;
    let end = optional_integer(e, args, 3, -1, "sub")?;
    let start = start_position(start, bytes.len());
    let end = end_position(end, bytes.len());
    intern_result(
        e,
        if start <= end {
            &bytes[start - 1..end]
        } else {
            b""
        },
    )
}

fn byte_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let bytes = checked_bytes(e, args, 1, "byte")?;
    let start = optional_integer(e, args, 2, 1, "byte")?;
    let end = optional_integer(e, args, 3, start, "byte")?;
    let start = start_position(start, bytes.len());
    let end = end_position(end, bytes.len());
    if start > end {
        return Ok(vec![]);
    }
    let count = end - start + 1;
    let limit = e
        .runtime
        .driver
        .as_ref()
        .map_or(0, |driver| driver.native_result_limit());
    if count > limit || count > i32::MAX as usize {
        return Err(super::base::raise_text(e, b"string slice too long", 1));
    }
    bytes[start - 1..end]
        .iter()
        .map(|&byte| e.box_length(u64::from(byte)))
        .collect()
}

fn char_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let mut bytes = Vec::with_capacity(args.len());
    for index in 1..=args.len() {
        let number = checked_integer(e, args, index, "char", true)?;
        let Ok(byte) = u8::try_from(number) else {
            return Err(bad_argument(
                e,
                "char",
                index,
                if e.runtime.module.header().version == Version::Lua51 {
                    "invalid value"
                } else {
                    "value out of range"
                },
            ));
        };
        bytes.push(byte);
    }
    intern_result(e, &bytes)
}

fn rep_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let bytes = checked_bytes(e, args, 1, "rep")?;
    let version = e.runtime.module.header().version;
    let count = checked_integer(
        e,
        args,
        2,
        "rep",
        matches!(version, Version::Lua51 | Version::Lua52),
    )?;
    let separator = if version == Version::Lua51 || args.get(2).is_none_or(|&v| v == 0) {
        Vec::new()
    } else {
        checked_bytes(e, args, 3, "rep")?
    };
    if count <= 0 {
        return intern_result(e, b"");
    }
    if bytes.is_empty() && separator.is_empty() {
        return intern_result(e, b"");
    }
    let count = usize::try_from(count)
        .map_err(|_| super::base::raise_text(e, b"resulting string too large", 1))?;
    let size = bytes
        .len()
        .checked_mul(count)
        .and_then(|n| {
            separator
                .len()
                .checked_mul(count - 1)
                .and_then(|sep| n.checked_add(sep))
        })
        .ok_or_else(|| super::base::raise_text(e, b"resulting string too large", 1))?;
    if size > i32::MAX as usize {
        return Err(super::base::raise_text(e, b"resulting string too large", 1));
    }
    if size > e.runtime.heap.limits.string_bytes {
        return Err(e.object_error(RuntimeError::StringLimit));
    }
    let mut result = Vec::with_capacity(size);
    for index in 0..count {
        if index != 0 {
            result.extend_from_slice(&separator);
        }
        result.extend_from_slice(&bytes);
    }
    intern_result(e, &result)
}

fn reverse_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let mut bytes = checked_bytes(e, args, 1, "reverse")?;
    bytes.reverse();
    intern_result(e, &bytes)
}

fn case_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
    upper: bool,
) -> Result<Vec<u128>, EnvironmentError> {
    let mut bytes = checked_bytes(e, args, 1, if upper { "upper" } else { "lower" })?;
    for byte in &mut bytes {
        *byte = if e.runtime.module.header().version.is_luajit() {
            if upper {
                byte.to_ascii_uppercase()
            } else {
                byte.to_ascii_lowercase()
            }
        } else if let Some(convert) = e.string_case {
            convert(*byte, upper)
        } else if upper {
            byte.to_ascii_uppercase()
        } else {
            byte.to_ascii_lowercase()
        };
    }
    intern_result(e, &bytes)
}

fn lower_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    case_callback(e, args, false)
}
fn upper_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    case_callback(e, args, true)
}

impl<E: ReferenceEnvironment> RuntimeEnvironment<'_, '_, E> {
    pub fn register_string_len(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(len_callback::<E>)
    }
    pub fn register_string_sub(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(sub_callback::<E>)
    }
    pub fn register_string_byte(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(byte_callback::<E>)
    }
    pub fn register_string_char(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(char_callback::<E>)
    }
    pub fn register_string_rep(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(rep_callback::<E>)
    }
    pub fn register_string_reverse(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(reverse_callback::<E>)
    }
    pub fn register_string_lower(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(lower_callback::<E>)
    }
    pub fn register_string_upper(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(upper_callback::<E>)
    }
}
