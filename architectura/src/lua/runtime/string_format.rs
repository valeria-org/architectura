//! Byte-oriented PUC `string.format` parsing and target formatting boundary.
use super::*;
use crate::reference::{
    BitVector, EnvironmentError, FloatingPointEnvironment, FloatingPointRequest,
    ReferenceEnvironment,
};
use architectura_core::RoundMode;
use flua::Version;

/// Target `printf` conversion for a validated floating format (including `%a`).
/// The callback receives the complete ASCII conversion specification and a
/// Lua-number value; it owns libc, locale, rounding and nonfinite spelling.
pub type StringFormatFloatFunction = fn(Version, &[u8], f64) -> Result<Vec<u8>, EnvironmentError>;

/// Target pointer rendering for Lua 5.4 and LuaJIT `%p`. Abstract object
/// handles do not encode the target's native pointer values.
pub type StringFormatPointerFunction<E> = for<'m, 'data> fn(
    &mut RuntimeEnvironment<'m, 'data, E>,
    u128,
) -> Result<Vec<u8>, EnvironmentError>;

/// Target C cast and, for Lua 5.2, the subsequent proper-range check for
/// `string.format` integer conversions. The source has the chunk's Lua-number
/// width; `integer_bits` is the selected `LUA_INTFRM_T`/`int` width. Return
/// raw integer bits, or None for Lua 5.2's range error. The binding owns FP
/// status and target behavior for invalid casts.
pub type LegacyFormatIntegerConversionWithFp = fn(
    &mut dyn FloatingPointEnvironment,
    Version,
    BitVector,
    u16,
    bool,
) -> Result<Option<u64>, EnvironmentError>;

#[derive(Clone, Copy)]
struct Spec<'a> {
    raw: &'a [u8],
    conversion: u8,
    flags: u8,
    width: usize,
    precision: Option<usize>,
}

const LEFT: u8 = 1;
const PLUS: u8 = 2;
const SPACE: u8 = 4;
const HASH: u8 = 8;
const ZERO: u8 = 16;

fn fail<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    text: impl AsRef<str>,
) -> EnvironmentError {
    super::base::raise_text(e, text.as_ref().as_bytes(), 1)
}

fn parse<'a, E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    bytes: &'a [u8],
    cursor: &mut usize,
) -> Result<Spec<'a>, EnvironmentError> {
    let start = *cursor - 1;
    let mut flags = 0u8;
    let mut count = 0;
    while let Some(&byte) = bytes.get(*cursor) {
        let bit = match byte {
            b'-' => LEFT,
            b'+' => PLUS,
            b' ' => SPACE,
            b'#' => HASH,
            b'0' => ZERO,
            _ => break,
        };
        flags |= bit;
        count += 1;
        *cursor += 1;
        if count >= 6 {
            return Err(fail(e, "invalid format (repeated flags)"));
        }
    }
    let mut width = 0;
    let mut digits = 0;
    while bytes.get(*cursor).is_some_and(u8::is_ascii_digit) {
        if digits == 2 {
            if e.runtime.module.header().version == Version::Lua54 {
                let end = bytes[*cursor..]
                    .iter()
                    .position(u8::is_ascii_alphabetic)
                    .map_or(bytes.len(), |at| *cursor + at + 1);
                return Err(fail(
                    e,
                    format!(
                        "invalid conversion specification: '{}'",
                        String::from_utf8_lossy(&bytes[start..end])
                    ),
                ));
            }
            return Err(fail(e, "invalid format (width or precision too long)"));
        }
        width = width * 10 + usize::from(bytes[*cursor] - b'0');
        *cursor += 1;
        digits += 1;
    }
    let mut precision = None;
    if bytes.get(*cursor) == Some(&b'.') {
        *cursor += 1;
        let mut value = 0;
        digits = 0;
        while bytes.get(*cursor).is_some_and(u8::is_ascii_digit) {
            if digits == 2 {
                if e.runtime.module.header().version == Version::Lua54 {
                    let end = bytes[*cursor..]
                        .iter()
                        .position(u8::is_ascii_alphabetic)
                        .map_or(bytes.len(), |at| *cursor + at + 1);
                    return Err(fail(
                        e,
                        format!(
                            "invalid conversion specification: '{}'",
                            String::from_utf8_lossy(&bytes[start..end])
                        ),
                    ));
                }
                return Err(fail(e, "invalid format (width or precision too long)"));
            }
            value = value * 10 + usize::from(bytes[*cursor] - b'0');
            *cursor += 1;
            digits += 1;
        }
        precision = Some(value);
    }
    let Some(&conversion) = bytes.get(*cursor) else {
        return Err(fail(e, "invalid conversion specification"));
    };
    *cursor += 1;
    Ok(Spec {
        raw: &bytes[start..*cursor],
        conversion,
        flags,
        width,
        precision,
    })
}

fn parse_jit<'a, E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    bytes: &'a [u8],
    cursor: &mut usize,
) -> Result<Spec<'a>, EnvironmentError> {
    let start = *cursor - 1;
    let mut flags = 0;
    while let Some(&byte) = bytes.get(*cursor) {
        let bit = match byte {
            b'-' => LEFT,
            b'+' => PLUS,
            b' ' => SPACE,
            b'#' => HASH,
            b'0' => ZERO,
            _ => break,
        };
        flags |= bit;
        *cursor += 1;
    }
    let mut width = 0;
    for _ in 0..2 {
        if let Some(&byte) = bytes.get(*cursor).filter(|byte| byte.is_ascii_digit()) {
            width = width * 10 + usize::from(byte - b'0');
            *cursor += 1;
        }
    }
    let mut precision = None;
    if bytes.get(*cursor) == Some(&b'.') {
        *cursor += 1;
        let mut value = 0;
        for _ in 0..2 {
            if let Some(&byte) = bytes.get(*cursor).filter(|byte| byte.is_ascii_digit()) {
                value = value * 10 + usize::from(byte - b'0');
                *cursor += 1;
            }
        }
        precision = Some(value);
    }
    let conversion = bytes.get(*cursor).copied().unwrap_or(0);
    if !matches!(
        conversion,
        b'd' | b'i'
            | b'u'
            | b'o'
            | b'x'
            | b'X'
            | b'c'
            | b's'
            | b'q'
            | b'p'
            | b'a'
            | b'A'
            | b'e'
            | b'E'
            | b'f'
            | b'F'
            | b'g'
            | b'G'
    ) {
        let end = (*cursor + usize::from(conversion >= 32)).min(bytes.len());
        return Err(fail(
            e,
            format!(
                "invalid option '{}' to 'format'",
                String::from_utf8_lossy(&bytes[start..end])
            ),
        ));
    }
    *cursor += 1;
    Ok(Spec {
        raw: &bytes[start..*cursor],
        conversion,
        flags,
        width,
        precision,
    })
}

fn valid_flags(spec: Spec<'_>, version: Version) -> bool {
    if version != Version::Lua54 {
        return true;
    }
    let permitted = match spec.conversion {
        b'c' | b'p' => LEFT,
        b's' => LEFT,
        b'd' | b'i' => LEFT | PLUS | ZERO | SPACE,
        b'u' => LEFT | ZERO,
        b'o' | b'x' | b'X' => LEFT | HASH | ZERO,
        b'a' | b'A' | b'e' | b'E' | b'f' | b'g' | b'G' => LEFT | PLUS | SPACE | HASH | ZERO,
        b'q' => return true,
        _ => return true,
    };
    spec.flags & !permitted == 0
        && (!matches!(spec.conversion, b'c' | b'p') || spec.precision.is_none())
}

fn append<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    out: &mut Vec<u8>,
    item: &[u8],
) -> Result<(), EnvironmentError> {
    if out
        .len()
        .checked_add(item.len())
        .is_none_or(|n| n > e.runtime.heap.limits.string_bytes)
    {
        return Err(fail(e, "format result too large"));
    }
    out.extend_from_slice(item);
    Ok(())
}

fn pad(bytes: &[u8], width: usize, left: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(width.max(bytes.len()));
    let extra = width.saturating_sub(bytes.len());
    if !left {
        out.resize(extra, b' ');
    }
    out.extend_from_slice(bytes);
    if left {
        out.resize(out.len() + extra, b' ');
    }
    out
}

fn integer_text(spec: Spec<'_>, n: i64, integer_size: u8) -> Vec<u8> {
    let n = if integer_size == 4 {
        i64::from(n as i32)
    } else {
        n
    };
    let signed = matches!(spec.conversion, b'd' | b'i');
    let unsigned = if integer_size == 4 {
        u64::from(n as u32)
    } else {
        n as u64
    };
    let mut sign = Vec::new();
    let value = if signed {
        if n < 0 {
            sign.push(b'-');
            n.unsigned_abs()
        } else if spec.flags & PLUS != 0 {
            sign.push(b'+');
            n as u64
        } else if spec.flags & SPACE != 0 {
            sign.push(b' ');
            n as u64
        } else {
            n as u64
        }
    } else {
        unsigned
    };
    let mut digits = match spec.conversion {
        b'o' => format!("{value:o}").into_bytes(),
        b'x' => format!("{value:x}").into_bytes(),
        b'X' => format!("{value:X}").into_bytes(),
        _ => value.to_string().into_bytes(),
    };
    if spec.precision == Some(0) && value == 0 {
        digits.clear();
    }
    let mut prefix = Vec::new();
    if spec.flags & HASH != 0 {
        match spec.conversion {
            b'o' if digits.first() != Some(&b'0')
                && spec.precision.unwrap_or(0) <= digits.len() =>
            {
                prefix.push(b'0');
            }
            b'x' if value != 0 => prefix.extend_from_slice(b"0x"),
            b'X' if value != 0 => prefix.extend_from_slice(b"0X"),
            _ => {}
        }
    }
    let precision = spec.precision.unwrap_or(0);
    if precision > digits.len() {
        let mut leading = vec![b'0'; precision - digits.len()];
        leading.extend(digits);
        digits = leading;
    }
    let core_len = sign.len() + prefix.len() + digits.len();
    let padding = spec.width.saturating_sub(core_len);
    let mut out = Vec::with_capacity(core_len + padding);
    let zero_padding = spec.flags & ZERO != 0 && spec.flags & LEFT == 0 && spec.precision.is_none();
    if !zero_padding && spec.flags & LEFT == 0 {
        out.resize(padding, b' ');
    }
    out.extend(sign);
    out.extend(prefix);
    if zero_padding {
        out.resize(out.len() + padding, b'0');
    }
    out.extend(digits);
    if spec.flags & LEFT != 0 {
        out.resize(out.len() + padding, b' ');
    }
    out
}

fn quoted(bytes: &[u8], version: Version, class: Option<StringPatternClassFunction>) -> Vec<u8> {
    let mut out = vec![b'"'];
    for (index, &byte) in bytes.iter().enumerate() {
        if matches!(byte, b'"' | b'\\' | b'\n') {
            out.push(b'\\');
            out.push(byte);
        } else if version == Version::Lua51 && byte == b'\r' {
            out.extend_from_slice(b"\\r");
        } else if version == Version::Lua51 && byte == 0 {
            out.extend_from_slice(b"\\000");
        } else if version != Version::Lua51
            && class.map_or(byte < 32 || byte == 127, |class| class(b'c', byte))
        {
            out.push(b'\\');
            if bytes.get(index + 1).is_some_and(u8::is_ascii_digit) {
                out.extend_from_slice(format!("{byte:03}").as_bytes());
            } else {
                out.extend_from_slice(byte.to_string().as_bytes());
            }
        } else {
            out.push(byte);
        }
    }
    out.push(b'"');
    out
}

fn tostring_bytes<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    value: u128,
    strict: bool,
) -> Result<Vec<u8>, EnvironmentError> {
    if strict {
        return super::string_library::checked_bytes(e, &[value], 1, "format");
    }
    let result = super::base::tostring_callback(e, &[value])?;
    let Some(&value) = result.first() else {
        return Err(fail(e, "'__tostring' must return a string"));
    };
    if value >> 64 == 4 {
        return e
            .runtime
            .heap
            .string(value)
            .map(|s| s.to_vec())
            .map_err(|error| e.object_error(error));
    }
    Err(fail(e, "'__tostring' must return a string"))
}

fn float_value<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
    index: usize,
) -> Result<f64, EnvironmentError> {
    let Some(&value) = args.get(index - 1) else {
        return Err(super::string_library::bad_argument(
            e, "format", index, "no value",
        ));
    };
    e.runtime
        .heap
        .validate(value)
        .map_err(|error| e.object_error(error))?;
    let Some(number) = e.coerce_number(value, false)? else {
        return Err(super::string_library::bad_argument(
            e,
            "format",
            index,
            "number expected",
        ));
    };
    if number >> 64 == 2 {
        let header = e.runtime.module.header();
        let integer = if header.version.is_luajit() {
            i64::from(number as u64 as i32)
        } else {
            number as u64 as i64
        };
        let bits = if header.number_size == 4 && !header.integral_numbers {
            32
        } else {
            64
        };
        e.integer_to_float(integer, bits, "Lua string.format")
    } else {
        e.narrow_binary32_float(f64::from_bits(number as u64), "Lua string.format")
    }
}

fn float_text<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    spec: &[u8],
    number: f64,
) -> Result<Vec<u8>, EnvironmentError> {
    let formatter = e.string_format_float.ok_or_else(|| {
        EnvironmentError::unsupported(
            "Lua string.format",
            "target floating printf formatter is not bound",
        )
    })?;
    formatter(e.runtime.module.header().version, spec, number)
}

fn literal<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    value: u128,
    version: Version,
) -> Result<Vec<u8>, EnvironmentError> {
    match value >> 64 {
        4 => {
            let bytes = e
                .runtime
                .heap
                .string(value)
                .map(|bytes| bytes.to_vec())
                .map_err(|error| e.object_error(error))?;
            Ok(quoted(&bytes, version, e.string_pattern_class))
        }
        2 if matches!(version, Version::Lua53 | Version::Lua54) => {
            let number = value as u64 as i64;
            let width = e.runtime.module.header().integer_size;
            let text = if number
                == if width == 4 {
                    i64::from(i32::MIN)
                } else {
                    i64::MIN
                } {
                if width == 4 {
                    "0x80000000".to_owned()
                } else {
                    "0x8000000000000000".to_owned()
                }
            } else {
                number.to_string()
            };
            Ok(text.into_bytes())
        }
        3 if matches!(version, Version::Lua53 | Version::Lua54) => {
            let number = f64::from_bits(value as u64);
            let number = e.narrow_binary32_float(number, "Lua string.format")?;
            if version == Version::Lua54 {
                if number.is_nan() {
                    return Ok(b"(0/0)".to_vec());
                }
                if number == f64::INFINITY {
                    return Ok(b"1e9999".to_vec());
                }
                if number == f64::NEG_INFINITY {
                    return Ok(b"-1e9999".to_vec());
                }
            }
            float_text(e, b"%a", number)
        }
        0 if matches!(version, Version::Lua53 | Version::Lua54) => Ok(b"nil".to_vec()),
        1 if matches!(version, Version::Lua53 | Version::Lua54) => {
            Ok(if value == crate::lua::FALSE_VALUE {
                b"false".to_vec()
            } else {
                b"true".to_vec()
            })
        }
        _ if matches!(version, Version::Lua51 | Version::Lua52) => {
            let bytes = tostring_bytes(e, value, true)?;
            Ok(quoted(&bytes, version, e.string_pattern_class))
        }
        _ => Err(super::string_library::bad_argument(
            e,
            "format",
            2,
            "value has no literal form",
        )),
    }
}

fn jit_integer_bits<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
    index: usize,
    unsigned: bool,
) -> Result<u64, EnvironmentError> {
    let value = args[index - 1];
    e.runtime
        .heap
        .validate(value)
        .map_err(|error| e.object_error(error))?;
    if value >> 64 == 8 {
        return match e
            .runtime
            .heap
            .cdata(value)
            .map_err(|error| e.object_error(error))?
        {
            CdataValue::Int64(number) => Ok(number as u64),
            CdataValue::Uint64(number) => Ok(number),
            _ => Err(super::string_library::bad_argument(
                e,
                "format",
                index,
                "number expected, got cdata",
            )),
        };
    }
    let Some(number) = e.coerce_number(value, false)? else {
        return Err(super::string_library::bad_argument(
            e,
            "format",
            index,
            &format!(
                "number expected, got {}",
                std::str::from_utf8(super::base::type_name(value)).unwrap()
            ),
        ));
    };
    if number >> 64 == 2 {
        return Ok(((number as u64 as i32) as i64) as u64);
    }
    // The VM uses lj_num2i64/lj_num2u64 here, just as its FFI numeric
    // conversions do. Share their target profile, including exceptional
    // results and observable FP status.
    e.ffi_integer(number, unsigned)?.ok_or_else(|| {
        EnvironmentError::unsupported(
            "LuaJIT string.format integer",
            "out-of-range target numeric conversion is not bound",
        )
    })
}

fn jit_format_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let format = super::string_library::checked_bytes(e, args, 1, "format")?;
    let mut out = Vec::new();
    let mut cursor = 0;
    let mut arg = 1;
    while cursor < format.len() {
        if format[cursor] != b'%' {
            append(e, &mut out, &format[cursor..cursor + 1])?;
            cursor += 1;
            continue;
        }
        cursor += 1;
        if format.get(cursor) == Some(&b'%') {
            append(e, &mut out, b"%")?;
            cursor += 1;
            continue;
        }
        arg += 1;
        if arg > args.len() {
            return Err(super::string_library::bad_argument(
                e, "format", arg, "no value",
            ));
        }
        let spec = parse_jit(e, &format, &mut cursor)?;
        let value = args[arg - 1];
        e.runtime
            .heap
            .validate(value)
            .map_err(|error| e.object_error(error))?;
        let formatted = match spec.conversion {
            b'd' | b'i' | b'u' | b'o' | b'x' | b'X' => {
                let unsigned = matches!(spec.conversion, b'u' | b'o' | b'x' | b'X');
                let bits = jit_integer_bits(e, args, arg, unsigned)?;
                integer_text(spec, bits as i64, 8)
            }
            b'c' => {
                let number = super::string_library::checked_integer(e, args, arg, "format", false)?;
                pad(&[number as u8], spec.width, spec.flags & LEFT != 0)
            }
            b's' | b'q' => {
                let bytes = tostring_bytes(e, value, false)?;
                if spec.conversion == b'q' {
                    quoted(&bytes, Version::Lua52, None)
                } else {
                    let visible = if let Some(precision) = spec.precision {
                        &bytes[..bytes.len().min(precision)]
                    } else {
                        &bytes
                    };
                    pad(visible, spec.width, spec.flags & LEFT != 0)
                }
            }
            b'p' => {
                if value == 0 {
                    b"NULL".to_vec()
                } else {
                    let formatter = e.string_format_pointer.ok_or_else(|| {
                        EnvironmentError::unsupported(
                            "LuaJIT string.format",
                            "target object-pointer formatter is not bound",
                        )
                    })?;
                    formatter(e, value)?
                }
            }
            b'a' | b'A' | b'e' | b'E' | b'f' | b'F' | b'g' | b'G' => {
                let number = float_value(e, args, arg)?;
                float_text(e, spec.raw, number)?
            }
            _ => unreachable!(),
        };
        append(e, &mut out, &formatted)?;
    }
    e.runtime
        .heap
        .intern(&out)
        .map(|value| vec![value])
        .map_err(|error| e.object_error(error))
}

fn legacy_format_integer_bits<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
    index: usize,
    version: Version,
    integer_size: u8,
    unsigned: bool,
) -> Result<u64, EnvironmentError> {
    let integer_bits = match integer_size {
        4 => 32,
        8 => 64,
        _ => {
            return Err(EnvironmentError::unsupported(
                "Lua string.format integer",
                "unsupported target C integer width",
            ));
        }
    };
    let value = args[index - 1];
    let header = e.runtime.module.header();
    let (integral_numbers, number_size) = (header.integral_numbers, header.number_size);
    let boxed = e.coerce_number(value, false)?.ok_or_else(|| {
        super::string_library::bad_argument(e, "format", index, "number expected")
    })?;
    if integral_numbers && boxed >> 64 == 2 {
        let n = boxed as u64 as i64;
        let valid = integer_bits == 64
            || if unsigned {
                (0..=i64::from(u32::MAX)).contains(&n)
            } else {
                i32::try_from(n).is_ok()
            };
        if version == Version::Lua52 && (!valid || unsigned && n < 0) {
            return Err(super::string_library::bad_argument(
                e,
                "format",
                index,
                if unsigned {
                    "not a non-negative number in proper range"
                } else {
                    "not a number in proper range"
                },
            ));
        }
        return Ok(if integer_bits == 32 {
            u64::from(n as u32)
        } else {
            n as u64
        });
    }
    let (number, source, portable_integer) = if boxed >> 64 == 2 {
        let integer = boxed as u64 as i64;
        let number =
            match e.integer_to_float(integer, u16::from(number_size) * 8, "Lua string.format") {
                Ok(number) => number,
                Err(EnvironmentError::Unsupported {
                    surface: "floating point",
                    detail,
                }) if detail == "ConcreteEnvironment requires an explicit FP hook"
                    && (if number_size == 4 {
                        (integer as f32 as f64) as i128 == i128::from(integer)
                    } else {
                        (integer as f64) as i128 == i128::from(integer)
                    }) =>
                {
                    if number_size == 4 {
                        f64::from(integer as f32)
                    } else {
                        integer as f64
                    }
                }
                Err(error) => return Err(error),
            };
        let source = if number_size == 4 {
            BitVector::from_u64(u64::from((number as f32).to_bits()), 32).unwrap()
        } else {
            BitVector::from_u64(number.to_bits(), 64).unwrap()
        };
        let exact =
            number.is_finite() && number.fract() == 0.0 && (number as i128) == i128::from(integer);
        (number, source, exact.then_some(integer))
    } else if number_size == 4 && !integral_numbers {
        let bits = e.binary32_bits(f64::from_bits(boxed as u64), "Lua string.format")?;
        (
            e.widen_binary32_bits(bits, "Lua string.format")?,
            BitVector::from_u64(u64::from(bits), 32).unwrap(),
            None,
        )
    } else {
        let number = f64::from_bits(boxed as u64);
        (
            number,
            BitVector::from_u64(number.to_bits(), 64).unwrap(),
            None,
        )
    };
    if let Some(convert) = e.legacy_format_integer_conversion_with_fp {
        let result = convert(&mut e.inner, version, source, integer_bits, unsigned)?;
        return match result {
            Some(bits) if integer_bits == 32 && bits > u64::from(u32::MAX) => {
                Err(EnvironmentError::failure(
                    "Lua string.format integer",
                    "target binding returned bits outside the C integer width",
                ))
            }
            Some(bits) => Ok(bits),
            None if version == Version::Lua52 => Err(super::string_library::bad_argument(
                e,
                "format",
                index,
                if unsigned {
                    "not a non-negative number in proper range"
                } else {
                    "not a number in proper range"
                },
            )),
            None => Err(EnvironmentError::unsupported(
                "Lua string.format integer",
                "target C numeric conversion is not bound",
            )),
        };
    }
    let signed_low = if integer_bits == 32 {
        f64::from(i32::MIN)
    } else {
        -9223372036854775808.0
    };
    let signed_high = if integer_bits == 32 {
        2147483648.0
    } else {
        9223372036854775808.0
    };
    let unsigned_high = if integer_bits == 32 {
        4294967296.0
    } else {
        18446744073709551616.0
    };
    let signed_request = !unsigned || number < 0.0;
    let truncated = number.trunc();
    let valid = if version == Version::Lua52 && unsigned {
        (0.0..unsigned_high).contains(&truncated)
    } else if signed_request {
        (signed_low..signed_high).contains(&truncated)
    } else {
        (0.0..unsigned_high).contains(&truncated)
    };
    if !number.is_finite() || !valid {
        return if version == Version::Lua52 {
            Err(super::string_library::bad_argument(
                e,
                "format",
                index,
                if unsigned {
                    "not a non-negative number in proper range"
                } else {
                    "not a number in proper range"
                },
            ))
        } else {
            Err(EnvironmentError::unsupported(
                "Lua string.format integer",
                "target C numeric conversion is not bound",
            ))
        };
    }
    let request = FloatingPointRequest::ToInteger {
        value: source,
        to_bits: integer_bits,
        signed: signed_request,
        round: RoundMode::Zero,
    };
    let result = match e.inner.evaluate_fp(&request) {
        Ok(result) => result,
        Err(EnvironmentError::Unsupported {
            surface: "floating point",
            detail,
        }) if detail == "ConcreteEnvironment requires an explicit FP hook"
            && portable_integer.is_some() =>
        {
            let integer = portable_integer.unwrap() as u64;
            return Ok(if integer_bits == 32 {
                integer & u64::from(u32::MAX)
            } else {
                integer
            });
        }
        Err(error) => return Err(error),
    };
    if result.bits() != integer_bits {
        return Err(EnvironmentError::failure(
            "Lua string.format integer",
            "FP binding returned the wrong integer width",
        ));
    }
    Ok(if integer_bits == 32 {
        result.low_u64() & u64::from(u32::MAX)
    } else {
        result.low_u64()
    })
}

fn format_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let version = e.runtime.module.header().version;
    let format = super::string_library::checked_bytes(e, args, 1, "format")?;
    let mut out = Vec::new();
    let mut cursor = 0;
    let mut arg = 1;
    while cursor < format.len() {
        if format[cursor] != b'%' {
            append(e, &mut out, &format[cursor..cursor + 1])?;
            cursor += 1;
            continue;
        }
        cursor += 1;
        if format.get(cursor) == Some(&b'%') {
            append(e, &mut out, b"%")?;
            cursor += 1;
            continue;
        }
        arg += 1;
        if arg > args.len() {
            return Err(super::string_library::bad_argument(
                e, "format", arg, "no value",
            ));
        }
        let spec = parse(e, &format, &mut cursor)?;
        if !valid_flags(spec, version) {
            return Err(fail(
                e,
                format!(
                    "invalid conversion specification: '{}'",
                    String::from_utf8_lossy(spec.raw)
                ),
            ));
        }
        let value = args[arg - 1];
        e.runtime
            .heap
            .validate(value)
            .map_err(|error| e.object_error(error))?;
        let formatted = match spec.conversion {
            b'd' | b'i' | b'u' | b'o' | b'x' | b'X' => {
                let size = if matches!(version, Version::Lua51 | Version::Lua52) {
                    e.legacy_format_integer_size
                        .unwrap_or(e.string_pack_profile.long_size)
                } else {
                    e.runtime.module.header().integer_size
                };
                let n = if matches!(version, Version::Lua51 | Version::Lua52) {
                    legacy_format_integer_bits(
                        e,
                        args,
                        arg,
                        version,
                        size,
                        matches!(spec.conversion, b'u' | b'o' | b'x' | b'X'),
                    )? as i64
                } else {
                    super::string_library::checked_integer(e, args, arg, "format", false)?
                };
                integer_text(spec, n, size)
            }
            b'c' => {
                let n = if version == Version::Lua51 {
                    legacy_format_integer_bits(e, args, arg, version, 4, false)? as i64
                } else {
                    super::string_library::checked_integer(e, args, arg, "format", false)?
                };
                let mut text = pad(&[n as u8], spec.width, spec.flags & LEFT != 0);
                if version == Version::Lua51 {
                    text.truncate(text.iter().position(|&b| b == 0).unwrap_or(text.len()));
                }
                text
            }
            b's' => {
                let bytes = tostring_bytes(e, value, version == Version::Lua51)?;
                if spec.raw.len() == 2 && matches!(version, Version::Lua53 | Version::Lua54) {
                    bytes
                } else {
                    if matches!(version, Version::Lua53 | Version::Lua54) && bytes.contains(&0) {
                        return Err(super::string_library::bad_argument(
                            e,
                            "format",
                            arg,
                            "string contains zeros",
                        ));
                    }
                    let visible = if matches!(version, Version::Lua51 | Version::Lua52)
                        && spec.precision.is_none()
                        && bytes.len() >= 100
                    {
                        bytes.as_slice()
                    } else {
                        bytes.split(|&b| b == 0).next().unwrap_or_default()
                    };
                    let visible = if let Some(precision) = spec.precision {
                        &visible[..visible.len().min(precision)]
                    } else {
                        visible
                    };
                    pad(visible, spec.width, spec.flags & LEFT != 0)
                }
            }
            b'q' => {
                if version == Version::Lua54 && spec.raw.len() != 2 {
                    return Err(fail(e, "specifier '%q' cannot have modifiers"));
                }
                literal(e, value, version)?
            }
            b'a' | b'A' | b'e' | b'E' | b'f' | b'g' | b'G'
                if matches!(version, Version::Lua53 | Version::Lua54)
                    || !matches!(spec.conversion, b'a' | b'A') =>
            {
                let number = float_value(e, args, arg)?;
                float_text(e, spec.raw, number)?
            }
            b'p' if version == Version::Lua54 => {
                let text = if value == 0 {
                    b"(null)".to_vec()
                } else {
                    let formatter = e.string_format_pointer.ok_or_else(|| {
                        EnvironmentError::unsupported(
                            "Lua string.format",
                            "target object-pointer formatter is not bound",
                        )
                    })?;
                    formatter(e, value)?
                };
                pad(&text, spec.width, spec.flags & LEFT != 0)
            }
            _ => {
                return Err(fail(
                    e,
                    if version == Version::Lua54 {
                        format!(
                            "invalid conversion '{}' to 'format'",
                            String::from_utf8_lossy(spec.raw)
                        )
                    } else {
                        format!(
                            "invalid option '%{}' to 'format'",
                            char::from(spec.conversion)
                        )
                    },
                ))
            }
        };
        append(e, &mut out, &formatted)?;
    }
    e.runtime
        .heap
        .intern(&out)
        .map(|value| vec![value])
        .map_err(|error| e.object_error(error))
}

impl<E: ReferenceEnvironment> RuntimeEnvironment<'_, '_, E> {
    /// Register PUC or LuaJIT `string.format`; target-dependent floating and
    /// pointer conversions require explicit bindings.
    pub fn register_string_format(&mut self) -> Result<u128, RuntimeError> {
        if self.runtime.module.header().version.is_luajit() {
            return self.register_native(jit_format_callback::<E>);
        }
        self.register_native(format_callback::<E>)
    }
}
