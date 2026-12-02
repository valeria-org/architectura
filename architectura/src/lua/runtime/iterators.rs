//! Standard `next` over logical tables, with a target traversal-order binding.
use super::*;
use crate::reference::{
    BitVector, EnvironmentError, FloatingPointEnvironment, FloatingPointRequest,
    ReferenceEnvironment,
};
use architectura_core::RoundMode;
use flua::Version;

/// Target-specific table successor. A callback may capture native array/hash
/// history and must return a live key/value pair, or None at the end.
pub type TableNextFunction =
    dyn FnMut(&LuaHeap, u128, u128) -> Result<Option<(u128, u128)>, EnvironmentError> + Send;

/// Native LuaJIT ITERN traversal. The input is the next array/hash slot
/// index; the returned index is the next cursor, followed by a live pair.
/// The binding owns native table layout and mutation history.
pub type JitTableCursorFunction =
    dyn FnMut(&LuaHeap, u128, u32) -> Result<Option<(u32, u128, u128)>, EnvironmentError> + Send;

/// Target conversion of a LuaJIT floating value to signed-32 for `ipairs`
/// controls and `ISTYPE` integer assertions. Integer tags bypass it.
pub type JitIteratorIndexConversion = fn(f64) -> Result<i32, EnvironmentError>;

/// Target float-to-signed-32 conversion with observable FP status. This
/// binding takes precedence over the bits-only iterator conversion.
pub type JitIteratorIndexConversionWithFp =
    fn(&mut dyn FloatingPointEnvironment, f64) -> Result<i32, EnvironmentError>;

/// Status-aware x64 CVTTSD2SI for LuaJIT `ipairs` and `ISTYPE`. The target FP
/// environment owns exception and trap policy; invalid conversions yield the
/// x64 indefinite integer after the request completes.
pub fn x64_jit_int32_from_float_with_fp(
    fp: &mut dyn FloatingPointEnvironment,
    n: f64,
) -> Result<i32, EnvironmentError> {
    let (result, _) = fp.evaluate_fp_with_status(&FloatingPointRequest::ToInteger {
        value: BitVector::from_u64(n.to_bits(), 64).unwrap(),
        to_bits: 32,
        signed: true,
        round: RoundMode::Zero,
    })?;
    if result.bits() != 32 {
        return Err(EnvironmentError::failure(
            "LuaJIT iterator index",
            "FP binding returned the wrong integer width",
        ));
    }
    if !n.is_finite() || n < f64::from(i32::MIN) || n >= 2147483648.0 {
        return Ok(i32::MIN);
    }
    let expected = n.trunc() as i32;
    if result.low_u64() as u32 != expected as u32 {
        return Err(EnvironmentError::failure(
            "LuaJIT iterator index",
            "FP binding disagrees with x64 signed truncation",
        ));
    }
    Ok(expected)
}

/// LuaJIT's unchecked number-to-int32 conversion on the selected target.
/// The default is the x64 CVTTSD2SI profile used by its iterator and fast
/// function integer checks.
impl<E: ReferenceEnvironment> RuntimeEnvironment<'_, '_, E> {
    pub(super) fn jit_int32_from_float(&mut self, n: f64) -> Result<i32, EnvironmentError> {
        if let Some(convert) = self.luajit_iterator_index_conversion_with_fp {
            convert(&mut self.inner, n)
        } else if let Some(convert) = self.luajit_iterator_index_conversion {
            convert(n)
        } else if !n.is_finite() || n < f64::from(i32::MIN) || n >= 2147483648.0 {
            Ok(i32::MIN)
        } else {
            let request = FloatingPointRequest::ToInteger {
                value: BitVector::from_u64(n.to_bits(), 64).unwrap(),
                to_bits: 32,
                signed: true,
                round: RoundMode::Zero,
            };
            let result = match self.inner.evaluate_fp(&request) {
                Ok(result) => result,
                Err(EnvironmentError::Unsupported {
                    surface: "floating point",
                    detail,
                }) if detail == "ConcreteEnvironment requires an explicit FP hook" => {
                    return Ok(n as i32);
                }
                Err(error) => return Err(error),
            };
            if result.bits() != 32 {
                return Err(EnvironmentError::failure(
                    "LuaJIT iterator index",
                    "FP binding returned the wrong integer width",
                ));
            }
            let expected = n.trunc() as i32;
            if result.low_u64() as u32 != expected as u32 {
                return Err(EnvironmentError::failure(
                    "LuaJIT iterator index",
                    "FP binding disagrees with x64 signed truncation",
                ));
            }
            Ok(expected)
        }
    }
}

pub(super) fn next_callback<E: ReferenceEnvironment>(
    environment: &mut RuntimeEnvironment<'_, '_, E>,
    arguments: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let Some(&table) = arguments.first() else {
        return Err(environment.object_error(RuntimeError::TypeError));
    };
    environment
        .runtime
        .heap
        .validate(table)
        .map_err(|error| environment.object_error(error))?;
    if table >> 64 != 5 {
        return Err(environment.object_error(RuntimeError::TypeError));
    }
    let previous = arguments.get(1).copied().unwrap_or(0);
    let header = environment.runtime.module.header();
    let version = header.version;
    let number_size = header.number_size;
    let integral_numbers = header.integral_numbers;
    let integer_width = if matches!(version, Version::Lua53 | Version::Lua54) {
        Some(header.integer_size)
    } else if integral_numbers {
        Some(number_size)
    } else if version.is_luajit() && environment.luajit_dualnum {
        Some(4)
    } else {
        None
    };
    let result = if let Some(next) = environment.table_next.as_mut() {
        next(&environment.runtime.heap, table, previous)?
    } else {
        let raw = environment.runtime.heap.raw_next_key(table, previous);
        let raw = match raw {
            Ok(entry) => entry,
            Err(RuntimeError::InvalidNextKey) => {
                return Err(
                    environment.vm_fail(RuntimeError::InvalidNextKey, b"invalid key to 'next'")
                );
            }
            Err(error) => return Err(environment.object_error(error)),
        };
        let float_integer = raw.and_then(|(key, value)| match key {
            super::Key::Integer(n)
                if integer_width.is_none()
                    || version.is_luajit()
                        && environment.luajit_dualnum
                        && i32::try_from(n).is_err() =>
            {
                Some((n, value))
            }
            _ => None,
        });
        let result = if let Some((n, value)) = float_integer {
            let number = match environment.integer_to_float(
                n,
                u16::from(number_size) * 8,
                "Lua next integer key",
            ) {
                Ok(number) => number,
                Err(EnvironmentError::Unsupported {
                    surface: "floating point",
                    detail,
                }) if detail == "ConcreteEnvironment requires an explicit FP hook" => {
                    if number_size == 4 {
                        (n as f32) as f64
                    } else {
                        n as f64
                    }
                }
                Err(error) => return Err(error),
            };
            if !number.is_finite()
                || number < i64::MIN as f64
                || number >= 9223372036854775808.0
                || number as i64 != n
            {
                return Err(environment.object_error(RuntimeError::IntegerRepresentationError));
            }
            Ok(Some((
                crate::lua::FLOAT_TAG | u128::from(number.to_bits()),
                value,
            )))
        } else if version.is_luajit() && environment.luajit_dualnum {
            environment.runtime.heap.raw_next_dualnum(table, previous)
        } else {
            environment.runtime.heap.raw_next(
                table,
                previous,
                integer_width,
                number_size,
                integral_numbers,
            )
        };
        match result {
            Ok(pair) => pair,
            Err(RuntimeError::InvalidNextKey) => {
                return Err(
                    environment.vm_fail(RuntimeError::InvalidNextKey, b"invalid key to 'next'")
                );
            }
            Err(error) => return Err(environment.object_error(error)),
        }
    };
    match result {
        Some((key, value)) => {
            if key == 0 || value == 0 {
                return Err(EnvironmentError::failure(
                    "Lua next binding",
                    "binding returned a nil key or value",
                ));
            }
            environment
                .runtime
                .heap
                .validate(key)
                .and_then(|()| environment.runtime.heap.validate(value))
                .map_err(|error| environment.object_error(error))?;
            if environment.table_next.is_some()
                && environment.runtime.heap.raw_get(table, key).ok() != Some(value)
            {
                return Err(EnvironmentError::failure(
                    "Lua next binding",
                    "binding returned a missing or mismatched table entry",
                ));
            }
            Ok(vec![key, value])
        }
        None => Ok(vec![0]),
    }
}

pub(super) fn pairs_callback<E: ReferenceEnvironment>(
    environment: &mut RuntimeEnvironment<'_, '_, E>,
    arguments: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let Some(&table) = arguments.first() else {
        return Err(environment.object_error(RuntimeError::TypeError));
    };
    environment
        .runtime
        .heap
        .validate(table)
        .map_err(|error| environment.object_error(error))?;
    let metamethods = match environment.runtime.module.header().version {
        Version::Lua52 | Version::Lua53 | Version::Lua54 => true,
        Version::LuaJit21 | Version::LuaJit21BitOps => {
            table >> 64 == 8 || environment.luajit_pairs_metamethod
        }
        Version::Lua51 => false,
    };
    if metamethods {
        let method = environment.metamethod_for(table, b"__pairs")?;
        if method != 0 {
            let mut results = environment.call_metamethod(method, &[table])?;
            if !environment.runtime.module.header().version.is_luajit() {
                results.resize(3, 0);
                results.truncate(3);
            }
            return Ok(results);
        }
    }
    if table >> 64 != 5 {
        return Err(environment.object_error(RuntimeError::TypeError));
    }
    let next = environment
        .register_next()
        .map_err(|error| environment.object_error(error))?;
    Ok(vec![next, table, 0])
}

pub(super) fn ipairs_integer<E: ReferenceEnvironment>(
    environment: &mut RuntimeEnvironment<'_, '_, E>,
    value: u128,
) -> Result<i64, EnvironmentError> {
    let header = environment.runtime.module.header();
    let version = header.version;
    let number_size = header.number_size;
    let width = if matches!(version, Version::Lua53 | Version::Lua54) {
        header.integer_size
    } else {
        4
    };
    let Some(number) = environment.coerce_number(value, false)? else {
        return Err(environment.object_error(RuntimeError::TypeError));
    };
    let integer = if number >> 64 == 2 {
        let n = number as u64 as i64;
        if matches!(version, Version::Lua53 | Version::Lua54)
            && width == 4
            && i32::try_from(n).is_err()
        {
            return Err(environment.object_error(RuntimeError::IntegerRepresentationError));
        }
        if width == 4 {
            (n as i32) as i64
        } else {
            n
        }
    } else {
        let n = f64::from_bits(number as u64);
        if version.is_luajit() {
            i64::from(environment.jit_int32_from_float(n)?)
        } else {
            let (n, source) = if number_size == 4 {
                let bits = environment.binary32_bits(n, "Lua iterator control")?;
                (
                    environment.widen_binary32_bits(bits, "Lua iterator control")?,
                    BitVector::from_u64(u64::from(bits), 32).unwrap(),
                )
            } else {
                (n, BitVector::from_u64(n.to_bits(), 64).unwrap())
            };
            let legacy = matches!(version, Version::Lua51 | Version::Lua52);
            let (minimum, maximum, bits) = if legacy {
                (-9223372036854775808.0, 9223372036854775808.0, 64)
            } else if width == 4 {
                (f64::from(i32::MIN), 2147483648.0, 32)
            } else {
                (-9223372036854775808.0, 9223372036854775808.0, 64)
            };
            if !n.is_finite() || (!legacy && n.trunc() != n) || n < minimum || n >= maximum {
                return Err(environment.object_error(RuntimeError::IntegerRepresentationError));
            }
            let result = environment
                .inner
                .evaluate_fp(&FloatingPointRequest::ToInteger {
                    value: source,
                    to_bits: bits,
                    signed: true,
                    round: RoundMode::Zero,
                })?;
            if result.bits() != bits {
                return Err(EnvironmentError::failure(
                    "Lua iterator control",
                    "FP binding returned the wrong integer width",
                ));
            }
            let integer = if bits == 32 {
                i64::from(result.low_u64() as u32 as i32)
            } else {
                result.low_u64() as i64
            };
            if legacy {
                (integer as i32) as i64
            } else {
                integer
            }
        }
    };
    Ok(integer)
}

pub(super) fn ipairs_box_index<E: ReferenceEnvironment>(
    environment: &mut RuntimeEnvironment<'_, '_, E>,
    index: i64,
) -> Result<u128, EnvironmentError> {
    let header = environment.runtime.module.header();
    let version = header.version;
    if matches!(version, Version::Lua53 | Version::Lua54)
        || header.integral_numbers
        || version.is_luajit() && environment.luajit_dualnum
    {
        return Ok(crate::lua::INTEGER_TAG | u128::from(index as u64));
    }
    let bits = header.number_size * 8;
    let number = environment
        .inner
        .evaluate_fp(&FloatingPointRequest::FromInteger {
            value: BitVector::from_u64(index as u64, 64).unwrap(),
            to_bits: u16::from(bits),
            signed: true,
            round: RoundMode::Nearest,
        })?;
    if number.bits() != u16::from(bits) {
        return Err(EnvironmentError::failure(
            "Lua iterator index",
            "integer-to-float conversion returned the wrong width",
        ));
    }
    let wide = if bits == 32 {
        environment.widen_binary32_bits(number.low_u64() as u32, "Lua iterator index")?
    } else {
        f64::from_bits(number.low_u64())
    };
    Ok(crate::lua::FLOAT_TAG | u128::from(wide.to_bits()))
}

fn ipairs_aux_callback<E: ReferenceEnvironment>(
    environment: &mut RuntimeEnvironment<'_, '_, E>,
    arguments: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let version = environment.runtime.module.header().version;
    let Some(&state) = arguments.first() else {
        return Err(environment.object_error(RuntimeError::TypeError));
    };
    environment
        .runtime
        .heap
        .validate(state)
        .map_err(|error| environment.object_error(error))?;
    if version.is_luajit() && state >> 64 != 5 {
        return Err(environment.object_error(RuntimeError::TypeError));
    }
    let Some(&control) = arguments.get(1) else {
        return Err(environment.object_error(RuntimeError::TypeError));
    };
    let integer = ipairs_integer(environment, control)?;
    if matches!(version, Version::Lua51 | Version::Lua52) && state >> 64 != 5 {
        return Err(environment.object_error(RuntimeError::TypeError));
    }
    let index = if matches!(version, Version::Lua53 | Version::Lua54)
        && environment.runtime.module.header().integer_size == 8
    {
        integer.wrapping_add(1)
    } else {
        i64::from((integer as i32).wrapping_add(1))
    };
    let key = ipairs_box_index(environment, index)?;
    let value = if matches!(version, Version::Lua53 | Version::Lua54) {
        environment.indexed_get(state, key)?
    } else {
        environment
            .runtime
            .heap
            .raw_get(state, crate::lua::INTEGER_TAG | u128::from(index as u64))
            .map_err(|error| environment.object_error(error))?
    };
    if value == 0 {
        if version == Version::Lua51 || version.is_luajit() {
            Ok(vec![])
        } else {
            Ok(vec![0])
        }
    } else {
        Ok(vec![key, value])
    }
}

fn ipairs_callback<E: ReferenceEnvironment>(
    environment: &mut RuntimeEnvironment<'_, '_, E>,
    arguments: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let Some(&state) = arguments.first() else {
        return Err(environment.object_error(RuntimeError::TypeError));
    };
    environment
        .runtime
        .heap
        .validate(state)
        .map_err(|error| environment.object_error(error))?;
    let version = environment.runtime.module.header().version;
    let metamethods = match version {
        Version::Lua52 => true,
        Version::Lua53 => environment.lua53_ipairs_metamethod,
        Version::LuaJit21 | Version::LuaJit21BitOps => {
            state >> 64 == 8 || environment.luajit_ipairs_metamethod
        }
        Version::Lua51 | Version::Lua54 => false,
    };
    if metamethods {
        let method = environment.metamethod_for(state, b"__ipairs")?;
        if method != 0 {
            let mut results = environment.call_metamethod(method, &[state])?;
            if !version.is_luajit() {
                results.resize(3, 0);
                results.truncate(3);
            }
            return Ok(results);
        }
    }
    // Lua 5.3's optional compatibility path retains pairsmeta's table check.
    if (matches!(version, Version::Lua51 | Version::Lua52)
        || version.is_luajit()
        || version == Version::Lua53 && environment.lua53_ipairs_metamethod)
        && state >> 64 != 5
    {
        return Err(environment.object_error(RuntimeError::TypeError));
    }
    let aux = environment
        .register_native(ipairs_aux_callback::<E>)
        .map_err(|error| environment.object_error(error))?;
    let zero = ipairs_box_index(environment, 0)?;
    Ok(vec![aux, state, zero])
}

impl<E: ReferenceEnvironment> RuntimeEnvironment<'_, '_, E> {
    /// Register the standard `next` generator. Bind the returned callable to
    /// a global or pass it directly as the generator of a generic `for` loop.
    pub fn register_next(&mut self) -> Result<u128, RuntimeError> {
        let value = self.register_native(next_callback::<E>)?;
        self.luajit_next_functions.insert(value);
        Ok(value)
    }

    /// Register the standard `pairs` factory. Its returned generator uses
    /// `register_next` and therefore the same logical or target traversal.
    pub fn register_pairs(&mut self) -> Result<u128, RuntimeError> {
        let value = self.register_native(pairs_callback::<E>)?;
        self.pairs_callbacks.insert(value);
        Ok(value)
    }

    /// Register the versioned `ipairs` factory and its sequential generator.
    /// Legacy floating-number and non-dual LuaJIT indices require the target
    /// FP environment's signed integer-to-float conversion.
    pub fn register_ipairs(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(ipairs_callback::<E>)
    }
}
