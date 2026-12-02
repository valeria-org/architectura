//! Explicit base-library functions over boxed Lua values.
use super::*;
use crate::reference::{BitVector, EnvironmentError, FloatingPointRequest, ReferenceEnvironment};
use architectura_core::{FpCmp, FpOp, RoundMode};
use flua::Version;

/// Target formatting for an object with no `__tostring` method. Native Lua
/// prints implementation-owned addresses; abstract heap handles are not those
/// addresses. The callback returns bytes to intern as the result string.
pub type ObjectStringFunction<E> = for<'m, 'data> fn(
    &mut RuntimeEnvironment<'m, 'data, E>,
    u128,
) -> Result<Vec<u8>, EnvironmentError>;

/// Target LuaJIT `tonumber` conversion for host-managed cdata. Return `None`
/// for a nonnumeric ctype, a binary64 float for numeric/complex cdata, or a
/// signed-32 integer only in a dual-number build. The binding owns ctype
/// lookup and uses the environment's FP service for target conversions.
pub type CdataToNumberFunction<E> = for<'m, 'data> fn(
    &mut RuntimeEnvironment<'m, 'data, E>,
    u128,
) -> Result<Option<u128>, EnvironmentError>;

/// Target Lua 5.3/5.4 quicksort pivot randomization after an imbalanced
/// partition. Native Lua mixes target `clock()` and `time()` bytes.
pub type SortPivotRandomFunction = fn() -> Result<u32, EnvironmentError>;

/// Optional target `lua_compare` policy for numeric operands inside
/// `table.sort`, including target-specific integer/float and nonfinite rules.
pub type SortNumberLessFunction<E> = for<'m, 'data> fn(
    &mut RuntimeEnvironment<'m, 'data, E>,
    u128,
    u128,
) -> Result<bool, EnvironmentError>;

/// Target output writer for base `print`. Each tab, value and newline is
/// delivered in source order so an error retains already written output.
pub type PrintOutputFunction = dyn FnMut(&[u8]) -> Result<(), EnvironmentError> + Send;

/// Target `lua_warning` hook. `continued` marks fragments in Lua 5.4 base
/// `warn` calls and finalizer-error warnings.
pub type WarningFunction = dyn FnMut(&[u8], bool) -> Result<(), EnvironmentError> + Send;

/// `lua_gc` operation accepted by the current base-library dialect.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GcOperation {
    Stop,
    Restart,
    Collect,
    Count,
    Step,
    SetPause,
    SetStepMul,
    SetMajorInc,
    IsRunning,
    Generational,
    Incremental,
}

/// Target `lua_gc` result. `bytes` is the GCCOUNTB remainder used by PUC count;
/// LuaJIT's direct allocation counter needs `total_bytes` for exact count;
/// `result == -1` signals an invalid call in Lua 5.4. Mode changes return the
/// previous LUA_GCINC (11) or LUA_GCGEN (10) code in `result`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GcOutcome {
    pub result: i32,
    pub bytes: i32,
    pub total_bytes: Option<u64>,
}

/// Target GC control, heap accounting and collection-phase binding. A `Collect`
/// implementation may invoke the environment's logical heap collector.
pub type GcControlFunction<E> = for<'m, 'data> fn(
    &mut RuntimeEnvironment<'m, 'data, E>,
    GcOperation,
    [i32; 3],
) -> Result<GcOutcome, EnvironmentError>;

fn argument<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
    index: usize,
) -> Result<u128, EnvironmentError> {
    let value = args
        .get(index)
        .copied()
        .ok_or_else(|| e.object_error(RuntimeError::TypeError))?;
    e.runtime
        .heap
        .validate(value)
        .map_err(|error| e.object_error(error))?;
    Ok(value)
}

pub(super) fn type_name(value: u128) -> &'static [u8] {
    match value >> 64 {
        0 => b"nil",
        1 => b"boolean",
        2 | 3 => b"number",
        4 => b"string",
        5 => b"table",
        6 | 7 => b"function",
        8 => b"cdata",
        10 => b"thread",
        _ => unreachable!("validated public Lua value"),
    }
}

fn type_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let value = argument(e, args, 0)?;
    e.runtime
        .heap
        .intern(type_name(value))
        .map(|value| vec![value])
        .map_err(|error| e.object_error(error))
}

fn rawequal_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let left = argument(e, args, 0)?;
    let right = argument(e, args, 1)?;
    e.runtime
        .heap
        .raw_equal(left, right)
        .map(|equal| vec![if equal { TRUE_VALUE } else { FALSE_VALUE }])
        .map_err(|error| e.object_error(error))
}

fn rawget_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let table = argument(e, args, 0)?;
    let key = argument(e, args, 1)?;
    if table >> 64 != 5 {
        return Err(e.vm_fail(RuntimeError::TypeError, b"table expected"));
    }
    e.runtime
        .heap
        .raw_get(table, key)
        .map(|value| vec![value])
        .map_err(|error| e.object_error(error))
}

fn rawset_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let table = argument(e, args, 0)?;
    let key = argument(e, args, 1)?;
    let value = argument(e, args, 2)?;
    if table >> 64 != 5 {
        return Err(e.vm_fail(RuntimeError::TypeError, b"table expected"));
    }
    e.runtime
        .heap
        .raw_set(table, key, value)
        .map_err(|error| e.object_error(error))?;
    Ok(vec![table])
}

fn getmetatable_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let value = argument(e, args, 0)?;
    let metatable = e
        .runtime
        .heap
        .metatable(value)
        .map_err(|error| e.object_error(error))?;
    if metatable == 0 {
        return Ok(vec![0]);
    }
    let key = e
        .runtime
        .heap
        .intern(b"__metatable")
        .map_err(|error| e.object_error(error))?;
    let protection = e
        .runtime
        .heap
        .raw_get(metatable, key)
        .map_err(|error| e.object_error(error))?;
    Ok(vec![if protection != 0 {
        protection
    } else {
        metatable
    }])
}

fn setmetatable_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let table = argument(e, args, 0)?;
    let metatable = argument(e, args, 1)?;
    if table >> 64 != 5 || (metatable != 0 && metatable >> 64 != 5) {
        return Err(e.vm_fail(RuntimeError::TypeError, b"table or nil expected"));
    }
    let old = e
        .runtime
        .heap
        .metatable(table)
        .map_err(|error| e.object_error(error))?;
    if old != 0 {
        let key = e
            .runtime
            .heap
            .intern(b"__metatable")
            .map_err(|error| e.object_error(error))?;
        if e.runtime
            .heap
            .raw_get(old, key)
            .map_err(|error| e.object_error(error))?
            != 0
        {
            return Err(e.vm_fail(
                RuntimeError::TypeError,
                b"cannot change a protected metatable",
            ));
        }
    }
    e.runtime
        .heap
        .set_metatable(table, metatable)
        .map_err(|error| e.object_error(error))?;
    Ok(vec![table])
}

fn rawlen_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let value = argument(e, args, 0)?;
    let version = e.runtime.module.header().version;
    if version == Version::Lua51 || (version.is_luajit() && !e.luajit_len52) {
        return Err(EnvironmentError::unsupported(
            "Lua rawlen",
            "rawlen requires Lua 5.2+ or LuaJIT 5.2 compatibility",
        ));
    }
    e.raw_length(value).map(|length| vec![length])
}

fn select_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let selector = argument(e, args, 0)?;
    let is_hash = if selector >> 64 == 4 {
        match e.runtime.heap.string(selector) {
            Ok(bytes) => bytes.first() == Some(&b'#'),
            Err(error) => return Err(e.object_error(error)),
        }
    } else {
        false
    };
    if is_hash {
        let count = i64::try_from(args.len() - 1).map_err(|_| {
            EnvironmentError::unsupported("Lua select", "argument count exceeds i64")
        })?;
        return Ok(vec![super::iterators::ipairs_box_index(e, count)?]);
    }
    let index = super::iterators::ipairs_integer(e, selector)?;
    let count = i64::try_from(args.len())
        .map_err(|_| EnvironmentError::unsupported("Lua select", "argument count exceeds i64"))?;
    let start = if index < 0 {
        count.saturating_add(index)
    } else {
        index.min(count)
    };
    if start < 1 {
        return Err(e.vm_fail(RuntimeError::TypeError, b"index out of range"));
    }
    Ok(args[start as usize..].to_vec())
}

// luaL_where inspects callers of a base-library native callback. Native
// callers consume stack levels but contribute no line or prefix.
fn library_where<E: ReferenceEnvironment>(
    e: &RuntimeEnvironment<'_, '_, E>,
    level: i64,
) -> Vec<u8> {
    let Some(location) = e
        .runtime
        .driver
        .as_ref()
        .and_then(|driver| driver.library_where_site(level))
        .and_then(|site| {
            e.runtime
                .module
                .source_location(site.prototype, site.origin)
        })
    else {
        return Vec::new();
    };
    if location.line == 0 {
        return Vec::new();
    }
    let version = e.runtime.module.header().version;
    let source = location.source.or_else(|| {
        if version.is_luajit() {
            Some(match e.luajit_chunk_name.as_deref() {
                Some(name) if name.first() != Some(&0x1b) => name,
                _ => b"=?",
            })
        } else {
            None
        }
    });
    let mut prefix = super::vm_errors::chunk_id(source, version);
    prefix.extend_from_slice(format!(":{}: ", location.line).as_bytes());
    prefix
}

pub(super) fn raise_text<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    message: &[u8],
    level: i64,
) -> EnvironmentError {
    let mut bytes = library_where(e, level);
    bytes.extend_from_slice(message);
    match e.runtime.heap.intern(&bytes) {
        Ok(value) => e.raise(value),
        Err(error) => e.object_error(error),
    }
}

fn error_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let value = args.first().copied().unwrap_or(0);
    e.runtime
        .heap
        .validate(value)
        .map_err(|error| e.object_error(error))?;
    let level = match args.get(1).copied() {
        Some(0) | None => 1,
        Some(value) => super::iterators::ipairs_integer(e, value)?,
    };
    if level <= 0 {
        return Err(e.raise(value));
    }
    let version = e.runtime.module.header().version;
    let message = match value >> 64 {
        4 => Some(
            e.runtime
                .heap
                .string(value)
                .map(|bytes| bytes.to_vec())
                .map_err(|error| e.object_error(error))?,
        ),
        2 | 3 if matches!(version, Version::Lua51 | Version::Lua52) || version.is_luajit() => {
            Some(e.format_number(value)?)
        }
        _ => None,
    };
    match message {
        Some(bytes) => Err(raise_text(e, &bytes, level)),
        None => Err(e.raise(value)),
    }
}

fn tonumber_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let Some(&value) = args.first() else {
        return Err(raise_text(
            e,
            b"bad argument #1 to 'tonumber' (value expected)",
            1,
        ));
    };
    e.runtime
        .heap
        .validate(value)
        .map_err(|error| e.object_error(error))?;
    let header = e.runtime.module.header();
    let version = header.version;
    let explicit_base = args.get(1).copied().filter(|base| *base != 0);
    let base = if let Some(raw) = explicit_base {
        e.runtime
            .heap
            .validate(raw)
            .map_err(|error| e.object_error(error))?;
        if !matches!(raw >> 64, 2..=4) {
            return Err(raise_text(
                e,
                b"bad argument #2 to 'tonumber' (number expected)",
                1,
            ));
        }
        if header.integral_numbers {
            let Some(number) = e.integral_operand(raw, header.number_size)? else {
                return Err(raise_text(
                    e,
                    b"bad argument #2 to 'tonumber' (number expected)",
                    1,
                ));
            };
            i64::from(number as i32)
        } else {
            super::iterators::ipairs_integer(e, raw)?
        }
    } else {
        10
    };
    let standard = explicit_base.is_none()
        || (base == 10 && (version == Version::Lua51 || version.is_luajit()));
    if standard {
        let parsed = match value >> 64 {
            2 if matches!(version, Version::Lua51 | Version::Lua52) && !header.integral_numbers => {
                Some(value)
            }
            2 if header.integral_numbers => e
                .integral_operand(value, header.number_size)?
                .map(|number| crate::lua::INTEGER_TAG | u128::from(number as u64)),
            2 | 3 if !header.integral_numbers => Some(value),
            4 => {
                if header.integral_numbers {
                    let parsed = e.integral_operand(value, header.number_size)?;
                    return Ok(vec![parsed
                        .map(|number| crate::lua::INTEGER_TAG | u128::from(number as u64))
                        .unwrap_or(0)]);
                }
                let bytes = e
                    .runtime
                    .heap
                    .string(value)
                    .map(|bytes| bytes.to_vec())
                    .map_err(|error| e.object_error(error))?;
                let parsed = e.parse_string_number(
                    version,
                    &bytes,
                    version.is_luajit() && e.luajit_dualnum,
                )?;
                if parsed.is_some_and(|number| !matches!(number >> 64, 2 | 3)) {
                    return Err(EnvironmentError::failure(
                        "Lua tonumber",
                        "numeric parser returned a non-number",
                    ));
                }
                let parsed = e.adjust_narrow_integer_text(
                    RuntimeEnvironment::<E>::is_hex_numeric_text(&bytes),
                    parsed,
                )?;
                e.narrow_parsed_float(parsed)?
            }
            8 if version.is_luajit() => {
                let cdata = e
                    .runtime
                    .heap
                    .cdata(value)
                    .map_err(|error| e.object_error(error))?;
                let number = match cdata {
                    CdataValue::Int64(integer) => {
                        e.integer_to_float(integer, 64, "LuaJIT tonumber")?
                    }
                    CdataValue::Uint64(integer) => {
                        e.unsigned_integer_to_float(integer, "LuaJIT tonumber")?
                    }
                    CdataValue::Complex64 { real, .. } => f64::from_bits(real),
                    CdataValue::External { .. } => {
                        let binding = e.cdata_to_number.ok_or_else(|| {
                            EnvironmentError::unsupported(
                                "LuaJIT tonumber",
                                "external cdata conversion requires a target FFI binding",
                            )
                        })?;
                        let result = binding(e, value)?;
                        if result.is_some_and(|number| {
                            !(matches!(number >> 64, 3)
                                || e.luajit_dualnum
                                    && number >> 64 == 2
                                    && i32::try_from(number as u64 as i64).is_ok())
                        }) {
                            return Err(EnvironmentError::failure(
                                "LuaJIT tonumber",
                                "target FFI conversion returned an invalid number",
                            ));
                        }
                        return Ok(vec![result.unwrap_or(0)]);
                    }
                };
                // Built-in Int64/Uint64 cdata have an 8-byte ctype. LuaJIT's
                // dual-number shortcut applies only to cdata no wider than
                // four bytes, so these always convert to binary64. Complex
                // conversion reads the real component and ignores the imaginary.
                Some(crate::lua::FLOAT_TAG | u128::from(number.to_bits()))
            }
            _ => None,
        };
        return Ok(vec![match parsed {
            Some(number) => narrow_legacy_number(e, number)?,
            None => 0,
        }]);
    }
    if !(2..=36).contains(&base) {
        return Err(raise_text(
            e,
            b"bad argument #2 to 'tonumber' (base out of range)",
            1,
        ));
    }
    let bytes = match value >> 64 {
        4 => e
            .runtime
            .heap
            .string(value)
            .map(|bytes| bytes.to_vec())
            .map_err(|error| e.object_error(error))?,
        2 | 3 if matches!(version, Version::Lua51 | Version::Lua52) || version.is_luajit() => {
            e.format_number(value)?
        }
        _ => {
            return Err(raise_text(
                e,
                b"bad argument #1 to 'tonumber' (string expected)",
                1,
            ));
        }
    };
    if header.integral_numbers {
        let parsed = super::numbers::base_integer_integral(
            version,
            header.number_size,
            &bytes,
            base as u32,
            e.integral_base_number,
        )?;
        return Ok(vec![parsed
            .map(|number| crate::lua::INTEGER_TAG | u128::from(number as u64))
            .unwrap_or(0)]);
    }
    if let Some(target) = e.base_number {
        let parsed = target(super::BaseNumberInput {
            version,
            number_size: header.number_size,
            integer_size: header.integer_size,
            luajit_dualnum: e.luajit_dualnum,
            text: &bytes,
            base: base as u32,
        })?;
        if let Some(number) = parsed {
            let tag = number >> 64;
            let valid = match version {
                Version::Lua51 | Version::Lua52 => tag == 3,
                Version::Lua53 | Version::Lua54 => {
                    tag == 2
                        && (header.integer_size != 4 || i32::try_from(number as u64 as i64).is_ok())
                }
                Version::LuaJit21 | Version::LuaJit21BitOps => {
                    tag == 3
                        || (tag == 2
                            && e.luajit_dualnum
                            && i32::try_from(number as u64 as i64).is_ok())
                }
            };
            if !valid {
                return Err(EnvironmentError::failure(
                    "Lua tonumber",
                    "target explicit-base parser returned a number outside the chunk layout",
                ));
            }
        }
        return Ok(vec![parsed.unwrap_or(0)]);
    }
    let parsed = super::numbers::base_integer(
        &mut e.inner,
        version,
        &bytes,
        base as u32,
        header.number_size,
        header.integer_size,
        e.luajit_dualnum,
    )?;
    Ok(vec![parsed.unwrap_or(0)])
}

fn narrow_legacy_number<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    value: u128,
) -> Result<u128, EnvironmentError> {
    let header = e.runtime.module.header();
    if !matches!(header.version, Version::Lua51 | Version::Lua52) || header.integral_numbers {
        return Ok(value);
    }
    if value >> 64 == 2 {
        let bits = u16::from(header.number_size) * 8;
        let number = e.integer_to_float(value as u64 as i64, bits, "Lua tonumber")?;
        return Ok(crate::lua::FLOAT_TAG | u128::from(number.to_bits()));
    }
    if header.number_size != 4 || value >> 64 != 3 {
        return Ok(value);
    }
    let number = e.narrow_binary32_float(f64::from_bits(value as u64), "Lua tonumber")?;
    Ok(crate::lua::FLOAT_TAG | u128::from(number.to_bits()))
}

fn unpack_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let table = argument(e, args, 0)?;
    let version = e.runtime.module.header().version;
    if (matches!(version, Version::Lua51 | Version::Lua52) || version.is_luajit())
        && table >> 64 != 5
    {
        return Err(raise_text(
            e,
            b"bad argument #1 to 'unpack' (table expected)",
            1,
        ));
    }
    let start = match args.get(1).copied() {
        Some(value) if value != 0 => table_library_position(e, value)?,
        _ => 1,
    };
    let end = match args.get(2).copied() {
        Some(value) if value != 0 => table_library_position(e, value)?,
        _ => {
            if version == Version::Lua51 {
                table_library_length(e, table)?
            } else {
                let length = if version.is_luajit() {
                    e.raw_length(table)?
                } else {
                    e.length(table)?
                };
                super::iterators::ipairs_integer(e, length)?
            }
        }
    };
    if start > end {
        return Ok(Vec::new());
    }
    let count = end
        .checked_sub(start)
        .and_then(|difference| difference.checked_add(1))
        .and_then(|count| usize::try_from(count).ok());
    let limit = e
        .runtime
        .driver
        .as_ref()
        .map_or(0, |driver| driver.native_result_limit());
    let Some(count) = count.filter(|count| *count <= limit) else {
        return Err(raise_text(e, b"too many results to unpack", 1));
    };
    let mut values = Vec::with_capacity(count);
    for index in start..=end {
        let key = super::iterators::ipairs_box_index(e, index)?;
        values.push(if matches!(version, Version::Lua53 | Version::Lua54) {
            e.indexed_get(table, key)?
        } else {
            e.runtime
                .heap
                .raw_get(table, key)
                .map_err(|error| e.object_error(error))?
        });
    }
    Ok(values)
}

fn table_pack_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let header = e.runtime.module.header();
    let count = i64::try_from(args.len())
        .map_err(|_| EnvironmentError::unsupported("Lua table.pack", "too many arguments"))?;
    let table = if header.version.is_luajit() {
        // lj_tab_new(L, n ? n+1 : 0, 1): array slots plus two hash slots.
        e.runtime
            .heap
            .new_table_with_capacity(if args.is_empty() { 0 } else { args.len() + 1 }, 2)
    } else {
        e.runtime.heap.new_table()
    }
    .map_err(|error| e.object_error(error))?;
    let mut assign = |offset: usize| -> Result<(), EnvironmentError> {
        let value = args[offset];
        e.runtime
            .heap
            .validate(value)
            .map_err(|error| e.object_error(error))?;
        if value != 0 {
            let index = super::iterators::ipairs_box_index(e, offset as i64 + 1)?;
            e.runtime
                .heap
                .raw_set(table, index, value)
                .map_err(|error| e.object_error(error))?;
        }
        Ok(())
    };
    if header.version.is_luajit() {
        // LuaJIT copies its arguments into preallocated array slots in order.
        for offset in 0..args.len() {
            assign(offset)?;
        }
    } else if header.version == Version::Lua52 {
        // Lua 5.2 installs the first value, then pops the rest from the top.
        if !args.is_empty() {
            assign(0)?;
        }
        for offset in (1..args.len()).rev() {
            assign(offset)?;
        }
    } else {
        // Lua 5.3/5.4 pop all arguments from the top.
        for offset in (0..args.len()).rev() {
            assign(offset)?;
        }
    }
    let name = e
        .runtime
        .heap
        .intern(b"n")
        .map_err(|error| e.object_error(error))?;
    let count = super::iterators::ipairs_box_index(e, count)?;
    e.runtime
        .heap
        .raw_set(table, name, count)
        .map_err(|error| e.object_error(error))?;
    Ok(vec![table])
}

fn table_new_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let array_arg = argument(e, args, 0)?;
    let array_hint = table_library_position(e, array_arg)? as i32 as u32;
    let hash_arg = argument(e, args, 1)?;
    let hash_hint = table_library_position(e, hash_arg)? as i32 as u32;
    let array_slots = if array_hint == 0 {
        0
    } else {
        array_hint.wrapping_add(1) as usize
    };
    let hash_slots = if hash_hint == 0 {
        0
    } else {
        hash_hint
            .max(2)
            .checked_next_power_of_two()
            .ok_or_else(|| e.object_error(RuntimeError::TableSlotLimit))? as usize
    };
    let table = e
        .runtime
        .heap
        .new_table_with_capacity(array_slots, hash_slots)
        .map_err(|error| e.object_error(error))?;
    Ok(vec![table])
}

fn table_clear_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let table = argument(e, args, 0)?;
    table_library_check(e, table, b"clear", 1, false, false, false)?;
    e.runtime
        .heap
        .clear_table(table)
        .map_err(|error| e.object_error(error))?;
    Ok(Vec::new())
}

fn table_library_check<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    table: u128,
    name: &[u8],
    argument: usize,
    read: bool,
    write: bool,
    length: bool,
) -> Result<(), EnvironmentError> {
    e.runtime
        .heap
        .validate(table)
        .map_err(|error| e.object_error(error))?;
    if table >> 64 == 5 {
        return Ok(());
    }
    let version = e.runtime.module.header().version;
    if matches!(version, Version::Lua53 | Version::Lua54)
        && (!read || e.metamethod_for(table, b"__index")? != 0)
        && (!write || e.metamethod_for(table, b"__newindex")? != 0)
        && (!length || e.metamethod_for(table, b"__len")? != 0)
    {
        return Ok(());
    }
    let mut message = format!("bad argument #{argument} to '").into_bytes();
    message.extend_from_slice(name);
    message.extend_from_slice(b"' (table expected)");
    Err(raise_text(e, &message, 1))
}

fn table_library_key<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    index: i64,
) -> Result<u128, EnvironmentError> {
    super::iterators::ipairs_box_index(e, index)
}

fn table_library_get<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    table: u128,
    index: i64,
) -> Result<u128, EnvironmentError> {
    let key = table_library_key(e, index)?;
    if matches!(
        e.runtime.module.header().version,
        Version::Lua51 | Version::Lua52
    ) || e.runtime.module.header().version.is_luajit()
    {
        e.runtime
            .heap
            .raw_get(table, key)
            .map_err(|error| e.object_error(error))
    } else {
        e.indexed_get(table, key)
    }
}

fn table_library_set<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    table: u128,
    index: i64,
    value: u128,
) -> Result<(), EnvironmentError> {
    let key = table_library_key(e, index)?;
    if matches!(
        e.runtime.module.header().version,
        Version::Lua51 | Version::Lua52
    ) || e.runtime.module.header().version.is_luajit()
    {
        e.runtime
            .heap
            .raw_set(table, key, value)
            .map_err(|error| e.object_error(error))
    } else {
        e.indexed_set(table, key, value)
    }
}

fn table_remove_get<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    table: u128,
    index: i64,
) -> Result<u128, EnvironmentError> {
    if e.runtime.module.header().version.is_luajit() {
        let key = table_library_key(e, index)?;
        e.indexed_get(table, key)
    } else {
        table_library_get(e, table, index)
    }
}

fn table_remove_set<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    table: u128,
    index: i64,
    value: u128,
) -> Result<(), EnvironmentError> {
    if e.runtime.module.header().version.is_luajit() {
        let key = table_library_key(e, index)?;
        e.indexed_set(table, key, value)
    } else {
        table_library_set(e, table, index, value)
    }
}

fn lua51_compat_n_field<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    table: u128,
) -> Result<(u128, Option<i32>), EnvironmentError> {
    let key = e
        .runtime
        .heap
        .intern(b"n")
        .map_err(|error| e.object_error(error))?;
    let value = e
        .runtime
        .heap
        .raw_get(table, key)
        .map_err(|error| e.object_error(error))?;
    let length = if matches!(value >> 64, 2 | 3) {
        let length = table_library_position(e, value)? as i32;
        (length >= 0).then_some(length)
    } else {
        None
    };
    Ok((key, length))
}

fn lua51_compat_setn<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    table: u128,
    length: i32,
) -> Result<(), EnvironmentError> {
    if !e.lua51_compat_getn {
        return Ok(());
    }
    let (key, field) = lua51_compat_n_field(e, table)?;
    if field.is_some() {
        let value = table_library_key(e, i64::from(length))?;
        e.runtime
            .heap
            .raw_set(table, key, value)
            .map_err(|error| e.object_error(error))?;
    } else {
        e.lua51_array_sizes.insert(table, length);
    }
    Ok(())
}

fn table_library_length<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    table: u128,
) -> Result<i64, EnvironmentError> {
    if e.runtime.module.header().version == Version::Lua51 {
        if e.lua51_compat_getn {
            let (_, field) = lua51_compat_n_field(e, table)?;
            if let Some(length) = field.or_else(|| e.lua51_array_sizes.get(&table).copied())
                && length >= 0
            {
                return Ok(i64::from(length));
            }
        }
        let length = e.raw_length(table)?;
        return Ok(i64::from(
            super::iterators::ipairs_integer(e, length)? as i32
        ));
    }
    let length = if e.runtime.module.header().version.is_luajit() {
        e.raw_length(table)?
    } else {
        e.length(table)?
    };
    super::iterators::ipairs_integer(e, length)
}

fn table_getn_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let table = argument(e, args, 0)?;
    table_library_check(e, table, b"getn", 1, false, false, true)?;
    let length = if e.runtime.module.header().version == Version::Lua51 {
        let length = table_library_length(e, table)?;
        table_library_key(e, length)?
    } else if e.runtime.module.header().version.is_luajit() {
        e.length(table)?
    } else {
        e.raw_length(table)?
    };
    Ok(vec![length])
}

fn table_legacy_function<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
    name: &[u8],
) -> Result<u128, EnvironmentError> {
    let function = argument(e, args, 1)?;
    e.runtime
        .heap
        .validate(function)
        .map_err(|error| e.object_error(error))?;
    if !matches!(function >> 64, 6 | 7) {
        let mut message = b"bad argument #2 to '".to_vec();
        message.extend_from_slice(name);
        message.extend_from_slice(b"' (function expected)");
        return Err(raise_text(e, &message, 1));
    }
    Ok(function)
}

fn table_foreachi_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let table = argument(e, args, 0)?;
    table_library_check(e, table, b"foreachi", 1, true, false, true)?;
    let length = if e.runtime.module.header().version.is_luajit() {
        let length = e.length(table)?;
        super::iterators::ipairs_integer(e, length)?
    } else {
        table_library_length(e, table)?
    };
    let function = table_legacy_function(e, args, b"foreachi")?;
    if length > 1_000_000 {
        return Err(EnvironmentError::unsupported(
            "Lua table.foreachi",
            "iteration exceeds the bounded library profile",
        ));
    }
    for index in 1..=length {
        let key = table_library_key(e, index)?;
        let value = if e.runtime.module.header().version.is_luajit() {
            e.indexed_get(table, key)?
        } else {
            e.runtime
                .heap
                .raw_get(table, key)
                .map_err(|error| e.object_error(error))?
        };
        let result = e.invoke(function, &[key, value], 0)?;
        if let Some(&value) = result.first()
            && value != 0
        {
            return Ok(vec![value]);
        }
    }
    Ok(Vec::new())
}

fn table_foreach_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let table = argument(e, args, 0)?;
    table_library_check(e, table, b"foreach", 1, true, false, false)?;
    let function = table_legacy_function(e, args, b"foreach")?;
    let jit = e.runtime.module.header().version.is_luajit();
    let iterator = if jit {
        let values = super::iterators::pairs_callback(e, &[table])?;
        let generator = values.first().copied().unwrap_or(0);
        let state = values.get(1).copied().unwrap_or(0);
        let control = values.get(2).copied().unwrap_or(0);
        Some((generator, state, control))
    } else {
        None
    };
    let mut previous = iterator.map(|(_, _, control)| control).unwrap_or(0);
    for _ in 0..1_000_000 {
        let pair = if let Some((generator, state, _)) = iterator {
            e.invoke(generator, &[state, previous], 0)?
        } else {
            super::iterators::next_callback(e, &[table, previous])?
        };
        let key = pair.first().copied().unwrap_or(0);
        if key == 0 {
            return Ok(Vec::new());
        }
        let value = pair.get(1).copied().unwrap_or(0);
        let result = e.invoke(function, &[key, value], 0)?;
        if let Some(&value) = result.first()
            && value != 0
        {
            return Ok(vec![value]);
        }
        previous = key;
    }
    Err(EnvironmentError::unsupported(
        "Lua table.foreach",
        "iteration exceeds the bounded library profile",
    ))
}

fn table_maxn_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let table = argument(e, args, 0)?;
    table_library_check(e, table, b"maxn", 1, false, false, false)?;
    let mut maximum = 0.0f64;
    let mut maximum_integer = 0i64;
    let float_bits = u16::from(e.runtime.module.header().number_size) * 8;
    let mut previous = 0;
    for _ in 0..1_000_000 {
        let pair = super::iterators::next_callback(e, &[table, previous])?;
        let key = pair.first().copied().unwrap_or(0);
        if key == 0 {
            let header = e.runtime.module.header();
            if header.integral_numbers {
                return Ok(vec![
                    crate::lua::INTEGER_TAG | u128::from(maximum_integer as u64),
                ]);
            }
            return Ok(vec![crate::lua::FLOAT_TAG | u128::from(maximum.to_bits())]);
        }
        if e.runtime.module.header().integral_numbers {
            if key >> 64 == 2 {
                maximum_integer = maximum_integer.max(key as u64 as i64);
            }
            previous = key;
            continue;
        }
        let number = match key >> 64 {
            2 => {
                let integer = key as u64 as i64;
                Some(
                    match e.integer_to_float(integer, float_bits, "Lua table.maxn") {
                        Ok(number) => number,
                        Err(EnvironmentError::Unsupported {
                            surface: "floating point",
                            detail,
                        }) if detail == "ConcreteEnvironment requires an explicit FP hook" => {
                            if float_bits == 32 {
                                (integer as f32) as f64
                            } else {
                                integer as f64
                            }
                        }
                        Err(error) => return Err(error),
                    },
                )
            }
            3 => {
                let number = f64::from_bits(key as u64);
                if float_bits == 32 && (number as f32) as f64 != number {
                    return Err(e.object_error(RuntimeError::IntegerRepresentationError));
                }
                Some(number)
            }
            _ => None,
        };
        if let Some(number) = number {
            let (left, right) = if float_bits == 32 {
                (
                    BitVector::from_u64(u64::from((number as f32).to_bits()), 32).unwrap(),
                    BitVector::from_u64(u64::from((maximum as f32).to_bits()), 32).unwrap(),
                )
            } else {
                (
                    BitVector::from_u64(number.to_bits(), 64).unwrap(),
                    BitVector::from_u64(maximum.to_bits(), 64).unwrap(),
                )
            };
            let greater = e.inner.evaluate_fp(&FloatingPointRequest::Compare {
                predicate: FpCmp::Ogt,
                left,
                right,
                bits: float_bits,
            });
            let greater = match greater {
                Ok(result) if result.bits() == 1 => !result.is_zero(),
                Ok(_) => {
                    return Err(EnvironmentError::failure(
                        "Lua table.maxn",
                        "FP comparison returned the wrong width",
                    ));
                }
                Err(EnvironmentError::Unsupported {
                    surface: "floating point",
                    detail,
                }) if detail == "ConcreteEnvironment requires an explicit FP hook" => {
                    number > maximum
                }
                Err(error) => return Err(error),
            };
            if greater {
                maximum = number;
            }
        }
        previous = key;
    }
    Err(EnvironmentError::unsupported(
        "Lua table.maxn",
        "iteration exceeds the bounded library profile",
    ))
}

fn table_setn_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let table = argument(e, args, 0)?;
    table_library_check(e, table, b"setn", 1, false, false, false)?;
    if e.lua51_compat_getn {
        let value = argument(e, args, 1)?;
        let length = table_library_position(e, value)? as i32;
        lua51_compat_setn(e, table, length)?;
        return Ok(vec![table]);
    }
    Err(raise_text(e, b"'setn' is obsolete", 1))
}

fn table_library_position<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    value: u128,
) -> Result<i64, EnvironmentError> {
    e.runtime
        .heap
        .validate(value)
        .map_err(|error| e.object_error(error))?;
    let position = super::iterators::ipairs_integer(e, value)?;
    Ok(if e.runtime.module.header().version == Version::Lua51 {
        i64::from(position as i32)
    } else {
        position
    })
}

fn lua54_table_index_after_length(length: i64, integer_size: u8) -> i64 {
    if integer_size == 4 {
        i64::from((length as i32).wrapping_add(1))
    } else {
        length.wrapping_add(1)
    }
}

fn lua54_table_position_in_insert(position: i64, end: i64, integer_size: u8) -> bool {
    if integer_size == 4 {
        (position as u32).wrapping_sub(1) < end as u32
    } else {
        (position as u64).wrapping_sub(1) < end as u64
    }
}

fn lua54_table_position_in_remove(position: i64, size: i64, integer_size: u8) -> bool {
    if integer_size == 4 {
        (position as u32).wrapping_sub(1) <= size as u32
    } else {
        (position as u64).wrapping_sub(1) <= size as u64
    }
}

fn table_insert_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let table = argument(e, args, 0)?;
    table_library_check(e, table, b"insert", 1, true, true, true)?;
    let legacy = e.runtime.module.header().version == Version::Lua51
        || e.runtime.module.header().version.is_luajit();
    let version = e.runtime.module.header().version;
    let integer_size = e.runtime.module.header().integer_size;
    let length = table_library_length(e, table)?;
    let end = if version == Version::Lua54 {
        lua54_table_index_after_length(length, integer_size)
    } else {
        length
            .checked_add(1)
            .ok_or_else(|| EnvironmentError::unsupported("Lua table.insert", "index overflow"))?
    };
    let (position, value) = match args {
        [_, value] => (end, *value),
        [_, position, value] => {
            let position = table_library_position(e, *position)?;
            let valid = if version == Version::Lua54 {
                lua54_table_position_in_insert(position, end, integer_size)
            } else {
                position >= 1 && position <= end
            };
            if !legacy && !valid {
                return Err(raise_text(
                    e,
                    b"bad argument #2 to 'insert' (position out of bounds)",
                    1,
                ));
            }
            (position, *value)
        }
        _ => return Err(raise_text(e, b"wrong number of arguments to 'insert'", 1)),
    };
    e.runtime
        .heap
        .validate(value)
        .map_err(|error| e.object_error(error))?;
    let count = end.checked_sub(position).unwrap_or(0);
    if count > 1_000_000 {
        return Err(EnvironmentError::unsupported(
            "Lua table.insert",
            "shift exceeds the bounded library profile",
        ));
    }
    if position < end {
        for index in (position + 1..=end).rev() {
            let previous = table_library_get(e, table, index - 1)?;
            table_library_set(e, table, index, previous)?;
        }
    }
    if e.runtime.module.header().version == Version::Lua51 && e.lua51_compat_getn {
        let length = i32::try_from(end.max(position)).map_err(|_| {
            EnvironmentError::unsupported("Lua table.insert", "LUA_COMPAT_GETN size overflow")
        })?;
        lua51_compat_setn(e, table, length)?;
    }
    table_library_set(e, table, position, value)?;
    Ok(Vec::new())
}

fn table_remove_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let table = argument(e, args, 0)?;
    table_library_check(e, table, b"remove", 1, true, true, true)?;
    let legacy = e.runtime.module.header().version == Version::Lua51
        || e.runtime.module.header().version.is_luajit();
    let size = if e.runtime.module.header().version.is_luajit() && e.luajit_len52 {
        let length = e.length(table)?;
        super::iterators::ipairs_integer(e, length)?
    } else {
        table_library_length(e, table)?
    };
    let position = match args.get(1).copied() {
        Some(value) if value != 0 => table_library_position(e, value)?,
        _ => size,
    };
    if legacy && (position < 1 || position > size) {
        return Ok(Vec::new());
    }
    let valid = if e.runtime.module.header().version == Version::Lua54 {
        lua54_table_position_in_remove(position, size, e.runtime.module.header().integer_size)
    } else {
        position >= 1 && position <= size.saturating_add(1)
    };
    if position != size && !valid {
        return Err(raise_text(
            e,
            b"bad argument #2 to 'remove' (position out of bounds)",
            1,
        ));
    }
    let count = size.saturating_sub(position);
    if count > 1_000_000 {
        return Err(EnvironmentError::unsupported(
            "Lua table.remove",
            "shift exceeds the bounded library profile",
        ));
    }
    if e.runtime.module.header().version == Version::Lua51 {
        lua51_compat_setn(e, table, (size - 1) as i32)?;
    }
    let result = table_remove_get(e, table, position)?;
    for index in position..size {
        let next = table_remove_get(e, table, index + 1)?;
        table_remove_set(e, table, index, next)?;
    }
    table_remove_set(e, table, size.max(position), 0)?;
    Ok(vec![result])
}

fn table_move_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    if e.runtime.module.header().version.is_luajit() {
        return table_move_jit_callback(e, args);
    }
    let source = argument(e, args, 0)?;
    let first_arg = argument(e, args, 1)?;
    let first = table_library_position(e, first_arg)?;
    let last_arg = argument(e, args, 2)?;
    let last = table_library_position(e, last_arg)?;
    let target_arg = argument(e, args, 3)?;
    let target = table_library_position(e, target_arg)?;
    let explicit_destination = args.get(4).copied().filter(|value| *value != 0);
    let destination = match explicit_destination {
        Some(value) => {
            e.runtime
                .heap
                .validate(value)
                .map_err(|error| e.object_error(error))?;
            value
        }
        None => source,
    };
    table_library_check(e, source, b"move", 1, true, false, false)?;
    table_library_check(
        e,
        destination,
        b"move",
        if explicit_destination.is_some() { 5 } else { 1 },
        false,
        true,
        false,
    )?;
    if last < first {
        return Ok(vec![destination]);
    }
    let width = e.runtime.module.header().integer_size;
    let maximum = if width == 4 {
        i128::from(i32::MAX)
    } else {
        i128::from(i64::MAX)
    };
    if first <= 0 && i128::from(last) >= maximum + i128::from(first) {
        return Err(raise_text(
            e,
            b"bad argument #3 to 'move' (too many elements to move)",
            1,
        ));
    }
    let count = i128::from(last) - i128::from(first) + 1;
    if i128::from(target) > maximum - count + 1 {
        return Err(raise_text(
            e,
            b"bad argument #4 to 'move' (destination wrap around)",
            1,
        ));
    }
    if count > 1_000_000 {
        return Err(EnvironmentError::unsupported(
            "Lua table.move",
            "copy exceeds the bounded library profile",
        ));
    }
    let count = count as i64;
    let forward = target > last
        || target <= first
        || (explicit_destination.is_some() && !e.compare_objects(0, source, destination)?);
    if forward {
        for offset in 0..count {
            let value = table_library_get(e, source, first + offset)?;
            table_library_set(e, destination, target + offset, value)?;
        }
    } else {
        for offset in (0..count).rev() {
            let value = table_library_get(e, source, first + offset)?;
            table_library_set(e, destination, target + offset, value)?;
        }
    }
    Ok(vec![destination])
}

fn table_move_jit_key<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    index: i64,
    force_float: bool,
) -> Result<u128, EnvironmentError> {
    if !e.luajit_dualnum || (!force_float && i32::try_from(index).is_ok()) {
        return table_library_key(e, index);
    }
    let number = e.inner.evaluate_fp(&FloatingPointRequest::FromInteger {
        value: BitVector::from_u64(index as u64, 64).unwrap(),
        to_bits: 64,
        signed: true,
        round: RoundMode::Nearest,
    })?;
    if number.bits() != 64 {
        return Err(EnvironmentError::failure(
            "LuaJIT table.move",
            "FP conversion returned the wrong width",
        ));
    }
    Ok(crate::lua::FLOAT_TAG | u128::from(number.low_u64()))
}

fn table_move_jit_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let source = argument(e, args, 0)?;
    table_library_check(e, source, b"move", 1, true, false, false)?;
    let first_value = argument(e, args, 1)?;
    let first = table_library_position(e, first_value)?;
    let last_value = argument(e, args, 2)?;
    let last = table_library_position(e, last_value)?;
    let target_value = argument(e, args, 3)?;
    let target = table_library_position(e, target_value)?;
    let explicit_destination = args.get(4).copied().filter(|value| *value != 0);
    let destination = explicit_destination.unwrap_or(source);
    table_library_check(
        e,
        destination,
        b"move",
        if explicit_destination.is_some() { 5 } else { 1 },
        false,
        true,
        false,
    )?;
    if last < first {
        return Ok(vec![destination]);
    }
    let count = last - first + 1;
    if count > 1_000_000 {
        return Err(EnvironmentError::unsupported(
            "LuaJIT table.move",
            "copy exceeds the bounded library profile",
        ));
    }
    let delta = target - first;
    let force_float = i32::try_from(delta).is_err();
    let forward = target > last || target <= first || destination != source;
    for step in 0..count {
        let offset = if forward { step } else { count - 1 - step };
        let source_index = first + offset;
        let destination_index = source_index + delta;
        let source_key = table_move_jit_key(e, source_index, false)?;
        let destination_key = table_move_jit_key(e, destination_index, force_float)?;
        let value = e.indexed_get(source, source_key)?;
        e.indexed_set(destination, destination_key, value)?;
    }
    Ok(vec![destination])
}

fn table_sort_integer_lt_float(integer: i64, float: f64) -> bool {
    if float.is_nan() {
        return false;
    }
    if float >= 9_223_372_036_854_775_808.0 {
        return true;
    }
    if float < -9_223_372_036_854_775_808.0 {
        return false;
    }
    let whole = float.trunc() as i64;
    integer < whole || (integer == whole && float.fract() > 0.0)
}

fn table_sort_float_lt_integer(float: f64, integer: i64) -> bool {
    if float.is_nan() {
        return false;
    }
    if float < -9_223_372_036_854_775_808.0 {
        return true;
    }
    if float >= 9_223_372_036_854_775_808.0 {
        return false;
    }
    let whole = float.trunc() as i64;
    whole < integer || (whole == integer && float.fract() < 0.0)
}

fn table_sort_float_bits<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    value: u128,
    bits: u16,
) -> Result<BitVector, EnvironmentError> {
    let value = BitVector::from_u64(value as u64, 64).unwrap();
    if bits == 64 {
        return Ok(value);
    }
    let narrowed = e.inner.evaluate_fp(&FloatingPointRequest::Convert {
        value,
        from_bits: 64,
        to_bits: 32,
        round: RoundMode::Nearest,
    })?;
    if narrowed.bits() != 32 {
        return Err(EnvironmentError::failure(
            "Lua table.sort",
            "float narrowing returned the wrong width",
        ));
    }
    Ok(narrowed)
}

fn table_sort_float_value<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    value: u128,
    bits: u16,
) -> Result<f64, EnvironmentError> {
    let value = f64::from_bits(value as u64);
    if bits == 32 {
        e.narrow_binary32_float(value, "Lua table.sort")
    } else {
        Ok(value)
    }
}

fn table_sort_less<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    comparator: Option<u128>,
    left: u128,
    right: u128,
    comparisons: &mut usize,
) -> Result<bool, EnvironmentError> {
    *comparisons += 1;
    if *comparisons > 20_000_000 {
        return Err(EnvironmentError::unsupported(
            "Lua table.sort",
            "comparison count exceeds the bounded library profile",
        ));
    }
    if let Some(comparator) = comparator {
        let result = e.invoke(comparator, &[left, right], 0)?;
        return Ok(result
            .first()
            .is_some_and(|&value| value != 0 && value != crate::lua::FALSE_VALUE));
    }
    if matches!(left >> 64, 2 | 3)
        && matches!(right >> 64, 2 | 3)
        && let Some(binding) = e.sort_number_less
    {
        return binding(e, left, right);
    }
    let header = e.runtime.module.header();
    let float_bits = if header.number_size == 4 && !header.integral_numbers {
        32
    } else {
        64
    };
    let lt = match (left >> 64, right >> 64) {
        (2, 2) => Some((left as u64 as i64) < (right as u64 as i64)),
        (3, 3) => {
            let left = table_sort_float_bits(e, left, float_bits)?;
            let right = table_sort_float_bits(e, right, float_bits)?;
            let result = e.inner.evaluate_fp(&FloatingPointRequest::Compare {
                predicate: FpCmp::Olt,
                left,
                right,
                bits: float_bits,
            })?;
            if result.bits() != 1 {
                return Err(EnvironmentError::failure(
                    "Lua table.sort",
                    "FP comparison returned the wrong width",
                ));
            }
            Some(!result.is_zero())
        }
        (2, 3) => Some(table_sort_integer_lt_float(
            left as u64 as i64,
            table_sort_float_value(e, right, float_bits)?,
        )),
        (3, 2) => Some(table_sort_float_lt_integer(
            table_sort_float_value(e, left, float_bits)?,
            right as u64 as i64,
        )),
        _ => None,
    };
    match lt {
        Some(less) => Ok(less),
        None => e.compare_objects(1, left, right),
    }
}

fn table_sort_swap<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    table: u128,
    left: i64,
    right: i64,
) -> Result<(), EnvironmentError> {
    let a = table_library_get(e, table, left)?;
    let b = table_library_get(e, table, right)?;
    table_library_set(e, table, left, b)?;
    table_library_set(e, table, right, a)
}

fn table_sort_aux<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    table: u128,
    comparator: Option<u128>,
    mut lo: i64,
    mut up: i64,
    mut random: u32,
    comparisons: &mut usize,
) -> Result<(), EnvironmentError> {
    let version = e.runtime.module.header().version;
    let legacy = version == Version::Lua51 || version.is_luajit();
    let old_partition = legacy || version == Version::Lua52;
    while lo < up {
        let lo_value = table_library_get(e, table, lo)?;
        let up_value = table_library_get(e, table, up)?;
        if table_sort_less(e, comparator, up_value, lo_value, comparisons)? {
            table_library_set(e, table, lo, up_value)?;
            table_library_set(e, table, up, lo_value)?;
        }
        if up - lo == 1 {
            break;
        }
        let pivot_index = if !old_partition && up - lo >= 100 && random != 0 {
            let quarter = (up - lo) / 4;
            lo + quarter + i64::from(random % (quarter as u32 * 2))
        } else {
            lo + (up - lo) / 2
        };
        let pivot_value = table_library_get(e, table, pivot_index)?;
        let lo_value = table_library_get(e, table, lo)?;
        if table_sort_less(e, comparator, pivot_value, lo_value, comparisons)? {
            table_library_set(e, table, pivot_index, lo_value)?;
            table_library_set(e, table, lo, pivot_value)?;
        } else {
            let up_value = table_library_get(e, table, up)?;
            if table_sort_less(e, comparator, up_value, pivot_value, comparisons)? {
                table_library_set(e, table, pivot_index, up_value)?;
                table_library_set(e, table, up, pivot_value)?;
            }
        }
        if up - lo == 2 {
            break;
        }
        let pivot = table_library_get(e, table, pivot_index)?;
        let upper_neighbor = table_library_get(e, table, up - 1)?;
        table_library_set(e, table, pivot_index, upper_neighbor)?;
        table_library_set(e, table, up - 1, pivot)?;
        let mut i = lo;
        let mut j = up - 1;
        let split = loop {
            let left = loop {
                i += 1;
                let value = table_library_get(e, table, i)?;
                if !table_sort_less(e, comparator, value, pivot, comparisons)? {
                    break value;
                }
                if (old_partition && i >= up) || (!old_partition && i == up - 1) {
                    return Err(raise_text(e, b"invalid order function for sorting", 1));
                }
            };
            let right = loop {
                j -= 1;
                let value = table_library_get(e, table, j)?;
                if !table_sort_less(e, comparator, pivot, value, comparisons)? {
                    break value;
                }
                if (version != Version::Lua51 && old_partition && j <= lo)
                    || (version == Version::Lua51 && j < lo)
                    || (!old_partition && j < i)
                {
                    return Err(raise_text(e, b"invalid order function for sorting", 1));
                }
            };
            if j < i {
                if old_partition {
                    table_sort_swap(e, table, up - 1, i)?;
                } else {
                    table_library_set(e, table, up - 1, left)?;
                    table_library_set(e, table, i, pivot)?;
                }
                break i;
            }
            table_library_set(e, table, i, right)?;
            table_library_set(e, table, j, left)?;
        };
        let smaller;
        if split - lo < up - split {
            smaller = split - lo;
            table_sort_aux(e, table, comparator, lo, split - 1, random, comparisons)?;
            lo = split + 1;
        } else {
            smaller = up - split;
            table_sort_aux(e, table, comparator, split + 1, up, random, comparisons)?;
            up = split - 1;
        }
        if !old_partition && (up - lo) / 128 > smaller {
            let binding = e.sort_pivot_random.ok_or_else(|| {
                EnvironmentError::unsupported(
                    "Lua table.sort",
                    "target time/clock pivot binding is required after an imbalanced partition",
                )
            })?;
            random = binding()?;
        }
    }
    Ok(())
}

fn table_sort_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let table = argument(e, args, 0)?;
    table_library_check(e, table, b"sort", 1, true, true, true)?;
    let size = table_library_length(e, table)?;
    let version = e.runtime.module.header().version;
    if matches!(version, Version::Lua53 | Version::Lua54) && size <= 1 {
        return Ok(Vec::new());
    }
    if matches!(version, Version::Lua53 | Version::Lua54) && size >= i64::from(i32::MAX) {
        return Err(raise_text(
            e,
            b"bad argument #1 to 'sort' (array too big)",
            1,
        ));
    }
    let comparator = match args.get(1).copied() {
        Some(value) if value != 0 => {
            e.runtime
                .heap
                .validate(value)
                .map_err(|error| e.object_error(error))?;
            if !matches!(value >> 64, 6 | 7) {
                return Err(raise_text(
                    e,
                    b"bad argument #2 to 'sort' (function expected)",
                    1,
                ));
            }
            Some(value)
        }
        _ => None,
    };
    if size > 1_000_000 {
        return Err(EnvironmentError::unsupported(
            "Lua table.sort",
            "array exceeds the bounded library profile",
        ));
    }
    if size > 1 {
        let mut comparisons = 0;
        table_sort_aux(e, table, comparator, 1, size, 0, &mut comparisons)?;
    }
    Ok(Vec::new())
}

fn table_concat_text<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    value: u128,
    index: Option<i64>,
) -> Result<Vec<u8>, EnvironmentError> {
    e.runtime
        .heap
        .validate(value)
        .map_err(|error| e.object_error(error))?;
    match value >> 64 {
        4 => e
            .runtime
            .heap
            .string(value)
            .map(|text| text.to_vec())
            .map_err(|error| e.object_error(error)),
        2 | 3 => e.format_number(value),
        _ => {
            let message = if let Some(index) = index {
                format!(
                    "invalid value ({}) at index {index} in table for 'concat'",
                    String::from_utf8_lossy(type_name(value))
                )
            } else {
                "bad argument #2 to 'concat' (string expected)".to_owned()
            };
            Err(raise_text(e, message.as_bytes(), 1))
        }
    }
}

fn table_concat_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let version = e.runtime.module.header().version;
    let separator = if version == Version::Lua52 {
        match args.get(1).copied() {
            Some(value) if value != 0 => Some(table_concat_text(e, value, None)?),
            _ => Some(Vec::new()),
        }
    } else {
        None
    };
    let table = argument(e, args, 0)?;
    table_library_check(e, table, b"concat", 1, true, false, true)?;
    let length = table_library_length(e, table)?;
    let separator = match separator {
        Some(separator) => separator,
        None => match args.get(1).copied() {
            Some(value) if value != 0 => table_concat_text(e, value, None)?,
            _ => Vec::new(),
        },
    };
    let start = match args.get(2).copied() {
        Some(value) if value != 0 => table_library_position(e, value)?,
        _ => 1,
    };
    let end = match args.get(3).copied() {
        Some(value) if value != 0 => table_library_position(e, value)?,
        _ => length,
    };
    let count = if start <= end {
        end.checked_sub(start).and_then(|n| n.checked_add(1))
    } else {
        Some(0)
    };
    if count.is_none_or(|count| count > 1_000_000) {
        return Err(EnvironmentError::unsupported(
            "Lua table.concat",
            "range exceeds the bounded library profile",
        ));
    }
    let mut output = Vec::new();
    for index in start..=end {
        if index != start {
            output.try_reserve(separator.len()).map_err(|_| {
                EnvironmentError::unsupported("Lua table.concat", "result allocation refused")
            })?;
            output.extend_from_slice(&separator);
        }
        let value = table_library_get(e, table, index)?;
        let text = table_concat_text(e, value, Some(index))?;
        output.try_reserve(text.len()).map_err(|_| {
            EnvironmentError::unsupported("Lua table.concat", "result allocation refused")
        })?;
        output.extend_from_slice(&text);
    }
    let result = e
        .runtime
        .heap
        .intern(&output)
        .map_err(|error| e.object_error(error))?;
    Ok(vec![result])
}

fn assert_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let condition = argument(e, args, 0)?;
    if condition != 0 && condition != FALSE_VALUE {
        return Ok(args.to_vec());
    }
    let message = args.get(1).copied();
    let version = e.runtime.module.header().version;
    if message.is_none() {
        return Err(raise_text(e, b"assertion failed!", 1));
    }
    let message = message.unwrap();
    e.runtime
        .heap
        .validate(message)
        .map_err(|error| e.object_error(error))?;
    if version.is_luajit() && !matches!(message >> 64, 2..=4) {
        // LuaJIT's non-string branch calls lj_err_run with the original stack
        // top, so extra arguments make the final one the raised value.
        let last = *args.last().unwrap();
        return Err(e.raise(last));
    }
    if message == 0 {
        return if matches!(version, Version::Lua51 | Version::Lua52) {
            Err(raise_text(e, b"assertion failed!", 1))
        } else {
            Err(e.raise(0))
        };
    }
    if matches!(version, Version::Lua51 | Version::Lua52) || version.is_luajit() {
        let bytes = match message >> 64 {
            4 => e
                .runtime
                .heap
                .string(message)
                .map(|s| s.to_vec())
                .map_err(|error| e.object_error(error))?,
            2 | 3 => e.format_number(message)?,
            _ => return Err(raise_text(e, b"string expected", 1)),
        };
        let bytes = &bytes[..bytes
            .iter()
            .position(|&byte| byte == 0)
            .unwrap_or(bytes.len())];
        return Err(raise_text(e, bytes, 1));
    }
    if message >> 64 == 4 {
        let bytes = e
            .runtime
            .heap
            .string(message)
            .map(|s| s.to_vec())
            .map_err(|error| e.object_error(error))?;
        Err(raise_text(e, &bytes, 1))
    } else {
        Err(e.raise(message))
    }
}

fn protected_results(result: ProtectedCall) -> Vec<u128> {
    match result {
        ProtectedCall::Returned(values) => {
            let mut out = Vec::with_capacity(values.len() + 1);
            out.push(TRUE_VALUE);
            out.extend(values);
            out
        }
        ProtectedCall::Raised(value) => vec![FALSE_VALUE, value],
    }
}

fn pcall_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let callable = argument(e, args, 0)?;
    let result = e.protected_call(callable, &args[1..], None)?;
    Ok(protected_results(result))
}

fn xpcall_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let callable = argument(e, args, 0)?;
    let handler = argument(e, args, 1)?;
    let arguments = if e.runtime.module.header().version == Version::Lua51 {
        &[][..]
    } else {
        &args[2..]
    };
    let result = e.protected_call(callable, arguments, Some(handler))?;
    Ok(protected_results(result))
}

pub(super) fn tostring_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let value = argument(e, args, 0)?;
    let version = e.runtime.module.header().version;
    let method = e.metamethod_for(value, b"__tostring")?;
    if method != 0 {
        let results = e.call_metamethod(method, &[value])?;
        if version.is_luajit() {
            // LuaJIT replaces tostring's frame with the method and preserves
            // the method's full result vector, even when it is not a string.
            return Ok(results);
        }
        let first = results.first().copied().unwrap_or(0);
        if matches!(version, Version::Lua52 | Version::Lua53 | Version::Lua54) {
            return match first >> 64 {
                4 => Ok(vec![first]),
                2 | 3 => {
                    let bytes = e.format_number(first)?;
                    e.runtime
                        .heap
                        .intern(&bytes)
                        .map(|string| vec![string])
                        .map_err(|error| e.object_error(error))
                }
                _ if version == Version::Lua52 => Ok(vec![first]),
                _ => Err(e.vm_fail(
                    RuntimeError::TypeError,
                    b"'__tostring' must return a string",
                )),
            };
        }
        return Ok(vec![first]);
    }
    if value >> 64 == 4 {
        return Ok(vec![value]);
    }
    let bytes = match value >> 64 {
        0 => b"nil".to_vec(),
        1 if value == FALSE_VALUE => b"false".to_vec(),
        1 => b"true".to_vec(),
        2 | 3 => e.format_number(value)?,
        _ => {
            let formatter = e.object_string.ok_or_else(|| {
                EnvironmentError::unsupported(
                    "Lua tostring",
                    "object address/type formatting requires a target binding",
                )
            })?;
            formatter(e, value)?
        }
    };
    e.runtime
        .heap
        .intern(&bytes)
        .map(|string| vec![string])
        .map_err(|error| e.object_error(error))
}

fn print_write<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    bytes: &[u8],
) -> Result<(), EnvironmentError> {
    e.print_output.as_mut().ok_or_else(|| {
        EnvironmentError::unsupported("Lua print", "target output writer is not bound")
    })?(bytes)
}

fn print_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let version = e.runtime.module.header().version;
    // PUC 5.1–5.3 and LuaJIT capture the global conversion function once.
    // Lua 5.4 calls luaL_tolstring directly and ignores a replacement global.
    let conversion = if version == Version::Lua54 {
        None
    } else {
        let key = e
            .runtime
            .heap
            .intern(b"tostring")
            .map_err(|error| e.object_error(error))?;
        let globals = if version == Version::Lua51 || version.is_luajit() {
            e.runtime.thread_environment()
        } else {
            e.runtime.globals()
        };
        Some(e.indexed_get(globals, key)?)
    };
    for (index, &value) in args.iter().enumerate() {
        e.runtime
            .heap
            .validate(value)
            .map_err(|error| e.object_error(error))?;
        let converted = match conversion {
            Some(callable) => e.invoke(callable, &[value], 0)?,
            None => tostring_callback(e, &[value])?,
        };
        let first = converted.first().copied().unwrap_or(0);
        let bytes = match first >> 64 {
            4 => {
                let bytes = e.runtime.heap.string(first).map(|bytes| bytes.to_vec());
                bytes.map_err(|error| e.object_error(error))?
            }
            2 | 3 => e.format_number(first)?,
            _ => {
                return Err(e.vm_fail(
                    RuntimeError::TypeError,
                    b"'tostring' must return a string to 'print'",
                ));
            }
        };
        if index > 0 {
            print_write(e, b"\t")?;
        }
        let bytes = if version == Version::Lua51 {
            &bytes[..bytes
                .iter()
                .position(|&byte| byte == 0)
                .unwrap_or(bytes.len())]
        } else {
            &bytes
        };
        print_write(e, bytes)?;
    }
    print_write(e, b"\n")?;
    Ok(vec![])
}

fn warn_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    if args.is_empty() {
        return Err(e.vm_fail(RuntimeError::TypeError, b"string expected"));
    }
    // luaL_checkstring checks all arguments before dispatching any warning.
    let mut messages = Vec::with_capacity(args.len());
    for &value in args {
        e.runtime
            .heap
            .validate(value)
            .map_err(|error| e.object_error(error))?;
        let bytes = match value >> 64 {
            4 => {
                let bytes = e.runtime.heap.string(value).map(|bytes| bytes.to_vec());
                bytes.map_err(|error| e.object_error(error))?
            }
            2 | 3 => e.format_number(value)?,
            _ => return Err(e.vm_fail(RuntimeError::TypeError, b"string expected")),
        };
        messages.push(bytes);
    }
    let total = messages.len();
    for (index, message) in messages.iter().enumerate() {
        let end = message
            .iter()
            .position(|&byte| byte == 0)
            .unwrap_or(message.len());
        e.warning.as_mut().ok_or_else(|| {
            EnvironmentError::unsupported("Lua warn", "target warning hook is not bound")
        })?(&message[..end], index + 1 < total)?;
    }
    Ok(vec![])
}

fn gc_option<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<GcOperation, EnvironmentError> {
    let version = e.runtime.module.header().version;
    let Some(&value) = args.first() else {
        return Ok(GcOperation::Collect);
    };
    e.runtime
        .heap
        .validate(value)
        .map_err(|error| e.object_error(error))?;
    if value == 0 {
        return Ok(GcOperation::Collect);
    }
    if value >> 64 != 4 {
        return Err(e.vm_fail(RuntimeError::TypeError, b"string expected"));
    }
    let bytes = e.runtime.heap.string(value).map(|bytes| bytes.to_vec());
    let bytes = bytes.map_err(|error| e.object_error(error))?;
    let bytes = bytes.split(|&byte| byte == 0).next().unwrap_or_default();
    let operation = match bytes {
        b"stop" => GcOperation::Stop,
        b"restart" => GcOperation::Restart,
        b"collect" => GcOperation::Collect,
        b"count" => GcOperation::Count,
        b"step" => GcOperation::Step,
        b"setpause" => GcOperation::SetPause,
        b"setstepmul" => GcOperation::SetStepMul,
        b"setmajorinc" if version == Version::Lua52 => GcOperation::SetMajorInc,
        b"isrunning" if version != Version::Lua51 => GcOperation::IsRunning,
        b"generational" if matches!(version, Version::Lua52 | Version::Lua54) => {
            GcOperation::Generational
        }
        b"incremental" if matches!(version, Version::Lua52 | Version::Lua54) => {
            GcOperation::Incremental
        }
        _ => return Err(e.vm_fail(RuntimeError::TypeError, b"invalid option")),
    };
    Ok(operation)
}

fn gc_arguments<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
    operation: GcOperation,
) -> Result<[i32; 3], EnvironmentError> {
    let version = e.runtime.module.header().version;
    let count = if version == Version::Lua54 {
        match operation {
            GcOperation::Step | GcOperation::SetPause | GcOperation::SetStepMul => 1,
            GcOperation::Generational => 2,
            GcOperation::Incremental => 3,
            _ => 0,
        }
    } else {
        1
    };
    let mut parsed = [0; 3];
    for (index, slot) in parsed.iter_mut().take(count).enumerate() {
        if let Some(&value) = args.get(index + 1) {
            e.runtime
                .heap
                .validate(value)
                .map_err(|error| e.object_error(error))?;
            if value != 0 {
                *slot = super::iterators::ipairs_integer(e, value)? as i32;
            }
        }
    }
    Ok(parsed)
}

fn gc_count_number<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    result: GcOutcome,
) -> Result<u128, EnvironmentError> {
    let header = e.runtime.module.header();
    if header.integral_numbers && matches!(header.version, Version::Lua51 | Version::Lua52) {
        let count = result.result.wrapping_add(result.bytes / 1024);
        return Ok(crate::lua::INTEGER_TAG | u128::from(count as i64 as u64));
    }
    let bits = if !header.version.is_luajit() && header.number_size == 4 {
        32
    } else {
        64
    };
    let kilobyte = BitVector::from_u64((1024.0f64).to_bits(), 64).unwrap();
    let (numerator, divisor, whole) = if header.version.is_luajit() {
        let total = result.total_bytes.ok_or_else(|| {
            EnvironmentError::unsupported(
                "LuaJIT collectgarbage",
                "target total allocation counter is not bound",
            )
        })?;
        let number = e.unsigned_integer_to_float(total, "LuaJIT collectgarbage")?;
        (
            BitVector::from_u64(number.to_bits(), 64).unwrap(),
            kilobyte,
            None,
        )
    } else {
        let whole = e.integer_float_bits(i64::from(result.result), bits, "Lua collectgarbage")?;
        let bytes = e.integer_float_bits(i64::from(result.bytes), bits, "Lua collectgarbage")?;
        let divisor = if bits == 32 {
            BitVector::from_u64(u64::from((1024.0f32).to_bits()), 32).unwrap()
        } else {
            kilobyte
        };
        (bytes, divisor, Some(whole))
    };
    let fraction = e.inner.evaluate_fp(&FloatingPointRequest::Binary {
        op: FpOp::Div,
        left: numerator,
        right: divisor,
        bits,
        round: RoundMode::Nearest,
    })?;
    if fraction.bits() != bits {
        return Err(EnvironmentError::failure(
            "Lua collectgarbage",
            "FP division returned the wrong width",
        ));
    }
    let result = if let Some(whole) = whole {
        let sum = e.inner.evaluate_fp(&FloatingPointRequest::Binary {
            op: FpOp::Add,
            left: whole,
            right: fraction,
            bits,
            round: RoundMode::Nearest,
        })?;
        if sum.bits() != bits {
            return Err(EnvironmentError::failure(
                "Lua collectgarbage",
                "FP addition returned the wrong width",
            ));
        }
        sum
    } else {
        fraction
    };
    let number = if bits == 32 {
        e.widen_binary32_bits(result.low_u64() as u32, "Lua collectgarbage")?
    } else {
        f64::from_bits(result.low_u64())
    };
    Ok(crate::lua::FLOAT_TAG | u128::from(number.to_bits()))
}

fn collectgarbage_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let version = e.runtime.module.header().version;
    let operation = gc_option(e, args)?;
    let arguments = gc_arguments(e, args, operation)?;
    let control = e.gc_control.ok_or_else(|| {
        EnvironmentError::unsupported("Lua collectgarbage", "target GC control is not bound")
    })?;
    let outcome = control(e, operation, arguments)?;
    if version == Version::Lua54 && outcome.result == -1 {
        return Ok(vec![0]);
    }
    match operation {
        GcOperation::Count => {
            let count = gc_count_number(e, outcome)?;
            if version == Version::Lua52 {
                Ok(vec![
                    count,
                    crate::lua::INTEGER_TAG | u128::from(outcome.bytes as i64 as u64),
                ])
            } else {
                Ok(vec![count])
            }
        }
        GcOperation::Step | GcOperation::IsRunning => Ok(vec![if outcome.result != 0 {
            TRUE_VALUE
        } else {
            FALSE_VALUE
        }]),
        GcOperation::Generational | GcOperation::Incremental if version == Version::Lua54 => {
            let mode = if outcome.result == 11 {
                b"incremental".as_slice()
            } else {
                b"generational"
            };
            let string = e
                .runtime
                .heap
                .intern(mode)
                .map_err(|error| e.object_error(error))?;
            Ok(vec![string])
        }
        _ if version == Version::Lua51 && e.runtime.module.header().integral_numbers => Ok(vec![
            crate::lua::INTEGER_TAG | u128::from(outcome.result as i64 as u64),
        ]),
        _ if version == Version::Lua51 => {
            let boxed = crate::lua::INTEGER_TAG | u128::from(outcome.result as i64 as u64);
            Ok(vec![narrow_legacy_number(e, boxed)?])
        }
        _ => Ok(vec![
            crate::lua::INTEGER_TAG | u128::from(outcome.result as i64 as u64),
        ]),
    }
}

fn gcinfo_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    _: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let control = e.gc_control.ok_or_else(|| {
        EnvironmentError::unsupported("Lua gcinfo", "target GC control is not bound")
    })?;
    let outcome = control(e, GcOperation::Count, [0; 3])?;
    let count = if e.runtime.module.header().version.is_luajit() {
        (outcome.total_bytes.ok_or_else(|| {
            EnvironmentError::unsupported(
                "LuaJIT gcinfo",
                "target total allocation counter is not bound",
            )
        })? >> 10) as i32
    } else {
        outcome.result
    };
    if e.runtime.module.header().version == Version::Lua51
        && e.runtime.module.header().integral_numbers
    {
        Ok(vec![
            crate::lua::INTEGER_TAG | u128::from(count as i64 as u64),
        ])
    } else if e.runtime.module.header().version == Version::Lua51 {
        let boxed = crate::lua::INTEGER_TAG | u128::from(count as i64 as u64);
        Ok(vec![narrow_legacy_number(e, boxed)?])
    } else {
        Ok(vec![
            crate::lua::INTEGER_TAG | u128::from(count as i64 as u64),
        ])
    }
}

enum LegacyEnvironmentTarget {
    Thread,
    Function(u128),
}

fn legacy_environment_target<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
    default_level: Option<i64>,
) -> Result<LegacyEnvironmentTarget, EnvironmentError> {
    let value = match args.first().copied() {
        Some(value) if value != 0 => {
            e.runtime
                .heap
                .validate(value)
                .map_err(|error| e.object_error(error))?;
            value
        }
        _ => match default_level {
            Some(level) => crate::lua::INTEGER_TAG | u128::from(level as u64),
            None => return Err(e.vm_fail(RuntimeError::TypeError, b"function or level expected")),
        },
    };
    if matches!(value >> 64, 6 | 7) {
        return Ok(LegacyEnvironmentTarget::Function(value));
    }
    let level = super::iterators::ipairs_integer(e, value)?;
    if level < 0 {
        return Err(e.vm_fail(RuntimeError::TypeError, b"level must be non-negative"));
    }
    if level == 0 {
        return Ok(LegacyEnvironmentTarget::Thread);
    }
    let level = usize::try_from(level - 1)
        .map_err(|_| e.vm_fail(RuntimeError::TypeError, b"invalid level"))?;
    let frame = e.active_lua_frames().get(level).cloned();
    let Some(frame) = frame else {
        return Err(e.vm_fail(RuntimeError::TypeError, b"invalid level"));
    };
    Ok(LegacyEnvironmentTarget::Function(frame.callable))
}

fn getfenv_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let target = legacy_environment_target(e, args, Some(1))?;
    let table = match target {
        LegacyEnvironmentTarget::Thread => e.runtime.thread_environment(),
        LegacyEnvironmentTarget::Function(value) if value >> 64 == 7 => {
            e.runtime.thread_environment()
        }
        LegacyEnvironmentTarget::Function(value) => {
            let table = e.runtime.closure(value).map(|(_, _, table)| table);
            table.map_err(|error| e.object_error(error))?
        }
    };
    Ok(vec![table])
}

fn setfenv_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let table = argument(e, args, 1)?;
    if table >> 64 != 5 {
        return Err(e.vm_fail(RuntimeError::TypeError, b"table expected"));
    }
    let target = legacy_environment_target(e, args, None)?;
    match target {
        LegacyEnvironmentTarget::Thread => {
            e.runtime
                .set_thread_environment(table)
                .map_err(|error| e.object_error(error))?;
            Ok(vec![])
        }
        LegacyEnvironmentTarget::Function(value) if value >> 64 == 7 => Err(e.vm_fail(
            RuntimeError::TypeError,
            b"'setfenv' cannot change environment of given object",
        )),
        LegacyEnvironmentTarget::Function(value) => {
            e.runtime
                .set_closure_environment(value, table)
                .map_err(|error| e.object_error(error))?;
            Ok(vec![value])
        }
    }
}

impl<E: ReferenceEnvironment> RuntimeEnvironment<'_, '_, E> {
    /// Register Lua 5.1/LuaJIT `getfenv` for function handles and active Lua
    /// stack levels. C functions use the thread environment.
    pub fn register_getfenv(&mut self) -> Result<u128, RuntimeError> {
        let version = self.runtime.module.header().version;
        if version != Version::Lua51 && !version.is_luajit() {
            return Err(RuntimeError::UnsupportedLibrary);
        }
        self.register_native(getfenv_callback::<E>)
    }

    /// Register Lua 5.1/LuaJIT `setfenv` for function handles, active Lua
    /// stack levels and level zero's thread environment.
    pub fn register_setfenv(&mut self) -> Result<u128, RuntimeError> {
        let version = self.runtime.module.header().version;
        if version != Version::Lua51 && !version.is_luajit() {
            return Err(RuntimeError::UnsupportedLibrary);
        }
        self.register_native(setfenv_callback::<E>)
    }

    /// Register `collectgarbage`, requiring target GC phase and size accounting.
    pub fn register_collectgarbage(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(collectgarbage_callback::<E>)
    }

    /// Register Lua 5.1/LuaJIT `gcinfo` with target heap-size accounting.
    pub fn register_gcinfo(&mut self) -> Result<u128, RuntimeError> {
        let version = self.runtime.module.header().version;
        if version != Version::Lua51 && !version.is_luajit() {
            return Err(RuntimeError::UnsupportedLibrary);
        }
        self.register_native(gcinfo_callback::<E>)
    }

    /// Register base `print`, writing ordered target output through
    /// `print_output` with the current dialect's `tostring` behavior.
    pub fn register_print(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(print_callback::<E>)
    }

    /// Register Lua 5.4 `warn` and dispatch validated fragments to the
    /// target's warning hook.
    pub fn register_warn(&mut self) -> Result<u128, RuntimeError> {
        if self.runtime.module.header().version != Version::Lua54 {
            return Err(RuntimeError::UnsupportedLibrary);
        }
        self.register_native(warn_callback::<E>)
    }

    /// Register the base `type` function for the current dialect.
    pub fn register_type(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(type_callback::<E>)
    }

    /// Register raw equality, which bypasses `__eq` and compares cdata by
    /// object identity.
    pub fn register_rawequal(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(rawequal_callback::<E>)
    }

    /// Register raw table indexing, bypassing `__index`.
    pub fn register_rawget(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(rawget_callback::<E>)
    }

    /// Register raw table assignment, bypassing `__newindex`.
    pub fn register_rawset(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(rawset_callback::<E>)
    }

    /// Register guest-visible metatable lookup, honoring `__metatable`.
    pub fn register_getmetatable(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(getmetatable_callback::<E>)
    }

    /// Register table metatable replacement, honoring `__metatable` protection.
    pub fn register_setmetatable(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(setmetatable_callback::<E>)
    }

    /// Register raw string/table length for Lua 5.2+ and LuaJIT's optional
    /// 5.2 compatibility mode (`luajit_len52`).
    pub fn register_rawlen(&mut self) -> Result<u128, RuntimeError> {
        if self.runtime.module.header().version == Version::Lua51 {
            return Err(RuntimeError::UnsupportedLibrary);
        }
        self.register_native(rawlen_callback::<E>)
    }

    /// Register base `select`, retaining its variable result count.
    pub fn register_select(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(select_callback::<E>)
    }

    /// Register base `assert`, returning all arguments or raising a guest error.
    pub fn register_assert(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(assert_callback::<E>)
    }

    /// Register base `error`, preserving nonstring error objects and applying
    /// dialect-specific string conversion and caller source prefixes.
    pub fn register_error(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(error_callback::<E>)
    }

    /// Register base `tonumber`. Integral-number chunks use their target
    /// numeric-text binding and a target explicit-base binding where needed.
    pub fn register_tonumber(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(tonumber_callback::<E>)
    }

    /// Register Lua 5.1/LuaJIT base `unpack`. Raw table entries and the
    /// target table-border binding determine results.
    pub fn register_unpack(&mut self) -> Result<u128, RuntimeError> {
        let version = self.runtime.module.header().version;
        if version != Version::Lua51 && !version.is_luajit() {
            return Err(RuntimeError::UnsupportedLibrary);
        }
        if version.is_luajit()
            && let Some(function) = self.luajit_unpack_function
            && self.runtime.heap.validate(function).is_ok()
        {
            return Ok(function);
        }
        let function = self.register_native(unpack_callback::<E>)?;
        if version.is_luajit() {
            self.luajit_unpack_function = Some(function);
        }
        Ok(function)
    }

    /// Register Lua 5.2–5.4 `table.unpack` or LuaJIT's 5.2-compatible alias
    /// of base `unpack`. Lua 5.2 reads raw slots; Lua
    /// 5.3/5.4 invoke `__index` for absent slots. The default end honors
    /// `__len` through the normal length service.
    pub fn register_table_unpack(&mut self) -> Result<u128, RuntimeError> {
        let version = self.runtime.module.header().version;
        if version.is_luajit() {
            return if self.luajit_table52 {
                self.register_unpack()
            } else {
                Err(RuntimeError::UnsupportedLibrary)
            };
        }
        if !matches!(version, Version::Lua52 | Version::Lua53 | Version::Lua54) {
            return Err(RuntimeError::UnsupportedLibrary);
        }
        self.register_native(unpack_callback::<E>)
    }

    /// Register Lua 5.2–5.4 or 5.2-compatible LuaJIT `table.pack`, preserving
    /// holes and recording the
    /// full argument count in field `n`.
    pub fn register_table_pack(&mut self) -> Result<u128, RuntimeError> {
        let version = self.runtime.module.header().version;
        if !(matches!(version, Version::Lua52 | Version::Lua53 | Version::Lua54)
            || version.is_luajit() && self.luajit_table52)
        {
            return Err(RuntimeError::UnsupportedLibrary);
        }
        self.register_native(table_pack_callback::<E>)
    }

    /// Register LuaJIT's `table.new` preallocation extension.
    pub fn register_table_new(&mut self) -> Result<u128, RuntimeError> {
        if !self.runtime.module.header().version.is_luajit() {
            return Err(RuntimeError::UnsupportedLibrary);
        }
        self.register_native(table_new_callback::<E>)
    }

    /// Register LuaJIT's `table.clear` extension, retaining table storage.
    pub fn register_table_clear(&mut self) -> Result<u128, RuntimeError> {
        if !self.runtime.module.header().version.is_luajit() {
            return Err(RuntimeError::UnsupportedLibrary);
        }
        self.register_native(table_clear_callback::<E>)
    }

    /// Register `table.insert` for Lua 5.1–5.4 and LuaJIT.
    pub fn register_table_insert(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(table_insert_callback::<E>)
    }

    /// Register `table.remove` for Lua 5.1–5.4 and LuaJIT.
    pub fn register_table_remove(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(table_remove_callback::<E>)
    }

    /// Register `table.concat` for Lua 5.1–5.4 and LuaJIT.
    pub fn register_table_concat(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(table_concat_callback::<E>)
    }

    /// Register legacy `table.getn` for Lua 5.1 and LuaJIT.
    pub fn register_table_getn(&mut self) -> Result<u128, RuntimeError> {
        let version = self.runtime.module.header().version;
        if version != Version::Lua51 && !version.is_luajit() {
            return Err(RuntimeError::UnsupportedLibrary);
        }
        self.register_native(table_getn_callback::<E>)
    }

    /// Register Lua 5.1 and LuaJIT `table.foreachi`.
    pub fn register_table_foreachi(&mut self) -> Result<u128, RuntimeError> {
        let version = self.runtime.module.header().version;
        if version != Version::Lua51 && !version.is_luajit() {
            return Err(RuntimeError::UnsupportedLibrary);
        }
        self.register_native(table_foreachi_callback::<E>)
    }

    /// Register Lua 5.1 and LuaJIT `table.foreach`.
    pub fn register_table_foreach(&mut self) -> Result<u128, RuntimeError> {
        let version = self.runtime.module.header().version;
        if version != Version::Lua51 && !version.is_luajit() {
            return Err(RuntimeError::UnsupportedLibrary);
        }
        self.register_native(table_foreach_callback::<E>)
    }

    /// Register Lua 5.1 and LuaJIT `table.maxn`.
    pub fn register_table_maxn(&mut self) -> Result<u128, RuntimeError> {
        let version = self.runtime.module.header().version;
        if version != Version::Lua51 && !version.is_luajit() {
            return Err(RuntimeError::UnsupportedLibrary);
        }
        self.register_native(table_maxn_callback::<E>)
    }

    /// Register Lua 5.1 `table.setn`, which errors in the default build.
    pub fn register_table_setn(&mut self) -> Result<u128, RuntimeError> {
        if self.runtime.module.header().version != Version::Lua51 {
            return Err(RuntimeError::UnsupportedLibrary);
        }
        self.register_native(table_setn_callback::<E>)
    }

    /// Register Lua 5.3/5.4 and LuaJIT `table.move`, preserving overlap direction,
    /// metamethod dispatch, and ordered writes.
    pub fn register_table_move(&mut self) -> Result<u128, RuntimeError> {
        let version = self.runtime.module.header().version;
        if !matches!(version, Version::Lua53 | Version::Lua54) && !version.is_luajit() {
            return Err(RuntimeError::UnsupportedLibrary);
        }
        self.register_native(table_move_callback::<E>)
    }

    /// Register Lua 5.1–5.4 and LuaJIT `table.sort` with source-order
    /// quicksort and an optional comparator.
    pub fn register_table_sort(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(table_sort_callback::<E>)
    }

    /// Register protected base `pcall`. Guest errors become `(false, value)`;
    /// host admission, binding and cleanup errors retain their Err boundary.
    pub fn register_pcall(&mut self) -> Result<u128, RuntimeError> {
        let handle = self.register_native(pcall_callback::<E>)?;
        self.protected_callbacks.insert(handle, false);
        Ok(handle)
    }

    /// Register protected base `xpcall`. Lua 5.1/5.2 also admit a callable
    /// table handler. Lua 5.1 ignores arguments after the handler; later PUC
    /// and LuaJIT pass them to the protected function.
    pub fn register_xpcall(&mut self) -> Result<u128, RuntimeError> {
        let handle = self.register_native(xpcall_callback::<E>)?;
        self.protected_callbacks.insert(handle, true);
        Ok(handle)
    }

    /// Register base `tostring`. Nonprimitive values without a metamethod
    /// require `object_string` for target pointer/type formatting.
    pub fn register_tostring(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(tostring_callback::<E>)
    }
}
