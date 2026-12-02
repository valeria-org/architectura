//! Target bytecode writer boundary for `string.dump`.
use super::*;
use crate::reference::{EnvironmentError, ReferenceEnvironment};
use flua::Version;

/// Options passed to a target bytecode writer. LuaJIT accepts a mode string
/// containing `s` (strip debug data) and `d` (deterministic output). Lua 5.3/5.4
/// accept a truthy strip argument; Lua 5.1/5.2 ignore it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StringDumpOptions {
    pub strip: bool,
    pub deterministic: bool,
}

/// Serialize one admitted prototype as a loadable chunk for the module's Lua
/// dialect and target ABI. The callback owns bytecode-header, source/debug and
/// nested-prototype encoding; captured upvalue values are not serialized.
pub type StringDumpFunction<E> = for<'m, 'data> fn(
    &mut RuntimeEnvironment<'m, 'data, E>,
    usize,
    StringDumpOptions,
) -> Result<Vec<u8>, EnvironmentError>;

fn truthy(value: u128) -> bool {
    value != 0 && value != crate::lua::FALSE_VALUE
}

fn options<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    value: Option<u128>,
) -> Result<StringDumpOptions, EnvironmentError> {
    let Some(value) = value else {
        return Ok(StringDumpOptions::default());
    };
    let version = e.runtime.module.header().version;
    if matches!(version, Version::Lua51 | Version::Lua52) {
        return Ok(StringDumpOptions::default());
    }
    e.runtime
        .heap
        .validate(value)
        .map_err(|error| e.object_error(error))?;
    if version.is_luajit() {
        if value >> 64 == 4 {
            let bytes = match e.runtime.heap.string(value) {
                Ok(bytes) => bytes,
                Err(error) => return Err(e.object_error(error)),
            };
            let mode = bytes.split(|&byte| byte == 0).next().unwrap_or_default();
            return Ok(StringDumpOptions {
                strip: mode.contains(&b's'),
                deterministic: mode.contains(&b'd'),
            });
        }
        return Ok(StringDumpOptions {
            strip: truthy(value),
            deterministic: false,
        });
    }
    Ok(StringDumpOptions {
        strip: truthy(value),
        deterministic: false,
    })
}

fn dump_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let Some(&value) = args.first() else {
        return Err(super::string_library::bad_argument(
            e,
            "dump",
            1,
            "function expected, got no value",
        ));
    };
    e.runtime
        .heap
        .validate(value)
        .map_err(|error| e.object_error(error))?;
    if value >> 64 == 7 {
        return Err(super::base::raise_text(
            e,
            b"unable to dump given function",
            1,
        ));
    }
    if value >> 64 != 6 {
        return Err(super::string_library::bad_argument(
            e,
            "dump",
            1,
            &format!(
                "function expected, got {}",
                std::str::from_utf8(super::base::type_name(value)).unwrap()
            ),
        ));
    }
    let prototype = e
        .runtime
        .closure(value)
        .map(|(prototype, _, _)| prototype)
        .map_err(|error| e.object_error(error))?;
    let options = options(e, args.get(1).copied())?;
    let writer = e.string_dump.ok_or_else(|| {
        EnvironmentError::unsupported("Lua string.dump", "target bytecode writer is not bound")
    })?;
    let bytes = writer(e, prototype, options)?;
    if bytes.len() > e.runtime.heap.limits.string_bytes {
        return Err(e.object_error(RuntimeError::StringLimit));
    }
    let result = e
        .runtime
        .heap
        .intern(&bytes)
        .map_err(|error| e.object_error(error))?;
    Ok(vec![result])
}

impl<E: ReferenceEnvironment> RuntimeEnvironment<'_, '_, E> {
    /// Register `string.dump` with an explicit target bytecode writer.
    pub fn register_string_dump(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(dump_callback::<E>)
    }
}
