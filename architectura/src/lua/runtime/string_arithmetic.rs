//! Lua 5.4 lstrlib's arithmetic methods, distinct from VM implicit coercion.
use super::*;
use crate::reference::{EnvironmentError, ReferenceEnvironment};
use flua::Version;

const NAMES: [&[u8]; 8] = [
    b"__add", b"__sub", b"__mul", b"__mod", b"__pow", b"__div", b"__idiv", b"__unm",
];

fn arithmetic<E: ReferenceEnvironment, const EVENT: u64>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    arguments: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    if e.runtime.module.header().version != Version::Lua54
        || !(crate::lua::scalar::wide_numbers(Some(e.runtime.module), Version::Lua54)
            || e.runtime.module.header().number_size == 4
                && matches!(e.runtime.module.header().integer_size, 4 | 8))
    {
        return Err(e.object_error(RuntimeError::UnsupportedLibrary));
    }
    // tonum pushes onto the C stack. Index 2 can refer to that pushed value
    // when a method is called explicitly with fewer than two arguments.
    let mut stack = arguments.to_vec();
    if e.string_library_tonum(&mut stack, 0)? && e.string_library_tonum(&mut stack, 1)? {
        let right = stack.pop().unwrap();
        let left = stack.pop().unwrap();
        // lua_arith's unary C API operates on the last pushed operand.
        let left = if EVENT == 18 { right } else { left };
        let result = e.numeric_value(EVENT, left, right, false)?.ok_or_else(|| {
            EnvironmentError::failure(
                "Lua string arithmetic",
                "numeric ASEM rejected parsed numbers",
            )
        })?;
        return Ok(vec![result]);
    }
    stack.resize(2, 0); // lua_settop(L, 2), including nil padding.
    let right = stack[1];
    let operation = if EVENT == 18 {
        &NAMES[7][2..]
    } else {
        &NAMES[(EVENT - 6) as usize][2..]
    };
    if right >> 64 == 4 {
        return Err(e.vm_string_arithmetic_error(stack[0], right, operation));
    }
    let name = if EVENT == 18 {
        NAMES[7]
    } else {
        NAMES[(EVENT - 6) as usize]
    };
    let method = e
        .runtime
        .heap
        .metamethod(right, name)
        .map_err(|err| e.object_error(err))?;
    if method == 0 {
        return Err(e.vm_string_arithmetic_error(stack[0], right, operation));
    }
    // This is lstrlib's lua_call, a C API invocation, not a VM continuation.
    e.call_function(method, &stack)
        .map(|values| vec![values.first().copied().unwrap_or(0)])
}

impl<E: ReferenceEnvironment> RuntimeEnvironment<'_, '_, E> {
    fn string_library_tonum(
        &mut self,
        stack: &mut Vec<u128>,
        index: usize,
    ) -> Result<bool, EnvironmentError> {
        let value = stack.get(index).copied().unwrap_or(0);
        match value >> 64 {
            2 | 3 => {
                stack.push(value);
                Ok(true)
            }
            4 => {
                self.runtime
                    .heap
                    .validate(value)
                    .map_err(|err| self.object_error(err))?;
                let bytes = self.runtime.heap.string(value).unwrap();
                // lua_stringtonumber consumes a NUL-terminated C string, pushes
                // a parsed prefix even if lstrlib's later length check fails.
                let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
                let complete = end == bytes.len();
                let source = bytes[..end].to_vec();
                let parsed = self.parse_string_number(Version::Lua54, &source, false)?;
                let hex = Self::is_hex_numeric_text(&source);
                let adjusted = self.adjust_narrow_integer_text(hex, parsed)?;
                let number = self.narrow_parsed_float(adjusted)?;
                if let Some(number) = number {
                    if !matches!(number >> 64, 2 | 3) {
                        return Err(EnvironmentError::failure(
                            "Lua numeric text",
                            "binding returned a non-number",
                        ));
                    }
                    stack.push(number);
                    Ok(complete)
                } else {
                    Ok(false)
                }
            }
            _ => Ok(false),
        }
    }

    /// Install only Lua 5.4's eight standard string arithmetic methods into the
    /// current string metatable, creating it if needed. Other fields survive.
    /// Returns that metatable, or nil when LUA_NOCVTS2N disables installation.
    /// Supports standard binary64 and binary32 number layouts with 32- or
    /// 64-bit integers. No other string library APIs are installed. Quota errors
    /// leave the heap and callback registry intact.
    /// Reinstallation reuses entrypoint identities and restores these fields.
    pub fn install_lua54_string_arithmetic(&mut self) -> Result<u128, RuntimeError> {
        if self.runtime.module.header().version != Version::Lua54
            || !(crate::lua::scalar::wide_numbers(Some(self.runtime.module), Version::Lua54)
                || self.runtime.module.header().number_size == 4
                    && matches!(self.runtime.module.header().integer_size, 4 | 8))
        {
            return Err(RuntimeError::UnsupportedLibrary);
        }
        if !self.puc_string_to_number {
            return Ok(0);
        }
        let callbacks: [NativeCallback<E>; 8] = [
            arithmetic::<E, 6>,
            arithmetic::<E, 7>,
            arithmetic::<E, 8>,
            arithmetic::<E, 9>,
            arithmetic::<E, 10>,
            arithmetic::<E, 11>,
            arithmetic::<E, 12>,
            arithmetic::<E, 18>,
        ];
        let heap = &self.runtime.heap;
        let metatable = heap.base_metatables[3];
        let mut missing_strings = 0usize;
        let mut string_bytes = 0usize;
        let mut entries = 0usize;
        let mut missing_callbacks = [false; 8];
        for (index, name) in NAMES.iter().enumerate() {
            if let Some(&key) = heap.strings.get(*name) {
                entries += usize::from(metatable == 0 || heap.raw_get(metatable, key)? == 0);
            } else {
                missing_strings += 1;
                string_bytes += name.len();
                entries += 1;
            }
            let handle = self.string_arithmetic_callbacks[index];
            missing_callbacks[index] = handle == 0
                || heap.validate(handle).is_err()
                || !self.callbacks.contains_key(&handle);
        }
        let objects = missing_strings
            + usize::from(metatable == 0)
            + missing_callbacks.iter().filter(|&&missing| missing).count();
        if objects > heap.limits.objects.saturating_sub(heap.objects.len())
            || objects > (u32::MAX - heap.next_object) as usize
        {
            return Err(RuntimeError::ObjectLimit);
        }
        if string_bytes > heap.limits.string_bytes.saturating_sub(heap.string_bytes) {
            return Err(RuntimeError::StringLimit);
        }
        if entries > heap.limits.table_entries.saturating_sub(heap.table_entries) {
            return Err(RuntimeError::TableEntryLimit);
        }
        // All fallible admission checks are complete before publication.
        let metatable = if metatable == 0 {
            self.runtime.heap.new_table()?
        } else {
            metatable
        };
        for (index, name) in NAMES.iter().enumerate() {
            let key = self.runtime.heap.intern(name)?;
            if missing_callbacks[index] {
                self.string_arithmetic_callbacks[index] = self.register_native(callbacks[index])?;
            }
            self.runtime
                .heap
                .raw_set(metatable, key, self.string_arithmetic_callbacks[index])?;
        }
        self.runtime.heap.base_metatables[3] = metatable;
        Ok(metatable)
    }
}
