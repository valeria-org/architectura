//! Metatable state and indexing services; no bytecode decoding occurs here.
use super::*;
use crate::reference::{EnvironmentError, ReferenceEnvironment};

/// Target LuaJIT FFI indexing. `value` is None for a read and Some for a
/// write; the result is Some for a read and None for a write. Predefined
/// complex fields run first. The binding owns other ctype layout, pointer
/// access, metatype dispatch and any resulting fault. Without this binding,
/// a resolved `__index` or `__newindex` can still handle the operation.
pub type CdataIndexFunction<E> = for<'m, 'data> fn(
    &mut RuntimeEnvironment<'m, 'data, E>,
    u128,
    u128,
    Option<u128>,
) -> Result<Option<u128>, EnvironmentError>;

/// Resolve a LuaJIT ctype metamethod by name. Return nil (zero) when absent.
/// The target owns ctype registration and metatype lookup; the runtime checks
/// the returned handle and uses the ordinary call or index pipeline.
pub type CdataMetamethodFunction<E> = for<'m, 'data> fn(
    &mut RuntimeEnvironment<'m, 'data, E>,
    u128,
    &[u8],
) -> Result<u128, EnvironmentError>;

impl<E: ReferenceEnvironment> RuntimeEnvironment<'_, '_, E> {
    pub(super) fn metamethod_for(
        &mut self,
        value: u128,
        name: &[u8],
    ) -> Result<u128, EnvironmentError> {
        if value >> 64 == 8 && self.runtime.module.header().version.is_luajit() {
            let lookup = self.cdata_metamethod.ok_or_else(|| {
                EnvironmentError::unsupported(
                    "LuaJIT FFI metatype",
                    "cdata metamethod lookup requires a target FFI binding",
                )
            })?;
            let method = lookup(self, value, name)?;
            self.runtime
                .heap
                .validate(method)
                .map_err(|error| self.object_error(error))?;
            Ok(method)
        } else {
            self.runtime
                .heap
                .metamethod(value, name)
                .map_err(|error| self.object_error(error))
        }
    }
}

fn base_type(value: u128) -> usize {
    match value >> 64 {
        0 => 0,
        1 => 1,
        2 | 3 => 2,
        4 => 3,
        6 | 7 => 4,
        10 => 5,
        _ => unreachable!("validated non-table value"),
    }
}
impl LuaHeap {
    /// Actual metatable, or nil. This privileged host API ignores __metatable.
    /// Tables have individual metatables; other supported types share a base
    /// metatable (including both numeric tags and both function tags).
    pub fn metatable(&self, value: u128) -> Result<u128, RuntimeError> {
        self.validate(value)?;
        if value >> 64 == 8 {
            return Err(RuntimeError::UnsupportedConstant);
        }
        if value >> 64 == 5 {
            Ok(self
                .table_metatables
                .get(&self.index(value)?)
                .copied()
                .unwrap_or(0))
        } else {
            Ok(self.base_metatables[base_type(value)])
        }
    }
    /// Privileged equivalent of the C/debug metatable setter. `metatable` must
    /// be nil or a table from this heap. No object or string is allocated.
    /// Runtime heaps register table finalizers for PUC 5.2-5.4 when the new
    /// metatable already has a non-nil raw __gc field. Standalone LuaHeap::new
    /// uses the 5.1 policy (no table finalization). Guest protection is separate. The
    /// explicit collector reads weak modes from the metatable's raw __mode field.
    pub fn set_metatable(&mut self, value: u128, metatable: u128) -> Result<(), RuntimeError> {
        self.validate(value)?;
        if value >> 64 == 8 {
            return Err(RuntimeError::UnsupportedConstant);
        }
        self.validate(metatable)?;
        if metatable != 0 && metatable >> 64 != 5 {
            return Err(RuntimeError::TypeError);
        }
        if value >> 64 == 5 {
            let index = self.index(value)?;
            let finalizable = match self.finalizer_version {
                flua::Version::Lua52 | flua::Version::Lua53 => true,
                flua::Version::Lua54 => !self.finalizer_shutdown,
                _ => false,
            };
            let register = finalizable
                && !self.finalizers.contains_key(&index)
                && !self.finalized_52.contains(&index)
                && metatable != 0
                && self.strings.get(b"__gc".as_slice()).is_some_and(|&key| {
                    self.raw_get(metatable, key).is_ok_and(|method| method != 0)
                });
            if register {
                self.next_finalizer = self
                    .next_finalizer
                    .checked_add(1)
                    .ok_or(RuntimeError::ObjectLimit)?;
                self.finalizers.insert(index, self.next_finalizer);
            }
            if metatable == 0 {
                self.table_metatables.remove(&index);
            } else {
                self.table_metatables.insert(index, metatable);
            }
        } else {
            self.base_metatables[base_type(value)] = metatable;
        }
        Ok(())
    }
    pub(super) fn metamethod(&self, value: u128, name: &[u8]) -> Result<u128, RuntimeError> {
        let mt = self.metatable(value)?;
        if mt == 0 {
            return Ok(0);
        }
        match self.strings.get(name) {
            Some(&key) => self.raw_get(mt, key),
            None => Ok(0),
        }
    }
}

impl<E: ReferenceEnvironment> RuntimeEnvironment<'_, '_, E> {
    /// LuaJIT's predefined complex fields take precedence over ctype hooks.
    /// Numeric indices select a component after conversion to ptrdiff_t and
    /// masking with one. The built-in numeric conversion follows the x64 FFI
    /// profile; other targets can provide its conversion binding.
    fn complex_component(&mut self, key: u128) -> Result<Option<usize>, EnvironmentError> {
        let component = match key >> 64 {
            2 | 3 => self
                .ffi_integer(key, false)?
                .map(|index| (index as usize) & 1),
            4 => {
                let text = match self.runtime.heap.string(key) {
                    Ok(text) => text,
                    Err(error) => return Err(self.object_error(error)),
                };
                match text {
                    text if text == b"re" => Some(0),
                    text if text == b"im" => Some(1),
                    _ => None,
                }
            }
            8 => match self
                .runtime
                .heap
                .cdata(key)
                .map_err(|e| self.object_error(e))?
            {
                CdataValue::Int64(value) => Some((value as usize) & 1),
                CdataValue::Uint64(value) => Some((value as usize) & 1),
                _ => None,
            },
            _ => None,
        };
        Ok(component)
    }
    fn index_limit(&self) -> (usize, bool) {
        match self.runtime.module.header().version {
            flua::Version::Lua53 | flua::Version::Lua54 => (2000, true),
            _ => (100, false),
        }
    }
    fn method(&mut self, value: u128, name: &[u8]) -> Result<u128, EnvironmentError> {
        self.runtime
            .heap
            .metamethod(value, name)
            .map_err(|e| self.object_error(e))
    }
    pub(super) fn call_metamethod(
        &mut self,
        method: u128,
        arguments: &[u128],
    ) -> Result<Vec<u128>, EnvironmentError> {
        if let Some(result) = self.metamethod_capture {
            debug_assert!(self.deferred_metamethod.is_none());
            self.deferred_metamethod = Some(super::environment::DeferredMetamethod {
                callable: method,
                arguments: arguments.to_vec(),
                result,
            });
            return Err(EnvironmentError::architectural_fault(
                super::environment::LUA_METAMETHOD_PENDING,
            ));
        }
        if self.runtime.driver.is_none() {
            return Err(EnvironmentError::unsupported(
                "Lua metamethod call",
                "an active run is required",
            ));
        }
        self.invoke(method, arguments, 0)
    }
    pub(super) fn indexed_get(
        &mut self,
        mut object: u128,
        key: u128,
    ) -> Result<u128, EnvironmentError> {
        self.runtime
            .heap
            .validate(key)
            .map_err(|e| self.object_error(e))?;
        let (limit, fast_after_redirect) = self.index_limit();
        for redirects in 0..=limit {
            if !fast_after_redirect && redirects == limit {
                break;
            }
            self.runtime
                .heap
                .validate(object)
                .map_err(|e| self.object_error(e))?;
            if object >> 64 == 8 {
                if let CdataValue::Complex64 { real, imag } = self
                    .runtime
                    .heap
                    .cdata(object)
                    .map_err(|e| self.object_error(e))?
                    && let Some(index) = self.complex_component(key)?
                {
                    return Ok(
                        crate::lua::FLOAT_TAG | u128::from(if index == 0 { real } else { imag })
                    );
                }
                if let Some(binding) = self.cdata_index {
                    let result = binding(self, object, key, None)?;
                    let value = result.ok_or_else(|| {
                        EnvironmentError::failure(
                            "LuaJIT FFI indexing",
                            "target binding omitted an indexed read result",
                        )
                    })?;
                    self.runtime
                        .heap
                        .validate(value)
                        .map_err(|e| self.object_error(e))?;
                    return Ok(value);
                }
                if self.cdata_metamethod.is_some() {
                    if redirects == limit {
                        break;
                    }
                    let method = self.metamethod_for(object, b"__index")?;
                    if matches!(method >> 64, 6 | 7) {
                        return self
                            .call_metamethod(method, &[object, key])
                            .map(|r| r.first().copied().unwrap_or(0));
                    }
                    if method != 0 {
                        object = method;
                        continue;
                    }
                }
                return Err(EnvironmentError::unsupported(
                    "LuaJIT FFI indexing",
                    "cdata indexing requires a target FFI binding",
                ));
            }
            let table = object >> 64 == 5;
            if table {
                let result = self
                    .runtime
                    .heap
                    .raw_get(object, key)
                    .map_err(|e| self.object_error(e))?;
                if result != 0 {
                    return Ok(result);
                }
            }
            // 5.3/5.4 perform one final fast table hit after the last redirect,
            // but do not inspect another metamethod at that point.
            if redirects == limit {
                break;
            }
            let method = self.method(object, b"__index")?;
            if method == 0 {
                return if table {
                    Ok(0)
                } else {
                    Err(self.vm_type_error(
                        RuntimeError::TypeError,
                        object,
                        b"index",
                        if redirects == 0 {
                            super::vm_errors::ValueOrigin::Operand(0)
                        } else {
                            super::vm_errors::ValueOrigin::Unknown
                        },
                    ))
                };
            }
            if matches!(method >> 64, 6 | 7) {
                return self
                    .call_metamethod(method, &[object, key])
                    .map(|r| r.first().copied().unwrap_or(0));
            }
            object = method;
        }
        Err(self.vm_index_loop(false))
    }
    pub(super) fn indexed_set(
        &mut self,
        mut object: u128,
        key: u128,
        value: u128,
    ) -> Result<(), EnvironmentError> {
        self.runtime
            .heap
            .validate(key)
            .and_then(|()| self.runtime.heap.validate(value))
            .map_err(|e| self.object_error(e))?;
        let (limit, fast_after_redirect) = self.index_limit();
        for redirects in 0..=limit {
            if !fast_after_redirect && redirects == limit {
                break;
            }
            self.runtime
                .heap
                .validate(object)
                .map_err(|e| self.object_error(e))?;
            if object >> 64 == 8 {
                if matches!(
                    self.runtime
                        .heap
                        .cdata(object)
                        .map_err(|e| self.object_error(e))?,
                    CdataValue::Complex64 { .. }
                ) && self.complex_component(key)?.is_some()
                {
                    return Err(self.object_error(RuntimeError::TypeError));
                }
                if let Some(binding) = self.cdata_index {
                    if binding(self, object, key, Some(value))?.is_some() {
                        return Err(EnvironmentError::failure(
                            "LuaJIT FFI indexing",
                            "target binding returned a value for an indexed write",
                        ));
                    }
                    return Ok(());
                }
                if self.cdata_metamethod.is_some() {
                    if redirects == limit {
                        break;
                    }
                    let method = self.metamethod_for(object, b"__newindex")?;
                    if matches!(method >> 64, 6 | 7) {
                        self.call_metamethod(method, &[object, key, value])?;
                        return Ok(());
                    }
                    if method != 0 {
                        object = method;
                        continue;
                    }
                }
                return Err(EnvironmentError::unsupported(
                    "LuaJIT FFI indexing",
                    "cdata indexing requires a target FFI binding",
                ));
            }
            let table = object >> 64 == 5;
            if table {
                // 5.1 calls luaH_set before looking for __newindex. Later VMs
                // postpone nil/NaN key rejection until an actual raw insertion.
                if self.runtime.module.header().version == flua::Version::Lua51
                    && self
                        .runtime
                        .heap
                        .key(key)
                        .map_err(|e| self.object_error(e))?
                        .is_none()
                {
                    return Err(self.vm_key_error(RuntimeError::InvalidKey, key));
                }
                if self
                    .runtime
                    .heap
                    .raw_get(object, key)
                    .map_err(|e| self.object_error(e))?
                    != 0
                {
                    return self
                        .runtime
                        .heap
                        .raw_set(object, key, value)
                        .map_err(|e| self.vm_key_error(e, key));
                }
            }
            if redirects == limit {
                break;
            }
            let method = self.method(object, b"__newindex")?;
            if method == 0 {
                return if table {
                    self.runtime
                        .heap
                        .raw_set(object, key, value)
                        .map_err(|e| self.vm_key_error(e, key))
                } else {
                    Err(self.vm_type_error(
                        RuntimeError::TypeError,
                        object,
                        b"index",
                        if redirects == 0 {
                            super::vm_errors::ValueOrigin::Operand(0)
                        } else {
                            super::vm_errors::ValueOrigin::Unknown
                        },
                    ))
                };
            }
            if matches!(method >> 64, 6 | 7) {
                self.call_metamethod(method, &[object, key, value])?;
                return Ok(());
            }
            object = method;
        }
        Err(self.vm_index_loop(true))
    }
}
