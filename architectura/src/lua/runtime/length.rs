//! Length services for logical strings/tables and ordinary metamethod calls.
use super::*;
use crate::reference::{BitVector, EnvironmentError, FloatingPointRequest, ReferenceEnvironment};
use architectura_core::RoundMode;
use flua::Version;

/// Target-specific raw table border. The callback receives the logical heap
/// and table handle and must return a border of that table. Captured state can
/// retain native array/hash allocation history outside the logical heap.
pub type TableBorderFunction = dyn FnMut(&LuaHeap, u128) -> Result<u64, EnvironmentError> + Send;

impl LuaHeap {
    /// Raw table length: the first nonnegative border of the logical table.
    /// This ignores metatables and native array/hash allocation history.
    pub fn raw_len(&self, table: u128) -> Result<u64, RuntimeError> {
        self.validate(table)?;
        if table >> 64 != 5 {
            return Err(RuntimeError::TypeError);
        }
        let Object::Table(data) = &self.objects[&self.index(table)?] else {
            unreachable!()
        };
        let mut border = 0u64;
        for (key, _) in data.entries.range(Key::Integer(1)..=Key::Integer(i64::MAX)) {
            let Key::Integer(n) = *key else {
                unreachable!()
            };
            if n as u64 != border + 1 {
                break;
            }
            border = n as u64;
        }
        Ok(border)
    }
}
impl<E: ReferenceEnvironment> RuntimeEnvironment<'_, '_, E> {
    pub(super) fn length(&mut self, source: u128) -> Result<u128, EnvironmentError> {
        self.runtime
            .heap
            .validate(source)
            .map_err(|e| self.object_error(e))?;
        let v = self.runtime.module.header().version;
        let tag = source >> 64;
        let n = if tag == 4 {
            // Strings always bypass __len, and length counts bytes including NUL.
            self.runtime
                .heap
                .string(source)
                .map(|s| s.len() as u64)
                .map_err(|e| self.object_error(e))?
        } else {
            let raw_table =
                tag == 5 && (v == Version::Lua51 || (v.is_luajit() && !self.luajit_len52));
            let mut method = if raw_table {
                0
            } else {
                self.metamethod_for(source, b"__len")?
            };
            // 5.1 uses its binary-method helper with nil as operand two, so an
            // absent method can fall back to the nil type's metatable.
            if method == 0 && v == Version::Lua51 && tag != 5 {
                method = self
                    .runtime
                    .heap
                    .metamethod(0, b"__len")
                    .map_err(|e| self.object_error(e))?;
            }
            if method != 0 {
                // 5.1/default LuaJIT pass nil; PUC 5.2+ and LuaJIT's 5.2
                // compatibility build duplicate the operand instead.
                let second = if v == Version::Lua51 || (v.is_luajit() && !self.luajit_len52) {
                    0
                } else {
                    source
                };
                return self
                    .call_metamethod(method, &[source, second])
                    .map(|values| values.first().copied().unwrap_or(0));
            }
            if tag != 5 {
                return Err(self.vm_type_error(
                    RuntimeError::LengthError,
                    source,
                    b"get length of",
                    super::vm_errors::ValueOrigin::Operand(0),
                ));
            }
            if let Some(border) = self.table_border.as_mut() {
                border(&self.runtime.heap, source)?
            } else {
                self.runtime
                    .heap
                    .raw_len(source)
                    .map_err(|e| self.object_error(e))?
            }
        };
        self.box_length(n)
    }

    pub(super) fn raw_length(&mut self, source: u128) -> Result<u128, EnvironmentError> {
        self.runtime
            .heap
            .validate(source)
            .map_err(|error| self.object_error(error))?;
        let n = match source >> 64 {
            4 => self
                .runtime
                .heap
                .string(source)
                .map(|s| s.len() as u64)
                .map_err(|error| self.object_error(error))?,
            5 => {
                if let Some(border) = self.table_border.as_mut() {
                    border(&self.runtime.heap, source)?
                } else {
                    self.runtime
                        .heap
                        .raw_len(source)
                        .map_err(|error| self.object_error(error))?
                }
            }
            _ => return Err(self.object_error(RuntimeError::TypeError)),
        };
        self.box_length(n)
    }

    pub(super) fn box_length(&mut self, n: u64) -> Result<u128, EnvironmentError> {
        let v = self.runtime.module.header().version;
        let header = self.runtime.module.header();
        let integer_width = if v.is_luajit() && self.luajit_dualnum {
            // LJ_DUALNUM's raw BC_LEN paths box the byte count or table
            // border as a signed-32 integer. Metamethod results return above.
            Some(4)
        } else if matches!(v, Version::Lua53 | Version::Lua54) {
            Some(header.integer_size)
        } else if header.integral_numbers {
            Some(header.number_size)
        } else {
            None
        };
        if let Some(width) = integer_width {
            let signed = match width {
                4 => i64::from(i32::try_from(n).map_err(|_| {
                    EnvironmentError::unsupported(
                        "Lua length",
                        "length exceeds target signed 32-bit number",
                    )
                })?),
                8 => i64::try_from(n).map_err(|_| {
                    EnvironmentError::unsupported(
                        "Lua length",
                        "length exceeds target signed 64-bit number",
                    )
                })?,
                _ => {
                    return Err(EnvironmentError::unsupported(
                        "Lua length",
                        "unsupported target integer width",
                    ));
                }
            };
            return Ok(crate::lua::INTEGER_TAG | u128::from(signed as u64));
        }
        if matches!(v, Version::Lua51 | Version::Lua52) && header.number_size == 4 {
            let narrow = self.inner.evaluate_fp(&FloatingPointRequest::FromInteger {
                value: BitVector::from_u64(n, 64).unwrap(),
                to_bits: 32,
                signed: false,
                round: RoundMode::Nearest,
            })?;
            if narrow.bits() != 32 {
                return Err(EnvironmentError::failure(
                    "Lua length",
                    "binary32 conversion returned the wrong width",
                ));
            }
            let wide = self.inner.evaluate_fp(&FloatingPointRequest::Convert {
                value: narrow,
                from_bits: 32,
                to_bits: 64,
                round: RoundMode::Nearest,
            })?;
            if wide.bits() != 64 {
                return Err(EnvironmentError::failure(
                    "Lua length",
                    "binary64 conversion returned the wrong width",
                ));
            }
            return Ok(crate::lua::FLOAT_TAG | u128::from(wide.low_u64()));
        }
        let number = self.unsigned_integer_to_float(n, "Lua length")?;
        Ok(crate::lua::FLOAT_TAG | u128::from(number.to_bits()))
    }
}
