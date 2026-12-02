//! LuaJIT fast-function argument assertions (ISTYPE and ISNUM).
use super::*;
use crate::reference::{BitVector, EnvironmentError, ReferenceEnvironment};
use flua::Code;

impl<E: ReferenceEnvironment> RuntimeEnvironment<'_, '_, E> {
    pub(super) fn type_check(
        &mut self,
        args: &[BitVector],
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        if args.len() != 6 || args.iter().any(|arg| arg.bits() != 64) {
            return Err(EnvironmentError::failure(
                "LuaJIT type assertion",
                "generic instruction service contract has the wrong shape",
            ));
        }
        let version = self.runtime.module.header().version;
        let prototype = usize::try_from(args[2].low_u64())
            .map_err(|_| self.object_error(RuntimeError::InvalidActivation))?;
        let source = args[3].low_u64();
        let encoded = u32::try_from(args[4].low_u64())
            .map_err(|_| self.object_error(RuntimeError::InvalidActivation))?;
        let raw = flua::decode_word(version, encoded, source);
        let code = raw.code();
        if !matches!(code, Code::LjIstype | Code::LjIsnum)
            || args[1].low_u64() != u64::from(crate::lua::mode_for_version(version).0)
            || args[5].low_u64() != 0
        {
            return Err(self.object_error(RuntimeError::InvalidActivation));
        }
        let p = self
            .runtime
            .module
            .prototypes()
            .get(prototype)
            .ok_or_else(|| self.object_error(RuntimeError::InvalidActivation))?;
        let index = source
            .checked_sub(p.code_offset() as u64)
            .filter(|offset| offset % 4 == 0)
            .and_then(|offset| usize::try_from(offset / 4).ok())
            .ok_or_else(|| self.object_error(RuntimeError::InvalidActivation))?;
        if p.instructions()
            .get(index)
            .is_none_or(|i| i.word() != encoded)
        {
            return Err(self.object_error(RuntimeError::InvalidActivation));
        }
        let register = raw.a().unwrap();
        let address = args[0]
            .low_u64()
            .checked_add(u64::from(register) * 16)
            .ok_or_else(|| self.object_error(RuntimeError::AddressOverflow))?;
        let original = self.read_slot(address)?;
        let tag = original >> 64;
        let expected = raw.d().unwrap();
        let accepted = match expected {
            1 => tag == 0,
            2 => original == FALSE_VALUE,
            3 => original == TRUE_VALUE,
            5 => tag == 4,
            7 => tag == 10,
            9 => matches!(tag, 6 | 7),
            11 => tag == 8,
            12 => tag == 5,
            14 if self.luajit_dualnum => tag == 2,
            15 => tag == 3,
            4 | 6 | 8 | 10 | 13 => false,
            _ => return Err(self.object_error(RuntimeError::InvalidActivation)),
        };
        if !accepted {
            let converted = match expected {
                5 if matches!(tag, 2 | 3) => {
                    let bytes = self.format_number(original)?;
                    Some(
                        self.runtime
                            .heap
                            .intern(&bytes)
                            .map_err(|e| self.object_error(e))?,
                    )
                }
                14 if self.luajit_dualnum => {
                    let number = self.coerce_number(original, false)?;
                    match number {
                        Some(value) if value >> 64 == 2 => Some(value),
                        Some(value) if value >> 64 == 3 => {
                            let n = f64::from_bits(value as u64);
                            let result = self.jit_int32_from_float(n)?;
                            Some(crate::lua::INTEGER_TAG | u128::from(result as i64 as u64))
                        }
                        _ => None,
                    }
                }
                15 => match self.coerce_number(original, false)? {
                    Some(value) if value >> 64 == 2 => {
                        let n = i32::try_from(value as u64 as i64).map_err(|_| {
                            EnvironmentError::unsupported(
                                "LuaJIT numeric assertion",
                                "integer tag is outside signed 32-bit range",
                            )
                        })?;
                        let number =
                            self.integer_to_float(i64::from(n), 64, "LuaJIT numeric assertion")?;
                        Some(crate::lua::FLOAT_TAG | u128::from(number.to_bits()))
                    }
                    other => other,
                },
                _ => None,
            };
            if let Some(value) = converted {
                self.write_slot(address, value)?;
            } else {
                let expected_name = match expected {
                    1 => b"nil".as_slice(),
                    2 | 3 => b"boolean",
                    5 => b"string",
                    7 => b"thread",
                    9 => b"function",
                    11 => b"cdata",
                    12 => b"table",
                    14 | 15 => b"number",
                    _ => b"value",
                };
                let actual = self.vm_type_name(original);
                let message = [
                    format!("bad argument #{} to '?' (", register + 1).as_bytes(),
                    expected_name,
                    b" expected, got ",
                    &actual,
                    b")",
                ]
                .concat();
                return Err(self.vm_fail(RuntimeError::TypeError, &message));
            }
        }
        Ok(vec![BitVector::from_u64(0, 1).unwrap()])
    }
}
