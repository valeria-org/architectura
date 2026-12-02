//! Conversion/library portion of numerical loop preparation. All loop arithmetic,
//! rounding, clipping and branch decisions execute the existing ASEM programs.
use super::*;
use crate::lua::loops::LoopRoute as L;
use crate::reference::{
    BitVector, EnvironmentError, FloatingPointEnvironment, FloatingPointRequest,
    ReferenceEnvironment,
};
use architectura_core::{FpCmp, RoundMode};
use flua::Version;

/// Target LuaJIT dual-number `lj_num2int_check` for `FORI`'s mixed-control
/// slow path. The binding is called for every float, including failed probes.
pub type JitForIntegerCheckWithFp =
    fn(&mut dyn FloatingPointEnvironment, f64) -> Result<Option<i32>, EnvironmentError>;

/// x64 `lj_vm_num2int_check`: CVTTSD2SI, CVTSI2SD, then UCOMISD. The target
/// FP environment owns status and trap policy for each operation. A failed
/// conversion feeds the x64 indefinite int32 into the second operation.
pub fn x64_jit_for_integer_check_with_fp(
    fp: &mut dyn FloatingPointEnvironment,
    number: f64,
) -> Result<Option<i32>, EnvironmentError> {
    let (converted, _) = fp.evaluate_fp_with_status(&FloatingPointRequest::ToInteger {
        value: BitVector::from_u64(number.to_bits(), 64).unwrap(),
        to_bits: 32,
        signed: true,
        round: RoundMode::Zero,
    })?;
    if converted.bits() != 32 {
        return Err(EnvironmentError::failure(
            "LuaJIT numeric for loop",
            "FP binding returned the wrong integer width",
        ));
    }
    let valid = number.is_finite() && number >= f64::from(i32::MIN) && number < 2147483648.0;
    let integer = if valid {
        let expected = number.trunc() as i32;
        if converted.low_u64() as u32 != expected as u32 {
            return Err(EnvironmentError::failure(
                "LuaJIT numeric for loop",
                "FP binding disagrees with x64 signed truncation",
            ));
        }
        expected
    } else {
        i32::MIN
    };
    let (roundtrip, _) = fp.evaluate_fp_with_status(&FloatingPointRequest::FromInteger {
        value: BitVector::from_u64(integer as u32 as u64, 32).unwrap(),
        to_bits: 64,
        signed: true,
        round: RoundMode::Nearest,
    })?;
    if roundtrip.bits() != 64 || roundtrip.low_u64() != f64::from(integer).to_bits() {
        return Err(EnvironmentError::failure(
            "LuaJIT numeric for loop",
            "FP binding disagrees with x64 integer roundtrip",
        ));
    }
    let (equal, _) = fp.evaluate_fp_with_status(&FloatingPointRequest::Compare {
        predicate: FpCmp::Oeq,
        left: roundtrip,
        right: BitVector::from_u64(number.to_bits(), 64).unwrap(),
        bits: 64,
    })?;
    if equal.bits() != 1 || equal.low_u64() != u64::from(f64::from(integer) == number) {
        return Err(EnvironmentError::failure(
            "LuaJIT numeric for loop",
            "FP binding disagrees with x64 exact-integer comparison",
        ));
    }
    Ok((equal.low_u64() != 0).then_some(integer))
}

impl<E: ReferenceEnvironment> RuntimeEnvironment<'_, '_, E> {
    fn for_number(&mut self, value: u128, parameter: usize) -> Result<u128, EnvironmentError> {
        self.coerce_number(value, true)?
            .ok_or_else(|| self.vm_for_error(parameter, value))
    }
    fn for_limit(&mut self, values: [u128; 4]) -> Result<Option<(u128, bool)>, EnvironmentError> {
        let narrow = self.runtime.module.header().integer_size == 4;
        let original = values[1];
        if let Some(number) = self.coerce_number(original, false)? {
            if number >> 64 == 2 {
                return Ok(Some((number, false)));
            }
            let mut converted = values;
            converted[1] = number;
            let (range, _) = self.loop_values(
                if narrow {
                    L::LimitRangeNarrow
                } else {
                    L::LimitRange
                },
                converted,
                None,
                false,
            )?;
            if range[0] != 0 {
                return Ok(Some((range[1], false)));
            }
        }
        // luaV_tointeger failed. forlimit retries tonumber on the original
        // value before deciding how to clip an out-of-range float.
        if let Some(number) = self.coerce_number(original, true)? {
            let mut converted = values;
            converted[1] = number;
            let (clipped, _) = self.loop_values(L::LimitClip, converted, None, false)?;
            return Ok(Some((clipped[1], clipped[3] != 0)));
        }
        Ok(None)
    }
    pub(super) fn coerce_loop(&mut self, address: u64) -> Result<bool, EnvironmentError> {
        address
            .checked_add(48)
            .ok_or_else(|| self.object_error(RuntimeError::AddressOverflow))?;
        let v = self.runtime.module.header().version;
        let narrow_float = self.runtime.module.header().number_size == 4
            && !self.runtime.module.header().integral_numbers
            && matches!(
                v,
                Version::Lua51 | Version::Lua52 | Version::Lua53 | Version::Lua54
            );
        let narrow_integer = matches!(v, Version::Lua53 | Version::Lua54)
            && self.runtime.module.header().integer_size == 4
            && matches!(self.runtime.module.header().number_size, 4 | 8)
            && !self.runtime.module.header().integral_numbers;
        let integral_width = (self.runtime.module.header().integral_numbers
            && matches!(v, Version::Lua51 | Version::Lua52))
        .then_some(self.runtime.module.header().number_size);
        if !crate::lua::scalar::wide_numbers(Some(self.runtime.module), v)
            && !narrow_float
            && !narrow_integer
            && integral_width.is_none()
        {
            return Err(EnvironmentError::unsupported(
                "Lua loop coercion",
                "nonstandard number layout",
            ));
        }
        let mut values = [
            self.read_slot(address)?,
            self.read_slot(address + 16)?,
            self.read_slot(address + 32)?,
            0,
        ];
        if let Some(width) = integral_width {
            // PUC 5.1/5.2 tonumber writes each converted control slot before
            // checking the next one; the target binding owns numeric syntax.
            for (index, value) in values.iter_mut().enumerate().take(3) {
                let original = *value;
                let number = self
                    .integral_operand(original, width)?
                    .ok_or_else(|| self.vm_for_error(index, original))?;
                if original >> 64 == 4 {
                    *value = crate::lua::INTEGER_TAG | u128::from(number as u64);
                    self.write_slot(address + index as u64 * 16, *value)?;
                }
            }
            return self
                .loop_values(
                    if width == 4 {
                        L::IntegralPrep32
                    } else {
                        L::IntegralPrep64
                    },
                    values,
                    Some(address),
                    false,
                )
                .map(|(_, target)| target);
        }
        if matches!(v, Version::Lua53 | Version::Lua54) {
            if values[0] >> 64 == 2 && values[2] >> 64 == 2 {
                if v == Version::Lua54 {
                    self.loop_values(L::IntCoerceStart54, values, Some(address), false)?;
                }
                if let Some((limit, stop)) = self.for_limit(values)? {
                    values[1] = limit;
                    return self
                        .loop_values(
                            match (v, narrow_integer) {
                                (Version::Lua54, true) => L::IntCoercePrep54Narrow,
                                (Version::Lua54, false) => L::IntCoercePrep54,
                                (_, true) => L::IntCoercePrep53Narrow,
                                (_, false) => L::IntCoercePrep53,
                            },
                            values,
                            Some(address),
                            stop,
                        )
                        .map(|(_, target)| target);
                }
                if v == Version::Lua54 {
                    return Err(self.vm_for_error(1, values[1]));
                }
            }
            // Modern float loops convert in limit, step, initial order. 5.3
            // commits limit and step immediately; 5.4 stages all values.
            for index in [1, 2, 0] {
                values[index] = if narrow_float {
                    let original = values[index];
                    let number = self
                        .coerce_number(original, false)?
                        .ok_or_else(|| self.vm_for_error(index, original))?;
                    let route = if number >> 64 == 2 {
                        L::NarrowIntegerCoerceValue
                    } else {
                        L::NarrowCoerceValue
                    };
                    self.loop_values(route, [number, 0, 0, 0], None, false)?.0[0]
                } else {
                    self.for_number(values[index], index)?
                };
                if v == Version::Lua53 && index != 0 {
                    self.write_slot(address + index as u64 * 16, values[index])?;
                }
            }
            return self
                .loop_values(
                    match (v, narrow_float) {
                        (Version::Lua54, true) => L::FloatPrep54Narrow,
                        (Version::Lua54, false) => L::FloatPrep54,
                        (_, true) => L::LegacyPrep32,
                        (_, false) => L::LegacyPrep,
                    },
                    values,
                    Some(address),
                    false,
                )
                .map(|(_, target)| target);
        }
        if v.is_luajit() && self.luajit_dualnum {
            // lj_meta_for parses initial/limit/step in order, then narrows
            // every exact signed-32 value or widens the integer tags if any
            // value cannot use the integer loop.
            for (index, value) in values.iter_mut().enumerate().take(3) {
                let original = *value;
                *value = self
                    .coerce_number(original, false)?
                    .ok_or_else(|| self.vm_for_error(index, original))?;
                if original != *value {
                    self.write_slot(address + index as u64 * 16, *value)?;
                }
            }
            let mut exact = [None; 3];
            for (index, entry) in exact.iter_mut().enumerate() {
                let value = values[index];
                if value >> 64 == 2 {
                    *entry = i32::try_from(value as u64 as i64).ok();
                } else {
                    let number = f64::from_bits(value as u64);
                    if let Some(check) = self.luajit_for_integer_check_with_fp {
                        let checked = check(&mut self.inner, number)?;
                        let expected = (number.is_finite()
                            && number.trunc() == number
                            && number >= f64::from(i32::MIN)
                            && number < 2147483648.0)
                            .then_some(number as i32);
                        if checked != expected {
                            return Err(EnvironmentError::failure(
                                "LuaJIT numeric for loop",
                                "target check disagrees with exact signed-32 conversion",
                            ));
                        }
                        *entry = checked;
                        continue;
                    }
                    if number.is_finite()
                        && number.trunc() == number
                        && number >= f64::from(i32::MIN)
                        && number < 2147483648.0
                    {
                        let expected = number as i32;
                        let request = FloatingPointRequest::ToInteger {
                            value: BitVector::from_u64(number.to_bits(), 64).unwrap(),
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
                                *entry = Some(expected);
                                continue;
                            }
                            Err(error) => return Err(error),
                        };
                        if result.bits() != 32 || result.low_u64() as u32 != expected as u32 {
                            return Err(EnvironmentError::failure(
                                "LuaJIT numeric for loop",
                                "FP binding disagrees with exact signed-32 conversion",
                            ));
                        }
                        *entry = Some(expected);
                    }
                }
            }
            let integer_loop = exact.iter().all(Option::is_some);
            if integer_loop {
                for (index, value) in values.iter_mut().enumerate().take(3) {
                    *value =
                        crate::lua::INTEGER_TAG | u128::from(exact[index].unwrap() as i64 as u64);
                    self.write_slot(address + index as u64 * 16, *value)?;
                }
            } else {
                for (index, value) in values.iter_mut().enumerate().take(3) {
                    if *value >> 64 == 2 {
                        let number = self.integer_to_float(
                            *value as u64 as i64,
                            64,
                            "LuaJIT numeric for loop",
                        )?;
                        *value = crate::lua::FLOAT_TAG | u128::from(number.to_bits());
                        self.write_slot(address + index as u64 * 16, *value)?;
                    }
                }
            }
            return self
                .loop_values(
                    if integer_loop {
                        L::JitIntPrep
                    } else {
                        L::JitPrep
                    },
                    values,
                    Some(address),
                    false,
                )
                .map(|(_, target)| target);
        }
        // 5.1/5.2 and single-number JIT commit each string conversion before
        // testing the next source. Existing float slots are not rewritten.
        for (index, value) in values.iter_mut().enumerate().take(3) {
            let original = *value;
            *value = self.for_number(original, index)?;
            if original >> 64 != 3 {
                let slot = address + index as u64 * 16;
                if narrow_float {
                    if *value >> 64 != 3 {
                        return Err(EnvironmentError::failure(
                            "Lua loop coercion",
                            "single-number parser must return a float",
                        ));
                    }
                    let (converted, _) = self.loop_values(
                        L::NarrowCoerceValue,
                        [*value, 0, 0, 0],
                        Some(slot),
                        false,
                    )?;
                    *value = converted[0];
                } else {
                    self.write_slot(slot, *value)?;
                }
            }
        }
        self.loop_values(
            if v.is_luajit() {
                L::JitPrep
            } else if narrow_float {
                L::LegacyPrep32
            } else {
                L::LegacyPrep
            },
            values,
            Some(address),
            false,
        )
        .map(|(_, target)| target)
    }
}
