//! Arithmetic method selection after numeric dispatch/coercion eligibility.
use super::*;
use crate::reference::{BitVector, EnvironmentError, FloatingPointRequest, ReferenceEnvironment};
use architectura_core::{FpOp, RoundMode};

const METHODS: [&[u8]; 14] = [
    b"__add", b"__sub", b"__mul", b"__mod", b"__pow", b"__div", b"__idiv", b"__band", b"__bor",
    b"__bxor", b"__shl", b"__shr", b"__unm", b"__bnot",
];
impl<E: ReferenceEnvironment> RuntimeEnvironment<'_, '_, E> {
    pub(super) fn integral_operand(
        &mut self,
        value: u128,
        width: u8,
    ) -> Result<Option<i64>, EnvironmentError> {
        let number = match value >> 64 {
            2 => Some(value as u64 as i64),
            4 => {
                let parser = self.integral_string_number.ok_or_else(|| {
                    EnvironmentError::unsupported(
                        "Lua integral numeric text",
                        "target lua_str2number binding is required",
                    )
                })?;
                parser(
                    self.runtime.module.header().version,
                    width,
                    self.runtime.heap.string(value).unwrap(),
                )?
            }
            _ => None,
        };
        if width == 4 && number.is_some_and(|number| i32::try_from(number).is_err()) {
            return Err(EnvironmentError::failure(
                "Lua integral numeric text",
                "target binding returned a value outside the chunk number width",
            ));
        }
        Ok(number)
    }
    pub(super) fn ffi_integer(
        &mut self,
        boxed: u128,
        unsigned: bool,
    ) -> Result<Option<u64>, EnvironmentError> {
        match boxed >> 64 {
            8 => Ok(
                match self
                    .runtime
                    .heap
                    .cdata(boxed)
                    .map_err(|e| self.object_error(e))?
                {
                    CdataValue::Int64(i) => Some(i as u64),
                    CdataValue::Uint64(u) => Some(u),
                    CdataValue::Complex64 { .. } | CdataValue::External { .. } => None,
                },
            ),
            2 => {
                let n = boxed as u64 as i64;
                Ok((i32::MIN as i64..=i32::MAX as i64)
                    .contains(&n)
                    .then_some(n as u64))
            }
            3 => {
                let number = f64::from_bits(boxed as u64);
                if let Some(binding) = self.cdata_number_conversion_with_fp {
                    return binding(&mut self.inner, number, unsigned).map(Some);
                }
                let signed_range =
                    (-9223372036854775808.0..9223372036854775808.0).contains(&number);
                let unsigned_high =
                    unsigned && (9223372036854775808.0..18446744073709551616.0).contains(&number);
                if !signed_range && !unsigned_high {
                    self.cdata_number_conversion
                        .map(|binding| binding(number, unsigned))
                        .transpose()
                } else {
                    let expected = if unsigned_high {
                        number as u64
                    } else {
                        number as i64 as u64
                    };
                    let request = FloatingPointRequest::ToInteger {
                        value: BitVector::from_u64(number.to_bits(), 64).unwrap(),
                        to_bits: 64,
                        signed: !unsigned_high,
                        round: RoundMode::Zero,
                    };
                    let result = match self.inner.evaluate_fp(&request) {
                        Ok(result) => result,
                        Err(EnvironmentError::Unsupported {
                            surface: "floating point",
                            detail,
                        }) if detail == "ConcreteEnvironment requires an explicit FP hook" => {
                            return Ok(Some(expected));
                        }
                        Err(error) => return Err(error),
                    };
                    if result.bits() != 64 {
                        return Err(EnvironmentError::failure(
                            "LuaJIT FFI conversion",
                            "FP binding returned the wrong integer width",
                        ));
                    }
                    if result.low_u64() != expected {
                        return Err(EnvironmentError::failure(
                            "LuaJIT FFI conversion",
                            "FP binding disagrees with integer truncation",
                        ));
                    }
                    Ok(Some(expected))
                }
            }
            _ => Ok(None),
        }
    }
    fn cdata_arithmetic(
        &mut self,
        event: u64,
        left: u128,
        right: u128,
    ) -> Result<u128, EnvironmentError> {
        let (unsigned, complex, integer_cdata) = [left, right]
            .into_iter()
            .filter(|v| *v >> 64 == 8)
            .try_fold(
                (false, false, false),
                |(unsigned, complex, integer), value| {
                    self.runtime
                        .heap
                        .cdata(value)
                        .map(|data| {
                            (
                                unsigned || matches!(data, CdataValue::Uint64(_)),
                                complex || matches!(data, CdataValue::Complex64 { .. }),
                                integer
                                    || matches!(data, CdataValue::Int64(_) | CdataValue::Uint64(_)),
                            )
                        })
                        .map_err(|e| self.object_error(e))
                },
            )?;
        if complex {
            if self.cdata_operation.is_none() {
                if self.cdata_metamethod.is_some() {
                    return self.cdata_arithmetic_method(event, left, right);
                }
                return Err(EnvironmentError::unsupported(
                    "LuaJIT FFI arithmetic",
                    "nonnumeric cdata or target-dependent number conversion",
                ));
            }
            let CdataOutcome::Value(value) =
                self.external_cdata_operation(CdataOperation::Arithmetic(event), left, right)?
            else {
                unreachable!()
            };
            return Ok(value);
        }
        let a = self.ffi_integer(left, unsigned)?;
        let b = if event == 18 {
            a
        } else {
            self.ffi_integer(right, unsigned)?
        };
        let (Some(a), Some(b)) = (a, b) else {
            if self.cdata_operation.is_some() {
                let CdataOutcome::Value(value) =
                    self.external_cdata_operation(CdataOperation::Arithmetic(event), left, right)?
                else {
                    unreachable!()
                };
                return Ok(value);
            }
            if self.cdata_metamethod.is_some()
                && !(integer_cdata && (matches!(left >> 64, 2 | 3) || matches!(right >> 64, 2 | 3)))
            {
                return self.cdata_arithmetic_method(event, left, right);
            }
            return Err(EnvironmentError::unsupported(
                "LuaJIT FFI arithmetic",
                "nonnumeric cdata or target-dependent number conversion",
            ));
        };
        let result = match event {
            6 => a.wrapping_add(b),
            7 => a.wrapping_sub(b),
            8 => a.wrapping_mul(b),
            9 if b == 0 => 1u64 << 63,
            9 if !unsigned && a == 1u64 << 63 && b == u64::MAX => 0,
            9 if unsigned => a % b,
            9 => ((a as i64) % (b as i64)) as u64,
            10 if !unsigned && (b as i64) < 0 => match a as i64 {
                0 => i64::MAX as u64,
                1 => 1,
                -1 => {
                    if b & 1 == 0 {
                        1
                    } else {
                        u64::MAX
                    }
                }
                _ => 0,
            },
            10 => {
                let (mut base, mut exponent, mut product) = (a, b, 1u64);
                while exponent != 0 {
                    if exponent & 1 != 0 {
                        product = product.wrapping_mul(base);
                    }
                    exponent >>= 1;
                    base = base.wrapping_mul(base);
                }
                product
            }
            11 if b == 0 || !unsigned && a == 1u64 << 63 && b == u64::MAX => 1u64 << 63,
            11 if unsigned => a / b,
            11 => ((a as i64) / (b as i64)) as u64,
            18 => a.wrapping_neg(),
            _ => {
                return Err(EnvironmentError::unsupported(
                    "LuaJIT FFI arithmetic",
                    "unsupported cdata operator",
                ))
            }
        };
        self.runtime
            .heap
            .new_cdata(if unsigned {
                CdataValue::Uint64(result)
            } else {
                CdataValue::Int64(result as i64)
            })
            .map_err(|e| self.object_error(e))
    }
    fn cdata_arithmetic_method(
        &mut self,
        event: u64,
        left: u128,
        right: u128,
    ) -> Result<u128, EnvironmentError> {
        let name = METHODS[(event - 6) as usize];
        let mut method = self.metamethod_for(left, name)?;
        if method == 0 {
            method = self.metamethod_for(right, name)?;
        }
        if method == 0 {
            let bad = if left >> 64 == 8 { left } else { right };
            return Err(self.vm_type_error(
                RuntimeError::ArithmeticError,
                bad,
                b"perform arithmetic on",
                super::vm_errors::ValueOrigin::Unknown,
            ));
        }
        self.call_metamethod(method, &[left, right])
            .map(|values| values.first().copied().unwrap_or(0))
    }
    fn ffi_shift_bits(&mut self, value: u128) -> Result<(u64, bool), EnvironmentError> {
        match value >> 64 {
            8 => match self
                .runtime
                .heap
                .cdata(value)
                .map_err(|e| self.object_error(e))?
            {
                CdataValue::Int64(i) => Ok((i as u64, false)),
                CdataValue::Uint64(u) => Ok((u, true)),
                CdataValue::Complex64 { .. } => Err(EnvironmentError::unsupported(
                    "LuaJIT FFI bitwise",
                    "complex cdata bit conversion",
                )),
                CdataValue::External { .. } => {
                    let binding = self.cdata_bit_conversion.ok_or_else(|| {
                        EnvironmentError::unsupported(
                            "LuaJIT FFI bitwise",
                            "host cdata bit conversion requires a target FFI binding",
                        )
                    })?;
                    binding(self, value)
                }
            },
            2 => Ok(((value as u64 as i32 as i64) as u64, false)),
            3 => {
                let number = f64::from_bits(value as u64);
                let (biased, _) =
                    self.inner
                        .evaluate_fp_with_status(&FloatingPointRequest::Binary {
                            op: FpOp::Add,
                            left: BitVector::from_u64(number.to_bits(), 64).unwrap(),
                            right: BitVector::from_u64(6755399441055744.0f64.to_bits(), 64)
                                .unwrap(),
                            bits: 64,
                            round: RoundMode::Nearest,
                        })?;
                if biased.bits() != 64 {
                    return Err(EnvironmentError::failure(
                        "LuaJIT FFI bitwise",
                        "FP binding returned the wrong width",
                    ));
                }
                Ok(((biased.low_u64() as u32 as i32 as i64) as u64, false))
            }
            _ => Err(EnvironmentError::unsupported(
                "LuaJIT FFI bitwise",
                "nonnumeric bit operand",
            )),
        }
    }
    fn cdata_bitwise(
        &mut self,
        event: u64,
        left: u128,
        right: u128,
    ) -> Result<u128, EnvironmentError> {
        let wide = matches!(event, 13..=15) || left >> 64 == 8;
        // lj_meta_bitop first calls lj_carith_checkbit64 on both inputs. A
        // floating input therefore performs num2bit (including FP status) even
        // if a cdata operand later selects a 64-bit reconversion.
        let (mut a, left_unsigned) = self.ffi_shift_bits(left)?;
        let (mut b, right_unsigned) = if event == 19 {
            (a, left_unsigned)
        } else {
            self.ffi_shift_bits(right)?
        };
        let unsigned = left_unsigned || matches!(event, 13..=15) && right_unsigned;
        if wide {
            if left >> 64 == 3 {
                a = self.ffi_integer(left, unsigned)?.ok_or_else(|| {
                    EnvironmentError::unsupported(
                        "LuaJIT FFI bitwise",
                        "target-dependent left number conversion",
                    )
                })?;
            }
            if event != 19 && right >> 64 == 3 {
                b = self.ffi_integer(right, unsigned)?.ok_or_else(|| {
                    EnvironmentError::unsupported(
                        "LuaJIT FFI bitwise",
                        "target-dependent right number conversion",
                    )
                })?;
            }
        }
        let result = if wide {
            match event {
                13 => a & b,
                14 => a | b,
                15 => a ^ b,
                16 => a.wrapping_shl((b as u32) & 63),
                17 => a.wrapping_shr((b as u32) & 63),
                19 => !a,
                20 => ((a as i64) >> ((b as u32) & 63)) as u64,
                _ => unreachable!(),
            }
        } else {
            let a = a as u32;
            let shift = (b as u32) & 31;
            u64::from(match event {
                16 => a.wrapping_shl(shift),
                17 => a.wrapping_shr(shift),
                20 => ((a as i32) >> shift) as u32,
                _ => unreachable!(),
            })
        };
        if wide {
            self.runtime
                .heap
                .new_cdata(if unsigned {
                    CdataValue::Uint64(result)
                } else {
                    CdataValue::Int64(result as i64)
                })
                .map_err(|e| self.object_error(e))
        } else if self.luajit_dualnum {
            Ok(crate::lua::INTEGER_TAG | u128::from((result as u32 as i32 as i64) as u64))
        } else {
            let number =
                self.integer_to_float(i64::from(result as u32 as i32), 64, "LuaJIT FFI bitwise")?;
            Ok(crate::lua::FLOAT_TAG | u128::from(number.to_bits()))
        }
    }
    pub(super) fn parse_string_number(
        &mut self,
        version: flua::Version,
        source: &[u8],
        dualnum: bool,
    ) -> Result<Option<u128>, EnvironmentError> {
        debug_assert!(!dualnum || version.is_luajit());
        let parsed = if let Some(parser) = self.string_number_with_fp {
            let header = self.runtime.module.header();
            parser(
                &mut self.inner,
                super::StringNumberInput {
                    version,
                    number_size: header.number_size,
                    integer_size: header.integer_size,
                    dualnum,
                    text: source,
                },
            )?
        } else {
            let parser = if dualnum {
                self.luajit_dualnum_string_number
                    .unwrap_or(self.string_number)
            } else {
                self.string_number
            };
            parser(version, source)?
        };
        self.validate_string_number_result(parsed, dualnum)
    }

    fn validate_string_number_result(
        &self,
        parsed: Option<u128>,
        dualnum: bool,
    ) -> Result<Option<u128>, EnvironmentError> {
        let Some(number) = parsed else {
            return Ok(None);
        };
        let tag = number >> 64;
        if !matches!(tag, 2 | 3) {
            return Err(EnvironmentError::failure(
                "Lua numeric text",
                "binding returned a non-number",
            ));
        }
        let header = self.runtime.module.header();
        let version = header.version;
        if version.is_luajit() && tag == 2 {
            if !dualnum {
                return Err(EnvironmentError::failure(
                    "Lua numeric text",
                    "non-dual LuaJIT scanner returned an integer",
                ));
            }
            if i32::try_from(number as u64 as i64).is_err() {
                return Err(EnvironmentError::failure(
                    "Lua numeric text",
                    "LuaJIT dual-number integer exceeds signed 32 bits",
                ));
            }
        }
        if matches!(version, flua::Version::Lua51 | flua::Version::Lua52)
            && ((header.integral_numbers && tag != 2) || (!header.integral_numbers && tag != 3))
        {
            return Err(EnvironmentError::failure(
                "Lua numeric text",
                "scanner result disagrees with the chunk number layout",
            ));
        }
        Ok(parsed)
    }

    pub(super) fn coerce_number(
        &mut self,
        value: u128,
        float_only: bool,
    ) -> Result<Option<u128>, EnvironmentError> {
        let v = self.runtime.module.header().version;
        let number = match value >> 64 {
            2 | 3 => Some(value),
            4 => {
                if matches!(v, flua::Version::Lua53 | flua::Version::Lua54)
                    && !self.puc_string_to_number
                {
                    return Ok(None);
                }
                if self.runtime.module.header().integral_numbers {
                    let width = self.runtime.module.header().number_size;
                    self.integral_operand(value, width)?
                        .map(|integer| crate::lua::INTEGER_TAG | u128::from(integer as u64))
                } else {
                    let source = self.runtime.heap.string(value).unwrap();
                    let dualnum = v.is_luajit() && self.luajit_dualnum;
                    let parsed = if let Some(parser) = self.string_number_with_fp {
                        let header = self.runtime.module.header();
                        parser(
                            &mut self.inner,
                            super::StringNumberInput {
                                version: v,
                                number_size: header.number_size,
                                integer_size: header.integer_size,
                                dualnum,
                                text: source,
                            },
                        )?
                    } else if dualnum {
                        self.luajit_dualnum_string_number
                            .unwrap_or(self.string_number)(v, source)?
                    } else {
                        (self.string_number)(v, source)?
                    };
                    let parsed = self.validate_string_number_result(parsed, dualnum)?;
                    let hex = Self::is_hex_numeric_text(source);
                    let adjusted = self.adjust_narrow_integer_text(hex, parsed)?;
                    self.narrow_parsed_float(adjusted)?
                }
            }
            _ => None,
        };
        match number {
            Some(n)
                if float_only
                    && n >> 64 == 2
                    && matches!(v, flua::Version::Lua51 | flua::Version::Lua52)
                    && self.runtime.module.header().number_size == 4
                    && !self.runtime.module.header().integral_numbers =>
            {
                Err(EnvironmentError::failure(
                    "Lua numeric text",
                    "single-number parser must return a float",
                ))
            }
            Some(n)
                if float_only
                    && n >> 64 == 2
                    && matches!(v, flua::Version::Lua53 | flua::Version::Lua54)
                    && self.runtime.module.header().number_size == 4 =>
            {
                let (values, _) = self.loop_values(
                    crate::lua::loops::LoopRoute::NarrowIntegerCoerceValue,
                    [n, 0, 0, 0],
                    None,
                    false,
                )?;
                Ok(Some(values[0]))
            }
            Some(n) if float_only && n >> 64 == 2 => self.numeric_value(6, n, n, true),
            _ => Ok(number),
        }
    }
    pub(super) fn is_hex_numeric_text(source: &[u8]) -> bool {
        let trimmed = source.trim_ascii();
        let unsigned = trimmed
            .strip_prefix(b"-")
            .or_else(|| trimmed.strip_prefix(b"+"))
            .unwrap_or(trimmed);
        unsigned.starts_with(b"0x") || unsigned.starts_with(b"0X")
    }
    pub(super) fn adjust_narrow_integer_text(
        &mut self,
        hex: bool,
        parsed: Option<u128>,
    ) -> Result<Option<u128>, EnvironmentError> {
        let version = self.runtime.module.header().version;
        if matches!(version, flua::Version::Lua53 | flua::Version::Lua54)
            && self.runtime.module.header().integer_size == 4
            && let Some(integer) = parsed.filter(|n| n >> 64 == 2)
            && i32::try_from(integer as u64 as i64).is_err()
        {
            if hex {
                let wrapped = integer as u64 as u32 as i32 as i64;
                Ok(Some(crate::lua::INTEGER_TAG | u128::from(wrapped as u64)))
            } else {
                self.numeric_value(6, integer, integer, true)
            }
        } else {
            Ok(parsed)
        }
    }
    pub(super) fn narrow_parsed_float(
        &mut self,
        parsed: Option<u128>,
    ) -> Result<Option<u128>, EnvironmentError> {
        let version = self.runtime.module.header().version;
        if matches!(version, flua::Version::Lua53 | flua::Version::Lua54)
            && self.runtime.module.header().number_size == 4
            && let Some(value) = parsed.filter(|n| n >> 64 == 3)
        {
            let (values, _) = self.loop_values(
                crate::lua::loops::LoopRoute::NarrowCoerceValue,
                [value, 0, 0, 0],
                None,
                false,
            )?;
            Ok(Some(values[0]))
        } else {
            Ok(parsed)
        }
    }
    pub(super) fn arithmetic_coerce(
        &mut self,
        event: u64,
        left: u128,
        right: u128,
    ) -> Result<u128, EnvironmentError> {
        if !(6..=20).contains(&event) {
            return Err(EnvironmentError::failure(
                "Lua arithmetic coercion",
                "invalid event selector",
            ));
        }
        self.runtime
            .heap
            .validate(left)
            .and_then(|()| self.runtime.heap.validate(right))
            .map_err(|e| self.object_error(e))?;
        let v = self.runtime.module.header().version;
        if v == flua::Version::Lua54 {
            return Err(EnvironmentError::unsupported(
                "Lua arithmetic coercion",
                "Lua 5.4 uses string-library methods",
            ));
        }
        if matches!(v, flua::Version::Lua51 | flua::Version::Lua52)
            && self.runtime.module.header().integral_numbers
        {
            let left_numeric = matches!(left >> 64, 2 | 4);
            let right_numeric = matches!(right >> 64, 2 | 4);
            if !left_numeric || !right_numeric {
                return self.arithmetic_method(event, left, right);
            }
            let width = self.runtime.module.header().number_size;
            if !matches!(width, 4 | 8) {
                return Err(EnvironmentError::unsupported(
                    "Lua integral arithmetic",
                    "unsupported number width",
                ));
            }
            let a = self.integral_operand(left, width)?;
            let b = if event == 18 {
                a
            } else {
                self.integral_operand(right, width)?
            };
            let (Some(a), Some(b)) = (a, b) else {
                return self.arithmetic_method(event, left, right);
            };
            let operation = self.integral_arithmetic.ok_or_else(|| {
                EnvironmentError::unsupported(
                    "Lua integral arithmetic",
                    "target luai_num* binding is required",
                )
            })?;
            let result = operation(v, width, event, a, b)?;
            if width == 4 && i32::try_from(result).is_err() {
                return Err(EnvironmentError::failure(
                    "Lua integral arithmetic",
                    "target binding returned a value outside the chunk number width",
                ));
            }
            return Ok(crate::lua::INTEGER_TAG | u128::from(result as u64));
        }
        let bitwise = matches!(event, 13..=17 | 19 | 20);
        let jit_bitwise = v.is_luajit() && bitwise;
        if jit_bitwise && (left >> 64 == 8 || right >> 64 == 8) {
            return self.cdata_bitwise(event, left, right);
        }
        if jit_bitwise && (!matches!(left >> 64, 2 | 3) || !matches!(right >> 64, 2 | 3)) {
            // Native bit-operator bytecodes accept numbers/cdata, not numeric
            // strings or arithmetic metamethods (unlike ordinary arithmetic).
            let left_bad = !matches!(left >> 64, 2 | 3);
            return Err(self.vm_type_error(
                RuntimeError::BitwiseError,
                if left_bad { left } else { right },
                b"perform arithmetic on",
                super::vm_errors::ValueOrigin::Operand(u8::from(!left_bad)),
            ));
        }
        let float_only = !(matches!(v, flua::Version::Lua53 | flua::Version::Lua54)
            || v.is_luajit() && self.luajit_dualnum)
            || (v == flua::Version::Lua53 && !bitwise && (left >> 64 == 4 || right >> 64 == 4));
        if let Some(a) = self.coerce_number(left, float_only)? {
            let b = if v == flua::Version::Lua53 && matches!(event, 18 | 19) {
                Some(a)
            } else {
                self.coerce_number(right, float_only)?
            };
            if let Some(b) = b
                && let Some(result) = self.numeric_value(event, a, b, false)?
            {
                return Ok(result);
            }
        }
        if jit_bitwise {
            return Err(self.object_error(RuntimeError::BitwiseError));
        }
        self.arithmetic_method(event, left, right)
    }
    pub(super) fn arithmetic_method(
        &mut self,
        event: u64,
        left: u128,
        right: u128,
    ) -> Result<u128, EnvironmentError> {
        let name = event
            .checked_sub(6)
            .and_then(|n| usize::try_from(n).ok())
            .and_then(|n| METHODS.get(n))
            .ok_or_else(|| {
                EnvironmentError::failure("Lua arithmetic method", "invalid event selector")
            })?;
        self.runtime
            .heap
            .validate(left)
            .and_then(|()| self.runtime.heap.validate(right))
            .map_err(|e| self.object_error(e))?;
        if self.runtime.module.header().version.is_luajit() && (left >> 64 == 8 || right >> 64 == 8)
        {
            return self.cdata_arithmetic(event, left, right);
        }
        let mut method = self
            .runtime
            .heap
            .metamethod(left, name)
            .map_err(|e| self.object_error(e))?;
        if method == 0 {
            method = self
                .runtime
                .heap
                .metamethod(right, name)
                .map_err(|e| self.object_error(e))?;
        }
        if method == 0 {
            let bitwise = matches!(event, 13..=17 | 19);
            let numbers = if bitwise && self.runtime.module.header().version == flua::Version::Lua53
            {
                // luaT_trybinTM retries tonumber only after both method fields
                // are absent. Numeric strings can also lack an integer form.
                self.coerce_number(left, false)?.is_some()
                    && self.coerce_number(right, false)?.is_some()
            } else {
                matches!(left >> 64, 2 | 3) && matches!(right >> 64, 2 | 3)
            };
            if bitwise && numbers {
                let number = if self.vm_enabled() && left >> 64 == 4 {
                    self.coerce_number(left, false)?.unwrap()
                } else {
                    left
                };
                let integer = number >> 64 == 2
                    || number >> 64 == 3 && {
                        let number = f64::from_bits(number as u64);
                        (-9223372036854775808.0..9223372036854775808.0).contains(&number)
                            && number.fract() == 0.0
                    };
                return Err(self
                    .vm_integer_error(super::vm_errors::ValueOrigin::Operand(u8::from(integer))));
            }
            let left_bad = if self.vm_enabled()
                && self.runtime.module.header().version != flua::Version::Lua54
            {
                self.coerce_number(left, false)?.is_none()
            } else {
                !matches!(left >> 64, 2 | 3)
            };
            return Err(self.vm_type_error(
                if bitwise {
                    RuntimeError::BitwiseError
                } else {
                    RuntimeError::ArithmeticError
                },
                if left_bad { left } else { right },
                if bitwise {
                    b"perform bitwise operation on"
                } else {
                    b"perform arithmetic on"
                },
                super::vm_errors::ValueOrigin::Operand(u8::from(!left_bad)),
            ));
        }
        self.call_metamethod(method, &[left, right])
            .map(|values| values.first().copied().unwrap_or(0))
    }
}
