//! Heap comparisons and the dialect-specific metamethod selection rules.
use super::*;
use crate::reference::{
    BitVector, EnvironmentError, FloatingPointEnvironment, FloatingPointRequest,
    ReferenceEnvironment,
};
use architectura_core::{FpCmp, FpOp, RoundMode};
use std::cmp::Ordering;

/// Full binary strings, including NULs, and the target dialect. A host binding
/// owns locale-sensitive PUC comparison, including that VM's segment algorithm.
/// LuaJIT uses byte order directly and never calls this binding.
pub type StringOrderFunction =
    fn(flua::Version, &[u8], &[u8]) -> Result<Ordering, EnvironmentError>;

/// Target LuaJIT conversion of a double outside the portable i64/u64 range.
/// The bool selects uint64_t; return the integer's raw 64-bit bit pattern.
pub type CdataNumberConversion = fn(f64, bool) -> Result<u64, EnvironmentError>;

/// Target LuaJIT conversion that also asks the FP environment for each
/// operation's value and IEEE status. Installed bindings handle all doubles,
/// including in-range and fractional inputs.
pub type CdataNumberConversionWithFp =
    fn(&mut dyn FloatingPointEnvironment, f64, bool) -> Result<u64, EnvironmentError>;

/// Ctype/metatype operation deferred to a target LuaJIT FFI implementation.
/// Arithmetic selectors are the runtime arithmetic events (6–20), and
/// comparison selectors are equality, LT, LE, GT and GE (0–4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CdataOperation {
    Arithmetic(u64),
    Comparison(u64),
}

/// One target FFI operation's result. The outcome must match the request kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CdataOutcome {
    Value(u128),
    Predicate(bool),
}

/// Host implementation for cdata operations outside the built-in i64/u64
/// path. It can inspect or allocate runtime cdata and propagate FFI faults.
pub type CdataOperationFunction<E> = for<'m, 'data> fn(
    &mut RuntimeEnvironment<'m, 'data, E>,
    CdataOperation,
    u128,
    u128,
) -> Result<CdataOutcome, EnvironmentError>;

/// LuaJIT x64 conversion for double operands outside the portable
/// signed/unsigned 64-bit range. The signed helper uses CVTTSD2SI;
/// the unsigned helper retries an indefinite result after subtracting 2^64.
/// Bind this through `RuntimeEnvironment::cdata_number_conversion` for an x64
/// LuaJIT target. Other targets may supply their own conversion binding.
pub fn x64_cdata_number_conversion(n: f64, unsigned: bool) -> Result<u64, EnvironmentError> {
    let cvtt = |value: f64| {
        if value.is_finite() && (-9223372036854775808.0..9223372036854775808.0).contains(&value) {
            value.trunc() as i64
        } else {
            i64::MIN
        }
    };
    let first = cvtt(n);
    Ok(if unsigned && first == i64::MIN {
        cvtt(n - 18446744073709551616.0) as u64
    } else {
        first as u64
    })
}

/// Status-aware x64 CVTTSD2SI conversion. An unsigned indefinite result
/// performs the VM's nearest-even addition of -2^64, then a second CVTTSD2SI.
/// Every instruction is submitted in order even when its result is invalid.
/// The FP binding must implement signed 64-bit truncation with status and
/// binary64 nearest-even addition with status; it owns trap/refusal policy.
pub fn x64_cdata_number_conversion_with_fp(
    fp: &mut dyn FloatingPointEnvironment,
    n: f64,
    unsigned: bool,
) -> Result<u64, EnvironmentError> {
    fn cvtt(fp: &mut dyn FloatingPointEnvironment, value: f64) -> Result<i64, EnvironmentError> {
        let (result, _) = fp.evaluate_fp_with_status(&FloatingPointRequest::ToInteger {
            value: BitVector::from_u64(value.to_bits(), 64).unwrap(),
            to_bits: 64,
            signed: true,
            round: RoundMode::Zero,
        })?;
        if result.bits() != 64 {
            return Err(EnvironmentError::failure(
                "LuaJIT FFI conversion",
                "FP binding returned the wrong integer width",
            ));
        }
        let valid =
            value.is_finite() && (-9223372036854775808.0..9223372036854775808.0).contains(&value);
        if !valid {
            // x64 CVTTSD2SI produces the indefinite integer for an invalid
            // conversion. The generic FP request does not prescribe that bit
            // pattern, but its status and possible trap are still observed.
            return Ok(i64::MIN);
        }
        let expected = value.trunc() as i64;
        if result.low_u64() != expected as u64 {
            return Err(EnvironmentError::failure(
                "LuaJIT FFI conversion",
                "FP binding disagrees with x64 signed truncation",
            ));
        }
        Ok(expected)
    }

    let first = cvtt(fp, n)?;
    if !unsigned || first != i64::MIN {
        return Ok(first as u64);
    }
    let (adjusted, _) = fp.evaluate_fp_with_status(&FloatingPointRequest::Binary {
        op: FpOp::Add,
        left: BitVector::from_u64(n.to_bits(), 64).unwrap(),
        right: BitVector::from_u64((-18446744073709551616.0f64).to_bits(), 64).unwrap(),
        bits: 64,
        round: RoundMode::Nearest,
    })?;
    if adjusted.bits() != 64 {
        return Err(EnvironmentError::failure(
            "LuaJIT FFI conversion",
            "FP binding returned the wrong float width",
        ));
    }
    Ok(cvtt(fp, f64::from_bits(adjusted.low_u64()))? as u64)
}

/// Exact PUC string order in the C locale. A target using another locale must
/// install its comparator; byte order is not advertised as locale-independent.
pub fn c_locale_string_order(
    _version: flua::Version,
    left: &[u8],
    right: &[u8],
) -> Result<Ordering, EnvironmentError> {
    Ok(left.cmp(right))
}

impl LuaHeap {
    pub(super) fn raw_equal(&self, left: u128, right: u128) -> Result<bool, RuntimeError> {
        if [left, right]
            .iter()
            .any(|v| v >> 64 == 3 && f64::from_bits(*v as u64).is_nan())
        {
            return Ok(false);
        }
        Ok(self.key(left)? == self.key(right)?)
    }
}
impl<E: ReferenceEnvironment> RuntimeEnvironment<'_, '_, E> {
    pub(super) fn external_cdata_operation(
        &mut self,
        operation: CdataOperation,
        left: u128,
        right: u128,
    ) -> Result<CdataOutcome, EnvironmentError> {
        let binding = self.cdata_operation.ok_or_else(|| {
            EnvironmentError::unsupported(
                "LuaJIT FFI operation",
                "ctype/metatype operation requires a target FFI binding",
            )
        })?;
        let outcome = binding(self, operation, left, right)?;
        match (operation, outcome) {
            (CdataOperation::Arithmetic(_), CdataOutcome::Value(value)) => {
                self.runtime
                    .heap
                    .validate(value)
                    .map_err(|error| self.object_error(error))?;
            }
            (CdataOperation::Comparison(_), CdataOutcome::Predicate(_)) => {}
            _ => {
                return Err(EnvironmentError::failure(
                    "LuaJIT FFI operation",
                    "target binding returned the wrong outcome kind",
                ))
            }
        }
        Ok(outcome)
    }

    fn compare_cdata(
        &mut self,
        operation: u64,
        left: u128,
        right: u128,
    ) -> Result<bool, EnvironmentError> {
        let a = (left >> 64 == 8)
            .then(|| self.runtime.heap.cdata(left))
            .transpose()
            .map_err(|e| self.object_error(e))?;
        let b = (right >> 64 == 8)
            .then(|| self.runtime.heap.cdata(right))
            .transpose()
            .map_err(|e| self.object_error(e))?;
        let numeric = |v| matches!(v, Some(CdataValue::Int64(_) | CdataValue::Uint64(_)));
        if (matches!(a, Some(CdataValue::Complex64 { .. }))
            || matches!(b, Some(CdataValue::Complex64 { .. })))
            && self.cdata_operation.is_some()
        {
            let CdataOutcome::Predicate(result) =
                self.external_cdata_operation(CdataOperation::Comparison(operation), left, right)?
            else {
                unreachable!()
            };
            return Ok(result);
        }
        if (matches!(a, Some(CdataValue::External { .. }))
            || matches!(b, Some(CdataValue::External { .. })))
            && self.cdata_operation.is_some()
        {
            let CdataOutcome::Predicate(result) =
                self.external_cdata_operation(CdataOperation::Comparison(operation), left, right)?
            else {
                unreachable!()
            };
            return Ok(result);
        }
        if numeric(a) || numeric(b) {
            let unsigned = matches!(a, Some(CdataValue::Uint64(_)))
                || matches!(b, Some(CdataValue::Uint64(_)));
            if let (Some(a), Some(b)) = (
                self.ffi_integer(left, unsigned)?,
                self.ffi_integer(right, unsigned)?,
            ) {
                let order = if unsigned {
                    a.cmp(&b)
                } else {
                    (a as i64).cmp(&(b as i64))
                };
                return Ok(match operation {
                    0 => order.is_eq(),
                    1 => order.is_lt(),
                    2 => order.is_le(),
                    3 => order.is_gt(),
                    4 => order.is_ge(),
                    _ => unreachable!(),
                });
            }
            if matches!(left >> 64, 2 | 3) || matches!(right >> 64, 2 | 3) {
                return Err(EnvironmentError::unsupported(
                    "LuaJIT FFI comparison",
                    "out-of-range cdata/Lua-number conversion requires a target FFI binding",
                ));
            }
        }
        if self.cdata_metamethod.is_some() && operation <= 2 {
            // Cdata comparisons use the first cdata operand's ctype, even
            // when the other operand has a distinct metatype.
            let receiver = if left >> 64 == 8 { left } else { right };
            let name = match operation {
                0 => b"__eq".as_slice(),
                1 => b"__lt".as_slice(),
                2 => b"__le".as_slice(),
                _ => unreachable!(),
            };
            let method = self.metamethod_for(receiver, name)?;
            if method != 0 {
                return self.comparison_call(method, left, right, false);
            }
            if operation != 0 {
                return Err(self.vm_order_error(left, right));
            }
        }
        // LuaJIT compares otherwise unsupported cdata for equality by address.
        if operation == 0 {
            return Ok(left == right);
        }
        if self.cdata_operation.is_some() {
            let CdataOutcome::Predicate(result) =
                self.external_cdata_operation(CdataOperation::Comparison(operation), left, right)?
            else {
                unreachable!()
            };
            return Ok(result);
        }
        Err(EnvironmentError::unsupported(
            "LuaJIT FFI comparison",
            "mixed or nonnumeric cdata ordering requires a target FFI binding",
        ))
    }
    fn comparison_method(
        &mut self,
        left: u128,
        right: u128,
        name: &[u8],
        equality: bool,
    ) -> Result<u128, EnvironmentError> {
        let version = self.runtime.module.header().version;
        let matching = if equality {
            matches!(version, flua::Version::Lua51 | flua::Version::Lua52) || version.is_luajit()
        } else {
            version == flua::Version::Lua51 || version.is_luajit()
        };
        let first = self
            .runtime
            .heap
            .metamethod(left, name)
            .map_err(|e| self.object_error(e))?;
        if matching {
            if first == 0 {
                return Ok(0);
            }
            // Legacy equality bypasses method raw-equality for shared metatables
            // (observable even for a NaN-valued callable method).
            if equality && self.runtime.heap.metatable(left) == self.runtime.heap.metatable(right) {
                return Ok(first);
            }
            let second = self
                .runtime
                .heap
                .metamethod(right, name)
                .map_err(|e| self.object_error(e))?;
            if second == 0 {
                return Ok(0);
            }
            return self
                .runtime
                .heap
                .raw_equal(first, second)
                .map(|same| if same { first } else { 0 })
                .map_err(|e| self.object_error(e));
        }
        if first != 0 {
            return Ok(first);
        }
        self.runtime
            .heap
            .metamethod(right, name)
            .map_err(|e| self.object_error(e))
    }
    fn comparison_call(
        &mut self,
        method: u128,
        left: u128,
        right: u128,
        invert: bool,
    ) -> Result<bool, EnvironmentError> {
        if invert && self.metamethod_capture.is_some() {
            self.metamethod_capture = Some(super::environment::MetamethodResult::NotTruthy);
        }
        let values = self.call_metamethod(method, &[left, right])?;
        Ok(values
            .first()
            .is_some_and(|&value| value != 0 && value != FALSE_VALUE)
            ^ invert)
    }
    pub(super) fn compare_objects(
        &mut self,
        operation: u64,
        mut left: u128,
        mut right: u128,
    ) -> Result<bool, EnvironmentError> {
        if operation > 4 {
            return Err(EnvironmentError::failure(
                "Lua comparison contract",
                "unknown comparison selector",
            ));
        }
        self.runtime
            .heap
            .validate(left)
            .and_then(|()| self.runtime.heap.validate(right))
            .map_err(|e| self.object_error(e))?;
        if self.runtime.module.header().version.is_luajit() && (left >> 64 == 8 || right >> 64 == 8)
        {
            return self.compare_cdata(operation, left, right);
        }
        if matches!(left >> 64, 2 | 3) && matches!(right >> 64, 2 | 3) {
            if !(self.runtime.module.header().version.is_luajit() && self.luajit_dualnum) {
                return Err(EnvironmentError::unsupported(
                    "Lua object comparison",
                    "numeric pairs require the ASEM numeric/layout routes",
                ));
            }
            let checked_integer = |value: u128| -> Result<i32, EnvironmentError> {
                i32::try_from(value as u64 as i64).map_err(|_| {
                    EnvironmentError::unsupported(
                        "LuaJIT dual-number comparison",
                        "integer tag is outside signed 32-bit range",
                    )
                })
            };
            if left >> 64 == 2 && right >> 64 == 2 {
                let order = checked_integer(left)?.cmp(&checked_integer(right)?);
                return Ok(match operation {
                    0 => order.is_eq(),
                    1 => order.is_lt(),
                    2 => order.is_le(),
                    3 => order.is_gt(),
                    4 => order.is_ge(),
                    _ => unreachable!(),
                });
            }
            let mut bits = |value: u128| -> Result<u64, EnvironmentError> {
                if value >> 64 == 2 {
                    Ok(self
                        .integer_to_float(
                            i64::from(checked_integer(value)?),
                            64,
                            "LuaJIT dual-number comparison",
                        )?
                        .to_bits())
                } else {
                    Ok(value as u64)
                }
            };
            let left_bits = bits(left)?;
            let right_bits = bits(right)?;
            let predicate = match operation {
                0 => FpCmp::Oeq,
                1 => FpCmp::Olt,
                2 => FpCmp::Ole,
                3 => FpCmp::Ogt,
                4 => FpCmp::Oge,
                _ => unreachable!(),
            };
            let result = self.inner.evaluate_fp(&FloatingPointRequest::Compare {
                predicate,
                left: BitVector::from_u64(left_bits, 64).unwrap(),
                right: BitVector::from_u64(right_bits, 64).unwrap(),
                bits: 64,
            })?;
            if result.bits() != 1 {
                return Err(EnvironmentError::failure(
                    "LuaJIT dual-number comparison",
                    "FP binding returned the wrong width",
                ));
            }
            return Ok(!result.is_zero());
        }
        if operation == 0 {
            if left == right {
                return Ok(true);
            }
            if left >> 64 == 4 && right >> 64 == 4 {
                return Ok(self.runtime.heap.string(left).unwrap()
                    == self.runtime.heap.string(right).unwrap());
            }
            if left >> 64 != 5 || right >> 64 != 5 {
                return Ok(false);
            }
            let method = self.comparison_method(left, right, b"__eq", true)?;
            return if method == 0 {
                Ok(false)
            } else {
                self.comparison_call(method, left, right, false)
            };
        }
        // Gt/Ge immediate bytecodes call the same methods with reversed operands.
        if operation >= 3 {
            std::mem::swap(&mut left, &mut right);
        }
        let le = matches!(operation, 2 | 4);
        let version = self.runtime.module.header().version;
        if left >> 64 == 4 && right >> 64 == 4 {
            let a = self.runtime.heap.string(left).unwrap();
            let b = self.runtime.heap.string(right).unwrap();
            let order = if version.is_luajit() {
                a.cmp(b)
            } else {
                (self.string_order)(version, a, b)?
            };
            return Ok(if le { order.is_le() } else { order.is_lt() });
        }
        let logical_type = |value: u128| match value >> 64 {
            2 | 3 => 2,
            6 | 7 => 6,
            tag => tag,
        };
        if (version == flua::Version::Lua51 || version.is_luajit())
            && logical_type(left) != logical_type(right)
        {
            return Err(self.vm_order_error(left, right));
        }
        let method =
            self.comparison_method(left, right, if le { b"__le" } else { b"__lt" }, false)?;
        if method != 0 {
            return self.comparison_call(method, left, right, false);
        }
        if le && (version != flua::Version::Lua54 || self.lua54_lt_le) {
            let method = self.comparison_method(right, left, b"__lt", false)?;
            if method != 0 {
                return self.comparison_call(method, right, left, true);
            }
        }
        Err(self.vm_order_error(left, right))
    }
}
