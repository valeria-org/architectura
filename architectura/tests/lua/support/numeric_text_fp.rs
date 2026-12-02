use super::*;
use architectura::reference::{BitVector, FloatingPointEnvironment};
use architectura_core::{FpExceptionFlags, FpOp, RoundMode};

pub(super) fn target_text(
    fp: &mut dyn FloatingPointEnvironment,
    input: StringNumberInput<'_>,
) -> Result<Option<u128>, EnvironmentError> {
    assert_eq!(input.number_size, 8);
    assert!(matches!(input.integer_size, 4 | 8));
    let integer = match input.text {
        b"2.0" => 2,
        b"3.0" => 3,
        b"7.0" => 7,
        _ => return Ok(None),
    };
    let (value, _) = fp.evaluate_fp_with_status(&FloatingPointRequest::FromInteger {
        value: BitVector::from_u64(integer, 64).unwrap(),
        to_bits: 64,
        signed: true,
        round: RoundMode::Nearest,
    })?;
    if value.bits() != 64 {
        return Err(EnvironmentError::failure(
            "test numeric text",
            "wrong FP width",
        ));
    }
    Ok(Some(if input.dualnum {
        assert!(input.version.is_luajit());
        int(integer as i64)
    } else {
        FLOAT_TAG | u128::from(value.low_u64())
    }))
}

fn malformed_text(
    _fp: &mut dyn FloatingPointEnvironment,
    _input: StringNumberInput<'_>,
) -> Result<Option<u128>, EnvironmentError> {
    Ok(Some(TRUE_VALUE))
}

pub(super) fn wrong_integer_text(
    _fp: &mut dyn FloatingPointEnvironment,
    _input: StringNumberInput<'_>,
) -> Result<Option<u128>, EnvironmentError> {
    Ok(Some(int(7)))
}

pub(super) fn wide_integer_text(
    _fp: &mut dyn FloatingPointEnvironment,
    _input: StringNumberInput<'_>,
) -> Result<Option<u128>, EnvironmentError> {
    Ok(Some(int(1_i64 << 40)))
}

fn inexact_text(
    fp: &mut dyn FloatingPointEnvironment,
    input: StringNumberInput<'_>,
) -> Result<Option<u128>, EnvironmentError> {
    assert_eq!(input.text, b"10000000000000001");
    let (value, status) = fp.evaluate_fp_with_status(&FloatingPointRequest::Binary {
        op: FpOp::Add,
        left: BitVector::from_u64(10000000000000000.0f64.to_bits(), 64).unwrap(),
        right: BitVector::from_u64(1.0f64.to_bits(), 64).unwrap(),
        bits: 64,
        round: RoundMode::Nearest,
    })?;
    assert_ne!(status & FpExceptionFlags::INEXACT.bits(), 0);
    Ok(Some(FLOAT_TAG | u128::from(value.low_u64())))
}

fn narrow_text(
    _fp: &mut dyn FloatingPointEnvironment,
    input: StringNumberInput<'_>,
) -> Result<Option<u128>, EnvironmentError> {
    assert_eq!(input.version, Version::Lua53);
    assert_eq!(input.number_size, 4);
    assert_eq!(input.integer_size, 4);
    assert!(!input.dualnum);
    assert_eq!(input.text, b"16777217.0");
    Ok(Some(float(16_777_217.0)))
}

#[test]
fn target_text_scanner_serves_tonumber_vm_coercion_and_lua54_methods() {
    for (version, source) in [
        (Version::Lua51, NUMBERS[0]),
        (Version::Lua52, NUMBERS[1]),
        (Version::Lua53, NUMBERS[2]),
        (Version::Lua54, NUMBERS[3]),
    ] {
        let module = LuaModule::parse(source).unwrap();
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        e.string_number = |_, _| panic!("value-only parser must be bypassed");
        e.string_number_with_fp = Some(target_text);
        let tonumber = e.register_tonumber().unwrap();
        let sub = e.register_string_sub().unwrap();
        let seven = e.runtime.heap.intern(b"7.0").unwrap();
        let two = e.runtime.heap.intern(b"2.0").unwrap();
        let text = e.runtime.heap.intern(b"abc").unwrap();
        assert_eq!(
            e.run(tonumber, &[seven], RunConfig::default()).unwrap(),
            [float(7.0)]
        );
        let invalid = e.runtime.heap.intern(b"invalid").unwrap();
        assert_eq!(
            e.run(tonumber, &[invalid], RunConfig::default()).unwrap(),
            [0]
        );
        let result = e.run(sub, &[text, two], RunConfig::default()).unwrap();
        assert_eq!(e.runtime.heap.string(result[0]).unwrap(), b"bc");
        assert!(
            e.inner
                .fp_requests
                .iter()
                .filter(|request| matches!(
                    request,
                    FloatingPointRequest::FromInteger { to_bits: 64, .. }
                ))
                .count()
                >= 2
        );

        if version == Version::Lua54 {
            let mt = e.install_lua54_string_arithmetic().unwrap();
            let name = e.runtime.heap.intern(b"__add").unwrap();
            let add = e.runtime.heap.raw_get(mt, name).unwrap();
            let three = e.runtime.heap.intern(b"3.0").unwrap();
            assert_eq!(
                e.run(add, &[two, three], RunConfig::default()).unwrap(),
                [float(5.0)]
            );
        }

        e.string_number_with_fp = Some(malformed_text);
        assert!(matches!(
            e.run(tonumber, &[seven], RunConfig::default()),
            Err(EnvironmentError::Failure { .. })
        ));
        if matches!(version, Version::Lua51 | Version::Lua52) {
            e.string_number_with_fp = Some(wrong_integer_text);
            assert!(matches!(
                e.run(tonumber, &[seven], RunConfig::default()),
                Err(EnvironmentError::Failure { .. })
            ));
            assert!(matches!(
                e.run(sub, &[text, two], RunConfig::default()),
                Err(EnvironmentError::Failure { .. })
            ));
        }
    }
}

#[test]
fn target_text_scanner_observes_fp_status_and_narrow_layout() {
    let module = LuaModule::parse(NUMBERS[2]).unwrap();
    let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
    e.string_number_with_fp = Some(inexact_text);
    let tonumber = e.register_tonumber().unwrap();
    let text = e.runtime.heap.intern(b"10000000000000001").unwrap();
    assert_eq!(
        e.run(tonumber, &[text], RunConfig::default()).unwrap(),
        [float(10_000_000_000_000_000.0)]
    );

    let source = super::modern_binary32::chunk(Version::Lua53, 4, &[]);
    let module = LuaModule::parse(&source).unwrap();
    let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
    e.string_number_with_fp = Some(narrow_text);
    let tonumber = e.register_tonumber().unwrap();
    let text = e.runtime.heap.intern(b"16777217.0").unwrap();
    assert_eq!(
        e.run(tonumber, &[text], RunConfig::default()).unwrap(),
        [float(16_777_216.0)]
    );
    assert!(e.inner.fp_requests.iter().any(|request| matches!(
        request,
        FloatingPointRequest::Convert {
            from_bits: 64,
            to_bits: 32,
            ..
        }
    )));
}

#[test]
fn target_text_scanner_propagates_fp_refusal() {
    let module = LuaModule::parse(NUMBERS[2]).unwrap();
    let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
    e.string_number_with_fp = Some(target_text);
    let tonumber = e.register_tonumber().unwrap();
    let text = e.runtime.heap.intern(b"7.0").unwrap();
    e.inner.reject_fp_at = Some(1);
    assert!(matches!(
        e.run(tonumber, &[text], RunConfig::default()),
        Err(EnvironmentError::Unsupported { surface, .. }) if surface == "test FP"
    ));
}
