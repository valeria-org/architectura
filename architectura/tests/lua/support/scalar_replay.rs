use super::*;
#[derive(Clone, Copy, Debug)]
pub(super) enum ExecutionPath {
    Direct,
    Rtl,
    Optimized,
}
fn captured(i: &LuaInsn) -> architectura::ir::Fragment {
    let mut e = architectura::ir::RtlEmitter::new();
    let mut state = NoState;
    let mut ctx = LiftCtx {
        emitter: &mut e,
        arch: &LUA_MANIFEST,
        mode: mode_for_version(i.instruction().version()),
        profile: ModeProfile::flat(64),
        insn_va: i.address(),
        next_va: i.next_address(),
        image: None,
        binary_mode: BinaryMode::Image,
        arch_state: &mut state,
    };
    let control = lift(&mut ctx, i).unwrap();
    let f = e.finish(control);
    f.validate().unwrap();
    f
}
pub(super) fn run(
    f: &LuaFunction,
    e: &mut Environment,
    path: ExecutionPath,
) -> Result<u64, Box<ReferenceExecution>> {
    let mut pc = f.instructions()[0].address();
    let end = f.instructions()[0].next_address();
    for _ in 0..16 {
        let i = f.instruction_at(pc).unwrap();
        let report = match path {
            ExecutionPath::Direct => execute_report(i, e),
            ExecutionPath::Rtl | ExecutionPath::Optimized => {
                let mut fragment = captured(i);
                if matches!(path, ExecutionPath::Optimized) {
                    fragment
                        .optimize(architectura::ir::OptimizeConfig::default())
                        .unwrap();
                }
                let mut recorder = architectura::record::ActionRecorder::new();
                let control = fragment.replay(&mut recorder).unwrap();
                let record = recorder.finish(control).unwrap();
                let wire = serde_json::to_vec(&record).unwrap();
                assert_eq!(
                    record,
                    architectura::record::RecordedInstruction::from_json_slice(&wire).unwrap()
                );
                let mut reference = ReferenceEmitter::new(e, ReferenceEmitterConfig::default());
                let control = fragment.replay(&mut reference).unwrap();
                reference.finish_vm(Ok(control))
            }
        };
        let Ok(ReferenceCompletion::Control(c)) = &report.completion else {
            return Err(Box::new(report));
        };
        pc = destination(c, i.next_address());
        if pc == end || !f.instruction_at(pc).unwrap().is_synthetic() {
            return Ok(pc);
        }
    }
    panic!("scalar helpers failed to finish");
}
#[test]
fn jit_bitwise_status_requests_execute_through_plain_and_optimized_rtl() {
    let f = operation(Version::LuaJit21BitOps, Code::LjBand);
    for path in [ExecutionPath::Rtl, ExecutionPath::Optimized] {
        let mut e = Environment::new(&[integer(99), float(1.5), float(-2.5)]);
        let result = run(&f, &mut e, path);
        assert!(
            result.is_ok(),
            "{path:?}: {:?}",
            result.err().map(|r| r.completion)
        );
        assert_eq!(
            e.get(0),
            float(f64::from(jit_bit_result(Code::LjBand, 1.5, -2.5)))
        );
    }
}
#[test]
fn jit_bitwise_not_converts_its_single_operand_only_once() {
    let f = operation(Version::LuaJit21BitOps, Code::LjBnot);
    let mut e = Environment::new(&[integer(99), float(1.5)]);
    run(&f, &mut e, ExecutionPath::Direct).unwrap();
    assert_eq!(
        e.events
            .iter()
            .filter(|event| matches!(event, ScalarEvent::Fp(FloatingPointRequest::Binary { .. })))
            .count(),
        1
    );
    assert_eq!(e.fp_calls, 2); // one num2bit add, one exact result conversion
}
fn compare_paths(f: &LuaFunction, values: &[u128], reject: Option<usize>, store: bool) {
    let mut expected = Environment::new(values);
    expected.reject_fp_at = reject;
    expected.reject_store_at = store.then_some(0x2000);
    let direct = run(f, &mut expected, ExecutionPath::Direct);
    for path in [ExecutionPath::Rtl, ExecutionPath::Optimized] {
        let mut actual = Environment::new(values);
        actual.reject_fp_at = reject;
        actual.reject_store_at = store.then_some(0x2000);
        let replay = run(f, &mut actual, path);
        assert_eq!(
            direct.as_ref().ok(),
            replay.as_ref().ok(),
            "{path:?} reject {reject:?}: {:?}",
            replay.as_ref().err().map(|r| &r.completion)
        );
        assert_eq!(
            direct.as_ref().err().map(|r| format!("{:?}", r.completion)),
            replay.as_ref().err().map(|r| format!("{:?}", r.completion))
        );
        assert_eq!(actual.events, expected.events, "{path:?} reject {reject:?}");
        for slot in 0..values.len() {
            assert_eq!(actual.get(slot), expected.get(slot));
        }
        assert_eq!(actual.power_calls, expected.power_calls);
        assert_eq!(actual.integer_fp_calls, expected.integer_fp_calls);
        assert_eq!(
            actual.state.register(LUA_MOD_TEMP),
            expected.state.register(LUA_MOD_TEMP)
        );
    }
}
#[test]
fn all_jit_bit_operators_replay_identical_requests_values_and_failure_prefixes() {
    for code in [
        Code::LjBnot,
        Code::LjBand,
        Code::LjBor,
        Code::LjBxor,
        Code::LjBshl,
        Code::LjBshr,
        Code::LjBsar,
    ] {
        let f = operation(Version::LuaJit21BitOps, code);
        for (a, b) in [
            (-3.5, 1.5),
            (-0.0, 0.0),
            (2147483648.0, 31.0),
            (4294967295.0, 32.0),
            (1e100, -1e100),
            (f64::INFINITY, f64::NEG_INFINITY),
            (f64::NAN, 1.0),
            (f64::from_bits(0x7ff0_0000_0000_0001), f64::from_bits(1)),
        ] {
            let values = [integer(99), float(a), float(b)];
            for reject in [None, Some(1), Some(2), Some(3)] {
                compare_paths(&f, &values, reject, false);
            }
            compare_paths(&f, &values, None, true);
        }
    }
}
#[test]
fn arithmetic_floor_modulo_and_conversions_replay_with_identical_refusals() {
    for &v in Version::ALL {
        let codes: &[Code] = if v.is_luajit() {
            &[
                Code::LjAddvv,
                Code::LjSubvv,
                Code::LjMulvv,
                Code::LjDivvv,
                Code::LjModvv,
            ]
        } else if matches!(v, Version::Lua53 | Version::Lua54) {
            &[
                Code::Add,
                Code::Sub,
                Code::Mul,
                Code::Div,
                Code::Idiv,
                Code::Mod,
            ]
        } else {
            &[Code::Add, Code::Sub, Code::Mul, Code::Div, Code::Mod]
        };
        for &code in codes {
            let f = operation(v, code);
            let mut pairs = vec![
                (float(-7.5), float(3.0)),
                (float(-0.0), float(1.0)),
                (float(f64::INFINITY), float(-2.0)),
            ];
            if matches!(v, Version::Lua53 | Version::Lua54) {
                pairs.extend([(integer(-7), float(3.0)), (float(-7.5), integer(3))]);
            }
            for (a, b) in pairs {
                let values = [integer(99), a, b];
                for reject in [None, Some(1), Some(2), Some(3)] {
                    compare_paths(&f, &values, reject, false);
                }
                compare_paths(&f, &values, None, true);
            }
        }
    }
}
#[test]
fn typed_binary_replay_preserves_both_the_floating_result_and_ieee_status_value() {
    let data = RegisterDesc::physical(0, u8::MAX, 64);
    let status = RegisterDesc::physical(1, u8::MAX, 32);
    let emit = |e: &mut architectura::ir::RtlEmitter, a: f64, b: f64| {
        let left = e.imm(a.to_bits(), 64);
        let right = e.imm(b.to_bits(), 64);
        let (value, flags) = e.fp_binop_ex(FpOp::Add, left, right, 64, RoundMode::Nearest);
        e.write_reg(data, value);
        e.write_reg(status, flags);
    };
    for (a, b, expected_flags) in [
        (1.0, 2.0, FpExceptionFlags::NONE),
        (1.5, 6755399441055744.0, FpExceptionFlags::INEXACT),
        (f64::INFINITY, f64::NEG_INFINITY, FpExceptionFlags::INVALID),
    ] {
        for optimized in [false, true] {
            let mut e = architectura::ir::RtlEmitter::new();
            emit(&mut e, a, b);
            let mut f = e.finish_legacy(ControlEffect::FallThrough);
            if optimized {
                f.optimize(architectura::ir::OptimizeConfig::default())
                    .unwrap();
            }
            let mut environment = Environment::new(&[]);
            let mut reference =
                ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
            let control = f.replay(&mut reference).unwrap();
            let report = reference.finish_vm(Ok(control));
            assert!(report.completion.is_ok(), "{:?}", report.completion);
            assert_eq!(
                environment.state.register(status).unwrap().low_u64(),
                u64::from(expected_flags.bits())
            );
            let value = f64::from_bits(environment.state.register(data).unwrap().low_u64());
            if a.is_infinite() {
                assert!(value.is_nan());
            } else {
                assert_eq!(value, a + b);
            }
            assert_eq!(environment.fp_calls, 1);
        }
    }
}
fn fp_trace(e: &Environment) -> Vec<String> {
    e.events
        .iter()
        .map(|event| match event {
            ScalarEvent::Store(_) => "store".to_owned(),
            ScalarEvent::Fp(FloatingPointRequest::Binary { op, .. }) => format!("{op:?}"),
            ScalarEvent::Fp(FloatingPointRequest::Compare { predicate, .. }) => {
                format!("{predicate:?}")
            }
            ScalarEvent::Fp(FloatingPointRequest::FromInteger { value, .. }) => {
                format!("cast{}", value.low_u64() as i64)
            }
            other => panic!("unexpected scalar event {other:?}"),
        })
        .collect()
}
#[test]
fn mixed_arithmetic_converts_only_integer_operands_once_and_in_source_order() {
    for v in [Version::Lua53, Version::Lua54] {
        for code in [
            Code::Add,
            Code::Sub,
            Code::Mul,
            Code::Div,
            Code::Idiv,
            Code::Mod,
            Code::Pow,
        ] {
            let f = operation(v, code);
            for mask in [1, 2, 3] {
                if mask == 3 && !matches!(code, Code::Div | Code::Pow) {
                    continue;
                }
                let a = if mask & 1 != 0 {
                    integer(7)
                } else {
                    float(7.5)
                };
                let b = if mask & 2 != 0 {
                    integer(3)
                } else {
                    float(3.5)
                };
                let mut e = Environment::new(&[integer(99), a, b]);
                e.power = Some(|_, _| Ok(42.0f64.to_bits()));
                run(&f, &mut e, ExecutionPath::Direct).unwrap();
                let casts: Vec<_> = e
                    .events
                    .iter()
                    .filter_map(|event| match event {
                        ScalarEvent::Fp(FloatingPointRequest::FromInteger { value, .. }) => {
                            Some(value.low_u64() as i64)
                        }
                        _ => None,
                    })
                    .collect();
                let mut expected = vec![];
                if mask & 1 != 0 {
                    expected.push(7);
                }
                if mask & 2 != 0 {
                    expected.push(3);
                }
                assert_eq!(casts, expected, "{v:?} {code:?} mask {mask}");
                assert_eq!(e.get(1), a);
                assert_eq!(e.get(2), b);
            }
        }
    }
}
#[test]
fn modern_modulo_emits_the_versioned_native_request_sequence() {
    for v in [Version::Lua53, Version::Lua54] {
        let f = operation(v, Code::Mod);
        for (a, b, sequence53, sequence54) in [
            (
                7.5,
                3.0,
                vec!["Rem", "Mul", "Olt", "store"],
                vec!["Rem", "Ogt", "Olt", "store"],
            ),
            (
                7.5,
                -3.0,
                vec!["Rem", "Mul", "Olt", "Add", "store"],
                vec!["Rem", "Ogt", "Olt", "Add", "store"],
            ),
            (
                -7.5,
                3.0,
                vec!["Rem", "Mul", "Olt", "Add", "store"],
                vec!["Rem", "Ogt", "Olt", "Ogt", "Add", "store"],
            ),
            (
                -7.5,
                -3.0,
                vec!["Rem", "Mul", "Olt", "store"],
                vec!["Rem", "Ogt", "Olt", "Ogt", "store"],
            ),
            (
                -0.0,
                3.0,
                vec!["Rem", "Mul", "Olt", "store"],
                vec!["Rem", "Ogt", "Olt", "store"],
            ),
            (
                f64::NAN,
                3.0,
                vec!["Rem", "Mul", "Olt", "store"],
                vec!["Rem", "Ogt", "Olt", "store"],
            ),
        ] {
            let expected = if v == Version::Lua53 {
                sequence53
            } else {
                sequence54
            };
            let mut e = Environment::new(&[integer(99), float(a), float(b)]);
            run(&f, &mut e, ExecutionPath::Direct).unwrap();
            assert_eq!(fp_trace(&e), expected, "{v:?} {a} % {b}");
            // Every selected evaluator refusal preserves the destination, and
            // refusing a request the native path skips must have no effect.
            for reject in 1..=e.fp_calls + 1 {
                for path in [
                    ExecutionPath::Direct,
                    ExecutionPath::Rtl,
                    ExecutionPath::Optimized,
                ] {
                    let mut failing = Environment::new(&[integer(99), float(a), float(b)]);
                    failing.reject_fp_at = Some(reject);
                    let result = run(&f, &mut failing, path);
                    assert_eq!(result.is_err(), reject <= e.fp_calls);
                    if result.is_err() {
                        assert_eq!(failing.get(0), integer(99));
                    }
                    assert_eq!(failing.fp_calls, reject.min(e.fp_calls));
                    assert_eq!(failing.get(1), float(a));
                    assert_eq!(failing.get(2), float(b));
                }
            }
        }
    }
}
#[test]
fn modulo_preserves_lua53_product_underflow_and_lua54_sign_correction() {
    let a = -f64::from_bits(1);
    let b = 1e-200;
    for v in [Version::Lua53, Version::Lua54] {
        let f = operation(v, Code::Mod);
        for path in [
            ExecutionPath::Direct,
            ExecutionPath::Rtl,
            ExecutionPath::Optimized,
        ] {
            let mut e = Environment::new(&[integer(99), float(a), float(b)]);
            run(&f, &mut e, path).unwrap();
            assert_eq!(e.get(0), float(if v == Version::Lua53 { a } else { b }));
        }
    }
}
#[test]
fn modulo_results_match_native_puc_across_exponents_payloads_and_mixed_values() {
    let f53 = operation(Version::Lua53, Code::Mod);
    let f54 = operation(Version::Lua54, Code::Mod);
    let mut count = 0;
    let mut exponents = [false; 2047];
    for row in include_str!("../fixtures/modulo-native.tsv")
        .lines()
        .filter(|s| !s.starts_with('#'))
    {
        let fields: Vec<_> = row.split('\t').collect();
        assert_eq!(fields.len(), 4);
        let f = match fields[0] {
            "lua53" => &f53,
            "lua54" => &f54,
            other => panic!("unknown native dialect {other}"),
        };
        let number = |s: &str| {
            if let Some(i) = s.strip_prefix("i:") {
                integer(i.parse().unwrap())
            } else {
                FLOAT_TAG | u128::from(u64::from_str_radix(&s[2..], 16).unwrap())
            }
        };
        let values = [integer(99), number(fields[1]), number(fields[2])];
        for value in &values[1..] {
            let exponent = (*value as u64 >> 52 & 0x7ff) as usize;
            if value >> 64 == 3 && exponent < exponents.len() {
                exponents[exponent] = true;
            }
        }
        let expected = f64::from_bits(u64::from_str_radix(fields[3], 16).unwrap());
        let mut e = Environment::new(&values);
        run(f, &mut e, ExecutionPath::Direct).unwrap();
        let actual = f64::from_bits(e.get(0) as u64);
        assert_eq!(e.get(0) >> 64, 3);
        assert!(
            actual.to_bits() == expected.to_bits() || actual.is_nan() && expected.is_nan(),
            "{row}: actual {actual:e} {:#x}",
            actual.to_bits()
        );
        assert_eq!(e.get(1), values[1]);
        assert_eq!(e.get(2), values[2]);
        count += 1;
    }
    assert_eq!(count, 11228);
    assert!(exponents.into_iter().all(|seen| seen));
}
#[test]
fn scalar_modulo_temporary_has_a_declared_non_guest_128_bit_bank() {
    let bank = LUA_MANIFEST.register_file.bank_of(LUA_MOD_TEMP.id).unwrap();
    assert_eq!(bank.name, "scalar-temporary");
    assert_eq!(bank.role, RegisterRole::System);
    assert_eq!(bank.widths, &[128]);
    assert_ne!(LUA_MOD_TEMP.id, LUA_LIMIT_TEMP.id);
}
#[test]
fn scalar_modulo_cfg_and_temporary_validate_after_function_optimization() {
    for v in [Version::Lua53, Version::Lua54] {
        let f = operation(v, Code::Mod);
        let mut function = lift_decoded_function_cfg(f, &ResourceLimits::STANDARD)
            .unwrap()
            .outcome
            .function;
        function
            .optimize_function(
                &LUA_MANIFEST,
                &architectura::ir::FunctionOptimizeConfig::default(),
            )
            .unwrap();
        function.validate().unwrap();
    }
}
