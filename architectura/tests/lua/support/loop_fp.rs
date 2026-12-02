//! Ordered FP requests and guest-write prefixes, independently specified from
//! the native VM source. Numerical values still use the host test oracle.
use super::*;
fn finish(f: &LuaFunction, at: u64, e: &mut Environment) -> Result<u64, Box<ReferenceExecution>> {
    let mut pc = at;
    for index in 0..12 {
        let i = f.instruction_at(pc).unwrap();
        if index > 0 && !i.is_synthetic() {
            return Ok(pc);
        }
        let report = execute_report(i, e);
        let Ok(ReferenceCompletion::Control(c)) = &report.completion else {
            return Err(Box::new(report));
        };
        pc = destination(c, i.next_address());
    }
    panic!("loop helpers failed to finish");
}
fn trace(e: &Environment) -> Vec<String> {
    e.events
        .iter()
        .map(|event| match event {
            ScalarEvent::Store(address) => format!("write{}", (address - 0x2000) / 16),
            ScalarEvent::Fp(r) => match r {
                FloatingPointRequest::FromInteger {
                    value,
                    signed: true,
                    ..
                } => format!("convert{}", value.low_u64() as i64),
                FloatingPointRequest::Binary { op, .. } => format!("{op:?}"),
                FloatingPointRequest::Compare { predicate, .. } => format!("{predicate:?}"),
                FloatingPointRequest::Unary {
                    op: FpUnOp::Round(_),
                    round,
                    ..
                } => format!("round{round:?}"),
                FloatingPointRequest::ToInteger { .. } => "toint".to_owned(),
                other => panic!("unexpected {other:?}"),
            },
        })
        .collect()
}
fn mixed(mask: u8) -> [u128; 4] {
    let value = |bit, n| {
        if mask & bit != 0 {
            integer(n)
        } else {
            float(n as f64)
        }
    };
    [value(1, 3), value(2, 4), value(4, 1), integer(99)]
}
#[test]
fn mixed_float_preparation_converts_each_integer_once_in_native_order() {
    for v in [Version::Lua53, Version::Lua54] {
        let f = loop_function(v);
        for mask in [1u8, 2, 3, 4, 6] {
            let mut e = Environment::new(&mixed(mask));
            finish(&f, 0x1000, &mut e).unwrap();
            let mut expected = vec![];
            if mask & 2 != 0 {
                expected.push("convert4".to_owned());
            }
            if v == Version::Lua53 {
                expected.push("write1".to_owned());
            }
            if mask & 4 != 0 {
                expected.push("convert1".to_owned());
            }
            if v == Version::Lua53 {
                expected.push("write2".to_owned());
            }
            if mask & 1 != 0 {
                expected.push("convert3".to_owned());
            }
            if v == Version::Lua53 {
                expected.extend(["Sub", "write0"].map(str::to_owned));
            } else {
                expected.extend(
                    ["Oeq", "Olt", "Olt", "write1", "write2", "write0", "write3"]
                        .map(str::to_owned),
                );
            }
            assert_eq!(trace(&e), expected, "{v:?} mask {mask}");
            assert_eq!(e.integer_fp_calls, mask.count_ones() as usize);
        }
    }
}
#[test]
fn pure_float_53_publishes_limit_and_step_before_subtraction() {
    let f = loop_function(Version::Lua53);
    let mut e = Environment::new(&mixed(0));
    e.reject_fp_at = Some(1);
    assert!(finish(&f, 0x1000, &mut e).is_err());
    assert_eq!(trace(&e), ["write1", "write2", "Sub"]);
    assert_eq!(e.get(0), float(3.0));
}
#[test]
fn fp_refusals_stop_after_the_native_preparation_write_prefix() {
    for v in [Version::Lua53, Version::Lua54] {
        let f = loop_function(v);
        for reject in 1..=if v == Version::Lua53 { 3 } else { 5 } {
            let mut e = Environment::new(&mixed(6));
            e.reject_fp_at = Some(reject);
            assert!(finish(&f, 0x1000, &mut e).is_err());
            assert_eq!(e.fp_calls, reject);
            assert_eq!(
                e.get(1),
                if v == Version::Lua53 && reject > 1 {
                    float(4.0)
                } else {
                    integer(4)
                }
            );
            assert_eq!(
                e.get(2),
                if v == Version::Lua53 && reject > 2 {
                    float(1.0)
                } else {
                    integer(1)
                }
            );
            assert_eq!(e.get(0), float(3.0));
            assert_eq!(e.get(3), integer(99));
        }
    }
}
#[test]
fn store_refusals_prevent_later_fp_and_leave_prior_slot_values() {
    for v in [Version::Lua53, Version::Lua54] {
        let f = loop_function(v);
        let mut e = Environment::new(&mixed(3));
        e.reject_store_at = Some(if v == Version::Lua53 { 0x2010 } else { 0x2000 });
        assert!(finish(&f, 0x1000, &mut e).is_err());
        if v == Version::Lua53 {
            assert_eq!(trace(&e), ["convert4"]);
            assert_eq!(e.get(1), integer(4));
        } else {
            assert_eq!(
                trace(&e),
                ["convert4", "convert3", "Oeq", "Olt", "Olt", "write1", "write2"]
            );
            assert_eq!(e.get(1), float(4.0));
        }
        assert_eq!(e.get(0), integer(3));
        assert_eq!(e.get(3), integer(99));
    }
}
#[test]
fn skipped_54_float_preparation_suppresses_all_stores_and_keeps_original_tags() {
    let f = loop_function(Version::Lua54);
    let mut e = Environment::new(&[integer(5), integer(4), float(1.0), integer(99)]);
    e.reject_store_at = Some(0x2010);
    assert_eq!(finish(&f, 0x1000, &mut e).unwrap(), 0x100c);
    assert_eq!(trace(&e), ["convert4", "convert5", "Oeq", "Olt", "Olt"]);
    assert_eq!(e.get(0), integer(5));
    assert_eq!(e.get(1), integer(4));
    assert_eq!(e.get(3), integer(99));
}
#[test]
fn floating_iteration_adds_once_compares_once_in_the_selected_direction() {
    for v in [
        Version::Lua51,
        Version::Lua52,
        Version::Lua53,
        Version::Lua54,
    ] {
        let f = loop_function(v);
        for (index, limit, step) in [(1.0, 3.0, 1.0), (3.0, 1.0, -1.0)] {
            let mut e = Environment::new(&[float(index), float(limit), float(step), integer(99)]);
            assert_eq!(finish(&f, 0x1008, &mut e).unwrap(), 0x1004);
            assert_eq!(trace(&e), ["Add", "Olt", "Ole", "write0", "write3"]);
            assert_eq!(e.get(0), float(2.0));
            assert_eq!(e.get(3), float(2.0));
            let ScalarEvent::Fp(FloatingPointRequest::Compare { left, right, .. }) = &e.events[2]
            else {
                panic!()
            };
            assert_eq!(
                f64::from_bits(left.low_u64()),
                if step > 0.0 { 2.0 } else { 1.0 }
            );
            assert_eq!(
                f64::from_bits(right.low_u64()),
                if step > 0.0 { 3.0 } else { 2.0 }
            );
        }
        let mut e = Environment::new(&[float(3.0), float(3.0), float(1.0), integer(99)]);
        e.reject_store_at = Some(0x2000);
        assert_eq!(finish(&f, 0x1008, &mut e).unwrap(), 0x100c);
        assert_eq!(trace(&e), ["Add", "Olt", "Ole"]);
        assert_eq!(e.get(0), float(3.0));
        assert_eq!(e.get(3), integer(99));
    }
}
#[test]
fn jit_comparison_precedes_visible_publication_but_follows_internal_iteration_update() {
    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        let f = loop_function(v);
        for (pc, reject) in [(0x1000, 1), (0x1008, 2)] {
            let mut e = Environment::new(&[float(1.0), float(3.0), float(1.0), integer(99)]);
            e.reject_fp_at = Some(reject);
            assert!(finish(&f, pc, &mut e).is_err());
            assert_eq!(
                trace(&e),
                if pc == 0x1000 {
                    vec!["Ole"]
                } else {
                    vec!["Add", "write0", "Ole"]
                }
            );
            assert_eq!(e.get(0), float(if pc == 0x1000 { 1.0 } else { 2.0 }));
            assert_eq!(e.get(3), integer(99));
        }
        let mut e = Environment::new(&[float(1.0), float(3.0), float(1.0), integer(99)]);
        finish(&f, 0x1008, &mut e).unwrap();
        assert_eq!(trace(&e), ["Add", "write0", "Ole", "write3"]);
    }
}

#[test]
fn integer_limits_floor_once_and_adjust_only_fractional_negative_steps() {
    for v in [Version::Lua53, Version::Lua54] {
        let f = loop_function(v);
        for (init, limit, step, adjust) in [
            (1, 3.75, 1, false),
            (3, 0.25, -1, true),
            (3, 1.0, -1, false),
        ] {
            let mut e =
                Environment::new(&[integer(init), float(limit), integer(step), integer(99)]);
            finish(&f, 0x1000, &mut e).unwrap();
            let mut expected = vec![];
            if v == Version::Lua54 {
                expected.push("write3");
            }
            expected.extend(["roundDown", "Oeq"]);
            if adjust {
                expected.push("Add");
            }
            expected.extend(["Oge", "Olt", "toint", "write1"]);
            if v == Version::Lua53 {
                expected.push("write0");
            }
            assert_eq!(trace(&e), expected, "{v:?} {limit} {step}");
            assert_eq!(
                e.read_register(LUA_LIMIT_TEMP).unwrap().low_u64(),
                if adjust { limit.ceil() } else { limit.floor() }.to_bits()
            );
            assert_eq!(e.read_register(LUA_FRAME).unwrap().low_u64(), 0x2000);
        }
    }
}
#[test]
fn limit_range_checks_short_circuit_and_never_convert_out_of_range_floats() {
    for v in [Version::Lua53, Version::Lua54] {
        let f = loop_function(v);
        for (limit, step, operations) in [
            (
                f64::INFINITY,
                1,
                vec!["roundDown", "Oeq", "Oge", "Olt", "Olt"],
            ),
            (
                f64::NEG_INFINITY,
                -1,
                vec!["roundDown", "Oeq", "Oge", "Olt"],
            ),
            (f64::NAN, 1, vec!["roundDown", "Oeq", "Oge", "Olt"]),
            (f64::NAN, -1, vec!["roundDown", "Oeq", "Add", "Oge", "Olt"]),
        ] {
            let mut e = Environment::new(&[integer(1), float(limit), integer(step), integer(99)]);
            finish(&f, 0x1000, &mut e).unwrap();
            let actual: Vec<_> = trace(&e)
                .into_iter()
                .filter(|s| !s.starts_with("write"))
                .collect();
            assert_eq!(actual, operations, "{v:?} {limit} {step}");
            assert!(!e
                .events
                .iter()
                .any(|e| matches!(e, ScalarEvent::Fp(FloatingPointRequest::ToInteger { .. }))));
        }
    }
}
#[test]
fn rounded_limit_refusals_keep_the_native_visible_index_prefix() {
    for v in [Version::Lua53, Version::Lua54] {
        let f = loop_function(v);
        for reject in 1..=6 {
            let mut e = Environment::new(&[integer(3), float(0.25), integer(-1), integer(99)]);
            e.reject_fp_at = Some(reject);
            assert!(finish(&f, 0x1000, &mut e).is_err());
            assert_eq!(e.fp_calls, reject);
            assert_eq!(e.get(0), integer(3));
            assert_eq!(e.get(1), float(0.25));
            assert_eq!(e.get(2), integer(-1));
            assert_eq!(
                e.get(3),
                if v == Version::Lua54 {
                    integer(3)
                } else {
                    integer(99)
                }
            );
        }
    }
}
#[test]
fn rounded_54_skip_does_not_store_the_converted_limit_or_repeat_fp() {
    let f = loop_function(Version::Lua54);
    let mut e = Environment::new(&[integer(5), float(3.75), integer(1), integer(99)]);
    e.reject_store_at = Some(0x2010);
    assert_eq!(finish(&f, 0x1000, &mut e).unwrap(), 0x100c);
    assert_eq!(
        trace(&e),
        ["write3", "roundDown", "Oeq", "Oge", "Olt", "toint"]
    );
    assert_eq!(e.get(1), float(3.75));
    assert_eq!(e.get(3), integer(5));
}
#[test]
fn loop_temporary_is_declared_separately_from_guest_activation_registers() {
    let bank = LUA_MANIFEST
        .register_file
        .bank_of(LUA_LIMIT_TEMP.id)
        .unwrap();
    assert_eq!(bank.name, "loop-temporary");
    assert_eq!(bank.role, RegisterRole::System);
    assert_eq!(bank.widths, &[64]);
    assert_ne!(LUA_LIMIT_TEMP.id, LUA_FRAME.id);
    assert_ne!(LUA_LIMIT_TEMP.id, LUA_LINK.id);
}

fn captured(i: &LuaInsn) -> architectura::ir::Fragment {
    let mut emitter = architectura::ir::RtlEmitter::new();
    let mut state = NoState;
    let mut ctx = LiftCtx {
        emitter: &mut emitter,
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
    let fragment = emitter.finish(control);
    fragment.validate().unwrap();
    fragment
}
fn replayed_finish(
    f: &LuaFunction,
    at: u64,
    e: &mut Environment,
    optimized: bool,
) -> Result<u64, Box<ReferenceExecution>> {
    let mut pc = at;
    for index in 0..12 {
        let i = f.instruction_at(pc).unwrap();
        if index > 0 && !i.is_synthetic() {
            return Ok(pc);
        }
        let mut fragment = captured(i);
        if optimized {
            fragment
                .optimize(architectura::ir::OptimizeConfig::default())
                .unwrap();
        }
        let mut recorder = architectura::record::ActionRecorder::new();
        let control = fragment.replay(&mut recorder).unwrap();
        let record = recorder.finish(control).unwrap();
        let wire = serde_json::to_vec(&record).unwrap();
        let loaded = architectura::record::RecordedInstruction::from_json_slice(&wire).unwrap();
        assert_eq!(record, loaded);
        let mut reference = ReferenceEmitter::new(e, ReferenceEmitterConfig::default());
        let control = fragment.replay(&mut reference).unwrap();
        let report = reference.finish_vm(Ok(control));
        let Ok(ReferenceCompletion::Control(control)) = &report.completion else {
            return Err(Box::new(report));
        };
        pc = destination(control, i.next_address());
    }
    panic!("replayed loop did not terminate");
}
#[test]
fn optimized_rtl_and_recording_keep_loop_fp_order_temporary_state_and_failure_prefixes() {
    for (v, pc, values) in [
        (Version::Lua53, 0x1000, mixed(6)),
        (Version::Lua54, 0x1000, mixed(3)),
        (
            Version::Lua54,
            0x1000,
            [integer(3), float(0.25), integer(-1), integer(99)],
        ),
        (
            Version::Lua53,
            0x1000,
            [integer(1), float(f64::INFINITY), integer(1), integer(99)],
        ),
        (
            Version::Lua54,
            0x1008,
            [float(1.0), float(3.0), float(1.0), integer(99)],
        ),
        (
            Version::LuaJit21,
            0x1008,
            [float(1.0), float(3.0), float(1.0), integer(99)],
        ),
    ] {
        let f = loop_function(v);
        for optimized in [false, true] {
            for reject in [None, Some(1), Some(3)] {
                let mut expected = Environment::new(&values);
                expected.reject_fp_at = reject;
                let direct = finish(&f, pc, &mut expected);
                let mut actual = Environment::new(&values);
                actual.reject_fp_at = reject;
                let replay = replayed_finish(&f, pc, &mut actual, optimized);
                assert_eq!(
                    direct.as_ref().ok(),
                    replay.as_ref().ok(),
                    "{v:?} optimized {optimized} reject {reject:?}: {:?}",
                    replay.as_ref().err().map(|r| &r.completion)
                );
                assert_eq!(direct.is_err(), replay.is_err());
                assert_eq!(
                    actual.events, expected.events,
                    "{v:?} optimized {optimized} reject {reject:?}"
                );
                for slot in 0..4 {
                    assert_eq!(actual.get(slot), expected.get(slot));
                }
                assert_eq!(
                    actual.state.register(LUA_LIMIT_TEMP),
                    expected.state.register(LUA_LIMIT_TEMP)
                );
            }
        }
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
