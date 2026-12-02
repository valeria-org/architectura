use super::metatables::attach;
use super::*;
use architectura::reference::BitVector;

const NAMES: [&[u8]; 14] = [
    b"__add", b"__sub", b"__mul", b"__mod", b"__pow", b"__div", b"__idiv", b"__band", b"__bor",
    b"__bxor", b"__shl", b"__shr", b"__unm", b"__bnot",
];
pub(super) fn code(v: Version, event: u64) -> Option<Code> {
    if v.is_luajit() {
        return Some(match event {
            6 => Code::LjAddvv,
            7 => Code::LjSubvv,
            8 => Code::LjMulvv,
            9 => Code::LjModvv,
            10 => Code::LjPow,
            11 => Code::LjDivvv,
            18 => Code::LjUnm,
            _ => return None,
        });
    }
    let code = [
        Code::Add,
        Code::Sub,
        Code::Mul,
        Code::Mod,
        Code::Pow,
        Code::Div,
        Code::Idiv,
        Code::Band,
        Code::Bor,
        Code::Bxor,
        Code::Shl,
        Code::Shr,
        Code::Unm,
        Code::Bnot,
    ][(event - 6) as usize];
    code.op_code(v).map(|_| code)
}
pub(super) fn sources() -> Vec<Vec<u8>> {
    let mut all: Vec<_> = NUMBERS[..4].iter().map(|s| s.to_vec()).collect();
    for bitops in [false, true] {
        for fr2 in [false, true] {
            all.push(jit_numbers(bitops, fr2));
        }
    }
    all
}
pub(super) fn vararg(v: Version) -> u32 {
    word(
        v,
        if v.is_luajit() {
            Code::LjVarg
        } else {
            Code::Vararg
        },
        if v == Version::Lua54 {
            &[0, 0, 4]
        } else {
            &[0, 4, 0]
        },
    )
}
pub(super) fn ret(v: Version) -> u32 {
    word(
        v,
        if v.is_luajit() {
            Code::LjRet1
        } else {
            Code::Return
        },
        &[0, 2, i64::from(v == Version::Lua54)][..if v.is_luajit() { 2 } else { 3 }],
    )
}
pub(super) fn program(v: Version, event: u64) -> Vec<u32> {
    let unary = event >= 18;
    let mut words = vec![
        vararg(v),
        word(
            v,
            code(v, event).unwrap(),
            &[0, 1, 2][..if unary { 2 } else { 3 }],
        ),
    ];
    if v == Version::Lua54 && !unary {
        words.push(word(v, Code::Mmbin, &[1, 2, event as i64, 0]));
    }
    words.push(ret(v));
    words
}

#[test]
fn guest_arithmetic_metamethod_resumes_after_yield() {
    for &source in &NUMBERS[1..] {
        let bytes = patched_root(source, |m| program(m.header().version, 6));
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let create = e.register_coroutine_create().unwrap();
        let resume = e.register_coroutine_resume().unwrap();
        let yield_function = e.register_coroutine_yield().unwrap();
        let left = e.runtime.heap.new_table().unwrap();
        let right = e.runtime.heap.new_table().unwrap();
        let result = e.runtime.heap.new_table().unwrap();
        attach(&mut e.runtime.heap, left, b"__add", yield_function);
        let thread = e.run(create, &[entry], RunConfig::default()).unwrap()[0];
        assert_eq!(
            e.run(
                resume,
                &[thread, FALSE_VALUE, left, right],
                RunConfig::default()
            )
            .unwrap(),
            vec![TRUE_VALUE, left, right],
            "{:?}",
            module.header().version
        );
        assert_eq!(
            e.run(resume, &[thread, result], RunConfig::default())
                .unwrap(),
            vec![TRUE_VALUE, result],
            "{:?}",
            module.header().version
        );
    }
}

#[test]
fn guest_arithmetic_coercion_fallback_resumes_after_yield() {
    for &source in &[NUMBERS[1], NUMBERS[2], NUMBERS[4]] {
        let bytes = patched_root(source, |m| program(m.header().version, 6));
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let create = e.register_coroutine_create().unwrap();
        let resume = e.register_coroutine_resume().unwrap();
        let yield_function = e.register_coroutine_yield().unwrap();
        let left = e.runtime.heap.intern(b"not a number").unwrap();
        let right = e.runtime.heap.new_table().unwrap();
        let result = e.runtime.heap.new_table().unwrap();
        attach(&mut e.runtime.heap, left, b"__add", yield_function);
        let thread = e.run(create, &[entry], RunConfig::default()).unwrap()[0];
        assert_eq!(
            e.run(
                resume,
                &[thread, FALSE_VALUE, left, right],
                RunConfig::default()
            )
            .unwrap(),
            vec![TRUE_VALUE, left, right],
            "{:?}",
            module.header().version
        );
        assert_eq!(
            e.run(resume, &[thread, result], RunConfig::default())
                .unwrap(),
            vec![TRUE_VALUE, result],
            "{:?}",
            module.header().version
        );
    }
}
fn get(e: &RuntimeEnvironment<'_, '_, ConcreteEnvironment>, key: i64) -> u128 {
    e.runtime
        .heap
        .raw_get(e.runtime.globals(), int(key))
        .unwrap()
}
fn set(e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>, key: i64, value: u128) {
    e.runtime
        .heap
        .raw_set(e.runtime.globals(), int(key), value)
        .unwrap();
}
fn spy(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    assert_eq!(args.len(), 2);
    set(e, 200, int(get(e, 200) as u64 as i64 + 1));
    set(e, 201, args[0]);
    set(e, 202, args[1]);
    Ok(vec![get(e, 210), TRUE_VALUE])
}
fn expected_args(e: &RuntimeEnvironment<'_, '_, ConcreteEnvironment>) -> [u128; 2] {
    [get(e, 201), get(e, 202)]
}
fn run(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    entry: u128,
    a: u128,
    b: u128,
) -> Result<Vec<u128>, EnvironmentError> {
    e.run(entry, &[FALSE_VALUE, a, b], RunConfig::default())
}
pub(super) fn slot(e: &ConcreteEnvironment, n: u64) -> u128 {
    let mut bytes = [0; 16];
    for (i, b) in bytes.iter_mut().enumerate() {
        *b = e
            .memory_byte(
                LUA_STATE_SPACE,
                &BitVector::from_u64(RunConfig::default().frame_base + n * 16 + i as u64, 64)
                    .unwrap(),
            )
            .unwrap();
    }
    u128::from_le_bytes(bytes)
}

#[test]
fn all_available_arithmetic_methods_choose_the_left_then_right_field_and_return_any_value() {
    for source in sources() {
        let initial = LuaModule::parse(&source).unwrap();
        let v = initial.header().version;
        for event in 6..=19 {
            if code(v, event).is_none() {
                continue;
            }
            let bytes = patched_root(&source, |_| program(v, event));
            let m = LuaModule::parse(&bytes).unwrap();
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let entry = r.load_root().unwrap();
            let a = r.heap.new_table().unwrap();
            let b = r.heap.new_table().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
            let method = e.register_native(spy).unwrap();
            let right = e.register_native(|_, _| Ok(vec![TRUE_VALUE])).unwrap();
            let mt = attach(&mut e.runtime.heap, a, NAMES[(event - 6) as usize], method);
            attach(&mut e.runtime.heap, b, NAMES[(event - 6) as usize], right);
            set(&mut e, 210, b);
            set(&mut e, 200, 0);
            assert_eq!(run(&mut e, entry, a, b).unwrap(), [b]);
            assert_eq!(get(&e, 200), int(1));
            assert_eq!(expected_args(&e), [a, if event >= 18 { a } else { b }]);
            let field = e.runtime.heap.intern(NAMES[(event - 6) as usize]).unwrap();
            e.runtime.heap.raw_set(mt, field, 0).unwrap();
            if event < 18 {
                assert_eq!(run(&mut e, entry, a, b).unwrap(), [TRUE_VALUE]);
            } else {
                run(&mut e, entry, a, b).unwrap_err();
                assert_eq!(
                    e.runtime.last_error,
                    Some(if event == 19 {
                        RuntimeError::BitwiseError
                    } else {
                        RuntimeError::ArithmeticError
                    })
                );
            }
        }
    }
}

#[test]
fn non_function_arithmetic_fields_resolve_call_and_false_suppresses_the_right_method() {
    for source in sources() {
        let bytes = patched_root(&source, |m| program(m.header().version, 6));
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let a = r.heap.new_table().unwrap();
        let b = r.heap.new_table().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        attach(&mut e.runtime.heap, a, b"__add", FALSE_VALUE);
        let right = e
            .register_native(|_, _| panic!("present left field wins"))
            .unwrap();
        attach(&mut e.runtime.heap, b, b"__add", right);
        run(&mut e, entry, a, b).unwrap_err();
        assert_eq!(e.runtime.last_error, Some(RuntimeError::TypeError));
        let callback = e
            .register_native(|_, args| {
                assert_eq!(args.len(), 3);
                assert_eq!(args[0], FALSE_VALUE);
                Ok(vec![])
            })
            .unwrap();
        attach(&mut e.runtime.heap, FALSE_VALUE, b"__call", callback);
        assert_eq!(run(&mut e, entry, a, b).unwrap(), [0]);
    }
}

#[test]
fn lua54_strings_use_actual_string_methods_instead_of_vm_numeric_coercion() {
    let bytes = patched_root(NUMBERS[3], |m| program(m.header().version, 6));
    let m = LuaModule::parse(&bytes).unwrap();
    let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let entry = r.load_root().unwrap();
    let a = r.heap.intern(b"12").unwrap();
    let b = r.heap.intern(b"3").unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    run(&mut e, entry, a, b).unwrap_err();
    assert_eq!(e.runtime.last_error, Some(RuntimeError::ArithmeticError));
    let callback = e.register_native(spy).unwrap();
    attach(&mut e.runtime.heap, a, b"__add", callback);
    set(&mut e, 210, FALSE_VALUE);
    assert_eq!(run(&mut e, entry, a, b).unwrap(), [FALSE_VALUE]);
    assert_eq!(expected_args(&e), [a, b]);
    assert_eq!(slot(&e.inner, 1), a);
    assert_eq!(slot(&e.inner, 2), b);
}

#[test]
fn legacy_string_coercion_requires_fp_and_jit_bit_operators_reject_objects() {
    for source in sources() {
        let initial = LuaModule::parse(&source).unwrap();
        let v = initial.header().version;
        if v == Version::Lua54 {
            continue;
        }
        let bytes = patched_root(&source, |_| program(v, 6));
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let s = r.heap.intern(b"12").unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let callback = e
            .register_native(|_, _| panic!("coercion precedes methods"))
            .unwrap();
        attach(&mut e.runtime.heap, s, b"__add", callback);
        let error = run(&mut e, entry, s, float(3.0)).unwrap_err();
        assert!(matches!(error, EnvironmentError::Unsupported { .. }));
        assert_eq!(slot(&e.inner, 0), FALSE_VALUE);
    }
    let source = jit_numbers(true, true);
    let bytes = patched_root(&source, |m| {
        let v = m.header().version;
        vec![vararg(v), word(v, Code::LjBand, &[0, 1, 2]), ret(v)]
    });
    let m = LuaModule::parse(&bytes).unwrap();
    let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let entry = r.load_root().unwrap();
    let a = r.heap.new_table().unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    let callback = e
        .register_native(|_, _| panic!("LuaJIT has no __band method"))
        .unwrap();
    attach(&mut e.runtime.heap, a, b"__band", callback);
    assert!(matches!(
        run(&mut e, entry, a, a).unwrap_err(),
        EnvironmentError::ArchitecturalFault { .. }
    ));
    assert_eq!(e.runtime.last_error, Some(RuntimeError::BitwiseError));
}

#[test]
fn failed_integer_conversion_tries_number_methods_and_reports_a_distinct_missing_method_error() {
    for &source in &NUMBERS[2..4] {
        for event in [13, 14, 15, 16, 17, 19] {
            let bytes = patched_root(source, |m| program(m.header().version, event));
            let m = LuaModule::parse(&bytes).unwrap();
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let entry = r.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
            for value in [float(0.5), float(f64::INFINITY), float(f64::NAN)] {
                run(&mut e, entry, value, int(1)).unwrap_err();
                assert_eq!(
                    e.runtime.last_error,
                    Some(RuntimeError::IntegerRepresentationError)
                );
            }
            let method = e.register_native(spy).unwrap();
            attach(
                &mut e.runtime.heap,
                float(0.5),
                NAMES[(event - 6) as usize],
                method,
            );
            set(&mut e, 210, FALSE_VALUE);
            assert_eq!(
                run(&mut e, entry, float(0.5), int(1)).unwrap(),
                [FALSE_VALUE]
            );
            assert_eq!(
                expected_args(&e),
                [float(0.5), if event == 19 { float(0.5) } else { int(1) }]
            );
            set(&mut e, 200, 0);
            let result = run(&mut e, entry, float(3.0), int(1)).unwrap();
            assert_eq!(get(&e, 200), 0);
            assert_eq!(result[0] >> 64, 2);
        }
    }
}

#[test]
fn integer_division_faults_do_not_invoke_methods_and_native_refusals_preserve_operands() {
    for &source in &NUMBERS[2..4] {
        for event in [9, 12] {
            let bytes = patched_root(source, |m| program(m.header().version, event));
            let m = LuaModule::parse(&bytes).unwrap();
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let entry = r.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
            let callback = e
                .register_native(|_, _| panic!("numeric fault precedes methods"))
                .unwrap();
            attach(
                &mut e.runtime.heap,
                int(1),
                NAMES[(event - 6) as usize],
                callback,
            );
            assert_eq!(
                run(&mut e, entry, int(1), int(0)).unwrap_err(),
                EnvironmentError::architectural_fault(architectura_core::FaultKind::software(
                    "LUA_INTEGER_DIVIDE_BY_ZERO"
                ))
            );
        }
    }
    for source in sources() {
        let bytes = patched_root(&source, |m| program(m.header().version, 6));
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let a = r.heap.new_table().unwrap();
        let b = r.heap.new_table().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let callback = e
            .register_native(|_, _| {
                Err(EnvironmentError::unsupported(
                    "test arithmetic method",
                    "refused",
                ))
            })
            .unwrap();
        attach(&mut e.runtime.heap, a, b"__add", callback);
        run(&mut e, entry, a, b).unwrap_err();
        assert_eq!(
            [slot(&e.inner, 0), slot(&e.inner, 1), slot(&e.inner, 2)],
            [FALSE_VALUE, a, b]
        );
        let report = e.runtime.last_failure.as_ref().unwrap();
        assert_eq!(report.frames.len(), 2);
        let f = report.frames.last().unwrap();
        assert_ne!(f.instruction, f.origin);
        assert!(f.execution.is_some());
        assert_eq!(e.runtime.active_frames().count(), 0);
    }
}

#[test]
fn lua54_immediate_companions_preserve_original_event_sign_and_operand_order() {
    for (opcode, c, event, b, flip) in [
        (Code::Addi, 122, 7, 132, 0),
        (Code::Addi, 130, 6, 130, 1),
        (Code::Shri, 122, 16, 132, 0),
        (Code::Shli, 130, 16, 130, 1),
    ] {
        let bytes = patched_root(NUMBERS[3], |m| {
            let v = m.header().version;
            vec![
                vararg(v),
                word(v, opcode, &[0, 1, c]),
                word(v, Code::Mmbini, &[1, b, event, flip]),
                ret(v),
            ]
        });
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let a = r.heap.new_table().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let callback = e.register_native(spy).unwrap();
        attach(
            &mut e.runtime.heap,
            a,
            NAMES[(event - 6) as usize],
            callback,
        );
        set(&mut e, 210, TRUE_VALUE);
        assert_eq!(run(&mut e, entry, a, 0).unwrap(), [TRUE_VALUE]);
        let imm = int(b - 127);
        assert_eq!(
            expected_args(&e),
            if flip == 1 { [imm, a] } else { [a, imm] }
        );
    }
}

#[test]
fn lua54_constant_companions_preserve_float_tags_and_commutative_flips() {
    for float_constant in [false, true] {
        let mut source = NUMBERS[3].to_vec();
        if !float_constant {
            let mut encoded = vec![19];
            encoded.extend(1.25f64.to_le_bytes());
            let sites: Vec<_> = source
                .windows(9)
                .enumerate()
                .filter(|(_, w)| *w == encoded)
                .map(|(i, _)| i)
                .collect();
            assert_eq!(sites.len(), 1);
            let at = sites[0];
            source[at] = 3;
            source[at + 1..at + 9].copy_from_slice(&123i64.to_le_bytes());
        }
        let bytes = patched_root(&source, |m| {
            let v = m.header().version;
            let k = m
                .constants(m.root_index())
                .unwrap()
                .values
                .iter()
                .position(|c| {
                    if float_constant {
                        c.boxed_bits() == Some(float(1.25))
                    } else {
                        c.boxed_bits() == Some(int(123))
                    }
                })
                .unwrap() as i64;
            let event = if float_constant { 11 } else { 6 };
            vec![
                vararg(v),
                word(
                    v,
                    if float_constant {
                        Code::Divk
                    } else {
                        Code::Addk
                    },
                    &[0, 1, k],
                ),
                word(v, Code::Mmbink, &[1, k, event, i64::from(!float_constant)]),
                ret(v),
            ]
        });
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let a = r.heap.new_table().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let method = e.register_native(spy).unwrap();
        attach(
            &mut e.runtime.heap,
            a,
            if float_constant { b"__div" } else { b"__add" },
            method,
        );
        set(&mut e, 210, TRUE_VALUE);
        assert_eq!(run(&mut e, entry, a, 0).unwrap(), [TRUE_VALUE]);
        assert_eq!(
            expected_args(&e),
            if float_constant {
                [a, float(1.25)]
            } else {
                [int(123), a]
            }
        );
    }
}

#[test]
fn base_type_methods_receive_nil_boolean_number_and_function_operands() {
    for source in sources() {
        let bytes = patched_root(&source, |m| program(m.header().version, 6));
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let b = r.heap.new_table().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let callback = e.register_native(spy).unwrap();
        for a in [0, FALSE_VALUE, TRUE_VALUE, float(1.25), entry, callback] {
            attach(&mut e.runtime.heap, a, b"__add", callback);
            set(&mut e, 210, FALSE_VALUE);
            assert_eq!(run(&mut e, entry, a, b).unwrap(), [FALSE_VALUE]);
            assert_eq!(expected_args(&e), [a, b]);
        }
    }
}

#[test]
fn lua_methods_execute_lifted_bodies_and_share_depth_and_value_limits() {
    for &source in COMMON {
        let initial = LuaModule::parse(source).unwrap();
        let v = initial.header().version;
        let (new, child) = first_child(&initial);
        let mut root = if v == Version::Lua54 {
            vec![word(v, Code::Varargprep, &[0])]
        } else {
            vec![]
        };
        root.extend(program(v, 6));
        let site =
            initial.prototypes()[initial.root_index()].code_offset() as u64 + root.len() as u64 * 4;
        root.push(new.instruction().encode().unwrap());
        root.extend(new.payload().iter().map(|i| i.encode().unwrap()));
        let mut body = if v == Version::Lua54 {
            vec![word(v, Code::Varargprep, &[1])]
        } else {
            vec![]
        };
        body.push(word(
            v,
            if v.is_luajit() {
                Code::LjVarg
            } else {
                Code::Vararg
            },
            if v == Version::Lua54 {
                &[1, 0, 2]
            } else {
                &[1, 2, 1]
            },
        ));
        body.push(word(
            v,
            if v.is_luajit() {
                Code::LjRet1
            } else {
                Code::Return
            },
            &[1, 2, if v == Version::Lua54 { 2 } else { 0 }][..if v.is_luajit() { 2 } else { 3 }],
        ));
        let bytes = patch_functions(source, &[(initial.root_index(), root), (child, body)]);
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        r.bind_activation(0x2000, entry).unwrap();
        let method = r
            .create_closure(0x2000, m.root_index(), child, site)
            .unwrap();
        let mut inner = ConcreteEnvironment::new();
        inner
            .initialize_memory_bytes(
                LUA_STATE_SPACE,
                &BitVector::from_u64(0x2000, 64).unwrap(),
                &vec![0; usize::from(m.prototypes()[m.root_index()].max_stack_size) * 16],
            )
            .unwrap();
        let mut e = RuntimeEnvironment::new(inner, r);
        e.close_upvalues(0x2000, m.root_index(), 0).unwrap();
        e.runtime.unbind_activation(0x2000).unwrap();
        let a = e.runtime.heap.new_table().unwrap();
        let b = e.runtime.heap.new_table().unwrap();
        attach(&mut e.runtime.heap, a, b"__add", method);
        assert_eq!(run(&mut e, entry, a, b).unwrap(), [b]);
        assert_eq!(e.runtime.last_run.unwrap().peak_depth, 2);
        e.run(
            entry,
            &[FALSE_VALUE, a, b],
            RunConfig {
                call_depth: 1,
                ..RunConfig::default()
            },
        )
        .unwrap_err();
        assert_eq!(e.runtime.last_error, Some(RuntimeError::CallDepthLimit));
        assert_eq!(e.runtime.active_frames().count(), 0);
        let oversized = e.register_native(|_, _| Ok(vec![0; 257])).unwrap();
        attach(&mut e.runtime.heap, a, b"__add", oversized);
        e.run(
            entry,
            &[FALSE_VALUE, a, b],
            RunConfig {
                values_per_frame: 256,
                ..RunConfig::default()
            },
        )
        .unwrap_err();
        assert_eq!(e.runtime.last_error, Some(RuntimeError::ValueLimit));
        assert_eq!(slot(&e.inner, 0), FALSE_VALUE);
    }
}

#[test]
fn legacy_rk_strings_resolve_actual_values_before_method_fallback() {
    for &source in &NUMBERS[..3] {
        let bytes = patched_root(source, |m| {
            let v = m.header().version;
            vec![
                vararg(v),
                word(v, Code::Add, &[0, 1, 256 + key_index(m)]),
                ret(v),
            ]
        });
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let a = r.heap.new_table().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let method = e
            .register_native(|e, args| {
                assert_eq!(args.len(), 2);
                assert_eq!(e.runtime.heap.string(args[1]).unwrap(), b"short");
                Ok(vec![TRUE_VALUE])
            })
            .unwrap();
        attach(&mut e.runtime.heap, a, b"__add", method);
        assert_eq!(run(&mut e, entry, a, 0).unwrap(), vec![TRUE_VALUE]);
    }
}

#[test]
fn jit_arithmetic_methods_preserve_serialized_byte_orders_and_both_frame_layouts() {
    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        for order in [flua::Endianness::Little, flua::Endianness::Big] {
            for fr2 in [false, true] {
                let words = [
                    word(v, Code::LjVarg, &[1, 3, 1]),
                    word(v, Code::LjAddvv, &[0, 1, 2]),
                    ret(v),
                ];
                let bytes = list_chunk::chunk(v, order, fr2, &words, 1);
                let m = LuaModule::parse(&bytes).unwrap();
                let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
                let entry = r.load_root().unwrap();
                let a = r.heap.new_table().unwrap();
                let b = r.heap.new_table().unwrap();
                let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
                let method = e.register_native(spy).unwrap();
                attach(&mut e.runtime.heap, a, b"__add", method);
                set(&mut e, 210, TRUE_VALUE);
                assert_eq!(run(&mut e, entry, a, b).unwrap(), [TRUE_VALUE]);
                assert_eq!(expected_args(&e), [a, b]);
            }
        }
    }
}

#[test]
fn destination_store_faults_keep_callback_effects_and_original_operand_slots() {
    use architectura::reference::{FaultInjectingEnvironment, MemoryAccessKind, NthMemoryFault};
    use std::num::NonZeroUsize;
    for source in sources() {
        let bytes = patched_root(&source, |m| program(m.header().version, 6));
        let m = LuaModule::parse(&bytes).unwrap();
        let ordinal = usize::from(m.prototypes()[m.root_index()].max_stack_size) + 4;
        let fault = architectura_core::FaultKind::software("LUA_TEST_ARITHMETIC_STORE");
        let inner = FaultInjectingEnvironment::new(
            ConcreteEnvironment::new(),
            NthMemoryFault::stores(NonZeroUsize::new(ordinal).unwrap(), fault),
        );
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let a = r.heap.new_table().unwrap();
        let b = r.heap.new_table().unwrap();
        let mut e = RuntimeEnvironment::new(inner, r);
        let method = e
            .register_native(|e, _| {
                e.runtime
                    .heap
                    .raw_set(e.runtime.globals(), int(250), TRUE_VALUE)
                    .unwrap();
                Ok(vec![TRUE_VALUE])
            })
            .unwrap();
        attach(&mut e.runtime.heap, a, b"__add", method);
        let error = e
            .run(entry, &[FALSE_VALUE, a, b], RunConfig::default())
            .unwrap_err();
        assert_eq!(
            error,
            EnvironmentError::architectural_memory_fault(fault, MemoryAccessKind::Store, ordinal)
        );
        assert_eq!(
            [
                slot(e.inner.inner(), 0),
                slot(e.inner.inner(), 1),
                slot(e.inner.inner(), 2)
            ],
            [FALSE_VALUE, a, b]
        );
        assert_eq!(
            e.runtime
                .heap
                .raw_get(e.runtime.globals(), int(250))
                .unwrap(),
            TRUE_VALUE
        );
        assert_eq!(e.runtime.last_failure.as_ref().unwrap().error, error);
        assert_eq!(e.runtime.active_frames().count(), 0);
    }
}

#[test]
fn register_companions_ignore_k_and_jit_methods_publish_their_actual_result_count() {
    let bytes = patched_root(NUMBERS[3], |m| {
        let v = m.header().version;
        vec![
            vararg(v),
            word(v, Code::Sub, &[0, 1, 2]),
            word(v, Code::Mmbin, &[1, 2, 7, 1]),
            ret(v),
        ]
    });
    let m = LuaModule::parse(&bytes).unwrap();
    let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let entry = r.load_root().unwrap();
    let a = r.heap.new_table().unwrap();
    let b = r.heap.new_table().unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    let method = e.register_native(spy).unwrap();
    attach(&mut e.runtime.heap, a, b"__sub", method);
    set(&mut e, 210, TRUE_VALUE);
    assert_eq!(run(&mut e, entry, a, b).unwrap(), [TRUE_VALUE]);
    assert_eq!(expected_args(&e), [a, b]);
    for bitops in [false, true] {
        for fr2 in [false, true] {
            let source = jit_numbers(bitops, fr2);
            let bytes = patched_root(&source, |m| {
                let v = m.header().version;
                let mut words = program(v, 6);
                words[0] = word(v, Code::LjVarg, &[0, 0, 0]);
                *words.last_mut().unwrap() = word(v, Code::LjRetm, &[0, 0]);
                words
            });
            let m = LuaModule::parse(&bytes).unwrap();
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let entry = r.load_root().unwrap();
            let a = r.heap.new_table().unwrap();
            let b = r.heap.new_table().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
            let method = e
                .register_native(|e, _| Ok(vec![TRUE_VALUE; get(e, 220) as u64 as usize]))
                .unwrap();
            attach(&mut e.runtime.heap, a, b"__add", method);
            for n in [0, 1, 3] {
                set(&mut e, 220, int(n));
                assert_eq!(
                    run(&mut e, entry, a, b).unwrap(),
                    [TRUE_VALUE, a, b][..n as usize]
                );
            }
        }
    }
}
