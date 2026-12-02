use architectura::lua::runtime::*;
use architectura::lua::{
    flua::{self, Code, Version},
    *,
};
use architectura::reference::*;
use architectura_core::*;

#[path = "support/power_environment.rs"]
mod power_environment;
#[path = "support/table_chunk.rs"]
mod table_chunk;

const FIXTURES: &[&[u8]] = &[
    include_bytes!("fixtures/common51.luac"),
    include_bytes!("fixtures/common52.luac"),
    include_bytes!("fixtures/common53.luac"),
    include_bytes!("fixtures/common54.luac"),
    include_bytes!("fixtures/common-luajit.luac"),
];
fn int(n: i64) -> u128 {
    INTEGER_TAG | u128::from(n as u64)
}
fn float(n: f64) -> u128 {
    FLOAT_TAG | u128::from(n.to_bits())
}

#[test]
fn luajit_x64_ffi_conversion_covers_signed_unsigned_and_invalid_boundaries() {
    let two63 = 9223372036854775808.0;
    let two64 = 18446744073709551616.0;
    for (number, unsigned, expected) in [
        (0.0, false, 0),
        (-0.0, true, 0),
        (-3.75, false, (-3i64) as u64),
        (-two63 + 1024.0, false, (i64::MIN + 1024) as u64),
        (-two63 - 2048.0, false, i64::MIN as u64),
        (two63, false, i64::MIN as u64),
        (f64::NAN, false, i64::MIN as u64),
        (f64::INFINITY, false, i64::MIN as u64),
        (two63, true, 1u64 << 63),
        (two64 - 4096.0, true, u64::MAX - 4095),
        (two64, true, 0),
        (two64 + 4096.0, true, 4096),
        (two64 + two63, true, i64::MIN as u64),
        (f64::NEG_INFINITY, true, i64::MIN as u64),
        (f64::NAN, true, i64::MIN as u64),
    ] {
        assert_eq!(
            x64_cdata_number_conversion(number, unsigned).unwrap(),
            expected,
            "number={number:?} unsigned={unsigned}"
        );
    }
}

#[test]
fn luajit_x64_ffi_fp_conversion_observes_status_and_retry_order() {
    use architectura_core::{FpExceptionFlags, FpOp, RoundMode};

    let mut fp = power_environment::Environment::default();
    assert_eq!(
        x64_cdata_number_conversion_with_fp(&mut fp, -3.75, false).unwrap(),
        (-3i64) as u64
    );
    assert_eq!(fp.requests.len(), 1);
    assert!(matches!(
        fp.requests[0],
        FloatingPointRequest::ToInteger {
            to_bits: 64,
            signed: true,
            round: RoundMode::Zero,
            ..
        }
    ));
    assert_eq!(fp.statuses, [FpExceptionFlags::INEXACT.bits()]);

    let mut fp = power_environment::Environment::default();
    assert_eq!(
        x64_cdata_number_conversion_with_fp(&mut fp, 9223372036854775808.0, true).unwrap(),
        1u64 << 63
    );
    assert!(matches!(
        fp.requests[0],
        FloatingPointRequest::ToInteger { .. }
    ));
    assert!(matches!(
        fp.requests[1],
        FloatingPointRequest::Binary {
            op: FpOp::Add,
            bits: 64,
            round: RoundMode::Nearest,
            ..
        }
    ));
    assert!(matches!(
        fp.requests[2],
        FloatingPointRequest::ToInteger { .. }
    ));
    assert_eq!(fp.statuses, [FpExceptionFlags::INVALID.bits(), 0, 0]);

    let mut fp = power_environment::Environment::default();
    assert_eq!(
        x64_cdata_number_conversion_with_fp(&mut fp, f64::NAN, true).unwrap(),
        i64::MIN as u64
    );
    assert_eq!(fp.requests.len(), 3);
    assert!(fp.statuses[0] & FpExceptionFlags::INVALID.bits() != 0);
    assert!(fp.statuses[2] & FpExceptionFlags::INVALID.bits() != 0);

    for rejected in 1..=3 {
        let mut fp = power_environment::Environment {
            reject_at: Some(rejected),
            ..Default::default()
        };
        assert!(matches!(
            x64_cdata_number_conversion_with_fp(&mut fp, 9223372036854775808.0, true),
            Err(EnvironmentError::Unsupported { surface, .. }) if surface == "test FP"
        ));
        assert_eq!(fp.requests.len(), rejected);
        assert_eq!(fp.statuses.len(), rejected - 1);
    }
}

#[test]
fn luajit_ffi_fp_conversion_flows_through_arithmetic_comparison_and_bitwise() {
    use architectura_core::{FpOp, RoundMode};

    fn bits_only_override(_: f64, _: bool) -> Result<u64, EnvironmentError> {
        Ok(0)
    }

    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        let words = [
            word(v, Code::LjKcdata, &[0, 0]),
            word(v, Code::LjKnum, &[1, 0]),
            word(v, Code::LjAddvv, &[2, 0, 1]),
            word(v, Code::LjRet1, &[2, 2]),
        ];
        let bytes = luajit_cdata_chunk(
            v,
            &words,
            &[CdataValue::Uint64(5)],
            &[9223372036854775808.0],
            3,
        );
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let callable = runtime.load_root().unwrap();
        let mut env = RuntimeEnvironment::new(power_environment::Environment::default(), runtime);
        env.cdata_number_conversion = Some(bits_only_override);
        env.cdata_number_conversion_with_fp = Some(x64_cdata_number_conversion_with_fp);
        let returned = env.run(callable, &[], RunConfig::default()).unwrap();
        assert_eq!(
            env.runtime.heap.cdata(returned[0]).unwrap(),
            CdataValue::Uint64((1u64 << 63) + 5)
        );
        assert!(matches!(
            env.inner.requests[0],
            FloatingPointRequest::ToInteger { .. }
        ));
        assert!(matches!(
            env.inner.requests[1],
            FloatingPointRequest::Binary {
                op: FpOp::Add,
                round: RoundMode::Nearest,
                ..
            }
        ));
        assert!(matches!(
            env.inner.requests[2],
            FloatingPointRequest::ToInteger { .. }
        ));
        assert_eq!(env.inner.requests.len(), 3);

        for rejected in 1..=3 {
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let callable = runtime.load_root().unwrap();
            let mut env = RuntimeEnvironment::new(
                power_environment::Environment {
                    reject_at: Some(rejected),
                    ..Default::default()
                },
                runtime,
            );
            env.cdata_number_conversion_with_fp = Some(x64_cdata_number_conversion_with_fp);
            let before = env.runtime.heap.object_count();
            assert!(matches!(
                env.run(callable, &[], RunConfig::default()),
                Err(EnvironmentError::Unsupported { surface, .. }) if surface == "test FP"
            ));
            assert_eq!(env.inner.requests.len(), rejected);
            // KCDATA materializes its input before the FP request. No result
            // cdata may be allocated after the rejected conversion step.
            assert_eq!(env.runtime.heap.object_count(), before + 1);
        }

        let words = [
            word(v, Code::LjKcdata, &[0, 0]),
            word(v, Code::LjKnum, &[1, 0]),
            word(v, Code::LjKpri, &[2, 1]),
            word(v, Code::LjKpri, &[3, 2]),
            word(v, Code::LjIseqv, &[0, 1]),
            word(v, Code::LjJmp, &[0, 1]),
            word(v, Code::LjRet1, &[2, 2]),
            word(v, Code::LjRet1, &[3, 2]),
        ];
        let bytes = luajit_cdata_chunk(
            v,
            &words,
            &[CdataValue::Uint64(1u64 << 63)],
            &[9223372036854775808.0],
            4,
        );
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let callable = runtime.load_root().unwrap();
        let mut env = RuntimeEnvironment::new(power_environment::Environment::default(), runtime);
        env.cdata_number_conversion_with_fp = Some(x64_cdata_number_conversion_with_fp);
        assert_eq!(
            env.run(callable, &[], RunConfig::default()).unwrap(),
            vec![TRUE_VALUE]
        );
        assert_eq!(env.inner.requests.len(), 3);

        if v != Version::LuaJit21BitOps {
            continue;
        }
        let words = [
            word(v, Code::LjKcdata, &[0, 0]),
            word(v, Code::LjKnum, &[1, 0]),
            word(v, Code::LjBshl, &[2, 0, 1]),
            word(v, Code::LjRet1, &[2, 2]),
        ];
        let bytes = luajit_cdata_chunk(v, &words, &[CdataValue::Int64(1)], &[1.9], 3);
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let callable = runtime.load_root().unwrap();
        let mut env = RuntimeEnvironment::new(power_environment::Environment::default(), runtime);
        env.cdata_number_conversion_with_fp = Some(x64_cdata_number_conversion_with_fp);
        let returned = env.run(callable, &[], RunConfig::default()).unwrap();
        assert_eq!(
            env.runtime.heap.cdata(returned[0]).unwrap(),
            CdataValue::Int64(2)
        );
        assert!(matches!(
            env.inner.requests[0],
            FloatingPointRequest::Binary { .. }
        ));
        assert!(matches!(
            env.inner.requests[1],
            FloatingPointRequest::ToInteger { .. }
        ));
        assert_eq!(env.inner.requests.len(), 2);
    }
}

#[test]
fn luajit_default_ffi_conversion_uses_target_fp_for_portable_values() {
    use architectura_core::RoundMode;

    for (cdata, number, expected, signed) in [
        (CdataValue::Int64(5), 2.9, CdataValue::Int64(7), true),
        (
            CdataValue::Uint64(5),
            9223372036854775808.0,
            CdataValue::Uint64((1u64 << 63) + 5),
            false,
        ),
    ] {
        let v = Version::LuaJit21;
        let words = [
            word(v, Code::LjKcdata, &[0, 0]),
            word(v, Code::LjKnum, &[1, 0]),
            word(v, Code::LjAddvv, &[2, 0, 1]),
            word(v, Code::LjRet1, &[2, 2]),
        ];
        let bytes = luajit_cdata_chunk(v, &words, &[cdata], &[number], 3);
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let callable = runtime.load_root().unwrap();
        let mut env = RuntimeEnvironment::new(power_environment::Environment::default(), runtime);
        let returned = env.run(callable, &[], RunConfig::default()).unwrap();
        assert_eq!(env.runtime.heap.cdata(returned[0]).unwrap(), expected);
        assert!(matches!(
            env.inner.requests.as_slice(),
            [FloatingPointRequest::ToInteger {
                to_bits: 64,
                signed: actual_signed,
                round: RoundMode::Zero,
                ..
            }] if *actual_signed == signed
        ));
        assert!(env.inner.statuses.is_empty());

        env.inner.reject_at = Some(2);
        assert!(matches!(
            env.run(callable, &[], RunConfig::default()),
            Err(EnvironmentError::Unsupported { surface, .. }) if surface == "test FP"
        ));
    }
}

#[test]
fn luajit_x64_int32_fp_conversion_covers_boundaries_status_and_refusal() {
    use architectura_core::{FpExceptionFlags, RoundMode};

    for (n, expected, status) in [
        (1.9, 1, FpExceptionFlags::INEXACT),
        (-0.0, 0, FpExceptionFlags::NONE),
        (f64::from(i32::MIN), i32::MIN, FpExceptionFlags::NONE),
        (2147483648.0, i32::MIN, FpExceptionFlags::INVALID),
        (f64::NAN, i32::MIN, FpExceptionFlags::INVALID),
        (f64::INFINITY, i32::MIN, FpExceptionFlags::INVALID),
    ] {
        let mut fp = power_environment::Environment::default();
        assert_eq!(
            x64_jit_int32_from_float_with_fp(&mut fp, n).unwrap(),
            expected
        );
        assert!(matches!(
            fp.requests.as_slice(),
            [FloatingPointRequest::ToInteger {
                to_bits: 32,
                signed: true,
                round: RoundMode::Zero,
                ..
            }]
        ));
        assert_eq!(fp.statuses, [status.bits()]);
    }
    let mut fp = power_environment::Environment {
        reject_at: Some(1),
        ..Default::default()
    };
    assert!(matches!(
        x64_jit_int32_from_float_with_fp(&mut fp, 1.9),
        Err(EnvironmentError::Unsupported { surface, .. }) if surface == "test FP"
    ));
    assert_eq!(fp.requests.len(), 1);
    assert!(fp.statuses.is_empty());
}

#[test]
fn luajit_int32_fp_conversion_flows_through_ipairs_and_istype() {
    use architectura_core::FpExceptionFlags;

    fn bits_only_override(_: f64) -> Result<i32, EnvironmentError> {
        Ok(42)
    }
    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        let words = [word(v, Code::LjRet0, &[0, 1])];
        let bytes = luajit_cdata_chunk(v, &words, &[], &[], 2);
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let table = runtime.heap.new_table().unwrap();
        runtime.heap.raw_set(table, int(2), TRUE_VALUE).unwrap();
        let mut env = RuntimeEnvironment::new(power_environment::Environment::default(), runtime);
        env.luajit_iterator_index_conversion = Some(bits_only_override);
        env.luajit_iterator_index_conversion_with_fp = Some(x64_jit_int32_from_float_with_fp);
        let ipairs = env.register_ipairs().unwrap();
        let aux = env.run(ipairs, &[table], RunConfig::default()).unwrap()[0];
        assert!(matches!(
            env.inner.requests.as_slice(),
            [FloatingPointRequest::FromInteger { to_bits: 64, .. }]
        ));
        assert_eq!(
            env.run(aux, &[table, float(1.9)], RunConfig::default())
                .unwrap(),
            vec![float(2.0), TRUE_VALUE]
        );
        assert_eq!(env.inner.requests.len(), 3);
        assert_eq!(env.inner.statuses, [FpExceptionFlags::INEXACT.bits()]);
        assert_eq!(
            env.run(aux, &[table, int(1)], RunConfig::default())
                .unwrap(),
            vec![float(2.0), TRUE_VALUE]
        );
        assert_eq!(env.inner.requests.len(), 4);
        assert!(env
            .run(aux, &[table, float(f64::NAN)], RunConfig::default())
            .unwrap()
            .is_empty());
        assert_eq!(env.inner.requests.len(), 6);
        assert_eq!(env.inner.statuses[1], FpExceptionFlags::INVALID.bits());
        env.inner.reject_at = Some(7);
        assert!(matches!(
            env.run(aux, &[table, float(1.9)], RunConfig::default()),
            Err(EnvironmentError::Unsupported { surface, .. }) if surface == "test FP"
        ));
        assert_eq!(env.inner.requests.len(), 7);
        assert_eq!(env.inner.statuses.len(), 2);

        let words = [
            word(v, Code::LjKnum, &[0, 0]),
            word(v, Code::LjIstype, &[0, 14]),
            word(v, Code::LjRet1, &[0, 2]),
        ];
        let bytes = luajit_cdata_chunk(v, &words, &[], &[1.9], 2);
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        let mut env = RuntimeEnvironment::new(power_environment::Environment::default(), runtime);
        env.luajit_dualnum = true;
        env.luajit_iterator_index_conversion = Some(bits_only_override);
        env.luajit_iterator_index_conversion_with_fp = Some(x64_jit_int32_from_float_with_fp);
        assert_eq!(
            env.run(entry, &[], RunConfig::default()).unwrap(),
            vec![int(1)]
        );
        assert_eq!(env.inner.requests.len(), 1);
        assert_eq!(env.inner.statuses, [FpExceptionFlags::INEXACT.bits()]);
        env.inner.reject_at = Some(2);
        assert!(matches!(
            env.run(entry, &[], RunConfig::default()),
            Err(EnvironmentError::Unsupported { surface, .. }) if surface == "test FP"
        ));
        assert_eq!(env.inner.requests.len(), 2);
        assert_eq!(env.inner.statuses.len(), 1);
    }
}

#[test]
fn luajit_default_iterator_conversion_uses_target_fp() {
    let v = Version::LuaJit21;
    let words = [
        word(v, Code::LjKnum, &[0, 0]),
        word(v, Code::LjIstype, &[0, 14]),
        word(v, Code::LjRet1, &[0, 2]),
    ];
    let bytes = luajit_cdata_chunk(v, &words, &[], &[1.9], 2);
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let mut env = RuntimeEnvironment::new(power_environment::Environment::default(), runtime);
    env.luajit_dualnum = true;
    assert_eq!(
        env.run(entry, &[], RunConfig::default()).unwrap(),
        vec![int(1)]
    );
    assert!(matches!(
        env.inner.requests.as_slice(),
        [FloatingPointRequest::ToInteger {
            to_bits: 32,
            signed: true,
            ..
        }]
    ));
    assert!(env.inner.statuses.is_empty());
    env.inner.reject_at = Some(2);
    assert!(matches!(
        env.run(entry, &[], RunConfig::default()),
        Err(EnvironmentError::Unsupported { surface, .. }) if surface == "test FP"
    ));
}
fn word(v: Version, code: Code, fields: &[i64]) -> u32 {
    let mut i = flua::decode_word(v, u32::from(code.op_code(v).unwrap().opcode), 0);
    for (n, &value) in fields.iter().enumerate() {
        assert!(i.set_field(n as u32, value));
    }
    i.encode().unwrap()
}
fn sequence(m: &LuaModule<'_>, words: &[u32]) -> LuaFunction {
    sequence_in(m, m.root_index(), words)
}
fn sequence_in(m: &LuaModule<'_>, index: usize, words: &[u32]) -> LuaFunction {
    let v = m.header().version;
    let p = &m.prototypes()[index];
    let ret = if v.is_luajit() {
        word(v, Code::LjRet0, &[0, 1])
    } else {
        word(
            v,
            Code::Return,
            &[
                0,
                1,
                i64::from(v == Version::Lua54 && p.is_vararg) * (i64::from(p.num_params) + 1),
            ],
        )
    };
    let mut bytes = m.bytes().to_vec();
    let start = usize::from(v == Version::Lua54 && p.is_vararg);
    assert!(words.len() <= p.instructions().len() - start);
    for i in start..p.instructions().len() {
        let w = words.get(i - start).copied().unwrap_or(ret);
        let at = p.code_offset() + 4 * i;
        bytes[at..at + 4].copy_from_slice(&w.to_le_bytes());
    }
    LuaModule::parse(&bytes)
        .unwrap()
        .decode_function(index)
        .unwrap()
}
fn test_insns(f: &LuaFunction) -> &[LuaInsn] {
    let instructions = f.instructions();
    if instructions
        .first()
        .is_some_and(|i| i.opcode() == Code::Varargprep)
    {
        &instructions[1..]
    } else {
        instructions
    }
}
fn test_original(f: &LuaFunction) -> impl Iterator<Item = &LuaInsn> {
    f.original_instructions().skip(usize::from(
        f.instructions()
            .first()
            .is_some_and(|i| i.opcode() == Code::Varargprep),
    ))
}
fn state(values: &[u128]) -> ConcreteEnvironment {
    let mut state = ConcreteEnvironment::new();
    state
        .set_register(LUA_FRAME, BitVector::from_u64(0x2000, 64).unwrap())
        .unwrap();
    for (i, v) in values.iter().enumerate() {
        set(&mut state, i, *v);
    }
    state
}
fn set(e: &mut ConcreteEnvironment, index: usize, value: u128) {
    e.initialize_memory_bytes(
        LUA_STATE_SPACE,
        &BitVector::from_u64(0x2000 + index as u64 * 16, 64).unwrap(),
        &value.to_le_bytes(),
    )
    .unwrap();
}
fn get(e: &ConcreteEnvironment, index: usize) -> u128 {
    let mut bytes = [0; 16];
    for (i, b) in bytes.iter_mut().enumerate() {
        *b = e
            .memory_byte(
                LUA_STATE_SPACE,
                &BitVector::from_u64(0x2000 + index as u64 * 16 + i as u64, 64).unwrap(),
            )
            .unwrap();
    }
    u128::from_le_bytes(bytes)
}
fn execute<E: ReferenceEnvironment>(
    i: &LuaInsn,
    e: &mut RuntimeEnvironment<'_, '_, E>,
) -> ReferenceExecution {
    let mut emitter = ReferenceEmitter::new(e, ReferenceEmitterConfig::default());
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
    let result = lift(&mut ctx, i);
    emitter.finish_vm(result)
}
fn normal(i: &LuaInsn, e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>) {
    let result = execute(i, e);
    assert!(
        matches!(result.completion, Ok(ReferenceCompletion::Control(_))),
        "{:?}: {:?}",
        i.opcode(),
        result.completion
    );
}

fn through_helpers<E: ReferenceEnvironment>(
    f: &LuaFunction,
    original: &LuaInsn,
    e: &mut RuntimeEnvironment<'_, '_, E>,
) {
    let mut pc = original.address();
    for _ in 0..8 {
        let i = f.instruction_at(pc).unwrap();
        let execution = execute(i, e);
        let Ok(ReferenceCompletion::Control(control)) = execution.completion else {
            panic!("{:?}", execution.completion)
        };
        let edges = control.edges().unwrap();
        let edge = edges
            .successors()
            .iter()
            .find(|edge| match edge.guard() {
                ControlGuard::Always | ControlGuard::SelectorDefault { .. } => true,
                ControlGuard::SelectorEquals { selector, value } => {
                    selector.limbs() == value.limbs()
                }
                guard => panic!("unexpected guard: {guard:?}"),
            })
            .unwrap();
        pc = match edge.destination() {
            ControlDestination::Target(ControlTarget::Direct(pc)) => *pc,
            ControlDestination::Target(ControlTarget::NextInstruction) => i.next_address(),
            target => panic!("unexpected target: {target:?}"),
        };
        if pc == original.next_address() {
            return;
        }
        assert!(f.instruction_at(pc).unwrap().is_synthetic());
    }
    panic!("helper chain did not finish");
}

fn power_sequence(m: &LuaModule<'_>) -> LuaFunction {
    let v = m.header().version;
    let mut words = vec![word(
        v,
        if v.is_luajit() {
            Code::LjPow
        } else {
            Code::Pow
        },
        &[0, 1, 2, 0][..if v == Version::Lua54 { 4 } else { 3 }],
    )];
    if v == Version::Lua54 {
        words.push(word(v, Code::Mmbin, &[1, 2, 10, 0]));
    }
    sequence(m, &words)
}

#[test]
fn lua51_binary32_constants_load_as_exact_binary64_values() {
    for big in [false, true] {
        let put = |out: &mut Vec<u8>, value: u64, n: usize| {
            let encoded = if big {
                value.to_be_bytes()
            } else {
                value.to_le_bytes()
            };
            out.extend_from_slice(if big {
                &encoded[8 - n..]
            } else {
                &encoded[..n]
            });
        };
        for value in [1.25f32, -0.0f32, f32::from_bits(1), f32::INFINITY] {
            let mut bytes = vec![27, b'L', b'u', b'a', 0x51, 0, u8::from(!big), 4, 8, 4, 4, 0];
            put(&mut bytes, 0, 8); // source name
            put(&mut bytes, 0, 4); // first line
            put(&mut bytes, 0, 4); // last line
            bytes.extend([0, 0, 0, 2]); // upvalues, parameters, vararg, frame
            put(&mut bytes, 2, 4);
            put(
                &mut bytes,
                u64::from(word(Version::Lua51, Code::Loadk, &[0, 0])),
                4,
            );
            put(
                &mut bytes,
                u64::from(word(Version::Lua51, Code::Return, &[0, 2, 0])),
                4,
            );
            put(&mut bytes, 1, 4);
            bytes.push(3); // number constant
            put(&mut bytes, u64::from(value.to_bits()), 4);
            for _ in 0..4 {
                put(&mut bytes, 0, 4);
            }
            let module = LuaModule::parse(&bytes).unwrap();
            assert_eq!(
                module.constants(module.root_index()).unwrap().values[0],
                LuaConstant::Number {
                    bits: u64::from(value.to_bits()),
                    width: 32
                }
            );
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            assert_eq!(
                runtime.constant(module.root_index(), 0).unwrap(),
                float(value as f64)
            );
            let callable = runtime.load_root().unwrap();
            let mut env = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            assert_eq!(
                env.run(callable, &[], RunConfig::default()).unwrap(),
                vec![float(value as f64)],
                "big={big} bits={:08x}",
                value.to_bits()
            );
        }
    }
}

fn binary32_chunk(
    version: Version,
    parameters: u8,
    frame: u8,
    instructions: &[u32],
    constants: &[f32],
) -> Vec<u8> {
    assert!(matches!(version, Version::Lua51 | Version::Lua52));
    let mut bytes = vec![
        27,
        b'L',
        b'u',
        b'a',
        if version == Version::Lua51 {
            0x51
        } else {
            0x52
        },
        0,
        1,
        4,
        8,
        4,
        4,
        0,
    ];
    if version == Version::Lua52 {
        bytes.extend(b"\x19\x93\r\n\x1a\n");
    } else {
        bytes.extend([0u8; 8]); // absent source name
    }
    bytes.extend([0u8; 8]); // line range
    if version == Version::Lua51 {
        bytes.push(0); // upvalue count
    }
    bytes.extend([parameters, 0, frame]);
    bytes.extend((instructions.len() as u32).to_le_bytes());
    for &instruction in instructions {
        bytes.extend(instruction.to_le_bytes());
    }
    bytes.extend((constants.len() as u32).to_le_bytes());
    for &value in constants {
        bytes.push(3);
        bytes.extend(value.to_bits().to_le_bytes());
    }
    bytes.extend(0u32.to_le_bytes()); // children
    if version == Version::Lua52 {
        bytes.extend([0u8; 12]); // captures and absent source name
    }
    bytes.extend([0u8; 12]); // stripped debug arrays
    bytes
}

#[test]
fn puc_binary32_loaded_constants_use_binary32_arithmetic_in_the_runtime_driver() {
    for version in [Version::Lua51, Version::Lua52] {
        let bytes = binary32_chunk(
            version,
            0,
            3,
            &[
                word(version, Code::Loadk, &[1, 0]),
                word(version, Code::Loadk, &[2, 1]),
                word(version, Code::Add, &[0, 1, 2]),
                word(version, Code::Return, &[0, 2, 0]),
            ],
            &[16_777_216.0, 1.0],
        );
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let callable = runtime.load_root().unwrap();
        let mut env = RuntimeEnvironment::new(
            power_environment::Environment::from(ConcreteEnvironment::new()),
            runtime,
        );
        assert_eq!(
            env.run(callable, &[], RunConfig::default()).unwrap(),
            vec![float(16_777_216.0)],
            "{version:?}"
        );
        assert_eq!(env.inner.requests.len(), 4);
    }
}

#[test]
fn puc_binary32_numeric_strings_run_through_narrow_arithmetic_and_loop_coercion() {
    for version in [Version::Lua51, Version::Lua52] {
        for (code, left_text, right_text, expected) in [
            (
                Code::Add,
                b"16777216".as_slice(),
                b"1".as_slice(),
                16_777_216.0f32,
            ),
            (Code::Sub, b"1.5", b"2", -0.5f32),
            (Code::Mul, b"1.5", b"2", 3.0f32),
            (Code::Div, b"1", b"3", 1.0f32 / 3.0f32),
            (
                Code::Mod,
                b"1",
                b"0.1",
                (1.0f64 - 10.0 * f64::from(0.1f32)) as f32,
            ),
            (Code::Pow, b"2", b"3", 8.0f32),
            (
                Code::Add,
                b"1.0000000596046447753906250000000000000001",
                b"0",
                1.0f32,
            ),
            (Code::Unm, b"1.5", b"", -1.5f32),
        ] {
            let unary = code == Code::Unm;
            let fields = if unary { &[0, 0][..] } else { &[0, 0, 1][..] };
            let arithmetic = binary32_chunk(
                version,
                if unary { 1 } else { 2 },
                2,
                &[
                    word(version, code, fields),
                    word(version, Code::Return, &[0, 2, 0]),
                ],
                &[],
            );
            let module = LuaModule::parse(&arithmetic).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let callable = runtime.load_root().unwrap();
            let left = runtime.heap.intern(left_text).unwrap();
            let mut arguments = vec![left];
            if !unary {
                arguments.push(runtime.heap.intern(right_text).unwrap());
            }
            let mut env = RuntimeEnvironment::new(
                power_environment::Environment::from(ConcreteEnvironment::new()),
                runtime,
            );
            assert_eq!(
                env.run(callable, &arguments, RunConfig::default()).unwrap(),
                vec![float(expected as f64)],
                "{version:?} {code:?}"
            );
            assert!(env.inner.requests.iter().any(|request| matches!(
                request,
                FloatingPointRequest::Convert {
                    from_bits: 64,
                    to_bits: 32,
                    ..
                }
            )));
        }

        let loop_chunk = binary32_chunk(
            version,
            3,
            4,
            &[
                word(version, Code::Forprep, &[0, 1]),
                word(version, Code::Return, &[3, 2, 0]),
                word(version, Code::Forloop, &[0, -2]),
                word(version, Code::Return, &[0, 1, 0]),
            ],
            &[],
        );
        let module = LuaModule::parse(&loop_chunk).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let callable = runtime.load_root().unwrap();
        let initial = runtime.heap.intern(b"16777217").unwrap();
        let limit = runtime.heap.intern(b"16777217").unwrap();
        let step = runtime.heap.intern(b"1").unwrap();
        let mut env = RuntimeEnvironment::new(
            power_environment::Environment::from(ConcreteEnvironment::new()),
            runtime,
        );
        assert_eq!(
            env.run(callable, &[initial, limit, step], RunConfig::default())
                .unwrap(),
            vec![float(16_777_216.0)],
            "{version:?}"
        );
        assert!(
            env.inner
                .requests
                .iter()
                .filter(|request| matches!(
                    request,
                    FloatingPointRequest::Convert {
                        from_bits: 64,
                        to_bits: 32,
                        ..
                    }
                ))
                .count()
                >= 3
        );
        env.inner.requests.clear();
        env.inner.reject_at = Some(1);
        let error = env
            .run(callable, &[initial, limit, step], RunConfig::default())
            .unwrap_err();
        assert!(error.to_string().contains("refused"));
        let mut bytes = [0; 16];
        for (offset, byte) in bytes.iter_mut().enumerate() {
            *byte = env
                .inner
                .state
                .memory_byte(
                    LUA_STATE_SPACE,
                    &BitVector::from_u64(RunConfig::default().frame_base + offset as u64, 64)
                        .unwrap(),
                )
                .unwrap();
        }
        assert_eq!(u128::from_le_bytes(bytes), initial);
    }
}

#[test]
fn puc_binary32_concat_formats_promoted_float_and_calls_object_method() {
    fn target_formatter(version: Version, value: u128) -> Result<Vec<u8>, EnvironmentError> {
        assert!(matches!(version, Version::Lua51 | Version::Lua52));
        assert_eq!(value, float(f64::from(f32::from_bits(0x3f80_0001))));
        Ok(b"target".to_vec())
    }
    for version in [Version::Lua51, Version::Lua52] {
        let bytes = binary32_chunk(
            version,
            2,
            3,
            &[
                word(version, Code::Concat, &[2, 0, 1]),
                word(version, Code::Return, &[2, 2, 0]),
            ],
            &[],
        );
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let callable = runtime.load_root().unwrap();
        let suffix = runtime.heap.intern(b"-x").unwrap();
        let number = float(f64::from(f32::from_bits(0x3f80_0001)));
        let mut env = RuntimeEnvironment::new(
            power_environment::Environment::from(ConcreteEnvironment::new()),
            runtime,
        );
        let result = env
            .run(callable, &[number, suffix], RunConfig::default())
            .unwrap();
        assert_eq!(
            env.runtime.heap.string(result[0]).unwrap(),
            b"1.0000001192093-x"
        );

        env.number_string = target_formatter;
        let result = env
            .run(callable, &[number, suffix], RunConfig::default())
            .unwrap();
        assert_eq!(env.runtime.heap.string(result[0]).unwrap(), b"target-x");
        assert_eq!(env.inner.requests.len(), 4);

        let object = env.runtime.heap.new_table().unwrap();
        let metatable = env.runtime.heap.new_table().unwrap();
        let method = env.register_native(|_, _| Ok(vec![TRUE_VALUE])).unwrap();
        let name = env.runtime.heap.intern(b"__concat").unwrap();
        env.runtime.heap.raw_set(metatable, name, method).unwrap();
        env.runtime.heap.set_metatable(object, metatable).unwrap();
        assert_eq!(
            env.run(callable, &[object, suffix], RunConfig::default())
                .unwrap(),
            vec![TRUE_VALUE],
            "{version:?}"
        );

        let mut integral_bytes = bytes.clone();
        integral_bytes[11] = 1;
        let integral_module = LuaModule::parse(&integral_bytes).unwrap();
        let mut integral_runtime =
            LuaRuntime::new(&integral_module, HeapLimits::default()).unwrap();
        let integral_callable = integral_runtime.load_root().unwrap();
        let prefix = integral_runtime.heap.intern(b"i").unwrap();
        let suffix = integral_runtime.heap.intern(b"-x").unwrap();
        let mut integral_env =
            RuntimeEnvironment::new(ConcreteEnvironment::new(), integral_runtime);
        let result = integral_env
            .run(integral_callable, &[prefix, suffix], RunConfig::default())
            .unwrap();
        assert_eq!(integral_env.runtime.heap.string(result[0]).unwrap(), b"i-x");
    }
}

#[test]
fn single_number_length_routes_preserve_layout_and_metamethod_results() {
    for version in [Version::Lua51, Version::Lua52] {
        let bytes = binary32_chunk(
            version,
            1,
            2,
            &[
                word(version, Code::Len, &[1, 0]),
                word(version, Code::Return, &[1, 2, 0]),
            ],
            &[],
        );
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let callable = runtime.load_root().unwrap();
        let string = runtime.heap.intern(b"a\0b").unwrap();
        let table = runtime.heap.new_table().unwrap();
        for key in [1, 2] {
            runtime.heap.raw_set(table, int(key), FALSE_VALUE).unwrap();
        }
        let mut env = RuntimeEnvironment::new(
            power_environment::Environment::from(ConcreteEnvironment::new()),
            runtime,
        );
        for (value, expected) in [(string, 3.0f64), (table, 2.0f64)] {
            env.inner.requests.clear();
            assert_eq!(
                env.run(callable, &[value], RunConfig::default()).unwrap(),
                vec![float(expected)],
                "{version:?}"
            );
            assert!(matches!(
                &env.inner.requests[..],
                [
                    FloatingPointRequest::FromInteger {
                        to_bits: 32,
                        signed: false,
                        ..
                    },
                    FloatingPointRequest::Convert {
                        from_bits: 32,
                        to_bits: 64,
                        ..
                    }
                ]
            ));
        }
        if version == Version::Lua52 {
            let metatable = env.runtime.heap.new_table().unwrap();
            let method = env.register_native(|_, _| Ok(vec![TRUE_VALUE])).unwrap();
            let name = env.runtime.heap.intern(b"__len").unwrap();
            env.runtime.heap.raw_set(metatable, name, method).unwrap();
            env.runtime.heap.set_metatable(table, metatable).unwrap();
            env.inner.requests.clear();
            assert_eq!(
                env.run(callable, &[table], RunConfig::default()).unwrap(),
                vec![TRUE_VALUE]
            );
            assert!(env.inner.requests.is_empty());
        }

        for width in [4, 8] {
            let mut integral_bytes = bytes.clone();
            integral_bytes[10] = width;
            integral_bytes[11] = 1;
            let integral_module = LuaModule::parse(&integral_bytes).unwrap();
            let mut integral_runtime =
                LuaRuntime::new(&integral_module, HeapLimits::default()).unwrap();
            let integral_callable = integral_runtime.load_root().unwrap();
            let string = integral_runtime.heap.intern(b"a\0b").unwrap();
            let mut integral_env =
                RuntimeEnvironment::new(ConcreteEnvironment::new(), integral_runtime);
            assert_eq!(
                integral_env
                    .run(integral_callable, &[string], RunConfig::default())
                    .unwrap(),
                vec![int(3)],
                "{version:?} integral {width}"
            );
        }
    }
}

#[test]
fn binary32_length_rounds_above_exact_integer_range_and_refusal_keeps_destination() {
    let version = Version::Lua51;
    let bytes = binary32_chunk(
        version,
        1,
        2,
        &[
            word(version, Code::Len, &[1, 0]),
            word(version, Code::Return, &[1, 2, 0]),
        ],
        &[],
    );
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(
        &module,
        HeapLimits {
            string_bytes: 17_000_000,
            ..HeapLimits::default()
        },
    )
    .unwrap();
    let callable = runtime.load_root().unwrap();
    let large = runtime.heap.intern(&vec![b'x'; 16_777_217]).unwrap();
    let mut env = RuntimeEnvironment::new(
        power_environment::Environment::from(ConcreteEnvironment::new()),
        runtime,
    );
    assert_eq!(
        env.run(callable, &[large], RunConfig::default()).unwrap(),
        vec![float(16_777_216.0)]
    );
    let mut small_runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let small_callable = small_runtime.load_root().unwrap();
    let small = small_runtime.heap.intern(b"abc").unwrap();
    let mut refused = RuntimeEnvironment::new(
        power_environment::Environment::from(ConcreteEnvironment::new()),
        small_runtime,
    );
    refused.inner.reject_at = Some(1);
    let error = refused
        .run(small_callable, &[small], RunConfig::default())
        .unwrap_err();
    assert!(error.to_string().contains("refused"));
    let mut slot = [0; 16];
    for (offset, byte) in slot.iter_mut().enumerate() {
        *byte = refused
            .inner
            .state
            .memory_byte(
                LUA_STATE_SPACE,
                &BitVector::from_u64(RunConfig::default().frame_base + 16 + offset as u64, 64)
                    .unwrap(),
            )
            .unwrap();
    }
    assert_eq!(u128::from_le_bytes(slot), 0);
}

#[test]
fn puc_binary32_coercion_rejects_integer_parser_results() {
    for version in [Version::Lua51, Version::Lua52] {
        let bytes = binary32_chunk(
            version,
            2,
            2,
            &[
                word(version, Code::Add, &[0, 0, 1]),
                word(version, Code::Return, &[0, 2, 0]),
            ],
            &[],
        );
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let callable = runtime.load_root().unwrap();
        let left = runtime.heap.intern(b"1").unwrap();
        let mut env = RuntimeEnvironment::new(
            power_environment::Environment::from(ConcreteEnvironment::new()),
            runtime,
        );
        env.string_number = |_, _| Ok(Some(int(1)));
        let error = env
            .run(callable, &[left, float(2.0)], RunConfig::default())
            .unwrap_err();
        assert!(error
            .to_string()
            .contains("scanner result disagrees with the chunk number layout"));
        assert!(env.inner.requests.is_empty());
    }
}

#[test]
fn puc_binary32_nonnumeric_arithmetic_can_call_a_method() {
    for version in [Version::Lua51, Version::Lua52] {
        for (code, method_name) in [
            (Code::Add, b"__add".as_slice()),
            (Code::Mod, b"__mod".as_slice()),
            (Code::Pow, b"__pow".as_slice()),
        ] {
            let bytes = binary32_chunk(
                version,
                2,
                2,
                &[
                    word(version, code, &[0, 0, 1]),
                    word(version, Code::Return, &[0, 2, 0]),
                ],
                &[],
            );
            let module = LuaModule::parse(&bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let callable = runtime.load_root().unwrap();
            let object = runtime.heap.new_table().unwrap();
            let mut env = RuntimeEnvironment::new(
                power_environment::Environment::from(ConcreteEnvironment::new()),
                runtime,
            );
            let method = env.register_native(|_, _| Ok(vec![TRUE_VALUE])).unwrap();
            let metatable = env.runtime.heap.new_table().unwrap();
            let name = env.runtime.heap.intern(method_name).unwrap();
            env.runtime.heap.raw_set(metatable, name, method).unwrap();
            env.runtime.heap.set_metatable(object, metatable).unwrap();
            assert_eq!(
                env.run(callable, &[object, float(2.0)], RunConfig::default())
                    .unwrap(),
                vec![TRUE_VALUE],
                "{version:?} {code:?}"
            );
            assert!(env.inner.requests.is_empty());
        }
    }
}

#[test]
fn table_redirects_execute_without_a_driver_but_function_methods_require_an_active_run() {
    let m = LuaModule::parse(FIXTURES[3]).unwrap();
    let f = sequence(&m, &[word(Version::Lua54, Code::Gettable, &[0, 1, 2])]);
    let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let a = runtime.heap.new_table().unwrap();
    let b = runtime.heap.new_table().unwrap();
    let mt = runtime.heap.new_table().unwrap();
    let key = runtime.heap.intern(b"__index").unwrap();
    runtime.heap.raw_set(mt, key, b).unwrap();
    runtime.heap.raw_set(b, FALSE_VALUE, TRUE_VALUE).unwrap();
    runtime.heap.set_metatable(a, mt).unwrap();
    let mut e = RuntimeEnvironment::new(state(&[int(91), a, FALSE_VALUE]), runtime);
    normal(test_original(&f).next().unwrap(), &mut e);
    assert_eq!(get(&e.inner, 0), TRUE_VALUE);
    let callback = e
        .register_native(|_, _| panic!("no driver: callback must not run"))
        .unwrap();
    e.runtime.heap.raw_set(mt, key, callback).unwrap();
    set(&mut e.inner, 0, int(91));
    let result = execute(test_original(&f).next().unwrap(), &mut e);
    assert!(result
        .completion
        .unwrap_err()
        .to_string()
        .contains("an active run is required"));
    assert_eq!(get(&e.inner, 0), int(91));
}

#[test]
fn lua54_immediate_table_indices_preserve_unsigned_keys_constants_and_redirects() {
    let m = LuaModule::parse(FIXTURES[3]).unwrap();
    let (constant, expected) = m
        .constants(m.root_index())
        .unwrap()
        .values
        .iter()
        .enumerate()
        .find_map(|(i, k)| k.boxed_bits().map(|v| (i, v)))
        .unwrap();
    for index in [0, 255] {
        for use_constant in [false, true] {
            let f = sequence(
                &m,
                &[
                    word(
                        Version::Lua54,
                        Code::Seti,
                        &[
                            0,
                            index,
                            if use_constant { constant as i64 } else { 1 },
                            i64::from(use_constant),
                        ],
                    ),
                    word(Version::Lua54, Code::Geti, &[1, 0, index]),
                ],
            );
            let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let a = runtime.heap.new_table().unwrap();
            let b = runtime.heap.new_table().unwrap();
            let mt = runtime.heap.new_table().unwrap();
            for name in [b"__index".as_slice(), b"__newindex"] {
                let key = runtime.heap.intern(name).unwrap();
                runtime.heap.raw_set(mt, key, b).unwrap();
            }
            runtime.heap.set_metatable(a, mt).unwrap();
            let mut e = RuntimeEnvironment::new(state(&[a, TRUE_VALUE]), runtime);
            for instruction in test_original(&f).take(2) {
                normal(instruction, &mut e);
            }
            let value = if use_constant { expected } else { TRUE_VALUE };
            assert_eq!(get(&e.inner, 1), value);
            assert_eq!(e.runtime.heap.raw_get(b, int(index)).unwrap(), value);
            assert_eq!(e.runtime.heap.raw_get(a, int(index)).unwrap(), 0);
        }
    }
}

#[test]
fn raw_lengths_execute_without_a_driver_and_length_methods_require_an_active_run() {
    for &source in FIXTURES {
        let m = LuaModule::parse(source).unwrap();
        let v = m.header().version;
        let f = sequence(
            &m,
            &[word(
                v,
                if v.is_luajit() {
                    Code::LjLen
                } else {
                    Code::Len
                },
                &[0, 1],
            )],
        );
        let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let string = runtime.heap.intern(b"a\0b").unwrap();
        let table = runtime.heap.new_table().unwrap();
        runtime.heap.raw_set(table, int(1), FALSE_VALUE).unwrap();
        runtime.heap.raw_set(table, int(3), TRUE_VALUE).unwrap();
        let mut e = RuntimeEnvironment::new(
            power_environment::Environment::from(state(&[int(91), string])),
            runtime,
        );
        for (value, n) in [(string, 3), (table, 1)] {
            set(&mut e.inner.state, 0, int(91));
            set(&mut e.inner.state, 1, value);
            through_helpers(&f, &test_insns(&f)[0], &mut e);
            assert_eq!(
                get(&e.inner.state, 0),
                if matches!(v, Version::Lua53 | Version::Lua54) {
                    int(n)
                } else {
                    float(n as f64)
                }
            );
        }
        e.table_border = Some(Box::new(|_, _| Ok(3)));
        set(&mut e.inner.state, 0, int(91));
        set(&mut e.inner.state, 1, table);
        through_helpers(&f, &test_insns(&f)[0], &mut e);
        assert_eq!(
            get(&e.inner.state, 0),
            if matches!(v, Version::Lua53 | Version::Lua54) {
                int(3)
            } else {
                float(3.0)
            }
        );
        let callback = e
            .register_native(|_, _| panic!("no driver: callback must not run"))
            .unwrap();
        let mt = e.runtime.heap.new_table().unwrap();
        let field = e.runtime.heap.intern(b"__len").unwrap();
        e.runtime.heap.raw_set(mt, field, callback).unwrap();
        e.runtime.heap.set_metatable(FALSE_VALUE, mt).unwrap();
        set(&mut e.inner.state, 0, int(91));
        set(&mut e.inner.state, 1, FALSE_VALUE);
        let helper = f
            .instructions()
            .iter()
            .find(|i| i.route().as_str() == "OBJECT_LENGTH")
            .unwrap();
        let execution = execute(helper, &mut e);
        assert!(execution
            .completion
            .unwrap_err()
            .to_string()
            .contains("an active run is required"));
        assert_eq!(get(&e.inner.state, 0), int(91));
    }
}

#[test]
fn primitive_concat_runs_without_a_driver_but_method_calls_require_one() {
    for &source in FIXTURES {
        let m = LuaModule::parse(source).unwrap();
        let v = m.header().version;
        let fields = if v == Version::Lua54 {
            vec![0, 2]
        } else {
            vec![2, 0, 1]
        };
        let dst = if v == Version::Lua54 { 0 } else { 2 };
        let f = sequence(
            &m,
            &[word(
                v,
                if v.is_luajit() {
                    Code::LjCat
                } else {
                    Code::Concat
                },
                &fields,
            )],
        );
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let a = r.heap.intern(b"a\0").unwrap();
        let b = r.heap.intern(b"b").unwrap();
        let table = r.heap.new_table().unwrap();
        let mut e = RuntimeEnvironment::new(state(&[a, b, int(91)]), r);
        normal(&test_insns(&f)[0], &mut e);
        assert_eq!(e.runtime.heap.string(get(&e.inner, dst)).unwrap(), b"a\0b");
        let native = e
            .register_native(|_, _| panic!("a driver is required"))
            .unwrap();
        let mt = e.runtime.heap.new_table().unwrap();
        let field = e.runtime.heap.intern(b"__concat").unwrap();
        e.runtime.heap.raw_set(mt, field, native).unwrap();
        e.runtime.heap.set_metatable(table, mt).unwrap();
        set(&mut e.inner, 0, table);
        set(&mut e.inner, 1, b);
        set(&mut e.inner, 2, int(91));
        let execution = execute(&test_insns(&f)[0], &mut e);
        assert!(execution
            .completion
            .unwrap_err()
            .to_string()
            .contains("an active run is required"));
        assert_eq!(
            get(&e.inner, dst),
            if v == Version::Lua54 { table } else { int(91) }
        );
    }
}

#[test]
fn arithmetic_method_services_require_an_active_driver_before_invoking_a_callback() {
    for &source in FIXTURES {
        let m = LuaModule::parse(source).unwrap();
        let v = m.header().version;
        let mut words = vec![word(
            v,
            if v.is_luajit() {
                Code::LjAddvv
            } else {
                Code::Add
            },
            &[0, 1, 2],
        )];
        if v == Version::Lua54 {
            words.push(word(v, Code::Mmbin, &[1, 2, 6, 0]));
        }
        let f = sequence(&m, &words);
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let a = r.heap.new_table().unwrap();
        let b = r.heap.new_table().unwrap();
        let mut e = RuntimeEnvironment::new(state(&[int(91), a, b]), r);
        let method = e
            .register_native(|_, _| panic!("an active driver is required"))
            .unwrap();
        let mt = e.runtime.heap.new_table().unwrap();
        let field = e.runtime.heap.intern(b"__add").unwrap();
        e.runtime.heap.raw_set(mt, field, method).unwrap();
        e.runtime.heap.set_metatable(a, mt).unwrap();
        let method = f
            .instructions()
            .iter()
            .find(|i| i.route() == LuaRoute::ArithmeticMethod)
            .unwrap();
        let execution = execute(method, &mut e);
        assert!(execution
            .completion
            .unwrap_err()
            .to_string()
            .contains("an active run is required"));
        assert_eq!(get(&e.inner, 0), int(91));
    }
}

#[test]
fn host_power_backend_executes_ieee_special_cases_through_lifted_routes() {
    for &source in FIXTURES
        .iter()
        .chain([include_bytes!("fixtures/bitops-luajit.luac").as_slice()].iter())
    {
        let m = LuaModule::parse(source).unwrap();
        let f = power_sequence(&m);
        for (a, b, expected) in [
            (2.0, 3.0, 8.0),
            (-2.0, 3.0, -8.0),
            (4.0, 0.5, 2.0),
            (-0.0, 3.0, -0.0),
            (-0.0, 2.0, 0.0),
            (-0.0, -3.0, f64::NEG_INFINITY),
            (-0.0, -2.0, f64::INFINITY),
            (f64::NAN, 0.0, 1.0),
            (1.0, f64::NAN, 1.0),
            (-1.0, 0.5, f64::NAN),
            (f64::NEG_INFINITY, -3.0, -0.0),
            (f64::INFINITY, 0.0, 1.0),
            (2.0, -1074.0, f64::from_bits(1)),
            (2.0, -1075.0, 0.0),
            (2.0, 1024.0, f64::INFINITY),
        ] {
            let runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let mut e = RuntimeEnvironment::new(
                power_environment::Environment::from(state(&[int(91), float(a), float(b)])),
                runtime,
            );
            through_helpers(&f, &test_insns(&f)[0], &mut e);
            let value = get(&e.inner.state, 0);
            assert_eq!(value >> 64, 3);
            if expected.is_nan() {
                assert!(f64::from_bits(value as u64).is_nan());
            } else {
                assert_eq!(value, float(expected), "{:?}: {a}^{b}", m.header().version);
            }
        }
        if m.header().version == Version::Lua54 {
            let runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let mut e = RuntimeEnvironment::new(
                power_environment::Environment::from(state(&[int(91), int(7), int(2)])),
                runtime,
            );
            e.power = |_, _| panic!("mixed square must use the FP binding");
            through_helpers(&f, &test_insns(&f)[0], &mut e);
            assert_eq!(get(&e.inner.state, 0), float(49.0));
            assert_eq!(e.inner.requests.len(), 4);
        }
    }
}

#[test]
fn power_library_binding_is_called_once_and_faults_do_not_publish_results() {
    static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    fn target(a: u64, b: u64) -> Result<u64, EnvironmentError> {
        assert_eq!((a, b), (2.0f64.to_bits(), 3.0f64.to_bits()));
        CALLS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(0x7ff8_0123_4567_89ab)
    }
    fn refusing(_a: u64, _b: u64) -> Result<u64, EnvironmentError> {
        Err(EnvironmentError::unsupported("target power", "unavailable"))
    }
    fn faulting(_a: u64, _b: u64) -> Result<u64, EnvironmentError> {
        Err(EnvironmentError::architectural_fault(FaultKind::software(
            "POWER_BACKEND_FAULT",
        )))
    }
    let m = LuaModule::parse(FIXTURES[3]).unwrap();
    let f = power_sequence(&m);
    let runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let mut memory = state(&[]);
    set(&mut memory, 1, float(2.0));
    set(&mut memory, 2, float(3.0));
    let mut e = RuntimeEnvironment::new(power_environment::Environment::from(memory), runtime);
    e.power = target;
    through_helpers(&f, &test_insns(&f)[0], &mut e);
    assert_eq!(
        get(&e.inner.state, 0),
        FLOAT_TAG | u128::from(0x7ff8_0123_4567_89abu64)
    );
    assert_eq!(CALLS.load(std::sync::atomic::Ordering::SeqCst), 1);
    let fast = f
        .instructions()
        .iter()
        .find(|i| i.route() == LuaRoute::PowerLibrary)
        .unwrap();
    set(&mut e.inner.state, 0, int(91));
    e.power = refusing;
    assert!(execute(fast, &mut e).completion.is_err());
    assert_eq!(get(&e.inner.state, 0), int(91));
    e.power = faulting;
    assert!(matches!(
        execute(fast, &mut e).completion,
        Ok(ReferenceCompletion::ArchitecturalExit(_))
    ));
    assert_eq!(get(&e.inner.state, 0), int(91));
    assert_eq!(e.runtime.heap.object_count(), 1);
}

#[test]
fn heap_is_bounded_and_keeps_stable_interned_handles() {
    let mut heap = LuaHeap::new(HeapLimits::default()).unwrap();
    let a = heap.intern(b"a\0b").unwrap();
    assert_eq!(heap.intern(b"a\0b").unwrap(), a);
    assert_eq!(heap.string(a).unwrap(), b"a\0b");
    assert_eq!(heap.object_count(), 1);
}

#[test]
fn compiler_table_templates_duplicate_with_fresh_identity_and_nil_markers() {
    let m = LuaModule::parse(FIXTURES[4]).unwrap();
    let p = m.root_index();
    let f = m.decode_function(p).unwrap();
    let duplicate = f
        .original_instructions()
        .find(|i| i.opcode() == Code::LjTdup)
        .unwrap();
    let LuaConstant::Table(template) =
        &m.constants(p).unwrap().values[duplicate.instruction().d().unwrap() as usize]
    else {
        panic!("TDUP must reference a table template");
    };
    let hash_slots = if template.hash.is_empty() {
        0
    } else {
        template.hash.len().max(2).next_power_of_two()
    };
    let template_slots = template.array.len() + hash_slots;
    let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let first = runtime
        .duplicate_table(p, duplicate.instruction().d().unwrap() as usize)
        .unwrap();
    assert_eq!(runtime.heap.table_slot_count(), template_slots);
    let mut e = RuntimeEnvironment::new(state(&[]), runtime);
    normal(duplicate, &mut e);
    let second = get(&e.inner, duplicate.instruction().a().unwrap() as usize);
    assert_eq!(e.runtime.heap.table_slot_count(), 2 * template_slots);
    assert_ne!(first, second);
    for table in [first, second] {
        for i in 1..=3 {
            assert_eq!(
                e.runtime.heap.raw_get(table, float(i as f64)).unwrap(),
                float(i as f64)
            );
        }
        let enabled = e.runtime.heap.intern(b"enabled").unwrap();
        let label = e.runtime.heap.intern(b"label").unwrap();
        assert_eq!(e.runtime.heap.raw_get(table, enabled).unwrap(), TRUE_VALUE);
        assert_eq!(e.runtime.heap.raw_get(table, label).unwrap(), 0);
    }
    e.runtime.heap.raw_set(first, int(1), FALSE_VALUE).unwrap();
    assert_eq!(e.runtime.heap.raw_get(second, int(1)).unwrap(), float(1.0));
}

#[test]
fn template_admission_preflights_strings_entries_and_invalid_keys_without_mutation() {
    let template = LuaTableTemplate {
        array: vec![LuaConstant::Nil, LuaConstant::String(b"binary\0value")],
        hash: vec![
            (LuaConstant::String(b"name"), LuaConstant::Boolean(false)),
            (
                LuaConstant::Number {
                    bits: 1.0f64.to_bits(),
                    width: 64,
                },
                LuaConstant::Boolean(true),
            ),
        ],
        bytes: &[],
    };
    for limits in [
        HeapLimits {
            objects: 2,
            ..HeapLimits::default()
        },
        HeapLimits {
            string_bytes: 3,
            ..HeapLimits::default()
        },
        HeapLimits {
            table_entries: 1,
            ..HeapLimits::default()
        },
    ] {
        let mut heap = LuaHeap::new(limits).unwrap();
        assert!(heap.duplicate_template(&template).is_err());
        assert_eq!(heap.object_count(), 0);
        assert_eq!(heap.table_entry_count(), 0);
    }
    let mut heap = LuaHeap::new(HeapLimits {
        objects: 3,
        string_bytes: 16,
        table_entries: 2,
    })
    .unwrap();
    let table = heap.duplicate_template(&template).unwrap();
    assert_eq!(heap.object_count(), 3);
    assert_eq!(heap.table_entry_count(), 2);
    assert_eq!(heap.table_slot_count(), 4);
    assert_eq!(heap.raw_get(table, int(1)).unwrap(), TRUE_VALUE);
    let key = heap.intern(b"name").unwrap();
    assert_eq!(heap.raw_get(table, key).unwrap(), FALSE_VALUE);
    for key in [
        LuaConstant::Nil,
        LuaConstant::Number {
            bits: f64::NAN.to_bits(),
            width: 64,
        },
    ] {
        let bad = LuaTableTemplate {
            array: vec![LuaConstant::String(b"new")],
            hash: vec![(key, LuaConstant::Boolean(true))],
            bytes: &[],
        };
        let mut fresh = LuaHeap::new(HeapLimits::default()).unwrap();
        assert_eq!(
            fresh.duplicate_template(&bad),
            Err(RuntimeError::InvalidKey)
        );
        assert_eq!(fresh.object_count(), 0);
        assert_eq!(fresh.table_entry_count(), 0);
    }
}

#[test]
fn luajit_template_empty_capacity_preflights_and_survives_clear_and_gc() {
    let template = LuaTableTemplate {
        array: vec![
            LuaConstant::Nil,
            LuaConstant::Nil,
            LuaConstant::Boolean(true),
        ],
        hash: vec![
            (LuaConstant::String(b"a"), LuaConstant::Nil),
            (LuaConstant::String(b"b"), LuaConstant::Boolean(false)),
            (LuaConstant::String(b"c"), LuaConstant::Nil),
        ],
        bytes: &[],
    };
    let mut limited = LuaHeap::new(HeapLimits {
        table_entries: 3,
        ..HeapLimits::default()
    })
    .unwrap();
    assert_eq!(
        limited.duplicate_template(&template),
        Err(RuntimeError::TableSlotLimit)
    );
    assert_eq!(limited.object_count(), 0);
    assert_eq!(limited.table_entry_count(), 0);
    assert_eq!(limited.table_slot_count(), 0);

    let module = LuaModule::parse(FIXTURES[4]).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let table = runtime.heap.duplicate_template(&template).unwrap();
    assert_eq!(runtime.heap.table_entry_count(), 2);
    assert_eq!(runtime.heap.table_slot_count(), 7);
    runtime.heap.raw_set(table, int(1), int(17)).unwrap();
    assert_eq!(runtime.heap.table_slot_count(), 7);
    runtime.heap.clear_table(table).unwrap();
    assert_eq!(runtime.heap.table_entry_count(), 0);
    assert_eq!(runtime.heap.table_slot_count(), 7);
    let root = runtime.heap.root(table).unwrap();
    let mut environment = RuntimeEnvironment::new(state(&[]), runtime);
    environment.collect_garbage(&[]).unwrap();
    assert_eq!(environment.runtime.heap.table_slot_count(), 7);
    environment.runtime.heap.release_root(root).unwrap();
    environment.collect_garbage(&[]).unwrap();
    assert_eq!(environment.runtime.heap.table_slot_count(), 0);
}

#[test]
fn exposed_template_self_references_keep_an_explicit_runtime_boundary() {
    let template = LuaTableTemplate {
        array: vec![LuaConstant::Boolean(true)],
        hash: vec![(LuaConstant::Number { bits: 0, width: 64 }, LuaConstant::Nil)],
        bytes: &[],
    };
    let mut heap = LuaHeap::new(HeapLimits::default()).unwrap();
    assert_eq!(
        heap.duplicate_template(&template),
        Err(RuntimeError::UnsupportedConstant)
    );
    assert_eq!(heap.object_count(), 0);
    assert_eq!(heap.table_entry_count(), 0);
}

#[test]
fn serialized_table_templates_execute_with_binary_strings_zero_keys_and_raw_double_bits() {
    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        for order in [flua::Endianness::Little, flua::Endianness::Big] {
            // array[0]=false, array[1]=-7, array[2]=-0; hash["a\0b"]=NaN.
            let nan = 0x7ff8000012345678u64;
            let mut serialized = vec![1, 3, 1, 1, 3];
            table_chunk::uleb(-7i32 as u32, &mut serialized);
            serialized.push(4);
            table_chunk::uleb(0, &mut serialized);
            table_chunk::uleb(0x80000000, &mut serialized);
            serialized.extend([8, b'a', 0, b'b', 4]);
            table_chunk::uleb(nan as u32, &mut serialized);
            table_chunk::uleb((nan >> 32) as u32, &mut serialized);
            let bytes = table_chunk::table_chunk(v, order, &serialized);
            let m = LuaModule::parse(&bytes).unwrap();
            let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            let table = e.run(entry, &[], RunConfig::default()).unwrap()[0];
            assert_eq!(e.runtime.heap.raw_get(table, int(0)).unwrap(), FALSE_VALUE);
            assert_eq!(e.runtime.heap.raw_get(table, int(1)).unwrap(), float(-7.0));
            assert_eq!(e.runtime.heap.raw_get(table, int(2)).unwrap(), float(-0.0));
            let key = e.runtime.heap.intern(b"a\0b").unwrap();
            assert_eq!(
                e.runtime.heap.raw_get(table, key).unwrap(),
                FLOAT_TAG | u128::from(nan)
            );
        }
    }
}

#[test]
fn numeric_table_keys_preserve_integer_precision_and_lua_equivalence() {
    let mut h = LuaHeap::new(HeapLimits::default()).unwrap();
    let t = h.new_table().unwrap();
    h.raw_set(t, int(0), TRUE_VALUE).unwrap();
    assert_eq!(h.raw_get(t, float(-0.0)).unwrap(), TRUE_VALUE);
    h.raw_set(t, float(3.0), int(7)).unwrap();
    assert_eq!(h.raw_get(t, int(3)).unwrap(), int(7));
    h.raw_set(t, int(i64::MAX), int(11)).unwrap();
    h.raw_set(t, float(9223372036854775808.0), int(12)).unwrap();
    assert_eq!(h.raw_get(t, int(i64::MAX)).unwrap(), int(11));
    assert_eq!(h.raw_get(t, float(9223372036854775808.0)).unwrap(), int(12));
    h.raw_set(t, int(i64::MIN), int(13)).unwrap();
    assert_eq!(
        h.raw_get(t, float(-9223372036854775808.0)).unwrap(),
        int(13)
    );
    assert_eq!(h.raw_get(t, FALSE_VALUE).unwrap(), 0);
    for key in [
        0,
        float(f64::NAN),
        float(f64::from_bits(0xfff8_0000_0000_0001)),
    ] {
        assert_eq!(h.raw_get(t, key).unwrap(), 0);
        assert_eq!(h.raw_set(t, key, TRUE_VALUE), Err(RuntimeError::InvalidKey));
    }
    h.raw_set(t, float(3.0), 0).unwrap();
    assert_eq!(h.raw_get(t, int(3)).unwrap(), 0);
}

#[test]
fn heap_limits_and_foreign_or_forged_handles_fail_without_mutation() {
    let mut h = LuaHeap::new(HeapLimits {
        objects: 3,
        string_bytes: 3,
        table_entries: 1,
    })
    .unwrap();
    let t = h.new_table().unwrap();
    let s = h.intern(b"a\0b").unwrap();
    assert_eq!(h.intern(b"a\0b").unwrap(), s);
    assert_eq!(h.intern(b"x"), Err(RuntimeError::StringLimit));
    h.raw_set(t, s, TRUE_VALUE).unwrap();
    assert_eq!(
        h.raw_set(t, int(1), FALSE_VALUE),
        Err(RuntimeError::TableEntryLimit)
    );
    h.raw_set(t, s, FALSE_VALUE).unwrap(); // replacing does not consume budget
    assert_eq!(h.raw_get(t, s).unwrap(), FALSE_VALUE);
    h.raw_set(t, s, 0).unwrap();
    h.raw_set(t, int(1), TRUE_VALUE).unwrap();
    assert_eq!(h.table_entry_count(), 1);
    let other = h.new_table().unwrap();
    assert_ne!(other, t);
    assert_eq!(h.new_table(), Err(RuntimeError::ObjectLimit));
    let mut foreign = LuaHeap::new(HeapLimits::default()).unwrap();
    let foreign_table = foreign.new_table().unwrap();
    for bad in [
        foreign_table,
        STRING_TAG | (t as u64 as u128),
        TABLE_TAG | u128::from(t as u64 + 999),
    ] {
        assert_eq!(h.raw_set(t, int(1), bad), Err(RuntimeError::InvalidHandle));
    }
    assert_eq!(h.raw_get(t, int(1)).unwrap(), TRUE_VALUE);
    for bad in [1, FALSE_VALUE | 2, 99u128 << 64] {
        assert_eq!(h.validate(bad), Err(RuntimeError::InvalidValue));
    }
}

#[test]
fn real_compiler_string_constants_execute_with_the_object_adapter() {
    for bytes in FIXTURES.iter().copied().chain([
        include_bytes!("fixtures/numbers51.luac").as_slice(),
        include_bytes!("fixtures/numbers52.luac").as_slice(),
        include_bytes!("fixtures/numbers53.luac").as_slice(),
        include_bytes!("fixtures/numbers54.luac").as_slice(),
        include_bytes!("fixtures/numbers-luajit.luac").as_slice(),
    ]) {
        let m = LuaModule::parse(bytes).unwrap();
        let runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(state(&[0; 256]), runtime);
        let mut loaded = 0;
        for p in 0..m.prototypes().len() {
            let f = m.decode_function(p).unwrap();
            for i in f
                .original_instructions()
                .filter(|i| i.route() == LuaRoute::Object(object::ObjectRoute::Constant))
            {
                normal(i, &mut e);
                let raw = i.instruction();
                let k = if raw.version().is_luajit() {
                    raw.d().unwrap()
                } else if raw.code() == Code::Loadkx {
                    i.payload()[0].ax().unwrap()
                } else {
                    raw.bx().unwrap()
                };
                let LuaConstant::String(expected) = &m.constants(p).unwrap().values[k as usize]
                else {
                    panic!("non-string constant route");
                };
                assert_eq!(
                    e.runtime
                        .heap
                        .string(get(&e.inner, raw.a().unwrap() as usize))
                        .unwrap(),
                    *expected
                );
                loaded += 1;
            }
        }
        assert!(loaded > 0);
    }
}

#[test]
fn table_register_forms_execute_in_every_dialect_and_preserve_false() {
    for &bytes in FIXTURES {
        let m = LuaModule::parse(bytes).unwrap();
        let v = m.header().version;
        let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let key = runtime.heap.intern(b"field\0key").unwrap();
        let mut e = RuntimeEnvironment::new(state(&[0, key, FALSE_VALUE, int(99), 0]), runtime);
        let new = word(
            v,
            if v.is_luajit() {
                Code::LjTnew
            } else {
                Code::Newtable
            },
            &[0, 0],
        );
        let mut words = vec![new];
        if v == Version::Lua54 {
            words.push(word(v, Code::Extraarg, &[0]));
        }
        if v.is_luajit() {
            words.extend([
                word(v, Code::LjTsetv, &[2, 0, 1]),
                word(v, Code::LjTgetv, &[3, 0, 1]),
            ]);
        } else {
            words.extend([
                word(v, Code::Settable, &[0, 1, 2]),
                word(v, Code::Gettable, &[3, 0, 1]),
            ]);
        }
        let f = sequence(&m, &words);
        for i in test_original(&f).take(3) {
            normal(i, &mut e);
        }
        let table = get(&e.inner, 0);
        assert_eq!(e.runtime.heap.raw_get(table, key).unwrap(), FALSE_VALUE);
        assert_eq!(get(&e.inner, 3), FALSE_VALUE);
        assert_eq!(e.runtime.last_error, None);
    }
}

#[test]
fn newtable_capacity_hints_reserve_slots_in_every_dialect() {
    for &bytes in FIXTURES {
        let module = LuaModule::parse(bytes).unwrap();
        let version = module.header().version;
        let words = if version.is_luajit() {
            vec![word(version, Code::LjTnew, &[0, (2 << 11) | 9])]
        } else if version == Version::Lua54 {
            vec![
                word(version, Code::Newtable, &[0, 3, 9, 0]),
                word(version, Code::Extraarg, &[0]),
            ]
        } else {
            vec![word(version, Code::Newtable, &[0, 9, 3])]
        };
        let function = sequence(&module, &words);
        let mut environment = RuntimeEnvironment::new(
            state(&[int(91)]),
            LuaRuntime::new(&module, HeapLimits::default()).unwrap(),
        );
        let before = environment.runtime.heap.table_slot_count();
        normal(&test_insns(&function)[0], &mut environment);
        let table = get(&environment.inner, 0);
        assert_eq!(
            environment.runtime.heap.table_slot_count(),
            before + 13,
            "{version:?}"
        );
        environment
            .runtime
            .heap
            .raw_set(table, int(1), int(42))
            .unwrap();
        assert_eq!(environment.runtime.heap.table_slot_count(), before + 13);

        let mut limited = RuntimeEnvironment::new(
            state(&[int(91)]),
            LuaRuntime::new(
                &module,
                HeapLimits {
                    table_entries: 6,
                    ..HeapLimits::default()
                },
            )
            .unwrap(),
        );
        let outcome = execute(&test_insns(&function)[0], &mut limited);
        assert!(
            matches!(
                outcome.completion,
                Ok(ReferenceCompletion::ArchitecturalExit(_))
            ),
            "{version:?}"
        );
        assert_eq!(
            limited.runtime.last_error,
            Some(RuntimeError::TableSlotLimit)
        );
        assert_eq!(get(&limited.inner, 0), int(91));
        assert_eq!(limited.runtime.heap.table_slot_count(), before);
    }
}

#[test]
fn newtable_extended_and_luajit_sentinel_capacity_hints() {
    let module = LuaModule::parse(FIXTURES[3]).unwrap();
    let words = [
        word(Version::Lua54, Code::Newtable, &[0, 2, 1, 1]),
        word(Version::Lua54, Code::Extraarg, &[1]),
    ];
    let function = sequence(&module, &words);
    let mut environment = RuntimeEnvironment::new(
        state(&[0]),
        LuaRuntime::new(&module, HeapLimits::default()).unwrap(),
    );
    normal(&test_insns(&function)[0], &mut environment);
    assert_eq!(environment.runtime.heap.table_slot_count(), 259);

    let module = LuaModule::parse(FIXTURES[4]).unwrap();
    let function = sequence(
        &module,
        &[word(module.header().version, Code::LjTnew, &[0, 0x7ff])],
    );
    let mut environment = RuntimeEnvironment::new(
        state(&[0]),
        LuaRuntime::new(&module, HeapLimits::default()).unwrap(),
    );
    normal(&test_insns(&function)[0], &mut environment);
    assert_eq!(environment.runtime.heap.table_slot_count(), 0x801);
}

#[test]
fn constant_keys_and_values_resolve_through_the_retained_pool() {
    for &bytes in FIXTURES {
        let m = LuaModule::parse(bytes).unwrap();
        let v = m.header().version;
        let p = m.root_index();
        let pool = &m.constants(p).unwrap().values;
        let k = pool
            .iter()
            .position(|v| matches!(v, LuaConstant::String(_)))
            .unwrap() as i64;
        let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let table = runtime.heap.new_table().unwrap();
        let mut e = RuntimeEnvironment::new(state(&[table, int(71), 0, 0]), runtime);
        let words = if v.is_luajit() {
            vec![
                word(v, Code::LjTsets, &[1, 0, k]),
                word(v, Code::LjTgets, &[2, 0, k]),
            ]
        } else if v == Version::Lua54 {
            vec![
                word(v, Code::Setfield, &[0, k, k, 1]),
                word(v, Code::Getfield, &[2, 0, k, 0]),
            ]
        } else {
            vec![
                word(v, Code::Settable, &[0, 256 + k, 256 + k]),
                word(v, Code::Gettable, &[2, 0, 256 + k]),
            ]
        };
        let f = sequence(&m, &words);
        for i in test_original(&f).take(2) {
            through_helpers(&f, i, &mut e);
        }
        let result = get(&e.inner, 2);
        if v.is_luajit() {
            assert_eq!(result, int(71));
        } else {
            let LuaConstant::String(s) = &pool[k as usize] else {
                unreachable!()
            };
            assert_eq!(e.runtime.heap.string(result).unwrap(), *s);
        }
    }
}

#[test]
fn legacy_and_luajit_globals_share_a_concrete_environment_table() {
    for &bytes in [FIXTURES[0], FIXTURES[4]].iter() {
        let m = LuaModule::parse(bytes).unwrap();
        let v = m.header().version;
        let k = m
            .constants(m.root_index())
            .unwrap()
            .values
            .iter()
            .position(|v| matches!(v, LuaConstant::String(_)))
            .unwrap() as i64;
        let runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(state(&[FALSE_VALUE, 0]), runtime);
        let (set, get) = if v.is_luajit() {
            (Code::LjGset, Code::LjGget)
        } else {
            (Code::Setglobal, Code::Getglobal)
        };
        let f = sequence(&m, &[word(v, set, &[0, k]), word(v, get, &[1, k])]);
        for i in test_original(&f).take(2) {
            normal(i, &mut e);
        }
        assert_eq!(get_value(&e.inner, 1), FALSE_VALUE);
        let key = e.runtime.constant(m.root_index(), k as usize).unwrap();
        assert_eq!(
            e.runtime.heap.raw_get(e.runtime.globals(), key).unwrap(),
            FALSE_VALUE
        );
    }
    fn get_value(e: &ConcreteEnvironment, i: usize) -> u128 {
        get(e, i)
    }
}

#[test]
fn self_commits_the_receiver_copy_before_lookup_and_before_faults() {
    for &bytes in &FIXTURES[..4] {
        let m = LuaModule::parse(bytes).unwrap();
        let v = m.header().version;
        let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let table = runtime.heap.new_table().unwrap();
        // C=A+1 is read after the copy, so the effective key is the table itself.
        runtime.heap.raw_set(table, table, int(73)).unwrap();
        let mut e = RuntimeEnvironment::new(state(&[int(99), int(88), table]), runtime);
        let f = sequence(&m, &[word(v, Code::SelfOp, &[0, 2, 1])]);
        normal(&test_insns(&f)[0], &mut e);
        assert_eq!(get(&e.inner, 0), int(73));
        assert_eq!(get(&e.inner, 1), table);
        set(&mut e.inner, 0, int(99));
        set(&mut e.inner, 2, int(12));
        let outcome = execute(&test_insns(&f)[0], &mut e);
        assert!(
            matches!(
                outcome.completion,
                Ok(ReferenceCompletion::ArchitecturalExit(_))
            ),
            "{:?}",
            outcome.completion
        );
        assert_eq!(e.runtime.last_error, Some(RuntimeError::TypeError));
        assert_eq!(get(&e.inner, 0), int(99));
        assert_eq!(get(&e.inner, 1), int(12));
    }
}

#[test]
fn per_activation_environments_do_not_alias_globals() {
    for &bytes in &[FIXTURES[0], FIXTURES[4]] {
        let m = LuaModule::parse(bytes).unwrap();
        let v = m.header().version;
        let k = m
            .constants(m.root_index())
            .unwrap()
            .values
            .iter()
            .position(|v| matches!(v, LuaConstant::String(_)))
            .unwrap() as i64;
        let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let private = runtime.heap.new_table().unwrap();
        runtime.set_environment(0x2000, private).unwrap();
        let key = runtime.constant(m.root_index(), k as usize).unwrap();
        runtime
            .heap
            .raw_set(runtime.globals(), key, int(92))
            .unwrap();
        let mut e = RuntimeEnvironment::new(state(&[int(17), 0]), runtime);
        let (set_code, get_code) = if v.is_luajit() {
            (Code::LjGset, Code::LjGget)
        } else {
            (Code::Setglobal, Code::Getglobal)
        };
        let f = sequence(
            &m,
            &[word(v, set_code, &[0, k]), word(v, get_code, &[1, k])],
        );
        for i in test_original(&f).take(2) {
            normal(i, &mut e);
        }
        assert_eq!(get(&e.inner, 1), int(17));
        assert_eq!(e.runtime.heap.raw_get(private, key).unwrap(), int(17));
        assert_eq!(
            e.runtime.heap.raw_get(e.runtime.globals(), key).unwrap(),
            int(92)
        );
        e.runtime.clear_environment(0x2000);
        normal(&test_insns(&f)[1], &mut e);
        assert_eq!(get(&e.inner, 1), int(92));
    }
}

#[test]
fn luajit_byte_and_raw_table_forms_keep_their_operand_order_and_service_identity() {
    let m = LuaModule::parse(FIXTURES[4]).unwrap();
    let v = m.header().version;
    for (set_code, get_code, key, fields_set, fields_get) in [
        (
            Code::LjTsetb,
            Code::LjTgetb,
            float(255.0),
            [2, 0, 255],
            [3, 0, 255],
        ),
        (
            Code::LjTsetr,
            Code::LjTgetr,
            float(3.0),
            [2, 0, 1],
            [3, 0, 1],
        ),
    ] {
        let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let table = runtime.heap.new_table().unwrap();
        let mut e = RuntimeEnvironment::new(state(&[table, key, FALSE_VALUE, 0]), runtime);
        let f = sequence(
            &m,
            &[
                word(v, set_code, &fields_set),
                word(v, get_code, &fields_get),
            ],
        );
        for i in test_original(&f).take(2) {
            through_helpers(&f, i, &mut e);
        }
        assert_eq!(get(&e.inner, 3), FALSE_VALUE);
        assert_eq!(e.runtime.heap.raw_get(table, key).unwrap(), FALSE_VALUE);
        if set_code == Code::LjTsetr {
            assert_eq!(
                test_insns(&f)[0].route(),
                LuaRoute::Object(object::ObjectRoute::RawTableGuard)
            );
            assert_eq!(
                test_insns(&f)[1].route(),
                LuaRoute::Object(object::ObjectRoute::RawTableGuard)
            );
        }
    }
}

#[test]
fn luajit_raw_numeric_keys_truncate_to_signed32_and_retain_indefinite_results() {
    for source in [
        FIXTURES[4],
        include_bytes!("fixtures/bitops-luajit.luac").as_slice(),
    ] {
        let m = LuaModule::parse(source).unwrap();
        let v = m.header().version;
        let f = sequence(
            &m,
            &[
                word(v, Code::LjTsetr, &[2, 0, 1]),
                word(v, Code::LjTgetr, &[3, 0, 1]),
            ],
        );
        let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let table = runtime.heap.new_table().unwrap();
        let string = runtime.heap.intern(b"3").unwrap();
        let mut e = RuntimeEnvironment::new(state(&[table, 0, FALSE_VALUE, TRUE_VALUE]), runtime);
        let mut keys = vec![0, FALSE_VALUE, TRUE_VALUE, int(3), string, table];
        for n in [
            0.0,
            -0.0,
            0.9,
            -0.9,
            3.9,
            -3.9,
            2147483647.0,
            2147483647.99,
            2147483648.0,
            -2147483648.0,
            -2147483648.99,
            -2147483649.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ] {
            keys.push(float(n));
        }
        for exp in 0..2048u64 {
            for sign in [0, 1u64 << 63] {
                keys.push(FLOAT_TAG | u128::from(sign | exp << 52 | 0xa62ef40d1b3c7));
            }
        }
        for key in keys {
            let expected = if key >> 64 == 3 {
                let n = f64::from_bits(key as u64).trunc();
                if n >= f64::from(i32::MIN) && n <= f64::from(i32::MAX) {
                    n as i32
                } else {
                    i32::MIN
                }
            } else {
                i32::MIN
            };
            set(&mut e.inner, 1, key);
            set(&mut e.inner, 3, TRUE_VALUE);
            through_helpers(&f, &test_insns(&f)[0], &mut e);
            assert_eq!(
                e.runtime
                    .heap
                    .raw_get(table, int(i64::from(expected)))
                    .unwrap(),
                FALSE_VALUE,
                "key={key:x}"
            );
            e.runtime
                .heap
                .raw_set(table, int(i64::from(expected)), TRUE_VALUE)
                .unwrap();
            through_helpers(&f, &test_insns(&f)[1], &mut e);
            assert_eq!(get(&e.inner, 3), TRUE_VALUE, "key={key:x}");
            e.runtime
                .heap
                .raw_set(table, int(i64::from(expected)), 0)
                .unwrap();
        }
    }
}

#[test]
fn luajit_raw_table_keys_follow_target_fp_and_dualnum_profiles() {
    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        let words = [
            word(v, Code::LjTsetr, &[2, 0, 1]),
            word(v, Code::LjTgetr, &[3, 0, 1]),
            word(v, Code::LjRet1, &[3, 2]),
        ];
        let bytes = luajit_cdata_chunk_with_params(v, &words, &[], &[], 4, 3);
        let module = LuaModule::parse(&bytes).unwrap();

        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let table = runtime.heap.new_table().unwrap();
        let entry = runtime.load_root().unwrap();
        let mut env = RuntimeEnvironment::new(power_environment::Environment::default(), runtime);
        assert_eq!(
            env.run(
                entry,
                &[table, float(3.9), FALSE_VALUE],
                RunConfig::default()
            )
            .unwrap(),
            vec![FALSE_VALUE]
        );
        assert_eq!(
            env.runtime.heap.raw_get(table, int(3)).unwrap(),
            FALSE_VALUE
        );
        assert_eq!(env.inner.requests.len(), 2);
        assert!(env.inner.requests.iter().all(|request| matches!(
            request,
            FloatingPointRequest::ToInteger {
                to_bits: 32,
                signed: true,
                ..
            }
        )));
        assert!(env.inner.statuses.is_empty());

        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let table = runtime.heap.new_table().unwrap();
        let entry = runtime.load_root().unwrap();
        let mut env = RuntimeEnvironment::new(
            power_environment::Environment {
                reject_at: Some(1),
                ..Default::default()
            },
            runtime,
        );
        assert!(matches!(
            env.run(entry, &[table, float(3.9), FALSE_VALUE], RunConfig::default()),
            Err(EnvironmentError::Unsupported { surface, .. }) if surface == "test FP"
        ));
        assert_eq!(env.runtime.heap.raw_get(table, int(3)).unwrap(), 0);

        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let table = runtime.heap.new_table().unwrap();
        let entry = runtime.load_root().unwrap();
        let mut env = RuntimeEnvironment::new(power_environment::Environment::default(), runtime);
        env.luajit_raw_index_conversion_with_fp = Some(x64_jit_int32_from_float_with_fp);
        assert_eq!(
            env.run(
                entry,
                &[table, float(f64::NAN), FALSE_VALUE],
                RunConfig::default()
            )
            .unwrap(),
            vec![FALSE_VALUE]
        );
        assert_eq!(
            env.runtime
                .heap
                .raw_get(table, int(i64::from(i32::MIN)))
                .unwrap(),
            FALSE_VALUE
        );
        assert_eq!(env.inner.requests.len(), 2);
        assert_eq!(
            env.inner.statuses,
            [
                architectura_core::FpExceptionFlags::INVALID.bits(),
                architectura_core::FpExceptionFlags::INVALID.bits()
            ]
        );

        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let table = runtime.heap.new_table().unwrap();
        let entry = runtime.load_root().unwrap();
        let mut env = RuntimeEnvironment::new(power_environment::Environment::default(), runtime);
        env.luajit_dualnum = true;
        assert_eq!(
            env.run(
                entry,
                &[table, float(3.0), FALSE_VALUE],
                RunConfig::default()
            )
            .unwrap(),
            vec![FALSE_VALUE]
        );
        assert_eq!(
            env.runtime.heap.raw_get(table, int(0)).unwrap(),
            FALSE_VALUE
        );
        assert!(env.inner.requests.is_empty());
    }
}

#[test]
fn luajit_raw_non_tables_skip_key_and_value_reads_and_get_nil() {
    let m = LuaModule::parse(FIXTURES[4]).unwrap();
    let v = m.header().version;
    let f = sequence(
        &m,
        &[
            word(v, Code::LjTsetr, &[2, 0, 1]),
            word(v, Code::LjTgetr, &[3, 0, 1]),
        ],
    );
    for receiver in [0, FALSE_VALUE, TRUE_VALUE, float(3.0), int(3)] {
        let runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        // Neither key, stored value nor destination has initialized memory.
        let mut e = RuntimeEnvironment::new(state(&[receiver]), runtime);
        through_helpers(&f, &test_insns(&f)[0], &mut e);
        assert!(e
            .inner
            .memory_byte(LUA_STATE_SPACE, &BitVector::from_u64(0x2010, 64).unwrap())
            .is_none());
        through_helpers(&f, &test_insns(&f)[1], &mut e);
        assert_eq!(get(&e.inner, 3), 0);
    }
}

#[test]
fn allocation_budget_failure_does_not_publish_a_destination_or_fake_a_guest_fault() {
    let m = LuaModule::parse(FIXTURES[0]).unwrap();
    let runtime = LuaRuntime::new(
        &m,
        HeapLimits {
            objects: 1,
            ..HeapLimits::default()
        },
    )
    .unwrap();
    let mut e = RuntimeEnvironment::new(state(&[int(91)]), runtime);
    let f = sequence(&m, &[word(m.header().version, Code::Newtable, &[0, 0, 0])]);
    let outcome = execute(&test_insns(&f)[0], &mut e);
    assert!(outcome.completion.is_err());
    assert_eq!(e.runtime.last_error, Some(RuntimeError::ObjectLimit));
    assert_eq!(get(&e.inner, 0), int(91));
    assert_eq!(e.runtime.heap.object_count(), 1);
    let globals = e.runtime.globals();
    e.runtime.set_environment(1, globals).unwrap();
    assert_eq!(
        e.runtime.set_environment(2, globals),
        Err(RuntimeError::ObjectLimit)
    );
    e.runtime.set_environment(1, globals).unwrap();
    e.runtime.clear_environment(1);
    e.runtime.set_environment(2, globals).unwrap();
}

#[test]
fn failing_table_duplication_preserves_the_destination_and_heap() {
    let m = LuaModule::parse(FIXTURES[4]).unwrap();
    let f = m.decode_function(m.root_index()).unwrap();
    let duplicate = f
        .original_instructions()
        .find(|i| i.opcode() == Code::LjTdup)
        .unwrap();
    for limits in [
        HeapLimits {
            objects: 1,
            ..HeapLimits::default()
        },
        HeapLimits {
            string_bytes: 0,
            ..HeapLimits::default()
        },
        HeapLimits {
            table_entries: 0,
            ..HeapLimits::default()
        },
    ] {
        let runtime = LuaRuntime::new(&m, limits).unwrap();
        let mut e = RuntimeEnvironment::new(state(&[]), runtime);
        let destination = duplicate.instruction().a().unwrap() as usize;
        set(&mut e.inner, destination, int(91));
        let outcome = execute(duplicate, &mut e);
        assert!(outcome.completion.is_err());
        assert!(matches!(
            e.runtime.last_error,
            Some(
                RuntimeError::ObjectLimit
                    | RuntimeError::StringLimit
                    | RuntimeError::TableEntryLimit
            )
        ));
        assert_eq!(get(&e.inner, destination), int(91));
        assert_eq!(e.runtime.heap.object_count(), 1);
        assert_eq!(e.runtime.heap.table_entry_count(), 0);
    }
}

fn sources(m: &LuaModule<'_>, instruction: &LuaInsn, child: usize) -> Vec<CaptureSource> {
    if m.header().version == Version::Lua51 {
        instruction
            .payload()
            .iter()
            .map(|i| match i.code() {
                Code::Move => CaptureSource::Local(i.b().unwrap()),
                Code::Getupval => CaptureSource::Parent(i.b().unwrap()),
                _ => panic!("capture opcode"),
            })
            .collect()
    } else {
        m.captures(child)
            .unwrap()
            .iter()
            .map(|c| c.source)
            .collect()
    }
}
fn set_frame(e: &mut ConcreteEnvironment, frame: u64) {
    e.set_register(LUA_FRAME, BitVector::from_u64(frame, 64).unwrap())
        .unwrap();
}
fn get_at(e: &ConcreteEnvironment, base: u64, index: usize) -> u128 {
    let mut bytes = [0; 16];
    for (i, b) in bytes.iter_mut().enumerate() {
        *b = e
            .memory_byte(
                LUA_STATE_SPACE,
                &BitVector::from_u64(base + index as u64 * 16 + i as u64, 64).unwrap(),
            )
            .unwrap();
    }
    u128::from_le_bytes(bytes)
}
fn fill_at(e: &mut ConcreteEnvironment, frame: u64, count: usize) {
    for i in 0..count {
        e.initialize_memory_bytes(
            LUA_STATE_SPACE,
            &BitVector::from_u64(frame + i as u64 * 16, 64).unwrap(),
            &int(100 + i as i64).to_le_bytes(),
        )
        .unwrap();
    }
}

#[test]
fn compiler_closures_share_live_cells_and_preserve_them_after_scope_exit() {
    for &bytes in FIXTURES {
        let m = LuaModule::parse(bytes).unwrap();
        let root = m.root_index();
        let v = m.header().version;
        let root_function = m.decode_function(root).unwrap();
        let new = root_function
            .original_instructions()
            .find(|i| i.route() == LuaRoute::Object(object::ObjectRoute::Closure))
            .unwrap();
        let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let root_closure = runtime.load_root().unwrap();
        runtime.bind_activation(0x2000, root_closure).unwrap();
        let mut e = RuntimeEnvironment::new(state(&[int(10); 256]), runtime);
        normal(new, &mut e);
        let first = get(&e.inner, new.instruction().a().unwrap() as usize);
        normal(new, &mut e);
        let second = get(&e.inner, new.instruction().a().unwrap() as usize);
        assert_eq!(
            first == second,
            matches!(v, Version::Lua52 | Version::Lua53),
            "{v:?} closure cache"
        );
        let child = e.runtime.closure_prototype(first).unwrap();
        let captures = sources(&m, new, child);
        for i in 0..captures.len() {
            assert_eq!(
                e.runtime.upvalue_id(first, i).unwrap(),
                e.runtime.upvalue_id(second, i).unwrap()
            );
        }
        let (uv, slot) = captures
            .iter()
            .enumerate()
            .find_map(|(i, s)| {
                if let CaptureSource::Local(slot) = s {
                    Some((i, *slot as usize))
                } else {
                    None
                }
            })
            .unwrap();
        e.runtime.bind_activation(0x4000, first).unwrap();
        e.runtime.bind_activation(0x6000, second).unwrap();
        set(&mut e.inner, slot, int(41));
        assert_eq!(e.read_upvalue(0x4000, child, uv).unwrap(), int(41));
        e.write_upvalue(0x6000, child, uv, int(42)).unwrap();
        assert_eq!(get(&e.inner, slot), int(42));
        assert_eq!(e.read_upvalue(0x4000, child, uv).unwrap(), int(42));
        assert_eq!(
            e.runtime.unbind_activation(0x2000),
            Err(RuntimeError::InvalidActivation)
        );
        if v == Version::Lua54 {
            e.close_upvalues(0x2000, root, 0).unwrap();
        } else {
            let close = if v == Version::Lua51 {
                word(v, Code::Close, &[0, 0, 0])
            } else if v.is_luajit() {
                word(v, Code::LjUclo, &[0, 0])
            } else {
                word(v, Code::Jmp, &[1, 0])
            };
            let close_function = sequence(&m, &[close]);
            normal(&test_insns(&close_function)[0], &mut e);
        }
        e.runtime.unbind_activation(0x2000).unwrap();
        set(&mut e.inner, slot, int(99));
        assert_eq!(e.read_upvalue(0x6000, child, uv).unwrap(), int(42));
        e.write_upvalue(0x4000, child, uv, int(43)).unwrap();
        assert_eq!(e.read_upvalue(0x6000, child, uv).unwrap(), int(43));
        assert_eq!(get(&e.inner, slot), int(99));
        // Exercise emitted GETUPVAL/SETUPVAL rows against the closed shared cell.
        fill_at(
            &mut e.inner,
            0x4000,
            usize::from(m.prototypes()[child].max_stack_size),
        );
        set_frame(&mut e.inner, 0x4000);
        let setter = if v.is_luajit() {
            word(v, Code::LjUsetv, &[uv as i64, 0])
        } else {
            word(v, Code::Setupval, &[0, uv as i64, 0])
        };
        let getter = if v.is_luajit() {
            word(v, Code::LjUget, &[1, uv as i64])
        } else {
            word(v, Code::Getupval, &[1, uv as i64, 0])
        };
        let function = sequence_in(&m, child, &[setter, getter]);
        for i in test_original(&function).take(2) {
            normal(i, &mut e);
        }
        assert_eq!(e.read_upvalue(0x6000, child, uv).unwrap(), int(100));
        assert_eq!(get_at(&e.inner, 0x4000, 1), int(100));
    }
}

#[test]
fn inherited_captures_reuse_the_parent_cell_across_two_closure_levels() {
    for &bytes in FIXTURES {
        let m = LuaModule::parse(bytes).unwrap();
        let root = m.root_index();
        let root_function = m.decode_function(root).unwrap();
        let new = root_function
            .original_instructions()
            .find(|i| i.route() == LuaRoute::Object(object::ObjectRoute::Closure))
            .unwrap();
        let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        runtime.bind_activation(0x2000, entry).unwrap();
        let mut e = RuntimeEnvironment::new(state(&[int(13); 256]), runtime);
        normal(new, &mut e);
        let outer = get(&e.inner, new.instruction().a().unwrap() as usize);
        let parent = e.runtime.closure_prototype(outer).unwrap();
        e.runtime.bind_activation(0x4000, outer).unwrap();
        fill_at(
            &mut e.inner,
            0x4000,
            usize::from(m.prototypes()[parent].max_stack_size),
        );
        set_frame(&mut e.inner, 0x4000);
        let f = m.decode_function(parent).unwrap();
        let new_inner = f
            .original_instructions()
            .find(|i| i.route() == LuaRoute::Object(object::ObjectRoute::Closure))
            .unwrap();
        normal(new_inner, &mut e);
        let inner = get_at(
            &e.inner,
            0x4000,
            new_inner.instruction().a().unwrap() as usize,
        );
        let child = e.runtime.closure_prototype(inner).unwrap();
        let capture_sources = sources(&m, new_inner, child);
        let (uv, inherited) = capture_sources
            .iter()
            .enumerate()
            .find_map(|(i, c)| {
                if let CaptureSource::Parent(p) = c {
                    Some((i, *p as usize))
                } else {
                    None
                }
            })
            .unwrap();
        assert_eq!(
            e.runtime.upvalue_id(inner, uv).unwrap(),
            e.runtime.upvalue_id(outer, inherited).unwrap()
        );
        e.runtime.bind_activation(0x8000, inner).unwrap();
        e.close_upvalues(0x2000, root, 0).unwrap();
        e.close_upvalues(0x4000, parent, 0).unwrap();
        e.runtime.unbind_activation(0x2000).unwrap();
        e.runtime.unbind_activation(0x4000).unwrap();
        e.write_upvalue(0x8000, child, uv, int(57)).unwrap();
        assert_eq!(e.read_upvalue(0x8000, child, uv).unwrap(), int(57));
    }
}

#[test]
fn modern_environment_access_uses_the_current_shared_upvalue_value() {
    for &bytes in &FIXTURES[1..4] {
        let m = LuaModule::parse(bytes).unwrap();
        let root = m.root_index();
        let v = m.header().version;
        let k = m
            .constants(root)
            .unwrap()
            .values
            .iter()
            .position(|v| matches!(v, LuaConstant::String(_)))
            .unwrap() as i64;
        let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let closure = runtime.load_root().unwrap();
        runtime.bind_activation(0x2000, closure).unwrap();
        let globals = runtime.globals();
        let key = runtime.constant(root, k as usize).unwrap();
        let private = runtime.heap.new_table().unwrap();
        runtime.heap.raw_set(globals, key, int(88)).unwrap();
        let mut e = RuntimeEnvironment::new(state(&[int(31), 0]), runtime);
        assert_eq!(e.read_upvalue(0x2000, root, 0).unwrap(), globals);
        e.write_upvalue(0x2000, root, 0, private).unwrap();
        let (key_b, key_c) = if v == Version::Lua54 {
            (k, k)
        } else {
            (256 + k, 256 + k)
        };
        let f = sequence(
            &m,
            &[
                word(
                    v,
                    Code::Settabup,
                    &[0, key_b, 0, 0][..if v == Version::Lua54 { 4 } else { 3 }],
                ),
                word(
                    v,
                    Code::Gettabup,
                    &[1, 0, key_c, 0][..if v == Version::Lua54 { 4 } else { 3 }],
                ),
            ],
        );
        for i in test_original(&f).take(2) {
            normal(i, &mut e);
        }
        assert_eq!(get(&e.inner, 1), int(31));
        assert_eq!(e.runtime.heap.raw_get(private, key).unwrap(), int(31));
        assert_eq!(e.runtime.heap.raw_get(globals, key).unwrap(), int(88));
        e.write_upvalue(0x2000, root, 0, globals).unwrap();
        normal(&test_insns(&f)[1], &mut e);
        assert_eq!(get(&e.inner, 1), int(88));
    }
}

#[test]
fn partial_closing_and_recapture_create_new_cells_only_for_expired_locals() {
    for &bytes in FIXTURES {
        let m = LuaModule::parse(bytes).unwrap();
        let root = m.root_index();
        let f = m.decode_function(root).unwrap();
        let new = f
            .original_instructions()
            .find(|i| i.route() == LuaRoute::Object(object::ObjectRoute::Closure))
            .unwrap();
        let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        runtime.bind_activation(0x2000, entry).unwrap();
        let mut e = RuntimeEnvironment::new(state(&[int(23); 256]), runtime);
        normal(new, &mut e);
        let first = get(&e.inner, new.instruction().a().unwrap() as usize);
        let child = e.runtime.closure_prototype(first).unwrap();
        let mut locals: Vec<_> = sources(&m, new, child)
            .into_iter()
            .enumerate()
            .filter_map(|(uv, s)| {
                if let CaptureSource::Local(slot) = s {
                    Some((slot, uv))
                } else {
                    None
                }
            })
            .collect();
        locals.sort();
        let (low, low_uv) = locals[0];
        let (high, high_uv) = *locals.last().unwrap();
        assert!(high > low);
        e.runtime.bind_activation(0x4000, first).unwrap();
        e.close_upvalues(0x2000, root, high as usize).unwrap();
        set(&mut e.inner, low as usize, int(61));
        set(&mut e.inner, high as usize, int(62));
        assert_eq!(e.read_upvalue(0x4000, child, low_uv).unwrap(), int(61));
        assert_eq!(e.read_upvalue(0x4000, child, high_uv).unwrap(), int(23));
        normal(new, &mut e);
        let next = get(&e.inner, new.instruction().a().unwrap() as usize);
        assert_ne!(first, next);
        assert_eq!(
            e.runtime.upvalue_id(first, low_uv).unwrap(),
            e.runtime.upvalue_id(next, low_uv).unwrap()
        );
        assert_ne!(
            e.runtime.upvalue_id(first, high_uv).unwrap(),
            e.runtime.upvalue_id(next, high_uv).unwrap()
        );
        e.runtime.bind_activation(0x6000, next).unwrap();
        assert_eq!(e.read_upvalue(0x6000, child, high_uv).unwrap(), int(62));
    }
}

#[test]
fn lua52_loader_only_installs_globals_when_the_root_has_one_upvalue() {
    let template = LuaModule::parse(FIXTURES[1]).unwrap();
    let header_end = template.prototypes()[template.root_index()].code_offset() - 15;
    for count in [0u32, 1, 2, 255, 256] {
        let mut bytes = template.bytes()[..header_end].to_vec();
        bytes.extend([0u8; 8]); // line range
        bytes.extend([0, 0, 2]); // parameters, vararg, frame
        bytes.extend(1u32.to_le_bytes());
        bytes.extend(word(Version::Lua52, Code::Return, &[0, 1, 0]).to_le_bytes());
        bytes.extend(0u32.to_le_bytes()); // constants
        bytes.extend(0u32.to_le_bytes()); // children
        bytes.extend(count.to_le_bytes());
        for _ in 0..count {
            bytes.extend([0, 0]);
        }
        bytes.extend([0u8; 8]); // absent source name
        bytes.extend([0u8; 12]); // stripped debug arrays
        let m = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        if count > 255 {
            assert!(m.decode_function(m.root_index()).is_err());
            assert_eq!(runtime.load_root(), Err(RuntimeError::InvalidCapture));
            continue;
        }
        let root = runtime.load_root().unwrap();
        runtime.bind_activation(0x2000, root).unwrap();
        let mut e = RuntimeEnvironment::new(state(&[]), runtime);
        for i in 0..count {
            let expected = if count == 1 { e.runtime.globals() } else { 0 };
            assert_eq!(
                e.read_upvalue(0x2000, m.root_index(), i as usize).unwrap(),
                expected
            );
        }
    }
}

#[test]
fn luajit_upvalue_constant_forms_resolve_the_correct_split_pool_and_primitives() {
    fn uleb(out: &mut Vec<u8>, mut n: u64) {
        loop {
            let b = (n & 127) as u8;
            n >>= 7;
            out.push(b | if n != 0 { 128 } else { 0 });
            if n == 0 {
                break;
            }
        }
    }
    // Independent stripped GC64 dump: the same index names a string in KGC
    // and 1.25 in KNUM, with a child capturing its parent's local slot zero.
    let v = Version::LuaJit21;
    let mut child = vec![0, 0, 3, 1, 1, 1, 3];
    for w in [
        word(v, Code::LjUsetn, &[0, 0]),
        word(v, Code::LjUget, &[1, 0]),
        word(v, Code::LjRet0, &[0, 1]),
    ] {
        child.extend(w.to_le_bytes());
    }
    child.extend(0x8000u16.to_le_bytes());
    child.extend([8, b'a', 0, b'b']); // GC string tag is 5 + byte length
    uleb(&mut child, 1); // low double word, marked as a noninteger KNUM
    uleb(&mut child, 1.25f64.to_bits() >> 32);
    let mut parent = vec![1, 0, 2, 0, 1, 0, 3];
    for w in [
        word(v, Code::LjFnew, &[1, 0]),
        word(v, Code::LjUclo, &[0, 0]),
        word(v, Code::LjRet0, &[0, 1]),
    ] {
        parent.extend(w.to_le_bytes());
    }
    parent.push(0); // child prototype GC constant
    let mut bytes = b"\x1bLJ\x02\x0a".to_vec();
    for p in [&child, &parent] {
        uleb(&mut bytes, p.len() as u64);
        bytes.extend(p);
    }
    bytes.push(0);
    let m = LuaModule::parse(&bytes).unwrap();
    let root = m.root_index();
    let v = m.header().version;
    let f = m.decode_function(root).unwrap();
    let new = f
        .original_instructions()
        .find(|i| i.route() == LuaRoute::Object(object::ObjectRoute::Closure))
        .unwrap();
    let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    runtime.bind_activation(0x2000, entry).unwrap();
    let mut e = RuntimeEnvironment::new(state(&[int(27); 256]), runtime);
    normal(new, &mut e);
    let child_closure = get(&e.inner, new.instruction().a().unwrap() as usize);
    let child = e.runtime.closure_prototype(child_closure).unwrap();
    e.runtime.bind_activation(0x4000, child_closure).unwrap();
    set_frame(&mut e.inner, 0x4000);
    let pool = m.constants(child).unwrap();
    let string = pool
        .values
        .iter()
        .position(|c| matches!(c, LuaConstant::String(_)))
        .unwrap();
    let expected_string = e.runtime.constant(child, string).unwrap();
    let expected_number = pool.numbers[0].boxed_bits().unwrap();
    for (code, index, expected) in [
        (Code::LjUsets, string as i64, expected_string),
        (Code::LjUsetn, 0, expected_number),
        (Code::LjUsetp, 0, 0),
        (Code::LjUsetp, 1, FALSE_VALUE),
        (Code::LjUsetp, 2, TRUE_VALUE),
    ] {
        let function = sequence_in(
            &m,
            child,
            &[word(v, code, &[0, index]), word(v, Code::LjUget, &[0, 0])],
        );
        for i in test_original(&function).take(2) {
            normal(i, &mut e);
        }
        assert_eq!(get_at(&e.inner, 0x4000, 0), expected, "{code:?}");
    }
}

fn luajit_cdata_chunk(
    v: Version,
    words: &[u32],
    constants: &[CdataValue],
    numbers: &[f64],
    frame: u8,
) -> Vec<u8> {
    luajit_cdata_chunk_with_params(v, words, constants, numbers, frame, 0)
}

fn luajit_cdata_chunk_with_params(
    v: Version,
    words: &[u32],
    constants: &[CdataValue],
    numbers: &[f64],
    frame: u8,
    params: u8,
) -> Vec<u8> {
    fn uleb(out: &mut Vec<u8>, mut n: u64) {
        loop {
            let byte = n as u8 & 127;
            n >>= 7;
            out.push(byte | if n == 0 { 0 } else { 128 });
            if n == 0 {
                break;
            }
        }
    }
    fn halves(out: &mut Vec<u8>, bits: u64) {
        uleb(out, bits as u32 as u64);
        uleb(out, bits >> 32);
    }
    let mut proto = vec![2, params, frame, 0];
    uleb(&mut proto, constants.len() as u64);
    uleb(&mut proto, numbers.len() as u64);
    uleb(&mut proto, words.len() as u64);
    for &word in words {
        proto.extend(word.to_le_bytes());
    }
    // KGC is serialized in reverse operand order.
    for &value in constants.iter().rev() {
        match value {
            CdataValue::Int64(i) => {
                uleb(&mut proto, 2);
                halves(&mut proto, i as u64);
            }
            CdataValue::Uint64(u) => {
                uleb(&mut proto, 3);
                halves(&mut proto, u);
            }
            CdataValue::Complex64 { real, imag } => {
                uleb(&mut proto, 4);
                halves(&mut proto, real);
                halves(&mut proto, imag);
            }
            CdataValue::External { .. } => panic!("host cdata is never serialized"),
        }
    }
    for &number in numbers {
        let bits = number.to_bits();
        uleb(&mut proto, (u64::from(bits as u32) << 1) | 1);
        uleb(&mut proto, bits >> 32);
    }
    let mut bytes = vec![
        0x1b,
        b'L',
        b'J',
        2,
        0x0e | if v == Version::LuaJit21BitOps { 16 } else { 0 },
    ];
    uleb(&mut bytes, proto.len() as u64);
    bytes.extend(proto);
    bytes.push(0);
    bytes
}

#[test]
fn luajit_cdata_constants_load_with_stable_identity_and_gc_roots() {
    let v = Version::LuaJit21;
    let words = [
        word(v, Code::LjKcdata, &[0, 0]),
        word(v, Code::LjKcdata, &[1, 1]),
        word(v, Code::LjKcdata, &[2, 2]),
        word(v, Code::LjKcdata, &[3, 3]),
        word(v, Code::LjRet0, &[0, 1]),
    ];
    let bytes = luajit_cdata_chunk(
        v,
        &words,
        &[
            CdataValue::Complex64 {
                real: 1.25f64.to_bits(),
                imag: (-2.5f64).to_bits(),
            },
            CdataValue::Uint64(u64::MAX),
            CdataValue::Int64(-9),
            CdataValue::Int64(-9),
        ],
        &[],
        5,
    );

    let module = LuaModule::parse(&bytes).unwrap();
    let root = module.root_index();
    let function = module.decode_function(root).unwrap();
    let mut limited = LuaRuntime::new(
        &module,
        HeapLimits {
            objects: 2,
            ..HeapLimits::default()
        },
    )
    .unwrap();
    limited.load_root().unwrap();
    assert_eq!(limited.constant(root, 0), Err(RuntimeError::ObjectLimit));
    assert_eq!(limited.heap.object_count(), 2);
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let closure = runtime.load_root().unwrap();
    runtime.bind_activation(0x2000, closure).unwrap();
    let mut env = RuntimeEnvironment::new(state(&[0; 5]), runtime);
    let instructions: Vec<_> = function.original_instructions().take(4).collect();
    for (slot, instruction) in instructions.into_iter().enumerate() {
        assert_eq!(
            instruction.route(),
            LuaRoute::Object(object::ObjectRoute::Constant)
        );
        normal(instruction, &mut env);
        let value = get(&env.inner, slot);
        assert_eq!(value >> 64, 8);
        assert_eq!(value, env.runtime.constant(root, slot).unwrap());
    }
    let complex = get(&env.inner, 0);
    let unsigned = get(&env.inner, 1);
    let signed = get(&env.inner, 2);
    let duplicate = get(&env.inner, 3);
    assert_eq!(
        env.runtime.heap.cdata(complex).unwrap(),
        CdataValue::Complex64 {
            real: 1.25f64.to_bits(),
            imag: (-2.5f64).to_bits(),
        }
    );
    assert_eq!(
        env.runtime.heap.cdata(unsigned).unwrap(),
        CdataValue::Uint64(u64::MAX)
    );
    assert_eq!(
        env.runtime.heap.cdata(signed).unwrap(),
        CdataValue::Int64(-9)
    );
    assert_eq!(env.runtime.heap.cdata(int(1)), Err(RuntimeError::TypeError));
    assert_eq!(
        env.runtime.heap.set_metatable(signed, 0),
        Err(RuntimeError::UnsupportedConstant)
    );
    assert_eq!(
        env.runtime.heap.cdata(duplicate).unwrap(),
        CdataValue::Int64(-9)
    );
    assert_ne!(signed, duplicate);
    let table = env.runtime.heap.new_table().unwrap();
    env.runtime.heap.raw_set(table, signed, int(42)).unwrap();
    assert_eq!(env.runtime.heap.raw_get(table, signed).unwrap(), int(42));
    assert_eq!(env.runtime.heap.raw_get(table, unsigned).unwrap(), 0);
    assert_eq!(env.runtime.heap.raw_get(table, duplicate).unwrap(), 0);
    let before = env.runtime.heap.object_count();
    env.collect_garbage(&[table]).unwrap();
    assert_eq!(env.runtime.heap.object_count(), before);
    assert_eq!(
        env.runtime.heap.cdata(signed).unwrap(),
        CdataValue::Int64(-9)
    );

    // The same serialized opcode also runs through the full frame driver.
    let mut returning = bytes.clone();
    let ret = module.prototypes()[root].code_offset() + 4 * 4;
    returning[ret..ret + 4].copy_from_slice(&word(v, Code::LjRet1, &[0, 2]).to_le_bytes());
    let module = LuaModule::parse(&returning).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let callable = runtime.load_root().unwrap();
    let mut env = RuntimeEnvironment::new(state(&[]), runtime);
    let returned = env.run(callable, &[], RunConfig::default()).unwrap();
    assert_eq!(returned.len(), 1);
    assert_eq!(
        env.runtime.heap.cdata(returned[0]).unwrap(),
        CdataValue::Complex64 {
            real: 1.25f64.to_bits(),
            imag: (-2.5f64).to_bits(),
        }
    );
}

#[test]
fn luajit_cdata_numeric_comparisons_use_values_not_table_key_identity() {
    fn target_conversion(number: f64, unsigned: bool) -> Result<u64, EnvironmentError> {
        assert!(!unsigned);
        Ok(if number.is_nan() {
            0
        } else {
            assert_eq!(number, 9223372036854775808.0);
            i64::MIN as u64
        })
    }
    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        for (code, left, right, expected) in [
            (
                Code::LjIseqv,
                CdataValue::Int64(-9),
                CdataValue::Int64(-9),
                true,
            ),
            (
                Code::LjIsnev,
                CdataValue::Int64(-9),
                CdataValue::Int64(-9),
                false,
            ),
            (
                Code::LjIseqv,
                CdataValue::Int64(-1),
                CdataValue::Uint64(u64::MAX),
                true,
            ),
            (
                Code::LjIslt,
                CdataValue::Int64(-1),
                CdataValue::Uint64(1),
                false,
            ),
            (
                Code::LjIsgt,
                CdataValue::Uint64(u64::MAX),
                CdataValue::Int64(0),
                true,
            ),
            (
                Code::LjIsle,
                CdataValue::Int64(-2),
                CdataValue::Int64(-1),
                true,
            ),
            (
                Code::LjIsge,
                CdataValue::Int64(-2),
                CdataValue::Int64(-1),
                false,
            ),
            (
                Code::LjIseqv,
                CdataValue::Complex64 { real: 1, imag: 2 },
                CdataValue::Complex64 { real: 1, imag: 2 },
                false,
            ),
        ] {
            let words = [
                word(v, Code::LjKcdata, &[0, 0]),
                word(v, Code::LjKcdata, &[1, 1]),
                word(v, Code::LjKpri, &[2, 1]),
                word(v, Code::LjKpri, &[3, 2]),
                word(v, code, &[0, 1]),
                word(v, Code::LjJmp, &[0, 1]),
                word(v, Code::LjRet1, &[2, 2]),
                word(v, Code::LjRet1, &[3, 2]),
            ];
            let bytes = luajit_cdata_chunk(v, &words, &[left, right], &[], 4);
            let module = LuaModule::parse(&bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let callable = runtime.load_root().unwrap();
            let mut env = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            let returned = env.run(callable, &[], RunConfig::default()).unwrap();
            assert_eq!(
                returned,
                vec![if expected { TRUE_VALUE } else { FALSE_VALUE }],
                "{v:?} {code:?} {left:?} {right:?}"
            );
            let a = env.runtime.constant(module.root_index(), 0).unwrap();
            let b = env.runtime.constant(module.root_index(), 1).unwrap();
            assert_ne!(a, b);
            let table = env.runtime.heap.new_table().unwrap();
            env.runtime.heap.raw_set(table, a, int(17)).unwrap();
            assert_eq!(env.runtime.heap.raw_get(table, b).unwrap(), 0);
        }
        for (code, cdata, number, expected) in [
            (Code::LjIseqv, CdataValue::Int64(1), 1.9, true),
            (Code::LjIseqv, CdataValue::Uint64(u64::MAX), -1.2, true),
            (Code::LjIslt, CdataValue::Int64(-3), -2.4, true),
            (Code::LjIslt, CdataValue::Uint64(2), -1.0, true),
            (
                Code::LjIsgt,
                CdataValue::Uint64(u64::MAX),
                9223372036854775808.0,
                true,
            ),
        ] {
            let words = [
                word(v, Code::LjKcdata, &[0, 0]),
                word(v, Code::LjKnum, &[1, 0]),
                word(v, Code::LjKpri, &[2, 1]),
                word(v, Code::LjKpri, &[3, 2]),
                word(v, code, &[0, 1]),
                word(v, Code::LjJmp, &[0, 1]),
                word(v, Code::LjRet1, &[2, 2]),
                word(v, Code::LjRet1, &[3, 2]),
            ];
            let bytes = luajit_cdata_chunk(v, &words, &[cdata], &[number], 4);
            let module = LuaModule::parse(&bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let callable = runtime.load_root().unwrap();
            let mut env = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            assert_eq!(
                env.run(callable, &[], RunConfig::default()).unwrap(),
                vec![if expected { TRUE_VALUE } else { FALSE_VALUE }],
                "{v:?} {code:?} {cdata:?} {number}"
            );
        }
        let words = [
            word(v, Code::LjKnum, &[0, 0]),
            word(v, Code::LjKcdata, &[1, 0]),
            word(v, Code::LjKpri, &[2, 1]),
            word(v, Code::LjKpri, &[3, 2]),
            word(v, Code::LjIslt, &[0, 1]),
            word(v, Code::LjJmp, &[0, 1]),
            word(v, Code::LjRet1, &[2, 2]),
            word(v, Code::LjRet1, &[3, 2]),
        ];
        let bytes = luajit_cdata_chunk(v, &words, &[CdataValue::Int64(3)], &[2.4], 4);
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let callable = runtime.load_root().unwrap();
        let mut env = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        assert_eq!(
            env.run(callable, &[], RunConfig::default()).unwrap(),
            vec![TRUE_VALUE]
        );

        let words = [
            word(v, Code::LjKcdata, &[0, 0]),
            word(v, Code::LjMov, &[1, 0]),
            word(v, Code::LjKpri, &[2, 1]),
            word(v, Code::LjKpri, &[3, 2]),
            word(v, Code::LjIseqv, &[0, 1]),
            word(v, Code::LjJmp, &[0, 1]),
            word(v, Code::LjRet1, &[2, 2]),
            word(v, Code::LjRet1, &[3, 2]),
        ];
        let complex = CdataValue::Complex64 { real: 1, imag: 2 };
        let bytes = luajit_cdata_chunk(v, &words, &[complex], &[], 4);
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let callable = runtime.load_root().unwrap();
        let mut env = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        assert_eq!(
            env.run(callable, &[], RunConfig::default()).unwrap(),
            vec![TRUE_VALUE]
        );

        for number in [f64::NAN, 9223372036854775808.0] {
            let words = [
                word(v, Code::LjKcdata, &[0, 0]),
                word(v, Code::LjKnum, &[1, 0]),
                word(v, Code::LjKpri, &[2, 1]),
                word(v, Code::LjKpri, &[3, 2]),
                word(v, Code::LjIseqv, &[0, 1]),
                word(v, Code::LjJmp, &[0, 1]),
                word(v, Code::LjRet1, &[2, 2]),
                word(v, Code::LjRet1, &[3, 2]),
            ];
            let expected = if number.is_nan() { 0 } else { i64::MIN };
            let bytes = luajit_cdata_chunk(v, &words, &[CdataValue::Int64(expected)], &[number], 4);
            let module = LuaModule::parse(&bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let callable = runtime.load_root().unwrap();
            let mut env = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            assert!(matches!(
                env.run(callable, &[], RunConfig::default()),
                Err(EnvironmentError::Unsupported { surface, .. })
                    if surface == "LuaJIT FFI comparison"
            ));
            env.cdata_number_conversion = Some(x64_cdata_number_conversion);
            assert_eq!(
                env.run(callable, &[], RunConfig::default()).unwrap(),
                vec![if number.is_nan() {
                    FALSE_VALUE
                } else {
                    TRUE_VALUE
                }]
            );
            env.cdata_number_conversion = Some(target_conversion);
            assert_eq!(
                env.run(callable, &[], RunConfig::default()).unwrap(),
                vec![TRUE_VALUE]
            );
        }
    }
}

#[test]
fn luajit_external_cdata_operator_handles_complex_arithmetic_and_comparison() {
    fn target<E: ReferenceEnvironment>(
        env: &mut RuntimeEnvironment<'_, '_, E>,
        operation: CdataOperation,
        left: u128,
        right: u128,
    ) -> Result<CdataOutcome, EnvironmentError> {
        assert_eq!(
            env.runtime.heap.cdata(left).unwrap(),
            CdataValue::Complex64 {
                real: 1.0f64.to_bits(),
                imag: 2.0f64.to_bits(),
            }
        );
        assert_eq!(right >> 64, 8);
        match operation {
            CdataOperation::Arithmetic(6) => Ok(CdataOutcome::Value(
                env.runtime
                    .heap
                    .new_cdata(CdataValue::Complex64 {
                        real: 3.0f64.to_bits(),
                        imag: 4.0f64.to_bits(),
                    })
                    .unwrap(),
            )),
            CdataOperation::Comparison(0) => Ok(CdataOutcome::Predicate(true)),
            _ => panic!("unexpected cdata operation {operation:?}"),
        }
    }
    fn reject<E: ReferenceEnvironment>(
        _: &mut RuntimeEnvironment<'_, '_, E>,
        _: CdataOperation,
        _: u128,
        _: u128,
    ) -> Result<CdataOutcome, EnvironmentError> {
        Err(EnvironmentError::unsupported("test FFI", "refused"))
    }
    fn wrong_kind<E: ReferenceEnvironment>(
        _: &mut RuntimeEnvironment<'_, '_, E>,
        _: CdataOperation,
        _: u128,
        _: u128,
    ) -> Result<CdataOutcome, EnvironmentError> {
        Ok(CdataOutcome::Predicate(true))
    }
    fn wrong_comparison_kind<E: ReferenceEnvironment>(
        _: &mut RuntimeEnvironment<'_, '_, E>,
        _: CdataOperation,
        _: u128,
        _: u128,
    ) -> Result<CdataOutcome, EnvironmentError> {
        Ok(CdataOutcome::Value(0))
    }
    fn mixed<E: ReferenceEnvironment>(
        env: &mut RuntimeEnvironment<'_, '_, E>,
        operation: CdataOperation,
        left: u128,
        right: u128,
    ) -> Result<CdataOutcome, EnvironmentError> {
        assert_eq!(operation, CdataOperation::Arithmetic(6));
        assert!(matches!(
            env.runtime.heap.cdata(left),
            Ok(CdataValue::Complex64 { .. })
        ));
        assert_eq!(right >> 64, 3);
        Ok(CdataOutcome::Value(
            env.runtime
                .heap
                .new_cdata(CdataValue::Complex64 {
                    real: 9.0f64.to_bits(),
                    imag: 8.0f64.to_bits(),
                })
                .unwrap(),
        ))
    }

    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        let constants = [
            CdataValue::Complex64 {
                real: 1.0f64.to_bits(),
                imag: 2.0f64.to_bits(),
            },
            CdataValue::Complex64 {
                real: 2.0f64.to_bits(),
                imag: 2.0f64.to_bits(),
            },
        ];
        let words = [
            word(v, Code::LjKcdata, &[0, 0]),
            word(v, Code::LjKcdata, &[1, 1]),
            word(v, Code::LjAddvv, &[2, 0, 1]),
            word(v, Code::LjRet1, &[2, 2]),
        ];
        let bytes = luajit_cdata_chunk(v, &words, &constants, &[], 3);
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let callable = runtime.load_root().unwrap();
        let mut env = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        env.cdata_operation = Some(reject::<ConcreteEnvironment>);
        assert!(matches!(
            env.run(callable, &[], RunConfig::default()),
            Err(EnvironmentError::Unsupported { surface, .. }) if surface == "test FFI"
        ));
        let before = env.runtime.heap.object_count();
        env.cdata_operation = Some(wrong_kind::<ConcreteEnvironment>);
        assert!(matches!(
            env.run(callable, &[], RunConfig::default()),
            Err(EnvironmentError::Failure { surface, .. }) if surface == "LuaJIT FFI operation"
        ));
        assert_eq!(env.runtime.heap.object_count(), before);
        env.cdata_operation = Some(target::<ConcreteEnvironment>);
        let returned = env.run(callable, &[], RunConfig::default()).unwrap();
        assert_eq!(
            env.runtime.heap.cdata(returned[0]).unwrap(),
            CdataValue::Complex64 {
                real: 3.0f64.to_bits(),
                imag: 4.0f64.to_bits(),
            }
        );

        let words = [
            word(v, Code::LjKcdata, &[0, 0]),
            word(v, Code::LjKcdata, &[1, 1]),
            word(v, Code::LjKpri, &[2, 1]),
            word(v, Code::LjKpri, &[3, 2]),
            word(v, Code::LjIseqv, &[0, 1]),
            word(v, Code::LjJmp, &[0, 1]),
            word(v, Code::LjRet1, &[2, 2]),
            word(v, Code::LjRet1, &[3, 2]),
        ];
        let bytes = luajit_cdata_chunk(v, &words, &constants, &[], 4);
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let callable = runtime.load_root().unwrap();
        let mut env = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        assert_eq!(
            env.run(callable, &[], RunConfig::default()).unwrap(),
            vec![FALSE_VALUE]
        );
        env.cdata_operation = Some(target::<ConcreteEnvironment>);
        assert_eq!(
            env.run(callable, &[], RunConfig::default()).unwrap(),
            vec![TRUE_VALUE]
        );
        env.cdata_operation = Some(wrong_comparison_kind::<ConcreteEnvironment>);
        assert!(matches!(
            env.run(callable, &[], RunConfig::default()),
            Err(EnvironmentError::Failure { surface, .. }) if surface == "LuaJIT FFI operation"
        ));

        let words = [
            word(v, Code::LjKcdata, &[0, 0]),
            word(v, Code::LjKcdata, &[1, 1]),
            word(v, Code::LjAddvv, &[2, 0, 1]),
            word(v, Code::LjRet1, &[2, 2]),
        ];
        let bytes = luajit_cdata_chunk(
            v,
            &words,
            &[CdataValue::Int64(1), CdataValue::Int64(2)],
            &[],
            3,
        );
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let callable = runtime.load_root().unwrap();
        let mut env = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        env.cdata_operation = Some(target::<ConcreteEnvironment>);
        let returned = env.run(callable, &[], RunConfig::default()).unwrap();
        assert_eq!(
            env.runtime.heap.cdata(returned[0]).unwrap(),
            CdataValue::Int64(3)
        );

        let words = [
            word(v, Code::LjKcdata, &[0, 0]),
            word(v, Code::LjKnum, &[1, 0]),
            word(v, Code::LjAddvv, &[2, 0, 1]),
            word(v, Code::LjRet1, &[2, 2]),
        ];
        let bytes = luajit_cdata_chunk(v, &words, &[constants[0]], &[9223372036854775808.0], 3);
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let callable = runtime.load_root().unwrap();
        let mut env = RuntimeEnvironment::new(power_environment::Environment::default(), runtime);
        env.cdata_operation = Some(mixed::<power_environment::Environment>);
        env.cdata_number_conversion_with_fp = Some(x64_cdata_number_conversion_with_fp);
        let returned = env.run(callable, &[], RunConfig::default()).unwrap();
        assert_eq!(
            env.runtime.heap.cdata(returned[0]).unwrap(),
            CdataValue::Complex64 {
                real: 9.0f64.to_bits(),
                imag: 8.0f64.to_bits(),
            }
        );
        assert!(env.inner.requests.is_empty());
    }
}

#[test]
fn luajit_cdata_index_binding_handles_reads_writes_and_faults() {
    fn target<E: ReferenceEnvironment>(
        env: &mut RuntimeEnvironment<'_, '_, E>,
        object: u128,
        key: u128,
        value: Option<u128>,
    ) -> Result<Option<u128>, EnvironmentError> {
        assert_eq!(
            env.runtime.heap.cdata(object).unwrap(),
            CdataValue::Int64(17)
        );
        assert_eq!(key, TRUE_VALUE);
        match value {
            Some(FALSE_VALUE) => {
                env.runtime
                    .heap
                    .raw_set(env.runtime.globals(), key, FALSE_VALUE)
                    .unwrap();
                Ok(None)
            }
            None => Ok(Some(
                env.runtime
                    .heap
                    .raw_get(env.runtime.globals(), key)
                    .unwrap(),
            )),
            _ => panic!("unexpected indexed write"),
        }
    }
    fn refuse<E: ReferenceEnvironment>(
        _: &mut RuntimeEnvironment<'_, '_, E>,
        _: u128,
        _: u128,
        _: Option<u128>,
    ) -> Result<Option<u128>, EnvironmentError> {
        Err(EnvironmentError::unsupported("test cdata index", "refused"))
    }
    fn wrong_kind<E: ReferenceEnvironment>(
        _: &mut RuntimeEnvironment<'_, '_, E>,
        _: u128,
        _: u128,
        value: Option<u128>,
    ) -> Result<Option<u128>, EnvironmentError> {
        Ok(if value.is_some() { Some(int(1)) } else { None })
    }
    fn invalid_result<E: ReferenceEnvironment>(
        _: &mut RuntimeEnvironment<'_, '_, E>,
        _: u128,
        _: u128,
        _: Option<u128>,
    ) -> Result<Option<u128>, EnvironmentError> {
        Ok(Some((8u128 << 64) | u128::from(u64::MAX)))
    }

    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        let prefix = [
            word(v, Code::LjKcdata, &[0, 0]),
            word(v, Code::LjKpri, &[1, 2]),
            word(v, Code::LjKpri, &[2, 1]),
        ];
        let run = |words: &[u32], binding: Option<CdataIndexFunction<ConcreteEnvironment>>| {
            let bytes = luajit_cdata_chunk(v, words, &[CdataValue::Int64(17)], &[], 4);
            let module = LuaModule::parse(&bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let callable = runtime.load_root().unwrap();
            let mut env = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            env.cdata_index = binding;
            env.run(callable, &[], RunConfig::default())
        };
        let read = [
            prefix[0],
            prefix[1],
            word(v, Code::LjTgetv, &[3, 0, 1]),
            word(v, Code::LjRet1, &[3, 2]),
        ];
        let write_read = [
            prefix[0],
            prefix[1],
            prefix[2],
            word(v, Code::LjTsetv, &[2, 0, 1]),
            word(v, Code::LjTgetv, &[3, 0, 1]),
            word(v, Code::LjRet1, &[3, 2]),
        ];
        assert!(matches!(
            run(&read, None),
            Err(EnvironmentError::Unsupported { surface, .. }) if surface == "LuaJIT FFI indexing"
        ));
        assert!(matches!(
            run(&read, Some(refuse::<ConcreteEnvironment>)),
            Err(EnvironmentError::Unsupported { surface, .. }) if surface == "test cdata index"
        ));
        assert!(matches!(
            run(&read, Some(wrong_kind::<ConcreteEnvironment>)),
            Err(EnvironmentError::Failure { surface, .. }) if surface == "LuaJIT FFI indexing"
        ));
        assert!(run(&read, Some(invalid_result::<ConcreteEnvironment>)).is_err());
        assert!(matches!(
            run(&write_read, Some(wrong_kind::<ConcreteEnvironment>)),
            Err(EnvironmentError::Failure { surface, .. }) if surface == "LuaJIT FFI indexing"
        ));
        assert_eq!(
            run(&write_read, Some(target::<ConcreteEnvironment>)).unwrap(),
            vec![FALSE_VALUE]
        );
    }
}

#[test]
fn luajit_complex_fields_precede_ffi_index_hooks_and_reject_writes() {
    fn override_index<E: ReferenceEnvironment>(
        _: &mut RuntimeEnvironment<'_, '_, E>,
        _: u128,
        _: u128,
        _: Option<u128>,
    ) -> Result<Option<u128>, EnvironmentError> {
        Ok(Some(int(99)))
    }
    let complex = CdataValue::Complex64 {
        real: 1.25f64.to_bits(),
        imag: (-0.0f64).to_bits(),
    };
    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        let read = [
            word(v, Code::LjKcdata, &[1, 0]),
            word(v, Code::LjTgetv, &[2, 1, 0]),
            word(v, Code::LjRet1, &[2, 2]),
        ];
        let bytes = luajit_cdata_chunk_with_params(v, &read, &[complex], &[], 3, 1);
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let root = runtime.load_root().unwrap();
        let re = runtime.heap.intern(b"re").unwrap();
        let im = runtime.heap.intern(b"im").unwrap();
        let cdata_zero = runtime.heap.new_cdata(CdataValue::Int64(0)).unwrap();
        let cdata_one = runtime.heap.new_cdata(CdataValue::Uint64(1)).unwrap();
        let cdata_negative = runtime.heap.new_cdata(CdataValue::Int64(-3)).unwrap();
        let cdata_large = runtime
            .heap
            .new_cdata(CdataValue::Uint64(u64::MAX - 1))
            .unwrap();
        let mut env = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        env.cdata_index = Some(override_index::<ConcreteEnvironment>);
        for (key, expected) in [
            (int(0), float(1.25)),
            (float(-0.0), float(1.25)),
            (cdata_zero, float(1.25)),
            (re, float(1.25)),
            (int(1), float(-0.0)),
            (float(1.0), float(-0.0)),
            (cdata_one, float(-0.0)),
            (int(2), float(1.25)),
            (int(-1), float(-0.0)),
            (float(2.9), float(1.25)),
            (float(-1.9), float(-0.0)),
            (cdata_negative, float(-0.0)),
            (cdata_large, float(1.25)),
            (im, float(-0.0)),
        ] {
            assert_eq!(
                env.run(root, &[key], RunConfig::default()).unwrap(),
                vec![expected]
            );
        }
        // Non-numeric keys still belong to the target FFI index binding.
        let other = env.runtime.heap.intern(b"other").unwrap();
        assert_eq!(
            env.run(root, &[other], RunConfig::default()).unwrap(),
            vec![int(99)]
        );
        env.cdata_index = None;
        assert_eq!(
            env.run(root, &[re], RunConfig::default()).unwrap(),
            vec![float(1.25)]
        );
        assert!(matches!(
            env.run(root, &[other], RunConfig::default()),
            Err(EnvironmentError::Unsupported { surface, .. }) if surface == "LuaJIT FFI indexing"
        ));

        let write = [
            word(v, Code::LjKcdata, &[2, 0]),
            word(v, Code::LjTsetv, &[1, 2, 0]),
            word(v, Code::LjRet0, &[0, 1]),
        ];
        let bytes = luajit_cdata_chunk_with_params(v, &write, &[complex], &[], 3, 2);
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let root = runtime.load_root().unwrap();
        let key = runtime.heap.intern(b"re").unwrap();
        let mut env = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        env.cdata_index = Some(override_index::<ConcreteEnvironment>);
        assert!(env
            .run(root, &[key, float(7.0)], RunConfig::default())
            .is_err());
        assert_eq!(env.runtime.last_error, Some(RuntimeError::TypeError));
        assert!(env
            .run(root, &[int(-1), float(7.0)], RunConfig::default())
            .is_err());
        assert_eq!(env.runtime.last_error, Some(RuntimeError::TypeError));
    }
}

#[test]
fn luajit_complex_numeric_index_uses_target_float_conversion() {
    use architectura_core::FpExceptionFlags;

    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        let words = [
            word(v, Code::LjKcdata, &[1, 0]),
            word(v, Code::LjTgetv, &[2, 1, 0]),
            word(v, Code::LjRet1, &[2, 2]),
        ];
        let bytes = luajit_cdata_chunk_with_params(
            v,
            &words,
            &[CdataValue::Complex64 {
                real: 4.0f64.to_bits(),
                imag: 7.0f64.to_bits(),
            }],
            &[],
            3,
            1,
        );
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let root = runtime.load_root().unwrap();
        let mut env = RuntimeEnvironment::new(power_environment::Environment::default(), runtime);
        env.cdata_number_conversion_with_fp = Some(x64_cdata_number_conversion_with_fp);
        assert_eq!(
            env.run(root, &[float(-3.9)], RunConfig::default()).unwrap(),
            vec![float(7.0)]
        );
        assert!(matches!(
            env.inner.requests.as_slice(),
            [FloatingPointRequest::ToInteger {
                to_bits: 64,
                signed: true,
                ..
            }]
        ));
        assert_eq!(env.inner.statuses, [FpExceptionFlags::INEXACT.bits()]);
        assert_eq!(
            env.run(root, &[float(4_294_967_297.0)], RunConfig::default())
                .unwrap(),
            vec![float(7.0)]
        );
        assert_eq!(env.inner.requests.len(), 2);
        env.inner.reject_at = Some(3);
        assert!(matches!(
            env.run(root, &[float(2.9)], RunConfig::default()),
            Err(EnvironmentError::Unsupported { surface, .. }) if surface == "test FP"
        ));
        assert_eq!(env.inner.requests.len(), 3);
    }
}

#[test]
fn luajit_cdata_call_binding_delivers_variable_fixed_and_tail_results() {
    fn target<E: ReferenceEnvironment>(
        env: &mut RuntimeEnvironment<'_, '_, E>,
        callable: u128,
        arguments: &[u128],
    ) -> Result<Vec<u128>, EnvironmentError> {
        assert_eq!(arguments, &[TRUE_VALUE]);
        assert_eq!(
            env.runtime.heap.cdata(callable).unwrap(),
            CdataValue::External {
                ctype: 11,
                payload: 23,
            }
        );
        Ok(vec![int(7), int(8)])
    }
    fn refuse<E: ReferenceEnvironment>(
        _: &mut RuntimeEnvironment<'_, '_, E>,
        _: u128,
        _: &[u128],
    ) -> Result<Vec<u128>, EnvironmentError> {
        Err(EnvironmentError::unsupported("test FFI call", "refused"))
    }
    fn invalid_result<E: ReferenceEnvironment>(
        _: &mut RuntimeEnvironment<'_, '_, E>,
        _: u128,
        _: &[u128],
    ) -> Result<Vec<u128>, EnvironmentError> {
        Ok(vec![(8u128 << 64) | u128::from(u64::MAX)])
    }
    fn constructor<E: ReferenceEnvironment>(
        env: &mut RuntimeEnvironment<'_, '_, E>,
        callable: u128,
        arguments: &[u128],
    ) -> Result<Vec<u128>, EnvironmentError> {
        assert_eq!(
            env.runtime.heap.cdata(callable).unwrap(),
            CdataValue::External {
                ctype: 12,
                payload: 0
            }
        );
        let [value] = arguments else {
            panic!("constructor argument count")
        };
        let result = env
            .runtime
            .heap
            .new_cdata(CdataValue::External {
                ctype: 13,
                payload: *value as u64,
            })
            .unwrap();
        Ok(vec![result])
    }
    fn cannot_yield<E: ReferenceEnvironment>(
        env: &mut RuntimeEnvironment<'_, '_, E>,
        _: u128,
        _: &[u128],
    ) -> Result<Vec<u128>, EnvironmentError> {
        assert!(matches!(
            env.yield_current(&[]),
            EnvironmentError::Failure { surface, .. } if surface == "Lua object runtime"
        ));
        Ok(vec![int(1)])
    }

    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        let run = |words: &[u32], binding: Option<CdataCallFunction<ConcreteEnvironment>>| {
            let bytes = luajit_cdata_chunk_with_params(v, words, &[], &[], 3, 1);
            let module = LuaModule::parse(&bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let callable = runtime.load_root().unwrap();
            let external = runtime
                .heap
                .new_cdata(CdataValue::External {
                    ctype: 11,
                    payload: 23,
                })
                .unwrap();
            let mut env = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            env.cdata_call = binding;
            env.run(callable, &[external], RunConfig::default())
        };
        // Parameter R0 is host cdata; FR2 places its call argument at R2.
        let arg = word(v, Code::LjKpri, &[2, 2]);
        let variable = [
            arg,
            word(v, Code::LjCall, &[0, 0, 2]),
            word(v, Code::LjRetm, &[0, 0]),
        ];
        let fixed = [
            arg,
            word(v, Code::LjCall, &[0, 2, 2]),
            word(v, Code::LjRet1, &[0, 2]),
        ];
        let tail = [arg, word(v, Code::LjCallt, &[0, 2])];
        assert!(matches!(
            run(&variable, None),
            Err(EnvironmentError::Unsupported { surface, .. }) if surface == "LuaJIT FFI call"
        ));
        assert!(matches!(
            run(&variable, Some(refuse::<ConcreteEnvironment>)),
            Err(EnvironmentError::Unsupported { surface, .. }) if surface == "test FFI call"
        ));
        assert!(run(&variable, Some(invalid_result::<ConcreteEnvironment>)).is_err());
        assert_eq!(
            run(&variable, Some(target::<ConcreteEnvironment>)).unwrap(),
            vec![int(7), int(8)]
        );
        assert_eq!(
            run(&fixed, Some(target::<ConcreteEnvironment>)).unwrap(),
            vec![int(7)]
        );
        assert_eq!(
            run(&tail, Some(target::<ConcreteEnvironment>)).unwrap(),
            vec![int(7), int(8)]
        );

        let bytes = luajit_cdata_chunk(v, &[word(v, Code::LjRet0, &[0, 1])], &[], &[], 2);
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let external = runtime
            .heap
            .new_cdata(CdataValue::External {
                ctype: 11,
                payload: 23,
            })
            .unwrap();
        let ctype = runtime
            .heap
            .new_cdata(CdataValue::External {
                ctype: 12,
                payload: 0,
            })
            .unwrap();
        let number = runtime.heap.new_cdata(CdataValue::Int64(23)).unwrap();
        let mut env = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        env.cdata_call = Some(target::<ConcreteEnvironment>);
        assert_eq!(
            env.run(external, &[TRUE_VALUE], RunConfig::default())
                .unwrap(),
            vec![int(7), int(8)]
        );
        assert!(env
            .run(number, &[TRUE_VALUE], RunConfig::default())
            .is_err());
        assert_eq!(env.runtime.last_error, Some(RuntimeError::TypeError));
        env.cdata_call = Some(constructor::<ConcreteEnvironment>);
        let created = env.run(ctype, &[int(91)], RunConfig::default()).unwrap();
        assert_eq!(
            env.runtime.heap.cdata(created[0]).unwrap(),
            CdataValue::External {
                ctype: 13,
                payload: 91
            }
        );
        env.cdata_call = Some(cannot_yield::<ConcreteEnvironment>);
        assert!(matches!(
            env.start_run(external, &[], RunConfig::default(), 100).unwrap(),
            RunProgress::Returned(values) if values == vec![int(1)]
        ));
    }
}

#[test]
fn luajit_host_cdata_uses_target_operations_without_losing_identity() {
    fn target<E: ReferenceEnvironment>(
        env: &mut RuntimeEnvironment<'_, '_, E>,
        operation: CdataOperation,
        left: u128,
        right: u128,
    ) -> Result<CdataOutcome, EnvironmentError> {
        assert_ne!(left, right);
        let a = env.runtime.heap.cdata(left).unwrap();
        let b = env.runtime.heap.cdata(right).unwrap();
        assert_eq!(
            a,
            CdataValue::External {
                ctype: 21,
                payload: 5
            }
        );
        assert_eq!(
            b,
            CdataValue::External {
                ctype: 21,
                payload: 5
            }
        );
        match operation {
            CdataOperation::Comparison(0) => Ok(CdataOutcome::Predicate(true)),
            CdataOperation::Arithmetic(6) => Ok(CdataOutcome::Value(
                env.runtime
                    .heap
                    .new_cdata(CdataValue::External {
                        ctype: 21,
                        payload: 10,
                    })
                    .unwrap(),
            )),
            _ => panic!("unexpected external cdata operation"),
        }
    }

    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        let check = [
            word(v, Code::LjKpri, &[2, 1]),
            word(v, Code::LjKpri, &[3, 2]),
            word(v, Code::LjIseqv, &[0, 1]),
            word(v, Code::LjJmp, &[0, 1]),
            word(v, Code::LjRet1, &[2, 2]),
            word(v, Code::LjRet1, &[3, 2]),
        ];
        let arithmetic = [
            word(v, Code::LjAddvv, &[2, 0, 1]),
            word(v, Code::LjRet1, &[2, 2]),
        ];
        for (words, comparison) in [(&check[..], true), (&arithmetic[..], false)] {
            let bytes = luajit_cdata_chunk_with_params(v, words, &[], &[], 4, 2);
            let module = LuaModule::parse(&bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let root = runtime.load_root().unwrap();
            let left = runtime
                .heap
                .new_cdata(CdataValue::External {
                    ctype: 21,
                    payload: 5,
                })
                .unwrap();
            let right = runtime
                .heap
                .new_cdata(CdataValue::External {
                    ctype: 21,
                    payload: 5,
                })
                .unwrap();
            let mut env = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            if comparison {
                assert_eq!(
                    env.run(root, &[left, right], RunConfig::default()).unwrap(),
                    vec![FALSE_VALUE]
                );
            }
            env.cdata_operation = Some(target::<ConcreteEnvironment>);
            let returned = env.run(root, &[left, right], RunConfig::default()).unwrap();
            if comparison {
                assert_eq!(returned, vec![TRUE_VALUE]);
            } else {
                assert_eq!(
                    env.runtime.heap.cdata(returned[0]).unwrap(),
                    CdataValue::External {
                        ctype: 21,
                        payload: 10
                    }
                );
            }
        }
    }
}

#[test]
fn luajit_cdata_arithmetic_boxes_exact_64_bit_results() {
    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        for (code, left, right, expected) in [
            (
                Code::LjAddvv,
                CdataValue::Int64(i64::MAX),
                CdataValue::Int64(1),
                CdataValue::Int64(i64::MIN),
            ),
            (
                Code::LjSubvv,
                CdataValue::Int64(i64::MIN),
                CdataValue::Int64(1),
                CdataValue::Int64(i64::MAX),
            ),
            (
                Code::LjMulvv,
                CdataValue::Int64(1 << 62),
                CdataValue::Int64(4),
                CdataValue::Int64(0),
            ),
            (
                Code::LjDivvv,
                CdataValue::Int64(-7),
                CdataValue::Int64(2),
                CdataValue::Int64(-3),
            ),
            (
                Code::LjModvv,
                CdataValue::Int64(-7),
                CdataValue::Int64(2),
                CdataValue::Int64(-1),
            ),
            (
                Code::LjDivvv,
                CdataValue::Int64(7),
                CdataValue::Int64(0),
                CdataValue::Int64(i64::MIN),
            ),
            (
                Code::LjDivvv,
                CdataValue::Int64(i64::MIN),
                CdataValue::Int64(-1),
                CdataValue::Int64(i64::MIN),
            ),
            (
                Code::LjModvv,
                CdataValue::Int64(i64::MIN),
                CdataValue::Int64(-1),
                CdataValue::Int64(0),
            ),
            (
                Code::LjPow,
                CdataValue::Int64(2),
                CdataValue::Int64(3),
                CdataValue::Int64(8),
            ),
            (
                Code::LjPow,
                CdataValue::Int64(2),
                CdataValue::Int64(-1),
                CdataValue::Int64(0),
            ),
            (
                Code::LjPow,
                CdataValue::Int64(0),
                CdataValue::Int64(-1),
                CdataValue::Int64(i64::MAX),
            ),
            (
                Code::LjAddvv,
                CdataValue::Uint64(u64::MAX),
                CdataValue::Uint64(2),
                CdataValue::Uint64(1),
            ),
            (
                Code::LjAddvv,
                CdataValue::Int64(-1),
                CdataValue::Uint64(1),
                CdataValue::Uint64(0),
            ),
            (
                Code::LjDivvv,
                CdataValue::Uint64(u64::MAX),
                CdataValue::Uint64(2),
                CdataValue::Uint64(u64::MAX / 2),
            ),
            (
                Code::LjUnm,
                CdataValue::Int64(i64::MIN),
                CdataValue::Int64(0),
                CdataValue::Int64(i64::MIN),
            ),
        ] {
            let fields = if code == Code::LjUnm {
                vec![2, 0]
            } else {
                vec![2, 0, 1]
            };
            let words = [
                word(v, Code::LjKcdata, &[0, 0]),
                word(v, Code::LjKcdata, &[1, 1]),
                word(v, code, &fields),
                word(v, Code::LjRet1, &[2, 2]),
            ];
            let bytes = luajit_cdata_chunk(v, &words, &[left, right], &[], 3);
            let module = LuaModule::parse(&bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let callable = runtime.load_root().unwrap();
            let mut env = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            let returned = env.run(callable, &[], RunConfig::default()).unwrap();
            assert_eq!(returned.len(), 1);
            assert_eq!(
                env.runtime.heap.cdata(returned[0]).unwrap(),
                expected,
                "{v:?} {code:?} {left:?} {right:?}"
            );
        }
    }
}

#[test]
fn luajit_cdata_arithmetic_converts_lua_numbers_and_preserves_ffi_boundary() {
    fn convert_large_number(number: f64, unsigned: bool) -> Result<u64, EnvironmentError> {
        assert_eq!(number, 9223372036854775808.0);
        assert!(!unsigned);
        Ok(i64::MIN as u64)
    }
    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        for (code, cdata, number, reversed, expected) in [
            (
                Code::LjAddvv,
                CdataValue::Int64(2),
                1.9,
                false,
                CdataValue::Int64(3),
            ),
            (
                Code::LjSubvv,
                CdataValue::Int64(3),
                2.4,
                true,
                CdataValue::Int64(-1),
            ),
            (
                Code::LjAddvv,
                CdataValue::Uint64(u64::MAX),
                -1.2,
                false,
                CdataValue::Uint64(u64::MAX - 1),
            ),
        ] {
            let words = [
                word(v, Code::LjKcdata, &[u16::from(reversed) as i64, 0]),
                word(v, Code::LjKnum, &[u16::from(!reversed) as i64, 0]),
                word(v, code, &[2, 0, 1]),
                word(v, Code::LjRet1, &[2, 2]),
            ];
            let bytes = luajit_cdata_chunk(v, &words, &[cdata], &[number], 3);
            let module = LuaModule::parse(&bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let callable = runtime.load_root().unwrap();
            let mut env = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            let returned = env.run(callable, &[], RunConfig::default()).unwrap();
            assert_eq!(
                env.runtime.heap.cdata(returned[0]).unwrap(),
                expected,
                "{v:?} {code:?} {cdata:?} {number}"
            );
        }
        let words = [
            word(v, Code::LjKcdata, &[0, 0]),
            word(v, Code::LjKnum, &[1, 0]),
            word(v, Code::LjAddvv, &[2, 0, 1]),
            word(v, Code::LjRet1, &[2, 2]),
        ];
        let bytes = luajit_cdata_chunk(
            v,
            &words,
            &[CdataValue::Int64(1)],
            &[9223372036854775808.0],
            3,
        );
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let callable = runtime.load_root().unwrap();
        let mut env = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        assert!(matches!(
            env.run(callable, &[], RunConfig::default()),
            Err(EnvironmentError::Unsupported { surface, .. }) if surface == "LuaJIT FFI arithmetic"
        ));
        env.cdata_number_conversion = Some(x64_cdata_number_conversion);
        let returned = env.run(callable, &[], RunConfig::default()).unwrap();
        assert_eq!(
            env.runtime.heap.cdata(returned[0]).unwrap(),
            CdataValue::Int64(i64::MIN + 1)
        );
        env.cdata_number_conversion = Some(convert_large_number);
        let returned = env.run(callable, &[], RunConfig::default()).unwrap();
        assert_eq!(
            env.runtime.heap.cdata(returned[0]).unwrap(),
            CdataValue::Int64(i64::MIN + 1)
        );

        let bytes = luajit_cdata_chunk(
            v,
            &words,
            &[CdataValue::Complex64 {
                real: 1.0f64.to_bits(),
                imag: 0,
            }],
            &[1.0],
            3,
        );
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let callable = runtime.load_root().unwrap();
        let mut env = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        assert!(matches!(
            env.run(callable, &[], RunConfig::default()),
            Err(EnvironmentError::Unsupported { surface, .. }) if surface == "LuaJIT FFI arithmetic"
        ));
    }
}

#[test]
fn luajit_cdata_arithmetic_reads_vn_and_nv_number_constants() {
    for version in [Version::LuaJit21, Version::LuaJit21BitOps] {
        for (code, cdata, number, expected) in [
            (
                Code::LjAddvn,
                CdataValue::Int64(5),
                2.9,
                CdataValue::Int64(7),
            ),
            (
                Code::LjAddnv,
                CdataValue::Int64(5),
                2.9,
                CdataValue::Int64(7),
            ),
            (
                Code::LjSubvn,
                CdataValue::Int64(5),
                2.9,
                CdataValue::Int64(3),
            ),
            (
                Code::LjSubnv,
                CdataValue::Int64(5),
                2.9,
                CdataValue::Int64(-3),
            ),
            (
                Code::LjMulvn,
                CdataValue::Int64(5),
                2.9,
                CdataValue::Int64(10),
            ),
            (
                Code::LjMulnv,
                CdataValue::Int64(5),
                2.9,
                CdataValue::Int64(10),
            ),
            (
                Code::LjDivvn,
                CdataValue::Int64(5),
                2.9,
                CdataValue::Int64(2),
            ),
            (
                Code::LjDivnv,
                CdataValue::Int64(5),
                2.9,
                CdataValue::Int64(0),
            ),
            (
                Code::LjModvn,
                CdataValue::Int64(-5),
                2.9,
                CdataValue::Int64(-1),
            ),
            (
                Code::LjModnv,
                CdataValue::Int64(-5),
                2.9,
                CdataValue::Int64(2),
            ),
        ] {
            let words = [
                word(version, Code::LjKcdata, &[0, 0]),
                word(version, code, &[1, 0, 0]),
                word(version, Code::LjRet1, &[1, 2]),
            ];
            let bytes = luajit_cdata_chunk(version, &words, &[cdata], &[number], 2);
            let module = LuaModule::parse(&bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let callable = runtime.load_root().unwrap();
            let mut env = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            let returned = env.run(callable, &[], RunConfig::default()).unwrap();
            assert_eq!(
                env.runtime.heap.cdata(returned[0]).unwrap(),
                expected,
                "{version:?} {code:?} {cdata:?} {number}"
            );
        }
    }
}

#[test]
fn luajit_cdata_bitwise_uses_wide_values_and_first_operand_shift_type() {
    let v = Version::LuaJit21BitOps;
    for (code, left, right, expected) in [
        (
            Code::LjBand,
            CdataValue::Int64(-1),
            CdataValue::Uint64(255),
            CdataValue::Uint64(255),
        ),
        (
            Code::LjBor,
            CdataValue::Int64(1),
            CdataValue::Uint64(1 << 63),
            CdataValue::Uint64((1 << 63) | 1),
        ),
        (
            Code::LjBxor,
            CdataValue::Int64(-1),
            CdataValue::Uint64(u64::MAX),
            CdataValue::Uint64(0),
        ),
        (
            Code::LjBshl,
            CdataValue::Int64(1),
            CdataValue::Int64(40),
            CdataValue::Int64(1 << 40),
        ),
        (
            Code::LjBshl,
            CdataValue::Int64(1),
            CdataValue::Uint64(2),
            CdataValue::Int64(4),
        ),
        (
            Code::LjBshr,
            CdataValue::Uint64(u64::MAX),
            CdataValue::Int64(1),
            CdataValue::Uint64(i64::MAX as u64),
        ),
        (
            Code::LjBsar,
            CdataValue::Int64(-2),
            CdataValue::Int64(1),
            CdataValue::Int64(-1),
        ),
        (
            Code::LjBnot,
            CdataValue::Int64(0),
            CdataValue::Int64(0),
            CdataValue::Int64(-1),
        ),
    ] {
        let fields = if code == Code::LjBnot {
            vec![2, 0]
        } else {
            vec![2, 0, 1]
        };
        let words = [
            word(v, Code::LjKcdata, &[0, 0]),
            word(v, Code::LjKcdata, &[1, 1]),
            word(v, code, &fields),
            word(v, Code::LjRet1, &[2, 2]),
        ];
        let bytes = luajit_cdata_chunk(v, &words, &[left, right], &[], 3);
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let callable = runtime.load_root().unwrap();
        let mut env = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let returned = env.run(callable, &[], RunConfig::default()).unwrap();
        assert_eq!(
            env.runtime.heap.cdata(returned[0]).unwrap(),
            expected,
            "{code:?} {left:?} {right:?}"
        );
    }
    let words = [
        word(v, Code::LjKnum, &[0, 0]),
        word(v, Code::LjKcdata, &[1, 0]),
        word(v, Code::LjBshl, &[2, 0, 1]),
        word(v, Code::LjRet1, &[2, 2]),
    ];
    let bytes = luajit_cdata_chunk(v, &words, &[CdataValue::Int64(40)], &[1.0], 3);
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let callable = runtime.load_root().unwrap();
    let mut env = RuntimeEnvironment::new(power_environment::Environment::default(), runtime);
    assert_eq!(
        env.run(callable, &[], RunConfig::default()).unwrap(),
        vec![float(256.0)]
    );

    // With a cdata left operand, LuaJIT reconverts the numeric count to i64;
    // num2bit(1.9) would round to two and produce four instead.
    let words = [
        word(v, Code::LjKcdata, &[0, 0]),
        word(v, Code::LjKnum, &[1, 0]),
        word(v, Code::LjBshl, &[2, 0, 1]),
        word(v, Code::LjRet1, &[2, 2]),
    ];
    let bytes = luajit_cdata_chunk(v, &words, &[CdataValue::Int64(1)], &[1.9], 3);
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let callable = runtime.load_root().unwrap();
    let mut env = RuntimeEnvironment::new(power_environment::Environment::default(), runtime);
    let returned = env.run(callable, &[], RunConfig::default()).unwrap();
    assert_eq!(
        env.runtime.heap.cdata(returned[0]).unwrap(),
        CdataValue::Int64(2)
    );

    // BAND uses 64-bit FFI conversion when either operand is cdata.
    let words = [
        word(v, Code::LjKnum, &[0, 0]),
        word(v, Code::LjKcdata, &[1, 0]),
        word(v, Code::LjBand, &[2, 0, 1]),
        word(v, Code::LjRet1, &[2, 2]),
    ];
    let bytes = luajit_cdata_chunk(
        v,
        &words,
        &[CdataValue::Uint64(u64::MAX)],
        &[4294967296.0],
        3,
    );
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let callable = runtime.load_root().unwrap();
    let mut env = RuntimeEnvironment::new(power_environment::Environment::default(), runtime);
    let returned = env.run(callable, &[], RunConfig::default()).unwrap();
    assert_eq!(
        env.runtime.heap.cdata(returned[0]).unwrap(),
        CdataValue::Uint64(1 << 32)
    );

    // The preliminary num2bit FP request still runs, then the selected x64
    // FFI conversion supplies the wide operand beyond the unsigned range.
    let bytes = luajit_cdata_chunk(
        v,
        &words,
        &[CdataValue::Uint64(u64::MAX)],
        &[18446744073709551616.0 + 4096.0],
        3,
    );
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let callable = runtime.load_root().unwrap();
    let mut env = RuntimeEnvironment::new(power_environment::Environment::default(), runtime);
    assert!(matches!(
        env.run(callable, &[], RunConfig::default()),
        Err(EnvironmentError::Unsupported { surface, .. }) if surface == "LuaJIT FFI bitwise"
    ));
    env.cdata_number_conversion = Some(x64_cdata_number_conversion);
    let returned = env.run(callable, &[], RunConfig::default()).unwrap();
    assert_eq!(
        env.runtime.heap.cdata(returned[0]).unwrap(),
        CdataValue::Uint64(4096)
    );
}

#[test]
fn luajit_host_cdata_bit_conversion_preserves_operand_order_and_rank() {
    fn convert<E: ReferenceEnvironment>(
        env: &mut RuntimeEnvironment<'_, '_, E>,
        value: u128,
    ) -> Result<(u64, bool), EnvironmentError> {
        match env.runtime.heap.cdata(value).unwrap() {
            CdataValue::External { ctype: 1, payload } => Ok((payload, false)),
            CdataValue::External { ctype: 2, payload } => Ok((payload, true)),
            _ => panic!("unexpected host cdata"),
        }
    }
    fn refuse<E: ReferenceEnvironment>(
        _: &mut RuntimeEnvironment<'_, '_, E>,
        _: u128,
    ) -> Result<(u64, bool), EnvironmentError> {
        Err(EnvironmentError::unsupported(
            "test FFI bit conversion",
            "refused",
        ))
    }
    let v = Version::LuaJit21BitOps;
    let band = [
        word(v, Code::LjBand, &[2, 0, 1]),
        word(v, Code::LjRet1, &[2, 2]),
    ];
    let bytes = luajit_cdata_chunk_with_params(v, &band, &[], &[], 3, 2);
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let root = runtime.load_root().unwrap();
    let external = runtime
        .heap
        .new_cdata(CdataValue::External {
            ctype: 1,
            payload: 0xff,
        })
        .unwrap();
    let mut env = RuntimeEnvironment::new(power_environment::Environment::default(), runtime);
    assert!(matches!(
        env.run(root, &[external, float(3.0)], RunConfig::default()),
        Err(EnvironmentError::Unsupported { surface, .. }) if surface == "LuaJIT FFI bitwise"
    ));
    env.cdata_bit_conversion = Some(refuse::<power_environment::Environment>);
    assert!(matches!(
        env.run(root, &[external, float(3.0)], RunConfig::default()),
        Err(EnvironmentError::Unsupported { surface, .. }) if surface == "test FFI bit conversion"
    ));
    assert!(env.inner.requests.is_empty());
    env.cdata_bit_conversion = Some(convert::<power_environment::Environment>);
    let result = env
        .run(root, &[external, float(3.0)], RunConfig::default())
        .unwrap();
    assert_eq!(
        env.runtime.heap.cdata(result[0]).unwrap(),
        CdataValue::Int64(3)
    );
    assert!(matches!(
        env.inner.requests.as_slice(),
        [
            FloatingPointRequest::Binary { .. },
            FloatingPointRequest::ToInteger { .. }
        ]
    ));

    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let root = runtime.load_root().unwrap();
    let signed = runtime.heap.new_cdata(CdataValue::Int64(-1)).unwrap();
    let unsigned = runtime
        .heap
        .new_cdata(CdataValue::External {
            ctype: 2,
            payload: 0xf0,
        })
        .unwrap();
    let mut env = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    env.cdata_bit_conversion = Some(convert::<ConcreteEnvironment>);
    let result = env
        .run(root, &[signed, unsigned], RunConfig::default())
        .unwrap();
    assert_eq!(
        env.runtime.heap.cdata(result[0]).unwrap(),
        CdataValue::Uint64(0xf0)
    );

    let shift = [
        word(v, Code::LjBshl, &[2, 0, 1]),
        word(v, Code::LjRet1, &[2, 2]),
    ];
    let bytes = luajit_cdata_chunk_with_params(v, &shift, &[], &[], 3, 2);
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let root = runtime.load_root().unwrap();
    let count = runtime
        .heap
        .new_cdata(CdataValue::External {
            ctype: 2,
            payload: 2,
        })
        .unwrap();
    let mut env = RuntimeEnvironment::new(power_environment::Environment::default(), runtime);
    env.cdata_bit_conversion = Some(convert::<power_environment::Environment>);
    assert_eq!(
        env.run(root, &[int(1), count], RunConfig::default())
            .unwrap(),
        vec![float(4.0)]
    );
    assert!(matches!(
        env.inner.requests.as_slice(),
        [FloatingPointRequest::FromInteger {
            to_bits: 64,
            signed: true,
            ..
        }]
    ));
}

#[test]
fn failed_closure_allocation_does_not_create_open_cells_or_publish_a_handle() {
    for &bytes in FIXTURES {
        let m = LuaModule::parse(bytes).unwrap();
        let root = m.root_index();
        let f = m.decode_function(root).unwrap();
        let new = f
            .original_instructions()
            .find(|i| i.route() == LuaRoute::Object(object::ObjectRoute::Closure))
            .unwrap();
        let objects = 2 + m.prototypes()[root].upvalue_count as usize;
        let mut runtime = LuaRuntime::new(
            &m,
            HeapLimits {
                objects,
                ..HeapLimits::default()
            },
        )
        .unwrap();
        let entry = runtime.load_root().unwrap();
        runtime.bind_activation(0x2000, entry).unwrap();
        assert_eq!(
            runtime.bind_activation(0x2000, entry),
            Err(RuntimeError::InvalidActivation)
        );
        assert_eq!(
            runtime.bind_activation(0x2010, entry),
            Err(RuntimeError::InvalidActivation)
        );
        assert_eq!(
            runtime.bind_activation(u64::MAX, entry),
            Err(RuntimeError::AddressOverflow)
        );
        let mut e = RuntimeEnvironment::new(state(&[int(29); 256]), runtime);
        let result = execute(new, &mut e);
        assert!(result.completion.is_err());
        assert_eq!(e.runtime.last_error, Some(RuntimeError::ObjectLimit));
        assert_eq!(e.runtime.heap.object_count(), objects);
        assert_eq!(
            get(&e.inner, new.instruction().a().unwrap() as usize),
            int(29)
        );
        e.runtime.unbind_activation(0x2000).unwrap(); // no leaked open cells
    }
}

#[test]
fn a_faulting_capture_snapshot_leaves_all_cells_open_for_a_valid_retry() {
    let m = LuaModule::parse(FIXTURES[3]).unwrap();
    let root = m.root_index();
    let f = m.decode_function(root).unwrap();
    let new = f
        .original_instructions()
        .find(|i| i.route() == LuaRoute::Object(object::ObjectRoute::Closure))
        .unwrap();
    let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    runtime.bind_activation(0x2000, entry).unwrap();
    let mut e = RuntimeEnvironment::new(state(&[int(39); 256]), runtime);
    normal(new, &mut e);
    let child_closure = get(&e.inner, new.instruction().a().unwrap() as usize);
    let child = e.runtime.closure_prototype(child_closure).unwrap();
    e.runtime.bind_activation(0x4000, child_closure).unwrap();
    let locals: Vec<_> = sources(&m, new, child)
        .into_iter()
        .enumerate()
        .filter_map(|(uv, c)| {
            if let CaptureSource::Local(slot) = c {
                Some((uv, slot))
            } else {
                None
            }
        })
        .collect();
    assert!(locals.len() >= 2);
    let RuntimeEnvironment { inner, runtime, .. } = e;
    let injection = NthMemoryFault::loads(
        std::num::NonZeroUsize::new(2).unwrap(),
        FaultKind::software("LUA_TEST_MEMORY_FAULT"),
    );
    let mut e = RuntimeEnvironment::new(FaultInjectingEnvironment::new(inner, injection), runtime);
    assert!(matches!(
        e.close_upvalues(0x2000, root, 0),
        Err(EnvironmentError::ArchitecturalMemoryFault { ordinal: 2, .. })
    ));
    for &(uv, slot) in &locals {
        set(e.inner.inner_mut(), slot as usize, int(77));
        assert_eq!(e.read_upvalue(0x4000, child, uv).unwrap(), int(77));
    }
    e.close_upvalues(0x2000, root, 0).unwrap();
    for (uv, slot) in locals {
        set(e.inner.inner_mut(), slot as usize, int(98));
        assert_eq!(e.read_upvalue(0x4000, child, uv).unwrap(), int(77));
    }
}

#[test]
fn numeric_string_bitwise_coercion_runs_without_a_driver_and_preserves_ports() {
    let m = LuaModule::parse(FIXTURES[2]).unwrap();
    let f = sequence(&m, &[word(Version::Lua53, Code::Band, &[0, 1, 2])]);
    let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let a = r.heap.intern(b"0xffffffffffffffff").unwrap();
    let b = r.heap.intern(b"3").unwrap();
    let mut e = RuntimeEnvironment::new(state(&[int(91), a, b]), r);
    e.inner
        .set_register(LUA_LINK, BitVector::from_u64(0x1234, 64).unwrap())
        .unwrap();
    through_helpers(&f, &test_insns(&f)[0], &mut e);
    assert_eq!(get(&e.inner, 0), int(3));
    assert_eq!(get(&e.inner, 1), a);
    assert_eq!(get(&e.inner, 2), b);
    assert_eq!(e.read_register(LUA_FRAME).unwrap().low_u64(), 0x2000);
    assert_eq!(e.read_register(LUA_LINK).unwrap().low_u64(), 0x1234);
    assert_eq!(e.runtime.active_frames().count(), 0);
}

#[test]
fn integer_loop_limit_strings_prepare_without_a_driver_and_preserve_register_ports() {
    let m = LuaModule::parse(FIXTURES[2]).unwrap();
    let f = sequence(
        &m,
        &[
            word(Version::Lua53, Code::Forprep, &[0, 1]),
            word(Version::Lua53, Code::Move, &[0, 0, 0]),
            word(Version::Lua53, Code::Forloop, &[0, -2]),
        ],
    );
    let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let limit = r.heap.intern(b"4").unwrap();
    let mut e = RuntimeEnvironment::new(state(&[int(1), limit, int(1), int(99)]), r);
    e.inner
        .set_register(LUA_LINK, BitVector::from_u64(0x1234, 64).unwrap())
        .unwrap();
    let coerce = f
        .instructions()
        .iter()
        .find(|i| i.route() == LuaRoute::Loop(architectura::lua::loops::LoopRoute::CoercePrep))
        .unwrap();
    normal(coerce, &mut e);
    assert_eq!(get(&e.inner, 0), int(0));
    assert_eq!(get(&e.inner, 1), int(4));
    assert_eq!(get(&e.inner, 2), int(1));
    assert_eq!(get(&e.inner, 3), int(99));
    assert_eq!(e.read_register(LUA_FRAME).unwrap().low_u64(), 0x2000);
    assert_eq!(e.read_register(LUA_LINK).unwrap().low_u64(), 0x1234);
}
#[test]
fn lua54_power_requires_an_fp_binding_before_entering_the_library() {
    let m = LuaModule::parse(FIXTURES[3]).unwrap();
    let f = power_sequence(&m);
    let runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(state(&[int(91), float(2.0), float(3.0)]), runtime);
    e.power = |_, _| panic!("library must not run after an unresolved FP comparison");
    let entry = f
        .instructions()
        .iter()
        .find(|i| i.route() == LuaRoute::Float(scalar::ScalarOp::Pow))
        .unwrap();
    let report = execute(entry, &mut e);
    assert!(report.completion.is_err());
    assert_eq!(get(&e.inner, 0), int(91));
}
