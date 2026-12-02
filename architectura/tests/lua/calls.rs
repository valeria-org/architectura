use architectura::lua::{
    flua::{self, Code, Version},
    runtime::*,
    *,
};
use architectura::reference::{ConcreteEnvironment, EnvironmentError, FloatingPointRequest};
#[path = "support/arithmetic.rs"]
mod arithmetic;
#[path = "support/base_functions.rs"]
mod base_functions;
#[path = "support/callable.rs"]
mod callable;
#[path = "support/coercion.rs"]
mod coercion;
#[path = "support/concat.rs"]
mod concat;
#[path = "support/coroutines.rs"]
mod coroutines;
#[path = "support/cursor.rs"]
mod cursor;
#[path = "support/debug_chunk.rs"]
mod debug_chunk;
#[path = "support/dualnum_constants.rs"]
mod dualnum_constants;
#[path = "support/dualnum_numeric.rs"]
mod dualnum_numeric;
#[path = "support/failed_runs.rs"]
mod failed_runs;
#[path = "support/ffi_gc.rs"]
mod ffi_gc;
#[path = "support/ffi_metatype.rs"]
mod ffi_metatype;
#[path = "support/finalizers.rs"]
mod finalizers;
#[path = "support/garbage_collection.rs"]
mod garbage_collection;
#[path = "support/integral.rs"]
mod integral;
#[path = "support/iterators.rs"]
mod iterators;
#[path = "support/length.rs"]
mod length;
#[path = "support/list_chunk.rs"]
mod list_chunk;
#[path = "support/locations.rs"]
mod locations;
#[path = "support/loop_coercion.rs"]
mod loop_coercion;
#[path = "support/metatables.rs"]
mod metatables;
#[path = "support/modern_binary32.rs"]
mod modern_binary32;
#[path = "support/multres.rs"]
mod multres;
#[path = "support/numeric_text_fp.rs"]
mod numeric_text_fp;
#[path = "support/object_comparison.rs"]
mod object_comparison;
#[path = "support/parked_runs.rs"]
mod parked_runs;
#[path = "support/power_environment.rs"]
mod power_environment;
#[path = "support/protected_calls.rs"]
mod protected_calls;
#[path = "support/raised_values.rs"]
mod raised_values;
#[path = "support/restored_runtime.rs"]
mod restored_runtime;
#[path = "support/scopes.rs"]
mod scopes;
#[path = "support/shutdown.rs"]
mod shutdown;
#[path = "support/shutdown_scopes.rs"]
mod shutdown_scopes;
#[path = "support/string_arithmetic.rs"]
mod string_arithmetic;
#[path = "support/string_dump.rs"]
mod string_dump;
#[path = "support/string_format.rs"]
mod string_format;
#[path = "support/string_library.rs"]
mod string_library;
#[path = "support/string_pack.rs"]
mod string_pack;
#[path = "support/table_chunk.rs"]
mod table_chunk;
#[path = "support/vm_errors.rs"]
mod vm_errors;
#[path = "support/weak_collection.rs"]
mod weak_collection;

fn int(n: i64) -> u128 {
    INTEGER_TAG | u128::from(n as u64)
}
fn float(n: f64) -> u128 {
    FLOAT_TAG | u128::from(n.to_bits())
}
fn word(v: Version, code: Code, fields: &[i64]) -> u32 {
    let mut i = flua::decode_word(v, u32::from(code.op_code(v).unwrap().opcode), 0);
    for (n, &value) in fields.iter().enumerate() {
        assert!(i.set_field(n as u32, value));
    }
    i.encode().unwrap()
}
const NUMBERS: &[&[u8]] = &[
    include_bytes!("fixtures/numbers51.luac"),
    include_bytes!("fixtures/numbers52.luac"),
    include_bytes!("fixtures/numbers53.luac"),
    include_bytes!("fixtures/numbers54.luac"),
    include_bytes!("fixtures/numbers-luajit.luac"),
];

#[test]
fn complete_compiler_functions_return_all_values_through_lifted_semantics() {
    for &bytes in NUMBERS {
        let m = LuaModule::parse(bytes).unwrap();
        let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let results = e.run(entry, &[], RunConfig::default()).unwrap();
        assert_eq!(results.len(), 9);
        assert_eq!(&results[..3], &[0, FALSE_VALUE, TRUE_VALUE]);
        let modern = matches!(m.header().version, Version::Lua53 | Version::Lua54);
        assert_eq!(results[3], if modern { int(123) } else { float(123.0) });
        assert_eq!(results[4], if modern { int(-123) } else { float(-123.0) });
        assert_eq!(results[5], float(1.25));
        assert_eq!(results[6], float(-0.0));
        assert_eq!(e.runtime.heap.string(results[7]).unwrap(), b"short");
        assert!(e.runtime.heap.string(results[8]).unwrap().len() > 255);
        assert_eq!(e.runtime.last_run.unwrap().peak_depth, 1);
        assert!(e.runtime.last_run.unwrap().instructions > 1);
    }
}

fn echo(
    _e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    Ok(args.to_vec())
}
fn patched_root(source: &[u8], build: impl FnOnce(&LuaModule<'_>) -> Vec<u32>) -> Vec<u8> {
    let m = LuaModule::parse(source).unwrap();
    let p = &m.prototypes()[m.root_index()];
    let v = m.header().version;
    let mut words = if v == Version::Lua54 {
        vec![word(v, Code::Varargprep, &[0])]
    } else {
        vec![]
    };
    words.extend(build(&m));
    assert!(words.len() <= p.instructions().len());
    let ret = if v.is_luajit() {
        word(v, Code::LjRet0, &[0, 1])
    } else {
        word(
            v,
            Code::Return,
            &[0, 1, if v == Version::Lua54 { 1 } else { 0 }],
        )
    };
    let mut bytes = source.to_vec();
    for i in 0..p.instructions().len() {
        let at = p.code_offset() + i * 4;
        bytes[at..at + 4].copy_from_slice(&words.get(i).copied().unwrap_or(ret).to_le_bytes());
    }
    bytes
}
fn key_index(m: &LuaModule<'_>) -> i64 {
    m.constants(m.root_index())
        .unwrap()
        .values
        .iter()
        .position(|c| *c == LuaConstant::String(b"short"))
        .unwrap() as i64
}
fn get_function(m: &LuaModule<'_>) -> u32 {
    let v = m.header().version;
    let k = key_index(m);
    if v.is_luajit() {
        word(v, Code::LjGget, &[0, k])
    } else if v == Version::Lua51 {
        word(v, Code::Getglobal, &[0, k])
    } else {
        word(
            v,
            Code::Gettabup,
            &[0, 0, if v == Version::Lua54 { k } else { k + 256 }],
        )
    }
}

#[test]
fn native_calls_forward_open_ranges_and_fixed_padding_and_truncation() {
    for &source in NUMBERS {
        for wanted in [None, Some(0u32), Some(1), Some(3)] {
            let bytes = patched_root(source, |m| {
                let v = m.header().version;
                let offset = if v.is_luajit() { 2 } else { 1 };
                let vararg = if v.is_luajit() {
                    word(v, Code::LjVarg, &[offset, 0, 0])
                } else {
                    word(v, Code::Vararg, &[offset, 0, 0])
                };
                let call = if v.is_luajit() {
                    word(
                        v,
                        Code::LjCallm,
                        &[0, wanted.map_or(0, |n| n + 1) as i64, 0],
                    )
                } else {
                    word(v, Code::Call, &[0, 0, wanted.map_or(0, |n| n + 1) as i64])
                };
                let ret = if v.is_luajit() {
                    if let Some(n) = wanted {
                        word(v, Code::LjRet, &[0, (n + 1) as i64])
                    } else {
                        word(v, Code::LjRetm, &[0, 0])
                    }
                } else {
                    word(
                        v,
                        Code::Return,
                        &[
                            0,
                            wanted.map_or(0, |n| n + 1) as i64,
                            i64::from(v == Version::Lua54),
                        ],
                    )
                };
                vec![get_function(m), vararg, call, ret]
            });
            let m = LuaModule::parse(&bytes).unwrap();
            let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            let key = runtime
                .constant(m.root_index(), key_index(&m) as usize)
                .unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            let native = e.register_native(echo).unwrap();
            e.runtime
                .heap
                .raw_set(e.runtime.globals(), key, native)
                .unwrap();
            let args = [FALSE_VALUE, TRUE_VALUE];
            let result = e.run(entry, &args, RunConfig::default()).unwrap();
            let expected = match wanted {
                None => args.to_vec(),
                Some(n) => (0..n as usize)
                    .map(|i| args.get(i).copied().unwrap_or(0))
                    .collect(),
            };
            assert_eq!(result, expected, "{:?} {wanted:?}", m.header().version);
            assert_eq!(e.inner.register(LUA_FRAME).unwrap().low_u64(), 0);
            assert_eq!(e.inner.register(LUA_LINK).unwrap().low_u64(), 0);
        }
    }
}

#[test]
fn fixed_calls_consume_only_the_encoded_arguments_and_keep_dialect_result_writes() {
    for &source in NUMBERS {
        for wanted in [0, 1, 3] {
            let bytes = patched_root(source, |m| {
                let v = m.header().version;
                let offset = if v.is_luajit() { 2 } else { 1 };
                let vararg = if v.is_luajit() {
                    word(v, Code::LjVarg, &[offset, 3, 0])
                } else if v == Version::Lua54 {
                    word(v, Code::Vararg, &[offset, 0, 3])
                } else {
                    word(v, Code::Vararg, &[offset, 3, 0])
                };
                let call = if v.is_luajit() {
                    word(v, Code::LjCall, &[0, wanted + 1, 3])
                } else {
                    word(v, Code::Call, &[0, 3, wanted + 1])
                };
                let ret = if v.is_luajit() {
                    word(v, Code::LjRet0, &[0, 1])
                } else {
                    word(v, Code::Return, &[0, 1, i64::from(v == Version::Lua54)])
                };
                vec![get_function(m), vararg, call, ret]
            });
            let m = LuaModule::parse(&bytes).unwrap();
            let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            let key = runtime
                .constant(m.root_index(), key_index(&m) as usize)
                .unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            let callback = e.register_native(echo).unwrap();
            e.runtime
                .heap
                .raw_set(e.runtime.globals(), key, callback)
                .unwrap();
            let config = RunConfig::default();
            assert!(e
                .run(entry, &[FALSE_VALUE, TRUE_VALUE, 0], config)
                .unwrap()
                .is_empty());
            let slot = |n: u64| {
                let bytes: Vec<_> = (0..16)
                    .map(|b| {
                        e.inner
                            .memory_byte(
                                LUA_STATE_SPACE,
                                &architectura::reference::BitVector::from_u64(
                                    config.frame_base + n * 16 + b,
                                    64,
                                )
                                .unwrap(),
                            )
                            .unwrap()
                    })
                    .collect();
                u128::from_le_bytes(bytes.try_into().unwrap())
            };
            if m.header().version.is_luajit() || wanted > 0 {
                assert_eq!(slot(0), FALSE_VALUE);
            } else {
                assert_eq!(slot(0), callback);
            }
            if m.header().version.is_luajit() || wanted > 1 {
                assert_eq!(slot(1), TRUE_VALUE);
            } else {
                assert_eq!(slot(1), FALSE_VALUE);
            }
            if wanted == 3 {
                assert_eq!(slot(2), 0);
            }
        }
    }
}

#[test]
fn failed_calls_release_frames_and_reserved_arenas_reject_external_aliases() {
    for &source in NUMBERS {
        let bytes = patched_root(source, |m| {
            let v = m.header().version;
            vec![
                get_function(m),
                if v.is_luajit() {
                    word(v, Code::LjCall, &[0, 1, 1])
                } else {
                    word(v, Code::Call, &[0, 1, 1])
                },
            ]
        });
        let m = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        let key = runtime
            .constant(m.root_index(), key_index(&m) as usize)
            .unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        assert!(matches!(
            e.run(entry, &[], RunConfig::default()),
            Err(EnvironmentError::ArchitecturalFault { .. })
        ));
        assert_eq!(e.runtime.last_error, Some(RuntimeError::TypeError));
        assert_eq!(e.runtime.active_frames().count(), 0);
        assert_eq!(e.inner.register(LUA_FRAME).unwrap().low_u64(), 0);
        let callback = e.register_native(echo).unwrap();
        e.runtime
            .heap
            .raw_set(e.runtime.globals(), key, callback)
            .unwrap();
        assert!(e.run(entry, &[], RunConfig::default()).unwrap().is_empty());
        let config = RunConfig::default();
        for base in [
            config.frame_base - 16,
            config.frame_base + 16,
            config.frame_base + config.values_per_frame as u64 * 16,
        ] {
            e.runtime.bind_activation(base, entry).unwrap();
            assert!(e.run(entry, &[], config).is_err());
            assert_eq!(e.runtime.last_error, Some(RuntimeError::InvalidActivation));
            assert!(e.runtime.last_run.is_none());
            e.runtime.unbind_activation(base).unwrap();
        }
        assert!(e.run(entry, &[], config).unwrap().is_empty());
        assert!(e.runtime.last_error.is_none());
    }
}

const COMMON: &[&[u8]] = &[
    include_bytes!("fixtures/common51.luac"),
    include_bytes!("fixtures/common52.luac"),
    include_bytes!("fixtures/common53.luac"),
    include_bytes!("fixtures/common54.luac"),
    include_bytes!("fixtures/common-luajit.luac"),
];
fn patch_functions(source: &[u8], programs: &[(usize, Vec<u32>)]) -> Vec<u8> {
    let m = LuaModule::parse(source).unwrap();
    let v = m.header().version;
    let mut bytes = source.to_vec();
    for (index, words) in programs {
        let p = &m.prototypes()[*index];
        assert!(
            words.len() <= p.instructions().len(),
            "{index}: {} > {}",
            words.len(),
            p.instructions().len()
        );
        let ret = if v.is_luajit() {
            word(v, Code::LjRet0, &[0, 1])
        } else {
            word(
                v,
                Code::Return,
                &[
                    0,
                    1,
                    if v == Version::Lua54 && p.is_vararg {
                        i64::from(p.num_params) + 1
                    } else {
                        0
                    },
                ],
            )
        };
        for n in 0..p.instructions().len() {
            let at = p.code_offset() + n * 4;
            bytes[at..at + 4].copy_from_slice(&words.get(n).copied().unwrap_or(ret).to_le_bytes());
        }
    }
    bytes
}

#[test]
fn lua54_entry_top_includes_fixed_and_extra_caller_arguments() {
    let v = Version::Lua54;
    let mut bytes = debug_chunk::chunk(
        v,
        flua::Endianness::Little,
        &debug_chunk::Prototype {
            words: 3,
            ..Default::default()
        },
    );
    let original = LuaModule::parse(&bytes).unwrap();
    let offset = original.prototypes()[original.root_index()].code_offset();
    // The synthetic prototype has a one-byte code count immediately after
    // numparams, is_vararg and maxstacksize.
    assert_eq!(&bytes[offset - 4..offset], &[0, 0, 2, 0x83]);
    bytes[offset - 4] = 1;
    bytes[offset..offset + 4].copy_from_slice(&word(v, Code::Return, &[0, 0, 0, 0]).to_le_bytes());
    let m = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    assert_eq!(e.run(entry, &[], RunConfig::default()).unwrap(), vec![0]);
    assert_eq!(
        e.run(entry, &[int(11), int(22), int(33)], RunConfig::default())
            .unwrap(),
        vec![int(11), int(22), int(33)]
    );
    assert!(e
        .run(
            entry,
            &vec![int(1); 257],
            RunConfig {
                values_per_frame: 256,
                ..RunConfig::default()
            }
        )
        .is_err());
    assert_eq!(e.runtime.last_error, Some(RuntimeError::ValueLimit));
}

fn lua54_nested_fixed_chunk(words: usize) -> (Vec<u8>, usize, usize) {
    let v = Version::Lua54;
    let mut bytes = debug_chunk::chunk(
        v,
        flua::Endianness::Little,
        &debug_chunk::Prototype {
            words,
            frame: 8,
            lines: vec![1; words],
            children: vec![debug_chunk::Prototype::default()],
            ..Default::default()
        },
    );
    let parsed = LuaModule::parse(&bytes).unwrap();
    let root = parsed.root_index();
    let child = parsed.prototypes()[root].children()[0];
    let root_offset = parsed.prototypes()[root].code_offset();
    let child_offset = parsed.prototypes()[child].code_offset();
    // Lua 5.4 places numparams, is_vararg and maxstacksize immediately before
    // the one-byte code count for these short synthetic prototypes.
    bytes[root_offset - 3] = 1;
    bytes[child_offset - 4] = 1;
    bytes[child_offset..child_offset + 4]
        .copy_from_slice(&word(v, Code::Return, &[0, 0, 0, 0]).to_le_bytes());
    (bytes, root, root_offset)
}

#[test]
fn lua54_nested_fixed_callee_keeps_extra_arguments_past_its_frame() {
    let v = Version::Lua54;
    let (mut bytes, root, root_offset) = lua54_nested_fixed_chunk(5);
    for tail in [false, true] {
        for (index, instruction) in [
            word(v, Code::Varargprep, &[0]),
            word(v, Code::Closure, &[0, 0]),
            word(v, Code::Vararg, &[1, 0, 0, 0]),
            if tail {
                word(v, Code::Tailcall, &[0, 0, 1, 1])
            } else {
                word(v, Code::Call, &[0, 0, 0, 0])
            },
            word(v, Code::Return, &[0, 0, 1, 1]),
        ]
        .into_iter()
        .enumerate()
        {
            let at = root_offset + index * 4;
            bytes[at..at + 4].copy_from_slice(&instruction.to_le_bytes());
        }
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        let mut environment = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        for arguments in [vec![], vec![int(7)], vec![int(7), int(9), int(11)]] {
            let expected = if arguments.is_empty() {
                vec![0]
            } else {
                arguments.clone()
            };
            assert_eq!(
                environment
                    .run(entry, &arguments, RunConfig::default())
                    .unwrap(),
                expected,
                "tail={tail} arguments={arguments:?}"
            );
            assert_eq!(
                environment.runtime.last_run.unwrap().peak_depth,
                if tail { 1 } else { 2 }
            );
        }
        let (at, instruction) = if tail {
            (root_offset + 3 * 4, word(v, Code::Tailcall, &[0, 0, 1, 0]))
        } else {
            (root_offset + 4 * 4, word(v, Code::Return, &[0, 0, 1, 0]))
        };
        bytes[at..at + 4].copy_from_slice(&instruction.to_le_bytes());
        let invalid = LuaModule::parse(&bytes).unwrap();
        assert!(matches!(
            invalid.decode_function(root),
            Err(LuaDecodeError::Invalid { detail, .. })
                if detail == "Lua 5.4 return can leave a captured or to-be-closed slot open"
        ));
    }
    bytes[root_offset + 3 * 4..root_offset + 4 * 4]
        .copy_from_slice(&word(v, Code::Close, &[0]).to_le_bytes());
    bytes[root_offset + 4 * 4..root_offset + 5 * 4]
        .copy_from_slice(&word(v, Code::Return, &[0, 0, 1, 0]).to_le_bytes());
    let closed = LuaModule::parse(&bytes).unwrap();
    assert!(closed.decode_function(root).is_ok());
    bytes[root_offset - 3] = 0;
    bytes[root_offset..root_offset + 4]
        .copy_from_slice(&word(v, Code::Move, &[0, 0]).to_le_bytes());
    bytes[root_offset + 2 * 4..root_offset + 3 * 4]
        .copy_from_slice(&word(v, Code::Move, &[1, 1]).to_le_bytes());
    bytes[root_offset + 3 * 4..root_offset + 4 * 4]
        .copy_from_slice(&word(v, Code::Move, &[0, 0]).to_le_bytes());
    bytes[root_offset + 4 * 4..root_offset + 5 * 4]
        .copy_from_slice(&word(v, Code::Return0, &[0]).to_le_bytes());
    let invalid = LuaModule::parse(&bytes).unwrap();
    assert!(matches!(
        invalid.decode_function(root),
        Err(LuaDecodeError::Invalid { detail, .. })
            if detail == "Lua 5.4 return can leave a captured or to-be-closed slot open"
    ));
    bytes[root_offset + 4..root_offset + 8]
        .copy_from_slice(&word(v, Code::Tbc, &[0]).to_le_bytes());
    let invalid = LuaModule::parse(&bytes).unwrap();
    assert!(matches!(
        invalid.decode_function(root),
        Err(LuaDecodeError::Invalid { detail, .. })
            if detail == "Lua 5.4 return can leave a captured or to-be-closed slot open"
    ));
    bytes[root_offset + 4 * 4..root_offset + 5 * 4]
        .copy_from_slice(&word(v, Code::Tailcall, &[0, 1, 0, 1]).to_le_bytes());
    let invalid = LuaModule::parse(&bytes).unwrap();
    assert!(matches!(
        invalid.decode_function(root),
        Err(LuaDecodeError::Invalid { detail, .. })
            if detail == "Lua 5.4 tail call has a pending to-be-closed slot"
    ));
    bytes[root_offset + 3 * 4..root_offset + 4 * 4]
        .copy_from_slice(&word(v, Code::Close, &[0]).to_le_bytes());
    let closed = LuaModule::parse(&bytes).unwrap();
    assert!(closed.decode_function(root).is_ok());
}

#[test]
fn lua54_close_verification_checks_every_branch_into_a_return() {
    let v = Version::Lua54;
    let (mut bytes, root, offset) = lua54_nested_fixed_chunk(6);
    for (index, instruction) in [
        word(v, Code::Varargprep, &[0]),
        word(v, Code::Closure, &[0, 0]),
        word(v, Code::Test, &[0, 0, 0, 0]),
        word(v, Code::Jmp, &[1]),
        word(v, Code::Close, &[0]),
        word(v, Code::Return, &[0, 1, 1, 0]),
    ]
    .into_iter()
    .enumerate()
    {
        let at = offset + index * 4;
        bytes[at..at + 4].copy_from_slice(&instruction.to_le_bytes());
    }
    let bypass = LuaModule::parse(&bytes).unwrap();
    assert!(matches!(
        bypass.decode_function(root),
        Err(LuaDecodeError::Invalid { detail, .. })
            if detail == "Lua 5.4 return can leave a captured or to-be-closed slot open"
    ));
    bytes[offset + 3 * 4..offset + 4 * 4].copy_from_slice(&word(v, Code::Jmp, &[0]).to_le_bytes());
    let both_close = LuaModule::parse(&bytes).unwrap();
    assert!(both_close.decode_function(root).is_ok());
    bytes[offset + 4 * 4..offset + 5 * 4]
        .copy_from_slice(&word(v, Code::Close, &[1]).to_le_bytes());
    let wrong_slot = LuaModule::parse(&bytes).unwrap();
    assert!(matches!(
        wrong_slot.decode_function(root),
        Err(LuaDecodeError::Invalid { detail, .. })
            if detail == "Lua 5.4 return can leave a captured or to-be-closed slot open"
    ));
}

#[test]
fn lua54_nested_fixed_extra_arguments_remain_gc_roots() {
    let v = Version::Lua54;
    let (mut bytes, _root, root_offset) = lua54_nested_fixed_chunk(10);
    for (index, instruction) in [
        word(v, Code::Varargprep, &[0]),
        word(v, Code::Closure, &[0, 0]),
        word(v, Code::Newtable, &[1, 0, 0, 0]),
        word(v, Code::Extraarg, &[0]),
        word(v, Code::Newtable, &[2, 0, 0, 0]),
        word(v, Code::Extraarg, &[0]),
        word(v, Code::Newtable, &[3, 0, 0, 0]),
        word(v, Code::Extraarg, &[0]),
        word(v, Code::Call, &[0, 4, 0, 0]),
        word(v, Code::Return, &[0, 0, 1, 1]),
    ]
    .into_iter()
    .enumerate()
    {
        let at = root_offset + index * 4;
        bytes[at..at + 4].copy_from_slice(&instruction.to_le_bytes());
    }
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let mut environment = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    assert_eq!(
        environment
            .start_run(entry, &[], RunConfig::default(), 1)
            .unwrap(),
        RunProgress::Pending
    );
    for _ in 0..64 {
        if environment.active_lua_frames().len() == 2 {
            break;
        }
        assert_eq!(environment.resume_run(1).unwrap(), RunProgress::Pending);
    }
    assert_eq!(environment.active_lua_frames().len(), 2);
    environment.collect_garbage(&[]).unwrap();
    let values = loop {
        match environment.resume_run(1).unwrap() {
            RunProgress::Pending => {}
            RunProgress::Returned(values) => break values,
            other => panic!("unexpected run progress: {other:?}"),
        }
    };
    assert_eq!(values.len(), 3);
    for value in values {
        assert_eq!(value >> 64, 5);
        environment.runtime.heap.validate(value).unwrap();
    }
}

#[test]
fn lua54_vararg_preparation_exposes_only_fixed_parameters_to_open_return() {
    let source = COMMON[3];
    let m = LuaModule::parse(source).unwrap();
    let (new, child) = first_child(&m);
    assert_eq!(m.prototypes()[child].num_params, 1);
    let bytes = patch_functions(
        source,
        &[
            (m.root_index(), relay_root(&m, &new, false)),
            (
                child,
                vec![
                    word(Version::Lua54, Code::Varargprep, &[1]),
                    word(Version::Lua54, Code::Return, &[0, 0, 2, 0]),
                ],
            ),
        ],
    );
    let m = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    assert_eq!(e.run(entry, &[], RunConfig::default()).unwrap(), vec![0]);
    assert_eq!(
        e.run(entry, &[int(7), int(9)], RunConfig::default())
            .unwrap(),
        vec![int(7)]
    );
}

#[test]
fn lua54_open_results_preserve_physical_top_through_ordinary_instructions() {
    fn one(
        _e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
        _args: &[u128],
    ) -> Result<Vec<u128>, EnvironmentError> {
        Ok(vec![INTEGER_TAG | 41])
    }
    let source = COMMON[3];
    for result_count in [1, 2] {
        for separator in [
            None,
            Some(word(Version::Lua54, Code::Move, &[2, 2])),
            Some(word(Version::Lua54, Code::Loadi, &[2, 1])),
            Some(word(Version::Lua54, Code::Jmp, &[0])),
        ] {
            let bytes = patched_root(source, |_| {
                let mut words = vec![
                    word(Version::Lua54, Code::Vararg, &[0, 0, 2, 0]),
                    word(Version::Lua54, Code::Call, &[0, 1, result_count, 0]),
                ];
                words.extend(separator);
                words.push(word(Version::Lua54, Code::Return, &[0, 0, 1, 0]));
                words
            });
            let m = LuaModule::parse(&bytes).unwrap();
            let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            let callback = e.register_native(one).unwrap();
            assert_eq!(
                e.run(entry, &[callback], RunConfig::default()).unwrap(),
                if result_count == 2 {
                    vec![int(41)]
                } else {
                    vec![]
                }
            );
        }
    }
}
fn first_child(m: &LuaModule<'_>) -> (LuaInsn, usize) {
    let f = m.decode_function(m.root_index()).unwrap();
    let new = f
        .original_instructions()
        .find(|i| matches!(i.opcode(), Code::Closure | Code::LjFnew))
        .unwrap()
        .clone();
    let child = if m.header().version.is_luajit() {
        let LuaConstant::Prototype(p) =
            m.constants(m.root_index()).unwrap().values[new.instruction().d().unwrap() as usize]
        else {
            panic!()
        };
        p
    } else {
        m.prototypes()[m.root_index()].children()[new.instruction().bx().unwrap() as usize]
    };
    (new, child)
}
fn relay_root(m: &LuaModule<'_>, new: &LuaInsn, tail: bool) -> Vec<u32> {
    let v = m.header().version;
    let mut words = if v == Version::Lua54 {
        vec![word(v, Code::Varargprep, &[0])]
    } else {
        vec![]
    };
    words.push(word(
        v,
        new.opcode(),
        &[
            0,
            if v.is_luajit() {
                i64::from(new.instruction().d().unwrap())
            } else {
                i64::from(new.instruction().bx().unwrap())
            },
        ],
    ));
    words.extend(new.payload().iter().map(|i| i.encode().unwrap()));
    words.push(if v.is_luajit() {
        word(v, Code::LjVarg, &[2, 0, 0])
    } else {
        word(v, Code::Vararg, &[1, 0, 0])
    });
    if v.is_luajit() {
        if tail {
            words.push(word(v, Code::LjUclo, &[0, 0]));
            words.push(word(v, Code::LjCallmt, &[0, 0]));
        } else {
            words.extend([
                word(v, Code::LjCallm, &[0, 0, 0]),
                word(v, Code::LjUclo, &[0, 0]),
                word(v, Code::LjRetm, &[0, 0]),
            ]);
        }
    } else {
        words.push(word(
            v,
            if tail { Code::Tailcall } else { Code::Call },
            &[
                0,
                0,
                if v == Version::Lua54 && tail { 1 } else { 0 },
                i64::from(v == Version::Lua54 && tail),
            ][..if v == Version::Lua54 { 4 } else { 3 }],
        ));
        if !tail {
            words.push(word(
                v,
                Code::Return,
                &[
                    0,
                    0,
                    i64::from(v == Version::Lua54),
                    i64::from(v == Version::Lua54),
                ][..if v == Version::Lua54 { 4 } else { 3 }],
            ));
        }
    }
    words
}

#[test]
fn lua_calls_and_tail_calls_forward_fixed_parameters_and_all_varargs() {
    for &source in COMMON {
        for tail in [false, true] {
            let m = LuaModule::parse(source).unwrap();
            let v = m.header().version;
            let (new, child) = first_child(&m);
            assert_eq!(m.prototypes()[child].num_params, 1);
            let mut body = if v == Version::Lua54 {
                vec![word(v, Code::Varargprep, &[1])]
            } else {
                vec![]
            };
            body.push(if v.is_luajit() {
                word(v, Code::LjVarg, &[1, 0, 1])
            } else {
                word(v, Code::Vararg, &[1, 0, 0])
            });
            body.push(if v.is_luajit() {
                word(v, Code::LjRetm, &[0, 1])
            } else {
                word(
                    v,
                    Code::Return,
                    &[0, 0, if v == Version::Lua54 { 2 } else { 0 }],
                )
            });
            let bytes = patch_functions(
                source,
                &[(m.root_index(), relay_root(&m, &new, tail)), (child, body)],
            );
            let m = LuaModule::parse(&bytes).unwrap();
            for args in [vec![], vec![FALSE_VALUE], vec![FALSE_VALUE, TRUE_VALUE, 0]] {
                let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
                let root = runtime.load_root().unwrap();
                let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
                let values = e.run(root, &args, RunConfig::default()).unwrap();
                assert_eq!(
                    values,
                    if args.is_empty() { vec![0] } else { args },
                    "{v:?} tail={tail}"
                );
                assert_eq!(
                    e.runtime.last_run.unwrap().peak_depth,
                    if tail { 1 } else { 2 }
                );
                assert_eq!(e.runtime.last_run.unwrap().tail_calls, u64::from(tail));
            }
        }
    }
}

#[test]
fn hundreds_of_tail_calls_reuse_one_frame_and_share_the_instruction_budget() {
    let source = COMMON[3];
    let m = LuaModule::parse(source).unwrap();
    let v = m.header().version;
    let (new, child) = first_child(&m);
    let self_uv = m
        .captures(child)
        .unwrap()
        .iter()
        .position(|c| c.source == CaptureSource::Local(0))
        .unwrap() as i64;
    let body = vec![
        word(v, Code::Varargprep, &[1]),
        word(v, Code::Eqi, &[0, 127, 0, 1]),
        word(v, Code::Jmp, &[5]), // return when n == 0
        word(v, Code::Addi, &[0, 0, 126, 0]),
        word(v, Code::Mmbini, &[0, 126, 6, 0]),
        word(v, Code::Getupval, &[1, self_uv, 0, 0]),
        word(v, Code::Move, &[2, 0, 0, 0]),
        word(v, Code::Tailcall, &[1, 2, 2, 1]),
        word(v, Code::Return, &[0, 1, 2, 1]),
    ];
    let bytes = patch_functions(
        source,
        &[(m.root_index(), relay_root(&m, &new, true)), (child, body)],
    );
    let m = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let root = runtime.load_root().unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    let result = e
        .run(
            root,
            &[int(600)],
            RunConfig {
                call_depth: 1,
                ..RunConfig::default()
            },
        )
        .unwrap();
    assert!(result.is_empty());
    assert_eq!(e.runtime.last_run.unwrap().peak_depth, 1);
    assert_eq!(e.runtime.last_run.unwrap().tail_calls, 601);
    assert!(e
        .run(
            root,
            &[int(600)],
            RunConfig {
                call_depth: 1,
                instructions: 50,
                ..RunConfig::default()
            }
        )
        .is_err());
    assert_eq!(e.runtime.last_error, Some(RuntimeError::InstructionLimit));
    assert_eq!(e.runtime.last_run.unwrap().instructions, 50);
    assert!(e
        .run(
            root,
            &[int(2)],
            RunConfig {
                call_depth: 1,
                ..RunConfig::default()
            }
        )
        .unwrap()
        .is_empty());
}

fn trampoline(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    e.call_function(args[0], &args[1..])
}

#[test]
fn native_callbacks_can_reenter_lua_with_shared_depth_and_value_limits() {
    let m = LuaModule::parse(NUMBERS[3]).unwrap();
    let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let lua = runtime.load_root().unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    let callback = e.register_native(trampoline).unwrap();
    assert!(e
        .run(
            callback,
            &[lua],
            RunConfig {
                call_depth: 1,
                ..RunConfig::default()
            }
        )
        .is_err());
    assert_eq!(e.runtime.last_error, Some(RuntimeError::CallDepthLimit));
    assert_eq!(
        e.run(
            callback,
            &[lua],
            RunConfig {
                call_depth: 2,
                ..RunConfig::default()
            }
        )
        .unwrap()
        .len(),
        9
    );
    assert_eq!(e.runtime.last_run.unwrap().peak_depth, 2);
    let args = vec![0; 257];
    assert!(e
        .run(
            callback,
            &args,
            RunConfig {
                values_per_frame: 256,
                ..RunConfig::default()
            }
        )
        .is_err());
    assert_eq!(e.runtime.last_error, Some(RuntimeError::ValueLimit));
    assert!(e
        .run(
            lua,
            &[],
            RunConfig {
                decoded_rows: 1,
                ..RunConfig::default()
            }
        )
        .is_err());
    assert_eq!(e.run(lua, &[], RunConfig::default()).unwrap().len(), 9);
}

#[test]
fn non_tail_lua_recursion_stops_at_the_configured_depth_and_releases_frames() {
    let source = COMMON[3];
    let m = LuaModule::parse(source).unwrap();
    let v = m.header().version;
    let (new, child) = first_child(&m);
    let self_uv = m
        .captures(child)
        .unwrap()
        .iter()
        .position(|c| c.source == CaptureSource::Local(0))
        .unwrap() as i64;
    let body = vec![
        word(v, Code::Varargprep, &[1]),
        word(v, Code::Getupval, &[1, self_uv, 0, 0]),
        word(v, Code::Call, &[1, 1, 1, 0]),
        word(v, Code::Return, &[0, 1, 2, 0]),
    ];
    let bytes = patch_functions(
        source,
        &[(m.root_index(), relay_root(&m, &new, true)), (child, body)],
    );
    let m = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    for depth in [2, 4] {
        assert!(e
            .run(
                entry,
                &[],
                RunConfig {
                    call_depth: depth,
                    ..RunConfig::default()
                }
            )
            .is_err());
        assert_eq!(e.runtime.last_error, Some(RuntimeError::CallDepthLimit));
        assert_eq!(e.runtime.last_run.unwrap().peak_depth, depth);
    }
}

#[test]
fn lua51_compatibility_arg_tables_retain_nil_holes_and_the_explicit_count() {
    let mut binary32 = integral::chunk(Version::Lua51, 4, Code::Move);
    binary32[11] = 0;
    for (bits, source) in [(64, NUMBERS[0].to_vec()), (32, binary32)] {
        let mut bytes = patched_root(&source, |m| {
            vec![word(m.header().version, Code::Return, &[0, 2, 0])]
        });
        let parsed = LuaModule::parse(&bytes).unwrap();
        let flags = parsed.prototypes()[parsed.root_index()].code_offset()
            - parsed.header().int_size as usize
            - 2;
        bytes[flags - 1] = 0; // no fixed parameters
        bytes[flags] = 7; // HASARG | ISVARARG | NEEDSARG
        let m = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(coercion::Environment::default(), runtime);
        let results = e
            .run(entry, &[FALSE_VALUE, 0, TRUE_VALUE], RunConfig::default())
            .unwrap();
        assert_eq!(results.len(), 1);
        let table = results[0];
        assert_eq!(table >> 64, 5, "{bits}-bit chunk returned {table:#x}");
        assert_eq!(
            e.runtime.heap.raw_get(table, float(1.0)).unwrap(),
            FALSE_VALUE
        );
        assert_eq!(e.runtime.heap.raw_get(table, float(2.0)).unwrap(), 0);
        assert_eq!(
            e.runtime.heap.raw_get(table, float(3.0)).unwrap(),
            TRUE_VALUE
        );
        let n = e.runtime.heap.intern(b"n").unwrap();
        assert_eq!(e.runtime.heap.raw_get(table, n).unwrap(), float(3.0));
        let stride = if bits == 32 { 2 } else { 1 };
        assert_eq!(e.inner.fp_requests.len(), 4 * stride);
        for (index, requests) in e.inner.fp_requests.chunks_exact(stride).enumerate() {
            let FloatingPointRequest::FromInteger {
                value,
                to_bits,
                signed: true,
                ..
            } = &requests[0]
            else {
                panic!("unexpected vararg key conversion: {:?}", requests[0]);
            };
            assert_eq!(*to_bits, bits);
            assert_eq!(value.low_u64(), [1, 2, 3, 3][index]);
            if bits == 32 {
                assert!(matches!(
                    requests[1],
                    FloatingPointRequest::Convert {
                        from_bits: 32,
                        to_bits: 64,
                        ..
                    }
                ));
            }
        }
    }
}

#[test]
fn returning_a_closure_closes_its_captures_before_the_frame_is_reused() {
    for &source in COMMON {
        let m = LuaModule::parse(source).unwrap();
        let v = m.header().version;
        let (new, child) = first_child(&m);
        let seed_uv = if v == Version::Lua51 {
            new.payload()
                .iter()
                .position(|i| i.code() == Code::Move && i.b() == Some(0))
                .unwrap()
        } else {
            m.captures(child)
                .unwrap()
                .iter()
                .position(|c| c.source == CaptureSource::Local(0))
                .unwrap()
        };
        let mut root = if v == Version::Lua54 {
            vec![word(v, Code::Varargprep, &[0])]
        } else {
            vec![]
        };
        root.push(if v == Version::Lua54 {
            word(v, Code::Loadi, &[0, 7])
        } else if v.is_luajit() {
            word(v, Code::LjKshort, &[0, 7])
        } else {
            let k = m
                .constants(m.root_index())
                .unwrap()
                .values
                .iter()
                .position(|c| {
                    *c == LuaConstant::Integer(7)
                        || *c
                            == LuaConstant::Number {
                                bits: 7.0f64.to_bits(),
                                width: 64,
                            }
                })
                .unwrap();
            word(v, Code::Loadk, &[0, k as i64])
        });
        root.push(word(
            v,
            new.opcode(),
            &[
                3,
                if v.is_luajit() {
                    i64::from(new.instruction().d().unwrap())
                } else {
                    i64::from(new.instruction().bx().unwrap())
                },
            ],
        ));
        root.extend(new.payload().iter().map(|i| i.encode().unwrap()));
        if v.is_luajit() {
            root.push(word(v, Code::LjUclo, &[0, 0]));
            root.push(word(v, Code::LjRet1, &[3, 2]));
        } else {
            root.push(word(
                v,
                Code::Return,
                &[
                    3,
                    2,
                    i64::from(v == Version::Lua54),
                    i64::from(v == Version::Lua54),
                ][..if v == Version::Lua54 { 4 } else { 3 }],
            ));
        }
        let mut body = if v == Version::Lua54 {
            vec![word(v, Code::Varargprep, &[1])]
        } else {
            vec![]
        };
        body.push(if v.is_luajit() {
            word(v, Code::LjUget, &[0, seed_uv as i64])
        } else {
            word(v, Code::Getupval, &[0, seed_uv as i64, 0])
        });
        body.push(if v.is_luajit() {
            word(v, Code::LjRet1, &[0, 2])
        } else {
            word(
                v,
                Code::Return,
                &[0, 2, if v == Version::Lua54 { 2 } else { 0 }],
            )
        });
        let bytes = patch_functions(source, &[(m.root_index(), root), (child, body)]);
        let m = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let escaped = e.run(entry, &[], RunConfig::default()).unwrap()[0];
        let values = e.run(escaped, &[], RunConfig::default()).unwrap();
        assert_eq!(
            values,
            vec![if matches!(v, Version::Lua53 | Version::Lua54) {
                int(7)
            } else {
                float(7.0)
            }]
        );
    }
}

fn boolean_iterator(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    assert_eq!(args.len(), 2);
    let count = e.runtime.heap.raw_get(args[0], int(1)).unwrap();
    let (expected_control, results) = match count {
        0 => (0, vec![FALSE_VALUE, TRUE_VALUE, TRUE_VALUE]),
        n if n == int(1) => (FALSE_VALUE, vec![TRUE_VALUE]),
        n if n == int(2) => (TRUE_VALUE, vec![]),
        n => panic!("iterator called after completion: {n:x}"),
    };
    assert_eq!(args[1], expected_control);
    let next = if count == 0 { 1 } else { count as u64 + 1 };
    e.runtime
        .heap
        .raw_set(args[0], int(1), int(next as i64))
        .unwrap();
    Ok(results)
}

fn iterator_program(m: &LuaModule<'_>) -> Vec<u32> {
    iterator_program_with(m, get_function(m))
}
fn iterator_program_with(m: &LuaModule<'_>, loader: u32) -> Vec<u32> {
    let v = m.header().version;
    let vararg = if v.is_luajit() {
        word(v, Code::LjVarg, &[1, 3, 0])
    } else if v == Version::Lua54 {
        word(v, Code::Vararg, &[1, 0, 3])
    } else {
        word(v, Code::Vararg, &[1, 3, 0])
    };
    let (invoke, branch) = if v.is_luajit() {
        (
            word(v, Code::LjIterc, &[3, 3, 3]),
            word(v, Code::LjIterl, &[3, -2]),
        )
    } else if v == Version::Lua51 {
        (
            word(v, Code::Tforloop, &[0, 0, 2]),
            word(v, Code::Jmp, &[0, -2]),
        )
    } else if v == Version::Lua54 {
        (
            word(v, Code::Tforcall, &[0, 0, 2]),
            word(v, Code::Tforloop, &[0, 2]),
        )
    } else {
        (
            word(v, Code::Tforcall, &[0, 0, 2]),
            word(v, Code::Tforloop, &[2, -2]),
        )
    };
    let ret = if v.is_luajit() {
        word(v, Code::LjRet, &[1, 3])
    } else {
        word(v, Code::Return, &[1, 3, i64::from(v == Version::Lua54)])
    };
    vec![loader, vararg, invoke, branch, ret]
}

#[test]
fn generic_iterators_call_with_state_and_control_and_continue_on_false() {
    let mut sources: Vec<_> = NUMBERS[..4].iter().map(|s| s.to_vec()).collect();
    for bitops in [false, true] {
        for fr2 in [false, true] {
            sources.push(jit_numbers(bitops, fr2));
        }
    }
    for source in &sources {
        let bytes = patched_root(source, iterator_program);
        let m = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        let state = runtime.heap.new_table().unwrap();
        let key = runtime
            .constant(m.root_index(), key_index(&m) as usize)
            .unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let iterator = e.register_native(boolean_iterator).unwrap();
        e.runtime
            .heap
            .raw_set(e.runtime.globals(), key, iterator)
            .unwrap();
        assert_eq!(
            e.run(entry, &[state, 0], RunConfig::default()).unwrap(),
            vec![state, TRUE_VALUE],
            "{:?}",
            m.header().version
        );
        assert_eq!(e.runtime.heap.raw_get(state, int(1)).unwrap(), int(3));
        assert_eq!(e.runtime.last_run.unwrap().peak_depth, 2);
        assert_eq!(e.runtime.active_frames().count(), 0);
    }
}

#[test]
fn luajit_specialized_iterator_despecializes_to_the_ordinary_generator_call() {
    for bitops in [false, true] {
        for fr2 in [false, true] {
            let source = jit_numbers(bitops, fr2);
            let bytes = patched_root(&source, |m| {
                let v = m.header().version;
                vec![
                    get_function(m),
                    word(v, Code::LjVarg, &[1, 3, 0]),
                    word(v, Code::LjIsnext, &[3, 0]),
                    word(v, Code::LjItern, &[3, 3, 3]),
                    word(v, Code::LjIterl, &[3, -2]),
                    word(v, Code::LjRet, &[1, 3]),
                ]
            });
            let m = LuaModule::parse(&bytes).unwrap();
            let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            let state = runtime.heap.new_table().unwrap();
            let key = runtime
                .constant(m.root_index(), key_index(&m) as usize)
                .unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            let iterator = e.register_native(boolean_iterator).unwrap();
            e.runtime
                .heap
                .raw_set(e.runtime.globals(), key, iterator)
                .unwrap();
            assert_eq!(
                e.run(entry, &[state, 0], RunConfig::default()).unwrap(),
                vec![state, TRUE_VALUE],
                "bitops={bitops} fr2={fr2}"
            );
            assert_eq!(e.runtime.heap.raw_get(state, int(1)).unwrap(), int(3));
        }
    }
}

// Convert the fixture's opcode table and frame-layout header; every executable
// root word is then replaced by the iterator program. Constants stay unchanged.
fn jit_numbers(bitops: bool, fr2: bool) -> Vec<u8> {
    let source = NUMBERS[4];
    let m = LuaModule::parse(source).unwrap();
    let version = if bitops {
        Version::LuaJit21BitOps
    } else {
        Version::LuaJit21
    };
    let mut bytes = source.to_vec();
    assert_eq!(u32::from(bytes[4]), m.header().flags);
    bytes[4] = (bytes[4] & !0x18) | if bitops { 0x10 } else { 0 } | if fr2 { 8 } else { 0 };
    for p in m.prototypes() {
        for (index, instruction) in p.instructions().iter().enumerate() {
            let at = p.code_offset() + index * 4;
            let old = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
            let word = old & !255 | u32::from(instruction.code().op_code(version).unwrap().opcode);
            bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
    }
    bytes
}

#[test]
fn lua_generators_receive_both_arguments_and_false_results_update_control() {
    for &source in COMMON {
        let m = LuaModule::parse(source).unwrap();
        let v = m.header().version;
        let (new, child) = first_child(&m);
        let loader = word(
            v,
            new.opcode(),
            &[
                0,
                if v.is_luajit() {
                    i64::from(new.instruction().d().unwrap())
                } else {
                    i64::from(new.instruction().bx().unwrap())
                },
            ],
        );
        let mut root = iterator_program_with(&m, loader);
        root[3] = if v.is_luajit() {
            word(v, Code::LjIterl, &[3, 0])
        } else if v == Version::Lua51 {
            word(v, Code::Jmp, &[0, 0])
        } else {
            word(
                v,
                Code::Tforloop,
                &[if v == Version::Lua54 { 0 } else { 2 }, 0],
            )
        };
        root.splice(1..1, new.payload().iter().map(|i| i.encode().unwrap()));
        if v == Version::Lua54 {
            root.insert(0, word(v, Code::Varargprep, &[0]));
            *root.last_mut().unwrap() = word(v, Code::Return, &[1, 3, 1, 1]);
        } else if v.is_luajit() {
            root.insert(root.len() - 1, word(v, Code::LjUclo, &[0, 0]));
        }
        let vararg = if v.is_luajit() {
            word(v, Code::LjVarg, &[1, 2, 1])
        } else if v == Version::Lua54 {
            word(v, Code::Vararg, &[1, 0, 2])
        } else {
            word(v, Code::Vararg, &[1, 2, 0])
        };
        let ret = if v.is_luajit() {
            word(v, Code::LjRet, &[0, 3])
        } else {
            word(
                v,
                Code::Return,
                &[0, 3, if v == Version::Lua54 { 2 } else { 0 }],
            )
        };
        let mut body = vec![vararg, ret];
        if v == Version::Lua54 {
            body.insert(0, word(v, Code::Varargprep, &[1]));
        }
        let bytes = patch_functions(source, &[(m.root_index(), root), (child, body)]);
        let m = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        assert_eq!(
            e.run(entry, &[FALSE_VALUE, TRUE_VALUE], RunConfig::default())
                .unwrap(),
            vec![FALSE_VALUE, FALSE_VALUE],
            "{v:?}"
        );
        assert_eq!(e.runtime.last_run.unwrap().peak_depth, 2);
    }
}

#[test]
fn iterator_setup_precedes_invalid_generator_faults() {
    for &source in NUMBERS {
        let bytes = patched_root(source, iterator_program);
        let m = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let config = RunConfig::default();
        assert!(matches!(
            e.run(entry, &[TRUE_VALUE, FALSE_VALUE], config),
            Err(EnvironmentError::ArchitecturalFault { .. })
        ));
        assert_eq!(e.runtime.last_error, Some(RuntimeError::TypeError));
        let v = m.header().version;
        let start = if v == Version::Lua54 { 4 } else { 3 };
        let offset = if v.is_luajit() { 2 } else { 1 };
        for (slot, value) in [
            (start, 0),
            (start + offset, TRUE_VALUE),
            (start + offset + 1, FALSE_VALUE),
        ] {
            let bytes: Vec<_> = (0..16)
                .map(|b| {
                    e.inner
                        .memory_byte(
                            LUA_STATE_SPACE,
                            &architectura::reference::BitVector::from_u64(
                                config.frame_base + slot * 16 + b,
                                64,
                            )
                            .unwrap(),
                        )
                        .unwrap()
                })
                .collect();
            assert_eq!(u128::from_le_bytes(bytes.try_into().unwrap()), value);
        }
        assert_eq!(e.runtime.active_frames().count(), 0);
    }
}

fn puc_list(source: &[u8], fixed: bool, extended: bool) -> Vec<u8> {
    patched_root(source, |m| {
        let v = m.header().version;
        let vararg = word(v, Code::Vararg, &[0, 0, 0]);
        let n = if fixed { 3 } else { 0 };
        let mut words = vec![vararg];
        if v == Version::Lua54 {
            words.push(word(
                v,
                Code::Setlist,
                &[0, n, if extended { 7 } else { 0 }, i64::from(extended)],
            ));
            if extended {
                words.push(word(v, Code::Extraarg, &[1]));
            }
        } else {
            words.push(word(
                v,
                Code::Setlist,
                &[0, n, if extended { 0 } else { 1 }],
            ));
            if extended {
                words.push(if v == Version::Lua51 {
                    2
                } else {
                    word(v, Code::Extraarg, &[2])
                });
            }
        }
        words.push(word(
            v,
            Code::Return,
            &[0, 2, i64::from(v == Version::Lua54)],
        ));
        words
    })
}

#[test]
fn setlist_fixed_open_and_extended_forms_copy_nil_holes_and_false() {
    for &source in &NUMBERS[..4] {
        for fixed in [false, true] {
            for extended in [false, true] {
                let bytes = puc_list(source, fixed, extended);
                let m = LuaModule::parse(&bytes).unwrap();
                let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
                let entry = runtime.load_root().unwrap();
                let table = runtime.heap.new_table().unwrap();
                let first = if !extended {
                    1
                } else if m.header().version == Version::Lua54 {
                    264
                } else {
                    51
                };
                runtime
                    .heap
                    .raw_set(table, int(first + 1), TRUE_VALUE)
                    .unwrap();
                let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
                assert_eq!(
                    e.run(
                        entry,
                        &[table, FALSE_VALUE, 0, TRUE_VALUE],
                        RunConfig::default()
                    )
                    .unwrap(),
                    vec![table]
                );
                for (offset, value) in [FALSE_VALUE, 0, TRUE_VALUE].into_iter().enumerate() {
                    assert_eq!(
                        e.runtime
                            .heap
                            .raw_get(table, int(first + offset as i64))
                            .unwrap(),
                        value
                    );
                }
                assert_eq!(e.runtime.heap.table_entry_count(), 2);
            }
        }
    }
}

#[test]
fn lua54_setlist_reserves_array_for_nil_values_and_empty_open_ranges() {
    for (fixed, extended, expected) in [(true, false, 3), (true, true, 266), (false, true, 263)] {
        let bytes = puc_list(NUMBERS[3], fixed, extended);
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        let table = runtime.heap.new_table().unwrap();
        let mut environment = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let args = if fixed {
            vec![table, 0, 0, 0]
        } else {
            vec![table]
        };
        assert_eq!(
            environment.run(entry, &args, RunConfig::default()).unwrap(),
            vec![table]
        );
        assert_eq!(environment.runtime.heap.table_entry_count(), 0);
        assert_eq!(
            environment
                .runtime
                .heap
                .table_array_capacity(table)
                .unwrap(),
            expected
        );
        assert_eq!(environment.runtime.heap.table_slot_count(), expected);
        if fixed && !extended {
            environment.run(entry, &args, RunConfig::default()).unwrap();
            assert_eq!(environment.runtime.heap.table_slot_count(), expected);
        }
        let root = environment.runtime.heap.root(table).unwrap();
        environment.collect_garbage(&[]).unwrap();
        assert_eq!(environment.runtime.heap.table_slot_count(), expected);
        environment.runtime.heap.release_root(root).unwrap();
        environment.collect_garbage(&[]).unwrap();
        assert_eq!(environment.runtime.heap.table_slot_count(), 0);
    }
}

#[test]
fn lua54_setlist_capacity_failure_precedes_element_reads_and_writes() {
    let bytes = puc_list(NUMBERS[3], true, true);
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(
        &module,
        HeapLimits {
            table_entries: 130,
            ..HeapLimits::default()
        },
    )
    .unwrap();
    let entry = runtime.load_root().unwrap();
    let table = runtime.heap.new_table().unwrap();
    runtime.heap.raw_set(table, int(999), TRUE_VALUE).unwrap();
    let mut environment = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    assert!(environment
        .run(
            entry,
            &[table, FALSE_VALUE, 0, TRUE_VALUE],
            RunConfig::default()
        )
        .is_err());
    assert_eq!(
        environment.runtime.last_error,
        Some(RuntimeError::TableSlotLimit)
    );
    assert_eq!(environment.runtime.heap.table_entry_count(), 1);
    assert_eq!(environment.runtime.heap.table_slot_count(), 1);
    assert_eq!(
        environment
            .runtime
            .heap
            .table_array_capacity(table)
            .unwrap(),
        0
    );
    assert_eq!(
        environment.runtime.heap.raw_get(table, int(999)).unwrap(),
        TRUE_VALUE
    );
    for key in 264..=266 {
        assert_eq!(
            environment.runtime.heap.raw_get(table, int(key)).unwrap(),
            0
        );
    }
}

#[test]
fn tsetm_uses_multres_encoded_signed_indices_and_all_luajit_layouts() {
    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        for order in [flua::Endianness::Little, flua::Endianness::Big] {
            for fr2 in [false, true] {
                for (first, integer) in [
                    (0, false),
                    (1, false),
                    (-2i32 as u32, false),
                    (0, true),
                    (1, true),
                    (-2i32 as u32, true),
                ] {
                    let bytes = list_chunk::chunk_with_integer_constant(
                        v,
                        order,
                        fr2,
                        &[
                            word(v, Code::LjVarg, &[1, 0, 1]),
                            word(v, Code::LjTsetm, &[1, 0]),
                            word(v, Code::LjRet1, &[0, 2]),
                        ],
                        first,
                        integer,
                    );
                    let m = LuaModule::parse(&bytes).unwrap();
                    let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
                    let entry = runtime.load_root().unwrap();
                    let table = runtime.heap.new_table().unwrap();
                    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
                    assert_eq!(
                        e.run(
                            entry,
                            &[table, FALSE_VALUE, 0, TRUE_VALUE],
                            RunConfig::default()
                        )
                        .unwrap(),
                        vec![table]
                    );
                    for (offset, value) in [FALSE_VALUE, 0, TRUE_VALUE].into_iter().enumerate() {
                        assert_eq!(
                            e.runtime
                                .heap
                                .raw_get(table, int(i64::from(first as i32) + offset as i64))
                                .unwrap(),
                            value
                        );
                    }
                    assert_eq!(e.runtime.heap.table_entry_count(), 2);
                }
            }
        }
    }
}

#[test]
fn table_list_budget_failures_distinguish_lua54_preallocation_from_write_prefix() {
    let mut sources: Vec<_> = NUMBERS[..4]
        .iter()
        .map(|s| puc_list(s, false, false))
        .collect();
    let v = Version::LuaJit21;
    sources.push(list_chunk::chunk(
        v,
        flua::Endianness::Little,
        true,
        &[
            word(v, Code::LjVarg, &[1, 0, 1]),
            word(v, Code::LjTsetm, &[1, 0]),
            word(v, Code::LjRet1, &[0, 2]),
        ],
        1,
    ));
    for bytes in &sources {
        let m = LuaModule::parse(bytes).unwrap();
        let mut runtime = LuaRuntime::new(
            &m,
            HeapLimits {
                table_entries: 1,
                ..HeapLimits::default()
            },
        )
        .unwrap();
        let entry = runtime.load_root().unwrap();
        let table = runtime.heap.new_table().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        assert!(e
            .run(
                entry,
                &[table, FALSE_VALUE, 0, TRUE_VALUE],
                RunConfig::default()
            )
            .is_err());
        let lua54 = m.header().version == Version::Lua54;
        assert_eq!(
            e.runtime.last_error,
            Some(if lua54 {
                RuntimeError::TableSlotLimit
            } else {
                RuntimeError::TableEntryLimit
            })
        );
        assert_eq!(e.runtime.heap.table_entry_count(), usize::from(!lua54));
        let forward = m.header().version.is_luajit();
        assert_eq!(
            e.runtime.heap.raw_get(table, int(1)).unwrap(),
            if forward { FALSE_VALUE } else { 0 }
        );
        assert_eq!(
            e.runtime.heap.raw_get(table, int(3)).unwrap(),
            if !forward && !lua54 { TRUE_VALUE } else { 0 }
        );
        assert_eq!(e.runtime.active_frames().count(), 0);
        e.runtime
            .heap
            .raw_set(table, int(if forward { 1 } else { 3 }), 0)
            .unwrap();
        assert_eq!(
            e.run(entry, &[table, TRUE_VALUE], RunConfig::default())
                .unwrap(),
            vec![table]
        );
    }
}

#[test]
fn setlist_restores_top_at_each_dialects_defined_point() {
    for &source in &NUMBERS[..4] {
        for fixed in [false, true] {
            let mut bytes = puc_list(source, fixed, false);
            let m = LuaModule::parse(&bytes).unwrap();
            let v = m.header().version;
            let p = &m.prototypes()[m.root_index()];
            let last = p.code_offset() + if v == Version::Lua54 { 12 } else { 8 };
            bytes[last..last + 4].copy_from_slice(
                &word(v, Code::Return, &[0, 0, i64::from(v == Version::Lua54)]).to_le_bytes(),
            );
            let m = LuaModule::parse(&bytes).unwrap();
            let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            let table = runtime.heap.new_table().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            let results = e
                .run(
                    entry,
                    &[table, FALSE_VALUE, 0, TRUE_VALUE],
                    RunConfig::default(),
                )
                .unwrap();
            let nominal = !(v == Version::Lua51 && fixed || v == Version::Lua54 && !fixed);
            let expected = if nominal {
                usize::from(m.prototypes()[m.root_index()].max_stack_size)
            } else {
                4
            };
            assert_eq!(results.len(), expected, "{v:?}, fixed={fixed}");
            assert_eq!(&results[..4], &[table, FALSE_VALUE, 0, TRUE_VALUE]);
        }
    }
}

#[test]
fn tsetm_keeps_multres_and_skips_non_tables_and_empty_overflow_ranges() {
    let v = Version::LuaJit21;
    let base = [
        word(v, Code::LjVarg, &[1, 0, 1]),
        word(v, Code::LjTsetm, &[1, 0]),
        word(v, Code::LjRetm, &[1, 0]),
    ];
    let bytes = list_chunk::chunk(v, flua::Endianness::Little, true, &base, 1);
    let m = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let table = runtime.heap.new_table().unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    assert_eq!(
        e.run(
            entry,
            &[table, FALSE_VALUE, 0, TRUE_VALUE],
            RunConfig::default()
        )
        .unwrap(),
        vec![FALSE_VALUE, 0, TRUE_VALUE]
    );
    let bytes = list_chunk::chunk(
        v,
        flua::Endianness::Little,
        true,
        &[base[0], base[1], word(v, Code::LjRet1, &[0, 2])],
        (1 << 27) + 1,
    );
    let m = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let table = runtime.heap.new_table().unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    assert_eq!(
        e.run(entry, &[table], RunConfig::default()).unwrap(),
        vec![table]
    );
    assert_eq!(
        e.run(entry, &[FALSE_VALUE, TRUE_VALUE], RunConfig::default())
            .unwrap(),
        vec![FALSE_VALUE]
    );
    assert!(matches!(
        e.run(entry, &[table, TRUE_VALUE], RunConfig::default()),
        Err(EnvironmentError::ArchitecturalFault { .. })
    ));
    assert_eq!(e.runtime.last_error, Some(RuntimeError::TableOverflow));
    assert_eq!(e.runtime.heap.table_entry_count(), 0);
}

#[test]
fn open_table_lists_can_extend_past_the_nominal_frame_but_respect_run_limits() {
    let mut sources: Vec<_> = NUMBERS[..4]
        .iter()
        .map(|s| puc_list(s, false, false))
        .collect();
    let v = Version::LuaJit21BitOps;
    sources.push(list_chunk::chunk(
        v,
        flua::Endianness::Little,
        true,
        &[
            word(v, Code::LjVarg, &[1, 0, 1]),
            word(v, Code::LjTsetm, &[1, 0]),
            word(v, Code::LjRet1, &[0, 2]),
        ],
        1,
    ));
    for bytes in &sources {
        let m = LuaModule::parse(bytes).unwrap();
        let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        let table = runtime.heap.new_table().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let mut args = vec![FALSE_VALUE; 301];
        args[0] = table;
        assert!(e
            .run(
                entry,
                &args,
                RunConfig {
                    values_per_frame: 256,
                    ..RunConfig::default()
                }
            )
            .is_err());
        assert_eq!(e.runtime.heap.table_entry_count(), 0);
        assert_eq!(
            e.run(entry, &args, RunConfig::default()).unwrap(),
            vec![table]
        );
        assert_eq!(
            e.runtime.heap.raw_get(table, int(300)).unwrap(),
            FALSE_VALUE
        );
        assert_eq!(e.runtime.heap.table_entry_count(), 300);
    }
}

fn list_results(
    _e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    assert!(args.is_empty());
    Ok(vec![FALSE_VALUE, 0, TRUE_VALUE])
}
#[test]
fn open_call_results_feed_table_lists_with_the_same_variable_range() {
    let mut sources: Vec<_> = NUMBERS[..4]
        .iter()
        .map(|s| {
            patched_root(s, |m| {
                let v = m.header().version;
                vec![
                    word(v, Code::Vararg, &[0, 0, 0]),
                    word(v, Code::Call, &[1, 1, 0]),
                    word(
                        v,
                        Code::Setlist,
                        &[0, 0, if v == Version::Lua54 { 0 } else { 1 }],
                    ),
                    word(v, Code::Return, &[0, 2, i64::from(v == Version::Lua54)]),
                ]
            })
        })
        .collect();
    let v = Version::LuaJit21;
    sources.push(list_chunk::chunk(
        v,
        flua::Endianness::Little,
        true,
        &[
            word(v, Code::LjVarg, &[1, 2, 1]),
            word(v, Code::LjCall, &[1, 0, 1]),
            word(v, Code::LjTsetm, &[1, 0]),
            word(v, Code::LjRet1, &[0, 2]),
        ],
        1,
    ));
    for bytes in &sources {
        let m = LuaModule::parse(bytes).unwrap();
        let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        let table = runtime.heap.new_table().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let native = e.register_native(list_results).unwrap();
        assert_eq!(
            e.run(entry, &[table, native], RunConfig::default())
                .unwrap(),
            vec![table]
        );
        assert_eq!(e.runtime.heap.raw_get(table, int(1)).unwrap(), FALSE_VALUE);
        assert_eq!(e.runtime.heap.raw_get(table, int(2)).unwrap(), 0);
        assert_eq!(e.runtime.heap.raw_get(table, int(3)).unwrap(), TRUE_VALUE);
    }
}

#[test]
fn real_compiler_table_constructors_execute_before_returning_the_table() {
    for &source in COMMON {
        let m = LuaModule::parse(source).unwrap();
        let v = m.header().version;
        let f = m.decode_function(m.root_index()).unwrap();
        let table = f
            .original_instructions()
            .find(|i| matches!(i.opcode(), Code::Newtable | Code::LjTdup))
            .unwrap()
            .instruction()
            .a()
            .unwrap();
        let exit = f
            .original_instructions()
            .find(|i| matches!(i.opcode(), Code::Closure | Code::LjFnew))
            .unwrap()
            .origin_address() as usize;
        let mut bytes = source.to_vec();
        let ret = if v.is_luajit() {
            word(v, Code::LjRet1, &[i64::from(table), 2])
        } else {
            word(
                v,
                Code::Return,
                &[i64::from(table), 2, i64::from(v == Version::Lua54)],
            )
        };
        bytes[exit..exit + 4].copy_from_slice(&ret.to_le_bytes());
        let m = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let table = e.run(entry, &[], RunConfig::default()).unwrap()[0];
        for n in 1..=3 {
            let expected = if matches!(v, Version::Lua53 | Version::Lua54) {
                int(n)
            } else {
                float(n as f64)
            };
            assert_eq!(e.runtime.heap.raw_get(table, int(n)).unwrap(), expected);
        }
        let enabled = e.runtime.heap.intern(b"enabled").unwrap();
        let label = e.runtime.heap.intern(b"label").unwrap();
        assert_eq!(e.runtime.heap.raw_get(table, enabled).unwrap(), TRUE_VALUE);
        let text = e.runtime.heap.raw_get(table, label).unwrap();
        assert_eq!(e.runtime.heap.string(text).unwrap(), b"a string constant");
    }
}

#[test]
fn empty_open_setlist_preserves_entries_and_dynamic_index_overflow_has_no_prefix() {
    for &source in &NUMBERS[..4] {
        let bytes = puc_list(source, false, false);
        let m = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        let table = runtime.heap.new_table().unwrap();
        runtime.heap.raw_set(table, int(1), TRUE_VALUE).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        assert_eq!(
            e.run(entry, &[table], RunConfig::default()).unwrap(),
            vec![table]
        );
        assert_eq!(e.runtime.heap.raw_get(table, int(1)).unwrap(), TRUE_VALUE);
        let mut bytes = puc_list(source, false, true);
        let m = LuaModule::parse(&bytes).unwrap();
        let v = m.header().version;
        let at =
            m.prototypes()[m.root_index()].code_offset() + if v == Version::Lua54 { 12 } else { 8 };
        let block = if v == Version::Lua54 {
            16777215
        } else {
            42949673
        };
        let payload = if v == Version::Lua51 {
            block as u32
        } else {
            word(v, Code::Extraarg, &[block])
        };
        bytes[at..at + 4].copy_from_slice(&payload.to_le_bytes());
        let m = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        let table = runtime.heap.new_table().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let n = if v == Version::Lua54 { 249 } else { 48 };
        let mut args = vec![TRUE_VALUE; n + 1];
        args[0] = table;
        assert!(matches!(
            e.run(entry, &args, RunConfig::default()),
            Err(EnvironmentError::ArchitecturalFault { .. })
        ));
        assert_eq!(e.runtime.last_error, Some(RuntimeError::TableOverflow));
        assert_eq!(e.runtime.heap.table_entry_count(), 0);
        assert_eq!(e.runtime.active_frames().count(), 0);
    }
}
