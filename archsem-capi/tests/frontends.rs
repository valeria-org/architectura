//! Bytecode frontends through the exported functions.

use std::ffi::{CStr, CString};
use std::ptr;

#[path = "../../architectura/tests/lua/support/jit_debug_chunk.rs"]
mod jit_debug_fixture;
#[path = "../../architectura/tests/lua/support/debug_chunk.rs"]
mod lua_debug_fixture;

#[test]
fn lua54_newtable_invalid_extraarg_is_rejected_by_c_api() {
    use architectura::lua::flua::{self, Code, Version};

    let source = include_bytes!("../../architectura/tests/lua/fixtures/common54.luac");
    let parsed = architectura::lua::LuaModule::parse(source).unwrap();
    let root = parsed.root_index();
    let prototype = &parsed.prototypes()[root];
    let offset = prototype.code_offset() + usize::from(prototype.is_vararg) * 4;
    let word = |code: Code, fields: &[i64]| {
        let mut instruction = flua::decode_word(
            Version::Lua54,
            u32::from(code.op_code(Version::Lua54).unwrap().opcode),
            0,
        );
        for (index, &value) in fields.iter().enumerate() {
            assert!(instruction.set_field(index as u32, value));
        }
        instruction.encode().unwrap()
    };
    let mut bytes = source.to_vec();
    bytes[offset..offset + 4].copy_from_slice(&word(Code::Newtable, &[0, 0, 0, 1]).to_le_bytes());
    bytes[offset + 4..offset + 8].copy_from_slice(&word(Code::Extraarg, &[0]).to_le_bytes());

    let mut module = ptr::null_mut();
    let mut function = ptr::null_mut();
    let mut error = ptr::null_mut();
    unsafe {
        assert_eq!(
            archsem_lua_module_open(bytes.as_ptr(), bytes.len(), &mut module, &mut error),
            abi::STATUS_OK,
            "{}",
            message(error)
        );
        assert_eq!(
            archsem_lift_lua_function(module, root as u32, 0, &mut function, &mut error),
            abi::STATUS_DECODE_FAILED
        );
        assert!(function.is_null());
        assert!(message(error).contains("NEWTABLE k flag disagrees with EXTRAARG"));
        archsem_lua_module_free(module);
    }
}

#[test]
fn legacy_newtable_capacity_overflow_is_rejected_by_c_api() {
    use architectura::lua::flua::{self, Code, Version};

    let fixtures = [
        (
            Version::Lua51,
            include_bytes!("../../architectura/tests/lua/fixtures/common51.luac").as_slice(),
        ),
        (
            Version::Lua52,
            include_bytes!("../../architectura/tests/lua/fixtures/common52.luac").as_slice(),
        ),
        (
            Version::Lua53,
            include_bytes!("../../architectura/tests/lua/fixtures/common53.luac").as_slice(),
        ),
    ];
    for (version, source) in fixtures {
        let parsed = architectura::lua::LuaModule::parse(source).unwrap();
        let root = parsed.root_index();
        let offset = parsed.prototypes()[root].code_offset();
        for (array, hash, detail) in [
            (232, 0, "NEWTABLE array hint exceeds the signed VM domain"),
            (0, 232, "NEWTABLE hash hint exceeds the signed VM domain"),
        ] {
            let mut instruction = flua::decode_word(
                version,
                u32::from(Code::Newtable.op_code(version).unwrap().opcode),
                0,
            );
            for (field, value) in [0, array, hash].into_iter().enumerate() {
                assert!(instruction.set_field(field as u32, value));
            }
            let mut bytes = source.to_vec();
            bytes[offset..offset + 4].copy_from_slice(&instruction.encode().unwrap().to_le_bytes());
            let mut module = ptr::null_mut();
            let mut function = ptr::null_mut();
            let mut error = ptr::null_mut();
            unsafe {
                assert_eq!(
                    archsem_lua_module_open(bytes.as_ptr(), bytes.len(), &mut module, &mut error),
                    abi::STATUS_OK,
                    "{version:?}: {}",
                    message(error)
                );
                assert_eq!(
                    archsem_lift_lua_function(module, root as u32, 0, &mut function, &mut error),
                    abi::STATUS_DECODE_FAILED,
                    "{version:?} B={array} C={hash}"
                );
                assert!(function.is_null());
                assert!(message(error).contains(detail));
                archsem_lua_module_free(module);
            }
        }
    }
}

#[test]
fn lua_binary32_modulo_and_numeric_loop_lift_through_c_api() {
    use architectura::lua::flua::{self, Code, Version};
    fn word(version: Version, code: Code, fields: &[i64]) -> u32 {
        let mut raw =
            flua::decode_word(version, u32::from(code.op_code(version).unwrap().opcode), 0);
        for (index, &value) in fields.iter().enumerate() {
            assert!(raw.set_field(index as u32, value));
        }
        raw.encode().unwrap()
    }
    fn count(bytes: &mut Vec<u8>, version: Version, value: usize) {
        if version == Version::Lua54 {
            bytes.push(value as u8 | 0x80);
        } else {
            bytes.extend((value as u32).to_le_bytes());
        }
    }
    for version in [Version::Lua53, Version::Lua54] {
        let mut bytes = vec![
            27,
            b'L',
            b'u',
            b'a',
            if version == Version::Lua53 {
                0x53
            } else {
                0x54
            },
            0,
        ];
        bytes.extend(b"\x19\x93\r\n\x1a\n");
        if version == Version::Lua53 {
            bytes.extend([4, 8]);
        }
        bytes.extend([4, 4, 4]);
        bytes.extend(0x5678i32.to_le_bytes());
        bytes.extend(370.5f32.to_bits().to_le_bytes());
        bytes.push(0);
        bytes.push(if version == Version::Lua54 { 0x80 } else { 0 });
        count(&mut bytes, version, 0);
        count(&mut bytes, version, 0);
        bytes.extend([0, 1, 5]);
        let mut words = vec![];
        if version == Version::Lua54 {
            words.push(word(version, Code::Varargprep, &[0]));
        }
        words.push(word(
            version,
            Code::Vararg,
            if version == Version::Lua54 {
                &[0, 0, 4]
            } else {
                &[0, 4, 0]
            },
        ));
        words.push(word(version, Code::Mod, &[4, 1, 2]));
        if version == Version::Lua54 {
            words.push(word(version, Code::Mmbin, &[1, 2, 9, 0]));
        }
        words.push(word(version, Code::Forprep, &[0, 1]));
        words.push(word(version, Code::Move, &[4, 3, 0]));
        words.push(word(
            version,
            Code::Forloop,
            if version == Version::Lua54 {
                &[0, 2]
            } else {
                &[0, -2]
            },
        ));
        words.push(word(
            version,
            Code::Return,
            &[4, 2, i64::from(version == Version::Lua54)],
        ));
        count(&mut bytes, version, words.len());
        for word in words {
            bytes.extend(word.to_le_bytes());
        }
        for _ in 0..4 {
            count(&mut bytes, version, 0);
        }
        if version == Version::Lua54 {
            count(&mut bytes, version, 0);
        }
        count(&mut bytes, version, 0);
        count(&mut bytes, version, 0);
        let mut module = ptr::null_mut();
        let mut function = ptr::null_mut();
        let mut error = ptr::null_mut();
        assert_eq!(
            unsafe {
                archsem_lua_module_open(bytes.as_ptr(), bytes.len(), &mut module, &mut error)
            },
            abi::STATUS_OK,
            "{}",
            message(error)
        );
        let root = unsafe { archsem_lua_root_index(module) };
        assert_eq!(
            unsafe { archsem_lift_lua_function(module, root, 0, &mut function, &mut error) },
            abi::STATUS_OK,
            "{}",
            message(error)
        );
        assert_eq!(unsafe { archsem_function_is_complete(function) }, 1);
        unsafe {
            archsem_function_free(function);
            archsem_lua_module_free(module);
        }
    }
}

#[test]
fn jit_debug_rejects_unterminated_child_names_before_module_publication() {
    use architectura::lua::flua::{Endianness, Version};
    use jit_debug_fixture::{chunk, Prototype};
    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        for o in [Endianness::Little, Endianness::Big] {
            for fr2 in [false, true] {
                let p = Prototype {
                    children: vec![Prototype {
                        debug: Some(vec![0, 1, 4, b'u']),
                        ..Prototype::default()
                    }],
                    ..Prototype::default()
                };
                let bytes = chunk(v, o, fr2, false, &p);
                architectura::lua::flua::Chunk::decode(&bytes).unwrap();
                let mut module = ptr::null_mut();
                let mut error = ptr::null_mut();
                assert_eq!(
                    unsafe {
                        archsem_lua_module_open(
                            bytes.as_ptr(),
                            bytes.len(),
                            &mut module,
                            &mut error,
                        )
                    },
                    abi::STATUS_DECODE_FAILED
                );
                assert!(module.is_null());
                assert!(message(error).contains("unterminated LuaJIT debug name"));
            }
        }
    }
}

#[test]
fn native_jit_debug_line_widths_are_admitted_and_lifted_through_the_c_api() {
    for bytes in [
        include_bytes!("../../architectura/tests/lua/fixtures/debug-jit8.luac").as_slice(),
        include_bytes!("../../architectura/tests/lua/fixtures/debug-jit16.luac").as_slice(),
        include_bytes!("../../architectura/tests/lua/fixtures/debug-jit32.luac").as_slice(),
    ] {
        let mut module = ptr::null_mut();
        let mut error = ptr::null_mut();
        assert_eq!(
            unsafe {
                archsem_lua_module_open(bytes.as_ptr(), bytes.len(), &mut module, &mut error)
            },
            abi::STATUS_OK,
            "{}",
            message(error)
        );
        for index in 0..unsafe { archsem_lua_function_count(module) } {
            let mut function = ptr::null_mut();
            assert_eq!(
                unsafe { archsem_lift_lua_function(module, index, 0, &mut function, &mut error) },
                abi::STATUS_OK,
                "{}",
                message(error)
            );
            assert_eq!(unsafe { archsem_function_is_complete(function) }, 1);
            unsafe {
                archsem_function_free(function);
            }
        }
        unsafe {
            archsem_lua_module_free(module);
        }
    }
}

#[test]
fn patched_luajit_snapshot_restores_and_lifts_through_the_c_api() {
    use architectura::lua::flua::{self, Code};
    let mut bytes =
        include_bytes!("../../architectura/tests/lua/fixtures/common-luajit.luac").to_vec();
    let (version, root, start, count, string, frame, vararg) = {
        let parsed = architectura::lua::LuaModule::parse(&bytes).unwrap();
        let version = parsed.header().version;
        let root = parsed.root_index();
        let prototype = &parsed.prototypes()[root];
        let string = parsed
            .constants(root)
            .unwrap()
            .values
            .iter()
            .position(|value| matches!(value, architectura::lua::LuaConstant::String(_)))
            .unwrap() as i64;
        (
            version,
            root,
            prototype.code_offset(),
            prototype.instructions().len(),
            string,
            i64::from(prototype.max_stack_size),
            prototype.is_vararg,
        )
    };
    assert!(count >= 3);
    let word = |code: Code, fields: &[i64]| {
        let mut raw =
            flua::decode_word(version, u32::from(code.op_code(version).unwrap().opcode), 0);
        for (index, &value) in fields.iter().enumerate() {
            assert!(raw.set_field(index as u32, value));
        }
        raw.encode().unwrap()
    };
    for i in 0..count {
        let instruction = match i {
            0 => word(Code::LjJloop, &[0, 7]),
            1 => word(Code::LjKstr, &[0, string]),
            _ => word(Code::LjRet0, &[0, 1]),
        };
        bytes[start + 4 * i..start + 4 * (i + 1)].copy_from_slice(&instruction.to_le_bytes());
    }
    let mut module = ptr::null_mut();
    let mut function = ptr::null_mut();
    let mut error = ptr::null_mut();
    assert_eq!(
        unsafe { archsem_lua_module_open(bytes.as_ptr(), bytes.len(), &mut module, &mut error) },
        abi::STATUS_OK,
        "{}",
        message(error)
    );
    assert_eq!(
        unsafe { archsem_lift_lua_function(module, root as u32, 0, &mut function, &mut error) },
        abi::STATUS_DECODE_FAILED
    );
    assert!(function.is_null());
    let trace = LuaTraceStart {
        trace_id: 7,
        start_word: word(Code::LjLoop, &[0, 0]),
    };
    assert_eq!(
        unsafe {
            archsem_lift_lua_function_restored(
                module,
                root as u32,
                &trace,
                1,
                0,
                &mut function,
                &mut error,
            )
        },
        abi::STATUS_OK,
        "{}",
        message(error)
    );
    assert_eq!(unsafe { archsem_function_is_complete(function) }, 1);
    unsafe { archsem_function_free(function) };
    let (base_header, patched_header) = if vararg {
        (Code::LjFuncv, Code::LjJfuncv)
    } else {
        (Code::LjFuncf, Code::LjJfuncf)
    };
    let captured_header = word(patched_header, &[frame, 9]);
    let starts = [
        trace,
        LuaTraceStart {
            trace_id: 9,
            start_word: word(base_header, &[frame]),
        },
    ];
    assert_eq!(
        unsafe {
            archsem_lift_lua_function_restored_with_header(
                module,
                root as u32,
                captured_header,
                starts.as_ptr(),
                starts.len(),
                0,
                &mut function,
                &mut error,
            )
        },
        abi::STATUS_OK,
        "{}",
        message(error)
    );
    assert_eq!(unsafe { archsem_function_is_complete(function) }, 1);
    unsafe { archsem_function_free(function) };
    assert_eq!(
        unsafe {
            archsem_lift_lua_function_restored_with_header(
                module,
                root as u32,
                word(Code::LjNot, &[0, 0]),
                &trace,
                1,
                0,
                &mut function,
                &mut error,
            )
        },
        abi::STATUS_OK,
        "{}",
        message(error)
    );
    unsafe { archsem_function_free(function) };
    assert_eq!(
        unsafe {
            archsem_lift_lua_function_restored_with_header(
                module,
                root as u32,
                captured_header,
                &trace,
                1,
                0,
                &mut function,
                &mut error,
            )
        },
        abi::STATUS_DECODE_FAILED
    );
    assert!(function.is_null());
    assert_eq!(
        unsafe {
            archsem_lift_lua_function_restored_with_header(
                module,
                root as u32,
                captured_header,
                ptr::null(),
                starts.len(),
                0,
                &mut function,
                &mut error,
            )
        },
        abi::STATUS_INVALID_ARGUMENT
    );
    assert!(function.is_null());
    assert_eq!(
        unsafe {
            archsem_lift_lua_function_restored(
                module,
                root as u32,
                ptr::null(),
                1,
                0,
                &mut function,
                &mut error,
            )
        },
        abi::STATUS_INVALID_ARGUMENT
    );
    assert!(function.is_null());
    unsafe { archsem_lua_module_free(module) };
}

#[test]
fn lua_debug_admission_rejects_malformed_nested_records_before_module_publication() {
    use architectura::lua::flua::{Endianness, Version};
    use lua_debug_fixture::{chunk, Prototype};
    for v in [
        Version::Lua51,
        Version::Lua52,
        Version::Lua53,
        Version::Lua54,
    ] {
        for o in [Endianness::Little, Endianness::Big] {
            let bytes = chunk(
                v,
                o,
                &Prototype {
                    children: vec![Prototype {
                        locals: vec![(Some(b"bad"), 2, 1)],
                        ..Prototype::default()
                    }],
                    ..Prototype::default()
                },
            );
            architectura::lua::flua::Chunk::decode(&bytes).unwrap();
            let mut module = ptr::null_mut();
            let mut error = ptr::null_mut();
            assert_eq!(
                unsafe {
                    archsem_lua_module_open(bytes.as_ptr(), bytes.len(), &mut module, &mut error)
                },
                abi::STATUS_DECODE_FAILED
            );
            assert!(module.is_null());
            assert!(message(error).contains("debug local lifetime"));
        }
    }
}

#[test]
fn lua_chunks_own_their_bytes_and_lift_all_nested_functions() {
    let mut bytes = include_bytes!("../../architectura/tests/lua/fixtures/common54.luac").to_vec();
    let original = bytes.clone();
    let mut module = ptr::null_mut();
    let mut error = ptr::null_mut();
    assert_eq!(
        unsafe { archsem_lua_module_open(bytes.as_ptr(), bytes.len(), &mut module, &mut error) },
        abi::STATUS_OK,
        "{}",
        message(error)
    );
    bytes.fill(0); // the caller's buffer is no longer the module's storage
    let count = unsafe { archsem_lua_function_count(module) };
    assert!(count > 1);
    assert!(unsafe { archsem_lua_root_index(module) } < count);
    assert!(text(unsafe { archsem_lua_function_source(module, 0) }).contains("common.lua"));
    assert!(unsafe { archsem_lua_function_source(module, count) }.is_null());
    let mut length = 0;
    let retained = unsafe { archsem_lua_module_bytes(module, &mut length) };
    assert_eq!(
        unsafe { std::slice::from_raw_parts(retained, length) },
        original
    );
    for index in 0..count {
        let mut function = ptr::null_mut();
        assert_eq!(
            unsafe { archsem_lift_lua_function(module, index, 0, &mut function, &mut error) },
            abi::STATUS_OK,
            "{}",
            message(error)
        );
        assert_eq!(unsafe { archsem_function_is_complete(function) }, 1);
        let info: Vec<_> = blocks(function)
            .iter()
            .flat_map(fragments)
            .map(|fragment| text(unsafe { (*archsem_fragment_get_info(fragment)).mnemonic }))
            .collect();
        assert!(!info.is_empty());
        unsafe {
            archsem_function_free(function);
        }
    }
    let mut function = ptr::null_mut();
    assert_eq!(
        unsafe { archsem_lift_lua_function(module, count, 0, &mut function, ptr::null_mut()) },
        abi::STATUS_INVALID_ARGUMENT
    );
    assert_eq!(
        unsafe { archsem_lift_lua_function(module, 0, u32::MAX, &mut function, ptr::null_mut()) },
        abi::STATUS_INVALID_ARGUMENT
    );
    unsafe {
        archsem_lua_module_free(module);
    }
}

#[test]
fn lua_tail_dispatch_exports_its_revision_and_early_close_order() {
    use architectura::lua::flua::{self, Code, Version};
    for source in [
        include_bytes!("../../architectura/tests/lua/fixtures/numbers51.luac").as_slice(),
        include_bytes!("../../architectura/tests/lua/fixtures/numbers52.luac").as_slice(),
        include_bytes!("../../architectura/tests/lua/fixtures/numbers53.luac").as_slice(),
        include_bytes!("../../architectura/tests/lua/fixtures/numbers54.luac").as_slice(),
    ] {
        let m = architectura::lua::LuaModule::parse(source).unwrap();
        let v = m.header().version;
        let root = m.root_index();
        let p = &m.prototypes()[root];
        let word = |code: Code, fields: &[i64]| {
            let mut raw = flua::decode_word(v, u32::from(code.op_code(v).unwrap().opcode), 0);
            for (i, &value) in fields.iter().enumerate() {
                assert!(raw.set_field(i as u32, value));
            }
            raw.encode().unwrap()
        };
        let ret = word(Code::Return, &[0, 1, i64::from(v == Version::Lua54)]);
        let mut words = if v == Version::Lua54 {
            vec![word(Code::Varargprep, &[0])]
        } else {
            vec![]
        };
        words.push(word(
            Code::Tailcall,
            &[
                0,
                1,
                i64::from(v == Version::Lua54),
                i64::from(v == Version::Lua54),
            ][..if v == Version::Lua54 { 4 } else { 3 }],
        ));
        let mut bytes = source.to_vec();
        for i in 0..p.instructions().len() {
            let at = p.code_offset() + i * 4;
            bytes[at..at + 4].copy_from_slice(&words.get(i).copied().unwrap_or(ret).to_le_bytes());
        }
        unsafe {
            let mut module = ptr::null_mut();
            let mut function = ptr::null_mut();
            let mut error = ptr::null_mut();
            assert_eq!(
                archsem_lua_module_open(bytes.as_ptr(), bytes.len(), &mut module, &mut error),
                abi::STATUS_OK,
                "{}",
                message(error)
            );
            assert_eq!(
                archsem_lift_lua_function(module, root as u32, 0, &mut function, &mut error),
                abi::STATUS_OK,
                "{}",
                message(error)
            );
            assert_eq!(archsem_function_is_complete(function), 1);
            let mut saw_tail = false;
            for fragment in blocks(function).iter().flat_map(fragments) {
                let info = &*archsem_fragment_get_info(fragment);
                if text(info.semantic_row) != "FRAME_TAIL_CALL" {
                    continue;
                }
                saw_tail = true;
                assert_eq!(
                    info.flow,
                    if v == Version::Lua54 {
                        abi::FLOW_RETURN
                    } else {
                        abi::FLOW_CALL
                    }
                );
                let mut count = 0;
                archsem_fragment_nodes(fragment, &mut count);
                let mut identities = vec![];
                for n in 0..count {
                    if let Some(intrinsic) = archsem_fragment_node_intrinsic(fragment, n).as_ref() {
                        identities.push((text(intrinsic.name), intrinsic.revision));
                    }
                }
                assert!(
                    identities.contains(&("lua.runtime.tailcall".to_owned(), 1)),
                    "{identities:?}"
                );
                if v == Version::Lua54 {
                    assert_eq!(
                        identities.first(),
                        Some(&("lua.runtime.upvalue.close".to_owned(), 0))
                    );
                }
            }
            assert!(saw_tail);
            archsem_function_free(function);
            archsem_lua_module_free(module);
        }
    }
}

#[test]
fn lua54_scope_rows_export_typed_services_and_iterator_registration() {
    let bytes = include_bytes!("../../architectura/tests/lua/fixtures/scopes54.luac");
    unsafe {
        let mut module = ptr::null_mut();
        let mut error = ptr::null_mut();
        assert_eq!(
            archsem_lua_module_open(bytes.as_ptr(), bytes.len(), &mut module, &mut error),
            abi::STATUS_OK,
            "{}",
            message(error)
        );
        let mut seen = std::collections::BTreeSet::new();
        for index in 0..archsem_lua_function_count(module) {
            let mut function = ptr::null_mut();
            assert_eq!(
                archsem_lift_lua_function(module, index, 0, &mut function, &mut error),
                abi::STATUS_OK,
                "{}",
                message(error)
            );
            for fragment in blocks(function).iter().flat_map(fragments) {
                let info = &*archsem_fragment_get_info(fragment);
                let row = text(info.semantic_row);
                if ![
                    "OBJECT_MARK_CLOSE",
                    "OBJECT_CLOSE_SCOPE",
                    "OBJECT_ITERATOR_PREP54",
                ]
                .contains(&row.as_str())
                {
                    continue;
                }
                seen.insert(row.clone());
                let mut count = 0;
                let nodes = archsem_fragment_nodes(fragment, &mut count);
                let mut service = None;
                for n in 0..count {
                    if let Some(intrinsic) = archsem_fragment_node_intrinsic(fragment, n).as_ref()
                        && text(intrinsic.name).starts_with("lua.runtime.scope.")
                    {
                        assert_eq!(intrinsic.revision, 0);
                        assert_eq!((*nodes.add(n)).input_count, 3);
                        assert_eq!((*nodes.add(n)).output_count, 0);
                        service = Some(text(intrinsic.name));
                    }
                }
                assert_eq!(
                    service.as_deref(),
                    Some(if row == "OBJECT_CLOSE_SCOPE" {
                        "lua.runtime.scope.close"
                    } else {
                        "lua.runtime.scope.mark"
                    })
                );
                if row == "OBJECT_ITERATOR_PREP54" {
                    assert_eq!(info.flow, abi::FLOW_UNCONDITIONAL_BRANCH);
                }
            }
            archsem_function_free(function);
        }
        assert_eq!(seen.len(), 3);
        archsem_lua_module_free(module);
    }
}

#[test]
fn lua54_immediate_table_rows_export_boxed_integer_keys() {
    let bytes = include_bytes!("../../architectura/tests/lua/fixtures/shutdown-scopes54.luac");
    unsafe {
        let mut module = ptr::null_mut();
        let mut error = ptr::null_mut();
        assert_eq!(
            archsem_lua_module_open(bytes.as_ptr(), bytes.len(), &mut module, &mut error),
            abi::STATUS_OK,
            "{}",
            message(error)
        );
        let mut seen = std::collections::BTreeSet::new();
        for index in 0..archsem_lua_function_count(module) {
            let mut function = ptr::null_mut();
            assert_eq!(
                archsem_lift_lua_function(module, index, 0, &mut function, &mut error),
                abi::STATUS_OK,
                "{}",
                message(error)
            );
            for fragment in blocks(function).iter().flat_map(fragments) {
                let info = &*archsem_fragment_get_info(fragment);
                let mnemonic = text(info.mnemonic);
                let row = match mnemonic.as_str() {
                    "GETI" => "OBJECT_GET_TABLE",
                    "SETI" => "OBJECT_SET_TABLE",
                    _ => continue,
                };
                assert_eq!(text(info.semantic_row), row);
                seen.insert(mnemonic);
                let mut count = 0;
                let nodes = archsem_fragment_nodes(fragment, &mut count);
                let mut integer_key = false;
                for n in 0..count {
                    let node = &*nodes.add(n);
                    if node.kind == abi::NODE_WIDE_CONST && node.bits == 128 && node.limb_count == 2
                    {
                        integer_key |= *node.limbs.add(1) == 2 && (1..=3).contains(&*node.limbs);
                    }
                }
                assert!(integer_key, "missing boxed immediate key in {row}");
            }
            archsem_function_free(function);
        }
        assert_eq!(seen.len(), 2);
        archsem_lua_module_free(module);
    }
}

#[test]
fn native_vm_error_chunks_keep_lines_when_named_and_remain_liftable_when_stripped() {
    for (source, stripped) in [
        (
            include_bytes!("../../architectura/tests/lua/fixtures/vm-errors54.luac").as_slice(),
            false,
        ),
        (
            include_bytes!("../../architectura/tests/lua/fixtures/vm-errors54-stripped.luac")
                .as_slice(),
            true,
        ),
        (
            include_bytes!("../../architectura/tests/lua/fixtures/vm-errors-puc51.luac").as_slice(),
            false,
        ),
        (
            include_bytes!("../../architectura/tests/lua/fixtures/vm-errors-puc51-stripped.luac")
                .as_slice(),
            true,
        ),
        (
            include_bytes!("../../architectura/tests/lua/fixtures/vm-errors-puc52.luac").as_slice(),
            false,
        ),
        (
            include_bytes!("../../architectura/tests/lua/fixtures/vm-errors-puc52-stripped.luac")
                .as_slice(),
            true,
        ),
        (
            include_bytes!("../../architectura/tests/lua/fixtures/vm-errors-puc53.luac").as_slice(),
            false,
        ),
        (
            include_bytes!("../../architectura/tests/lua/fixtures/vm-errors-puc53-stripped.luac")
                .as_slice(),
            true,
        ),
        (
            include_bytes!("../../architectura/tests/lua/fixtures/vm-errors-jit.luac").as_slice(),
            false,
        ),
        (
            include_bytes!("../../architectura/tests/lua/fixtures/vm-errors-jit-stripped.luac")
                .as_slice(),
            true,
        ),
        (
            include_bytes!("../../architectura/tests/lua/fixtures/vm-errors-jit-bit.luac")
                .as_slice(),
            false,
        ),
        (
            include_bytes!("../../architectura/tests/lua/fixtures/vm-errors-jit-bit-stripped.luac")
                .as_slice(),
            true,
        ),
        (
            include_bytes!("../../architectura/tests/lua/fixtures/vm-errors-jit-bit-fr1.luac")
                .as_slice(),
            false,
        ),
        (
            include_bytes!(
                "../../architectura/tests/lua/fixtures/vm-errors-jit-bit-fr1-stripped.luac"
            )
            .as_slice(),
            true,
        ),
    ] {
        let decoded = architectura::lua::LuaModule::parse(source).unwrap();
        let mut bytes = source.to_vec();
        unsafe {
            let mut module = ptr::null_mut();
            let mut error = ptr::null_mut();
            assert_eq!(
                archsem_lua_module_open(bytes.as_ptr(), bytes.len(), &mut module, &mut error),
                abi::STATUS_OK,
                "{}",
                message(error)
            );
            bytes.fill(0);
            for (index, p) in decoded.prototypes().iter().enumerate() {
                let mut function = ptr::null_mut();
                assert_eq!(
                    archsem_lift_lua_function(module, index as u32, 0, &mut function, &mut error),
                    abi::STATUS_OK,
                    "{}",
                    message(error)
                );
                assert_eq!(archsem_function_is_complete(function), 1);
                let line = archsem_lua_function_line(module, index as u32, p.code_offset() as u64);
                assert_eq!(line == abi::NO_SOURCE_LINE, stripped);
                archsem_function_free(function);
            }
            archsem_lua_module_free(module);
        }
    }
}

#[test]
fn lua_object_comparisons_export_typed_predicates_and_string_constant_resolution() {
    use architectura::lua::flua::{self, Code, Version};
    let source = include_bytes!("../../architectura/tests/lua/fixtures/numbers54.luac");
    let m = architectura::lua::LuaModule::parse(source).unwrap();
    let root = m.root_index();
    let p = &m.prototypes()[root];
    let k = m
        .constants(root)
        .unwrap()
        .values
        .iter()
        .position(|c| matches!(c, architectura::lua::LuaConstant::String(s) if *s == b"short"))
        .unwrap() as i64;
    let word = |code: Code, fields: &[i64]| {
        let mut raw = flua::decode_word(
            Version::Lua54,
            u32::from(code.op_code(Version::Lua54).unwrap().opcode),
            0,
        );
        for (i, &value) in fields.iter().enumerate() {
            assert!(raw.set_field(i as u32, value));
        }
        raw.encode().unwrap()
    };
    let words = [
        word(Code::Varargprep, &[0]),
        word(Code::Eq, &[0, 1, 0, 1]),
        word(Code::Jmp, &[0]),
        word(Code::Lt, &[0, 1, 0, 1]),
        word(Code::Jmp, &[0]),
        word(Code::Le, &[0, 1, 0, 1]),
        word(Code::Jmp, &[0]),
        word(Code::Eqk, &[0, k, 0, 1]),
        word(Code::Jmp, &[0]),
    ];
    let ret = word(Code::Return, &[0, 1, 1]);
    let mut bytes = source.to_vec();
    for i in 0..p.instructions().len() {
        let at = p.code_offset() + i * 4;
        bytes[at..at + 4].copy_from_slice(&words.get(i).copied().unwrap_or(ret).to_le_bytes());
    }
    unsafe {
        let mut module = ptr::null_mut();
        let mut function = ptr::null_mut();
        let mut error = ptr::null_mut();
        assert_eq!(
            archsem_lua_module_open(bytes.as_ptr(), bytes.len(), &mut module, &mut error),
            abi::STATUS_OK,
            "{}",
            message(error)
        );
        assert_eq!(
            archsem_lift_lua_function(module, root as u32, 0, &mut function, &mut error),
            abi::STATUS_OK,
            "{}",
            message(error)
        );
        assert_eq!(archsem_function_is_complete(function), 1);
        let rows: Vec<_> = blocks(function)
            .iter()
            .flat_map(fragments)
            .map(|f| text((*archsem_fragment_get_info(f)).semantic_row))
            .collect();
        for row in [
            "OBJECT_COMPARE_GUARD",
            "OBJECT_EQ",
            "OBJECT_LT",
            "OBJECT_LE",
        ] {
            assert!(rows.iter().any(|r| r == row), "{row}: {rows:?}");
        }
        let mut predicates = 0;
        let mut saw_constant = false;
        for fragment in blocks(function).iter().flat_map(fragments) {
            let mut count = 0;
            let nodes = archsem_fragment_nodes(fragment, &mut count);
            for n in 0..count {
                if let Some(intrinsic) = archsem_fragment_node_intrinsic(fragment, n).as_ref() {
                    if text(intrinsic.name) == "lua.runtime.compare" {
                        assert_eq!(intrinsic.revision, 0);
                        assert_eq!((*nodes.add(n)).input_count, 3);
                        assert_eq!((*nodes.add(n)).output_count, 1);
                        predicates += 1;
                    }
                    if text(intrinsic.name) == "lua.runtime.constant" {
                        saw_constant = true;
                    }
                }
            }
        }
        assert!(predicates >= 4 && saw_constant);
        archsem_function_free(function);
        archsem_lua_module_free(module);
    }
}

#[test]
fn lua_c_api_null_and_malformed_inputs_have_defined_results() {
    unsafe {
        assert_eq!(archsem_lua_function_count(ptr::null()), 0);
        assert_eq!(archsem_lua_root_index(ptr::null()), u32::MAX);
        assert!(archsem_lua_function_source(ptr::null(), 0).is_null());
        let mut len = 123;
        assert!(archsem_lua_module_bytes(ptr::null(), &mut len).is_null());
        assert_eq!(len, 0);
        archsem_lua_module_free(ptr::null_mut());
        let mut module = ptr::null_mut();
        let mut function = ptr::null_mut();
        assert_eq!(
            archsem_lua_module_open(ptr::null(), 1, &mut module, ptr::null_mut()),
            abi::STATUS_INVALID_ARGUMENT
        );
        assert_eq!(
            archsem_lua_module_open(ptr::null(), 0, &mut module, ptr::null_mut()),
            abi::STATUS_DECODE_FAILED
        );
        assert!(module.is_null());
        assert_eq!(
            archsem_lift_lua_function(ptr::null(), 0, 0, &mut function, ptr::null_mut()),
            abi::STATUS_INVALID_ARGUMENT
        );
        assert!(function.is_null());
    }
}

#[test]
fn lua_c_api_reports_instruction_verification_failures_without_a_partial_function() {
    use architectura::lua::flua::{self, Code, Version};
    let source = include_bytes!("../../architectura/tests/lua/fixtures/numbers54.luac");
    let parsed = architectura::lua::LuaModule::parse(source).unwrap();
    let root = parsed.root_index();
    let p = &parsed.prototypes()[root];
    let word = |code: Code, fields: &[i64]| {
        let mut raw = flua::decode_word(
            Version::Lua54,
            u32::from(code.op_code(Version::Lua54).unwrap().opcode),
            0,
        );
        for (i, &value) in fields.iter().enumerate() {
            assert!(raw.set_field(i as u32, value));
        }
        raw.encode().unwrap()
    };
    for (words, start, expected) in [
        (
            vec![word(
                Code::Call,
                &[i64::from(p.max_stack_size) - 1, 2, 1, 0],
            )],
            1,
            "frame",
        ),
        (
            vec![
                word(Code::Add, &[0, 1, 2, 0]),
                word(Code::Mmbin, &[1, 2, 255, 0]),
            ],
            1,
            "metamethod",
        ),
        (vec![word(Code::Return, &[0, 1, 1])], 0, "VARARGPREP"),
        (vec![word(Code::Return, &[1, 0, 1])], 1, "stack top"),
        (
            vec![
                word(Code::Call, &[0, 1, 2, 0]),
                word(Code::Setlist, &[0, 0, 1, 0]),
                word(Code::Return, &[2, 0, 1, 0]),
            ],
            1,
            "stack top",
        ),
        (
            vec![
                word(Code::Call, &[0, 1, 3, 0]),
                word(Code::Setlist, &[0, 0, 255, 1]),
                word(Code::Extraarg, &[(1 << 24) - 1]),
                word(Code::Return, &[0, 1, 1, 0]),
            ],
            1,
            "open SETLIST index arithmetic overflows",
        ),
        (
            vec![
                word(Code::Test, &[0, 0, 0, 0]),
                word(Code::Jmp, &[2]),
                word(Code::Call, &[0, 1, 2, 0]),
                word(Code::Jmp, &[0]),
                word(Code::Return, &[1, 0, 1, 0]),
            ],
            1,
            "stack top",
        ),
    ] {
        let mut bytes = source.to_vec();
        for (i, w) in words.into_iter().enumerate() {
            let at = p.code_offset() + (start + i) * 4;
            bytes[at..at + 4].copy_from_slice(&w.to_le_bytes());
        }
        let mut module = ptr::null_mut();
        let mut function = ptr::null_mut();
        let mut error = ptr::null_mut();
        unsafe {
            assert_eq!(
                archsem_lua_module_open(bytes.as_ptr(), bytes.len(), &mut module, &mut error),
                abi::STATUS_OK,
                "{}",
                message(error)
            );
            assert_eq!(
                archsem_lift_lua_function(module, root as u32, 0, &mut function, &mut error),
                abi::STATUS_DECODE_FAILED
            );
            assert!(function.is_null());
            assert!(!error.is_null());
            let detail = message(error);
            assert!(detail.contains(expected), "{detail}");
            archsem_lua_module_free(module);
        }
    }
}

#[test]
fn legacy_open_setlist_overflow_is_rejected_by_c_api() {
    use architectura::lua::flua::{self, Code, Version};

    for (version, source) in [
        (
            Version::Lua51,
            include_bytes!("../../architectura/tests/lua/fixtures/common51.luac").as_slice(),
        ),
        (
            Version::Lua52,
            include_bytes!("../../architectura/tests/lua/fixtures/common52.luac").as_slice(),
        ),
        (
            Version::Lua53,
            include_bytes!("../../architectura/tests/lua/fixtures/common53.luac").as_slice(),
        ),
    ] {
        let parsed = architectura::lua::LuaModule::parse(source).unwrap();
        let root = parsed.root_index();
        let prototype = &parsed.prototypes()[root];
        assert!(prototype.instructions().len() >= 3);
        let word = |code: Code, fields: &[i64]| {
            let mut raw =
                flua::decode_word(version, u32::from(code.op_code(version).unwrap().opcode), 0);
            for (index, &value) in fields.iter().enumerate() {
                assert!(raw.set_field(index as u32, value));
            }
            raw.encode().unwrap()
        };
        let mut bytes = source.to_vec();
        let frame_at = prototype.code_offset() - 5;
        assert_eq!(bytes[frame_at], prototype.max_stack_size);
        bytes[frame_at] = 64;
        let payload = if version == Version::Lua51 {
            42_949_673
        } else {
            word(Code::Extraarg, &[42_949_673])
        };
        for (index, encoded) in [word(Code::Setlist, &[0, 0, 0]), payload]
            .into_iter()
            .chain(std::iter::repeat(word(Code::Return, &[0, 1, 0])))
            .take(prototype.instructions().len())
            .enumerate()
        {
            let at = prototype.code_offset() + index * 4;
            bytes[at..at + 4].copy_from_slice(&encoded.to_le_bytes());
        }

        let mut module = ptr::null_mut();
        let mut function = ptr::null_mut();
        let mut error = ptr::null_mut();
        unsafe {
            assert_eq!(
                archsem_lua_module_open(bytes.as_ptr(), bytes.len(), &mut module, &mut error),
                abi::STATUS_OK,
                "{}",
                message(error)
            );
            assert_eq!(
                archsem_lift_lua_function(module, root as u32, 0, &mut function, &mut error),
                abi::STATUS_DECODE_FAILED,
                "{version:?}"
            );
            assert!(function.is_null());
            assert!(message(error).contains("open SETLIST index arithmetic overflows"));
            archsem_lua_module_free(module);
        }
    }
}

#[test]
fn lua_c_api_rejects_inconsistent_inherited_capture_metadata() {
    let source = include_bytes!("../../architectura/tests/lua/fixtures/common54.luac");
    let parsed = architectura::lua::LuaModule::parse(source).unwrap();
    let (child, capture) = (0..parsed.prototypes().len())
        .filter(|&index| parsed.parent_index(index).is_some())
        .find_map(|index| {
            parsed.captures(index)?.iter().find_map(|capture| {
                matches!(capture.source, architectura::lua::CaptureSource::Parent(_))
                    .then_some((index, *capture))
            })
        })
        .unwrap();
    let mut bytes = source.to_vec();
    bytes[capture.offset + 2] = (capture.kind + 1) % 4;
    let mut module = ptr::null_mut();
    let mut function = ptr::null_mut();
    let mut error = ptr::null_mut();
    unsafe {
        assert_eq!(
            archsem_lua_module_open(bytes.as_ptr(), bytes.len(), &mut module, &mut error),
            abi::STATUS_OK,
            "{}",
            message(error)
        );
        assert_eq!(
            archsem_lift_lua_function(module, child as u32, 0, &mut function, &mut error),
            abi::STATUS_DECODE_FAILED
        );
        assert!(function.is_null());
        assert!(message(error).contains("inherited capture kind"));
        archsem_lua_module_free(module);
    }
}

#[test]
fn lua_c_api_rejects_return_that_skips_a_live_local_capture() {
    use architectura::lua::flua::{self, Code, Endianness, Version};
    let mut bytes = lua_debug_fixture::chunk(
        Version::Lua54,
        Endianness::Little,
        &lua_debug_fixture::Prototype {
            children: vec![lua_debug_fixture::Prototype::default()],
            ..Default::default()
        },
    );
    let parsed = architectura::lua::LuaModule::parse(&bytes).unwrap();
    let root = parsed.root_index();
    let offset = parsed.prototypes()[root].code_offset();
    let word = |code: Code, fields: &[i64]| {
        let mut raw = flua::decode_word(
            Version::Lua54,
            u32::from(code.op_code(Version::Lua54).unwrap().opcode),
            0,
        );
        for (index, &value) in fields.iter().enumerate() {
            assert!(raw.set_field(index as u32, value));
        }
        raw.encode().unwrap()
    };
    bytes[offset..offset + 4].copy_from_slice(&word(Code::Closure, &[0, 0]).to_le_bytes());
    for close in [true, false] {
        bytes[offset + 4..offset + 8]
            .copy_from_slice(&word(Code::Return, &[0, 1, 0, i64::from(close)]).to_le_bytes());
        let mut module = ptr::null_mut();
        let mut function = ptr::null_mut();
        let mut error = ptr::null_mut();
        unsafe {
            assert_eq!(
                archsem_lua_module_open(bytes.as_ptr(), bytes.len(), &mut module, &mut error),
                abi::STATUS_OK,
                "{}",
                message(error)
            );
            assert_eq!(
                archsem_lift_lua_function(module, root as u32, 0, &mut function, &mut error),
                if close {
                    abi::STATUS_OK
                } else {
                    abi::STATUS_DECODE_FAILED
                },
                "{}",
                message(error)
            );
            if close {
                archsem_function_free(function);
            } else {
                assert!(function.is_null());
                assert!(message(error).contains("captured or to-be-closed"));
            }
            archsem_lua_module_free(module);
        }
    }
}

#[test]
fn lua_c_api_rejects_luajit_return_with_an_open_local_capture() {
    use architectura::lua::{
        flua::{self, Code, Version},
        CaptureSource, LuaConstant, LuaModule,
    };
    let source = include_bytes!("../../architectura/tests/lua/fixtures/common-luajit.luac");
    let parsed = LuaModule::parse(source).unwrap();
    let root = parsed.root_index();
    let constant = parsed
        .constants(root)
        .unwrap()
        .values
        .iter()
        .enumerate()
        .find_map(|(index, value)| {
            let LuaConstant::Prototype(child) = value else {
                return None;
            };
            parsed
                .captures(*child)
                .unwrap()
                .iter()
                .any(|capture| matches!(capture.source, CaptureSource::Local(_)))
                .then_some(index as i64)
        })
        .unwrap();
    let offset = parsed.prototypes()[root].code_offset();
    let word = |code: Code, fields: &[i64]| {
        let mut raw = flua::decode_word(
            Version::LuaJit21,
            u32::from(code.op_code(Version::LuaJit21).unwrap().opcode),
            0,
        );
        for (index, &value) in fields.iter().enumerate() {
            assert!(raw.set_field(index as u32, value));
        }
        raw.encode().unwrap()
    };
    for close in [false, true] {
        let mut bytes = source.to_vec();
        for (index, instruction) in [
            word(Code::LjFnew, &[0, constant]),
            if close {
                word(Code::LjUclo, &[0, 0])
            } else {
                word(Code::LjRet0, &[0, 1])
            },
            word(Code::LjRet0, &[0, 1]),
        ]
        .into_iter()
        .enumerate()
        {
            let at = offset + index * 4;
            bytes[at..at + 4].copy_from_slice(&instruction.to_le_bytes());
        }
        let mut module = ptr::null_mut();
        let mut function = ptr::null_mut();
        let mut error = ptr::null_mut();
        unsafe {
            assert_eq!(
                archsem_lua_module_open(bytes.as_ptr(), bytes.len(), &mut module, &mut error),
                abi::STATUS_OK,
                "{}",
                message(error)
            );
            assert_eq!(
                archsem_lift_lua_function(module, root as u32, 0, &mut function, &mut error),
                if close {
                    abi::STATUS_OK
                } else {
                    abi::STATUS_DECODE_FAILED
                },
                "{}",
                message(error)
            );
            if close {
                archsem_function_free(function);
            } else {
                assert!(function.is_null());
                assert!(message(error).contains("local upvalue open"));
            }
            archsem_lua_module_free(module);
        }
    }
}

#[test]
fn lua_numeric_dispatch_and_comparisons_are_visible_through_the_c_api() {
    use architectura::lua::flua::{self, Code, Version};
    let mut bytes = include_bytes!("../../architectura/tests/lua/fixtures/common54.luac").to_vec();
    let module = architectura::lua::LuaModule::parse(&bytes).unwrap();
    let root = module.root_index();
    let base = module.prototypes()[root].code_offset();
    let count = module.prototypes()[root].instructions().len();
    for (i, (code, fields)) in [
        (Code::Add, &[0, 1, 2, 0][..]),
        (Code::Mmbin, &[1, 2, 6, 0][..]),
        (Code::Pow, &[0, 1, 2, 0][..]),
        (Code::Mmbin, &[1, 2, 10, 0][..]),
        (Code::Addi, &[0, 1, 122][..]),
        (Code::Mmbini, &[1, 132, 7, 0][..]),
        (Code::Shri, &[0, 1, 122][..]),
        (Code::Mmbini, &[1, 132, 16, 0][..]),
        (Code::Mod, &[0, 1, 2, 0][..]),
        (Code::Mmbin, &[1, 2, 9, 0][..]),
        (Code::Lt, &[0, 1, 0, 1][..]),
        (Code::Jmp, &[0][..]),
    ]
    .into_iter()
    .enumerate()
    {
        let mut instruction = flua::decode_word(
            Version::Lua54,
            u32::from(code.op_code(Version::Lua54).unwrap().opcode),
            0,
        );
        for (j, &value) in fields.iter().enumerate() {
            instruction.set_field(j as u32, value);
        }
        bytes[base + 4 * (i + 1)..base + 4 * (i + 2)]
            .copy_from_slice(&instruction.encode().unwrap().to_le_bytes());
    }
    let mut ret = flua::decode_word(
        Version::Lua54,
        u32::from(Code::Return.op_code(Version::Lua54).unwrap().opcode),
        0,
    );
    for (field, value) in [0, 1, 1, 0].into_iter().enumerate() {
        ret.set_field(field as u32, value);
    }
    for i in 13..count {
        bytes[base + 4 * i..base + 4 * i + 4].copy_from_slice(&ret.encode().unwrap().to_le_bytes());
    }
    let mut module = ptr::null_mut();
    let mut function = ptr::null_mut();
    let mut error = ptr::null_mut();
    assert_eq!(
        unsafe { archsem_lua_module_open(bytes.as_ptr(), bytes.len(), &mut module, &mut error) },
        abi::STATUS_OK,
        "{}",
        message(error)
    );
    assert_eq!(
        unsafe { archsem_lift_lua_function(module, root as u32, 0, &mut function, &mut error) },
        abi::STATUS_OK,
        "{}",
        message(error)
    );
    assert_eq!(unsafe { archsem_function_is_complete(function) }, 1);
    let listing: String = blocks(function)
        .iter()
        .flat_map(fragments)
        .map(|fragment| text(unsafe { archsem_fragment_text(fragment) }))
        .collect();
    for operation in [
        "sint.to_fp",
        "fadd",
        "fp.cmp.olt",
        "lua.runtime.execute",
        "lua.runtime.number.pow",
        "lua.runtime.arithmetic.method",
    ] {
        assert!(
            listing.contains(operation),
            "missing {operation}: {listing}"
        );
    }
    for row in [
        "FLOAT_POW",
        "MIXED_POW",
        "MIXED_NUMERIC_GUARD",
        "MOD_NEGATIVE",
        "MOD_ADJUST",
        "MOD_FINISH",
        "POWER_SQUARE",
        "POWER_LIBRARY",
        "COMPARE_PREPARE",
        "COMPARE_FAST",
        "COMPARE_ROUND",
        "COMPARE_ADJUST",
        "COMPARE_LOWER",
        "COMPARE_UPPER",
        "COMPARE_CAST",
        "COMPARE_FALLBACK",
        "ARITHMETIC_METHOD_GUARD",
        "ARITHMETIC_METHOD",
    ] {
        assert!(blocks(function)
            .iter()
            .flat_map(fragments)
            .any(|f| text(unsafe { (*archsem_fragment_get_info(f)).semantic_row }) == row));
    }
    unsafe {
        let mut methods = 0;
        let mut modulo_reads = 0;
        let mut modulo_writes = 0;
        let mut power_reads = 0;
        let mut power_writes = 0;
        let mut comparison_reads = [0; 2];
        let mut comparison_writes = [0; 2];
        for fragment in blocks(function).iter().flat_map(fragments) {
            let mut count = 0;
            let nodes = archsem_fragment_nodes(fragment, &mut count);
            for n in 0..count {
                let node = &*nodes.add(n);
                if matches!(node.kind, abi::NODE_READ_REG | abi::NODE_WRITE_REG)
                    && node.reg.cid == 3
                    && node.reg.bank == 7
                    && node.reg.role == abi::REGISTER_ROLE_SYSTEM
                {
                    assert_eq!(node.reg.bits, 128);
                    assert_eq!(text(node.reg.name), "modulo");
                    modulo_reads += usize::from(node.kind == abi::NODE_READ_REG);
                    modulo_writes += usize::from(node.kind == abi::NODE_WRITE_REG);
                }
                if matches!(node.kind, abi::NODE_READ_REG | abi::NODE_WRITE_REG)
                    && node.reg.cid == 4
                    && node.reg.bank == 7
                    && node.reg.role == abi::REGISTER_ROLE_SYSTEM
                {
                    assert_eq!(node.reg.bits, 128);
                    assert_eq!(text(node.reg.name), "power");
                    power_reads += usize::from(node.kind == abi::NODE_READ_REG);
                    power_writes += usize::from(node.kind == abi::NODE_WRITE_REG);
                }
                if matches!(node.kind, abi::NODE_READ_REG | abi::NODE_WRITE_REG)
                    && matches!(node.reg.cid, 5 | 6)
                    && node.reg.bank == 7
                    && node.reg.role == abi::REGISTER_ROLE_SYSTEM
                {
                    let index = (node.reg.cid - 5) as usize;
                    assert_eq!(node.reg.bits, [128, 64][index]);
                    assert_eq!(text(node.reg.name), ["compare", "compare_round"][index]);
                    comparison_reads[index] += usize::from(node.kind == abi::NODE_READ_REG);
                    comparison_writes[index] += usize::from(node.kind == abi::NODE_WRITE_REG);
                }
                if let Some(intrinsic) = archsem_fragment_node_intrinsic(fragment, n).as_ref()
                    && text(intrinsic.name) == "lua.runtime.arithmetic.method"
                {
                    assert_eq!(intrinsic.revision, 0);
                    assert_eq!((*nodes.add(n)).input_count, 3);
                    assert_eq!((*nodes.add(n)).output_count, 1);
                    methods += 1;
                }
            }
        }
        assert!(methods >= 4);
        assert!(modulo_reads > 0 && modulo_writes > 0);
        assert!(power_reads > 0 && power_writes > 0);
        assert!(comparison_reads.into_iter().all(|count| count > 0));
        assert!(comparison_writes.into_iter().all(|count| count > 0));
        archsem_function_free(function);
        archsem_lua_module_free(module);
    }
}

#[test]
fn lua_legacy_arithmetic_coercion_contract_survives_native_export() {
    use architectura::lua::flua::{self, Code, Version};
    let mut bytes = include_bytes!("../../architectura/tests/lua/fixtures/numbers53.luac").to_vec();
    let parsed = architectura::lua::LuaModule::parse(&bytes).unwrap();
    let root = parsed.root_index();
    let base = parsed.prototypes()[root].code_offset();
    let mut instruction = flua::decode_word(
        Version::Lua53,
        u32::from(Code::Add.op_code(Version::Lua53).unwrap().opcode),
        0,
    );
    for (n, value) in [0, 1, 2].into_iter().enumerate() {
        assert!(instruction.set_field(n as u32, value));
    }
    bytes[base..base + 4].copy_from_slice(&instruction.encode().unwrap().to_le_bytes());
    let mut module = ptr::null_mut();
    let mut function = ptr::null_mut();
    let mut error = ptr::null_mut();
    unsafe {
        assert_eq!(
            archsem_lua_module_open(bytes.as_ptr(), bytes.len(), &mut module, &mut error),
            abi::STATUS_OK,
            "{}",
            message(error)
        );
        assert_eq!(
            archsem_lift_lua_function(module, root as u32, 0, &mut function, &mut error),
            abi::STATUS_OK,
            "{}",
            message(error)
        );
        let mut found = 0;
        for fragment in blocks(function).iter().flat_map(fragments) {
            let info = &*archsem_fragment_get_info(fragment);
            if text(info.semantic_row) != "ARITHMETIC_COERCE" {
                continue;
            }
            let mut count = 0;
            let nodes = archsem_fragment_nodes(fragment, &mut count);
            for n in 0..count {
                if let Some(intrinsic) = archsem_fragment_node_intrinsic(fragment, n).as_ref()
                    && text(intrinsic.name) == "lua.runtime.arithmetic.coerce"
                {
                    assert_eq!(intrinsic.revision, 0);
                    assert_eq!((*nodes.add(n)).input_count, 3);
                    assert_eq!((*nodes.add(n)).output_count, 1);
                    found += 1;
                }
            }
        }
        assert!(found > 0);
        archsem_function_free(function);
        archsem_lua_module_free(module);
    }
}

use archsem::abi;
use archsem::*;

#[test]
fn native_lua_line_lookup_owns_metadata_and_checks_original_instruction_bounds() {
    for source in [
        include_bytes!("../../architectura/tests/lua/fixtures/locations51.luac").as_slice(),
        include_bytes!("../../architectura/tests/lua/fixtures/locations52.luac"),
        include_bytes!("../../architectura/tests/lua/fixtures/locations53.luac"),
        include_bytes!("../../architectura/tests/lua/fixtures/locations54.luac"),
        include_bytes!("../../architectura/tests/lua/fixtures/locations-luajit.luac"),
        include_bytes!("../../architectura/tests/lua/fixtures/debug-jit16.luac"),
        include_bytes!("../../architectura/tests/lua/fixtures/debug-jit32.luac"),
        include_bytes!("../../architectura/tests/lua/fixtures/debug-names-jit.luac"),
        include_bytes!("../../architectura/tests/lua/fixtures/debug-names-jit-stripped.luac"),
    ] {
        let module = architectura::lua::LuaModule::parse(source).unwrap();
        let mut bytes = source.to_vec();
        let mut native = ptr::null_mut();
        let mut error = ptr::null_mut();
        assert_eq!(
            unsafe {
                archsem_lua_module_open(bytes.as_ptr(), bytes.len(), &mut native, &mut error)
            },
            abi::STATUS_OK,
            "{}",
            message(error)
        );
        bytes.fill(0);
        for (index, p) in module.prototypes().iter().enumerate() {
            let base = p.code_offset() as u64;
            if module.debug_info(index).unwrap().lines().is_empty() {
                assert_eq!(
                    unsafe { archsem_lua_function_line(native, index as u32, base) },
                    abi::NO_SOURCE_LINE
                );
            }
            for (pc, &line) in module.debug_info(index).unwrap().lines().iter().enumerate() {
                assert_eq!(
                    unsafe {
                        archsem_lua_function_line(native, index as u32, base + pc as u64 * 4)
                    },
                    line
                );
            }
            for origin in [
                base - 1,
                base + 1,
                base + p.instructions().len() as u64 * 4,
                u64::MAX,
            ] {
                assert_eq!(
                    unsafe { archsem_lua_function_line(native, index as u32, origin) },
                    abi::NO_SOURCE_LINE
                );
            }
        }
        assert_eq!(
            unsafe { archsem_lua_function_line(native, u32::MAX, 0) },
            abi::NO_SOURCE_LINE
        );
        unsafe { archsem_lua_module_free(native) };
    }
    assert_eq!(
        unsafe { archsem_lua_function_line(ptr::null(), 0, 0) },
        abi::NO_SOURCE_LINE
    );
}

#[test]
fn c_line_lookup_distinguishes_zero_from_missing_and_resolves_puc_source_inheritance() {
    use architectura::lua::flua::{Endianness, Version};
    use lua_debug_fixture::{chunk, Prototype};
    for v in [
        Version::Lua51,
        Version::Lua52,
        Version::Lua53,
        Version::Lua54,
    ] {
        for o in [Endianness::Little, Endianness::Big] {
            for lines in [vec![], vec![0, 0, 0]] {
                let bytes = chunk(
                    v,
                    o,
                    &Prototype {
                        source: Some(b"@binary\xff\0source.lua"),
                        children: vec![Prototype {
                            source: None,
                            lines: lines.clone(),
                            ..Prototype::default()
                        }],
                        ..Prototype::default()
                    },
                );
                let module = architectura::lua::LuaModule::parse(&bytes).unwrap();
                let child = module.prototypes()[module.root_index()].children()[0];
                let mut native = ptr::null_mut();
                let mut error = ptr::null_mut();
                assert_eq!(
                    unsafe {
                        archsem_lua_module_open(
                            bytes.as_ptr(),
                            bytes.len(),
                            &mut native,
                            &mut error,
                        )
                    },
                    abi::STATUS_OK,
                    "{}",
                    message(error)
                );
                assert_eq!(
                    text(unsafe { archsem_lua_function_source(native, child as u32) }),
                    "@binary\u{fffd}\u{fffd}source.lua"
                );
                let base = module.prototypes()[child].code_offset() as u64;
                assert_eq!(
                    unsafe { archsem_lua_function_line(native, child as u32, base) },
                    if lines.is_empty() {
                        abi::NO_SOURCE_LINE
                    } else {
                        0
                    }
                );
                unsafe { archsem_lua_module_free(native) };
            }
        }
    }
}

#[test]
fn lua_object_services_survive_native_cfg_export_with_explicit_rows() {
    use architectura::lua::flua::{self, Code};
    for source in [
        include_bytes!("../../architectura/tests/lua/fixtures/numbers54.luac").as_slice(),
        include_bytes!("../../architectura/tests/lua/fixtures/numbers-luajit.luac").as_slice(),
    ] {
        let parsed = architectura::lua::LuaModule::parse(source).unwrap();
        let root = parsed.root_index();
        let p = &parsed.prototypes()[root];
        let v = parsed.header().version;
        let word = |code: Code, fields: &[i64]| {
            let mut i = flua::decode_word(v, u32::from(code.op_code(v).unwrap().opcode), 0);
            for (n, &value) in fields.iter().enumerate() {
                assert!(i.set_field(n as u32, value));
            }
            i.encode().unwrap()
        };
        let words = if v.is_luajit() {
            vec![
                word(Code::LjTnew, &[0, (2 << 11) | 9]),
                word(Code::LjTsetv, &[2, 0, 1]),
                word(Code::LjTgetv, &[3, 0, 1]),
                word(Code::LjTsetr, &[2, 0, 1]),
                word(Code::LjTgetr, &[3, 0, 1]),
                word(Code::LjTsetm, &[1, 0]),
                word(Code::LjLen, &[4, 0]),
                word(Code::LjCat, &[4, 0, 2]),
            ]
        } else {
            vec![
                word(Code::Newtable, &[0, 3, 9, 0]),
                word(Code::Extraarg, &[0]),
                word(Code::Settable, &[0, 1, 2, 0]),
                word(Code::Gettable, &[3, 0, 1, 0]),
                word(Code::Setlist, &[0, 2, 0, 0]),
                word(Code::Len, &[4, 0]),
                word(Code::Concat, &[0, 3]),
            ]
        };
        let ret = if v.is_luajit() {
            word(Code::LjRet0, &[0, 1])
        } else {
            word(Code::Return, &[0, 1, 1, 0])
        };
        let mut bytes = source.to_vec();
        let start = usize::from(v == flua::Version::Lua54 && p.is_vararg);
        for n in start..p.instructions().len() {
            let at = p.code_offset() + 4 * n;
            bytes[at..at + 4]
                .copy_from_slice(&words.get(n - start).copied().unwrap_or(ret).to_le_bytes());
        }
        let mut module = ptr::null_mut();
        let mut function = ptr::null_mut();
        let mut error = ptr::null_mut();
        unsafe {
            assert_eq!(
                archsem_lua_module_open(bytes.as_ptr(), bytes.len(), &mut module, &mut error),
                abi::STATUS_OK,
                "{}",
                message(error)
            );
            assert_eq!(
                archsem_lift_lua_function(module, root as u32, 0, &mut function, &mut error),
                abi::STATUS_OK,
                "{}",
                message(error)
            );
            let listing: String = blocks(function)
                .iter()
                .flat_map(fragments)
                .map(|f| text(archsem_fragment_text(f)))
                .collect();
            for identity in [
                "lua.runtime.table.new",
                "lua.runtime.table.get",
                "lua.runtime.table.set",
                "lua.runtime.frame.range_count",
                "lua.runtime.table.store_range",
                "lua.runtime.length",
                "lua.runtime.concat",
                "lua.runtime.concat.finish",
            ] {
                assert!(listing.contains(identity), "{identity}: {listing}");
            }
            let mut saw_length = false;
            let mut saw_table_new = false;
            for fragment in blocks(function).iter().flat_map(fragments) {
                let row = text((*archsem_fragment_get_info(fragment)).semantic_row);
                if row == "OBJECT_NEW_TABLE" || row == "OBJECT_LENGTH" {
                    let mut count = 0;
                    let nodes = archsem_fragment_nodes(fragment, &mut count);
                    for n in 0..count {
                        if let Some(intrinsic) =
                            archsem_fragment_node_intrinsic(fragment, n).as_ref()
                        {
                            if text(intrinsic.name) == "lua.runtime.table.new" {
                                assert_eq!(intrinsic.revision, 1);
                                assert_eq!((*nodes.add(n)).input_count, 2);
                                assert_eq!((*nodes.add(n)).output_count, 1);
                                saw_table_new = true;
                            }
                            if text(intrinsic.name) == "lua.runtime.length" {
                                assert_eq!(intrinsic.revision, 0);
                                assert_eq!((*nodes.add(n)).input_count, 1);
                                assert_eq!((*nodes.add(n)).output_count, 1);
                                saw_length = true;
                            }
                        }
                    }
                }
            }
            assert!(saw_table_new);
            assert!(saw_length);
            let mut saw_concat = false;
            for fragment in blocks(function).iter().flat_map(fragments) {
                let mut count = 0;
                let nodes = archsem_fragment_nodes(fragment, &mut count);
                for n in 0..count {
                    if let Some(intrinsic) = archsem_fragment_node_intrinsic(fragment, n).as_ref() {
                        if text(intrinsic.name) == "lua.runtime.concat" {
                            assert_eq!(intrinsic.revision, 0);
                            assert_eq!((*nodes.add(n)).input_count, 4);
                            assert_eq!((*nodes.add(n)).output_count, 1);
                            saw_concat = true;
                        }
                        if text(intrinsic.name) == "lua.runtime.concat.finish" {
                            assert_eq!(intrinsic.revision, 0);
                            assert_eq!((*nodes.add(n)).input_count, 2);
                            assert_eq!((*nodes.add(n)).output_count, 0);
                        }
                    }
                }
            }
            assert!(saw_concat);
            if v.is_luajit() {
                assert!(blocks(function)
                    .iter()
                    .flat_map(fragments)
                    .any(|f| text((*archsem_fragment_get_info(f)).semantic_row)
                        == "OBJECT_RAW_TABLE_GUARD"));
                for identity in ["lua.runtime.table.raw_get", "lua.runtime.table.raw_set"] {
                    assert!(listing.contains(identity), "{identity}: {listing}");
                }
            } else {
                assert!(
                    listing.contains("lua.runtime.frame.restore_top"),
                    "{listing}"
                );
            }
            archsem_function_free(function);
            archsem_lua_module_free(module);
        }
    }
}

#[test]
fn lua_closure_upvalue_and_template_services_export_across_compiler_dialects() {
    for source in [
        include_bytes!("../../architectura/tests/lua/fixtures/common51.luac").as_slice(),
        include_bytes!("../../architectura/tests/lua/fixtures/common52.luac").as_slice(),
        include_bytes!("../../architectura/tests/lua/fixtures/common53.luac").as_slice(),
        include_bytes!("../../architectura/tests/lua/fixtures/common54.luac").as_slice(),
        include_bytes!("../../architectura/tests/lua/fixtures/common-luajit.luac").as_slice(),
    ] {
        let mut module = ptr::null_mut();
        let mut error = ptr::null_mut();
        unsafe {
            assert_eq!(
                archsem_lua_module_open(source.as_ptr(), source.len(), &mut module, &mut error),
                abi::STATUS_OK,
                "{}",
                message(error)
            );
            let mut listing = String::new();
            for index in 0..archsem_lua_function_count(module) {
                let mut function = ptr::null_mut();
                assert_eq!(
                    archsem_lift_lua_function(module, index, 0, &mut function, &mut error),
                    abi::STATUS_OK,
                    "{}",
                    message(error)
                );
                listing.extend(
                    blocks(function)
                        .iter()
                        .flat_map(fragments)
                        .map(|f| text(archsem_fragment_text(f))),
                );
                archsem_function_free(function);
            }
            for identity in [
                "lua.runtime.closure.new",
                "lua.runtime.upvalue.get",
                "lua.runtime.call",
                "lua.runtime.return",
                "lua.runtime.vararg",
            ] {
                assert!(listing.contains(identity), "{identity}: {listing}");
            }
            if source.starts_with(b"\x1bLJ") {
                assert!(listing.contains("lua.runtime.table.duplicate"), "{listing}");
            }
            archsem_lua_module_free(module);
        }
    }
}

#[test]
fn lua_bitwise_coercion_and_luajit_routes_survive_c_api_cfg_export() {
    use architectura::lua::flua::{self, Code, Version};
    let mut puc = include_bytes!("../../architectura/tests/lua/fixtures/numbers54.luac").to_vec();
    let parsed = architectura::lua::LuaModule::parse(&puc).unwrap();
    let base = parsed.prototypes()[parsed.root_index()].code_offset() + 4;
    for (i, (code, fields)) in [(Code::Band, [0, 1, 2, 0]), (Code::Mmbin, [1, 2, 13, 0])]
        .into_iter()
        .enumerate()
    {
        let mut instruction = flua::decode_word(
            Version::Lua54,
            u32::from(code.op_code(Version::Lua54).unwrap().opcode),
            0,
        );
        for (field, value) in fields.into_iter().enumerate() {
            instruction.set_field(field as u32, value);
        }
        puc[base + 4 * i..base + 4 * i + 4]
            .copy_from_slice(&instruction.encode().unwrap().to_le_bytes());
    }
    for (bytes, expected) in [
        (
            puc.as_slice(),
            &["INTEGER_COERCE_GUARD", "COERCED_AND", "INT_AND"][..],
        ),
        (
            include_bytes!("../../architectura/tests/lua/fixtures/bitops-luajit.luac").as_slice(),
            &[
                "JIT_NOT", "JIT_AND", "JIT_OR", "JIT_XOR", "JIT_SHL", "JIT_SHR",
            ][..],
        ),
    ] {
        let mut module = ptr::null_mut();
        let mut error = ptr::null_mut();
        assert_eq!(
            unsafe {
                archsem_lua_module_open(bytes.as_ptr(), bytes.len(), &mut module, &mut error)
            },
            abi::STATUS_OK,
            "{}",
            message(error)
        );
        let mut rows = Vec::new();
        for index in 0..unsafe { archsem_lua_function_count(module) } {
            let mut function = ptr::null_mut();
            assert_eq!(
                unsafe { archsem_lift_lua_function(module, index, 0, &mut function, &mut error) },
                abi::STATUS_OK,
                "{}",
                message(error)
            );
            assert_eq!(unsafe { archsem_function_is_complete(function) }, 1);
            rows.extend(
                blocks(function)
                    .iter()
                    .flat_map(fragments)
                    .map(|f| text(unsafe { (*archsem_fragment_get_info(f)).semantic_row })),
            );
            for fragment in blocks(function).iter().flat_map(fragments) {
                let row = text(unsafe { (*archsem_fragment_get_info(fragment)).semantic_row });
                if row.starts_with("JIT_") {
                    let mut count = 0;
                    let nodes = unsafe { archsem_fragment_nodes(fragment, &mut count) };
                    let mut status_adds = 0;
                    for n in 0..count {
                        let node = unsafe { &*nodes.add(n) };
                        if node.kind == abi::NODE_FP_BINOP_STATUS {
                            let fp =
                                unsafe { archsem_fragment_node_fp(fragment, n).as_ref() }.unwrap();
                            assert_eq!(fp.kind, abi::FP_BINARY);
                            assert_eq!(fp.op, abi::FPOP_ADD);
                            assert_eq!(fp.round, abi::ROUND_NEAREST_EVEN);
                            assert_eq!(fp.bits, 64);
                            assert_eq!(fp.result_bits, 64);
                            assert_ne!(fp.status, abi::NO_VALUE);
                            assert_eq!(node.output_count, 2);
                            status_adds += 1;
                        }
                    }
                    assert_eq!(status_adds, if row == "JIT_NOT" { 1 } else { 2 }, "{row}");
                }
            }
            unsafe {
                archsem_function_free(function);
            }
        }
        for expected in expected {
            assert!(
                rows.iter().any(|row| row == expected),
                "missing {expected}: {rows:?}"
            );
        }
        unsafe {
            archsem_lua_module_free(module);
        }
    }
}

#[test]
fn lua_loop_semantics_are_exported_for_real_compiler_chunks() {
    for (bytes, expected) in [
        (
            include_bytes!("../../architectura/tests/lua/fixtures/common51.luac").as_slice(),
            &[
                "LOOP_LEGACY_PREP",
                "LOOP_FLOAT_STEP",
                "FRAME_ITERATOR_LEGACY",
            ][..],
        ),
        (
            include_bytes!("../../architectura/tests/lua/fixtures/common52.luac").as_slice(),
            &[
                "LOOP_LEGACY_PREP",
                "LOOP_FLOAT_STEP",
                "LOOP_ITERATOR_CHECK",
                "FRAME_ITERATOR",
            ][..],
        ),
        (
            include_bytes!("../../architectura/tests/lua/fixtures/common53.luac").as_slice(),
            &[
                "LOOP_INT_PREP53",
                "LOOP_INT_STEP53",
                "LOOP_ITERATOR_CHECK",
                "FRAME_ITERATOR",
            ][..],
        ),
        (
            include_bytes!("../../architectura/tests/lua/fixtures/common54.luac").as_slice(),
            &[
                "LOOP_INT_PREP54",
                "LOOP_INT_STEP54",
                "LOOP_ITERATOR_CHECK",
                "FRAME_ITERATOR54",
            ][..],
        ),
        (
            include_bytes!("../../architectura/tests/lua/fixtures/common-luajit.luac").as_slice(),
            &["LOOP_JIT_PREP", "LOOP_JIT_STEP", "LOOP_ITERATOR_CHECK"][..],
        ),
    ] {
        let mut module = ptr::null_mut();
        let mut error = ptr::null_mut();
        assert_eq!(
            unsafe {
                archsem_lua_module_open(bytes.as_ptr(), bytes.len(), &mut module, &mut error)
            },
            abi::STATUS_OK,
            "{}",
            message(error)
        );
        let mut rows = Vec::new();
        let mut coercions = 0;
        let mut temporary_reads = 0;
        let mut temporary_writes = 0;
        let mut typed_fp = 0;
        for index in 0..unsafe { archsem_lua_function_count(module) } {
            let mut function = ptr::null_mut();
            assert_eq!(
                unsafe { archsem_lift_lua_function(module, index, 0, &mut function, &mut error) },
                abi::STATUS_OK,
                "{}",
                message(error)
            );
            assert_eq!(unsafe { archsem_function_is_complete(function) }, 1);
            rows.extend(
                blocks(function)
                    .iter()
                    .flat_map(fragments)
                    .map(|f| text(unsafe { (*archsem_fragment_get_info(f)).semantic_row })),
            );
            for fragment in blocks(function).iter().flat_map(fragments) {
                unsafe {
                    let mut count = 0;
                    let nodes = archsem_fragment_nodes(fragment, &mut count);
                    for n in 0..count {
                        let node = &*nodes.add(n);
                        if matches!(node.kind, abi::NODE_FP_UNARY | abi::NODE_FP_COMPARE) {
                            let fp = archsem_fragment_node_fp(fragment, n).as_ref().unwrap();
                            assert_eq!(fp.bits, 64);
                            assert_eq!(fp.status, abi::NO_VALUE);
                            if node.kind == abi::NODE_FP_COMPARE {
                                assert_eq!(fp.kind, abi::FP_COMPARE);
                                assert_eq!(fp.result_bits, 1);
                            } else {
                                assert!(matches!(
                                    fp.kind,
                                    abi::FP_UNARY | abi::FP_FROM_INTEGER | abi::FP_TO_INTEGER
                                ));
                                assert_eq!(fp.result_bits, 64);
                                if fp.kind != abi::FP_UNARY {
                                    assert_eq!(fp.is_signed, 1);
                                }
                            }
                            typed_fp += 1;
                        }
                        if matches!(node.kind, abi::NODE_READ_REG | abi::NODE_WRITE_REG)
                            && node.reg.cid == 2
                            && node.reg.bank == 7
                            && node.reg.role == abi::REGISTER_ROLE_SYSTEM
                        {
                            assert_eq!(node.reg.bits, 64);
                            assert_eq!(text(node.reg.name), "loop_limit");
                            temporary_reads += usize::from(node.kind == abi::NODE_READ_REG);
                            temporary_writes += usize::from(node.kind == abi::NODE_WRITE_REG);
                        }
                        if let Some(intrinsic) =
                            archsem_fragment_node_intrinsic(fragment, n).as_ref()
                            && text(intrinsic.name) == "lua.runtime.loop.coerce"
                        {
                            assert_eq!(intrinsic.revision, 0);
                            assert_eq!((*nodes.add(n)).input_count, 1);
                            assert_eq!((*nodes.add(n)).output_count, 1);
                            coercions += 1;
                        }
                    }
                }
            }
            unsafe {
                archsem_function_free(function);
            }
        }
        assert!(coercions > 0);
        assert!(typed_fp > 0);
        if rows
            .iter()
            .any(|r| r == "LOOP_INT_LIMIT_PREP53" || r == "LOOP_INT_LIMIT_PREP54")
        {
            assert!(temporary_reads > 0 && temporary_writes > 0);
            assert!(rows.iter().any(|r| r == "LOOP_LIMIT_CONVERT"));
        }
        assert!(rows.iter().any(|row| row == "LOOP_COERCE_PREP"));
        for expected in expected {
            assert!(rows.iter().any(|row| row == expected), "missing {expected}");
        }
        unsafe {
            archsem_lua_module_free(module);
        }
    }
}

#[test]
fn lua_iterator_calls_export_the_luajit_fr2_row_and_call_contract() {
    use architectura::lua::flua::Code;
    let bytes = include_bytes!("../../architectura/tests/lua/fixtures/common-luajit.luac");
    let parsed = architectura::lua::LuaModule::parse(bytes).unwrap();
    assert!(parsed
        .prototypes()
        .iter()
        .any(|p| { p.instructions().iter().any(|i| i.code() == Code::LjItern) }));
    let mut module = ptr::null_mut();
    let mut error = ptr::null_mut();
    unsafe {
        assert_eq!(
            archsem_lua_module_open(bytes.as_ptr(), bytes.len(), &mut module, &mut error),
            abi::STATUS_OK,
            "{}",
            message(error)
        );
        let mut found = false;
        for index in 0..archsem_lua_function_count(module) {
            let mut function = ptr::null_mut();
            assert_eq!(
                archsem_lift_lua_function(module, index, 0, &mut function, &mut error),
                abi::STATUS_OK,
                "{}",
                message(error)
            );
            for fragment in blocks(function).iter().flat_map(fragments) {
                if text((*archsem_fragment_get_info(fragment)).semantic_row)
                    == "FRAME_ITERATOR_JIT_FR2"
                {
                    assert!(text(archsem_fragment_text(fragment)).contains("lua.runtime.call"));
                    found = true;
                }
            }
            archsem_function_free(function);
        }
        assert!(found);
        archsem_lua_module_free(module);
    }
}

#[test]
fn lua_c_api_rejects_patched_jfori_without_a_partial_function() {
    use architectura::lua::flua::Code;
    for source in [
        include_bytes!("../../architectura/tests/lua/fixtures/common-luajit.luac").as_slice(),
        include_bytes!("../../architectura/tests/lua/fixtures/bitops-luajit.luac").as_slice(),
    ] {
        let parsed = architectura::lua::LuaModule::parse(source).unwrap();
        let version = parsed.header().version;
        let root = parsed.root_index();
        let mut bytes = source.to_vec();
        let at = parsed.prototypes()[root].code_offset();
        bytes[at] = Code::LjJfori.op_code(version).unwrap().opcode;
        let mut module = ptr::null_mut();
        let mut function = ptr::null_mut();
        let mut error = ptr::null_mut();
        unsafe {
            assert_eq!(
                archsem_lua_module_open(bytes.as_ptr(), bytes.len(), &mut module, &mut error),
                abi::STATUS_OK,
                "{}",
                message(error)
            );
            assert_eq!(
                archsem_lift_lua_function(module, root as u32, 0, &mut function, &mut error),
                abi::STATUS_DECODE_FAILED
            );
            assert!(function.is_null());
            assert!(message(error).contains("patched JIT trace bytecode"));
            archsem_lua_module_free(module);
        }
    }
}

#[test]
fn lua_c_api_rejects_unpaired_numeric_loop_without_a_partial_function() {
    use architectura::lua::flua::{self, Code, Version};
    use architectura_core::InsnView;
    for source in [
        include_bytes!("../../architectura/tests/lua/fixtures/common51.luac").as_slice(),
        include_bytes!("../../architectura/tests/lua/fixtures/common52.luac").as_slice(),
        include_bytes!("../../architectura/tests/lua/fixtures/common53.luac").as_slice(),
        include_bytes!("../../architectura/tests/lua/fixtures/common54.luac").as_slice(),
    ] {
        let parsed = architectura::lua::LuaModule::parse(source).unwrap();
        let (index, word_index) = parsed
            .prototypes()
            .iter()
            .enumerate()
            .find_map(|(index, prototype)| {
                prototype
                    .instructions()
                    .iter()
                    .position(|i| i.code() == Code::Forprep)
                    .map(|word_index| (index, word_index))
            })
            .unwrap();
        let prototype = &parsed.prototypes()[index];
        let function = parsed.decode_function(index).unwrap();
        let prep_address = (prototype.code_offset() + word_index * 4) as u64;
        let skip = function
            .original_instructions()
            .find(|i| i.address() == prep_address)
            .unwrap()
            .branch_target()
            .unwrap();
        let step_address = if parsed.header().version == Version::Lua54 {
            skip - 4
        } else {
            skip
        };
        let replacement = flua::decode_word(
            parsed.header().version,
            u32::from(Code::Move.op_code(parsed.header().version).unwrap().opcode),
            0,
        )
        .encode()
        .unwrap();
        let mut bytes = source.to_vec();
        let at = step_address as usize;
        bytes[at..at + 4].copy_from_slice(&replacement.to_le_bytes());
        let mut module = ptr::null_mut();
        let mut function = ptr::null_mut();
        let mut error = ptr::null_mut();
        unsafe {
            assert_eq!(
                archsem_lua_module_open(bytes.as_ptr(), bytes.len(), &mut module, &mut error),
                abi::STATUS_OK,
                "{}",
                message(error)
            );
            assert_eq!(
                archsem_lift_lua_function(module, index as u32, 0, &mut function, &mut error),
                abi::STATUS_DECODE_FAILED
            );
            assert!(function.is_null());
            let detail = message(error);
            assert!(
                detail.contains("numeric loop"),
                "{:?}: {}",
                parsed.header().version,
                detail
            );
            archsem_lua_module_free(module);
        }
    }
}

#[test]
fn lua_c_api_rejects_iterator_preparation_with_a_wrong_backedge() {
    use architectura::lua::flua::{self, Code, Version};
    use architectura_core::InsnView;
    let source = include_bytes!("../../architectura/tests/lua/fixtures/common54.luac");
    let parsed = architectura::lua::LuaModule::parse(source).unwrap();
    let (index, word_index) = parsed
        .prototypes()
        .iter()
        .enumerate()
        .find_map(|(index, prototype)| {
            prototype
                .instructions()
                .iter()
                .position(|i| i.code() == Code::Tforprep)
                .map(|word_index| (index, word_index))
        })
        .unwrap();
    let prototype = &parsed.prototypes()[index];
    let function = parsed.decode_function(index).unwrap();
    let prep_address = (prototype.code_offset() + word_index * 4) as u64;
    let call_address = function
        .original_instructions()
        .find(|i| i.address() == prep_address)
        .unwrap()
        .branch_target()
        .unwrap();
    let step_address = call_address + 4;
    let mut bytes = source.to_vec();
    let at = step_address as usize;
    let original = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    let mut step = flua::decode_word(Version::Lua54, original, 0);
    assert_eq!(step.code(), Code::Tforloop);
    assert!(step.set_field(1, 0));
    bytes[at..at + 4].copy_from_slice(&step.encode().unwrap().to_le_bytes());
    let mut module = ptr::null_mut();
    let mut function = ptr::null_mut();
    let mut error = ptr::null_mut();
    unsafe {
        assert_eq!(
            archsem_lua_module_open(bytes.as_ptr(), bytes.len(), &mut module, &mut error),
            abi::STATUS_OK,
            "{}",
            message(error)
        );
        assert_eq!(
            archsem_lift_lua_function(module, index as u32, 0, &mut function, &mut error),
            abi::STATUS_DECODE_FAILED
        );
        assert!(function.is_null());
        assert!(message(error).contains("iterator preparation"));
        archsem_lua_module_free(module);
    }
}

#[test]
fn lua_c_api_tracks_physical_top_through_an_intervening_move() {
    use architectura::lua::flua::{self, Code, Version};
    let source = include_bytes!("../../architectura/tests/lua/fixtures/common54.luac");
    let parsed = architectura::lua::LuaModule::parse(source).unwrap();
    let index = parsed.root_index();
    let prototype = &parsed.prototypes()[index];
    assert!(prototype.is_vararg);
    assert!(prototype.instructions().len() >= 4);
    let word = |code: Code, fields: &[i64]| {
        let mut raw = flua::decode_word(
            Version::Lua54,
            u32::from(code.op_code(Version::Lua54).unwrap().opcode),
            0,
        );
        for (i, &field) in fields.iter().enumerate() {
            assert!(raw.set_field(i as u32, field));
        }
        raw.encode().unwrap()
    };
    let finish = word(
        Code::Return,
        &[0, 1, i64::from(prototype.num_params) + 1, 0],
    );
    let mut bytes = source.to_vec();
    for i in 1..prototype.instructions().len() {
        let at = prototype.code_offset() + i * 4;
        bytes[at..at + 4].copy_from_slice(&finish.to_le_bytes());
    }
    let call = word(Code::Call, &[0, 1, 2, 0]);
    let move_word = word(Code::Move, &[0, 0]);
    let open_return = word(
        Code::Return,
        &[1, 0, i64::from(prototype.num_params) + 1, 0],
    );
    for (offset, encoded) in [call, open_return].into_iter().enumerate() {
        let at = prototype.code_offset() + (offset + 1) * 4;
        bytes[at..at + 4].copy_from_slice(&encoded.to_le_bytes());
    }
    let mut module = ptr::null_mut();
    let mut function = ptr::null_mut();
    let mut error = ptr::null_mut();
    unsafe {
        assert_eq!(
            archsem_lua_module_open(bytes.as_ptr(), bytes.len(), &mut module, &mut error),
            abi::STATUS_OK,
            "{}",
            message(error)
        );
        assert_eq!(
            archsem_lift_lua_function(module, index as u32, 0, &mut function, &mut error),
            abi::STATUS_OK,
            "{}",
            message(error)
        );
        archsem_function_free(function);
        archsem_lua_module_free(module);
    }
    for (offset, encoded) in [call, move_word, open_return].into_iter().enumerate() {
        let at = prototype.code_offset() + (offset + 1) * 4;
        bytes[at..at + 4].copy_from_slice(&encoded.to_le_bytes());
    }
    let mut module = ptr::null_mut();
    let mut function = ptr::null_mut();
    let mut error = ptr::null_mut();
    unsafe {
        assert_eq!(
            archsem_lua_module_open(bytes.as_ptr(), bytes.len(), &mut module, &mut error),
            abi::STATUS_OK,
            "{}",
            message(error)
        );
        assert_eq!(
            archsem_lift_lua_function(module, index as u32, 0, &mut function, &mut error),
            abi::STATUS_OK,
            "{}",
            message(error)
        );
        archsem_function_free(function);
        archsem_lua_module_free(module);
    }
    let no_results = word(Code::Call, &[0, 1, 1, 0]);
    let at = prototype.code_offset() + 4;
    bytes[at..at + 4].copy_from_slice(&no_results.to_le_bytes());
    let mut module = ptr::null_mut();
    let mut function = ptr::null_mut();
    let mut error = ptr::null_mut();
    unsafe {
        assert_eq!(
            archsem_lua_module_open(bytes.as_ptr(), bytes.len(), &mut module, &mut error),
            abi::STATUS_OK,
            "{}",
            message(error)
        );
        assert_eq!(
            archsem_lift_lua_function(module, index as u32, 0, &mut function, &mut error),
            abi::STATUS_DECODE_FAILED
        );
        assert!(function.is_null());
        assert!(message(error).contains("known Lua 5.4 stack top"));
        archsem_lua_module_free(module);
    }
}

#[test]
fn lua_c_api_accepts_legacy_open_return_after_dynamic_result_call() {
    use architectura::lua::flua::{self, Code, Version};
    let source = include_bytes!("../../architectura/tests/lua/fixtures/common53.luac");
    let parsed = architectura::lua::LuaModule::parse(source).unwrap();
    let index = parsed.root_index();
    let prototype = &parsed.prototypes()[index];
    assert!(prototype.max_stack_size >= 2);
    assert!(prototype.instructions().len() >= 2);
    let word = |code: Code, fields: &[i64]| {
        let mut raw = flua::decode_word(
            Version::Lua53,
            u32::from(code.op_code(Version::Lua53).unwrap().opcode),
            0,
        );
        for (i, &field) in fields.iter().enumerate() {
            assert!(raw.set_field(i as u32, field));
        }
        raw.encode().unwrap()
    };
    let mut bytes = source.to_vec();
    let empty_return = word(Code::Return, &[0, 1, 0]);
    for i in 0..prototype.instructions().len() {
        let at = prototype.code_offset() + i * 4;
        bytes[at..at + 4].copy_from_slice(&empty_return.to_le_bytes());
    }
    for (i, encoded) in [word(Code::Call, &[0, 1, 0]), word(Code::Return, &[1, 0, 0])]
        .into_iter()
        .enumerate()
    {
        let at = prototype.code_offset() + i * 4;
        bytes[at..at + 4].copy_from_slice(&encoded.to_le_bytes());
    }
    let mut module = ptr::null_mut();
    let mut function = ptr::null_mut();
    let mut error = ptr::null_mut();
    unsafe {
        assert_eq!(
            archsem_lua_module_open(bytes.as_ptr(), bytes.len(), &mut module, &mut error),
            abi::STATUS_OK,
            "{}",
            message(error)
        );
        assert_eq!(
            archsem_lift_lua_function(module, index as u32, 0, &mut function, &mut error),
            abi::STATUS_OK,
            "{}",
            message(error)
        );
        assert!(!function.is_null());
        archsem_function_free(function);
        archsem_lua_module_free(module);
    }
}

#[test]
fn lua_c_api_rejects_iterator_step_without_its_call() {
    use architectura::lua::flua::{self, Code};
    let source = include_bytes!("../../architectura/tests/lua/fixtures/common53.luac");
    let parsed = architectura::lua::LuaModule::parse(source).unwrap();
    let (index, word_index) = parsed
        .prototypes()
        .iter()
        .enumerate()
        .find_map(|(index, prototype)| {
            prototype
                .instructions()
                .iter()
                .position(|i| i.code() == Code::Tforcall)
                .map(|word_index| (index, word_index))
        })
        .unwrap();
    let replacement = flua::decode_word(
        parsed.header().version,
        u32::from(Code::Move.op_code(parsed.header().version).unwrap().opcode),
        0,
    )
    .encode()
    .unwrap();
    let at = parsed.prototypes()[index].code_offset() + word_index * 4;
    let mut bytes = source.to_vec();
    bytes[at..at + 4].copy_from_slice(&replacement.to_le_bytes());
    let mut module = ptr::null_mut();
    let mut function = ptr::null_mut();
    let mut error = ptr::null_mut();
    unsafe {
        assert_eq!(
            archsem_lua_module_open(bytes.as_ptr(), bytes.len(), &mut module, &mut error),
            abi::STATUS_OK,
            "{}",
            message(error)
        );
        assert_eq!(
            archsem_lift_lua_function(module, index as u32, 0, &mut function, &mut error),
            abi::STATUS_DECODE_FAILED
        );
        assert!(function.is_null());
        assert!(message(error).contains("iterator step has an incompatible call"));
        archsem_lua_module_free(module);
    }
}

#[test]
fn lua_c_api_rejects_unpaired_luajit_numeric_loop() {
    use architectura::lua::flua::{self, Code};
    use architectura_core::InsnView;
    let source = include_bytes!("../../architectura/tests/lua/fixtures/common-luajit.luac");
    let parsed = architectura::lua::LuaModule::parse(source).unwrap();
    let (index, word_index) = parsed
        .prototypes()
        .iter()
        .enumerate()
        .find_map(|(index, prototype)| {
            prototype
                .instructions()
                .iter()
                .position(|i| i.code() == Code::LjFori)
                .map(|word_index| (index, word_index))
        })
        .unwrap();
    let prototype = &parsed.prototypes()[index];
    let function = parsed.decode_function(index).unwrap();
    let prep_address = (prototype.code_offset() + word_index * 4) as u64;
    let step_address = function
        .original_instructions()
        .find(|i| i.address() == prep_address)
        .unwrap()
        .branch_target()
        .unwrap()
        - 4;
    let replacement = flua::decode_word(
        parsed.header().version,
        u32::from(Code::LjMov.op_code(parsed.header().version).unwrap().opcode),
        0,
    )
    .encode()
    .unwrap();
    let mut bytes = source.to_vec();
    let at = step_address as usize;
    bytes[at..at + 4].copy_from_slice(&replacement.to_le_bytes());
    let mut module = ptr::null_mut();
    let mut function = ptr::null_mut();
    let mut error = ptr::null_mut();
    unsafe {
        assert_eq!(
            archsem_lua_module_open(bytes.as_ptr(), bytes.len(), &mut module, &mut error),
            abi::STATUS_OK,
            "{}",
            message(error)
        );
        assert_eq!(
            archsem_lift_lua_function(module, index as u32, 0, &mut function, &mut error),
            abi::STATUS_DECODE_FAILED
        );
        assert!(function.is_null());
        assert!(message(error).contains("numeric loop"));
        archsem_lua_module_free(module);
    }
}

#[test]
fn lua_c_api_rejects_broken_luajit_specialized_iterator() {
    use architectura::lua::flua::Code;
    use architectura_core::InsnView;
    let source = include_bytes!("../../architectura/tests/lua/fixtures/common-luajit.luac");
    let parsed = architectura::lua::LuaModule::parse(source).unwrap();
    let (index, word_index) = parsed
        .prototypes()
        .iter()
        .enumerate()
        .find_map(|(index, prototype)| {
            prototype
                .instructions()
                .iter()
                .position(|i| i.code() == Code::LjIsnext)
                .map(|word_index| (index, word_index))
        })
        .unwrap();
    let prototype = &parsed.prototypes()[index];
    let function = parsed.decode_function(index).unwrap();
    let prep_address = (prototype.code_offset() + word_index * 4) as u64;
    let call_address = function
        .original_instructions()
        .find(|i| i.address() == prep_address)
        .unwrap()
        .branch_target()
        .unwrap();
    let at = call_address as usize;
    let mut bytes = source.to_vec();
    let old = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    let opcode = u32::from(
        Code::LjIterc
            .op_code(parsed.header().version)
            .unwrap()
            .opcode,
    );
    bytes[at..at + 4].copy_from_slice(&(old & !255 | opcode).to_le_bytes());
    let mut module = ptr::null_mut();
    let mut function = ptr::null_mut();
    let mut error = ptr::null_mut();
    unsafe {
        assert_eq!(
            archsem_lua_module_open(bytes.as_ptr(), bytes.len(), &mut module, &mut error),
            abi::STATUS_OK,
            "{}",
            message(error)
        );
        assert_eq!(
            archsem_lift_lua_function(module, index as u32, 0, &mut function, &mut error),
            abi::STATUS_DECODE_FAILED
        );
        assert!(function.is_null());
        assert!(message(error).contains("iterator"));
        archsem_lua_module_free(module);
    }
}

#[test]
fn lua_c_api_rejects_specialized_iterator_without_isnext() {
    use architectura::lua::flua::Code;
    let source = include_bytes!("../../architectura/tests/lua/fixtures/common-luajit.luac");
    let parsed = architectura::lua::LuaModule::parse(source).unwrap();
    let (index, word_index) = parsed
        .prototypes()
        .iter()
        .enumerate()
        .find_map(|(index, prototype)| {
            prototype
                .instructions()
                .iter()
                .position(|i| i.code() == Code::LjIsnext)
                .map(|word_index| (index, word_index))
        })
        .unwrap();
    let at = parsed.prototypes()[index].code_offset() + word_index * 4;
    let mut bytes = source.to_vec();
    let original = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    let jump = u32::from(Code::LjJmp.op_code(parsed.header().version).unwrap().opcode);
    bytes[at..at + 4].copy_from_slice(&(original & !255 | jump).to_le_bytes());
    let mut module = ptr::null_mut();
    let mut function = ptr::null_mut();
    let mut error = ptr::null_mut();
    unsafe {
        assert_eq!(
            archsem_lua_module_open(bytes.as_ptr(), bytes.len(), &mut module, &mut error),
            abi::STATUS_OK,
            "{}",
            message(error)
        );
        assert_eq!(
            archsem_lift_lua_function(module, index as u32, 0, &mut function, &mut error),
            abi::STATUS_DECODE_FAILED
        );
        assert!(function.is_null());
        assert!(message(error).contains("incompatible preparation"));
        archsem_lua_module_free(module);
    }
}

fn blocks<'a>(function: *const FunctionView) -> &'a [abi::Block] {
    let mut count = 0;
    let blocks = unsafe { archsem_function_blocks(function, &mut count) };
    if count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(blocks, count) }
    }
}

fn fragments<'a>(block: &abi::Block) -> Vec<&'a FragmentView> {
    (0..block.fragment_count as usize)
        .map(|i| unsafe { &**block.fragments.add(i) })
        .collect()
}

fn text(pointer: *const std::ffi::c_char) -> String {
    unsafe { CStr::from_ptr(pointer) }
        .to_string_lossy()
        .into_owned()
}

fn message(error: *mut Error) -> String {
    if error.is_null() {
        return String::new();
    }
    let message = text(unsafe { archsem_error_message(error) });
    unsafe { archsem_error_free(error) };
    message
}

#[test]
fn evm_bytecode_lifts_to_a_cfg_with_resolved_jumps() {
    let code = [
        0x60, 0x04, // PUSH1 4
        0x56, // JUMP
        0x00, // STOP (dead)
        0x5b, // JUMPDEST
        0x60, 0x01, // PUSH1 1
        0x60, 0x02, // PUSH1 2
        0x01, // ADD
        0x00, // STOP
    ];
    let mut function = ptr::null_mut();
    let mut error = ptr::null_mut();
    let status = unsafe {
        archsem_lift_evm(
            code.as_ptr(),
            code.len(),
            abi::EVM_FORK_OSAKA,
            0,
            &mut function,
            &mut error,
        )
    };
    assert_eq!(status, abi::STATUS_OK, "{}", message(error));
    assert_eq!(unsafe { archsem_function_is_complete(function) }, 1);
    let blocks = blocks(function);
    let starts: Vec<_> = blocks.iter().map(|b| b.start_address).collect();
    assert!(starts.contains(&4), "the JUMPDEST is reached: {starts:?}");
    assert!(!starts.contains(&3), "the dead STOP is not: {starts:?}");

    let mnemonics: Vec<String> = blocks
        .iter()
        .flat_map(fragments)
        .map(|fragment| text(unsafe { (*archsem_fragment_get_info(fragment)).mnemonic }))
        .collect();
    assert!(mnemonics.iter().any(|m| m == "ADD"), "{mnemonics:?}");
    // The stack pointer has a name.
    let listing: String = blocks
        .iter()
        .flat_map(fragments)
        .map(|fragment| text(unsafe { archsem_fragment_text(fragment) }))
        .collect();
    assert!(listing.contains("read sp"), "{listing}");
    unsafe { archsem_function_free(function) };

    let mut error = ptr::null_mut();
    let status =
        unsafe { archsem_lift_evm(code.as_ptr(), code.len(), 99, 0, &mut function, &mut error) };
    assert_eq!(status, abi::STATUS_INVALID_ARGUMENT);
    message(error);
    let status = unsafe {
        archsem_lift_evm(
            ptr::null(),
            0,
            abi::EVM_FORK_OSAKA,
            0,
            &mut function,
            ptr::null_mut(),
        )
    };
    assert_eq!(status, abi::STATUS_DECODE_FAILED, "empty code");
}

#[test]
fn cil_methods_are_listed_and_lift_with_their_handlers() {
    let image = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../architectura/tests/cil/fixtures/Features.dll"
    ))
    .unwrap();
    let mut module = ptr::null_mut();
    let mut error = ptr::null_mut();
    let status =
        unsafe { archsem_cil_module_open(image.as_ptr(), image.len(), &mut module, &mut error) };
    assert_eq!(status, abi::STATUS_OK, "{}", message(error));
    let count = unsafe { archsem_cil_method_count(module) };
    assert!(count > 10);
    assert!(unsafe { archsem_cil_method_name(module, 0) }.is_null());
    assert!(unsafe { archsem_cil_method_name(module, count + 1) }.is_null());

    let name = CString::new("NestedFinally").unwrap();
    let id = unsafe { archsem_cil_find_method(module, name.as_ptr()) };
    assert_ne!(id, 0);
    assert_eq!(
        text(unsafe { archsem_cil_method_name(module, id) }),
        "NestedFinally"
    );

    let mut function = ptr::null_mut();
    let mut error = ptr::null_mut();
    let status = unsafe { archsem_lift_cil_method(module, id, 0, 0, &mut function, &mut error) };
    assert_eq!(status, abi::STATUS_OK, "{}", message(error));
    let blocks = blocks(function);
    assert!(blocks.len() > 3);
    let edges: usize = blocks
        .iter()
        .map(|b| b.exceptional_edge_count as usize)
        .sum();
    assert!(edges > 0, "try/finally produces exceptional edges");
    let listing: String = blocks
        .iter()
        .flat_map(fragments)
        .map(|fragment| text(unsafe { archsem_fragment_text(fragment) }))
        .collect();
    assert!(
        listing.contains("stack") || listing.contains("loc"),
        "{listing}"
    );
    // Memory SSA carries a state onto the exceptional edges and across the
    // calls (which clobber memory).
    let mut ssa = ptr::null_mut();
    let status =
        unsafe { archsem_function_memory_ssa(function, ptr::null(), &mut ssa, &mut error) };
    assert_eq!(status, abi::STATUS_OK, "{}", message(error));
    let mut state_count = 0;
    let states = unsafe { archsem_memory_ssa_states(ssa, &mut state_count) };
    let states = unsafe { std::slice::from_raw_parts(states, state_count) };
    for point in [
        abi::MEMORY_AT_READ,
        abi::MEMORY_AT_EXCEPTIONAL_EXACT,
        abi::MEMORY_AT_CALL_INPUT,
        abi::MEMORY_AT_CALL_OUTPUT,
    ] {
        assert!(states.iter().any(|s| s.point == point), "no state {point}");
    }
    unsafe { archsem_memory_ssa_free(ssa) };
    unsafe { archsem_function_free(function) };

    let status =
        unsafe { archsem_lift_cil_method(module, count + 7, 0, 0, &mut function, ptr::null_mut()) };
    assert_eq!(status, abi::STATUS_INVALID_ARGUMENT);
    let status =
        unsafe { archsem_lift_cil_method(module, id, 48, 0, &mut function, ptr::null_mut()) };
    assert_eq!(status, abi::STATUS_INVALID_ARGUMENT);
    unsafe { archsem_cil_module_free(module) };

    let status =
        unsafe { archsem_cil_module_open([0u8; 16].as_ptr(), 16, &mut module, ptr::null_mut()) };
    assert_eq!(status, abi::STATUS_DECODE_FAILED);
}

/// `(module (import "env" "f" (func (param i32) (result i32)))
///          (func (param i32) (result i32)
///            local.get 0 if (result i32) i32.const 1 else i32.const 2 end))`
const WASM: &[u8] = &[
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic, version
    0x01, 0x06, 0x01, 0x60, 0x01, 0x7f, 0x01, 0x7f, // type: (i32) -> i32
    0x02, 0x09, 0x01, 0x03, b'e', b'n', b'v', 0x01, b'f', 0x00, 0x00, // import env.f
    0x03, 0x02, 0x01, 0x00, // one defined function of type 0
    0x0a, 0x0e, 0x01, 0x0c, 0x00, // code: one body, 12 bytes, no locals
    0x20, 0x00, 0x04, 0x7f, 0x41, 0x01, 0x05, 0x41, 0x02, 0x0b, 0x0b,
];

#[test]
fn wasm_functions_are_listed_and_lift_to_cfgs() {
    let mut module = ptr::null_mut();
    let mut error = ptr::null_mut();
    let status =
        unsafe { archsem_wasm_module_open(WASM.as_ptr(), WASM.len(), &mut module, &mut error) };
    assert_eq!(status, abi::STATUS_OK, "{}", message(error));
    assert_eq!(unsafe { archsem_wasm_function_count(module) }, 2);
    assert_eq!(unsafe { archsem_wasm_function_is_imported(module, 0) }, 1);
    assert_eq!(unsafe { archsem_wasm_function_is_imported(module, 1) }, 0);
    assert_eq!(text(unsafe { archsem_wasm_function_name(module, 1) }), "");
    assert!(unsafe { archsem_wasm_function_name(module, 2) }.is_null());

    let mut function = ptr::null_mut();
    let status =
        unsafe { archsem_lift_wasm_function(module, 0, 0, &mut function, ptr::null_mut()) };
    assert_eq!(status, abi::STATUS_INVALID_ARGUMENT, "imports have no body");

    let mut error = ptr::null_mut();
    let status = unsafe { archsem_lift_wasm_function(module, 1, 0, &mut function, &mut error) };
    assert_eq!(status, abi::STATUS_OK, "{}", message(error));
    assert_eq!(unsafe { archsem_function_is_complete(function) }, 1);
    let blocks = blocks(function);
    assert!(blocks.iter().any(|b| b.terminator.kind == abi::TERM_BRANCH));
    let listing: String = blocks
        .iter()
        .flat_map(fragments)
        .map(|fragment| text(unsafe { archsem_fragment_text(fragment) }))
        .collect();
    assert!(listing.contains("read local0"), "{listing}");
    let mnemonics: Vec<String> = blocks
        .iter()
        .flat_map(fragments)
        .map(|fragment| text(unsafe { (*archsem_fragment_get_info(fragment)).mnemonic }))
        .collect();
    assert!(
        mnemonics.iter().any(|m| m.contains("CONST")),
        "{mnemonics:?}"
    );
    let key = abi::InstanceKey {
        struct_size: std::mem::size_of::<abi::InstanceKey>() as u32,
        specification_revision: 2,
        specification: c"wasm-core".as_ptr(),
        code_epoch: ptr::null(),
        code_epoch_len: 0,
    };
    let mut out = [0u8; 32];
    let status = unsafe {
        archsem_function_instance_fingerprint(function, &key, out.as_mut_ptr(), &mut error)
    };
    // The frontend records instruction origins, so lifts have instance keys.
    assert_eq!(status, abi::STATUS_OK, "{}", message(error));
    unsafe {
        archsem_function_free(function);
        archsem_wasm_module_free(module);
    }

    let status =
        unsafe { archsem_wasm_module_open([0u8; 8].as_ptr(), 8, &mut module, ptr::null_mut()) };
    assert_eq!(status, abi::STATUS_DECODE_FAILED);
}
