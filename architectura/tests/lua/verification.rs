use architectura::lua::{
    flua::{self, Code, Endianness, Version},
    LuaConstant, LuaDecodeError, LuaFunction, LuaModule,
};

#[path = "support/debug_verification.rs"]
mod debug_tests;
#[path = "support/encoding.rs"]
mod encoding;
#[path = "support/jit_debug_verification.rs"]
mod jit_debug_tests;
#[path = "support/table_chunk.rs"]
mod table_chunk;

fn word(version: Version, code: Code, fields: &[i64]) -> u32 {
    let mut raw = flua::decode_word(version, u32::from(code.op_code(version).unwrap().opcode), 0);
    for (i, &value) in fields.iter().enumerate() {
        assert!(
            raw.set_field(i as u32, value),
            "{version:?} {code:?} {i} {value}"
        );
    }
    raw.encode().unwrap()
}

fn ret(version: Version) -> u32 {
    if version.is_luajit() {
        word(version, Code::LjRet0, &[0, 1])
    } else {
        word(version, Code::Return, &[0, 1, 0])
    }
}

fn decode(version: Version, words: &[u32]) -> Result<LuaFunction, LuaDecodeError> {
    let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    LuaFunction::decode_at(version, Endianness::Little, 0x1000, &bytes)
}

fn patched(bytes: &[u8], words: &[u32]) -> Result<LuaFunction, LuaDecodeError> {
    let module = LuaModule::parse(bytes).unwrap();
    let version = module.header().version;
    let root = module.root_index();
    let p = &module.prototypes()[root];
    let end = if version.is_luajit() {
        ret(version)
    } else {
        word(
            version,
            Code::Return,
            &[
                0,
                1,
                if version == Version::Lua54 && p.is_vararg {
                    i64::from(p.num_params) + 1
                } else {
                    0
                },
            ],
        )
    };
    let mut data = bytes.to_vec();
    let start = usize::from(version == Version::Lua54 && p.is_vararg);
    assert!(words.len() <= p.instructions().len() - start);
    for i in start..p.instructions().len() {
        let w = words.get(i - start).copied().unwrap_or(end);
        let at = p.code_offset() + i * 4;
        data[at..at + 4].copy_from_slice(&w.to_le_bytes());
    }
    LuaModule::parse(&data).unwrap().decode_function(root)
}

fn patched_first(bytes: &[u8], first: u32) -> Result<LuaFunction, LuaDecodeError> {
    let module = LuaModule::parse(bytes).unwrap();
    let root = module.root_index();
    let mut data = bytes.to_vec();
    let at = module.prototypes()[root].code_offset();
    data[at..at + 4].copy_from_slice(&first.to_le_bytes());
    LuaModule::parse(&data).unwrap().decode_function(root)
}

fn jit_close_fixture(bitops: bool, fr2: bool) -> Vec<u8> {
    let source = include_bytes!("fixtures/common-luajit.luac");
    let module = LuaModule::parse(source).unwrap();
    let version = if bitops {
        Version::LuaJit21BitOps
    } else {
        Version::LuaJit21
    };
    let mut bytes = source.to_vec();
    bytes[4] = (bytes[4] & !0x18) | if bitops { 0x10 } else { 0 } | if fr2 { 8 } else { 0 };
    for prototype in module.prototypes() {
        for (index, instruction) in prototype.instructions().iter().enumerate() {
            let at = prototype.code_offset() + index * 4;
            let original = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
            let updated =
                original & !255 | u32::from(instruction.code().op_code(version).unwrap().opcode);
            bytes[at..at + 4].copy_from_slice(&updated.to_le_bytes());
        }
    }
    bytes
}

#[test]
fn luajit_local_captures_require_uclo_on_every_return_and_tail_path() {
    for bitops in [false, true] {
        for fr2 in [false, true] {
            let bytes = jit_close_fixture(bitops, fr2);
            let module = LuaModule::parse(&bytes).unwrap();
            let version = module.header().version;
            let root = module.root_index();
            let (constant, slot) = module
                .constants(root)
                .unwrap()
                .values
                .iter()
                .enumerate()
                .find_map(|(constant, value)| {
                    let LuaConstant::Prototype(child) = value else {
                        return None;
                    };
                    module.captures(*child).unwrap().iter().find_map(|capture| {
                        if let architectura::lua::CaptureSource::Local(slot) = capture.source {
                            Some((constant as i64, slot))
                        } else {
                            None
                        }
                    })
                })
                .unwrap();
            let create = word(version, Code::LjFnew, &[0, constant]);
            let close = word(version, Code::LjUclo, &[0, 0]);
            let exits = [
                (Code::LjRet0, vec![0, 1]),
                (Code::LjRet1, vec![0, 2]),
                (Code::LjRet, vec![0, 1]),
                (Code::LjRetm, vec![0, 0]),
                (Code::LjCallt, vec![0, 1]),
                (Code::LjCallmt, vec![0, 0]),
            ];
            for (code, fields) in exits {
                let leave = word(version, code, &fields);
                assert!(
                    matches!(
                        patched(&bytes, &[create, leave]),
                        Err(LuaDecodeError::Invalid { detail, .. })
                            if detail == "LuaJIT return or tail call can leave a local upvalue open"
                    ),
                    "{version:?} fr2={fr2} {code:?}"
                );
                assert!(
                    patched(&bytes, &[create, close, leave]).is_ok(),
                    "{version:?} fr2={fr2} {code:?}"
                );
            }

            // UCLO's threshold is inclusive, and its branch target is the
            // only successor; a separate path that skips it remains unsafe.
            assert!(patched(
                &bytes,
                &[
                    create,
                    word(version, Code::LjUclo, &[slot as i64 + 1, 0]),
                    ret(version)
                ]
            )
            .is_err());
            assert!(patched(
                &bytes,
                &[
                    create,
                    word(version, Code::LjUclo, &[slot as i64, 0]),
                    ret(version)
                ]
            )
            .is_ok());
            assert!(patched(
                &bytes,
                &[
                    create,
                    word(version, Code::LjJmp, &[0, 1]),
                    close,
                    ret(version)
                ]
            )
            .is_err());
            assert!(patched(
                &bytes,
                &[word(version, Code::LjJmp, &[0, 1]), create, ret(version)]
            )
            .is_ok());
            assert!(patched(
                &bytes,
                &[
                    create,
                    word(version, Code::LjIst, &[0, 0]),
                    word(version, Code::LjJmp, &[0, 1]),
                    close,
                    ret(version)
                ]
            )
            .is_err());
            let joined = patched(
                &bytes,
                &[
                    create,
                    word(version, Code::LjIst, &[0, 0]),
                    word(version, Code::LjJmp, &[0, 1]),
                    close,
                    close,
                    ret(version),
                ],
            );
            assert!(joined.is_ok(), "{joined:?}");
        }
    }
}

const PUC: &[&[u8]] = &[
    include_bytes!("fixtures/common51.luac"),
    include_bytes!("fixtures/common52.luac"),
    include_bytes!("fixtures/common53.luac"),
    include_bytes!("fixtures/common54.luac"),
];

#[test]
fn patched_luajit_jfori_requires_trace_state() {
    for (version, chunk) in [
        (
            Version::LuaJit21,
            &include_bytes!("fixtures/common-luajit.luac")[..],
        ),
        (
            Version::LuaJit21BitOps,
            &include_bytes!("fixtures/bitops-luajit.luac")[..],
        ),
    ] {
        let patched = word(version, Code::LjJfori, &[0, 0]);
        for result in [
            decode(version, &[patched, ret(version)]),
            patched_first(chunk, patched),
        ] {
            assert!(matches!(
                result,
                Err(LuaDecodeError::Invalid { detail, .. })
                    if detail == "patched JIT trace bytecode requires a JIT runtime model"
            ));
        }
    }
}

#[test]
fn luajit_interpreter_snapshots_restore_all_writer_patch_forms() {
    for version in [Version::LuaJit21, Version::LuaJit21BitOps] {
        let finish = ret(version);
        let numeric = [
            word(version, Code::LjFori, &[0, 2]),
            word(version, Code::LjMov, &[4, 3]),
            word(version, Code::LjForl, &[0, -2]),
            finish,
        ];
        let iterator = [
            word(version, Code::LjIterc, &[3, 2, 3]),
            word(version, Code::LjIterl, &[3, -1]),
            finish,
        ];
        let loop_words = [word(version, Code::LjLoop, &[0, 0]), finish];
        for endian in [Endianness::Little, Endianness::Big] {
            for (original, position, patched_code, fields, starts) in [
                (
                    &numeric[..],
                    0,
                    Code::LjJfori,
                    vec![0, 2],
                    vec![(7, numeric[2])],
                ),
                (&numeric[..], 2, Code::LjIforl, vec![0, -2], vec![]),
                (
                    &numeric[..],
                    2,
                    Code::LjJforl,
                    vec![0, 7],
                    vec![(7, numeric[2])],
                ),
                (&iterator[..], 1, Code::LjIiterl, vec![3, -1], vec![]),
                (
                    &iterator[..],
                    1,
                    Code::LjJiterl,
                    vec![3, 7],
                    vec![(7, iterator[1])],
                ),
                (&loop_words[..], 0, Code::LjIloop, vec![0, 0], vec![]),
                (
                    &loop_words[..],
                    0,
                    Code::LjJloop,
                    vec![0, 7],
                    vec![(7, loop_words[0])],
                ),
            ] {
                let mut patched = original.to_vec();
                patched[position] = word(version, patched_code, &fields);
                if patched_code == Code::LjJfori {
                    patched[2] = word(version, Code::LjJforl, &[0, 7]);
                } else if patched_code == Code::LjJforl {
                    patched[0] = word(version, Code::LjJfori, &[0, 2]);
                }
                let encode = |words: &[u32]| {
                    words
                        .iter()
                        .flat_map(|word| match endian {
                            Endianness::Little => word.to_le_bytes(),
                            Endianness::Big => word.to_be_bytes(),
                        })
                        .collect::<Vec<_>>()
                };
                let restored = LuaFunction::decode_at_restored(
                    version,
                    endian,
                    0x1000,
                    &encode(&patched),
                    &starts,
                )
                .unwrap();
                assert_eq!(restored.bytes(), encode(original));
                assert_eq!(
                    restored.instructions().len(),
                    decode(version, original).unwrap().instructions().len()
                );
            }
        }
    }
}

#[test]
fn luajit_numeric_trace_requires_both_patches_at_the_same_loop() {
    for version in [Version::LuaJit21, Version::LuaJit21BitOps] {
        for endianness in [Endianness::Little, Endianness::Big] {
            let original = [
                word(version, Code::LjFori, &[0, 2]),
                word(version, Code::LjMov, &[4, 3]),
                word(version, Code::LjForl, &[0, -2]),
                ret(version),
            ];
            let encode = |words: &[u32]| {
                words
                    .iter()
                    .flat_map(|word| match endianness {
                        Endianness::Little => word.to_le_bytes(),
                        Endianness::Big => word.to_be_bytes(),
                    })
                    .collect::<Vec<_>>()
            };
            for (prep, step, starts) in [
                (Code::LjJfori, Code::LjForl, false),
                (Code::LjFori, Code::LjJforl, true),
            ] {
                let mut captured = original;
                captured[0] = word(version, prep, &[0, 2]);
                captured[2] = word(version, step, &[0, if starts { 7 } else { -2 }]);
                let starts = if starts {
                    &[(7, original[2])][..]
                } else {
                    &[][..]
                };
                let error = LuaFunction::decode_at_restored(
                    version,
                    endianness,
                    0x1000,
                    &encode(&captured),
                    starts,
                )
                .unwrap_err();
                assert!(matches!(
                    error,
                    LuaDecodeError::Invalid {
                        detail: "LuaJIT numeric trace has an unpaired JFORI/JFORL patch",
                        ..
                    }
                ));
            }
            let mut captured = original;
            captured[0] = word(version, Code::LjJfori, &[0, 2]);
            captured[2] = word(version, Code::LjJforl, &[0, 7]);
            let restored = LuaFunction::decode_at_restored(
                version,
                endianness,
                0x1000,
                &encode(&captured),
                &[(7, original[2])],
            )
            .unwrap();
            assert_eq!(restored.bytes(), encode(&original));
        }
    }
}

#[test]
fn luajit_snapshot_restoration_requires_matching_trace_metadata() {
    let version = Version::LuaJit21;
    let patched = [word(version, Code::LjJloop, &[0, 7]), ret(version)];
    let bytes: Vec<_> = patched.iter().flat_map(|w| w.to_le_bytes()).collect();
    let missing = LuaFunction::decode_at_restored(version, Endianness::Little, 0x1000, &bytes, &[]);
    assert!(
        matches!(missing, Err(LuaDecodeError::Invalid { detail, .. }) if detail == "missing LuaJIT trace start word")
    );
    let wrong = LuaFunction::decode_at_restored(
        version,
        Endianness::Little,
        0x1000,
        &bytes,
        &[(7, word(version, Code::LjIterl, &[3, -1]))],
    );
    assert!(
        matches!(wrong, Err(LuaDecodeError::Invalid { detail, .. }) if detail == "LuaJIT trace start word has the wrong opcode")
    );
    let start = word(version, Code::LjLoop, &[0, 0]);
    let duplicate = LuaFunction::decode_at_restored(
        version,
        Endianness::Little,
        0x1000,
        &bytes,
        &[(7, start), (7, start)],
    );
    assert!(
        matches!(duplicate, Err(LuaDecodeError::Invalid { detail, .. }) if detail == "duplicate LuaJIT trace start ID")
    );
    let zero_id =
        LuaFunction::decode_at_restored(version, Endianness::Little, 0x1000, &bytes, &[(0, start)]);
    assert!(
        matches!(zero_id, Err(LuaDecodeError::Invalid { detail, .. }) if detail == "zero LuaJIT trace start ID")
    );
    assert!(LuaFunction::decode_at_restored(
        Version::Lua54,
        Endianness::Little,
        0x1000,
        &bytes,
        &[]
    )
    .is_err());
}

#[test]
fn luajit_trace_id_cannot_patch_two_body_starts() {
    for version in [Version::LuaJit21, Version::LuaJit21BitOps] {
        let patched = [
            word(version, Code::LjJloop, &[0, 7]),
            word(version, Code::LjJloop, &[0, 7]),
            ret(version),
        ];
        let bytes: Vec<_> = patched.iter().flat_map(|word| word.to_le_bytes()).collect();
        let original = word(version, Code::LjLoop, &[0, 0]);
        let error = LuaFunction::decode_at_restored(
            version,
            Endianness::Little,
            0x1000,
            &bytes,
            &[(7, original)],
        )
        .unwrap_err();
        assert!(matches!(
            error,
            LuaDecodeError::Invalid {
                detail: "LuaJIT trace ID patches multiple start instructions",
                ..
            }
        ));
    }
}

#[test]
fn luajit_trace_start_words_preserve_the_patched_register_base() {
    for version in [Version::LuaJit21, Version::LuaJit21BitOps] {
        for endianness in [Endianness::Little, Endianness::Big] {
            for (patched, saved) in [
                (Code::LjJforl, Code::LjForl),
                (Code::LjJiterl, Code::LjIterl),
                (Code::LjJloop, Code::LjLoop),
            ] {
                let words = [word(version, patched, &[3, 7]), ret(version)];
                let bytes: Vec<_> = words
                    .iter()
                    .flat_map(|word| match endianness {
                        Endianness::Little => word.to_le_bytes(),
                        Endianness::Big => word.to_be_bytes(),
                    })
                    .collect();
                for different in [2, 4] {
                    let error = LuaFunction::decode_at_restored(
                        version,
                        endianness,
                        0x1000,
                        &bytes,
                        &[(7, word(version, saved, &[different, 0]))],
                    )
                    .unwrap_err();
                    assert!(matches!(
                        error,
                        LuaDecodeError::Invalid {
                            detail: "LuaJIT trace start word has a different register base",
                            ..
                        }
                    ));
                }
            }
        }
    }
}

#[test]
fn luajit_jloop_restores_iterator_and_fixed_return_trace_starts() {
    for version in [Version::LuaJit21, Version::LuaJit21BitOps] {
        for endianness in [Endianness::Little, Endianness::Big] {
            let encode = |words: &[u32]| {
                words
                    .iter()
                    .flat_map(|word| match endianness {
                        Endianness::Little => word.to_le_bytes(),
                        Endianness::Big => word.to_be_bytes(),
                    })
                    .collect::<Vec<_>>()
            };
            let specialized = [
                word(version, Code::LjIsnext, &[3, 1]),
                word(version, Code::LjMov, &[5, 5]),
                word(version, Code::LjItern, &[3, 3, 3]),
                word(version, Code::LjIterl, &[3, -3]),
                ret(version),
            ];
            let mut patched = specialized;
            patched[2] = word(version, Code::LjJloop, &[8, 7]);
            let restored = LuaFunction::decode_at_restored(
                version,
                endianness,
                0x1000,
                &encode(&patched),
                &[(7, specialized[2])],
            )
            .unwrap();
            assert_eq!(restored.bytes(), encode(&specialized));

            for saved in [
                word(version, Code::LjRet, &[0, 1]),
                word(version, Code::LjRet0, &[0, 1]),
                word(version, Code::LjRet1, &[0, 2]),
            ] {
                let patched = [word(version, Code::LjJloop, &[8, 7])];
                let restored = LuaFunction::decode_at_restored(
                    version,
                    endianness,
                    0x1000,
                    &encode(&patched),
                    &[(7, saved)],
                )
                .unwrap();
                assert_eq!(restored.bytes(), encode(&[saved]));
            }
            let patched = [word(version, Code::LjJloop, &[8, 7])];
            let unsupported = LuaFunction::decode_at_restored(
                version,
                endianness,
                0x1000,
                &encode(&patched),
                &[(7, word(version, Code::LjRetm, &[0, 0]))],
            )
            .unwrap_err();
            assert!(matches!(
                unsupported,
                LuaDecodeError::Invalid {
                    detail: "LuaJIT trace start word has the wrong opcode",
                    ..
                }
            ));
        }
    }
}

#[test]
fn luajit_live_headers_match_prototype_frame_kind_and_saved_trace_word() {
    for bytes in [
        &include_bytes!("fixtures/common-luajit.luac")[..],
        &include_bytes!("fixtures/bitops-luajit.luac")[..],
    ] {
        let module = LuaModule::parse(bytes).unwrap();
        let version = module.header().version;
        for (index, prototype) in module.prototypes().iter().enumerate() {
            let frame = i64::from(prototype.max_stack_size);
            let (base, interpreted, traced, wrong_kind) = if prototype.is_vararg {
                (Code::LjFuncv, Code::LjIfuncv, Code::LjJfuncv, Code::LjFuncf)
            } else {
                (Code::LjFuncf, Code::LjIfuncf, Code::LjJfuncf, Code::LjFuncv)
            };
            let original = word(version, base, &[frame]);
            let interpreter = word(version, interpreted, &[frame]);
            let patched = word(version, traced, &[frame, 7]);
            for header in [original, interpreter] {
                assert!(module
                    .decode_function_restored_with_header(index, header, &[])
                    .is_ok());
            }
            let non_native = word(version, Code::LjNot, &[0, 0]);
            assert!(module
                .decode_function_restored_with_header(index, non_native, &[])
                .is_ok());
            assert!(module
                .decode_function_restored_with_header(index, patched, &[(7, original)])
                .is_ok());
            for (header, starts) in [
                (word(version, wrong_kind, &[frame]), &[][..]),
                (word(version, base, &[frame + 1]), &[][..]),
                (original | (1 << 16), &[][..]),
                (patched, &[][..]),
                (patched, &[(7, word(version, wrong_kind, &[frame]))][..]),
                (patched, &[(7, original), (7, original)][..]),
                (word(version, traced, &[frame, 0]), &[(0, original)][..]),
            ] {
                assert!(module
                    .decode_function_restored_with_header(index, header, starts)
                    .is_err());
            }
        }
    }
}

#[test]
fn restored_module_snapshot_uses_prototype_constants_and_limits() {
    for bytes in [
        &include_bytes!("fixtures/common-luajit.luac")[..],
        &include_bytes!("fixtures/bitops-luajit.luac")[..],
    ] {
        let module = LuaModule::parse(bytes).unwrap();
        let version = module.header().version;
        let root = module.root_index();
        let prototype = &module.prototypes()[root];
        assert!(prototype.instructions().len() >= 3);
        let pool = module.constants(root).unwrap();
        let (constant_code, constant_index, invalid_index, object_route) = if let Some(string) =
            pool.values
                .iter()
                .position(|value| matches!(value, LuaConstant::String(_)))
        {
            (Code::LjKstr, string as i64, pool.values.len() as i64, true)
        } else if pool.numbers.is_empty() {
            // The bit-operator fixture uses immediates only; exercise
            // its prototype frame bound instead of a missing pool.
            (Code::LjMov, 0, i64::from(prototype.max_stack_size), false)
        } else {
            (Code::LjKnum, 0, pool.numbers.len() as i64, false)
        };
        let mut captured = bytes.to_vec();
        let code = prototype.code_offset();
        for i in 0..prototype.instructions().len() {
            let instruction = match i {
                0 => word(version, Code::LjJloop, &[0, 7]),
                1 => word(version, constant_code, &[0, constant_index]),
                _ => ret(version),
            };
            captured[code + i * 4..code + (i + 1) * 4].copy_from_slice(&instruction.to_le_bytes());
        }
        let patched = LuaModule::parse(&captured).unwrap();
        assert!(patched.decode_function(root).is_err());
        let start = word(version, Code::LjLoop, &[0, 0]);
        let restored = patched
            .decode_function_restored(root, &[(7, start)])
            .unwrap();
        let frame = i64::from(prototype.max_stack_size);
        let (base_header, traced_header) = if prototype.is_vararg {
            (Code::LjFuncv, Code::LjJfuncv)
        } else {
            (Code::LjFuncf, Code::LjJfuncf)
        };
        let captured_header = word(version, traced_header, &[frame, 9]);
        let saved_header = word(version, base_header, &[frame]);
        let with_header = patched
            .decode_function_restored_with_header(
                root,
                captured_header,
                &[(7, start), (9, saved_header)],
            )
            .unwrap();
        let mut shared_id = captured.clone();
        shared_id[code..code + 4]
            .copy_from_slice(&word(version, Code::LjJloop, &[0, 9]).to_le_bytes());
        let shared_id = LuaModule::parse(&shared_id).unwrap();
        let error = shared_id
            .decode_function_restored_with_header(root, captured_header, &[(9, saved_header)])
            .unwrap_err();
        assert!(matches!(
            error,
            LuaDecodeError::Invalid {
                detail: "LuaJIT trace ID patches multiple start instructions",
                ..
            }
        ));
        assert_eq!(with_header.bytes(), restored.bytes());
        assert_eq!(restored.prototype_index(), root);
        assert_eq!(restored.code_base(), code as u64);
        assert_eq!(
            matches!(
                restored.instructions()[1].route(),
                architectura::lua::LuaRoute::Object(_)
            ),
            object_route
        );

        let invalid = word(version, constant_code, &[0, invalid_index]);
        captured[code + 4..code + 8].copy_from_slice(&invalid.to_le_bytes());
        let malformed = LuaModule::parse(&captured).unwrap();
        assert!(malformed
            .decode_function_restored(root, &[(7, start)])
            .is_err());
        assert!(malformed.decode_function_restored(root, &[]).is_err());
        assert!(malformed
            .decode_function_restored(u32::MAX as usize, &[(7, start)])
            .is_err());
    }
}

#[test]
fn luajit_type_assertions_reject_invalid_literals() {
    for version in [Version::LuaJit21, Version::LuaJit21BitOps] {
        for d in [0, 16, 65535] {
            let result = decode(
                version,
                &[word(version, Code::LjIstype, &[0, d as i64]), ret(version)],
            );
            assert!(
                matches!(result, Err(LuaDecodeError::Invalid { detail, .. }) if detail == "invalid LuaJIT type assertion literal")
            );
        }
        for d in [0, 14, 16] {
            let result = decode(
                version,
                &[word(version, Code::LjIsnum, &[0, d]), ret(version)],
            );
            assert!(
                matches!(result, Err(LuaDecodeError::Invalid { detail, .. }) if detail == "invalid LuaJIT numeric assertion literal")
            );
        }
    }
}

#[test]
fn lua54_open_inputs_respect_known_top_across_control_flow() {
    let v = Version::Lua54;
    let open_return = word(v, Code::Return, &[1, 0, 0, 0]);
    let empty_return = word(v, Code::Return, &[0, 0, 0, 0]);
    let fixed_call = word(v, Code::Call, &[0, 1, 1, 0]);
    let one_result = word(v, Code::Call, &[0, 1, 2, 0]);
    for words in [
        vec![fixed_call, word(v, Code::Move, &[0, 0]), open_return],
        vec![fixed_call, word(v, Code::Call, &[0, 0, 1, 0]), ret(v)],
        vec![fixed_call, word(v, Code::Setlist, &[0, 0, 1, 0]), ret(v)],
        vec![fixed_call, open_return],
        vec![
            fixed_call,
            word(v, Code::Jmp, &[1]),
            one_result,
            open_return,
        ],
        vec![
            one_result,
            word(v, Code::Setlist, &[0, 0, 1, 0]),
            word(v, Code::Return, &[2, 0, 0, 0]),
        ],
        vec![
            word(v, Code::Concat, &[0, 2, 0, 0]),
            word(v, Code::Return, &[2, 0, 0, 0]),
        ],
        vec![
            word(v, Code::Tforcall, &[0, 0, 1, 0]),
            word(v, Code::Tforloop, &[0, 0]),
            word(v, Code::Return, &[6, 0, 0, 0]),
        ],
    ] {
        let error = decode(v, &words).unwrap_err();
        assert!(
            error.to_string().contains("known Lua 5.4 stack top"),
            "{error}"
        );
    }
    assert!(decode(v, &[open_return]).is_ok());
    assert!(decode(v, &[word(v, Code::Move, &[0, 0]), open_return]).is_ok());
    assert!(decode(v, &[word(v, Code::Call, &[0, 0, 1, 0]), ret(v)]).is_ok());
    assert!(decode(v, &[word(v, Code::Setlist, &[0, 0, 1, 0]), ret(v)]).is_ok());
    assert!(decode(v, &[word(v, Code::Varargprep, &[1]), open_return]).is_ok());
    assert!(decode(v, &[word(v, Code::Varargprep, &[0]), open_return]).is_err());
    assert!(decode(v, [empty_return].as_slice()).is_ok());
    assert!(decode(v, [fixed_call, empty_return].as_slice()).is_ok());
    assert!(decode(
        v,
        &[
            one_result,
            word(v, Code::Setlist, &[0, 0, 1, 0]),
            open_return
        ]
    )
    .is_ok());
    assert!(decode(
        v,
        &[
            word(v, Code::Setlist, &[0, 1, 1, 0]),
            word(v, Code::Return, &[255, 0, 0, 0])
        ]
    )
    .is_ok());
    assert!(decode(v, &[word(v, Code::Concat, &[0, 2, 0, 0]), open_return]).is_ok());
    assert!(decode(
        v,
        &[
            word(v, Code::Tforcall, &[0, 0, 1, 0]),
            word(v, Code::Tforloop, &[0, 0]),
            word(v, Code::Return, &[5, 0, 0, 0]),
        ]
    )
    .is_ok());
    assert!(decode(v, &[word(v, Code::Vararg, &[1, 0, 0, 0]), open_return]).is_ok());
    // An unknown vararg count cannot erase a separate path whose known top is
    // below the open return's start slot.
    let joined = [
        fixed_call,
        word(v, Code::Test, &[0, 0, 0, 0]),
        word(v, Code::Jmp, &[2]),
        word(v, Code::Vararg, &[1, 0, 0, 0]),
        word(v, Code::Jmp, &[0]),
        open_return,
    ];
    assert!(matches!(
        decode(v, &joined),
        Err(LuaDecodeError::Invalid { detail, .. })
            if detail == "open register range starts beyond the known Lua 5.4 stack top"
    ));
}

#[test]
fn lua54_open_setlist_checks_live_count_against_extended_index() {
    let v = Version::Lua54;
    let list = |last_low: i64| {
        [
            word(v, Code::Setlist, &[0, 0, last_low, 1]),
            word(v, Code::Extraarg, &[(1 << 24) - 1]),
        ]
    };
    let one_result = word(v, Code::Call, &[0, 1, 2, 0]);
    let two_results = word(v, Code::Call, &[0, 1, 3, 0]);
    let three_results = word(v, Code::Call, &[0, 1, 4, 0]);
    let overflow = |words: &[u32]| {
        assert!(matches!(
            decode(v, words),
            Err(LuaDecodeError::Invalid { detail, .. })
                if detail == "open SETLIST index arithmetic overflows its VM domain"
        ));
    };

    // Ax and C describe an in-range base of UINT32_MAX; a single live value
    // crosses the VM's unsigned index domain.
    overflow(&[two_results, list(255)[0], list(255)[1], ret(v)]);
    assert!(decode(v, &[one_result, list(255)[0], list(255)[1], ret(v)]).is_ok());
    assert!(decode(v, &[two_results, list(254)[0], list(254)[1], ret(v)]).is_ok());
    overflow(&[three_results, list(254)[0], list(254)[1], ret(v)]);

    // The shortest incoming path is safe, but a longer branch still overflows.
    let joined = [
        one_result,
        word(v, Code::Test, &[0, 0, 0, 0]),
        word(v, Code::Jmp, &[2]),
        two_results,
        word(v, Code::Jmp, &[0]),
        list(255)[0],
        list(255)[1],
        ret(v),
    ];
    overflow(&joined);

    // Without a known top, the runtime remains responsible for the count.
    assert!(decode(
        v,
        &[
            word(v, Code::Vararg, &[1, 0, 0, 0]),
            list(255)[0],
            list(255)[1],
            ret(v),
        ]
    )
    .is_ok());
}

#[test]
fn puc_open_inputs_allow_runtime_dependent_result_counts_across_dialects() {
    for v in [
        Version::Lua51,
        Version::Lua52,
        Version::Lua53,
        Version::Lua54,
    ] {
        let puc = |code, fields: [i64; 4]| {
            word(v, code, &fields[..if v == Version::Lua54 { 4 } else { 3 }])
        };
        let call = puc(Code::Call, [0, 1, 0, 0]);
        let fixed_call = puc(Code::Call, [0, 1, 1, 0]);
        let open_return = puc(Code::Return, [1, 0, 0, 0]);
        let open_call = puc(Code::Call, [0, 0, 1, 0]);
        let open_list = puc(Code::Setlist, [0, 0, 1, 0]);
        for consumer in [open_return, open_call, open_list] {
            let result = decode(v, &[call, consumer, ret(v)]);
            assert!(result.is_ok(), "{v:?}: {result:?}");
        }
        assert!(decode(v, &[call, puc(Code::Return, [0, 0, 0, 0])]).is_ok());
        assert_eq!(
            decode(v, &[fixed_call, open_return]).is_ok(),
            v != Version::Lua54
        );
        let vararg = puc(Code::Vararg, [0, 0, 0, 0]);
        assert!(decode(v, &[vararg, open_return]).is_ok());
        let fixed_vararg = puc(Code::Vararg, [0, 2, 0, 0]);
        if v != Version::Lua54 {
            assert!(decode(v, &[call, fixed_vararg, open_return]).is_ok());
        }
    }
}

#[test]
fn legacy_top_restore_points_and_branch_joins_allow_dynamic_results() {
    for v in [Version::Lua51, Version::Lua52, Version::Lua53] {
        let open_call = word(v, Code::Call, &[0, 1, 0]);
        let fixed_call = word(v, Code::Call, &[0, 1, 1]);
        let open_return = word(v, Code::Return, &[1, 0]);
        let setlist = word(v, Code::Setlist, &[0, 1, 1]);
        let concat = word(v, Code::Concat, &[0, 1, 2]);
        let setlist_result = decode(v, &[open_call, setlist, open_return]);
        let concat_result = decode(v, &[open_call, concat, open_return]);
        assert!(setlist_result.is_ok(), "{v:?}: {setlist_result:?}");
        assert!(concat_result.is_ok(), "{v:?}: {concat_result:?}");
        let open_list_restore = decode(
            v,
            &[
                word(v, Code::Call, &[1, 1, 0]),
                word(v, Code::Setlist, &[0, 0, 1]),
                word(v, Code::Return, &[2, 0]),
            ],
        );
        assert!(open_list_restore.is_ok(), "{v:?}: {open_list_restore:?}");
        assert!(decode(v, &[open_call, fixed_call, open_return]).is_ok());

        let joined = [
            open_call,
            word(v, Code::Test, &[0, 0, 0]),
            word(v, Code::Jmp, &[0, 2]),
            fixed_call,
            word(v, Code::Jmp, &[0, 0]),
            open_return,
        ];
        let result = decode(v, &joined);
        assert!(result.is_ok(), "{v:?}: {result:?}");
    }
}

#[test]
fn lua54_open_inputs_retain_physical_top_through_non_consumers() {
    let v = Version::Lua54;
    let one_result = word(v, Code::Call, &[0, 1, 2, 0]);
    let two_results = word(v, Code::Call, &[0, 1, 3, 0]);
    let no_results = word(v, Code::Call, &[0, 1, 1, 0]);
    let test = word(v, Code::Test, &[0, 0, 0, 0]);
    let jump = word(v, Code::Jmp, &[2]);
    let merge = word(v, Code::Jmp, &[0]);
    for consumer in [
        word(v, Code::Return, &[1, 0, 0, 0]),
        word(v, Code::Call, &[0, 0, 1, 0]),
        word(v, Code::Setlist, &[0, 0, 1, 0]),
    ] {
        let bad = [no_results, test, jump, one_result, merge, consumer, ret(v)];
        assert!(matches!(
            decode(v, &bad),
            Err(LuaDecodeError::Invalid { detail, .. })
                if detail == "open register range starts beyond the known Lua 5.4 stack top"
        ));

        // A producer can supply the open input across ordinary instructions.
        assert!(decode(v, &[one_result, consumer, ret(v)]).is_ok());
        assert!(decode(v, &[two_results, consumer, ret(v)]).is_ok());

        // Both branches have enough results even after tests and jumps.
        let interrupted = [one_result, test, jump, two_results, merge, consumer, ret(v)];
        assert!(decode(v, &interrupted).is_ok());

        let uncertain = [
            one_result,
            test,
            jump,
            word(v, Code::Vararg, &[1, 0, 0, 0]),
            merge,
            consumer,
            ret(v),
        ];
        assert!(decode(v, &uncertain).is_ok());
    }

    let open_return = word(v, Code::Return, &[1, 0, 0, 0]);
    for separator in [
        word(v, Code::Move, &[2, 2]),
        word(v, Code::Loadi, &[2, 1]),
        word(v, Code::Jmp, &[0]),
        word(v, Code::Vararg, &[2, 0, 1, 0]),
    ] {
        assert!(decode(v, [one_result, separator, open_return].as_slice()).is_ok());
        assert!(decode(v, [no_results, separator, open_return].as_slice()).is_err());
    }
    assert!(decode(v, &[word(v, Code::Vararg, &[1, 0, 0, 0]), open_return]).is_ok());
}

#[test]
fn numeric_loop_preparation_and_step_must_pair_in_every_puc_version() {
    for &version in &[
        Version::Lua51,
        Version::Lua52,
        Version::Lua53,
        Version::Lua54,
    ] {
        let body = if version == Version::Lua54 {
            word(version, Code::Move, &[0, 0])
        } else {
            word(version, Code::Move, &[0, 0, 0])
        };
        let step_offset = if version == Version::Lua54 { 2 } else { -2 };
        let valid = [
            word(version, Code::Forprep, &[0, 1]),
            body,
            word(version, Code::Forloop, &[0, step_offset]),
            ret(version),
        ];
        assert!(decode(version, &valid).is_ok(), "{version:?}");
        let mut wrong_skip = valid;
        wrong_skip[0] = word(version, Code::Forprep, &[0, 0]);
        assert!(decode(version, &wrong_skip)
            .unwrap_err()
            .to_string()
            .contains("numeric loop"));
        let mut wrong_register = valid;
        wrong_register[2] = word(version, Code::Forloop, &[1, step_offset]);
        assert!(decode(version, &wrong_register)
            .unwrap_err()
            .to_string()
            .contains("numeric loop"));
        let mut wrong_backedge = valid;
        wrong_backedge[2] = word(
            version,
            Code::Forloop,
            &[0, if version == Version::Lua54 { 1 } else { -1 }],
        );
        assert!(decode(version, &wrong_backedge)
            .unwrap_err()
            .to_string()
            .contains("numeric loop"));
        assert!(decode(version, [body, wrong_backedge[2], ret(version)].as_slice()).is_err());
    }
}

#[test]
fn luajit_numeric_loop_preparation_and_step_must_pair() {
    for version in [Version::LuaJit21, Version::LuaJit21BitOps] {
        let body = word(version, Code::LjMov, &[4, 3]);
        for step_code in [Code::LjForl, Code::LjIforl] {
            let valid = [
                word(version, Code::LjFori, &[0, 2]),
                body,
                word(version, step_code, &[0, -2]),
                ret(version),
            ];
            assert!(decode(version, &valid).is_ok(), "{version:?} {step_code:?}");
            let mut wrong_skip = valid;
            wrong_skip[0] = word(version, Code::LjFori, &[0, 1]);
            assert!(decode(version, &wrong_skip)
                .unwrap_err()
                .to_string()
                .contains("numeric loop"));
            let mut wrong_register = valid;
            wrong_register[2] = word(version, step_code, &[1, -2]);
            assert!(decode(version, &wrong_register)
                .unwrap_err()
                .to_string()
                .contains("numeric loop"));
            let mut wrong_backedge = valid;
            wrong_backedge[2] = word(version, step_code, &[0, -1]);
            assert!(decode(version, &wrong_backedge)
                .unwrap_err()
                .to_string()
                .contains("numeric loop"));
            assert!(decode(version, &[body, wrong_backedge[2], ret(version)])
                .unwrap_err()
                .to_string()
                .contains("numeric loop"));
        }
    }
}

#[test]
fn reachable_loop_steps_require_preparation_on_every_path() {
    let v = Version::Lua53;
    let joined = [
        word(v, Code::Test, &[0, 0, 0]),
        word(v, Code::Jmp, &[0, 2]),
        word(v, Code::Forprep, &[0, 1]),
        word(v, Code::Move, &[4, 3, 0]),
        word(v, Code::Forloop, &[0, -2]),
        ret(v),
    ];
    assert!(decode(v, &joined)
        .unwrap_err()
        .to_string()
        .contains("without its preparation"));
    let v = Version::Lua54;
    let bypassed = [
        word(v, Code::Jmp, &[2]),
        word(v, Code::Forprep, &[0, 1]),
        word(v, Code::Move, &[4, 3]),
        word(v, Code::Forloop, &[0, 2]),
        ret(v),
    ];
    assert!(decode(v, &bypassed)
        .unwrap_err()
        .to_string()
        .contains("without its preparation"));
    let generic = [
        word(v, Code::Jmp, &[3]),
        word(v, Code::Tforprep, &[0, 1]),
        word(v, Code::Move, &[4, 3]),
        word(v, Code::Tforcall, &[0, 0, 1]),
        word(v, Code::Tforloop, &[0, 3]),
        ret(v),
    ];
    assert!(decode(v, &generic)
        .unwrap_err()
        .to_string()
        .contains("without its preparation"));
    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        let bypassed = [
            word(v, Code::LjJmp, &[0, 2]),
            word(v, Code::LjFori, &[0, 2]),
            word(v, Code::LjMov, &[4, 3]),
            word(v, Code::LjForl, &[0, -2]),
            ret(v),
        ];
        assert!(decode(v, &bypassed)
            .unwrap_err()
            .to_string()
            .contains("without its preparation"));
    }
}

#[test]
fn lua54_vararg_prototypes_require_entry_preparation() {
    for bytes in [
        include_bytes!("fixtures/common54.luac").as_slice(),
        include_bytes!("fixtures/numbers54.luac").as_slice(),
    ] {
        let module = LuaModule::parse(bytes).unwrap();
        let root = module.root_index();
        assert!(module.prototypes()[root].is_vararg);
        assert_eq!(
            module.decode_function(root).unwrap().instructions()[0].opcode(),
            Code::Varargprep
        );
        let missing =
            patched_first(bytes, word(Version::Lua54, Code::Return, &[0, 1, 1])).unwrap_err();
        assert!(missing.to_string().contains("VARARGPREP"), "{missing}");
        assert!(patched(bytes, &[word(Version::Lua54, Code::Return, &[0, 1, 1])]).is_ok());
        let reentry = patched(bytes, &[word(Version::Lua54, Code::Jmp, &[-2])]).unwrap_err();
        assert!(reentry.to_string().contains("VARARGPREP"), "{reentry}");
    }
}

#[test]
fn close_registration_reads_a_slot_while_close_levels_allow_the_frame_end() {
    let bytes = include_bytes!("fixtures/numbers54.luac");
    let m = LuaModule::parse(bytes).unwrap();
    let v = Version::Lua54;
    let n = i64::from(m.prototypes()[m.root_index()].max_stack_size);
    assert!(patched(bytes, &[word(v, Code::Tbc, &[n - 1])]).is_err());
    assert!(patched(
        bytes,
        &[
            word(v, Code::Tbc, &[n - 1]),
            word(v, Code::Return, &[0, 1, 1, 1]),
        ],
    )
    .is_ok());
    assert!(patched(bytes, &[word(v, Code::Tbc, &[n])]).is_err());
    assert!(patched(bytes, &[word(v, Code::Close, &[n])]).is_ok());
    assert!(patched(bytes, &[word(v, Code::Close, &[n + 1])]).is_err());
    assert!(patched(bytes, &[word(v, Code::Tforprep, &[n - 3, 0])]).is_err());
}

#[test]
fn luajit_calls_check_fixed_counts_fr2_scratch_and_prefix_windows() {
    let bytes = include_bytes!("fixtures/common-luajit.luac");
    let m = LuaModule::parse(bytes).unwrap();
    let v = m.header().version;
    let size = i64::from(m.prototypes()[m.root_index()].max_stack_size);
    let offset = 1 + i64::from(m.header().flags & 8 != 0);
    for code in [Code::LjCall, Code::LjCallm, Code::LjCallt, Code::LjCallmt] {
        let tail = matches!(code, Code::LjCallt | Code::LjCallmt);
        let multiple = matches!(code, Code::LjCallm | Code::LjCallmt);
        let fields = |base, count| {
            if tail {
                vec![base, count]
            } else {
                vec![base, 1, count]
            }
        };
        assert!(patched(
            bytes,
            &[word(v, code, &fields(size - offset, i64::from(!multiple)))]
        )
        .is_ok());
        assert!(patched(
            bytes,
            &[word(
                v,
                code,
                &fields(size - offset + 1, i64::from(!multiple))
            )]
        )
        .is_err());
        assert!(patched(bytes, &[word(v, code, &fields(size - offset, 2))]).is_err());
        if !multiple {
            assert!(patched(bytes, &[word(v, code, &fields(0, 0))]).is_err());
        }
    }
    assert!(patched(bytes, &[word(v, Code::LjCall, &[0, size + 2, 1])]).is_err());
}

#[test]
fn luajit_iterator_sources_results_and_scratch_are_checked() {
    let bytes = include_bytes!("fixtures/common-luajit.luac");
    let m = LuaModule::parse(bytes).unwrap();
    let v = m.header().version;
    let size = i64::from(m.prototypes()[m.root_index()].max_stack_size);
    let scratch = 3 + i64::from(m.header().flags & 8 != 0);
    for (base, count, valid) in [
        (3, 2, true),
        (2, 2, false),
        (3, 0, false),
        (3, 1, false),
        (size - scratch, 2, true),
        (size - scratch + 1, 2, false),
        (3, size, false),
    ] {
        assert_eq!(
            patched(bytes, &[word(v, Code::LjIterc, &[base, count, 3])]).is_ok(),
            valid,
            "base={base}, count={count}"
        );
    }
}

#[test]
fn implicit_windows_use_the_actual_prototype_frame() {
    for &bytes in PUC {
        let m = LuaModule::parse(bytes).unwrap();
        let version = m.header().version;
        let p = &m.prototypes()[m.root_index()];
        let n = i64::from(p.max_stack_size);
        let ret_c = if version == Version::Lua54 && p.is_vararg {
            i64::from(p.num_params) + 1
        } else {
            0
        };
        let mut cases = vec![
            (Code::SelfOp, vec![n - 2, 0, 0, 0], vec![n - 1, 0, 0, 0]),
            (Code::Call, vec![n - 2, 2, 1, 0], vec![n - 2, 3, 1, 0]),
            (Code::Call, vec![n - 2, 1, 3, 0], vec![n - 2, 1, 4, 0]),
            (
                Code::Tailcall,
                vec![n - 2, 2, ret_c, 0],
                vec![n - 2, 3, ret_c, 0],
            ),
            (
                Code::Return,
                vec![n - 1, 2, ret_c, 0],
                vec![n - 1, 3, ret_c, 0],
            ),
            (Code::Return, vec![n, 1, ret_c, 0], vec![n + 1, 1, ret_c, 0]),
            (Code::Setlist, vec![n - 2, 1, 1, 0], vec![n - 2, 2, 1, 0]),
        ];
        if version == Version::Lua54 {
            cases.push((Code::Concat, vec![n - 2, 2, 0, 0], vec![n - 2, 3, 0, 0]));
        }
        for (code, valid, invalid) in cases {
            let fields = if version == Version::Lua54 { 4 } else { 3 };
            assert!(
                patched(bytes, &[word(version, code, &valid[..fields])]).is_ok(),
                "{version:?} {code:?} {valid:?}"
            );
            assert!(
                patched(bytes, &[word(version, code, &invalid[..fields])]).is_err(),
                "{version:?} {code:?} {invalid:?}"
            );
        }
    }
}

#[test]
fn nil_ranges_stay_ordered_and_within_the_prototype_frame() {
    for &bytes in PUC {
        let module = LuaModule::parse(bytes).unwrap();
        let version = module.header().version;
        let frame = i64::from(module.prototypes()[module.root_index()].max_stack_size);
        let first = frame - 2;
        let valid_last = if version == Version::Lua51 {
            frame - 1
        } else {
            1
        };
        let invalid_last = if version == Version::Lua51 { frame } else { 2 };
        assert!(patched(bytes, &[word(version, Code::Loadnil, &[first, valid_last])]).is_ok());
        let invalid = patched(
            bytes,
            &[word(version, Code::Loadnil, &[first, invalid_last])],
        );
        if version == Version::Lua51 {
            assert!(invalid.is_err(), "{version:?}: {invalid:?}");
        } else {
            assert!(matches!(
                invalid,
                Err(LuaDecodeError::Invalid {
                    detail: "nil range exceeds the prototype frame",
                    ..
                })
            ));
        }
        if version == Version::Lua51 {
            assert!(matches!(
                patched(bytes, &[word(version, Code::Loadnil, &[1, 0])]),
                Err(LuaDecodeError::Invalid {
                    detail: "nil range exceeds the prototype frame",
                    ..
                })
            ));
        }
    }
    for version in [Version::LuaJit21, Version::LuaJit21BitOps] {
        let bytes = jit_close_fixture(version == Version::LuaJit21BitOps, false);
        let module = LuaModule::parse(&bytes).unwrap();
        let frame = i64::from(module.prototypes()[module.root_index()].max_stack_size);
        assert!(patched(
            &bytes,
            &[word(version, Code::LjKnil, &[frame - 2, frame - 1])]
        )
        .is_ok());
        assert!(patched(&bytes, &[word(version, Code::LjKnil, &[frame - 2, frame])]).is_err());
        assert!(matches!(
            patched(&bytes, &[word(version, Code::LjKnil, &[1, 0])]),
            Err(LuaDecodeError::Invalid {
                detail: "nil range exceeds the prototype frame",
                ..
            })
        ));
    }
}

#[test]
fn raw_streams_cannot_escape_the_encoded_frame_domain() {
    for version in [
        Version::Lua51,
        Version::Lua52,
        Version::Lua53,
        Version::Lua54,
    ] {
        for (code, mut fields) in [
            (Code::SelfOp, vec![255, 0, 0, 0]),
            (Code::Call, vec![255, 2, 1, 0]),
            (Code::Call, vec![255, 1, 3, 0]),
            (Code::Return, vec![255, 3, 0, 0]),
            (Code::Setlist, vec![255, 1, 1, 0]),
        ] {
            if version != Version::Lua54 {
                fields.truncate(3);
            }
            assert!(
                decode(version, &[word(version, code, &fields), ret(version)]).is_err(),
                "{version:?} {code:?}"
            );
        }
    }
}

#[test]
fn selectors_primitives_and_range_order_are_verified() {
    for version in [Version::Lua51, Version::Lua52, Version::Lua53] {
        for (code, fields) in [
            (Code::Loadbool, [0, 2, 0]),
            (Code::Loadbool, [0, 0, 2]),
            (Code::Test, [0, 0, 2]),
            (Code::Testset, [0, 0, 2]),
            (Code::Eq, [2, 0, 0]),
            (Code::Lt, [2, 0, 0]),
            (Code::Le, [2, 0, 0]),
            (Code::Concat, [0, 1, 0]),
            (Code::Concat, [0, 0, 0]),
        ] {
            assert!(decode(
                version,
                &[
                    word(version, code, &fields),
                    word(version, Code::Jmp, &[0, 0]),
                    ret(version)
                ]
            )
            .is_err());
        }
    }
    for version in [Version::LuaJit21, Version::LuaJit21BitOps] {
        for code in [Code::LjKpri, Code::LjIseqp, Code::LjIsnep, Code::LjUsetp] {
            for value in [3, 255, 65535] {
                assert!(
                    decode(
                        version,
                        &[
                            word(version, code, &[0, value]),
                            word(version, Code::LjJmp, &[0, 0]),
                            ret(version)
                        ]
                    )
                    .is_err(),
                    "{code:?} {value}"
                );
            }
        }
        for (code, count) in [
            (Code::LjRet, 0),
            (Code::LjRet0, 0),
            (Code::LjRet0, 2),
            (Code::LjRet1, 1),
            (Code::LjRet1, 3),
        ] {
            assert!(decode(version, &[word(version, code, &[0, count])]).is_err());
        }
    }
    for code in [Code::Lti, Code::Lei, Code::Gti, Code::Gei] {
        assert!(decode(
            Version::Lua54,
            &[
                word(Version::Lua54, code, &[0, 127, 2, 0]),
                word(Version::Lua54, Code::Jmp, &[0]),
                ret(Version::Lua54)
            ]
        )
        .is_err());
    }
}

#[test]
fn metamethod_pairings_verify_event_operands_and_flip() {
    let v = Version::Lua54;
    for (code, a, b) in [
        (Code::Add, 1, 2),
        (Code::Subk, 1, 2),
        (Code::Addi, 1, 133),
        (Code::Shri, 1, 132),
        (Code::Shli, 1, 131),
    ] {
        let primary = word(v, code, &[0, a, b, 0]);
        let companion = encoding::companion(code, a, b);
        assert!(decode(v, &[primary, companion, ret(v)]).is_ok());
        let mm = flua::decode_word(v, companion, 0);
        for field in 0..3 {
            let mut bad = mm;
            let original = [a, b, i64::from(mm.c().unwrap())][field];
            assert!(bad.set_field(field as u32, original + 1));
            assert!(
                decode(v, &[primary, bad.encode().unwrap(), ret(v)]).is_err(),
                "{code:?} field {field}"
            );
        }
        for event in 0..=255 {
            let mut candidate = mm;
            candidate.set_c(event);
            let allowed = event == mm.c().unwrap();
            assert_eq!(
                decode(v, &[primary, candidate.encode().unwrap(), ret(v)]).is_ok(),
                allowed,
                "{code:?} event {event}"
            );
        }
    }
    // The actual compiler rewrites r-6 into ADDI -6, and r<<5 into SHRI -5.
    for (primary, mm) in [
        (
            word(v, Code::Addi, &[0, 1, 121, 0]),
            word(v, Code::Mmbini, &[1, 133, 7, 0]),
        ),
        (
            word(v, Code::Shri, &[0, 1, 122, 0]),
            word(v, Code::Mmbini, &[1, 132, 16, 0]),
        ),
        (
            word(v, Code::Addi, &[0, 1, 133, 0]),
            word(v, Code::Mmbini, &[1, 133, 6, 1]),
        ),
        (
            word(v, Code::Addk, &[0, 1, 2, 0]),
            word(v, Code::Mmbink, &[1, 2, 6, 1]),
        ),
    ] {
        assert!(decode(v, &[primary, mm, ret(v)]).is_ok());
    }
    let primary = word(v, Code::Subk, &[0, 1, 2, 0]);
    assert!(decode(v, &[primary, word(v, Code::Mmbink, &[1, 2, 7, 1]), ret(v)]).is_err());
}

#[test]
fn typed_constants_are_checked_in_addition_to_their_indices() {
    for &bytes in PUC {
        let m = LuaModule::parse(bytes).unwrap();
        let root = m.root_index();
        let version = m.header().version;
        let values = &m.constants(root).unwrap().values;
        let string = values
            .iter()
            .position(|k| matches!(k, LuaConstant::String(_)))
            .unwrap() as i64;
        let nonstring = values
            .iter()
            .position(|k| !matches!(k, LuaConstant::String(_)))
            .unwrap() as i64;
        if version == Version::Lua51 {
            for code in [Code::Getglobal, Code::Setglobal] {
                assert!(patched(bytes, &[word(version, code, &[0, string])]).is_ok());
                assert!(patched(bytes, &[word(version, code, &[0, nonstring])]).is_err());
            }
        } else if version == Version::Lua54 {
            for code in [Code::Getfield, Code::Setfield] {
                let fields = |k| {
                    if code == Code::Getfield {
                        [0, 0, k, 0]
                    } else {
                        [0, k, 0, 0]
                    }
                };
                assert!(patched(bytes, &[word(version, code, &fields(string))]).is_ok());
                assert!(patched(bytes, &[word(version, code, &fields(nonstring))]).is_err());
            }
            assert!(patched(
                bytes,
                &[
                    word(version, Code::Addk, &[0, 0, string, 0]),
                    encoding::companion(Code::Addk, 0, string)
                ]
            )
            .is_err());
        }
    }
    let bytes = include_bytes!("fixtures/common-luajit.luac");
    let m = LuaModule::parse(bytes).unwrap();
    let values = &m.constants(m.root_index()).unwrap().values;
    let version = m.header().version;
    for (i, value) in values.iter().enumerate() {
        for code in [Code::LjKstr, Code::LjFnew, Code::LjTdup, Code::LjKcdata] {
            let valid = match code {
                Code::LjKstr => matches!(value, LuaConstant::String(_)),
                Code::LjFnew => matches!(value, LuaConstant::Prototype(_)),
                Code::LjTdup => matches!(value, LuaConstant::Table(_)),
                Code::LjKcdata => matches!(value, LuaConstant::Object { kind: 2..=4, .. }),
                _ => unreachable!(),
            };
            let mut instructions = vec![word(version, code, &[0, i as i64])];
            if code == Code::LjFnew {
                instructions.push(word(version, Code::LjUclo, &[0, 0]));
            }
            assert_eq!(
                patched(bytes, &instructions).is_ok(),
                valid,
                "{code:?} {value:?}"
            );
        }
    }
}

#[test]
fn iterator_fused_continuations_require_the_matching_opcode_and_base() {
    for version in [Version::Lua52, Version::Lua53, Version::Lua54] {
        let base = if version == Version::Lua54 { 0 } else { 2 };
        let call = word(version, Code::Tforcall, &[0, 0, 1]);
        assert!(decode(
            version,
            &[
                call,
                word(version, Code::Tforloop, &[base, 0]),
                ret(version)
            ]
        )
        .is_ok());
        assert!(decode(version, &[call, ret(version)]).is_err());
        assert!(decode(
            version,
            &[
                call,
                word(version, Code::Tforloop, &[base + 1, 0]),
                ret(version)
            ]
        )
        .is_err());
        assert!(decode(
            version,
            &[
                word(version, Code::Tforcall, &[251, 0, 1]),
                word(version, Code::Tforloop, &[251 + base, 0]),
                ret(version)
            ]
        )
        .is_err());
    }
    let v = Version::Lua54;
    let prep = word(v, Code::Tforprep, &[0, 0]);
    assert!(decode(v, &[prep, ret(v)]).is_err());
    assert!(decode(
        v,
        &[
            prep,
            word(v, Code::Tforcall, &[1, 0, 1]),
            word(v, Code::Tforloop, &[1, 0]),
            ret(v)
        ]
    )
    .is_err());
}

#[test]
fn iterator_steps_require_a_preceding_call_on_every_entry_path() {
    for version in [Version::Lua52, Version::Lua53, Version::Lua54] {
        let base = if version == Version::Lua54 { 0 } else { 2 };
        let jump = if version == Version::Lua54 {
            word(version, Code::Jmp, &[1])
        } else {
            word(version, Code::Jmp, &[0, 1])
        };
        let call = word(version, Code::Tforcall, &[0, 0, 1]);
        let step = word(version, Code::Tforloop, &[base, 0]);
        let orphan = decode(version, &[step, ret(version)]).unwrap_err();
        assert!(orphan.to_string().contains("incompatible call"));
        let bypass = decode(version, &[jump, call, step, ret(version)]).unwrap_err();
        assert!(bypass.to_string().contains("without its call"));
    }
    for version in [Version::LuaJit21, Version::LuaJit21BitOps] {
        for step in [Code::LjIterl, Code::LjIiterl] {
            let call = word(version, Code::LjIterc, &[3, 2, 3]);
            let step = word(version, step, &[3, 0]);
            let orphan = decode(version, &[step, ret(version)]).unwrap_err();
            assert!(orphan.to_string().contains("incompatible call"));
            let bypass = decode(
                version,
                &[
                    word(version, Code::LjJmp, &[0, 1]),
                    call,
                    step,
                    ret(version),
                ],
            )
            .unwrap_err();
            assert!(bypass.to_string().contains("without its call"));
        }
    }
}

#[test]
fn lua54_iterator_preparation_and_step_must_share_a_body_backedge() {
    let v = Version::Lua54;
    let body = word(v, Code::Move, &[0, 0]);
    let valid = [
        word(v, Code::Tforprep, &[0, 1]),
        body,
        word(v, Code::Tforcall, &[0, 0, 1]),
        word(v, Code::Tforloop, &[0, 3]),
        ret(v),
    ];
    assert!(decode(v, &valid).is_ok());
    for step in [
        word(v, Code::Tforloop, &[0, 2]),
        word(v, Code::Tforloop, &[1, 3]),
    ] {
        let mut malformed = valid;
        malformed[3] = step;
        assert!(decode(v, &malformed)
            .unwrap_err()
            .to_string()
            .contains("iterator"));
    }
}

#[test]
fn luajit_specialized_iterator_requires_its_call_and_step() {
    for version in [Version::LuaJit21, Version::LuaJit21BitOps] {
        let valid = [
            word(version, Code::LjIsnext, &[3, 1]),
            word(version, Code::LjMov, &[5, 5]),
            word(version, Code::LjItern, &[3, 3, 3]),
            word(version, Code::LjIterl, &[3, -3]),
            ret(version),
        ];
        assert!(decode(version, &valid).is_ok(), "{version:?}");
        let mut interpreter_step = valid;
        interpreter_step[3] = word(version, Code::LjIiterl, &[3, -3]);
        assert!(decode(version, &interpreter_step).is_ok(), "{version:?}");
        let orphan = decode(
            version,
            &[
                word(version, Code::LjItern, &[3, 2, 3]),
                word(version, Code::LjIterl, &[3, -1]),
                ret(version),
            ],
        )
        .unwrap_err();
        assert!(orphan.to_string().contains("incompatible preparation"));
        let mut wrong_backedge = valid;
        wrong_backedge[3] = word(version, Code::LjIterl, &[3, -2]);
        assert!(decode(version, &wrong_backedge)
            .unwrap_err()
            .to_string()
            .contains("incompatible step"));
        let bypass = decode(
            version,
            &[
                word(version, Code::LjJmp, &[0, 2]),
                word(version, Code::LjIsnext, &[3, 1]),
                word(version, Code::LjMov, &[5, 5]),
                word(version, Code::LjItern, &[3, 3, 3]),
                word(version, Code::LjIterl, &[3, -3]),
                ret(version),
            ],
        )
        .unwrap_err();
        assert!(bypass.to_string().contains("without its preparation"));
        let mut wrong_call = valid;
        wrong_call[2] = word(version, Code::LjIterc, &[3, 3, 3]);
        assert!(decode(version, &wrong_call)
            .unwrap_err()
            .to_string()
            .contains("iterator"));
        let mut wrong_call_base = valid;
        wrong_call_base[2] = word(version, Code::LjItern, &[4, 3, 3]);
        assert!(decode(version, &wrong_call_base)
            .unwrap_err()
            .to_string()
            .contains("iterator"));
        let mut wrong_step = valid;
        wrong_step[3] = word(version, Code::LjIterl, &[4, -3]);
        assert!(decode(version, &wrong_step)
            .unwrap_err()
            .to_string()
            .contains("iterator"));
        let mut missing_step = valid;
        missing_step[3] = word(version, Code::LjMov, &[5, 5]);
        assert!(decode(version, &missing_step)
            .unwrap_err()
            .to_string()
            .contains("iterator"));
        let underflow = [word(version, Code::LjItern, &[2, 3, 3]), ret(version)];
        assert!(decode(version, &underflow)
            .unwrap_err()
            .to_string()
            .contains("iterator source slots underflow"));
        let underflow_prepare = [word(version, Code::LjIsnext, &[2, 0]), ret(version)];
        assert!(decode(version, &underflow_prepare)
            .unwrap_err()
            .to_string()
            .contains("iterator source slots underflow"));
    }
}

#[test]
fn vararg_counts_and_fixed_result_windows_match_prototype_metadata() {
    for &bytes in PUC {
        let m = LuaModule::parse(bytes).unwrap();
        let version = m.header().version;
        let p = &m.prototypes()[m.root_index()];
        assert!(p.is_vararg);
        let n = i64::from(p.max_stack_size);
        let fields = |count| {
            if version == Version::Lua54 {
                [n - 1, 0, count]
            } else {
                [n - 1, count, 0]
            }
        };
        assert!(patched(bytes, &[word(version, Code::Vararg, &fields(2))]).is_ok());
        assert!(patched(bytes, &[word(version, Code::Vararg, &fields(3))]).is_err());
        if version == Version::Lua54 {
            assert!(patched(
                bytes,
                &[word(
                    version,
                    Code::Varargprep,
                    &[i64::from(p.num_params) + 1]
                )]
            )
            .is_err());
            assert!(patched(
                bytes,
                &[word(
                    version,
                    Code::Return,
                    &[0, 1, i64::from(p.num_params) + 2]
                )]
            )
            .is_err());
            assert!(patched(bytes, &[word(version, Code::Return1, &[0])]).is_err());
        }
    }
}

#[test]
fn legacy_puc_tail_calls_admit_the_native_continuation_and_reject_falloff() {
    for v in [Version::Lua51, Version::Lua52, Version::Lua53] {
        let tail = word(v, Code::Tailcall, &[0, 1, 0]);
        assert!(decode(v, &[tail]).is_err());
        let f = decode(v, &[tail, ret(v)]).unwrap();
        assert_eq!(
            architectura_core::InsnView::flow_control(f.original_instructions().next().unwrap()),
            architectura_core::FlowClass::Call
        );
    }
    assert!(decode(
        Version::Lua54,
        &[word(Version::Lua54, Code::Tailcall, &[0, 1, 0, 0])]
    )
    .is_ok());
}

#[test]
fn bit_mutations_of_compiler_chunks_fail_or_decode_with_bounded_resources() {
    use architectura_core::{InsnView, ResourceLimits};
    let limits = ResourceLimits {
        decode_rows: 4096,
        instruction_operands: 64,
        ..ResourceLimits::STANDARD
    };
    let mut accepted = 0;
    let mut rejected = 0;
    for bytes in PUC.iter().copied().chain([
        include_bytes!("fixtures/common-luajit.luac").as_slice(),
        include_bytes!("fixtures/bitops-luajit.luac").as_slice(),
    ]) {
        let module = LuaModule::parse(bytes).unwrap();
        let root = module.root_index();
        let p = &module.prototypes()[root];
        let start = p.code_offset();
        let end = start + p.instructions().len() * 4;
        for at in (start..end).step_by(4).take(24) {
            for bit in 0..32 {
                let mut altered = bytes.to_vec();
                altered[at + bit / 8] ^= 1 << (bit % 8);
                let m = LuaModule::parse(&altered).unwrap();
                match m.decode_function_with_limits(root, &limits) {
                    Ok(f) => {
                        accepted += 1;
                        assert!(f.instructions().len() <= limits.decode_rows as usize);
                        for insn in f.original_instructions() {
                            assert!((start as u64..end as u64).contains(&insn.address()));
                            assert!(insn.next_address() <= end as u64);
                        }
                    }
                    Err(_) => rejected += 1,
                }
            }
        }
    }
    assert!(
        accepted > 100 && rejected > 100,
        "{accepted} accepted, {rejected} rejected"
    );
}

#[test]
fn lua51_capture_payloads_validate_the_source_and_ignore_the_unused_destination() {
    let bytes = PUC[0];
    let m = LuaModule::parse(bytes).unwrap();
    let root = &m.prototypes()[m.root_index()];
    let (child, p) = root
        .children()
        .iter()
        .enumerate()
        .map(|(i, &p)| (i, &m.prototypes()[p]))
        .find(|(_, p)| p.upvalue_count != 0)
        .unwrap();
    let v = Version::Lua51;
    let mut words = vec![word(v, Code::Closure, &[0, child as i64])];
    // A is not executed as a destination in a capture descriptor.
    words.extend((0..p.upvalue_count).map(|_| word(v, Code::Move, &[255, 0, 0])));
    assert!(patched(bytes, &words).is_ok());
    words[1] = word(v, Code::Move, &[0, i64::from(root.max_stack_size), 0]);
    assert!(patched(bytes, &words).is_err());
    words[1] = word(v, Code::Getupval, &[0, i64::from(root.upvalue_count), 0]);
    assert!(patched(bytes, &words).is_err());
}

#[test]
fn serialized_capture_sources_are_checked_against_the_enclosing_prototype() {
    for bytes in PUC
        .iter()
        .copied()
        .skip(1)
        .chain([include_bytes!("fixtures/common-luajit.luac").as_slice()])
    {
        let m = LuaModule::parse(bytes).unwrap();
        let (child, capture) = (0..m.prototypes().len())
            .filter(|&i| m.parent_index(i).is_some())
            .find_map(|i| m.captures(i).unwrap().first().map(|c| (i, *c)))
            .unwrap();
        let parent = &m.prototypes()[m.parent_index(child).unwrap()];
        for (local, index) in [
            (true, u32::from(parent.max_stack_size)),
            (false, parent.upvalue_count),
        ] {
            let mut altered = bytes.to_vec();
            if m.header().version.is_luajit() {
                let bits = if local { 0x8000 } else { 0 } | index as u16;
                altered[capture.offset..capture.offset + 2].copy_from_slice(&bits.to_le_bytes());
            } else {
                altered[capture.offset] = u8::from(local);
                altered[capture.offset + 1] = index as u8;
            }
            let bad = LuaModule::parse(&altered).unwrap();
            assert!(matches!(
                bad.decode_function(child),
                Err(LuaDecodeError::Invalid {
                    detail: "capture source exceeds its parent frame or upvalues",
                    ..
                })
            ));
        }
        let mut altered = bytes.to_vec();
        if m.header().version.is_luajit() {
            altered[capture.offset + 1] = 0x81;
        } else {
            altered[capture.offset] = 2;
        }
        assert!(LuaModule::parse(&altered).is_err());
        if m.header().version == Version::Lua54 {
            let mut altered = bytes.to_vec();
            altered[capture.offset + 2] = 255;
            assert!(LuaModule::parse(&altered).is_err());
        }
    }
}

#[test]
fn lua54_inherited_capture_kinds_match_the_parent() {
    let bytes = include_bytes!("fixtures/common54.luac");
    let module = LuaModule::parse(bytes).unwrap();
    let (child, capture, parent_capture) = (0..module.prototypes().len())
        .filter_map(|index| {
            let parent = module.parent_index(index)?;
            module.captures(index)?.iter().find_map(|capture| {
                let architectura::lua::CaptureSource::Parent(source) = capture.source else {
                    return None;
                };
                Some((index, *capture, module.captures(parent)?[source as usize]))
            })
        })
        .next()
        .expect("fixture has a nested inherited capture");
    module.decode_function(child).unwrap();
    for other in 0..=3 {
        if other == capture.kind {
            continue;
        }
        let mut altered = bytes.to_vec();
        altered[capture.offset + 2] = other;
        let malformed = LuaModule::parse(&altered).unwrap();
        assert!(matches!(
            malformed.decode_function(child),
            Err(LuaDecodeError::Invalid {
                detail: "inherited capture kind disagrees with its parent",
                ..
            })
        ));

        // A matching inherited kind remains admissible even when it is not
        // the ordinary mutable-local kind used by this compiler fixture.
        altered[parent_capture.offset + 2] = other;
        LuaModule::parse(&altered)
            .unwrap()
            .decode_function(child)
            .unwrap();
    }
}

#[test]
fn upvalue_inventory_cannot_bypass_the_typed_row_budget() {
    let bytes = include_bytes!("fixtures/common54.luac");
    let m = LuaModule::parse(bytes).unwrap();
    let constants: usize = (0..m.prototypes().len())
        .map(|i| m.constants(i).unwrap().values.len())
        .sum();
    let captures: usize = m
        .prototypes()
        .iter()
        .map(|p| p.upvalue_count as usize)
        .sum();
    assert!(captures > 0);
    for budget in [constants, constants + captures - 1] {
        let limits = architectura_core::ResourceLimits {
            decode_rows: budget as u64,
            ..architectura_core::ResourceLimits::STANDARD
        };
        assert!(LuaModule::parse_with_resource_limits(
            bytes,
            flua::ChunkLimits::default(),
            &limits
        )
        .is_err());
    }
}

#[test]
fn table_template_entries_and_strings_share_inventory_and_capture_budgets() {
    let bytes = include_bytes!("fixtures/common-luajit.luac");
    let m = LuaModule::parse(bytes).unwrap();
    let mut rows = m
        .prototypes()
        .iter()
        .map(|p| u64::from(p.upvalue_count))
        .sum::<u64>();
    let mut strings = 0;
    let mut templates = 0;
    for p in 0..m.prototypes().len() {
        let pool = m.constants(p).unwrap();
        rows += (pool.values.len() + pool.numbers.len()) as u64;
        for c in &pool.values {
            match c {
                LuaConstant::String(s) => strings += s.len() as u64,
                LuaConstant::Table(t) => {
                    templates += 1;
                    rows += t.array.len() as u64 + t.hash.len() as u64 * 2;
                    for value in t
                        .array
                        .iter()
                        .chain(t.hash.iter().flat_map(|(k, v)| [k, v]))
                    {
                        if let LuaConstant::String(s) = value {
                            strings += s.len() as u64;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    assert!(templates > 0);
    // This native dump also contains source/debug records. Exact combined
    // budget boundaries use the controlled jit_debug_tests fixture.
    for (decode_rows, string_bytes, valid) in [
        (
            architectura_core::ResourceLimits::STANDARD.decode_rows,
            architectura_core::ResourceLimits::STANDARD.string_bytes,
            true,
        ),
        (rows - 1, strings, false),
        (rows, strings - 1, false),
    ] {
        let limits = architectura_core::ResourceLimits {
            decode_rows,
            string_bytes,
            ..architectura_core::ResourceLimits::STANDARD
        };
        assert_eq!(
            LuaModule::parse_with_resource_limits(bytes, flua::ChunkLimits::default(), &limits)
                .is_ok(),
            valid
        );
    }
}

#[test]
fn serialized_table_hash_keys_reject_nil_and_nan_before_publication() {
    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        let nil = table_chunk::table_chunk(v, Endianness::Little, &[1, 0, 1, 0, 2]);
        assert!(LuaModule::parse(&nil).is_err());
        let mut table = vec![1, 0, 1, 4];
        table_chunk::uleb(0, &mut table);
        table_chunk::uleb(0x7ff80000, &mut table);
        table.push(2);
        let nan = table_chunk::table_chunk(v, Endianness::Little, &table);
        assert!(LuaModule::parse(&nan).is_err());
        for valid in [&[1, 0, 1, 1, 0][..], &[1, 0, 1, 2, 1][..]] {
            let bytes = table_chunk::table_chunk(v, Endianness::Little, valid);
            let m = LuaModule::parse(&bytes).unwrap();
            assert!(m.decode_function(m.root_index()).is_ok());
        }
    }
}

#[test]
fn table_lists_check_receiver_slots_extended_indices_and_arithmetic_domains() {
    for v in [Version::Lua51, Version::Lua52, Version::Lua53] {
        for (block, valid) in [(0, false), (1, true), (42949673, true), (42949674, false)] {
            let payload = if v == Version::Lua51 {
                block
            } else {
                word(v, Code::Extraarg, &[i64::from(block)])
            };
            assert_eq!(
                decode(v, &[word(v, Code::Setlist, &[0, 1, 0]), payload, ret(v)]).is_ok(),
                valid,
                "{v:?} {block}"
            );
        }
        if v == Version::Lua51 {
            assert!(decode(v, &[word(v, Code::Setlist, &[0, 1, 0]), u32::MAX, ret(v)]).is_err());
        }
    }
    let v = Version::Lua54;
    assert!(decode(
        v,
        &[
            word(v, Code::Setlist, &[0, 1, 255, 1]),
            word(v, Code::Extraarg, &[16777215]),
            ret(v)
        ]
    )
    .is_err());
    assert!(decode(
        v,
        &[
            word(v, Code::Setlist, &[0, 1, 254, 1]),
            word(v, Code::Extraarg, &[16777215]),
            ret(v)
        ]
    )
    .is_ok());
    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        assert!(decode(v, &[word(v, Code::LjTsetm, &[0, 0]), ret(v)]).is_err());
        assert!(decode(v, &[word(v, Code::LjTsetm, &[1, 0]), ret(v)]).is_ok());
    }
}

#[test]
fn legacy_newtable_capacity_bytes_stay_within_signed_vm_arithmetic() {
    let fixtures = [
        (
            Version::Lua51,
            include_bytes!("fixtures/common51.luac").as_slice(),
        ),
        (
            Version::Lua52,
            include_bytes!("fixtures/common52.luac").as_slice(),
        ),
        (
            Version::Lua53,
            include_bytes!("fixtures/common53.luac").as_slice(),
        ),
    ];
    for (version, fixture) in fixtures {
        for (array, hash, expected) in [
            (231, 0, None),
            (0, 231, None),
            (
                232,
                0,
                Some("NEWTABLE array hint exceeds the signed VM domain"),
            ),
            (
                0,
                232,
                Some("NEWTABLE hash hint exceeds the signed VM domain"),
            ),
            (
                255,
                255,
                Some("NEWTABLE array hint exceeds the signed VM domain"),
            ),
        ] {
            let newtable = word(version, Code::Newtable, &[0, array, hash]);
            let result = decode(version, &[newtable, ret(version)]);
            let chunk = patched(fixture, &[newtable]);
            match expected {
                None => {
                    assert!(result.is_ok(), "{version:?} B={array} C={hash}");
                    assert!(chunk.is_ok(), "{version:?} B={array} C={hash}");
                }
                Some(detail) => {
                    for result in [result, chunk] {
                        assert!(
                            matches!(
                                result,
                                Err(LuaDecodeError::Invalid { detail: found, .. }) if found == detail
                            ),
                            "{version:?} B={array} C={hash}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn legacy_open_setlist_checks_the_known_live_count_across_paths() {
    for v in [Version::Lua51, Version::Lua52, Version::Lua53] {
        let list = |block: u32| {
            [
                word(v, Code::Setlist, &[0, 0, 0]),
                if v == Version::Lua51 {
                    block
                } else {
                    word(v, Code::Extraarg, &[i64::from(block)])
                },
            ]
        };
        let overflow = |words: &[u32]| {
            assert!(matches!(
                decode(v, words),
                Err(LuaDecodeError::Invalid { detail, .. })
                    if detail == "open SETLIST index arithmetic overflows its VM domain"
            ));
        };
        // The raw-stream frame initially has 256 slots. Block 42949673 has
        // base 2147483600, leaving only 47 signed-32 indices for open values.
        let high = list(42_949_673);
        overflow(&[high[0], high[1], ret(v)]);
        let safe = list(42_949_668);
        assert!(decode(v, &[safe[0], safe[1], ret(v)]).is_ok());

        let unknown = word(v, Code::Call, &[0, 1, 0]);
        assert!(decode(v, &[unknown, high[0], high[1], ret(v)]).is_ok());
        // A known-high branch remains an overflow witness after joining an
        // open-result branch whose top depends on the callee.
        overflow(&[
            word(v, Code::Test, &[0, 0, 0]),
            word(v, Code::Jmp, &[0, 2]),
            unknown,
            word(v, Code::Jmp, &[0, 0]),
            high[0],
            high[1],
            ret(v),
        ]);
    }
}
