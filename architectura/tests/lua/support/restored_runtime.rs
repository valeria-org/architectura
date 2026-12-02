use super::*;

fn snapshot(source: &[u8]) -> (Vec<u8>, Vec<u8>, usize, u32) {
    let version = LuaModule::parse(source).unwrap().header().version;
    let original_loop = word(version, Code::LjLoop, &[0, 0]);
    let original = patched_root(source, |_| {
        vec![
            original_loop,
            word(version, Code::LjKshort, &[0, 17]),
            word(version, Code::LjRet1, &[0, 2]),
        ]
    });
    let module = LuaModule::parse(&original).unwrap();
    let root = module.root_index();
    let code = module.prototypes()[root].code_offset();
    let mut captured = original.clone();
    captured[code..code + 4].copy_from_slice(&word(version, Code::LjJloop, &[0, 7]).to_le_bytes());
    (original, captured, root, original_loop)
}

fn mutation_during_run(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    _: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let root = e.runtime.module().root_index();
    assert!(e
        .runtime
        .install_interpreter_snapshot(root, None, &[])
        .is_err());
    assert!(e
        .runtime
        .install_interpreter_snapshots(&[InterpreterSnapshot {
            prototype: root,
            header_word: None,
            trace_starts: &[],
        }])
        .is_err());
    assert!(e.runtime.replace_interpreter_snapshots(&[]).is_err());
    assert_eq!(
        e.runtime.clear_interpreter_snapshot(root),
        Err(RuntimeError::InvalidFrameState)
    );
    Ok(vec![])
}

fn two_prototype_snapshot(source: &[u8], ids: [u16; 2]) -> (Vec<u8>, [usize; 2], u32) {
    let module = LuaModule::parse(source).unwrap();
    let root = module.root_index();
    let child = module
        .prototypes()
        .iter()
        .enumerate()
        .find(|(index, p)| *index != root && p.instructions().len() >= 2)
        .map(|(index, _)| index)
        .unwrap();
    let version = module.header().version;
    let original = word(version, Code::LjLoop, &[0, 0]);
    let mut captured = source.to_vec();
    for (index, id) in [root, child].into_iter().zip(ids) {
        let prototype = &module.prototypes()[index];
        let start = prototype.code_offset();
        for position in 0..prototype.instructions().len() {
            let instruction = if position == 0 {
                word(version, Code::LjJloop, &[0, i64::from(id)])
            } else {
                word(version, Code::LjRet0, &[0, 1])
            };
            captured[start + position * 4..start + position * 4 + 4]
                .copy_from_slice(&instruction.to_le_bytes());
        }
    }
    (captured, [root, child], original)
}

#[test]
fn captured_luajit_snapshot_group_is_atomic_and_owns_ids_across_prototypes() {
    for source in [
        &include_bytes!("../fixtures/common-luajit.luac")[..],
        &include_bytes!("../fixtures/bitops-luajit.luac")[..],
    ] {
        let (captured, [root, child], original) = two_prototype_snapshot(source, [7, 8]);
        let module = LuaModule::parse(&captured).unwrap();
        let mut first = vec![(7, original), (8, original)];
        first.extend((9..109).map(|id| (id, 0)));
        let second = [(8, original), (7, original)];
        let group = [
            InterpreterSnapshot {
                prototype: root,
                header_word: None,
                trace_starts: &first,
            },
            InterpreterSnapshot {
                prototype: child,
                header_word: None,
                trace_starts: &second,
            },
        ];
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        assert!(runtime
            .install_interpreter_snapshots(&[group[0], group[0]])
            .is_err());
        assert!(runtime
            .install_interpreter_snapshots(&[
                group[0],
                InterpreterSnapshot {
                    trace_starts: &[(8, word(module.header().version, Code::LjIterl, &[0, -1]))],
                    ..group[1]
                },
            ])
            .is_err());
        assert!(RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime)
            .run(entry, &[], RunConfig::default())
            .is_err());

        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        runtime.install_interpreter_snapshots(&group).unwrap();
        assert!(runtime
            .install_interpreter_snapshots(&[
                group[0],
                InterpreterSnapshot {
                    trace_starts: &[(8, word(module.header().version, Code::LjIterl, &[0, -1]))],
                    ..group[1]
                },
            ])
            .is_err());
        assert!(runtime
            .replace_interpreter_snapshots(&[
                group[0],
                InterpreterSnapshot {
                    trace_starts: &[(8, word(module.header().version, Code::LjIterl, &[0, -1]))],
                    ..group[1]
                },
            ])
            .is_err());
        let entry = runtime.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let exact = RunConfig {
            decoded_rows: module.prototypes()[root].instructions().len(),
            ..RunConfig::default()
        };
        assert_eq!(e.run(entry, &[], exact).unwrap(), Vec::<u128>::new());
        e.runtime.replace_interpreter_snapshots(&[]).unwrap();
        assert!(e.run(entry, &[], RunConfig::default()).is_err());
        e.runtime.replace_interpreter_snapshots(&group).unwrap();
        assert_eq!(
            e.run(entry, &[], RunConfig::default()).unwrap(),
            Vec::<u128>::new()
        );

        let (shared, [root, child], original) = two_prototype_snapshot(source, [7, 7]);
        let module = LuaModule::parse(&shared).unwrap();
        let shared_start = [(7, original)];
        let group = [
            InterpreterSnapshot {
                prototype: root,
                header_word: None,
                trace_starts: &shared_start,
            },
            InterpreterSnapshot {
                prototype: child,
                header_word: None,
                trace_starts: &shared_start,
            },
        ];
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let error = runtime.install_interpreter_snapshots(&group).unwrap_err();
        assert!(matches!(
            error,
            LuaDecodeError::Invalid {
                detail: "LuaJIT trace ID patches multiple prototypes",
                ..
            }
        ));
        runtime
            .install_interpreter_snapshot(root, None, &shared_start)
            .unwrap();
        assert!(runtime
            .install_interpreter_snapshot(child, None, &shared_start)
            .is_err());
        runtime.replace_interpreter_snapshots(&[group[1]]).unwrap();
        let entry = runtime.load_root().unwrap();
        assert!(RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime)
            .run(entry, &[], RunConfig::default())
            .is_err());

        let (captured, [root, child], original) = two_prototype_snapshot(source, [8, 7]);
        let module = LuaModule::parse(&captured).unwrap();
        let prototype = &module.prototypes()[root];
        let frame = i64::from(prototype.max_stack_size);
        let (base, traced) = if prototype.is_vararg {
            (Code::LjFuncv, Code::LjJfuncv)
        } else {
            (Code::LjFuncf, Code::LjJfuncf)
        };
        let header = word(module.header().version, traced, &[frame, 7]);
        let root_starts = [
            (8, original),
            (7, word(module.header().version, base, &[frame])),
        ];
        let child_starts = [(7, original)];
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let error = runtime
            .install_interpreter_snapshots(&[
                InterpreterSnapshot {
                    prototype: root,
                    header_word: Some(header),
                    trace_starts: &root_starts,
                },
                InterpreterSnapshot {
                    prototype: child,
                    header_word: None,
                    trace_starts: &child_starts,
                },
            ])
            .unwrap_err();
        assert!(matches!(
            error,
            LuaDecodeError::Invalid {
                detail: "LuaJIT trace ID patches multiple prototypes",
                ..
            }
        ));
    }
}

#[test]
fn captured_luajit_body_runs_as_validated_interpreter_snapshot() {
    for source in [
        NUMBERS[4],
        &include_bytes!("../fixtures/bitops-luajit.luac")[..],
    ] {
        let (original, captured, root, start) = snapshot(source);
        let expected = {
            let module = LuaModule::parse(&original).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime)
                .run(entry, &[], RunConfig::default())
                .unwrap()
        };
        let mut interpreted = original.clone();
        let original_module = LuaModule::parse(&original).unwrap();
        let code = original_module.prototypes()[root].code_offset();
        interpreted[code..code + 4].copy_from_slice(
            &word(original_module.header().version, Code::LjIloop, &[0, 0]).to_le_bytes(),
        );
        let interpreted_module = LuaModule::parse(&interpreted).unwrap();
        let mut interpreted_runtime =
            LuaRuntime::new(&interpreted_module, HeapLimits::default()).unwrap();
        let interpreted_entry = interpreted_runtime.load_root().unwrap();
        assert_eq!(
            RuntimeEnvironment::new(ConcreteEnvironment::new(), interpreted_runtime)
                .run(interpreted_entry, &[], RunConfig::default())
                .unwrap(),
            expected
        );
        let module = LuaModule::parse(&captured).unwrap();
        assert!(module.decode_function(root).is_err());
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        runtime
            .install_interpreter_snapshot(root, None, &[(7, start)])
            .unwrap();
        let entry = runtime.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        assert_eq!(e.run(entry, &[], RunConfig::default()).unwrap(), expected);
        assert_eq!(e.run(entry, &[], RunConfig::default()).unwrap(), expected);
        let small = RunConfig {
            decoded_rows: 1,
            ..RunConfig::default()
        };
        assert!(matches!(
            e.run(entry, &[], small),
            Err(EnvironmentError::Failure { surface, .. }) if surface == "Lua function admission"
        ));
        assert_eq!(e.run(entry, &[], RunConfig::default()).unwrap(), expected);
    }
}

#[test]
fn captured_luajit_header_and_failed_replacement_preserve_runtime_snapshot() {
    let (_, captured, root, start) = snapshot(NUMBERS[4]);
    let module = LuaModule::parse(&captured).unwrap();
    let prototype = &module.prototypes()[root];
    let version = module.header().version;
    let frame = i64::from(prototype.max_stack_size);
    let (base, traced) = if prototype.is_vararg {
        (Code::LjFuncv, Code::LjJfuncv)
    } else {
        (Code::LjFuncf, Code::LjJfuncf)
    };
    let header = word(version, traced, &[frame, 9]);
    let saved_header = word(version, base, &[frame]);
    let starts = [(7, start), (9, saved_header)];
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    runtime
        .install_interpreter_snapshot(root, Some(header), &starts)
        .unwrap();
    let entry = runtime.load_root().unwrap();
    assert!(runtime
        .install_interpreter_snapshot(root, Some(word(version, traced, &[frame, 0])), &starts)
        .is_err());
    assert!(runtime
        .install_interpreter_snapshot(
            root,
            Some(header),
            &[
                (7, word(version, Code::LjIterl, &[3, -1])),
                (9, saved_header)
            ],
        )
        .is_err());
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    assert_eq!(
        e.run(entry, &[], RunConfig::default()).unwrap(),
        vec![float(17.0)]
    );
    let callback = e.register_native(mutation_during_run).unwrap();
    e.run(callback, &[], RunConfig::default()).unwrap();
    assert_eq!(
        e.run(entry, &[], RunConfig::default()).unwrap(),
        vec![float(17.0)]
    );
    e.runtime.clear_interpreter_snapshot(root).unwrap();
    assert!(e.run(entry, &[], RunConfig::default()).is_err());
    e.runtime
        .install_interpreter_snapshot(root, Some(header), &starts)
        .unwrap();
    assert_eq!(
        e.run(entry, &[], RunConfig::default()).unwrap(),
        vec![float(17.0)]
    );
}

#[test]
fn captured_luajit_numeric_loop_replays_j_and_i_patch_forms() {
    let source = NUMBERS[4];
    let version = LuaModule::parse(source).unwrap().header().version;
    let fori = word(version, Code::LjFori, &[0, 2]);
    let forl = word(version, Code::LjForl, &[0, -2]);
    let original = patched_root(source, |_| {
        vec![
            word(version, Code::LjKshort, &[0, 1]),
            word(version, Code::LjKshort, &[1, 3]),
            word(version, Code::LjKshort, &[2, 1]),
            fori,
            word(version, Code::LjLoop, &[0, 0]),
            forl,
            word(version, Code::LjRet1, &[3, 2]),
        ]
    });
    let expected = {
        let module = LuaModule::parse(&original).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        RuntimeEnvironment::new(coercion::Environment::default(), runtime)
            .run(entry, &[], RunConfig::default())
            .unwrap()
    };
    let module = LuaModule::parse(&original).unwrap();
    let root = module.root_index();
    let code = module.prototypes()[root].code_offset();
    let mut captured = original.clone();
    captured[code + 12..code + 16]
        .copy_from_slice(&word(version, Code::LjJfori, &[0, 2]).to_le_bytes());
    captured[code + 20..code + 24]
        .copy_from_slice(&word(version, Code::LjJforl, &[0, 7]).to_le_bytes());
    let module = LuaModule::parse(&captured).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    assert!(runtime
        .install_interpreter_snapshot(root, None, &[])
        .is_err());
    runtime
        .install_interpreter_snapshot(root, None, &[(7, forl)])
        .unwrap();
    let entry = runtime.load_root().unwrap();
    let mut e = RuntimeEnvironment::new(coercion::Environment::default(), runtime);
    assert_eq!(e.run(entry, &[], RunConfig::default()).unwrap(), expected);
}

#[test]
fn captured_luajit_fixed_return_trace_starts_replay_in_the_interpreter() {
    for source in [
        NUMBERS[4],
        &include_bytes!("../fixtures/bitops-luajit.luac")[..],
    ] {
        let version = LuaModule::parse(source).unwrap().header().version;
        for (return_word, expected) in [
            (word(version, Code::LjRet, &[0, 2]), vec![float(17.0)]),
            (word(version, Code::LjRet0, &[0, 1]), vec![]),
            (word(version, Code::LjRet1, &[0, 2]), vec![float(17.0)]),
        ] {
            let original = patched_root(source, |_| {
                vec![word(version, Code::LjKshort, &[0, 17]), return_word]
            });
            let original_module = LuaModule::parse(&original).unwrap();
            let root = original_module.root_index();
            let code = original_module.prototypes()[root].code_offset();
            let mut captured = original.clone();
            captured[code + 4..code + 8]
                .copy_from_slice(&word(version, Code::LjJloop, &[8, 7]).to_le_bytes());
            let module = LuaModule::parse(&captured).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            runtime
                .install_interpreter_snapshot(root, None, &[(7, return_word)])
                .unwrap();
            let entry = runtime.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            assert_eq!(e.run(entry, &[], RunConfig::default()).unwrap(), expected);
        }
    }
}
