use super::*;

fn object(e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>, kind: &str, key: bool) -> u128 {
    match kind {
        "nil" => 0,
        "false" => FALSE_VALUE,
        "true" => TRUE_VALUE,
        "integer" => {
            if matches!(
                e.runtime.module().header().version,
                Version::Lua53 | Version::Lua54
            ) {
                int(123)
            } else {
                float(123.0)
            }
        }
        "float" => float(1.25),
        "string" => e
            .runtime
            .heap
            .intern(&vec![if key { b'k' } else { b'v' }; 330])
            .unwrap(),
        "table" => e.runtime.heap.new_table().unwrap(),
        "function" => e.register_native(echo).unwrap(),
        _ => unreachable!(),
    }
}
fn weak_table(e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>, mode: &str) -> u128 {
    let table = e.runtime.heap.new_table().unwrap();
    let mt = e.runtime.heap.new_table().unwrap();
    let key = e.runtime.heap.intern(b"__mode").unwrap();
    let value = match mode {
        "nil" => 0,
        "false" => FALSE_VALUE,
        "number" => float(23.0),
        mode => e.runtime.heap.intern(mode.as_bytes()).unwrap(),
    };
    e.runtime.heap.raw_set(mt, key, value).unwrap();
    e.runtime.heap.set_metatable(table, mt).unwrap();
    table
}

#[test]
fn weak_entries_and_lifetimes_match_all_native_type_root_and_mode_cases() {
    let oracle: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/weak-gc-native.json")).unwrap();
    let mut checked = 0;
    for (suffix, bytes) in [
        ("51", NUMBERS[0]),
        ("52", NUMBERS[1]),
        ("53", NUMBERS[2]),
        ("54", NUMBERS[3]),
        ("-luajit", NUMBERS[4]),
    ] {
        let m = LuaModule::parse(bytes).unwrap();
        for row in oracle[suffix].as_array().unwrap() {
            let mode = row[0].as_str().unwrap();
            let key_type = row[1].as_str().unwrap();
            let value_type = row[2].as_str().unwrap();
            let mask = row[3].as_u64().unwrap();
            let cycle = row[4].as_str().unwrap();
            let r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
            let key = object(&mut e, key_type, true);
            let mut value = object(&mut e, value_type, false);
            if cycle == "self" {
                value = key;
            }
            if cycle == "back" {
                let back = e.runtime.heap.intern(b"back").unwrap();
                e.runtime.heap.raw_set(value, back, key).unwrap();
            }
            let table = weak_table(&mut e, mode);
            e.runtime.heap.raw_set(table, key, value).unwrap();
            let watch = weak_table(&mut e, "v");
            e.runtime.heap.raw_set(watch, int(1), key).unwrap();
            e.runtime.heap.raw_set(watch, int(2), value).unwrap();
            let mut roots = vec![table, watch];
            if mask & 1 != 0 {
                roots.push(key);
            }
            if mask & 2 != 0 {
                roots.push(value);
            }
            for round in 0..2 {
                let before = e.runtime.heap.table_entry_count();
                let stats = e.collect_garbage(&roots).unwrap();
                let key_alive = e.runtime.heap.raw_get(watch, int(1)).unwrap() != 0;
                let value_alive = e.runtime.heap.raw_get(watch, int(2)).unwrap() != 0;
                let expected = &row[5][round];
                assert_eq!(
                    (key_alive, value_alive),
                    (
                        expected[1].as_bool().unwrap(),
                        expected[2].as_bool().unwrap()
                    ),
                    "{suffix} round {round} {row}"
                );
                let entries = expected[0].as_u64().unwrap() as usize;
                if key_alive {
                    assert_eq!(
                        usize::from(e.runtime.heap.raw_get(table, key).unwrap() != 0),
                        entries,
                        "{suffix} round {round} {row}"
                    );
                }
                // The two metatable mode fields (one may be absent), observer
                // entries and optional live back-edge account for every entry.
                let total = usize::from(mode != "nil")
                    + 1
                    + entries
                    + usize::from(key_alive)
                    + usize::from(value_alive)
                    + usize::from(cycle == "back" && value_alive);
                assert_eq!(
                    e.runtime.heap.table_entry_count(),
                    total,
                    "{suffix} round {round} {row}"
                );
                assert_eq!(stats.table_entries_collected, before - total);
            }
            checked += 1;
        }
    }
    assert_eq!(checked, 13_920);
}

#[test]
fn ephemeron_activation_converges_over_long_cross_table_chains() {
    for &bytes in NUMBERS {
        let m = LuaModule::parse(bytes).unwrap();
        let modern = matches!(
            m.header().version,
            Version::Lua52 | Version::Lua53 | Version::Lua54
        );
        for seed in [false, true] {
            let r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
            let keys: Vec<_> = (0..256)
                .map(|_| e.runtime.heap.new_table().unwrap())
                .collect();
            let mut tables = vec![];
            // Reverse construction requires values to activate keys of tables
            // that may already have been traversed. A single pass is insufficient.
            for i in (0..keys.len()).rev() {
                let table = weak_table(&mut e, "k");
                let value = e.runtime.heap.new_table().unwrap();
                e.runtime
                    .heap
                    .raw_set(value, TRUE_VALUE, keys[(i + 1) % keys.len()])
                    .unwrap();
                e.runtime.heap.raw_set(table, keys[i], value).unwrap();
                tables.push(table);
            }
            let roots: Vec<_> = tables
                .iter()
                .copied()
                .chain(seed.then_some(keys[0]))
                .collect();
            e.collect_garbage(&roots).unwrap();
            for &key in &keys {
                assert_eq!(e.runtime.heap.validate(key).is_ok(), seed || !modern);
            }
            if seed {
                // Releasing the only independent seed must clear the modern
                // cycle on the very next collection, not leave sticky marks.
                e.collect_garbage(&tables).unwrap();
                assert_eq!(e.runtime.heap.validate(keys[0]).is_ok(), !modern);
            }
        }
    }
}

use architectura::reference::{BitVector, ReferenceEnvironment, RegisterEnvironment};
const CHECKS: architectura_core::RegisterDesc =
    architectura_core::RegisterDesc::new(architectura_core::RegisterId::system(100, 7), 64);

fn install_global<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    name: &[u8],
    value: u128,
) {
    let key = e.runtime.heap.intern(name).unwrap();
    e.runtime
        .heap
        .raw_set(e.runtime.globals(), key, value)
        .unwrap();
}
fn global<E: ReferenceEnvironment>(e: &mut RuntimeEnvironment<'_, '_, E>, name: &[u8]) -> u128 {
    let key = e.runtime.heap.intern(name).unwrap();
    e.runtime.heap.raw_get(e.runtime.globals(), key).unwrap()
}
fn make_weak<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    _args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let table = e.runtime.heap.new_table().unwrap();
    let mt = e.runtime.heap.new_table().unwrap();
    let key = e.runtime.heap.intern(b"__mode").unwrap();
    let mode = e.runtime.heap.intern(b"k").unwrap();
    e.runtime.heap.raw_set(mt, key, mode).unwrap();
    e.runtime.heap.set_metatable(table, mt).unwrap();
    install_global(e, b"last_weak", table);
    Ok(vec![table])
}
fn install_key<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let key = e.runtime.heap.new_table().unwrap();
    let value = e.runtime.heap.new_table().unwrap();
    let back = e.runtime.heap.intern(b"back").unwrap();
    e.runtime.heap.raw_set(value, back, key).unwrap();
    e.runtime.heap.raw_set(args[0], key, value).unwrap();
    Ok(vec![key])
}
fn flip<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    _args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let table = global(e, b"last_weak");
    let mt = e.runtime.heap.metatable(table).unwrap();
    let key = e.runtime.heap.intern(b"__mode").unwrap();
    let value = e.runtime.heap.intern(b"v").unwrap();
    e.runtime.heap.raw_set(mt, key, value).unwrap();
    Ok(vec![])
}
fn collect_guest<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    _args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    e.collect_garbage(&[])?;
    let modern = matches!(
        e.runtime.module().header().version,
        Version::Lua52 | Version::Lua53 | Version::Lua54
    );
    let table = global(e, b"last_weak");
    let mt = e.runtime.heap.metatable(table).unwrap();
    let key = e.runtime.heap.intern(b"__mode").unwrap();
    let mode = e.runtime.heap.raw_get(mt, key).unwrap();
    let empty = modern || e.runtime.heap.string(mode).unwrap() == b"v";
    // Four global callbacks + the observed weak table + its mode field.
    assert_eq!(
        e.runtime.heap.table_entry_count(),
        6 + if empty { 0 } else { 2 }
    );
    let count = e
        .inner
        .read_register(CHECKS)
        .map_or(0, |value| value.low_u64());
    e.inner.write_register(
        CHECKS,
        &BitVector::from_u64(count + 1, 64).unwrap(),
        architectura_core::RegisterWritePolicy::Default,
    )?;
    Ok(vec![])
}
fn bind_guest<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    collector: NativeCallback<E>,
) {
    for (name, callback) in [
        (
            b"weak_table".as_slice(),
            make_weak::<E> as NativeCallback<E>,
        ),
        (b"install", install_key::<E>),
        (b"flip", flip::<E>),
        (b"collect", collector),
    ] {
        let function = e.register_native(callback).unwrap();
        install_global(e, name, function);
    }
}

const GUESTS: &[(&[u8], u64)] = &[
    (include_bytes!("../fixtures/weak-scope51.luac"), 1),
    (include_bytes!("../fixtures/weak-scope52.luac"), 1),
    (include_bytes!("../fixtures/weak-scope53.luac"), 1),
    (include_bytes!("../fixtures/weak-scope54.luac"), 1),
    (include_bytes!("../fixtures/weak-scope-luajit.luac"), 1),
    (include_bytes!("../fixtures/weak-argument51.luac"), 2),
    (include_bytes!("../fixtures/weak-argument52.luac"), 2),
    (include_bytes!("../fixtures/weak-argument53.luac"), 2),
    (include_bytes!("../fixtures/weak-argument54.luac"), 2),
    (include_bytes!("../fixtures/weak-argument-luajit.luac"), 2),
    (include_bytes!("../fixtures/weak-flip51.luac"), 2),
    (include_bytes!("../fixtures/weak-flip52.luac"), 2),
    (include_bytes!("../fixtures/weak-flip53.luac"), 2),
    (include_bytes!("../fixtures/weak-flip54.luac"), 2),
    (include_bytes!("../fixtures/weak-flip-luajit.luac"), 2),
];

#[test]
fn compiled_weak_collection_respects_scope_parameter_liveness_and_mode_changes() {
    for &(bytes, checks) in GUESTS {
        let m = LuaModule::parse(bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let root = r.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        bind_guest(&mut e, collect_guest);
        let result = e.run(root, &[], RunConfig::default()).unwrap();
        assert_eq!(result, [global(&mut e, b"last_weak")]);
        assert_eq!(e.inner.read_register(CHECKS).unwrap().low_u64(), checks);
    }
}

#[test]
fn pending_finalizers_prevent_both_weak_clearing_and_heap_sweep() {
    let m = LuaModule::parse(NUMBERS[3]).unwrap();
    let r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    let weak = weak_table(&mut e, "v");
    let value = e.runtime.heap.new_table().unwrap();
    let mt = e.runtime.heap.new_table().unwrap();
    let gc = e.runtime.heap.intern(b"__gc").unwrap();
    e.runtime.heap.raw_set(mt, gc, FALSE_VALUE).unwrap();
    e.runtime.heap.set_metatable(value, mt).unwrap();
    e.runtime.heap.raw_set(weak, TRUE_VALUE, value).unwrap();
    let before = (
        e.runtime.heap.object_count(),
        e.runtime.heap.table_entry_count(),
    );
    assert!(e.collect_garbage(&[weak]).is_err());
    assert_eq!(
        e.runtime.last_error,
        Some(RuntimeError::UnsupportedCollection)
    );
    assert_eq!(
        (
            e.runtime.heap.object_count(),
            e.runtime.heap.table_entry_count()
        ),
        before
    );
    assert_eq!(e.runtime.heap.raw_get(weak, TRUE_VALUE).unwrap(), value);
    e.collect_garbage(&[weak, value]).unwrap();
    assert_eq!(e.runtime.heap.raw_get(weak, TRUE_VALUE).unwrap(), value);
    e.runtime.heap.raw_set(mt, gc, 0).unwrap();
    e.collect_with_finalizers(&[weak], RunConfig::default())
        .unwrap();
    e.collect_garbage(&[weak]).unwrap();
    assert_eq!(e.runtime.heap.raw_get(weak, TRUE_VALUE).unwrap(), 0);
    assert!(e.runtime.heap.validate(value).is_err());
}

use architectura::reference::{
    FaultInjectingEnvironment, MemoryAccessKind, MemoryEnvironment, NthMemoryFault,
};
fn slot<E: MemoryEnvironment>(memory: &mut E, address: u64) -> u128 {
    let request = architectura_core::MemoryAccessRequest::new(
        LUA_STATE_SPACE,
        64,
        128,
        8,
        architectura_core::MemoryEndian::Little,
    );
    let bits = memory
        .load_memory(&BitVector::from_u64(address, 64).unwrap(), &request)
        .unwrap();
    u128::from(bits.low_u64()) | u128::from(bits.limbs()[1]) << 64
}
fn refusing_clear(
    e: &mut RuntimeEnvironment<'_, '_, FaultInjectingEnvironment<ConcreteEnvironment>>,
    _args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let frame = e.active_lua_frames()[0].clone();
    let f = e.runtime.module().decode_function(frame.prototype).unwrap();
    let a = f
        .instruction_at(frame.instruction.unwrap())
        .unwrap()
        .instruction()
        .a()
        .unwrap();
    let first = frame.frame + u64::from(a + 1) * 16;
    let old = slot(&mut e.inner, first + 16);
    assert_ne!(old, 0, "fixture must initialize more than one dead slot");
    let before = (
        e.runtime.heap.object_count(),
        e.runtime.heap.table_entry_count(),
    );
    let ordinal = e.inner.selected_accesses() + 2;
    e.inner.write_register(
        CHECKS,
        &BitVector::from_u64(ordinal as u64, 64).unwrap(),
        architectura_core::RegisterWritePolicy::Default,
    )?;
    let result = e.collect_garbage(&[]);
    assert_eq!(
        slot(&mut e.inner, first),
        0,
        "the completed nil prefix is visible"
    );
    if result.is_err() {
        assert_eq!(
            (
                e.runtime.heap.object_count(),
                e.runtime.heap.table_entry_count()
            ),
            before
        );
        assert_eq!(slot(&mut e.inner, first + 16), old);
        e.runtime.heap.validate(old).unwrap();
    } else {
        assert_eq!(slot(&mut e.inner, first + 16), 0);
    }
    result.map(|_| vec![])
}

#[test]
fn refusing_dead_slot_clears_preserve_heap_and_weak_entries_after_the_completed_prefix() {
    use std::num::NonZeroUsize;
    let bytes = include_bytes!("../fixtures/weak-scope54.luac");
    let m = LuaModule::parse(bytes).unwrap();
    let fault = architectura_core::FaultKind::software("WEAK_GC_CLEAR_STORE");
    let mut ordinal = 1_000_000;
    for inject in [false, true] {
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let root = r.load_root().unwrap();
        let inner = FaultInjectingEnvironment::new(
            ConcreteEnvironment::new(),
            NthMemoryFault::stores(NonZeroUsize::new(ordinal).unwrap(), fault),
        );
        let mut e = RuntimeEnvironment::new(inner, r);
        bind_guest(&mut e, refusing_clear);
        let result = e.run(root, &[], RunConfig::default());
        if inject {
            let error = result.unwrap_err();
            assert_eq!(
                error,
                EnvironmentError::architectural_memory_fault(
                    fault,
                    MemoryAccessKind::Store,
                    ordinal
                )
            );
            assert_eq!(e.runtime.last_failure.as_ref().unwrap().error, error);
        } else {
            result.unwrap();
            ordinal = e.inner.read_register(CHECKS).unwrap().low_u64() as usize;
            assert!(ordinal > 2);
        }
    }
}

#[test]
fn weak_mode_changes_do_not_keep_sticky_marks_or_resurrect_cleared_entries() {
    for &bytes in NUMBERS {
        let m = LuaModule::parse(bytes).unwrap();
        let r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let table = weak_table(&mut e, "k");
        let key = e.runtime.heap.new_table().unwrap();
        let value = e.runtime.heap.new_table().unwrap();
        e.runtime.heap.raw_set(table, key, value).unwrap();
        e.collect_garbage(&[table, key]).unwrap();
        let mt = e.runtime.heap.metatable(table).unwrap();
        let field = e.runtime.heap.intern(b"__mode").unwrap();
        let strong = e.runtime.heap.intern(b"").unwrap();
        e.runtime.heap.raw_set(mt, field, strong).unwrap();
        e.collect_garbage(&[table]).unwrap();
        assert_eq!(e.runtime.heap.raw_get(table, key).unwrap(), value);
        let both = e.runtime.heap.intern(b"kv").unwrap();
        e.runtime.heap.raw_set(mt, field, both).unwrap();
        e.collect_garbage(&[table, key]).unwrap();
        assert_eq!(e.runtime.heap.raw_get(table, key).unwrap(), 0);
        assert!(e.runtime.heap.validate(value).is_err());
        let strong = e.runtime.heap.intern(b"").unwrap();
        e.runtime.heap.raw_set(mt, field, strong).unwrap();
        e.collect_garbage(&[table, key]).unwrap();
        assert_eq!(e.runtime.heap.raw_get(table, key).unwrap(), 0);
    }
}

#[test]
fn weak_clearing_releases_table_entry_quota_on_a_live_table() {
    let m = LuaModule::parse(NUMBERS[3]).unwrap();
    let r = LuaRuntime::new(
        &m,
        HeapLimits {
            table_entries: 2,
            ..HeapLimits::default()
        },
    )
    .unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    let table = weak_table(&mut e, "v");
    let value = e.runtime.heap.new_table().unwrap();
    e.runtime.heap.raw_set(table, TRUE_VALUE, value).unwrap();
    assert_eq!(
        e.runtime.heap.raw_set(table, FALSE_VALUE, TRUE_VALUE),
        Err(RuntimeError::TableEntryLimit)
    );
    let stats = e.collect_garbage(&[table]).unwrap();
    assert_eq!(stats.table_entries_collected, 1);
    assert_eq!(e.runtime.heap.table_entry_count(), 1);
    e.runtime
        .heap
        .raw_set(table, FALSE_VALUE, TRUE_VALUE)
        .unwrap();
    e.collect_garbage(&[table]).unwrap();
    assert_eq!(
        e.runtime.heap.raw_get(table, FALSE_VALUE).unwrap(),
        TRUE_VALUE
    );
}
