use super::*;

const SOURCES: &[(&str, &[u8])] = &[
    ("51", include_bytes!("../fixtures/locations51.luac")),
    ("52", include_bytes!("../fixtures/locations52.luac")),
    ("53", include_bytes!("../fixtures/locations53.luac")),
    ("54", include_bytes!("../fixtures/locations54.luac")),
    (
        "-luajit",
        include_bytes!("../fixtures/locations-luajit.luac"),
    ),
];

fn probe(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let frames = e.active_lua_frames();
    assert_eq!(frames.len(), 3);
    for (frame, line) in frames.iter().zip([2, 6, 9]) {
        assert_eq!(frame.location.unwrap().line, line);
        assert_eq!(
            frame.location.unwrap().source,
            Some(b"@locations.lua".as_slice())
        );
        assert_eq!(frame.callable >> 64, 6);
        assert_eq!(
            e.runtime.closure_prototype(frame.callable).unwrap(),
            frame.prototype
        );
        let function = e.runtime.module().decode_function(frame.prototype).unwrap();
        let instruction = function.instruction_at(frame.instruction.unwrap()).unwrap();
        assert_eq!(instruction.origin_address(), frame.origin.unwrap());
        assert_eq!(
            e.runtime
                .module()
                .source_location(frame.prototype, instruction.origin_address()),
            frame.location
        );
    }
    assert!(frames[0].frame > frames[1].frame && frames[1].frame > frames[2].frame);
    if e.runtime.module().header().version == Version::Lua54 {
        let f = e
            .runtime
            .module()
            .decode_function(frames[0].prototype)
            .unwrap();
        assert!(f
            .instruction_at(frames[0].instruction.unwrap())
            .unwrap()
            .is_synthetic());
        assert_eq!(
            e.runtime
                .module()
                .source_location(frames[0].prototype, frames[0].instruction.unwrap()),
            None
        );
    }
    assert_eq!(args.len(), 2);
    // A callback snapshot borrows only the module, so the caller can keep it
    // while mutating the environment and constructing an error value.
    let error = e.raise(args[0]);
    assert_eq!(frames[0].location.unwrap().line, 2);
    Err(error)
}

#[test]
fn active_lua_locations_and_failed_helpers_match_native_compiler_call_sites() {
    let oracle: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/locations-native.json")).unwrap();
    for &(suffix, bytes) in SOURCES {
        let m = LuaModule::parse(bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let root = r.load_root().unwrap();
        let left = r.heap.new_table().unwrap();
        let right = r.heap.new_table().unwrap();
        let mt = r.heap.new_table().unwrap();
        let key = r.heap.intern(b"__add").unwrap();
        r.heap.set_metatable(left, mt).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        assert!(e.active_lua_frames().is_empty());
        let callback = e.register_native(probe).unwrap();
        e.runtime.heap.raw_set(mt, key, callback).unwrap();
        let error = e
            .run(root, &[left, right], RunConfig::default())
            .unwrap_err();
        assert_eq!(e.raised_value(&error).unwrap(), Some(left));
        assert!(e.active_lua_frames().is_empty());
        let report = e.runtime.last_failure.as_ref().unwrap();
        let locations: Vec<_> = report
            .frames
            .iter()
            .filter_map(|frame| frame.source_location(&m))
            .map(|location| {
                serde_json::json!([
                    location.line,
                    String::from_utf8(location.source.unwrap().to_vec()).unwrap()
                ])
            })
            .collect();
        assert_eq!(serde_json::Value::Array(locations), oracle[suffix]);
        // A later successful independent run does not retain the failed stack.
        let echo = e.register_native(echo).unwrap();
        assert_eq!(
            e.run(echo, &[TRUE_VALUE], RunConfig::default()).unwrap(),
            [TRUE_VALUE]
        );
        assert!(e.active_lua_frames().is_empty());
        assert!(e.runtime.last_failure.is_none());
        let catcher = e.register_native(catch_locations).unwrap();
        assert_eq!(
            e.run(catcher, &[root, left, right], RunConfig::default())
                .unwrap(),
            [FALSE_VALUE, left]
        );
        assert!(e.runtime.last_failure.is_none());
    }
}

fn catch_locations(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    assert!(e.active_lua_frames().is_empty());
    let error = e.call_function(args[0], &args[1..]).unwrap_err();
    assert!(e.active_lua_frames().is_empty());
    let value = e.raised_value(&error).unwrap().unwrap();
    Ok(vec![FALSE_VALUE, value])
}

fn tail_probe(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let frames = e.active_lua_frames();
    // raised.lua tail-calls mutate; only mutate remains as an active Lua frame.
    assert_eq!(frames.len(), 1);
    assert_eq!(frames[0].location.unwrap().line, 3);
    assert_eq!(
        frames[0].location.unwrap().source,
        Some(b"@raised.lua".as_slice())
    );
    Err(e.raise(args[0]))
}

#[test]
fn completed_tail_callers_do_not_remain_in_active_lua_snapshots() {
    for bytes in [
        include_bytes!("../fixtures/raised51.luac").as_slice(),
        include_bytes!("../fixtures/raised52.luac"),
        include_bytes!("../fixtures/raised53.luac"),
        include_bytes!("../fixtures/raised54.luac"),
        include_bytes!("../fixtures/raised-luajit.luac"),
    ] {
        let m = LuaModule::parse(bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let root = r.load_root().unwrap();
        let target = r.heap.new_table().unwrap();
        let key = r.heap.intern(b"error").unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let callback = e.register_native(tail_probe).unwrap();
        e.runtime
            .heap
            .raw_set(e.runtime.globals(), key, callback)
            .unwrap();
        let error = e
            .run(
                root,
                &[target, TRUE_VALUE, FALSE_VALUE],
                RunConfig::default(),
            )
            .unwrap_err();
        assert_eq!(e.raised_value(&error).unwrap(), Some(FALSE_VALUE));
    }
}
