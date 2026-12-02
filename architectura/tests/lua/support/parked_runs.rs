use super::*;
use architectura::reference::{
    BitVector, MemoryEnvironment, ReferenceEnvironment, RegisterEnvironment,
};
use architectura_core::{MemoryAccessRequest, MemoryEndian};

fn finish(e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>) -> Vec<u128> {
    for _ in 0..10_000 {
        match e.resume_run(1).unwrap() {
            RunProgress::Pending => {}
            RunProgress::Returned(values) => return values,
            other => panic!("unexpected progress: {other:?}"),
        }
    }
    panic!("cooperative run did not finish")
}

#[test]
fn parked_runs_keep_disjoint_frames_and_gc_roots() {
    let module = LuaModule::parse(NUMBERS[2]).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    let first = RunConfig::default();
    let second = RunConfig {
        frame_base: 0x200_0000,
        ..first
    };
    assert_eq!(
        e.start_run(entry, &[], first, 1).unwrap(),
        RunProgress::Pending
    );
    let marker = BitVector::from_u128(0x1234_5678_9abc_def0, 128).unwrap();
    e.inner.set_register(LUA_MOD_TEMP, marker.clone()).unwrap();
    let first_id = e.park_run().unwrap();
    assert!(matches!(
        e.start_run(entry, &[], first, 1),
        Err(EnvironmentError::Failure { .. })
    ));
    assert_eq!(
        e.start_run(entry, &[], second, 1).unwrap(),
        RunProgress::Pending
    );
    let second_id = e.park_run().unwrap();
    e.collect_garbage(&[]).unwrap();
    e.runtime.heap.validate(entry).unwrap();
    e.select_run(first_id).unwrap();
    assert_eq!(e.inner.read_register(LUA_MOD_TEMP).unwrap(), marker);
    assert!(e.select_run(second_id).is_err());
    let first_values = finish(&mut e);
    e.select_run(second_id).unwrap();
    let second_values = finish(&mut e);
    assert_eq!(first_values, second_values);
    assert_eq!(first_values.len(), 9);
    assert!(e.select_run(first_id).is_err());
}

#[test]
fn parked_guest_frame_retains_new_table_through_collection() {
    let source = NUMBERS[2];
    let original = LuaModule::parse(source).unwrap();
    let v = Version::Lua53;
    let bytes = patch_functions(
        source,
        &[(
            original.root_index(),
            vec![
                word(v, Code::Newtable, &[0, 0, 0]),
                word(v, Code::Return, &[0, 2]),
            ],
        )],
    );
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    let config = RunConfig::default();
    let request = MemoryAccessRequest::new(LUA_STATE_SPACE, 64, 128, 8, MemoryEndian::Little);
    assert_eq!(
        e.start_run(entry, &[], config, 1).unwrap(),
        RunProgress::Pending
    );
    let mut table = None;
    for _ in 0..1000 {
        if let Ok(value) = e.inner.load_memory(
            &BitVector::from_u64(config.frame_base, 64).unwrap(),
            &request,
        ) {
            let value = u128::from(value.low_u64()) | u128::from(value.limbs()[1]) << 64;
            if value >> 64 == 5 {
                table = Some(value);
                break;
            }
        }
        assert_eq!(e.resume_run(1).unwrap(), RunProgress::Pending);
    }
    let table = table.expect("NEWTABLE did not publish R0");
    let id = e.park_run().unwrap();
    e.collect_garbage(&[]).unwrap();
    e.runtime.heap.validate(table).unwrap();
    e.select_run(id).unwrap();
    assert_eq!(finish(&mut e), vec![table]);
}

fn yield_arguments<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    arguments: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    Err(e.yield_current(arguments))
}

#[test]
fn parked_yielded_native_call_survives_collection_and_resumption() {
    let module = LuaModule::parse(NUMBERS[2]).unwrap();
    let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    let callback = e
        .register_native(yield_arguments::<ConcreteEnvironment>)
        .unwrap();
    let table = e.runtime.heap.new_table().unwrap();
    assert_eq!(
        e.start_run(callback, &[table], RunConfig::default(), 100)
            .unwrap(),
        RunProgress::Yielded(vec![table])
    );
    let id = e.park_run().unwrap();
    assert!(e.start_run(callback, &[], RunConfig::default(), 1).is_err());
    e.collect_garbage(&[]).unwrap();
    e.runtime.heap.validate(callback).unwrap();
    e.runtime.heap.validate(table).unwrap();
    e.select_run(id).unwrap();
    assert_eq!(
        e.resume_yielded(&[table], 100).unwrap(),
        RunProgress::Returned(vec![table])
    );
}
