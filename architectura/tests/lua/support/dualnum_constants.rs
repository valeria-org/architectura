use super::*;
use flua::Endianness;

fn uleb(mut value: u64, out: &mut Vec<u8>) {
    loop {
        let byte = value as u8 & 127;
        value >>= 7;
        out.push(byte | if value == 0 { 0 } else { 128 });
        if value == 0 {
            return;
        }
    }
}

fn chunk(
    v: Version,
    order: Endianness,
    fr2: bool,
    code: Code,
    field: i64,
    number: Option<(u64, bool)>,
) -> Vec<u8> {
    let mut proto = vec![0, 0, 8, 0, 0, u8::from(number.is_some()), 2];
    for instruction in [word(v, code, &[0, field]), word(v, Code::LjRet1, &[0, 2])] {
        proto.extend(if order == Endianness::Little {
            instruction.to_le_bytes()
        } else {
            instruction.to_be_bytes()
        });
    }
    if let Some((bits, integer)) = number {
        uleb(
            (u64::from(bits as u32) << 1) | u64::from(!integer),
            &mut proto,
        );
        if !integer {
            uleb(bits >> 32, &mut proto);
        }
    }
    let flags = 2
        | u8::from(order == Endianness::Big)
        | if fr2 { 8 } else { 0 }
        | if v == Version::LuaJit21BitOps { 16 } else { 0 };
    let mut bytes = vec![0x1b, b'L', b'J', 2, flags];
    uleb(proto.len() as u64, &mut bytes);
    bytes.extend(proto);
    bytes.push(0);
    bytes
}

#[test]
fn luajit_serialized_integer_constants_follow_the_selected_numeric_profile() {
    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        for order in [Endianness::Little, Endianness::Big] {
            for fr2 in [false, true] {
                for n in [i32::MIN, -1, 0, 1, i32::MAX] {
                    let bytes = chunk(
                        v,
                        order,
                        fr2,
                        Code::LjKnum,
                        0,
                        Some((n as u32 as u64, true)),
                    );
                    let module = LuaModule::parse(&bytes).unwrap();
                    let constant = &module.constants(module.root_index()).unwrap().numbers[0];
                    assert_eq!(*constant, LuaConstant::JitInteger(n));
                    assert_eq!(constant.boxed_bits(), Some(float(f64::from(n))));
                    assert_eq!(constant.boxed_bits_luajit(true), Some(int(i64::from(n))));
                    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
                    let entry = runtime.load_root().unwrap();
                    let mut environment =
                        RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
                    for dualnum in [false, true] {
                        environment.luajit_dualnum = dualnum;
                        assert_eq!(
                            environment.run(entry, &[], RunConfig::default()).unwrap(),
                            [if dualnum {
                                int(i64::from(n))
                            } else {
                                float(f64::from(n))
                            }]
                        );
                    }
                }
                for n in [i16::MIN, -1, 0, 1, i16::MAX] {
                    let bytes = chunk(v, order, fr2, Code::LjKshort, i64::from(n as u16), None);
                    let module = LuaModule::parse(&bytes).unwrap();
                    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
                    let entry = runtime.load_root().unwrap();
                    let mut environment =
                        RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
                    for dualnum in [false, true] {
                        environment.luajit_dualnum = dualnum;
                        assert_eq!(
                            environment.run(entry, &[], RunConfig::default()).unwrap(),
                            [if dualnum {
                                int(i64::from(n))
                            } else {
                                float(f64::from(n))
                            }]
                        );
                    }
                }
                for number in [-0.0f64, 7.0] {
                    let bytes = chunk(
                        v,
                        order,
                        fr2,
                        Code::LjKnum,
                        0,
                        Some((number.to_bits(), false)),
                    );
                    let module = LuaModule::parse(&bytes).unwrap();
                    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
                    let entry = runtime.load_root().unwrap();
                    let mut environment =
                        RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
                    environment.luajit_dualnum = true;
                    assert_eq!(
                        environment.run(entry, &[], RunConfig::default()).unwrap(),
                        [float(number)]
                    );
                }
            }
        }
    }
}

#[test]
fn luajit_template_integers_keep_their_build_dependent_tags() {
    let mut template = Vec::new();
    uleb(1, &mut template); // KGC_TAB
    uleb(2, &mut template); // two array values, starting at key zero
    uleb(1, &mut template); // one hash entry
    uleb(3, &mut template); // integer -5
    uleb(-5i32 as u32 as u64, &mut template);
    uleb(4, &mut template); // explicit double 2.5
    uleb(2.5f64.to_bits() as u32 as u64, &mut template);
    uleb(2.5f64.to_bits() >> 32, &mut template);
    uleb(3, &mut template); // integer key 7
    uleb(7, &mut template);
    uleb(3, &mut template); // integer value -9
    uleb(-9i32 as u32 as u64, &mut template);

    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        for order in [Endianness::Little, Endianness::Big] {
            for fr2 in [false, true] {
                let bytes = if fr2 {
                    table_chunk::table_chunk(v, order, &template)
                } else {
                    table_chunk::table_chunk_with_layout(v, order, false, &template)
                };
                let module = LuaModule::parse(&bytes).unwrap();
                let LuaConstant::Table(parsed) =
                    &module.constants(module.root_index()).unwrap().values[0]
                else {
                    panic!("expected table template");
                };
                assert_eq!(parsed.array[0], LuaConstant::JitInteger(-5));
                assert_eq!(parsed.hash[0].0, LuaConstant::JitInteger(7));
                assert_eq!(parsed.hash[0].1, LuaConstant::JitInteger(-9));
                let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
                let entry = runtime.load_root().unwrap();
                let mut environment = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
                for dualnum in [false, true] {
                    environment.luajit_dualnum = dualnum;
                    let result = environment.run(entry, &[], RunConfig::default()).unwrap();
                    let table = result[0];
                    assert_eq!(
                        environment.runtime.heap.raw_get(table, int(0)).unwrap(),
                        if dualnum { int(-5) } else { float(-5.0) }
                    );
                    assert_eq!(
                        environment.runtime.heap.raw_get(table, int(1)).unwrap(),
                        float(2.5)
                    );
                    assert_eq!(
                        environment.runtime.heap.raw_get(table, int(7)).unwrap(),
                        if dualnum { int(-9) } else { float(-9.0) }
                    );
                }
            }
        }
    }
}

#[test]
fn luajit_integer_upvalue_constants_follow_the_build_profile() {
    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        for order in [Endianness::Little, Endianness::Big] {
            for fr2 in [false, true] {
                let mut root = vec![0, 0, 3, 1, 0, 1, 3];
                for instruction in [
                    word(v, Code::LjUsetn, &[0, 0]),
                    word(v, Code::LjUget, &[0, 0]),
                    word(v, Code::LjRet1, &[0, 2]),
                ] {
                    root.extend(if order == Endianness::Little {
                        instruction.to_le_bytes()
                    } else {
                        instruction.to_be_bytes()
                    });
                }
                root.extend(if order == Endianness::Little {
                    0u16.to_le_bytes()
                } else {
                    0u16.to_be_bytes()
                });
                uleb(u64::from((-23i32) as u32) << 1, &mut root);
                let flags = 2
                    | u8::from(order == Endianness::Big)
                    | if fr2 { 8 } else { 0 }
                    | if v == Version::LuaJit21BitOps { 16 } else { 0 };
                let mut bytes = vec![0x1b, b'L', b'J', 2, flags];
                uleb(root.len() as u64, &mut bytes);
                bytes.extend(&root);
                bytes.push(0);
                let module = LuaModule::parse(&bytes).unwrap();
                let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
                let entry = runtime.load_root().unwrap();
                let mut environment = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
                for dualnum in [false, true] {
                    environment.luajit_dualnum = dualnum;
                    assert_eq!(
                        environment.run(entry, &[], RunConfig::default()).unwrap(),
                        [if dualnum { int(-23) } else { float(-23.0) }]
                    );
                }
            }
        }
    }
}
