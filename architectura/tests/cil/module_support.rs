//! Per-method context over the two committed fixtures.
//!
//! These drive `CilModule` the way the evaluation-stack normalizer will:
//! choose a mode, admit a body, and read one typed slot per argument and
//! local. Assertions are about the answers, not about `cildec` not panicking;
//! that is `cildec`'s own job.

use architectura::cil::cildec::Type;
use architectura::cil::{
    pointer_bits, CilModule, CilModuleError, StackType, UnsupportedBody, CIL32, CIL64,
};
use architectura_core::mode::CpuMode;

fn fixture(name: &str) -> Vec<u8> {
    let path = format!(
        "{}/tests/cil/fixtures/{name}.dll",
        env!("CARGO_MANIFEST_DIR")
    );
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"))
}

fn only_method(
    module: &CilModule<'_>,
    name: &str,
) -> architectura::cil::cildec::Rid<architectura::cil::cildec::marker::MethodDef> {
    let rids = module.methods_named(name);
    assert_eq!(rids.len(), 1, "expected exactly one method named {name}");
    rids[0]
}

#[test]
fn anycpu_images_leave_the_mode_to_the_caller() {
    let bytes = fixture("Features");
    let module = CilModule::parse(&bytes).expect("parse");
    assert_eq!(
        module.forced_mode(),
        None,
        "the SDK builds AnyCPU by default"
    );
    assert_eq!(module.mode(CIL32), Ok(CIL32));
    assert_eq!(module.mode(CIL64), Ok(CIL64));
    assert!(matches!(
        module.mode(CpuMode(9)),
        Err(CilModuleError::Mode { forced: None, .. })
    ));
    assert!(
        module.diagnostics().is_empty(),
        "a fresh SDK image is spec-clean"
    );
}

#[test]
fn a_static_method_has_typed_arguments_and_locals() {
    let bytes = fixture("Features");
    let module = CilModule::parse(&bytes).expect("parse");
    let rid = only_method(&module, "FirstByte");

    for mode in [CIL32, CIL64] {
        let ptr = pointer_bits(mode).unwrap();
        let body = module.method_body(rid, mode).expect("FirstByte has a body");
        let method = &body.method;
        assert_eq!(method.name, "FirstByte");
        assert!(!method.has_implicit_this());
        assert!(!method.owner_is_value_type, "Shapes is a static class");

        // `byte[] data` is an object reference of pointer width.
        assert_eq!(method.args.len(), 1);
        assert_eq!(method.args[0].stack, StackType::ObjectRef);
        assert_eq!(method.args[0].bits, Some(ptr));

        // `byte* p` is a native int; the pinned array local is an object reference.
        assert_eq!(body.locals.len(), 2);
        assert_eq!(body.locals[0].stack, StackType::NativeInt);
        assert_eq!(body.locals[0].bits, Some(ptr));
        assert!(!body.locals[0].pinned);
        assert_eq!(body.locals[1].stack, StackType::ObjectRef);
        assert!(body.locals[1].pinned);

        assert!(body.body.code_size() > 0);
        assert!(body.body.exception_handlers.is_empty());
    }
}

#[test]
fn an_instance_method_on_a_class_takes_this_as_an_object_reference() {
    let bytes = fixture("Features");
    let module = CilModule::parse(&bytes).expect("parse");
    let rid = only_method(&module, "Add");
    let method = module.method(rid, CIL64).expect("Container<T>.Add");
    assert!(method.has_implicit_this());
    assert!(!method.owner_is_value_type);
    assert_eq!(method.args.len(), 2, "this and item");
    assert_eq!(method.args[0].stack, StackType::ObjectRef);
    assert!(matches!(method.args[0].home, Type::Class(_)));
    // `T item` is a generic parameter: nothing is known about it yet.
    assert_eq!(method.args[1].stack, StackType::Unknown);
    assert_eq!(method.args[1].bits, None);
}

#[test]
fn value_types_and_enums_are_recognized_from_their_base_type() {
    let bytes = fixture("Features");
    let module = CilModule::parse(&bytes).expect("parse");
    let tables = module.tables();
    let strings = module.metadata().strings();

    let mut seen = std::collections::BTreeMap::new();
    for (rid, row) in tables.iter::<architectura::cil::cildec::tables::TypeDefRow>() {
        let row = row.expect("TypeDef row");
        let rid = architectura::cil::cildec::Rid::new(rid);
        let name = strings.str_opt(row.type_name).unwrap_or("").to_owned();
        let is_value = module.type_def_is_value_type(rid).expect("classify");
        let underlying = module.enum_underlying_type(rid).expect("enum lookup");
        seen.insert(name, (is_value, underlying));
    }

    assert_eq!(seen["Overlapped"], (true, None));
    assert_eq!(seen["Packed"], (true, None));
    assert_eq!(seen["Cursor"], (true, None));
    assert_eq!(seen["State"], (true, Some(Type::I4)));
    assert!(!seen["Shapes"].0);
    assert!(!seen["Container`1"].0);
    assert!(!seen["FixtureMarkerAttribute"].0);
}

#[test]
fn explicit_layout_gives_a_value_type_slot_its_width() {
    let bytes = fixture("Features");
    let module = CilModule::parse(&bytes).expect("parse");
    let tables = module.tables();
    let strings = module.metadata().strings();

    let find = |name: &str| {
        tables
            .iter::<architectura::cil::cildec::tables::TypeDefRow>()
            .find_map(|(rid, row)| {
                let row = row.ok()?;
                (strings.str_opt(row.type_name) == Some(name)).then_some(rid)
            })
            .expect("type exists")
    };
    let overlapped = architectura::cil::cildec::Token::new(
        architectura::cil::cildec::TableId::TypeDef,
        find("Overlapped"),
    );
    let packed = architectura::cil::cildec::Token::new(
        architectura::cil::cildec::TableId::TypeDef,
        find("Packed"),
    );
    let state = architectura::cil::cildec::Token::new(
        architectura::cil::cildec::TableId::TypeDef,
        find("State"),
    );

    // [StructLayout(Explicit, Size = 16)]
    let slot = module
        .slot(&Type::ValueType(overlapped), false, false, CIL64)
        .unwrap();
    assert_eq!((slot.stack, slot.bits), (StackType::ValueType, Some(128)));
    // Sequential with Pack = 1 but no Size: the compiler leaves ClassSize 0.
    let slot = module
        .slot(&Type::ValueType(packed), false, false, CIL64)
        .unwrap();
    assert_eq!((slot.stack, slot.bits), (StackType::ValueType, None));
    // An in-module enum is its underlying int32.
    let slot = module
        .slot(&Type::ValueType(state), false, false, CIL32)
        .unwrap();
    assert_eq!(
        (slot.stack, slot.bits, slot.sign_extend),
        (StackType::Int32, Some(32), true)
    );
    // By reference to any of them is a managed pointer of pointer width.
    let slot = module
        .slot(&Type::ValueType(overlapped), true, false, CIL32)
        .unwrap();
    assert_eq!(
        (slot.stack, slot.bits),
        (StackType::ManagedPointer, Some(32))
    );
    assert!(matches!(slot.home, Type::ByRef(_)));
}

#[test]
fn slot_classification_follows_ecma_335_iii_1_1() {
    let bytes = fixture("Features");
    let module = CilModule::parse(&bytes).expect("parse");
    use StackType::*;

    for (mode, ptr) in [(CIL32, 32), (CIL64, 64)] {
        let classify = |t: Type<'static>| {
            let slot = module.slot(&t, false, false, mode).expect("classifies");
            (slot.stack, slot.bits, slot.sign_extend)
        };
        assert_eq!(classify(Type::Boolean), (Int32, Some(8), false));
        assert_eq!(classify(Type::I1), (Int32, Some(8), true));
        assert_eq!(classify(Type::U1), (Int32, Some(8), false));
        assert_eq!(classify(Type::Char), (Int32, Some(16), false));
        assert_eq!(classify(Type::I2), (Int32, Some(16), true));
        assert_eq!(classify(Type::U2), (Int32, Some(16), false));
        assert_eq!(classify(Type::I4), (Int32, Some(32), true));
        assert_eq!(classify(Type::U4), (Int32, Some(32), false));
        assert_eq!(classify(Type::I8), (Int64, Some(64), true));
        assert_eq!(classify(Type::U8), (Int64, Some(64), false));
        assert_eq!(classify(Type::IntPtr), (NativeInt, Some(ptr), true));
        assert_eq!(classify(Type::UIntPtr), (NativeInt, Some(ptr), false));
        assert_eq!(
            classify(Type::Ptr(vec![], Box::new(Type::Void))),
            (NativeInt, Some(ptr), false)
        );
        assert_eq!(classify(Type::R4), (Float, Some(32), true));
        assert_eq!(classify(Type::R8), (Float, Some(64), true));
        assert_eq!(classify(Type::String), (ObjectRef, Some(ptr), false));
        assert_eq!(classify(Type::Object), (ObjectRef, Some(ptr), false));
        assert_eq!(
            classify(Type::SzArray(vec![], Box::new(Type::I4))),
            (ObjectRef, Some(ptr), false)
        );
        assert_eq!(
            classify(Type::ByRef(Box::new(Type::I4))),
            (ManagedPointer, Some(ptr), false)
        );
        assert_eq!(
            classify(Type::TypedByRef),
            (ValueType, Some(ptr * 2), false)
        );
        assert_eq!(classify(Type::Var(0)), (Unknown, None, false));
        assert_eq!(classify(Type::MVar(1)), (Unknown, None, false));
        assert_eq!(
            classify(Type::Pinned(Box::new(Type::I8))),
            (Int64, Some(64), true)
        );
        // A value type from another assembly: nothing is known about its width.
        let foreign = Type::ValueType(architectura::cil::cildec::Token::new(
            architectura::cil::cildec::TableId::TypeRef,
            1,
        ));
        assert_eq!(classify(foreign), (ValueType, None, false));
    }

    assert!(matches!(
        module.slot(&Type::Void, false, false, CIL64),
        Err(CilModuleError::Malformed { .. })
    ));
}

#[test]
fn bodies_are_admitted_or_rejected_with_a_reason() {
    let bytes = fixture("Features");
    let module = CilModule::parse(&bytes).expect("parse");

    let pinvoke = only_method(&module, "GetTickCount64");
    assert!(matches!(
        module.method_body(pinvoke, CIL64),
        Err(CilModuleError::UnsupportedBody {
            reason: UnsupportedBody::PInvoke,
            ..
        })
    ));

    // Every other method in both fixtures either lifts to a context or is
    // rejected for a named reason; nothing is malformed.
    let mut admitted = 0;
    let mut rejected = 0;
    for name in ["Features", "IlFeatures"] {
        let bytes = fixture(name);
        let module = CilModule::parse(&bytes).expect("parse");
        for rid in module.methods() {
            match module.method_body(rid, CIL64) {
                Ok(body) => {
                    admitted += 1;
                    assert_eq!(
                        body.locals.len(),
                        body.local_sig.as_ref().map_or(0, |s| s.locals.len())
                    );
                    assert!(body.body.code_size() > 0);
                }
                Err(CilModuleError::UnsupportedBody { .. }) => rejected += 1,
                Err(other) => panic!("{}: {other}", rid.get()),
            }
        }
    }
    assert!(admitted > 30, "admitted {admitted}");
    assert!(rejected >= 2, "the two P/Invokes at least, got {rejected}");
}

#[test]
fn byref_and_generic_arguments_are_classified() {
    let bytes = fixture("Features");
    let module = CilModule::parse(&bytes).expect("parse");

    // `Conversions(double value, out long, out uint, out float)`
    let rid = only_method(&module, "Conversions");
    let method = module.method(rid, CIL32).expect("context");
    let kinds: Vec<_> = method.args.iter().map(|s| s.stack).collect();
    assert_eq!(
        kinds,
        [
            StackType::Float,
            StackType::ManagedPointer,
            StackType::ManagedPointer,
            StackType::ManagedPointer
        ]
    );
    assert_eq!(method.args[0].bits, Some(64));
    assert_eq!(method.args[1].bits, Some(32));

    // `VolatileRead(ref int slot)`
    let rid = only_method(&module, "VolatileRead");
    let method = module.method(rid, CIL64).expect("context");
    assert_eq!(method.args[0].stack, StackType::ManagedPointer);
    assert!(matches!(method.args[0].home, Type::ByRef(ref inner) if **inner == Type::I4));

    // `Describe<T>(T value) where T : struct`
    let rid = only_method(&module, "Describe");
    let method = module.method(rid, CIL64).expect("context");
    assert_eq!(method.args[0].stack, StackType::Unknown);
    assert!(matches!(
        method.signature.calling_convention,
        architectura::cil::cildec::CallConv::Generic(1)
    ));
}

#[test]
fn exception_tables_are_validated_before_admission() {
    let bytes = fixture("IlFeatures");
    let module = CilModule::parse(&bytes).expect("parse");
    for name in ["WithFault", "NestedRegions"] {
        let rid = only_method(&module, name);
        let body = module.method_body(rid, CIL64).expect("admitted");
        assert!(
            !body.body.exception_handlers.is_empty(),
            "{name} has handlers"
        );
    }
    let bytes = fixture("Features");
    let module = CilModule::parse(&bytes).expect("parse");
    let body = module
        .method_body(only_method(&module, "Filtered"), CIL64)
        .expect("admitted");
    assert!(body.body.exception_handlers.iter().any(|h| matches!(
        h.kind,
        architectura::cil::cildec::HandlerKind::Filter { .. }
    )));
}
