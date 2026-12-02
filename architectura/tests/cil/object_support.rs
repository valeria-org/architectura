//! The object-model, field, array, and frame semantics, checked through the
//! action recorder on fixture methods and on hand-assembled bodies.

use architectura::cil::cildec::TableId;
use architectura::cil::route::MemKind;
use architectura::cil::{lift, CilFunction, CilModule, Route, CIL32, CIL64, CIL_MANIFEST};
use architectura::record::{ActionRecorder, SemanticAction};
use architectura_core::mode::{CpuMode, ModeProfile};
use architectura_core::{BinaryMode, ControlTransferKind, InsnView, LiftCtx, NoState};

fn fixture(name: &str) -> Vec<u8> {
    let path = format!(
        "{}/tests/cil/fixtures/{name}.dll",
        env!("CARGO_MANIFEST_DIR")
    );
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"))
}

fn normalize(module: &CilModule<'_>, name: &str, mode: CpuMode) -> CilFunction {
    let rids = module.methods_named(name);
    assert_eq!(rids.len(), 1, "expected exactly one method named {name}");
    let body = module.method_body(rids[0], mode).expect("admitted");
    CilFunction::normalize(module, &body).unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// A tiny body around `code`, borrowed from a fixture method's context.
fn assemble(module: &CilModule<'_>, method: &str, code: Vec<u8>, mode: CpuMode) -> CilFunction {
    let rid = module.methods_named(method)[0];
    let mut body = module.method_body(rid, mode).expect("admitted");
    let mut bytes = vec![((code.len() as u8) << 2) | 0x2];
    bytes.extend_from_slice(&code);
    let leaked: &'static [u8] = Box::leak(bytes.into_boxed_slice());
    body.body = architectura::cil::cildec::MethodBody::parse(leaked, body.body.code_rva).unwrap();
    CilFunction::normalize(module, &body).unwrap_or_else(|e| panic!("{e}"))
}

fn token(table: TableId, rid: u32) -> [u8; 4] {
    architectura::cil::cildec::Token::new(table, rid)
        .value()
        .to_le_bytes()
}

fn lift_route(
    function: &CilFunction,
    mode: CpuMode,
    pick: impl Fn(Route) -> bool,
) -> Vec<SemanticAction> {
    let insn = function
        .instructions()
        .iter()
        .find(|i| pick(i.route()))
        .expect("the method uses the route");
    let mut recorder = ActionRecorder::new();
    let mut state = NoState;
    let mut context = LiftCtx {
        emitter: &mut recorder,
        arch: &CIL_MANIFEST,
        mode,
        profile: ModeProfile::flat(architectura::cil::pointer_bits(mode).unwrap()),
        insn_va: insn.address(),
        next_va: insn.next_address(),
        image: None,
        binary_mode: BinaryMode::Image,
        arch_state: &mut state,
    };
    let control =
        lift(&mut context, insn).unwrap_or_else(|e| panic!("{} lifts: {e}", insn.route()));
    assert_eq!(
        control.kind(),
        ControlTransferKind::Fallthrough,
        "{}",
        insn.route()
    );
    recorder.actions().to_vec()
}

fn traps(actions: &[SemanticAction]) -> Vec<String> {
    actions
        .iter()
        .filter_map(|action| match action {
            SemanticAction::TrapIf { kind, .. } => Some(kind.name.to_string()),
            _ => None,
        })
        .collect()
}

fn opaque_names(actions: &[SemanticAction]) -> Vec<String> {
    actions
        .iter()
        .filter_map(|action| match action {
            SemanticAction::Intrinsic { descriptor, .. }
            | SemanticAction::IntrinsicMulti { descriptor, .. } => {
                Some(descriptor.identity.name.clone())
            }
            _ => None,
        })
        .collect()
}

fn has_load(actions: &[SemanticAction]) -> bool {
    actions
        .iter()
        .any(|a| matches!(a, SemanticAction::Load { .. }))
}

fn has_store(actions: &[SemanticAction]) -> bool {
    actions
        .iter()
        .any(|a| matches!(a, SemanticAction::Store { .. }))
}

#[test]
fn newarr_rejects_a_negative_length_and_allocates_opaquely() {
    let bytes = fixture("Features");
    let module = CilModule::parse(&bytes).expect("parse");
    // ldc.i4.4; newarr <TypeDef 2>; pop; ldc.i4.1; ret
    let mut code = vec![0x1a, 0x8d];
    code.extend_from_slice(&token(TableId::TypeDef, 2));
    code.extend_from_slice(&[0x26, 0x17, 0x2a]);
    let function = assemble(&module, "Ladder", code, CIL64);
    let actions = lift_route(&function, CIL64, |r| r == Route::Newarr);
    assert_eq!(traps(&actions), ["System.OverflowException"]);
    assert!(opaque_names(&actions).contains(&"cil.newarr".to_owned()));
}

#[test]
fn ldelem_checks_null_and_bounds_then_loads() {
    let bytes = fixture("IlFeatures");
    let module = CilModule::parse(&bytes).expect("parse");
    // ldnull; ldc.i4.0; ldelem.i4; ret
    let function = assemble(&module, "IndirectAdd", vec![0x14, 0x16, 0x94, 0x2a], CIL64);
    assert_eq!(
        function.instructions()[2].route(),
        Route::Ldelem(MemKind::I32)
    );
    let actions = lift_route(&function, CIL64, |r| r == Route::Ldelem(MemKind::I32));
    assert_eq!(
        traps(&actions),
        [
            "System.NullReferenceException",
            "System.IndexOutOfRangeException"
        ]
    );
    let names = opaque_names(&actions);
    assert!(names.contains(&"cil.array.length".to_owned()));
    assert!(names.contains(&"cil.array.data_offset".to_owned()));
    assert!(has_load(&actions));

    // stelem.ref additionally checks the array's element type.
    // ldnull; ldc.i4.0; ldnull; stelem.ref; ldc.i4.1; ret
    let function = assemble(
        &module,
        "IndirectAdd",
        vec![0x14, 0x16, 0x14, 0xa2, 0x17, 0x2a],
        CIL64,
    );
    let actions = lift_route(&function, CIL64, |r| matches!(r, Route::Stelem(_)));
    assert_eq!(
        traps(&actions),
        [
            "System.NullReferenceException",
            "System.IndexOutOfRangeException",
            "System.ArrayTypeMismatchException"
        ]
    );
    assert!(has_store(&actions));
}

#[test]
fn instance_fields_go_through_the_token_keyed_offset() {
    let bytes = fixture("Features");
    let module = CilModule::parse(&bytes).expect("parse");
    // Container<T>.Add reads `items` through `ldfld` and takes its address
    // for `Array.Resize`.
    let function = normalize(&module, "Add", CIL64);
    let actions = lift_route(&function, CIL64, |r| matches!(r, Route::Ldfld(..)));
    assert_eq!(traps(&actions), ["System.NullReferenceException"]);
    assert!(opaque_names(&actions).contains(&"cil.field.offset".to_owned()));
    assert!(has_load(&actions));
    let actions = lift_route(&function, CIL64, |r| r == Route::Ldflda);
    assert_eq!(opaque_names(&actions), ["cil.field.offset"]);

    // Roslyn writes `Count` through its setter, so hand-assemble a `stfld`
    // against a real instance field token: ldnull; ldc.i4.1; stfld; ldc.i4.1; ret
    let field = module
        .tables()
        .iter::<architectura::cil::cildec::tables::FieldRow>()
        .find_map(|(rid, row)| row.ok().filter(|r| !r.is_static()).map(|_| rid))
        .expect("an instance field exists");
    let mut code = vec![0x14, 0x17, 0x7d];
    code.extend_from_slice(&token(TableId::Field, field));
    code.extend_from_slice(&[0x17, 0x2a]);
    let function = assemble(&module, "Ladder", code, CIL64);
    let actions = lift_route(&function, CIL64, |r| matches!(r, Route::Stfld(..)));
    assert_eq!(traps(&actions), ["System.NullReferenceException"]);
    assert!(has_store(&actions));
}

#[test]
fn static_fields_go_through_their_token_keyed_address() {
    let bytes = fixture("Features");
    let module = CilModule::parse(&bytes).expect("parse");
    // `get_Magic` takes the address of the RVA-backed static.
    let function = normalize(&module, "get_Magic", CIL64);
    let actions = lift_route(&function, CIL64, |r| r == Route::Ldsflda);
    assert_eq!(opaque_names(&actions), ["cil.static.address"]);
    assert!(traps(&actions).is_empty(), "a static has no null check");

    // ldsfld <static>; pop; ldc.i4.1; ret
    let field = module
        .tables()
        .iter::<architectura::cil::cildec::tables::FieldRow>()
        .find_map(|(rid, row)| row.ok().filter(|r| r.is_static()).map(|_| rid))
        .expect("a static field exists");
    let mut code = vec![0x7e];
    code.extend_from_slice(&token(TableId::Field, field));
    code.extend_from_slice(&[0x26, 0x17, 0x2a]);
    let function = assemble(&module, "Ladder", code, CIL64);
    let actions = lift_route(&function, CIL64, |r| matches!(r, Route::Ldsfld(..)));
    assert!(opaque_names(&actions).contains(&"cil.static.address".to_owned()));
    assert!(traps(&actions).is_empty());
}

#[test]
fn address_taken_arguments_read_through_the_frame_base() {
    let bytes = fixture("Features");
    let module = CilModule::parse(&bytes).expect("parse");
    let function = normalize(&module, "Describe", CIL64);
    let actions = lift_route(&function, CIL64, |r| r == Route::FrameAddr);
    assert!(opaque_names(&actions).contains(&"cil.frame.base".to_owned()));
    assert!(actions
        .iter()
        .any(|a| matches!(a, SemanticAction::WriteReg { .. })));
}

#[test]
fn casts_keep_the_reference_and_isinst_selects_null() {
    let bytes = fixture("Features");
    let module = CilModule::parse(&bytes).expect("parse");
    let function = normalize(&module, "Filtered", CIL32);
    let actions = lift_route(&function, CIL32, |r| r == Route::Isinst);
    assert!(traps(&actions).is_empty());
    assert!(opaque_names(&actions).contains(&"cil.is_instance".to_owned()));
    assert!(actions
        .iter()
        .any(|a| matches!(a, SemanticAction::Select { .. })));

    // ldnull; castclass <TypeDef 2>; pop; ldc.i4.1; ret
    let mut code = vec![0x14, 0x74];
    code.extend_from_slice(&token(TableId::TypeDef, 2));
    code.extend_from_slice(&[0x26, 0x17, 0x2a]);
    let function = assemble(&module, "Ladder", code, CIL64);
    let actions = lift_route(&function, CIL64, |r| r == Route::Castclass);
    assert_eq!(traps(&actions), ["System.InvalidCastException"]);
}

#[test]
fn strings_and_tokens_are_deterministic_functions_of_their_token() {
    let bytes = fixture("Features");
    let module = CilModule::parse(&bytes).expect("parse");
    let function = normalize(&module, "Greeting", CIL64);
    let actions = lift_route(&function, CIL64, |r| r == Route::Ldstr);
    assert_eq!(opaque_names(&actions), ["cil.string.literal"]);
    assert!(traps(&actions).is_empty());
}
