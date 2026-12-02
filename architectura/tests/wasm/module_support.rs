use architectura::record::ActionRecorder;
use architectura::wasm::{
    lift, WasmFeatures, WasmModule, WasmProposal, WasmTypeDef, WASM32, WASM_MANIFEST,
};
use architectura_core::{BinaryMode, InsnView, LiftCtx, NoState};

fn tiny_module() -> Vec<u8> {
    // (module
    //   (type (func (result i32)))
    //   (func (type 0) (result i32) i32.const 42)
    //   (export "run" (func 0)))
    vec![
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f,
        0x03, 0x02, 0x01, 0x00, 0x07, 0x07, 0x01, 0x03, b'r', b'u', b'n', 0x00, 0x00, 0x0a, 0x06,
        0x01, 0x04, 0x00, 0x41, 0x2a, 0x0b,
    ]
}

fn multi_value_block_module() -> Vec<u8> {
    // (module
    //   (type (func (result i32 i64)))
    //   (func (type 0) (block (type 0) i32.const 1 i64.const 2)))
    vec![
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x06, 0x01, 0x60, 0x00, 0x02, 0x7f,
        0x7e, 0x03, 0x02, 0x01, 0x00, 0x0a, 0x0b, 0x01, 0x09, 0x00, 0x02, 0x00, 0x41, 0x01, 0x42,
        0x02, 0x0b, 0x0b,
    ]
}

fn simd_module() -> Vec<u8> {
    let mut bytes = vec![
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x04, 0x01, 0x60, 0x00, 0x00, 0x03,
        0x02, 0x01, 0x00, 0x0a, 0x17, 0x01, 0x15, 0x00, 0xfd, 0x0c,
    ];
    bytes.extend_from_slice(&[0; 16]);
    bytes.extend_from_slice(&[0x1a, 0x0b]);
    bytes
}

fn extended_simd_module() -> Vec<u8> {
    let mut bytes = vec![
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x04, 0x01, 0x60, 0x00, 0x00, 0x03,
        0x02, 0x01, 0x00, 0x0a, 0x2b, 0x01, 0x29, 0x00, 0xfd, 0x0c,
    ];
    bytes.extend_from_slice(&[0; 16]);
    bytes.extend_from_slice(&[0xfd, 0x0c]);
    bytes.extend_from_slice(&[0; 16]);
    bytes.extend_from_slice(&[0xfd, 0x6e, 0x1a, 0x0b]);
    bytes
}

fn atomic_module() -> Vec<u8> {
    vec![
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x04, 0x01, 0x60, 0x00, 0x00, 0x03,
        0x02, 0x01, 0x00, 0x05, 0x04, 0x01, 0x03, 0x01, 0x01, 0x0a, 0x0b, 0x01, 0x09, 0x00, 0x41,
        0x00, 0xfe, 0x10, 0x02, 0x00, 0x1a, 0x0b,
    ]
}

fn memory64_module() -> Vec<u8> {
    vec![
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x04, 0x01, 0x60, 0x00, 0x00, 0x03,
        0x02, 0x01, 0x00, 0x05, 0x03, 0x01, 0x04, 0x01, 0x0a, 0x0a, 0x01, 0x08, 0x00, 0x42, 0x00,
        0x29, 0x00, 0x00, 0x1a, 0x0b,
    ]
}

fn legacy_exception_module() -> Vec<u8> {
    vec![
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x04, 0x01, 0x60, 0x00, 0x00, 0x03,
        0x02, 0x01, 0x00, 0x0d, 0x03, 0x01, 0x00, 0x00, 0x0a, 0x09, 0x01, 0x07, 0x00, 0x06, 0x40,
        0x07, 0x00, 0x0b, 0x0b,
    ]
}

fn tail_call_module() -> Vec<u8> {
    vec![
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x04, 0x01, 0x60, 0x00, 0x00, 0x03,
        0x02, 0x01, 0x00, 0x0a, 0x06, 0x01, 0x04, 0x00, 0x12, 0x00, 0x0b,
    ]
}

fn try_table_module() -> Vec<u8> {
    vec![
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x04, 0x01, 0x60, 0x00, 0x00, 0x03,
        0x02, 0x01, 0x00, 0x0a, 0x08, 0x01, 0x06, 0x00, 0x1f, 0x40, 0x00, 0x0b, 0x0b,
    ]
}

fn gc_module() -> Vec<u8> {
    vec![
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x06, 0x02, 0x60, 0x00, 0x00, 0x5f,
        0x00, 0x03, 0x02, 0x01, 0x00, 0x0a, 0x08, 0x01, 0x06, 0x00, 0xfb, 0x01, 0x01, 0x1a, 0x0b,
    ]
}

#[test]
fn parses_and_indexes_a_complete_core_module() {
    let module = WasmModule::parse(&tiny_module()).unwrap();
    assert!(matches!(module.types(), [WasmTypeDef::Func(_)]));
    assert_eq!(module.functions().len(), 1);
    assert_eq!(module.exports()[0].name, "run");

    let body = module.function_body(0).unwrap();
    assert_eq!(body.operators[0].mnemonic.as_str(), "I32_CONST");
    assert_eq!(
        (
            body.operators[0].stack_inputs,
            body.operators[0].stack_outputs
        ),
        (0, 1)
    );
    assert_eq!(body.operators.last().unwrap().mnemonic.as_str(), "END");
    assert_eq!(
        (
            body.operators.last().unwrap().stack_inputs,
            body.operators.last().unwrap().stack_outputs
        ),
        (1, 1)
    );

    let normalized = module.decode_function(0).unwrap();
    assert_eq!(
        normalized.instructions()[0].mnemonic_id().as_str(),
        "I32_CONST"
    );
    assert_eq!(normalized.instructions()[0].byte_len(), 2);
}

#[test]
fn proposal_gates_are_applied_by_the_validator() {
    let mut features = WasmFeatures::default();
    assert!(features.is_enabled(WasmProposal::Simd));
    features.set(WasmProposal::Simd, false);
    assert!(!features.is_enabled(WasmProposal::Simd));
}

#[test]
fn resolves_multi_value_block_type_indices_for_normalization() {
    let module = WasmModule::parse(&multi_value_block_module()).unwrap();
    let function = module.decode_function(0).unwrap();
    assert!(matches!(
        function.instructions()[0].opcode(),
        architectura::wasm::WasmOpcode::BlockValues(types)
            if types == &[architectura::wasm::WasmValueType::I32, architectura::wasm::WasmValueType::I64]
    ));
}

#[test]
fn validates_simd_and_honors_the_simd_feature_gate() {
    let module = WasmModule::parse(&simd_module()).unwrap();
    let body = module.function_body(0).unwrap();
    assert_eq!(body.operators[0].mnemonic.as_str(), "V128_CONST");

    let mut features = WasmFeatures::default();
    features.set(WasmProposal::Simd, false);
    assert!(WasmModule::parse_with_features(&simd_module(), features).is_err());
}

#[test]
fn normalizes_validator_approved_simd_lane_operators_through_asem_opaque_routes() {
    let module = WasmModule::parse(&extended_simd_module()).unwrap();
    let body = module.function_body(0).unwrap();
    assert!(body
        .operators
        .iter()
        .any(|operator| operator.mnemonic.as_str() == "I8X16_ADD"));
    let function = module.decode_function(0).unwrap();
    assert!(function.instructions().iter().any(|instruction| {
        instruction
            .mnemonic_id()
            .as_str()
            .starts_with("WASM_OPAQUE")
    }));
}

#[test]
fn normalizes_validator_approved_atomic_operators_through_asem_opaque_routes() {
    let module = WasmModule::parse(&atomic_module()).unwrap();
    let body = module.function_body(0).unwrap();
    assert!(body
        .operators
        .iter()
        .any(|operator| operator.mnemonic.as_str() == "I32_ATOMIC_LOAD"));
    let function = module.decode_function(0).unwrap();
    assert!(function.instructions().iter().any(|instruction| {
        instruction
            .mnemonic_id()
            .as_str()
            .starts_with("WASM_OPAQUE")
    }));
}

#[test]
fn proposal_opaque_routes_are_executable_by_the_generic_lifter() {
    let module = WasmModule::parse(&extended_simd_module()).unwrap();
    let function = module.decode_function(0).unwrap();
    let instruction = function
        .instructions()
        .iter()
        .find(|instruction| {
            instruction
                .mnemonic_id()
                .as_str()
                .starts_with("WASM_OPAQUE")
        })
        .unwrap();
    let mut recorder = ActionRecorder::new();
    let mut state = NoState;
    let mut context = LiftCtx {
        emitter: &mut recorder,
        arch: &WASM_MANIFEST,
        mode: WASM32,
        profile: architectura_core::ModeProfile::flat(32),
        insn_va: instruction.address(),
        next_va: instruction.next_address(),
        image: None,
        binary_mode: BinaryMode::Image,
        arch_state: &mut state,
    };
    lift(&mut context, instruction).unwrap();
    assert!(!recorder.actions().is_empty());
}

#[test]
fn normalizes_memory64_addresses_and_validator_approved_memory_ops() {
    let module = WasmModule::parse(&memory64_module()).unwrap();
    let function = module.decode_function(0).unwrap();
    assert_eq!(
        function.instructions()[0].mnemonic_id().as_str(),
        "I64_CONST"
    );
    assert_eq!(
        function.instructions()[1].mnemonic_id().as_str(),
        "I64_LOAD"
    );
}

#[test]
fn normalizes_legacy_exception_control_with_asem_opaque_routes() {
    let mut features = WasmFeatures::default();
    features.set(WasmProposal::LegacyExceptions, true);
    let module = WasmModule::parse_with_features(&legacy_exception_module(), features).unwrap();
    let body = module.function_body(0).unwrap();
    assert!(body
        .operators
        .iter()
        .any(|operator| operator.mnemonic.as_str() == "TRY"));
    let function = module.decode_function(0).unwrap();
    assert!(function
        .instructions()
        .iter()
        .any(|instruction| instruction.mnemonic_id().as_str() == "WASM_OPAQUE_0"));
}

#[test]
fn normalizes_tail_calls_through_asem_opaque_routes() {
    let module = WasmModule::parse(&tail_call_module()).unwrap();
    let body = module.function_body(0).unwrap();
    assert!(body
        .operators
        .iter()
        .any(|operator| operator.mnemonic.as_str() == "RETURN_CALL"));
    let function = module.decode_function(0).unwrap();
    assert!(function
        .instructions()
        .iter()
        .any(|instruction| instruction.mnemonic_id().as_str() == "WASM_OPAQUE_RETURN"));
}

#[test]
fn normalizes_try_table_control_through_asem_opaque_routes() {
    let module = WasmModule::parse(&try_table_module()).unwrap();
    let body = module.function_body(0).unwrap();
    assert!(body
        .operators
        .iter()
        .any(|operator| operator.mnemonic.as_str() == "TRY_TABLE"));
    let function = module.decode_function(0).unwrap();
    assert!(function
        .instructions()
        .iter()
        .any(|instruction| instruction.mnemonic_id().as_str() == "WASM_OPAQUE_0"));
}

#[test]
fn normalizes_gc_object_operators_through_asem_opaque_routes() {
    let module = WasmModule::parse(&gc_module()).unwrap();
    let body = module.function_body(0).unwrap();
    assert!(body
        .operators
        .iter()
        .any(|operator| operator.mnemonic.as_str() == "STRUCT_NEW_DEFAULT"));
    let function = module.decode_function(0).unwrap();
    assert!(function
        .instructions()
        .iter()
        .any(|instruction| instruction.mnemonic_id().as_str() == "WASM_OPAQUE_1"));
}
