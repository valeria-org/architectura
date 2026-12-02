//! Immediates at the edges of their encodings.
//!
//! A validated module can carry a `u32` immediate that needs all five LEB128
//! bytes — LLVM emits a memarg offset near `u32::MAX` when it folds a negative
//! displacement — so the decoder has to accept the widest legal encoding and
//! only reject what genuinely overflows.

use architectura::wasm::{WasmDecodeError, WasmFunction, WasmOpcode, WasmValueType};
use architectura_core::InsnView;

/// `i32.const 0; i32.load align=2 offset=<offset>; drop; end`
fn load_with_offset(offset: &[u8]) -> Vec<u8> {
    let mut body = vec![0x41, 0x00, 0x28, 0x02];
    body.extend_from_slice(offset);
    body.extend_from_slice(&[0x1a, 0x0b]);
    body
}

fn decodes(offset: &[u8]) -> bool {
    WasmFunction::decode(&load_with_offset(offset), &[WasmValueType::I32], &[]).is_ok()
}

#[test]
fn a_five_byte_u32_immediate_decodes() {
    // 0xfffffffe — the encoding LLVM emits for a folded negative displacement.
    assert!(decodes(&[0xfe, 0xff, 0xff, 0xff, 0x0f]));
    // u32::MAX, and the smallest value that needs a fifth byte.
    assert!(decodes(&[0xff, 0xff, 0xff, 0xff, 0x0f]));
    assert!(decodes(&[0x80, 0x80, 0x80, 0x80, 0x01]));
    // Every shorter width still decodes.
    assert!(decodes(&[0x00]));
    assert!(decodes(&[0xff, 0x01]));
    assert!(decodes(&[0xff, 0xff, 0xff, 0x7f]));
}

#[test]
fn a_fifth_byte_above_the_representable_bits_is_refused() {
    // Bit 4 of the fifth byte would be bit 32 of the value: out of range.
    assert!(!decodes(&[0x80, 0x80, 0x80, 0x80, 0x10]));
    assert!(!decodes(&[0xff, 0xff, 0xff, 0xff, 0x7f]));
    // Six continuation bytes never terminate within a u32.
    assert!(!decodes(&[0x80, 0x80, 0x80, 0x80, 0x80, 0x00]));
}

#[test]
fn the_decoded_offset_reaches_the_instruction() {
    let function = WasmFunction::decode(
        &load_with_offset(&[0xfe, 0xff, 0xff, 0xff, 0x0f]),
        &[WasmValueType::I32],
        &[],
    )
    .expect("the body decodes");

    // The load is the second instruction, and its encoding is the seven bytes
    // the module actually holds — proof the offset was consumed, not truncated.
    let load = &function.instructions()[1];
    assert_eq!(load.mnemonic_id().to_string(), "I32_LOAD");
    assert_eq!(load.byte_len(), 7);
}

#[test]
fn signed_constants_preserve_full_width_and_padded_encodings() {
    let code = [
        0x41, 0xff, 0xff, 0xff, 0xff, 0x7f, // padded i32.const -1
        0x42, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00, // i64::MAX
        0x0b,
    ];
    let function = WasmFunction::decode_at(0x100, &code, &[], &[]).unwrap();
    assert_eq!(
        function.instructions()[0].opcode(),
        &WasmOpcode::I32Const(-1)
    );
    assert_eq!(function.instructions()[0].byte_len(), 6);
    assert_eq!(
        function.instructions()[1].opcode(),
        &WasmOpcode::I64Const(i64::MAX)
    );
    assert_eq!(function.instructions()[1].address(), 0x106);
    assert_eq!(function.instructions()[1].byte_len(), 11);
    assert_eq!(function.instructions()[2].address(), 0x111);
}

#[test]
fn malformed_signed_constants_are_rejected_without_truncation() {
    for code in [
        &[0x41, 0x80, 0x80, 0x80, 0x80, 0x08, 0x0b][..], // invalid i32 sign extension
        &[0x41, 0x80, 0x80, 0x80, 0x80, 0x80, 0x00, 0x0b][..], // six-byte i32
        &[
            0x42, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x01, 0x0b,
        ][..],
    ] {
        assert!(matches!(
            WasmFunction::decode(code, &[], &[]),
            Err(WasmDecodeError::Invalid { offset: 0, .. })
        ));
    }
}

#[test]
fn truncated_immediates_report_the_instruction_offset() {
    for tail in [
        &[0x41, 0x80][..],
        &[0x43, 0x00, 0x00][..],
        &[0xfd, 0x0c, 0x00][..],
    ] {
        let mut code = vec![0x01]; // nop before the truncated instruction
        code.extend_from_slice(tail);
        assert_eq!(
            WasmFunction::decode_at(0x200, &code, &[], &[]).unwrap_err(),
            WasmDecodeError::Truncated { offset: 1 }
        );
    }
}

#[test]
fn floating_constants_keep_nan_payload_bits() {
    let code = [
        0x43, 0x01, 0x00, 0xc0, 0x7f, 0x44, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0xf8, 0x7f, 0x0b,
    ];
    let function = WasmFunction::decode(&code, &[], &[]).unwrap();
    assert_eq!(
        function.instructions()[0].opcode(),
        &WasmOpcode::F32Const(0x7fc00001)
    );
    assert_eq!(
        function.instructions()[1].opcode(),
        &WasmOpcode::F64Const(0x7ff8000000000001)
    );
}
