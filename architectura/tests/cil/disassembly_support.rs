//! fNET decoding at the method-body/normalizer boundary.

use architectura::cil::fnet::{Code, DecodeError, PrefixValidationError};
use architectura::cil::{CilDecodeError, CilFunction, CilModule, Route, CIL64};
use architectura_core::{InsnView, OperandView};

fn normalize(code: &[u8]) -> Result<CilFunction, CilDecodeError> {
    let image = include_bytes!("fixtures/IlFeatures.dll");
    let module = CilModule::parse(image).unwrap();
    let rid = module.methods_named("IndirectAdd")[0];
    let mut body = module.method_body(rid, CIL64).unwrap();
    assert!(code.len() < 64);
    let mut encoded = vec![((code.len() as u8) << 2) | 2];
    encoded.extend_from_slice(code);
    body.body = architectura::cil::cildec::MethodBody::parse(&encoded, body.body.code_rva).unwrap();
    CilFunction::normalize(&module, &body)
}

fn immediate(insn: &architectura::cil::CilInsn, index: usize) -> u64 {
    let OperandView::Immediate(value) = &insn.operands()[index] else {
        panic!("expected an immediate");
    };
    value.limbs()[0]
}

#[test]
fn macro_short_and_full_constants_keep_exact_codes_and_signed_values() {
    for (code, opcode, value) in [
        (vec![0x15], Code::LdcI4M1, u32::MAX),
        (vec![0x16], Code::LdcI40, 0),
        (vec![0x1e], Code::LdcI48, 8),
        (vec![0x1f, 0x80], Code::LdcI4S, 0xffff_ff80),
        (vec![0x20, 0, 0, 0, 0x80], Code::LdcI4, 0x8000_0000),
    ] {
        let mut code = code;
        code.push(0x2a);
        let function = normalize(&code).unwrap();
        let insn = &function.instructions()[0];
        assert_eq!(insn.opcode(), opcode);
        assert_eq!(insn.route(), Route::LdcI32);
        assert_eq!(immediate(insn, 1), u64::from(value));
        assert_eq!(insn.byte_len(), code.len() - 1);
    }
}

#[test]
fn macro_argument_indices_are_exposed_by_fnet() {
    for (code, opcode) in [
        (vec![0x02, 0x2a], Code::Ldarg0),
        (vec![0x0e, 0, 0x2a], Code::LdargS),
        (vec![0xfe, 0x09, 0, 0, 0x2a], Code::Ldarg),
    ] {
        let function = normalize(&code).unwrap();
        let insn = &function.instructions()[0];
        assert_eq!(insn.opcode(), opcode);
        let OperandView::Register(argument) = &insn.operands()[1] else {
            panic!("expected an argument register");
        };
        assert_eq!(argument.id.cid, architectura::cil::ARG_REGISTER_BASE);
    }
}

#[test]
fn float_nan_payloads_and_signed_zero_are_preserved() {
    for bits in [0x8000_0000u32, 0x7fc0_1234] {
        let mut code = vec![0x22];
        code.extend_from_slice(&bits.to_le_bytes());
        code.extend_from_slice(&[0x26, 0x16, 0x2a]);
        let function = normalize(&code).unwrap();
        assert_eq!(immediate(&function.instructions()[0], 1), u64::from(bits));
    }
    for bits in [0x8000_0000_0000_0000u64, 0x7ff8_0000_0000_1234] {
        let mut code = vec![0x23];
        code.extend_from_slice(&bits.to_le_bytes());
        code.extend_from_slice(&[0x26, 0x16, 0x2a]);
        let function = normalize(&code).unwrap();
        assert_eq!(immediate(&function.instructions()[0], 1), bits);
    }
}

#[test]
fn signed_branches_use_the_end_of_the_instruction() {
    let function = normalize(&[0x16, 0x26, 0x2b, 0xfc]).unwrap();
    let branch = &function.instructions()[2];
    assert_eq!(branch.opcode(), Code::BrS);
    assert_eq!(immediate(branch, 0), function.instructions()[0].address());

    let function = normalize(&[0x2b, 1, 0, 0x16, 0x2a]).unwrap();
    assert_eq!(function.unreachable_offsets(), &[2]);
    assert_eq!(
        immediate(&function.instructions()[0], 0),
        function.instructions()[1].address()
    );

    let error = normalize(&[0x2b, 0xfd]).unwrap_err();
    assert!(matches!(
        error,
        CilDecodeError::BranchTarget { offset: 0, .. }
    ));
}

#[test]
fn switch_targets_use_the_end_of_the_entire_table() {
    for displacement in [2i32, -14] {
        let mut code = vec![0x16, 0x45, 2, 0, 0, 0];
        code.extend_from_slice(&displacement.to_le_bytes());
        code.extend_from_slice(&0i32.to_le_bytes());
        code.extend_from_slice(&[0x16, 0x2a, 0x17, 0x2a]);
        let function = normalize(&code).unwrap();
        let switch = &function.instructions()[1];
        let base = function.instructions()[0].address();
        assert_eq!(switch.byte_len(), 13);
        assert_eq!(switch.route(), Route::Switch { cases: 2 });
        assert_eq!(immediate(switch, 1), base + (14i32 + displacement) as u64);
        assert_eq!(immediate(switch, 2), base + 14);
    }
}

#[test]
fn prefixes_preserve_the_group_span_and_opcode_address() {
    // ldarga.s 0; volatile. unaligned. 1 ldind.i4; ret
    let function = normalize(&[0x0f, 0, 0xfe, 0x13, 0xfe, 0x12, 1, 0x4a, 0x2a]).unwrap();
    let insn = &function.instructions()[1];
    assert_eq!(insn.offset(), 2);
    assert_eq!(insn.byte_len(), 6);
    assert_eq!(insn.opcode(), Code::LdindI4);
    assert!(insn.prefixes().volatile);
    assert_eq!(insn.prefixes().unaligned, Some(1));
    assert_eq!(
        function
            .instruction_at(insn.address() + 5)
            .unwrap()
            .offset(),
        2
    );
}

#[test]
fn malformed_streams_report_fnet_errors_and_il_offsets() {
    for (code, offset, expected) in [
        (vec![0x00, 0x24], 1, DecodeError::InvalidOpcode),
        (vec![0x00, 0xfe], 1, DecodeError::TruncatedInstruction),
        (vec![0x00, 0x20, 1], 1, DecodeError::TruncatedInstruction),
        (
            vec![0x00, 0x45, 1, 0, 0, 0],
            1,
            DecodeError::TruncatedInstruction,
        ),
        (
            vec![0x00, 0x45, 0xff, 0xff, 0xff, 0xff],
            1,
            DecodeError::TruncatedInstruction,
        ),
        (vec![0x00, 0xfe, 0x13], 1, DecodeError::MissingInstruction),
        (vec![0xf0, 0x01], 0, DecodeError::DisabledExtension),
        (vec![0xff], 0, DecodeError::ReservedOpcode),
    ] {
        let error = normalize(&code).unwrap_err();
        assert_eq!(
            error,
            CilDecodeError::Decode {
                offset,
                error: expected
            },
            "{code:02x?}"
        );
    }
}

#[test]
fn invalid_prefixes_are_rejected_before_stack_normalization() {
    for (code, expected) in [
        (
            vec![0xfe, 0x13, 0xfe, 0x13, 0x4a],
            PrefixValidationError::DuplicatePrefix(Code::Volatile),
        ),
        (
            vec![0xfe, 0x12, 3, 0x4a],
            PrefixValidationError::InvalidOperand(Code::Unaligned),
        ),
        (
            vec![0xfe, 0x13, 0x16],
            PrefixValidationError::InvalidTarget {
                prefix: Code::Volatile,
                target: Code::LdcI40,
            },
        ),
        (
            vec![0xfe, 0x19, 0, 0x8f, 1, 0, 0, 2],
            PrefixValidationError::InvalidOperand(Code::No),
        ),
    ] {
        assert_eq!(
            normalize(&code).unwrap_err(),
            CilDecodeError::Prefix {
                offset: 0,
                error: expected
            }
        );
    }
}

#[test]
fn redundant_no_bits_on_typed_array_loads_remain_supported() {
    // ldnull; ldc.i4.0; no. 7 ldelem.i4; ret
    let function = normalize(&[0x14, 0x16, 0xfe, 0x19, 7, 0x94, 0x2a]).unwrap();
    let load = &function.instructions()[2];
    assert_eq!(load.opcode(), Code::LdelemI4);
    assert_eq!(load.prefixes().no, 7);
    assert_eq!(load.byte_len(), 4);

    for (code, expected) in [
        (
            vec![0xfe, 0x19, 7, 0xfe, 0x19, 7, 0x94],
            PrefixValidationError::DuplicatePrefix(Code::No),
        ),
        (
            vec![0xfe, 0x19, 7, 0xfe, 0x14, 0x94],
            PrefixValidationError::InvalidTarget {
                prefix: Code::Tail,
                target: Code::LdelemI4,
            },
        ),
    ] {
        assert_eq!(
            normalize(&code).unwrap_err(),
            CilDecodeError::Prefix {
                offset: 0,
                error: expected
            }
        );
    }
}
