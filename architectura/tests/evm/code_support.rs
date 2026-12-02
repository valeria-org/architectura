//! Admission and disassembly of code objects.

use architectura::evm::evm_disassembler::Opcode;
use architectura::evm::{EvmCode, EvmCodeError, EvmFork, EvmFunction, EvmHexError, Route};

#[test]
fn empty_and_malformed_input_is_rejected() {
    assert_eq!(
        EvmCode::parse(&[], EvmFork::default()).unwrap_err(),
        EvmCodeError::Empty
    );
    assert_eq!(
        EvmCode::parse_hex("0x6", EvmFork::default()).unwrap_err(),
        EvmHexError::OddLength
    );
    assert_eq!(
        EvmCode::parse_hex("60zz", EvmFork::default()).unwrap_err(),
        EvmHexError::NotHex { index: 2 }
    );
    assert!(EvmCode::parse_hex("  0x6000\n", EvmFork::default()).is_ok());
}

#[test]
fn push_data_is_skipped_and_never_a_jumpdest() {
    // PUSH2 0x5b5b; JUMPDEST; PUSH1 0x5b
    let code = EvmCode::parse(&[0x61, 0x5b, 0x5b, 0x5b, 0x60, 0x5b], EvmFork::default()).unwrap();
    let offsets: Vec<u32> = code.ops().iter().map(|op| op.offset).collect();
    assert_eq!(offsets, [0, 3, 4]);
    assert_eq!(code.jumpdests().iter().copied().collect::<Vec<_>>(), [3]);
}

#[test]
fn a_push_cut_short_by_the_end_of_the_code_is_zero_padded() {
    let code = EvmCode::parse(&[0x00, 0x62, 0xaa], EvmFork::default()).unwrap();
    let push = &code.ops()[1];
    assert_eq!(push.opcode, Opcode::PUSH3);
    assert_eq!(push.immediate, [0xaa, 0, 0]);
    assert_eq!(push.len, 2);
    assert!(push.is_truncated());
    assert_eq!(push.end(), 3);
}

#[test]
fn a_leading_ef00_is_legacy_code_not_an_eof_container() {
    // As EOF, `EF 00 01 ...` would be a header; as legacy code it is an
    // undefined byte, STOP, ADD, and PUSH1 0xe0 as far as the sweep goes.
    let code = EvmCode::parse(&[0xef, 0x00, 0x01, 0x60, 0xe0], EvmFork::default()).unwrap();
    let opcodes: Vec<Opcode> = code.ops().iter().map(|op| op.opcode).collect();
    assert_eq!(
        opcodes,
        [Opcode::INVALID, Opcode::STOP, Opcode::ADD, Opcode::PUSH1]
    );
    assert_eq!(code.ops()[0].byte, 0xef);
    // `0xE0` is RJUMP in EOF; in legacy code it is push data here, and an
    // undefined instruction on its own.
    let rjump = EvmCode::parse(&[0xe0, 0x00, 0x00], EvmFork::default()).unwrap();
    assert_eq!(rjump.ops().len(), 3);
    assert_eq!(rjump.ops()[0].opcode, Opcode::INVALID);
}

#[test]
fn the_fork_gate_turns_later_opcodes_into_undefined_instructions() {
    let bytes = [0x5f, 0x5c, 0x1e, 0x1b, 0x46];
    let osaka = EvmCode::parse(&bytes, EvmFork::Osaka).unwrap();
    let opcodes: Vec<Opcode> = osaka.ops().iter().map(|op| op.opcode).collect();
    assert_eq!(
        opcodes,
        [
            Opcode::PUSH0,
            Opcode::TLOAD,
            Opcode::CLZ,
            Opcode::SHL,
            Opcode::CHAINID
        ]
    );
    let byzantium = EvmCode::parse(&bytes, EvmFork::Byzantium).unwrap();
    assert!(byzantium
        .ops()
        .iter()
        .all(|op| op.opcode == Opcode::INVALID));
    let cancun = EvmCode::parse(&bytes, EvmFork::Cancun).unwrap();
    assert_eq!(cancun.ops()[2].opcode, Opcode::INVALID);
    assert_eq!(cancun.ops()[1].opcode, Opcode::TLOAD);
    assert!(EvmFork::Homestead.defines(Opcode::DELEGATECALL));
    assert!(!EvmFork::Frontier.defines(Opcode::DELEGATECALL));
    assert!(!EvmFork::Osaka.defines(Opcode::RJUMP));
}

#[test]
fn disassembly_exposes_fork_gated_counts_and_shuffle_depths_before_cfg_analysis() {
    use architectura_core::OperandStackEffect::{Apply, Peek, Swap};
    let code = EvmCode::parse(&[0x8f, 0x9f, 0x57, 0x5f], EvmFork::Paris).unwrap();
    let shapes: Vec<_> = code
        .ops()
        .iter()
        .map(|op| (op.stack_effect(), op.required_stack_height()))
        .collect();
    assert_eq!(
        shapes,
        [
            (Peek, 16),
            (Swap, 17),
            (Apply { pops: 2, pushes: 0 }, 2),
            (Apply { pops: 0, pushes: 0 }, 0), // PUSH0 is INVALID before Shanghai
        ]
    );
    let shanghai = EvmCode::parse(&[0x5f], EvmFork::Shanghai).unwrap();
    assert_eq!(
        shanghai.ops()[0].stack_effect(),
        Apply { pops: 0, pushes: 1 }
    );
}

#[test]
fn unreachable_code_is_not_normalized_and_metadata_lands_there() {
    // PUSH1 0; PUSH1 0; RETURN; then a CBOR-looking trailer.
    let code = EvmCode::parse(
        &[
            0x60, 0x00, 0x60, 0x00, 0xf3, 0xa2, 0x64, 0x69, 0x70, 0x66, 0x73,
        ],
        EvmFork::default(),
    )
    .unwrap();
    let function = EvmFunction::normalize(&code);
    assert_eq!(function.unreachable_offsets(), [5, 6]);
    assert!(function.instruction_at(5).is_none());
    // The synthesized STOP past the end, and BAD_JUMP after it.
    let end = code.len() as u64;
    assert_eq!(
        function.instruction_at(end).unwrap().route().to_string(),
        "STOP"
    );
    assert_eq!(function.bad_jump_address(), end + 1);
    assert_eq!(function.address_range(), 0..end + 2);
}

#[test]
fn internal_calls_resolve_each_return_to_its_own_caller() {
    // A two-caller internal function:
    //  0: PUSH1 0x0a (ret A); PUSH1 0x14 (f); JUMP
    //  5: ...                  (unreachable filler)
    // 10: JUMPDEST; PUSH1 0x10 (ret B); PUSH1 0x14 (f); JUMP
    // 16: JUMPDEST; STOP
    // 20: JUMPDEST (f); JUMP (return)
    let mut bytes = vec![0x60, 0x0a, 0x60, 0x14, 0x56, 0, 0, 0, 0, 0];
    bytes.extend([0x5b, 0x60, 0x10, 0x60, 0x14, 0x56]);
    bytes.extend([0x5b, 0x00, 0, 0]);
    bytes.extend([0x5b, 0x56]);
    let code = EvmCode::parse(&bytes, EvmFork::default()).unwrap();
    let function = EvmFunction::normalize(&code);
    assert!(function.precise_analysis());
    let ret = &function.jump_targets()[&21];
    assert!(ret.resolved);
    assert_eq!(ret.targets.iter().copied().collect::<Vec<_>>(), [10, 16]);
    assert_eq!(
        function.instruction_at(21).unwrap().route(),
        Route::Jump { cases: 2 }
    );
    // The calls themselves each have one target.
    for call in [4, 15] {
        assert_eq!(
            function.jump_targets()[&call]
                .targets
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            [20]
        );
    }
}
