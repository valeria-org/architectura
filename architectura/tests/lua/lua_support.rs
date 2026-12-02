#[path = "support/encoding.rs"]
mod encoding;
use architectura::lua::{
    flua::{self, Code, Endianness, Version},
    *,
};
use architectura::reference::{
    BitVector, ConcreteEnvironment, ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig,
};
use architectura_core::{BinaryMode, InsnView, LiftCtx, ModeProfile, NoState, ResourceLimits};

fn word(version: Version, code: Code, fields: &[i64]) -> u32 {
    let info = code.op_code(version).unwrap();
    let mut instruction = flua::decode_word(version, u32::from(info.opcode), 0);
    for (i, &value) in fields.iter().enumerate() {
        assert!(instruction.set_field(i as u32, value));
    }
    instruction.encode().unwrap()
}
fn decode(version: Version, words: &[u32]) -> LuaFunction {
    let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    LuaFunction::decode_at(version, Endianness::Little, 0x1000, &bytes).unwrap()
}
fn return_word(version: Version) -> u32 {
    if version.is_luajit() {
        word(version, Code::LjRet0, &[0, 1])
    } else {
        word(version, Code::Return, &[0, 1, 0])
    }
}
fn jump_word(version: Version) -> u32 {
    if version.is_luajit() {
        word(version, Code::LjJmp, &[0, 0])
    } else if version == Version::Lua54 {
        word(version, Code::Jmp, &[0])
    } else {
        word(version, Code::Jmp, &[0, 0])
    }
}
fn execute(
    insn: &LuaInsn,
    version: Version,
    env: &mut ConcreteEnvironment,
) -> architectura::reference::ConcreteControl {
    let mut emitter = ReferenceEmitter::new(env, ReferenceEmitterConfig::default());
    let mut state = NoState;
    let mut ctx = LiftCtx {
        emitter: &mut emitter,
        arch: &LUA_MANIFEST,
        mode: mode_for_version(version),
        profile: ModeProfile::flat(64),
        insn_va: insn.address(),
        next_va: insn.next_address(),
        image: None,
        binary_mode: BinaryMode::Image,
        arch_state: &mut state,
    };
    let control = lift(&mut ctx, insn);
    match emitter.finish_vm(control).completion {
        Ok(ReferenceCompletion::Control(control)) => *control,
        other => panic!("execution failed: {other:?}"),
    }
}

fn next(control: &architectura::reference::ConcreteControl, fallthrough: u64) -> u64 {
    use architectura_core::{
        ControlDestination, ControlGuard, ControlTarget, ControlTransferInner,
    };
    let ControlTransferInner::Edges(edges) = control.inner() else {
        panic!("expected edges");
    };
    for successor in edges.successors() {
        let taken = match successor.guard() {
            ControlGuard::Always => true,
            ControlGuard::When(v) => !v.is_zero(),
            ControlGuard::Unless(v) => v.is_zero(),
            other => panic!("unexpected guard {other:?}"),
        };
        if taken {
            return match successor.destination() {
                ControlDestination::Target(ControlTarget::Direct(address)) => *address,
                ControlDestination::Target(ControlTarget::NextInstruction) => fallthrough,
                other => panic!("unexpected target {other:?}"),
            };
        }
    }
    panic!("no successor taken");
}

#[test]
fn truth_tests_skip_the_next_word_when_the_condition_does_not_match() {
    for &version in Version::ALL {
        for expected in [false, true] {
            let (code, fields) = if version.is_luajit() {
                (if expected { Code::LjIst } else { Code::LjIsf }, vec![0, 0])
            } else if version == Version::Lua54 {
                (Code::Test, vec![0, 0, 0, i64::from(expected)])
            } else {
                (Code::Test, vec![0, 0, i64::from(expected)])
            };
            let function = decode(
                version,
                &[
                    word(version, code, &fields),
                    jump_word(version),
                    return_word(version),
                ],
            );
            for (value, truthy) in [
                (NIL_VALUE, false),
                (FALSE_VALUE, false),
                (TRUE_VALUE, true),
                (INTEGER_TAG, true),
                (FLOAT_TAG, true),
            ] {
                let mut env = ConcreteEnvironment::new();
                frame(&mut env, value);
                let insn = &function.instructions()[0];
                let control = execute(insn, version, &mut env);
                assert_eq!(
                    next(&control, insn.next_address()),
                    if truthy == expected { 0x1004 } else { 0x1008 }
                );
            }
        }
    }
}

#[test]
fn payloads_are_combined_and_not_executable() {
    let version = Version::Lua54;
    for (code, fields, companion) in [
        (Code::Loadkx, vec![0, 0], Code::Extraarg),
        (Code::Newtable, vec![0, 0, 0, 0], Code::Extraarg),
        (Code::Setlist, vec![0, 1, 1, 1], Code::Extraarg),
        (Code::Add, vec![0, 0, 0, 0], Code::Mmbin),
        (Code::Addk, vec![0, 0, 0, 0], Code::Mmbink),
        (Code::Addi, vec![0, 0, 0, 0], Code::Mmbini),
    ] {
        let function = decode(
            version,
            &[
                word(version, code, &fields),
                if companion == Code::Extraarg {
                    word(version, companion, &[0])
                } else {
                    encoding::companion(code, 0, 0)
                },
                return_word(version),
            ],
        );
        assert_eq!(function.instructions()[0].byte_len(), 8);
        assert_eq!(function.instructions()[0].payload()[0].code(), companion);
        assert!(function.instruction_at(0x1004).is_none());
        lift_decoded_function_cfg(function, &ResourceLimits::STANDARD).unwrap();
    }
    let version = Version::Lua51;
    let function = decode(
        version,
        &[
            word(version, Code::Setlist, &[0, 1, 0]),
            0x003fffff,
            return_word(version),
        ],
    );
    assert_eq!(function.instructions()[0].payload()[0].code(), Code::Data);
    assert_eq!(function.instructions()[0].byte_len(), 8);
}

#[test]
fn malformed_streams_are_rejected() {
    let version = Version::Lua54;
    let invalid_sequences = [
        vec![0xffffffff],
        vec![word(version, Code::Extraarg, &[0]), return_word(version)],
        vec![word(version, Code::Mmbin, &[0, 0, 0]), return_word(version)],
        vec![word(version, Code::Loadkx, &[0, 0])],
        vec![word(version, Code::Loadkx, &[0, 0]), return_word(version)],
        vec![
            word(version, Code::Newtable, &[0, 0, 0, 0]),
            return_word(version),
        ],
        vec![
            word(version, Code::Add, &[0, 0, 0, 0]),
            word(version, Code::Mmbink, &[0]),
            return_word(version),
        ],
        vec![word(version, Code::Move, &[0, 0, 0])],
        vec![word(version, Code::Jmp, &[-2]), return_word(version)],
        vec![
            word(version, Code::Jmp, &[1]),
            word(version, Code::Loadkx, &[0, 0]),
            word(version, Code::Extraarg, &[0]),
            return_word(version),
        ],
        vec![word(version, Code::Jmp, &[0])],
        vec![
            word(version, Code::Test, &[0, 0, 0, 0]),
            return_word(version),
            return_word(version),
        ],
    ];
    for words in invalid_sequences {
        let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert!(
            LuaFunction::decode_at(version, Endianness::Little, 0x1000, &bytes).is_err(),
            "{words:?}"
        );
    }
    for bytes in [&[][..], &[0][..], &[0, 0, 0][..]] {
        assert!(LuaFunction::decode_at(version, Endianness::Little, 0, bytes).is_err());
    }
    assert!(LuaFunction::decode_at(
        version,
        Endianness::Little,
        u64::MAX - 2,
        &return_word(version).to_le_bytes()
    )
    .is_err());
    assert!(LuaFunction::decode_at(
        Version::Lua51,
        Endianness::Little,
        0,
        &word(Version::Lua51, Code::Closure, &[0, 0]).to_le_bytes()
    )
    .is_err());
}

#[test]
fn lua54_newtable_hints_are_verified_before_normalization_and_lifting() {
    let version = Version::Lua54;
    for (fields, extra, detail) in [
        (
            [0, 0, 0, 0],
            1,
            "Lua 5.4 NEWTABLE k flag disagrees with EXTRAARG",
        ),
        (
            [0, 0, 0, 1],
            0,
            "Lua 5.4 NEWTABLE k flag disagrees with EXTRAARG",
        ),
        (
            [0, 32, 0, 0],
            0,
            "Lua 5.4 NEWTABLE hash hint exceeds the VM domain",
        ),
        (
            [0, 0, 0, 1],
            1 << 23,
            "Lua 5.4 NEWTABLE array hint exceeds the VM domain",
        ),
    ] {
        let words = [
            word(version, Code::Newtable, &fields),
            word(version, Code::Extraarg, &[extra]),
            return_word(version),
        ];
        let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert!(matches!(
            LuaFunction::decode_at(version, Endianness::Little, 0x1000, &bytes),
            Err(LuaDecodeError::Invalid { detail: found, .. }) if found == detail
        ));
    }

    let valid = decode(
        version,
        &[
            word(version, Code::Newtable, &[0, 31, 255, 1]),
            word(version, Code::Extraarg, &[(1 << 23) - 1]),
            return_word(version),
        ],
    );
    assert_eq!(valid.instructions()[0].byte_len(), 8);
    // SETLIST consumes EXTRAARG only when k is set; unlike NEWTABLE, a zero
    // extra word is a valid (if redundant) extension.
    let setlist = decode(
        version,
        &[
            word(version, Code::Setlist, &[0, 1, 1, 1]),
            word(version, Code::Extraarg, &[0]),
            return_word(version),
        ],
    );
    assert_eq!(setlist.instructions()[0].byte_len(), 8);

    let source = include_bytes!("fixtures/common54.luac");
    let module = LuaModule::parse(source).unwrap();
    let root = module.root_index();
    let prototype = &module.prototypes()[root];
    let mut altered = source.to_vec();
    let offset = prototype.code_offset() + usize::from(prototype.is_vararg) * 4;
    altered[offset..offset + 4]
        .copy_from_slice(&word(version, Code::Newtable, &[0, 0, 0, 1]).to_le_bytes());
    altered[offset + 4..offset + 8]
        .copy_from_slice(&word(version, Code::Extraarg, &[0]).to_le_bytes());
    let malformed = LuaModule::parse(&altered).unwrap();
    assert!(matches!(
        malformed.decode_function(root),
        Err(LuaDecodeError::Invalid { detail, .. })
            if detail == "Lua 5.4 NEWTABLE k flag disagrees with EXTRAARG"
    ));
}

#[test]
fn version_specific_control_matches_the_interpreters() {
    let function = decode(
        Version::Lua54,
        &[
            word(Version::Lua54, Code::Forprep, &[0, 1]),
            word(Version::Lua54, Code::Move, &[0, 0]),
            word(Version::Lua54, Code::Forloop, &[0, 2]),
            return_word(Version::Lua54),
        ],
    );
    assert_eq!(
        function.instructions()[0].flow_control(),
        architectura_core::FlowClass::ConditionalBranch
    );
    assert_eq!(function.instructions()[0].branch_target(), Some(0x100c));
    let version = Version::LuaJit21BitOps;
    for code in [Code::LjLoop, Code::LjIloop, Code::LjIstype, Code::LjIsnum] {
        let literal = match code {
            Code::LjIstype => 5,
            Code::LjIsnum => 15,
            _ => 99,
        };
        let function = decode(
            version,
            &[word(version, code, &[0, literal]), return_word(version)],
        );
        assert_eq!(
            function.instructions()[0].flow_control(),
            architectura_core::FlowClass::Sequential
        );
        assert_eq!(function.instructions()[0].branch_target(), None);
    }
    let function = decode(
        version,
        &[
            word(version, Code::LjIsnext, &[3, 0]),
            word(version, Code::LjItern, &[3, 2, 3]),
            word(version, Code::LjIterl, &[3, -2]),
            return_word(version),
        ],
    );
    assert_eq!(
        function.instructions()[0].flow_control(),
        architectura_core::FlowClass::UnconditionalBranch
    );
    for code in [
        Code::LjJfori,
        Code::LjJforl,
        Code::LjJiterl,
        Code::LjJloop,
        Code::LjJfuncf,
        Code::LjJfuncv,
        Code::LjFuncf,
        Code::LjIfuncf,
        Code::LjFuncv,
        Code::LjIfuncv,
        Code::LjFuncc,
        Code::LjFunccw,
    ] {
        let bytes = word(version, code, &[0, 0]).to_le_bytes();
        assert!(LuaFunction::decode_at(version, Endianness::Little, 0, &bytes).is_err());
    }
}

#[test]
fn big_endian_words_and_decoder_mode_checks() {
    use architectura_core::{DecodeContext, Decoder, EnabledFeatures};
    let version = Version::Lua53;
    let words = [word(version, Code::Move, &[1, 0, 0]), return_word(version)];
    let bytes: Vec<_> = words.iter().flat_map(|w| w.to_be_bytes()).collect();
    let function = LuaFunction::decode_at(version, Endianness::Big, 0x1000, &bytes).unwrap();
    assert_eq!(function.instructions()[0].instruction().word(), words[0]);
    let decoder = LuaDecoder::new(function);
    for (mode, succeeds) in [(LUA53, true), (LUA54, false)] {
        let context = DecodeContext::for_manifest(
            &LUA_MANIFEST,
            mode,
            EnabledFeatures::empty(),
            architectura_core::NoDecodeState,
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        assert_eq!(decoder.decode(&bytes, 0x1000, &context).is_ok(), succeeds);
        assert!(decoder.decode(&bytes, 0x1001, &context).is_err());
    }
}

#[test]
fn chunk_truncation_and_admission_limits_fail_cleanly() {
    let bytes = include_bytes!("fixtures/common54.luac");
    for length in 0..bytes.len() {
        assert!(LuaModule::parse(&bytes[..length]).is_err());
    }
    let limits = flua::ChunkLimits {
        max_prototypes: 0,
        ..flua::ChunkLimits::default()
    };
    assert!(matches!(
        LuaModule::parse_with_limits(bytes, limits),
        Err(LuaDecodeError::Chunk(flua::ChunkError::ResourceLimit))
    ));
    let module = LuaModule::parse(bytes).unwrap();
    assert!(module.decode_function(module.prototypes().len()).is_err());
}

#[test]
fn every_executable_opcode_has_a_lift_route() {
    for &version in Version::ALL {
        for info in flua::op_codes(version) {
            let code = info.code;
            if matches!(
                code,
                Code::Extraarg
                    | Code::Mmbin
                    | Code::Mmbini
                    | Code::Mmbink
                    | Code::LjJfori
                    | Code::LjJforl
                    | Code::LjJiterl
                    | Code::LjJloop
                    | Code::LjJfuncf
                    | Code::LjJfuncv
                    | Code::LjFuncf
                    | Code::LjIfuncf
                    | Code::LjFuncv
                    | Code::LjIfuncv
                    | Code::LjFuncc
                    | Code::LjFunccw
            ) || (version == Version::Lua51 && code == Code::Closure)
            {
                continue;
            }
            let mut insn = flua::decode_word(version, u32::from(info.opcode), 0);
            for i in 0..insn.op_count() {
                insn.set_field(i, 0);
            }
            // A standalone Lua 5.4 CALL/SETLIST has no preceding instruction
            // to establish the open input range used when B is zero.
            if version == Version::Lua54
                && matches!(code, Code::Call | Code::Tailcall | Code::Setlist)
            {
                insn.set_b(1);
            }
            if matches!(code, Code::LjIterl | Code::LjIiterl) {
                insn.set_a(3); // ITERL writes the control slot at A-1
            }
            if code == Code::Tforloop && version != Version::Lua51 {
                insn.set_a(if version == Version::Lua54 { 0 } else { 2 });
            }
            if code == Code::Setlist {
                insn.set_c(1);
            }
            if code == Code::Concat {
                if version == Version::Lua54 {
                    insn.set_b(2);
                } else {
                    insn.set_c(1);
                }
            }
            if code == Code::LjCat {
                insn.set_c(1);
            }
            if matches!(code, Code::LjRet | Code::LjRet0) {
                insn.set_d(1);
            }
            if code == Code::LjRet1 {
                insn.set_d(2);
            }
            if code == Code::LjCall {
                insn.set_c(1);
            }
            if code == Code::LjCallt {
                insn.set_d(1);
            }
            if matches!(code, Code::LjIterc | Code::LjItern) {
                insn.set_a(3);
                insn.set_b(2);
                insn.set_c(3);
            }
            if code == Code::LjIsnext {
                insn.set_a(3);
            }
            if matches!(code, Code::LjIstype | Code::LjIsnum) {
                insn.set_d(if code == Code::LjIsnum { 15 } else { 5 });
            }
            if code == Code::LjTsetm {
                insn.set_a(1);
            }
            if code == Code::Tforcall || code == Code::Tforloop && version == Version::Lua51 {
                insn.set_c(1);
            }
            let mut words = if matches!(code, Code::Forprep | Code::Forloop) {
                let body = if version == Version::Lua54 {
                    word(version, Code::Move, &[0, 0])
                } else {
                    word(version, Code::Move, &[0, 0, 0])
                };
                let step_offset = if version == Version::Lua54 { 2 } else { -2 };
                if code == Code::Forprep {
                    insn.set_field(1, 1);
                    vec![
                        insn.encode().unwrap(),
                        body,
                        word(version, Code::Forloop, &[0, step_offset]),
                    ]
                } else {
                    insn.set_field(1, step_offset);
                    vec![
                        word(version, Code::Forprep, &[0, 1]),
                        body,
                        insn.encode().unwrap(),
                    ]
                }
            } else if matches!(code, Code::LjFori | Code::LjForl | Code::LjIforl) {
                let body = word(version, Code::LjMov, &[4, 3]);
                if code == Code::LjFori {
                    insn.set_field(1, 2);
                    vec![
                        insn.encode().unwrap(),
                        body,
                        word(version, Code::LjForl, &[0, -2]),
                    ]
                } else {
                    insn.set_field(1, -2);
                    vec![
                        word(version, Code::LjFori, &[0, 2]),
                        body,
                        insn.encode().unwrap(),
                    ]
                }
            } else if code == Code::Tforloop && version != Version::Lua51 {
                vec![
                    word(version, Code::Tforcall, &[0, 0, 1]),
                    insn.encode().unwrap(),
                ]
            } else if matches!(code, Code::LjIterl | Code::LjIiterl) {
                vec![
                    word(version, Code::LjIterc, &[3, 2, 3]),
                    insn.encode().unwrap(),
                ]
            } else if code == Code::LjItern {
                vec![
                    word(version, Code::LjIsnext, &[3, 0]),
                    insn.encode().unwrap(),
                    word(version, Code::LjIterl, &[3, -2]),
                ]
            } else {
                vec![insn.encode().unwrap()]
            };
            if info.flow_control == flua::FlowControl::ConditionalBranch
                && insn.branch_displacement().is_none()
                && !matches!(code, Code::LjIstype | Code::LjIsnum)
            {
                words.push(jump_word(version));
            }
            if code == Code::Loadkx || (version == Version::Lua54 && code == Code::Newtable) {
                words.push(word(version, Code::Extraarg, &[0]));
            } else if version == Version::Lua54 {
                let companion = match code {
                    Code::Add
                    | Code::Sub
                    | Code::Mul
                    | Code::Mod
                    | Code::Pow
                    | Code::Div
                    | Code::Idiv
                    | Code::Band
                    | Code::Bor
                    | Code::Bxor
                    | Code::Shl
                    | Code::Shr => Some(Code::Mmbin),
                    Code::Addk
                    | Code::Subk
                    | Code::Mulk
                    | Code::Modk
                    | Code::Powk
                    | Code::Divk
                    | Code::Idivk
                    | Code::Bandk
                    | Code::Bork
                    | Code::Bxork => Some(Code::Mmbink),
                    Code::Addi | Code::Shri | Code::Shli => Some(Code::Mmbini),
                    _ => None,
                };
                if companion.is_some() {
                    words.push(encoding::companion(code, 0, 0));
                }
            }
            if code == Code::Tforprep {
                words.push(word(version, Code::Tforcall, &[0, 0, 1, 0]));
                words.push(word(version, Code::Tforloop, &[0, 2]));
            } else if code == Code::Tforcall {
                let base = if version == Version::Lua54 { 0 } else { 2 };
                words.push(word(version, Code::Tforloop, &[base, 0]));
            } else if code == Code::LjIsnext {
                words.push(word(version, Code::LjItern, &[3, 2, 3]));
                words.push(word(version, Code::LjIterl, &[3, -2]));
            }
            words.extend([return_word(version), return_word(version)]);
            let function = decode(version, &words);
            lift_decoded_function_cfg(function, &ResourceLimits::STANDARD)
                .unwrap_or_else(|e| panic!("{version:?} {code:?}: {e}"));
        }
    }
}

#[test]
fn raw_decode_limits_are_checked_before_admission() {
    let bytes = return_word(Version::Lua54).to_le_bytes();
    for limits in [
        ResourceLimits {
            input_bytes: 3,
            ..ResourceLimits::STANDARD
        },
        ResourceLimits {
            decode_rows: 0,
            ..ResourceLimits::STANDARD
        },
        ResourceLimits {
            instruction_bytes: 3,
            ..ResourceLimits::STANDARD
        },
        ResourceLimits {
            instruction_operands: 5,
            ..ResourceLimits::STANDARD
        },
    ] {
        assert!(matches!(
            LuaFunction::decode_at_with_limits(
                Version::Lua54,
                Endianness::Little,
                0,
                &bytes,
                &limits
            ),
            Err(LuaDecodeError::Limit(_))
        ));
    }
}

#[test]
fn module_operands_are_checked_against_prototype_metadata() {
    let bytes = include_bytes!("fixtures/common54.luac");
    let module = LuaModule::parse(bytes).unwrap();
    let root = module.root_index();
    for encoded in [
        word(Version::Lua54, Code::Move, &[255, 0, 0, 0]),
        word(Version::Lua54, Code::Getupval, &[0, 255, 0, 0]),
        word(Version::Lua54, Code::Loadk, &[0, 65535]),
        word(Version::Lua54, Code::Closure, &[0, 65535]),
    ] {
        let mut chunk = module.chunk().clone();
        chunk.prototypes_mut()[root].instructions_mut()[0] =
            flua::decode_word(Version::Lua54, encoded, 0);
        let altered = chunk.encode().unwrap();
        assert!(LuaModule::parse(&altered)
            .unwrap()
            .decode_function(root)
            .is_err());
    }
}
fn frame(env: &mut ConcreteEnvironment, value: u128) {
    env.set_register(LUA_FRAME, BitVector::from_u64(0x2000, 64).unwrap())
        .unwrap();
    env.initialize_memory_bytes(
        LUA_STATE_SPACE,
        &BitVector::from_u64(0x2000, 64).unwrap(),
        &value.to_le_bytes(),
    )
    .unwrap();
}
fn slot_value(env: &ConcreteEnvironment, index: u64) -> u128 {
    let mut bytes = [0; 16];
    for (offset, byte) in bytes.iter_mut().enumerate() {
        *byte = env
            .memory_byte(
                LUA_STATE_SPACE,
                &BitVector::from_u64(0x2000 + index * 16 + offset as u64, 64).unwrap(),
            )
            .unwrap();
    }
    u128::from_le_bytes(bytes)
}

#[test]
fn all_dialects_copy_boxed_values_exactly() {
    for &version in Version::ALL {
        let mov = if version.is_luajit() {
            Code::LjMov
        } else {
            Code::Move
        };
        let function = decode(
            version,
            &[
                word(
                    version,
                    mov,
                    &[1, 0, 0][..if version.is_luajit() { 2 } else { 3 }],
                ),
                return_word(version),
            ],
        );
        let value = 0x9876543210abcdef1234567890abcdef;
        let mut env = ConcreteEnvironment::new();
        frame(&mut env, value);
        execute(&function.instructions()[0], version, &mut env);
        assert_eq!(slot_value(&env, 1), value);
    }
}

#[test]
fn not_obeys_lua_truthiness_including_zero_and_empty_objects() {
    for &version in Version::ALL {
        let not = if version.is_luajit() {
            Code::LjNot
        } else {
            Code::Not
        };
        let function = decode(
            version,
            &[
                word(
                    version,
                    not,
                    &[1, 0, 0][..if version.is_luajit() { 2 } else { 3 }],
                ),
                return_word(version),
            ],
        );
        for (value, expected) in [
            (NIL_VALUE, TRUE_VALUE),
            (FALSE_VALUE, TRUE_VALUE),
            (TRUE_VALUE, FALSE_VALUE),
            (INTEGER_TAG, FALSE_VALUE),
            (FLOAT_TAG, FALSE_VALUE),
            (4u128 << 64, FALSE_VALUE),
        ] {
            let mut env = ConcreteEnvironment::new();
            frame(&mut env, value);
            execute(&function.instructions()[0], version, &mut env);
            assert_eq!(slot_value(&env, 1), expected, "{version:?}: {value:#x}");
        }
    }
}

#[test]
fn lua54_signed_integer_and_float_literals_are_boxed_exactly() {
    for (code, expected) in [
        (Code::Loadi, INTEGER_TAG | u128::from((-12i64) as u64)),
        (Code::Loadf, FLOAT_TAG | u128::from((-12f64).to_bits())),
    ] {
        let function = decode(
            Version::Lua54,
            &[
                word(Version::Lua54, code, &[0, -12]),
                return_word(Version::Lua54),
            ],
        );
        let mut env = ConcreteEnvironment::new();
        frame(&mut env, 0);
        execute(&function.instructions()[0], Version::Lua54, &mut env);
        assert_eq!(slot_value(&env, 0), expected);
    }
}

#[test]
fn real_chunks_parse_normalize_and_lift_every_prototype() {
    let fixtures: &[&[u8]] = &[
        include_bytes!("fixtures/common51.luac"),
        include_bytes!("fixtures/common52.luac"),
        include_bytes!("fixtures/common53.luac"),
        include_bytes!("fixtures/common54.luac"),
        include_bytes!("fixtures/common-luajit.luac"),
        include_bytes!("fixtures/bitops-luajit.luac"),
    ];
    for bytes in fixtures {
        let module = LuaModule::parse(bytes).unwrap();
        assert!(module.prototypes().len() > 1);
        for index in 0..module.prototypes().len() {
            let function = module
                .decode_function(index)
                .unwrap_or_else(|e| panic!("{:?} prototype {index}: {e}", module.header().version));
            assert_eq!(
                function.code_base(),
                module.prototypes()[index].code_offset() as u64
            );
            let lifted = lift_function_cfg(&module, index, &ResourceLimits::STANDARD)
                .unwrap_or_else(|e| panic!("{:?} prototype {index}: {e}", module.header().version));
            assert_eq!(lifted.mode, mode_for_version(module.header().version));
            assert_eq!(
                lifted.outcome.function.completion(),
                architectura::ir::Completion::Complete
            );
        }
    }
}
