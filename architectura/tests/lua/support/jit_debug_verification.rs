use super::*;
#[path = "jit_debug_chunk.rs"]
mod fixture;
use fixture::{blob, chunk, uleb, Name, Prototype};

#[test]
fn retained_jit_names_preserve_typed_internal_names_binary_bytes_and_word_pcs() {
    use architectura::lua::{LuaJitLocalName as Internal, LuaLocalName as Local};
    let internal = [
        Internal::ForIndex,
        Internal::ForLimit,
        Internal::ForStep,
        Internal::ForGenerator,
        Internal::ForState,
        Internal::ForControl,
    ];
    for (v, o, fr2) in profiles() {
        for (id, kind) in internal.into_iter().enumerate() {
            let p = Prototype {
                words: 5,
                upvalues: 2,
                debug: Some(blob(
                    o,
                    4,
                    &[0, 1, 2, 3, 4],
                    &[b"\xffupvalue", b""],
                    &[
                        (Name::Text(b"header"), 0, 1),
                        (Name::Internal(id as u8 + 1), 1, 2),
                        (Name::Text(b"\xfflocal"), 0, 2),
                        (Name::Text(b"(for index)"), 2, 1),
                        (Name::Text(b"after"), 0, 2),
                    ],
                )),
                ..Prototype::default()
            };
            let bytes = chunk(v, o, fr2, false, &p);
            let m = LuaModule::parse(&bytes).unwrap();
            let d = m.debug_info(m.root_index()).unwrap().clone();
            drop(m);
            drop(bytes);
            // Encoded lifetimes include the header at PC zero. The public API
            // accepts serialized word PCs, so the first instruction is PC zero.
            assert_eq!(d.local_name_kind(0, 0), Some(Local::LuaJitInternal(kind)));
            assert_eq!(d.local_name(0, 1), Some(kind.as_bytes()));
            assert_eq!(d.local_name(1, 0), Some(b"\xfflocal".as_slice()));
            assert_eq!(d.local_name_kind(0, 2), Some(Local::Named(b"(for index)")));
            assert_eq!(d.local_name(1, 2), Some(b"after".as_slice()));
            assert_eq!(d.local_name(0, 4), None);
            assert_eq!(d.local_name(0, u32::MAX), None);
            assert_eq!(d.local_name(u32::MAX, 0), None);
            assert_eq!(d.upvalue_name(0), Some(b"\xffupvalue".as_slice()));
            assert_eq!(d.upvalue_name(1), Some(b"".as_slice()));
            assert_eq!(d.upvalue_name(2), None);
            let stripped = chunk(v, o, fr2, true, &p);
            let m = LuaModule::parse(&stripped).unwrap();
            let d = m.debug_info(m.root_index()).unwrap();
            assert_eq!(d.local_name(0, 0), None);
            assert_eq!(d.local_name_kind(0, 0), None);
            assert_eq!(d.upvalue_name(0), None);
        }
    }
}

#[test]
fn jit_names_match_native_suspended_frames_for_loops_scopes_varargs_and_captures() {
    use architectura::lua::{LuaJitLocalName as Internal, LuaLocalName as Local};
    let bytes = include_bytes!("../fixtures/debug-names-jit.luac");
    let oracle: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/debug-names-jit-native.json")).unwrap();
    let m = LuaModule::parse(bytes).unwrap();
    let root = m.root_index();
    let p = &m.prototypes()[root];
    let d = m.debug_info(root).unwrap();
    assert!(p.is_vararg);
    for row in oracle["probes"].as_array().unwrap() {
        let line = row["line"].as_u64().unwrap() as u32;
        let calls: Vec<_> = p
            .instructions()
            .iter()
            .enumerate()
            .filter(|(pc, i)| d.lines()[*pc] == line && i.code() == flua::Code::LjCall)
            .collect();
        assert_eq!(calls.len(), 1, "{row}");
        let pc = calls[0].0 as u32;
        let expected: Vec<_> = row["names"]
            .as_array()
            .unwrap()
            .iter()
            .map(|name| name.as_str().unwrap().as_bytes())
            .collect();
        let actual: Vec<_> = (0..u32::from(p.max_stack_size))
            .map_while(|slot| d.local_name(slot, pc))
            .collect();
        assert_eq!(actual, expected, "{row}");
        let kinds = match row["marker"].as_str().unwrap() {
            "numeric" => Some([Internal::ForIndex, Internal::ForLimit, Internal::ForStep]),
            "generic" => Some([
                Internal::ForGenerator,
                Internal::ForState,
                Internal::ForControl,
            ]),
            _ => None,
        };
        if let Some(kinds) = kinds {
            for (index, kind) in kinds.into_iter().enumerate() {
                assert_eq!(
                    d.local_name_kind(2 + index as u32, pc),
                    Some(Local::LuaJitInternal(kind))
                );
            }
        }
    }
    assert_eq!(p.children().len(), 1);
    for (index, key) in [(root, "upvalues"), (p.children()[0], "child_upvalues")] {
        let d = m.debug_info(index).unwrap();
        let actual: Vec<_> = (0..m.prototypes()[index].upvalue_count)
            .map(|slot| d.upvalue_name(slot).unwrap())
            .collect();
        let expected: Vec<_> = oracle[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|name| name.as_str().unwrap().as_bytes())
            .collect();
        assert_eq!(actual, expected);
    }
    let stripped =
        LuaModule::parse(include_bytes!("../fixtures/debug-names-jit-stripped.luac")).unwrap();
    for index in 0..stripped.prototypes().len() {
        let d = stripped.debug_info(index).unwrap();
        assert_eq!(d.local_name(0, 0), None);
        assert_eq!(d.upvalue_name(0), None);
    }
}

#[test]
fn retained_jit_locations_decode_all_line_widths_endiannesses_and_frame_layouts() {
    for (v, o, fr2) in profiles() {
        for span in [0, 255, 256, 65535, 65536] {
            let offsets = [0, span / 2, span];
            let p = Prototype {
                first: 17,
                span,
                debug: Some(blob(o, span, &offsets, &[b"u"], &[])),
                ..Prototype::default()
            };
            let bytes = chunk(v, o, fr2, false, &p);
            let m = LuaModule::parse(&bytes).unwrap();
            let info = m.debug_info(m.root_index()).unwrap();
            assert_eq!((info.first_line, info.last_line), (17, 17 + span));
            assert_eq!(info.lines(), offsets.map(|offset| 17 + offset));
            let base = m.prototypes()[m.root_index()].code_offset() as u64;
            for (pc, offset) in offsets.iter().enumerate() {
                let location = m
                    .source_location(m.root_index(), base + pc as u64 * 4)
                    .unwrap();
                assert_eq!(location.source, Some(b"debug".as_slice()));
                assert_eq!(location.line, 17 + offset);
            }
            assert_eq!(m.source_location(m.root_index(), base + 1), None);
            assert_eq!(m.source_location(m.root_index(), base + 12), None);
        }
        for strip in [false, true] {
            let bytes = chunk(
                v,
                o,
                fr2,
                strip,
                &Prototype {
                    debug: None,
                    ..Prototype::default()
                },
            );
            let m = LuaModule::parse(&bytes).unwrap();
            assert!(m.debug_info(m.root_index()).unwrap().lines().is_empty());
            assert_eq!(
                m.source_location(
                    m.root_index(),
                    m.prototypes()[m.root_index()].code_offset() as u64
                ),
                None
            );
        }
    }
}
fn profiles() -> impl Iterator<Item = (Version, Endianness, bool)> {
    [Version::LuaJit21, Version::LuaJit21BitOps]
        .into_iter()
        .flat_map(|v| {
            [Endianness::Little, Endianness::Big]
                .into_iter()
                .flat_map(move |o| [false, true].into_iter().map(move |fr2| (v, o, fr2)))
        })
}
fn admitted(v: Version, o: Endianness, fr2: bool, p: &Prototype) -> bool {
    let bytes = chunk(v, o, fr2, false, p);
    flua::Chunk::decode(&bytes).unwrap(); // These blobs all pass structural bounds.
    LuaModule::parse(&bytes).is_ok()
}
#[test]
fn jit_debug_handles_line_width_boundaries_and_both_frame_layouts() {
    for (v, o, fr2) in profiles() {
        for span in [0, 1, 255, 256, 65535, 65536, i32::MAX as u32] {
            let p = Prototype {
                first: 0,
                span,
                debug: Some(blob(o, span, &[0, span / 2, span], &[b""], &[])),
                ..Prototype::default()
            };
            assert!(admitted(v, o, fr2, &p));
            let bytes = chunk(v, o, fr2, false, &p);
            let m = LuaModule::parse(&bytes).unwrap();
            m.decode_function(m.root_index()).unwrap();
            assert_eq!(m.chunk().encode().unwrap(), bytes);
        }
        for p in [
            Prototype {
                debug: None,
                ..Prototype::default()
            },
            Prototype::default(),
        ] {
            assert!(admitted(v, o, fr2, &p));
            let stripped = chunk(v, o, fr2, true, &p);
            assert!(LuaModule::parse(&stripped).is_ok());
        }
    }
}
#[test]
fn jit_debug_rejects_out_of_interval_lines_and_signed_overflows() {
    for (v, o, fr2) in profiles() {
        for (first, span, lines, valid) in [
            (1, 4, [0, 1, 4], true),
            (1, 4, [0, 1, 5], false),
            (i32::MAX as u32, 0, [0, 0, 0], true),
            (i32::MAX as u32, 1, [0, 0, 0], false),
            (u32::MAX, 1, [0, 0, 0], false),
            (0, u32::MAX, [0, 0, 0], false),
        ] {
            let p = Prototype {
                first,
                span,
                debug: Some(blob(o, span, &lines, &[b"u"], &[])),
                ..Prototype::default()
            };
            assert_eq!(admitted(v, o, fr2, &p), valid);
        }
    }
}
#[test]
fn jit_debug_names_and_variable_streams_stay_inside_the_blob_and_end_exactly() {
    for (v, o, fr2) in profiles() {
        for debug in [
            vec![0, 1],
            vec![0, 1, 4, b'u'],
            vec![0, 1, 4, b'u', 0],
            vec![0, 1, 4, b'u', 0, b'x'],
            vec![0, 1, 4, b'u', 0, 0, 0],
            vec![0, 1, 4, 0, 0, 1, 0, 1, 0],
        ] {
            assert!(!admitted(
                v,
                o,
                fr2,
                &Prototype {
                    debug: Some(debug),
                    ..Prototype::default()
                }
            ));
        }
        for name in [
            Name::Internal(1),
            Name::Internal(2),
            Name::Internal(3),
            Name::Internal(4),
            Name::Internal(5),
            Name::Internal(6),
            Name::Text(b"\x07name"),
            Name::Text(b"\xff"),
        ] {
            assert!(admitted(
                v,
                o,
                fr2,
                &Prototype {
                    debug: Some(blob(o, 4, &[0, 1, 4], &[b""], &[(name, 0, 4)])),
                    ..Prototype::default()
                }
            ));
        }
    }
}
#[test]
fn jit_local_lifetimes_include_the_implicit_header_and_never_wrap_or_overfill() {
    for (v, o, fr2) in profiles() {
        for (ranges, valid) in [
            (vec![(0, 4), (0, 4)], true),
            (vec![(0, 2), (2, 2)], true),
            (vec![(4, 0)], true),
            (vec![(0, 0), (0, 4), (0, 4)], true),
            (vec![(0, 4), (0, 4), (0, 4)], false),
            (vec![(4, 1)], false),
            (vec![(5, 0)], false),
            (vec![(u32::MAX, 1)], false),
            (vec![(1, 0), (u32::MAX, 0)], false),
        ] {
            let locals: Vec<_> = ranges
                .into_iter()
                .map(|(delta, len)| (Name::Text(b"x"), delta, len))
                .collect();
            let p = Prototype {
                debug: Some(blob(o, 4, &[0, 1, 4], &[b"u"], &locals)),
                ..Prototype::default()
            };
            assert_eq!(admitted(v, o, fr2, &p), valid);
        }
    }
}
#[test]
fn jit_variable_uleb_fields_are_bounded_to_native_u32_decoding() {
    for (v, o, fr2) in profiles() {
        for (encoded, valid) in [
            (vec![0], true),
            (vec![0x80, 0], true),
            (vec![0x80, 0x80, 0x80, 0x80, 0], true),
            (vec![0x80, 0x80, 0x80, 0x80, 0x80, 0], false),
            (vec![0x80, 0x80, 0x80, 0x80, 0x10], false),
        ] {
            let mut debug = vec![0, 1, 4, b'u', 0, 1];
            debug.extend(encoded);
            debug.extend([0, 0]);
            assert_eq!(
                admitted(
                    v,
                    o,
                    fr2,
                    &Prototype {
                        debug: Some(debug),
                        ..Prototype::default()
                    }
                ),
                valid
            );
        }
        let mut debug = vec![0, 1, 4, b'u', 0, 1];
        uleb(1, &mut debug);
        uleb(u32::MAX, &mut debug);
        debug.push(0);
        assert!(!admitted(
            v,
            o,
            fr2,
            &Prototype {
                debug: Some(debug),
                ..Prototype::default()
            }
        ));
    }
}
#[test]
fn jit_debug_rows_names_and_source_share_constant_capture_and_template_budgets() {
    use architectura_core::{ResourceKind, ResourceLimits};
    for (v, o, fr2) in profiles() {
        let bytes = chunk(v, o, fr2, false, &Prototype::default());
        // Table + embedded entries=5, capture=1, lines=3, UV name=1, locals=2.
        // Source=5, table key=1, UV name=1, user local name=1.
        for (decode_rows, string_bytes, valid) in [(12, 8, true), (11, 8, false), (12, 7, false)] {
            let limits = ResourceLimits {
                decode_rows,
                string_bytes,
                ..ResourceLimits::STANDARD
            };
            let result = LuaModule::parse_with_resource_limits(
                &bytes,
                flua::ChunkLimits::default(),
                &limits,
            );
            assert_eq!(result.is_ok(), valid, "{v:?} {o:?} {fr2} {result:?}");
            if let Err(LuaDecodeError::Limit(e)) = result {
                assert!(matches!(
                    e.resource,
                    ResourceKind::DecodeRows | ResourceKind::StringBytes
                ));
            }
        }
        let bytes = chunk(
            v,
            o,
            fr2,
            false,
            &Prototype {
                children: vec![Prototype::default()],
                ..Prototype::default()
            },
        );
        let limits = ResourceLimits {
            nesting_depth: 1,
            ..ResourceLimits::STANDARD
        };
        assert!(
            matches!(LuaModule::parse_with_resource_limits(&bytes,flua::ChunkLimits::default(),&limits),Err(LuaDecodeError::Limit(e)) if e.resource==ResourceKind::NestingDepth)
        );
        assert!(!admitted(
            v,
            o,
            fr2,
            &Prototype {
                children: vec![Prototype {
                    debug: Some(vec![1]),
                    ..Prototype::default()
                }],
                ..Prototype::default()
            }
        ));
    }
}

#[test]
fn native_jit_debug_dumps_cover_every_line_width_nested_closures_and_internal_names() {
    for (width, bytes) in [
        (8, include_bytes!("../fixtures/debug-jit8.luac").as_slice()),
        (
            16,
            include_bytes!("../fixtures/debug-jit16.luac").as_slice(),
        ),
        (
            32,
            include_bytes!("../fixtures/debug-jit32.luac").as_slice(),
        ),
    ] {
        let m = LuaModule::parse(bytes).unwrap();
        assert!(m.prototypes().len() > 1);
        for index in 0..m.prototypes().len() {
            m.decode_function(index).unwrap();
        }
        assert_eq!(m.chunk().encode().unwrap(), bytes);
        // Independently inspect length-prefixed headers without traversing
        // constants or debug records, and prove the expected width is present.
        let mut at = 4;
        fn read(b: &[u8], at: &mut usize) -> usize {
            let mut n = 0;
            let mut shift = 0;
            loop {
                let byte = b[*at];
                *at += 1;
                n |= usize::from(byte & 127) << shift;
                if byte & 128 == 0 {
                    return n;
                }
                shift += 7;
            }
        }
        let flags = read(bytes, &mut at);
        assert_eq!(flags & 2, 0);
        let len = read(bytes, &mut at);
        at += len;
        let mut widths = vec![];
        loop {
            let len = read(bytes, &mut at);
            if len == 0 {
                break;
            }
            let end = at + len;
            at += 4;
            for _ in 0..3 {
                read(bytes, &mut at);
            }
            if read(bytes, &mut at) != 0 {
                read(bytes, &mut at);
                let span = read(bytes, &mut at);
                widths.push(if span < 256 {
                    8
                } else if span < 65536 {
                    16
                } else {
                    32
                });
            }
            at = end;
        }
        assert!(widths.contains(&width), "{widths:?}");
    }
}

#[test]
fn every_byte_mutations_and_truncations_of_jit_debug_containers_are_bounded() {
    let limits = architectura_core::ResourceLimits {
        decode_rows: 256,
        string_bytes: 512,
        nesting_depth: 8,
        ..architectura_core::ResourceLimits::STANDARD
    };
    let chunk_limits = flua::ChunkLimits {
        max_depth: 8,
        max_prototypes: 16,
        max_instructions: 256,
    };
    for (v, o, fr2) in profiles() {
        let original = chunk(
            v,
            o,
            fr2,
            false,
            &Prototype {
                children: vec![Prototype::default()],
                ..Prototype::default()
            },
        );
        let mut accepted = 0;
        let mut rejected = 0;
        for at in 0..original.len() {
            for bit in 0..8 {
                let mut data = original.clone();
                data[at] ^= 1 << bit;
                match LuaModule::parse_with_resource_limits(&data, chunk_limits, &limits) {
                    Ok(m) => {
                        accepted += 1;
                        for index in 0..m.prototypes().len() {
                            let _ = m.decode_function_with_limits(index, &limits);
                        }
                    }
                    Err(_) => rejected += 1,
                }
            }
            assert!(
                LuaModule::parse_with_resource_limits(&original[..at], chunk_limits, &limits)
                    .is_err()
            );
        }
        assert!(accepted > 0 && rejected > 0);
    }
}
