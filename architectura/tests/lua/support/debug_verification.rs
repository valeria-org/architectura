use super::*;
#[path = "debug_chunk.rs"]
mod fixture;
use fixture::{chunk, Prototype};

#[test]
fn retained_puc_names_preserve_binary_bytes_and_active_register_lifetimes() {
    for (v, o) in versions() {
        let bytes = chunk(
            v,
            o,
            &Prototype {
                locals: vec![
                    (Some(b"a\xff\0b"), 0, 1),
                    (Some(b"second"), 0, 3),
                    (Some(b"third"), 1, 3),
                ],
                names: vec![Some(b"u\0\xfe")],
                ..Prototype::default()
            },
        );
        let m = LuaModule::parse(&bytes).unwrap();
        let d = m.debug_info(m.root_index()).unwrap();
        assert_eq!(d.local_name(0, 0), Some(b"a\xff\0b".as_slice()));
        assert_eq!(
            d.local_name_kind(0, 0),
            Some(architectura::lua::LuaLocalName::Named(b"a\xff\0b"))
        );
        assert_eq!(d.local_name(1, 0), Some(b"second".as_slice()));
        assert_eq!(d.local_name(0, 1), Some(b"second".as_slice()));
        assert_eq!(d.local_name(1, 1), Some(b"third".as_slice()));
        assert_eq!(d.local_name(0, 3), None);
        assert_eq!(d.local_name(u32::MAX, 0), None);
        assert_eq!(d.upvalue_name(0), Some(b"u\0\xfe".as_slice()));
        assert_eq!(d.upvalue_name(1), None);
    }
}

#[test]
fn retained_puc_lines_reconstruct_original_word_locations_and_inherited_binary_sources() {
    for (v, o) in versions() {
        let source = b"@binary\xff\0source.lua";
        let expected = if v == Version::Lua54 {
            vec![11, 19, 18]
        } else {
            vec![0, 20, i32::MAX as u32]
        };
        let child = Prototype {
            first: 10,
            last: 20,
            source: None,
            lines: if v == Version::Lua54 {
                vec![1, 128, 255]
            } else {
                expected.clone()
            },
            absolute: if v == Version::Lua54 {
                vec![(1, 19)]
            } else {
                vec![]
            },
            ..Prototype::default()
        };
        let bytes = chunk(
            v,
            o,
            &Prototype {
                source: Some(source),
                children: vec![child],
                ..Prototype::default()
            },
        );
        let m = LuaModule::parse(&bytes).unwrap();
        let index = m.prototypes()[m.root_index()].children()[0];
        let info = m.debug_info(index).unwrap();
        assert_eq!((info.first_line, info.last_line), (10, 20));
        assert_eq!(info.lines(), expected);
        let base = m.prototypes()[index].code_offset() as u64;
        for (pc, &line) in expected.iter().enumerate() {
            let location = m.source_location(index, base + pc as u64 * 4).unwrap();
            assert_eq!(location.line, line);
            assert_eq!(location.source, Some(source.as_slice()));
        }
        for address in [base - 1, base + 1, base + 12, u64::MAX] {
            assert_eq!(m.source_location(index, address), None);
        }
        assert_eq!(m.source_location(usize::MAX, base), None);
        assert!(m.debug_info(usize::MAX).is_none());
    }
}

#[test]
fn absent_puc_lines_do_not_fabricate_locations() {
    for (v, o) in versions() {
        let bytes = chunk(
            v,
            o,
            &Prototype {
                first: 5,
                last: 9,
                lines: vec![],
                ..Prototype::default()
            },
        );
        let m = LuaModule::parse(&bytes).unwrap();
        let info = m.debug_info(m.root_index()).unwrap();
        assert_eq!((info.first_line, info.last_line), (5, 9));
        assert!(info.lines().is_empty());
        assert_eq!(
            m.source_location(
                m.root_index(),
                m.prototypes()[m.root_index()].code_offset() as u64
            ),
            None
        );
    }
}

#[test]
fn retained_lua54_lines_apply_absolute_anchors_and_signed_deltas_at_every_word() {
    for o in [Endianness::Little, Endianness::Big] {
        let mut p = Prototype {
            words: 300,
            first: 100,
            last: 3000,
            lines: vec![255; 300],
            locals: vec![],
            ..Prototype::default()
        };
        p.lines[0] = 128;
        p.lines[128] = 128;
        p.lines[256] = 128;
        p.absolute = vec![(0, 1000), (128, 2000), (256, 3000)];
        let bytes = chunk(Version::Lua54, o, &p);
        let m = LuaModule::parse(&bytes).unwrap();
        let lines = m.debug_info(m.root_index()).unwrap().lines();
        for (pc, &line) in lines.iter().enumerate() {
            let (anchor, start) = if pc < 128 {
                (0, 1000)
            } else if pc < 256 {
                (128, 2000)
            } else {
                (256, 3000)
            };
            assert_eq!(line, start - (pc - anchor) as u32, "word {pc}");
        }
    }
}

fn versions() -> impl Iterator<Item = (Version, Endianness)> {
    [
        Version::Lua51,
        Version::Lua52,
        Version::Lua53,
        Version::Lua54,
    ]
    .into_iter()
    .flat_map(|v| {
        [Endianness::Little, Endianness::Big]
            .into_iter()
            .map(move |o| (v, o))
    })
}
fn admitted(v: Version, o: Endianness, p: &Prototype) -> bool {
    let bytes = chunk(v, o, p);
    LuaModule::parse(&bytes).is_ok()
}
#[test]
fn debug_line_counts_and_signed_line_domains_are_checked_in_every_puc_dialect() {
    for (v, o) in versions() {
        let p = Prototype::default();
        let bytes = chunk(v, o, &p);
        let m = LuaModule::parse(&bytes).unwrap();
        m.decode_function(m.root_index()).unwrap();
        for lines in [vec![], vec![0, 0, 0], vec![1, 2, 3]] {
            assert!(admitted(v, o, &Prototype { lines, ..p.clone() }));
        }
        for lines in [vec![1], vec![1, 2], vec![1, 2, 3, 4]] {
            assert!(!admitted(v, o, &Prototype { lines, ..p.clone() }));
        }
        if v != Version::Lua54 {
            assert!(!admitted(
                v,
                o,
                &Prototype {
                    lines: vec![1, u32::MAX, 1],
                    ..p.clone()
                }
            ));
        }
        for (first, last, valid) in [
            (4, 3, false),
            (0, 0, true),
            (2, 2, true),
            (0x80000000, 0x80000000, false),
        ] {
            assert_eq!(
                admitted(
                    v,
                    o,
                    &Prototype {
                        first,
                        last,
                        ..p.clone()
                    }
                ),
                valid
            );
        }
    }
}
#[test]
fn lua54_absolute_lines_match_markers_order_ranges_and_signed_reconstruction() {
    let v = Version::Lua54;
    for o in [Endianness::Little, Endianness::Big] {
        for (lines, absolute, valid) in [
            (vec![1, 128, 255], vec![(1, 5)], true),
            (vec![128, 1, 128], vec![(0, 0), (2, 10)], true),
            (vec![1, 128, 1], vec![], false),
            (vec![1, 1, 1], vec![(1, 5)], false),
            (vec![128, 1, 128], vec![(2, 10), (0, 0)], false),
            (vec![128, 1, 128], vec![(0, 0), (0, 10)], false),
            (vec![1, 1, 128], vec![(3, 10)], false),
            (vec![], vec![(0, 0)], false),
            (vec![255, 0, 0], vec![], false),
            (vec![128, 1, 0], vec![(0, i32::MAX as u32)], false),
            (vec![128, 255, 0], vec![(0, 0)], false),
            (vec![128, 0, 0], vec![(0, 0x80000000)], false),
        ] {
            assert_eq!(
                admitted(
                    v,
                    o,
                    &Prototype {
                        lines,
                        absolute,
                        ..Prototype::default()
                    }
                ),
                valid
            );
        }
    }
}
#[test]
fn lua54_absolute_line_lookup_estimates_cannot_select_a_missing_or_future_anchor() {
    for o in [Endianness::Little, Endianness::Big] {
        for (words, anchors, valid) in [
            (257, vec![128, 256], true),
            (257, vec![0, 127, 255], true),
            (256, vec![200], true),
            (257, vec![200], false),
            (300, vec![256, 257], false),
            (400, vec![0, 300, 384], false),
            (400, vec![0, 256, 384], true),
            (400, vec![], true),
        ] {
            let mut p = Prototype {
                words,
                lines: vec![0; words],
                locals: vec![],
                ..Prototype::default()
            };
            for &pc in &anchors {
                p.lines[pc] = 128;
            }
            p.absolute = anchors.into_iter().map(|pc| (pc as u32, 1)).collect();
            assert_eq!(admitted(Version::Lua54, o, &p), valid, "{p:?}");
        }
    }
}

#[test]
fn lua54_anchor_admission_matches_the_native_lookup_preconditions_for_every_pc() {
    let positions = [0, 127, 128, 129, 200, 255, 256, 257, 300, 383, 384, 399];
    for mask in 0..1usize << positions.len() {
        let anchors: Vec<_> = positions
            .iter()
            .copied()
            .enumerate()
            .filter_map(|(bit, pc)| (mask & (1 << bit) != 0).then_some(pc))
            .collect();
        // Independently execute getbaseline's initial estimate assertion at
        // every PC, including its no-anchor and before-first-anchor cases.
        let safe = (0..400).all(|pc| {
            if anchors.first().is_none_or(|&first| pc < first) {
                return true;
            }
            let estimate = (pc / 128) as isize - 1;
            estimate < 0
                || anchors
                    .get(estimate as usize)
                    .is_some_and(|&base| base <= pc)
        });
        let mut p = Prototype {
            words: 400,
            lines: vec![0; 400],
            locals: vec![],
            ..Prototype::default()
        };
        for &pc in &anchors {
            p.lines[pc] = 128;
        }
        p.absolute = anchors.into_iter().map(|pc| (pc as u32, 1)).collect();
        assert_eq!(
            admitted(Version::Lua54, Endianness::Little, &p),
            safe,
            "mask={mask:#x}"
        );
    }
}
#[test]
fn debug_local_lifetimes_are_sorted_in_bounds_and_fit_the_frame() {
    for (v, o) in versions() {
        for (ranges, valid) in [
            (vec![(0, 3), (0, 3)], true),
            (vec![(0, 1), (1, 2), (2, 3)], true),
            (vec![(0, 0), (0, 3), (0, 3), (3, 3)], true),
            (vec![(0, 3), (0, 3), (0, 3)], false),
            (vec![(2, 3), (1, 2)], false),
            (vec![(2, 1)], false),
            (vec![(0, 4)], false),
            (vec![(4, 4)], false),
            (vec![(0x80000000, 0x80000000)], false),
        ] {
            let p = Prototype {
                locals: ranges.into_iter().map(|(a, b)| (None, a, b)).collect(),
                ..Prototype::default()
            };
            assert_eq!(admitted(v, o, &p), valid, "{v:?} {o:?} {p:?}");
        }
    }
}
#[test]
fn nested_debug_tables_are_checked_before_a_module_is_published() {
    for (v, o) in versions() {
        let p = Prototype {
            children: vec![Prototype {
                lines: vec![1],
                ..Prototype::default()
            }],
            ..Prototype::default()
        };
        assert!(!admitted(v, o, &p));
    }
}
#[test]
fn debug_records_sources_and_names_share_inventory_budgets() {
    use architectura_core::{ResourceKind, ResourceLimits};
    for (v, o) in versions() {
        // One constant + one capture + three line rows + local + upvalue name.
        let bytes = chunk(v, o, &Prototype::default());
        for (rows, strings, valid) in [(7, 19, true), (6, 19, false), (7, 18, false)] {
            let limits = ResourceLimits {
                decode_rows: rows,
                string_bytes: strings,
                ..ResourceLimits::STANDARD
            };
            let result = LuaModule::parse_with_resource_limits(
                &bytes,
                flua::ChunkLimits::default(),
                &limits,
            );
            assert_eq!(result.is_ok(), valid, "{v:?} {o:?} {result:?}");
            if let Err(LuaDecodeError::Limit(limit)) = result {
                assert!(matches!(
                    limit.resource,
                    ResourceKind::DecodeRows | ResourceKind::StringBytes
                ));
            }
        }
        let nested = chunk(
            v,
            o,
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
            matches!(LuaModule::parse_with_resource_limits(&nested,flua::ChunkLimits::default(),&limits),Err(LuaDecodeError::Limit(e)) if e.resource==ResourceKind::NestingDepth)
        );
    }
}

#[test]
fn structural_container_success_does_not_bypass_debug_consistency_admission() {
    for (v, o) in versions() {
        for p in [
            Prototype {
                lines: vec![1],
                ..Prototype::default()
            },
            Prototype {
                locals: vec![(Some(b"x"), 2, 1)],
                ..Prototype::default()
            },
            Prototype {
                first: 4,
                last: 3,
                ..Prototype::default()
            },
        ] {
            let bytes = chunk(v, o, &p);
            flua::Chunk::decode(&bytes).unwrap();
            assert!(matches!(
                LuaModule::parse(&bytes),
                Err(LuaDecodeError::Invalid { .. })
            ));
        }
    }
}

#[test]
fn native_compiler_debug_tables_cover_dense_and_sparse_lines_nested_closures_and_constant_locals() {
    for source in [
        include_bytes!("../fixtures/debug51.luac").as_slice(),
        include_bytes!("../fixtures/debug52.luac").as_slice(),
        include_bytes!("../fixtures/debug53.luac").as_slice(),
        include_bytes!("../fixtures/debug54.luac").as_slice(),
        include_bytes!("../fixtures/debug-const54.luac").as_slice(),
    ] {
        let m = LuaModule::parse(source).unwrap();
        assert!(m.prototypes().len() > 1);
        for index in 0..m.prototypes().len() {
            m.decode_function(index).unwrap();
        }
        assert_eq!(m.chunk().encode().unwrap(), source);
    }
}

#[test]
fn mutated_debug_containers_have_bounded_success_or_typed_failure() {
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
    for (v, o) in versions() {
        let original = chunk(
            v,
            o,
            &Prototype {
                children: vec![Prototype::default()],
                ..Prototype::default()
            },
        );
        let mut accepted = 0;
        let mut rejected = 0;
        for at in 0..original.len() {
            for bit in 0..8 {
                let mut bytes = original.clone();
                bytes[at] ^= 1 << bit;
                match LuaModule::parse_with_resource_limits(&bytes, chunk_limits, &limits) {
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
