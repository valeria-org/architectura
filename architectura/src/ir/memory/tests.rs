use super::*;
use crate::ir::{
    test_cfg_block, test_memory_request, BasicBlock, BlockValue, Fragment, RtlEmitter, Terminator,
};
use crate::x86::{regmap, X86_MANIFEST};
use architectura_core::{
    ControlEffect, IrEmitter, MemoryAccessRequest, MemoryEndian, RegisterDesc,
};

fn fragment(build: impl FnOnce(&mut RtlEmitter)) -> Fragment {
    let mut emitter = RtlEmitter::new();
    build(&mut emitter);
    emitter.finish_legacy(ControlEffect::FallThrough)
}

fn function(blocks: impl IntoIterator<Item = BasicBlock>) -> Function {
    let mut function = Function::new(BlockId(0));
    for block in blocks {
        function.insert_block(block);
    }
    function.mark_complete().unwrap();
    function
}

fn block(id: u32, fragments: Vec<Fragment>) -> BasicBlock {
    let mut block = BasicBlock::new(BlockId(id), 0x1000 + u64::from(id) * 16);
    block.fragments = fragments;
    block.terminator = Terminator::Return { target: None };
    block
}

fn straight(fragments: Vec<Fragment>) -> Function {
    function([block(0, fragments)])
}

fn address(e: &mut RtlEmitter, offset: i64, bits: u16) -> ValueId {
    let mut sp = X86_MANIFEST.register_file.stack_pointer;
    sp.bits = bits;
    let base = e.reg(sp);
    let delta = e.imm(offset as u64, bits);
    e.binop(BinOp::Add, base, delta, bits)
}

fn store(offset: i64, bits: u16, value: u64) -> Fragment {
    fragment(|e| {
        let address = address(e, offset, 64);
        let value = e.imm(value, bits);
        e.store(address, value, test_memory_request(bits));
    })
}

fn load(offset: i64, bits: u16) -> Fragment {
    fragment(|e| {
        let address = address(e, offset, 64);
        let value = e.load(address, test_memory_request(bits));
        e.write_reg(
            RegisterDesc::physical(regmap::RAX, regmap::ARCH, bits),
            value,
        );
    })
}

fn request(fragment: &mut Fragment) -> &mut MemoryAccessRequest {
    fragment
        .nodes
        .iter_mut()
        .find_map(|node| match node {
            Node::Store { request, .. } | Node::Load { request, .. } => Some(request.as_mut()),
            _ => None,
        })
        .unwrap()
}

fn forward(function: &mut Function) -> StackMemoryStats {
    let stats = function
        .optimize_stack_memory(&X86_MANIFEST, &StackMemoryConfig::analysis())
        .unwrap();
    assert_eq!(stats.forwarded_loads.len(), stats.loads_forwarded);
    function.validate().unwrap();
    stats
}

fn constants(stats: &StackMemoryStats) -> Vec<u64> {
    stats
        .forwarded_loads
        .values()
        .map(|(_, v)| v.as_u64().unwrap())
        .collect()
}

#[test]
#[ignore = "native timing experiment, run in release mode"]
fn stack_memory_native_benchmark() {
    use std::{hint::black_box, time::Instant};

    // Both programs make the same two writes and read the same final word
    // per spill slot. Only the width and displacement of the patch differ.
    for count in [16, 128, 512] {
        let fixture = |overlap| {
            let mut fragments = Vec::new();
            for index in 0..count {
                let offset = index as i64 * 8;
                fragments.push(store(offset, 32, 0x11223344));
                fragments.push(if overlap {
                    store(offset + 1, 8, 0xaa)
                } else {
                    store(offset, 32, 0x1122aa44)
                });
                fragments.push(load(offset, 32));
            }
            straight(fragments)
        };
        let programs = [fixture(false), fixture(true)];
        for operation in ["origins", "forward", "remove"] {
            let mut samples = [Vec::new(), Vec::new()];
            for round in 0..12 {
                for index in [round % 2, 1 - round % 2] {
                    let mut candidate = programs[index].clone();
                    let elapsed = if operation == "origins" {
                        let start = Instant::now();
                        let origins = black_box(&candidate)
                            .private_stack_byte_origins(&X86_MANIFEST)
                            .unwrap();
                        let elapsed = start.elapsed().as_nanos();
                        assert_eq!(origins.len(), count);
                        for (i, lanes) in origins.values().enumerate() {
                            assert_eq!(lanes.len(), 4);
                            for (byte, lane) in lanes.iter().enumerate() {
                                assert!(!lane.may_be_entry);
                                assert_eq!(lane.stores.len(), 1);
                                let patch = index == 0 || byte == 1;
                                assert_eq!(
                                    lane.stores.first().unwrap().fragment,
                                    i * 3 + usize::from(patch)
                                );
                            }
                        }
                        elapsed
                    } else {
                        let config = StackMemoryConfig {
                            forward_stored_loads: operation == "forward",
                            remove_dead_stores: operation == "remove",
                        };
                        let start = Instant::now();
                        let stats = black_box(&mut candidate)
                            .optimize_stack_memory(&X86_MANIFEST, &config)
                            .unwrap();
                        let elapsed = start.elapsed().as_nanos();
                        if config.forward_stored_loads {
                            assert_eq!(constants(&stats), vec![0x1122aa44; count]);
                            assert_eq!(stats.stores_eliminated, 0);
                            assert_eq!(stats.iterations, 2);
                        } else {
                            assert_eq!(stats.loads_forwarded, 0);
                            assert_eq!(stats.stores_eliminated, if index == 0 { count } else { 0 });
                        }
                        elapsed
                    };
                    black_box(candidate);
                    if round > 0 {
                        samples[index].push(elapsed);
                    }
                }
            }
            for (case, mut times) in ["exact", "overlap"].into_iter().zip(samples) {
                times.sort_unstable();
                println!(
                    "{operation},{case},slots={count},loads={count},stores={},median_ns={},p90_ns={}",
                    count * 2, times[5], times[9]
                );
            }
        }
    }
}

#[test]
fn stack_memory_byte_sources_follow_overwrites_endian_and_store_sites() {
    for (endian, expected) in [
        (MemoryEndian::Little, 0x1122aa44),
        (MemoryEndian::Big, 0x11aa3344),
    ] {
        let mut fragments = vec![
            store(-16, 32, 0x11223344),
            store(-15, 8, 0xaa),
            store(-12, 16, 0xbeef), // adjacent, not part of this load
            load(-16, 32),
        ];
        for fragment in &mut fragments {
            request(fragment).endian = endian;
        }
        let mut f = straight(fragments);
        let origins = f.private_stack_byte_origins(&X86_MANIFEST).unwrap();
        let (&site, bytes) = origins.first_key_value().unwrap();
        assert_eq!(bytes.len(), 4);
        for (index, source) in bytes.iter().enumerate() {
            assert_eq!(source.offset, -16 + index as i64);
            assert!(!source.may_be_entry);
            assert_eq!(source.stores.len(), 1);
            assert_eq!(
                source.stores.first().unwrap().fragment,
                usize::from(index == 1)
            );
        }
        let strict = f
            .optimize_stack_memory(&X86_MANIFEST, &StackMemoryConfig::strict())
            .unwrap();
        assert_eq!((strict.loads_forwarded, strict.stores_eliminated), (0, 0));
        let stats = forward(&mut f);
        assert_eq!(constants(&stats), [expected]);
        assert_eq!(
            stats.forwarded_loads[&site].0,
            StackSlot {
                offset: -16,
                bits: 32
            }
        );
        assert!(stats
            .mappings
            .events
            .iter()
            .any(|entry| entry.old == site && entry.new.is_none()));
        assert_eq!(stats.stores_eliminated, 0);
    }
}

#[test]
fn stack_memory_narrow_modular_sp_and_signed_boundaries() {
    for (address_bits, offset, next) in [
        (8, 127, -128),
        (8, -1, 0),
        (64, i64::MAX, i64::MIN),
        (64, -1, 0),
    ] {
        let mut f = straight(vec![
            fragment(|e| {
                let address = address(e, offset, address_bits);
                let mut request = test_memory_request(16);
                request.address_width_bits = address_bits;
                let value = e.imm(0xbeef, 16);
                e.store(address, value, request);
            }),
            fragment(|e| {
                let address = address(e, next, address_bits);
                let mut request = test_memory_request(8);
                request.address_width_bits = address_bits;
                let _ = e.load(address, request);
            }),
        ]);
        assert_eq!(constants(&forward(&mut f)), [0xbe]);
    }
}

#[test]
fn stack_memory_wide_const_and_cross_limb_overwrite() {
    let mut f = straight(vec![
        fragment(|e| {
            let sp = address(e, 0, 64);
            let value = e.imm_wide(&[0x1122334455667788, 0x99aabbccddeeff00], 128);
            e.store(sp, value, test_memory_request(128));
        }),
        fragment(|e| {
            let ptr = address(e, 7, 64);
            let value = e.imm_wide(&[0x4321], 16);
            e.store(ptr, value, test_memory_request(16));
        }),
        load(6, 32),
        fragment(|e| {
            let ptr = address(e, 0, 64);
            let _ = e.load(ptr, test_memory_request(128));
        }),
    ]);
    let stats = forward(&mut f);
    let mut values = stats.forwarded_loads.values();
    assert_eq!(values.next().unwrap().1.as_u64(), Some(0xff432122));
    assert_eq!(
        values.next().unwrap().1.limbs(),
        [0x2122334455667788, 0x99aabbccddeeff43]
    );
}

fn branch(block: &mut BasicBlock, taken: u32, other: u32) {
    let mut emitter = RtlEmitter::new();
    let value = emitter.temp(1);
    let fragment = block.fragments.len();
    block
        .fragments
        .push(emitter.finish_legacy(ControlEffect::FallThrough));
    block.terminator = Terminator::Branch {
        condition: Some(BlockValue { fragment, value }),
        taken: test_cfg_block(BlockId(taken)),
        fallthrough: test_cfg_block(BlockId(other)),
    };
}

#[test]
fn stack_memory_meets_each_byte_independently_at_diamonds_and_loops() {
    for (byte, expected) in [
        (Some(0x22), vec![0x11223344, 0x3344]),
        (Some(0xaa), vec![0x3344]),
        (None, vec![0x3344]),
    ] {
        let mut entry = block(0, vec![]);
        branch(&mut entry, 1, 2);
        let mut left = block(1, vec![store(0, 32, 0x11223344)]);
        let mut right = block(2, vec![store(0, 16, 0x3344), store(3, 8, 0x11)]);
        if let Some(value) = byte {
            right.fragments.push(store(2, 8, value));
        }
        left.terminator = Terminator::Jump(test_cfg_block(BlockId(3)));
        right.terminator = left.terminator.clone();
        let join = block(3, vec![load(0, 32), load(0, 16)]);
        let mut f = function([entry, left, right, join]);
        assert_eq!(constants(&forward(&mut f)), expected);
    }
    for (patch, expected) in [(0x22, vec![0x11223344, 0x3344]), (0xaa, vec![0x3344])] {
        let mut entry = block(0, vec![store(0, 32, 0x11223344)]);
        entry.terminator = Terminator::Jump(test_cfg_block(BlockId(1)));
        let mut body = block(1, vec![load(0, 32), load(0, 16), store(2, 8, patch)]);
        branch(&mut body, 1, 2);
        let mut f = function([entry, body, block(2, vec![])]);
        assert_eq!(constants(&forward(&mut f)), expected);
    }
}

fn unknown_store(offset: i64) -> Fragment {
    fragment(|e| {
        let ptr = address(e, offset, 64);
        let value = e.temp(8);
        e.store(ptr, value, test_memory_request(8));
    })
}

#[test]
fn stack_memory_missing_and_unknown_bytes_do_not_leak_old_values() {
    let mut f = straight(vec![
        store(0, 32, 0x11223344),
        unknown_store(1),
        load(0, 32),
        load(2, 16),
        load(2, 32),
        store(1, 8, 0xaa),
        load(0, 32),
    ]);
    let stats = forward(&mut f);
    assert_eq!(constants(&stats), [0x1122, 0x1122aa44]);
    assert_eq!(
        stats
            .forwarded_loads
            .keys()
            .map(|s| s.fragment)
            .collect::<Vec<_>>(),
        [3, 6]
    );
}

#[test]
fn stack_memory_live_bytes_preserve_whole_stores_on_any_successor() {
    let mut entry = block(
        0,
        vec![
            store(0, 32, 1),  // both pairs overwritten
            store(0, 16, 2),  // low byte read on left
            store(2, 16, 3),  // high byte read on right
            unknown_store(4), // unknown value producer is retained
        ],
    );
    branch(&mut entry, 1, 2);
    let mut f = function([
        entry,
        block(1, vec![load(0, 8)]),
        block(2, vec![load(3, 8)]),
    ]);
    let removed = f.blocks[&BlockId(0)].fragments[0]
        .nodes_with_ids()
        .find_map(|(event, node)| {
            matches!(node, Node::Store { .. }).then_some(EventSite {
                block: BlockId(0),
                fragment: 0,
                event,
            })
        })
        .unwrap();
    // Exercise liveness without eliminating the only readers first.
    let stats = f
        .optimize_stack_memory(
            &X86_MANIFEST,
            &StackMemoryConfig {
                forward_stored_loads: false,
                remove_dead_stores: true,
            },
        )
        .unwrap();
    assert_eq!(stats.stores_eliminated, 1);
    assert!(stats
        .mappings
        .events
        .iter()
        .any(|entry| entry.old == removed && entry.new.is_none()));
    let fragments = &f.blocks[&BlockId(0)].fragments;
    for fragment in &fragments[1..4] {
        assert!(fragment
            .nodes
            .iter()
            .any(|node| matches!(node, Node::Store { .. })));
    }
}

#[test]
fn stack_memory_rejects_mismatched_byte_contracts_and_rolls_back() {
    use architectura_core::{MayFaultPolicy, MemoryAccessClass, MemoryAlignment, MemoryVolatility};
    for edit in [
        |r: &mut MemoryAccessRequest| r.endian = MemoryEndian::Big,
        |r: &mut MemoryAccessRequest| r.endian = MemoryEndian::Unknown,
        |r: &mut MemoryAccessRequest| r.alignment = MemoryAlignment::Unaligned,
        |r: &mut MemoryAccessRequest| r.class = MemoryAccessClass::Stack,
        |r: &mut MemoryAccessRequest| r.may_fault = MayFaultPolicy::Never,
        |r: &mut MemoryAccessRequest| r.may_fault = MayFaultPolicy::MustFault,
        |r: &mut MemoryAccessRequest| r.volatility = MemoryVolatility::Volatile,
        |r: &mut MemoryAccessRequest| r.volatility = MemoryVolatility::Unknown,
        |r: &mut MemoryAccessRequest| r.volatility = MemoryVolatility::AddressDependent,
    ] {
        let mut mixed = load(1, 8);
        edit(request(&mut mixed));
        let mut f = straight(vec![store(0, 32, 23), load(0, 32), mixed]);
        assert!(matches!(
            f.forward_private_stack_loads(&X86_MANIFEST),
            Err(StackMemoryError::UnsupportedMemory(_))
        ));
        assert!(f.blocks[&BlockId(0)].fragments[1]
            .nodes
            .iter()
            .any(|node| matches!(node, Node::Load { .. })));
    }

    let fence = fragment(|e| e.fence(architectura_core::FenceRequest::unknown()));
    let mut f = straight(vec![store(0, 32, 1), fence, load(1, 8)]);
    assert!(matches!(
        f.forward_private_stack_loads(&X86_MANIFEST),
        Err(StackMemoryError::UnsupportedMemory(_))
    ));
}

#[test]
fn stack_memory_address_dependent_volatility_requires_manifest_and_private_opt_in() {
    use architectura_core::{AddrSpace, Endian, MemoryVolatility};
    let mut body = block(
        0,
        vec![store(0, 32, 0x11223344), store(1, 8, 0xaa), load(0, 32)],
    );
    body.terminator = Terminator::Jump(crate::ir::test_cfg_direct(0x2000));
    for fragment in &mut body.fragments {
        let req = request(fragment);
        *req = X86_MANIFEST
            .resolve_address_space(AddrSpace::Data)
            .unwrap()
            .access(64, req.data_width_bits, Endian::Little);
        req.volatility = MemoryVolatility::AddressDependent;
    }
    let mut f = function([body]);
    assert!(matches!(
        f.optimize_stack_memory(&X86_MANIFEST, &StackMemoryConfig::analysis()),
        Err(StackMemoryError::UnsupportedMemory(_))
    ));
    let stats = f.forward_private_stack_loads(&X86_MANIFEST).unwrap();
    assert_eq!(constants(&stats), [0x1122aa44]);
    assert_eq!(stats.stores_eliminated, 0);
}

#[test]
fn stack_memory_origins_trace_backedges_even_at_function_entry() {
    let mut entry = block(0, vec![load(-1, 16), unknown_store(0)]);
    branch(&mut entry, 0, 1);
    let mut f = function([entry, block(1, vec![])]);
    let origins = f.private_stack_byte_origins(&X86_MANIFEST).unwrap();
    let bytes = origins.first_key_value().unwrap().1;
    assert_eq!(bytes[0].offset, -1);
    assert_eq!(bytes[1].offset, 0);
    assert!(bytes.iter().all(|byte| byte.may_be_entry));
    assert!(bytes[0].stores.is_empty());
    assert_eq!(bytes[1].stores.len(), 1);
    assert_eq!(bytes[1].stores.first().unwrap().fragment, 1);
    assert_eq!(forward(&mut f).loads_forwarded, 0);

    let mut entry = block(0, vec![store(0, 16, 0x1122)]);
    entry.terminator = Terminator::Jump(test_cfg_block(BlockId(1)));
    let mut header = block(1, vec![load(0, 16)]);
    branch(&mut header, 2, 3);
    let mut patch = block(2, vec![store(1, 8, 0x11)]);
    patch.terminator = entry.terminator.clone();
    let mut f = function([entry, header, patch, block(3, vec![])]);
    let origins = f.private_stack_byte_origins(&X86_MANIFEST).unwrap();
    let bytes = origins.first_key_value().unwrap().1;
    assert!(bytes.iter().all(|byte| !byte.may_be_entry));
    assert_eq!(bytes[0].stores.len(), 1);
    assert_eq!(
        bytes[1]
            .stores
            .iter()
            .map(|site| site.block)
            .collect::<Vec<_>>(),
        [BlockId(0), BlockId(2)]
    );
    assert_eq!(constants(&forward(&mut f)), [0x1122]);
}

#[test]
fn stack_memory_refuses_shadowed_contracts_and_high_sp_slices() {
    let narrow = fragment(|e| {
        let mut sp = X86_MANIFEST.register_file.stack_pointer;
        sp.bits = 8;
        sp.id.offset = 8;
        let ptr = e.reg(sp);
        let mut request = test_memory_request(8);
        request.address_width_bits = 8;
        let _ = e.load(ptr, request);
    });
    let mut f = straight(vec![narrow]);
    assert!(matches!(
        f.forward_private_stack_loads(&X86_MANIFEST),
        Err(StackMemoryError::UnsupportedMemory(_))
    ));

    let mut stale = store(0, 16, 0);
    request(&mut stale).may_fault = architectura_core::MayFaultPolicy::MustFault;
    let mut f = straight(vec![stale, store(0, 32, 1), load(0, 16)]);
    assert!(matches!(
        f.optimize_stack_memory(
            &X86_MANIFEST,
            &StackMemoryConfig::assume_private_stack_accesses_non_faulting()
        ),
        Err(StackMemoryError::UnsupportedMemory(_))
    ));
}

#[test]
fn stack_memory_dead_stores_are_observable_at_terminal_traps_without_unwind() {
    use architectura_core::{ControlTrap, FaultClass, FaultKind, FaultTrigger, TrapPayload};
    let trap = ControlTrap::new(
        FaultKind::new("trap", FaultTrigger::Software, FaultClass::Trap),
        TrapPayload::None,
    );
    for conditional in [false, true] {
        let mut entry = block(0, vec![store(0, 32, 1), store(1, 8, 2)]);
        entry.terminator = if conditional {
            let mut emitter = RtlEmitter::new();
            let condition = BlockValue {
                fragment: entry.fragments.len(),
                value: emitter.temp(1),
            };
            entry
                .fragments
                .push(emitter.finish_legacy(ControlEffect::FallThrough));
            Terminator::ConditionalTrap {
                condition,
                trap,
                fallthrough: test_cfg_block(BlockId(1)),
            }
        } else {
            Terminator::Trap { trap }
        };
        let mut f = function([entry, block(1, vec![])]);
        assert!(matches!(
            f.optimize_stack_memory(
                &X86_MANIFEST,
                &StackMemoryConfig::assume_private_stack_accesses_non_faulting()
            ),
            Err(StackMemoryError::ObservableExit(BlockId(0)))
        ));
        assert!(f.blocks[&BlockId(0)].fragments[1]
            .nodes
            .iter()
            .any(|node| matches!(node, Node::Store { .. })));
    }
}

#[test]
fn stack_memory_exact_vendor_space_is_not_assumed_private_ram() {
    let mut fragments = vec![store(-8, 32, 0x1234), load(-8, 32)];
    for fragment in &mut fragments {
        request(fragment).address_space = architectura_core::AddrSpace::Vendor(7);
    }
    let mut f = straight(fragments);
    let ssa = StackMemorySsa::build(&f, &X86_MANIFEST).unwrap();
    assert_eq!(ssa.loads.values().next(), ssa.stores.values().next());
    assert!(matches!(
        f.forward_private_stack_loads(&X86_MANIFEST),
        Err(StackMemoryError::UnsupportedMemory(_))
    ));
}
