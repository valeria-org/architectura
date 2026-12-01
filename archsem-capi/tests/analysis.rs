//! Dependencies, slicing, fingerprints, and register and memory SSA through the C API.

use std::ffi::CStr;
use std::ptr;

use archsem::abi;
use archsem::*;

fn text(pointer: *const std::ffi::c_char) -> String {
    unsafe { CStr::from_ptr(pointer) }
        .to_string_lossy()
        .into_owned()
}

fn slice<'a, T>(data: *const T, count: usize) -> &'a [T] {
    if count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(data, count) }
    }
}

fn lifter() -> *mut LifterHandle {
    let mut out = ptr::null_mut();
    unsafe { archsem_lifter_new(abi::ARCH_X86_64, 0, &mut out, ptr::null_mut()) };
    out
}

fn lift(lifter: *mut LifterHandle, bytes: &[u8], address: u64) -> *mut FragmentView {
    let mut out = ptr::null_mut();
    let status = unsafe {
        archsem_lift_instruction(
            lifter,
            bytes.as_ptr(),
            bytes.len(),
            address,
            &mut out,
            ptr::null_mut(),
        )
    };
    assert_eq!(status, abi::STATUS_OK);
    out
}

fn nodes<'a>(fragment: *const FragmentView) -> &'a [abi::Node] {
    let mut count = 0;
    let data = unsafe { archsem_fragment_nodes(fragment, &mut count) };
    slice(data, count)
}

fn write_of(fragment: *const FragmentView, name: &str) -> u32 {
    nodes(fragment)
        .iter()
        .position(|n| n.kind == abi::NODE_WRITE_REG && text(n.reg.name) == name)
        .unwrap_or_else(|| panic!("no write of {name}")) as u32
}

fn slice_nodes(fragment: *const FragmentView, roots: &[u32], kinds: u32) -> Vec<abi::Node> {
    let all = nodes(fragment);
    let mut mask = vec![0u8; all.len() + 1];
    let status = unsafe {
        archsem_fragment_backward_slice(
            fragment,
            roots.as_ptr(),
            roots.len(),
            ptr::null(),
            0,
            kinds,
            mask.as_mut_ptr(),
            ptr::null_mut(),
            ptr::null_mut(),
        )
    };
    assert_eq!(status, abi::STATUS_OK);
    all.iter()
        .zip(&mask)
        .filter(|(_, member)| **member == 1)
        .map(|(node, _)| *node)
        .collect()
}

#[test]
fn dependencies_and_slices_follow_dataflow() {
    let lifter = lifter();
    let add = lift(lifter, &[0x48, 0x01, 0xd8], 0x1000); // add rax, rbx

    let mut records = ptr::null();
    let mut count = 0;
    let status =
        unsafe { archsem_fragment_dependencies(add, &mut records, &mut count, ptr::null_mut()) };
    assert_eq!(status, abi::STATUS_OK);
    let edges = slice(records, count);
    let rax_write = write_of(add, "rax");
    assert!(edges
        .iter()
        .any(|e| e.target == rax_write && e.kind == abi::DEP_VALUE && e.value != abi::NO_VALUE));

    // What rax's new value depends on: the two reads and the add, no flags.
    let members = slice_nodes(add, &[rax_write], abi::SLICE_VALUE);
    let reads: Vec<String> = members
        .iter()
        .filter(|n| n.kind == abi::NODE_READ_REG)
        .map(|n| text(n.reg.name))
        .collect();
    assert!(
        reads.contains(&"rax".into()) && reads.contains(&"rbx".into()),
        "{reads:?}"
    );
    assert!(members
        .iter()
        .any(|n| n.kind == abi::NODE_BINOP && n.op == abi::BINOP_ADD));
    assert!(!members
        .iter()
        .any(|n| n.kind == abi::NODE_WRITE_REG && text(n.reg.name) == "zf"));

    // mov [rbx], rax: the store's address comes from rbx only.
    let store = lift(lifter, &[0x48, 0x89, 0x03], 0x1000);
    let store_index = nodes(store)
        .iter()
        .position(|n| n.kind == abi::NODE_STORE)
        .unwrap() as u32;
    let address_slice = slice_nodes(store, &[store_index], abi::SLICE_ADDRESS);
    let read_names: Vec<String> = address_slice
        .iter()
        .filter(|n| n.kind == abi::NODE_READ_REG)
        .map(|n| text(n.reg.name))
        .collect();
    assert_eq!(read_names, ["rbx"]);

    // The terminal (index = node count) is a valid root; bad roots are errors.
    let terminal = nodes(store).len() as u32;
    slice_nodes(store, &[terminal], abi::SLICE_ALL);
    let bad = [terminal + 5];
    let status = unsafe {
        archsem_fragment_backward_slice(
            store,
            bad.as_ptr(),
            1,
            ptr::null(),
            0,
            abi::SLICE_ALL,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
        )
    };
    assert_eq!(status, abi::STATUS_INVALID_ARGUMENT);
    unsafe {
        archsem_fragment_free(add);
        archsem_fragment_free(store);
        archsem_lifter_free(lifter);
    }
}

#[test]
fn fingerprints_identify_semantics_not_placement() {
    let lifter = lifter();
    let fingerprint = |bytes: &[u8], address: u64| {
        let fragment = lift(lifter, bytes, address);
        let mut out = [0u8; 32];
        let status =
            unsafe { archsem_fragment_fingerprint(fragment, out.as_mut_ptr(), ptr::null_mut()) };
        assert_eq!(status, abi::STATUS_OK);
        unsafe { archsem_fragment_free(fragment) };
        out
    };
    let add = fingerprint(&[0x48, 0x01, 0xd8], 0x1000);
    assert_eq!(add, fingerprint(&[0x48, 0x01, 0xd8], 0x9999_0000));
    assert_ne!(add, fingerprint(&[0x48, 0x29, 0xd8], 0x1000)); // sub rax, rbx
    assert_ne!(add, [0; 32]);
    unsafe { archsem_lifter_free(lifter) };
}

#[test]
fn register_ssa_places_a_phi_at_the_join() {
    let lifter = lifter();
    // mov eax, 1 ; cmp edi, 5 ; ja skip ; mov eax, 2 ; skip: ret
    let code = [
        0xb8, 0x01, 0x00, 0x00, 0x00, 0x83, 0xff, 0x05, 0x77, 0x05, 0xb8, 0x02, 0x00, 0x00, 0x00,
        0xc3,
    ];
    let mut function = ptr::null_mut();
    let status = unsafe {
        archsem_lift_function(
            lifter,
            code.as_ptr(),
            code.len(),
            0x1000,
            0x1000,
            0,
            &mut function,
            ptr::null_mut(),
        )
    };
    assert_eq!(status, abi::STATUS_OK);
    let mut out = [0u8; 32];
    assert_eq!(
        unsafe { archsem_function_fingerprint(function, out.as_mut_ptr(), ptr::null_mut()) },
        abi::STATUS_OK
    );

    let mut ssa = ptr::null_mut();
    let mut error = ptr::null_mut();
    let status = unsafe { archsem_function_register_ssa(function, &mut ssa, &mut error) };
    assert_eq!(status, abi::STATUS_OK, "{}", unsafe {
        if error.is_null() {
            String::new()
        } else {
            text(archsem_error_message(error))
        }
    });
    let mut count = 0;
    let values = slice(
        unsafe { archsem_register_ssa_values(ssa, &mut count) },
        count,
    );
    let phis = slice(unsafe { archsem_register_ssa_phis(ssa, &mut count) }, count);
    let uses = slice(unsafe { archsem_register_ssa_uses(ssa, &mut count) }, count);

    let rax_phi = phis
        .iter()
        .find(|phi| text(values[phi.output as usize].reg.name) == "rax")
        .expect("rax merges at the ret block");
    let inputs = slice(rax_phi.inputs, rax_phi.input_count as usize);
    assert_eq!(inputs.len(), 2);
    let defs: Vec<u32> = inputs
        .iter()
        .map(|i| values[i.value as usize].def)
        .collect();
    assert!(
        defs.iter().all(|&def| def == abi::SSA_DEF_WRITE),
        "{defs:?}"
    );

    // ret reads rsp's entry value.
    assert!(uses.iter().any(|u| u.kind == abi::SSA_USE_READ
        && text(values[u.value as usize].reg.name) == "rsp"
        && values[u.value as usize].def == abi::SSA_DEF_ENTRY));
    // Every write records a defining node.
    assert!(uses
        .iter()
        .filter(|u| u.kind == abi::SSA_USE_WRITE)
        .all(|u| u.node != u32::MAX));
    unsafe {
        archsem_register_ssa_free(ssa);
        archsem_function_free(function);
        archsem_lifter_free(lifter);
    }
}

fn lift_function(lifter: *mut LifterHandle, code: &[u8]) -> *mut FunctionView {
    let mut function = ptr::null_mut();
    let status = unsafe {
        archsem_lift_function(
            lifter,
            code.as_ptr(),
            code.len(),
            0x1000,
            0x1000,
            0,
            &mut function,
            ptr::null_mut(),
        )
    };
    assert_eq!(status, abi::STATUS_OK);
    function
}

struct MemorySsa<'a> {
    classes: &'a [u32],
    values: &'a [abi::MemoryValue],
    states: &'a [abi::MemoryState],
    phis: &'a [abi::MemoryPhi],
}

fn memory_ssa<'a>(ssa: *const MemorySsaView) -> MemorySsa<'a> {
    let mut count = 0;
    MemorySsa {
        classes: slice(
            unsafe { archsem_memory_ssa_classes(ssa, &mut count) },
            count,
        ),
        values: slice(unsafe { archsem_memory_ssa_values(ssa, &mut count) }, count),
        states: slice(unsafe { archsem_memory_ssa_states(ssa, &mut count) }, count),
        phis: slice(unsafe { archsem_memory_ssa_phis(ssa, &mut count) }, count),
    }
}

/// The node of the only memory access of `kind` in the function's block
/// starting at `address`.
fn access_in(function: *const FunctionView, address: u64, load: bool) -> (u32, u32, u32) {
    let mut count = 0;
    let blocks = slice(
        unsafe { archsem_function_blocks(function, &mut count) },
        count,
    );
    let kind = if load {
        abi::NODE_LOAD
    } else {
        abi::NODE_STORE
    };
    for block in blocks {
        for (index, &fragment) in slice(block.fragments, block.fragment_count as usize)
            .iter()
            .enumerate()
        {
            let fragment = fragment.cast::<FragmentView>();
            if unsafe { &*archsem_fragment_get_info(fragment) }.address != address {
                continue;
            }
            if let Some(node) = nodes(fragment).iter().position(|n| n.kind == kind) {
                return (block.id, index as u32, node as u32);
            }
        }
    }
    panic!("no access at {address:#x}");
}

// cmp edi, 5 ; ja skip ; mov [rsi], eax ; skip: mov eax, [rdx] ; ret
const STORE_THEN_JOIN: [u8; 10] = [0x83, 0xff, 0x05, 0x77, 0x02, 0x89, 0x06, 0x8b, 0x02, 0xc3];

#[test]
fn memory_ssa_merges_a_conditional_store() {
    let lifter = lifter();
    let function = lift_function(lifter, &STORE_THEN_JOIN);
    let mut ssa = ptr::null_mut();
    let status =
        unsafe { archsem_function_memory_ssa(function, ptr::null(), &mut ssa, ptr::null_mut()) };
    assert_eq!(status, abi::STATUS_OK);
    assert!(unsafe { archsem_memory_ssa_label(ssa) }.is_null());
    let memory = memory_ssa(ssa);
    assert_eq!(memory.classes, [0]);

    let store = access_in(function, 0x1005, false);
    let load = access_in(function, 0x1007, true);
    let at = |point: u32, (block, fragment, node): (u32, u32, u32)| {
        memory
            .states
            .iter()
            .find(|s| s.point == point && (s.block, s.fragment, s.node) == (block, fragment, node))
            .unwrap_or_else(|| panic!("no state {point} at {block}/{fragment}/{node}"))
            .value
    };
    let stored = at(abi::MEMORY_AT_WRITE, store);
    assert_eq!(memory.values[stored as usize].def, abi::MEMORY_DEF_EVENT);
    assert_eq!(
        (
            memory.values[stored as usize].block,
            memory.values[stored as usize].fragment,
            memory.values[stored as usize].node
        ),
        store
    );
    // The load reads the merge of "stored" and "entry".
    let read = at(abi::MEMORY_AT_READ, load);
    assert_eq!(memory.values[read as usize].def, abi::MEMORY_DEF_PHI);
    let phi = memory
        .phis
        .iter()
        .find(|phi| phi.output == read)
        .expect("the phi");
    let inputs: Vec<u32> = slice(phi.inputs, phi.input_count as usize)
        .iter()
        .map(|input| memory.values[input.value as usize].def)
        .collect();
    assert!(inputs.contains(&abi::MEMORY_DEF_EVENT), "{inputs:?}");
    assert!(inputs.contains(&abi::MEMORY_DEF_ENTRY), "{inputs:?}");
    // Within a block: its entry state, then the accesses, then its exit.
    let block = memory
        .states
        .iter()
        .filter(|s| s.block == store.0)
        .map(|s| s.point)
        .collect::<Vec<_>>();
    assert_eq!(
        block,
        [
            abi::MEMORY_AT_BLOCK_ENTRY,
            abi::MEMORY_AT_WRITE,
            abi::MEMORY_AT_BLOCK_EXIT
        ]
    );
    // x86 CFGs have no exceptional edges, so nothing is optionally visible.
    let mut count = 1;
    unsafe { archsem_memory_ssa_mutations(ssa, &mut count) };
    assert_eq!(count, 0);
    unsafe {
        archsem_memory_ssa_free(ssa);
        archsem_function_free(function);
        archsem_lifter_free(lifter);
    }
}

unsafe extern "C" fn stores_in_class_one(
    _: *mut std::ffi::c_void,
    event: *const abi::MemoryRequestEvent,
    classes: *mut u32,
    capacity: usize,
) -> usize {
    assert!(capacity >= 1);
    let event = unsafe { &*event };
    assert_ne!(event.node, u32::MAX);
    unsafe {
        *classes = if event.kind == abi::MEMORY_REQUEST_STORE {
            1
        } else {
            2
        }
    };
    1
}

#[test]
fn memory_ssa_follows_a_caller_partition() {
    let lifter = lifter();
    let function = lift_function(lifter, &STORE_THEN_JOIN);
    let label = c"rsi-points-to-a-private-buffer";
    let classes = [2u32, 1];
    let mut partition = abi::MemoryPartition {
        struct_size: std::mem::size_of::<abi::MemoryPartition>() as u32,
        reserved: 0,
        label: label.as_ptr(),
        classes: classes.as_ptr(),
        class_count: classes.len(),
        classify: Some(stores_in_class_one),
        context: ptr::null_mut(),
    };
    let mut ssa = ptr::null_mut();
    let status =
        unsafe { archsem_function_memory_ssa(function, &partition, &mut ssa, ptr::null_mut()) };
    assert_eq!(status, abi::STATUS_OK);
    assert_eq!(
        text(unsafe { archsem_memory_ssa_label(ssa) }),
        label.to_str().unwrap()
    );
    let memory = memory_ssa(ssa);
    assert_eq!(memory.classes, [1, 2]);
    // The load is in class 2, which the store does not touch: it reads the
    // entry version.
    let load = access_in(function, 0x1007, true);
    let reads: Vec<&abi::MemoryState> = memory
        .states
        .iter()
        .filter(|s| s.point == abi::MEMORY_AT_READ && (s.block, s.fragment, s.node) == load)
        .collect();
    assert_eq!(reads.len(), 1);
    assert_eq!(reads[0].class_id, 2);
    let version = memory.values[reads[0].value as usize];
    assert!(
        version.def == abi::MEMORY_DEF_ENTRY
            || memory
                .phis
                .iter()
                .find(|phi| phi.output == reads[0].value)
                .is_some_and(|phi| slice(phi.inputs, phi.input_count as usize)
                    .iter()
                    .all(|input| memory.values[input.value as usize].def == abi::MEMORY_DEF_ENTRY)),
        "{version:?}"
    );
    unsafe { archsem_memory_ssa_free(ssa) };

    // An empty label or an undeclared class is refused.
    partition.label = c"".as_ptr();
    let mut error = ptr::null_mut();
    let status = unsafe { archsem_function_memory_ssa(function, &partition, &mut ssa, &mut error) };
    assert_eq!(status, abi::STATUS_INVALID_ARGUMENT);
    assert!(ssa.is_null());
    unsafe { archsem_error_free(error) };
    partition.label = label.as_ptr();
    partition.class_count = 1; // class 1 is no longer declared
    let status = unsafe { archsem_function_memory_ssa(function, &partition, &mut ssa, &mut error) };
    assert_eq!(status, abi::STATUS_INVALID_ARGUMENT);
    assert!(text(unsafe { archsem_error_message(error) }).contains("UnknownSelectedClass"));
    unsafe {
        archsem_error_free(error);
        archsem_function_free(function);
        archsem_lifter_free(lifter);
    }
}

fn key(specification: &std::ffi::CStr, epoch: Option<&[u8]>) -> abi::InstanceKey {
    abi::InstanceKey {
        struct_size: std::mem::size_of::<abi::InstanceKey>() as u32,
        specification_revision: 202607,
        specification: specification.as_ptr(),
        code_epoch: epoch.map_or(ptr::null(), <[u8]>::as_ptr),
        code_epoch_len: epoch.map_or(0, <[u8]>::len),
    }
}

fn instance(fragment: *const FragmentView, key: &abi::InstanceKey) -> [u8; 32] {
    let mut out = [0u8; 32];
    let mut error = ptr::null_mut();
    let status = unsafe {
        archsem_fragment_instance_fingerprint(fragment, key, out.as_mut_ptr(), &mut error)
    };
    assert_eq!(status, abi::STATUS_OK, "{}", unsafe {
        if error.is_null() {
            String::new()
        } else {
            text(archsem_error_message(error))
        }
    });
    out
}

#[test]
fn instance_fingerprints_identify_the_exact_lift() {
    let lifter = lifter();
    let sdm = key(c"intel-sdm", None);
    let add = [0x48, 0x01, 0xd8];
    let here = lift(lifter, &add, 0x1000);
    let again = lift(lifter, &add, 0x1000);
    let there = lift(lifter, &add, 0x2000);
    assert_eq!(instance(here, &sdm), instance(again, &sdm));
    assert_ne!(instance(here, &sdm), instance(there, &sdm));
    assert_ne!(
        instance(here, &sdm),
        instance(here, &key(c"intel-sdm", Some(b"build-7")))
    );
    assert_ne!(instance(here, &sdm), instance(here, &key(c"amd-apm", None)));
    let mut definition = [0u8; 32];
    unsafe { archsem_fragment_fingerprint(here, definition.as_mut_ptr(), ptr::null_mut()) };
    assert_ne!(instance(here, &sdm), definition);

    // A whole function, and one of its fragments.
    let function = lift_function(lifter, &STORE_THEN_JOIN);
    let mut first = [0u8; 32];
    let mut second = [0u8; 32];
    for out in [&mut first, &mut second] {
        let status = unsafe {
            archsem_function_instance_fingerprint(function, &sdm, out.as_mut_ptr(), ptr::null_mut())
        };
        assert_eq!(status, abi::STATUS_OK);
    }
    assert_eq!(first, second);
    let mut count = 0;
    let blocks = slice(
        unsafe { archsem_function_blocks(function, &mut count) },
        count,
    );
    let entry = unsafe { *blocks[0].fragments }.cast::<FragmentView>();
    let single = lift(lifter, &STORE_THEN_JOIN[..3], 0x1000);
    // Same origin, but inside a function the fragment also belongs to a
    // function-relative instruction group, which is part of the instance.
    assert_ne!(instance(entry, &sdm), instance(single, &sdm));

    // A key needs a specification.
    let mut bad = sdm;
    bad.specification = ptr::null();
    let mut out = [0u8; 32];
    let status = unsafe {
        archsem_fragment_instance_fingerprint(here, &bad, out.as_mut_ptr(), ptr::null_mut())
    };
    assert_eq!(status, abi::STATUS_INVALID_ARGUMENT);
    unsafe {
        for fragment in [here, again, there, single] {
            archsem_fragment_free(fragment);
        }
        archsem_function_free(function);
        archsem_lifter_free(lifter);
    }
}
