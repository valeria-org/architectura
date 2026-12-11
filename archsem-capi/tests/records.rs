//! Typed records of what nodes render as `detail` text: intrinsic
//! descriptors, memory access contracts, choices, fences, and faults.

use std::ffi::CStr;
use std::ptr;

use archsem::abi;
use archsem::*;

struct Lifted {
    lifter: *mut LifterHandle,
    fragment: *mut FragmentView,
}

impl Drop for Lifted {
    fn drop(&mut self) {
        unsafe {
            archsem_fragment_free(self.fragment);
            archsem_lifter_free(self.lifter);
        }
    }
}

impl Lifted {
    fn nodes(&self) -> &[abi::Node] {
        let mut count = 0;
        let nodes = unsafe { archsem_fragment_nodes(self.fragment, &mut count) };
        if count == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(nodes, count) }
        }
    }

    /// `(node index, record)` for every node `get` has a record for.
    fn records<T: Copy>(
        &self,
        get: unsafe extern "C" fn(*const FragmentView, usize) -> *const T,
    ) -> Vec<(usize, T)> {
        let count = self.nodes().len();
        assert!(unsafe { get(self.fragment, count) }.is_null());
        assert!(unsafe { get(ptr::null(), 0) }.is_null());
        (0..count)
            .filter_map(|index| {
                let record = unsafe { get(self.fragment, index) };
                (!record.is_null()).then(|| (index, unsafe { *record }))
            })
            .collect()
    }
}

fn lift(arch: u32, bytes: &[u8]) -> Lifted {
    let mut lifter = ptr::null_mut();
    assert_eq!(
        unsafe { archsem_lifter_new(arch, 0, &mut lifter, ptr::null_mut()) },
        abi::STATUS_OK
    );
    let mut fragment = ptr::null_mut();
    let mut error = ptr::null_mut();
    let status = unsafe {
        archsem_lift_instruction(
            lifter,
            bytes.as_ptr(),
            bytes.len(),
            0x1000,
            &mut fragment,
            &mut error,
        )
    };
    if status != abi::STATUS_OK {
        let message = unsafe { CStr::from_ptr(archsem_error_message(error)) }.to_string_lossy();
        panic!("{bytes:02x?}: {message}");
    }
    Lifted { lifter, fragment }
}

fn text(pointer: *const std::ffi::c_char) -> String {
    assert!(!pointer.is_null());
    unsafe { CStr::from_ptr(pointer) }
        .to_string_lossy()
        .into_owned()
}

fn arm(word: u32) -> [u8; 4] {
    word.to_le_bytes()
}

#[test]
fn intrinsic_descriptors_are_structured() {
    // cpuid: an external-environment operation, volatile, no memory.
    let cpuid = lift(abi::ARCH_X86_64, &[0x0f, 0xa2]);
    let records = cpuid.records(archsem_fragment_node_intrinsic);
    assert_eq!(records.len(), 1);
    let (index, info) = records[0];
    assert_eq!(
        info.struct_size as usize,
        std::mem::size_of::<abi::IntrinsicInfo>()
    );
    assert_eq!(text(info.name), "x86.cpuid");
    assert_eq!(text(cpuid.nodes()[index].op_name), "x86.cpuid");
    assert_eq!(info.reason, abi::OPAQUE_REASON_EXTERNAL_ENVIRONMENT);
    assert_eq!(info.is_volatile, 1);
    assert_eq!(info.memory, abi::OPAQUE_MEMORY_NONE);
    assert_eq!(info.faults, abi::OPAQUE_FAULTS_NONE);
    assert_eq!(info.may_fault, abi::MAY_FAULT_NEVER);
    assert_eq!(info.control, abi::OPAQUE_CONTROL_FALLTHROUGH);

    // fcmp s0, s1: reads FPCR and clobbers FPSR through an architecture
    // intrinsic whose exceptions are not characterized.
    let fcmp = lift(abi::ARCH_AARCH64, &arm(0x1e21_2000));
    let effects = fcmp
        .records(archsem_fragment_node_intrinsic)
        .into_iter()
        .find(|(_, info)| text(info.name) == "aarch64.fcmp.quiet.effects")
        .map(|(_, info)| info)
        .expect("fcmp effect intrinsic");
    assert_eq!(effects.reason, abi::OPAQUE_REASON_ARCHITECTURE_INTRINSIC);
    assert_eq!(effects.faults, abi::OPAQUE_FAULTS_UNKNOWN);
    assert_eq!(effects.may_fault, abi::MAY_FAULT_UNKNOWN);
    let registers =
        unsafe { std::slice::from_raw_parts(effects.registers, effects.register_count as usize) };
    let summary: Vec<_> = registers
        .iter()
        .map(|effect| (text(effect.reg.name), effect.target, effect.effect))
        .collect();
    assert_eq!(
        summary,
        [
            (
                "fpcr".to_string(),
                abi::OPAQUE_TARGET_SLICE,
                abi::OPAQUE_EFFECT_READ
            ),
            (
                "fpsr".to_string(),
                abi::OPAQUE_TARGET_SLICE,
                abi::OPAQUE_EFFECT_CLOBBER
            ),
        ]
    );
    // Register effects name registers the register file knows.
    for effect in registers {
        assert!(!unsafe { archsem_arch_register_parent(abi::ARCH_AARCH64, &effect.reg) }.is_null());
    }

    // mrs x0, tpidr_el0
    let mrs = lift(abi::ARCH_AARCH64, &arm(0xd53b_d040));
    let records = mrs.records(archsem_fragment_node_intrinsic);
    assert_eq!(text(records[0].1.name), "arm.mrs");

    // Nodes other than intrinsics have none.
    let add = lift(abi::ARCH_X86_64, &[0x48, 0x01, 0xd8]);
    assert!(add.records(archsem_fragment_node_intrinsic).is_empty());
}

#[test]
fn memory_accesses_carry_their_contract() {
    // mov rax, [rdi]: an ordinary unordered, non-atomic, unconditional load.
    let load = lift(abi::ARCH_X86_64, &[0x48, 0x8b, 0x07]);
    let records = load.records(archsem_fragment_node_memory);
    assert_eq!(records.len(), 1);
    let (index, access) = records[0];
    assert_eq!(load.nodes()[index].kind, abi::NODE_LOAD);
    assert_eq!(
        access.struct_size as usize,
        std::mem::size_of::<abi::MemoryAccess>()
    );
    assert_eq!(access.access_class, abi::ACCESS_CLASS_NORMAL_DATA);
    assert_eq!(access.ordering, abi::MEMORY_ORDER_UNORDERED);
    assert_eq!(access.atomicity, abi::ATOMICITY_NON_ATOMIC);
    assert_eq!(access.guard, abi::MEMORY_GUARD_UNCONDITIONAL);
    assert_eq!(access.condition, abi::NO_VALUE);
    assert_eq!(access.transfer_mask, abi::TRANSFER_MASK_ALL);
    assert_eq!(access.reservation, abi::RESERVATION_NONE);

    // lock xadd [rdi], eax: a sequentially consistent, system-scope atomic.
    let xadd = lift(abi::ARCH_X86_64, &[0xf0, 0x0f, 0xc1, 0x07]);
    let records = xadd.records(archsem_fragment_node_memory);
    assert_eq!(records.len(), 1);
    let (index, access) = records[0];
    assert_eq!(xadd.nodes()[index].kind, abi::NODE_ATOMIC_RMW);
    assert_eq!(access.atomicity, abi::ATOMICITY_ATOMIC);
    assert_eq!(access.ordering, abi::MEMORY_ORDER_SEQ_CST);
    assert_eq!(access.atomic_scope, abi::MEMORY_SCOPE_SYSTEM);
    assert_eq!(access.atomic_shareability, abi::SHAREABILITY_FULL_SYSTEM);

    // vmovdqu32 zmm0{k1}, [rdi]: one conditional load per lane, guarded by
    // its mask bit; a false guard suppresses the access and its faults.
    let masked = lift(abi::ARCH_X86_64, &[0x62, 0xf1, 0x7e, 0x49, 0x6f, 0x07]);
    let records = masked.records(archsem_fragment_node_memory);
    assert_eq!(records.len(), 16);
    for (index, access) in records {
        let node = masked.nodes()[index];
        assert_eq!(node.kind, abi::NODE_LOAD_COND);
        assert_eq!(access.guard, abi::MEMORY_GUARD_CONDITIONAL);
        assert_eq!(
            access.false_effect,
            abi::FALSE_EFFECT_SUPPRESS_ACCESS_AND_FAULTS
        );
        assert_eq!(access.false_load, abi::FALSE_LOAD_ZERO);
        // The guard is the node's condition input.
        assert_eq!(access.condition, unsafe { *node.inputs.add(1) });
    }

    // ldxr x0, [x1]: an exclusive load establishes a reservation.
    let ldxr = lift(abi::ARCH_AARCH64, &arm(0xc85f_7c20));
    let records = ldxr.records(archsem_fragment_node_memory);
    assert_eq!(records.len(), 1);
    assert_eq!(ldxr.nodes()[records[0].0].kind, abi::NODE_LOAD_EXCLUSIVE);
    assert_eq!(records[0].1.reservation, abi::RESERVATION_ESTABLISH);
    assert_eq!(records[0].1.atomicity, abi::ATOMICITY_ATOMIC);
}

#[test]
fn fences_carry_their_request() {
    let fence = |arch, bytes: &[u8]| {
        let lifted = lift(arch, bytes);
        let records = lifted.records(archsem_fragment_node_fence);
        assert_eq!(records.len(), 1, "{bytes:02x?}");
        assert_eq!(lifted.nodes()[records[0].0].kind, abi::NODE_FENCE);
        records[0].1
    };
    let mfence = fence(abi::ARCH_X86_64, &[0x0f, 0xae, 0xf0]);
    assert_eq!(
        mfence.struct_size as usize,
        std::mem::size_of::<abi::FenceInfo>()
    );
    assert_eq!(mfence.kind, abi::FENCE_KIND_MEMORY);
    assert_eq!(mfence.ordering, abi::MEMORY_ORDER_SEQ_CST);
    assert_eq!(mfence.access, abi::FENCE_ACCESS_READS_AND_WRITES);
    assert_eq!(mfence.completion, abi::FENCE_COMPLETION_COMPLETE_ACCESSES);

    let lfence = fence(abi::ARCH_X86_64, &[0x0f, 0xae, 0xe8]);
    assert_eq!(lfence.kind, abi::FENCE_KIND_COMBINED);
    assert_eq!(lfence.access, abi::FENCE_ACCESS_READS);

    let dmb = fence(abi::ARCH_AARCH64, &arm(0xd503_3bbf)); // dmb ish
    assert_eq!(dmb.ordering, abi::MEMORY_ORDER_ACQ_REL);
    assert_eq!(dmb.shareability, abi::SHAREABILITY_FULL_SYSTEM);
    assert_eq!(dmb.completion, abi::FENCE_COMPLETION_ORDERING_ONLY);

    let isb = fence(abi::ARCH_AARCH64, &arm(0xd503_3fdf));
    assert_eq!(isb.kind, abi::FENCE_KIND_INSTRUCTION_SYNCHRONIZATION);
    assert_eq!(
        isb.completion,
        abi::FENCE_COMPLETION_SYNCHRONIZE_INSTRUCTION_STREAM
    );

    // ldar x0, [x1]: the acquire ordering is the load's own, not a fence.
    let ldar = lift(abi::ARCH_AARCH64, &arm(0xc8df_fc20));
    assert!(ldar.records(archsem_fragment_node_fence).is_empty());
    let loads = ldar.records(archsem_fragment_node_memory);
    assert_eq!(loads.len(), 1);
    assert_eq!(loads[0].1.ordering, abi::MEMORY_ORDER_ACQUIRE);
    // The guest resolves this access using the address and its ordered-GPR policy.
    assert_eq!(loads[0].1.atomicity, abi::ATOMICITY_OTHER);
    let mut json = ptr::null();
    assert_eq!(
        unsafe { archsem_fragment_json(ldar.fragment, &mut json, ptr::null_mut()) },
        abi::STATUS_OK
    );
    let record: architectura::record::RecordedInstruction =
        serde_json::from_str(&text(json)).unwrap();
    let atomicities: Vec<_> = record
        .semantic_actions()
        .filter_map(|action| match action {
            architectura::record::SemanticAction::Load { request, .. } => Some(request.atomicity),
            _ => None,
        })
        .collect();
    assert_eq!(
        atomicities,
        [architectura_core::Atomicity::GuestDefined {
            policy: architectura::arm64::pair_memory::GPR_ORDERED,
            group: None,
        }]
    );
}

#[test]
fn choices_carry_domain_and_scope() {
    // rdtsc: the time-stamp counter is the environment's.
    let rdtsc = lift(abi::ARCH_X86_64, &[0x0f, 0x31]);
    let records = rdtsc.records(archsem_fragment_node_choice);
    assert_eq!(records.len(), 1);
    let (index, choice) = records[0];
    assert_eq!(rdtsc.nodes()[index].kind, abi::NODE_CHOICE);
    assert_eq!(
        choice.struct_size as usize,
        std::mem::size_of::<abi::ChoiceInfo>()
    );
    assert_eq!(choice.request.kind, abi::CHOICE_KIND_ENVIRONMENT);
    assert_eq!(choice.request.domain, abi::CHOICE_DOMAIN_ANY);
    assert_eq!(choice.request.bits, 64);
    assert_eq!(choice.scope, abi::CHOICE_SCOPE_PRODUCED_VALUE);
    assert_eq!((choice.has_correlation, choice.persistent), (0, 0));
    assert!(text(choice.request.detail).contains("Environment"));

    // and rax, rbx: AF is architecturally unspecified, and a machine-profile
    // choice (key 8733) decides whether the measured processors' AF clear
    // applies instead.
    let and = lift(abi::ARCH_X86_64, &[0x48, 0x21, 0xd8]);
    let records = and.records(archsem_fragment_node_choice);
    let kinds: Vec<_> = records
        .iter()
        .map(|(_, choice)| choice.request.kind)
        .collect();
    assert_eq!(
        kinds,
        [
            abi::CHOICE_KIND_UNSPECIFIED,
            abi::CHOICE_KIND_IMPLEMENTATION_DEFINED
        ]
    );
    let (af, profile) = (records[0].1, records[1].1);
    assert_eq!(af.request.bits, 1);
    assert_eq!(af.scope, abi::CHOICE_SCOPE_PRODUCED_VALUE);
    assert_eq!((af.has_correlation, af.persistent), (0, 0));
    assert_eq!(profile.request.domain, abi::CHOICE_DOMAIN_ANY);
    assert_eq!(profile.request.bits, 1);
    assert_eq!(profile.scope, abi::CHOICE_SCOPE_MACHINE_PROFILE);
    assert_eq!(
        (
            profile.has_correlation,
            profile.persistent,
            profile.correlation
        ),
        (1, 1, 8733)
    );
}

#[test]
fn faults_carry_kind_and_condition() {
    // div rcx: #DE when the divisor is zero (or the quotient overflows).
    let div = lift(abi::ARCH_X86_64, &[0x48, 0xf7, 0xf1]);
    let records = div.records(archsem_fragment_node_fault);
    assert_eq!(records.len(), 1);
    let (index, fault) = records[0];
    let node = div.nodes()[index];
    assert_eq!(node.kind, abi::NODE_TRAP_IF);
    assert_eq!(
        fault.struct_size as usize,
        std::mem::size_of::<abi::FaultInfo>()
    );
    assert_eq!(text(fault.name), "#DE");
    assert_eq!(text(fault.name), text(node.op_name));
    assert_eq!(fault.trigger, abi::FAULT_TRIGGER_DIVIDE_BY_ZERO);
    assert_eq!(fault.fault_class, abi::FAULT_CLASS_FAULT);
    assert_eq!(fault.condition, unsafe { *node.inputs });
}
