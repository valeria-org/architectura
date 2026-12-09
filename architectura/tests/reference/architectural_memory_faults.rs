//! Adversarial architectural fault injection through real multi-access programs.

use std::num::NonZeroUsize;

use architectura::arm64::{
    profile_of as arm_profile_of, programs as arm_programs, regmap as arm_regmap, A64,
    ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    execute_sem_program, ArchitecturallyVisibleState, BitVector, ChoiceEnvironment,
    ConcreteEnvironment, EnvironmentError, ExecutionEvent, FaultInjectingEnvironment,
    FloatingPointEnvironment, FloatingPointRequest, MemoryAccessKind, MemoryEnvironment,
    MemoryStoreProgress, MemoryWriteFragment, NthMemoryFault, OpaqueEnvironment, OpaqueInvocation,
    ReferenceCompletion, ReferenceEmitterConfig, ReferenceExitSource, ReferenceMemoryMutation,
    ReferenceProgramInput, ReferenceTraceEvent, RegisterEnvironment, StateDelta,
};
use architectura::x86::{
    profile_of as x86_profile_of, programs as x86_programs, regmap as x86_regmap, LONG64,
    X86_MANIFEST, X86_SEMANTICS,
};
use architectura_core::{
    AddrSpace, Atomicity, BinaryMode, ChoiceContext, ChoiceSpec, FaultClass, FaultKind,
    FaultTrigger, FlowClass, GuestAtomicityPolicy, InsnView, MemoryAccessRequest, MemoryView,
    NoState, OperandView, RegisterDesc, RegisterWritePolicy,
};

static PAGE_FAULT: FaultKind = FaultKind::new("test.page", FaultTrigger::Page, FaultClass::Fault);

#[derive(Clone)]
struct PairInsn {
    operands: Vec<OperandView>,
}

impl InsnView for PairInsn {
    fn operand_count(&self) -> usize {
        self.operands.len()
    }

    fn operand(&self, index: usize) -> OperandView {
        self.operands[index].clone()
    }

    fn operand_width(&self) -> u16 {
        64
    }

    fn flow_control(&self) -> FlowClass {
        FlowClass::Sequential
    }

    fn byte_len(&self) -> usize {
        4
    }

    fn address(&self) -> u64 {
        0x1000
    }

    fn next_address(&self) -> u64 {
        0x1004
    }
}

fn xreg(index: u32) -> RegisterDesc {
    RegisterDesc::physical(index, arm_regmap::ARCH, 64)
}

fn pair_insn(base: u32) -> PairInsn {
    PairInsn {
        operands: vec![
            OperandView::Register(xreg(0)),
            OperandView::Register(xreg(1)),
            OperandView::Memory(MemoryView::base(xreg(base), 64)),
        ],
    }
}

fn arm_entry(mnemonic: &str) -> &'static architectura_core::SemEntry {
    ARM64_SEMANTICS
        .iter()
        .find(|entry| entry.mnemonic == mnemonic)
        .unwrap_or_else(|| panic!("missing {mnemonic} semantic entry"))
}

struct SecondPairStoreFault(ConcreteEnvironment);

impl RegisterEnvironment for SecondPairStoreFault {
    fn read_register(&mut self, reg: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        self.0.read_register(reg)
    }

    fn write_register(
        &mut self,
        reg: RegisterDesc,
        value: &BitVector,
        policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.0.write_register(reg, value, policy)
    }
}

impl ChoiceEnvironment for SecondPairStoreFault {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        self.0.choose(spec, context)
    }
}

impl OpaqueEnvironment for SecondPairStoreFault {
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        self.0.invoke_opaque(invocation)
    }
}

impl FloatingPointEnvironment for SecondPairStoreFault {
    fn evaluate_fp(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.0.evaluate_fp(request)
    }
}

impl MemoryEnvironment for SecondPairStoreFault {
    fn preflight_guest_atomicity(
        &self,
        policy: GuestAtomicityPolicy,
    ) -> Result<(), EnvironmentError> {
        self.0.preflight_guest_atomicity(policy)
    }

    fn memory_store_progress_bound(
        &self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<u16>, EnvironmentError> {
        self.0.memory_store_progress_bound(address, value, request)
    }

    fn store_memory_progress(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<MemoryStoreProgress, EnvironmentError> {
        assert_eq!(request.data_width_bits, 128);
        assert_eq!(
            request.atomicity,
            Atomicity::GuestDefined {
                policy: architectura::arm64::pair_memory::GPR_PAIR,
                group: None,
            }
        );
        let mut first = request.clone();
        first.atomicity = Atomicity::NonAtomic;
        first.data_width_bits = 64;
        let value = BitVector::from_u64(value.low_u64(), 64).unwrap();
        let previous = self.0.store_memory(address, &value, &first)?;
        Ok(MemoryStoreProgress {
            writes: vec![MemoryWriteFragment {
                offset_bytes: 0,
                width_bits: 64,
                previous,
                aarch64_asimd_access: None,
            }],
            fault: Some(EnvironmentError::architectural_memory_fault(
                PAGE_FAULT,
                MemoryAccessKind::Store,
                2,
            )),
        })
    }

    fn load_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.0.load_memory(address, request)
    }

    fn store_memory(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.0.store_memory(address, value, request)
    }
}

#[test]
fn stp_second_access_fault_retains_the_first_store_as_permitted_subset() {
    let base = xreg(5);
    let mut inner = ConcreteEnvironment::new();
    inner
        .set_register(base, BitVector::from_u64(0x4000, 64).unwrap())
        .unwrap();
    inner
        .set_register(xreg(0), BitVector::from_u64(0x1111, 64).unwrap())
        .unwrap();
    inner
        .set_register(xreg(1), BitVector::from_u64(0x2222, 64).unwrap())
        .unwrap();
    let mut environment = SecondPairStoreFault(inner);
    let mut state = NoState;
    let insn = pair_insn(5);
    let execution = execute_sem_program(
        &mut environment,
        ReferenceEmitterConfig::default(),
        ReferenceProgramInput {
            program: &arm_programs::STP,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: arm_profile_of(A64).unwrap(),
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
            insn: &insn,
            entry: arm_entry("STP"),
        },
    );

    assert!(matches!(
        execution.completion,
        Ok(ReferenceCompletion::ArchitecturalExit(exit))
            if exit.kind == PAGE_FAULT
                && exit.source == ReferenceExitSource::MemoryAccessFault
    ));
    assert_eq!(execution.outcome.stats.memory_writes, 1);
    assert!(matches!(
        execution.trace.last(),
        Some(ReferenceTraceEvent::MemoryFault {
            access: MemoryAccessKind::Store,
            ordinal: 2,
            address,
            ..
        }) if address.low_u64() == 0x4000
    ));
    let ArchitecturallyVisibleState::PermittedMemorySubset {
        known_visible,
        optionally_visible,
    } = execution.visible_state
    else {
        panic!("STP must retain its architecture-permitted subset relation")
    };
    assert_eq!(known_visible, StateDelta::default());
    assert!(matches!(
        optionally_visible.as_slice(),
        [ReferenceMemoryMutation::StoreFragment { delta, .. }]
            if delta.address.low_u64() == 0x4000 && delta.value.low_u64() == 0x1111
    ));
    assert_eq!(
        environment
            .0
            .memory_byte(AddrSpace::Data, &BitVector::from_u64(0x4000, 64).unwrap()),
        Some(0x11)
    );
    assert_eq!(
        environment
            .0
            .memory_byte(AddrSpace::Data, &BitVector::from_u64(0x4008, 64).unwrap()),
        None,
        "the faulting second store must not mutate concrete memory"
    );
}

#[test]
fn ldp_transfer_fault_precedes_both_destination_writes() {
    let base = xreg(5);
    let mut inner = ConcreteEnvironment::new();
    inner
        .set_register(base, BitVector::from_u64(0x5000, 64).unwrap())
        .unwrap();
    inner
        .initialize_memory_bytes(
            AddrSpace::Data,
            &BitVector::from_u64(0x5000, 64).unwrap(),
            &[0x11, 0, 0, 0, 0, 0, 0, 0, 0x22, 0, 0, 0, 0, 0, 0, 0],
        )
        .unwrap();
    let mut environment = FaultInjectingEnvironment::new(
        inner,
        NthMemoryFault::loads(NonZeroUsize::new(1).unwrap(), PAGE_FAULT),
    );
    let mut state = NoState;
    let insn = pair_insn(5);
    let execution = execute_sem_program(
        &mut environment,
        ReferenceEmitterConfig::default(),
        ReferenceProgramInput {
            program: &arm_programs::LDP,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: arm_profile_of(A64).unwrap(),
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
            insn: &insn,
            entry: arm_entry("LDP"),
        },
    );

    assert!(matches!(
        execution.completion,
        Ok(ReferenceCompletion::ArchitecturalExit(exit))
            if exit.kind == PAGE_FAULT
                && exit.source == ReferenceExitSource::MemoryAccessFault
    ));
    assert_eq!(execution.outcome.stats.memory_reads, 0);
    assert!(execution.outcome.state_delta.registers.is_empty());
    assert!(execution
        .outcome
        .events
        .iter()
        .all(|event| !matches!(event, ExecutionEvent::RegisterWrite(_))));
    assert_eq!(
        execution.visible_state,
        ArchitecturallyVisibleState::Exact(StateDelta::default())
    );
    assert!(matches!(
        execution.trace.last(),
        Some(ReferenceTraceEvent::MemoryFault {
            access: MemoryAccessKind::Load,
            ordinal: 1,
            address,
            ..
        }) if address.low_u64() == 0x5000
    ));
}

#[derive(Clone)]
struct GatherInsn {
    operands: Vec<OperandView>,
}

impl InsnView for GatherInsn {
    fn operand_count(&self) -> usize {
        self.operands.len()
    }

    fn operand(&self, index: usize) -> OperandView {
        self.operands[index].clone()
    }

    fn operand_width(&self) -> u16 {
        256
    }

    fn flow_control(&self) -> FlowClass {
        FlowClass::Sequential
    }

    fn byte_len(&self) -> usize {
        6
    }

    fn address(&self) -> u64 {
        0x2000
    }

    fn next_address(&self) -> u64 {
        0x2006
    }
}

fn x86_vec(index: u32) -> RegisterDesc {
    RegisterDesc::physical(x86_regmap::VEC_BASE + index, x86_regmap::ARCH, 256)
}

fn packed_u32(lanes: [u32; 8]) -> BitVector {
    let limbs = [
        u64::from(lanes[0]) | (u64::from(lanes[1]) << 32),
        u64::from(lanes[2]) | (u64::from(lanes[3]) << 32),
        u64::from(lanes[4]) | (u64::from(lanes[5]) << 32),
        u64::from(lanes[6]) | (u64::from(lanes[7]) << 32),
    ];
    BitVector::from_limbs(256, &limbs).unwrap()
}

fn x86_entry(mnemonic: &str) -> &'static architectura_core::SemEntry {
    X86_SEMANTICS
        .iter()
        .find(|entry| entry.mnemonic == mnemonic)
        .unwrap_or_else(|| panic!("missing {mnemonic} semantic entry"))
}

#[test]
fn gather_third_lane_fault_keeps_two_completed_lane_checkpoints() {
    let base_register = RegisterDesc::physical(x86_regmap::RAX, x86_regmap::ARCH, 64);
    let destination = x86_vec(0);
    let mask = x86_vec(1);
    let index = x86_vec(2);
    let mask_parent = RegisterDesc::new(mask.id, 512);
    let mut inner = ConcreteEnvironment::new();
    for (cid, value) in [
        (x86_regmap::CR_BASE, 0),
        (x86_regmap::CR_BASE + 4, 1 << 18),
        (x86_regmap::XCR0, 7),
    ] {
        inner
            .set_register(
                x86_regmap::system(cid, 64),
                BitVector::from_u64(value, 64).unwrap(),
            )
            .unwrap();
    }
    inner
        .set_register(base_register, BitVector::from_u64(0x6000, 64).unwrap())
        .unwrap();
    inner
        .set_register(destination, BitVector::zero(256).unwrap())
        .unwrap();
    inner
        .set_register(
            mask_parent,
            packed_u32([0x8000_0000; 8]).zero_extend(512).unwrap(),
        )
        .unwrap();
    inner
        .set_register(index, packed_u32([0, 1, 2, 3, 4, 5, 6, 7]))
        .unwrap();
    let mut bytes = Vec::with_capacity(32);
    for lane in 0_u32..8 {
        bytes.extend_from_slice(&(0x10 + lane).to_le_bytes());
    }
    inner
        .initialize_memory_bytes(
            AddrSpace::Data,
            &BitVector::from_u64(0x6000, 64).unwrap(),
            &bytes,
        )
        .unwrap();
    let mut environment = FaultInjectingEnvironment::new(
        inner,
        NthMemoryFault::loads(NonZeroUsize::new(3).unwrap(), PAGE_FAULT),
    );
    let insn = GatherInsn {
        operands: vec![
            OperandView::Register(destination),
            OperandView::Memory(MemoryView {
                base: Some(base_register),
                index: Some((index, 4)),
                index_signed: false,
                displacement: 0,
                size_bits: 32,
                segment: None,
                writeback: architectura_core::Writeback::None,
                space: AddrSpace::Data,
            }),
            OperandView::Register(mask),
        ],
    };
    let mut state = NoState;
    let execution = execute_sem_program(
        &mut environment,
        ReferenceEmitterConfig::default(),
        ReferenceProgramInput {
            program: x86_programs::program_for("VPGATHERDD").expect("VPGATHERDD route"),
            arch: &X86_MANIFEST,
            mode: LONG64,
            profile: x86_profile_of(LONG64).unwrap(),
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
            insn: &insn,
            entry: x86_entry("VPGATHERDD"),
        },
    );

    assert!(
        matches!(
            execution.completion,
            Ok(ReferenceCompletion::ArchitecturalExit(exit))
                if exit.kind == PAGE_FAULT
                    && exit.source == ReferenceExitSource::MemoryAccessFault
        ),
        "{:?}",
        execution.completion
    );
    assert_eq!(execution.outcome.stats.memory_reads, 2);
    // One initial mask checkpoint and two completed lanes.
    assert_eq!(execution.metadata.commit_checkpoints, 3);
    assert_eq!(execution.outcome.state_delta.registers.len(), 4);
    let ArchitecturallyVisibleState::CanonicalPrefix(visible) = execution.visible_state else {
        panic!("gather must expose the completed canonical lane prefix")
    };
    assert_eq!(visible, execution.outcome.state_delta);
    assert!(matches!(
        execution.trace.last(),
        Some(ReferenceTraceEvent::MemoryFault {
            access: MemoryAccessKind::Load,
            ordinal: 3,
            address,
            ..
        }) if address.low_u64() == 0x6008
    ));
    let final_destination = environment
        .inner()
        .register(destination)
        .expect("two completed lanes publish destination state");
    assert_eq!(final_destination.limbs()[0], 0x0000_0011_0000_0010);
    assert_eq!(&final_destination.limbs()[1..], &[0, 0, 0]);
    let final_mask = environment
        .inner()
        .register(mask_parent)
        .expect("two completed lanes publish restart-mask state");
    assert_eq!(final_mask.limbs()[0], 0);
    assert_eq!(
        &final_mask.limbs()[1..4],
        &[
            0x8000_0000_8000_0000,
            0x8000_0000_8000_0000,
            0x8000_0000_8000_0000,
        ]
    );
    assert_eq!(&final_mask.limbs()[4..], &[0; 4]);
}
