//! Bounded checked AArch64 transactions for an exclusive, single-PE flat RAM.
//!
//! Arm DDI0617 A.a §§ B1.2–B1.5, B1.8–B1.9, B2.1, and B4.
//! Resolved Non-secure EL0, static little-endian Normal WB RA WA memory,
//! identity backing, TME enabled, FP/SVE/SME disabled, and no asynchronous or
//! external effects. Interrupt mask and priority are immutable in this profile.
//! Exclusive-monitor marking is outside the profile, so the monitor is always
//! Open on entry and exit, with no observable monitor transition.
use std::collections::{BTreeMap, BTreeSet};

#[path = "aarch64_flat_tme_shared.rs"]
pub mod shared;

use crate::arm64::{
    self,
    decode::{
        conditional_branch_metadata, sem_index, ConditionalBranchPredicate, Farm64Decoder, FarmInsn,
    },
    guest::Bindings,
    regmap,
    tme::{Instruction, Operation, TransactionState},
    A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use crate::reference::{
    aarch64_guest::State, BitVector, ChoiceEnvironment, EnvironmentError, ExecutionOutcome,
    FloatingPointEnvironment, FloatingPointRequest, MemoryAccessKind, MemoryEnvironment,
    OpaqueEnvironment, OpaqueInvocation, OpaqueResult, ReferenceCompletion,
    ReferenceCompletionError, ReferenceEmitter, ReferenceEmitterConfig, RegisterEnvironment,
};
use architectura_core::{
    AddrSpace, AddressableUnitWidth, Atomicity, BinaryMode, ChoiceContext, ChoiceSpec,
    ControlEdgeKind, DecodeContext, Decoder, EnabledFeatures, FaultClass, FaultKind, FaultTrigger,
    GuardPolicy, InsnView, LiftCtx, MemoryAccessClass, MemoryAccessRequest, MemoryEndian,
    MemoryOrdering, MemoryPrivilegePolicy, MemoryVolatility, NoDecodeState, NoState,
    OpaqueRegisterTarget, OperandView, RegisterDesc, RegisterWritePolicy, ReservationAction,
    ResourceLimits, TransferMask,
};

const ERR: u64 = 1 << 19;
const SIZE: u64 = 1 << 20;
const DBG: u64 = 1 << 22;
const GRANULE_BYTES: u64 = 64;
const SET_LIMIT: usize = 64;
const CAPACITY: FaultKind = FaultKind::new(
    "aarch64.tme.capacity",
    FaultTrigger::Page,
    FaultClass::Fault,
);
const DATA_ABORT: FaultKind = FaultKind::new(
    "aarch64.tme.flat_data_abort",
    FaultTrigger::Page,
    FaultClass::Fault,
);
const ALIGNMENT: FaultKind = FaultKind::new(
    "aarch64.tme.flat_alignment",
    FaultTrigger::Alignment,
    FaultClass::Fault,
);

#[derive(Clone, Debug, Default)]
pub struct Registers {
    pub x: [u64; 31],
    pub sp: u64,
    /// A64 NZCV system-register layout, bits `31:28`.
    pub nzcv: u32,
}

#[derive(Clone)]
struct Frame {
    registers: Registers,
    writes: BTreeMap<usize, u8>,
    reads: BTreeSet<u64>,
    written: BTreeSet<u64>,
}

impl Frame {
    fn new(registers: Registers) -> Self {
        Self {
            registers,
            writes: BTreeMap::new(),
            reads: BTreeSet::new(),
            written: BTreeSet::new(),
        }
    }
}

/// One PE owns this RAM. Embedders submit instruction words at `pc()` and can
/// inspect only committed state through these accessors. Instruction fetch,
/// translation and other observers are outside this deliberately small domain.
pub struct FlatTme {
    pe: PeState,
    ram: Ram,
}

struct Ram {
    base: u64,
    bytes: Vec<u8>,
    writable: bool,
}

impl Ram {
    fn new(base: u64, bytes: Vec<u8>, writable: bool) -> Result<Self, StepError> {
        if base.checked_add(bytes.len() as u64).is_none() {
            return Err(StepError::Setup(EnvironmentError::failure(
                "AArch64 flat TME",
                "invalid RAM range",
            )));
        }
        Ok(Self {
            base,
            bytes,
            writable,
        })
    }

    fn publish(&mut self, writes: BTreeMap<usize, u8>) {
        // Every offset is checked on admission. The owner exposes no references
        // to the backing while this exclusive borrow publishes the whole batch.
        for (offset, byte) in writes {
            self.bytes[offset] = byte;
        }
    }
}

#[derive(Clone)]
struct PeState {
    registers: Registers,
    pc: u64,
    transaction: TransactionState,
    frame: Option<Frame>,
}

struct PreparedStep {
    retirement: Step,
    publication: BTreeMap<usize, u8>,
}

impl From<Step> for PreparedStep {
    fn from(retirement: Step) -> Self {
        Self {
            retirement,
            publication: BTreeMap::new(),
        }
    }
}

#[derive(Debug)]
pub struct CommittedByte {
    pub address: u64,
    pub previous: u8,
    pub value: u8,
}

#[derive(Debug)]
pub enum Step {
    Retired {
        observation: Option<Box<ExecutionOutcome>>,
    },
    /// Diagnostics are against a private working image, never published data.
    Speculative {
        depth: u8,
        observation: Option<Box<ExecutionOutcome>>,
    },
    Committed {
        writes: Box<[CommittedByte]>,
    },
    Aborted {
        status: u64,
        suppressed_fault: Option<FaultKind>,
    },
    Fault(FaultKind),
}

#[derive(Debug)]
pub enum StepError {
    Setup(EnvironmentError),
    OutOfProfile { word: u32 },
    Execution(ReferenceCompletionError),
    Requirement(&'static str),
}

impl FlatTme {
    pub fn new(
        base: u64,
        ram: Vec<u8>,
        writable: bool,
        pc: u64,
        registers: Registers,
    ) -> Result<Self, StepError> {
        Ok(Self {
            pe: PeState::new(pc, registers)?,
            ram: Ram::new(base, ram, writable)?,
        })
    }

    pub fn pc(&self) -> u64 {
        self.pe.pc
    }
    pub fn depth(&self) -> u8 {
        self.pe.depth()
    }
    pub fn registers(&self) -> &Registers {
        &self.pe.registers
    }
    pub fn bytes(&self) -> &[u8] {
        &self.ram.bytes
    }

    /// Use the normal checked execution path on an isolated instruction frame.
    /// A recoverable implementation error leaves previous speculative progress
    /// and the PC intact. A selected architectural fault aborts the transaction.
    pub fn step(&mut self, word: u32) -> Result<Step, StepError> {
        let prepared = self.pe.prepare_step(word, &self.ram)?;
        self.ram.publish(prepared.publication);
        Ok(prepared.retirement)
    }
}

impl PeState {
    fn new(pc: u64, registers: Registers) -> Result<Self, StepError> {
        if pc & 3 != 0 || registers.nzcv & 0x0fff_ffff != 0 {
            return Err(StepError::Setup(EnvironmentError::failure(
                "AArch64 flat TME",
                "invalid PC or NZCV",
            )));
        }
        Ok(Self {
            registers,
            pc,
            transaction: TransactionState::default(),
            frame: None,
        })
    }

    fn depth(&self) -> u8 {
        self.transaction.depth()
    }

    /// Prepare PE state and a publication batch over a borrowed committed RAM
    /// image. An owner that can reject the candidate prepares a PE copy and
    /// adopts it only after checking the matching shared publication.
    fn prepare_step(&mut self, word: u32, ram: &Ram) -> Result<PreparedStep, StepError> {
        let next_pc = self.pc.wrapping_add(4);
        if let Some(instruction) = Instruction::from_word(word) {
            return Ok(self.transaction_instruction(instruction, next_pc, ram));
        }
        if word >> 16 == 0 {
            return Ok(self
                .fault(arm64::programs::AARCH64_UNDEFINED_INSTRUCTION, ERR)
                .into());
        }
        if word & 0xffe0_001f == 0xd420_0000 && self.depth() != 0 {
            return Ok(self.fault(FaultKind::software("BRK"), DBG).into());
        }
        let limits = ResourceLimits::STANDARD;
        let features = EnabledFeatures::try_from_iter([], &limits).expect("empty feature set");
        let decode =
            DecodeContext::for_manifest(&ARM64_MANIFEST, A64, features, NoDecodeState, &limits)
                .expect("A64 profile");
        let insn = Farm64Decoder
            .decode(&word.to_le_bytes(), self.pc, &decode)
            .map_err(|_| StepError::OutOfProfile { word })?
            .instruction;
        let name = insn.mnemonic_name();
        if self.depth() != 0 && transaction_forbidden(name, word) {
            return Ok(self
                .fault(
                    FaultKind::new(
                        "aarch64.tme.forbidden",
                        FaultTrigger::Privileged,
                        FaultClass::Fault,
                    ),
                    ERR,
                )
                .into());
        }
        let mut frame = self
            .frame
            .clone()
            .unwrap_or_else(|| Frame::new(self.registers.clone()));
        let mut working = Working {
            frame: &mut frame,
            base: ram.base,
            ram: &ram.bytes,
            writable: ram.writable,
            active: self.depth() != 0,
        };
        if let Some(target) = branch_target(&mut working, &insn, self.pc, next_pc)? {
            return Ok(self.retire_frame(frame, target, None));
        }
        if !scalar_instruction(name, word) {
            return Err(StepError::OutOfProfile { word });
        }
        let index = sem_index(insn.instruction()).ok_or(StepError::OutOfProfile { word })?;
        let entry = &ARM64_SEMANTICS[usize::from(index.get())];
        let mut emitter = ReferenceEmitter::new(&mut working, ReferenceEmitterConfig::default());
        let result = arm64::lift_checked(
            &mut context(&mut emitter, self.pc, next_pc, &mut NoState),
            &insn,
            entry,
        );
        let execution = emitter.finish_vm(result);
        match execution.completion.map_err(StepError::Execution)? {
            ReferenceCompletion::Control(control)
                if control
                    .edges()
                    .is_some_and(|edges| edges.kind() == ControlEdgeKind::Fallthrough) =>
            {
                Ok(self.retire_frame(frame, next_pc, Some(Box::new(execution.outcome))))
            }
            ReferenceCompletion::Control(_) => Err(StepError::OutOfProfile { word }),
            ReferenceCompletion::ArchitecturalExit(exit) => {
                let status = if exit.kind == CAPACITY { SIZE } else { ERR };
                Ok(self.fault(exit.kind, status).into())
            }
            ReferenceCompletion::RequirementViolated { reason } => {
                Err(StepError::Requirement(reason))
            }
        }
    }

    fn retire_frame(
        &mut self,
        frame: Frame,
        next_pc: u64,
        observation: Option<Box<ExecutionOutcome>>,
    ) -> PreparedStep {
        self.pc = next_pc;
        if self.depth() == 0 {
            self.registers = frame.registers;
            PreparedStep {
                retirement: Step::Retired { observation },
                publication: frame.writes,
            }
        } else {
            self.frame = Some(frame);
            Step::Speculative {
                depth: self.depth(),
                observation,
            }
            .into()
        }
    }

    fn transaction_instruction(
        &mut self,
        instruction: Instruction,
        next_pc: u64,
        ram: &Ram,
    ) -> PreparedStep {
        let mut publication = BTreeMap::new();
        let retirement = match self.transaction.operation(instruction, next_pc) {
            Operation::StartOuter { outer, next } => {
                let mut frame = Frame::new(self.registers.clone());
                write_x(&mut frame.registers, outer.destination, 0);
                self.frame = Some(frame);
                self.transaction = next;
                Step::Speculative {
                    depth: self.depth(),
                    observation: None,
                }
            }
            Operation::StartNested { destination, next } => {
                write_x(
                    &mut self.frame.as_mut().expect("active frame").registers,
                    destination,
                    0,
                );
                self.transaction = next;
                Step::Speculative {
                    depth: self.depth(),
                    observation: None,
                }
            }
            Operation::CommitNested { next } => {
                self.transaction = next;
                Step::Speculative {
                    depth: self.depth(),
                    observation: None,
                }
            }
            Operation::CommitOuter => {
                let frame = self.frame.as_ref().expect("active frame");
                let writes = frame
                    .writes
                    .iter()
                    .map(|(&offset, &value)| CommittedByte {
                        address: ram.base + offset as u64,
                        previous: ram.bytes[offset],
                        value,
                    })
                    .collect();
                let frame = self.frame.take().expect("active frame");
                self.registers = frame.registers;
                publication = frame.writes;
                self.transaction = TransactionState::default();
                Step::Committed { writes }
            }
            Operation::Abort { outer, status } => return self.abort(outer, status, None).into(),
            Operation::ReadDepth { destination, depth } => {
                if let Some(frame) = &mut self.frame {
                    write_x(&mut frame.registers, destination, u64::from(depth));
                    Step::Speculative {
                        depth,
                        observation: None,
                    }
                } else {
                    write_x(&mut self.registers, destination, 0);
                    Step::Retired { observation: None }
                }
            }
            Operation::Continue => Step::Retired { observation: None },
            Operation::Undefined => {
                return Step::Fault(arm64::programs::AARCH64_UNDEFINED_INSTRUCTION).into();
            }
        };
        self.pc = next_pc;
        PreparedStep {
            retirement,
            publication,
        }
    }

    fn fault(&mut self, kind: FaultKind, status: u64) -> Step {
        if let Some(outer) = self.transaction.continuation() {
            self.abort(outer, status, Some(kind))
        } else {
            Step::Fault(kind)
        }
    }

    fn abort(
        &mut self,
        outer: arm64::tme::Continuation,
        status: u64,
        suppressed_fault: Option<FaultKind>,
    ) -> Step {
        self.frame = None;
        self.transaction = TransactionState::default();
        write_x(&mut self.registers, outer.destination, status);
        self.pc = outer.pc;
        Step::Aborted {
            status,
            suppressed_fault,
        }
    }
}

fn write_x(registers: &mut Registers, destination: u8, value: u64) {
    if let Some(register) = registers.x.get_mut(usize::from(destination)) {
        *register = value;
    }
}

fn context<'a, E: architectura_core::IrEmitter>(
    emitter: &'a mut E,
    pc: u64,
    next_pc: u64,
    arch_state: &'a mut NoState,
) -> LiftCtx<'a, E> {
    LiftCtx {
        emitter,
        arch: &ARM64_MANIFEST,
        mode: A64,
        profile: arm64::profile_of(A64).expect("A64 profile"),
        insn_va: pc,
        next_va: next_pc,
        image: None,
        binary_mode: BinaryMode::Image,
        arch_state,
    }
}

fn branch_target(
    working: &mut Working<'_>,
    insn: &FarmInsn,
    pc: u64,
    next_pc: u64,
) -> Result<Option<u64>, StepError> {
    if insn.mnemonic_name().eq_ignore_ascii_case("b")
        && insn.instruction().word() & 0xfc00_0000 == 0x1400_0000
    {
        return Ok(Some(insn.instruction().near_branch_target()));
    }
    let Some(branch) = conditional_branch_metadata(insn.instruction()) else {
        return Ok(None);
    };
    let read = |working: &mut Working<'_>, index| {
        let OperandView::Register(register) = insn.operand(usize::from(index)) else {
            return Err(StepError::OutOfProfile {
                word: insn.instruction().word(),
            });
        };
        working.read_register(register).map_err(StepError::Setup)
    };
    let take = match branch.predicate {
        ConditionalBranchPredicate::Flags(cond) => {
            let mut emitter = ReferenceEmitter::new(working, ReferenceEmitterConfig::default());
            context(&mut emitter, pc, next_pc, &mut NoState)
                .eval_cond(cond)
                .as_bitvector()
                .ok_or(StepError::OutOfProfile {
                    word: insn.instruction().word(),
                })?
                .low_u64()
                == 1
        }
        ConditionalBranchPredicate::Zero {
            value_operand,
            taken_when_zero,
        } => (read(working, value_operand)?.low_u64() == 0) == taken_when_zero,
        ConditionalBranchPredicate::Bit {
            value_operand,
            bit_operand,
            taken_when_set,
        } => {
            let OperandView::Immediate(_) = insn.operand(usize::from(bit_operand)) else {
                return Err(StepError::OutOfProfile {
                    word: insn.instruction().word(),
                });
            };
            let word = insn.instruction().word();
            let bit = (word >> 19 & 31) | (word >> 26 & 32);
            ((read(working, value_operand)?.low_u64() >> bit) & 1 == 1) == taken_when_set
        }
    };
    Ok(Some(if take {
        branch.taken
    } else {
        branch.fallthrough
    }))
}

fn transaction_forbidden(name: &str, word: u32) -> bool {
    let name = name.to_ascii_lowercase();
    matches!(
        name.as_str(),
        "svc"
            | "hvc"
            | "smc"
            | "hlt"
            | "eret"
            | "eretaa"
            | "eretab"
            | "dsb"
            | "esb"
            | "wfi"
            | "ic"
            | "at"
            | "tlbi"
            | "tlbip"
    ) || (name == "dc" && word & !31 != 0xd50b_7420)
}

fn scalar_instruction(name: &str, word: u32) -> bool {
    let name = name.to_ascii_lowercase();
    if matches!(word & !31, 0xd53b_4200 | 0xd51b_4200) || word == 0xd503_201f {
        return true;
    }
    if matches!(
        name.as_str(),
        "ldr" | "ldrb" | "ldrh" | "str" | "strb" | "strh"
    ) {
        return word & 0x3f80_0000 == 0x3900_0000;
    }
    if matches!(
        name.as_str(),
        "adr"
            | "adrp"
            | "mov"
            | "movz"
            | "movk"
            | "movn"
            | "cmp"
            | "cmn"
            | "add"
            | "adds"
            | "sub"
            | "subs"
            | "orr"
            | "eor"
            | "and"
            | "ands"
    ) {
        return matches!(word & 0x1f80_0000, 0x1100_0000 | 0x1280_0000)
            || matches!(word & 0x1f00_0000, 0x1000_0000 | 0x0a00_0000 | 0x0b00_0000);
    }
    false
}

struct Working<'a> {
    frame: &'a mut Frame,
    base: u64,
    ram: &'a [u8],
    writable: bool,
    active: bool,
}

fn bits(value: u64, width: u16) -> BitVector {
    BitVector::from_u64(value, width).expect("checked bit width")
}

fn flag_shift(register: RegisterDesc) -> Option<u32> {
    [
        (regmap::N, 31),
        (regmap::Z, 30),
        (regmap::C, 29),
        (regmap::V, 28),
    ]
    .into_iter()
    .find_map(|(cid, shift)| (regmap::flag(cid) == register).then_some(shift))
}

fn gpr_index(register: RegisterDesc) -> Result<u32, EnvironmentError> {
    let cid = register.id.cid;
    if cid <= regmap::XZR
        && matches!(register.bits, 32 | 64)
        && register == regmap::gpr(cid, register.bits)
    {
        Ok(cid)
    } else {
        Err(EnvironmentError::unsupported(
            "AArch64 flat TME register",
            "outside scalar GPR, SP and NZCV profile",
        ))
    }
}

impl RegisterEnvironment for Working<'_> {
    fn read_register(&mut self, register: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        let registers = &self.frame.registers;
        if let Some(shift) = flag_shift(register) {
            return Ok(bits(u64::from(registers.nzcv >> shift & 1), 1));
        }
        let value = match gpr_index(register)? {
            regmap::SP => registers.sp,
            regmap::XZR => 0,
            index => registers.x[index as usize],
        };
        Ok(bits(
            if register.bits == 32 {
                u64::from(value as u32)
            } else {
                value
            },
            register.bits,
        ))
    }

    fn write_register(
        &mut self,
        register: RegisterDesc,
        value: &BitVector,
        _policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        let previous = self.read_register(register)?;
        let registers = &mut self.frame.registers;
        if let Some(shift) = flag_shift(register) {
            registers.nzcv =
                (registers.nzcv & !(1 << shift)) | ((value.low_u64() as u32 & 1) << shift);
        } else {
            match gpr_index(register)? {
                regmap::SP => registers.sp = value.low_u64(),
                regmap::XZR => {}
                index => registers.x[index as usize] = value.low_u64(),
            }
        }
        Ok(Some(previous))
    }
}

impl Working<'_> {
    fn access(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
        kind: MemoryAccessKind,
    ) -> Result<(usize, usize), EnvironmentError> {
        if request.address_space != AddrSpace::Data
            || request.class != MemoryAccessClass::NormalData
            || request.addressable_unit != AddressableUnitWidth::Bits(8)
            || request.endian != MemoryEndian::Little
            || request.address_width_bits != 64
            || address.bits() != 64
            || !matches!(request.data_width_bits, 8 | 16 | 32 | 64)
            || request.privilege != MemoryPrivilegePolicy::Current
            || !matches!(
                request.volatility,
                MemoryVolatility::NonVolatile | MemoryVolatility::AddressDependent
            )
            || request.ordering != MemoryOrdering::Unordered
            || request.atomicity != Atomicity::NonAtomic
            || request.reservation != ReservationAction::None
            || request.guard != GuardPolicy::Unconditional
            || request.transfer_mask != TransferMask::All
            || request.aarch64_asimd_access.is_some()
        {
            return Err(EnvironmentError::unsupported(
                "AArch64 flat TME access",
                format!("outside ordinary scalar RAM access profile: {request:?}"),
            ));
        }
        let location = address.low_u64();
        let width = usize::from(request.data_width_bits / 8);
        if location & (width as u64 - 1) != 0 {
            return Err(EnvironmentError::architectural_memory_fault(
                ALIGNMENT, kind, 1,
            ));
        }
        let offset = location
            .checked_sub(self.base)
            .and_then(|offset| usize::try_from(offset).ok())
            .filter(|offset| {
                offset
                    .checked_add(width)
                    .is_some_and(|end| end <= self.ram.len())
            })
            .ok_or_else(|| EnvironmentError::architectural_memory_fault(DATA_ABORT, kind, 1))?;
        if kind == MemoryAccessKind::Store && !self.writable {
            return Err(EnvironmentError::architectural_memory_fault(
                DATA_ABORT, kind, 1,
            ));
        }
        if self.active {
            let set = match kind {
                MemoryAccessKind::Load => &mut self.frame.reads,
                MemoryAccessKind::Store => &mut self.frame.written,
            };
            // Every admitted transfer is naturally aligned and at most eight
            // bytes, so it cannot straddle the selected 64-byte granule.
            let granule = location / GRANULE_BYTES;
            if set.len() == SET_LIMIT && !set.contains(&granule) {
                return Err(EnvironmentError::architectural_memory_fault(
                    CAPACITY, kind, 1,
                ));
            }
            set.insert(granule);
        }
        Ok((offset, width))
    }

    fn value_at(&self, offset: usize, width: usize) -> BitVector {
        let mut value = [0; 8];
        for (delta, byte) in value.iter_mut().take(width).enumerate() {
            let index = offset + delta;
            *byte = self
                .frame
                .writes
                .get(&index)
                .copied()
                .unwrap_or(self.ram[index]);
        }
        bits(u64::from_le_bytes(value), (width * 8) as u16)
    }
}

impl MemoryEnvironment for Working<'_> {
    fn load_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        let (offset, width) = self.access(address, request, MemoryAccessKind::Load)?;
        Ok(self.value_at(offset, width))
    }

    fn store_memory(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        let (offset, width) = self.access(address, request, MemoryAccessKind::Store)?;
        let previous = self.value_at(offset, width);
        for (delta, byte) in value.low_u64().to_le_bytes()[..width].iter().enumerate() {
            self.frame.writes.insert(offset + delta, *byte);
        }
        Ok(Some(previous))
    }
}

impl ChoiceEnvironment for Working<'_> {
    fn choose(&mut self, _: ChoiceSpec, _: ChoiceContext) -> Result<BitVector, EnvironmentError> {
        Err(EnvironmentError::unsupported(
            "AArch64 flat TME",
            "instruction choice outside the admitted subset",
        ))
    }
}
impl FloatingPointEnvironment for Working<'_> {
    fn evaluate_fp(&mut self, _: &FloatingPointRequest) -> Result<BitVector, EnvironmentError> {
        Err(EnvironmentError::unsupported(
            "AArch64 flat TME",
            "FP disabled in this profile",
        ))
    }
}

fn allowed_service(i: OpaqueInvocation<'_>) -> bool {
    i.descriptor.identity.revision == 0
        && match i.descriptor.identity.name.as_str() {
            "aarch64.memory.address" => true,
            "arm.mrs" | "arm.msr" => {
                i.arguments
                    .first()
                    .is_some_and(|selector| selector.low_u64() == regmap::NZCV_SELECTOR)
                    && i.descriptor
                        .registers
                        .iter()
                        .any(|effect| effect.target == OpaqueRegisterTarget::AllFlags)
            }
            _ => false,
        }
}

impl OpaqueEnvironment for Working<'_> {
    fn opaque_effect_bound(
        &self,
        i: OpaqueInvocation<'_>,
    ) -> Result<Option<usize>, EnvironmentError> {
        Ok(allowed_service(i)
            .then(|| State::default().effect_bound(i))
            .flatten())
    }

    fn invoke_opaque_with_effects(
        &mut self,
        i: OpaqueInvocation<'_>,
    ) -> Result<OpaqueResult, EnvironmentError> {
        if allowed_service(i) {
            let bindings =
                Bindings::configured(128, 128, 0, 0, None).expect("configured scalar profile");
            if let Some(report) = State::default().invoke(self, &bindings, i)? {
                return Ok(report);
            }
        }
        Err(EnvironmentError::unsupported(
            "AArch64 flat TME",
            "unadmitted opaque service",
        ))
    }

    fn invoke_opaque(
        &mut self,
        i: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        self.invoke_opaque_with_effects(i)
            .map(|result| result.outputs)
    }
}
