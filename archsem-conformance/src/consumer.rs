//! Consumer-shaped, target-neutral semantic fixtures.
//!
//! These programs deliberately stop at instruction/region semantics.  Shape
//! names describe why a binary-analysis consumer may care about the sequence;
//! they do not classify dispatchers, virtual instructions, code phases, stack
//! frames, or aliases.  Every fixture remains an ordinary checked semantic
//! program with explicit provenance inputs, architectural state seeds, and
//! fault/transaction metadata.

use architectura::x86::regmap;
use architectura_core::vm::ImmExprRef::Lit;
use architectura_core::vm::MicroOpRef::{
    BinOp as VmBinOp, Cmp, Commit, Const, Load, OpaqueIntrinsic, ReadFlag, ReadReg, Return, Store,
    Transaction, WriteFlag, WriteReg,
};
use architectura_core::vm::{EffectSpec, RegRef, SemProgram, TargetSpec};
use architectura_core::{
    AnnulRule, BinOp, CmpOp, DeterminismClass, FaultClass, FaultKind, FaultTrigger, Flag,
    ObservableFacets, OpaqueIntrinsicSpecRef, OpaqueIntrinsicTemplateRef, ProgressModel,
    RegisterDesc, RegisterId, SemanticFidelity, TransactionModel,
};

/// Stable page-fault identity used by fault-injected consumer fixtures.
pub static CONSUMER_PAGE_FAULT: FaultKind =
    FaultKind::new("consumer.page", FaultTrigger::Page, FaultClass::Fault);

const RAX: RegRef = RegRef::Named(RegisterId::physical(regmap::RAX, regmap::ARCH));
const RCX: RegRef = RegRef::Named(RegisterId::physical(regmap::RCX, regmap::ARCH));
const RDX: RegRef = RegRef::Named(RegisterId::physical(regmap::RDX, regmap::ARCH));
const RSI: RegRef = RegRef::Named(RegisterId::physical(regmap::RSI, regmap::ARCH));

const OPAQUE_BARRIER_SPEC: OpaqueIntrinsicSpecRef<'static> =
    OpaqueIntrinsicSpecRef::environment("consumer.external_barrier", true);
const OPAQUE_BARRIER: OpaqueIntrinsicTemplateRef<'static> =
    OpaqueIntrinsicTemplateRef::Borrowed(OPAQUE_BARRIER_SPEC);

static REDUNDANT_REGISTER_MUTATIONS: SemProgram = SemProgram::new(
    4,
    &[
        Const {
            dst: 0,
            val: Lit(0x11),
            w: Lit(64),
        },
        WriteReg {
            reg: RAX,
            src: 0,
            w: Lit(64),
        },
        Const {
            dst: 1,
            val: Lit(0x22),
            w: Lit(64),
        },
        WriteReg {
            reg: RAX,
            src: 1,
            w: Lit(64),
        },
        Const {
            dst: 2,
            val: Lit(0),
            w: Lit(64),
        },
        VmBinOp {
            dst: 3,
            op: BinOp::Add,
            a: 1,
            b: 2,
            w: Lit(64),
        },
        WriteReg {
            reg: RAX,
            src: 3,
            w: Lit(64),
        },
        Return(EffectSpec::FallThrough),
    ],
);

static PARTIAL_REGISTER_CHURN: SemProgram = SemProgram::new(
    5,
    &[
        Const {
            dst: 0,
            val: Lit(0x1122_3344_5566_7788),
            w: Lit(64),
        },
        WriteReg {
            reg: RAX,
            src: 0,
            w: Lit(64),
        },
        Const {
            dst: 1,
            val: Lit(0xaa),
            w: Lit(8),
        },
        WriteReg {
            reg: RAX,
            src: 1,
            w: Lit(8),
        },
        Const {
            dst: 2,
            val: Lit(0xbbcc),
            w: Lit(16),
        },
        WriteReg {
            reg: RAX,
            src: 2,
            w: Lit(16),
        },
        Const {
            dst: 3,
            val: Lit(0xdd),
            w: Lit(8),
        },
        WriteReg {
            reg: RAX,
            src: 3,
            w: Lit(8),
        },
        Const {
            dst: 4,
            val: Lit(0xdead_beef),
            w: Lit(32),
        },
        WriteReg {
            reg: RAX,
            src: 4,
            w: Lit(32),
        },
        Return(EffectSpec::FallThrough),
    ],
);

static FLAG_RECONSTRUCTION: SemProgram = SemProgram::new(
    7,
    &[
        Const {
            dst: 0,
            val: Lit(0x41),
            w: Lit(64),
        },
        Const {
            dst: 1,
            val: Lit(0x41),
            w: Lit(64),
        },
        Cmp {
            dst: 2,
            op: CmpOp::Eq,
            a: 0,
            b: 1,
        },
        WriteFlag {
            flag: Flag::Zero,
            src: 2,
        },
        ReadFlag {
            dst: 3,
            flag: Flag::Zero,
        },
        Const {
            dst: 4,
            val: Lit(1),
            w: Lit(64),
        },
        Const {
            dst: 5,
            val: Lit(0),
            w: Lit(64),
        },
        architectura_core::MicroOp::Select {
            dst: 6,
            cond: 3,
            a: 4,
            b: 5,
        },
        WriteReg {
            reg: RAX,
            src: 6,
            w: Lit(64),
        },
        Return(EffectSpec::FallThrough),
    ],
);

static STACK_SLOT_MUTATION: SemProgram = SemProgram::new(
    7,
    &[
        ReadReg {
            dst: 0,
            reg: RegRef::StackPointer,
            w: Lit(64),
        },
        Const {
            dst: 1,
            val: Lit(8),
            w: Lit(64),
        },
        VmBinOp {
            dst: 2,
            op: BinOp::Sub,
            a: 0,
            b: 1,
            w: Lit(64),
        },
        Const {
            dst: 3,
            val: Lit(0xfeed_face_cafe_beef_u64 as i64),
            w: Lit(64),
        },
        Store { addr: 2, src: 3 },
        Load {
            dst: 4,
            addr: 2,
            w: Lit(64),
        },
        Const {
            dst: 5,
            val: Lit(0),
            w: Lit(64),
        },
        VmBinOp {
            dst: 6,
            op: BinOp::Xor,
            a: 4,
            b: 5,
            w: Lit(64),
        },
        WriteReg {
            reg: RAX,
            src: 6,
            w: Lit(64),
        },
        Return(EffectSpec::FallThrough),
    ],
);

static OPAQUE_BARRIER_PROGRAM: SemProgram = SemProgram::new(
    3,
    &[
        Const {
            dst: 0,
            val: Lit(0x77),
            w: Lit(64),
        },
        OpaqueIntrinsic {
            dsts: &[],
            args: &[0],
            w: Lit(64),
            descriptor: OPAQUE_BARRIER,
        },
        Const {
            dst: 1,
            val: Lit(0),
            w: Lit(64),
        },
        VmBinOp {
            dst: 2,
            op: BinOp::Add,
            a: 0,
            b: 1,
            w: Lit(64),
        },
        WriteReg {
            reg: RAX,
            src: 2,
            w: Lit(64),
        },
        Return(EffectSpec::FallThrough),
    ],
);

static ARITHMETIC_BRANCH_PREDICATE: SemProgram = SemProgram::new(
    5,
    &[
        ReadReg {
            dst: 0,
            reg: RAX,
            w: Lit(64),
        },
        Const {
            dst: 1,
            val: Lit(7),
            w: Lit(64),
        },
        VmBinOp {
            dst: 2,
            op: BinOp::Add,
            a: 0,
            b: 1,
            w: Lit(64),
        },
        Const {
            dst: 3,
            val: Lit(0x49),
            w: Lit(64),
        },
        Cmp {
            dst: 4,
            op: CmpOp::Eq,
            a: 2,
            b: 3,
        },
        Return(EffectSpec::Branch {
            cond: 4,
            taken: TargetSpec::Direct(Lit(0x4100)),
            delay_slots: 0,
            annul: AnnulRule::None,
        }),
    ],
);

static INDIRECT_TARGET_CALCULATION: SemProgram = SemProgram::new(
    3,
    &[
        ReadReg {
            dst: 0,
            reg: RDX,
            w: Lit(64),
        },
        Const {
            dst: 1,
            val: Lit(0x40),
            w: Lit(64),
        },
        VmBinOp {
            dst: 2,
            op: BinOp::Add,
            a: 0,
            b: 1,
            w: Lit(64),
        },
        Return(EffectSpec::Jump(TargetSpec::Indirect(2))),
    ],
);

static DIRECT_THREADED_DISPATCH: SemProgram = SemProgram::new(
    1,
    &[
        Const {
            dst: 0,
            val: Lit(0x4200),
            w: Lit(64),
        },
        Return(EffectSpec::Jump(TargetSpec::Direct(Lit(0x4200)))),
    ],
);

static INDIRECT_THREADED_DISPATCH: SemProgram = SemProgram::new(
    3,
    &[
        Const {
            dst: 0,
            val: Lit(0x7000),
            w: Lit(64),
        },
        Const {
            dst: 1,
            val: Lit(0x4300),
            w: Lit(64),
        },
        Store { addr: 0, src: 1 },
        Load {
            dst: 2,
            addr: 0,
            w: Lit(64),
        },
        Return(EffectSpec::Jump(TargetSpec::Indirect(2))),
    ],
);

static VM_CONTEXT_SAVE_RESTORE: SemProgram = SemProgram::new(
    10,
    &[
        ReadReg {
            dst: 0,
            reg: RAX,
            w: Lit(64),
        },
        ReadReg {
            dst: 1,
            reg: RCX,
            w: Lit(64),
        },
        Const {
            dst: 2,
            val: Lit(0x5000),
            w: Lit(64),
        },
        Const {
            dst: 3,
            val: Lit(0x5008),
            w: Lit(64),
        },
        Store { addr: 2, src: 0 },
        Store { addr: 3, src: 1 },
        Const {
            dst: 4,
            val: Lit(0xaaaa),
            w: Lit(64),
        },
        Const {
            dst: 5,
            val: Lit(0xbbbb),
            w: Lit(64),
        },
        WriteReg {
            reg: RAX,
            src: 4,
            w: Lit(64),
        },
        WriteReg {
            reg: RCX,
            src: 5,
            w: Lit(64),
        },
        Load {
            dst: 6,
            addr: 2,
            w: Lit(64),
        },
        Load {
            dst: 7,
            addr: 3,
            w: Lit(64),
        },
        WriteReg {
            reg: RAX,
            src: 6,
            w: Lit(64),
        },
        WriteReg {
            reg: RCX,
            src: 7,
            w: Lit(64),
        },
        Const {
            dst: 8,
            val: Lit(0),
            w: Lit(64),
        },
        VmBinOp {
            dst: 9,
            op: BinOp::Or,
            a: 6,
            b: 8,
            w: Lit(64),
        },
        Return(EffectSpec::FallThrough),
    ],
);

static VIRTUAL_STATE_LOAD_TRANSFORM_STORE: SemProgram = SemProgram::new(
    5,
    &[
        Const {
            dst: 0,
            val: Lit(0x6000),
            w: Lit(64),
        },
        Load {
            dst: 1,
            addr: 0,
            w: Lit(64),
        },
        Const {
            dst: 2,
            val: Lit(0x55aa_55aa_55aa_55aa),
            w: Lit(64),
        },
        VmBinOp {
            dst: 3,
            op: BinOp::Xor,
            a: 1,
            b: 2,
            w: Lit(64),
        },
        Store { addr: 0, src: 3 },
        WriteReg {
            reg: RAX,
            src: 3,
            w: Lit(64),
        },
        Const {
            dst: 4,
            val: Lit(0),
            w: Lit(64),
        },
        Return(EffectSpec::FallThrough),
    ],
);

static RETURN_ORIENTED_DISPATCH: SemProgram = SemProgram::new(
    4,
    &[
        ReadReg {
            dst: 0,
            reg: RegRef::StackPointer,
            w: Lit(64),
        },
        Load {
            dst: 1,
            addr: 0,
            w: Lit(64),
        },
        Const {
            dst: 2,
            val: Lit(8),
            w: Lit(64),
        },
        VmBinOp {
            dst: 3,
            op: BinOp::Add,
            a: 0,
            b: 2,
            w: Lit(64),
        },
        WriteReg {
            reg: RegRef::StackPointer,
            src: 3,
            w: Lit(64),
        },
        Return(EffectSpec::Ret(Some(1))),
    ],
);

static JUMP_TABLE_DECRYPT_REENCRYPT: SemProgram = SemProgram::new(
    5,
    &[
        Const {
            dst: 0,
            val: Lit(0x7100),
            w: Lit(64),
        },
        Const {
            dst: 1,
            val: Lit(0x4400 ^ 0xa5a5),
            w: Lit(64),
        },
        Store { addr: 0, src: 1 },
        Load {
            dst: 2,
            addr: 0,
            w: Lit(64),
        },
        Const {
            dst: 3,
            val: Lit(0xa5a5),
            w: Lit(64),
        },
        VmBinOp {
            dst: 4,
            op: BinOp::Xor,
            a: 2,
            b: 3,
            w: Lit(64),
        },
        Store { addr: 0, src: 2 },
        Return(EffectSpec::Jump(TargetSpec::Indirect(4))),
    ],
);

static CODE_WRITE_THEN_EXECUTE: SemProgram = SemProgram::new(
    2,
    &[
        Const {
            dst: 0,
            val: Lit(0x8000),
            w: Lit(64),
        },
        Const {
            dst: 1,
            val: Lit(0x9090_9090_9090_90c3_u64 as i64),
            w: Lit(64),
        },
        Store { addr: 0, src: 1 },
        Return(EffectSpec::Jump(TargetSpec::Indirect(0))),
    ],
);

static FAULTING_REP_RESTART: SemProgram = SemProgram::new(
    5,
    &[
        Transaction {
            model: TransactionModel::Restartable,
        },
        Const {
            dst: 0,
            val: Lit(0x9000),
            w: Lit(64),
        },
        Load {
            dst: 1,
            addr: 0,
            w: Lit(64),
        },
        WriteReg {
            reg: RSI,
            src: 1,
            w: Lit(64),
        },
        Commit,
        Const {
            dst: 2,
            val: Lit(0x9008),
            w: Lit(64),
        },
        Load {
            dst: 3,
            addr: 2,
            w: Lit(64),
        },
        Const {
            dst: 4,
            val: Lit(1),
            w: Lit(64),
        },
        Return(EffectSpec::FallThrough),
    ],
);

static FAULTING_GATHER_RESTART: SemProgram = SemProgram::new(
    5,
    &[
        Transaction {
            model: TransactionModel::Progressive,
        },
        architectura_core::MicroOp::Progress {
            model: ProgressModel::CanonicalPrefix,
        },
        Const {
            dst: 0,
            val: Lit(0x9200),
            w: Lit(64),
        },
        Load {
            dst: 1,
            addr: 0,
            w: Lit(64),
        },
        WriteReg {
            reg: RAX,
            src: 1,
            w: Lit(64),
        },
        Commit,
        Const {
            dst: 2,
            val: Lit(0x9208),
            w: Lit(64),
        },
        Load {
            dst: 3,
            addr: 2,
            w: Lit(64),
        },
        Const {
            dst: 4,
            val: Lit(1),
            w: Lit(64),
        },
        Return(EffectSpec::FallThrough),
    ],
);

static FAULTING_SCATTER_RESTART: SemProgram = SemProgram::new(
    5,
    &[
        Transaction {
            model: TransactionModel::Progressive,
        },
        architectura_core::MicroOp::Progress {
            model: ProgressModel::CanonicalPrefix,
        },
        Const {
            dst: 0,
            val: Lit(0x9300),
            w: Lit(64),
        },
        Const {
            dst: 1,
            val: Lit(0x1111),
            w: Lit(64),
        },
        Store { addr: 0, src: 1 },
        Commit,
        Const {
            dst: 2,
            val: Lit(0x9308),
            w: Lit(64),
        },
        Const {
            dst: 3,
            val: Lit(0x2222),
            w: Lit(64),
        },
        Store { addr: 2, src: 3 },
        Const {
            dst: 4,
            val: Lit(1),
            w: Lit(64),
        },
        Return(EffectSpec::FallThrough),
    ],
);

static DELAY_SLOT_BRANCH: SemProgram = SemProgram::new(
    1,
    &[
        Const {
            dst: 0,
            val: Lit(1),
            w: Lit(1),
        },
        Return(EffectSpec::Branch {
            cond: 0,
            taken: TargetSpec::Direct(Lit(0x4600)),
            delay_slots: 1,
            annul: AnnulRule::None,
        }),
    ],
);

static FAULTING_DELAY_SLOT: SemProgram = SemProgram::new(
    3,
    &[
        Transaction {
            model: TransactionModel::Restartable,
        },
        Const {
            dst: 0,
            val: Lit(0x9400),
            w: Lit(64),
        },
        Load {
            dst: 1,
            addr: 0,
            w: Lit(64),
        },
        Const {
            dst: 2,
            val: Lit(1),
            w: Lit(64),
        },
        Return(EffectSpec::FallThrough),
    ],
);

/// A deobfuscation-relevant data/control shape carried by a neutral fixture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ConsumerShape {
    RedundantRegisterMutation,
    PartialRegisterChurn,
    FlagReconstruction,
    StackSlotMutation,
    OpaqueBarrier,
    ArithmeticBranchPredicate,
    IndirectTargetCalculation,
    DirectThreadedDispatch,
    IndirectThreadedDispatch,
    VmContextSaveRestore,
    VirtualStateLoadTransformStore,
    ReturnOrientedDispatch,
    JumpTableDecryptUseReencrypt,
    CodeWriteThenPayloadExecution,
    FaultingRepRestart,
    FaultingGatherRestart,
    FaultingScatterRestart,
    DelaySlotBranch,
    FaultingDelaySlotRestart,
}

/// One exact register seed required by a fixture's reference environment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegisterSeed {
    pub register: RegisterDesc,
    pub value: u64,
}

/// One little-endian, byte-addressed memory seed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemorySeed {
    pub address: u64,
    pub value: u64,
    pub bits: u16,
}

/// Source identity supplied by the consumer rather than inferred from a shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceIdentity {
    pub address: u64,
    pub exact_bytes: &'static [u8],
    pub code_epoch: u64,
}

/// One reusable checked semantic fixture.
#[derive(Clone, Copy, Debug)]
pub struct ConsumerFixture {
    pub name: &'static str,
    pub shape: ConsumerShape,
    pub program: &'static SemProgram,
    pub source: SourceIdentity,
    pub register_seeds: &'static [RegisterSeed],
    pub memory_seeds: &'static [MemorySeed],
    /// One-based memory access ordinal selected for an architectural fault.
    pub fault_access: Option<usize>,
    /// Attach executable-write/fetch evidence to this fixture's store event.
    pub executable_write: bool,
}

const RAX_DESC: RegisterDesc = regmap::gpr(regmap::RAX, 64);
const RCX_DESC: RegisterDesc = regmap::gpr(regmap::RCX, 64);
const RDX_DESC: RegisterDesc = regmap::gpr(regmap::RDX, 64);
const RSP_DESC: RegisterDesc = regmap::REG_SP;

const SEED_RAX_42: &[RegisterSeed] = &[RegisterSeed {
    register: RAX_DESC,
    value: 0x42,
}];
const SEED_RDX_TARGET_BASE: &[RegisterSeed] = &[RegisterSeed {
    register: RDX_DESC,
    value: 0x4500,
}];
const SEED_STACK: &[RegisterSeed] = &[RegisterSeed {
    register: RSP_DESC,
    value: 0xa000,
}];
const SEED_CONTEXT: &[RegisterSeed] = &[
    RegisterSeed {
        register: RAX_DESC,
        value: 0x1234,
    },
    RegisterSeed {
        register: RCX_DESC,
        value: 0x5678,
    },
];
const SEED_VIRTUAL_STATE: &[MemorySeed] = &[MemorySeed {
    address: 0x6000,
    value: 0x1234_5678_9abc_def0,
    bits: 64,
}];
const SEED_RETURN_TARGET: &[MemorySeed] = &[MemorySeed {
    address: 0xa000,
    value: 0x4700,
    bits: 64,
}];
const SEED_REP: &[MemorySeed] = &[MemorySeed {
    address: 0x9000,
    value: 0xaaaa,
    bits: 64,
}];
const SEED_GATHER: &[MemorySeed] = &[MemorySeed {
    address: 0x9200,
    value: 0xbbbb,
    bits: 64,
}];
const SEED_DELAY: &[MemorySeed] = &[MemorySeed {
    address: 0x9400,
    value: 0xcccc,
    bits: 64,
}];

const fn source(address: u64, bytes: &'static [u8], epoch: u64) -> SourceIdentity {
    SourceIdentity {
        address,
        exact_bytes: bytes,
        code_epoch: epoch,
    }
}

/// Deterministic fidelity for the exact consumer programs.
#[must_use]
pub const fn exact_fidelity() -> SemanticFidelity {
    SemanticFidelity::exact(
        ObservableFacets::REGISTERS
            .union(ObservableFacets::FLAGS)
            .union(ObservableFacets::MEMORY)
            .union(ObservableFacets::CONTROL)
            .union(ObservableFacets::FAULTS)
            .union(ObservableFacets::PROGRESS),
        DeterminismClass::Deterministic,
    )
}

/// The volatile opaque fixture's qualified fidelity declaration.
#[must_use]
pub const fn opaque_barrier_fidelity() -> SemanticFidelity {
    OPAQUE_BARRIER_SPEC.fidelity
}

/// Complete consumer-shaped corpus in stable presentation order.
#[must_use]
pub fn fixtures() -> [ConsumerFixture; 19] {
    let none_registers = &[];
    let none_memory = &[];
    [
        ConsumerFixture {
            name: "redundant-register-mutations",
            shape: ConsumerShape::RedundantRegisterMutation,
            program: &REDUNDANT_REGISTER_MUTATIONS,
            source: source(0x4000, &[0x90], 1),
            register_seeds: none_registers,
            memory_seeds: none_memory,
            fault_access: None,
            executable_write: false,
        },
        ConsumerFixture {
            name: "partial-register-churn",
            shape: ConsumerShape::PartialRegisterChurn,
            program: &PARTIAL_REGISTER_CHURN,
            source: source(0x4010, &[0x66, 0x90], 1),
            register_seeds: none_registers,
            memory_seeds: none_memory,
            fault_access: None,
            executable_write: false,
        },
        ConsumerFixture {
            name: "flag-reconstruction",
            shape: ConsumerShape::FlagReconstruction,
            program: &FLAG_RECONSTRUCTION,
            source: source(0x4020, &[0x39, 0xc0], 1),
            register_seeds: none_registers,
            memory_seeds: none_memory,
            fault_access: None,
            executable_write: false,
        },
        ConsumerFixture {
            name: "stack-slot-mutation",
            shape: ConsumerShape::StackSlotMutation,
            program: &STACK_SLOT_MUTATION,
            source: source(0x4030, &[0x50, 0x58], 1),
            register_seeds: SEED_STACK,
            memory_seeds: none_memory,
            fault_access: None,
            executable_write: false,
        },
        ConsumerFixture {
            name: "opaque-barrier",
            shape: ConsumerShape::OpaqueBarrier,
            program: &OPAQUE_BARRIER_PROGRAM,
            source: source(0x4040, &[0x0f, 0x01], 1),
            register_seeds: none_registers,
            memory_seeds: none_memory,
            fault_access: None,
            executable_write: false,
        },
        ConsumerFixture {
            name: "arithmetic-branch-predicate",
            shape: ConsumerShape::ArithmeticBranchPredicate,
            program: &ARITHMETIC_BRANCH_PREDICATE,
            source: source(0x4050, &[0x83, 0xc0, 0x07], 1),
            register_seeds: SEED_RAX_42,
            memory_seeds: none_memory,
            fault_access: None,
            executable_write: false,
        },
        ConsumerFixture {
            name: "indirect-target-calculation",
            shape: ConsumerShape::IndirectTargetCalculation,
            program: &INDIRECT_TARGET_CALCULATION,
            source: source(0x4060, &[0xff, 0xe2], 1),
            register_seeds: SEED_RDX_TARGET_BASE,
            memory_seeds: none_memory,
            fault_access: None,
            executable_write: false,
        },
        ConsumerFixture {
            name: "direct-threaded-dispatch",
            shape: ConsumerShape::DirectThreadedDispatch,
            program: &DIRECT_THREADED_DISPATCH,
            source: source(0x4070, &[0xe9, 0x00, 0x00, 0x00, 0x00], 1),
            register_seeds: none_registers,
            memory_seeds: none_memory,
            fault_access: None,
            executable_write: false,
        },
        ConsumerFixture {
            name: "indirect-threaded-dispatch",
            shape: ConsumerShape::IndirectThreadedDispatch,
            program: &INDIRECT_THREADED_DISPATCH,
            source: source(0x4080, &[0xff, 0x20], 1),
            register_seeds: none_registers,
            memory_seeds: none_memory,
            fault_access: None,
            executable_write: false,
        },
        ConsumerFixture {
            name: "vm-context-save-restore",
            shape: ConsumerShape::VmContextSaveRestore,
            program: &VM_CONTEXT_SAVE_RESTORE,
            source: source(0x4090, &[0x50, 0x51, 0x59, 0x58], 1),
            register_seeds: SEED_CONTEXT,
            memory_seeds: none_memory,
            fault_access: None,
            executable_write: false,
        },
        ConsumerFixture {
            name: "virtual-state-load-transform-store",
            shape: ConsumerShape::VirtualStateLoadTransformStore,
            program: &VIRTUAL_STATE_LOAD_TRANSFORM_STORE,
            source: source(0x40a0, &[0x48, 0x31, 0xc0], 1),
            register_seeds: none_registers,
            memory_seeds: SEED_VIRTUAL_STATE,
            fault_access: None,
            executable_write: false,
        },
        ConsumerFixture {
            name: "return-oriented-dispatch",
            shape: ConsumerShape::ReturnOrientedDispatch,
            program: &RETURN_ORIENTED_DISPATCH,
            source: source(0x40b0, &[0xc3], 1),
            register_seeds: SEED_STACK,
            memory_seeds: SEED_RETURN_TARGET,
            fault_access: None,
            executable_write: false,
        },
        ConsumerFixture {
            name: "jump-table-decrypt-use-reencrypt",
            shape: ConsumerShape::JumpTableDecryptUseReencrypt,
            program: &JUMP_TABLE_DECRYPT_REENCRYPT,
            source: source(0x40c0, &[0x48, 0x31, 0xd2, 0xff, 0xe2], 1),
            register_seeds: none_registers,
            memory_seeds: none_memory,
            fault_access: None,
            executable_write: false,
        },
        ConsumerFixture {
            name: "code-write-then-payload-execution",
            shape: ConsumerShape::CodeWriteThenPayloadExecution,
            program: &CODE_WRITE_THEN_EXECUTE,
            source: source(0x40d0, &[0x48, 0x89, 0x02, 0xff, 0xe2], 7),
            register_seeds: none_registers,
            memory_seeds: none_memory,
            fault_access: None,
            executable_write: true,
        },
        ConsumerFixture {
            name: "faulting-rep-restart",
            shape: ConsumerShape::FaultingRepRestart,
            program: &FAULTING_REP_RESTART,
            source: source(0x40e0, &[0xf3, 0xa4], 1),
            register_seeds: none_registers,
            memory_seeds: SEED_REP,
            fault_access: Some(2),
            executable_write: false,
        },
        ConsumerFixture {
            name: "faulting-gather-restart",
            shape: ConsumerShape::FaultingGatherRestart,
            program: &FAULTING_GATHER_RESTART,
            source: source(0x40f0, &[0x62, 0xf2, 0x7d, 0x49, 0x90], 1),
            register_seeds: none_registers,
            memory_seeds: SEED_GATHER,
            fault_access: Some(2),
            executable_write: false,
        },
        ConsumerFixture {
            name: "faulting-scatter-restart",
            shape: ConsumerShape::FaultingScatterRestart,
            program: &FAULTING_SCATTER_RESTART,
            source: source(0x4100, &[0x62, 0xf2, 0x7d, 0x49, 0xa0], 1),
            register_seeds: none_registers,
            memory_seeds: none_memory,
            fault_access: Some(2),
            executable_write: false,
        },
        ConsumerFixture {
            name: "delay-slot-branch",
            shape: ConsumerShape::DelaySlotBranch,
            program: &DELAY_SLOT_BRANCH,
            source: source(0x4110, &[0x10, 0x00, 0x00, 0x01], 1),
            register_seeds: none_registers,
            memory_seeds: none_memory,
            fault_access: None,
            executable_write: false,
        },
        ConsumerFixture {
            name: "faulting-delay-slot",
            shape: ConsumerShape::FaultingDelaySlotRestart,
            program: &FAULTING_DELAY_SLOT,
            source: source(0x4114, &[0x8c, 0x22, 0x00, 0x00], 1),
            register_seeds: none_registers,
            memory_seeds: SEED_DELAY,
            fault_access: Some(1),
            executable_write: false,
        },
    ]
}

/// One source occurrence used to prove that decoding provenance does not key
/// solely on a virtual address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OccurrenceFixture {
    pub name: &'static str,
    pub address: u64,
    pub exact_bytes: &'static [u8],
    pub observed_bytes: &'static [u8],
    pub code_epoch: u64,
    pub occurrence: u64,
}

/// Two overlapping x86 decode starts over one observed byte window.
pub const OVERLAPPING_X86_OCCURRENCES: [OccurrenceFixture; 2] = [
    OccurrenceFixture {
        name: "overlap-head",
        address: 0x5000,
        exact_bytes: &[0xeb, 0x01],
        observed_bytes: &[0xeb, 0x01, 0x90],
        code_epoch: 3,
        occurrence: 1,
    },
    OccurrenceFixture {
        name: "overlap-tail",
        address: 0x5001,
        exact_bytes: &[0x01, 0x90],
        observed_bytes: &[0xeb, 0x01, 0x90],
        code_epoch: 3,
        occurrence: 2,
    },
];

/// The same virtual PC observed under two distinct code epochs and byte images.
pub const SAME_PC_CODE_EPOCHS: [OccurrenceFixture; 2] = [
    OccurrenceFixture {
        name: "epoch-before",
        address: 0x5100,
        exact_bytes: &[0x90],
        observed_bytes: &[0x90],
        code_epoch: 10,
        occurrence: 3,
    },
    OccurrenceFixture {
        name: "epoch-after",
        address: 0x5100,
        exact_bytes: &[0xc3],
        observed_bytes: &[0xc3],
        code_epoch: 11,
        occurrence: 4,
    },
];

/// Cross-fragment relation for a branch and its faulting delay-slot member.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConsumerSequence {
    pub name: &'static str,
    pub members: &'static [&'static str],
    pub shared_transaction_region: bool,
}

pub const FAULTING_DELAY_SLOT_SEQUENCE: ConsumerSequence = ConsumerSequence {
    name: "faulting-delay-slot-restart",
    members: &["delay-slot-branch", "faulting-delay-slot"],
    shared_transaction_region: true,
};

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::CORE_LIMITS;

    #[test]
    fn consumer_fixture_names_shapes_and_programs_are_complete() {
        let fixtures = fixtures();
        let names: BTreeSet<_> = fixtures.iter().map(|fixture| fixture.name).collect();
        let shapes: BTreeSet<_> = fixtures.iter().map(|fixture| fixture.shape).collect();
        assert_eq!(names.len(), fixtures.len());
        assert_eq!(shapes.len(), fixtures.len());
        for fixture in fixtures {
            fixture
                .program
                .verify_with_limits(&CORE_LIMITS)
                .unwrap_or_else(|error| panic!("{}: {error}", fixture.name));
            assert!(!fixture.source.exact_bytes.is_empty());
            assert!(fixture
                .memory_seeds
                .iter()
                .all(|seed| seed.bits > 0 && seed.bits <= 64 && seed.bits % 8 == 0));
        }
        assert_eq!(FAULTING_DELAY_SLOT_SEQUENCE.members.len(), 2);
    }
}
