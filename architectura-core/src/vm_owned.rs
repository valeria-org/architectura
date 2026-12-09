//! The owned, **deserializable** mirror of a [`crate::vm::SemProgram`] — the RON/JSON load
//! path for micro-op programs, completing the "one file = one ISA" story.
//!
//! The `const`-authored [`crate::vm::SemProgram`] uses `&'static` slices and `&'static
//! ImmExpr` recursion (so programs cost nothing to embed and the interpreter
//! borrows them for free). Those borrows can't `Deserialize` — an owned form must
//! hold `Vec`/`Box`/`String`. This module is that owned tree. [`ExecutableProgram`]
//! keeps it behind [`Arc`], validates it before construction, and
//! projects short-lived borrowed views into a safe arena for the same verifier
//! and interpreter. No allocation is promoted to `'static` or leaked.
//!
//! Only the types that embed `&'static` need a mirror ([`OwnedImmExpr`],
//! [`OwnedTargetSpec`], [`OwnedEffectSpec`], [`OwnedMicroOp`], [`OwnedProgram`]);
//! `RegRef`/`CondSrc`/`BuildPred`/`RoundSrc` and every leaf enum are `Copy` and
//! deserialize directly, so they are reused unchanged. Field and variant names
//! match the [`Serialize`] output exactly, so a program
//! serialized from `const` data round-trips losslessly.

use bumpalo::Bump;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use crate::choice::{
    ChoiceAlternativeRef, ChoiceDomainRef, ChoiceKey, ChoiceKind, ChoiceRequestRef, ChoiceScope,
    ChoiceTemplateRef,
};
use crate::control::{AnnulRule, LinkTiming, ModeSwitch};
use crate::fault::{FaultClass, FaultKindRef, FaultTrigger};
use crate::flags::{ArithKind, Flag};
use crate::opaque::{OpaqueIntrinsicSpec, OpaqueIntrinsicTemplateRef};
use crate::ops::{AtomicOp, BinOp, CmpOp, FpCmp, FpOp, FpUnOp, ReduceKind, UnOp};
use crate::register::RegisterId;
use crate::vm::MemoryContractSpec;
use crate::vm::{
    collect_instruction_execution_choices, run_borrowed_verified,
    run_borrowed_verified_with_prefix, AtomicEventSpec, BuildPred,
    CompareExchangeFailureOrderingSource, CondSrc, ControlCaseSpecRef, EffectSpecRef, FenceSpec,
    ImmExprRef, MicroOpRef, RegRef, RoundSrc, RuntimeHooks, SemProgramRef, Slot, TargetSpecRef,
    TrapPayloadSpec, VmControlEffect,
};

type ProgramMap = HashMap<usize, Arc<OwnedProgram>>;

fn project_expr(arena: &Bump, expression: OwnedImmExpr) -> &ImmExprRef<'_> {
    arena.alloc(expression.project(arena))
}

fn project_ops<'a>(
    arena: &'a Bump,
    ops: Vec<OwnedMicroOp>,
    programs: &mut ProgramMap,
) -> &'a [MicroOpRef<'a>] {
    arena.alloc_slice_fill_iter(
        ops.into_iter()
            .map(|operation| operation.project(arena, programs)),
    )
}

/// Project owned ops into process-lifetime storage, for data such as a
/// package-loaded write hook that the engine borrows for `'static`. The ops
/// must not reference subprograms.
pub(crate) fn project_static_ops(ops: Vec<OwnedMicroOp>) -> &'static [MicroOpRef<'static>] {
    let arena: &'static Bump = Box::leak(Box::new(Bump::new()));
    project_ops(arena, ops, &mut ProgramMap::new())
}

fn project_slots(arena: &Bump, values: Vec<Slot>) -> &[Slot] {
    arena.alloc_slice_fill_iter(values)
}

fn project_regs(arena: &Bump, values: Vec<RegisterId>) -> &[RegisterId] {
    arena.alloc_slice_fill_iter(values)
}

fn project_bytes(arena: &Bump, values: Vec<u8>) -> &[u8] {
    arena.alloc_slice_fill_iter(values)
}

fn project_u64s(arena: &Bump, values: Vec<u64>) -> &[u64] {
    arena.alloc_slice_fill_iter(values)
}

fn project_cases(arena: &Bump, values: OwnedSwitchCases) -> &[ControlCaseSpecRef<'_>] {
    arena.alloc_slice_fill_iter(values.0.into_iter().map(|case| {
        let limbs = arena.alloc_slice_copy(case.value.limbs());
        ControlCaseSpecRef::limbs(case.value.bits(), limbs, case.target.project(arena))
    }))
}

/// Owned mirror of [`crate::fault::FaultKind`] — needed because its `name` is a `&'static str`,
/// which can't `Deserialize` for an arbitrary lifetime.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OwnedFaultKind {
    pub name: String,
    pub trigger: FaultTrigger,
    pub class: FaultClass,
}

/// Owned mirror of a statically borrowed [`crate::choice::ChoiceDomain`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum OwnedChoiceDomain {
    Any,
    Masked {
        known_zero: Vec<u64>,
        known_one: Vec<u64>,
    },
    UnsignedRange {
        min: Vec<u64>,
        max: Vec<u64>,
    },
    Finite(Vec<OwnedChoiceAlternative>),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OwnedChoiceAlternative {
    pub limbs: Vec<u64>,
}

impl OwnedChoiceDomain {
    fn project(self, arena: &Bump) -> ChoiceDomainRef<'_> {
        match self {
            Self::Any => ChoiceDomainRef::Any,
            Self::Masked {
                known_zero,
                known_one,
            } => ChoiceDomainRef::Masked {
                known_zero: project_u64s(arena, known_zero),
                known_one: project_u64s(arena, known_one),
            },
            Self::UnsignedRange { min, max } => ChoiceDomainRef::UnsignedRange {
                min: project_u64s(arena, min),
                max: project_u64s(arena, max),
            },
            Self::Finite(values) => ChoiceDomainRef::Finite(
                arena.alloc_slice_fill_iter(
                    values
                        .into_iter()
                        .map(|value| ChoiceAlternativeRef::new(project_u64s(arena, value.limbs))),
                ),
            ),
        }
    }
}

/// Owned mirror of [`crate::choice::ChoiceTemplate`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OwnedChoiceTemplate {
    pub kind: ChoiceKind,
    pub scope: ChoiceScope,
    pub correlation: Option<ChoiceKey>,
    pub domain: OwnedChoiceDomain,
}

impl OwnedChoiceTemplate {
    fn project(self, arena: &Bump) -> ChoiceTemplateRef<'_> {
        ChoiceTemplateRef::new(
            self.kind,
            self.scope,
            self.correlation,
            self.domain.project(arena),
        )
    }
}

impl OwnedFaultKind {
    fn project(self, arena: &Bump) -> FaultKindRef<'_> {
        FaultKindRef::new(arena.alloc_str(&self.name), self.trigger, self.class)
    }
}

/// Owned mirror of [`crate::vm::ImmExpr`] (recursion via `Box`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum OwnedImmExpr {
    Lit(i64),
    DstWidth,
    DstWidthX2,
    HalfDst,
    OperandWidth(u8),
    ImmOfOperand(u8),
    SystemRegisterSelectorOfOperand(u8),
    OperandRegNum(u8),
    ElemBits,
    LaneCount,
    OperandLane(u8),
    OperandLaneBits(u8),
    OperandShift(u8),
    MemScale(u8),
    MemDisp(u8),
    MemIndexWidth(u8),
    Lane,
    InsnAddr,
    NextAddr,
    EntryNarrowBits,
    StackWidth,
    AddrWidth,
    AddressSize,
    Add(Box<OwnedImmExpr>, Box<OwnedImmExpr>),
    Sub(Box<OwnedImmExpr>, Box<OwnedImmExpr>),
    Mul(Box<OwnedImmExpr>, Box<OwnedImmExpr>),
    Shl(Box<OwnedImmExpr>, Box<OwnedImmExpr>),
    Shr(Box<OwnedImmExpr>, Box<OwnedImmExpr>),
    And(Box<OwnedImmExpr>, Box<OwnedImmExpr>),
    Xor(Box<OwnedImmExpr>, Box<OwnedImmExpr>),
    Div(Box<OwnedImmExpr>, Box<OwnedImmExpr>),
    Mask(Box<OwnedImmExpr>),
    EmbeddedRounding,
    OperandRegisterShiftAmount(u8),
    OperandRegisterExtendAmount(u8),
    InsnWord,
    GuestAddrWidth,
    X86FpuOpcode,
    MemSegment(u8),
    OuterLane(u8),
    OperandVectorWidth(u8),
}

impl OwnedImmExpr {
    fn project(self, arena: &Bump) -> ImmExprRef<'_> {
        match self {
            OwnedImmExpr::Lit(n) => ImmExprRef::Lit(n),
            OwnedImmExpr::DstWidth => ImmExprRef::DstWidth,
            OwnedImmExpr::DstWidthX2 => ImmExprRef::DstWidthX2,
            OwnedImmExpr::HalfDst => ImmExprRef::HalfDst,
            OwnedImmExpr::OperandWidth(i) => ImmExprRef::OperandWidth(i),
            OwnedImmExpr::ImmOfOperand(i) => ImmExprRef::ImmOfOperand(i),
            OwnedImmExpr::SystemRegisterSelectorOfOperand(i) => {
                ImmExprRef::SystemRegisterSelectorOfOperand(i)
            }
            OwnedImmExpr::OperandRegNum(i) => ImmExprRef::OperandRegNum(i),
            OwnedImmExpr::ElemBits => ImmExprRef::ElemBits,
            OwnedImmExpr::LaneCount => ImmExprRef::LaneCount,
            OwnedImmExpr::OperandLane(i) => ImmExprRef::OperandLane(i),
            OwnedImmExpr::OperandLaneBits(i) => ImmExprRef::OperandLaneBits(i),
            OwnedImmExpr::OperandShift(i) => ImmExprRef::OperandShift(i),
            OwnedImmExpr::MemScale(i) => ImmExprRef::MemScale(i),
            OwnedImmExpr::MemDisp(i) => ImmExprRef::MemDisp(i),
            OwnedImmExpr::MemIndexWidth(i) => ImmExprRef::MemIndexWidth(i),
            OwnedImmExpr::Lane => ImmExprRef::Lane,
            OwnedImmExpr::InsnAddr => ImmExprRef::InsnAddr,
            OwnedImmExpr::NextAddr => ImmExprRef::NextAddr,
            OwnedImmExpr::EntryNarrowBits => ImmExprRef::EntryNarrowBits,
            OwnedImmExpr::StackWidth => ImmExprRef::StackWidth,
            OwnedImmExpr::AddrWidth => ImmExprRef::AddrWidth,
            OwnedImmExpr::AddressSize => ImmExprRef::AddressSize,
            OwnedImmExpr::EmbeddedRounding => ImmExprRef::EmbeddedRounding,
            OwnedImmExpr::OperandRegisterShiftAmount(i) => {
                ImmExprRef::OperandRegisterShiftAmount(i)
            }
            OwnedImmExpr::OperandRegisterExtendAmount(i) => {
                ImmExprRef::OperandRegisterExtendAmount(i)
            }
            OwnedImmExpr::InsnWord => ImmExprRef::InsnWord,
            OwnedImmExpr::GuestAddrWidth => ImmExprRef::GuestAddrWidth,
            OwnedImmExpr::X86FpuOpcode => ImmExprRef::X86FpuOpcode,
            OwnedImmExpr::MemSegment(i) => ImmExprRef::MemSegment(i),
            OwnedImmExpr::OuterLane(depth) => ImmExprRef::OuterLane(depth),
            OwnedImmExpr::OperandVectorWidth(i) => ImmExprRef::OperandVectorWidth(i),
            OwnedImmExpr::Add(a, b) => {
                ImmExprRef::Add(project_expr(arena, *a), project_expr(arena, *b))
            }
            OwnedImmExpr::Sub(a, b) => {
                ImmExprRef::Sub(project_expr(arena, *a), project_expr(arena, *b))
            }
            OwnedImmExpr::Mul(a, b) => {
                ImmExprRef::Mul(project_expr(arena, *a), project_expr(arena, *b))
            }
            OwnedImmExpr::Shl(a, b) => {
                ImmExprRef::Shl(project_expr(arena, *a), project_expr(arena, *b))
            }
            OwnedImmExpr::Shr(a, b) => {
                ImmExprRef::Shr(project_expr(arena, *a), project_expr(arena, *b))
            }
            OwnedImmExpr::And(a, b) => {
                ImmExprRef::And(project_expr(arena, *a), project_expr(arena, *b))
            }
            OwnedImmExpr::Xor(a, b) => {
                ImmExprRef::Xor(project_expr(arena, *a), project_expr(arena, *b))
            }
            OwnedImmExpr::Div(a, b) => {
                ImmExprRef::Div(project_expr(arena, *a), project_expr(arena, *b))
            }
            OwnedImmExpr::Mask(a) => ImmExprRef::Mask(project_expr(arena, *a)),
        }
    }
}

/// Owned mirror of [`crate::vm::TargetSpec`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum OwnedTargetSpec {
    Direct(OwnedImmExpr),
    Indirect(Slot),
    DirectMode(OwnedImmExpr, ModeSwitch),
    IndirectMode(Slot, ModeSwitch),
}

/// Owned exact-width switch case. `ControlCaseConstant` performs bounded,
/// canonical limb deserialization before this record is admitted.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OwnedControlCaseSpec {
    pub value: crate::ControlCaseConstant,
    pub target: OwnedImmExpr,
}

/// Bounded owned sequence matching the borrowed switch-case wire shape.
#[derive(Clone, Debug, Default, Serialize)]
#[serde(transparent)]
pub struct OwnedSwitchCases(Vec<OwnedControlCaseSpec>);

impl OwnedSwitchCases {
    pub fn try_new(
        cases: Vec<OwnedControlCaseSpec>,
        limits: &crate::ResourceLimits,
    ) -> Result<Self, crate::LimitExceeded> {
        limits.check(
            crate::ResourceKind::PermutationElements,
            u64::try_from(cases.len()).unwrap_or(u64::MAX),
        )?;
        Ok(Self(cases))
    }

    pub fn as_slice(&self) -> &[OwnedControlCaseSpec] {
        &self.0
    }
}

impl<'de> Deserialize<'de> for OwnedSwitchCases {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct CasesVisitor;

        impl<'de> serde::de::Visitor<'de> for CasesVisitor {
            type Value = OwnedSwitchCases;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a bounded sequence of exact-width switch cases")
            }

            fn visit_seq<A>(self, mut sequence: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                let limit = crate::ResourceLimits::STANDARD.permutation_elements;
                let mut cases = Vec::new();
                while let Some(case) = sequence.next_element()? {
                    let actual = u64::try_from(cases.len())
                        .unwrap_or(u64::MAX)
                        .saturating_add(1);
                    if actual > limit {
                        return Err(serde::de::Error::custom(crate::LimitExceeded::new(
                            crate::ResourceKind::PermutationElements,
                            limit,
                            actual,
                        )));
                    }
                    cases.push(case);
                }
                Ok(OwnedSwitchCases(cases))
            }
        }

        deserializer.deserialize_seq(CasesVisitor)
    }
}

impl OwnedTargetSpec {
    fn project(self, arena: &Bump) -> TargetSpecRef<'_> {
        match self {
            OwnedTargetSpec::Direct(e) => TargetSpecRef::Direct(e.project(arena)),
            OwnedTargetSpec::Indirect(s) => TargetSpecRef::Indirect(s),
            OwnedTargetSpec::DirectMode(e, m) => TargetSpecRef::DirectMode(e.project(arena), m),
            OwnedTargetSpec::IndirectMode(s, m) => TargetSpecRef::IndirectMode(s, m),
        }
    }
}

/// Owned mirror of [`crate::vm::EffectSpec`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum OwnedEffectSpec {
    FallThrough,
    Trap {
        kind: OwnedFaultKind,
        payload: TrapPayloadSpec,
    },
    ConditionalTrap {
        cond: Slot,
        kind: OwnedFaultKind,
        payload: TrapPayloadSpec,
    },
    Jump(OwnedTargetSpec),
    Branch {
        cond: Slot,
        taken: OwnedTargetSpec,
        delay_slots: u8,
        annul: AnnulRule,
    },
    Call {
        target: OwnedTargetSpec,
        link: Slot,
        timing: LinkTiming,
    },
    Ret(Option<Slot>),
    RetMode(Slot, ModeSwitch),
    Rep {
        cond: Slot,
        body: Arc<OwnedProgram>,
        latch: Arc<OwnedProgram>,
    },
    LoopLatch {
        cond: Slot,
    },
    Switch {
        value: Slot,
        cases: OwnedSwitchCases,
        default: OwnedImmExpr,
    },
    Stop(crate::ControlStopReason),
    CallNextInstruction {
        target: OwnedTargetSpec,
        timing: LinkTiming,
    },
}

impl OwnedEffectSpec {
    fn project<'a>(self, arena: &'a Bump, programs: &mut ProgramMap) -> EffectSpecRef<'a> {
        match self {
            OwnedEffectSpec::FallThrough => EffectSpecRef::FallThrough,
            OwnedEffectSpec::Trap { kind, payload } => EffectSpecRef::Trap {
                kind: kind.project(arena),
                payload,
            },
            OwnedEffectSpec::ConditionalTrap {
                cond,
                kind,
                payload,
            } => EffectSpecRef::ConditionalTrap {
                cond,
                kind: kind.project(arena),
                payload,
            },
            OwnedEffectSpec::Jump(t) => EffectSpecRef::Jump(t.project(arena)),
            OwnedEffectSpec::Branch {
                cond,
                taken,
                delay_slots,
                annul,
            } => EffectSpecRef::Branch {
                cond,
                taken: taken.project(arena),
                delay_slots,
                annul,
            },
            OwnedEffectSpec::Call {
                target,
                link,
                timing,
            } => EffectSpecRef::Call {
                target: target.project(arena),
                link,
                timing,
            },
            OwnedEffectSpec::Ret(o) => EffectSpecRef::Ret(o),
            OwnedEffectSpec::RetMode(s, m) => EffectSpecRef::RetMode(s, m),
            OwnedEffectSpec::Rep { cond, body, latch } => EffectSpecRef::Rep {
                cond,
                body: body.project(arena, programs),
                latch: latch.project(arena, programs),
            },
            OwnedEffectSpec::LoopLatch { cond } => EffectSpecRef::LoopLatch { cond },
            OwnedEffectSpec::Stop(reason) => EffectSpecRef::Stop(reason),
            OwnedEffectSpec::CallNextInstruction { target, timing } => {
                EffectSpecRef::CallNextInstruction {
                    target: target.project(arena),
                    timing,
                }
            }
            OwnedEffectSpec::Switch {
                value,
                cases,
                default,
            } => EffectSpecRef::Switch {
                value,
                cases: project_cases(arena, cases),
                default: default.project(arena),
            },
        }
    }
}

/// Owned mirror of [`crate::vm::MicroOp`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum OwnedMicroOp {
    ReadOp {
        dst: Slot,
        op: u8,
        w: OwnedImmExpr,
    },
    WriteOp {
        op: u8,
        src: Slot,
    },
    WriteMasked {
        op: u8,
        src: Slot,
        elem_bits: OwnedImmExpr,
        lanes: OwnedImmExpr,
    },
    ReadWriteMask {
        dst: Slot,
        w: OwnedImmExpr,
    },
    WriteWriteMask {
        src: Slot,
        w: OwnedImmExpr,
    },
    MemBase {
        dst: Slot,
        op: u8,
    },
    MemIndex {
        dst: Slot,
        op: u8,
    },
    EffAddr {
        dst: Slot,
        op: u8,
    },
    EffOffset {
        dst: Slot,
        op: u8,
    },
    ApplyWriteback {
        op: u8,
    },
    ApplyWritebackCond {
        op: u8,
        cond: Slot,
    },
    Const {
        dst: Slot,
        val: OwnedImmExpr,
        w: OwnedImmExpr,
    },
    Choice {
        dst: Slot,
        w: OwnedImmExpr,
        request: OwnedChoiceTemplate,
    },
    ReadReg {
        dst: Slot,
        reg: RegRef,
        w: OwnedImmExpr,
    },
    WriteReg {
        reg: RegRef,
        src: Slot,
        w: OwnedImmExpr,
    },
    WriteRegCond {
        reg: RegRef,
        src: Slot,
        cond: Slot,
        w: OwnedImmExpr,
    },
    ReadRegComputed {
        dst: Slot,
        base: crate::RegisterId,
        offset: OwnedImmExpr,
        count: u16,
        w: OwnedImmExpr,
    },
    WriteRegComputed {
        base: crate::RegisterId,
        offset: OwnedImmExpr,
        count: u16,
        src: Slot,
        w: OwnedImmExpr,
    },
    WriteRegCondComputed {
        base: crate::RegisterId,
        offset: OwnedImmExpr,
        count: u16,
        src: Slot,
        cond: Slot,
        w: OwnedImmExpr,
    },
    ReadFlag {
        dst: Slot,
        flag: Flag,
    },
    WriteFlag {
        flag: Flag,
        src: Slot,
    },
    BinOp {
        dst: Slot,
        op: BinOp,
        a: Slot,
        b: Slot,
        w: OwnedImmExpr,
    },
    UnOp {
        dst: Slot,
        op: UnOp,
        a: Slot,
        w: OwnedImmExpr,
    },
    Cmp {
        dst: Slot,
        op: CmpOp,
        a: Slot,
        b: Slot,
    },
    Zext {
        dst: Slot,
        a: Slot,
        w: OwnedImmExpr,
    },
    Sext {
        dst: Slot,
        a: Slot,
        w: OwnedImmExpr,
    },
    Trunc {
        dst: Slot,
        a: Slot,
        w: OwnedImmExpr,
    },
    Snapshot {
        dst: Slot,
        a: Slot,
        w: OwnedImmExpr,
    },
    Load {
        dst: Slot,
        addr: Slot,
        w: OwnedImmExpr,
    },
    LoadCond {
        dst: Slot,
        addr: Slot,
        cond: Slot,
        w: OwnedImmExpr,
    },
    LoadTry {
        dst: Slot,
        fault: Slot,
        addr: Slot,
        cond: Slot,
        w: OwnedImmExpr,
    },
    LoadContract {
        dst: Slot,
        addr: Slot,
        w: OwnedImmExpr,
        contract: MemoryContractSpec,
    },
    StoreContract {
        addr: Slot,
        src: Slot,
        contract: MemoryContractSpec,
    },
    LoadContractCond {
        dst: Slot,
        addr: Slot,
        cond: Slot,
        w: OwnedImmExpr,
        contract: MemoryContractSpec,
    },
    StoreContractCond {
        addr: Slot,
        src: Slot,
        cond: Slot,
        contract: MemoryContractSpec,
    },
    Store {
        addr: Slot,
        src: Slot,
    },
    StoreCond {
        addr: Slot,
        src: Slot,
        cond: Slot,
    },
    ProbeWrite {
        addr: Slot,
        cond: Option<Slot>,
        w: OwnedImmExpr,
    },
    Select {
        dst: Slot,
        cond: Slot,
        a: Slot,
        b: Slot,
    },
    FpBinOp {
        dst: Slot,
        op: FpOp,
        a: Slot,
        b: Slot,
        w: OwnedImmExpr,
    },
    FpFma {
        dst: Slot,
        a: Slot,
        b: Slot,
        c: Slot,
        w: OwnedImmExpr,
    },
    FpFmaEx {
        dst: Slot,
        status: Option<Slot>,
        a: Slot,
        b: Slot,
        c: Slot,
        w: OwnedImmExpr,
        round: RoundSrc,
    },
    FpBinOpEx {
        dst: Slot,
        status: Option<Slot>,
        op: FpOp,
        a: Slot,
        b: Slot,
        w: OwnedImmExpr,
        round: RoundSrc,
    },
    AtomicRmw {
        dst: Slot,
        op: AtomicOp,
        addr: Slot,
        val: Slot,
        w: OwnedImmExpr,
        event: AtomicEventSpec,
    },
    LoadExcl {
        dst: Slot,
        addr: Slot,
        w: OwnedImmExpr,
        event: AtomicEventSpec,
    },
    StoreExcl {
        dst: Slot,
        addr: Slot,
        src: Slot,
        w: OwnedImmExpr,
        event: AtomicEventSpec,
    },
    StoreExclCond {
        dst: Slot,
        addr: Slot,
        src: Slot,
        cond: Slot,
        w: OwnedImmExpr,
        event: AtomicEventSpec,
    },
    AtomicCmpxchg {
        old: Slot,
        ok: Slot,
        addr: Slot,
        expected: Slot,
        desired: Slot,
        w: OwnedImmExpr,
        event: AtomicEventSpec,
        failure_ordering: CompareExchangeFailureOrderingSource,
        #[serde(default, skip_serializing_if = "core::ops::Not::not")]
        writeback_on_failure: bool,
    },
    Fence {
        request: FenceSpec,
    },
    ClearReservation {
        reservation: crate::ReservationId,
    },
    Transaction {
        model: crate::TransactionModel,
    },
    Progress {
        model: crate::ProgressModel,
    },
    Commit,
    FpUnary {
        dst: Slot,
        op: FpUnOp,
        a: Slot,
        w: OwnedImmExpr,
    },
    FpUnaryEx {
        dst: Slot,
        status: Option<Slot>,
        op: FpUnOp,
        a: Slot,
        w: OwnedImmExpr,
        round: RoundSrc,
    },
    FpConvert {
        dst: Slot,
        status: Option<Slot>,
        a: Slot,
        from: OwnedImmExpr,
        to: OwnedImmExpr,
    },
    FpConvertEx {
        dst: Slot,
        status: Option<Slot>,
        a: Slot,
        from: OwnedImmExpr,
        to: OwnedImmExpr,
        round: RoundSrc,
    },
    FpToIntEx {
        dst: Slot,
        status: Option<Slot>,
        a: Slot,
        to: OwnedImmExpr,
        signed: bool,
        round: RoundSrc,
    },
    FpToInt {
        dst: Slot,
        a: Slot,
        to: OwnedImmExpr,
        signed: bool,
    },
    IntToFp {
        dst: Slot,
        a: Slot,
        to: OwnedImmExpr,
        signed: bool,
    },
    IntToFpEx {
        dst: Slot,
        status: Option<Slot>,
        a: Slot,
        to: OwnedImmExpr,
        signed: bool,
        round: RoundSrc,
    },
    FpCompare {
        dst: Slot,
        status: Option<Slot>,
        pred: FpCmp,
        a: Slot,
        b: Slot,
        w: OwnedImmExpr,
    },
    VExtract {
        dst: Slot,
        vec: Slot,
        lane: OwnedImmExpr,
        elem_bits: OwnedImmExpr,
    },
    VInsert {
        dst: Slot,
        vec: Slot,
        elem: Slot,
        lane: OwnedImmExpr,
    },
    VBroadcast {
        dst: Slot,
        scalar: Slot,
        elem_bits: OwnedImmExpr,
        lanes: OwnedImmExpr,
    },
    VShuffle {
        dst: Slot,
        a: Slot,
        b: Slot,
        mask: Vec<u8>,
    },
    Lut {
        dst: Slot,
        idx: Slot,
        table: Vec<u8>,
        elem_bits: OwnedImmExpr,
    },
    VecBinOp {
        dst: Slot,
        op: BinOp,
        a: Slot,
        b: Slot,
        elem_bits: OwnedImmExpr,
        lanes: OwnedImmExpr,
    },
    VecUnOp {
        dst: Slot,
        op: UnOp,
        a: Slot,
        elem_bits: OwnedImmExpr,
        lanes: OwnedImmExpr,
    },
    VecCompare {
        dst: Slot,
        pred: CmpOp,
        a: Slot,
        b: Slot,
        elem_bits: OwnedImmExpr,
        lanes: OwnedImmExpr,
    },
    VecReduce {
        dst: Slot,
        kind: ReduceKind,
        a: Slot,
        elem_bits: OwnedImmExpr,
        lanes: OwnedImmExpr,
    },
    VecShiftVar {
        dst: Slot,
        a: Slot,
        count: Slot,
        signed: bool,
        elem_bits: OwnedImmExpr,
        lanes: OwnedImmExpr,
    },
    VecFpBinOp {
        dst: Slot,
        op: FpOp,
        a: Slot,
        b: Slot,
        elem_bits: OwnedImmExpr,
        lanes: OwnedImmExpr,
    },
    VecFpUnary {
        dst: Slot,
        op: FpUnOp,
        a: Slot,
        elem_bits: OwnedImmExpr,
        lanes: OwnedImmExpr,
    },
    VecIntToFp {
        dst: Slot,
        a: Slot,
        elem_bits: OwnedImmExpr,
        lanes: OwnedImmExpr,
        signed: bool,
    },
    VecFpToInt {
        dst: Slot,
        a: Slot,
        elem_bits: OwnedImmExpr,
        lanes: OwnedImmExpr,
        signed: bool,
    },
    VecFpCompare {
        dst: Slot,
        status: Option<Slot>,
        pred: FpCmp,
        a: Slot,
        b: Slot,
        elem_bits: OwnedImmExpr,
        lanes: OwnedImmExpr,
    },
    VecFpFma {
        dst: Slot,
        a: Slot,
        b: Slot,
        c: Slot,
        elem_bits: OwnedImmExpr,
        lanes: OwnedImmExpr,
    },
    StructuredLoad {
        list: u8,
        mem: u8,
        interleave: bool,
        replicate: bool,
    },
    StructuredStore {
        list: u8,
        mem: u8,
        interleave: bool,
    },
    VectorTableLookup {
        dst: u8,
        table: u8,
        indices: u8,
        preserve_out_of_range: bool,
    },
    EmitFlags {
        kind: ArithKind,
        result: Slot,
        a: Slot,
        b: Slot,
        w: OwnedImmExpr,
    },
    EvalCond {
        dst: Slot,
        cond: CondSrc,
    },
    BinOpEntry {
        dst: Slot,
        a: Slot,
        b: Slot,
        w: OwnedImmExpr,
    },
    VecBinOpEntry {
        dst: Slot,
        a: Slot,
        b: Slot,
        elem_bits: OwnedImmExpr,
        lanes: OwnedImmExpr,
    },
    VecUnOpEntry {
        dst: Slot,
        a: Slot,
        elem_bits: OwnedImmExpr,
        lanes: OwnedImmExpr,
    },
    UnOpEntry {
        dst: Slot,
        a: Slot,
        w: OwnedImmExpr,
    },
    ExtendEntry {
        dst: Slot,
        a: Slot,
        w: OwnedImmExpr,
    },
    EmitFlagsEntry {
        result: Slot,
        a: Slot,
        b: Slot,
        w: OwnedImmExpr,
    },
    Intrinsic {
        dsts: Vec<Slot>,
        name: String,
        args: Vec<Slot>,
        w: OwnedImmExpr,
        clobbers: Vec<RegisterId>,
        volatile: bool,
    },
    OpaqueIntrinsic {
        dsts: Vec<Slot>,
        args: Vec<Slot>,
        w: OwnedImmExpr,
        descriptor: OpaqueIntrinsicSpec,
    },
    TrapIf {
        cond: Slot,
        kind: OwnedFaultKind,
    },
    Fault {
        kind: OwnedFaultKind,
    },
    StaticIf {
        pred: BuildPred,
        then: Vec<OwnedMicroOp>,
        els: Vec<OwnedMicroOp>,
    },
    Unroll {
        count: OwnedImmExpr,
        body: Vec<OwnedMicroOp>,
    },
    VLoop {
        count: Slot,
        count_bits: u16,
        max: OwnedImmExpr,
        active: Slot,
        body: Vec<OwnedMicroOp>,
    },
    TrapIfCode {
        cond: Slot,
        kind: OwnedFaultKind,
        code: Slot,
    },
    Require {
        cond: Slot,
        reason: String,
    },
    SegmentAddress {
        dst: Slot,
        segment: crate::Segment,
        offset: Slot,
        data: OwnedImmExpr,
        access: crate::SegmentAccess,
        stack: bool,
        guard: Option<Slot>,
        code: Option<Slot>,
        w: OwnedImmExpr,
    },
    LoadLinear {
        dst: Slot,
        addr: Slot,
        cond: Option<Slot>,
        w: OwnedImmExpr,
    },
    StoreLinear {
        addr: Slot,
        src: Slot,
        cond: Option<Slot>,
    },
    OperandGuestBase {
        dst: Slot,
        op: u8,
        bytes: OwnedImmExpr,
        access: crate::SegmentAccess,
        w: OwnedImmExpr,
    },
    Return(OwnedEffectSpec),
}

impl OwnedMicroOp {
    fn project<'a>(self, arena: &'a Bump, programs: &mut ProgramMap) -> MicroOpRef<'a> {
        match self {
            OwnedMicroOp::ReadOp { dst, op, w } => MicroOpRef::ReadOp {
                dst,
                op,
                w: w.project(arena),
            },
            OwnedMicroOp::WriteOp { op, src } => MicroOpRef::WriteOp { op, src },
            OwnedMicroOp::MemBase { dst, op } => MicroOpRef::MemBase { dst, op },
            OwnedMicroOp::MemIndex { dst, op } => MicroOpRef::MemIndex { dst, op },
            OwnedMicroOp::WriteMasked {
                op,
                src,
                elem_bits,
                lanes,
            } => MicroOpRef::WriteMasked {
                op,
                src,
                elem_bits: elem_bits.project(arena),
                lanes: lanes.project(arena),
            },
            OwnedMicroOp::ReadWriteMask { dst, w } => MicroOpRef::ReadWriteMask {
                dst,
                w: w.project(arena),
            },
            OwnedMicroOp::WriteWriteMask { src, w } => MicroOpRef::WriteWriteMask {
                src,
                w: w.project(arena),
            },
            OwnedMicroOp::EffAddr { dst, op } => MicroOpRef::EffAddr { dst, op },
            OwnedMicroOp::EffOffset { dst, op } => MicroOpRef::EffOffset { dst, op },
            OwnedMicroOp::ApplyWriteback { op } => MicroOpRef::ApplyWriteback { op },
            OwnedMicroOp::Const { dst, val, w } => MicroOpRef::Const {
                dst,
                val: val.project(arena),
                w: w.project(arena),
            },
            OwnedMicroOp::Choice { dst, w, request } => MicroOpRef::Choice {
                dst,
                w: w.project(arena),
                request: request.project(arena),
            },
            OwnedMicroOp::ReadReg { dst, reg, w } => MicroOpRef::ReadReg {
                dst,
                reg,
                w: w.project(arena),
            },
            OwnedMicroOp::WriteRegCond { reg, src, cond, w } => MicroOpRef::WriteRegCond {
                reg,
                src,
                cond,
                w: w.project(arena),
            },
            OwnedMicroOp::ReadRegComputed {
                dst,
                base,
                offset,
                count,
                w,
            } => MicroOpRef::ReadRegComputed {
                dst,
                base,
                offset: offset.project(arena),
                count,
                w: w.project(arena),
            },
            OwnedMicroOp::WriteRegComputed {
                base,
                offset,
                count,
                src,
                w,
            } => MicroOpRef::WriteRegComputed {
                base,
                offset: offset.project(arena),
                count,
                src,
                w: w.project(arena),
            },
            OwnedMicroOp::WriteRegCondComputed {
                base,
                offset,
                count,
                src,
                cond,
                w,
            } => MicroOpRef::WriteRegCondComputed {
                base,
                offset: offset.project(arena),
                count,
                src,
                cond,
                w: w.project(arena),
            },
            OwnedMicroOp::ApplyWritebackCond { op, cond } => {
                MicroOpRef::ApplyWritebackCond { op, cond }
            }
            OwnedMicroOp::WriteReg { reg, src, w } => MicroOpRef::WriteReg {
                reg,
                src,
                w: w.project(arena),
            },
            OwnedMicroOp::ReadFlag { dst, flag } => MicroOpRef::ReadFlag { dst, flag },
            OwnedMicroOp::WriteFlag { flag, src } => MicroOpRef::WriteFlag { flag, src },
            OwnedMicroOp::BinOp { dst, op, a, b, w } => MicroOpRef::BinOp {
                dst,
                op,
                a,
                b,
                w: w.project(arena),
            },
            OwnedMicroOp::UnOp { dst, op, a, w } => MicroOpRef::UnOp {
                dst,
                op,
                a,
                w: w.project(arena),
            },
            OwnedMicroOp::Cmp { dst, op, a, b } => MicroOpRef::Cmp { dst, op, a, b },
            OwnedMicroOp::Zext { dst, a, w } => MicroOpRef::Zext {
                dst,
                a,
                w: w.project(arena),
            },
            OwnedMicroOp::Sext { dst, a, w } => MicroOpRef::Sext {
                dst,
                a,
                w: w.project(arena),
            },
            OwnedMicroOp::Trunc { dst, a, w } => MicroOpRef::Trunc {
                dst,
                a,
                w: w.project(arena),
            },
            OwnedMicroOp::Snapshot { dst, a, w } => MicroOpRef::Snapshot {
                dst,
                a,
                w: w.project(arena),
            },
            OwnedMicroOp::Load { dst, addr, w } => MicroOpRef::Load {
                dst,
                addr,
                w: w.project(arena),
            },
            OwnedMicroOp::LoadCond { dst, addr, cond, w } => MicroOpRef::LoadCond {
                dst,
                addr,
                cond,
                w: w.project(arena),
            },
            OwnedMicroOp::LoadTry {
                dst,
                fault,
                addr,
                cond,
                w,
            } => MicroOpRef::LoadTry {
                dst,
                fault,
                addr,
                cond,
                w: w.project(arena),
            },
            OwnedMicroOp::Store { addr, src } => MicroOpRef::Store { addr, src },
            OwnedMicroOp::LoadContract {
                dst,
                addr,
                w,
                contract,
            } => MicroOpRef::LoadContract {
                dst,
                addr,
                w: w.project(arena),
                contract,
            },
            OwnedMicroOp::StoreContract {
                addr,
                src,
                contract,
            } => MicroOpRef::StoreContract {
                addr,
                src,
                contract,
            },
            OwnedMicroOp::LoadContractCond {
                dst,
                addr,
                cond,
                w,
                contract,
            } => MicroOpRef::LoadContractCond {
                dst,
                addr,
                cond,
                w: w.project(arena),
                contract,
            },
            OwnedMicroOp::StoreContractCond {
                addr,
                src,
                cond,
                contract,
            } => MicroOpRef::StoreContractCond {
                addr,
                src,
                cond,
                contract,
            },
            OwnedMicroOp::StoreCond { addr, src, cond } => {
                MicroOpRef::StoreCond { addr, src, cond }
            }
            OwnedMicroOp::ProbeWrite { addr, cond, w } => MicroOpRef::ProbeWrite {
                addr,
                cond,
                w: w.project(arena),
            },
            OwnedMicroOp::Select { dst, cond, a, b } => MicroOpRef::Select { dst, cond, a, b },
            OwnedMicroOp::FpBinOp { dst, op, a, b, w } => MicroOpRef::FpBinOp {
                dst,
                op,
                a,
                b,
                w: w.project(arena),
            },
            OwnedMicroOp::FpFma { dst, a, b, c, w } => MicroOpRef::FpFma {
                dst,
                a,
                b,
                c,
                w: w.project(arena),
            },
            OwnedMicroOp::FpFmaEx {
                dst,
                status,
                a,
                b,
                c,
                w,
                round,
            } => MicroOpRef::FpFmaEx {
                dst,
                status,
                a,
                b,
                c,
                w: w.project(arena),
                round,
            },
            OwnedMicroOp::FpBinOpEx {
                dst,
                status,
                op,
                a,
                b,
                w,
                round,
            } => MicroOpRef::FpBinOpEx {
                dst,
                status,
                op,
                a,
                b,
                w: w.project(arena),
                round,
            },
            OwnedMicroOp::AtomicRmw {
                dst,
                op,
                addr,
                val,
                w,
                event,
            } => MicroOpRef::AtomicRmw {
                dst,
                op,
                addr,
                val,
                w: w.project(arena),
                event,
            },
            OwnedMicroOp::LoadExcl {
                dst,
                addr,
                w,
                event,
            } => MicroOpRef::LoadExcl {
                dst,
                addr,
                w: w.project(arena),
                event,
            },
            OwnedMicroOp::StoreExcl {
                dst,
                addr,
                src,
                w,
                event,
            } => MicroOpRef::StoreExcl {
                dst,
                addr,
                src,
                w: w.project(arena),
                event,
            },
            OwnedMicroOp::StoreExclCond {
                dst,
                addr,
                src,
                cond,
                w,
                event,
            } => MicroOpRef::StoreExclCond {
                dst,
                addr,
                src,
                cond,
                w: w.project(arena),
                event,
            },
            OwnedMicroOp::AtomicCmpxchg {
                old,
                ok,
                addr,
                expected,
                desired,
                w,
                event,
                failure_ordering,
                writeback_on_failure,
            } => MicroOpRef::AtomicCmpxchg {
                old,
                ok,
                addr,
                expected,
                desired,
                w: w.project(arena),
                event,
                failure_ordering,
                writeback_on_failure,
            },
            OwnedMicroOp::Fence { request } => MicroOpRef::Fence { request },
            OwnedMicroOp::ClearReservation { reservation } => {
                MicroOpRef::ClearReservation { reservation }
            }
            OwnedMicroOp::Transaction { model } => MicroOpRef::Transaction { model },
            OwnedMicroOp::Progress { model } => MicroOpRef::Progress { model },
            OwnedMicroOp::Commit => MicroOpRef::Commit,
            OwnedMicroOp::FpUnary { dst, op, a, w } => MicroOpRef::FpUnary {
                dst,
                op,
                a,
                w: w.project(arena),
            },
            OwnedMicroOp::FpUnaryEx {
                dst,
                status,
                op,
                a,
                w,
                round,
            } => MicroOpRef::FpUnaryEx {
                dst,
                status,
                op,
                a,
                w: w.project(arena),
                round,
            },
            OwnedMicroOp::FpConvert {
                dst,
                status,
                a,
                from,
                to,
            } => MicroOpRef::FpConvert {
                dst,
                status,
                a,
                from: from.project(arena),
                to: to.project(arena),
            },
            OwnedMicroOp::FpConvertEx {
                dst,
                status,
                a,
                from,
                to,
                round,
            } => MicroOpRef::FpConvertEx {
                dst,
                status,
                a,
                from: from.project(arena),
                to: to.project(arena),
                round,
            },
            OwnedMicroOp::FpToIntEx {
                dst,
                status,
                a,
                to,
                signed,
                round,
            } => MicroOpRef::FpToIntEx {
                dst,
                status,
                a,
                to: to.project(arena),
                signed,
                round,
            },
            OwnedMicroOp::FpToInt { dst, a, to, signed } => MicroOpRef::FpToInt {
                dst,
                a,
                to: to.project(arena),
                signed,
            },
            OwnedMicroOp::IntToFp { dst, a, to, signed } => MicroOpRef::IntToFp {
                dst,
                a,
                to: to.project(arena),
                signed,
            },
            OwnedMicroOp::IntToFpEx {
                dst,
                status,
                a,
                to,
                signed,
                round,
            } => MicroOpRef::IntToFpEx {
                dst,
                status,
                a,
                to: to.project(arena),
                signed,
                round,
            },
            OwnedMicroOp::FpCompare {
                dst,
                status,
                pred,
                a,
                b,
                w,
            } => MicroOpRef::FpCompare {
                dst,
                status,
                pred,
                a,
                b,
                w: w.project(arena),
            },
            OwnedMicroOp::VExtract {
                dst,
                vec,
                lane,
                elem_bits,
            } => MicroOpRef::VExtract {
                dst,
                vec,
                lane: lane.project(arena),
                elem_bits: elem_bits.project(arena),
            },
            OwnedMicroOp::VInsert {
                dst,
                vec,
                elem,
                lane,
            } => MicroOpRef::VInsert {
                dst,
                vec,
                elem,
                lane: lane.project(arena),
            },
            OwnedMicroOp::VBroadcast {
                dst,
                scalar,
                elem_bits,
                lanes,
            } => MicroOpRef::VBroadcast {
                dst,
                scalar,
                elem_bits: elem_bits.project(arena),
                lanes: lanes.project(arena),
            },
            OwnedMicroOp::Lut {
                dst,
                idx,
                table,
                elem_bits,
            } => MicroOpRef::Lut {
                dst,
                idx,
                table: project_bytes(arena, table),
                elem_bits: elem_bits.project(arena),
            },
            OwnedMicroOp::VShuffle { dst, a, b, mask } => MicroOpRef::VShuffle {
                dst,
                a,
                b,
                mask: project_bytes(arena, mask),
            },
            OwnedMicroOp::VecBinOp {
                dst,
                op,
                a,
                b,
                elem_bits,
                lanes,
            } => MicroOpRef::VecBinOp {
                dst,
                op,
                a,
                b,
                elem_bits: elem_bits.project(arena),
                lanes: lanes.project(arena),
            },
            OwnedMicroOp::VecUnOp {
                dst,
                op,
                a,
                elem_bits,
                lanes,
            } => MicroOpRef::VecUnOp {
                dst,
                op,
                a,
                elem_bits: elem_bits.project(arena),
                lanes: lanes.project(arena),
            },
            OwnedMicroOp::VecCompare {
                dst,
                pred,
                a,
                b,
                elem_bits,
                lanes,
            } => MicroOpRef::VecCompare {
                dst,
                pred,
                a,
                b,
                elem_bits: elem_bits.project(arena),
                lanes: lanes.project(arena),
            },
            OwnedMicroOp::VecReduce {
                dst,
                kind,
                a,
                elem_bits,
                lanes,
            } => MicroOpRef::VecReduce {
                dst,
                kind,
                a,
                elem_bits: elem_bits.project(arena),
                lanes: lanes.project(arena),
            },
            OwnedMicroOp::VecShiftVar {
                dst,
                a,
                count,
                signed,
                elem_bits,
                lanes,
            } => MicroOpRef::VecShiftVar {
                dst,
                a,
                count,
                signed,
                elem_bits: elem_bits.project(arena),
                lanes: lanes.project(arena),
            },
            OwnedMicroOp::VecFpBinOp {
                dst,
                op,
                a,
                b,
                elem_bits,
                lanes,
            } => MicroOpRef::VecFpBinOp {
                dst,
                op,
                a,
                b,
                elem_bits: elem_bits.project(arena),
                lanes: lanes.project(arena),
            },
            OwnedMicroOp::VecFpUnary {
                dst,
                op,
                a,
                elem_bits,
                lanes,
            } => MicroOpRef::VecFpUnary {
                dst,
                op,
                a,
                elem_bits: elem_bits.project(arena),
                lanes: lanes.project(arena),
            },
            OwnedMicroOp::VecIntToFp {
                dst,
                a,
                elem_bits,
                lanes,
                signed,
            } => MicroOpRef::VecIntToFp {
                dst,
                a,
                elem_bits: elem_bits.project(arena),
                lanes: lanes.project(arena),
                signed,
            },
            OwnedMicroOp::VecFpToInt {
                dst,
                a,
                elem_bits,
                lanes,
                signed,
            } => MicroOpRef::VecFpToInt {
                dst,
                a,
                elem_bits: elem_bits.project(arena),
                lanes: lanes.project(arena),
                signed,
            },
            OwnedMicroOp::VecFpCompare {
                dst,
                status,
                pred,
                a,
                b,
                elem_bits,
                lanes,
            } => MicroOpRef::VecFpCompare {
                dst,
                status,
                pred,
                a,
                b,
                elem_bits: elem_bits.project(arena),
                lanes: lanes.project(arena),
            },
            OwnedMicroOp::VecFpFma {
                dst,
                a,
                b,
                c,
                elem_bits,
                lanes,
            } => MicroOpRef::VecFpFma {
                dst,
                a,
                b,
                c,
                elem_bits: elem_bits.project(arena),
                lanes: lanes.project(arena),
            },
            OwnedMicroOp::StructuredLoad {
                list,
                mem,
                interleave,
                replicate,
            } => MicroOpRef::StructuredLoad {
                list,
                mem,
                interleave,
                replicate,
            },
            OwnedMicroOp::StructuredStore {
                list,
                mem,
                interleave,
            } => MicroOpRef::StructuredStore {
                list,
                mem,
                interleave,
            },
            OwnedMicroOp::VectorTableLookup {
                dst,
                table,
                indices,
                preserve_out_of_range,
            } => MicroOpRef::VectorTableLookup {
                dst,
                table,
                indices,
                preserve_out_of_range,
            },

            OwnedMicroOp::EmitFlags {
                kind,
                result,
                a,
                b,
                w,
            } => MicroOpRef::EmitFlags {
                kind,
                result,
                a,
                b,
                w: w.project(arena),
            },
            OwnedMicroOp::EvalCond { dst, cond } => MicroOpRef::EvalCond { dst, cond },
            OwnedMicroOp::BinOpEntry { dst, a, b, w } => MicroOpRef::BinOpEntry {
                dst,
                a,
                b,
                w: w.project(arena),
            },
            OwnedMicroOp::VecBinOpEntry {
                dst,
                a,
                b,
                elem_bits,
                lanes,
            } => MicroOpRef::VecBinOpEntry {
                dst,
                a,
                b,
                elem_bits: elem_bits.project(arena),
                lanes: lanes.project(arena),
            },
            OwnedMicroOp::VecUnOpEntry {
                dst,
                a,
                elem_bits,
                lanes,
            } => MicroOpRef::VecUnOpEntry {
                dst,
                a,
                elem_bits: elem_bits.project(arena),
                lanes: lanes.project(arena),
            },
            OwnedMicroOp::UnOpEntry { dst, a, w } => MicroOpRef::UnOpEntry {
                dst,
                a,
                w: w.project(arena),
            },
            OwnedMicroOp::ExtendEntry { dst, a, w } => MicroOpRef::ExtendEntry {
                dst,
                a,
                w: w.project(arena),
            },
            OwnedMicroOp::EmitFlagsEntry { result, a, b, w } => MicroOpRef::EmitFlagsEntry {
                result,
                a,
                b,
                w: w.project(arena),
            },
            OwnedMicroOp::Intrinsic {
                dsts,
                name,
                args,
                w,
                clobbers,
                volatile,
            } => MicroOpRef::Intrinsic {
                dsts: project_slots(arena, dsts),
                name: arena.alloc_str(&name),
                args: project_slots(arena, args),
                w: w.project(arena),
                clobbers: project_regs(arena, clobbers),
                volatile,
            },
            OwnedMicroOp::OpaqueIntrinsic {
                dsts,
                args,
                w,
                descriptor,
            } => MicroOpRef::OpaqueIntrinsic {
                dsts: project_slots(arena, dsts),
                args: project_slots(arena, args),
                w: w.project(arena),
                descriptor: OpaqueIntrinsicTemplateRef::Owned(arena.alloc(descriptor)),
            },
            OwnedMicroOp::TrapIf { cond, kind } => MicroOpRef::TrapIf {
                cond,
                kind: kind.project(arena),
            },
            OwnedMicroOp::Fault { kind } => MicroOpRef::Fault {
                kind: kind.project(arena),
            },
            OwnedMicroOp::StaticIf { pred, then, els } => MicroOpRef::StaticIf {
                pred,
                then: project_ops(arena, then, programs),
                els: project_ops(arena, els, programs),
            },
            OwnedMicroOp::Unroll { count, body } => MicroOpRef::Unroll {
                count: count.project(arena),
                body: project_ops(arena, body, programs),
            },
            OwnedMicroOp::VLoop {
                count,
                count_bits,
                max,
                active,
                body,
            } => MicroOpRef::VLoop {
                count,
                count_bits,
                max: max.project(arena),
                active,
                body: project_ops(arena, body, programs),
            },
            OwnedMicroOp::TrapIfCode { cond, kind, code } => MicroOpRef::TrapIfCode {
                cond,
                kind: kind.project(arena),
                code,
            },
            OwnedMicroOp::Require { cond, reason } => MicroOpRef::Require {
                cond,
                reason: arena.alloc_str(&reason),
            },
            OwnedMicroOp::SegmentAddress {
                dst,
                segment,
                offset,
                data,
                access,
                stack,
                guard,
                code,
                w,
            } => MicroOpRef::SegmentAddress {
                dst,
                segment,
                offset,
                data: data.project(arena),
                access,
                stack,
                guard,
                code,
                w: w.project(arena),
            },
            OwnedMicroOp::LoadLinear { dst, addr, cond, w } => MicroOpRef::LoadLinear {
                dst,
                addr,
                cond,
                w: w.project(arena),
            },
            OwnedMicroOp::StoreLinear { addr, src, cond } => {
                MicroOpRef::StoreLinear { addr, src, cond }
            }
            OwnedMicroOp::OperandGuestBase {
                dst,
                op,
                bytes,
                access,
                w,
            } => MicroOpRef::OperandGuestBase {
                dst,
                op,
                bytes: bytes.project(arena),
                access,
                w: w.project(arena),
            },
            OwnedMicroOp::Return(e) => MicroOpRef::Return(e.project(arena, programs)),
        }
    }
}

/// Owned mirror of a semantic program loaded from JSON/RON.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct OwnedProgram {
    pub n_slots: u16,
    pub ops: Vec<OwnedMicroOp>,
    #[serde(default)]
    pub identity: Option<String>,
    #[serde(default)]
    pub revision: crate::SemanticProgramRevision,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compound: Option<crate::CompoundInstructionSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fidelity: Option<crate::ProgramFidelity>,
    #[serde(default, skip_serializing_if = "core::ops::Not::not")]
    pub preserved_form: bool,
}

impl OwnedProgram {
    fn project<'a>(
        self: &Arc<Self>,
        arena: &'a Bump,
        programs: &mut ProgramMap,
    ) -> &'a SemProgramRef<'a> {
        let identity = self
            .identity
            .as_deref()
            .map(|identity| &*arena.alloc_str(identity));
        let compound = self.compound.as_ref().map(|compound| {
            let members = arena.alloc_slice_clone(&compound.members);
            crate::CompoundInstructionSpecRef::new(members)
        });
        let program = arena.alloc(SemProgramRef {
            n_slots: self.n_slots,
            ops: project_ops(arena, self.ops.clone(), programs),
            identity,
            revision: self.revision,
            compound,
            fidelity: self.fidelity,
            preserved_form: self.preserved_form,
        });
        programs.insert(
            program as *const SemProgramRef<'_> as usize,
            Arc::clone(self),
        );
        program
    }
}

/// Emitter support required by runtime-loaded programs whose choice domains and
/// fault names borrow the executable's owned storage.
pub trait RuntimeProgramEmitter: crate::IrEmitter {
    /// Admit every persistent choice required by the selected owned
    /// root/body/latch execution before beginning the instruction or emitting
    /// target IR. Runtime-owned domains remain borrowed from the executable;
    /// implementations must not retain these references beyond the call.
    fn predeclare_runtime_persistent_choices(
        &mut self,
        requests: &[ChoiceRequestRef<'_>],
    ) -> Result<(), crate::ChoiceBindingError> {
        let Some(request) = requests.first() else {
            return Ok(());
        };
        debug_assert!(request.scope.is_persistent());
        Err(crate::ChoiceBindingError::MissingEnvironment {
            scope: request.scope,
            key: request
                .correlation
                .expect("validated persistent runtime choice carries a key"),
        })
    }

    /// Begin one owned-program instruction execution and return an emitter-local
    /// epoch token. Repeat wrappers may continue only while this token remains
    /// active; the conservative default therefore rejects detached children.
    fn begin_runtime_instruction_execution(&mut self) -> RuntimeInstructionExecutionToken {
        self.begin_instruction();
        RuntimeInstructionExecutionToken::new(0)
    }

    fn runtime_instruction_execution_is_active(
        &self,
        _token: RuntimeInstructionExecutionToken,
    ) -> bool {
        false
    }

    fn predeclare_runtime_instruction_execution_choices(
        &mut self,
        _requests: &[ChoiceRequestRef<'_>],
    ) {
    }

    fn runtime_choice(&mut self, request: ChoiceRequestRef<'_>) -> Self::Value;
    fn runtime_fault(&mut self, kind: FaultKindRef<'_>);
    fn runtime_trap_if(&mut self, cond: Self::Value, kind: FaultKindRef<'_>);

    /// A runtime-owned guarded fault reporting `error_code`. The default drops
    /// the code, as [`crate::IrEmitter::trap_if_with_error_code`] does.
    fn runtime_trap_if_with_error_code(
        &mut self,
        cond: Self::Value,
        kind: FaultKindRef<'_>,
        error_code: Self::Value,
    ) {
        let _ = error_code;
        self.runtime_trap_if(cond, kind);
    }

    /// A runtime-owned modeled-domain requirement whose reason borrows the
    /// executable's storage; the default matches [`crate::IrEmitter::require`].
    fn runtime_require(&mut self, pred: Self::Value, _reason: &str) {
        self.volatile_intrinsic("analysis.require", &[pred], &[]);
    }
}

/// Opaque emitter-local epoch proving that an owned repeat child still belongs
/// to the currently active root instruction execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RuntimeInstructionExecutionToken(u64);

impl RuntimeInstructionExecutionToken {
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u64 {
        self.0
    }
}

struct OwnedHooks;

impl<'p, E: RuntimeProgramEmitter> RuntimeHooks<'p, E> for OwnedHooks {
    fn choice(&mut self, emitter: &mut E, request: ChoiceRequestRef<'p>) -> E::Value {
        emitter.runtime_choice(request)
    }

    fn fault(&mut self, emitter: &mut E, kind: FaultKindRef<'p>) {
        emitter.runtime_fault(kind);
    }

    fn trap_if(&mut self, emitter: &mut E, cond: E::Value, kind: FaultKindRef<'p>) {
        emitter.runtime_trap_if(cond, kind);
    }

    fn trap_if_with_error_code(
        &mut self,
        emitter: &mut E,
        cond: E::Value,
        kind: FaultKindRef<'p>,
        code: E::Value,
    ) {
        emitter.runtime_trap_if_with_error_code(cond, kind, code);
    }

    fn require(&mut self, emitter: &mut E, cond: E::Value, reason: &'p str) {
        emitter.runtime_require(cond, reason);
    }
}

/// A verified, clone-cheap executable semantic program.
#[derive(Clone, Debug)]
pub struct ExecutableProgram {
    program: Arc<OwnedProgram>,
    limits: crate::ResourceLimits,
}

/// Construction failure for an owned executable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutableProgramError {
    errors: crate::VerifyErrors,
}

impl ExecutableProgramError {
    pub fn errors(&self) -> &crate::VerifyErrors {
        &self.errors
    }

    pub fn into_errors(self) -> crate::VerifyErrors {
        self.errors
    }
}

impl fmt::Display for ExecutableProgramError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "owned semantic program was rejected: {}",
            self.errors
        )
    }
}

impl std::error::Error for ExecutableProgramError {}

/// Fallible execution failure. Validation failures are reported before the
/// emitter is invoked; projection failures indicate an internal ownership-graph
/// inconsistency and likewise never manufacture a borrowed program handle.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ExecutableRunError {
    Lift(crate::LiftError),
    InvalidProjection { component: &'static str },
    InactiveInstructionExecution,
}

impl fmt::Display for ExecutableRunError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lift(error) => write!(formatter, "{error}"),
            Self::InvalidProjection { component } => {
                write!(formatter, "owned program projection omitted {component}")
            }
            Self::InactiveInstructionExecution => write!(
                formatter,
                "owned repeat child no longer belongs to the active instruction execution"
            ),
        }
    }
}

impl std::error::Error for ExecutableRunError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Lift(error) => Some(error),
            Self::InvalidProjection { .. } | Self::InactiveInstructionExecution => None,
        }
    }
}

impl From<crate::LiftError> for ExecutableRunError {
    fn from(error: crate::LiftError) -> Self {
        Self::Lift(error)
    }
}

impl From<crate::VerifyErrors> for ExecutableRunError {
    fn from(errors: crate::VerifyErrors) -> Self {
        Self::Lift(errors.into())
    }
}

impl From<crate::BackendCapabilityError> for ExecutableRunError {
    fn from(error: crate::BackendCapabilityError) -> Self {
        Self::Lift(error.into())
    }
}

/// Owned counterpart of [`crate::ControlEffect`]. Nested repeat programs retain
/// their own verified [`Arc`] storage instead of borrowing a projection arena.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum ExecutableControlEffect<V> {
    FallThrough,
    Jump {
        target: crate::Target<V>,
    },
    Branch {
        cond: V,
        taken: crate::Target<V>,
        fallthrough: u64,
        delay_slots: u8,
        annul: AnnulRule,
    },
    Call {
        target: crate::Target<V>,
        return_to: u64,
        link: crate::ControlLinkValue<V>,
        timing: LinkTiming,
    },
    Return {
        target: Option<V>,
        mode: ModeSwitch,
    },
    Trap {
        kind: OwnedFaultKind,
        payload: crate::TrapPayload,
    },
    ConditionalTrap {
        cond: V,
        kind: OwnedFaultKind,
        payload: crate::TrapPayload,
        fallthrough: crate::ControlTarget<V>,
    },
    Rep {
        cond: V,
        body: Box<ExecutableRepeatProgram>,
        latch: Box<ExecutableRepeatProgram>,
    },
    LoopLatch {
        cond: V,
    },
    Switch {
        value: V,
        cases: Vec<(crate::ControlCaseConstant, u64)>,
        default: u64,
    },
    Stop {
        reason: crate::ControlStopReason,
    },
}

/// Verified child of one active owned-program repeat execution. Unlike an
/// [`ExecutableProgram`], this wrapper cannot start a fresh instruction epoch.
#[derive(Clone, Debug)]
pub struct ExecutableRepeatProgram {
    program: ExecutableProgram,
    part: crate::RepeatProgramPart,
    entry: crate::SemEntry,
    parent_site: crate::SemanticSite,
    execution: RuntimeInstructionExecutionToken,
}

impl ExecutableProgram {
    pub fn new(program: OwnedProgram) -> Result<Self, ExecutableProgramError> {
        Self::with_limits(program, crate::ResourceLimits::STANDARD)
    }

    pub fn with_limits(
        program: OwnedProgram,
        limits: crate::ResourceLimits,
    ) -> Result<Self, ExecutableProgramError> {
        if let Err(crate::artifact::ArtifactLoadError::LimitExceeded(error)) =
            crate::artifact::admit_program_payload(&program, &limits)
        {
            return Err(ExecutableProgramError {
                errors: crate::vm_verify::single_error(crate::VerifyErrorKind::LimitExceeded(
                    error,
                )),
            });
        }
        let executable = Self {
            program: Arc::new(program),
            limits,
        };
        executable.verify_structural()?;
        Ok(executable)
    }

    fn from_verified_arc(program: Arc<OwnedProgram>, limits: crate::ResourceLimits) -> Self {
        Self { program, limits }
    }

    fn verify_structural(&self) -> Result<crate::VerifyReport, ExecutableProgramError> {
        let arena = Bump::new();
        let mut programs = ProgramMap::new();
        let projected = self.program.project(&arena, &mut programs);
        crate::vm_verify::verify_program_ref_with_limits(projected, &self.limits)
            .map_err(|errors| ExecutableProgramError { errors })
    }

    pub fn verify_for_insn(
        &self,
        insn: &dyn crate::InsnView,
        entry: &crate::SemEntry,
    ) -> Result<crate::VerifyReport, crate::VerifyErrors> {
        let arena = Bump::new();
        let mut programs = ProgramMap::new();
        let projected = self.program.project(&arena, &mut programs);
        crate::vm_verify::verify_program_ref_for_insn_with_limits(
            projected,
            insn,
            entry,
            &self.limits,
        )
    }

    /// Verify the concrete specialization before invoking the emitter, then run
    /// the same VM used by statically authored programs.
    pub fn run_checked<E: RuntimeProgramEmitter>(
        &self,
        ctx: &mut crate::LiftCtx<E>,
        insn: &dyn crate::InsnView,
        entry: &crate::SemEntry,
    ) -> Result<ExecutableControlEffect<E::Value>, ExecutableRunError> {
        let mut insn =
            crate::ValidatedInsn::new(ctx.arch, ctx.mode, &ctx.profile, insn, &self.limits)?;
        insn.validate_lift_addresses(ctx.insn_va, ctx.next_va)?;
        let arena = Bump::new();
        let mut programs = ProgramMap::new();
        let projected = self.program.project(&arena, &mut programs);
        let report = crate::vm_verify::verify_program_ref_for_insn_with_limits(
            projected,
            &insn,
            entry,
            &self.limits,
        )?;
        entry
            .fidelity
            .validate()
            .map_err(crate::ControlValidationError::from)
            .map_err(crate::LiftError::from)?;
        crate::vm::preflight_program_disposition(&*ctx.emitter, projected, entry, &self.limits)?;
        if report.requires_guarded_register_writes
            && !ctx.emitter.preserves_guarded_register_writes()
        {
            return Err(crate::LiftError::from(
                crate::BackendCapabilityError::new("guarded-register commits")
                    .with_detail("the verified program contains a conditional architectural write"),
            )
            .into());
        }
        if report.requires_guarded_faults && !ctx.emitter.preserves_guarded_faults() {
            let error = crate::LiftError::from(
                crate::BackendCapabilityError::new("guarded-fault control")
                    .with_detail("the verified runtime program contains TrapIf"),
            );
            return Err(error.into());
        }
        if report.requires_fault_reporting_loads {
            ctx.emitter.preflight_fault_reporting_load()?;
            if ctx.segmentation_active() {
                return Err(
                    crate::BackendCapabilityError::new("segmented fault-reporting load")
                        .with_detail(
                            "reporting segment faults requires an integrated memory binding",
                        )
                        .into(),
                );
            }
        }
        crate::vm::preflight_atomics(&report, ctx.emitter)?;
        for request in &report.fence_requests {
            ctx.emitter.preflight_fence_request(request)?;
        }
        for &reservation in &report.reservation_clears {
            ctx.emitter.preflight_reservation_clear(reservation)?;
        }
        for &policy in &report.guest_atomicity_policies {
            ctx.emitter.preflight_guest_atomicity(policy)?;
        }
        for descriptor in &report.opaque_intrinsics {
            ctx.emitter.preflight_opaque_contract(descriptor)?;
        }
        crate::vm::preflight_requirements(&report, ctx, &mut insn)?;
        let instruction_choices =
            collect_instruction_execution_choices(projected, ctx, &insn, entry, &self.limits);
        if instruction_choices.has_repeat
            && !instruction_choices.requests.is_empty()
            && !ctx.emitter.supports_instruction_execution_choice_groups()
        {
            let error = crate::LiftError::from(
                crate::BackendCapabilityError::new("instruction-execution choice groups")
                    .with_detail(
                        "the verified runtime repeat group contains a keyed instruction choice",
                    ),
            );
            return Err(error.into());
        }
        ctx.emitter
            .predeclare_runtime_persistent_choices(&instruction_choices.persistent_requests)
            .map_err(crate::LiftError::from)?;
        let execution = ctx.emitter.begin_runtime_instruction_execution();
        if instruction_choices.has_repeat {
            ctx.emitter
                .predeclare_runtime_instruction_execution_choices(&instruction_choices.requests);
        }
        let mut entry = *entry;
        entry.fidelity =
            crate::vm::program_fidelity(projected, ctx, &entry, instruction_choices.choice_kinds);
        ctx.emitter
            .set_recompilation_disposition(entry.recompilation);
        ctx.emitter.set_semantic_fidelity(entry.fidelity);
        if let Some(descriptor) = crate::vm::preserved_form_descriptor(projected, &self.limits) {
            crate::vm::run_preserved_form(ctx, descriptor);
            return Ok(ExecutableControlEffect::FallThrough);
        }
        let mut hooks = OwnedHooks;
        let effect = run_borrowed_verified(projected, ctx, &insn, &entry, &mut hooks, &self.limits);
        self.own_effect(effect, &programs, execution)
    }

    fn own_effect<V>(
        &self,
        effect: VmControlEffect<'_, V>,
        programs: &ProgramMap,
        execution: RuntimeInstructionExecutionToken,
    ) -> Result<ExecutableControlEffect<V>, ExecutableRunError> {
        Ok(match effect {
            VmControlEffect::FallThrough => ExecutableControlEffect::FallThrough,
            VmControlEffect::Jump { target } => ExecutableControlEffect::Jump { target },
            VmControlEffect::Branch {
                cond,
                taken,
                fallthrough,
                delay_slots,
                annul,
            } => ExecutableControlEffect::Branch {
                cond,
                taken,
                fallthrough,
                delay_slots,
                annul,
            },
            VmControlEffect::Call {
                target,
                return_to,
                link,
                timing,
            } => ExecutableControlEffect::Call {
                target,
                return_to,
                link,
                timing,
            },
            VmControlEffect::Return { target, mode } => {
                ExecutableControlEffect::Return { target, mode }
            }
            VmControlEffect::Trap { kind, payload } => ExecutableControlEffect::Trap {
                kind: OwnedFaultKind {
                    name: kind.name.to_owned(),
                    trigger: kind.trigger,
                    class: kind.class,
                },
                payload,
            },
            VmControlEffect::ConditionalTrap {
                cond,
                kind,
                payload,
                fallthrough,
            } => ExecutableControlEffect::ConditionalTrap {
                cond,
                kind: OwnedFaultKind {
                    name: kind.name.to_owned(),
                    trigger: kind.trigger,
                    class: kind.class,
                },
                payload,
                fallthrough,
            },
            VmControlEffect::Rep {
                cond,
                body,
                latch,
                entry,
                parent_site,
            } => {
                let body = programs
                    .get(&(body as *const SemProgramRef<'_> as usize))
                    .ok_or(ExecutableRunError::InvalidProjection {
                        component: "repeat body",
                    })?
                    .clone();
                let latch = programs
                    .get(&(latch as *const SemProgramRef<'_> as usize))
                    .ok_or(ExecutableRunError::InvalidProjection {
                        component: "repeat latch",
                    })?
                    .clone();
                ExecutableControlEffect::Rep {
                    cond,
                    body: Box::new(ExecutableRepeatProgram {
                        program: Self::from_verified_arc(body, self.limits),
                        part: crate::RepeatProgramPart::Body,
                        entry,
                        parent_site: (*parent_site).clone(),
                        execution,
                    }),
                    latch: Box::new(ExecutableRepeatProgram {
                        program: Self::from_verified_arc(latch, self.limits),
                        part: crate::RepeatProgramPart::Latch,
                        entry,
                        parent_site: *parent_site,
                        execution,
                    }),
                }
            }
            VmControlEffect::LoopLatch { cond } => ExecutableControlEffect::LoopLatch { cond },
            VmControlEffect::Stop { reason } => ExecutableControlEffect::Stop { reason },
            VmControlEffect::Switch {
                value,
                cases,
                default,
            } => ExecutableControlEffect::Switch {
                value,
                cases,
                default,
            },
        })
    }

    pub fn shares_storage_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.program, &other.program)
    }

    pub fn strong_count(&self) -> usize {
        Arc::strong_count(&self.program)
    }

    pub fn owned(&self) -> &OwnedProgram {
        &self.program
    }

    #[cfg(test)]
    fn downgrade(&self) -> std::sync::Weak<OwnedProgram> {
        Arc::downgrade(&self.program)
    }
}

impl ExecutableRepeatProgram {
    /// Continue this repeat member without beginning another architectural
    /// instruction. A stale or detached wrapper is rejected before emitter
    /// mutation.
    pub fn run_checked<E: RuntimeProgramEmitter>(
        &self,
        ctx: &mut crate::LiftCtx<E>,
        insn: &dyn crate::InsnView,
    ) -> Result<ExecutableControlEffect<E::Value>, ExecutableRunError> {
        let mut insn = crate::ValidatedInsn::new(
            ctx.arch,
            ctx.mode,
            &ctx.profile,
            insn,
            &self.program.limits,
        )?;
        insn.validate_lift_addresses(ctx.insn_va, ctx.next_va)?;
        let arena = Bump::new();
        let mut programs = ProgramMap::new();
        let projected = self.program.program.project(&arena, &mut programs);
        let report = crate::vm_verify::verify_program_ref_for_insn_with_limits(
            projected,
            &insn,
            &self.entry,
            &self.program.limits,
        )?;
        self.entry
            .fidelity
            .validate()
            .map_err(crate::ControlValidationError::from)
            .map_err(crate::LiftError::from)?;
        crate::preflight_recompilation_disposition(
            &*ctx.emitter,
            self.entry.mnemonic,
            self.entry.recompilation,
        )?;
        if report.requires_guarded_register_writes
            && !ctx.emitter.preserves_guarded_register_writes()
        {
            return Err(crate::LiftError::from(
                crate::BackendCapabilityError::new("guarded-register commits")
                    .with_detail("the verified program contains a conditional architectural write"),
            )
            .into());
        }
        if report.requires_guarded_faults && !ctx.emitter.preserves_guarded_faults() {
            let error = crate::LiftError::from(
                crate::BackendCapabilityError::new("guarded-fault control")
                    .with_detail("the verified runtime repeat subprogram contains TrapIf"),
            );
            return Err(error.into());
        }
        if report.requires_fault_reporting_loads {
            ctx.emitter.preflight_fault_reporting_load()?;
            if ctx.segmentation_active() {
                return Err(
                    crate::BackendCapabilityError::new("segmented fault-reporting load")
                        .with_detail(
                            "reporting segment faults requires an integrated memory binding",
                        )
                        .into(),
                );
            }
        }
        crate::vm::preflight_atomics(&report, ctx.emitter)?;
        for request in &report.fence_requests {
            ctx.emitter.preflight_fence_request(request)?;
        }
        for &reservation in &report.reservation_clears {
            ctx.emitter.preflight_reservation_clear(reservation)?;
        }
        for &policy in &report.guest_atomicity_policies {
            ctx.emitter.preflight_guest_atomicity(policy)?;
        }
        for descriptor in &report.opaque_intrinsics {
            ctx.emitter.preflight_opaque_contract(descriptor)?;
        }
        crate::vm::preflight_requirements(&report, ctx, &mut insn)?;
        let path_limit = self
            .program
            .limits
            .nesting_depth
            .saturating_mul(2)
            .saturating_add(3);
        let composed_path = u64::try_from(self.parent_site.path().len())
            .unwrap_or(u64::MAX)
            .saturating_add(report.max_nesting_depth.saturating_mul(2));
        if composed_path > path_limit {
            return Err(crate::LiftError::from(crate::LimitExceeded::new(
                crate::ResourceKind::NestingDepth,
                path_limit,
                composed_path,
            ))
            .into());
        }
        if !ctx
            .emitter
            .runtime_instruction_execution_is_active(self.execution)
        {
            return Err(ExecutableRunError::InactiveInstructionExecution);
        }
        ctx.emitter.set_semantic_fidelity(self.entry.fidelity);
        ctx.emitter
            .set_recompilation_disposition(self.entry.recompilation);
        let mut hooks = OwnedHooks;
        let effect = run_borrowed_verified_with_prefix(
            projected,
            ctx,
            &insn,
            &self.entry,
            &mut hooks,
            &self.program.limits,
            Some((&self.parent_site, self.part)),
        );
        self.program.own_effect(effect, &programs, self.execution)
    }

    pub fn part(&self) -> crate::RepeatProgramPart {
        self.part
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ExecutableControlEffect, ExecutableProgram, ExecutableRepeatProgram, ExecutableRunError,
        OwnedEffectSpec, OwnedMicroOp, OwnedProgram, RuntimeInstructionExecutionToken,
        RuntimeProgramEmitter,
    };
    use crate::choice::{
        ChoiceAlternative, ChoiceDomain, ChoiceDomainRef, ChoiceKind, ChoiceScope, ChoiceTemplate,
    };
    use crate::vm::ImmExprRef::*;
    use crate::vm::MicroOpRef::*;
    use crate::vm::{EffectSpec, SemProgram};
    use crate::{Cond, FlowClass, InsnView, IrEmitter, MemoryView, OperandView, Writeback};
    use std::collections::HashMap;

    static TEST_SP: crate::RegisterDesc = crate::RegisterDesc::physical(0, u8::MAX, 64);
    static TEST_MODES: &[crate::ModeDesc] = &[crate::ModeDesc {
        id: crate::CpuMode::new(0),
        decoder_mode: crate::DecoderModeId(0),
        profile: crate::ModeProfile::flat(64),
    }];
    static TEST_ADDRESS_SPACES: &[crate::AddressSpaceDesc] = &[crate::AddressSpaceDesc::fixed(
        crate::AddrSpace::Data,
        "data",
        crate::AddressSpaceAliasGroup(0),
        8,
        crate::Endian::Little,
        crate::MemoryAccessClass::NormalData,
    )];
    static TEST_MANIFEST: crate::ArchManifest = crate::ArchManifest {
        name: "owned-program-test",
        id: crate::Architecture(u16::MAX),
        modes: TEST_MODES,
        branch_delay_slots: 0,
        register_file: crate::RegisterFile {
            banks: &[],
            zero_register: None,
            link_register: None,
            stack_pointer: TEST_SP,
            write_rules: crate::WriteRules::NONE,
        },
        flag_model: crate::FlagModel::NONE,
        addressing: crate::AddressingModel {
            has_segments: false,
            segment_bases: [None; 6],
            has_index_scale: false,
            has_writeback: crate::WritebackKind::Both,
            rip_relative: false,
            max_displacement_bits: 64,
            segment_caches: None,
        },
        privilege: crate::PrivilegeModel::NONE,
        stack_model: crate::StackModel {
            direction: crate::StackDirection::Down,
            alignment_bytes: 8,
            sp: TEST_SP,
        },
        address_spaces: TEST_ADDRESS_SPACES,
        endianness: crate::Endian::Little,
        extensions: &[],
        profiles: &[],
        architectural_value_kinds: &[],
        architectural_value_operations: &[],
        addressing_granularity_bits: 8,
    };

    #[derive(Default)]
    struct CountingEmitter {
        calls: usize,
        instruction_boundaries: usize,
        choices: Vec<Vec<Vec<u64>>>,
        opaque: Vec<crate::OpaqueIntrinsic>,
        writes: usize,
        guarded_faults: bool,
        persistent_choices: bool,
        predeclared_persistent: Vec<(ChoiceScope, crate::ChoiceKey, u16)>,
        active_site: Option<crate::SemanticSite>,
        terminal_site: Option<crate::SemanticSite>,
        emission_sites: Vec<Option<crate::SemanticSite>>,
        compound: Option<crate::CompoundInstructionSpec>,
        runtime_choice_cache: HashMap<crate::ChoiceKey, u64>,
        active_runtime_execution: Option<RuntimeInstructionExecutionToken>,
        next_runtime_execution: u64,
        observed_runtime_choices: Vec<(crate::ChoiceKey, u64)>,
        imm_values: HashMap<u64, u64>,
        stores: Vec<(u64, Option<u64>, crate::MemoryAccessRequest)>,
        probes: Vec<(u64, Option<u64>, crate::MemoryAccessRequest)>,
        conditional_memory: Vec<(bool, crate::MemoryAccessRequest)>,
        guarded_registers: bool,
        conditional_registers: Vec<crate::RegisterDesc>,
        reservation_clears: Option<Vec<crate::ReservationId>>,
        guest_policies: Option<Vec<crate::GuestAtomicityPolicy>>,
    }

    impl CountingEmitter {
        fn value(&mut self) -> u64 {
            self.calls += 1;
            self.calls as u64
        }
    }

    impl IrEmitter for CountingEmitter {
        type Value = u64;

        fn preflight_guest_atomicity(
            &self,
            policy: crate::GuestAtomicityPolicy,
        ) -> Result<(), crate::BackendCapabilityError> {
            if self
                .guest_policies
                .as_ref()
                .is_some_and(|policies| policies.contains(&policy))
            {
                Ok(())
            } else {
                Err(crate::BackendCapabilityError::new("guest atomicity policy"))
            }
        }

        fn preflight_reservation_clear(
            &self,
            reservation: crate::ReservationId,
        ) -> Result<(), crate::BackendCapabilityError> {
            if self.reservation_clears.is_some() && reservation == crate::ReservationId(0) {
                Ok(())
            } else {
                Err(crate::BackendCapabilityError::new("reservation clear"))
            }
        }

        fn clear_reservation(&mut self, reservation: crate::ReservationId) {
            self.reservation_clears.as_mut().unwrap().push(reservation);
            self.calls += 1;
        }

        fn begin_instruction(&mut self) {
            self.instruction_boundaries += 1;
            self.runtime_choice_cache.clear();
            self.active_runtime_execution = None;
        }

        fn supports_instruction_execution_choice_groups(&self) -> bool {
            true
        }

        fn set_semantic_site(&mut self, site: Option<crate::SemanticSiteRef<'_>>) {
            self.active_site = site.map(crate::SemanticSiteRef::to_owned);
        }

        fn set_terminal_semantic_site(&mut self, site: Option<crate::SemanticSiteRef<'_>>) {
            self.terminal_site = site.map(crate::SemanticSiteRef::to_owned);
        }

        fn set_compound_instruction(
            &mut self,
            spec: Option<crate::CompoundInstructionSpecRef<'_>>,
        ) {
            self.compound = spec.map(Into::into);
        }

        fn preserves_guarded_faults(&self) -> bool {
            self.guarded_faults
        }

        fn set_semantic_fidelity(&mut self, _fidelity: crate::SemanticFidelity) {
            self.calls += 1;
        }

        fn temp(&mut self, _bits: u16) -> Self::Value {
            self.value()
        }
        fn choice(&mut self, _request: crate::ChoiceRequest) -> Self::Value {
            self.value()
        }
        fn imm(&mut self, value: u64, _bits: u16) -> Self::Value {
            self.emission_sites.push(self.active_site.clone());
            let id = self.value();
            self.imm_values.insert(id, value);
            id
        }
        fn reg(&mut self, _reg: crate::RegisterDesc) -> Self::Value {
            self.value()
        }
        fn binop(&mut self, _op: crate::BinOp, _a: u64, _b: u64, _bits: u16) -> u64 {
            self.value()
        }
        fn unop(&mut self, _op: crate::UnOp, _a: u64, _bits: u16) -> u64 {
            self.value()
        }
        fn compare(&mut self, _op: crate::CmpOp, _a: u64, _b: u64) -> u64 {
            self.value()
        }
        fn zext(&mut self, _value: u64, _to_bits: u16) -> u64 {
            self.value()
        }
        fn sext(&mut self, _value: u64, _to_bits: u16) -> u64 {
            self.value()
        }
        fn trunc(&mut self, _value: u64, _to_bits: u16) -> u64 {
            self.value()
        }
        fn load(&mut self, _addr: u64, _request: crate::MemoryAccessRequest) -> u64 {
            self.value()
        }
        fn store(&mut self, addr: u64, _value: u64, request: crate::MemoryAccessRequest) {
            self.calls += 1;
            self.stores.push((addr, None, request));
        }
        fn store_cond(
            &mut self,
            addr: u64,
            _value: u64,
            cond: u64,
            request: crate::MemoryAccessRequest,
        ) {
            self.calls += 1;
            self.conditional_memory.push((false, request.clone()));
            self.stores.push((addr, Some(cond), request));
        }
        fn probe_write(
            &mut self,
            addr: u64,
            cond: Option<u64>,
            request: crate::MemoryAccessRequest,
        ) {
            self.calls += 1;
            self.probes.push((addr, cond, request));
        }
        fn load_cond(
            &mut self,
            _addr: u64,
            _cond: u64,
            request: crate::MemoryAccessRequest,
        ) -> u64 {
            self.conditional_memory.push((true, request));
            self.value()
        }
        fn write_reg(&mut self, _reg: crate::RegisterDesc, _value: u64) {
            self.calls += 1;
            self.writes += 1;
        }

        fn preserves_guarded_register_writes(&self) -> bool {
            self.guarded_registers
        }

        fn write_reg_cond_with_policy(
            &mut self,
            reg: crate::RegisterDesc,
            _value: u64,
            _cond: u64,
            _policy: crate::RegisterWritePolicy,
        ) {
            self.calls += 1;
            self.conditional_registers.push(reg);
        }
        fn select(&mut self, _cond: u64, _if_true: u64, _if_false: u64) -> u64 {
            self.value()
        }
        /// This emitter keeps the whole descriptor -- that is what the test
        /// then asserts against -- so it satisfies the contract rather than
        /// lowering it away.
        fn preflight_opaque_contract(
            &self,
            _descriptor: &crate::OpaqueIntrinsic,
        ) -> Result<(), crate::BackendCapabilityError> {
            Ok(())
        }
        fn opaque_intrinsic(
            &mut self,
            descriptor: crate::OpaqueIntrinsic,
            args: &[u64],
        ) -> smallvec::SmallVec<[u64; 4]> {
            descriptor.validate(args.len()).unwrap();
            self.opaque.push(descriptor.clone());
            descriptor.outputs.iter().map(|_| self.value()).collect()
        }
        fn intrinsic(&mut self, _name: &str, _args: &[u64], _clobbers: &[crate::RegisterId]) {
            self.calls += 1;
        }
        fn volatile_intrinsic(
            &mut self,
            _name: &str,
            _args: &[u64],
            _clobbers: &[crate::RegisterId],
        ) {
            self.calls += 1;
        }
        fn intrinsic_value(&mut self, _name: &str, _args: &[u64], _bits: u16) -> u64 {
            self.value()
        }
        fn fault(&mut self, _kind: crate::FaultKind) {
            self.calls += 1;
        }
    }

    impl RuntimeProgramEmitter for CountingEmitter {
        fn predeclare_runtime_persistent_choices(
            &mut self,
            requests: &[crate::ChoiceRequestRef<'_>],
        ) -> Result<(), crate::ChoiceBindingError> {
            let Some(request) = requests.first() else {
                return Ok(());
            };
            if self.persistent_choices {
                self.predeclared_persistent
                    .extend(requests.iter().map(|request| {
                        (
                            request.scope,
                            request.correlation.expect("validated persistent choice"),
                            request.bits,
                        )
                    }));
                Ok(())
            } else {
                Err(crate::ChoiceBindingError::MissingEnvironment {
                    scope: request.scope,
                    key: request.correlation.expect("validated persistent choice"),
                })
            }
        }

        fn begin_runtime_instruction_execution(&mut self) -> RuntimeInstructionExecutionToken {
            self.begin_instruction();
            self.next_runtime_execution += 1;
            let token = RuntimeInstructionExecutionToken::new(self.next_runtime_execution);
            self.active_runtime_execution = Some(token);
            token
        }

        fn runtime_instruction_execution_is_active(
            &self,
            token: RuntimeInstructionExecutionToken,
        ) -> bool {
            self.active_runtime_execution == Some(token)
        }

        fn predeclare_runtime_instruction_execution_choices(
            &mut self,
            requests: &[crate::ChoiceRequestRef<'_>],
        ) {
            for request in requests {
                let _ = self.runtime_choice(*request);
            }
        }

        fn runtime_choice(&mut self, request: crate::ChoiceRequestRef<'_>) -> u64 {
            if request.scope == ChoiceScope::InstructionExecution {
                let key = request.correlation.expect("verified keyed choice");
                if let Some(value) = self.runtime_choice_cache.get(&key) {
                    let value = *value;
                    self.observed_runtime_choices.push((key, value));
                    return value;
                }
            }
            let domain = match request.domain {
                ChoiceDomainRef::Finite(values) => {
                    values.iter().map(|value| value.limbs.to_vec()).collect()
                }
                _ => Vec::new(),
            };
            self.choices.push(domain);
            let value = self.value();
            if request.scope == ChoiceScope::InstructionExecution {
                let key = request.correlation.expect("verified keyed choice");
                self.runtime_choice_cache.insert(key, value);
                self.observed_runtime_choices.push((key, value));
            }
            value
        }

        fn runtime_fault(&mut self, _kind: crate::FaultKindRef<'_>) {
            self.calls += 1;
        }

        fn runtime_trap_if(&mut self, _cond: u64, _kind: crate::FaultKindRef<'_>) {
            self.calls += 1;
        }
    }

    struct DummyInsn {
        operand: OperandView,
    }

    impl InsnView for DummyInsn {
        fn operand_count(&self) -> usize {
            1
        }
        fn operand(&self, _index: usize) -> OperandView {
            self.operand.clone()
        }
        fn operand_width(&self) -> u16 {
            64
        }
        fn flow_control(&self) -> FlowClass {
            FlowClass::Sequential
        }
        fn byte_len(&self) -> usize {
            1
        }
        fn address(&self) -> u64 {
            0x1000
        }
        fn next_address(&self) -> u64 {
            0x1001
        }
        fn predicate(&self) -> Option<Cond> {
            None
        }
    }

    fn immediate_insn() -> DummyInsn {
        DummyInsn {
            operand: OperandView::Immediate(crate::DecodedImmediate::try_from_u64(0, 64).unwrap()),
        }
    }

    fn memory_insn() -> DummyInsn {
        let mut memory = MemoryView::base(TEST_SP, 64);
        memory.displacement = 8;
        memory.writeback = Writeback::Post;
        DummyInsn {
            operand: OperandView::Memory(memory),
        }
    }

    fn run(
        executable: &ExecutableProgram,
        emitter: &mut CountingEmitter,
        insn: &dyn InsnView,
    ) -> Result<ExecutableControlEffect<u64>, super::ExecutableRunError> {
        run_with_entry(executable, emitter, insn, &crate::SemEntry::nop("OWNED"))
    }

    fn run_with_entry(
        executable: &ExecutableProgram,
        emitter: &mut CountingEmitter,
        insn: &dyn InsnView,
        entry: &crate::SemEntry,
    ) -> Result<ExecutableControlEffect<u64>, super::ExecutableRunError> {
        let mut state = crate::NoState;
        let mut context = crate::LiftCtx {
            emitter,
            arch: &TEST_MANIFEST,
            mode: crate::CpuMode::new(0),
            profile: crate::ModeProfile::flat(64),
            insn_va: 0x1000,
            next_va: 0x1001,
            image: None,
            binary_mode: crate::BinaryMode::Image,
            arch_state: &mut state,
        };
        executable.run_checked(&mut context, insn, entry)
    }

    fn run_repeat(
        executable: &ExecutableRepeatProgram,
        emitter: &mut CountingEmitter,
        insn: &dyn InsnView,
    ) -> Result<ExecutableControlEffect<u64>, super::ExecutableRunError> {
        let mut state = crate::NoState;
        let mut context = crate::LiftCtx {
            emitter,
            arch: &TEST_MANIFEST,
            mode: crate::CpuMode::new(0),
            profile: crate::ModeProfile::flat(64),
            insn_va: 0x1000,
            next_va: 0x1001,
            image: None,
            binary_mode: crate::BinaryMode::Image,
            arch_state: &mut state,
        };
        executable.run_checked(&mut context, insn)
    }

    fn load(program: &SemProgram) -> OwnedProgram {
        serde_json::from_str(&serde_json::to_string(program).unwrap()).unwrap()
    }

    fn assert_owned_wire_rejected(
        mutation: &str,
        program: &SemProgram,
        expected: impl Fn(&crate::VerifyErrorKind) -> bool,
    ) {
        let json = serde_json::to_string(program).expect("mutation must serialize");
        let owned: OwnedProgram =
            serde_json::from_str(&json).expect("mutation must reach owned admission");
        let error = match ExecutableProgram::new(owned) {
            Err(error) => error,
            Ok(_) => panic!("{mutation} must be rejected"),
        };
        assert!(
            error.errors().contains(expected),
            "{mutation} returned unexpected diagnostics: {}",
            error.errors()
        );
    }

    #[test]
    fn owned_monitor_clear_preflights_before_values_and_instruction_boundary() {
        use crate::vm::{ImmExprRef::Lit, MicroOpRef::*};
        static PROGRAM: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: Lit(7),
                    w: Lit(64),
                },
                WriteReg {
                    reg: crate::RegRef::Named(crate::RegisterId::physical(0, 0)),
                    src: 0,
                    w: Lit(64),
                },
                ClearReservation {
                    reservation: crate::ReservationId(0),
                },
                Return(EffectSpec::FallThrough),
            ],
        );
        let executable = ExecutableProgram::new(load(&PROGRAM)).unwrap();
        let mut missing = CountingEmitter::default();
        let error = run(&executable, &mut missing, &immediate_insn()).unwrap_err();
        assert!(error.to_string().contains("reservation clear"));
        assert_eq!(
            (
                missing.calls,
                missing.instruction_boundaries,
                missing.writes
            ),
            (0, 0, 0)
        );
        let mut supported = CountingEmitter {
            reservation_clears: Some(Vec::new()),
            ..CountingEmitter::default()
        };
        run(&executable, &mut supported, &immediate_insn()).unwrap();
        assert_eq!(
            supported.reservation_clears.unwrap(),
            [crate::ReservationId(0)]
        );
        assert_eq!(supported.instruction_boundaries, 1);
        assert_eq!(supported.writes, 1);
    }

    #[test]
    fn owned_guest_atomicity_preflights_all_policies_before_mutation() {
        use crate::vm::{ImmExprRef::Lit, MicroOpRef::*};
        const FIRST: crate::GuestAtomicityPolicy =
            crate::GuestAtomicityPolicy::new(crate::Architecture::ARM64, 19);
        const SECOND: crate::GuestAtomicityPolicy =
            crate::GuestAtomicityPolicy::new(crate::Architecture::ARM64, 20);
        const CONTRACT: crate::vm::MemoryContractSpec = crate::vm::MemoryContractSpec {
            space: crate::AddrSpace::Data,
            volatility: crate::MemoryVolatility::NonVolatile,
            ordering: crate::MemoryOrdering::Release,
            privilege: crate::MemoryPrivilegePolicy::Current,
            atomicity: crate::Atomicity::GuestDefined {
                policy: FIRST,
                group: None,
            },
        };
        static PROGRAM: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: Lit(7),
                    w: Lit(64),
                },
                WriteReg {
                    reg: crate::RegRef::Named(crate::RegisterId::physical(0, 0)),
                    src: 0,
                    w: Lit(64),
                },
                StoreContract {
                    addr: 0,
                    src: 0,
                    contract: CONTRACT,
                },
                StoreContract {
                    addr: 0,
                    src: 0,
                    contract: CONTRACT,
                },
                StoreContract {
                    addr: 0,
                    src: 0,
                    contract: crate::vm::MemoryContractSpec {
                        atomicity: crate::Atomicity::GuestDefined {
                            policy: SECOND,
                            group: None,
                        },
                        ..CONTRACT
                    },
                },
                Return(EffectSpec::FallThrough),
            ],
        );
        assert_eq!(
            crate::verify_program(&PROGRAM)
                .unwrap()
                .guest_atomicity_policies,
            [FIRST, SECOND]
        );
        let executable = ExecutableProgram::new(load(&PROGRAM)).unwrap();
        for policies in [None, Some(vec![FIRST])] {
            let mut missing = CountingEmitter {
                guest_policies: policies,
                ..CountingEmitter::default()
            };
            let error = run(&executable, &mut missing, &immediate_insn()).unwrap_err();
            assert!(error.to_string().contains("guest atomicity policy"));
            assert_eq!(
                (
                    missing.calls,
                    missing.instruction_boundaries,
                    missing.writes
                ),
                (0, 0, 0)
            );
        }
        let mut supported = CountingEmitter {
            guest_policies: Some(vec![FIRST, SECOND]),
            ..CountingEmitter::default()
        };
        run(&executable, &mut supported, &immediate_insn()).unwrap();
        assert_eq!(supported.instruction_boundaries, 1);
        assert_eq!(supported.writes, 1);
        let mut malformed = load(&PROGRAM);
        if let OwnedMicroOp::StoreContract { contract, .. } = &mut malformed.ops[2] {
            contract.atomicity = crate::Atomicity::GuestDefined {
                policy: FIRST,
                group: Some(crate::AtomicGroupMembership {
                    group: crate::AtomicGroupId(41),
                    member_index: 0,
                    member_count: 0,
                }),
            };
        }
        let error =
            ExecutableProgram::new(malformed).expect_err("malformed group must fail admission");
        assert!(error
            .errors()
            .contains(|kind| matches!(kind, crate::VerifyErrorKind::InvalidMemoryContract { .. })));
    }

    #[test]
    fn owned_guarded_commits_preflight_before_mutation_and_project_both_operations() {
        use crate::vm::{ImmExprRef::Lit, MicroOpRef::*};
        static PROGRAM: SemProgram = SemProgram::new(
            2,
            &[
                Const {
                    dst: 0,
                    val: Lit(0),
                    w: Lit(1),
                },
                Const {
                    dst: 1,
                    val: Lit(7),
                    w: Lit(64),
                },
                WriteRegCond {
                    reg: crate::RegRef::Named(crate::RegisterId::physical(0, 0)),
                    src: 1,
                    cond: 0,
                    w: Lit(64),
                },
                ApplyWritebackCond { op: 0, cond: 0 },
                Return(EffectSpec::FallThrough),
            ],
        );
        let executable = ExecutableProgram::new(load(&PROGRAM)).unwrap();
        let mut unsupported = CountingEmitter::default();
        let error = run(&executable, &mut unsupported, &memory_insn()).unwrap_err();
        assert!(error.to_string().contains("guarded-register commits"));
        assert_eq!(unsupported.calls, 0);
        assert_eq!(unsupported.instruction_boundaries, 0);

        let mut supported = CountingEmitter {
            guarded_registers: true,
            ..CountingEmitter::default()
        };
        run(&executable, &mut supported, &memory_insn()).unwrap();
        assert_eq!(
            supported.conditional_registers,
            vec![crate::RegisterDesc::physical(0, 0, 64), TEST_SP]
        );
    }

    #[test]
    fn owned_conditional_contracts_execute_without_losing_request_facts() {
        const CONTRACT: crate::vm::MemoryContractSpec = crate::vm::MemoryContractSpec {
            space: crate::AddrSpace::Data,
            privilege: crate::MemoryPrivilegePolicy::Unprivileged,
            volatility: crate::MemoryVolatility::Volatile,
            ordering: crate::MemoryOrdering::AcquirePerLocation,
            atomicity: crate::Atomicity::Atomic(crate::AtomicAccess::single(
                crate::AtomicUnit::Access,
                crate::AtomicScope::System,
                crate::AtomicDomain::FullSystem,
            )),
        };
        static PROGRAM: SemProgram = SemProgram::new(
            4,
            &[
                Const {
                    dst: 0,
                    val: Lit(0x4000),
                    w: Lit(64),
                },
                Const {
                    dst: 1,
                    val: Lit(0),
                    w: Lit(1),
                },
                Const {
                    dst: 2,
                    val: Lit(0x1234),
                    w: Lit(64),
                },
                LoadContractCond {
                    dst: 3,
                    addr: 0,
                    cond: 1,
                    w: Lit(16),
                    contract: CONTRACT,
                },
                StoreContractCond {
                    addr: 0,
                    src: 2,
                    cond: 1,
                    contract: CONTRACT,
                },
                Return(EffectSpec::FallThrough),
            ],
        );
        let executable = ExecutableProgram::new(load(&PROGRAM)).unwrap();
        let mut emitter = CountingEmitter::default();
        let insn = immediate_insn();
        run(&executable, &mut emitter, &insn).unwrap();
        assert_eq!(emitter.conditional_memory.len(), 2);
        for (index, (load, request)) in emitter.conditional_memory.iter().enumerate() {
            assert_eq!(*load, index == 0);
            assert_eq!(request.data_width_bits, if *load { 16 } else { 64 });
            assert_eq!(request.privilege, CONTRACT.privilege);
            assert_eq!(request.volatility, CONTRACT.volatility);
            assert_eq!(request.ordering, CONTRACT.ordering);
            assert_eq!(request.atomicity, CONTRACT.atomicity);
            assert!(matches!(
                request.guard,
                crate::GuardPolicy::Conditional { .. }
            ));
            assert!(request.validate().is_ok());
        }
    }

    #[test]
    fn owned_wire_mutations_share_wire_representable_verifier_families() {
        static READ_BEFORE_DEFINITION: SemProgram = SemProgram::new(
            1,
            &[WriteFlag {
                flag: crate::Flag::Zero,
                src: 0,
            }],
        );
        static INVALID_WIDTH: SemProgram = SemProgram::new(
            1,
            &[Const {
                dst: 0,
                val: Lit(0),
                w: Lit(0),
            }],
        );
        static DUPLICATE_OUTPUTS: SemProgram = SemProgram::new(
            1,
            &[Intrinsic {
                dsts: &[0, 0],
                name: "owned.mutation.outputs",
                args: &[],
                w: Lit(8),
                clobbers: &[],
                volatile: false,
            }],
        );
        static INVALID_CHOICE: SemProgram = SemProgram::new(
            1,
            &[Choice {
                dst: 0,
                w: Lit(8),
                request: ChoiceTemplate::new(
                    ChoiceKind::ImplementationDefined,
                    ChoiceScope::MachineProfile,
                    None,
                    ChoiceDomain::Any,
                ),
            }],
        );
        static EMPTY_SWITCH: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: Lit(0),
                    w: Lit(8),
                },
                Return(EffectSpec::Switch {
                    value: 0,
                    cases: &[],
                    default: Lit(0x2000),
                }),
            ],
        );
        static INVALID_TRANSACTION: SemProgram = SemProgram::new(0, &[Commit]);
        static INVALID_IDENTITY: SemProgram = SemProgram::new(0, &[]).with_identity("");

        assert_owned_wire_rejected(
            "owned slot-flow mutation",
            &READ_BEFORE_DEFINITION,
            |kind| {
                matches!(
                    kind,
                    crate::VerifyErrorKind::ReadBeforeDefinition { slot: 0 }
                )
            },
        );
        assert_owned_wire_rejected("owned width mutation", &INVALID_WIDTH, |kind| {
            matches!(kind, crate::VerifyErrorKind::InvalidWidth { value: 0, .. })
        });
        assert_owned_wire_rejected("owned multi-output mutation", &DUPLICATE_OUTPUTS, |kind| {
            matches!(
                kind,
                crate::VerifyErrorKind::DuplicateOutputSlot { slot: 0 }
            )
        });
        assert_owned_wire_rejected("owned choice mutation", &INVALID_CHOICE, |kind| {
            matches!(kind, crate::VerifyErrorKind::InvalidChoice { .. })
        });
        assert_owned_wire_rejected("owned control mutation", &EMPTY_SWITCH, |kind| {
            matches!(kind, crate::VerifyErrorKind::EmptySwitchCases)
        });
        assert_owned_wire_rejected("owned transaction mutation", &INVALID_TRANSACTION, |kind| {
            matches!(kind, crate::VerifyErrorKind::CommitWithoutPendingEffects)
        });
        assert_owned_wire_rejected("owned identity mutation", &INVALID_IDENTITY, |kind| {
            matches!(
                kind,
                crate::VerifyErrorKind::InvalidSemanticProgramIdentity { .. }
            )
        });
    }

    #[test]
    fn guarded_fault_capability_is_checked_before_owned_vm_mutation() {
        static PROGRAM: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: Lit(1),
                    w: Lit(1),
                },
                TrapIf {
                    cond: 0,
                    kind: crate::FaultKind::software("owned.guarded"),
                },
                Return(EffectSpec::FallThrough),
            ],
        );
        let executable = ExecutableProgram::new(load(&PROGRAM)).expect("valid owned program");

        let mut unsupported = CountingEmitter::default();
        assert!(matches!(
            run(&executable, &mut unsupported, &immediate_insn()),
            Err(super::ExecutableRunError::Lift(
                crate::LiftError::BackendCapability(ref error)
            )) if error.capability == "guarded-fault control"
        ));
        assert_eq!(
            unsupported.calls, 0,
            "owned capability failure must precede every backend mutation"
        );
        assert_eq!(unsupported.instruction_boundaries, 0);

        let mut supported = CountingEmitter {
            guarded_faults: true,
            ..CountingEmitter::default()
        };
        run(&executable, &mut supported, &immediate_insn())
            .expect("capable runtime emitter receives the guarded fault");
        assert_eq!(supported.instruction_boundaries, 1);
        assert!(supported.calls > 0);
    }

    #[test]
    fn probe_write_reaches_emitter_with_store_shaped_requests() {
        static PROGRAM: SemProgram = SemProgram::new(
            3,
            &[
                Const {
                    dst: 0,
                    val: Lit(0x4000),
                    w: Lit(64),
                },
                Const {
                    dst: 1,
                    val: Lit(0),
                    w: Lit(32),
                },
                Const {
                    dst: 2,
                    val: Lit(1),
                    w: Lit(1),
                },
                Store { addr: 0, src: 1 },
                ProbeWrite {
                    addr: 0,
                    cond: None,
                    w: Lit(32),
                },
                StoreCond {
                    addr: 0,
                    src: 1,
                    cond: 2,
                },
                ProbeWrite {
                    addr: 0,
                    cond: Some(2),
                    w: Lit(32),
                },
                Return(EffectSpec::FallThrough),
            ],
        );
        let executable = ExecutableProgram::new(load(&PROGRAM)).expect("valid owned program");
        let mut emitter = CountingEmitter {
            guarded_faults: true,
            ..CountingEmitter::default()
        };
        run(&executable, &mut emitter, &immediate_insn()).expect("probe program runs");

        assert_eq!(emitter.probes.len(), 2);
        assert_eq!(emitter.stores.len(), 2);
        let (addr, cond, request) = emitter.probes[0].clone();
        assert_eq!(emitter.imm_values[&addr], 0x4000);
        assert_eq!(cond, None);
        assert_eq!(request.data_width_bits, 32);
        assert_eq!(request.guard, crate::GuardPolicy::Unconditional);
        assert_eq!(
            request, emitter.stores[0].2,
            "unguarded probe request must equal a same-width store request"
        );
        assert_eq!(addr, emitter.stores[0].0);

        let (addr, cond, request) = emitter.probes[1].clone();
        assert_eq!(emitter.imm_values[&addr], 0x4000);
        let cond = cond.expect("guarded probe forwards its predicate");
        assert_eq!(emitter.imm_values[&cond], 1);
        assert_eq!(Some(cond), emitter.stores[1].1);
        assert_eq!(request.data_width_bits, 32);
        assert_eq!(
            request.guard,
            crate::GuardPolicy::Conditional {
                evaluation: crate::GuardEvaluation::LAZY,
                false_effect: crate::FalseGuardEffect::SuppressAccessAndFaults,
                false_load: crate::FalseLoadValue::NotApplicable,
            }
        );
        assert_eq!(
            request, emitter.stores[1].2,
            "guarded probe request must equal a same-width guarded store request"
        );
    }

    #[test]
    fn owned_fidelity_admission_precedes_the_instruction_boundary() {
        static PROGRAM: SemProgram = SemProgram::new(0, &[Return(EffectSpec::FallThrough)]);
        let executable = ExecutableProgram::new(load(&PROGRAM)).expect("valid owned program");
        let invalid_fidelity = crate::SemanticFidelity {
            coverage: crate::SemanticCoverage::Exact,
            approximation: crate::ApproximationDirection::Overapproximation,
            ..crate::SemanticFidelity::UNKNOWN
        };
        let entry = crate::SemEntry::nop("OWNED_INVALID_FIDELITY").fidelity(invalid_fidelity);
        let mut emitter = CountingEmitter::default();

        assert!(matches!(
            run_with_entry(&executable, &mut emitter, &immediate_insn(), &entry),
            Err(super::ExecutableRunError::Lift(
                crate::LiftError::MalformedControl(crate::ControlValidationError::Fidelity(_))
            ))
        ));
        assert_eq!(emitter.calls, 0);
        assert_eq!(
            emitter.instruction_boundaries, 0,
            "invalid fidelity must be rejected before runtime-owned emission starts"
        );
    }

    #[test]
    fn json_round_trip_preserves_owned_domains_and_nested_data() {
        static ZERO: &[u64] = &[0];
        static SEVEN: &[u64] = &[7];
        static VALUES: &[ChoiceAlternative] =
            &[ChoiceAlternative::new(ZERO), ChoiceAlternative::new(SEVEN)];
        static PROGRAM: SemProgram = SemProgram::new(
            1,
            &[
                Choice {
                    dst: 0,
                    w: Lit(8),
                    request: ChoiceTemplate::new(
                        ChoiceKind::Environment,
                        ChoiceScope::ProducedValue,
                        None,
                        ChoiceDomain::Finite(VALUES),
                    ),
                },
                Return(EffectSpec::FallThrough),
            ],
        );
        let json = serde_json::to_string(&PROGRAM).unwrap();
        let owned: OwnedProgram = serde_json::from_str(&json).unwrap();
        assert_eq!(json, serde_json::to_string(&owned).unwrap());
        let ron = ron::to_string(&owned).unwrap();
        let from_ron: OwnedProgram = ron::from_str(&ron).unwrap();
        assert_eq!(json, serde_json::to_string(&from_ron).unwrap());

        let executable = ExecutableProgram::new(owned).unwrap();
        let mut emitter = CountingEmitter::default();
        assert!(matches!(
            run(&executable, &mut emitter, &immediate_insn()).unwrap(),
            ExecutableControlEffect::FallThrough
        ));
        assert_eq!(emitter.choices, vec![vec![vec![0], vec![7]]]);
    }

    #[test]
    fn vector_table_lookup_round_trips_owned_formats() {
        static PROGRAM: SemProgram = SemProgram::new(
            0,
            &[
                VectorTableLookup {
                    dst: 0,
                    table: 1,
                    indices: 2,
                    preserve_out_of_range: true,
                },
                Return(EffectSpec::FallThrough),
            ],
        );

        let json = serde_json::to_string(&PROGRAM).unwrap();
        let owned: OwnedProgram = serde_json::from_str(&json).unwrap();
        assert_eq!(json, serde_json::to_string(&owned).unwrap());
        let from_ron: OwnedProgram = ron::from_str(&ron::to_string(&owned).unwrap()).unwrap();
        assert_eq!(json, serde_json::to_string(&from_ron).unwrap());
        assert!(matches!(
            owned.ops.first(),
            Some(OwnedMicroOp::VectorTableLookup {
                dst: 0,
                table: 1,
                indices: 2,
                preserve_out_of_range: true,
            })
        ));
        ExecutableProgram::new(owned).expect("the owned table lookup must remain executable");
    }

    #[test]
    fn compound_partition_round_trips_executes_and_rejects_wire_mutation() {
        static MEMBERS: &[crate::CompoundMemberSpec] = &[
            crate::CompoundMemberSpec::new(crate::CompoundMemberRole::Operation { index: 0 }, 0, 0),
            crate::CompoundMemberSpec::new(crate::CompoundMemberRole::Completion, 1, 2),
        ];
        static PROGRAM: SemProgram = SemProgram::new(
            2,
            &[
                Const {
                    dst: 0,
                    val: Lit(1),
                    w: Lit(8),
                },
                Const {
                    dst: 1,
                    val: Lit(2),
                    w: Lit(8),
                },
                Return(EffectSpec::FallThrough),
            ],
        )
        .with_compound_members(MEMBERS);

        let json = serde_json::to_string(&PROGRAM).unwrap();
        assert!(json.contains("\"compound\""));
        let owned: OwnedProgram = serde_json::from_str(&json).unwrap();
        assert_eq!(json, serde_json::to_string(&owned).unwrap());
        assert_eq!(owned.compound.as_ref().unwrap().members, MEMBERS);
        let from_ron: OwnedProgram = ron::from_str(&ron::to_string(&owned).unwrap()).unwrap();
        assert_eq!(json, serde_json::to_string(&from_ron).unwrap());

        let executable = ExecutableProgram::new(owned.clone()).unwrap();
        let mut emitter = CountingEmitter::default();
        assert!(matches!(
            run(&executable, &mut emitter, &immediate_insn()).unwrap(),
            ExecutableControlEffect::FallThrough
        ));
        assert_eq!(
            emitter.compound.unwrap().members,
            MEMBERS,
            "the owned execution path must deliver the verified partition to the emitter"
        );

        let mut malformed = owned;
        malformed.compound.as_mut().unwrap().members[1].first_op = 2;
        let error = ExecutableProgram::new(malformed)
            .expect_err("a wire mutation introducing a partition gap must be rejected");
        assert!(error.errors().contains(|kind| matches!(
            kind,
            crate::VerifyErrorKind::NonCanonicalCompoundPartition { member: 1, .. }
        )));
    }

    #[test]
    fn trap_payloads_round_trip_execute_and_fail_before_emitter_mutation() {
        const TRAP: crate::FaultKind = crate::FaultKind::software("owned.INT");
        static ENCODED: SemProgram = SemProgram::new(
            0,
            &[Return(EffectSpec::Trap {
                kind: TRAP,
                payload: crate::TrapPayloadSpec::encoded_vector(0),
            })],
        );
        let json = serde_json::to_string(&ENCODED).unwrap();
        let owned: OwnedProgram = serde_json::from_str(&json).unwrap();
        assert_eq!(json, serde_json::to_string(&owned).unwrap());
        let ron = ron::to_string(&owned).unwrap();
        let from_ron: OwnedProgram = ron::from_str(&ron).unwrap();
        assert_eq!(json, serde_json::to_string(&from_ron).unwrap());

        let executable = ExecutableProgram::new(owned.clone()).unwrap();
        let insn = DummyInsn {
            operand: OperandView::Immediate(
                crate::DecodedImmediate::try_from_u64(0x81, 8).unwrap(),
            ),
        };
        let mut emitter = CountingEmitter::default();
        let ExecutableControlEffect::Trap { kind, payload } =
            run(&executable, &mut emitter, &insn).unwrap()
        else {
            panic!("expected an owned terminal trap")
        };
        assert_eq!(kind.name, "owned.INT");
        let crate::TrapPayload::Immediate(vector) = payload else {
            panic!("encoded vector payload was lost")
        };
        assert_eq!(vector.value(), 0x81);
        assert_eq!(vector.bits(), 8);
        assert_eq!(
            vector.source(),
            crate::TrapImmediateSource::EncodedOperand(0)
        );

        let mut malformed = owned;
        let Some(OwnedMicroOp::Return(OwnedEffectSpec::Trap { payload, .. })) =
            malformed.ops.first_mut()
        else {
            panic!("trap terminal did not survive deserialization")
        };
        *payload = crate::TrapPayloadSpec::encoded_operand(crate::TrapImmediateRole::Vector, 0, 16);
        let malformed = ExecutableProgram::new(malformed).unwrap();
        let mut emitter = CountingEmitter::default();
        let error = run(&malformed, &mut emitter, &insn).unwrap_err();
        assert!(matches!(
            error,
            ExecutableRunError::Lift(crate::LiftError::MalformedSemantics(ref errors))
                if errors.contains(|kind| matches!(
                    kind,
                    crate::VerifyErrorKind::InvalidTrapPayload {
                        error: crate::ControlValidationError::TrapImmediateWidthMismatch {
                            expected: 16,
                            actual: 8,
                            ..
                        }
                    }
                ))
        ));
        assert_eq!(emitter.calls, 0);
        assert_eq!(emitter.instruction_boundaries, 0);

        let mut emitter = CountingEmitter::default();
        let error = run(&executable, &mut emitter, &memory_insn()).unwrap_err();
        assert!(matches!(
            error,
            ExecutableRunError::Lift(crate::LiftError::MalformedSemantics(ref errors))
                if errors.contains(|kind| matches!(
                    kind,
                    crate::VerifyErrorKind::ExpectedImmediateOperand { operand: 0 }
                ))
        ));
        assert_eq!(emitter.calls, 0);
        assert_eq!(emitter.instruction_boundaries, 0);

        static CONDITIONAL: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: Lit(1),
                    w: Lit(1),
                },
                Return(EffectSpec::ConditionalTrap {
                    cond: 0,
                    kind: crate::FaultKind::new(
                        "owned.#OF",
                        crate::FaultTrigger::Overflow,
                        crate::FaultClass::Trap,
                    ),
                    payload: crate::TrapPayloadSpec::implicit_vector(4),
                }),
            ],
        );
        let executable = ExecutableProgram::new(load(&CONDITIONAL)).unwrap();
        let mut emitter = CountingEmitter::default();
        let ExecutableControlEffect::ConditionalTrap {
            cond,
            kind,
            payload,
            fallthrough,
        } = run(&executable, &mut emitter, &immediate_insn()).unwrap()
        else {
            panic!("expected an owned conditional trap")
        };
        assert_ne!(cond, 0, "conditional trap retains its emitted predicate");
        assert_eq!(kind.name, "owned.#OF");
        assert_eq!(fallthrough, crate::ControlTarget::NextInstruction);
        let crate::TrapPayload::Immediate(vector) = payload else {
            panic!("implicit vector payload was lost")
        };
        assert_eq!(vector.value(), 4);
        assert_eq!(vector.source(), crate::TrapImmediateSource::Implicit);
    }

    #[test]
    fn authored_opaque_descriptor_round_trips_and_executes_once() {
        static PROGRAM: SemProgram = SemProgram::new(
            4,
            &[
                Const {
                    dst: 0,
                    val: Lit(1),
                    w: Lit(64),
                },
                Const {
                    dst: 1,
                    val: Lit(1),
                    w: Lit(1),
                },
                OpaqueIntrinsic {
                    dsts: &[2, 3],
                    args: &[0, 1],
                    w: Lit(80),
                    descriptor: crate::OpaqueIntrinsicTemplateRef::Borrowed(
                        crate::OpaqueIntrinsicSpecRef {
                            input_roles: &[
                                crate::OpaqueInputRole::Address,
                                crate::OpaqueInputRole::Predicate,
                            ],
                            ..crate::OpaqueIntrinsicSpecRef::pure("owned.opaque")
                        },
                    ),
                },
                Return(EffectSpec::FallThrough),
            ],
        );

        let json = serde_json::to_string(&PROGRAM).unwrap();
        let owned: OwnedProgram = serde_json::from_str(&json).unwrap();
        assert_eq!(json, serde_json::to_string(&owned).unwrap());
        let from_ron: OwnedProgram = ron::from_str(&ron::to_string(&owned).unwrap()).unwrap();
        assert_eq!(json, serde_json::to_string(&from_ron).unwrap());

        let executable = ExecutableProgram::new(owned.clone()).unwrap();
        let mut emitter = CountingEmitter::default();
        run(&executable, &mut emitter, &immediate_insn()).unwrap();
        assert_eq!(emitter.opaque.len(), 1);
        let descriptor = &emitter.opaque[0];
        assert_eq!(descriptor.identity.name, "owned.opaque");
        assert_eq!(descriptor.inputs[0].width, crate::OpaqueBitWidth::Exact(64));
        assert_eq!(descriptor.inputs[0].role, crate::OpaqueInputRole::Address);
        assert_eq!(descriptor.inputs[1].width, crate::OpaqueBitWidth::Exact(1));
        assert_eq!(descriptor.inputs[1].role, crate::OpaqueInputRole::Predicate);
        assert_eq!(
            descriptor
                .outputs
                .iter()
                .map(|output| output.bits)
                .collect::<Vec<_>>(),
            vec![80, 80]
        );

        let mut malformed = owned;
        let Some(super::OwnedMicroOp::OpaqueIntrinsic { descriptor, .. }) =
            malformed.ops.get_mut(2)
        else {
            panic!("structured opaque operation did not survive deserialization")
        };
        descriptor.input_roles.pop();
        let error = ExecutableProgram::new(malformed).unwrap_err();
        assert!(error.errors().contains(|kind| matches!(
            kind,
            crate::VerifyErrorKind::InvalidOpaqueIntrinsic {
                error: crate::OpaqueValidationError::InputContractArity {
                    declared: 1,
                    arguments: 2
                }
            }
        )));
    }

    #[test]
    fn clone_shares_storage_and_drop_reclaims_it() {
        static PROGRAM: SemProgram = SemProgram::new(0, &[Return(EffectSpec::FallThrough)]);
        let executable = ExecutableProgram::new(load(&PROGRAM)).unwrap();
        let weak = executable.downgrade();
        let cloned = executable.clone();
        assert!(executable.shares_storage_with(&cloned));
        assert_eq!(executable.strong_count(), 2);
        drop(executable);
        assert!(weak.upgrade().is_some());
        drop(cloned);
        assert!(
            weak.upgrade().is_none(),
            "owned program storage must be dropped"
        );
    }

    #[test]
    fn nested_repeat_programs_remain_executable_and_owned() {
        static BODY: SemProgram = SemProgram::new(0, &[Return(EffectSpec::FallThrough)]);
        static LATCH: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: Lit(0),
                    w: Lit(1),
                },
                Return(EffectSpec::LoopLatch { cond: 0 }),
            ],
        );
        static PROGRAM: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: Lit(1),
                    w: Lit(1),
                },
                Return(EffectSpec::Rep {
                    cond: 0,
                    body: &BODY,
                    latch: &LATCH,
                }),
            ],
        );
        let executable = ExecutableProgram::new(load(&PROGRAM)).unwrap();
        let mut emitter = CountingEmitter::default();
        let ExecutableControlEffect::Rep { body, latch, .. } =
            run(&executable, &mut emitter, &immediate_insn()).unwrap()
        else {
            panic!("expected owned repeat effect");
        };
        assert!(matches!(
            run_repeat(&body, &mut emitter, &immediate_insn()).unwrap(),
            ExecutableControlEffect::FallThrough
        ));
        assert!(matches!(
            run_repeat(&latch, &mut emitter, &immediate_insn()).unwrap(),
            ExecutableControlEffect::LoopLatch { .. }
        ));
        assert_eq!(emitter.instruction_boundaries, 1);
    }

    #[test]
    fn owned_repeat_predeclares_body_only_instruction_choice_at_root() {
        static REQUEST: ChoiceTemplate = ChoiceTemplate::new(
            ChoiceKind::Environment,
            ChoiceScope::InstructionExecution,
            Some(crate::ChoiceKey::new(0x77)),
            ChoiceDomain::Any,
        );
        static BODY: SemProgram = SemProgram::new(
            1,
            &[
                Choice {
                    dst: 0,
                    w: Lit(8),
                    request: REQUEST,
                },
                Return(EffectSpec::FallThrough),
            ],
        );
        static LATCH: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: Lit(0),
                    w: Lit(1),
                },
                Return(EffectSpec::LoopLatch { cond: 0 }),
            ],
        );
        static ROOT: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: Lit(1),
                    w: Lit(1),
                },
                Return(EffectSpec::Rep {
                    cond: 0,
                    body: &BODY,
                    latch: &LATCH,
                }),
            ],
        );

        let executable = ExecutableProgram::new(load(&ROOT)).unwrap();
        let mut emitter = CountingEmitter::default();
        let ExecutableControlEffect::Rep { body, .. } =
            run(&executable, &mut emitter, &immediate_insn()).unwrap()
        else {
            panic!("expected owned repeat effect");
        };
        assert_eq!(emitter.choices.len(), 1, "body choice must be hoisted");
        let predeclared = emitter.observed_runtime_choices[0].1;
        run_repeat(&body, &mut emitter, &immediate_insn()).unwrap();
        assert_eq!(emitter.instruction_boundaries, 1);
        assert_eq!(emitter.choices.len(), 1);
        assert_eq!(
            emitter.observed_runtime_choices.last().unwrap().1,
            predeclared
        );
    }

    #[test]
    fn owned_persistent_choice_incompatibility_rejects_before_emitter_mutation() {
        static REQUEST: ChoiceTemplate = ChoiceTemplate::new(
            ChoiceKind::ImplementationDefined,
            ChoiceScope::MachineProfile,
            Some(crate::ChoiceKey::new(0x88)),
            ChoiceDomain::Any,
        );
        static PROGRAM: SemProgram = SemProgram::new(
            2,
            &[
                Choice {
                    dst: 0,
                    w: DstWidth,
                    request: REQUEST,
                },
                Choice {
                    dst: 1,
                    w: HalfDst,
                    request: REQUEST,
                },
                Return(EffectSpec::FallThrough),
            ],
        );
        let executable = ExecutableProgram::new(load(&PROGRAM))
            .expect("dynamic widths require concrete compatibility admission");
        let mut emitter = CountingEmitter::default();
        let error = run(&executable, &mut emitter, &immediate_insn()).unwrap_err();
        assert!(matches!(
            error,
            ExecutableRunError::Lift(crate::LiftError::MalformedSemantics(ref errors))
                if errors.contains(|kind| matches!(
                    kind,
                    crate::VerifyErrorKind::IncompatiblePersistentChoice {
                        scope: ChoiceScope::MachineProfile,
                        key,
                    } if *key == crate::ChoiceKey::new(0x88)
                ))
        ));
        assert_eq!((emitter.calls, emitter.instruction_boundaries), (0, 0));
        assert!(emitter.predeclared_persistent.is_empty());
    }

    #[test]
    fn owned_repeat_persistent_choice_requires_environment_before_root_mutation() {
        static REQUEST: ChoiceTemplate = ChoiceTemplate::new(
            ChoiceKind::Environment,
            ChoiceScope::ExecutionSession,
            Some(crate::ChoiceKey::new(0x89)),
            ChoiceDomain::Any,
        );
        static BODY: SemProgram = SemProgram::new(
            1,
            &[
                Choice {
                    dst: 0,
                    w: Lit(8),
                    request: REQUEST,
                },
                Return(EffectSpec::FallThrough),
            ],
        );
        static LATCH: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: Lit(0),
                    w: Lit(1),
                },
                Return(EffectSpec::LoopLatch { cond: 0 }),
            ],
        );
        static ROOT: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: Lit(1),
                    w: Lit(1),
                },
                Return(EffectSpec::Rep {
                    cond: 0,
                    body: &BODY,
                    latch: &LATCH,
                }),
            ],
        );
        let executable = ExecutableProgram::new(load(&ROOT)).unwrap();
        let mut missing = CountingEmitter::default();
        assert!(matches!(
            run(&executable, &mut missing, &immediate_insn()),
            Err(ExecutableRunError::Lift(crate::LiftError::ChoiceBinding(
                crate::ChoiceBindingError::MissingEnvironment {
                    scope: ChoiceScope::ExecutionSession,
                    key,
                }
            ))) if key == crate::ChoiceKey::new(0x89)
        ));
        assert_eq!((missing.calls, missing.instruction_boundaries), (0, 0));
        assert!(missing.predeclared_persistent.is_empty());

        let mut supported = CountingEmitter {
            persistent_choices: true,
            ..CountingEmitter::default()
        };
        assert!(matches!(
            run(&executable, &mut supported, &immediate_insn()).unwrap(),
            ExecutableControlEffect::Rep { .. }
        ));
        assert_eq!(
            supported.predeclared_persistent,
            vec![(
                ChoiceScope::ExecutionSession,
                crate::ChoiceKey::new(0x89),
                8,
            )]
        );
        assert_eq!(supported.instruction_boundaries, 1);
    }

    #[test]
    fn owned_repeat_wrapper_rejects_stale_execution_without_mutation() {
        static BODY: SemProgram = SemProgram::new(0, &[Return(EffectSpec::FallThrough)]);
        static LATCH: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: Lit(0),
                    w: Lit(1),
                },
                Return(EffectSpec::LoopLatch { cond: 0 }),
            ],
        );
        static ROOT: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: Lit(1),
                    w: Lit(1),
                },
                Return(EffectSpec::Rep {
                    cond: 0,
                    body: &BODY,
                    latch: &LATCH,
                }),
            ],
        );
        static NEXT: SemProgram = SemProgram::new(0, &[Return(EffectSpec::FallThrough)]);

        let root = ExecutableProgram::new(load(&ROOT)).unwrap();
        let next = ExecutableProgram::new(load(&NEXT)).unwrap();
        let mut emitter = CountingEmitter::default();
        let ExecutableControlEffect::Rep { body, .. } =
            run(&root, &mut emitter, &immediate_insn()).unwrap()
        else {
            panic!("expected owned repeat effect");
        };
        run(&next, &mut emitter, &immediate_insn()).unwrap();
        let before = (emitter.calls, emitter.instruction_boundaries);
        assert!(matches!(
            run_repeat(&body, &mut emitter, &immediate_insn()),
            Err(ExecutableRunError::InactiveInstructionExecution)
        ));
        assert_eq!((emitter.calls, emitter.instruction_boundaries), before);
    }

    #[test]
    fn apply_writeback_executes_from_owned_storage() {
        static PROGRAM: SemProgram = SemProgram::new(
            0,
            &[ApplyWriteback { op: 0 }, Return(EffectSpec::FallThrough)],
        );
        let executable = ExecutableProgram::new(load(&PROGRAM)).unwrap();
        let mut emitter = CountingEmitter::default();
        run(&executable, &mut emitter, &memory_insn()).unwrap();
        assert_eq!(emitter.writes, 1);
    }

    #[test]
    fn concrete_rejection_happens_before_emission() {
        static PROGRAM: SemProgram = SemProgram::new(
            0,
            &[ApplyWriteback { op: 0 }, Return(EffectSpec::FallThrough)],
        );
        let executable = ExecutableProgram::new(load(&PROGRAM)).unwrap();
        let mut emitter = CountingEmitter::default();
        let error = run(&executable, &mut emitter, &immediate_insn()).unwrap_err();
        let super::ExecutableRunError::Lift(crate::LiftError::MalformedSemantics(errors)) = error
        else {
            panic!("expected a malformed-semantics error");
        };
        assert!(errors
            .contains(|kind| matches!(kind, crate::VerifyErrorKind::ExpectedMemoryOperand { .. })));
        assert_eq!(emitter.calls, 0);
        assert_eq!(emitter.instruction_boundaries, 0);
    }

    #[test]
    fn malformed_decoder_snapshot_is_rejected_before_owned_execution() {
        static PROGRAM: SemProgram = SemProgram::new(0, &[Return(EffectSpec::FallThrough)]);
        let executable = ExecutableProgram::new(load(&PROGRAM)).unwrap();
        let malformed = DummyInsn {
            operand: OperandView::MultiReg(Default::default()),
        };
        let mut emitter = CountingEmitter::default();
        let error = run(&executable, &mut emitter, &malformed).unwrap_err();
        assert!(matches!(
            error,
            super::ExecutableRunError::Lift(crate::LiftError::MalformedDecodedInput(
                crate::MalformedDecodedInput::EmptyRegisterList { operand: 0 }
            ))
        ));
        assert_eq!(emitter.calls, 0);
        assert_eq!(emitter.instruction_boundaries, 0);
    }

    #[test]
    fn resource_limits_reject_owned_program_at_construction() {
        static PROGRAM: SemProgram = SemProgram::new(0, &[Return(EffectSpec::FallThrough)]);
        let mut limits = crate::ResourceLimits::STANDARD;
        limits.program_ops = 0;
        let error = ExecutableProgram::with_limits(load(&PROGRAM), limits).unwrap_err();
        assert!(error
            .errors()
            .contains(|kind| matches!(kind, crate::VerifyErrorKind::LimitExceeded(_))));
    }

    #[test]
    fn semantic_sites_follow_nested_iterations_and_replace_terminal_state() {
        static PROGRAM: SemProgram = SemProgram::new(
            1,
            &[
                Unroll {
                    count: Lit(2),
                    body: &[StaticIf {
                        pred: crate::BuildPred::LaneEven,
                        then: &[Const {
                            dst: 0,
                            val: Lane,
                            w: Lit(8),
                        }],
                        els: &[Const {
                            dst: 0,
                            val: Lane,
                            w: Lit(8),
                        }],
                    }],
                },
                Return(EffectSpec::FallThrough),
            ],
        )
        .with_identity("test.nested")
        .with_revision(crate::SemanticProgramRevision::new(7));
        static IMPLICIT: SemProgram = SemProgram::new(0, &[]).with_identity("test.implicit");

        let owned = load(&PROGRAM);
        assert_eq!(owned.identity.as_deref(), Some("test.nested"));
        assert_eq!(owned.revision.get(), 7);
        let executable = ExecutableProgram::new(owned).unwrap();
        let implicit = ExecutableProgram::new(load(&IMPLICIT)).unwrap();
        let mut emitter = CountingEmitter::default();

        run(&executable, &mut emitter, &immediate_insn()).unwrap();
        assert!(emitter.active_site.is_none());
        assert_eq!(emitter.emission_sites.len(), 2);
        let first = emitter.emission_sites[0].as_ref().unwrap();
        assert_eq!(first.program().name(), "test.nested");
        assert_eq!(first.program().revision().get(), 7);
        assert_eq!(first.lane(), Some(0));
        assert_eq!(
            first.path(),
            &[
                crate::SemanticPathElement::Op(0),
                crate::SemanticPathElement::UnrollIteration(0),
                crate::SemanticPathElement::Op(0),
                crate::SemanticPathElement::Then,
                crate::SemanticPathElement::Op(0),
            ]
        );
        let second = emitter.emission_sites[1].as_ref().unwrap();
        assert_eq!(second.lane(), Some(1));
        assert_eq!(
            second.path(),
            &[
                crate::SemanticPathElement::Op(0),
                crate::SemanticPathElement::UnrollIteration(1),
                crate::SemanticPathElement::Op(0),
                crate::SemanticPathElement::Else,
                crate::SemanticPathElement::Op(0),
            ]
        );
        assert_eq!(
            emitter.terminal_site.as_ref().unwrap().path(),
            &[crate::SemanticPathElement::Op(1)]
        );

        run(&implicit, &mut emitter, &immediate_insn()).unwrap();
        assert!(emitter.active_site.is_none());
        let terminal = emitter.terminal_site.as_ref().unwrap();
        assert_eq!(terminal.program().name(), "test.implicit");
        assert_eq!(
            terminal.path(),
            &[crate::SemanticPathElement::ImplicitTerminal]
        );
    }

    #[test]
    fn constant_sites_distinguish_relocatable_and_non_relocatable_pc_inputs() {
        static PROGRAM: SemProgram = SemProgram::new(
            2,
            &[
                Const {
                    dst: 0,
                    val: Add(&NextAddr, &Lit(-4)),
                    w: Lit(64),
                },
                Const {
                    dst: 1,
                    val: Xor(&InsnAddr, &NextAddr),
                    w: Lit(64),
                },
                Return(EffectSpec::FallThrough),
            ],
        )
        .with_identity("test.pc-derived");
        let executable = ExecutableProgram::new(load(&PROGRAM)).unwrap();
        let mut emitter = CountingEmitter::default();

        run(&executable, &mut emitter, &immediate_insn()).unwrap();
        assert_eq!(emitter.emission_sites.len(), 2);
        assert_eq!(
            emitter.emission_sites[0]
                .as_ref()
                .unwrap()
                .pc_derived_constant(),
            Some(crate::PcDerivedConstantOrigin::relocatable(
                crate::ProgramCounterBase::NextInstructionAddress,
                0x1001,
                -4,
            ))
        );
        assert_eq!(
            emitter.emission_sites[1]
                .as_ref()
                .unwrap()
                .pc_derived_constant(),
            Some(crate::PcDerivedConstantOrigin::non_relocatable(
                crate::ProgramCounterDependencies::Both,
            ))
        );
    }
}
