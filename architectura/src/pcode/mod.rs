//! Experimental per-instruction raw P-Code export.
//!
//! Use a fresh [`PcodeEmitter`] for each checked lift. Pass its successful
//! [`SemanticControl`] to [`PcodeEmitter::finish`]. Discard the emitter on
//! lift failure. No partially emitted batch is observable. Values are local to
//! the originating emitter. Run a batch in order with fresh unique storage,
//! advancing the PC by the instruction length on fallthrough.
//!
//! [`Language::AARCH64_LE`] models a flat little-endian AArch64 guest. Memory
//! is ordinary byte-addressed RAM with no concurrent observer. The host checks
//! each access before transfer, faults atomically, and supplies the fault kind.
//! See `experiments/ghidra` for the precise restrictions and differential tests.

use crate::core::{
    ControlEffect, ControlTarget, Endian, RegisterDesc, RegisterId, ResourceLimits,
    SemanticControl, SemanticFidelity,
};
use smallvec::SmallVec;
use std::fmt;

mod control;
mod emitter;
mod memory;
#[cfg(test)]
mod tests;

/// Storage classes in a raw instruction. A RAM branch argument is a guest
/// address. A constant branch argument is relative to the branch's op index.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Space {
    Const,
    Unique,
    Register,
    Ram,
}

/// Byte range in the selected space, or an immediate in the constant space.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Varnode {
    pub space: Space,
    pub offset: u64,
    pub size_bytes: u8,
}

impl Varnode {
    pub const fn new(space: Space, offset: u64, size_bytes: u8) -> Self {
        Self {
            space,
            offset,
            size_bytes,
        }
    }
}

/// Supported subset with Ghidra's raw operation numbers.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum Opcode {
    Copy = 1,
    Load = 2,
    Store = 3,
    Branch = 4,
    Cbranch = 5,
    Branchind = 6,
    Call = 7,
    Callind = 8,
    Return = 10,
    IntEqual = 11,
    IntNotequal = 12,
    IntSless = 13,
    IntSlessequal = 14,
    IntLess = 15,
    IntLessequal = 16,
    IntZext = 17,
    IntSext = 18,
    IntAdd = 19,
    IntSub = 20,
    Int2comp = 24,
    IntNegate = 25,
    IntXor = 26,
    IntAnd = 27,
    IntOr = 28,
    IntLeft = 29,
    IntRight = 30,
    IntSright = 31,
    IntMult = 32,
    BoolNegate = 37,
    Subpiece = 63,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PcodeOp {
    pub opcode: Opcode,
    pub output: Option<Varnode>,
    pub inputs: SmallVec<[Varnode; 3]>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InstructionBatch {
    pub address: u64,
    pub length: u8,
    pub ops: Vec<PcodeOp>,
}

/// Pinned processor layout. The only supported layout is the AArch64 v8A
/// language from Ghidra 12.0.4. Verify the layout when changing a language.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Language {
    pub id: &'static str,
    pub endian: Endian,
    pub word_size: u8,
    pub address_bytes: u8,
    pub ram_space_id: u32,
}

impl Language {
    pub const AARCH64_LE: Self = Self {
        id: "AARCH64:LE:64:v8A",
        endian: Endian::Little,
        word_size: 1,
        address_bytes: 8,
        ram_space_id: 433,
    };

    /// Map low GPR slices and canonical byte predicates. The zero register
    /// has no backing storage.
    pub fn register(self, reg: RegisterDesc) -> Option<Varnode> {
        if self != Self::AARCH64_LE || reg.id.offset != 0 {
            return None;
        }
        let cid = reg.id.cid;
        let offset =
            if reg.id == RegisterId::physical(cid, 1) && matches!(reg.bits, 8 | 16 | 32 | 64) {
                match cid {
                    0..=30 => 0x4000 + 8 * u64::from(cid),
                    31 => 8,
                    _ => return None,
                }
            } else if reg.id == RegisterId::flag(cid, 1)
                && (0x80..=0x83).contains(&cid)
                && reg.bits == 1
            {
                0x100 + u64::from(cid - 0x80)
            } else {
                return None;
            };
        Some(Varnode::new(Space::Register, offset, bytes(reg.bits)))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ExportError {
    Unsupported(&'static str),
    Register(RegisterDesc),
    Width,
    InvalidControl,
    InstructionBoundary,
    OperationLimit,
}

impl fmt::Display for ExportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "raw P-Code export failed: {self:?}")
    }
}

impl std::error::Error for ExportError {}

/// Values retain their logical bit width independently from their storage.
/// Unused high bits are always zero at the emitter boundary.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Value {
    node: Varnode,
    bits: u16,
}

const fn bytes(bits: u16) -> u8 {
    bits.div_ceil(8) as u8
}

fn constant(value: u64, bits: u16) -> Varnode {
    Varnode::new(Space::Const, value & (u64::MAX >> (64 - bits)), bytes(bits))
}

/// Single-use, bounded staging buffer. Unsupported callbacks latch the first
/// error until finalization. Each register read is snapshotted before reuse.
pub struct PcodeEmitter {
    language: Language,
    ops: Vec<PcodeOp>,
    next_unique: u64,
    skips: Vec<(usize, usize)>,
    error: Option<ExportError>,
    began: bool,
    source: Option<u64>,
    mutated: bool,
    limit: usize,
}

impl PcodeEmitter {
    pub fn new(language: Language) -> Self {
        Self {
            language,
            ops: Vec::new(),
            next_unique: 0,
            skips: Vec::new(),
            error: (language != Language::AARCH64_LE)
                .then_some(ExportError::Unsupported("language")),
            began: false,
            source: None,
            mutated: false,
            limit: ResourceLimits::STANDARD.program_ops as usize,
        }
    }

    /// Further restrict the per-instruction output limit.
    pub fn with_op_limit(mut self, count: usize) -> Self {
        self.limit = self.limit.min(count);
        if self.ops.len() > self.limit {
            self.fail(ExportError::OperationLimit);
        }
        self
    }

    /// Consume the returned control using the same address and length as the
    /// decoder. Keep the provider's fidelity and any guest-policy assumptions
    /// alongside the result. A successful export only describes this lift.
    pub fn finish(
        mut self,
        address: u64,
        length: u8,
        control: SemanticControl<Value>,
    ) -> Result<InstructionBatch, ExportError> {
        if let Some(error) = self.error {
            return Err(error);
        }
        if length != 4 || !address.is_multiple_of(4) || self.source.is_some_and(|s| s != address) {
            return Err(ExportError::InstructionBoundary);
        }
        control
            .validate_with_widths(&ResourceLimits::STANDARD, |v| Some(v.bits))
            .map_err(|_| ExportError::InvalidControl)?;
        self.emit_control(address.wrapping_add(u64::from(length)), &control)?;
        if let Some(error) = self.error {
            return Err(error);
        }
        for (from, to) in self.skips {
            self.ops[from].inputs[0] = constant((to - from) as u64, 32);
        }
        Ok(InstructionBatch {
            address,
            length,
            ops: self.ops,
        })
    }

    /// Convenience for legacy providers. Use the same checked control path.
    pub fn finish_effect(
        self,
        address: u64,
        length: u8,
        control: ControlEffect<Value>,
    ) -> Result<InstructionBatch, ExportError> {
        if let Some(error) = self.error {
            return Err(error);
        }
        let control = control
            .into_unified(
                SemanticFidelity::UNKNOWN,
                None,
                &ResourceLimits::STANDARD,
                |v| Some(v.bits),
            )
            .map_err(|_| ExportError::InvalidControl)?;
        self.finish(address, length, control)
    }

    fn fail(&mut self, error: ExportError) -> Value {
        self.error.get_or_insert(error);
        Value {
            node: constant(0, 1),
            bits: 1,
        }
    }

    fn push(&mut self, opcode: Opcode, output: Option<Varnode>, inputs: &[Varnode]) {
        if self.error.is_some() {
            return;
        }
        if self.ops.len() >= self.limit {
            self.fail(ExportError::OperationLimit);
            return;
        }
        self.ops.push(PcodeOp {
            opcode,
            output,
            inputs: SmallVec::from_slice(inputs),
        });
    }

    fn unique(&mut self, bits: u16) -> Varnode {
        let node = Varnode::new(Space::Unique, self.next_unique, bytes(bits));
        self.next_unique += u64::from(node.size_bytes);
        node
    }

    fn op(&mut self, opcode: Opcode, bits: u16, inputs: &[Varnode]) -> Varnode {
        let out = self.unique(bits);
        self.push(opcode, Some(out), inputs);
        out
    }

    fn guarded(&mut self, cond: Value, body: impl FnOnce(&mut Self)) {
        if cond.bits != 1 {
            self.fail(ExportError::Width);
            return;
        }
        let skip = self.op(Opcode::BoolNegate, 1, &[cond.node]);
        let from = self.ops.len();
        self.push(Opcode::Cbranch, None, &[constant(0, 32), skip]);
        body(self);
        if self.error.is_none() {
            self.skips.push((from, self.ops.len()));
        }
    }
}
