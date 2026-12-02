//! Evaluation-stack normalization: from a CIL method body to instructions
//! over stable synthetic registers.
//!
//! CIL is a stack machine, and the type of every stack value is fixed by the
//! instruction that pushed it (ECMA-335 III.1.1, III.1.5). This pass runs a
//! worklist abstract interpretation of the type stack over the method's flat
//! control-flow graph, starting from the entry point and every exception
//! handler, and rewrites each reachable instruction so that:
//!
//! - every stack value at depth `d` is the register `STACK_REGISTER_BASE + d`
//!   at the width its type implies, so the same slot identity holds at every
//!   join and the generic CFG driver never sees a stack;
//! - every argument and local is a register in its own bank, unless its
//!   address is taken anywhere in the body, in which case every access to it
//!   is routed to frame memory instead;
//! - the instruction is named by a [`Route`], which fixes the concrete widths,
//!   extensions, and prefixes its ASEM program needs.
//!
//! Join points must agree on stack depth and on each slot's type, as the
//! specification requires of verifiable code (III.1.8.1.3). Code that
//! disagrees, overflows `MaxStack`, branches into the middle of an
//! instruction, or leaves values on the stack at `ret` is rejected with the
//! offending offset rather than guessed at. Instructions no path reaches are
//! not normalized; asking the decoder for one is an explicit failure.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::sync::Arc;

use architectura_core::decoder::{
    DecodeOutcome, DecodedInsn, Decoder, FlowClass, InsnView, NoDecodeState,
};
use architectura_core::operand::{DecodedImmediate, MemoryView, OperandView};
use architectura_core::register::RegisterDesc;
use architectura_core::{
    DecoderFailure, DecoderFailureKind, IrEmitter, LiftCtx, LiftError, ResourceLimits,
    SemanticControl, UnsupportedSemanticsReason,
};
use cildec::{HandlerKind, Token};
use fnet::{
    Code, DecoderOptions, FlowControl, Instruction, PrefixValidationError, PrefixValidationOptions,
    PrefixedInstruction,
};

use crate::cil::module::{CilMethodBody, CilModule, CilModuleError, Slot, StackType};
use crate::cil::route::{
    BinOp, BranchOp, CallKind, CmpOp, ConvTarget, Ext, MemKind, Route, ShiftOp, SlotLoad,
    SlotStore, MAX_CALL_ARGS, MAX_SWITCH_CASES, W,
};
use crate::cil::{generated, object_generated, scalar_generated};
use crate::cil::{
    pointer_bits, ARG_REGISTER_BASE, CIL_REGISTER_ARCH, LOCAL_REGISTER_BASE, SLOT_REGISTER_COUNT,
    STACK_REGISTER_BASE,
};

/// One value on the abstract evaluation stack.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StackEntry {
    /// Its stack type.
    pub ty: StackType,
    /// The width of the register that holds it.
    pub bits: u16,
}

/// Why a method body could not be normalized.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CilDecodeError {
    /// Per-method context could not be built.
    Module(CilModuleError),
    /// An instruction or prefix did not decode.
    Decode {
        /// IL offset.
        offset: u32,
        /// The fNET failure.
        error: fnet::DecodeError,
    },
    /// A decoded prefix has an invalid operand, target, or duplicate.
    Prefix {
        /// IL offset of the prefix sequence.
        offset: u32,
        /// The fNET prefix validation failure.
        error: PrefixValidationError,
    },
    /// A branch, `switch`, or handler target is not an instruction boundary.
    BranchTarget {
        /// IL offset of the instruction or clause naming the target.
        offset: u32,
        /// The target.
        target: u32,
    },
    /// An instruction pops from an empty stack.
    StackUnderflow {
        /// IL offset.
        offset: u32,
    },
    /// The stack grows past the body's `MaxStack` or the register bank.
    StackOverflow {
        /// IL offset.
        offset: u32,
        /// The depth reached.
        depth: usize,
        /// The declared limit.
        max_stack: u16,
    },
    /// Two paths reach an instruction with different stacks, or the stack is
    /// not in the state the instruction requires.
    StackMismatch {
        /// IL offset.
        offset: u32,
        /// What disagreed.
        detail: &'static str,
    },
    /// An instruction's operands have types it does not accept.
    TypeMismatch {
        /// IL offset.
        offset: u32,
        /// The opcode.
        opcode: Code,
        /// What was wrong.
        detail: &'static str,
    },
    /// An argument or local index is outside the method's declared slots.
    SlotIndex {
        /// IL offset.
        offset: u32,
        /// The index used.
        index: u16,
        /// The declared count.
        count: usize,
    },
    /// The body is valid but exceeds a limit this crate authors routes for.
    Unsupported {
        /// IL offset.
        offset: u32,
        /// What exceeded the limit.
        detail: String,
    },
}

impl fmt::Display for CilDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Module(error) => write!(f, "{error}"),
            Self::Decode { offset, error } => write!(f, "IL_{offset:04x}: {error}"),
            Self::Prefix { offset, error } => write!(f, "IL_{offset:04x}: {error}"),
            Self::BranchTarget { offset, target } => write!(
                f,
                "IL_{offset:04x}: target IL_{target:04x} is not an instruction boundary"
            ),
            Self::StackUnderflow { offset } => write!(f, "IL_{offset:04x}: stack underflow"),
            Self::StackOverflow {
                offset,
                depth,
                max_stack,
            } => write!(
                f,
                "IL_{offset:04x}: stack depth {depth} exceeds MaxStack {max_stack}"
            ),
            Self::StackMismatch { offset, detail } => write!(f, "IL_{offset:04x}: {detail}"),
            Self::TypeMismatch {
                offset,
                opcode,
                detail,
            } => write!(f, "IL_{offset:04x}: {}: {detail}", opcode.name()),
            Self::SlotIndex {
                offset,
                index,
                count,
            } => write!(
                f,
                "IL_{offset:04x}: slot index {index} is outside the {count} declared"
            ),
            Self::Unsupported { offset, detail } => write!(f, "IL_{offset:04x}: {detail}"),
        }
    }
}

impl std::error::Error for CilDecodeError {}

impl From<CilModuleError> for CilDecodeError {
    fn from(error: CilModuleError) -> Self {
        Self::Module(error)
    }
}

/// Semantic prefixes attached to a normalized instruction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CilPrefixes {
    /// Type token carried by `constrained.`.
    pub constrained: Option<Token>,
    /// Whether `volatile.` is present.
    pub volatile: bool,
    /// Alignment carried by `unaligned.`.
    pub unaligned: Option<u8>,
    /// Whether `tail.` is present.
    pub tail: bool,
    /// Whether `readonly.` is present.
    pub readonly: bool,
    /// Raw `no.` mask: type, range, and null checks use bits 0, 1, and 2.
    pub no: u8,
}

impl CilPrefixes {
    /// Whether this instruction has no semantic prefixes.
    pub const fn is_empty(&self) -> bool {
        self.constrained.is_none()
            && !self.volatile
            && self.unaligned.is_none()
            && !self.tail
            && !self.readonly
            && self.no == 0
    }

    fn from_decoded(folded: &PrefixedInstruction<'_>) -> Self {
        let mut prefixes = Self::default();
        for prefix in folded.prefixes() {
            match prefix.code() {
                Code::Constrained => {
                    prefixes.constrained =
                        prefix.metadata_token().map(|token| Token(token.value()));
                }
                Code::Volatile => prefixes.volatile = true,
                Code::Unaligned => prefixes.unaligned = prefix.immediate_u8(),
                Code::Tail => prefixes.tail = true,
                Code::Readonly => prefixes.readonly = true,
                Code::No => prefixes.no = prefix.immediate_u8().unwrap_or(0),
                _ => unreachable!("fNET only groups semantic prefixes"),
            }
        }
        prefixes
    }
}

// Array Address methods are represented by a MemberRef whose owner is an
// array TypeSpec. Supply that metadata to fNET's readonly. prefix validator.
struct ArrayAddressResolver<'m, 'a>(&'m CilModule<'a>);

impl fnet::PrefixMetadataResolver for ArrayAddressResolver<'_, '_> {
    fn is_array_address_method(&self, token: fnet::MetadataToken) -> Option<bool> {
        use cildec::{TableId, Type, TypeSpecSig};
        let token = Token(token.value());
        if token.table() != Some(TableId::MemberRef) {
            return Some(false);
        }
        let member = self.0.tables().member_ref(token.rid()).ok()?;
        let name = self.0.metadata().strings().str_opt(member.name)?;
        if name != "Address" || member.class.table() != Some(TableId::TypeSpec) {
            return Some(false);
        }
        let owner = self.0.tables().type_spec(member.class.rid()).ok()?;
        let signature = self.0.metadata().blobs().get(owner.signature).ok()?;
        let owner = TypeSpecSig::parse(signature).ok()?;
        Some(matches!(
            owner.type_.unwrap_modifiers(),
            Type::Array(..) | Type::SzArray(..)
        ))
    }
}

fn validate_runtime_prefixes(
    folded: &PrefixedInstruction<'_>,
    code: &[u8],
    resolver: &dyn fnet::PrefixMetadataResolver,
) -> Result<(), PrefixValidationError> {
    let result =
        folded.validate_prefixes_with_resolver(PrefixValidationOptions::Runtime, Some(resolver));
    // Keep accepting redundant no. bits on typed array operations, as the
    // previous frontend did. fNET checks each bit against the exact target;
    // those operations need no type check, so suppressing it is redundant.
    // Revalidate the other prefixes rather than swallowing their errors.
    if !matches!(result, Err(PrefixValidationError::InvalidTarget { prefix: Code::No, target })
        if (0x90..=0xa4).contains(&target.value()))
    {
        return result;
    }
    let mut without_no = Vec::new();
    let mut seen_no = false;
    for prefix in folded.prefixes() {
        if prefix.code() == Code::No {
            if seen_no {
                return Err(PrefixValidationError::DuplicatePrefix(Code::No));
            }
            seen_no = true;
            if !matches!(prefix.immediate_u8(), Some(1..=7)) {
                return Err(PrefixValidationError::InvalidOperand(Code::No));
            }
        } else {
            without_no.extend_from_slice(prefix.bytes());
        }
    }
    without_no.extend_from_slice(folded.instruction.bytes());
    // The validator only needs the following opcode for tail-call placement.
    if let Some(next) = code.get(folded.instruction.offset() + folded.instruction.len()) {
        without_no.push(*next);
    }
    fnet::Decoder::new(&without_no, 0, DecoderOptions::ECMA335)
        .decode_prefixed()
        .validate_prefixes_with_resolver(PrefixValidationOptions::Runtime, Some(resolver))
}

/// One normalized instruction.
#[derive(Clone, Debug)]
pub struct CilInsn {
    offset: u32,
    address: u64,
    byte_len: usize,
    route: Route,
    operands: Vec<OperandView>,
    width: u16,
    flow: FlowClass,
    opcode: Code,
    prefixes: CilPrefixes,
    depth_in: u16,
    synthetic: bool,
}

impl CilInsn {
    /// Whether this instruction was synthesized by the normalizer rather
    /// than decoded from the body: a step of a `leave` chain, placed at an
    /// address just past the body's code.
    pub const fn is_synthetic(&self) -> bool {
        self.synthetic
    }

    /// The IL offset of the first byte, prefixes included.
    pub const fn offset(&self) -> u32 {
        self.offset
    }

    /// The ASEM route.
    pub const fn route(&self) -> Route {
        self.route
    }

    /// The normalized operands, in the order `route.rs` documents.
    pub fn operands(&self) -> &[OperandView] {
        &self.operands
    }

    /// The exact opcode as encoded.
    pub const fn opcode(&self) -> Code {
        self.opcode
    }

    /// The prefixes that were folded into this instruction.
    pub const fn prefixes(&self) -> &CilPrefixes {
        &self.prefixes
    }

    /// The evaluation-stack depth on entry.
    pub const fn depth_in(&self) -> u16 {
        self.depth_in
    }
}

impl InsnView for CilInsn {
    fn operand_count(&self) -> usize {
        self.operands.len()
    }

    fn operand(&self, i: usize) -> OperandView {
        self.operands[i].clone()
    }

    fn operand_width(&self) -> u16 {
        self.width
    }

    fn flow_control(&self) -> FlowClass {
        self.flow
    }

    fn byte_len(&self) -> usize {
        self.byte_len
    }

    fn address(&self) -> u64 {
        self.address
    }

    fn next_address(&self) -> u64 {
        self.address + self.byte_len as u64
    }
}

impl DecodedInsn for CilInsn {
    type Mnemonic = Route;

    fn mnemonic(&self) -> Self::Mnemonic {
        self.route
    }
}

/// Which argument or local a frame cell holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum FrameSlot {
    /// An argument by `ldarg` index.
    Arg(u16),
    /// A local by `ldloc` index.
    Local(u16),
}

/// One address-taken argument or local, spilled to frame memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameCell {
    /// Which slot.
    pub slot: FrameSlot,
    /// Byte offset from the method's frame base.
    pub offset: u32,
    /// Bytes reserved.
    pub bytes: u32,
}

/// One exception-handling clause of a method, with absolute addresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExceptionRegion {
    /// The clause as decoded, with IL offsets.
    pub clause: cildec::ExceptionHandler,
    /// Absolute address of the first protected instruction.
    pub try_start: u64,
    /// Absolute address one past the protected range.
    pub try_end: u64,
    /// Absolute address of the handler's first instruction.
    pub handler: u64,
    /// Absolute address of the filter's first instruction, for a filter clause.
    pub filter: Option<u64>,
}

impl ExceptionRegion {
    /// Whether `address` is inside the protected range.
    pub fn protects(&self, address: u64) -> bool {
        (self.try_start..self.try_end).contains(&address)
    }

    /// Whether this is a `finally` handler, which a `leave` runs.
    pub fn is_finally(&self) -> bool {
        matches!(self.clause.kind, HandlerKind::Finally)
    }
}

/// A normalized method body.
#[derive(Clone, Debug)]
pub struct CilFunction {
    instructions: Vec<CilInsn>,
    by_address: BTreeMap<u64, usize>,
    code_base: u64,
    code_len: usize,
    synthetic_len: usize,
    method: Token,
    unreachable: Vec<u32>,
    frame: Vec<FrameCell>,
    max_depth: u16,
    regions: Vec<ExceptionRegion>,
}

impl CilFunction {
    /// Normalizes an admitted body.
    pub fn normalize(
        module: &CilModule<'_>,
        body: &CilMethodBody<'_>,
    ) -> Result<Self, CilDecodeError> {
        Normalizer::new(module, body)?.run()
    }

    /// Every reachable instruction, in IL order.
    pub fn instructions(&self) -> &[CilInsn] {
        &self.instructions
    }

    /// The instruction starting at an absolute address, prefixes included.
    pub fn instruction_at(&self, address: u64) -> Option<&CilInsn> {
        self.by_address
            .get(&address)
            .and_then(|index| self.instructions.get(*index))
    }

    /// The instruction starting at an IL offset.
    pub fn instruction_at_offset(&self, offset: u32) -> Option<&CilInsn> {
        self.instruction_at(self.code_base + u64::from(offset))
    }

    /// The absolute address of IL offset 0: the body's code RVA.
    pub const fn code_base(&self) -> u64 {
        self.code_base
    }

    /// The code size in bytes.
    pub const fn code_len(&self) -> usize {
        self.code_len
    }

    /// The `MethodDef` token this body belongs to.
    pub const fn method(&self) -> Token {
        self.method
    }

    /// IL offsets of instructions that no path from the entry or a handler
    /// reaches. They are not normalized.
    pub fn unreachable_offsets(&self) -> &[u32] {
        &self.unreachable
    }

    /// The address-taken arguments and locals and their frame layout.
    pub fn frame(&self) -> &[FrameCell] {
        &self.frame
    }

    /// The deepest evaluation stack any instruction sees on entry.
    pub const fn max_depth(&self) -> u16 {
        self.max_depth
    }

    /// The exception-handling clauses, innermost first as the table orders
    /// them (II.25.4.6), with absolute addresses.
    pub fn exception_regions(&self) -> &[ExceptionRegion] {
        &self.regions
    }

    /// The addresses only an exceptional edge reaches: every handler and
    /// filter entry. Pass them as the CFG driver's additional entries so the
    /// handlers become blocks of the same function.
    pub fn handler_entries(&self) -> Vec<u64> {
        let mut entries: Vec<u64> = self
            .regions
            .iter()
            .flat_map(|region| [Some(region.handler), region.filter])
            .flatten()
            .collect();
        entries.sort_unstable();
        entries.dedup();
        entries
    }

    /// The longest instruction in bytes: what an image reader must serve at
    /// every address so the CFG driver can validate instruction lengths.
    pub fn max_instruction_bytes(&self) -> usize {
        self.instructions
            .iter()
            .map(|insn| insn.byte_len)
            .max()
            .unwrap_or(1)
            .max(1)
    }

    /// Every address this function's instructions occupy, the synthesized
    /// leave-chain steps included: the CFG driver's address range.
    pub fn address_range(&self) -> std::ops::Range<u64> {
        self.code_base..self.code_base + (self.code_len + self.synthetic_len) as u64
    }
}

/// Decoder adapter for a normalized method. The generic CFG driver can call
/// it at any branch target because every reachable target already has its
/// normalized stack-slot identity.
#[derive(Clone)]
pub struct CilDecoder {
    function: Arc<CilFunction>,
}

impl CilDecoder {
    /// Wraps a normalized function.
    pub fn new(function: CilFunction) -> Self {
        Self {
            function: Arc::new(function),
        }
    }

    /// The normalized function.
    pub fn function(&self) -> &CilFunction {
        &self.function
    }
}

impl Decoder for CilDecoder {
    type Insn = CilInsn;
    type State = NoDecodeState;

    fn decode(
        &self,
        bytes: &[u8],
        address: u64,
        _context: &architectura_core::DecodeContext<Self::State>,
    ) -> Result<DecodeOutcome<Self::Insn, Self::State>, DecoderFailure> {
        self.function
            .instruction_at(address)
            .cloned()
            .map(DecodeOutcome::unchanged)
            .ok_or_else(|| {
                let detail = match u32::try_from(address.wrapping_sub(self.function.code_base)) {
                    Ok(offset) if self.function.unreachable.contains(&offset) => {
                        "address is an instruction no path reaches; it was not normalized"
                    }
                    _ => "address is not an instruction in the normalized CIL method",
                };
                DecoderFailure::new(DecoderFailureKind::NoInstruction, address, bytes.len())
                    .with_detail(detail)
            })
    }
}

/// Lift one normalized CIL instruction through its generated ASEM program.
pub fn lift<E: IrEmitter>(
    ctx: &mut LiftCtx<E>,
    insn: &CilInsn,
) -> Result<SemanticControl<E::Value>, LiftError> {
    lift_with_limits(ctx, insn, &ResourceLimits::STANDARD)
}

/// Lift under caller-selected resource limits.
pub fn lift_with_limits<E: IrEmitter>(
    ctx: &mut LiftCtx<E>,
    insn: &CilInsn,
    limits: &ResourceLimits,
) -> Result<SemanticControl<E::Value>, LiftError> {
    let name = insn.route.to_string();
    let (name, program) = program_for(&name).ok_or_else(|| {
        LiftError::unsupported(&*name, UnsupportedSemanticsReason::MissingProgram)
    })?;
    let entry = architectura_core::SemEntry::nop(name).program(program);
    architectura_core::run_program_with_limits(program, ctx, insn, &entry, limits)
}

/// The generated ASEM programs, keyed by route name, with the name interned
/// so the dispatch entry can carry it as a `&'static str`.
///
/// The route vocabulary is finite (it is the closed `Route` enum over a
/// bounded call arity), so interning leaks at most one string per route.
fn program_for(route: &str) -> Option<(&'static str, &'static architectura_core::SemProgram)> {
    use std::collections::BTreeSet;
    use std::sync::{Mutex, OnceLock};
    static NAMES: OnceLock<Mutex<BTreeSet<&'static str>>> = OnceLock::new();

    let program = generated::program_for(route)
        .or_else(|| scalar_generated::program_for(route))
        .or_else(|| object_generated::program_for(route))?;
    let mut names = NAMES
        .get_or_init(|| Mutex::new(BTreeSet::new()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let name = match names.get(route) {
        Some(name) => *name,
        None => {
            let leaked: &'static str = Box::leak(route.to_owned().into_boxed_str());
            names.insert(leaked);
            leaked
        }
    };
    Some((name, program))
}

// ---------------------------------------------------------------------------

struct Normalizer<'m, 'a> {
    module: &'m CilModule<'a>,
    body: &'m CilMethodBody<'a>,
    ptr: u16,
    max_stack: u16,
    code_base: u64,
    method: Token,
    raw: Vec<PrefixedInstruction<'a>>,
    by_offset: BTreeMap<u32, usize>,
    args: Vec<StackEntry>,
    locals: Vec<StackEntry>,
    arg_slots: Vec<Slot<'a>>,
    local_slots: Vec<Slot<'a>>,
    frame: BTreeMap<FrameSlot, FrameCell>,
    regions: Vec<ExceptionRegion>,
}

/// Where the next instruction's stack comes from.
struct Step {
    insn: CilInsn,
    successors: Vec<(u32, Vec<StackEntry>)>,
}

fn reg(base: u32, index: u32, bits: u16) -> OperandView {
    OperandView::Register(RegisterDesc::physical(
        base + index,
        CIL_REGISTER_ARCH,
        bits,
    ))
}

fn stack_reg_desc(depth: usize, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(STACK_REGISTER_BASE + depth as u32, CIL_REGISTER_ARCH, bits)
}

fn stack_reg(depth: usize, bits: u16) -> OperandView {
    OperandView::Register(stack_reg_desc(depth, bits))
}

fn imm(value: u64, bits: u16) -> OperandView {
    OperandView::Immediate(
        DecodedImmediate::try_from_u64(value, bits).expect("normalizer immediates fit their width"),
    )
}

fn imm32(value: u32) -> OperandView {
    imm(u64::from(value), 32)
}

fn token(value: Token) -> OperandView {
    imm32(value.value())
}

fn flow_of(flow: FlowControl, route: Route) -> FlowClass {
    match route {
        Route::Call {
            kind: CallKind::Callvirt | CallKind::Calli,
            tail: false,
            ..
        } => FlowClass::IndirectCall,
        Route::Call { tail: true, .. } | Route::Jmp { .. } => FlowClass::Return,
        Route::Switch { cases: 0 } => FlowClass::IndirectBranch,
        Route::Switch { .. } => FlowClass::ConditionalBranch,
        _ => match flow {
            FlowControl::Next | FlowControl::Meta => FlowClass::Sequential,
            FlowControl::Branch => FlowClass::UnconditionalBranch,
            FlowControl::CondBranch => FlowClass::ConditionalBranch,
            FlowControl::Call => FlowClass::Call,
            FlowControl::Return => FlowClass::Return,
            FlowControl::Throw => FlowClass::Exception,
            FlowControl::Break => FlowClass::Interrupt,
        },
    }
}

impl<'m, 'a> Normalizer<'m, 'a> {
    fn new(module: &'m CilModule<'a>, body: &'m CilMethodBody<'a>) -> Result<Self, CilDecodeError> {
        let ptr = pointer_bits(body.method.mode).expect("admitted body has a valid mode");
        let mut raw = Vec::new();
        let mut by_offset = BTreeMap::new();
        let mut decoder = fnet::Decoder::new(body.body.code, 0, DecoderOptions::ECMA335);
        while decoder.can_decode() {
            let folded = decoder.decode_prefixed();
            if decoder.last_error() != fnet::DecodeError::None {
                return Err(CilDecodeError::Decode {
                    offset: if decoder.last_error() == fnet::DecodeError::MissingInstruction {
                        folded.offset() as u32
                    } else {
                        folded.instruction.offset() as u32
                    },
                    error: decoder.last_error(),
                });
            }
            validate_runtime_prefixes(&folded, body.body.code, &ArrayAddressResolver(module))
                .map_err(|error| CilDecodeError::Prefix {
                    offset: folded.offset() as u32,
                    error,
                })?;
            let index = raw.len();
            by_offset.insert(folded.offset() as u32, index);
            // A branch to the opcode after its prefixes lands on the same
            // instruction; the specification treats prefix and opcode as one.
            by_offset
                .entry(folded.instruction.offset() as u32)
                .or_insert(index);
            raw.push(folded);
        }

        let entry_of = |slot: &Slot<'_>| entry_of_slot(slot, ptr);
        let args: Vec<StackEntry> = body.method.args.iter().map(entry_of).collect();
        let locals: Vec<StackEntry> = body.locals.iter().map(entry_of).collect();
        for (count, what) in [(args.len(), "arguments"), (locals.len(), "locals")] {
            if count > usize::from(SLOT_REGISTER_COUNT) {
                return Err(CilDecodeError::Unsupported {
                    offset: 0,
                    detail: format!("{count} {what} exceed the {SLOT_REGISTER_COUNT}-slot bank"),
                });
            }
        }

        let code_base = u64::from(body.body.code_rva);
        let regions = body
            .body
            .exception_handlers
            .iter()
            .map(|clause| ExceptionRegion {
                clause: *clause,
                try_start: code_base + u64::from(clause.try_offset),
                try_end: code_base + u64::from(clause.try_end()),
                handler: code_base + u64::from(clause.handler_offset),
                filter: match clause.kind {
                    HandlerKind::Filter { filter_offset } => {
                        Some(code_base + u64::from(filter_offset))
                    }
                    _ => None,
                },
            })
            .collect();
        let mut normalizer = Self {
            module,
            body,
            ptr,
            max_stack: body.body.max_stack,
            code_base,
            method: body.method.token,
            raw,
            by_offset,
            args,
            locals,
            arg_slots: body.method.args.clone(),
            local_slots: body.locals.clone(),
            frame: BTreeMap::new(),
            regions,
        };
        normalizer.scan_escapes()?;
        Ok(normalizer)
    }

    /// Marks every argument and local whose address is taken. Their accesses
    /// go to frame memory, because a managed pointer into a register cannot
    /// alias later loads and stores through it.
    fn scan_escapes(&mut self) -> Result<(), CilDecodeError> {
        let mut escaping = BTreeSet::new();
        for folded in &self.raw {
            let insn = &folded.instruction;
            let slot = match (insn.code().canonical(), insn.variable_index()) {
                (Code::Ldarga, Some(index)) => FrameSlot::Arg(index),
                (Code::Ldloca, Some(index)) => FrameSlot::Local(index),
                _ => continue,
            };
            self.check_slot_index(insn.offset() as u32, slot)?;
            escaping.insert(slot);
        }
        let mut offset = 0u32;
        for slot in escaping {
            let entry = self.slot_entry(slot);
            let bytes = (u32::from(entry.bits.max(self.ptr)) / 8).next_multiple_of(8);
            self.frame.insert(
                slot,
                FrameCell {
                    slot,
                    offset,
                    bytes,
                },
            );
            offset += bytes;
        }
        Ok(())
    }

    fn check_slot_index(&self, offset: u32, slot: FrameSlot) -> Result<(), CilDecodeError> {
        let (index, count) = match slot {
            FrameSlot::Arg(index) => (index, self.args.len()),
            FrameSlot::Local(index) => (index, self.locals.len()),
        };
        if usize::from(index) >= count {
            return Err(CilDecodeError::SlotIndex {
                offset,
                index,
                count,
            });
        }
        Ok(())
    }

    fn slot_entry(&self, slot: FrameSlot) -> StackEntry {
        match slot {
            FrameSlot::Arg(index) => self.args[usize::from(index)],
            FrameSlot::Local(index) => self.locals[usize::from(index)],
        }
    }

    fn slot_decl(&self, slot: FrameSlot) -> &Slot<'a> {
        match slot {
            FrameSlot::Arg(index) => &self.arg_slots[usize::from(index)],
            FrameSlot::Local(index) => &self.local_slots[usize::from(index)],
        }
    }

    fn slot_register(&self, slot: FrameSlot) -> OperandView {
        let entry = self.slot_entry(slot);
        match slot {
            FrameSlot::Arg(index) => reg(ARG_REGISTER_BASE, u32::from(index), entry.bits),
            FrameSlot::Local(index) => reg(LOCAL_REGISTER_BASE, u32::from(index), entry.bits),
        }
    }

    fn boundary(&self, offset: u32, target: u32) -> Result<usize, CilDecodeError> {
        self.by_offset
            .get(&target)
            .copied()
            .ok_or(CilDecodeError::BranchTarget { offset, target })
    }

    fn run(self) -> Result<CilFunction, CilDecodeError> {
        let count = self.raw.len();
        let mut states: Vec<Option<Vec<StackEntry>>> = vec![None; count];
        let mut results: Vec<Option<CilInsn>> = vec![None; count];
        let mut worklist = VecDeque::new();

        let mut seed = |index: usize, stack: Vec<StackEntry>| {
            states[index] = Some(stack);
            worklist.push_back(index);
        };
        if count > 0 {
            seed(0, Vec::new());
        }
        let exception = StackEntry {
            ty: StackType::ObjectRef,
            bits: self.ptr,
        };
        for handler in &self.body.body.exception_handlers {
            let (entry_stack, filter) = match handler.kind {
                HandlerKind::Catch(_) => (vec![exception], None),
                HandlerKind::Filter { filter_offset } => (vec![exception], Some(filter_offset)),
                HandlerKind::Finally | HandlerKind::Fault => (Vec::new(), None),
                // `HandlerKind` is not exhaustive across `cildec` releases.
                #[allow(unreachable_patterns)]
                _ => (Vec::new(), None),
            };
            let index = self.boundary(handler.handler_offset, handler.handler_offset)?;
            seed(index, entry_stack);
            if let Some(filter) = filter {
                let index = self.boundary(filter, filter)?;
                seed(index, vec![exception]);
            }
        }

        let mut max_depth = 0usize;
        while let Some(index) = worklist.pop_front() {
            let stack = states[index]
                .clone()
                .expect("queued instruction has a state");
            max_depth = max_depth.max(stack.len());
            let step = self.transfer(index, stack)?;
            results[index] = Some(step.insn);
            for (target, incoming) in step.successors {
                let offset = self.raw[index].offset() as u32;
                let successor = self.boundary(offset, target)?;
                match &mut states[successor] {
                    None => {
                        states[successor] = Some(incoming);
                        worklist.push_back(successor);
                    }
                    Some(existing) => {
                        if merge(existing, &incoming, target)? {
                            worklist.push_back(successor);
                        }
                    }
                }
            }
        }

        let mut instructions = Vec::new();
        let mut by_address = BTreeMap::new();
        let mut unreachable = Vec::new();
        for (index, result) in results.into_iter().enumerate() {
            let folded = &self.raw[index];
            match result {
                Some(insn) => {
                    let position = instructions.len();
                    by_address.insert(insn.address, position);
                    if folded.instruction.offset() as u32 != folded.offset() as u32 {
                        by_address.insert(
                            self.code_base + folded.instruction.offset() as u64,
                            position,
                        );
                    }
                    instructions.push(insn);
                }
                None => unreachable.push(folded.offset() as u32),
            }
        }

        // A `leave` that exits `finally` handlers becomes a chain: the leave
        // itself calls the innermost handler with the first synthetic step as
        // its continuation, each step calls the next handler, and the last
        // step is the jump. Steps are one-byte instructions just past the
        // body's code so that fallthrough addressing links them.
        let code_len = self.body.body.code_size();
        let mut synthetic_len = 0usize;
        for position in 0..instructions.len() {
            let insn = &instructions[position];
            if insn.route != Route::Leave || insn.synthetic {
                continue;
            }
            let Some(OperandView::Immediate(target)) = insn.operands.first() else {
                continue;
            };
            let target = target.limbs().first().copied().unwrap_or(0);
            let handlers: Vec<u64> = self
                .regions
                .iter()
                .filter(|region| {
                    region.is_finally() && region.protects(insn.address) && !region.protects(target)
                })
                .map(|region| region.handler)
                .collect();
            if handlers.is_empty() {
                continue;
            }
            let (leave_offset, leave_opcode, leave_len, leave_address) =
                (insn.offset(), insn.opcode(), insn.byte_len, insn.address);
            let step = |offset: u32, address: u64, route, operands, flow, synthetic| CilInsn {
                offset,
                address,
                byte_len: if synthetic { 1 } else { leave_len },
                route,
                operands,
                width: 32,
                flow,
                opcode: leave_opcode,
                prefixes: CilPrefixes::default(),
                depth_in: 0,
                synthetic,
            };
            let mut step_address = self.code_base + (code_len + synthetic_len) as u64;
            instructions[position] = step(
                leave_offset,
                leave_address,
                Route::LeaveCall,
                vec![imm(handlers[0], 64), imm(step_address, 64)],
                FlowClass::Call,
                false,
            );
            for handler in handlers.iter().skip(1) {
                let next = step_address + 1;
                by_address.insert(step_address, instructions.len());
                instructions.push(step(
                    (code_len + synthetic_len) as u32,
                    step_address,
                    Route::LeaveCall,
                    vec![imm(*handler, 64), imm(next, 64)],
                    FlowClass::Call,
                    true,
                ));
                synthetic_len += 1;
                step_address = next;
            }
            by_address.insert(step_address, instructions.len());
            instructions.push(step(
                (code_len + synthetic_len) as u32,
                step_address,
                Route::Leave,
                vec![imm(target, 64)],
                FlowClass::UnconditionalBranch,
                true,
            ));
            synthetic_len += 1;
        }

        Ok(CilFunction {
            instructions,
            by_address,
            code_base: self.code_base,
            code_len,
            synthetic_len,
            method: self.method,
            unreachable,
            frame: self.frame.into_values().collect(),
            max_depth: u16::try_from(max_depth).unwrap_or(u16::MAX),
            regions: self.regions,
        })
    }

    // -- the transfer function ------------------------------------------------

    fn transfer(&self, index: usize, stack: Vec<StackEntry>) -> Result<Step, CilDecodeError> {
        let folded = &self.raw[index];
        let insn = &folded.instruction;
        let offset = folded.offset() as u32;
        let next = folded.next_ip() as u32;
        let depth_in = u16::try_from(stack.len()).unwrap_or(u16::MAX);
        let mut frame = Frame {
            stack,
            operands: Vec::new(),
            offset,
            opcode: insn.code(),
            max_stack: self.max_stack,
            ptr: self.ptr,
        };
        let prefixes = CilPrefixes::from_decoded(folded);
        let volatile = prefixes.volatile;
        let canonical = insn.code().canonical();

        // Successors default to fallthrough; control instructions replace it.
        let mut successors: Option<Vec<u32>> = None;
        let mut leave_target: Option<u32> = None;

        let route = match canonical {
            Code::Nop => Route::Nop,
            Code::Break => Route::Break,

            Code::Ldarg | Code::Ldloc => {
                let slot = self.var_slot(canonical, insn, offset)?;
                let decl = self.slot_decl(slot);
                let entry = self.slot_entry(slot);
                let load = slot_load(decl, entry, self.ptr)
                    .ok_or_else(|| frame.mismatch("slot type has no load route"))?;
                let dst = frame.push(entry)?;
                frame.operands.push(stack_reg(dst, entry.bits));
                match self.frame.get(&slot) {
                    Some(cell) => {
                        frame.operands.push(imm32(cell.offset));
                        frame.operands.push(token(self.method));
                        Route::LdFrame(load)
                    }
                    None => {
                        frame.operands.push(self.slot_register(slot));
                        Route::LdSlot(load)
                    }
                }
            }
            Code::Starg | Code::Stloc => {
                let slot = self.var_slot(canonical, insn, offset)?;
                let decl = self.slot_decl(slot);
                let entry = self.slot_entry(slot);
                let (src, value) = frame.pop()?;
                let store = slot_store(decl, entry, value, self.ptr)
                    .ok_or_else(|| frame.mismatch("value type does not match the slot"))?;
                match self.frame.get(&slot) {
                    Some(cell) => {
                        frame.operands.push(stack_reg(src, value.bits));
                        frame.operands.push(imm32(cell.offset));
                        frame.operands.push(token(self.method));
                        Route::StFrame(store)
                    }
                    None => {
                        frame.operands.push(self.slot_register(slot));
                        frame.operands.push(stack_reg(src, value.bits));
                        Route::StSlot(store)
                    }
                }
            }
            Code::Ldarga | Code::Ldloca => {
                let slot = self.var_slot(canonical, insn, offset)?;
                let cell = self.frame[&slot];
                let dst = frame.push(StackEntry {
                    ty: StackType::ManagedPointer,
                    bits: self.ptr,
                })?;
                frame.operands.push(stack_reg(dst, self.ptr));
                frame.operands.push(imm32(cell.offset));
                frame.operands.push(token(self.method));
                Route::FrameAddr
            }

            Code::Ldnull => {
                let dst = frame.push(StackEntry {
                    ty: StackType::ObjectRef,
                    bits: self.ptr,
                })?;
                frame.operands.push(stack_reg(dst, self.ptr));
                Route::LdNull
            }
            Code::LdcI4 => {
                let Some(value) = insn.immediate_i32() else {
                    return Err(frame.mismatch("ldc.i4 without an int32 operand"));
                };
                let dst = frame.push(StackEntry {
                    ty: StackType::Int32,
                    bits: 32,
                })?;
                frame.operands.push(stack_reg(dst, 32));
                frame.operands.push(imm(u64::from(value as u32), 32));
                Route::LdcI32
            }
            Code::LdcI8 => {
                let Some(value) = insn.immediate_i64() else {
                    return Err(frame.mismatch("ldc.i8 without an int64 operand"));
                };
                let dst = frame.push(StackEntry {
                    ty: StackType::Int64,
                    bits: 64,
                })?;
                frame.operands.push(stack_reg(dst, 64));
                frame.operands.push(imm(value as u64, 64));
                Route::LdcI64
            }
            Code::LdcR4 => {
                let Some(value) = insn.immediate_f32_bits() else {
                    return Err(frame.mismatch("ldc.r4 without a float32 operand"));
                };
                let dst = frame.push(StackEntry {
                    ty: StackType::Float,
                    bits: 64,
                })?;
                frame.operands.push(stack_reg(dst, 64));
                frame.operands.push(imm(u64::from(value), 32));
                Route::LdcR4
            }
            Code::LdcR8 => {
                let Some(value) = insn.immediate_f64_bits() else {
                    return Err(frame.mismatch("ldc.r8 without a float64 operand"));
                };
                let dst = frame.push(StackEntry {
                    ty: StackType::Float,
                    bits: 64,
                })?;
                frame.operands.push(stack_reg(dst, 64));
                frame.operands.push(imm(value, 64));
                Route::LdcR8
            }

            Code::Dup => {
                let (src, value) = frame.pop()?;
                frame.push(value)?;
                let dst = frame.push(value)?;
                frame.operands.push(stack_reg(dst, value.bits));
                frame.operands.push(stack_reg(src, value.bits));
                Route::Dup(w_any(value, self.ptr))
            }
            Code::Pop => {
                let (src, value) = frame.pop()?;
                frame.operands.push(stack_reg(src, value.bits));
                Route::Pop
            }

            Code::Add
            | Code::Sub
            | Code::Mul
            | Code::Div
            | Code::DivUn
            | Code::Rem
            | Code::RemUn
            | Code::And
            | Code::Or
            | Code::Xor
            | Code::AddOvf
            | Code::AddOvfUn
            | Code::SubOvf
            | Code::SubOvfUn
            | Code::MulOvf
            | Code::MulOvfUn => {
                let op = bin_op(canonical);
                let (rhs_i, rhs) = frame.pop()?;
                let (lhs_i, lhs) = frame.pop()?;
                let (result, w, ext) = binary_result(op, lhs, rhs, self.ptr)
                    .map_err(|detail| frame.mismatch(detail))?;
                let dst = frame.push(result)?;
                frame.operands.push(stack_reg(dst, result.bits));
                frame.operands.push(stack_reg(lhs_i, lhs.bits));
                frame.operands.push(stack_reg(rhs_i, rhs.bits));
                Route::Binary(op, w, ext)
            }
            Code::Shl | Code::Shr | Code::ShrUn => {
                let op = match canonical {
                    Code::Shl => ShiftOp::Shl,
                    Code::Shr => ShiftOp::Shr,
                    _ => ShiftOp::ShrUn,
                };
                let (count_i, count) = frame.pop()?;
                let (value_i, value) = frame.pop()?;
                let w = w_int(value, self.ptr)
                    .ok_or_else(|| frame.mismatch("shift of a non-integer"))?;
                let count_w = w_int(count, self.ptr)
                    .ok_or_else(|| frame.mismatch("shift count is not an integer"))?;
                let dst = frame.push(value)?;
                frame.operands.push(stack_reg(dst, value.bits));
                frame.operands.push(stack_reg(value_i, value.bits));
                frame.operands.push(stack_reg(count_i, count.bits));
                Route::Shift(op, w, count_w)
            }
            Code::Neg => {
                let (src, value) = frame.pop()?;
                let w =
                    w_of(value, self.ptr).ok_or_else(|| frame.mismatch("neg of a non-numeric"))?;
                let dst = frame.push(value)?;
                frame.operands.push(stack_reg(dst, value.bits));
                frame.operands.push(stack_reg(src, value.bits));
                Route::Neg(w)
            }
            Code::Not => {
                let (src, value) = frame.pop()?;
                let w =
                    w_int(value, self.ptr).ok_or_else(|| frame.mismatch("not of a non-integer"))?;
                let dst = frame.push(value)?;
                frame.operands.push(stack_reg(dst, value.bits));
                frame.operands.push(stack_reg(src, value.bits));
                Route::Not(w)
            }
            Code::Ceq | Code::Cgt | Code::CgtUn | Code::Clt | Code::CltUn => {
                let op = match canonical {
                    Code::Ceq => CmpOp::Ceq,
                    Code::Cgt => CmpOp::Cgt,
                    Code::CgtUn => CmpOp::CgtUn,
                    Code::Clt => CmpOp::Clt,
                    _ => CmpOp::CltUn,
                };
                let (rhs_i, rhs) = frame.pop()?;
                let (lhs_i, lhs) = frame.pop()?;
                let (w, ext) = compare_operands(lhs, rhs, self.ptr)
                    .map_err(|detail| frame.mismatch(detail))?;
                let dst = frame.push(StackEntry {
                    ty: StackType::Int32,
                    bits: 32,
                })?;
                frame.operands.push(stack_reg(dst, 32));
                frame.operands.push(stack_reg(lhs_i, lhs.bits));
                frame.operands.push(stack_reg(rhs_i, rhs.bits));
                Route::Compare(op, w, ext)
            }

            Code::ConvI1
            | Code::ConvI2
            | Code::ConvI4
            | Code::ConvI8
            | Code::ConvR4
            | Code::ConvR8
            | Code::ConvU4
            | Code::ConvU8
            | Code::ConvU2
            | Code::ConvU1
            | Code::ConvI
            | Code::ConvU
            | Code::ConvRUn
            | Code::ConvOvfI1
            | Code::ConvOvfU1
            | Code::ConvOvfI2
            | Code::ConvOvfU2
            | Code::ConvOvfI4
            | Code::ConvOvfU4
            | Code::ConvOvfI8
            | Code::ConvOvfU8
            | Code::ConvOvfI
            | Code::ConvOvfU
            | Code::ConvOvfI1Un
            | Code::ConvOvfI2Un
            | Code::ConvOvfI4Un
            | Code::ConvOvfI8Un
            | Code::ConvOvfU1Un
            | Code::ConvOvfU2Un
            | Code::ConvOvfU4Un
            | Code::ConvOvfU8Un
            | Code::ConvOvfIUn
            | Code::ConvOvfUUn => {
                let (to, ovf, un, native) = conv_target(canonical, self.ptr);
                let (src, value) = frame.pop()?;
                let from = w_of(value, self.ptr)
                    .ok_or_else(|| frame.mismatch("conversion of a non-numeric value"))?;
                let result = match to.result() {
                    W::W32 => StackEntry {
                        ty: if native {
                            StackType::NativeInt
                        } else {
                            StackType::Int32
                        },
                        bits: 32,
                    },
                    W::W64 => StackEntry {
                        ty: if native {
                            StackType::NativeInt
                        } else {
                            StackType::Int64
                        },
                        bits: 64,
                    },
                    W::F => StackEntry {
                        ty: StackType::Float,
                        bits: 64,
                    },
                };
                let dst = frame.push(result)?;
                frame.operands.push(stack_reg(dst, result.bits));
                frame.operands.push(stack_reg(src, value.bits));
                Route::Conv { from, to, ovf, un }
            }
            Code::Ckfinite => {
                let (src, value) = frame.pop()?;
                if !matches!(value.ty, StackType::Float | StackType::Unknown) {
                    return Err(frame.mismatch("ckfinite of a non-float"));
                }
                let dst = frame.push(value)?;
                frame.operands.push(stack_reg(dst, value.bits));
                frame.operands.push(stack_reg(src, value.bits));
                Route::Ckfinite
            }

            Code::LdindI1
            | Code::LdindU1
            | Code::LdindI2
            | Code::LdindU2
            | Code::LdindI4
            | Code::LdindU4
            | Code::LdindI8
            | Code::LdindI
            | Code::LdindR4
            | Code::LdindR8
            | Code::LdindRef => {
                let kind = ldind_kind(canonical, self.ptr);
                self.load_through(&mut frame, kind)?;
                Route::Ldind(kind, volatile)
            }
            Code::StindRef
            | Code::StindI1
            | Code::StindI2
            | Code::StindI4
            | Code::StindI8
            | Code::StindR4
            | Code::StindR8
            | Code::StindI => {
                let kind = stind_kind(canonical, self.ptr);
                self.store_through(&mut frame, kind)?;
                Route::Stind(kind, volatile)
            }
            Code::Ldobj => {
                let kind = self.type_kind(insn, &frame)?;
                self.load_through(&mut frame, kind)?;
                frame.operands.push(token(operand_token(insn)));
                Route::Ldobj(kind, volatile)
            }
            Code::Stobj => {
                let kind = self.type_kind(insn, &frame)?;
                self.store_through(&mut frame, kind)?;
                frame.operands.push(token(operand_token(insn)));
                Route::Stobj(kind, volatile)
            }
            Code::Cpobj => {
                let kind = self.type_kind(insn, &frame)?;
                let (src_i, src) = frame.pop_address()?;
                let (dst_i, dst) = frame.pop_address()?;
                frame.operands.push(stack_reg(dst_i, dst.bits));
                frame.operands.push(stack_reg(src_i, src.bits));
                frame.operands.push(token(operand_token(insn)));
                Route::Cpobj(kind)
            }
            Code::Initobj => {
                let kind = self.type_kind(insn, &frame)?;
                let (dst_i, dst) = frame.pop_address()?;
                frame.operands.push(stack_reg(dst_i, dst.bits));
                frame.operands.push(token(operand_token(insn)));
                Route::Initobj(kind)
            }

            Code::Ldfld => {
                let field = self.field_kind(insn)?;
                let (obj_i, obj) = frame.pop()?;
                let entry = entry_of_kind(field.0, field.1, self.ptr);
                let dst = frame.push(entry)?;
                frame.operands.push(stack_reg(dst, entry.bits));
                frame.operands.push(stack_reg(obj_i, obj.bits));
                frame.operands.push(token(operand_token(insn)));
                // III.4.10: the receiver may be a reference, a pointer, or a
                // value type instance. The last is an opaque handle here.
                match obj.ty {
                    StackType::ValueType | StackType::Unknown => Route::LdfldValue(field.0),
                    _ => Route::Ldfld(field.0, volatile),
                }
            }
            Code::Ldflda => {
                let (obj_i, obj) = frame.pop()?;
                let ty = if obj.ty == StackType::NativeInt {
                    StackType::NativeInt
                } else {
                    StackType::ManagedPointer
                };
                let dst = frame.push(StackEntry { ty, bits: self.ptr })?;
                frame.operands.push(stack_reg(dst, self.ptr));
                frame.operands.push(stack_reg(obj_i, obj.bits));
                frame.operands.push(token(operand_token(insn)));
                Route::Ldflda
            }
            Code::Stfld => {
                let field = self.field_kind(insn)?;
                let (value_i, value) = frame.pop()?;
                check_store(field.0, value).map_err(|d| frame.mismatch(d))?;
                let (obj_i, obj) = frame.pop()?;
                frame.operands.push(stack_reg(obj_i, obj.bits));
                frame.operands.push(stack_reg(value_i, value.bits));
                frame.operands.push(token(operand_token(insn)));
                Route::Stfld(field.0, volatile)
            }
            Code::Ldsfld => {
                let field = self.field_kind(insn)?;
                let entry = entry_of_kind(field.0, field.1, self.ptr);
                let dst = frame.push(entry)?;
                frame.operands.push(stack_reg(dst, entry.bits));
                frame.operands.push(token(operand_token(insn)));
                Route::Ldsfld(field.0, volatile)
            }
            Code::Ldsflda => {
                let dst = frame.push(StackEntry {
                    ty: StackType::ManagedPointer,
                    bits: self.ptr,
                })?;
                frame.operands.push(stack_reg(dst, self.ptr));
                frame.operands.push(token(operand_token(insn)));
                Route::Ldsflda
            }
            Code::Stsfld => {
                let field = self.field_kind(insn)?;
                let (value_i, value) = frame.pop()?;
                check_store(field.0, value).map_err(|d| frame.mismatch(d))?;
                frame.operands.push(stack_reg(value_i, value.bits));
                frame.operands.push(token(operand_token(insn)));
                Route::Stsfld(field.0, volatile)
            }

            Code::Ldlen => {
                let (arr_i, arr) = frame.pop_object()?;
                let dst = frame.push(StackEntry {
                    ty: StackType::NativeInt,
                    bits: self.ptr,
                })?;
                frame.operands.push(stack_reg(dst, self.ptr));
                frame.operands.push(stack_reg(arr_i, arr.bits));
                Route::Ldlen
            }
            Code::Newarr => {
                let (len_i, len) = frame.pop_int()?;
                let dst = frame.push(StackEntry {
                    ty: StackType::ObjectRef,
                    bits: self.ptr,
                })?;
                frame.operands.push(stack_reg(dst, self.ptr));
                frame.operands.push(stack_reg(len_i, len.bits));
                frame.operands.push(token(operand_token(insn)));
                Route::Newarr
            }
            Code::LdelemI1
            | Code::LdelemU1
            | Code::LdelemI2
            | Code::LdelemU2
            | Code::LdelemI4
            | Code::LdelemU4
            | Code::LdelemI8
            | Code::LdelemI
            | Code::LdelemR4
            | Code::LdelemR8
            | Code::LdelemRef
            | Code::Ldelem => {
                let (kind, ty) = if canonical == Code::Ldelem {
                    self.type_kind_and_stack(insn, &frame)?
                } else {
                    let kind = ldelem_kind(canonical, self.ptr);
                    (kind, stack_type_of_kind(kind, canonical))
                };
                let (index_i, index) = frame.pop_int()?;
                let (arr_i, arr) = frame.pop_object()?;
                let entry = entry_of_kind(kind, ty, self.ptr);
                let dst = frame.push(entry)?;
                frame.operands.push(stack_reg(dst, entry.bits));
                frame.operands.push(stack_reg(arr_i, arr.bits));
                frame.operands.push(stack_reg(index_i, index.bits));
                frame.operands.push(token(operand_token(insn)));
                Route::Ldelem(kind)
            }
            Code::StelemI
            | Code::StelemI1
            | Code::StelemI2
            | Code::StelemI4
            | Code::StelemI8
            | Code::StelemR4
            | Code::StelemR8
            | Code::StelemRef
            | Code::Stelem => {
                let kind = if canonical == Code::Stelem {
                    self.type_kind(insn, &frame)?
                } else {
                    stelem_kind(canonical, self.ptr)
                };
                let (value_i, value) = frame.pop()?;
                check_store(kind, value).map_err(|d| frame.mismatch(d))?;
                let (index_i, index) = frame.pop_int()?;
                let (arr_i, arr) = frame.pop_object()?;
                frame.operands.push(stack_reg(arr_i, arr.bits));
                frame.operands.push(stack_reg(index_i, index.bits));
                frame.operands.push(stack_reg(value_i, value.bits));
                frame.operands.push(token(operand_token(insn)));
                Route::Stelem(kind)
            }
            Code::Ldelema => {
                let (index_i, index) = frame.pop_int()?;
                let (arr_i, arr) = frame.pop_object()?;
                let dst = frame.push(StackEntry {
                    ty: StackType::ManagedPointer,
                    bits: self.ptr,
                })?;
                frame.operands.push(stack_reg(dst, self.ptr));
                frame.operands.push(stack_reg(arr_i, arr.bits));
                frame.operands.push(stack_reg(index_i, index.bits));
                frame.operands.push(token(operand_token(insn)));
                Route::Ldelema
            }

            Code::Br => {
                let target = branch_target(insn, &frame)?;
                frame.operands.push(self.address_imm(target));
                successors = Some(vec![target]);
                Route::Br
            }
            Code::Brfalse | Code::Brtrue => {
                let target = branch_target(insn, &frame)?;
                let (cond_i, cond) = frame.pop()?;
                let w = w_int(cond, self.ptr).ok_or_else(|| {
                    frame.mismatch("branch condition is not an integer or reference")
                })?;
                frame.operands.push(stack_reg(cond_i, cond.bits));
                frame.operands.push(self.address_imm(target));
                successors = Some(vec![target, next]);
                Route::BrCond {
                    when_true: canonical == Code::Brtrue,
                    w,
                }
            }
            Code::Beq
            | Code::Bge
            | Code::Bgt
            | Code::Ble
            | Code::Blt
            | Code::BneUn
            | Code::BgeUn
            | Code::BgtUn
            | Code::BleUn
            | Code::BltUn => {
                let op = branch_op(canonical);
                let target = branch_target(insn, &frame)?;
                let (rhs_i, rhs) = frame.pop()?;
                let (lhs_i, lhs) = frame.pop()?;
                let (w, ext) = compare_operands(lhs, rhs, self.ptr)
                    .map_err(|detail| frame.mismatch(detail))?;
                frame.operands.push(stack_reg(lhs_i, lhs.bits));
                frame.operands.push(stack_reg(rhs_i, rhs.bits));
                frame.operands.push(self.address_imm(target));
                successors = Some(vec![target, next]);
                Route::BrCmp(op, w, ext)
            }
            Code::Switch => {
                let Some(targets) = insn.switch_targets() else {
                    return Err(frame.mismatch("switch without a jump table"));
                };
                let (sel_i, sel) = frame.pop_int()?;
                frame.operands.push(stack_reg(sel_i, sel.bits));
                let mut all = Vec::with_capacity(targets.len() + 1);
                for target in targets {
                    let target = target_offset(target, offset)?;
                    frame.operands.push(self.address_imm(target));
                    all.push(target);
                }
                all.push(next);
                successors = Some(all);
                let cases = match targets.len() {
                    1..=MAX_SWITCH_CASES => targets.len() as u8,
                    _ => 0,
                };
                Route::Switch { cases }
            }

            Code::Call | Code::Callvirt | Code::Newobj | Code::Calli => {
                let (kind, shape) = match canonical {
                    Code::Calli => (
                        CallKind::Calli,
                        self.module
                            .calli_shape(operand_token(insn), self.body.method.mode)?,
                    ),
                    _ => {
                        let kind = match canonical {
                            Code::Call => CallKind::Call,
                            Code::Callvirt => CallKind::Callvirt,
                            _ => CallKind::Newobj,
                        };
                        (
                            kind,
                            self.module
                                .method_shape(operand_token(insn), self.body.method.mode)?,
                        )
                    }
                };
                let param_count = shape.signature.param_count();
                let mut inputs = param_count;
                // `calli` also pops its function pointer; `newobj` supplies
                // its own `this`.
                let extra = match kind {
                    CallKind::Calli => true,
                    CallKind::Newobj => false,
                    CallKind::Call | CallKind::Callvirt => shape.has_implicit_this,
                };
                inputs += usize::from(extra);
                if inputs > MAX_CALL_ARGS {
                    return Err(CilDecodeError::Unsupported {
                        offset,
                        detail: format!(
                            "call consumes {inputs} stack values; the route limit is {MAX_CALL_ARGS}"
                        ),
                    });
                }
                let depth = frame.stack.len();
                if inputs > depth {
                    return Err(CilDecodeError::StackUnderflow { offset });
                }
                let first = depth - inputs;
                let consumed: Vec<StackEntry> = frame.stack.drain(first..).collect();

                let result = match kind {
                    CallKind::Newobj => Some(match shape.owner_is_value_type {
                        Some(true) => StackEntry {
                            ty: StackType::ValueType,
                            bits: self.ptr,
                        },
                        Some(false) => StackEntry {
                            ty: StackType::ObjectRef,
                            bits: self.ptr,
                        },
                        None => StackEntry {
                            ty: StackType::Unknown,
                            bits: self.ptr,
                        },
                    }),
                    _ => shape.ret.as_ref().map(|slot| entry_of_slot(slot, self.ptr)),
                };
                let tail = prefixes.tail;
                if let Some(result) = result {
                    let dst = frame.push(result)?;
                    frame.operands.push(stack_reg(dst, result.bits));
                }
                for (i, entry) in consumed.iter().enumerate() {
                    frame.operands.push(stack_reg(first + i, entry.bits));
                }
                frame.operands.push(token(operand_token(insn)));
                let direct = match kind {
                    CallKind::Callvirt | CallKind::Calli => true,
                    CallKind::Call | CallKind::Newobj => {
                        match self.module.method_code_rva(operand_token(insn))? {
                            Some(rva) => {
                                frame.operands.push(imm(u64::from(rva), 64));
                                true
                            }
                            None => false,
                        }
                    }
                };
                if let Some(constrained) = prefixes.constrained {
                    frame.operands.push(token(constrained));
                }
                // A `tail. call` never returns here, and its route's flow
                // says so. The `ret` that III.2.4 requires immediately after
                // it is still typed against the post-call stack, exactly as
                // the verifier does, so the fallthrough successor is kept.
                Route::Call {
                    kind,
                    args: inputs as u8,
                    ret: result.is_some(),
                    tail,
                    constrained: prefixes.constrained.is_some(),
                    direct,
                }
            }
            Code::Jmp => {
                if !frame.stack.is_empty() {
                    return Err(frame.stack_error("jmp requires an empty stack"));
                }
                frame.operands.push(token(operand_token(insn)));
                let direct = match self.module.method_code_rva(operand_token(insn))? {
                    Some(rva) => {
                        frame.operands.push(imm(u64::from(rva), 64));
                        true
                    }
                    None => false,
                };
                successors = Some(Vec::new());
                Route::Jmp { direct }
            }
            Code::Ret => {
                let returns = !self.body.method.signature.return_type.is_void();
                if returns {
                    let (src, value) = frame.pop()?;
                    frame.operands.push(stack_reg(src, value.bits));
                }
                if !frame.stack.is_empty() {
                    return Err(frame.stack_error("ret leaves values on the stack"));
                }
                successors = Some(Vec::new());
                Route::Ret(returns)
            }

            Code::Throw => {
                let (obj_i, obj) = frame.pop_object()?;
                frame.operands.push(stack_reg(obj_i, obj.bits));
                successors = Some(Vec::new());
                Route::Throw
            }
            Code::Rethrow => {
                successors = Some(Vec::new());
                Route::Rethrow
            }
            Code::Leave => {
                let target = branch_target(insn, &frame)?;
                frame.operands.push(self.address_imm(target));
                // `leave` empties the evaluation stack (III.3.43).
                frame.stack.clear();
                leave_target = Some(target);
                successors = Some(vec![target]);
                Route::Leave
            }
            Code::Endfinally => {
                if !frame.stack.is_empty() {
                    return Err(frame.stack_error("endfinally requires an empty stack"));
                }
                successors = Some(Vec::new());
                Route::Endfinally
            }
            Code::Endfilter => {
                let (src, value) = frame.pop_int()?;
                frame.operands.push(stack_reg(src, value.bits));
                if !frame.stack.is_empty() {
                    return Err(frame.stack_error("endfilter leaves values on the stack"));
                }
                successors = Some(Vec::new());
                Route::Endfilter
            }

            Code::Ldstr => {
                let Some(us) = insn.metadata_token() else {
                    return Err(frame.mismatch("ldstr without a string token"));
                };
                let dst = frame.push(StackEntry {
                    ty: StackType::ObjectRef,
                    bits: self.ptr,
                })?;
                frame.operands.push(stack_reg(dst, self.ptr));
                frame.operands.push(imm32(us.value()));
                Route::Ldstr
            }
            Code::Ldtoken => {
                let dst = frame.push(StackEntry {
                    ty: StackType::ValueType,
                    bits: self.ptr,
                })?;
                frame.operands.push(stack_reg(dst, self.ptr));
                frame.operands.push(token(operand_token(insn)));
                Route::Ldtoken
            }
            Code::Ldftn => {
                let dst = frame.push(StackEntry {
                    ty: StackType::NativeInt,
                    bits: self.ptr,
                })?;
                frame.operands.push(stack_reg(dst, self.ptr));
                frame.operands.push(token(operand_token(insn)));
                let direct = match self.module.method_code_rva(operand_token(insn))? {
                    Some(rva) => {
                        frame.operands.push(imm(u64::from(rva), 64));
                        true
                    }
                    None => false,
                };
                Route::Ldftn { direct }
            }
            Code::Ldvirtftn => {
                let (obj_i, obj) = frame.pop_object()?;
                let dst = frame.push(StackEntry {
                    ty: StackType::NativeInt,
                    bits: self.ptr,
                })?;
                frame.operands.push(stack_reg(dst, self.ptr));
                frame.operands.push(stack_reg(obj_i, obj.bits));
                frame.operands.push(token(operand_token(insn)));
                Route::Ldvirtftn
            }
            Code::Box => {
                let (src, value) = frame.pop()?;
                let dst = frame.push(StackEntry {
                    ty: StackType::ObjectRef,
                    bits: self.ptr,
                })?;
                frame.operands.push(stack_reg(dst, self.ptr));
                frame.operands.push(stack_reg(src, value.bits));
                frame.operands.push(token(operand_token(insn)));
                Route::Box
            }
            Code::Unbox => {
                let (obj_i, obj) = frame.pop_object()?;
                let dst = frame.push(StackEntry {
                    ty: StackType::ManagedPointer,
                    bits: self.ptr,
                })?;
                frame.operands.push(stack_reg(dst, self.ptr));
                frame.operands.push(stack_reg(obj_i, obj.bits));
                frame.operands.push(token(operand_token(insn)));
                Route::Unbox
            }
            Code::UnboxAny => {
                let (kind, ty) = self.type_kind_and_stack(insn, &frame)?;
                let (obj_i, obj) = frame.pop_object()?;
                let entry = entry_of_kind(kind, ty, self.ptr);
                let dst = frame.push(entry)?;
                frame.operands.push(stack_reg(dst, entry.bits));
                frame.operands.push(stack_reg(obj_i, obj.bits));
                frame.operands.push(token(operand_token(insn)));
                Route::UnboxAny(kind)
            }
            Code::Castclass | Code::Isinst => {
                let (obj_i, obj) = frame.pop_object()?;
                let dst = frame.push(StackEntry {
                    ty: StackType::ObjectRef,
                    bits: self.ptr,
                })?;
                frame.operands.push(stack_reg(dst, self.ptr));
                frame.operands.push(stack_reg(obj_i, obj.bits));
                frame.operands.push(token(operand_token(insn)));
                if canonical == Code::Castclass {
                    Route::Castclass
                } else {
                    Route::Isinst
                }
            }
            Code::Sizeof => {
                let dst = frame.push(StackEntry {
                    ty: StackType::Int32,
                    bits: 32,
                })?;
                frame.operands.push(stack_reg(dst, 32));
                frame.operands.push(token(operand_token(insn)));
                Route::Sizeof
            }
            Code::Localloc => {
                let (size_i, size) = frame.pop_int()?;
                if !frame.stack.is_empty() {
                    return Err(frame.stack_error("localloc requires an otherwise empty stack"));
                }
                let dst = frame.push(StackEntry {
                    ty: StackType::NativeInt,
                    bits: self.ptr,
                })?;
                frame.operands.push(stack_reg(dst, self.ptr));
                frame.operands.push(stack_reg(size_i, size.bits));
                Route::Localloc
            }
            Code::Mkrefany => {
                let (ptr_i, ptr) = frame.pop_address()?;
                let dst = frame.push(StackEntry {
                    ty: StackType::ValueType,
                    bits: self.ptr * 2,
                })?;
                frame.operands.push(stack_reg(dst, self.ptr * 2));
                frame.operands.push(stack_reg(ptr_i, ptr.bits));
                frame.operands.push(token(operand_token(insn)));
                Route::Mkrefany
            }
            Code::Refanyval => {
                let (src, value) = frame.pop()?;
                let dst = frame.push(StackEntry {
                    ty: StackType::ManagedPointer,
                    bits: self.ptr,
                })?;
                frame.operands.push(stack_reg(dst, self.ptr));
                frame.operands.push(stack_reg(src, value.bits));
                frame.operands.push(token(operand_token(insn)));
                Route::Refanyval
            }
            Code::Refanytype => {
                let (src, value) = frame.pop()?;
                let dst = frame.push(StackEntry {
                    ty: StackType::ValueType,
                    bits: self.ptr,
                })?;
                frame.operands.push(stack_reg(dst, self.ptr));
                frame.operands.push(stack_reg(src, value.bits));
                Route::Refanytype
            }
            Code::Arglist => {
                let dst = frame.push(StackEntry {
                    ty: StackType::ValueType,
                    bits: self.ptr,
                })?;
                frame.operands.push(stack_reg(dst, self.ptr));
                Route::Arglist
            }
            Code::Cpblk => {
                let (n_i, n) = frame.pop_int()?;
                let (src_i, src) = frame.pop_address()?;
                let (dst_i, dst) = frame.pop_address()?;
                frame.operands.push(stack_reg(dst_i, dst.bits));
                frame.operands.push(stack_reg(src_i, src.bits));
                frame.operands.push(stack_reg(n_i, n.bits));
                Route::Cpblk(volatile)
            }
            Code::Initblk => {
                let (n_i, n) = frame.pop_int()?;
                let (v_i, v) = frame.pop_int()?;
                let (dst_i, dst) = frame.pop_address()?;
                frame.operands.push(stack_reg(dst_i, dst.bits));
                frame.operands.push(stack_reg(v_i, v.bits));
                frame.operands.push(stack_reg(n_i, n.bits));
                Route::Initblk(volatile)
            }

            // Prefixes are grouped by fNET; a bare one cannot reach here.
            // Short and macro forms were canonicalized above.
            other => {
                return Err(CilDecodeError::TypeMismatch {
                    offset,
                    opcode: other,
                    detail: "opcode has no normalization",
                });
            }
        };

        let flow = flow_of(insn.flow_control(), route);
        let width = frame
            .operands
            .iter()
            .find_map(|operand| match operand {
                OperandView::Register(reg) => Some(reg.bits),
                _ => None,
            })
            .unwrap_or(32);
        let stack_out = frame.stack;
        let successors = match successors {
            Some(targets) => targets
                .into_iter()
                .map(|target| {
                    let stack = if leave_target == Some(target) {
                        Vec::new()
                    } else {
                        stack_out.clone()
                    };
                    (target, stack)
                })
                .collect(),
            None => vec![(next, stack_out)],
        };
        // Fallthrough past the last byte is only legal for terminal
        // instructions, whose successors are already empty.
        let successors: Vec<_> = successors
            .into_iter()
            .filter(|(target, _)| {
                !(*target == next && usize::try_from(next).is_ok_and(|n| n >= self.raw_end()))
            })
            .collect();
        if successors.is_empty()
            && matches!(
                flow,
                FlowClass::Sequential | FlowClass::Call | FlowClass::IndirectCall
            )
        {
            return Err(CilDecodeError::StackMismatch {
                offset,
                detail: "control falls off the end of the method body",
            });
        }

        Ok(Step {
            insn: CilInsn {
                offset,
                address: self.code_base + u64::from(offset),
                byte_len: folded.len(),
                route,
                operands: frame.operands,
                width,
                flow,
                opcode: insn.code(),
                prefixes,
                depth_in,
                synthetic: false,
            },
            successors,
        })
    }

    fn raw_end(&self) -> usize {
        self.body.body.code_size()
    }

    fn address_imm(&self, target: u32) -> OperandView {
        imm(self.code_base + u64::from(target), 64)
    }

    fn var_slot(
        &self,
        canonical: Code,
        insn: &Instruction<'_>,
        offset: u32,
    ) -> Result<FrameSlot, CilDecodeError> {
        let Some(index) = insn.variable_index() else {
            return Err(CilDecodeError::TypeMismatch {
                offset,
                opcode: insn.code(),
                detail: "variable instruction without an index",
            });
        };
        let slot = match canonical {
            Code::Ldarg | Code::Ldarga | Code::Starg => FrameSlot::Arg(index),
            _ => FrameSlot::Local(index),
        };
        self.check_slot_index(offset, slot)?;
        Ok(slot)
    }

    fn field_kind(&self, insn: &Instruction<'_>) -> Result<(MemKind, StackType), CilDecodeError> {
        let slot = self
            .module
            .field_slot(operand_token(insn), self.body.method.mode)?;
        Ok((kind_of_slot(&slot, self.ptr), slot.stack))
    }

    fn type_kind_and_stack(
        &self,
        insn: &Instruction<'_>,
        frame: &Frame,
    ) -> Result<(MemKind, StackType), CilDecodeError> {
        let slot = self
            .module
            .type_slot(operand_token(insn), self.body.method.mode)
            .map_err(|error| match error {
                CilModuleError::Malformed { detail, .. } => frame.mismatch(detail),
                other => CilDecodeError::Module(other),
            })?;
        Ok((kind_of_slot(&slot, self.ptr), slot.stack))
    }

    fn type_kind(&self, insn: &Instruction<'_>, frame: &Frame) -> Result<MemKind, CilDecodeError> {
        Ok(self.type_kind_and_stack(insn, frame)?.0)
    }

    fn load_through(&self, frame: &mut Frame, kind: MemKind) -> Result<(), CilDecodeError> {
        let (addr_i, addr) = frame.pop_address()?;
        let entry = entry_of_kind(kind, stack_type_of_kind(kind, Code::Ldobj), self.ptr);
        let dst = frame.push(entry)?;
        let mut memory =
            MemoryView::base(stack_reg_desc(addr_i, addr.bits), mem_bits(kind, self.ptr));
        memory.space = architectura_core::operand::AddrSpace::Data;
        frame.operands.push(stack_reg(dst, entry.bits));
        frame.operands.push(stack_reg(addr_i, addr.bits));
        frame.operands.push(OperandView::Memory(memory));
        Ok(())
    }

    fn store_through(&self, frame: &mut Frame, kind: MemKind) -> Result<(), CilDecodeError> {
        let (value_i, value) = frame.pop()?;
        check_store(kind, value).map_err(|d| frame.mismatch(d))?;
        let (addr_i, addr) = frame.pop_address()?;
        let memory = MemoryView::base(stack_reg_desc(addr_i, addr.bits), mem_bits(kind, self.ptr));
        frame.operands.push(OperandView::Memory(memory));
        frame.operands.push(stack_reg(addr_i, addr.bits));
        frame.operands.push(stack_reg(value_i, value.bits));
        Ok(())
    }
}

/// The evaluation stack while one instruction is normalized.
struct Frame {
    stack: Vec<StackEntry>,
    operands: Vec<OperandView>,
    offset: u32,
    opcode: Code,
    max_stack: u16,
    ptr: u16,
}

impl Frame {
    fn pop(&mut self) -> Result<(usize, StackEntry), CilDecodeError> {
        let entry = self.stack.pop().ok_or(CilDecodeError::StackUnderflow {
            offset: self.offset,
        })?;
        Ok((self.stack.len(), entry))
    }

    fn pop_int(&mut self) -> Result<(usize, StackEntry), CilDecodeError> {
        let (index, entry) = self.pop()?;
        match entry.ty {
            StackType::Int32 | StackType::Int64 | StackType::NativeInt | StackType::Unknown => {
                Ok((index, entry))
            }
            _ => Err(self.mismatch("expected an integer")),
        }
    }

    fn pop_object(&mut self) -> Result<(usize, StackEntry), CilDecodeError> {
        let (index, entry) = self.pop()?;
        match entry.ty {
            StackType::ObjectRef | StackType::Unknown => Ok((index, entry)),
            _ => Err(self.mismatch("expected an object reference")),
        }
    }

    fn pop_address(&mut self) -> Result<(usize, StackEntry), CilDecodeError> {
        let (index, entry) = self.pop()?;
        match entry.ty {
            StackType::ManagedPointer | StackType::NativeInt | StackType::Unknown => {
                Ok((index, entry))
            }
            StackType::Int32 if self.ptr == 32 => Ok((index, entry)),
            _ => Err(self.mismatch("expected a pointer")),
        }
    }

    fn push(&mut self, entry: StackEntry) -> Result<usize, CilDecodeError> {
        let depth = self.stack.len();
        if depth >= usize::from(self.max_stack) || depth >= usize::from(SLOT_REGISTER_COUNT) {
            return Err(CilDecodeError::StackOverflow {
                offset: self.offset,
                depth: depth + 1,
                max_stack: self.max_stack,
            });
        }
        self.stack.push(entry);
        Ok(depth)
    }

    fn mismatch(&self, detail: &'static str) -> CilDecodeError {
        CilDecodeError::TypeMismatch {
            offset: self.offset,
            opcode: self.opcode,
            detail,
        }
    }

    fn stack_error(&self, detail: &'static str) -> CilDecodeError {
        CilDecodeError::StackMismatch {
            offset: self.offset,
            detail,
        }
    }
}

/// Merges an incoming stack into an existing one. Returns whether the
/// existing state changed (only ever by an `Unknown` becoming known).
fn merge(
    existing: &mut [StackEntry],
    incoming: &[StackEntry],
    offset: u32,
) -> Result<bool, CilDecodeError> {
    if existing.len() != incoming.len() {
        return Err(CilDecodeError::StackMismatch {
            offset,
            detail: "paths reach this instruction with different stack depths",
        });
    }
    let mut changed = false;
    for (have, got) in existing.iter_mut().zip(incoming) {
        if have == got {
            continue;
        }
        match (have.ty, got.ty) {
            (StackType::Unknown, _) => {
                *have = *got;
                changed = true;
            }
            (_, StackType::Unknown) => {}
            (StackType::ObjectRef, StackType::ObjectRef) => {}
            _ => {
                return Err(CilDecodeError::StackMismatch {
                    offset,
                    detail: "paths reach this instruction with different stack types",
                });
            }
        }
    }
    Ok(changed)
}

// -- typing helpers ----------------------------------------------------------

fn entry_of_slot(slot: &Slot<'_>, ptr: u16) -> StackEntry {
    let bits = match slot.stack {
        StackType::Int32 => 32,
        StackType::Int64 | StackType::Float => 64,
        StackType::NativeInt | StackType::ObjectRef | StackType::ManagedPointer => ptr,
        // A value type on the evaluation stack is an opaque handle of pointer
        // width whatever its size; its layout is not modeled yet.
        StackType::ValueType | StackType::Unknown => ptr,
    };
    StackEntry {
        ty: slot.stack,
        bits,
    }
}

fn kind_of_slot(slot: &Slot<'_>, ptr: u16) -> MemKind {
    match (slot.stack, slot.bits, slot.sign_extend) {
        (StackType::Int32, Some(8), true) => MemKind::I1,
        (StackType::Int32, Some(8), false) => MemKind::U1,
        (StackType::Int32, Some(16), true) => MemKind::I2,
        (StackType::Int32, Some(16), false) => MemKind::U2,
        (StackType::Int32, _, _) => MemKind::I32,
        (StackType::Int64, _, _) => MemKind::I64,
        (StackType::Float, Some(32), _) => MemKind::R4,
        (StackType::Float, _, _) => MemKind::R8,
        (StackType::NativeInt | StackType::ObjectRef | StackType::ManagedPointer, _, _) => {
            MemKind::Ref(ptr)
        }
        (StackType::ValueType, bits, _) => MemKind::Opaque(bits.unwrap_or(0)),
        (StackType::Unknown, _, _) => MemKind::Opaque(0),
    }
}

fn entry_of_kind(kind: MemKind, ty: StackType, ptr: u16) -> StackEntry {
    let bits = match kind {
        MemKind::Opaque(_) => ptr,
        other => other.stack_bits(),
    };
    StackEntry { ty, bits }
}

fn stack_type_of_kind(kind: MemKind, opcode: Code) -> StackType {
    match kind {
        MemKind::I1 | MemKind::U1 | MemKind::I2 | MemKind::U2 | MemKind::I32 => StackType::Int32,
        MemKind::I64 => StackType::Int64,
        MemKind::R4 | MemKind::R8 => StackType::Float,
        MemKind::Ref(_) => match opcode {
            Code::LdindRef | Code::LdelemRef => StackType::ObjectRef,
            Code::LdindI | Code::LdelemI => StackType::NativeInt,
            _ => StackType::Unknown,
        },
        MemKind::Opaque(_) => StackType::Unknown,
    }
}

fn mem_bits(kind: MemKind, ptr: u16) -> u16 {
    match kind {
        MemKind::I1 | MemKind::U1 => 8,
        MemKind::I2 | MemKind::U2 => 16,
        MemKind::I32 | MemKind::R4 => 32,
        MemKind::I64 | MemKind::R8 => 64,
        MemKind::Ref(bits) => bits,
        MemKind::Opaque(0) => ptr,
        MemKind::Opaque(bits) => bits,
    }
}

fn check_store(kind: MemKind, value: StackEntry) -> Result<(), &'static str> {
    let ok = match kind {
        MemKind::I1 | MemKind::U1 | MemKind::I2 | MemKind::U2 | MemKind::I32 => matches!(
            value.ty,
            StackType::Int32 | StackType::NativeInt | StackType::Unknown
        ),
        MemKind::I64 => matches!(
            value.ty,
            StackType::Int64 | StackType::NativeInt | StackType::Unknown
        ),
        MemKind::R4 | MemKind::R8 => matches!(value.ty, StackType::Float | StackType::Unknown),
        MemKind::Ref(_) => matches!(
            value.ty,
            StackType::ObjectRef
                | StackType::ManagedPointer
                | StackType::NativeInt
                | StackType::Int32
                | StackType::Unknown
        ),
        MemKind::Opaque(_) => true,
    };
    if ok {
        Ok(())
    } else {
        Err("stored value does not match the destination type")
    }
}

fn w_of(entry: StackEntry, ptr: u16) -> Option<W> {
    match entry.ty {
        StackType::Int32 => Some(W::W32),
        StackType::Int64 => Some(W::W64),
        StackType::NativeInt | StackType::ObjectRef | StackType::ManagedPointer => W::int(ptr),
        StackType::Float => Some(W::F),
        StackType::ValueType | StackType::Unknown => None,
    }
}

fn w_int(entry: StackEntry, ptr: u16) -> Option<W> {
    match w_of(entry, ptr) {
        Some(W::F) => None,
        other => other,
    }
}

/// The width class of any value, for `dup`, where an opaque value is copied
/// at its register width.
fn w_any(entry: StackEntry, ptr: u16) -> W {
    w_of(entry, ptr).unwrap_or(if entry.bits == 32 || ptr == 32 && entry.bits <= 32 {
        W::W32
    } else {
        W::W64
    })
}

fn slot_load(decl: &Slot<'_>, entry: StackEntry, ptr: u16) -> Option<SlotLoad> {
    Some(match (decl.stack, decl.bits, decl.sign_extend) {
        (StackType::Int32, Some(8), true) => SlotLoad::S8,
        (StackType::Int32, Some(8), false) => SlotLoad::U8,
        (StackType::Int32, Some(16), true) => SlotLoad::S16,
        (StackType::Int32, Some(16), false) => SlotLoad::U16,
        (StackType::Int32, _, _) => SlotLoad::Same(W::W32),
        (StackType::Int64, _, _) => SlotLoad::Same(W::W64),
        (StackType::Float, Some(32), _) => SlotLoad::F32,
        (StackType::Float, _, _) => SlotLoad::Same(W::F),
        (StackType::NativeInt | StackType::ObjectRef | StackType::ManagedPointer, _, _) => {
            SlotLoad::Same(W::int(ptr)?)
        }
        (StackType::ValueType | StackType::Unknown, _, _) => {
            SlotLoad::Same(W::int(entry.bits).unwrap_or(W::W64))
        }
    })
}

fn slot_store(
    decl: &Slot<'_>,
    entry: StackEntry,
    value: StackEntry,
    ptr: u16,
) -> Option<SlotStore> {
    let same = |w: W| Some(SlotStore::Same(w));
    match decl.stack {
        StackType::Int32 => match value.ty {
            StackType::Int32 | StackType::Unknown => match decl.bits {
                Some(8) => Some(SlotStore::T8),
                Some(16) => Some(SlotStore::T16),
                _ => same(W::W32),
            },
            // Storing a native int into an int32 home is unverifiable but
            // well-defined: the low bits are kept (III.1.6).
            StackType::NativeInt if ptr == 32 => same(W::W32),
            _ => None,
        },
        StackType::Int64 => match value.ty {
            StackType::Int64 | StackType::Unknown => same(W::W64),
            StackType::NativeInt if ptr == 64 => same(W::W64),
            _ => None,
        },
        StackType::Float => match value.ty {
            StackType::Float | StackType::Unknown => match decl.bits {
                Some(32) => Some(SlotStore::F32),
                _ => same(W::F),
            },
            _ => None,
        },
        StackType::NativeInt | StackType::ObjectRef | StackType::ManagedPointer => match value.ty {
            StackType::Int32 if ptr == 64 => Some(SlotStore::SX32),
            StackType::Int64 if ptr == 32 => None,
            StackType::Float | StackType::ValueType => None,
            _ => same(W::int(ptr)?),
        },
        StackType::ValueType | StackType::Unknown => {
            let compatible = value.bits == entry.bits
                || value.ty == StackType::Unknown
                || decl.stack == StackType::Unknown;
            compatible.then(|| SlotStore::Same(W::int(entry.bits).unwrap_or(W::W64)))
        }
    }
}

fn bin_op(opcode: Code) -> BinOp {
    match opcode {
        Code::Add => BinOp::Add,
        Code::Sub => BinOp::Sub,
        Code::Mul => BinOp::Mul,
        Code::Div => BinOp::Div,
        Code::DivUn => BinOp::DivUn,
        Code::Rem => BinOp::Rem,
        Code::RemUn => BinOp::RemUn,
        Code::And => BinOp::And,
        Code::Or => BinOp::Or,
        Code::Xor => BinOp::Xor,
        Code::AddOvf => BinOp::AddOvf,
        Code::AddOvfUn => BinOp::AddOvfUn,
        Code::SubOvf => BinOp::SubOvf,
        Code::SubOvfUn => BinOp::SubOvfUn,
        Code::MulOvf => BinOp::MulOvf,
        _ => BinOp::MulOvfUn,
    }
}

fn branch_op(opcode: Code) -> BranchOp {
    match opcode {
        Code::Beq => BranchOp::Beq,
        Code::Bge => BranchOp::Bge,
        Code::Bgt => BranchOp::Bgt,
        Code::Ble => BranchOp::Ble,
        Code::Blt => BranchOp::Blt,
        Code::BneUn => BranchOp::BneUn,
        Code::BgeUn => BranchOp::BgeUn,
        Code::BgtUn => BranchOp::BgtUn,
        Code::BleUn => BranchOp::BleUn,
        _ => BranchOp::BltUn,
    }
}

/// The result type of a binary numeric or integer operation (III.1.5).
fn binary_result(
    op: BinOp,
    lhs: StackEntry,
    rhs: StackEntry,
    ptr: u16,
) -> Result<(StackEntry, W, Ext), &'static str> {
    use StackType::*;
    let native = W::int(ptr).ok_or("unsupported pointer width")?;
    let entry = |ty: StackType, bits: u16| StackEntry { ty, bits };
    let ext_l = if ptr == 64 { Ext::L32 } else { Ext::None };
    let ext_r = if ptr == 64 { Ext::R32 } else { Ext::None };
    let integer_only = matches!(
        op,
        BinOp::And
            | BinOp::Or
            | BinOp::Xor
            | BinOp::DivUn
            | BinOp::RemUn
            | BinOp::AddOvf
            | BinOp::AddOvfUn
            | BinOp::SubOvf
            | BinOp::SubOvfUn
            | BinOp::MulOvf
            | BinOp::MulOvfUn
    );
    let pointer_add = matches!(op, BinOp::Add | BinOp::AddOvfUn);
    let pointer_sub = matches!(op, BinOp::Sub | BinOp::SubOvfUn);
    Ok(match (lhs.ty, rhs.ty) {
        (Int32, Int32) => (entry(Int32, 32), W::W32, Ext::None),
        (Int64, Int64) => (entry(Int64, 64), W::W64, Ext::None),
        (NativeInt, NativeInt) => (entry(NativeInt, ptr), native, Ext::None),
        (Int32, NativeInt) => (entry(NativeInt, ptr), native, ext_l),
        (NativeInt, Int32) => (entry(NativeInt, ptr), native, ext_r),
        (Float, Float) if !integer_only => (entry(Float, 64), W::F, Ext::None),
        (ManagedPointer, Int32) if pointer_add || pointer_sub => {
            (entry(ManagedPointer, ptr), native, ext_r)
        }
        (ManagedPointer, NativeInt) if pointer_add || pointer_sub => {
            (entry(ManagedPointer, ptr), native, Ext::None)
        }
        (Int32, ManagedPointer) if pointer_add => (entry(ManagedPointer, ptr), native, ext_l),
        (NativeInt, ManagedPointer) if pointer_add => {
            (entry(ManagedPointer, ptr), native, Ext::None)
        }
        (ManagedPointer, ManagedPointer) if pointer_sub => {
            (entry(NativeInt, ptr), native, Ext::None)
        }
        (Unknown, _) | (_, Unknown) => return Err("arithmetic on a value of unknown type"),
        (Float, _) | (_, Float) => return Err("mixed floating-point and integer operands"),
        (ValueType, _) | (_, ValueType) => return Err("arithmetic on a value type"),
        _ => return Err("operand types are not a valid combination"),
    })
}

/// The operand widths of a comparison or two-operand branch (III.1.5).
fn compare_operands(lhs: StackEntry, rhs: StackEntry, ptr: u16) -> Result<(W, Ext), &'static str> {
    use StackType::*;
    let native = W::int(ptr).ok_or("unsupported pointer width")?;
    let ext_l = if ptr == 64 { Ext::L32 } else { Ext::None };
    let ext_r = if ptr == 64 { Ext::R32 } else { Ext::None };
    Ok(match (lhs.ty, rhs.ty) {
        (Int32, Int32) => (W::W32, Ext::None),
        (Int64, Int64) => (W::W64, Ext::None),
        (NativeInt, NativeInt) => (native, Ext::None),
        (Int32, NativeInt) => (native, ext_l),
        (NativeInt, Int32) => (native, ext_r),
        (Float, Float) => (W::F, Ext::None),
        (ObjectRef, ObjectRef) | (ManagedPointer, ManagedPointer) => (native, Ext::None),
        (ManagedPointer, NativeInt) | (NativeInt, ManagedPointer) => (native, Ext::None),
        (Unknown, other) | (other, Unknown) => match other {
            Int32 => (W::W32, Ext::None),
            Int64 => (W::W64, Ext::None),
            Float => (W::F, Ext::None),
            Unknown => return Err("comparison of two values of unknown type"),
            _ => (native, Ext::None),
        },
        _ => return Err("operand types cannot be compared"),
    })
}

fn conv_target(opcode: Code, ptr: u16) -> (ConvTarget, bool, bool, bool) {
    let native_i = if ptr == 64 {
        ConvTarget::I8
    } else {
        ConvTarget::I4
    };
    let native_u = if ptr == 64 {
        ConvTarget::U8
    } else {
        ConvTarget::U4
    };
    match opcode {
        Code::ConvI1 => (ConvTarget::I1, false, false, false),
        Code::ConvI2 => (ConvTarget::I2, false, false, false),
        Code::ConvI4 => (ConvTarget::I4, false, false, false),
        Code::ConvI8 => (ConvTarget::I8, false, false, false),
        Code::ConvR4 => (ConvTarget::R4, false, false, false),
        Code::ConvR8 => (ConvTarget::R8, false, false, false),
        Code::ConvU4 => (ConvTarget::U4, false, false, false),
        Code::ConvU8 => (ConvTarget::U8, false, false, false),
        Code::ConvU2 => (ConvTarget::U2, false, false, false),
        Code::ConvU1 => (ConvTarget::U1, false, false, false),
        Code::ConvI => (native_i, false, false, true),
        Code::ConvU => (native_u, false, false, true),
        Code::ConvRUn => (ConvTarget::RUn, false, true, false),
        Code::ConvOvfI1 => (ConvTarget::I1, true, false, false),
        Code::ConvOvfU1 => (ConvTarget::U1, true, false, false),
        Code::ConvOvfI2 => (ConvTarget::I2, true, false, false),
        Code::ConvOvfU2 => (ConvTarget::U2, true, false, false),
        Code::ConvOvfI4 => (ConvTarget::I4, true, false, false),
        Code::ConvOvfU4 => (ConvTarget::U4, true, false, false),
        Code::ConvOvfI8 => (ConvTarget::I8, true, false, false),
        Code::ConvOvfU8 => (ConvTarget::U8, true, false, false),
        Code::ConvOvfI => (native_i, true, false, true),
        Code::ConvOvfU => (native_u, true, false, true),
        Code::ConvOvfI1Un => (ConvTarget::I1, true, true, false),
        Code::ConvOvfI2Un => (ConvTarget::I2, true, true, false),
        Code::ConvOvfI4Un => (ConvTarget::I4, true, true, false),
        Code::ConvOvfI8Un => (ConvTarget::I8, true, true, false),
        Code::ConvOvfU1Un => (ConvTarget::U1, true, true, false),
        Code::ConvOvfU2Un => (ConvTarget::U2, true, true, false),
        Code::ConvOvfU4Un => (ConvTarget::U4, true, true, false),
        Code::ConvOvfU8Un => (ConvTarget::U8, true, true, false),
        Code::ConvOvfIUn => (native_i, true, true, true),
        _ => (native_u, true, true, true),
    }
}

fn ldind_kind(opcode: Code, ptr: u16) -> MemKind {
    match opcode {
        Code::LdindI1 => MemKind::I1,
        Code::LdindU1 => MemKind::U1,
        Code::LdindI2 => MemKind::I2,
        Code::LdindU2 => MemKind::U2,
        Code::LdindI4 | Code::LdindU4 => MemKind::I32,
        Code::LdindI8 => MemKind::I64,
        Code::LdindR4 => MemKind::R4,
        Code::LdindR8 => MemKind::R8,
        _ => MemKind::Ref(ptr),
    }
}

fn stind_kind(opcode: Code, ptr: u16) -> MemKind {
    match opcode {
        Code::StindI1 => MemKind::I1,
        Code::StindI2 => MemKind::I2,
        Code::StindI4 => MemKind::I32,
        Code::StindI8 => MemKind::I64,
        Code::StindR4 => MemKind::R4,
        Code::StindR8 => MemKind::R8,
        _ => MemKind::Ref(ptr),
    }
}

fn ldelem_kind(opcode: Code, ptr: u16) -> MemKind {
    match opcode {
        Code::LdelemI1 => MemKind::I1,
        Code::LdelemU1 => MemKind::U1,
        Code::LdelemI2 => MemKind::I2,
        Code::LdelemU2 => MemKind::U2,
        Code::LdelemI4 | Code::LdelemU4 => MemKind::I32,
        Code::LdelemI8 => MemKind::I64,
        Code::LdelemR4 => MemKind::R4,
        Code::LdelemR8 => MemKind::R8,
        _ => MemKind::Ref(ptr),
    }
}

fn stelem_kind(opcode: Code, ptr: u16) -> MemKind {
    match opcode {
        Code::StelemI1 => MemKind::I1,
        Code::StelemI2 => MemKind::I2,
        Code::StelemI4 => MemKind::I32,
        Code::StelemI8 => MemKind::I64,
        Code::StelemR4 => MemKind::R4,
        Code::StelemR8 => MemKind::R8,
        _ => MemKind::Ref(ptr),
    }
}

fn operand_token(insn: &Instruction<'_>) -> Token {
    insn.metadata_token()
        .map_or(Token(0), |token| Token(token.value()))
}

fn branch_target(insn: &Instruction<'_>, frame: &Frame) -> Result<u32, CilDecodeError> {
    let target = insn
        .near_branch_target()
        .ok_or_else(|| frame.mismatch("branch without a target"))?;
    target_offset(target, frame.offset)
}

fn target_offset(target: u64, offset: u32) -> Result<u32, CilDecodeError> {
    u32::try_from(target).map_err(|_| CilDecodeError::BranchTarget {
        offset,
        target: target as u32,
    })
}
