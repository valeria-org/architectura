//! From a disassembled code object to instructions over the stack space.
//!
//! The EVM keeps its operands on a stack of up to 1024 words, and unlike
//! WebAssembly or CIL it does not fix the stack's height at each instruction:
//! an internal Solidity function is entered at whatever height its caller
//! had. Depth-indexed registers therefore cannot name stack values, so the
//! stack is what the machine says it is, a memory of 256-bit words, and every
//! stack operand is a cell addressed off `EVM_SP` (see `route.rs`).
//!
//! What the normalizer decides ahead of time is the control flow: every
//! `JUMP` and `JUMPI` gets the target set the analysis in `analysis.rs`
//! proves, and dispatches over it exactly, with every other destination
//! going to a synthetic `BAD_JUMP`. Three kinds of synthetic instructions
//! follow the code, one byte each: the `STOP` that running off the end of
//! the code executes, the `BAD_JUMP` trap, and the continuation steps of any
//! jump with more than [`MAX_JUMP_CASES`] targets.

use std::collections::BTreeMap;
use std::sync::Arc;

use architectura_core::decoder::{
    DecodeOutcome, DecodedInsn, Decoder, FlowClass, InsnView, NoDecodeState,
};
use architectura_core::operand::{DecodedImmediate, MemoryView, OperandView, Writeback};
use architectura_core::{
    DecoderFailure, DecoderFailureKind, IrEmitter, LiftCtx, LiftError, ResourceLimits,
    SemanticControl, UnsupportedSemanticsReason,
};
use evm_disassembler::Opcode;

use crate::evm::analysis::{analyze, Analysis, AnalysisLimits, BlockContexts, JumpTargets};
use crate::evm::code::{EvmCode, RawOp};
use crate::evm::route::{Op, Route, MAX_JUMP_CASES};
use crate::evm::{external_generated, generated, scalar_generated, EVM_SP, STACK_SPACE};

/// One normalized instruction.
#[derive(Clone, Debug)]
pub struct EvmInsn {
    address: u64,
    byte_len: usize,
    route: Route,
    operands: Vec<OperandView>,
    flow: FlowClass,
    opcode: Option<Opcode>,
}

impl EvmInsn {
    /// The route that lifts this instruction.
    pub const fn route(&self) -> Route {
        self.route
    }

    /// The normalized operands, in the order `route.rs` documents.
    pub fn operands(&self) -> &[OperandView] {
        &self.operands
    }

    /// The opcode as decoded (after the fork gate), or `None` for a
    /// synthesized instruction.
    pub const fn opcode(&self) -> Option<Opcode> {
        self.opcode
    }

    /// Whether the normalizer synthesized this instruction past the end of
    /// the code.
    pub const fn is_synthetic(&self) -> bool {
        self.opcode.is_none()
    }
}

impl InsnView for EvmInsn {
    fn operand_count(&self) -> usize {
        self.operands.len()
    }

    fn operand(&self, i: usize) -> OperandView {
        self.operands[i].clone()
    }

    fn operand_width(&self) -> u16 {
        256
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

impl DecodedInsn for EvmInsn {
    type Mnemonic = Route;

    fn mnemonic(&self) -> Self::Mnemonic {
        self.route
    }
}

/// A normalized code object: one function whose entry is offset 0.
#[derive(Clone, Debug)]
pub struct EvmFunction {
    instructions: Vec<EvmInsn>,
    by_address: BTreeMap<u64, usize>,
    code_len: usize,
    synthetic_len: usize,
    unreachable: Vec<u32>,
    jumps: BTreeMap<u32, JumpTargets>,
    precise: bool,
}

impl EvmFunction {
    /// Normalizes `code` under the default analysis limits.
    pub fn normalize(code: &EvmCode) -> Self {
        Self::normalize_with_limits(code, &AnalysisLimits::default())
    }

    /// Normalizes `code` under caller-selected analysis limits.
    pub fn normalize_with_limits(code: &EvmCode, limits: &AnalysisLimits) -> Self {
        Self::from_analysis(code, analyze(code, limits, None))
    }

    /// Also return block-entry facts for the completed precise analysis.
    /// `None` means its budget was exhausted: the function still uses the
    /// conservative coarse CFG. Static-edge closure and synthetic blocks do
    /// not acquire contexts. No stack checks or CFG edges are removed.
    pub fn normalize_with_contexts(
        code: &EvmCode,
        limits: &AnalysisLimits,
    ) -> (Self, Option<BlockContexts>) {
        let mut contexts = BlockContexts::new();
        let analysis = analyze(code, limits, Some(&mut contexts));
        let contexts = analysis.precise.then_some(contexts);
        (Self::from_analysis(code, analysis), contexts)
    }

    fn from_analysis(code: &EvmCode, mut analysis: Analysis) -> Self {
        close_over_static_edges(code, &mut analysis);
        let code_len = code.len() as u64;
        let stop_address = code_len;
        let bad_jump = code_len + 1;
        let mut next_synthetic = code_len + 2;

        let mut instructions = Vec::new();
        let mut unreachable = Vec::new();
        let mut jumps = BTreeMap::new();
        let mut chains: Vec<EvmInsn> = Vec::new();

        for (index, op) in code.ops().iter().enumerate() {
            if !analysis.reachable[index] {
                unreachable.push(op.offset);
                continue;
            }
            let address = u64::from(op.offset);
            let mut insn = EvmInsn {
                address,
                byte_len: op.len as usize,
                route: route_of(op),
                operands: Vec::new(),
                flow: FlowClass::Sequential,
                opcode: Some(op.opcode),
            };
            match insn.route {
                Route::Jump { .. } | Route::JumpI { .. } => {
                    let found = analysis
                        .jumps
                        .get(&index)
                        .cloned()
                        .expect("every reachable jump has analysis targets");
                    let conditional = matches!(insn.route, Route::JumpI { .. });
                    let targets: Vec<u64> = found.targets.iter().map(|&t| u64::from(t)).collect();
                    jumps.insert(op.offset, found);
                    dispatch(
                        &mut insn,
                        &targets,
                        conditional,
                        bad_jump,
                        &mut next_synthetic,
                        &mut chains,
                    );
                }
                route => {
                    insn.operands = operands(op, route, code);
                    insn.flow = flow_of(route);
                }
            }
            instructions.push(insn);
        }

        let synthetic = |address, op: Op| EvmInsn {
            address,
            byte_len: 1,
            route: Route::Op(op),
            operands: Vec::new(),
            flow: flow_of(Route::Op(op)),
            opcode: None,
        };
        instructions.push(synthetic(stop_address, Op::STOP));
        instructions.push(synthetic(bad_jump, Op::BAD_JUMP));
        instructions.extend(chains);

        let by_address = instructions
            .iter()
            .enumerate()
            .map(|(index, insn)| (insn.address, index))
            .collect();
        Self {
            instructions,
            by_address,
            code_len: code.len(),
            synthetic_len: (next_synthetic - code_len) as usize,
            unreachable,
            jumps,
            precise: analysis.precise,
        }
    }

    /// Every reachable instruction in code order, then the synthesized ones.
    pub fn instructions(&self) -> &[EvmInsn] {
        &self.instructions
    }

    /// The instruction starting at `address`.
    pub fn instruction_at(&self, address: u64) -> Option<&EvmInsn> {
        self.by_address
            .get(&address)
            .and_then(|index| self.instructions.get(*index))
    }

    /// The code length in bytes. Addresses from here on are synthetic.
    pub const fn code_len(&self) -> usize {
        self.code_len
    }

    /// The address of the synthetic `BAD_JUMP` trap.
    pub fn bad_jump_address(&self) -> u64 {
        self.code_len as u64 + 1
    }

    /// Offsets of instructions no execution reaches, in code order. The
    /// metadata a compiler appends after the code (Solidity's CBOR trailer)
    /// lands here. They are not normalized.
    pub fn unreachable_offsets(&self) -> &[u32] {
        &self.unreachable
    }

    /// What the analysis found at every reachable `JUMP` and `JUMPI`, by
    /// offset.
    pub fn jump_targets(&self) -> &BTreeMap<u32, JumpTargets> {
        &self.jumps
    }

    /// Whether the analysis ran in its precise, context-keeping mode. When
    /// it exceeded its work budget it ran the coarse mode instead, which is
    /// just as sound and less precise.
    pub const fn precise_analysis(&self) -> bool {
        self.precise
    }

    /// The longest instruction in bytes.
    pub fn max_instruction_bytes(&self) -> usize {
        self.instructions
            .iter()
            .map(|insn| insn.byte_len)
            .max()
            .unwrap_or(1)
            .max(1)
    }

    /// Every address this function's instructions occupy, synthesized ones
    /// included: the CFG driver's address range.
    pub fn address_range(&self) -> std::ops::Range<u64> {
        0..(self.code_len + self.synthetic_len) as u64
    }
}

/// Extends the analysis' reachability to everything the lifted programs'
/// static edges reach.
///
/// The analysis follows executions: after an instruction that always faults
/// on its stack bounds, nothing runs. Its lifted program still has the
/// fall-through edge of the bounds check's non-faulting side, and the CFG
/// driver follows it, so every instruction such an edge reaches is
/// normalized too. A jump reached only this way was never analyzed and
/// dispatches over every `JUMPDEST`, reported unresolved.
fn close_over_static_edges(code: &EvmCode, analysis: &mut crate::evm::analysis::Analysis) {
    let ops = code.ops();
    let mut work: Vec<usize> = (0..ops.len())
        .filter(|&index| analysis.reachable[index])
        .collect();
    while let Some(index) = work.pop() {
        let op = &ops[index];
        let mut successors = Vec::new();
        if matches!(op.opcode, Opcode::JUMP | Opcode::JUMPI) {
            let targets = analysis.jumps.entry(index).or_insert_with(|| JumpTargets {
                targets: code.jumpdests().clone(),
                resolved: false,
            });
            successors.extend(
                targets
                    .targets
                    .iter()
                    .filter_map(|&target| code.op_index_at(target)),
            );
        }
        let halts = matches!(
            op.opcode,
            Opcode::STOP
                | Opcode::RETURN
                | Opcode::REVERT
                | Opcode::INVALID
                | Opcode::SELFDESTRUCT
                | Opcode::JUMP
        );
        if !halts && index + 1 < ops.len() {
            successors.push(index + 1);
        }
        for successor in successors {
            if !analysis.reachable[successor] {
                analysis.reachable[successor] = true;
                work.push(successor);
            }
        }
    }
}

/// Fills in a jump's route and operands, chaining continuation steps when
/// the target set is larger than one route dispatches.
fn dispatch(
    insn: &mut EvmInsn,
    targets: &[u64],
    conditional: bool,
    bad_jump: u64,
    next_synthetic: &mut u64,
    chains: &mut Vec<EvmInsn>,
) {
    let per_step = usize::from(MAX_JUMP_CASES);
    let steps: Vec<&[u64]> = if targets.is_empty() {
        vec![&[]]
    } else {
        targets.chunks(per_step).collect()
    };
    // The address each step's default goes to: the next step, or BAD_JUMP.
    let mut defaults = Vec::with_capacity(steps.len());
    let mut continuations = Vec::with_capacity(steps.len().saturating_sub(1));
    for _ in 1..steps.len() {
        continuations.push(*next_synthetic);
        defaults.push(*next_synthetic);
        *next_synthetic += 1;
    }
    defaults.push(bad_jump);

    let first = steps[0];
    let cases = first.len() as u8;
    let mut operands = vec![cell(-1)];
    if conditional {
        operands.push(cell(-2));
        insn.route = Route::JumpI { cases };
        insn.flow = FlowClass::ConditionalBranch;
    } else {
        insn.route = Route::Jump { cases };
        insn.flow = FlowClass::UnconditionalBranch;
    }
    operands.extend(first.iter().map(|&target| imm64(target)));
    operands.push(imm64(defaults[0]));
    insn.operands = operands;

    // After the jump pops, its destination word sits just above `EVM_SP`:
    // at `EVM_SP` for `JUMP` (one word popped), `EVM_SP + 1` for `JUMPI`.
    let destination = if conditional { 1 } else { 0 };
    for (step, address) in continuations.iter().enumerate() {
        let targets = steps[step + 1];
        let mut operands = vec![cell(destination)];
        operands.extend(targets.iter().map(|&target| imm64(target)));
        operands.push(imm64(defaults[step + 1]));
        chains.push(EvmInsn {
            address: *address,
            byte_len: 1,
            route: Route::JumpMore {
                cases: targets.len() as u8,
            },
            operands,
            flow: FlowClass::UnconditionalBranch,
            opcode: None,
        });
    }
}

/// The route of one decoded instruction. Jumps get a zero-case placeholder
/// that [`EvmFunction::normalize`] replaces once their targets are known.
pub(crate) fn route_of(op: &RawOp) -> Route {
    use Opcode::*;
    let fixed = match op.opcode {
        STOP => Op::STOP,
        ADD => Op::ADD,
        MUL => Op::MUL,
        SUB => Op::SUB,
        DIV => Op::DIV,
        SDIV => Op::SDIV,
        MOD => Op::MOD,
        SMOD => Op::SMOD,
        ADDMOD => Op::ADDMOD,
        MULMOD => Op::MULMOD,
        EXP => Op::EXP,
        SIGNEXTEND => Op::SIGNEXTEND,
        LT => Op::LT,
        GT => Op::GT,
        SLT => Op::SLT,
        SGT => Op::SGT,
        EQ => Op::EQ,
        ISZERO => Op::ISZERO,
        AND => Op::AND,
        OR => Op::OR,
        XOR => Op::XOR,
        NOT => Op::NOT,
        BYTE => Op::BYTE,
        SHL => Op::SHL,
        SHR => Op::SHR,
        SAR => Op::SAR,
        CLZ => Op::CLZ,
        SHA3 => Op::KECCAK256,
        ADDRESS => Op::ADDRESS,
        BALANCE => Op::BALANCE,
        ORIGIN => Op::ORIGIN,
        CALLER => Op::CALLER,
        CALLVALUE => Op::CALLVALUE,
        CALLDATALOAD => Op::CALLDATALOAD,
        CALLDATASIZE => Op::CALLDATASIZE,
        CALLDATACOPY => Op::CALLDATACOPY,
        CODECOPY => Op::CODECOPY,
        GASPRICE => Op::GASPRICE,
        EXTCODESIZE => Op::EXTCODESIZE,
        EXTCODECOPY => Op::EXTCODECOPY,
        RETURNDATASIZE => Op::RETURNDATASIZE,
        RETURNDATACOPY => Op::RETURNDATACOPY,
        EXTCODEHASH => Op::EXTCODEHASH,
        BLOCKHASH => Op::BLOCKHASH,
        COINBASE => Op::COINBASE,
        TIMESTAMP => Op::TIMESTAMP,
        NUMBER => Op::NUMBER,
        DIFFICULTY => Op::PREVRANDAO,
        GASLIMIT => Op::GASLIMIT,
        CHAINID => Op::CHAINID,
        SELFBALANCE => Op::SELFBALANCE,
        BASEFEE => Op::BASEFEE,
        BLOBHASH => Op::BLOBHASH,
        BLOBBASEFEE => Op::BLOBBASEFEE,
        POP => Op::POP,
        MLOAD => Op::MLOAD,
        MSTORE => Op::MSTORE,
        MSTORE8 => Op::MSTORE8,
        SLOAD => Op::SLOAD,
        SSTORE => Op::SSTORE,
        MSIZE => Op::MSIZE,
        GAS => Op::GAS,
        JUMPDEST => Op::JUMPDEST,
        TLOAD => Op::TLOAD,
        TSTORE => Op::TSTORE,
        MCOPY => Op::MCOPY,
        LOG0 => Op::LOG0,
        LOG1 => Op::LOG1,
        LOG2 => Op::LOG2,
        LOG3 => Op::LOG3,
        LOG4 => Op::LOG4,
        CREATE => Op::CREATE,
        CALL => Op::CALL,
        CALLCODE => Op::CALLCODE,
        RETURN => Op::RETURN,
        DELEGATECALL => Op::DELEGATECALL,
        CREATE2 => Op::CREATE2,
        STATICCALL => Op::STATICCALL,
        REVERT => Op::REVERT,
        SELFDESTRUCT => Op::SELFDESTRUCT,
        JUMP => return Route::Jump { cases: 0 },
        JUMPI => return Route::JumpI { cases: 0 },
        PC | CODESIZE | PUSH0 => return Route::Push,
        _ => match op.byte {
            0x60..=0x7f => return Route::Push,
            0x80..=0x8f => return Route::Dup,
            0x90..=0x9f => return Route::Swap,
            // `INVALID`, every undefined byte, and every EOF-only opcode:
            // the code is decoded as legacy code, where none is defined.
            _ => Op::INVALID,
        },
    };
    Route::Op(fixed)
}

fn flow_of(route: Route) -> FlowClass {
    match route {
        Route::Op(Op::STOP | Op::RETURN | Op::SELFDESTRUCT) => FlowClass::Return,
        Route::Op(Op::REVERT | Op::INVALID | Op::BAD_JUMP) => FlowClass::Exception,
        Route::Jump { .. } | Route::JumpMore { .. } => FlowClass::UnconditionalBranch,
        Route::JumpI { .. } => FlowClass::ConditionalBranch,
        _ => FlowClass::Sequential,
    }
}

/// The operands of a non-jump instruction, as `route.rs` lays them out.
fn operands(op: &RawOp, route: Route, code: &EvmCode) -> Vec<OperandView> {
    use architectura_core::OperandStackEffect;
    match route.stack_effect() {
        OperandStackEffect::Apply { .. } if route == Route::Push => {
            let value: Vec<u8> = match op.opcode {
                Opcode::PC => op.offset.to_be_bytes().to_vec(),
                Opcode::CODESIZE => (code.len() as u64).to_be_bytes().to_vec(),
                _ => op.immediate.clone(),
            };
            vec![cell(0), imm256(&value)]
        }
        OperandStackEffect::Peek => {
            let n = i64::from(route.required_depth(op.byte));
            vec![cell(-n), cell(0), imm64(n as u64)]
        }
        OperandStackEffect::Swap => {
            let depth = i64::from(route.required_depth(op.byte));
            vec![cell(-1), cell(-depth), imm64(depth as u64)]
        }
        OperandStackEffect::Apply { pops, pushes } => {
            let mut operands = Vec::with_capacity(usize::from(pops) + usize::from(pushes));
            let pops = i64::from(pops);
            operands.extend((0..pops).map(|i| cell(-1 - i)));
            if pushes == 1 {
                operands.push(cell(-pops));
            }
            operands
        }
    }
}

/// The stack word `EVM_SP + offset`: bytes `32 * (EVM_SP + offset)` on.
fn cell(offset: i64) -> OperandView {
    OperandView::Memory(MemoryView {
        base: None,
        index: Some((EVM_SP, 32)),
        index_signed: false,
        displacement: offset * 32,
        size_bits: 256,
        segment: None,
        writeback: Writeback::None,
        space: STACK_SPACE,
    })
}

fn imm64(value: u64) -> OperandView {
    OperandView::Immediate(DecodedImmediate::try_from_u64(value, 64).expect("a u64 fits 64 bits"))
}

/// A 256-bit immediate from big-endian bytes (at most 32).
fn imm256(big_endian: &[u8]) -> OperandView {
    let mut limbs = [0_u64; 4];
    for (index, &byte) in big_endian.iter().rev().enumerate() {
        limbs[index / 8] |= u64::from(byte) << (8 * (index % 8));
    }
    OperandView::Immediate(
        DecodedImmediate::try_from_limbs(256, &limbs).expect("four limbs are a 256-bit value"),
    )
}

/// Decoder adapter for a normalized code object: an address lookup, as every
/// instruction was normalized ahead of time.
#[derive(Clone)]
pub struct EvmDecoder {
    function: Arc<EvmFunction>,
}

impl EvmDecoder {
    /// Wraps a normalized function.
    pub fn new(function: EvmFunction) -> Self {
        Self {
            function: Arc::new(function),
        }
    }

    /// The normalized function.
    pub fn function(&self) -> &EvmFunction {
        &self.function
    }
}

impl Decoder for EvmDecoder {
    type Insn = EvmInsn;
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
                let detail = match u32::try_from(address) {
                    Ok(offset) if self.function.unreachable.binary_search(&offset).is_ok() => {
                        "address is an instruction no execution reaches; it was not normalized"
                    }
                    _ => "address is not an instruction of the normalized EVM code",
                };
                DecoderFailure::new(DecoderFailureKind::NoInstruction, address, bytes.len())
                    .with_detail(detail)
            })
    }
}

/// Lifts one normalized instruction through its generated ASEM program.
pub fn lift<E: IrEmitter>(
    ctx: &mut LiftCtx<E>,
    insn: &EvmInsn,
) -> Result<SemanticControl<E::Value>, LiftError> {
    lift_with_limits(ctx, insn, &ResourceLimits::STANDARD)
}

/// Lifts under caller-selected resource limits.
pub fn lift_with_limits<E: IrEmitter>(
    ctx: &mut LiftCtx<E>,
    insn: &EvmInsn,
    limits: &ResourceLimits,
) -> Result<SemanticControl<E::Value>, LiftError> {
    let name = insn.route.to_string();
    let (name, program) = program_for(&name).ok_or_else(|| {
        LiftError::unsupported(&*name, UnsupportedSemanticsReason::MissingProgram)
    })?;
    let entry = architectura_core::SemEntry::nop(name).program(program);
    architectura_core::run_program_with_limits(program, ctx, insn, &entry, limits)
}

/// The generated ASEM program for a route name, with the name interned so
/// the dispatch entry can carry it as a `&'static str`.
///
/// The route vocabulary is finite ([`crate::evm::route::all_routes`]), so
/// interning leaks at most one string per route.
pub fn program_for(route: &str) -> Option<(&'static str, &'static architectura_core::SemProgram)> {
    use std::collections::BTreeSet;
    use std::sync::{Mutex, OnceLock};
    static NAMES: OnceLock<Mutex<BTreeSet<&'static str>>> = OnceLock::new();

    let program = generated::program_for(route)
        .or_else(|| scalar_generated::program_for(route))
        .or_else(|| external_generated::program_for(route))?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::evm::route::all_routes;

    /// A representative instruction for `route`, shaped as the normalizer
    /// shapes one.
    fn representative(route: Route) -> EvmInsn {
        let targets: Vec<OperandView> = (0..u64::from(match route {
            Route::Jump { cases } | Route::JumpI { cases } | Route::JumpMore { cases } => cases,
            _ => 0,
        }))
            .map(|index| imm64(0x100 + index))
            .collect();
        let operands = match route {
            Route::Push => vec![cell(0), imm256(&[0xab; 32])],
            Route::Dup => vec![cell(-3), cell(0), imm64(3)],
            Route::Swap => vec![cell(-1), cell(-4), imm64(4)],
            Route::Jump { .. } => {
                let mut operands = vec![cell(-1)];
                operands.extend(targets);
                operands.push(imm64(0x9999));
                operands
            }
            Route::JumpI { .. } => {
                let mut operands = vec![cell(-1), cell(-2)];
                operands.extend(targets);
                operands.push(imm64(0x9999));
                operands
            }
            Route::JumpMore { .. } => {
                let mut operands = vec![cell(0)];
                operands.extend(targets);
                operands.push(imm64(0x9999));
                operands
            }
            Route::Op(op) => {
                let pops = i64::from(op.pops());
                let mut operands: Vec<OperandView> = (0..pops).map(|i| cell(-1 - i)).collect();
                if op.pushes() == 1 {
                    operands.push(cell(-pops));
                }
                operands
            }
        };
        EvmInsn {
            address: 0x40,
            byte_len: 1,
            route,
            operands,
            flow: flow_of(route),
            opcode: None,
        }
    }

    #[test]
    fn every_program_verifies_against_the_instruction_shape_the_normalizer_builds() {
        for route in all_routes() {
            let name = route.to_string();
            let (name, program) = program_for(&name).expect("every route has a program");
            let insn = representative(route);
            let entry = architectura_core::SemEntry::nop(name).program(program);
            architectura_core::verify_program_for_insn_with_limits(
                program,
                &insn,
                &entry,
                &ResourceLimits::STANDARD,
            )
            .unwrap_or_else(|errors| panic!("{name}: {errors:?}"));
        }
    }

    #[test]
    fn stack_cells_scale_the_word_count_by_the_word_size() {
        let OperandView::Memory(view) = cell(-2) else {
            panic!("a stack cell is a memory operand");
        };
        assert_eq!(view.index, Some((EVM_SP, 32)));
        assert_eq!(view.displacement, -64);
        assert_eq!(view.space, STACK_SPACE);
        assert_eq!(view.size_bits, 256);
    }

    #[test]
    fn wide_immediates_are_big_endian_bytes() {
        let OperandView::Immediate(value) = imm256(&[0x12, 0x34]) else {
            panic!("an immediate");
        };
        assert_eq!(value.limbs(), &[0x1234, 0, 0, 0]);
        let mut bytes = [0_u8; 32];
        bytes[0] = 0x80;
        let OperandView::Immediate(value) = imm256(&bytes) else {
            panic!("an immediate");
        };
        assert_eq!(value.limbs(), &[0, 0, 0, 1 << 63]);
    }
}
