//! WebAssembly module/function decoding and ASEM-backed lifting.
//!
//! The public decoder deliberately starts at a validated function expression
//! rather than pretending that a byte stream is native machine code. The
//! decoder precomputes WebAssembly stack shapes and turns stack values into
//! stable synthetic registers. The actual arithmetic, memory, and control
//! semantics are generated at build time from `archsem-wasm/semantics/*.asem`.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use architectura_core::decoder::{
    DecodeOutcome, DecodedInsn, Decoder, FlowClass, InsnView, NoDecodeState,
};
use architectura_core::manifest::{
    AddressingModel, ArchManifest, Architecture, Extension, FlagModel, PrivilegeModel,
    StackDirection, StackModel,
};
use architectura_core::memory::{AddressSpaceAliasGroup, AddressSpaceDesc, MemoryAccessClass};
use architectura_core::mode::{CpuMode, DecoderModeId, ModeDesc, ModeProfile};
use architectura_core::operand::{AddrSpace, DecodedImmediate, MemoryView, OperandView};
use architectura_core::register::{
    RegisterBank, RegisterDesc, RegisterFile, RegisterRole, SubRegMap, WriteRules,
};
use architectura_core::{
    DecoderFailure, DecoderFailureKind, IrEmitter, LiftCtx, LiftError, ResourceLimits, SemEntry,
    SemanticControl, UnsupportedSemanticsReason,
};

mod cfg;
mod module;
pub use cfg::*;
pub use module::*;

/// The fWASM decoder used by this frontend.
pub use fwasm;
/// The parser types re-exported by the matching fWASM release.
///
/// The module API hands out `wasmparser` types directly — `ExternalKind` on an
/// export, `TableType`/`MemoryType`/`GlobalType` on the index spaces — so a
/// consumer must be able to name them without guessing at a version to depend
/// on separately.
pub use fwasm::wasmparser;

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub mod generated {
    include!(concat!(env!("OUT_DIR"), "/wasm/core_programs.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub mod scalar_generated {
    include!(concat!(env!("OUT_DIR"), "/wasm/scalar_programs.rs"));
}

/// Architectura's synthetic architecture identity for WebAssembly.
pub const WASM_ARCHITECTURE: Architecture = Architecture(4);
/// WebAssembly's 32-bit linear-memory index mode.
pub const WASM32: CpuMode = CpuMode(0);
/// WebAssembly's 64-bit linear-memory index mode (Memory64).
pub const WASM64: CpuMode = CpuMode(1);

/// The call link register (the return address a `call` writes).
pub const WASM_LINK: RegisterDesc = RegisterDesc::physical(0x0fff, 4, 32);
/// The operand-stack depth register.
pub const WASM_STACK_POINTER: RegisterDesc = RegisterDesc::physical(0x0ffe, 4, 32);
/// Operand-stack slot `n` is register `STACK_REGISTER_BASE + n`.
pub const STACK_REGISTER_BASE: u32 = 0x1000;
/// Local `n` (parameters first) is register `LOCAL_REGISTER_BASE + n`.
pub const LOCAL_REGISTER_BASE: u32 = 0x2000;
/// Global `n` is register `GLOBAL_REGISTER_BASE + n`.
pub const GLOBAL_REGISTER_BASE: u32 = 0x3000;

const REGISTER_WIDTHS: &[u16] = &[1, 8, 16, 32, 64, 128];
const WASM_REGISTER_BANKS: &[RegisterBank] = &[
    RegisterBank {
        name: "runtime",
        base_cid: 0,
        count: 1,
        widths: REGISTER_WIDTHS,
        sub_register_map: SubRegMap::None,
        role: RegisterRole::Physical,
        banked_by: None,
    },
    RegisterBank {
        name: "value-stack",
        base_cid: STACK_REGISTER_BASE,
        count: 4096,
        widths: REGISTER_WIDTHS,
        sub_register_map: SubRegMap::None,
        role: RegisterRole::Physical,
        banked_by: None,
    },
    RegisterBank {
        name: "locals",
        base_cid: LOCAL_REGISTER_BASE,
        count: 4096,
        widths: REGISTER_WIDTHS,
        sub_register_map: SubRegMap::None,
        role: RegisterRole::Physical,
        banked_by: None,
    },
    RegisterBank {
        name: "globals",
        base_cid: GLOBAL_REGISTER_BASE,
        count: 4096,
        widths: REGISTER_WIDTHS,
        sub_register_map: SubRegMap::None,
        role: RegisterRole::Physical,
        banked_by: None,
    },
];

const WASM_MODES: &[ModeDesc] = &[
    ModeDesc {
        id: WASM32,
        decoder_mode: DecoderModeId(0),
        profile: ModeProfile::flat(32),
    },
    ModeDesc {
        id: WASM64,
        decoder_mode: DecoderModeId(1),
        profile: ModeProfile::flat(64),
    },
];

const WASM_ADDRESS_SPACES: &[AddressSpaceDesc] = &[AddressSpaceDesc::fixed(
    AddrSpace::Data,
    "linear-memory",
    AddressSpaceAliasGroup(0),
    8,
    architectura_core::Endian::Little,
    MemoryAccessClass::NormalData,
)];

const WASM_EXTENSIONS: &[Extension] = &[Extension::new("mvp")];

/// Manifest used by the generic Architectura decoder and lift verifier.
pub const WASM_MANIFEST: ArchManifest = ArchManifest {
    name: "wasm32-mvp",
    id: WASM_ARCHITECTURE,
    modes: WASM_MODES,
    branch_delay_slots: 0,
    register_file: RegisterFile {
        banks: WASM_REGISTER_BANKS,
        zero_register: None,
        link_register: Some(WASM_LINK),
        stack_pointer: WASM_STACK_POINTER,
        write_rules: WriteRules::NONE,
    },
    flag_model: FlagModel::NONE,
    addressing: AddressingModel {
        has_segments: false,
        segment_bases: [None; 6],
        has_index_scale: false,
        has_writeback: architectura_core::WritebackKind::None,
        rip_relative: false,
        max_displacement_bits: 64,
        segment_caches: None,
    },
    privilege: PrivilegeModel::NONE,
    stack_model: StackModel {
        direction: StackDirection::Down,
        alignment_bytes: 1,
        sp: WASM_STACK_POINTER,
    },
    address_spaces: WASM_ADDRESS_SPACES,
    endianness: architectura_core::Endian::Little,
    extensions: WASM_EXTENSIONS,
    profiles: &[],
    architectural_value_kinds: &[],
    architectural_value_operations: &[],
    addressing_granularity_bits: 8,
};

/// WebAssembly value types used by the module validator and stack normalizer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WasmValueType {
    /// A value whose concrete WebAssembly type is preserved by validation but
    /// is outside the neutral state model of this crate.  Opaque proposal
    /// operators use this as a conservative stack placeholder; typed
    /// consumers treat it as a wildcard and retain their declared width.
    Unknown,
    I32,
    I64,
    F32,
    F64,
    V128,
    Reference(wasmparser::RefType),
}

impl WasmValueType {
    pub const fn bits(self) -> u16 {
        match self {
            Self::Unknown => 64,
            Self::I32 | Self::F32 => 32,
            Self::I64 | Self::F64 => 64,
            Self::V128 => 128,
            Self::Reference(_) => 64,
        }
    }
}

/// Decoder mnemonic / ASEM route identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WasmMnemonic(&'static str);

impl WasmMnemonic {
    pub const fn as_str(self) -> &'static str {
        self.0
    }
}

impl fmt::Display for WasmMnemonic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

/// Raw WebAssembly opcode plus the decoded immediates needed by the stack
/// normalizer. Proposal-prefixed operators without a structured neutral state
/// model are represented by [`WasmOpcode::Opaque`] and lifted through ASEM.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WasmOpcode {
    /// A validator-approved operator whose proposal-specific state is carried
    /// as an ASEM opaque operation.  The original name and validated stack
    /// arity remain available for diagnostics and stack normalization.
    Opaque {
        operator: String,
        stack_inputs: u32,
        stack_outputs: u32,
        block_params: Vec<WasmValueType>,
        result_types: Vec<WasmValueType>,
        delegate_depth: Option<u32>,
    },
    Nop,
    Unreachable,
    I32Const(i32),
    I64Const(i64),
    F32Const(u32),
    F64Const(u64),
    LocalGet(u32),
    LocalSet(u32),
    GlobalGet(u32),
    GlobalSet(u32),
    LocalTee(u32),
    I32Add,
    I32Sub,
    I32Mul,
    I32And,
    I32Or,
    I32Xor,
    I32Shl,
    I32ShrS,
    I32ShrU,
    I32Rotl,
    I32Rotr,
    I32DivS,
    I32DivU,
    I32RemS,
    I32RemU,
    I64Add,
    I64Sub,
    I64Mul,
    I64And,
    I64Or,
    I64Xor,
    I64Shl,
    I64ShrS,
    I64ShrU,
    I64Rotl,
    I64Rotr,
    I64DivS,
    I64DivU,
    I64RemS,
    I64RemU,
    I32Eqz,
    I64Eqz,
    I32Clz,
    I32Ctz,
    I32Popcnt,
    I64Clz,
    I64Ctz,
    I64Popcnt,
    I32Eq,
    I32Ne,
    I32LtS,
    I32LtU,
    I32GtS,
    I32GtU,
    I32LeS,
    I32LeU,
    I32GeS,
    I32GeU,
    I64Eq,
    I64Ne,
    I64LtS,
    I64LtU,
    I64GtS,
    I64GtU,
    I64LeS,
    I64LeU,
    I64GeS,
    I64GeU,
    F32Eq,
    F32Ne,
    F32Lt,
    F32Gt,
    F32Le,
    F32Ge,
    F64Eq,
    F64Ne,
    F64Lt,
    F64Gt,
    F64Le,
    F64Ge,
    F32Abs,
    F32Neg,
    F32Ceil,
    F32Floor,
    F32Trunc,
    F32Nearest,
    F32Sqrt,
    F32Add,
    F32Sub,
    F32Mul,
    F32Div,
    F32Min,
    F32Max,
    F32Copysign,
    F64Abs,
    F64Neg,
    F64Ceil,
    F64Floor,
    F64Trunc,
    F64Nearest,
    F64Sqrt,
    F64Add,
    F64Sub,
    F64Mul,
    F64Div,
    F64Min,
    F64Max,
    F64Copysign,
    I32Extend8S,
    I32Extend16S,
    I64Extend8S,
    I64Extend16S,
    I64Extend32S,
    I32WrapI64,
    I64ExtendI32S,
    I64ExtendI32U,
    I32TruncF32S,
    I32TruncF32U,
    I32TruncF64S,
    I32TruncF64U,
    I64TruncF32S,
    I64TruncF32U,
    I64TruncF64S,
    I64TruncF64U,
    F32ConvertI32S,
    F32ConvertI32U,
    F32ConvertI64S,
    F32ConvertI64U,
    F32DemoteF64,
    F64ConvertI32S,
    F64ConvertI32U,
    F64ConvertI64S,
    F64ConvertI64U,
    F64PromoteF32,
    I32ReinterpretF32,
    I64ReinterpretF64,
    F32ReinterpretI32,
    F64ReinterpretI64,
    I32TruncSatF32S,
    I32TruncSatF32U,
    I32TruncSatF64S,
    I32TruncSatF64U,
    I64TruncSatF32S,
    I64TruncSatF32U,
    I64TruncSatF64S,
    I64TruncSatF64U,
    I32Load {
        align: u32,
        offset: u64,
        memory_index: u32,
    },
    I64Load {
        align: u32,
        offset: u64,
        memory_index: u32,
    },
    F32Load {
        align: u32,
        offset: u64,
        memory_index: u32,
    },
    F64Load {
        align: u32,
        offset: u64,
        memory_index: u32,
    },
    I32Load8S {
        align: u32,
        offset: u64,
        memory_index: u32,
    },
    I32Load8U {
        align: u32,
        offset: u64,
        memory_index: u32,
    },
    I32Load16S {
        align: u32,
        offset: u64,
        memory_index: u32,
    },
    I32Load16U {
        align: u32,
        offset: u64,
        memory_index: u32,
    },
    I64Load8S {
        align: u32,
        offset: u64,
        memory_index: u32,
    },
    I64Load8U {
        align: u32,
        offset: u64,
        memory_index: u32,
    },
    I64Load16S {
        align: u32,
        offset: u64,
        memory_index: u32,
    },
    I64Load16U {
        align: u32,
        offset: u64,
        memory_index: u32,
    },
    I64Load32S {
        align: u32,
        offset: u64,
        memory_index: u32,
    },
    I64Load32U {
        align: u32,
        offset: u64,
        memory_index: u32,
    },
    V128Load {
        align: u32,
        offset: u64,
        memory_index: u32,
    },
    V128Const([u8; 16]),
    V128Not,
    V128And,
    V128AndNot,
    V128Or,
    V128Xor,
    V128Bitselect,
    V128AnyTrue,
    I32Store {
        align: u32,
        offset: u64,
        memory_index: u32,
    },
    I64Store {
        align: u32,
        offset: u64,
        memory_index: u32,
    },
    F32Store {
        align: u32,
        offset: u64,
        memory_index: u32,
    },
    F64Store {
        align: u32,
        offset: u64,
        memory_index: u32,
    },
    I32Store8 {
        align: u32,
        offset: u64,
        memory_index: u32,
    },
    I32Store16 {
        align: u32,
        offset: u64,
        memory_index: u32,
    },
    I64Store8 {
        align: u32,
        offset: u64,
        memory_index: u32,
    },
    I64Store16 {
        align: u32,
        offset: u64,
        memory_index: u32,
    },
    I64Store32 {
        align: u32,
        offset: u64,
        memory_index: u32,
    },
    V128Store {
        align: u32,
        offset: u64,
        memory_index: u32,
    },
    MemorySize(u32),
    MemoryGrow(u32),
    MemoryInit {
        data_index: u32,
        memory_index: u32,
    },
    DataDrop(u32),
    MemoryCopy {
        dst_memory: u32,
        src_memory: u32,
    },
    MemoryFill(u32),
    Drop,
    RefNull(WasmValueType),
    RefIsNull,
    RefFunc(u32),
    TableGet(u32),
    TableSet(u32),
    If,
    IfValue(WasmValueType),
    IfValues(Vec<WasmValueType>),
    IfTyped {
        params: Vec<WasmValueType>,
        results: Vec<WasmValueType>,
    },
    Else,
    Block,
    BlockValue(WasmValueType),
    BlockValues(Vec<WasmValueType>),
    BlockTyped {
        params: Vec<WasmValueType>,
        results: Vec<WasmValueType>,
    },
    Loop,
    LoopValue(WasmValueType),
    LoopValues(Vec<WasmValueType>),
    LoopTyped {
        params: Vec<WasmValueType>,
        results: Vec<WasmValueType>,
    },
    End,
    Br(u32),
    BrIf(u32),
    BrTable {
        targets: Vec<u32>,
        default: u32,
    },
    Call(u32),
    CallIndirect {
        type_index: u32,
        table_index: u32,
    },
    Return,
    Select,
}

impl WasmOpcode {
    fn flow(&self) -> FlowClass {
        match self {
            Self::Opaque { operator, .. } => opaque_flow(operator),
            Self::Unreachable => FlowClass::Exception,
            Self::Br(_) => FlowClass::UnconditionalBranch,
            Self::BrIf(_) => FlowClass::ConditionalBranch,
            Self::BrTable { .. } => FlowClass::IndirectBranch,
            // A typed `if` (`if (result t)`, `if (param …)`) is still a branch
            // to its else or end. Classifying only the bare `If` leaves those
            // targets out of a leader set built from this class.
            Self::If | Self::IfValue(_) | Self::IfValues(_) | Self::IfTyped { .. } => {
                FlowClass::ConditionalBranch
            }
            Self::Else => FlowClass::UnconditionalBranch,
            Self::Call(_) => FlowClass::Call,
            Self::CallIndirect { .. } => FlowClass::IndirectCall,
            Self::Return => FlowClass::Return,
            _ => FlowClass::Sequential,
        }
    }
}

fn opaque_flow(operator: &str) -> FlowClass {
    match operator {
        "THROW" | "THROW_REF" | "RETHROW" | "SUSPEND" => FlowClass::Exception,
        "RETURN_CALL" | "RETURN_CALL_INDIRECT" | "RETURN_CALL_REF" => FlowClass::Return,
        "CALL_REF" => FlowClass::IndirectCall,
        "BR_ON_CAST"
        | "BR_ON_CAST_FAIL"
        | "BR_ON_NULL"
        | "BR_ON_NON_NULL"
        | "BR_ON_CAST_DESC_EQ"
        | "BR_ON_CAST_DESC_EQ_FAIL" => FlowClass::ConditionalBranch,
        "DELEGATE" => FlowClass::UnconditionalBranch,
        _ => FlowClass::Sequential,
    }
}

fn is_opaque_control_start(operator: &str) -> bool {
    matches!(operator, "TRY" | "TRY_TABLE")
}

fn is_opaque_catch(operator: &str) -> bool {
    matches!(operator, "CATCH" | "CATCH_ALL")
}

/// One normalized instruction. Stack operands are synthetic registers whose
/// identity is stable for the function's abstract stack shape.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WasmInsn {
    opcode: WasmOpcode,
    mnemonic: WasmMnemonic,
    operands: Vec<OperandView>,
    width: u16,
    address: u64,
    byte_len: usize,
    flow: FlowClass,
}

impl WasmInsn {
    pub fn opcode(&self) -> &WasmOpcode {
        &self.opcode
    }

    pub const fn mnemonic_id(&self) -> WasmMnemonic {
        self.mnemonic
    }

    pub fn operands(&self) -> &[OperandView] {
        &self.operands
    }
}

impl InsnView for WasmInsn {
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

impl DecodedInsn for WasmInsn {
    type Mnemonic = WasmMnemonic;

    fn mnemonic(&self) -> Self::Mnemonic {
        self.mnemonic
    }
}

/// The module-level surroundings a function body is decoded against: what its
/// locals and globals are, and the type/table/memory spaces its instructions
/// index into. Grouped rather than passed as eight positional arguments, since
/// `locals` and `function_results` are both slices of `WasmValueType` and four
/// more are `Option<&[_]>`.
#[derive(Clone, Copy, Default)]
pub(crate) struct WasmDecodeContext<'a> {
    pub(crate) locals: &'a [WasmValueType],
    pub(crate) globals: &'a [WasmValueType],
    pub(crate) block_types: Option<&'a [WasmTypeDef]>,
    pub(crate) table_types: Option<&'a [wasmparser::TableType]>,
    pub(crate) memory_types: Option<&'a [wasmparser::MemoryType]>,
    pub(crate) function_types: Option<&'a [WasmFuncType]>,
    pub(crate) function_results: Option<&'a [WasmValueType]>,
    pub(crate) opaque_operators: Option<&'a [WasmOperator]>,
}

/// A function's predecoded, stack-normalized instruction sequence.
#[derive(Clone, Debug)]
pub struct WasmFunction {
    instructions: Vec<WasmInsn>,
    by_address: BTreeMap<u64, usize>,
    code_base: u64,
    code_len: usize,
}

impl WasmFunction {
    /// Decode a function expression whose bytes include its final `end` opcode.
    /// Locals and globals are supplied in declaration order.
    pub fn decode(
        bytes: &[u8],
        locals: &[WasmValueType],
        globals: &[WasmValueType],
    ) -> Result<Self, WasmDecodeError> {
        Self::decode_at(0, bytes, locals, globals)
    }

    /// Decode at a caller-selected code address. Direct branch targets are
    /// emitted as absolute 32-bit code addresses for the generic CFG driver.
    pub fn decode_at(
        code_base: u64,
        bytes: &[u8],
        locals: &[WasmValueType],
        globals: &[WasmValueType],
    ) -> Result<Self, WasmDecodeError> {
        Self::decode_at_with_context(
            code_base,
            bytes,
            WasmDecodeContext {
                locals,
                globals,
                ..Default::default()
            },
        )
    }

    pub(crate) fn decode_at_with_context(
        code_base: u64,
        bytes: &[u8],
        context: WasmDecodeContext<'_>,
    ) -> Result<Self, WasmDecodeError> {
        let mut features = WasmFeatures::default();
        features.set(WasmProposal::LegacyExceptions, true);
        Self::decode_at_with_features(code_base, bytes, context, features)
    }

    pub(crate) fn decode_at_with_features(
        code_base: u64,
        bytes: &[u8],
        context: WasmDecodeContext<'_>,
        features: WasmFeatures,
    ) -> Result<Self, WasmDecodeError> {
        let WasmDecodeContext {
            locals,
            globals,
            block_types,
            table_types,
            memory_types,
            function_types,
            function_results,
            opaque_operators,
        } = context;
        if code_base > u64::from(u32::MAX) || bytes.len() as u64 > u64::from(u32::MAX) - code_base {
            return Err(WasmDecodeError::invalid(
                0,
                "code base does not fit wasm32 addresses",
            ));
        }
        let raw = parse_raw_with_types(
            bytes,
            block_types,
            memory_types,
            code_base,
            opaque_operators,
            features,
        )?;
        let pairs = pair_control(&raw)?;
        let mut frame = Vec::<WasmValueType>::new();
        let mut controls = Vec::<ActiveControl>::new();
        let mut function_unreachable = false;
        if let Some(results) = function_results {
            controls.push(ActiveControl {
                loop_body: false,
                label_height: 0,
                params: Vec::new(),
                result_types: results.to_vec(),
                unreachable: false,
                body_address: 0,
                else_address: 0,
                end_address: code_base + bytes.len() as u64,
            });
        }
        let mut instructions = Vec::with_capacity(raw.len());
        macro_rules! pop_stack {
            ($frame:expr, $expected:expr, $offset:expr) => {
                pop_typed_polymorphic(
                    $frame,
                    $expected,
                    $offset,
                    controls.last(),
                    function_unreachable,
                )
            };
        }

        for (index, raw_insn) in raw.iter().enumerate() {
            let address = code_base + raw_insn.offset as u64;
            let next_address = address + raw_insn.byte_len as u64;
            let opcode = raw_insn.opcode.clone();
            let mut operands = Vec::new();
            let mut width = 32;
            let mnemonic;

            match &opcode {
                WasmOpcode::Nop => mnemonic = WasmMnemonic("NOP"),
                WasmOpcode::Unreachable => {
                    mark_current_control_unreachable(
                        &mut frame,
                        &mut controls,
                        &mut function_unreachable,
                    );
                    mnemonic = WasmMnemonic("UNREACHABLE");
                }
                WasmOpcode::I32Const(value) => {
                    mnemonic = WasmMnemonic("I32_CONST");
                    width = 32;
                    operands.push(stack_register(frame.len(), WasmValueType::I32));
                    operands.push(immediate((*value as u32) as u64, 32)?);
                    frame.push(WasmValueType::I32);
                }
                WasmOpcode::I64Const(value) => {
                    mnemonic = WasmMnemonic("I64_CONST");
                    width = 64;
                    operands.push(stack_register(frame.len(), WasmValueType::I64));
                    operands.push(immediate(*value as u64, 64)?);
                    frame.push(WasmValueType::I64);
                }
                WasmOpcode::F32Const(value) => {
                    mnemonic = WasmMnemonic("F32_CONST");
                    width = 32;
                    operands.push(stack_register(frame.len(), WasmValueType::F32));
                    operands.push(immediate(u64::from(*value), 32)?);
                    frame.push(WasmValueType::F32);
                }
                WasmOpcode::F64Const(value) => {
                    mnemonic = WasmMnemonic("F64_CONST");
                    width = 64;
                    operands.push(stack_register(frame.len(), WasmValueType::F64));
                    operands.push(immediate(*value, 64)?);
                    frame.push(WasmValueType::F64);
                }
                WasmOpcode::LocalGet(local) => {
                    let value_type = *locals.get(*local as usize).ok_or_else(|| {
                        WasmDecodeError::invalid(raw_insn.offset, "local.get index is out of range")
                    })?;
                    mnemonic = typed_copy_mnemonic("LOCAL_GET", value_type);
                    width = value_type.bits();
                    operands.push(stack_register(frame.len(), value_type));
                    operands.push(local_register(*local, value_type));
                    frame.push(value_type);
                }
                WasmOpcode::LocalSet(local) => {
                    let value_type = *locals.get(*local as usize).ok_or_else(|| {
                        WasmDecodeError::invalid(raw_insn.offset, "local.set index is out of range")
                    })?;
                    let source = pop_stack!(&mut frame, value_type, raw_insn.offset)?;
                    mnemonic = typed_copy_mnemonic("LOCAL_SET", value_type);
                    width = value_type.bits();
                    operands.push(local_register(*local, value_type));
                    operands.push(stack_register(source, value_type));
                }
                WasmOpcode::LocalTee(local) => {
                    let value_type = *locals.get(*local as usize).ok_or_else(|| {
                        WasmDecodeError::invalid(raw_insn.offset, "local.tee index is out of range")
                    })?;
                    let source = pop_stack!(&mut frame, value_type, raw_insn.offset)?;
                    mnemonic = typed_copy_mnemonic("LOCAL_TEE", value_type);
                    width = value_type.bits();
                    operands.push(local_register(*local, value_type));
                    operands.push(stack_register(source, value_type));
                    operands.push(stack_register(source, value_type));
                    frame.push(value_type);
                }
                WasmOpcode::GlobalGet(global) => {
                    let value_type = *globals.get(*global as usize).ok_or_else(|| {
                        WasmDecodeError::invalid(
                            raw_insn.offset,
                            "global.get index is out of range",
                        )
                    })?;
                    mnemonic = typed_copy_mnemonic("GLOBAL_GET", value_type);
                    width = value_type.bits();
                    operands.push(stack_register(frame.len(), value_type));
                    operands.push(global_register(*global, value_type));
                    frame.push(value_type);
                }
                WasmOpcode::GlobalSet(global) => {
                    let value_type = *globals.get(*global as usize).ok_or_else(|| {
                        WasmDecodeError::invalid(
                            raw_insn.offset,
                            "global.set index is out of range",
                        )
                    })?;
                    let source = pop_stack!(&mut frame, value_type, raw_insn.offset)?;
                    mnemonic = typed_copy_mnemonic("GLOBAL_SET", value_type);
                    width = value_type.bits();
                    operands.push(global_register(*global, value_type));
                    operands.push(stack_register(source, value_type));
                }
                WasmOpcode::I32Eqz
                | WasmOpcode::I64Eqz
                | WasmOpcode::I32Clz
                | WasmOpcode::I32Ctz
                | WasmOpcode::I32Popcnt
                | WasmOpcode::I64Clz
                | WasmOpcode::I64Ctz
                | WasmOpcode::I64Popcnt
                | WasmOpcode::I32Extend8S
                | WasmOpcode::I32Extend16S
                | WasmOpcode::I64Extend8S
                | WasmOpcode::I64Extend16S
                | WasmOpcode::I64Extend32S
                | WasmOpcode::I32WrapI64
                | WasmOpcode::I64ExtendI32S
                | WasmOpcode::I64ExtendI32U => {
                    let value_type = if matches!(
                        opcode,
                        WasmOpcode::I32Eqz
                            | WasmOpcode::I32Clz
                            | WasmOpcode::I32Ctz
                            | WasmOpcode::I32Popcnt
                            | WasmOpcode::I32Extend8S
                            | WasmOpcode::I32Extend16S
                            | WasmOpcode::I32WrapI64
                    ) {
                        WasmValueType::I32
                    } else {
                        WasmValueType::I64
                    };
                    let source_type = if matches!(opcode, WasmOpcode::I32WrapI64) {
                        WasmValueType::I64
                    } else if matches!(
                        opcode,
                        WasmOpcode::I64ExtendI32S | WasmOpcode::I64ExtendI32U
                    ) {
                        WasmValueType::I32
                    } else {
                        value_type
                    };
                    let source = pop_stack!(&mut frame, source_type, raw_insn.offset)?;
                    mnemonic = if matches!(opcode, WasmOpcode::I32Eqz | WasmOpcode::I64Eqz) {
                        WasmMnemonic(if value_type == WasmValueType::I32 {
                            "I32_EQZ"
                        } else {
                            "I64_EQZ"
                        })
                    } else {
                        integer_mnemonic(&opcode)
                    };
                    width = value_type.bits();
                    operands.push(stack_register(source, source_type));
                    operands.push(stack_register(
                        source,
                        if matches!(opcode, WasmOpcode::I32Eqz | WasmOpcode::I64Eqz) {
                            WasmValueType::I32
                        } else {
                            value_type
                        },
                    ));
                    frame.push(
                        if matches!(opcode, WasmOpcode::I32Eqz | WasmOpcode::I64Eqz) {
                            WasmValueType::I32
                        } else {
                            value_type
                        },
                    );
                }
                WasmOpcode::I32TruncF32S
                | WasmOpcode::I32TruncF32U
                | WasmOpcode::I32TruncF64S
                | WasmOpcode::I32TruncF64U
                | WasmOpcode::I64TruncF32S
                | WasmOpcode::I64TruncF32U
                | WasmOpcode::I64TruncF64S
                | WasmOpcode::I64TruncF64U
                | WasmOpcode::I32TruncSatF32S
                | WasmOpcode::I32TruncSatF32U
                | WasmOpcode::I32TruncSatF64S
                | WasmOpcode::I32TruncSatF64U
                | WasmOpcode::I64TruncSatF32S
                | WasmOpcode::I64TruncSatF32U
                | WasmOpcode::I64TruncSatF64S
                | WasmOpcode::I64TruncSatF64U => {
                    let result_type = if matches!(
                        opcode,
                        WasmOpcode::I32TruncF32S
                            | WasmOpcode::I32TruncF32U
                            | WasmOpcode::I32TruncF64S
                            | WasmOpcode::I32TruncF64U
                            | WasmOpcode::I32TruncSatF32S
                            | WasmOpcode::I32TruncSatF32U
                            | WasmOpcode::I32TruncSatF64S
                            | WasmOpcode::I32TruncSatF64U
                    ) {
                        WasmValueType::I32
                    } else {
                        WasmValueType::I64
                    };
                    let source_type = if matches!(
                        opcode,
                        WasmOpcode::I32TruncF32S
                            | WasmOpcode::I32TruncF32U
                            | WasmOpcode::I64TruncF32S
                            | WasmOpcode::I64TruncF32U
                            | WasmOpcode::I32TruncSatF32S
                            | WasmOpcode::I32TruncSatF32U
                            | WasmOpcode::I64TruncSatF32S
                            | WasmOpcode::I64TruncSatF32U
                    ) {
                        WasmValueType::F32
                    } else {
                        WasmValueType::F64
                    };
                    let source = pop_stack!(&mut frame, source_type, raw_insn.offset)?;
                    mnemonic = integer_mnemonic(&opcode);
                    width = result_type.bits();
                    operands.push(stack_register(source, source_type));
                    operands.push(stack_register(source, result_type));
                    frame.push(result_type);
                }
                WasmOpcode::F32ConvertI32S
                | WasmOpcode::F32ConvertI32U
                | WasmOpcode::F32ConvertI64S
                | WasmOpcode::F32ConvertI64U
                | WasmOpcode::F32DemoteF64
                | WasmOpcode::F64ConvertI32S
                | WasmOpcode::F64ConvertI32U
                | WasmOpcode::F64ConvertI64S
                | WasmOpcode::F64ConvertI64U
                | WasmOpcode::F64PromoteF32 => {
                    let result_type = if matches!(
                        opcode,
                        WasmOpcode::F32ConvertI32S
                            | WasmOpcode::F32ConvertI32U
                            | WasmOpcode::F32ConvertI64S
                            | WasmOpcode::F32ConvertI64U
                            | WasmOpcode::F32DemoteF64
                    ) {
                        WasmValueType::F32
                    } else {
                        WasmValueType::F64
                    };
                    let source_type = if matches!(
                        opcode,
                        WasmOpcode::F32ConvertI32S
                            | WasmOpcode::F32ConvertI32U
                            | WasmOpcode::F64ConvertI32S
                            | WasmOpcode::F64ConvertI32U
                    ) {
                        WasmValueType::I32
                    } else if matches!(
                        opcode,
                        WasmOpcode::F32ConvertI64S
                            | WasmOpcode::F32ConvertI64U
                            | WasmOpcode::F64ConvertI64S
                            | WasmOpcode::F64ConvertI64U
                    ) {
                        WasmValueType::I64
                    } else if matches!(opcode, WasmOpcode::F32DemoteF64) {
                        WasmValueType::F64
                    } else {
                        WasmValueType::F32
                    };
                    let source = pop_stack!(&mut frame, source_type, raw_insn.offset)?;
                    mnemonic = float_mnemonic(&opcode);
                    width = result_type.bits();
                    operands.push(stack_register(source, source_type));
                    operands.push(stack_register(source, result_type));
                    frame.push(result_type);
                }
                WasmOpcode::I32ReinterpretF32
                | WasmOpcode::I64ReinterpretF64
                | WasmOpcode::F32ReinterpretI32
                | WasmOpcode::F64ReinterpretI64 => {
                    let (source_type, result_type) = match opcode {
                        WasmOpcode::I32ReinterpretF32 => (WasmValueType::F32, WasmValueType::I32),
                        WasmOpcode::I64ReinterpretF64 => (WasmValueType::F64, WasmValueType::I64),
                        WasmOpcode::F32ReinterpretI32 => (WasmValueType::I32, WasmValueType::F32),
                        WasmOpcode::F64ReinterpretI64 => (WasmValueType::I64, WasmValueType::F64),
                        _ => unreachable!(),
                    };
                    let source = pop_stack!(&mut frame, source_type, raw_insn.offset)?;
                    mnemonic = float_mnemonic(&opcode);
                    width = result_type.bits();
                    operands.push(stack_register(source, source_type));
                    operands.push(stack_register(source, result_type));
                    frame.push(result_type);
                }
                WasmOpcode::I32Add
                | WasmOpcode::I32Sub
                | WasmOpcode::I32Mul
                | WasmOpcode::I32And
                | WasmOpcode::I32Or
                | WasmOpcode::I32Xor
                | WasmOpcode::I32Shl
                | WasmOpcode::I32ShrS
                | WasmOpcode::I32ShrU
                | WasmOpcode::I32Rotl
                | WasmOpcode::I32Rotr
                | WasmOpcode::I32DivS
                | WasmOpcode::I32DivU
                | WasmOpcode::I32RemS
                | WasmOpcode::I32RemU
                | WasmOpcode::I64Add
                | WasmOpcode::I64Sub
                | WasmOpcode::I64Mul
                | WasmOpcode::I64And
                | WasmOpcode::I64Or
                | WasmOpcode::I64Xor
                | WasmOpcode::I64Shl
                | WasmOpcode::I64ShrS
                | WasmOpcode::I64ShrU
                | WasmOpcode::I64Rotl
                | WasmOpcode::I64Rotr
                | WasmOpcode::I64DivS
                | WasmOpcode::I64DivU
                | WasmOpcode::I64RemS
                | WasmOpcode::I64RemU => {
                    let value_type = if matches!(
                        opcode,
                        WasmOpcode::I32Add
                            | WasmOpcode::I32Sub
                            | WasmOpcode::I32Mul
                            | WasmOpcode::I32And
                            | WasmOpcode::I32Or
                            | WasmOpcode::I32Xor
                            | WasmOpcode::I32Shl
                            | WasmOpcode::I32ShrS
                            | WasmOpcode::I32ShrU
                            | WasmOpcode::I32Rotl
                            | WasmOpcode::I32Rotr
                            | WasmOpcode::I32DivS
                            | WasmOpcode::I32DivU
                            | WasmOpcode::I32RemS
                            | WasmOpcode::I32RemU
                    ) {
                        WasmValueType::I32
                    } else {
                        WasmValueType::I64
                    };
                    let rhs = pop_stack!(&mut frame, value_type, raw_insn.offset)?;
                    let lhs = pop_stack!(&mut frame, value_type, raw_insn.offset)?;
                    mnemonic = integer_mnemonic(&opcode);
                    width = value_type.bits();
                    operands.push(stack_register(lhs, value_type));
                    operands.push(stack_register(rhs, value_type));
                    operands.push(stack_register(lhs, value_type));
                    frame.push(value_type);
                }
                WasmOpcode::I32Eq
                | WasmOpcode::I32Ne
                | WasmOpcode::I32LtS
                | WasmOpcode::I32LtU
                | WasmOpcode::I32GtS
                | WasmOpcode::I32GtU
                | WasmOpcode::I32LeS
                | WasmOpcode::I32LeU
                | WasmOpcode::I32GeS
                | WasmOpcode::I32GeU
                | WasmOpcode::I64Eq
                | WasmOpcode::I64Ne
                | WasmOpcode::I64LtS
                | WasmOpcode::I64LtU
                | WasmOpcode::I64GtS
                | WasmOpcode::I64GtU
                | WasmOpcode::I64LeS
                | WasmOpcode::I64LeU
                | WasmOpcode::I64GeS
                | WasmOpcode::I64GeU => {
                    let value_type = if matches!(
                        opcode,
                        WasmOpcode::I32Eq
                            | WasmOpcode::I32Ne
                            | WasmOpcode::I32LtS
                            | WasmOpcode::I32LtU
                            | WasmOpcode::I32GtS
                            | WasmOpcode::I32GtU
                            | WasmOpcode::I32LeS
                            | WasmOpcode::I32LeU
                            | WasmOpcode::I32GeS
                            | WasmOpcode::I32GeU
                    ) {
                        WasmValueType::I32
                    } else {
                        WasmValueType::I64
                    };
                    let rhs = pop_stack!(&mut frame, value_type, raw_insn.offset)?;
                    let lhs = pop_stack!(&mut frame, value_type, raw_insn.offset)?;
                    mnemonic = integer_mnemonic(&opcode);
                    width = value_type.bits();
                    operands.push(stack_register(lhs, value_type));
                    operands.push(stack_register(rhs, value_type));
                    operands.push(stack_register(lhs, WasmValueType::I32));
                    frame.push(WasmValueType::I32);
                }
                WasmOpcode::F32Eq
                | WasmOpcode::F32Ne
                | WasmOpcode::F32Lt
                | WasmOpcode::F32Gt
                | WasmOpcode::F32Le
                | WasmOpcode::F32Ge
                | WasmOpcode::F64Eq
                | WasmOpcode::F64Ne
                | WasmOpcode::F64Lt
                | WasmOpcode::F64Gt
                | WasmOpcode::F64Le
                | WasmOpcode::F64Ge => {
                    let value_type = if matches!(
                        opcode,
                        WasmOpcode::F32Eq
                            | WasmOpcode::F32Ne
                            | WasmOpcode::F32Lt
                            | WasmOpcode::F32Gt
                            | WasmOpcode::F32Le
                            | WasmOpcode::F32Ge
                    ) {
                        WasmValueType::F32
                    } else {
                        WasmValueType::F64
                    };
                    let rhs = pop_stack!(&mut frame, value_type, raw_insn.offset)?;
                    let lhs = pop_stack!(&mut frame, value_type, raw_insn.offset)?;
                    mnemonic = float_mnemonic(&opcode);
                    width = value_type.bits();
                    operands.push(stack_register(lhs, value_type));
                    operands.push(stack_register(rhs, value_type));
                    operands.push(stack_register(lhs, WasmValueType::I32));
                    frame.push(WasmValueType::I32);
                }
                WasmOpcode::F32Abs
                | WasmOpcode::F32Neg
                | WasmOpcode::F32Ceil
                | WasmOpcode::F32Floor
                | WasmOpcode::F32Trunc
                | WasmOpcode::F32Nearest
                | WasmOpcode::F32Sqrt
                | WasmOpcode::F64Abs
                | WasmOpcode::F64Neg
                | WasmOpcode::F64Ceil
                | WasmOpcode::F64Floor
                | WasmOpcode::F64Trunc
                | WasmOpcode::F64Nearest
                | WasmOpcode::F64Sqrt => {
                    let value_type = if matches!(
                        opcode,
                        WasmOpcode::F32Abs
                            | WasmOpcode::F32Neg
                            | WasmOpcode::F32Ceil
                            | WasmOpcode::F32Floor
                            | WasmOpcode::F32Trunc
                            | WasmOpcode::F32Nearest
                            | WasmOpcode::F32Sqrt
                    ) {
                        WasmValueType::F32
                    } else {
                        WasmValueType::F64
                    };
                    let source = pop_stack!(&mut frame, value_type, raw_insn.offset)?;
                    mnemonic = float_mnemonic(&opcode);
                    width = value_type.bits();
                    operands.push(stack_register(source, value_type));
                    operands.push(stack_register(source, value_type));
                    frame.push(value_type);
                }
                WasmOpcode::F32Add
                | WasmOpcode::F32Sub
                | WasmOpcode::F32Mul
                | WasmOpcode::F32Div
                | WasmOpcode::F32Min
                | WasmOpcode::F32Max
                | WasmOpcode::F32Copysign => {
                    let rhs = pop_stack!(&mut frame, WasmValueType::F32, raw_insn.offset)?;
                    let lhs = pop_stack!(&mut frame, WasmValueType::F32, raw_insn.offset)?;
                    mnemonic = float_mnemonic(&opcode);
                    width = 32;
                    operands.push(stack_register(lhs, WasmValueType::F32));
                    operands.push(stack_register(rhs, WasmValueType::F32));
                    operands.push(stack_register(lhs, WasmValueType::F32));
                    frame.push(WasmValueType::F32);
                }
                WasmOpcode::F64Add
                | WasmOpcode::F64Sub
                | WasmOpcode::F64Mul
                | WasmOpcode::F64Div
                | WasmOpcode::F64Min
                | WasmOpcode::F64Max
                | WasmOpcode::F64Copysign => {
                    let rhs = pop_stack!(&mut frame, WasmValueType::F64, raw_insn.offset)?;
                    let lhs = pop_stack!(&mut frame, WasmValueType::F64, raw_insn.offset)?;
                    mnemonic = float_mnemonic(&opcode);
                    width = 64;
                    operands.push(stack_register(lhs, WasmValueType::F64));
                    operands.push(stack_register(rhs, WasmValueType::F64));
                    operands.push(stack_register(lhs, WasmValueType::F64));
                    frame.push(WasmValueType::F64);
                }
                WasmOpcode::I32Load {
                    align: _,
                    offset,
                    memory_index,
                } => {
                    normalize_load(
                        &mut frame,
                        &mut operands,
                        MemoryAccess {
                            value_type: WasmValueType::I32,
                            access_bits: 32,
                            offset: *offset,
                            memory_index: *memory_index,
                            byte_offset: raw_insn.offset,
                        },
                        controls.last(),
                        function_unreachable,
                    )?;
                    mnemonic = WasmMnemonic("I32_LOAD");
                    width = 32;
                }
                WasmOpcode::I64Load {
                    align: _,
                    offset,
                    memory_index,
                } => {
                    normalize_load(
                        &mut frame,
                        &mut operands,
                        MemoryAccess {
                            value_type: WasmValueType::I64,
                            access_bits: 64,
                            offset: *offset,
                            memory_index: *memory_index,
                            byte_offset: raw_insn.offset,
                        },
                        controls.last(),
                        function_unreachable,
                    )?;
                    mnemonic = WasmMnemonic("I64_LOAD");
                    width = 64;
                }
                WasmOpcode::F32Load {
                    align: _,
                    offset,
                    memory_index,
                } => {
                    normalize_load(
                        &mut frame,
                        &mut operands,
                        MemoryAccess {
                            value_type: WasmValueType::F32,
                            access_bits: 32,
                            offset: *offset,
                            memory_index: *memory_index,
                            byte_offset: raw_insn.offset,
                        },
                        controls.last(),
                        function_unreachable,
                    )?;
                    mnemonic = WasmMnemonic("F32_LOAD");
                    width = 32;
                }
                WasmOpcode::F64Load {
                    align: _,
                    offset,
                    memory_index,
                } => {
                    normalize_load(
                        &mut frame,
                        &mut operands,
                        MemoryAccess {
                            value_type: WasmValueType::F64,
                            access_bits: 64,
                            offset: *offset,
                            memory_index: *memory_index,
                            byte_offset: raw_insn.offset,
                        },
                        controls.last(),
                        function_unreachable,
                    )?;
                    mnemonic = WasmMnemonic("F64_LOAD");
                    width = 64;
                }
                WasmOpcode::V128Const(value) => {
                    let value_type = WasmValueType::V128;
                    mnemonic = WasmMnemonic("V128_CONST");
                    width = 128;
                    operands.push(stack_register(frame.len(), value_type));
                    operands.push(immediate128(u128::from_le_bytes(*value), 128)?);
                    frame.push(value_type);
                }
                WasmOpcode::V128Not => {
                    let source = pop_stack!(&mut frame, WasmValueType::V128, raw_insn.offset)?;
                    mnemonic = WasmMnemonic("V128_NOT");
                    width = 128;
                    operands.push(stack_register(source, WasmValueType::V128));
                    operands.push(stack_register(source, WasmValueType::V128));
                    frame.push(WasmValueType::V128);
                }
                WasmOpcode::V128And
                | WasmOpcode::V128AndNot
                | WasmOpcode::V128Or
                | WasmOpcode::V128Xor => {
                    let rhs = pop_stack!(&mut frame, WasmValueType::V128, raw_insn.offset)?;
                    let lhs = pop_stack!(&mut frame, WasmValueType::V128, raw_insn.offset)?;
                    mnemonic = WasmMnemonic(match opcode {
                        WasmOpcode::V128And => "V128_AND",
                        WasmOpcode::V128AndNot => "V128_ANDNOT",
                        WasmOpcode::V128Or => "V128_OR",
                        WasmOpcode::V128Xor => "V128_XOR",
                        _ => unreachable!(),
                    });
                    width = 128;
                    operands.push(stack_register(lhs, WasmValueType::V128));
                    operands.push(stack_register(rhs, WasmValueType::V128));
                    operands.push(stack_register(lhs, WasmValueType::V128));
                    frame.push(WasmValueType::V128);
                }
                WasmOpcode::V128Bitselect => {
                    let mask = pop_stack!(&mut frame, WasmValueType::V128, raw_insn.offset)?;
                    let rhs = pop_stack!(&mut frame, WasmValueType::V128, raw_insn.offset)?;
                    let lhs = pop_stack!(&mut frame, WasmValueType::V128, raw_insn.offset)?;
                    mnemonic = WasmMnemonic("V128_BITSELECT");
                    width = 128;
                    operands.push(stack_register(lhs, WasmValueType::V128));
                    operands.push(stack_register(rhs, WasmValueType::V128));
                    operands.push(stack_register(mask, WasmValueType::V128));
                    operands.push(stack_register(lhs, WasmValueType::V128));
                    frame.push(WasmValueType::V128);
                }
                WasmOpcode::V128AnyTrue => {
                    let source = pop_stack!(&mut frame, WasmValueType::V128, raw_insn.offset)?;
                    mnemonic = WasmMnemonic("V128_ANY_TRUE");
                    width = 32;
                    operands.push(stack_register(source, WasmValueType::V128));
                    operands.push(stack_register(source, WasmValueType::I32));
                    frame.push(WasmValueType::I32);
                }
                WasmOpcode::V128Load {
                    align: _,
                    offset,
                    memory_index,
                } => {
                    normalize_load(
                        &mut frame,
                        &mut operands,
                        MemoryAccess {
                            value_type: WasmValueType::V128,
                            access_bits: 128,
                            offset: *offset,
                            memory_index: *memory_index,
                            byte_offset: raw_insn.offset,
                        },
                        controls.last(),
                        function_unreachable,
                    )?;
                    mnemonic = WasmMnemonic("V128_LOAD");
                    width = 128;
                }
                WasmOpcode::I32Store {
                    align: _,
                    offset,
                    memory_index,
                } => {
                    normalize_store(
                        &mut frame,
                        &mut operands,
                        MemoryAccess {
                            value_type: WasmValueType::I32,
                            access_bits: 32,
                            offset: *offset,
                            memory_index: *memory_index,
                            byte_offset: raw_insn.offset,
                        },
                        controls.last(),
                        function_unreachable,
                    )?;
                    mnemonic = WasmMnemonic("I32_STORE");
                    width = 32;
                }
                WasmOpcode::I64Store {
                    align: _,
                    offset,
                    memory_index,
                } => {
                    normalize_store(
                        &mut frame,
                        &mut operands,
                        MemoryAccess {
                            value_type: WasmValueType::I64,
                            access_bits: 64,
                            offset: *offset,
                            memory_index: *memory_index,
                            byte_offset: raw_insn.offset,
                        },
                        controls.last(),
                        function_unreachable,
                    )?;
                    mnemonic = WasmMnemonic("I64_STORE");
                    width = 64;
                }
                WasmOpcode::F32Store {
                    align: _,
                    offset,
                    memory_index,
                } => {
                    normalize_store(
                        &mut frame,
                        &mut operands,
                        MemoryAccess {
                            value_type: WasmValueType::F32,
                            access_bits: 32,
                            offset: *offset,
                            memory_index: *memory_index,
                            byte_offset: raw_insn.offset,
                        },
                        controls.last(),
                        function_unreachable,
                    )?;
                    mnemonic = WasmMnemonic("F32_STORE");
                    width = 32;
                }
                WasmOpcode::F64Store {
                    align: _,
                    offset,
                    memory_index,
                } => {
                    normalize_store(
                        &mut frame,
                        &mut operands,
                        MemoryAccess {
                            value_type: WasmValueType::F64,
                            access_bits: 64,
                            offset: *offset,
                            memory_index: *memory_index,
                            byte_offset: raw_insn.offset,
                        },
                        controls.last(),
                        function_unreachable,
                    )?;
                    mnemonic = WasmMnemonic("F64_STORE");
                    width = 64;
                }
                WasmOpcode::V128Store {
                    align: _,
                    offset,
                    memory_index,
                } => {
                    normalize_store(
                        &mut frame,
                        &mut operands,
                        MemoryAccess {
                            value_type: WasmValueType::V128,
                            access_bits: 128,
                            offset: *offset,
                            memory_index: *memory_index,
                            byte_offset: raw_insn.offset,
                        },
                        controls.last(),
                        function_unreachable,
                    )?;
                    mnemonic = WasmMnemonic("V128_STORE");
                    width = 128;
                }
                WasmOpcode::Drop => {
                    let value_type = frame
                        .last()
                        .copied()
                        .or_else(|| {
                            controls
                                .last()
                                .filter(|control| control.unreachable)
                                .map(|_| WasmValueType::Unknown)
                                .or_else(|| function_unreachable.then_some(WasmValueType::Unknown))
                        })
                        .ok_or_else(|| {
                            WasmDecodeError::invalid(raw_insn.offset, "drop requires a stack value")
                        })?;
                    let source = pop_stack!(&mut frame, value_type, raw_insn.offset)?;
                    width = value_type.bits();
                    mnemonic = WasmMnemonic("DROP");
                    operands.push(stack_register(source, value_type));
                }
                WasmOpcode::RefNull(value_type) => {
                    mnemonic = WasmMnemonic("REF_NULL");
                    width = value_type.bits();
                    operands.push(stack_register(frame.len(), *value_type));
                    frame.push(*value_type);
                    operands.push(immediate(0, 64)?);
                }
                WasmOpcode::RefIsNull => {
                    let (source_index, source_type) = pop_reference_polymorphic(
                        &mut frame,
                        raw_insn.offset,
                        controls.last(),
                        function_unreachable,
                    )?;
                    mnemonic = WasmMnemonic("REF_IS_NULL");
                    width = 32;
                    operands.push(stack_register(source_index, source_type));
                    operands.push(stack_register(source_index, WasmValueType::I32));
                    frame.push(WasmValueType::I32);
                }
                WasmOpcode::RefFunc(index) => {
                    let value_type = WasmValueType::Reference(wasmparser::RefType::FUNCREF);
                    mnemonic = WasmMnemonic("REF_FUNC");
                    width = 64;
                    operands.push(stack_register(frame.len(), value_type));
                    operands.push(immediate(u64::from(*index), 32)?);
                    frame.push(value_type);
                }
                WasmOpcode::TableGet(table_index) => {
                    let index_type = table_types
                        .and_then(|tables| tables.get(*table_index as usize))
                        .map_or(WasmValueType::I32, |table| {
                            if table.table64 {
                                WasmValueType::I64
                            } else {
                                WasmValueType::I32
                            }
                        });
                    let index = pop_stack!(&mut frame, index_type, raw_insn.offset)?;
                    let value_type = table_types
                        .and_then(|tables| tables.get(*table_index as usize))
                        .map_or(
                            WasmValueType::Reference(wasmparser::RefType::FUNCREF),
                            |table| WasmValueType::Reference(table.element_type),
                        );
                    mnemonic = WasmMnemonic("TABLE_GET");
                    width = value_type.bits();
                    operands.push(stack_register(index, index_type));
                    operands.push(stack_register(frame.len(), value_type));
                    operands.push(immediate(u64::from(*table_index), 32)?);
                    frame.push(value_type);
                }
                WasmOpcode::TableSet(table_index) => {
                    let value_type = table_types
                        .and_then(|tables| tables.get(*table_index as usize))
                        .map_or(
                            WasmValueType::Reference(wasmparser::RefType::FUNCREF),
                            |table| WasmValueType::Reference(table.element_type),
                        );
                    let value = pop_stack!(&mut frame, value_type, raw_insn.offset)?;
                    let index_type = table_types
                        .and_then(|tables| tables.get(*table_index as usize))
                        .map_or(WasmValueType::I32, |table| {
                            if table.table64 {
                                WasmValueType::I64
                            } else {
                                WasmValueType::I32
                            }
                        });
                    let index = pop_stack!(&mut frame, index_type, raw_insn.offset)?;
                    mnemonic = WasmMnemonic("TABLE_SET");
                    width = value_type.bits();
                    operands.push(stack_register(index, index_type));
                    operands.push(stack_register(value, value_type));
                    operands.push(immediate(u64::from(*table_index), 32)?);
                }
                WasmOpcode::If
                | WasmOpcode::IfValue(_)
                | WasmOpcode::IfValues(_)
                | WasmOpcode::IfTyped { .. } => {
                    let pair = pairs[index]
                        .as_ref()
                        .ok_or_else(|| WasmDecodeError::invalid(raw_insn.offset, "unpaired if"))?;
                    let condition = pop_stack!(&mut frame, WasmValueType::I32, raw_insn.offset)?;
                    let params = match &opcode {
                        WasmOpcode::IfTyped { params, .. } => params.clone(),
                        _ => Vec::new(),
                    };
                    let label_height = control_label_height(&frame, &params, raw_insn.offset)?;
                    let control = ActiveControl {
                        loop_body: false,
                        label_height,
                        params,
                        result_types: match &opcode {
                            WasmOpcode::IfValue(value_type) => vec![*value_type],
                            WasmOpcode::IfValues(value_types) => value_types.clone(),
                            WasmOpcode::IfTyped { results, .. } => results.clone(),
                            _ => Vec::new(),
                        },
                        unreachable: false,
                        body_address: 0,
                        else_address: pair
                            .else_index
                            .map(|else_index| {
                                code_base
                                    + raw[else_index].offset as u64
                                    + raw[else_index].byte_len as u64
                            })
                            .unwrap_or_else(|| {
                                code_base
                                    + raw[pair.end_index].offset as u64
                                    + raw[pair.end_index].byte_len as u64
                            }),
                        end_address: code_base
                            + raw[pair.end_index].offset as u64
                            + raw[pair.end_index].byte_len as u64,
                    };
                    let else_address = control.else_address;
                    controls.push(control);
                    operands.push(stack_register(condition, WasmValueType::I32));
                    operands.push(immediate(else_address, 32)?);
                    mnemonic = WasmMnemonic("IF");
                    width = 32;
                }
                WasmOpcode::Else => {
                    let control = controls.last().ok_or_else(|| {
                        WasmDecodeError::invalid(raw_insn.offset, "else without active if")
                    })?;
                    validate_control_stack(&frame, control, raw_insn.offset)?;
                    let label_height = control.label_height;
                    let params = control.params.clone();
                    let end_address = control.end_address;
                    frame.truncate(label_height);
                    frame.extend(params.iter().copied());
                    if let Some(control) = controls.last_mut() {
                        control.unreachable = false;
                    }
                    operands.push(immediate(end_address, 32)?);
                    mnemonic = WasmMnemonic("ELSE");
                    width = 32;
                }
                WasmOpcode::Block
                | WasmOpcode::BlockValue(_)
                | WasmOpcode::BlockValues(_)
                | WasmOpcode::BlockTyped { .. }
                | WasmOpcode::Loop
                | WasmOpcode::LoopValue(_)
                | WasmOpcode::LoopValues(_)
                | WasmOpcode::LoopTyped { .. } => {
                    let pair = pairs[index].as_ref().ok_or_else(|| {
                        WasmDecodeError::invalid(raw_insn.offset, "unpaired block")
                    })?;
                    let params = match &opcode {
                        WasmOpcode::BlockTyped { params, .. }
                        | WasmOpcode::LoopTyped { params, .. } => params.clone(),
                        _ => Vec::new(),
                    };
                    let label_height = control_label_height(&frame, &params, raw_insn.offset)?;
                    controls.push(ActiveControl {
                        loop_body: matches!(
                            opcode,
                            WasmOpcode::Loop
                                | WasmOpcode::LoopValue(_)
                                | WasmOpcode::LoopValues(_)
                                | WasmOpcode::LoopTyped { .. }
                        ),
                        label_height,
                        params,
                        result_types: match &opcode {
                            WasmOpcode::BlockValue(value_type)
                            | WasmOpcode::LoopValue(value_type) => {
                                vec![*value_type]
                            }
                            WasmOpcode::BlockValues(value_types)
                            | WasmOpcode::LoopValues(value_types) => value_types.clone(),
                            WasmOpcode::BlockTyped { results, .. }
                            | WasmOpcode::LoopTyped { results, .. } => results.clone(),
                            _ => Vec::new(),
                        },
                        unreachable: false,
                        body_address: if matches!(
                            opcode,
                            WasmOpcode::Loop
                                | WasmOpcode::LoopValue(_)
                                | WasmOpcode::LoopValues(_)
                                | WasmOpcode::LoopTyped { .. }
                        ) {
                            next_address
                        } else {
                            0
                        },
                        else_address: 0,
                        end_address: code_base
                            + raw[pair.end_index].offset as u64
                            + raw[pair.end_index].byte_len as u64,
                    });
                    mnemonic = WasmMnemonic("NOP");
                }
                WasmOpcode::End => {
                    if let Some(control) = controls.pop() {
                        let is_function_root = function_results.is_some() && controls.is_empty();
                        if control.unreachable {
                            frame.truncate(control.label_height);
                            frame.extend(control.result_types.iter().copied());
                        } else if !function_unreachable {
                            validate_control_stack(&frame, &control, raw_insn.offset)?;
                        }
                        if is_function_root && control.unreachable {
                            function_unreachable = true;
                        }
                    }
                    mnemonic = WasmMnemonic("NOP");
                }
                WasmOpcode::Br(depth) => {
                    let target = branch_target(*depth, &controls, raw_insn.offset)?;
                    let control = controls[controls.len() - 1 - *depth as usize].clone();
                    let branch_values = branch_value_types(&control);
                    if branch_values.len() > 16 {
                        return Err(WasmDecodeError::unsupported(
                            raw_insn.offset,
                            "br label arity exceeds the ASEM route limit of 16",
                        ));
                    }
                    let mut sources = Vec::with_capacity(branch_values.len());
                    for value_type in branch_values.iter().rev().copied() {
                        sources.push((
                            pop_stack!(&mut frame, value_type, raw_insn.offset)?,
                            value_type,
                        ));
                    }
                    if frame.len() != control.label_height {
                        return Err(WasmDecodeError::invalid(
                            raw_insn.offset,
                            "branch stack has values below its label arguments",
                        ));
                    }
                    operands.push(immediate(target, 32)?);
                    for (source, value_type) in sources.into_iter().rev() {
                        operands.push(stack_register(source, value_type));
                    }
                    mark_current_control_unreachable(
                        &mut frame,
                        &mut controls,
                        &mut function_unreachable,
                    );
                    mnemonic = branch_mnemonic(branch_values.len());
                    width = 32;
                }
                WasmOpcode::I32Load8S {
                    align: _,
                    offset,
                    memory_index,
                } => {
                    normalize_load(
                        &mut frame,
                        &mut operands,
                        MemoryAccess {
                            value_type: WasmValueType::I32,
                            access_bits: 8,
                            offset: *offset,
                            memory_index: *memory_index,
                            byte_offset: raw_insn.offset,
                        },
                        controls.last(),
                        function_unreachable,
                    )?;
                    mnemonic = WasmMnemonic("I32_LOAD8_S");
                    width = 32;
                }
                WasmOpcode::I32Load8U {
                    align: _,
                    offset,
                    memory_index,
                } => {
                    normalize_load(
                        &mut frame,
                        &mut operands,
                        MemoryAccess {
                            value_type: WasmValueType::I32,
                            access_bits: 8,
                            offset: *offset,
                            memory_index: *memory_index,
                            byte_offset: raw_insn.offset,
                        },
                        controls.last(),
                        function_unreachable,
                    )?;
                    mnemonic = WasmMnemonic("I32_LOAD8_U");
                    width = 32;
                }
                WasmOpcode::I32Load16S {
                    align: _,
                    offset,
                    memory_index,
                } => {
                    normalize_load(
                        &mut frame,
                        &mut operands,
                        MemoryAccess {
                            value_type: WasmValueType::I32,
                            access_bits: 16,
                            offset: *offset,
                            memory_index: *memory_index,
                            byte_offset: raw_insn.offset,
                        },
                        controls.last(),
                        function_unreachable,
                    )?;
                    mnemonic = WasmMnemonic("I32_LOAD16_S");
                    width = 32;
                }
                WasmOpcode::I32Load16U {
                    align: _,
                    offset,
                    memory_index,
                } => {
                    normalize_load(
                        &mut frame,
                        &mut operands,
                        MemoryAccess {
                            value_type: WasmValueType::I32,
                            access_bits: 16,
                            offset: *offset,
                            memory_index: *memory_index,
                            byte_offset: raw_insn.offset,
                        },
                        controls.last(),
                        function_unreachable,
                    )?;
                    mnemonic = WasmMnemonic("I32_LOAD16_U");
                    width = 32;
                }
                WasmOpcode::I64Load8S {
                    align: _,
                    offset,
                    memory_index,
                } => {
                    normalize_load(
                        &mut frame,
                        &mut operands,
                        MemoryAccess {
                            value_type: WasmValueType::I64,
                            access_bits: 8,
                            offset: *offset,
                            memory_index: *memory_index,
                            byte_offset: raw_insn.offset,
                        },
                        controls.last(),
                        function_unreachable,
                    )?;
                    mnemonic = WasmMnemonic("I64_LOAD8_S");
                    width = 64;
                }
                WasmOpcode::I64Load8U {
                    align: _,
                    offset,
                    memory_index,
                } => {
                    normalize_load(
                        &mut frame,
                        &mut operands,
                        MemoryAccess {
                            value_type: WasmValueType::I64,
                            access_bits: 8,
                            offset: *offset,
                            memory_index: *memory_index,
                            byte_offset: raw_insn.offset,
                        },
                        controls.last(),
                        function_unreachable,
                    )?;
                    mnemonic = WasmMnemonic("I64_LOAD8_U");
                    width = 64;
                }
                WasmOpcode::I64Load16S {
                    align: _,
                    offset,
                    memory_index,
                } => {
                    normalize_load(
                        &mut frame,
                        &mut operands,
                        MemoryAccess {
                            value_type: WasmValueType::I64,
                            access_bits: 16,
                            offset: *offset,
                            memory_index: *memory_index,
                            byte_offset: raw_insn.offset,
                        },
                        controls.last(),
                        function_unreachable,
                    )?;
                    mnemonic = WasmMnemonic("I64_LOAD16_S");
                    width = 64;
                }
                WasmOpcode::I64Load16U {
                    align: _,
                    offset,
                    memory_index,
                } => {
                    normalize_load(
                        &mut frame,
                        &mut operands,
                        MemoryAccess {
                            value_type: WasmValueType::I64,
                            access_bits: 16,
                            offset: *offset,
                            memory_index: *memory_index,
                            byte_offset: raw_insn.offset,
                        },
                        controls.last(),
                        function_unreachable,
                    )?;
                    mnemonic = WasmMnemonic("I64_LOAD16_U");
                    width = 64;
                }
                WasmOpcode::I64Load32S {
                    align: _,
                    offset,
                    memory_index,
                } => {
                    normalize_load(
                        &mut frame,
                        &mut operands,
                        MemoryAccess {
                            value_type: WasmValueType::I64,
                            access_bits: 32,
                            offset: *offset,
                            memory_index: *memory_index,
                            byte_offset: raw_insn.offset,
                        },
                        controls.last(),
                        function_unreachable,
                    )?;
                    mnemonic = WasmMnemonic("I64_LOAD32_S");
                    width = 64;
                }
                WasmOpcode::I64Load32U {
                    align: _,
                    offset,
                    memory_index,
                } => {
                    normalize_load(
                        &mut frame,
                        &mut operands,
                        MemoryAccess {
                            value_type: WasmValueType::I64,
                            access_bits: 32,
                            offset: *offset,
                            memory_index: *memory_index,
                            byte_offset: raw_insn.offset,
                        },
                        controls.last(),
                        function_unreachable,
                    )?;
                    mnemonic = WasmMnemonic("I64_LOAD32_U");
                    width = 64;
                }
                WasmOpcode::I32Store8 {
                    align: _,
                    offset,
                    memory_index,
                } => {
                    normalize_store(
                        &mut frame,
                        &mut operands,
                        MemoryAccess {
                            value_type: WasmValueType::I32,
                            access_bits: 8,
                            offset: *offset,
                            memory_index: *memory_index,
                            byte_offset: raw_insn.offset,
                        },
                        controls.last(),
                        function_unreachable,
                    )?;
                    mnemonic = WasmMnemonic("I32_STORE8");
                    width = 32;
                }
                WasmOpcode::I32Store16 {
                    align: _,
                    offset,
                    memory_index,
                } => {
                    normalize_store(
                        &mut frame,
                        &mut operands,
                        MemoryAccess {
                            value_type: WasmValueType::I32,
                            access_bits: 16,
                            offset: *offset,
                            memory_index: *memory_index,
                            byte_offset: raw_insn.offset,
                        },
                        controls.last(),
                        function_unreachable,
                    )?;
                    mnemonic = WasmMnemonic("I32_STORE16");
                    width = 32;
                }
                WasmOpcode::I64Store8 {
                    align: _,
                    offset,
                    memory_index,
                } => {
                    normalize_store(
                        &mut frame,
                        &mut operands,
                        MemoryAccess {
                            value_type: WasmValueType::I64,
                            access_bits: 8,
                            offset: *offset,
                            memory_index: *memory_index,
                            byte_offset: raw_insn.offset,
                        },
                        controls.last(),
                        function_unreachable,
                    )?;
                    mnemonic = WasmMnemonic("I64_STORE8");
                    width = 64;
                }
                WasmOpcode::I64Store16 {
                    align: _,
                    offset,
                    memory_index,
                } => {
                    normalize_store(
                        &mut frame,
                        &mut operands,
                        MemoryAccess {
                            value_type: WasmValueType::I64,
                            access_bits: 16,
                            offset: *offset,
                            memory_index: *memory_index,
                            byte_offset: raw_insn.offset,
                        },
                        controls.last(),
                        function_unreachable,
                    )?;
                    mnemonic = WasmMnemonic("I64_STORE16");
                    width = 64;
                }
                WasmOpcode::I64Store32 {
                    align: _,
                    offset,
                    memory_index,
                } => {
                    normalize_store(
                        &mut frame,
                        &mut operands,
                        MemoryAccess {
                            value_type: WasmValueType::I64,
                            access_bits: 32,
                            offset: *offset,
                            memory_index: *memory_index,
                            byte_offset: raw_insn.offset,
                        },
                        controls.last(),
                        function_unreachable,
                    )?;
                    mnemonic = WasmMnemonic("I64_STORE32");
                    width = 64;
                }
                WasmOpcode::Select => {
                    let condition = pop_stack!(&mut frame, WasmValueType::I32, raw_insn.offset)?;
                    let rhs_type = frame
                        .last()
                        .copied()
                        .or_else(|| {
                            controls
                                .last()
                                .filter(|control| control.unreachable)
                                .map(|_| WasmValueType::Unknown)
                                .or_else(|| function_unreachable.then_some(WasmValueType::Unknown))
                        })
                        .ok_or_else(|| {
                            WasmDecodeError::invalid(raw_insn.offset, "select requires two values")
                        })?;
                    let rhs = pop_stack!(&mut frame, rhs_type, raw_insn.offset)?;
                    let lhs = pop_stack!(&mut frame, rhs_type, raw_insn.offset)?;
                    mnemonic = typed_copy_mnemonic("SELECT", rhs_type);
                    width = rhs_type.bits();
                    operands.push(stack_register(lhs, rhs_type));
                    operands.push(stack_register(rhs, rhs_type));
                    operands.push(stack_register(condition, WasmValueType::I32));
                    operands.push(stack_register(lhs, rhs_type));
                    frame.push(rhs_type);
                }
                WasmOpcode::MemorySize(memory_index) => {
                    let value_type = memory_index_type(memory_types, *memory_index);
                    mnemonic = WasmMnemonic("MEMORY_SIZE");
                    width = value_type.bits();
                    operands.push(stack_register(frame.len(), value_type));
                    operands.push(immediate(u64::from(*memory_index), 32)?);
                    frame.push(value_type);
                }
                WasmOpcode::MemoryGrow(memory_index) => {
                    let value_type = memory_index_type(memory_types, *memory_index);
                    let source = pop_stack!(&mut frame, value_type, raw_insn.offset)?;
                    mnemonic = WasmMnemonic("MEMORY_GROW");
                    width = value_type.bits();
                    operands.push(stack_register(source, value_type));
                    operands.push(stack_register(source, value_type));
                    operands.push(immediate(u64::from(*memory_index), 32)?);
                    frame.push(value_type);
                }
                WasmOpcode::MemoryInit {
                    data_index,
                    memory_index,
                } => {
                    let destination_type = memory_index_type(memory_types, *memory_index);
                    // The data-segment offset and length are always i32;
                    // only the destination memory address follows memory64.
                    let length = pop_stack!(&mut frame, WasmValueType::I32, raw_insn.offset)?;
                    let source = pop_stack!(&mut frame, WasmValueType::I32, raw_insn.offset)?;
                    let destination = pop_stack!(&mut frame, destination_type, raw_insn.offset)?;
                    mnemonic = WasmMnemonic("MEMORY_INIT");
                    width = destination_type.bits();
                    operands.push(stack_register(destination, destination_type));
                    operands.push(stack_register(source, WasmValueType::I32));
                    operands.push(stack_register(length, WasmValueType::I32));
                    operands.push(immediate(u64::from(*data_index), 32)?);
                    operands.push(immediate(u64::from(*memory_index), 32)?);
                }
                WasmOpcode::DataDrop(data_index) => {
                    mnemonic = WasmMnemonic("DATA_DROP");
                    width = 32;
                    operands.push(immediate(u64::from(*data_index), 32)?);
                }
                WasmOpcode::MemoryCopy {
                    dst_memory,
                    src_memory,
                } => {
                    let destination_type = memory_index_type(memory_types, *dst_memory);
                    let source_type = memory_index_type(memory_types, *src_memory);
                    // The length uses the narrower address type when the two
                    // memories have different index widths.
                    let length_type = if source_type == WasmValueType::I32 {
                        WasmValueType::I32
                    } else {
                        destination_type
                    };
                    let length = pop_stack!(&mut frame, length_type, raw_insn.offset)?;
                    let source = pop_stack!(&mut frame, source_type, raw_insn.offset)?;
                    let destination = pop_stack!(&mut frame, destination_type, raw_insn.offset)?;
                    mnemonic = WasmMnemonic("MEMORY_COPY");
                    width = destination_type.bits();
                    operands.push(stack_register(destination, destination_type));
                    operands.push(stack_register(source, source_type));
                    operands.push(stack_register(length, length_type));
                    operands.push(immediate(u64::from(*dst_memory), 32)?);
                    operands.push(immediate(u64::from(*src_memory), 32)?);
                }
                WasmOpcode::MemoryFill(memory_index) => {
                    let destination_type = memory_index_type(memory_types, *memory_index);
                    let length = pop_stack!(&mut frame, destination_type, raw_insn.offset)?;
                    let value = pop_stack!(&mut frame, WasmValueType::I32, raw_insn.offset)?;
                    let destination = pop_stack!(&mut frame, destination_type, raw_insn.offset)?;
                    mnemonic = WasmMnemonic("MEMORY_FILL");
                    width = destination_type.bits();
                    operands.push(stack_register(destination, destination_type));
                    operands.push(stack_register(value, WasmValueType::I32));
                    operands.push(stack_register(length, destination_type));
                    operands.push(immediate(u64::from(*memory_index), 32)?);
                }
                WasmOpcode::BrIf(depth) => {
                    let condition_index =
                        pop_stack!(&mut frame, WasmValueType::I32, raw_insn.offset)?;
                    let target = branch_target(*depth, &controls, raw_insn.offset)?;
                    let control = controls[controls.len() - 1 - *depth as usize].clone();
                    let branch_values = branch_value_types(&control);
                    if branch_values.len() > 16 {
                        return Err(WasmDecodeError::unsupported(
                            raw_insn.offset,
                            "br_if label arity exceeds the ASEM route limit of 16",
                        ));
                    }
                    let branch_value = if !branch_values.is_empty() {
                        let start =
                            frame
                                .len()
                                .checked_sub(branch_values.len())
                                .ok_or_else(|| {
                                    WasmDecodeError::invalid(
                                        raw_insn.offset,
                                        "br_if target label values are missing",
                                    )
                                })?;
                        for (actual, expected) in frame[start..].iter().copied().zip(branch_values)
                        {
                            if !types_compatible(actual, *expected) {
                                return Err(WasmDecodeError::invalid(
                                    raw_insn.offset,
                                    "br_if target label value has the wrong type",
                                ));
                            }
                        }
                        Some(start..frame.len())
                    } else {
                        None
                    };
                    if frame.len() != control.label_height + branch_values.len() {
                        return Err(WasmDecodeError::invalid(
                            raw_insn.offset,
                            "br_if stack height does not match its target label",
                        ));
                    }
                    operands.push(stack_register(condition_index, WasmValueType::I32));
                    operands.push(immediate(target, 32)?);
                    if let Some(source_range) = branch_value {
                        for (source, value_type) in source_range.zip(branch_values.iter().copied())
                        {
                            operands.push(stack_register(source, value_type));
                        }
                    }
                    mnemonic = branch_if_mnemonic(branch_values.len());
                    width = 32;
                }
                WasmOpcode::BrTable { targets, default } => {
                    let index = pop_stack!(&mut frame, WasmValueType::I32, raw_insn.offset)?;
                    let mut depths = targets.iter().copied().chain(std::iter::once(*default));
                    let first_depth = depths.next().ok_or_else(|| {
                        WasmDecodeError::invalid(raw_insn.offset, "br_table has no default target")
                    })?;
                    let first_control = controls
                        .get(
                            controls
                                .len()
                                .checked_sub(first_depth as usize + 1)
                                .ok_or_else(|| {
                                    WasmDecodeError::invalid(
                                        raw_insn.offset,
                                        "br_table depth is out of range",
                                    )
                                })?,
                        )
                        .ok_or_else(|| {
                            WasmDecodeError::invalid(
                                raw_insn.offset,
                                "br_table depth is out of range",
                            )
                        })?;
                    let branch_values = branch_value_types(first_control).to_vec();
                    for depth in targets.iter().copied().chain(std::iter::once(*default)) {
                        let control = controls
                            .get(controls.len().checked_sub(depth as usize + 1).ok_or_else(
                                || {
                                    WasmDecodeError::invalid(
                                        raw_insn.offset,
                                        "br_table depth is out of range",
                                    )
                                },
                            )?)
                            .ok_or_else(|| {
                                WasmDecodeError::invalid(
                                    raw_insn.offset,
                                    "br_table depth is out of range",
                                )
                            })?;
                        if branch_value_types(control) != branch_values.as_slice() {
                            return Err(WasmDecodeError::invalid(
                                raw_insn.offset,
                                "br_table targets have incompatible label types",
                            ));
                        }
                    }
                    if branch_values.len() > 16 {
                        return Err(WasmDecodeError::unsupported(
                            raw_insn.offset,
                            "br_table label arity exceeds the ASEM route limit of 16",
                        ));
                    }
                    if frame.len() != first_control.label_height + branch_values.len() {
                        return Err(WasmDecodeError::invalid(
                            raw_insn.offset,
                            "br_table stack height does not match its target label",
                        ));
                    }
                    let mut sources = Vec::with_capacity(branch_values.len());
                    for value_type in branch_values.iter().rev().copied() {
                        sources.push((
                            pop_stack!(&mut frame, value_type, raw_insn.offset)?,
                            value_type,
                        ));
                    }
                    operands.push(stack_register(index, WasmValueType::I32));
                    for (source, value_type) in sources.into_iter().rev() {
                        operands.push(stack_register(source, value_type));
                    }
                    for depth in targets.iter().copied().chain(std::iter::once(*default)) {
                        operands.push(immediate(
                            branch_target(depth, &controls, raw_insn.offset)?,
                            32,
                        )?);
                    }
                    mark_current_control_unreachable(
                        &mut frame,
                        &mut controls,
                        &mut function_unreachable,
                    );
                    mnemonic = branch_table_mnemonic(branch_values.len());
                    width = 32;
                }
                WasmOpcode::Call(index) => {
                    let mut arguments = Vec::new();
                    let mut results = Vec::new();
                    if let Some(function_types) = function_types {
                        let signature = function_types.get(*index as usize).ok_or_else(|| {
                            WasmDecodeError::invalid(
                                raw_insn.offset,
                                "call function index is out of range",
                            )
                        })?;
                        for value_type in signature.params().iter().rev().copied() {
                            arguments.push(pop_stack!(&mut frame, value_type, raw_insn.offset)?);
                        }
                        arguments.reverse();
                        results.extend_from_slice(signature.results());
                    }
                    operands.push(immediate(u64::from(*index), 32)?);
                    for (source, value_type) in arguments.iter().copied().zip(
                        function_types
                            .and_then(|types| types.get(*index as usize))
                            .map_or(&[][..], WasmFuncType::params)
                            .iter()
                            .copied(),
                    ) {
                        operands.push(stack_register(source, value_type));
                    }
                    for value_type in results {
                        operands.push(stack_register(frame.len(), value_type));
                        frame.push(value_type);
                    }
                    mnemonic = call_mnemonic(
                        false,
                        arguments.len(),
                        operands.len().saturating_sub(1 + arguments.len()),
                        raw_insn.offset,
                    )?;
                    width = 32;
                }
                WasmOpcode::CallIndirect {
                    type_index,
                    table_index,
                } => {
                    let table_index_type = table_types
                        .and_then(|tables| tables.get(*table_index as usize))
                        .map_or(WasmValueType::I32, |table| {
                            if table.table64 {
                                WasmValueType::I64
                            } else {
                                WasmValueType::I32
                            }
                        });
                    let table_index_slot =
                        pop_stack!(&mut frame, table_index_type, raw_insn.offset)?;
                    let signature = block_types
                        .and_then(|types| types.get(*type_index as usize))
                        .and_then(|ty| match ty {
                            WasmTypeDef::Func(signature) => Some(signature),
                            _ => None,
                        });
                    let mut arguments = Vec::new();
                    let mut argument_count = 0;
                    let mut result_count = 0;
                    if let Some(signature) = signature {
                        for value_type in signature.params().iter().rev().copied() {
                            arguments.push(pop_stack!(&mut frame, value_type, raw_insn.offset)?);
                        }
                        arguments.reverse();
                        argument_count = arguments.len();
                        result_count = signature.results().len();
                        operands.push(stack_register(table_index_slot, table_index_type));
                        operands.push(immediate(u64::from(*type_index), 32)?);
                        operands.push(immediate(u64::from(*table_index), 32)?);
                        for (source, value_type) in arguments
                            .into_iter()
                            .zip(signature.params().iter().copied())
                        {
                            operands.push(stack_register(source, value_type));
                        }
                        for value_type in signature.results().iter().copied() {
                            operands.push(stack_register(frame.len(), value_type));
                            frame.push(value_type);
                        }
                    } else {
                        operands.push(stack_register(table_index_slot, table_index_type));
                        operands.push(immediate(u64::from(*type_index), 32)?);
                        operands.push(immediate(u64::from(*table_index), 32)?);
                    }
                    mnemonic = call_mnemonic(true, argument_count, result_count, raw_insn.offset)?;
                    width = 32;
                }
                WasmOpcode::Opaque {
                    operator,
                    stack_inputs,
                    stack_outputs,
                    block_params,
                    result_types,
                    delegate_depth,
                } => {
                    let input_count = usize::try_from(*stack_inputs).map_err(|_| {
                        WasmDecodeError::unsupported(
                            raw_insn.offset,
                            "opaque operator input arity does not fit host usize",
                        )
                    })?;
                    let output_count = usize::try_from(*stack_outputs).map_err(|_| {
                        WasmDecodeError::unsupported(
                            raw_insn.offset,
                            "opaque operator output arity does not fit host usize",
                        )
                    })?;
                    let mut inputs = Vec::with_capacity(input_count);
                    if is_opaque_catch(operator)
                        && let Some(control) = controls.last()
                    {
                        frame.truncate(control.label_height);
                    }
                    for _ in 0..input_count {
                        let index =
                            pop_stack!(&mut frame, WasmValueType::Unknown, raw_insn.offset)?;
                        let value_type =
                            frame.get(index).copied().unwrap_or(WasmValueType::Unknown);
                        inputs.push((index, value_type));
                    }
                    inputs.reverse();
                    for _ in 0..output_count {
                        operands.push(stack_register(frame.len(), WasmValueType::Unknown));
                        frame.push(WasmValueType::Unknown);
                    }
                    for (index, value_type) in inputs {
                        operands.push(stack_register(index, value_type));
                    }
                    if operator == "DELEGATE" {
                        let depth = delegate_depth.ok_or_else(|| {
                            WasmDecodeError::invalid(
                                raw_insn.offset,
                                "delegate is missing its label depth",
                            )
                        })?;
                        if input_count != 0 || output_count != 0 {
                            return Err(WasmDecodeError::invalid(
                                raw_insn.offset,
                                "delegate must not have stack operands",
                            ));
                        }
                        operands.push(immediate(
                            branch_target(depth, &controls, raw_insn.offset)?,
                            32,
                        )?);
                    }
                    mnemonic =
                        opaque_mnemonic(operator, input_count, output_count, raw_insn.offset)?;
                    width = 64;
                    if is_opaque_control_start(operator) {
                        let pair = pairs[index].as_ref().ok_or_else(|| {
                            WasmDecodeError::invalid(
                                raw_insn.offset,
                                "unpaired opaque control operator",
                            )
                        })?;
                        let label_height =
                            control_label_height(&frame, block_params, raw_insn.offset)?;
                        controls.push(ActiveControl {
                            loop_body: false,
                            label_height,
                            params: block_params.clone(),
                            result_types: result_types.clone(),
                            unreachable: false,
                            body_address: next_address,
                            else_address: 0,
                            end_address: code_base
                                + raw[pair.end_index].offset as u64
                                + raw[pair.end_index].byte_len as u64,
                        });
                    }
                    if matches!(
                        opaque_flow(operator),
                        FlowClass::Exception | FlowClass::Return | FlowClass::UnconditionalBranch
                    ) {
                        mark_current_control_unreachable(
                            &mut frame,
                            &mut controls,
                            &mut function_unreachable,
                        );
                    }
                }
                WasmOpcode::Return => {
                    if let Some(results) = function_results {
                        for value_type in results.iter().rev().copied() {
                            pop_stack!(&mut frame, value_type, raw_insn.offset)?;
                        }
                    }
                    frame.clear();
                    function_unreachable = true;
                    for control in &mut controls {
                        control.unreachable = true;
                    }
                    mnemonic = WasmMnemonic("RETURN");
                    width = 32;
                }
            }

            instructions.push(WasmInsn {
                opcode,
                mnemonic,
                operands,
                width,
                address,
                byte_len: raw_insn.byte_len,
                flow: raw_insn.opcode.flow(),
            });
        }

        if let Some(results) = function_results
            && !function_unreachable
            && !stack_types_compatible(&frame, results)
        {
            return Err(WasmDecodeError::invalid(
                bytes.len(),
                "function result stack does not match its signature",
            ));
        }

        let by_address = instructions
            .iter()
            .enumerate()
            .map(|(index, instruction)| (instruction.address, index))
            .collect();
        Ok(Self {
            instructions,
            by_address,
            code_base,
            code_len: bytes.len(),
        })
    }

    pub fn instructions(&self) -> &[WasmInsn] {
        &self.instructions
    }

    pub fn instruction_at(&self, address: u64) -> Option<&WasmInsn> {
        self.by_address
            .get(&address)
            .and_then(|index| self.instructions.get(*index))
    }

    pub const fn code_base(&self) -> u64 {
        self.code_base
    }

    pub const fn code_len(&self) -> usize {
        self.code_len
    }
}

/// Decoder adapter for a predecoded function. The generic CFG driver can call
/// this decoder at any branch target because each target already has its own
/// normalized stack-slot identity.
#[derive(Clone)]
pub struct WasmDecoder {
    function: Arc<WasmFunction>,
}

impl WasmDecoder {
    pub fn new(function: WasmFunction) -> Self {
        Self {
            function: Arc::new(function),
        }
    }

    pub fn function(&self) -> &WasmFunction {
        &self.function
    }
}

impl Decoder for WasmDecoder {
    type Insn = WasmInsn;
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
                DecoderFailure::new(DecoderFailureKind::NoInstruction, address, bytes.len())
                    .with_detail("address is not an instruction in the predecoded wasm function")
            })
    }
}

/// Lift one normalized WebAssembly instruction through its generated ASEM
/// program.
pub fn lift<E: IrEmitter>(
    ctx: &mut LiftCtx<E>,
    insn: &WasmInsn,
) -> Result<SemanticControl<E::Value>, LiftError> {
    lift_with_limits(ctx, insn, &ResourceLimits::STANDARD)
}

/// Lift under caller-selected resource limits.
pub fn lift_with_limits<E: IrEmitter>(
    ctx: &mut LiftCtx<E>,
    insn: &WasmInsn,
    limits: &ResourceLimits,
) -> Result<SemanticControl<E::Value>, LiftError> {
    let entry = semantic_entry(insn.mnemonic).ok_or_else(|| {
        LiftError::unsupported(
            insn.mnemonic.as_str(),
            UnsupportedSemanticsReason::MissingProgram,
        )
    })?;
    let program = entry.program.expect("generated wasm entry has a program");
    architectura_core::run_program_with_limits(program, ctx, insn, &entry, limits)
}

fn semantic_entry(mnemonic: WasmMnemonic) -> Option<SemEntry> {
    generated::program_for(mnemonic.as_str())
        .or_else(|| scalar_generated::program_for(mnemonic.as_str()))
        .map(|program| SemEntry::nop(mnemonic.as_str()).program(program))
}

#[derive(Clone, Debug)]
struct RawInsn {
    opcode: WasmOpcode,
    offset: usize,
    byte_len: usize,
}

#[derive(Clone, Debug)]
struct ControlPair {
    end_index: usize,
    else_index: Option<usize>,
}

#[derive(Clone, Debug)]
struct ActiveControl {
    loop_body: bool,
    label_height: usize,
    params: Vec<WasmValueType>,
    result_types: Vec<WasmValueType>,
    unreachable: bool,
    body_address: u64,
    else_address: u64,
    end_address: u64,
}

fn pair_control(raw: &[RawInsn]) -> Result<Vec<Option<ControlPair>>, WasmDecodeError> {
    let mut pairs = vec![None; raw.len()];
    let mut stack = Vec::<usize>::new();
    for (index, instruction) in raw.iter().enumerate() {
        match &instruction.opcode {
            WasmOpcode::Block
            | WasmOpcode::BlockValue(_)
            | WasmOpcode::BlockValues(_)
            | WasmOpcode::Loop
            | WasmOpcode::LoopValue(_)
            | WasmOpcode::LoopValues(_)
            | WasmOpcode::If
            | WasmOpcode::IfValue(_)
            | WasmOpcode::IfValues(_)
            | WasmOpcode::IfTyped { .. }
            | WasmOpcode::BlockTyped { .. }
            | WasmOpcode::LoopTyped { .. } => stack.push(index),
            WasmOpcode::Opaque { operator, .. } if is_opaque_control_start(operator) => {
                stack.push(index)
            }
            WasmOpcode::Else => {
                let Some(&start) = stack.last() else {
                    return Err(WasmDecodeError::invalid(
                        instruction.offset,
                        "else without active control",
                    ));
                };
                if !matches!(
                    raw[start].opcode,
                    WasmOpcode::If
                        | WasmOpcode::IfValue(_)
                        | WasmOpcode::IfValues(_)
                        | WasmOpcode::IfTyped { .. }
                ) {
                    return Err(WasmDecodeError::invalid(
                        instruction.offset,
                        "else does not close an if",
                    ));
                }
                pairs[start] = Some(ControlPair {
                    end_index: usize::MAX,
                    else_index: Some(index),
                });
            }
            WasmOpcode::End => {
                if let Some(start) = stack.pop() {
                    let else_index = pairs[start].as_ref().and_then(|pair| pair.else_index);
                    if matches!(
                        raw[start].opcode,
                        WasmOpcode::IfValue(_)
                            | WasmOpcode::IfValues(_)
                            | WasmOpcode::IfTyped { .. }
                    ) && else_index.is_none()
                    {
                        return Err(WasmDecodeError::invalid(
                            instruction.offset,
                            "if with a result type requires an else arm",
                        ));
                    }
                    pairs[start] = Some(ControlPair {
                        end_index: index,
                        else_index,
                    });
                    if let Some(else_index) = else_index {
                        pairs[else_index] = Some(ControlPair {
                            end_index: index,
                            else_index: None,
                        });
                    }
                } else if index + 1 != raw.len() {
                    return Err(WasmDecodeError::invalid(
                        instruction.offset,
                        "only the final end may close the function expression",
                    ));
                }
            }
            _ => {}
        }
    }
    if !stack.is_empty()
        || raw
            .last()
            .is_none_or(|instruction| !matches!(instruction.opcode, WasmOpcode::End))
    {
        return Err(WasmDecodeError::invalid(
            raw.last().map_or(0, |instruction| instruction.offset),
            "function expression must end with end",
        ));
    }
    Ok(pairs)
}

fn branch_target(
    depth: u32,
    controls: &[ActiveControl],
    offset: usize,
) -> Result<u64, WasmDecodeError> {
    let Some(control) = controls.get(
        controls
            .len()
            .checked_sub(1 + depth as usize)
            .ok_or_else(|| WasmDecodeError::invalid(offset, "branch depth is out of range"))?,
    ) else {
        return Err(WasmDecodeError::invalid(
            offset,
            "branch depth is out of range",
        ));
    };
    Ok(if control.loop_body {
        control.body_address
    } else {
        control.end_address
    })
}

fn validate_control_stack(
    frame: &[WasmValueType],
    control: &ActiveControl,
    offset: usize,
) -> Result<(), WasmDecodeError> {
    if control.unreachable {
        return Ok(());
    }
    let expected = control.label_height + control.result_types.len();
    if frame.len() != expected {
        return Err(WasmDecodeError::invalid(
            offset,
            "control block stack height does not match its signature",
        ));
    }
    if !control.result_types.is_empty()
        && !stack_types_compatible(&frame[control.label_height..], &control.result_types)
    {
        return Err(WasmDecodeError::invalid(
            offset,
            "control block result type does not match its signature",
        ));
    }
    Ok(())
}

fn mark_current_control_unreachable(
    frame: &mut Vec<WasmValueType>,
    controls: &mut [ActiveControl],
    function_unreachable: &mut bool,
) {
    if let Some(control) = controls.last_mut() {
        frame.truncate(control.label_height);
        control.unreachable = true;
    } else {
        frame.clear();
        *function_unreachable = true;
    }
}

fn branch_value_types(control: &ActiveControl) -> &[WasmValueType] {
    if control.loop_body {
        &control.params
    } else {
        &control.result_types
    }
}

fn branch_table_mnemonic(value_count: usize) -> WasmMnemonic {
    WasmMnemonic(match value_count {
        0 => "BR_TABLE",
        1 => "BR_TABLE_V1",
        2 => "BR_TABLE_V2",
        3 => "BR_TABLE_V3",
        4 => "BR_TABLE_V4",
        5 => "BR_TABLE_V5",
        6 => "BR_TABLE_V6",
        7 => "BR_TABLE_V7",
        8 => "BR_TABLE_V8",
        9 => "BR_TABLE_V9",
        10 => "BR_TABLE_V10",
        11 => "BR_TABLE_V11",
        12 => "BR_TABLE_V12",
        13 => "BR_TABLE_V13",
        14 => "BR_TABLE_V14",
        15 => "BR_TABLE_V15",
        16 => "BR_TABLE_V16",
        _ => unreachable!("br_table value arity checked above"),
    })
}

fn branch_mnemonic(value_count: usize) -> WasmMnemonic {
    WasmMnemonic(match value_count {
        0 => "BR",
        1 => "BR_V1",
        2 => "BR_V2",
        3 => "BR_V3",
        4 => "BR_V4",
        5 => "BR_V5",
        6 => "BR_V6",
        7 => "BR_V7",
        8 => "BR_V8",
        9 => "BR_V9",
        10 => "BR_V10",
        11 => "BR_V11",
        12 => "BR_V12",
        13 => "BR_V13",
        14 => "BR_V14",
        15 => "BR_V15",
        16 => "BR_V16",
        _ => unreachable!("branch value arity is bounded by the ASEM route set"),
    })
}

fn branch_if_mnemonic(value_count: usize) -> WasmMnemonic {
    WasmMnemonic(match value_count {
        0 => "BR_IF",
        1 => "BR_IF_V1",
        2 => "BR_IF_V2",
        3 => "BR_IF_V3",
        4 => "BR_IF_V4",
        5 => "BR_IF_V5",
        6 => "BR_IF_V6",
        7 => "BR_IF_V7",
        8 => "BR_IF_V8",
        9 => "BR_IF_V9",
        10 => "BR_IF_V10",
        11 => "BR_IF_V11",
        12 => "BR_IF_V12",
        13 => "BR_IF_V13",
        14 => "BR_IF_V14",
        15 => "BR_IF_V15",
        16 => "BR_IF_V16",
        _ => unreachable!("br_if value arity is bounded by the ASEM route set"),
    })
}

fn control_label_height(
    frame: &[WasmValueType],
    params: &[WasmValueType],
    offset: usize,
) -> Result<usize, WasmDecodeError> {
    let label_height = frame
        .len()
        .checked_sub(params.len())
        .ok_or_else(|| WasmDecodeError::invalid(offset, "block parameter stack underflow"))?;
    if !stack_types_compatible(&frame[label_height..], params) {
        return Err(WasmDecodeError::invalid(
            offset,
            "block parameter stack types do not match its signature",
        ));
    }
    Ok(label_height)
}

/// One memory access as the operand normalizers see it. Named fields because
/// `offset` (the access-offset immediate) and `byte_offset` (where the
/// instruction sits, for diagnostics) are both offsets, and `access_bits` and
/// `memory_index` are both small integers -- all four swap silently when
/// passed positionally. The `align` immediate is deliberately absent: it is a
/// performance hint with no architectural meaning, and the previous signature
/// took it only to bind it to `_align`.
#[derive(Clone, Copy)]
struct MemoryAccess {
    value_type: WasmValueType,
    access_bits: u16,
    offset: u64,
    memory_index: u32,
    byte_offset: usize,
}

fn normalize_load(
    frame: &mut Vec<WasmValueType>,
    operands: &mut Vec<OperandView>,
    access: MemoryAccess,
    control: Option<&ActiveControl>,
    function_unreachable: bool,
) -> Result<(), WasmDecodeError> {
    let MemoryAccess {
        value_type,
        access_bits,
        offset,
        memory_index,
        byte_offset,
    } = access;
    let address_type =
        pop_address_type_polymorphic(frame, byte_offset, control, function_unreachable)?;
    let address_index = frame.len();
    let address = stack_register_desc(address_index, address_type);
    let mut memory = MemoryView::base(address, access_bits);
    memory.displacement = i64::try_from(offset).map_err(|_| {
        WasmDecodeError::unsupported(
            byte_offset,
            "memory offset exceeds signed 64-bit displacement",
        )
    })?;
    memory.space = wasm_memory_space(memory_index);
    operands.push(stack_register(address_index, address_type));
    operands.push(OperandView::Memory(memory));
    frame.push(value_type);
    Ok(())
}

fn normalize_store(
    frame: &mut Vec<WasmValueType>,
    operands: &mut Vec<OperandView>,
    access: MemoryAccess,
    control: Option<&ActiveControl>,
    function_unreachable: bool,
) -> Result<(), WasmDecodeError> {
    let MemoryAccess {
        value_type,
        access_bits,
        offset,
        memory_index,
        byte_offset,
    } = access;
    let value_index = pop_typed_polymorphic(
        frame,
        value_type,
        byte_offset,
        control,
        function_unreachable,
    )?;
    let address_type =
        pop_address_type_polymorphic(frame, byte_offset, control, function_unreachable)?;
    let address_index = frame.len();
    let address = stack_register_desc(address_index, address_type);
    let mut memory = MemoryView::base(address, access_bits);
    memory.displacement = i64::try_from(offset).map_err(|_| {
        WasmDecodeError::unsupported(
            byte_offset,
            "memory offset exceeds signed 64-bit displacement",
        )
    })?;
    memory.space = wasm_memory_space(memory_index);
    operands.push(OperandView::Memory(memory));
    operands.push(stack_register(value_index, value_type));
    Ok(())
}

fn pop_address_type(
    frame: &mut Vec<WasmValueType>,
    offset: usize,
) -> Result<WasmValueType, WasmDecodeError> {
    let value_type = *frame
        .last()
        .ok_or_else(|| WasmDecodeError::invalid(offset, "address stack underflow"))?;
    let address_type = match value_type {
        WasmValueType::I64 => WasmValueType::I64,
        WasmValueType::Unknown | WasmValueType::I32 => WasmValueType::I32,
        _ => {
            return Err(WasmDecodeError::invalid(
                offset,
                format!("expected i32 or i64 address, found {value_type:?}"),
            ));
        }
    };
    frame.pop();
    Ok(address_type)
}

fn pop_address_type_polymorphic(
    frame: &mut Vec<WasmValueType>,
    offset: usize,
    control: Option<&ActiveControl>,
    function_unreachable: bool,
) -> Result<WasmValueType, WasmDecodeError> {
    if let Some(control) = control.filter(|control| control.unreachable) {
        if frame.len() <= control.label_height {
            return Ok(WasmValueType::Unknown);
        }
    } else if function_unreachable && control.is_none() {
        return Ok(WasmValueType::Unknown);
    }
    pop_address_type(frame, offset)
}

fn pop_reference_polymorphic(
    frame: &mut Vec<WasmValueType>,
    offset: usize,
    control: Option<&ActiveControl>,
    function_unreachable: bool,
) -> Result<(usize, WasmValueType), WasmDecodeError> {
    if let Some(control) = control.filter(|control| control.unreachable) {
        if frame.len() <= control.label_height {
            return Ok((frame.len(), WasmValueType::Unknown));
        }
    } else if function_unreachable && control.is_none() {
        return Ok((frame.len(), WasmValueType::Unknown));
    }
    let index = frame
        .len()
        .checked_sub(1)
        .ok_or_else(|| WasmDecodeError::invalid(offset, "ref.is_null requires a reference"))?;
    let value_type = frame[index];
    if !matches!(value_type, WasmValueType::Reference(_))
        && !matches!(value_type, WasmValueType::Unknown)
    {
        return Err(WasmDecodeError::invalid(
            offset,
            "ref.is_null requires a reference operand",
        ));
    }
    frame.pop();
    Ok((index, value_type))
}

fn pop_typed(
    frame: &mut Vec<WasmValueType>,
    expected: WasmValueType,
    offset: usize,
) -> Result<usize, WasmDecodeError> {
    let index = frame
        .len()
        .checked_sub(1)
        .ok_or_else(|| WasmDecodeError::invalid(offset, "operand stack underflow"))?;
    let actual = frame[index];
    if !types_compatible(actual, expected) {
        return Err(WasmDecodeError::invalid(
            offset,
            format!("expected {expected:?}, found {actual:?}"),
        ));
    }
    frame.pop();
    Ok(index)
}

fn pop_typed_polymorphic(
    frame: &mut Vec<WasmValueType>,
    expected: WasmValueType,
    offset: usize,
    control: Option<&ActiveControl>,
    function_unreachable: bool,
) -> Result<usize, WasmDecodeError> {
    if let Some(control) = control.filter(|control| control.unreachable) {
        if frame.len() <= control.label_height {
            return Ok(frame.len());
        }
    } else if function_unreachable && control.is_none() {
        return Ok(frame.len());
    }
    pop_typed(frame, expected, offset)
}

fn types_compatible(actual: WasmValueType, expected: WasmValueType) -> bool {
    actual == expected
        || matches!(actual, WasmValueType::Unknown)
        || matches!(expected, WasmValueType::Unknown)
}

fn stack_types_compatible(actual: &[WasmValueType], expected: &[WasmValueType]) -> bool {
    actual.len() == expected.len()
        && actual
            .iter()
            .copied()
            .zip(expected.iter().copied())
            .all(|(actual, expected)| types_compatible(actual, expected))
}

fn stack_register(index: usize, value_type: WasmValueType) -> OperandView {
    OperandView::Register(stack_register_desc(index, value_type))
}

fn stack_register_desc(index: usize, value_type: WasmValueType) -> RegisterDesc {
    RegisterDesc::physical(STACK_REGISTER_BASE + index as u32, 4, value_type.bits())
}

fn local_register(index: u32, value_type: WasmValueType) -> OperandView {
    OperandView::Register(RegisterDesc::physical(
        LOCAL_REGISTER_BASE + index,
        4,
        value_type.bits(),
    ))
}

fn global_register(index: u32, value_type: WasmValueType) -> OperandView {
    OperandView::Register(RegisterDesc::physical(
        GLOBAL_REGISTER_BASE + index,
        4,
        value_type.bits(),
    ))
}

fn immediate(value: u64, bits: u16) -> Result<OperandView, WasmDecodeError> {
    DecodedImmediate::try_from_u64(value, bits)
        .map(OperandView::Immediate)
        .map_err(|error| WasmDecodeError::invalid(0, error.to_string()))
}

fn immediate128(value: u128, bits: u16) -> Result<OperandView, WasmDecodeError> {
    DecodedImmediate::try_from_u128(value, bits)
        .map(OperandView::Immediate)
        .map_err(|error| WasmDecodeError::invalid(0, error.to_string()))
}

fn memory_index_type(
    memory_types: Option<&[wasmparser::MemoryType]>,
    memory_index: u32,
) -> WasmValueType {
    memory_types
        .and_then(|memories| memories.get(memory_index as usize))
        .map_or(WasmValueType::I32, |memory| {
            if memory.memory64 {
                WasmValueType::I64
            } else {
                WasmValueType::I32
            }
        })
}

fn wasm_memory_space(memory_index: u32) -> AddrSpace {
    if memory_index == 0 {
        AddrSpace::Data
    } else {
        AddrSpace::Vendor(u16::try_from(memory_index).unwrap_or(u16::MAX))
    }
}

fn typed_copy_mnemonic(base: &str, value_type: WasmValueType) -> WasmMnemonic {
    WasmMnemonic(match (base, value_type) {
        ("LOCAL_GET", WasmValueType::I32) => "LOCAL_GET_I32",
        ("LOCAL_GET", WasmValueType::I64) => "LOCAL_GET_I64",
        ("LOCAL_GET", WasmValueType::F32) => "LOCAL_GET_F32",
        ("LOCAL_GET", WasmValueType::F64) => "LOCAL_GET_F64",
        ("LOCAL_GET", WasmValueType::V128) => "LOCAL_GET_V128",
        ("LOCAL_GET", WasmValueType::Reference(_)) => "LOCAL_GET_REF",
        ("LOCAL_SET", WasmValueType::I32) => "LOCAL_SET_I32",
        ("LOCAL_SET", WasmValueType::I64) => "LOCAL_SET_I64",
        ("LOCAL_SET", WasmValueType::F32) => "LOCAL_SET_F32",
        ("LOCAL_SET", WasmValueType::F64) => "LOCAL_SET_F64",
        ("LOCAL_SET", WasmValueType::V128) => "LOCAL_SET_V128",
        ("LOCAL_SET", WasmValueType::Reference(_)) => "LOCAL_SET_REF",
        ("LOCAL_TEE", WasmValueType::I32) => "LOCAL_TEE_I32",
        ("LOCAL_TEE", WasmValueType::I64) => "LOCAL_TEE_I64",
        ("LOCAL_TEE", WasmValueType::F32) => "LOCAL_TEE_F32",
        ("LOCAL_TEE", WasmValueType::F64) => "LOCAL_TEE_F64",
        ("LOCAL_TEE", WasmValueType::V128) => "LOCAL_TEE_V128",
        ("LOCAL_TEE", WasmValueType::Reference(_)) => "LOCAL_TEE_REF",
        ("GLOBAL_GET", WasmValueType::I32) => "GLOBAL_GET_I32",
        ("GLOBAL_GET", WasmValueType::I64) => "GLOBAL_GET_I64",
        ("GLOBAL_GET", WasmValueType::F32) => "GLOBAL_GET_F32",
        ("GLOBAL_GET", WasmValueType::F64) => "GLOBAL_GET_F64",
        ("GLOBAL_GET", WasmValueType::V128) => "GLOBAL_GET_V128",
        ("GLOBAL_GET", WasmValueType::Reference(_)) => "GLOBAL_GET_REF",
        ("GLOBAL_SET", WasmValueType::I32) => "GLOBAL_SET_I32",
        ("GLOBAL_SET", WasmValueType::I64) => "GLOBAL_SET_I64",
        ("GLOBAL_SET", WasmValueType::F32) => "GLOBAL_SET_F32",
        ("GLOBAL_SET", WasmValueType::F64) => "GLOBAL_SET_F64",
        ("GLOBAL_SET", WasmValueType::V128) => "GLOBAL_SET_V128",
        ("GLOBAL_SET", WasmValueType::Reference(_)) => "GLOBAL_SET_REF",
        ("SELECT", WasmValueType::I32) => "SELECT_I32",
        ("SELECT", WasmValueType::I64) => "SELECT_I64",
        ("SELECT", WasmValueType::F32) => "SELECT_F32",
        ("SELECT", WasmValueType::F64) => "SELECT_F64",
        ("SELECT", WasmValueType::V128) => "SELECT_V128",
        ("SELECT", WasmValueType::Reference(_)) => "SELECT_REF",
        _ => "NOP",
    })
}

const OPAQUE_INPUT_ROUTES: [[&str; 17]; 16] = [
    [
        "WASM_OPAQUE_I1_O0",
        "WASM_OPAQUE_I1_O1",
        "WASM_OPAQUE_I1_O2",
        "WASM_OPAQUE_I1_O3",
        "WASM_OPAQUE_I1_O4",
        "WASM_OPAQUE_I1_O5",
        "WASM_OPAQUE_I1_O6",
        "WASM_OPAQUE_I1_O7",
        "WASM_OPAQUE_I1_O8",
        "WASM_OPAQUE_I1_O9",
        "WASM_OPAQUE_I1_O10",
        "WASM_OPAQUE_I1_O11",
        "WASM_OPAQUE_I1_O12",
        "WASM_OPAQUE_I1_O13",
        "WASM_OPAQUE_I1_O14",
        "WASM_OPAQUE_I1_O15",
        "WASM_OPAQUE_I1_O16",
    ],
    [
        "WASM_OPAQUE_I2_O0",
        "WASM_OPAQUE_I2_O1",
        "WASM_OPAQUE_I2_O2",
        "WASM_OPAQUE_I2_O3",
        "WASM_OPAQUE_I2_O4",
        "WASM_OPAQUE_I2_O5",
        "WASM_OPAQUE_I2_O6",
        "WASM_OPAQUE_I2_O7",
        "WASM_OPAQUE_I2_O8",
        "WASM_OPAQUE_I2_O9",
        "WASM_OPAQUE_I2_O10",
        "WASM_OPAQUE_I2_O11",
        "WASM_OPAQUE_I2_O12",
        "WASM_OPAQUE_I2_O13",
        "WASM_OPAQUE_I2_O14",
        "WASM_OPAQUE_I2_O15",
        "WASM_OPAQUE_I2_O16",
    ],
    [
        "WASM_OPAQUE_I3_O0",
        "WASM_OPAQUE_I3_O1",
        "WASM_OPAQUE_I3_O2",
        "WASM_OPAQUE_I3_O3",
        "WASM_OPAQUE_I3_O4",
        "WASM_OPAQUE_I3_O5",
        "WASM_OPAQUE_I3_O6",
        "WASM_OPAQUE_I3_O7",
        "WASM_OPAQUE_I3_O8",
        "WASM_OPAQUE_I3_O9",
        "WASM_OPAQUE_I3_O10",
        "WASM_OPAQUE_I3_O11",
        "WASM_OPAQUE_I3_O12",
        "WASM_OPAQUE_I3_O13",
        "WASM_OPAQUE_I3_O14",
        "WASM_OPAQUE_I3_O15",
        "WASM_OPAQUE_I3_O16",
    ],
    [
        "WASM_OPAQUE_I4_O0",
        "WASM_OPAQUE_I4_O1",
        "WASM_OPAQUE_I4_O2",
        "WASM_OPAQUE_I4_O3",
        "WASM_OPAQUE_I4_O4",
        "WASM_OPAQUE_I4_O5",
        "WASM_OPAQUE_I4_O6",
        "WASM_OPAQUE_I4_O7",
        "WASM_OPAQUE_I4_O8",
        "WASM_OPAQUE_I4_O9",
        "WASM_OPAQUE_I4_O10",
        "WASM_OPAQUE_I4_O11",
        "WASM_OPAQUE_I4_O12",
        "WASM_OPAQUE_I4_O13",
        "WASM_OPAQUE_I4_O14",
        "WASM_OPAQUE_I4_O15",
        "WASM_OPAQUE_I4_O16",
    ],
    [
        "WASM_OPAQUE_I5_O0",
        "WASM_OPAQUE_I5_O1",
        "WASM_OPAQUE_I5_O2",
        "WASM_OPAQUE_I5_O3",
        "WASM_OPAQUE_I5_O4",
        "WASM_OPAQUE_I5_O5",
        "WASM_OPAQUE_I5_O6",
        "WASM_OPAQUE_I5_O7",
        "WASM_OPAQUE_I5_O8",
        "WASM_OPAQUE_I5_O9",
        "WASM_OPAQUE_I5_O10",
        "WASM_OPAQUE_I5_O11",
        "WASM_OPAQUE_I5_O12",
        "WASM_OPAQUE_I5_O13",
        "WASM_OPAQUE_I5_O14",
        "WASM_OPAQUE_I5_O15",
        "WASM_OPAQUE_I5_O16",
    ],
    [
        "WASM_OPAQUE_I6_O0",
        "WASM_OPAQUE_I6_O1",
        "WASM_OPAQUE_I6_O2",
        "WASM_OPAQUE_I6_O3",
        "WASM_OPAQUE_I6_O4",
        "WASM_OPAQUE_I6_O5",
        "WASM_OPAQUE_I6_O6",
        "WASM_OPAQUE_I6_O7",
        "WASM_OPAQUE_I6_O8",
        "WASM_OPAQUE_I6_O9",
        "WASM_OPAQUE_I6_O10",
        "WASM_OPAQUE_I6_O11",
        "WASM_OPAQUE_I6_O12",
        "WASM_OPAQUE_I6_O13",
        "WASM_OPAQUE_I6_O14",
        "WASM_OPAQUE_I6_O15",
        "WASM_OPAQUE_I6_O16",
    ],
    [
        "WASM_OPAQUE_I7_O0",
        "WASM_OPAQUE_I7_O1",
        "WASM_OPAQUE_I7_O2",
        "WASM_OPAQUE_I7_O3",
        "WASM_OPAQUE_I7_O4",
        "WASM_OPAQUE_I7_O5",
        "WASM_OPAQUE_I7_O6",
        "WASM_OPAQUE_I7_O7",
        "WASM_OPAQUE_I7_O8",
        "WASM_OPAQUE_I7_O9",
        "WASM_OPAQUE_I7_O10",
        "WASM_OPAQUE_I7_O11",
        "WASM_OPAQUE_I7_O12",
        "WASM_OPAQUE_I7_O13",
        "WASM_OPAQUE_I7_O14",
        "WASM_OPAQUE_I7_O15",
        "WASM_OPAQUE_I7_O16",
    ],
    [
        "WASM_OPAQUE_I8_O0",
        "WASM_OPAQUE_I8_O1",
        "WASM_OPAQUE_I8_O2",
        "WASM_OPAQUE_I8_O3",
        "WASM_OPAQUE_I8_O4",
        "WASM_OPAQUE_I8_O5",
        "WASM_OPAQUE_I8_O6",
        "WASM_OPAQUE_I8_O7",
        "WASM_OPAQUE_I8_O8",
        "WASM_OPAQUE_I8_O9",
        "WASM_OPAQUE_I8_O10",
        "WASM_OPAQUE_I8_O11",
        "WASM_OPAQUE_I8_O12",
        "WASM_OPAQUE_I8_O13",
        "WASM_OPAQUE_I8_O14",
        "WASM_OPAQUE_I8_O15",
        "WASM_OPAQUE_I8_O16",
    ],
    [
        "WASM_OPAQUE_I9_O0",
        "WASM_OPAQUE_I9_O1",
        "WASM_OPAQUE_I9_O2",
        "WASM_OPAQUE_I9_O3",
        "WASM_OPAQUE_I9_O4",
        "WASM_OPAQUE_I9_O5",
        "WASM_OPAQUE_I9_O6",
        "WASM_OPAQUE_I9_O7",
        "WASM_OPAQUE_I9_O8",
        "WASM_OPAQUE_I9_O9",
        "WASM_OPAQUE_I9_O10",
        "WASM_OPAQUE_I9_O11",
        "WASM_OPAQUE_I9_O12",
        "WASM_OPAQUE_I9_O13",
        "WASM_OPAQUE_I9_O14",
        "WASM_OPAQUE_I9_O15",
        "WASM_OPAQUE_I9_O16",
    ],
    [
        "WASM_OPAQUE_I10_O0",
        "WASM_OPAQUE_I10_O1",
        "WASM_OPAQUE_I10_O2",
        "WASM_OPAQUE_I10_O3",
        "WASM_OPAQUE_I10_O4",
        "WASM_OPAQUE_I10_O5",
        "WASM_OPAQUE_I10_O6",
        "WASM_OPAQUE_I10_O7",
        "WASM_OPAQUE_I10_O8",
        "WASM_OPAQUE_I10_O9",
        "WASM_OPAQUE_I10_O10",
        "WASM_OPAQUE_I10_O11",
        "WASM_OPAQUE_I10_O12",
        "WASM_OPAQUE_I10_O13",
        "WASM_OPAQUE_I10_O14",
        "WASM_OPAQUE_I10_O15",
        "WASM_OPAQUE_I10_O16",
    ],
    [
        "WASM_OPAQUE_I11_O0",
        "WASM_OPAQUE_I11_O1",
        "WASM_OPAQUE_I11_O2",
        "WASM_OPAQUE_I11_O3",
        "WASM_OPAQUE_I11_O4",
        "WASM_OPAQUE_I11_O5",
        "WASM_OPAQUE_I11_O6",
        "WASM_OPAQUE_I11_O7",
        "WASM_OPAQUE_I11_O8",
        "WASM_OPAQUE_I11_O9",
        "WASM_OPAQUE_I11_O10",
        "WASM_OPAQUE_I11_O11",
        "WASM_OPAQUE_I11_O12",
        "WASM_OPAQUE_I11_O13",
        "WASM_OPAQUE_I11_O14",
        "WASM_OPAQUE_I11_O15",
        "WASM_OPAQUE_I11_O16",
    ],
    [
        "WASM_OPAQUE_I12_O0",
        "WASM_OPAQUE_I12_O1",
        "WASM_OPAQUE_I12_O2",
        "WASM_OPAQUE_I12_O3",
        "WASM_OPAQUE_I12_O4",
        "WASM_OPAQUE_I12_O5",
        "WASM_OPAQUE_I12_O6",
        "WASM_OPAQUE_I12_O7",
        "WASM_OPAQUE_I12_O8",
        "WASM_OPAQUE_I12_O9",
        "WASM_OPAQUE_I12_O10",
        "WASM_OPAQUE_I12_O11",
        "WASM_OPAQUE_I12_O12",
        "WASM_OPAQUE_I12_O13",
        "WASM_OPAQUE_I12_O14",
        "WASM_OPAQUE_I12_O15",
        "WASM_OPAQUE_I12_O16",
    ],
    [
        "WASM_OPAQUE_I13_O0",
        "WASM_OPAQUE_I13_O1",
        "WASM_OPAQUE_I13_O2",
        "WASM_OPAQUE_I13_O3",
        "WASM_OPAQUE_I13_O4",
        "WASM_OPAQUE_I13_O5",
        "WASM_OPAQUE_I13_O6",
        "WASM_OPAQUE_I13_O7",
        "WASM_OPAQUE_I13_O8",
        "WASM_OPAQUE_I13_O9",
        "WASM_OPAQUE_I13_O10",
        "WASM_OPAQUE_I13_O11",
        "WASM_OPAQUE_I13_O12",
        "WASM_OPAQUE_I13_O13",
        "WASM_OPAQUE_I13_O14",
        "WASM_OPAQUE_I13_O15",
        "WASM_OPAQUE_I13_O16",
    ],
    [
        "WASM_OPAQUE_I14_O0",
        "WASM_OPAQUE_I14_O1",
        "WASM_OPAQUE_I14_O2",
        "WASM_OPAQUE_I14_O3",
        "WASM_OPAQUE_I14_O4",
        "WASM_OPAQUE_I14_O5",
        "WASM_OPAQUE_I14_O6",
        "WASM_OPAQUE_I14_O7",
        "WASM_OPAQUE_I14_O8",
        "WASM_OPAQUE_I14_O9",
        "WASM_OPAQUE_I14_O10",
        "WASM_OPAQUE_I14_O11",
        "WASM_OPAQUE_I14_O12",
        "WASM_OPAQUE_I14_O13",
        "WASM_OPAQUE_I14_O14",
        "WASM_OPAQUE_I14_O15",
        "WASM_OPAQUE_I14_O16",
    ],
    [
        "WASM_OPAQUE_I15_O0",
        "WASM_OPAQUE_I15_O1",
        "WASM_OPAQUE_I15_O2",
        "WASM_OPAQUE_I15_O3",
        "WASM_OPAQUE_I15_O4",
        "WASM_OPAQUE_I15_O5",
        "WASM_OPAQUE_I15_O6",
        "WASM_OPAQUE_I15_O7",
        "WASM_OPAQUE_I15_O8",
        "WASM_OPAQUE_I15_O9",
        "WASM_OPAQUE_I15_O10",
        "WASM_OPAQUE_I15_O11",
        "WASM_OPAQUE_I15_O12",
        "WASM_OPAQUE_I15_O13",
        "WASM_OPAQUE_I15_O14",
        "WASM_OPAQUE_I15_O15",
        "WASM_OPAQUE_I15_O16",
    ],
    [
        "WASM_OPAQUE_I16_O0",
        "WASM_OPAQUE_I16_O1",
        "WASM_OPAQUE_I16_O2",
        "WASM_OPAQUE_I16_O3",
        "WASM_OPAQUE_I16_O4",
        "WASM_OPAQUE_I16_O5",
        "WASM_OPAQUE_I16_O6",
        "WASM_OPAQUE_I16_O7",
        "WASM_OPAQUE_I16_O8",
        "WASM_OPAQUE_I16_O9",
        "WASM_OPAQUE_I16_O10",
        "WASM_OPAQUE_I16_O11",
        "WASM_OPAQUE_I16_O12",
        "WASM_OPAQUE_I16_O13",
        "WASM_OPAQUE_I16_O14",
        "WASM_OPAQUE_I16_O15",
        "WASM_OPAQUE_I16_O16",
    ],
];

const OPAQUE_EXCEPTION_INPUT_ROUTES: [&str; 16] = [
    "WASM_OPAQUE_EXCEPTION_I1",
    "WASM_OPAQUE_EXCEPTION_I2",
    "WASM_OPAQUE_EXCEPTION_I3",
    "WASM_OPAQUE_EXCEPTION_I4",
    "WASM_OPAQUE_EXCEPTION_I5",
    "WASM_OPAQUE_EXCEPTION_I6",
    "WASM_OPAQUE_EXCEPTION_I7",
    "WASM_OPAQUE_EXCEPTION_I8",
    "WASM_OPAQUE_EXCEPTION_I9",
    "WASM_OPAQUE_EXCEPTION_I10",
    "WASM_OPAQUE_EXCEPTION_I11",
    "WASM_OPAQUE_EXCEPTION_I12",
    "WASM_OPAQUE_EXCEPTION_I13",
    "WASM_OPAQUE_EXCEPTION_I14",
    "WASM_OPAQUE_EXCEPTION_I15",
    "WASM_OPAQUE_EXCEPTION_I16",
];

const OPAQUE_RETURN_INPUT_ROUTES: [&str; 16] = [
    "WASM_OPAQUE_RETURN_I1",
    "WASM_OPAQUE_RETURN_I2",
    "WASM_OPAQUE_RETURN_I3",
    "WASM_OPAQUE_RETURN_I4",
    "WASM_OPAQUE_RETURN_I5",
    "WASM_OPAQUE_RETURN_I6",
    "WASM_OPAQUE_RETURN_I7",
    "WASM_OPAQUE_RETURN_I8",
    "WASM_OPAQUE_RETURN_I9",
    "WASM_OPAQUE_RETURN_I10",
    "WASM_OPAQUE_RETURN_I11",
    "WASM_OPAQUE_RETURN_I12",
    "WASM_OPAQUE_RETURN_I13",
    "WASM_OPAQUE_RETURN_I14",
    "WASM_OPAQUE_RETURN_I15",
    "WASM_OPAQUE_RETURN_I16",
];

const DIRECT_CALL_ROUTES: [[&str; 17]; 17] = [
    [
        "CALL",
        "CALL_I0_O1",
        "CALL_I0_O2",
        "CALL_I0_O3",
        "CALL_I0_O4",
        "CALL_I0_O5",
        "CALL_I0_O6",
        "CALL_I0_O7",
        "CALL_I0_O8",
        "CALL_I0_O9",
        "CALL_I0_O10",
        "CALL_I0_O11",
        "CALL_I0_O12",
        "CALL_I0_O13",
        "CALL_I0_O14",
        "CALL_I0_O15",
        "CALL_I0_O16",
    ],
    [
        "CALL_I1_O0",
        "CALL_I1_O1",
        "CALL_I1_O2",
        "CALL_I1_O3",
        "CALL_I1_O4",
        "CALL_I1_O5",
        "CALL_I1_O6",
        "CALL_I1_O7",
        "CALL_I1_O8",
        "CALL_I1_O9",
        "CALL_I1_O10",
        "CALL_I1_O11",
        "CALL_I1_O12",
        "CALL_I1_O13",
        "CALL_I1_O14",
        "CALL_I1_O15",
        "CALL_I1_O16",
    ],
    [
        "CALL_I2_O0",
        "CALL_I2_O1",
        "CALL_I2_O2",
        "CALL_I2_O3",
        "CALL_I2_O4",
        "CALL_I2_O5",
        "CALL_I2_O6",
        "CALL_I2_O7",
        "CALL_I2_O8",
        "CALL_I2_O9",
        "CALL_I2_O10",
        "CALL_I2_O11",
        "CALL_I2_O12",
        "CALL_I2_O13",
        "CALL_I2_O14",
        "CALL_I2_O15",
        "CALL_I2_O16",
    ],
    [
        "CALL_I3_O0",
        "CALL_I3_O1",
        "CALL_I3_O2",
        "CALL_I3_O3",
        "CALL_I3_O4",
        "CALL_I3_O5",
        "CALL_I3_O6",
        "CALL_I3_O7",
        "CALL_I3_O8",
        "CALL_I3_O9",
        "CALL_I3_O10",
        "CALL_I3_O11",
        "CALL_I3_O12",
        "CALL_I3_O13",
        "CALL_I3_O14",
        "CALL_I3_O15",
        "CALL_I3_O16",
    ],
    [
        "CALL_I4_O0",
        "CALL_I4_O1",
        "CALL_I4_O2",
        "CALL_I4_O3",
        "CALL_I4_O4",
        "CALL_I4_O5",
        "CALL_I4_O6",
        "CALL_I4_O7",
        "CALL_I4_O8",
        "CALL_I4_O9",
        "CALL_I4_O10",
        "CALL_I4_O11",
        "CALL_I4_O12",
        "CALL_I4_O13",
        "CALL_I4_O14",
        "CALL_I4_O15",
        "CALL_I4_O16",
    ],
    [
        "CALL_I5_O0",
        "CALL_I5_O1",
        "CALL_I5_O2",
        "CALL_I5_O3",
        "CALL_I5_O4",
        "CALL_I5_O5",
        "CALL_I5_O6",
        "CALL_I5_O7",
        "CALL_I5_O8",
        "CALL_I5_O9",
        "CALL_I5_O10",
        "CALL_I5_O11",
        "CALL_I5_O12",
        "CALL_I5_O13",
        "CALL_I5_O14",
        "CALL_I5_O15",
        "CALL_I5_O16",
    ],
    [
        "CALL_I6_O0",
        "CALL_I6_O1",
        "CALL_I6_O2",
        "CALL_I6_O3",
        "CALL_I6_O4",
        "CALL_I6_O5",
        "CALL_I6_O6",
        "CALL_I6_O7",
        "CALL_I6_O8",
        "CALL_I6_O9",
        "CALL_I6_O10",
        "CALL_I6_O11",
        "CALL_I6_O12",
        "CALL_I6_O13",
        "CALL_I6_O14",
        "CALL_I6_O15",
        "CALL_I6_O16",
    ],
    [
        "CALL_I7_O0",
        "CALL_I7_O1",
        "CALL_I7_O2",
        "CALL_I7_O3",
        "CALL_I7_O4",
        "CALL_I7_O5",
        "CALL_I7_O6",
        "CALL_I7_O7",
        "CALL_I7_O8",
        "CALL_I7_O9",
        "CALL_I7_O10",
        "CALL_I7_O11",
        "CALL_I7_O12",
        "CALL_I7_O13",
        "CALL_I7_O14",
        "CALL_I7_O15",
        "CALL_I7_O16",
    ],
    [
        "CALL_I8_O0",
        "CALL_I8_O1",
        "CALL_I8_O2",
        "CALL_I8_O3",
        "CALL_I8_O4",
        "CALL_I8_O5",
        "CALL_I8_O6",
        "CALL_I8_O7",
        "CALL_I8_O8",
        "CALL_I8_O9",
        "CALL_I8_O10",
        "CALL_I8_O11",
        "CALL_I8_O12",
        "CALL_I8_O13",
        "CALL_I8_O14",
        "CALL_I8_O15",
        "CALL_I8_O16",
    ],
    [
        "CALL_I9_O0",
        "CALL_I9_O1",
        "CALL_I9_O2",
        "CALL_I9_O3",
        "CALL_I9_O4",
        "CALL_I9_O5",
        "CALL_I9_O6",
        "CALL_I9_O7",
        "CALL_I9_O8",
        "CALL_I9_O9",
        "CALL_I9_O10",
        "CALL_I9_O11",
        "CALL_I9_O12",
        "CALL_I9_O13",
        "CALL_I9_O14",
        "CALL_I9_O15",
        "CALL_I9_O16",
    ],
    [
        "CALL_I10_O0",
        "CALL_I10_O1",
        "CALL_I10_O2",
        "CALL_I10_O3",
        "CALL_I10_O4",
        "CALL_I10_O5",
        "CALL_I10_O6",
        "CALL_I10_O7",
        "CALL_I10_O8",
        "CALL_I10_O9",
        "CALL_I10_O10",
        "CALL_I10_O11",
        "CALL_I10_O12",
        "CALL_I10_O13",
        "CALL_I10_O14",
        "CALL_I10_O15",
        "CALL_I10_O16",
    ],
    [
        "CALL_I11_O0",
        "CALL_I11_O1",
        "CALL_I11_O2",
        "CALL_I11_O3",
        "CALL_I11_O4",
        "CALL_I11_O5",
        "CALL_I11_O6",
        "CALL_I11_O7",
        "CALL_I11_O8",
        "CALL_I11_O9",
        "CALL_I11_O10",
        "CALL_I11_O11",
        "CALL_I11_O12",
        "CALL_I11_O13",
        "CALL_I11_O14",
        "CALL_I11_O15",
        "CALL_I11_O16",
    ],
    [
        "CALL_I12_O0",
        "CALL_I12_O1",
        "CALL_I12_O2",
        "CALL_I12_O3",
        "CALL_I12_O4",
        "CALL_I12_O5",
        "CALL_I12_O6",
        "CALL_I12_O7",
        "CALL_I12_O8",
        "CALL_I12_O9",
        "CALL_I12_O10",
        "CALL_I12_O11",
        "CALL_I12_O12",
        "CALL_I12_O13",
        "CALL_I12_O14",
        "CALL_I12_O15",
        "CALL_I12_O16",
    ],
    [
        "CALL_I13_O0",
        "CALL_I13_O1",
        "CALL_I13_O2",
        "CALL_I13_O3",
        "CALL_I13_O4",
        "CALL_I13_O5",
        "CALL_I13_O6",
        "CALL_I13_O7",
        "CALL_I13_O8",
        "CALL_I13_O9",
        "CALL_I13_O10",
        "CALL_I13_O11",
        "CALL_I13_O12",
        "CALL_I13_O13",
        "CALL_I13_O14",
        "CALL_I13_O15",
        "CALL_I13_O16",
    ],
    [
        "CALL_I14_O0",
        "CALL_I14_O1",
        "CALL_I14_O2",
        "CALL_I14_O3",
        "CALL_I14_O4",
        "CALL_I14_O5",
        "CALL_I14_O6",
        "CALL_I14_O7",
        "CALL_I14_O8",
        "CALL_I14_O9",
        "CALL_I14_O10",
        "CALL_I14_O11",
        "CALL_I14_O12",
        "CALL_I14_O13",
        "CALL_I14_O14",
        "CALL_I14_O15",
        "CALL_I14_O16",
    ],
    [
        "CALL_I15_O0",
        "CALL_I15_O1",
        "CALL_I15_O2",
        "CALL_I15_O3",
        "CALL_I15_O4",
        "CALL_I15_O5",
        "CALL_I15_O6",
        "CALL_I15_O7",
        "CALL_I15_O8",
        "CALL_I15_O9",
        "CALL_I15_O10",
        "CALL_I15_O11",
        "CALL_I15_O12",
        "CALL_I15_O13",
        "CALL_I15_O14",
        "CALL_I15_O15",
        "CALL_I15_O16",
    ],
    [
        "CALL_I16_O0",
        "CALL_I16_O1",
        "CALL_I16_O2",
        "CALL_I16_O3",
        "CALL_I16_O4",
        "CALL_I16_O5",
        "CALL_I16_O6",
        "CALL_I16_O7",
        "CALL_I16_O8",
        "CALL_I16_O9",
        "CALL_I16_O10",
        "CALL_I16_O11",
        "CALL_I16_O12",
        "CALL_I16_O13",
        "CALL_I16_O14",
        "CALL_I16_O15",
        "CALL_I16_O16",
    ],
];

const INDIRECT_CALL_ROUTES: [[&str; 17]; 17] = [
    [
        "CALL_INDIRECT",
        "CALL_INDIRECT_I0_O1",
        "CALL_INDIRECT_I0_O2",
        "CALL_INDIRECT_I0_O3",
        "CALL_INDIRECT_I0_O4",
        "CALL_INDIRECT_I0_O5",
        "CALL_INDIRECT_I0_O6",
        "CALL_INDIRECT_I0_O7",
        "CALL_INDIRECT_I0_O8",
        "CALL_INDIRECT_I0_O9",
        "CALL_INDIRECT_I0_O10",
        "CALL_INDIRECT_I0_O11",
        "CALL_INDIRECT_I0_O12",
        "CALL_INDIRECT_I0_O13",
        "CALL_INDIRECT_I0_O14",
        "CALL_INDIRECT_I0_O15",
        "CALL_INDIRECT_I0_O16",
    ],
    [
        "CALL_INDIRECT_I1_O0",
        "CALL_INDIRECT_I1_O1",
        "CALL_INDIRECT_I1_O2",
        "CALL_INDIRECT_I1_O3",
        "CALL_INDIRECT_I1_O4",
        "CALL_INDIRECT_I1_O5",
        "CALL_INDIRECT_I1_O6",
        "CALL_INDIRECT_I1_O7",
        "CALL_INDIRECT_I1_O8",
        "CALL_INDIRECT_I1_O9",
        "CALL_INDIRECT_I1_O10",
        "CALL_INDIRECT_I1_O11",
        "CALL_INDIRECT_I1_O12",
        "CALL_INDIRECT_I1_O13",
        "CALL_INDIRECT_I1_O14",
        "CALL_INDIRECT_I1_O15",
        "CALL_INDIRECT_I1_O16",
    ],
    [
        "CALL_INDIRECT_I2_O0",
        "CALL_INDIRECT_I2_O1",
        "CALL_INDIRECT_I2_O2",
        "CALL_INDIRECT_I2_O3",
        "CALL_INDIRECT_I2_O4",
        "CALL_INDIRECT_I2_O5",
        "CALL_INDIRECT_I2_O6",
        "CALL_INDIRECT_I2_O7",
        "CALL_INDIRECT_I2_O8",
        "CALL_INDIRECT_I2_O9",
        "CALL_INDIRECT_I2_O10",
        "CALL_INDIRECT_I2_O11",
        "CALL_INDIRECT_I2_O12",
        "CALL_INDIRECT_I2_O13",
        "CALL_INDIRECT_I2_O14",
        "CALL_INDIRECT_I2_O15",
        "CALL_INDIRECT_I2_O16",
    ],
    [
        "CALL_INDIRECT_I3_O0",
        "CALL_INDIRECT_I3_O1",
        "CALL_INDIRECT_I3_O2",
        "CALL_INDIRECT_I3_O3",
        "CALL_INDIRECT_I3_O4",
        "CALL_INDIRECT_I3_O5",
        "CALL_INDIRECT_I3_O6",
        "CALL_INDIRECT_I3_O7",
        "CALL_INDIRECT_I3_O8",
        "CALL_INDIRECT_I3_O9",
        "CALL_INDIRECT_I3_O10",
        "CALL_INDIRECT_I3_O11",
        "CALL_INDIRECT_I3_O12",
        "CALL_INDIRECT_I3_O13",
        "CALL_INDIRECT_I3_O14",
        "CALL_INDIRECT_I3_O15",
        "CALL_INDIRECT_I3_O16",
    ],
    [
        "CALL_INDIRECT_I4_O0",
        "CALL_INDIRECT_I4_O1",
        "CALL_INDIRECT_I4_O2",
        "CALL_INDIRECT_I4_O3",
        "CALL_INDIRECT_I4_O4",
        "CALL_INDIRECT_I4_O5",
        "CALL_INDIRECT_I4_O6",
        "CALL_INDIRECT_I4_O7",
        "CALL_INDIRECT_I4_O8",
        "CALL_INDIRECT_I4_O9",
        "CALL_INDIRECT_I4_O10",
        "CALL_INDIRECT_I4_O11",
        "CALL_INDIRECT_I4_O12",
        "CALL_INDIRECT_I4_O13",
        "CALL_INDIRECT_I4_O14",
        "CALL_INDIRECT_I4_O15",
        "CALL_INDIRECT_I4_O16",
    ],
    [
        "CALL_INDIRECT_I5_O0",
        "CALL_INDIRECT_I5_O1",
        "CALL_INDIRECT_I5_O2",
        "CALL_INDIRECT_I5_O3",
        "CALL_INDIRECT_I5_O4",
        "CALL_INDIRECT_I5_O5",
        "CALL_INDIRECT_I5_O6",
        "CALL_INDIRECT_I5_O7",
        "CALL_INDIRECT_I5_O8",
        "CALL_INDIRECT_I5_O9",
        "CALL_INDIRECT_I5_O10",
        "CALL_INDIRECT_I5_O11",
        "CALL_INDIRECT_I5_O12",
        "CALL_INDIRECT_I5_O13",
        "CALL_INDIRECT_I5_O14",
        "CALL_INDIRECT_I5_O15",
        "CALL_INDIRECT_I5_O16",
    ],
    [
        "CALL_INDIRECT_I6_O0",
        "CALL_INDIRECT_I6_O1",
        "CALL_INDIRECT_I6_O2",
        "CALL_INDIRECT_I6_O3",
        "CALL_INDIRECT_I6_O4",
        "CALL_INDIRECT_I6_O5",
        "CALL_INDIRECT_I6_O6",
        "CALL_INDIRECT_I6_O7",
        "CALL_INDIRECT_I6_O8",
        "CALL_INDIRECT_I6_O9",
        "CALL_INDIRECT_I6_O10",
        "CALL_INDIRECT_I6_O11",
        "CALL_INDIRECT_I6_O12",
        "CALL_INDIRECT_I6_O13",
        "CALL_INDIRECT_I6_O14",
        "CALL_INDIRECT_I6_O15",
        "CALL_INDIRECT_I6_O16",
    ],
    [
        "CALL_INDIRECT_I7_O0",
        "CALL_INDIRECT_I7_O1",
        "CALL_INDIRECT_I7_O2",
        "CALL_INDIRECT_I7_O3",
        "CALL_INDIRECT_I7_O4",
        "CALL_INDIRECT_I7_O5",
        "CALL_INDIRECT_I7_O6",
        "CALL_INDIRECT_I7_O7",
        "CALL_INDIRECT_I7_O8",
        "CALL_INDIRECT_I7_O9",
        "CALL_INDIRECT_I7_O10",
        "CALL_INDIRECT_I7_O11",
        "CALL_INDIRECT_I7_O12",
        "CALL_INDIRECT_I7_O13",
        "CALL_INDIRECT_I7_O14",
        "CALL_INDIRECT_I7_O15",
        "CALL_INDIRECT_I7_O16",
    ],
    [
        "CALL_INDIRECT_I8_O0",
        "CALL_INDIRECT_I8_O1",
        "CALL_INDIRECT_I8_O2",
        "CALL_INDIRECT_I8_O3",
        "CALL_INDIRECT_I8_O4",
        "CALL_INDIRECT_I8_O5",
        "CALL_INDIRECT_I8_O6",
        "CALL_INDIRECT_I8_O7",
        "CALL_INDIRECT_I8_O8",
        "CALL_INDIRECT_I8_O9",
        "CALL_INDIRECT_I8_O10",
        "CALL_INDIRECT_I8_O11",
        "CALL_INDIRECT_I8_O12",
        "CALL_INDIRECT_I8_O13",
        "CALL_INDIRECT_I8_O14",
        "CALL_INDIRECT_I8_O15",
        "CALL_INDIRECT_I8_O16",
    ],
    [
        "CALL_INDIRECT_I9_O0",
        "CALL_INDIRECT_I9_O1",
        "CALL_INDIRECT_I9_O2",
        "CALL_INDIRECT_I9_O3",
        "CALL_INDIRECT_I9_O4",
        "CALL_INDIRECT_I9_O5",
        "CALL_INDIRECT_I9_O6",
        "CALL_INDIRECT_I9_O7",
        "CALL_INDIRECT_I9_O8",
        "CALL_INDIRECT_I9_O9",
        "CALL_INDIRECT_I9_O10",
        "CALL_INDIRECT_I9_O11",
        "CALL_INDIRECT_I9_O12",
        "CALL_INDIRECT_I9_O13",
        "CALL_INDIRECT_I9_O14",
        "CALL_INDIRECT_I9_O15",
        "CALL_INDIRECT_I9_O16",
    ],
    [
        "CALL_INDIRECT_I10_O0",
        "CALL_INDIRECT_I10_O1",
        "CALL_INDIRECT_I10_O2",
        "CALL_INDIRECT_I10_O3",
        "CALL_INDIRECT_I10_O4",
        "CALL_INDIRECT_I10_O5",
        "CALL_INDIRECT_I10_O6",
        "CALL_INDIRECT_I10_O7",
        "CALL_INDIRECT_I10_O8",
        "CALL_INDIRECT_I10_O9",
        "CALL_INDIRECT_I10_O10",
        "CALL_INDIRECT_I10_O11",
        "CALL_INDIRECT_I10_O12",
        "CALL_INDIRECT_I10_O13",
        "CALL_INDIRECT_I10_O14",
        "CALL_INDIRECT_I10_O15",
        "CALL_INDIRECT_I10_O16",
    ],
    [
        "CALL_INDIRECT_I11_O0",
        "CALL_INDIRECT_I11_O1",
        "CALL_INDIRECT_I11_O2",
        "CALL_INDIRECT_I11_O3",
        "CALL_INDIRECT_I11_O4",
        "CALL_INDIRECT_I11_O5",
        "CALL_INDIRECT_I11_O6",
        "CALL_INDIRECT_I11_O7",
        "CALL_INDIRECT_I11_O8",
        "CALL_INDIRECT_I11_O9",
        "CALL_INDIRECT_I11_O10",
        "CALL_INDIRECT_I11_O11",
        "CALL_INDIRECT_I11_O12",
        "CALL_INDIRECT_I11_O13",
        "CALL_INDIRECT_I11_O14",
        "CALL_INDIRECT_I11_O15",
        "CALL_INDIRECT_I11_O16",
    ],
    [
        "CALL_INDIRECT_I12_O0",
        "CALL_INDIRECT_I12_O1",
        "CALL_INDIRECT_I12_O2",
        "CALL_INDIRECT_I12_O3",
        "CALL_INDIRECT_I12_O4",
        "CALL_INDIRECT_I12_O5",
        "CALL_INDIRECT_I12_O6",
        "CALL_INDIRECT_I12_O7",
        "CALL_INDIRECT_I12_O8",
        "CALL_INDIRECT_I12_O9",
        "CALL_INDIRECT_I12_O10",
        "CALL_INDIRECT_I12_O11",
        "CALL_INDIRECT_I12_O12",
        "CALL_INDIRECT_I12_O13",
        "CALL_INDIRECT_I12_O14",
        "CALL_INDIRECT_I12_O15",
        "CALL_INDIRECT_I12_O16",
    ],
    [
        "CALL_INDIRECT_I13_O0",
        "CALL_INDIRECT_I13_O1",
        "CALL_INDIRECT_I13_O2",
        "CALL_INDIRECT_I13_O3",
        "CALL_INDIRECT_I13_O4",
        "CALL_INDIRECT_I13_O5",
        "CALL_INDIRECT_I13_O6",
        "CALL_INDIRECT_I13_O7",
        "CALL_INDIRECT_I13_O8",
        "CALL_INDIRECT_I13_O9",
        "CALL_INDIRECT_I13_O10",
        "CALL_INDIRECT_I13_O11",
        "CALL_INDIRECT_I13_O12",
        "CALL_INDIRECT_I13_O13",
        "CALL_INDIRECT_I13_O14",
        "CALL_INDIRECT_I13_O15",
        "CALL_INDIRECT_I13_O16",
    ],
    [
        "CALL_INDIRECT_I14_O0",
        "CALL_INDIRECT_I14_O1",
        "CALL_INDIRECT_I14_O2",
        "CALL_INDIRECT_I14_O3",
        "CALL_INDIRECT_I14_O4",
        "CALL_INDIRECT_I14_O5",
        "CALL_INDIRECT_I14_O6",
        "CALL_INDIRECT_I14_O7",
        "CALL_INDIRECT_I14_O8",
        "CALL_INDIRECT_I14_O9",
        "CALL_INDIRECT_I14_O10",
        "CALL_INDIRECT_I14_O11",
        "CALL_INDIRECT_I14_O12",
        "CALL_INDIRECT_I14_O13",
        "CALL_INDIRECT_I14_O14",
        "CALL_INDIRECT_I14_O15",
        "CALL_INDIRECT_I14_O16",
    ],
    [
        "CALL_INDIRECT_I15_O0",
        "CALL_INDIRECT_I15_O1",
        "CALL_INDIRECT_I15_O2",
        "CALL_INDIRECT_I15_O3",
        "CALL_INDIRECT_I15_O4",
        "CALL_INDIRECT_I15_O5",
        "CALL_INDIRECT_I15_O6",
        "CALL_INDIRECT_I15_O7",
        "CALL_INDIRECT_I15_O8",
        "CALL_INDIRECT_I15_O9",
        "CALL_INDIRECT_I15_O10",
        "CALL_INDIRECT_I15_O11",
        "CALL_INDIRECT_I15_O12",
        "CALL_INDIRECT_I15_O13",
        "CALL_INDIRECT_I15_O14",
        "CALL_INDIRECT_I15_O15",
        "CALL_INDIRECT_I15_O16",
    ],
    [
        "CALL_INDIRECT_I16_O0",
        "CALL_INDIRECT_I16_O1",
        "CALL_INDIRECT_I16_O2",
        "CALL_INDIRECT_I16_O3",
        "CALL_INDIRECT_I16_O4",
        "CALL_INDIRECT_I16_O5",
        "CALL_INDIRECT_I16_O6",
        "CALL_INDIRECT_I16_O7",
        "CALL_INDIRECT_I16_O8",
        "CALL_INDIRECT_I16_O9",
        "CALL_INDIRECT_I16_O10",
        "CALL_INDIRECT_I16_O11",
        "CALL_INDIRECT_I16_O12",
        "CALL_INDIRECT_I16_O13",
        "CALL_INDIRECT_I16_O14",
        "CALL_INDIRECT_I16_O15",
        "CALL_INDIRECT_I16_O16",
    ],
];

const CALL_REF_ROUTES: [[&str; 17]; 17] = [
    [
        "CALL_REF_I0_O0",
        "CALL_REF_I0_O1",
        "CALL_REF_I0_O2",
        "CALL_REF_I0_O3",
        "CALL_REF_I0_O4",
        "CALL_REF_I0_O5",
        "CALL_REF_I0_O6",
        "CALL_REF_I0_O7",
        "CALL_REF_I0_O8",
        "CALL_REF_I0_O9",
        "CALL_REF_I0_O10",
        "CALL_REF_I0_O11",
        "CALL_REF_I0_O12",
        "CALL_REF_I0_O13",
        "CALL_REF_I0_O14",
        "CALL_REF_I0_O15",
        "CALL_REF_I0_O16",
    ],
    [
        "CALL_REF_I1_O0",
        "CALL_REF_I1_O1",
        "CALL_REF_I1_O2",
        "CALL_REF_I1_O3",
        "CALL_REF_I1_O4",
        "CALL_REF_I1_O5",
        "CALL_REF_I1_O6",
        "CALL_REF_I1_O7",
        "CALL_REF_I1_O8",
        "CALL_REF_I1_O9",
        "CALL_REF_I1_O10",
        "CALL_REF_I1_O11",
        "CALL_REF_I1_O12",
        "CALL_REF_I1_O13",
        "CALL_REF_I1_O14",
        "CALL_REF_I1_O15",
        "CALL_REF_I1_O16",
    ],
    [
        "CALL_REF_I2_O0",
        "CALL_REF_I2_O1",
        "CALL_REF_I2_O2",
        "CALL_REF_I2_O3",
        "CALL_REF_I2_O4",
        "CALL_REF_I2_O5",
        "CALL_REF_I2_O6",
        "CALL_REF_I2_O7",
        "CALL_REF_I2_O8",
        "CALL_REF_I2_O9",
        "CALL_REF_I2_O10",
        "CALL_REF_I2_O11",
        "CALL_REF_I2_O12",
        "CALL_REF_I2_O13",
        "CALL_REF_I2_O14",
        "CALL_REF_I2_O15",
        "CALL_REF_I2_O16",
    ],
    [
        "CALL_REF_I3_O0",
        "CALL_REF_I3_O1",
        "CALL_REF_I3_O2",
        "CALL_REF_I3_O3",
        "CALL_REF_I3_O4",
        "CALL_REF_I3_O5",
        "CALL_REF_I3_O6",
        "CALL_REF_I3_O7",
        "CALL_REF_I3_O8",
        "CALL_REF_I3_O9",
        "CALL_REF_I3_O10",
        "CALL_REF_I3_O11",
        "CALL_REF_I3_O12",
        "CALL_REF_I3_O13",
        "CALL_REF_I3_O14",
        "CALL_REF_I3_O15",
        "CALL_REF_I3_O16",
    ],
    [
        "CALL_REF_I4_O0",
        "CALL_REF_I4_O1",
        "CALL_REF_I4_O2",
        "CALL_REF_I4_O3",
        "CALL_REF_I4_O4",
        "CALL_REF_I4_O5",
        "CALL_REF_I4_O6",
        "CALL_REF_I4_O7",
        "CALL_REF_I4_O8",
        "CALL_REF_I4_O9",
        "CALL_REF_I4_O10",
        "CALL_REF_I4_O11",
        "CALL_REF_I4_O12",
        "CALL_REF_I4_O13",
        "CALL_REF_I4_O14",
        "CALL_REF_I4_O15",
        "CALL_REF_I4_O16",
    ],
    [
        "CALL_REF_I5_O0",
        "CALL_REF_I5_O1",
        "CALL_REF_I5_O2",
        "CALL_REF_I5_O3",
        "CALL_REF_I5_O4",
        "CALL_REF_I5_O5",
        "CALL_REF_I5_O6",
        "CALL_REF_I5_O7",
        "CALL_REF_I5_O8",
        "CALL_REF_I5_O9",
        "CALL_REF_I5_O10",
        "CALL_REF_I5_O11",
        "CALL_REF_I5_O12",
        "CALL_REF_I5_O13",
        "CALL_REF_I5_O14",
        "CALL_REF_I5_O15",
        "CALL_REF_I5_O16",
    ],
    [
        "CALL_REF_I6_O0",
        "CALL_REF_I6_O1",
        "CALL_REF_I6_O2",
        "CALL_REF_I6_O3",
        "CALL_REF_I6_O4",
        "CALL_REF_I6_O5",
        "CALL_REF_I6_O6",
        "CALL_REF_I6_O7",
        "CALL_REF_I6_O8",
        "CALL_REF_I6_O9",
        "CALL_REF_I6_O10",
        "CALL_REF_I6_O11",
        "CALL_REF_I6_O12",
        "CALL_REF_I6_O13",
        "CALL_REF_I6_O14",
        "CALL_REF_I6_O15",
        "CALL_REF_I6_O16",
    ],
    [
        "CALL_REF_I7_O0",
        "CALL_REF_I7_O1",
        "CALL_REF_I7_O2",
        "CALL_REF_I7_O3",
        "CALL_REF_I7_O4",
        "CALL_REF_I7_O5",
        "CALL_REF_I7_O6",
        "CALL_REF_I7_O7",
        "CALL_REF_I7_O8",
        "CALL_REF_I7_O9",
        "CALL_REF_I7_O10",
        "CALL_REF_I7_O11",
        "CALL_REF_I7_O12",
        "CALL_REF_I7_O13",
        "CALL_REF_I7_O14",
        "CALL_REF_I7_O15",
        "CALL_REF_I7_O16",
    ],
    [
        "CALL_REF_I8_O0",
        "CALL_REF_I8_O1",
        "CALL_REF_I8_O2",
        "CALL_REF_I8_O3",
        "CALL_REF_I8_O4",
        "CALL_REF_I8_O5",
        "CALL_REF_I8_O6",
        "CALL_REF_I8_O7",
        "CALL_REF_I8_O8",
        "CALL_REF_I8_O9",
        "CALL_REF_I8_O10",
        "CALL_REF_I8_O11",
        "CALL_REF_I8_O12",
        "CALL_REF_I8_O13",
        "CALL_REF_I8_O14",
        "CALL_REF_I8_O15",
        "CALL_REF_I8_O16",
    ],
    [
        "CALL_REF_I9_O0",
        "CALL_REF_I9_O1",
        "CALL_REF_I9_O2",
        "CALL_REF_I9_O3",
        "CALL_REF_I9_O4",
        "CALL_REF_I9_O5",
        "CALL_REF_I9_O6",
        "CALL_REF_I9_O7",
        "CALL_REF_I9_O8",
        "CALL_REF_I9_O9",
        "CALL_REF_I9_O10",
        "CALL_REF_I9_O11",
        "CALL_REF_I9_O12",
        "CALL_REF_I9_O13",
        "CALL_REF_I9_O14",
        "CALL_REF_I9_O15",
        "CALL_REF_I9_O16",
    ],
    [
        "CALL_REF_I10_O0",
        "CALL_REF_I10_O1",
        "CALL_REF_I10_O2",
        "CALL_REF_I10_O3",
        "CALL_REF_I10_O4",
        "CALL_REF_I10_O5",
        "CALL_REF_I10_O6",
        "CALL_REF_I10_O7",
        "CALL_REF_I10_O8",
        "CALL_REF_I10_O9",
        "CALL_REF_I10_O10",
        "CALL_REF_I10_O11",
        "CALL_REF_I10_O12",
        "CALL_REF_I10_O13",
        "CALL_REF_I10_O14",
        "CALL_REF_I10_O15",
        "CALL_REF_I10_O16",
    ],
    [
        "CALL_REF_I11_O0",
        "CALL_REF_I11_O1",
        "CALL_REF_I11_O2",
        "CALL_REF_I11_O3",
        "CALL_REF_I11_O4",
        "CALL_REF_I11_O5",
        "CALL_REF_I11_O6",
        "CALL_REF_I11_O7",
        "CALL_REF_I11_O8",
        "CALL_REF_I11_O9",
        "CALL_REF_I11_O10",
        "CALL_REF_I11_O11",
        "CALL_REF_I11_O12",
        "CALL_REF_I11_O13",
        "CALL_REF_I11_O14",
        "CALL_REF_I11_O15",
        "CALL_REF_I11_O16",
    ],
    [
        "CALL_REF_I12_O0",
        "CALL_REF_I12_O1",
        "CALL_REF_I12_O2",
        "CALL_REF_I12_O3",
        "CALL_REF_I12_O4",
        "CALL_REF_I12_O5",
        "CALL_REF_I12_O6",
        "CALL_REF_I12_O7",
        "CALL_REF_I12_O8",
        "CALL_REF_I12_O9",
        "CALL_REF_I12_O10",
        "CALL_REF_I12_O11",
        "CALL_REF_I12_O12",
        "CALL_REF_I12_O13",
        "CALL_REF_I12_O14",
        "CALL_REF_I12_O15",
        "CALL_REF_I12_O16",
    ],
    [
        "CALL_REF_I13_O0",
        "CALL_REF_I13_O1",
        "CALL_REF_I13_O2",
        "CALL_REF_I13_O3",
        "CALL_REF_I13_O4",
        "CALL_REF_I13_O5",
        "CALL_REF_I13_O6",
        "CALL_REF_I13_O7",
        "CALL_REF_I13_O8",
        "CALL_REF_I13_O9",
        "CALL_REF_I13_O10",
        "CALL_REF_I13_O11",
        "CALL_REF_I13_O12",
        "CALL_REF_I13_O13",
        "CALL_REF_I13_O14",
        "CALL_REF_I13_O15",
        "CALL_REF_I13_O16",
    ],
    [
        "CALL_REF_I14_O0",
        "CALL_REF_I14_O1",
        "CALL_REF_I14_O2",
        "CALL_REF_I14_O3",
        "CALL_REF_I14_O4",
        "CALL_REF_I14_O5",
        "CALL_REF_I14_O6",
        "CALL_REF_I14_O7",
        "CALL_REF_I14_O8",
        "CALL_REF_I14_O9",
        "CALL_REF_I14_O10",
        "CALL_REF_I14_O11",
        "CALL_REF_I14_O12",
        "CALL_REF_I14_O13",
        "CALL_REF_I14_O14",
        "CALL_REF_I14_O15",
        "CALL_REF_I14_O16",
    ],
    [
        "CALL_REF_I15_O0",
        "CALL_REF_I15_O1",
        "CALL_REF_I15_O2",
        "CALL_REF_I15_O3",
        "CALL_REF_I15_O4",
        "CALL_REF_I15_O5",
        "CALL_REF_I15_O6",
        "CALL_REF_I15_O7",
        "CALL_REF_I15_O8",
        "CALL_REF_I15_O9",
        "CALL_REF_I15_O10",
        "CALL_REF_I15_O11",
        "CALL_REF_I15_O12",
        "CALL_REF_I15_O13",
        "CALL_REF_I15_O14",
        "CALL_REF_I15_O15",
        "CALL_REF_I15_O16",
    ],
    [
        "CALL_REF_I16_O0",
        "CALL_REF_I16_O1",
        "CALL_REF_I16_O2",
        "CALL_REF_I16_O3",
        "CALL_REF_I16_O4",
        "CALL_REF_I16_O5",
        "CALL_REF_I16_O6",
        "CALL_REF_I16_O7",
        "CALL_REF_I16_O8",
        "CALL_REF_I16_O9",
        "CALL_REF_I16_O10",
        "CALL_REF_I16_O11",
        "CALL_REF_I16_O12",
        "CALL_REF_I16_O13",
        "CALL_REF_I16_O14",
        "CALL_REF_I16_O15",
        "CALL_REF_I16_O16",
    ],
];

fn call_mnemonic(
    indirect: bool,
    input_count: usize,
    output_count: usize,
    offset: usize,
) -> Result<WasmMnemonic, WasmDecodeError> {
    if input_count > 16 || output_count > 16 {
        return Err(WasmDecodeError::unsupported(
            offset,
            "call signature exceeds the ASEM route limit of 16 values",
        ));
    }
    let routes = if indirect {
        &INDIRECT_CALL_ROUTES
    } else {
        &DIRECT_CALL_ROUTES
    };
    Ok(WasmMnemonic(routes[input_count][output_count]))
}

fn opaque_mnemonic(
    operator: &str,
    input_count: usize,
    output_count: usize,
    offset: usize,
) -> Result<WasmMnemonic, WasmDecodeError> {
    if input_count > OPAQUE_INPUT_ROUTES.len() {
        return Err(WasmDecodeError::unsupported(
            offset,
            format!(
                "opaque operator input arity {input_count} exceeds the ASEM route limit of {}",
                OPAQUE_INPUT_ROUTES.len()
            ),
        ));
    }
    if output_count > 16 {
        return Err(WasmDecodeError::unsupported(
            offset,
            format!(
                "opaque operator output arity {output_count} exceeds the ASEM route limit of 16"
            ),
        ));
    }
    if operator == "DELEGATE" && input_count == 0 && output_count == 0 {
        return Ok(WasmMnemonic("DELEGATE"));
    }
    if operator == "CALL_REF" {
        if input_count == 0 {
            return Err(WasmDecodeError::invalid(
                offset,
                "call_ref is missing its function reference operand",
            ));
        }
        return Ok(WasmMnemonic(CALL_REF_ROUTES[input_count][output_count]));
    }
    if matches!(operator, "THROW" | "THROW_REF" | "RETHROW" | "SUSPEND") && output_count == 0 {
        return Ok(if input_count == 0 {
            WasmMnemonic("WASM_OPAQUE_EXCEPTION")
        } else {
            WasmMnemonic(OPAQUE_EXCEPTION_INPUT_ROUTES[input_count - 1])
        });
    }
    if matches!(
        operator,
        "RETURN_CALL" | "RETURN_CALL_INDIRECT" | "RETURN_CALL_REF"
    ) && output_count == 0
    {
        return Ok(if input_count == 0 {
            WasmMnemonic("WASM_OPAQUE_RETURN")
        } else {
            WasmMnemonic(OPAQUE_RETURN_INPUT_ROUTES[input_count - 1])
        });
    }
    if input_count != 0 {
        return Ok(WasmMnemonic(
            OPAQUE_INPUT_ROUTES[input_count - 1][output_count],
        ));
    }
    Ok(WasmMnemonic(match output_count {
        0 => "WASM_OPAQUE_0",
        1 => "WASM_OPAQUE_1",
        2 => "WASM_OPAQUE_2",
        3 => "WASM_OPAQUE_3",
        4 => "WASM_OPAQUE_4",
        5 => "WASM_OPAQUE_5",
        6 => "WASM_OPAQUE_6",
        7 => "WASM_OPAQUE_7",
        8 => "WASM_OPAQUE_8",
        9 => "WASM_OPAQUE_9",
        10 => "WASM_OPAQUE_10",
        11 => "WASM_OPAQUE_11",
        12 => "WASM_OPAQUE_12",
        13 => "WASM_OPAQUE_13",
        14 => "WASM_OPAQUE_14",
        15 => "WASM_OPAQUE_15",
        16 => "WASM_OPAQUE_16",
        _ => unreachable!("opaque output arity checked above"),
    }))
}

fn integer_mnemonic(opcode: &WasmOpcode) -> WasmMnemonic {
    WasmMnemonic(match opcode {
        WasmOpcode::I32Eqz => "I32_EQZ",
        WasmOpcode::I64Eqz => "I64_EQZ",
        WasmOpcode::I32Clz => "I32_CLZ",
        WasmOpcode::I32Ctz => "I32_CTZ",
        WasmOpcode::I32Popcnt => "I32_POPCNT",
        WasmOpcode::I64Clz => "I64_CLZ",
        WasmOpcode::I64Ctz => "I64_CTZ",
        WasmOpcode::I64Popcnt => "I64_POPCNT",
        WasmOpcode::I32Add => "I32_ADD",
        WasmOpcode::I32Sub => "I32_SUB",
        WasmOpcode::I32Mul => "I32_MUL",
        WasmOpcode::I32And => "I32_AND",
        WasmOpcode::I32Or => "I32_OR",
        WasmOpcode::I32Xor => "I32_XOR",
        WasmOpcode::I32Shl => "I32_SHL",
        WasmOpcode::I32ShrS => "I32_SHR_S",
        WasmOpcode::I32ShrU => "I32_SHR_U",
        WasmOpcode::I32Rotl => "I32_ROTL",
        WasmOpcode::I32Rotr => "I32_ROTR",
        WasmOpcode::I32DivS => "I32_DIV_S",
        WasmOpcode::I32DivU => "I32_DIV_U",
        WasmOpcode::I32RemS => "I32_REM_S",
        WasmOpcode::I32RemU => "I32_REM_U",
        WasmOpcode::I64Add => "I64_ADD",
        WasmOpcode::I64Sub => "I64_SUB",
        WasmOpcode::I64Mul => "I64_MUL",
        WasmOpcode::I64And => "I64_AND",
        WasmOpcode::I64Or => "I64_OR",
        WasmOpcode::I64Xor => "I64_XOR",
        WasmOpcode::I64Shl => "I64_SHL",
        WasmOpcode::I64ShrS => "I64_SHR_S",
        WasmOpcode::I64ShrU => "I64_SHR_U",
        WasmOpcode::I64Rotl => "I64_ROTL",
        WasmOpcode::I64Rotr => "I64_ROTR",
        WasmOpcode::I64DivS => "I64_DIV_S",
        WasmOpcode::I64DivU => "I64_DIV_U",
        WasmOpcode::I64RemS => "I64_REM_S",
        WasmOpcode::I64RemU => "I64_REM_U",
        WasmOpcode::I32Eq => "I32_EQ",
        WasmOpcode::I32Ne => "I32_NE",
        WasmOpcode::I32LtS => "I32_LT_S",
        WasmOpcode::I32LtU => "I32_LT_U",
        WasmOpcode::I32GtS => "I32_GT_S",
        WasmOpcode::I32GtU => "I32_GT_U",
        WasmOpcode::I32LeS => "I32_LE_S",
        WasmOpcode::I32LeU => "I32_LE_U",
        WasmOpcode::I32GeS => "I32_GE_S",
        WasmOpcode::I32GeU => "I32_GE_U",
        WasmOpcode::I64Eq => "I64_EQ",
        WasmOpcode::I64Ne => "I64_NE",
        WasmOpcode::I64LtS => "I64_LT_S",
        WasmOpcode::I64LtU => "I64_LT_U",
        WasmOpcode::I64GtS => "I64_GT_S",
        WasmOpcode::I64GtU => "I64_GT_U",
        WasmOpcode::I64LeS => "I64_LE_S",
        WasmOpcode::I64LeU => "I64_LE_U",
        WasmOpcode::I64GeS => "I64_GE_S",
        WasmOpcode::I64GeU => "I64_GE_U",
        WasmOpcode::I32Extend8S => "I32_EXTEND8_S",
        WasmOpcode::I32Extend16S => "I32_EXTEND16_S",
        WasmOpcode::I64Extend8S => "I64_EXTEND8_S",
        WasmOpcode::I64Extend16S => "I64_EXTEND16_S",
        WasmOpcode::I64Extend32S => "I64_EXTEND32_S",
        WasmOpcode::I32WrapI64 => "I32_WRAP_I64",
        WasmOpcode::I64ExtendI32S => "I64_EXTEND_I32_S",
        WasmOpcode::I64ExtendI32U => "I64_EXTEND_I32_U",
        WasmOpcode::I32TruncF32S => "I32_TRUNC_F32_S",
        WasmOpcode::I32TruncF32U => "I32_TRUNC_F32_U",
        WasmOpcode::I32TruncF64S => "I32_TRUNC_F64_S",
        WasmOpcode::I32TruncF64U => "I32_TRUNC_F64_U",
        WasmOpcode::I64TruncF32S => "I64_TRUNC_F32_S",
        WasmOpcode::I64TruncF32U => "I64_TRUNC_F32_U",
        WasmOpcode::I64TruncF64S => "I64_TRUNC_F64_S",
        WasmOpcode::I64TruncF64U => "I64_TRUNC_F64_U",
        WasmOpcode::I32TruncSatF32S => "I32_TRUNC_SAT_F32_S",
        WasmOpcode::I32TruncSatF32U => "I32_TRUNC_SAT_F32_U",
        WasmOpcode::I32TruncSatF64S => "I32_TRUNC_SAT_F64_S",
        WasmOpcode::I32TruncSatF64U => "I32_TRUNC_SAT_F64_U",
        WasmOpcode::I64TruncSatF32S => "I64_TRUNC_SAT_F32_S",
        WasmOpcode::I64TruncSatF32U => "I64_TRUNC_SAT_F32_U",
        WasmOpcode::I64TruncSatF64S => "I64_TRUNC_SAT_F64_S",
        WasmOpcode::I64TruncSatF64U => "I64_TRUNC_SAT_F64_U",
        _ => "NOP",
    })
}

fn float_mnemonic(opcode: &WasmOpcode) -> WasmMnemonic {
    WasmMnemonic(match opcode {
        WasmOpcode::F32Eq => "F32_EQ",
        WasmOpcode::F32Ne => "F32_NE",
        WasmOpcode::F32Lt => "F32_LT",
        WasmOpcode::F32Gt => "F32_GT",
        WasmOpcode::F32Le => "F32_LE",
        WasmOpcode::F32Ge => "F32_GE",
        WasmOpcode::F32Add => "F32_ADD",
        WasmOpcode::F32Sub => "F32_SUB",
        WasmOpcode::F32Mul => "F32_MUL",
        WasmOpcode::F32Div => "F32_DIV",
        WasmOpcode::F32Min => "F32_MIN",
        WasmOpcode::F32Max => "F32_MAX",
        WasmOpcode::F32Copysign => "F32_COPYSIGN",
        WasmOpcode::F32Abs => "F32_ABS",
        WasmOpcode::F32Neg => "F32_NEG",
        WasmOpcode::F32Ceil => "F32_CEIL",
        WasmOpcode::F32Floor => "F32_FLOOR",
        WasmOpcode::F32Trunc => "F32_TRUNC",
        WasmOpcode::F32Nearest => "F32_NEAREST",
        WasmOpcode::F32Sqrt => "F32_SQRT",
        WasmOpcode::F64Eq => "F64_EQ",
        WasmOpcode::F64Ne => "F64_NE",
        WasmOpcode::F64Lt => "F64_LT",
        WasmOpcode::F64Gt => "F64_GT",
        WasmOpcode::F64Le => "F64_LE",
        WasmOpcode::F64Ge => "F64_GE",
        WasmOpcode::F64Abs => "F64_ABS",
        WasmOpcode::F64Neg => "F64_NEG",
        WasmOpcode::F64Ceil => "F64_CEIL",
        WasmOpcode::F64Floor => "F64_FLOOR",
        WasmOpcode::F64Trunc => "F64_TRUNC",
        WasmOpcode::F64Nearest => "F64_NEAREST",
        WasmOpcode::F64Sqrt => "F64_SQRT",
        WasmOpcode::F64Add => "F64_ADD",
        WasmOpcode::F64Sub => "F64_SUB",
        WasmOpcode::F64Mul => "F64_MUL",
        WasmOpcode::F64Div => "F64_DIV",
        WasmOpcode::F64Min => "F64_MIN",
        WasmOpcode::F64Max => "F64_MAX",
        WasmOpcode::F64Copysign => "F64_COPYSIGN",
        WasmOpcode::F32ConvertI32S => "F32_CONVERT_I32_S",
        WasmOpcode::F32ConvertI32U => "F32_CONVERT_I32_U",
        WasmOpcode::F32ConvertI64S => "F32_CONVERT_I64_S",
        WasmOpcode::F32ConvertI64U => "F32_CONVERT_I64_U",
        WasmOpcode::F32DemoteF64 => "F32_DEMOTE_F64",
        WasmOpcode::F64ConvertI32S => "F64_CONVERT_I32_S",
        WasmOpcode::F64ConvertI32U => "F64_CONVERT_I32_U",
        WasmOpcode::F64ConvertI64S => "F64_CONVERT_I64_S",
        WasmOpcode::F64ConvertI64U => "F64_CONVERT_I64_U",
        WasmOpcode::F64PromoteF32 => "F64_PROMOTE_F32",
        WasmOpcode::I32ReinterpretF32 => "I32_REINTERPRET_F32",
        WasmOpcode::I64ReinterpretF64 => "I64_REINTERPRET_F64",
        WasmOpcode::F32ReinterpretI32 => "F32_REINTERPRET_I32",
        WasmOpcode::F64ReinterpretI64 => "F64_REINTERPRET_I64",
        _ => "NOP",
    })
}

fn parse_raw_with_types(
    bytes: &[u8],
    block_types: Option<&[WasmTypeDef]>,
    memory_types: Option<&[wasmparser::MemoryType]>,
    code_base: u64,
    opaque_operators: Option<&[WasmOperator]>,
    mut features: WasmFeatures,
) -> Result<Vec<RawInsn>, WasmDecodeError> {
    use wasmparser::Operator;
    // Architectura checks structured control while normalizing the stack. The
    // permissive decoder also admits legacy exception operators in fragments.
    // Without a memory64 declaration, memarg offsets use the u32 binary
    // encoding, including its five-byte limit. fWASM's parsing gate selects
    // that width; the adapter checks each memory in mixed-width modules.
    if !memory_types.is_some_and(|memories| memories.iter().any(|memory| memory.memory64)) {
        features.set(WasmProposal::Memory64, false);
    }
    let mut decoder = fwasm::Decoder::with_features(
        bytes,
        code_base,
        fwasm::DecoderOptions::NO_INVALID_CHECK | fwasm::DecoderOptions::STOP_ON_ERROR,
        features,
    )
    .map_err(WasmDecodeError::from)?;
    let mut raw = Vec::new();
    while decoder.can_decode() {
        let start = decoder.position();
        let instruction = decoder.decode();
        if instruction.is_invalid() {
            return Err(
                if decoder.last_error() == fwasm::DecoderError::NoMoreBytes {
                    WasmDecodeError::truncated(start)
                } else {
                    decoder
                        .last_error_detail()
                        .cloned()
                        .map(|error| WasmDecodeError::invalid(start, error.to_string()))
                        .unwrap_or_else(|| {
                            WasmDecodeError::invalid(start, "invalid wasm instruction")
                        })
                },
            );
        }
        let operator = instruction
            .opcode()
            .expect("valid fWASM instruction has an opcode");
        macro_rules! memarg {
            ($variant:ident, $memarg:expr) => {{
                validate_memarg($memarg, memory_types, start)?;
                WasmOpcode::$variant {
                    align: u32::from($memarg.align),
                    offset: $memarg.offset,
                    memory_index: $memarg.memory,
                }
            }};
        }
        let opcode = match operator {
            Operator::Unreachable => WasmOpcode::Unreachable,
            Operator::Nop => WasmOpcode::Nop,
            Operator::Else => WasmOpcode::Else,
            Operator::End => WasmOpcode::End,
            Operator::Return => WasmOpcode::Return,
            Operator::Drop => WasmOpcode::Drop,
            Operator::Select => WasmOpcode::Select,
            Operator::I32Eqz => WasmOpcode::I32Eqz,
            Operator::I32Eq => WasmOpcode::I32Eq,
            Operator::I32Ne => WasmOpcode::I32Ne,
            Operator::I32LtS => WasmOpcode::I32LtS,
            Operator::I32LtU => WasmOpcode::I32LtU,
            Operator::I32GtS => WasmOpcode::I32GtS,
            Operator::I32GtU => WasmOpcode::I32GtU,
            Operator::I32LeS => WasmOpcode::I32LeS,
            Operator::I32LeU => WasmOpcode::I32LeU,
            Operator::I32GeS => WasmOpcode::I32GeS,
            Operator::I32GeU => WasmOpcode::I32GeU,
            Operator::I64Eqz => WasmOpcode::I64Eqz,
            Operator::I64Eq => WasmOpcode::I64Eq,
            Operator::I64Ne => WasmOpcode::I64Ne,
            Operator::I64LtS => WasmOpcode::I64LtS,
            Operator::I64LtU => WasmOpcode::I64LtU,
            Operator::I64GtS => WasmOpcode::I64GtS,
            Operator::I64GtU => WasmOpcode::I64GtU,
            Operator::I64LeS => WasmOpcode::I64LeS,
            Operator::I64LeU => WasmOpcode::I64LeU,
            Operator::I64GeS => WasmOpcode::I64GeS,
            Operator::I64GeU => WasmOpcode::I64GeU,
            Operator::F32Eq => WasmOpcode::F32Eq,
            Operator::F32Ne => WasmOpcode::F32Ne,
            Operator::F32Lt => WasmOpcode::F32Lt,
            Operator::F32Gt => WasmOpcode::F32Gt,
            Operator::F32Le => WasmOpcode::F32Le,
            Operator::F32Ge => WasmOpcode::F32Ge,
            Operator::F64Eq => WasmOpcode::F64Eq,
            Operator::F64Ne => WasmOpcode::F64Ne,
            Operator::F64Lt => WasmOpcode::F64Lt,
            Operator::F64Gt => WasmOpcode::F64Gt,
            Operator::F64Le => WasmOpcode::F64Le,
            Operator::F64Ge => WasmOpcode::F64Ge,
            Operator::I32Clz => WasmOpcode::I32Clz,
            Operator::I32Ctz => WasmOpcode::I32Ctz,
            Operator::I32Popcnt => WasmOpcode::I32Popcnt,
            Operator::I32Add => WasmOpcode::I32Add,
            Operator::I32Sub => WasmOpcode::I32Sub,
            Operator::I32Mul => WasmOpcode::I32Mul,
            Operator::I32DivS => WasmOpcode::I32DivS,
            Operator::I32DivU => WasmOpcode::I32DivU,
            Operator::I32RemS => WasmOpcode::I32RemS,
            Operator::I32RemU => WasmOpcode::I32RemU,
            Operator::I32And => WasmOpcode::I32And,
            Operator::I32Or => WasmOpcode::I32Or,
            Operator::I32Xor => WasmOpcode::I32Xor,
            Operator::I32Shl => WasmOpcode::I32Shl,
            Operator::I32ShrS => WasmOpcode::I32ShrS,
            Operator::I32ShrU => WasmOpcode::I32ShrU,
            Operator::I32Rotl => WasmOpcode::I32Rotl,
            Operator::I32Rotr => WasmOpcode::I32Rotr,
            Operator::I64Clz => WasmOpcode::I64Clz,
            Operator::I64Ctz => WasmOpcode::I64Ctz,
            Operator::I64Popcnt => WasmOpcode::I64Popcnt,
            Operator::I64Add => WasmOpcode::I64Add,
            Operator::I64Sub => WasmOpcode::I64Sub,
            Operator::I64Mul => WasmOpcode::I64Mul,
            Operator::I64DivS => WasmOpcode::I64DivS,
            Operator::I64DivU => WasmOpcode::I64DivU,
            Operator::I64RemS => WasmOpcode::I64RemS,
            Operator::I64RemU => WasmOpcode::I64RemU,
            Operator::I64And => WasmOpcode::I64And,
            Operator::I64Or => WasmOpcode::I64Or,
            Operator::I64Xor => WasmOpcode::I64Xor,
            Operator::I64Shl => WasmOpcode::I64Shl,
            Operator::I64ShrS => WasmOpcode::I64ShrS,
            Operator::I64ShrU => WasmOpcode::I64ShrU,
            Operator::I64Rotl => WasmOpcode::I64Rotl,
            Operator::I64Rotr => WasmOpcode::I64Rotr,
            Operator::F32Abs => WasmOpcode::F32Abs,
            Operator::F32Neg => WasmOpcode::F32Neg,
            Operator::F32Ceil => WasmOpcode::F32Ceil,
            Operator::F32Floor => WasmOpcode::F32Floor,
            Operator::F32Trunc => WasmOpcode::F32Trunc,
            Operator::F32Nearest => WasmOpcode::F32Nearest,
            Operator::F32Sqrt => WasmOpcode::F32Sqrt,
            Operator::F32Add => WasmOpcode::F32Add,
            Operator::F32Sub => WasmOpcode::F32Sub,
            Operator::F32Mul => WasmOpcode::F32Mul,
            Operator::F32Div => WasmOpcode::F32Div,
            Operator::F32Min => WasmOpcode::F32Min,
            Operator::F32Max => WasmOpcode::F32Max,
            Operator::F32Copysign => WasmOpcode::F32Copysign,
            Operator::F64Abs => WasmOpcode::F64Abs,
            Operator::F64Neg => WasmOpcode::F64Neg,
            Operator::F64Ceil => WasmOpcode::F64Ceil,
            Operator::F64Floor => WasmOpcode::F64Floor,
            Operator::F64Trunc => WasmOpcode::F64Trunc,
            Operator::F64Nearest => WasmOpcode::F64Nearest,
            Operator::F64Sqrt => WasmOpcode::F64Sqrt,
            Operator::F64Add => WasmOpcode::F64Add,
            Operator::F64Sub => WasmOpcode::F64Sub,
            Operator::F64Mul => WasmOpcode::F64Mul,
            Operator::F64Div => WasmOpcode::F64Div,
            Operator::F64Min => WasmOpcode::F64Min,
            Operator::F64Max => WasmOpcode::F64Max,
            Operator::F64Copysign => WasmOpcode::F64Copysign,
            Operator::I32WrapI64 => WasmOpcode::I32WrapI64,
            Operator::I32TruncF32S => WasmOpcode::I32TruncF32S,
            Operator::I32TruncF32U => WasmOpcode::I32TruncF32U,
            Operator::I32TruncF64S => WasmOpcode::I32TruncF64S,
            Operator::I32TruncF64U => WasmOpcode::I32TruncF64U,
            Operator::I64ExtendI32S => WasmOpcode::I64ExtendI32S,
            Operator::I64ExtendI32U => WasmOpcode::I64ExtendI32U,
            Operator::I64TruncF32S => WasmOpcode::I64TruncF32S,
            Operator::I64TruncF32U => WasmOpcode::I64TruncF32U,
            Operator::I64TruncF64S => WasmOpcode::I64TruncF64S,
            Operator::I64TruncF64U => WasmOpcode::I64TruncF64U,
            Operator::F32ConvertI32S => WasmOpcode::F32ConvertI32S,
            Operator::F32ConvertI32U => WasmOpcode::F32ConvertI32U,
            Operator::F32ConvertI64S => WasmOpcode::F32ConvertI64S,
            Operator::F32ConvertI64U => WasmOpcode::F32ConvertI64U,
            Operator::F32DemoteF64 => WasmOpcode::F32DemoteF64,
            Operator::F64ConvertI32S => WasmOpcode::F64ConvertI32S,
            Operator::F64ConvertI32U => WasmOpcode::F64ConvertI32U,
            Operator::F64ConvertI64S => WasmOpcode::F64ConvertI64S,
            Operator::F64ConvertI64U => WasmOpcode::F64ConvertI64U,
            Operator::F64PromoteF32 => WasmOpcode::F64PromoteF32,
            Operator::I32ReinterpretF32 => WasmOpcode::I32ReinterpretF32,
            Operator::I64ReinterpretF64 => WasmOpcode::I64ReinterpretF64,
            Operator::F32ReinterpretI32 => WasmOpcode::F32ReinterpretI32,
            Operator::F64ReinterpretI64 => WasmOpcode::F64ReinterpretI64,
            Operator::I32Extend8S => WasmOpcode::I32Extend8S,
            Operator::I32Extend16S => WasmOpcode::I32Extend16S,
            Operator::I64Extend8S => WasmOpcode::I64Extend8S,
            Operator::I64Extend16S => WasmOpcode::I64Extend16S,
            Operator::I64Extend32S => WasmOpcode::I64Extend32S,
            Operator::RefIsNull => WasmOpcode::RefIsNull,
            Operator::V128Not => WasmOpcode::V128Not,
            Operator::V128And => WasmOpcode::V128And,
            Operator::V128AndNot => WasmOpcode::V128AndNot,
            Operator::V128Or => WasmOpcode::V128Or,
            Operator::V128Xor => WasmOpcode::V128Xor,
            Operator::V128Bitselect => WasmOpcode::V128Bitselect,
            Operator::V128AnyTrue => WasmOpcode::V128AnyTrue,
            Operator::I32TruncSatF32S => WasmOpcode::I32TruncSatF32S,
            Operator::I32TruncSatF32U => WasmOpcode::I32TruncSatF32U,
            Operator::I32TruncSatF64S => WasmOpcode::I32TruncSatF64S,
            Operator::I32TruncSatF64U => WasmOpcode::I32TruncSatF64U,
            Operator::I64TruncSatF32S => WasmOpcode::I64TruncSatF32S,
            Operator::I64TruncSatF32U => WasmOpcode::I64TruncSatF32U,
            Operator::I64TruncSatF64S => WasmOpcode::I64TruncSatF64S,
            Operator::I64TruncSatF64U => WasmOpcode::I64TruncSatF64U,
            Operator::Block { blockty } => {
                block_opcode(0x02, decoded_block_type(*blockty, block_types, start)?)
            }
            Operator::Loop { blockty } => {
                block_opcode(0x03, decoded_block_type(*blockty, block_types, start)?)
            }
            Operator::If { blockty } => {
                block_opcode(0x04, decoded_block_type(*blockty, block_types, start)?)
            }
            Operator::Br { relative_depth } => WasmOpcode::Br(*relative_depth),
            Operator::BrIf { relative_depth } => WasmOpcode::BrIf(*relative_depth),
            Operator::BrTable { targets } => WasmOpcode::BrTable {
                targets: targets
                    .targets()
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|error| WasmDecodeError::invalid(start, error.to_string()))?,
                default: targets.default(),
            },
            Operator::Call { function_index } => WasmOpcode::Call(*function_index),
            Operator::CallIndirect {
                type_index,
                table_index,
            } => WasmOpcode::CallIndirect {
                type_index: *type_index,
                table_index: *table_index,
            },
            Operator::LocalGet { local_index } => WasmOpcode::LocalGet(*local_index),
            Operator::LocalSet { local_index } => WasmOpcode::LocalSet(*local_index),
            Operator::LocalTee { local_index } => WasmOpcode::LocalTee(*local_index),
            Operator::GlobalGet { global_index } => WasmOpcode::GlobalGet(*global_index),
            Operator::GlobalSet { global_index } => WasmOpcode::GlobalSet(*global_index),
            Operator::TableGet { table } => WasmOpcode::TableGet(*table),
            Operator::TableSet { table } => WasmOpcode::TableSet(*table),
            Operator::MemorySize { mem } => WasmOpcode::MemorySize(*mem),
            Operator::MemoryGrow { mem } => WasmOpcode::MemoryGrow(*mem),
            Operator::RefFunc { function_index } => WasmOpcode::RefFunc(*function_index),
            Operator::DataDrop { data_index } => WasmOpcode::DataDrop(*data_index),
            Operator::MemoryFill { mem } => WasmOpcode::MemoryFill(*mem),
            Operator::I32Load { memarg } => memarg!(I32Load, memarg),
            Operator::I64Load { memarg } => memarg!(I64Load, memarg),
            Operator::F32Load { memarg } => memarg!(F32Load, memarg),
            Operator::F64Load { memarg } => memarg!(F64Load, memarg),
            Operator::I32Load8S { memarg } => memarg!(I32Load8S, memarg),
            Operator::I32Load8U { memarg } => memarg!(I32Load8U, memarg),
            Operator::I32Load16S { memarg } => memarg!(I32Load16S, memarg),
            Operator::I32Load16U { memarg } => memarg!(I32Load16U, memarg),
            Operator::I64Load8S { memarg } => memarg!(I64Load8S, memarg),
            Operator::I64Load8U { memarg } => memarg!(I64Load8U, memarg),
            Operator::I64Load16S { memarg } => memarg!(I64Load16S, memarg),
            Operator::I64Load16U { memarg } => memarg!(I64Load16U, memarg),
            Operator::I64Load32S { memarg } => memarg!(I64Load32S, memarg),
            Operator::I64Load32U { memarg } => memarg!(I64Load32U, memarg),
            Operator::I32Store { memarg } => memarg!(I32Store, memarg),
            Operator::I64Store { memarg } => memarg!(I64Store, memarg),
            Operator::F32Store { memarg } => memarg!(F32Store, memarg),
            Operator::F64Store { memarg } => memarg!(F64Store, memarg),
            Operator::I32Store8 { memarg } => memarg!(I32Store8, memarg),
            Operator::I32Store16 { memarg } => memarg!(I32Store16, memarg),
            Operator::I64Store8 { memarg } => memarg!(I64Store8, memarg),
            Operator::I64Store16 { memarg } => memarg!(I64Store16, memarg),
            Operator::I64Store32 { memarg } => memarg!(I64Store32, memarg),
            Operator::V128Load { memarg } => memarg!(V128Load, memarg),
            Operator::V128Store { memarg } => memarg!(V128Store, memarg),
            Operator::I32Const { value } => WasmOpcode::I32Const(*value),
            Operator::I64Const { value } => WasmOpcode::I64Const(*value),
            Operator::F32Const { value } => WasmOpcode::F32Const(value.bits()),
            Operator::F64Const { value } => WasmOpcode::F64Const(value.bits()),
            Operator::V128Const { value } => WasmOpcode::V128Const(*value.bytes()),
            Operator::RefNull { hty } => {
                let reference = wasmparser::RefType::new(true, *hty).ok_or_else(|| {
                    WasmDecodeError::invalid(start, "invalid reference heap type")
                })?;
                WasmOpcode::RefNull(WasmValueType::Reference(reference))
            }
            Operator::MemoryInit { data_index, mem } => WasmOpcode::MemoryInit {
                data_index: *data_index,
                memory_index: *mem,
            },
            Operator::MemoryCopy { dst_mem, src_mem } => WasmOpcode::MemoryCopy {
                dst_memory: *dst_mem,
                src_memory: *src_mem,
            },
            other => opaque_operator(start, code_base, instruction.len(), opaque_operators, other)?,
        };
        raw.push(RawInsn {
            opcode,
            offset: start,
            byte_len: instruction.len(),
        });
    }
    Ok(raw)
}

fn opaque_operator(
    start: usize,
    code_base: u64,
    byte_len: usize,
    opaque_operators: Option<&[WasmOperator]>,
    decoded: &wasmparser::Operator<'_>,
) -> Result<WasmOpcode, WasmDecodeError> {
    let unsupported = || WasmDecodeError::unsupported(start, format!("{decoded:?}"));
    let absolute_offset = usize::try_from(code_base)
        .ok()
        .and_then(|base| base.checked_add(start))
        .ok_or_else(|| {
            WasmDecodeError::invalid(start, "operator offset does not fit host usize")
        })?;
    let operator = opaque_operators
        .and_then(|operators| {
            operators
                .iter()
                .find(|operator| operator.offset == absolute_offset)
        })
        .ok_or_else(unsupported)?;
    if operator.byte_len != byte_len {
        return Err(WasmDecodeError::invalid(
            start,
            "validated operator range differs from fWASM instruction",
        ));
    }
    Ok(WasmOpcode::Opaque {
        operator: operator.mnemonic.as_str().to_owned(),
        stack_inputs: operator.stack_inputs,
        stack_outputs: operator.stack_outputs,
        block_params: operator.block_params.clone(),
        result_types: operator.result_types.clone(),
        delegate_depth: match decoded {
            wasmparser::Operator::Delegate { relative_depth } => Some(*relative_depth),
            _ => None,
        },
    })
}

fn validate_memarg(
    memarg: &wasmparser::MemArg,
    memory_types: Option<&[wasmparser::MemoryType]>,
    start: usize,
) -> Result<(), WasmDecodeError> {
    if let Some(memories) = memory_types {
        let memory = memories.get(memarg.memory as usize).ok_or_else(|| {
            WasmDecodeError::invalid(start, "memarg memory index is out of range")
        })?;
        if memory.memory64 {
            return Ok(());
        }
    }
    if memarg.offset > u64::from(u32::MAX) {
        return Err(WasmDecodeError::invalid(
            start,
            "memory32 offset overflows u32",
        ));
    }
    Ok(())
}

fn decoded_block_type(
    blockty: wasmparser::BlockType,
    block_types: Option<&[WasmTypeDef]>,
    start: usize,
) -> Result<(Vec<WasmValueType>, Vec<WasmValueType>), WasmDecodeError> {
    match blockty {
        wasmparser::BlockType::Empty => Ok((Vec::new(), Vec::new())),
        wasmparser::BlockType::Type(ty) => Ok((Vec::new(), vec![module::parser_value_type(ty)])),
        wasmparser::BlockType::FuncType(index) => {
            let types = block_types.ok_or_else(|| {
                WasmDecodeError::unsupported(
                    start,
                    "type-index block signatures require module type resolution",
                )
            })?;
            block_signature(types, index, start)
        }
    }
}

fn block_opcode(
    opcode: u8,
    (params, results): (Vec<WasmValueType>, Vec<WasmValueType>),
) -> WasmOpcode {
    if !params.is_empty() {
        return match opcode {
            0x02 => WasmOpcode::BlockTyped { params, results },
            0x03 => WasmOpcode::LoopTyped { params, results },
            0x04 => WasmOpcode::IfTyped { params, results },
            _ => unreachable!("invalid block opcode"),
        };
    }
    match opcode {
        0x02 => match results.as_slice() {
            [] => WasmOpcode::Block,
            [value_type] => WasmOpcode::BlockValue(*value_type),
            value_types => WasmOpcode::BlockValues(value_types.to_vec()),
        },
        0x03 => match results.as_slice() {
            [] => WasmOpcode::Loop,
            [value_type] => WasmOpcode::LoopValue(*value_type),
            value_types => WasmOpcode::LoopValues(value_types.to_vec()),
        },
        0x04 => match results.as_slice() {
            [] => WasmOpcode::If,
            [value_type] => WasmOpcode::IfValue(*value_type),
            value_types => WasmOpcode::IfValues(value_types.to_vec()),
        },
        _ => unreachable!("invalid block opcode"),
    }
}

fn block_signature(
    block_types: &[WasmTypeDef],
    index: u32,
    start: usize,
) -> Result<(Vec<WasmValueType>, Vec<WasmValueType>), WasmDecodeError> {
    let Some(WasmTypeDef::Func(signature)) = block_types.get(index as usize) else {
        return Err(WasmDecodeError::invalid(
            start,
            "block type index does not reference a function type",
        ));
    };
    let _ = start;
    Ok((signature.params().to_vec(), signature.results().to_vec()))
}

/// Errors raised while parsing or stack-validating the supported function-body
/// subset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WasmDecodeError {
    Truncated { offset: usize },
    Invalid { offset: usize, detail: String },
    Unsupported { offset: usize, detail: String },
    Module { detail: String },
}

impl WasmDecodeError {
    fn truncated(offset: usize) -> Self {
        Self::Truncated { offset }
    }

    fn invalid(offset: usize, detail: impl Into<String>) -> Self {
        Self::Invalid {
            offset,
            detail: detail.into(),
        }
    }

    fn unsupported(offset: usize, detail: impl Into<String>) -> Self {
        Self::Unsupported {
            offset,
            detail: detail.into(),
        }
    }

    fn module(detail: impl Into<String>) -> Self {
        Self::Module {
            detail: detail.into(),
        }
    }
}

impl From<fwasm::WasmDecodeError> for WasmDecodeError {
    fn from(error: fwasm::WasmDecodeError) -> Self {
        match error {
            fwasm::WasmDecodeError::Invalid { offset, detail } => Self::Invalid { offset, detail },
            fwasm::WasmDecodeError::Unsupported { offset, detail } => {
                Self::Unsupported { offset, detail }
            }
            other => Self::invalid(other.offset(), other.to_string()),
        }
    }
}

impl fmt::Display for WasmDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated { offset } => write!(f, "truncated wasm instruction at byte {offset}"),
            Self::Invalid { offset, detail } => {
                write!(f, "invalid wasm at byte {offset}: {detail}")
            }
            Self::Unsupported { offset, detail } => {
                write!(f, "unsupported wasm at byte {offset}: {detail}")
            }
            Self::Module { detail } => write!(f, "invalid wasm module: {detail}"),
        }
    }
}

impl std::error::Error for WasmDecodeError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::record::ActionRecorder;
    use architectura_core::{BinaryMode, NoState};

    #[test]
    fn decodes_stack_arithmetic_and_memory_operands() {
        // i32.const 7; i32.const 5; i32.add; i32.const 0; i32.store; end
        let function = WasmFunction::decode(
            &[
                0x41, 0x07, 0x41, 0x05, 0x6a, 0x41, 0x00, 0x36, 0x02, 0x00, 0x0b,
            ],
            &[],
            &[],
        )
        .unwrap();
        assert_eq!(function.instructions()[2].mnemonic_id().as_str(), "I32_ADD");
        assert!(matches!(
            function.instructions()[3].opcode(),
            WasmOpcode::I32Const(0)
        ));
        assert!(matches!(
            function.instructions()[4].opcode(),
            WasmOpcode::I32Store { offset: 0, .. }
        ));
        assert!(matches!(
            function.instructions()[4].operands()[0],
            OperandView::Memory(_)
        ));
    }

    #[test]
    fn decodes_memory64_offsets_without_truncation() {
        let memories = [wasmparser::MemoryType {
            memory64: true,
            shared: false,
            initial: 1,
            maximum: None,
            page_size_log2: None,
        }];
        let function = WasmFunction::decode_at_with_context(
            0,
            // i64.const 0; i64.load offset=2^32; drop; end
            &[
                0x42, 0x00, 0x29, 0x00, 0x80, 0x80, 0x80, 0x80, 0x10, 0x1a, 0x0b,
            ],
            WasmDecodeContext {
                locals: &[],
                globals: &[],
                block_types: None,
                table_types: None,
                memory_types: Some(&memories),
                ..Default::default()
            },
        )
        .unwrap();
        let OperandView::Memory(memory) = function.instructions()[1].operands()[1] else {
            panic!("i64.load should retain a memory operand");
        };
        assert_eq!(memory.displacement, 1_i64 << 32);
    }

    #[test]
    fn keeps_multi_memory_memarg_identity_in_the_operand_space() {
        let memories = [
            wasmparser::MemoryType {
                memory64: false,
                shared: false,
                initial: 1,
                maximum: None,
                page_size_log2: None,
            },
            wasmparser::MemoryType {
                memory64: false,
                shared: false,
                initial: 1,
                maximum: None,
                page_size_log2: None,
            },
        ];
        let function = WasmFunction::decode_at_with_context(
            0,
            // i32.const 0; i32.load memory=1; drop; end
            &[0x41, 0x00, 0x28, 0x40, 0x01, 0x00, 0x1a, 0x0b],
            WasmDecodeContext {
                locals: &[],
                globals: &[],
                block_types: None,
                table_types: None,
                memory_types: Some(&memories),
                ..Default::default()
            },
        )
        .unwrap();
        let OperandView::Memory(memory) = function.instructions()[1].operands()[1] else {
            panic!("i32.load should retain a memory operand");
        };
        assert_eq!(memory.space, AddrSpace::Vendor(1));
    }

    #[test]
    fn uses_validator_bulk_memory_operand_types_for_memory64_and_mixed_memories() {
        let memories = [
            wasmparser::MemoryType {
                memory64: true,
                shared: false,
                initial: 1,
                maximum: None,
                page_size_log2: None,
            },
            wasmparser::MemoryType {
                memory64: false,
                shared: false,
                initial: 1,
                maximum: None,
                page_size_log2: None,
            },
        ];

        // memory.init: i64 destination, i32 data offset, i32 length.
        WasmFunction::decode_at_with_context(
            0,
            &[
                0x42, 0x00, 0x41, 0x00, 0x41, 0x01, 0xfc, 0x08, 0x00, 0x00, 0x0b,
            ],
            WasmDecodeContext {
                locals: &[],
                globals: &[],
                block_types: None,
                table_types: None,
                memory_types: Some(&memories[..1]),
                ..Default::default()
            },
        )
        .unwrap();

        // memory.copy: i64 destination, i32 source, i32 length.
        WasmFunction::decode_at_with_context(
            0,
            &[
                0x42, 0x00, 0x41, 0x00, 0x41, 0x01, 0xfc, 0x0a, 0x00, 0x01, 0x0b,
            ],
            WasmDecodeContext {
                locals: &[],
                globals: &[],
                block_types: None,
                table_types: None,
                memory_types: Some(&memories),
                ..Default::default()
            },
        )
        .unwrap();

        // memory.fill: i64 destination, i32 byte value, i64 length.
        WasmFunction::decode_at_with_context(
            0,
            &[0x42, 0x00, 0x41, 0x00, 0x42, 0x01, 0xfc, 0x0b, 0x00, 0x0b],
            WasmDecodeContext {
                locals: &[],
                globals: &[],
                block_types: None,
                table_types: None,
                memory_types: Some(&memories[..1]),
                ..Default::default()
            },
        )
        .unwrap();
    }

    #[test]
    fn preserves_opaque_try_result_types_for_control_validation() {
        let opaque_operators = [WasmOperator {
            mnemonic: WasmOperatorMnemonic::new("TRY_TABLE"),
            offset: 0,
            byte_len: 3,
            raw: vec![0x1f, 0x7f, 0x00],
            stack_inputs: 0,
            stack_outputs: 0,
            block_params: Vec::new(),
            result_types: vec![WasmValueType::I32],
        }];
        let function = WasmFunction::decode_at_with_context(
            0,
            // try_table (result i32); i32.const 1; end; end
            &[0x1f, 0x7f, 0x00, 0x41, 0x01, 0x0b, 0x0b],
            WasmDecodeContext {
                locals: &[],
                globals: &[],
                block_types: None,
                table_types: None,
                memory_types: None,
                function_types: None,
                function_results: Some(&[WasmValueType::I32]),
                opaque_operators: Some(&opaque_operators),
            },
        )
        .unwrap();
        assert_eq!(function.instructions().len(), 4);
    }

    #[test]
    fn rejects_opaque_arities_without_an_asem_route() {
        let opaque_operators = [WasmOperator {
            mnemonic: WasmOperatorMnemonic::new("CUSTOM_WIDE_OPERATOR"),
            offset: 34,
            byte_len: 1,
            raw: vec![0xd3],
            stack_inputs: 17,
            stack_outputs: 0,
            block_params: Vec::new(),
            result_types: Vec::new(),
        }];
        let error = WasmFunction::decode_at_with_context(
            0,
            &[
                0x41, 0x00, 0x41, 0x00, 0x41, 0x00, 0x41, 0x00, 0x41, 0x00, 0x41, 0x00, 0x41, 0x00,
                0x41, 0x00, 0x41, 0x00, 0x41, 0x00, 0x41, 0x00, 0x41, 0x00, 0x41, 0x00, 0x41, 0x00,
                0x41, 0x00, 0x41, 0x00, 0x41, 0x00, 0xd3, 0x0b,
            ],
            WasmDecodeContext {
                locals: &[],
                globals: &[],
                block_types: None,
                table_types: None,
                memory_types: None,
                function_types: None,
                function_results: None,
                opaque_operators: Some(&opaque_operators),
            },
        )
        .unwrap_err();
        assert!(matches!(
            error,
            WasmDecodeError::Unsupported { detail, .. }
                if detail.contains("ASEM route limit")
        ));
    }

    #[test]
    fn normalizes_nine_input_opaque_routes_without_truncation() {
        let opaque_operators = [WasmOperator {
            mnemonic: WasmOperatorMnemonic::new("CUSTOM_NINE_INPUT_OPERATOR"),
            offset: 18,
            byte_len: 1,
            raw: vec![0xd3],
            stack_inputs: 9,
            stack_outputs: 0,
            block_params: Vec::new(),
            result_types: Vec::new(),
        }];
        let function = WasmFunction::decode_at_with_context(
            0,
            &[
                0x41, 0x00, 0x41, 0x00, 0x41, 0x00, 0x41, 0x00, 0x41, 0x00, 0x41, 0x00, 0x41, 0x00,
                0x41, 0x00, 0x41, 0x00, 0xd3, 0x0b,
            ],
            WasmDecodeContext {
                locals: &[],
                globals: &[],
                block_types: None,
                table_types: None,
                memory_types: None,
                function_types: None,
                function_results: None,
                opaque_operators: Some(&opaque_operators),
            },
        )
        .unwrap();
        assert_eq!(
            function.instructions()[9].mnemonic_id().as_str(),
            "WASM_OPAQUE_I9_O0"
        );
        assert_eq!(function.instructions()[9].operands().len(), 9);
    }

    #[test]
    fn resolves_loop_branch_to_absolute_code_address() {
        // loop; br 0; end; end
        let function =
            WasmFunction::decode_at(0x100, &[0x03, 0x40, 0x0c, 0x00, 0x0b, 0x0b], &[], &[])
                .unwrap();
        let branch = &function.instructions()[1];
        assert_eq!(branch.mnemonic_id().as_str(), "BR");
        let OperandView::Immediate(target) = &branch.operands()[0] else {
            panic!("branch target should be an immediate");
        };
        assert_eq!(target.try_u64().unwrap(), 0x102);
    }

    #[test]
    fn rejects_non_empty_blocks_and_if() {
        assert!(WasmFunction::decode(&[0x02, 0x7f, 0x0b], &[], &[]).is_err());
    }

    #[test]
    fn normalizes_empty_if_else_control() {
        let function =
            WasmFunction::decode(&[0x41, 0x01, 0x04, 0x40, 0x05, 0x0b, 0x0b], &[], &[]).unwrap();
        assert_eq!(function.instructions()[1].mnemonic_id().as_str(), "IF");
        assert_eq!(function.instructions()[2].mnemonic_id().as_str(), "ELSE");
    }

    #[test]
    fn normalizes_single_result_blocks_and_if_else() {
        let block = WasmFunction::decode(&[0x02, 0x7f, 0x41, 0x2a, 0x0b, 0x0b], &[], &[]).unwrap();
        assert!(matches!(
            block.instructions()[0].opcode(),
            WasmOpcode::BlockValue(WasmValueType::I32)
        ));

        let conditional = WasmFunction::decode(
            &[
                0x41, 0x01, 0x04, 0x7f, 0x41, 0x2a, 0x05, 0x41, 0x07, 0x0b, 0x0b,
            ],
            &[],
            &[],
        )
        .unwrap();
        assert_eq!(conditional.instructions()[1].mnemonic_id().as_str(), "IF");
        assert_eq!(conditional.instructions()[3].mnemonic_id().as_str(), "ELSE");
    }

    #[test]
    fn normalizes_block_type_parameters() {
        let block_types = [WasmTypeDef::Func(WasmFuncType::new(
            vec![WasmValueType::I32],
            vec![WasmValueType::I32],
        ))];
        let results = [WasmValueType::I32];
        let function = WasmFunction::decode_at_with_context(
            0,
            // i32.const 7; block (type (param i32) (result i32)); end; end
            &[0x41, 0x07, 0x02, 0x00, 0x0b, 0x0b],
            WasmDecodeContext {
                locals: &[],
                globals: &[],
                block_types: Some(&block_types),
                table_types: None,
                memory_types: None,
                function_types: None,
                function_results: Some(&results),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(matches!(
            function.instructions()[1].opcode(),
            WasmOpcode::BlockTyped { params, results }
                if params == &[WasmValueType::I32]
                    && results == &[WasmValueType::I32]
        ));
    }

    #[test]
    fn normalizes_br_table_with_absolute_targets() {
        let function = WasmFunction::decode(
            &[0x02, 0x40, 0x41, 0x00, 0x0e, 0x01, 0x00, 0x00, 0x0b, 0x0b],
            &[],
            &[],
        )
        .unwrap();
        assert_eq!(
            function.instructions()[2].mnemonic_id().as_str(),
            "BR_TABLE"
        );
        assert_eq!(
            function.instructions()[2].flow_control(),
            FlowClass::IndirectBranch
        );
    }

    #[test]
    fn applies_call_signatures_to_the_wasm_value_stack() {
        let signatures = [WasmFuncType::new(
            vec![WasmValueType::I32],
            vec![WasmValueType::I32],
        )];
        let results = [WasmValueType::I32];
        let function = WasmFunction::decode_at_with_context(
            0,
            &[0x41, 0x01, 0x10, 0x00, 0x0b],
            WasmDecodeContext {
                locals: &[],
                globals: &[],
                block_types: None,
                table_types: None,
                memory_types: None,
                function_types: Some(&signatures),
                function_results: Some(&results),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            function.instructions()[1].mnemonic_id().as_str(),
            "CALL_I1_O1"
        );
        assert_eq!(function.instructions()[1].operands().len(), 3);
    }

    #[test]
    fn preserves_function_labels_and_terminal_returns() {
        let function = WasmFunction::decode_at_with_context(
            0,
            // i32.const 7; br 0; end
            &[0x41, 0x07, 0x0c, 0x00, 0x0b],
            WasmDecodeContext {
                locals: &[],
                globals: &[],
                block_types: None,
                table_types: None,
                memory_types: None,
                function_types: None,
                function_results: Some(&[WasmValueType::I32]),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(function.instructions()[1].mnemonic_id().as_str(), "BR_V1");
        let OperandView::Immediate(target) = &function.instructions()[1].operands()[0] else {
            panic!("function-label branch target should be an immediate");
        };
        assert_eq!(target.try_u64().unwrap(), 5);

        let returned = WasmFunction::decode_at_with_context(
            0,
            // i32.const 7; return; end
            &[0x41, 0x07, 0x0f, 0x0b],
            WasmDecodeContext {
                locals: &[],
                globals: &[],
                block_types: None,
                table_types: None,
                memory_types: None,
                function_types: None,
                function_results: Some(&[WasmValueType::I32]),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(returned.instructions().len(), 3);
    }

    #[test]
    fn accepts_polymorphic_stack_use_after_unreachable() {
        let function = WasmFunction::decode_at_with_context(
            0,
            // unreachable; drop; i32.add; end
            &[0x00, 0x1a, 0x6a, 0x0b],
            WasmDecodeContext {
                locals: &[],
                globals: &[],
                block_types: None,
                table_types: None,
                memory_types: None,
                function_types: None,
                function_results: Some(&[WasmValueType::I32]),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(function.instructions().len(), 4);
    }

    #[test]
    fn accepts_polymorphic_memory_and_reference_use_after_unreachable() {
        let function = WasmFunction::decode(
            // unreachable; i32.load; drop; ref.is_null; drop; end
            &[0x00, 0x28, 0x00, 0x00, 0x1a, 0xd1, 0x1a, 0x0b],
            &[],
            &[],
        )
        .unwrap();
        assert_eq!(function.instructions().len(), 6);
    }

    #[test]
    fn accepts_polymorphic_opaque_inputs_after_unreachable() {
        let opaque_operators = [WasmOperator {
            mnemonic: WasmOperatorMnemonic::new("CUSTOM_DEAD_OPERATOR"),
            offset: 1,
            byte_len: 1,
            raw: vec![0xd3],
            stack_inputs: 1,
            stack_outputs: 1,
            block_params: Vec::new(),
            result_types: Vec::new(),
        }];
        let function = WasmFunction::decode_at_with_context(
            0,
            &[0x00, 0xd3, 0x1a, 0x0b],
            WasmDecodeContext {
                locals: &[],
                globals: &[],
                block_types: None,
                table_types: None,
                memory_types: None,
                function_types: None,
                function_results: None,
                opaque_operators: Some(&opaque_operators),
            },
        )
        .unwrap();
        assert_eq!(
            function.instructions()[1].mnemonic_id().as_str(),
            "WASM_OPAQUE_I1_O1"
        );
    }

    #[test]
    fn retains_delegate_depth_as_a_normalized_control_target() {
        let opaque_operators = [
            WasmOperator {
                mnemonic: WasmOperatorMnemonic::new("TRY_TABLE"),
                offset: 0,
                byte_len: 3,
                raw: vec![0x1f, 0x40, 0x00],
                stack_inputs: 0,
                stack_outputs: 0,
                block_params: Vec::new(),
                result_types: Vec::new(),
            },
            WasmOperator {
                mnemonic: WasmOperatorMnemonic::new("DELEGATE"),
                offset: 3,
                byte_len: 2,
                raw: vec![0x18, 0x00],
                stack_inputs: 0,
                stack_outputs: 0,
                block_params: Vec::new(),
                result_types: Vec::new(),
            },
        ];
        let function = WasmFunction::decode_at_with_context(
            0,
            &[0x1f, 0x40, 0x00, 0x18, 0x00, 0x0b, 0x0b],
            WasmDecodeContext {
                locals: &[],
                globals: &[],
                block_types: None,
                table_types: None,
                memory_types: None,
                function_types: None,
                function_results: None,
                opaque_operators: Some(&opaque_operators),
            },
        )
        .unwrap();
        assert_eq!(
            function.instructions()[1].mnemonic_id().as_str(),
            "DELEGATE"
        );
        let OperandView::Immediate(target) = &function.instructions()[1].operands()[0] else {
            panic!("delegate should retain its normalized target");
        };
        assert_eq!(target.try_u64().unwrap(), 6);
    }

    #[test]
    fn preserves_label_values_for_conditional_and_table_branches() {
        let conditional = WasmFunction::decode(
            // block (result i32); i32.const 7; i32.const 0; br_if 0; end; end
            &[0x02, 0x7f, 0x41, 0x07, 0x41, 0x00, 0x0d, 0x00, 0x0b, 0x0b],
            &[],
            &[],
        )
        .unwrap();
        assert_eq!(
            conditional.instructions()[3].mnemonic_id().as_str(),
            "BR_IF_V1"
        );
        assert_eq!(conditional.instructions()[3].operands().len(), 3);

        let table = WasmFunction::decode(
            // block (result i32); i32.const 7; i32.const 0; br_table 0 0; end; end
            &[
                0x02, 0x7f, 0x41, 0x07, 0x41, 0x00, 0x0e, 0x01, 0x00, 0x00, 0x0b, 0x0b,
            ],
            &[],
            &[],
        )
        .unwrap();
        assert_eq!(
            table.instructions()[3].mnemonic_id().as_str(),
            "BR_TABLE_V1"
        );
        assert_eq!(table.instructions()[3].operands().len(), 4);
    }

    #[test]
    fn normalizes_v128_linear_memory_accesses() {
        let function =
            WasmFunction::decode(&[0x41, 0x00, 0xfd, 0x00, 0x00, 0x00, 0x1a, 0x0b], &[], &[])
                .unwrap();
        assert_eq!(
            function.instructions()[1].mnemonic_id().as_str(),
            "V128_LOAD"
        );
    }

    #[test]
    fn retains_consumed_values_and_index_immediates_in_operands() {
        let drop = WasmFunction::decode(&[0x41, 0x07, 0x1a, 0x0b], &[], &[]).unwrap();
        assert_eq!(drop.instructions()[1].operands().len(), 1);

        let table = WasmFunction::decode(&[0x41, 0x00, 0x25, 0x03, 0x1a, 0x0b], &[], &[]).unwrap();
        assert_eq!(table.instructions()[1].operands().len(), 3);

        let memory = WasmFunction::decode(&[0x3f, 0x02, 0x1a, 0x0b], &[], &[]).unwrap();
        assert_eq!(memory.instructions()[0].operands().len(), 2);
    }

    #[test]
    fn normalizes_reference_and_table_stack_operations() {
        let reference = WasmFunction::decode(&[0xd0, 0x70, 0xd1, 0x1a, 0x0b], &[], &[]).unwrap();
        assert_eq!(
            reference.instructions()[0].mnemonic_id().as_str(),
            "REF_NULL"
        );
        assert_eq!(
            reference.instructions()[1].mnemonic_id().as_str(),
            "REF_IS_NULL"
        );

        let table = WasmFunction::decode(&[0x41, 0x00, 0x25, 0x00, 0x1a, 0x0b], &[], &[]).unwrap();
        assert_eq!(table.instructions()[1].mnemonic_id().as_str(), "TABLE_GET");
    }

    #[test]
    fn runs_generated_asem_program_through_generic_lift() {
        let function = WasmFunction::decode(&[0x41, 0x07, 0x0b], &[], &[]).unwrap();
        let mut recorder = ActionRecorder::new();
        let mut state = NoState;
        let mut context = LiftCtx {
            emitter: &mut recorder,
            arch: &WASM_MANIFEST,
            mode: WASM32,
            profile: ModeProfile::flat(32),
            insn_va: 0,
            next_va: 2,
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };
        lift(&mut context, &function.instructions()[0]).unwrap();
        assert!(!recorder.actions().is_empty());
    }

    #[test]
    fn generic_lift_accepts_v128_stack_registers() {
        let function = WasmFunction::decode(
            &[
                0xfd, 0x0c, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0x0b,
            ],
            &[],
            &[],
        )
        .unwrap();
        let mut recorder = ActionRecorder::new();
        let mut state = NoState;
        let mut context = LiftCtx {
            emitter: &mut recorder,
            arch: &WASM_MANIFEST,
            mode: WASM32,
            profile: ModeProfile::flat(32),
            insn_va: 0,
            next_va: 18,
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };
        lift(&mut context, &function.instructions()[0]).unwrap();
        assert!(!recorder.actions().is_empty());
    }

    #[test]
    fn decoder_adapter_returns_precomputed_stack_normalized_instruction() {
        let function = WasmFunction::decode(&[0x41, 0x07, 0x0b], &[], &[]).unwrap();
        let decoder = WasmDecoder::new(function);
        let context = architectura_core::DecodeContext::for_manifest(
            &WASM_MANIFEST,
            WASM32,
            architectura_core::EnabledFeatures::empty(),
            NoDecodeState,
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        let outcome = decoder.decode(&[0x41, 0x07], 0, &context).unwrap();
        assert_eq!(outcome.instruction.mnemonic_id().as_str(), "I32_CONST");
        assert_eq!(outcome.instruction.operand_count(), 2);
    }

    #[test]
    fn a_typed_if_is_a_conditional_branch() {
        // local.get 0; if (result i32); i32.const 1; else; i32.const 2; end; end
        let function = WasmFunction::decode(
            &[
                0x20, 0x00, 0x04, 0x7f, 0x41, 0x01, 0x05, 0x41, 0x02, 0x0b, 0x0b,
            ],
            &[WasmValueType::I32],
            &[],
        )
        .unwrap();
        let typed_if = function
            .instructions()
            .iter()
            .find(|insn| insn.mnemonic_id().as_str() == "IF")
            .expect("typed if decodes");
        assert_eq!(typed_if.flow_control(), FlowClass::ConditionalBranch);
    }
}
