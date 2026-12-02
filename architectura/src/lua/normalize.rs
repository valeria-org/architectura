use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    sync::Arc,
};

use architectura_core::decoder::{
    DecodeOutcome, DecodedInsn, Decoder, FlowClass, InsnView, NoDecodeState,
};
use architectura_core::operand::{DecodedImmediate, MemoryView, OperandView};
use architectura_core::{
    DecodeContext, DecoderFailure, DecoderFailureKind, LimitExceeded, ResourceKind, ResourceLimits,
};
use flua::{Code, Endianness, FlowControl, Instruction, Prototype, Version};

use crate::lua::{
    mode_for_version, LuaModule, FALSE_VALUE, FLOAT_TAG, INTEGER_TAG, LUA_FRAME, TRUE_VALUE,
    VALUE_BITS, VALUE_BYTES,
};

/// fLUA 0.1.0 labels Lua 5.4 arithmetic-K's B field as an immediate. The VM
/// reads R[B]; correct both semantic operands and frame validation here.
pub(crate) fn semantic_operand(raw: &Instruction, index: u32) -> flua::Operand {
    if raw.version() == flua::Version::Lua54
        && index == 1
        && matches!(
            raw.code(),
            Code::Addk
                | Code::Subk
                | Code::Mulk
                | Code::Modk
                | Code::Powk
                | Code::Divk
                | Code::Idivk
                | Code::Bandk
                | Code::Bork
                | Code::Bxork
        )
    {
        flua::Operand::Register(raw.b().unwrap())
    } else {
        raw.operand(index)
    }
}

/// Structural or instruction-stream admission failure. Addresses are absolute
/// chunk offsets for module functions and caller-selected addresses for raw code.
#[derive(Debug)]
pub enum LuaDecodeError {
    Chunk(flua::ChunkError),
    Limit(LimitExceeded),
    Invalid { address: u64, detail: &'static str },
}
impl LuaDecodeError {
    pub(crate) fn invalid(address: u64, detail: &'static str) -> Self {
        Self::Invalid { address, detail }
    }
}
impl fmt::Display for LuaDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Chunk(e) => write!(f, "{e}"),
            Self::Limit(e) => write!(f, "{e}"),
            Self::Invalid { address, detail } => {
                write!(f, "Lua bytecode at {address:#x}: {detail}")
            }
        }
    }
}
impl std::error::Error for LuaDecodeError {}

/// ASEM route, separate from the original version-specific opcode identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LuaRoute {
    Noop,
    Move,
    Constant,
    ConstantJump,
    Not,
    Test,
    Jump,
    JitIsnext,
    Runtime,
    RuntimeJump,
    RuntimeBranch,
    RuntimeReturn,
    NilRange,
    TestCopyGuard,
    MoveContinue,
    RuntimeContinue,
    RuntimeBranchContinue,
    NumericGuard,
    MixedNumericGuard,
    ModNegative,
    ModDivisorNegative,
    ModDivisorPositive,
    ModAdjust,
    ModFinish,
    ModNegative32,
    ModDivisorNegative32,
    ModDivisorPositive32,
    ModAdjust32,
    ModFinish32,
    PowerSquare,
    PowerLibrary,
    PowerSquare32,
    PowerLibrary32,
    CompareGuard,
    EqualityGuard,
    CompareRaw,
    ObjectCompareGuard,
    CompareObject(crate::lua::scalar::CompareOp),
    ArithmeticMethodGuard,
    ArithmeticMethod,
    ArithmeticCoerce,
    NumericToFloat,
    IntegerCoerceGuard,
    IntegerCoerceGuard32,
    CoercedInteger(crate::lua::scalar::ScalarOp),
    CoercedInteger32(crate::lua::scalar::ScalarOp),
    JitBit(crate::lua::scalar::ScalarOp),
    Loop(crate::lua::loops::LoopRoute),
    Object(crate::lua::object::ObjectRoute),
    Frame(crate::lua::calls::CallRoute),
    Integer(crate::lua::scalar::ScalarOp),
    Integer32(crate::lua::scalar::ScalarOp),
    Integral(crate::lua::scalar::ScalarOp),
    Float(crate::lua::scalar::ScalarOp),
    Float32(crate::lua::scalar::ScalarOp),
    Float32ModernPow,
    Mixed(crate::lua::scalar::ScalarOp),
    MixedFloat32(crate::lua::scalar::ScalarOp),
    MixedFloat32ModernPow,
    CompareInteger(crate::lua::scalar::CompareOp),
    CompareFloat(crate::lua::scalar::CompareOp),
    CompareFloat32(crate::lua::scalar::CompareOp),
    CompareMixed(crate::lua::scalar::CompareOp),
    CompareStage(crate::lua::scalar::CompareStage),
}
impl LuaRoute {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Noop => "NOOP",
            Self::Move => "MOVE",
            Self::Constant => "CONSTANT",
            Self::ConstantJump => "CONSTANT_JUMP",
            Self::Not => "NOT",
            Self::Jump => "JUMP",
            Self::JitIsnext => "JIT_ISNEXT",
            Self::Runtime => "RUNTIME",
            Self::Test => "TEST",
            Self::RuntimeJump => "RUNTIME_JUMP",
            Self::RuntimeBranch => "RUNTIME_BRANCH",
            Self::RuntimeReturn => "RUNTIME_RETURN",
            Self::NilRange => "NIL_RANGE",
            Self::TestCopyGuard => "TEST_COPY_GUARD",
            Self::MoveContinue => "MOVE_CONTINUE",
            Self::RuntimeContinue => "RUNTIME_CONTINUE",
            Self::RuntimeBranchContinue => "RUNTIME_BRANCH_CONTINUE",
            Self::NumericGuard => "NUMERIC_GUARD",
            Self::MixedNumericGuard => "MIXED_NUMERIC_GUARD",
            Self::ModNegative => "MOD_NEGATIVE",
            Self::ModDivisorNegative => "MOD_DIVISOR_NEGATIVE",
            Self::ModDivisorPositive => "MOD_DIVISOR_POSITIVE",
            Self::ModAdjust => "MOD_ADJUST",
            Self::ModFinish => "MOD_FINISH",
            Self::ModNegative32 => "MOD32_NEGATIVE",
            Self::ModDivisorNegative32 => "MOD32_DIVISOR_NEGATIVE",
            Self::ModDivisorPositive32 => "MOD32_DIVISOR_POSITIVE",
            Self::ModAdjust32 => "MOD32_ADJUST",
            Self::ModFinish32 => "MOD32_FINISH",
            Self::PowerSquare => "POWER_SQUARE",
            Self::PowerLibrary => "POWER_LIBRARY",
            Self::PowerSquare32 => "POWER_SQUARE32",
            Self::PowerLibrary32 => "POWER_LIBRARY32",
            Self::CompareGuard => "COMPARE_GUARD",
            Self::EqualityGuard => "EQUALITY_GUARD",
            Self::CompareRaw => "RAW_EQ",
            Self::ObjectCompareGuard => "OBJECT_COMPARE_GUARD",
            Self::CompareObject(op) => op.object_route(),
            Self::ArithmeticMethodGuard => "ARITHMETIC_METHOD_GUARD",
            Self::ArithmeticMethod => "ARITHMETIC_METHOD",
            Self::ArithmeticCoerce => "ARITHMETIC_COERCE",
            Self::NumericToFloat => "NUMBER_TO_FLOAT",
            Self::IntegerCoerceGuard => "INTEGER_COERCE_GUARD",
            Self::IntegerCoerceGuard32 => "INTEGER32_COERCE_GUARD",
            Self::CoercedInteger(op) => op.coerced_route(),
            Self::CoercedInteger32(op) => op.coerced32_route(),
            Self::JitBit(op) => op.jit_route(),
            Self::Loop(route) => route.as_str(),
            Self::Object(route) => route.as_str(),
            Self::Frame(route) => route.as_str(),
            Self::Integer(op) => op.integer_route(),
            Self::Integer32(op) => op.integer32_route(),
            Self::Integral(op) => op.integral_route(),
            Self::Float(op) => op.float_route(),
            Self::Float32(op) => match op {
                crate::lua::scalar::ScalarOp::Add => "FLOAT32_ADD",
                crate::lua::scalar::ScalarOp::Sub => "FLOAT32_SUB",
                crate::lua::scalar::ScalarOp::Mul => "FLOAT32_MUL",
                crate::lua::scalar::ScalarOp::Div => "FLOAT32_DIV",
                crate::lua::scalar::ScalarOp::Mod => "FLOAT32_MOD",
                crate::lua::scalar::ScalarOp::FloorDiv => "FLOAT32_FLOOR_DIV",
                crate::lua::scalar::ScalarOp::LegacyMod => "FLOAT32_LEGACY_MOD",
                crate::lua::scalar::ScalarOp::Pow => "FLOAT32_POW",
                crate::lua::scalar::ScalarOp::Neg => "FLOAT32_NEG",
                _ => "FLOAT32_UNSUPPORTED",
            },
            Self::Mixed(op) => op.mixed_route(),
            Self::MixedFloat32(op) => op.mixed32_route(),
            Self::Float32ModernPow => "FLOAT32_MODERN_POW",
            Self::MixedFloat32ModernPow => "MIXED32_MODERN_POW",
            Self::CompareInteger(op) => op.integer_route(),
            Self::CompareFloat(op) => op.float_route(),
            Self::CompareFloat32(op) => match op {
                crate::lua::scalar::CompareOp::Eq => "FLOAT32_EQ",
                crate::lua::scalar::CompareOp::Lt => "FLOAT32_LT",
                crate::lua::scalar::CompareOp::Le => "FLOAT32_LE",
                crate::lua::scalar::CompareOp::Gt => "FLOAT32_GT",
                crate::lua::scalar::CompareOp::Ge => "FLOAT32_GE",
            },
            Self::CompareMixed(op) => op.mixed_route(),
            Self::CompareStage(stage) => stage.as_str(),
        }
    }
}

/// One executable bytecode operation, including any inseparable payload words.
#[derive(Clone, Debug)]
pub struct LuaInsn {
    raw: Instruction,
    payload: Vec<Instruction>,
    route: LuaRoute,
    operands: Vec<OperandView>,
    flow: FlowClass,
    target: Option<u64>,
    synthetic_address: Option<u64>,
}
impl LuaInsn {
    pub const fn opcode(&self) -> Code {
        self.raw.code()
    }
    pub const fn mnemonic_id(&self) -> flua::Mnemonic {
        self.raw.mnemonic()
    }
    pub fn instruction(&self) -> &Instruction {
        &self.raw
    }
    pub fn payload(&self) -> &[Instruction] {
        &self.payload
    }
    pub const fn route(&self) -> LuaRoute {
        self.route
    }
    pub const fn branch_target(&self) -> Option<u64> {
        self.target
    }
    pub fn operands(&self) -> &[OperandView] {
        &self.operands
    }
    pub const fn is_synthetic(&self) -> bool {
        self.synthetic_address.is_some()
    }
    pub const fn origin_address(&self) -> u64 {
        self.raw.ip()
    }
}
impl InsnView for LuaInsn {
    fn operand_count(&self) -> usize {
        self.operands.len()
    }
    fn operand(&self, i: usize) -> OperandView {
        self.operands[i].clone()
    }
    fn operand_width(&self) -> u16 {
        VALUE_BITS
    }
    fn flow_control(&self) -> FlowClass {
        self.flow
    }
    fn byte_len(&self) -> usize {
        if self.is_synthetic() {
            return 4;
        }
        4 * (1 + self.payload.len())
    }
    fn address(&self) -> u64 {
        self.synthetic_address.unwrap_or(self.raw.ip())
    }
    fn next_address(&self) -> u64 {
        self.address() + self.byte_len() as u64
    }
}
impl DecodedInsn for LuaInsn {
    type Mnemonic = flua::Mnemonic;
    fn mnemonic(&self) -> Self::Mnemonic {
        self.raw.mnemonic()
    }
}

/// One normalized activation. Boxed frame slots live in memory so runtime
/// contracts can conservatively invalidate dynamic register ranges and aliases.
#[derive(Clone, Debug)]
pub struct LuaFunction {
    version: Version,
    prototype_index: usize,
    code_base: u64,
    code: Arc<[u8]>,
    instructions: Vec<LuaInsn>,
    by_address: BTreeMap<u64, usize>,
    synthetic_range: std::ops::Range<u64>,
}
impl LuaFunction {
    /// Decode raw instruction words. Lua 5.1 CLOSURE requires child prototype
    /// metadata; use `LuaModule::decode_function` for streams containing it.
    pub fn decode_at(
        version: Version,
        endianness: Endianness,
        code_base: u64,
        bytes: &[u8],
    ) -> Result<Self, LuaDecodeError> {
        Self::decode_at_with_limits(
            version,
            endianness,
            code_base,
            bytes,
            &ResourceLimits::STANDARD,
        )
    }

    /// Decode a LuaJIT interpreter snapshot after reversing in-memory JIT
    /// patches. Each `(trace_id, start_word)` supplies the saved bytecode word
    /// from that trace's start instruction. The returned function contains the
    /// restored interpreter bytes; it does not execute the recorded trace.
    /// This mirrors LuaJIT's bytecode writer before ordinary admission.
    pub fn decode_at_restored(
        version: Version,
        endianness: Endianness,
        code_base: u64,
        bytes: &[u8],
        trace_starts: &[(u16, u32)],
    ) -> Result<Self, LuaDecodeError> {
        Self::decode_at_restored_with_limits(
            version,
            endianness,
            code_base,
            bytes,
            trace_starts,
            &ResourceLimits::STANDARD,
        )
    }

    /// Resource-limited form of [`Self::decode_at_restored`].
    pub fn decode_at_restored_with_limits(
        version: Version,
        endianness: Endianness,
        code_base: u64,
        bytes: &[u8],
        trace_starts: &[(u16, u32)],
        limits: &ResourceLimits,
    ) -> Result<Self, LuaDecodeError> {
        let restored =
            Self::restore_jit_patches(version, endianness, code_base, bytes, trace_starts, limits)?;
        Self::decode_inner(version, endianness, code_base, &restored, 0, None, limits)
    }

    fn restore_jit_patches(
        version: Version,
        endianness: Endianness,
        code_base: u64,
        bytes: &[u8],
        trace_starts: &[(u16, u32)],
        limits: &ResourceLimits,
    ) -> Result<Vec<u8>, LuaDecodeError> {
        if !version.is_luajit() {
            return Err(LuaDecodeError::invalid(
                code_base,
                "JIT patch restoration requires a LuaJIT dialect",
            ));
        }
        limits
            .check(ResourceKind::InputBytes, bytes.len() as u64)
            .map_err(LuaDecodeError::Limit)?;
        limits
            .check(ResourceKind::DecodeRows, trace_starts.len() as u64)
            .map_err(LuaDecodeError::Limit)?;
        if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
            return Err(LuaDecodeError::invalid(
                code_base,
                "code must contain complete instruction words",
            ));
        }
        let mut starts = BTreeMap::new();
        for &(id, word) in trace_starts {
            if id == 0 {
                return Err(LuaDecodeError::invalid(
                    code_base,
                    "zero LuaJIT trace start ID",
                ));
            }
            if starts.insert(id, word).is_some() {
                return Err(LuaDecodeError::invalid(
                    code_base,
                    "duplicate LuaJIT trace start ID",
                ));
            }
        }
        let mut restored = bytes.to_vec();
        let mut used_traces = BTreeSet::new();
        let mut patched_fori = BTreeSet::new();
        let mut patched_forl = BTreeSet::new();
        for (index, chunk) in restored.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let address = code_base.checked_add(index as u64 * 4).ok_or_else(|| {
                LuaDecodeError::invalid(code_base, "code address range overflows")
            })?;
            let word = match endianness {
                Endianness::Little => u32::from_le_bytes(*chunk),
                Endianness::Big => u32::from_be_bytes(*chunk),
            };
            let raw = flua::decode_word(version, word, address);
            if raw.code() == Code::LjJfori {
                patched_fori.insert(index);
            }
            let original = match raw.code() {
                Code::LjIforl => Some(Code::LjForl),
                Code::LjJfori => Some(Code::LjFori),
                Code::LjIiterl => Some(Code::LjIterl),
                Code::LjIloop => Some(Code::LjLoop),
                Code::LjJforl | Code::LjJiterl | Code::LjJloop => {
                    let id = raw.d().unwrap() as u16;
                    if !used_traces.insert(id) {
                        return Err(LuaDecodeError::invalid(
                            address,
                            "LuaJIT trace ID patches multiple start instructions",
                        ));
                    }
                    if raw.code() == Code::LjJforl {
                        patched_forl.insert(index);
                    }
                    let saved = starts.get(&id).copied().ok_or_else(|| {
                        LuaDecodeError::invalid(address, "missing LuaJIT trace start word")
                    })?;
                    let saved_code = flua::decode_word(version, saved, address).code();
                    let supported = match raw.code() {
                        Code::LjJforl => saved_code == Code::LjForl,
                        Code::LjJiterl => saved_code == Code::LjIterl,
                        Code::LjJloop => matches!(
                            saved_code,
                            Code::LjLoop
                                | Code::LjItern
                                | Code::LjRet
                                | Code::LjRet0
                                | Code::LjRet1
                        ),
                        _ => unreachable!(),
                    };
                    if !supported {
                        return Err(LuaDecodeError::invalid(
                            address,
                            "LuaJIT trace start word has the wrong opcode",
                        ));
                    }
                    // FORL, ITERL and LOOP retain A. For ITERN or a fixed
                    // return, LuaJIT constructs JLOOP with snapshot nslots
                    // in A instead of preserving the original operand.
                    if matches!(saved_code, Code::LjForl | Code::LjIterl | Code::LjLoop)
                        && flua::decode_word(version, saved, address).a() != raw.a()
                    {
                        return Err(LuaDecodeError::invalid(
                            address,
                            "LuaJIT trace start word has a different register base",
                        ));
                    }
                    chunk.copy_from_slice(&match endianness {
                        Endianness::Little => saved.to_le_bytes(),
                        Endianness::Big => saved.to_be_bytes(),
                    });
                    None
                }
                _ => None,
            };
            if let Some(original) = original {
                let opcode = u32::from(original.op_code(version).unwrap().opcode);
                let restored_word = (word & !0xff) | opcode;
                chunk.copy_from_slice(&match endianness {
                    Endianness::Little => restored_word.to_le_bytes(),
                    Endianness::Big => restored_word.to_be_bytes(),
                });
            }
        }
        // A FORL root trace patches both the loop step and its FORI. A
        // half-patched loop cannot be a coherent live LuaJIT snapshot.
        for (indices, companion, code) in [
            (&patched_fori, &patched_forl, Code::LjFori),
            (&patched_forl, &patched_fori, Code::LjForl),
        ] {
            for &index in indices {
                let word = match endianness {
                    Endianness::Little => {
                        u32::from_le_bytes(restored[index * 4..index * 4 + 4].try_into().unwrap())
                    }
                    Endianness::Big => {
                        u32::from_be_bytes(restored[index * 4..index * 4 + 4].try_into().unwrap())
                    }
                };
                let raw = flua::decode_word(version, word, code_base + index as u64 * 4);
                debug_assert_eq!(raw.code(), code);
                let paired = raw
                    .branch_displacement()
                    .and_then(|offset| usize::try_from(index as i128 + i128::from(offset)).ok())
                    .is_some_and(|at| companion.contains(&at));
                if !paired {
                    return Err(LuaDecodeError::invalid(
                        raw.ip(),
                        "LuaJIT numeric trace has an unpaired JFORI/JFORL patch",
                    ));
                }
            }
        }
        Ok(restored)
    }

    pub fn decode_at_with_limits(
        version: Version,
        endianness: Endianness,
        code_base: u64,
        bytes: &[u8],
        limits: &ResourceLimits,
    ) -> Result<Self, LuaDecodeError> {
        Self::decode_inner(version, endianness, code_base, bytes, 0, None, limits)
    }

    pub(crate) fn from_prototype(
        module: &LuaModule<'_>,
        index: usize,
        prototype: &Prototype<'_>,
        limits: &ResourceLimits,
    ) -> Result<Self, LuaDecodeError> {
        Self::from_prototype_inner(module, index, prototype, None, limits)
    }

    pub(crate) fn from_prototype_restored(
        module: &LuaModule<'_>,
        index: usize,
        prototype: &Prototype<'_>,
        trace_starts: &[(u16, u32)],
        limits: &ResourceLimits,
    ) -> Result<Self, LuaDecodeError> {
        Self::from_prototype_inner(module, index, prototype, Some(trace_starts), limits)
    }

    fn from_prototype_inner(
        module: &LuaModule<'_>,
        index: usize,
        prototype: &Prototype<'_>,
        trace_starts: Option<&[(u16, u32)]>,
        limits: &ResourceLimits,
    ) -> Result<Self, LuaDecodeError> {
        if prototype.num_params > prototype.max_stack_size {
            return Err(LuaDecodeError::invalid(
                prototype.code_offset() as u64,
                "parameter count exceeds the prototype frame",
            ));
        }
        if prototype.upvalue_count > 255 {
            return Err(LuaDecodeError::invalid(
                prototype.code_offset() as u64,
                "upvalue count exceeds the closure encoding",
            ));
        }
        if let Some(parent_index) = module.parent_index(index) {
            let parent = &module.prototypes()[parent_index];
            for capture in module.captures(index).unwrap() {
                let valid = match capture.source {
                    crate::lua::CaptureSource::Local(i) => i < u32::from(parent.max_stack_size),
                    crate::lua::CaptureSource::Parent(i) => i < parent.upvalue_count,
                };
                if !valid {
                    return Err(LuaDecodeError::invalid(
                        capture.offset as u64,
                        "capture source exceeds its parent frame or upvalues",
                    ));
                }
                if let (Version::Lua54, crate::lua::CaptureSource::Parent(i)) =
                    (module.header().version, capture.source)
                {
                    let inherited = module.captures(parent_index).unwrap()[i as usize];
                    if capture.kind != inherited.kind {
                        return Err(LuaDecodeError::invalid(
                            capture.offset as u64,
                            "inherited capture kind disagrees with its parent",
                        ));
                    }
                }
            }
        }
        let start = prototype.code_offset();
        let bytes = &module.bytes()[start..start + prototype.instructions().len() * 4];
        let restored = trace_starts
            .map(|starts| {
                Self::restore_jit_patches(
                    module.header().version,
                    module.header().endianness,
                    start as u64,
                    bytes,
                    starts,
                    limits,
                )
            })
            .transpose()?;
        let bytes = restored.as_deref().unwrap_or(bytes);
        let function = Self::decode_inner(
            module.header().version,
            module.header().endianness,
            start as u64,
            bytes,
            index,
            Some((module, prototype)),
            limits,
        )?;
        Ok(function)
    }

    fn decode_inner(
        version: Version,
        endianness: Endianness,
        code_base: u64,
        bytes: &[u8],
        prototype_index: usize,
        context: Option<(&LuaModule<'_>, &Prototype<'_>)>,
        limits: &ResourceLimits,
    ) -> Result<Self, LuaDecodeError> {
        limits
            .check(ResourceKind::InputBytes, bytes.len() as u64)
            .map_err(LuaDecodeError::Limit)?;
        limits
            .check(ResourceKind::DecodeRows, (bytes.len() / 4) as u64)
            .map_err(LuaDecodeError::Limit)?;
        if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
            return Err(LuaDecodeError::invalid(
                code_base,
                "code must contain complete instruction words",
            ));
        }
        let code_end = code_base
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| LuaDecodeError::invalid(code_base, "code address range overflows"))?;
        let raw: Vec<_> = flua::Decoder::new(
            version,
            bytes,
            code_base,
            flua::DecoderOptions { endianness },
        )
        .collect();
        let mut instructions = Vec::new();
        let mut by_address = BTreeMap::new();
        let mut index = 0;
        while index < raw.len() {
            let instruction = raw[index];
            if instruction.is_invalid()
                || matches!(
                    instruction.code(),
                    Code::Data | Code::Extraarg | Code::Mmbin | Code::Mmbini | Code::Mmbink
                )
            {
                return Err(LuaDecodeError::invalid(
                    instruction.ip(),
                    "invalid opcode or orphaned payload instruction",
                ));
            }
            let count = payload_count(&instruction, context)?;
            let payload = raw.get(index + 1..index + 1 + count).ok_or_else(|| {
                LuaDecodeError::invalid(instruction.ip(), "missing instruction payload")
            })?;
            validate_payload(&instruction, payload)?;
            crate::lua::verify::instruction(
                &instruction,
                payload,
                context.map(|(m, p)| (m, prototype_index, p)),
            )?;
            let insn = normalize(instruction, payload.to_vec(), prototype_index)?;
            limits
                .check(ResourceKind::InstructionBytes, insn.byte_len() as u64)
                .map_err(LuaDecodeError::Limit)?;
            limits
                .check(
                    ResourceKind::InstructionOperands,
                    insn.operand_count() as u64,
                )
                .map_err(LuaDecodeError::Limit)?;
            if insn.flow == FlowClass::ConditionalBranch
                && instruction.branch_displacement().is_none()
            {
                let required = if version.is_luajit() {
                    Code::LjJmp
                } else {
                    Code::Jmp
                };
                if raw.get(index + 1).map(Instruction::code) != Some(required) {
                    return Err(LuaDecodeError::invalid(
                        instruction.ip(),
                        "conditional skip must be followed by JMP",
                    ));
                }
            }
            by_address.insert(insn.address(), instructions.len());
            instructions.push(insn);
            index += 1 + count;
        }
        for insn in &instructions {
            if let Some(target) = insn.target
                && (target < code_base || target >= code_end || !by_address.contains_key(&target))
            {
                return Err(LuaDecodeError::invalid(
                    insn.address(),
                    "branch targets outside code or an inline payload",
                ));
            }
            if matches!(
                insn.flow,
                FlowClass::Sequential | FlowClass::ConditionalBranch | FlowClass::Call
            ) && !by_address.contains_key(&insn.next_address())
            {
                return Err(LuaDecodeError::invalid(
                    insn.address(),
                    "execution falls off the end of the prototype",
                ));
            }
        }
        crate::lua::verify::structure(
            &instructions,
            context.map(|(module, prototype)| (module, prototype_index, prototype)),
        )?;
        let synthetic_range = crate::lua::scalar::expand(
            &mut instructions,
            &mut by_address,
            context.map(|(m, _)| m),
            prototype_index,
            code_base..code_end,
            limits,
        )?;
        for instruction in &instructions {
            limits
                .check(
                    ResourceKind::InstructionOperands,
                    instruction.operand_count() as u64,
                )
                .map_err(LuaDecodeError::Limit)?;
        }
        Ok(Self {
            version,
            prototype_index,
            code_base,
            code: Arc::from(bytes),
            instructions,
            by_address,
            synthetic_range,
        })
    }

    pub const fn version(&self) -> Version {
        self.version
    }
    pub const fn prototype_index(&self) -> usize {
        self.prototype_index
    }
    pub const fn code_base(&self) -> u64 {
        self.code_base
    }
    pub fn code_len(&self) -> usize {
        self.code.len()
    }
    pub fn bytes(&self) -> &[u8] {
        &self.code
    }
    pub fn instructions(&self) -> &[LuaInsn] {
        &self.instructions
    }
    pub fn instruction_at(&self, address: u64) -> Option<&LuaInsn> {
        self.by_address
            .get(&address)
            .map(|&i| &self.instructions[i])
    }
    pub fn synthetic_range(&self) -> std::ops::Range<u64> {
        self.synthetic_range.clone()
    }
    pub fn modeled_byte_len(&self) -> usize {
        self.code_len() + (self.synthetic_range.end - self.synthetic_range.start) as usize
    }
}

fn arithmetic_payload(code: Code) -> Option<Code> {
    match code {
        Code::Add
        | Code::Sub
        | Code::Mul
        | Code::Mod
        | Code::Pow
        | Code::Div
        | Code::Idiv
        | Code::Band
        | Code::Bor
        | Code::Bxor
        | Code::Shl
        | Code::Shr => Some(Code::Mmbin),
        Code::Addk
        | Code::Subk
        | Code::Mulk
        | Code::Modk
        | Code::Powk
        | Code::Divk
        | Code::Idivk
        | Code::Bandk
        | Code::Bork
        | Code::Bxork => Some(Code::Mmbink),
        Code::Addi | Code::Shri | Code::Shli => Some(Code::Mmbini),
        _ => None,
    }
}
fn payload_count(
    insn: &Instruction,
    context: Option<(&LuaModule<'_>, &Prototype<'_>)>,
) -> Result<usize, LuaDecodeError> {
    if insn.version() == Version::Lua51 && insn.code() == Code::Closure {
        let (module, prototype) = context.ok_or_else(|| {
            LuaDecodeError::invalid(insn.ip(), "Lua 5.1 closure requires prototype metadata")
        })?;
        let child = prototype
            .children()
            .get(insn.bx().unwrap() as usize)
            .and_then(|&i| module.prototypes().get(i))
            .ok_or_else(|| {
                LuaDecodeError::invalid(insn.ip(), "closure child prototype is out of range")
            })?;
        return Ok(child.upvalue_count as usize);
    }
    Ok(usize::from(
        insn.code() == Code::Loadkx
            || (insn.code() == Code::Setlist
                && if insn.version() == Version::Lua54 {
                    insn.k() == Some(true)
                } else {
                    insn.c() == Some(0)
                })
            || (insn.version() == Version::Lua54
                && (insn.code() == Code::Newtable || arithmetic_payload(insn.code()).is_some())),
    ))
}
fn validate_payload(insn: &Instruction, payload: &[Instruction]) -> Result<(), LuaDecodeError> {
    for word in payload {
        let valid = if insn.version() == Version::Lua51 {
            match insn.code() {
                Code::Setlist => word.code() == Code::Data,
                Code::Closure => matches!(word.code(), Code::Move | Code::Getupval),
                _ => false,
            }
        } else if let Some(code) =
            arithmetic_payload(insn.code()).filter(|_| insn.version() == Version::Lua54)
        {
            word.code() == code
        } else {
            word.code() == Code::Extraarg
        };
        if !valid {
            return Err(LuaDecodeError::invalid(
                word.ip(),
                "incorrect inline payload opcode",
            ));
        }
    }
    Ok(())
}

pub(crate) fn immediate(value: u64) -> OperandView {
    OperandView::Immediate(DecodedImmediate::try_from_u64(value, 64).unwrap())
}
pub(crate) fn boxed(value: u128) -> OperandView {
    OperandView::Immediate(DecodedImmediate::try_from_u128(value, VALUE_BITS).unwrap())
}
pub(crate) fn slot(index: u32) -> OperandView {
    OperandView::Memory(MemoryView {
        displacement: i64::from(index) * VALUE_BYTES,
        ..MemoryView::base(LUA_FRAME, VALUE_BITS)
    })
}

fn normalize(
    raw: Instruction,
    payload: Vec<Instruction>,
    prototype: usize,
) -> Result<LuaInsn, LuaDecodeError> {
    let version = raw.version();
    let code = raw.code();
    let mut route = LuaRoute::Runtime;
    let mut flow = FlowClass::Sequential;
    let mut target = None;
    // The contract receives frame identity, dialect, prototype identity,
    // absolute bytecode address, encoded word, and payload word count. It can
    // recover all inline words and constants from the retained chunk/image.
    let mut operands = vec![
        OperandView::Register(LUA_FRAME),
        immediate(u64::from(mode_for_version(version).0)),
        immediate(prototype as u64),
        immediate(raw.ip()),
        immediate(u64::from(raw.word())),
        immediate(payload.len() as u64),
    ];
    let constant = match code {
        Code::Loadfalse | Code::Lfalseskip => Some(FALSE_VALUE),
        Code::Loadtrue => Some(TRUE_VALUE),
        Code::Loadbool => Some(if raw.b() == Some(0) {
            FALSE_VALUE
        } else {
            TRUE_VALUE
        }),
        Code::Loadi => Some(INTEGER_TAG | (raw.sbx().unwrap() as i64 as u64 as u128)),
        Code::Loadf => Some(FLOAT_TAG | u128::from((raw.sbx().unwrap() as f64).to_bits())),
        Code::Loadnil
            if (version == Version::Lua51 && raw.b() == raw.a())
                || (version != Version::Lua51 && raw.b() == Some(0)) =>
        {
            Some(0)
        }
        Code::LjKnil if raw.d() == raw.a() => Some(0),
        Code::LjKpri => match raw.d() {
            Some(0) => Some(0),
            Some(1) => Some(FALSE_VALUE),
            Some(2) => Some(TRUE_VALUE),
            _ => {
                return Err(LuaDecodeError::invalid(
                    raw.ip(),
                    "invalid LuaJIT primitive value",
                ))
            }
        },
        _ => None,
    };
    if matches!(code, Code::Move | Code::LjMov) {
        route = LuaRoute::Move;
        operands = vec![
            slot(raw.a().unwrap()),
            slot(if version.is_luajit() {
                raw.d().unwrap()
            } else {
                raw.b().unwrap()
            }),
        ];
    } else if matches!(code, Code::Not | Code::LjNot) {
        route = LuaRoute::Not;
        operands = vec![
            slot(raw.a().unwrap()),
            slot(if version.is_luajit() {
                raw.d().unwrap()
            } else {
                raw.b().unwrap()
            }),
        ];
    } else if let Some(value) = constant {
        route = LuaRoute::Constant;
        operands = vec![slot(raw.a().unwrap()), boxed(value)];
        if code == Code::Lfalseskip || (code == Code::Loadbool && raw.c() != Some(0)) {
            route = LuaRoute::ConstantJump;
            flow = FlowClass::UnconditionalBranch;
            target = raw.ip().checked_add(8);
            operands.push(immediate(target.ok_or_else(|| {
                LuaDecodeError::invalid(raw.ip(), "skip address overflows")
            })?));
        }
    } else if matches!(code, Code::LjLoop | Code::LjIloop) {
        // The interpreter's LOOP/ILOOP body is a hotcount boundary. With no
        // native trace engine, both continue at the following instruction.
        route = LuaRoute::Noop;
        operands.clear();
    } else if matches!(code, Code::Test | Code::LjIst | Code::LjIsf) {
        let source = if version.is_luajit() {
            raw.d().unwrap()
        } else {
            raw.a().unwrap()
        };
        let expected = if version.is_luajit() {
            matches!(code, Code::LjIst | Code::LjIstc)
        } else if version == Version::Lua54 {
            raw.k().unwrap()
        } else {
            raw.c() != Some(0)
        };
        let address = raw
            .ip()
            .checked_add(8)
            .ok_or_else(|| LuaDecodeError::invalid(raw.ip(), "skip address overflows"))?;
        target = Some(address);
        flow = FlowClass::ConditionalBranch;
        route = LuaRoute::Test;
        operands = vec![
            slot(raw.a().unwrap()),
            slot(source),
            immediate(u64::from(expected)),
            immediate(address),
        ];
    } else {
        // These LuaJIT opcode-table classifications are hints for the codec,
        // not execution semantics: type assertions raise on failure and
        // LOOP's jump field is a hot-loop boundary annotation.
        let control = match code {
            Code::LjIsnext => FlowControl::UnconditionalBranch,
            Code::LjIstype | Code::LjIsnum => FlowControl::Next,
            Code::Forprep if version == Version::Lua54 => FlowControl::ConditionalBranch,
            Code::LjJfori
            | Code::LjJforl
            | Code::LjJiterl
            | Code::LjJloop
            | Code::LjJfuncf
            | Code::LjJfuncv => {
                return Err(LuaDecodeError::invalid(
                    raw.ip(),
                    "patched JIT trace bytecode requires a JIT runtime model",
                ));
            }
            Code::LjFuncf
            | Code::LjIfuncf
            | Code::LjFuncv
            | Code::LjIfuncv
            | Code::LjFuncc
            | Code::LjFunccw => {
                return Err(LuaDecodeError::invalid(
                    raw.ip(),
                    "synthetic LuaJIT function header is not a body instruction",
                ));
            }
            _ => raw.flow_control().unwrap(),
        };
        match control {
            FlowControl::UnconditionalBranch | FlowControl::ConditionalBranch => {
                // Use checked arithmetic; the codec's public branch target
                // helper intentionally wraps, which is inappropriate here.
                let displacement = raw.branch_displacement().unwrap_or(1);
                let address = i128::from(raw.ip()) + 4 + i128::from(displacement) * 4;
                let address = u64::try_from(address)
                    .map_err(|_| LuaDecodeError::invalid(raw.ip(), "branch address overflows"))?;
                target = Some(address);
                operands.push(immediate(address));
                if control == FlowControl::ConditionalBranch {
                    route = LuaRoute::RuntimeBranch;
                    flow = FlowClass::ConditionalBranch;
                } else {
                    route = LuaRoute::RuntimeJump;
                    flow = FlowClass::UnconditionalBranch;
                    if matches!(code, Code::LjJmp | Code::LjIsnext)
                        || (code == Code::Jmp
                            && (version == Version::Lua51
                                || version == Version::Lua54
                                || raw.a() == Some(0)))
                    {
                        route = LuaRoute::Jump;
                        operands = vec![immediate(address)];
                        if code == Code::LjIsnext {
                            let a = raw.a().unwrap();
                            route = LuaRoute::JitIsnext;
                            operands = vec![
                                OperandView::Register(LUA_FRAME),
                                immediate(prototype as u64),
                                immediate(raw.ip()),
                                immediate(address),
                                slot(a - 3),
                                slot(a - 2),
                                slot(a - 1),
                            ];
                        }
                    }
                }
            }
            FlowControl::Return | FlowControl::TailCall => {
                route = LuaRoute::RuntimeReturn;
                // 5.1-5.3 C tail callees return into the next instruction; only
                // Lua callees replace the activation. Admit that continuation.
                flow = if code == Code::Tailcall
                    && matches!(version, Version::Lua51 | Version::Lua52 | Version::Lua53)
                {
                    FlowClass::Call
                } else {
                    FlowClass::Return
                };
            }
            // Calls summarize a complete invocation, including variable input
            // and result ranges. Their normal continuation stays in this CFG.
            FlowControl::Call => flow = FlowClass::Call,
            FlowControl::Next => {}
        }
    }
    Ok(LuaInsn {
        raw,
        payload,
        route,
        operands,
        flow,
        target,
        synthetic_address: None,
    })
}

impl LuaInsn {
    pub(crate) fn set_route(&mut self, route: LuaRoute, operands: Vec<OperandView>) {
        self.route = route;
        self.operands = operands;
    }
    pub(crate) fn set_flow(&mut self, flow: FlowClass) {
        self.flow = flow;
    }
    pub(crate) fn synthesize(
        &self,
        address: u64,
        route: LuaRoute,
        operands: Vec<OperandView>,
    ) -> Self {
        let mut insn = self.clone();
        insn.synthetic_address = Some(address);
        insn.route = route;
        insn.operands = operands;
        insn.flow = FlowClass::UnconditionalBranch;
        insn.target = None;
        insn
    }
}

/// Generic stateless decoder over a predecoded prototype. Inline payload
/// addresses cannot be decoded as executable operations.
#[derive(Clone, Debug)]
pub struct LuaDecoder {
    function: Arc<LuaFunction>,
}
impl LuaDecoder {
    pub fn new(function: LuaFunction) -> Self {
        Self {
            function: Arc::new(function),
        }
    }
    pub fn function(&self) -> &LuaFunction {
        &self.function
    }
}
impl Decoder for LuaDecoder {
    type Insn = LuaInsn;
    type State = NoDecodeState;
    fn decode(
        &self,
        bytes: &[u8],
        address: u64,
        context: &DecodeContext<NoDecodeState>,
    ) -> Result<DecodeOutcome<LuaInsn, NoDecodeState>, DecoderFailure> {
        if context.cpu_mode() != mode_for_version(self.function.version()) {
            return Err(DecoderFailure::new(
                DecoderFailureKind::NoInstruction,
                address,
                bytes.len(),
            )
            .with_detail("decode mode does not match the Lua bytecode dialect"));
        }
        self.function
            .instruction_at(address)
            .cloned()
            .map(DecodeOutcome::unchanged)
            .ok_or_else(|| {
                DecoderFailure::new(DecoderFailureKind::NoInstruction, address, bytes.len())
                    .with_detail("address is not an executable Lua instruction boundary")
            })
    }
}
