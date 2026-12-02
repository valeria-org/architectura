use std::fmt;

use architectura_core::{
    DecodedImmediate, DecodedInsn, FlowClass, InsnView, MemoryView, OperandView, RegisterDesc,
};

use crate::python::{PY_LOCALS, PY_SP};

/// Static stack facts at entry (bottom first). NULL is the CALL sentinel,
/// never Python's `None`. Unknown slots outside the consumed window are fine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StackSlot {
    Object,
    Null,
    Unknown,
}

/// Positive evidence that PRECALL already ran, no keywords are pending, and
/// this invocation takes the untraced generic PyObject_Vectorcall branch, not
/// ceval's frame-inlining path. Do not construct from CALL's bytes alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreparedVectorcall {
    pub precall_argc: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct FrameContext<'a> {
    pub localsplus_count: u32,
    pub stack_capacity: u32,
    pub stack: &'a [StackSlot],
    pub call: Option<PreparedVectorcall>,
    /// Address assigned by the consumer to ceval's `error:` continuation
    /// (before unwinding, not the Python exception-table handler).
    pub error_target: u64,
}

/// Order of the first half of CPython 3.11.9's `_nb_ops` table. The second
/// half has the same order but uses in-place protocols.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum NumberOp {
    Add,
    And,
    FloorDivide,
    LeftShift,
    MatrixMultiply,
    Multiply,
    Remainder,
    Or,
    Power,
    RightShift,
    Subtract,
    TrueDivide,
    Xor,
}

const OPS: [NumberOp; 13] = {
    use NumberOp::*;
    [
        Add,
        And,
        FloorDivide,
        LeftShift,
        MatrixMultiply,
        Multiply,
        Remainder,
        Or,
        Power,
        RightShift,
        Subtract,
        TrueDivide,
        Xor,
    ]
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Handler {
    LoadFast { index: u32 },
    BinaryOp { operation: NumberOp, in_place: bool },
    Call { argc: u32, implicit_self: bool },
}

impl Handler {
    pub const fn route(self) -> &'static str {
        match self {
            Self::LoadFast { .. } => "LOAD_FAST",
            Self::BinaryOp { .. } => "BINARY_OP",
            Self::Call { .. } => "CALL",
        }
    }

    fn argument(self) -> u32 {
        match self {
            Self::LoadFast { index } => index,
            Self::BinaryOp {
                operation,
                in_place,
            } => operation as u32 + u32::from(in_place) * 13,
            Self::Call {
                argc,
                implicit_self,
            } => argc + u32::from(implicit_self),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeError {
    Unaligned,
    Truncated,
    ArgumentOverflow,
    UnsupportedOpcode(u8),
    NonBaselineCache,
    InvalidFrame,
    BadLocal(u32),
    BadBinarySelector(u32),
    StackShape,
    CallContext,
    AddressOverflow,
    InvalidContinuation,
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CPython 3.11.9 wordcode: {self:?}")
    }
}
impl std::error::Error for DecodeError {}

#[derive(Clone, Debug)]
pub struct PythonInsn {
    handler: Handler,
    address: u64,
    opcode_address: u64,
    byte_len: u8,
    error_target: u64,
}

impl PythonInsn {
    pub const fn handler(&self) -> Handler {
        self.handler
    }
    /// Address of the final opcode word (not its first EXTENDED_ARG).
    pub const fn opcode_address(&self) -> u64 {
        self.opcode_address
    }
    pub const fn error_target(&self) -> u64 {
        self.error_target
    }
}

/// Normalize one instruction at a known prefix-start boundary in a v3.11.9
/// code object's baseline `co_code`. Reads only this instruction, including
/// prefixes and the required zero CACHE words. This is not a .pyc reader or a
/// quickened-code decoder; version, boundary and frame evidence are inputs.
pub fn decode_3119(
    bytes: &[u8],
    address: u64,
    frame: FrameContext<'_>,
) -> Result<PythonInsn, DecodeError> {
    if !address.is_multiple_of(2) {
        return Err(DecodeError::Unaligned);
    }
    if frame.localsplus_count > i32::MAX as u32
        || frame.stack_capacity > i32::MAX as u32
        || frame.stack.len() > frame.stack_capacity as usize
    {
        return Err(DecodeError::InvalidFrame);
    }

    let mut at = 0;
    let mut arg = 0u32;
    let opcode = loop {
        let pair = bytes.get(at..at + 2).ok_or(DecodeError::Truncated)?;
        arg = (arg << 8) | u32::from(pair[1]);
        if pair[0] != 144 {
            break pair[0];
        } // EXTENDED_ARG
        if at == 6 {
            return Err(DecodeError::ArgumentOverflow);
        }
        at += 2;
    };
    if arg > i32::MAX as u32 {
        return Err(DecodeError::ArgumentOverflow);
    }
    let caches = match opcode {
        124 => 0, // LOAD_FAST
        122 => 1, // BINARY_OP
        171 => 4, // CALL
        _ => return Err(DecodeError::UnsupportedOpcode(opcode)),
    };
    let end = at + 2 + 2 * caches;
    let cache_bytes = bytes.get(at + 2..end).ok_or(DecodeError::Truncated)?;
    if cache_bytes.iter().any(|&b| b != 0) {
        return Err(DecodeError::NonBaselineCache);
    }
    let next = address
        .checked_add(end as u64)
        .ok_or(DecodeError::AddressOverflow)?;
    if (address..=next).contains(&frame.error_target) {
        return Err(DecodeError::InvalidContinuation);
    }
    if opcode != 171 && frame.call.is_some() {
        return Err(DecodeError::CallContext);
    }
    let handler = match opcode {
        124 => {
            if arg >= frame.localsplus_count {
                return Err(DecodeError::BadLocal(arg));
            }
            if frame.stack.len() == frame.stack_capacity as usize {
                return Err(DecodeError::StackShape);
            }
            Handler::LoadFast { index: arg }
        }
        122 => {
            if arg >= 26 {
                return Err(DecodeError::BadBinarySelector(arg));
            }
            if !frame
                .stack
                .ends_with(&[StackSlot::Object, StackSlot::Object])
            {
                return Err(DecodeError::StackShape);
            }
            Handler::BinaryOp {
                operation: OPS[(arg % 13) as usize],
                in_place: arg >= 13,
            }
        }
        171 => {
            if frame.call != Some(PreparedVectorcall { precall_argc: arg }) {
                return Err(DecodeError::CallContext);
            }
            let start = frame
                .stack
                .len()
                .checked_sub(arg as usize + 2)
                .ok_or(DecodeError::StackShape)?;
            let window = &frame.stack[start..];
            let implicit_self = match window[0] {
                StackSlot::Object => true,
                StackSlot::Null => false,
                StackSlot::Unknown => return Err(DecodeError::StackShape),
            };
            if window[1..].iter().any(|&s| s != StackSlot::Object) {
                return Err(DecodeError::StackShape);
            }
            Handler::Call {
                argc: arg,
                implicit_self,
            }
        }
        _ => unreachable!(),
    };
    Ok(PythonInsn {
        handler,
        address,
        opcode_address: address + at as u64,
        byte_len: end as u8,
        error_target: frame.error_target,
    })
}

fn immediate(value: u64) -> OperandView {
    OperandView::Immediate(DecodedImmediate::try_from_u64(value, 64).expect("64-bit immediate"))
}

fn cell(base: RegisterDesc, slots: i64) -> OperandView {
    OperandView::Memory(MemoryView {
        displacement: slots * 8,
        ..MemoryView::base(base, 64)
    })
}

impl InsnView for PythonInsn {
    fn operand_count(&self) -> usize {
        match self.handler {
            Handler::LoadFast { .. } => 4,
            Handler::BinaryOp { .. } => 3,
            Handler::Call { .. } => 6,
        }
    }
    fn operand(&self, i: usize) -> OperandView {
        match (i, self.handler) {
            (0, _) => immediate(self.error_target),
            (1, _) => immediate(self.opcode_address),
            (2, handler) => immediate(handler.argument().into()),
            (3, Handler::LoadFast { index }) => cell(PY_LOCALS, i64::from(index)),
            (3, call @ Handler::Call { .. }) => cell(PY_SP, -1 - i64::from(call.argument())),
            (4, call @ Handler::Call { .. }) => cell(PY_SP, -i64::from(call.argument())),
            (5, Handler::Call { argc, .. }) => cell(PY_SP, -2 - i64::from(argc)),
            _ => panic!("operand {i} outside {}", self.handler.route()),
        }
    }
    fn operand_width(&self) -> u16 {
        64
    }
    fn flow_control(&self) -> FlowClass {
        FlowClass::ConditionalBranch
    }
    fn byte_len(&self) -> usize {
        usize::from(self.byte_len)
    }
    fn address(&self) -> u64 {
        self.address
    }
    fn next_address(&self) -> u64 {
        self.address + u64::from(self.byte_len)
    }
}

impl DecodedInsn for PythonInsn {
    type Mnemonic = &'static str;
    fn mnemonic(&self) -> Self::Mnemonic {
        self.handler.route()
    }
}
