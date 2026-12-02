//! One EVM code object, disassembled.
//!
//! [`evm_disassembler`] performs the linear sweep; this module adds what the
//! lifter needs on top of it and the EVM's own rules for the edges of a code
//! object:
//!
//! - the opcode byte as encoded (the library folds every undefined byte into
//!   `INVALID`), and the fork gate: an opcode a fork does not define executes
//!   as an undefined instruction there;
//! - a `PUSHn` cut short by the end of the code reads the missing bytes as
//!   zeros, as every client does, instead of being dropped;
//! - code starting with `0xEF00` is still legacy code whose first
//!   instruction is undefined; the library would switch to its EOF decoder;
//! - the `JUMPDEST` set, which is exactly the `JUMPDEST` bytes the sweep
//!   finds at instruction boundaries (push data is skipped by construction).

use std::collections::BTreeSet;
use std::fmt;

use evm_disassembler::Opcode;

/// The protocol upgrades that introduced opcodes, oldest first.
///
/// An opcode introduced after the selected fork is an undefined instruction
/// under it and lifts as `INVALID`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EvmFork {
    /// The original opcode set.
    Frontier,
    /// `DELEGATECALL` (EIP-7).
    Homestead,
    /// `REVERT`, `RETURNDATASIZE`, `RETURNDATACOPY`, `STATICCALL`.
    Byzantium,
    /// `SHL`, `SHR`, `SAR`, `CREATE2`, `EXTCODEHASH`.
    Constantinople,
    /// `CHAINID`, `SELFBALANCE`.
    Istanbul,
    /// `BASEFEE`.
    London,
    /// `DIFFICULTY` becomes `PREVRANDAO`; no new opcode.
    Paris,
    /// `PUSH0`.
    Shanghai,
    /// `TLOAD`, `TSTORE`, `MCOPY`, `BLOBHASH`, `BLOBBASEFEE`.
    Cancun,
    /// No new opcode.
    Prague,
    /// `CLZ` (EIP-7939).
    #[default]
    Osaka,
}

impl EvmFork {
    /// The fork that introduced `opcode`, for every opcode the legacy
    /// instruction set defines. EOF-only opcodes are never defined here.
    pub fn introducing(opcode: Opcode) -> Option<Self> {
        use Opcode::*;
        Some(match opcode {
            DELEGATECALL => Self::Homestead,
            REVERT | RETURNDATASIZE | RETURNDATACOPY | STATICCALL => Self::Byzantium,
            SHL | SHR | SAR | CREATE2 | EXTCODEHASH => Self::Constantinople,
            CHAINID | SELFBALANCE => Self::Istanbul,
            BASEFEE => Self::London,
            PUSH0 => Self::Shanghai,
            TLOAD | TSTORE | MCOPY | BLOBHASH | BLOBBASEFEE => Self::Cancun,
            CLZ => Self::Osaka,
            DATALOAD | DATALOADN | DATASIZE | DATACOPY | RJUMP | RJUMPI | RJUMPV | CALLF | RETF
            | JUMPF | DUPN | SWAPN | EXCHANGE | EXTCODETYPE | EOFCREATE | TXCREATE
            | RETURNCONTRACT | RETURNDATALOAD | EXTCALL | EXTDELEGATECALL | EXTSTATICCALL | PAY
            | INVALID => return None,
            _ => Self::Frontier,
        })
    }

    /// Whether `opcode` is a defined instruction under this fork.
    pub fn defines(self, opcode: Opcode) -> bool {
        Self::introducing(opcode).is_some_and(|fork| fork <= self)
    }
}

/// One instruction of the sweep.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawOp {
    /// Byte offset of the opcode.
    pub offset: u32,
    /// The opcode, after the fork gate: [`Opcode::INVALID`] for every byte
    /// the fork does not define.
    pub opcode: Opcode,
    /// The opcode byte as encoded.
    pub byte: u8,
    /// A push's immediate, big-endian, zero-padded to its full width when
    /// the code ends inside it. Empty for every other instruction.
    pub immediate: Vec<u8>,
    /// Bytes this instruction occupies in the code (fewer than
    /// `1 + immediate.len()` only for a truncated push).
    pub len: u32,
}

impl RawOp {
    /// Operand transport of the fork-gated opcode, without resolving jumps
    /// or building a CFG. A transport contract is not a reachability proof.
    pub fn stack_effect(&self) -> architectura_core::OperandStackEffect {
        crate::evm::normalize::route_of(self).stack_effect()
    }

    /// Minimum entry height in words, including the encoded depth of DUPn
    /// or SWAPn. A sufficient height does not rule out overflow or other faults.
    pub fn required_stack_height(&self) -> u8 {
        crate::evm::normalize::route_of(self).required_depth(self.byte)
    }

    /// The offset just past this instruction's bytes in the code.
    pub const fn end(&self) -> u32 {
        self.offset + self.len
    }

    /// Whether the code ended inside this push's immediate.
    pub fn is_truncated(&self) -> bool {
        (self.len as usize) < 1 + self.immediate.len()
    }
}

/// Why a code object could not be admitted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EvmCodeError {
    /// The code is empty. Executing it is a `STOP`, but there is nothing to
    /// lift.
    Empty,
    /// The code is longer than any EVM code object can be. Initcode is
    /// capped at 49152 bytes (EIP-3860) and deployed code at 24576; this
    /// crate admits up to 16 MiB so that test and fork-local code lifts too.
    TooLong {
        /// The length given.
        len: usize,
    },
    /// The disassembler's sweep disagrees with the byte stream at this
    /// offset. This indicates a disassembler defect, not bad input.
    Sweep {
        /// Where the disagreement is.
        offset: u32,
    },
}

impl fmt::Display for EvmCodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(f, "the code is empty"),
            Self::TooLong { len } => {
                write!(
                    f,
                    "code of {len} bytes exceeds the {MAX_CODE_LEN}-byte limit"
                )
            }
            Self::Sweep { offset } => write!(
                f,
                "0x{offset:04x}: the disassembler's sweep disagrees with the code bytes"
            ),
        }
    }
}

impl std::error::Error for EvmCodeError {}

/// The longest code object admitted.
pub const MAX_CODE_LEN: usize = 16 << 20;

/// A disassembled code object.
#[derive(Clone, Debug)]
pub struct EvmCode {
    bytes: Vec<u8>,
    ops: Vec<RawOp>,
    jumpdests: BTreeSet<u32>,
    fork: EvmFork,
}

impl EvmCode {
    /// Disassembles `bytes` (runtime code or initcode) under `fork`.
    pub fn parse(bytes: &[u8], fork: EvmFork) -> Result<Self, EvmCodeError> {
        if bytes.is_empty() {
            return Err(EvmCodeError::Empty);
        }
        if bytes.len() > MAX_CODE_LEN {
            return Err(EvmCodeError::TooLong { len: bytes.len() });
        }
        // Pad with 32 zero bytes: a push cut short by the end of the code
        // then decodes with its missing bytes as zeros, which is what
        // execution reads, and the library never meets a short read (on
        // which it would print to stdout and drop the push).
        let mut padded = Vec::with_capacity(bytes.len() + 32);
        padded.extend_from_slice(bytes);
        padded.resize(bytes.len() + 32, 0);
        // A leading `0xEF00` would switch the library to its EOF decoder.
        // As legacy code, `0xEF` is a one-byte undefined instruction, and so
        // is `0xFE`: substituting it changes no instruction boundary.
        if padded[0] == 0xef {
            padded[0] = 0xfe;
        }
        let swept = evm_disassembler::disassemble_bytes(padded)
            .map_err(|_| EvmCodeError::Sweep { offset: 0 })?;

        let code_len = bytes.len() as u32;
        let mut ops = Vec::with_capacity(swept.len());
        let mut expected = 0_u32;
        for op in swept {
            if op.offset >= code_len {
                break;
            }
            if op.offset != expected {
                return Err(EvmCodeError::Sweep { offset: op.offset });
            }
            let byte = bytes[op.offset as usize];
            let opcode = if fork.defines(op.opcode) {
                op.opcode
            } else {
                Opcode::INVALID
            };
            // The only fork-gated push is PUSH0, which has no immediate, so
            // the gate never changes an instruction's length.
            let full = 1 + op.input.len() as u32;
            let len = full.min(code_len - op.offset);
            expected = op.offset + full;
            ops.push(RawOp {
                offset: op.offset,
                opcode,
                byte,
                immediate: op.input,
                len,
            });
        }
        if ops
            .last()
            .is_none_or(|op| op.offset + (1 + op.immediate.len() as u32) < code_len)
        {
            return Err(EvmCodeError::Sweep { offset: expected });
        }
        let jumpdests = ops
            .iter()
            .filter(|op| op.opcode == Opcode::JUMPDEST)
            .map(|op| op.offset)
            .collect();
        Ok(Self {
            bytes: bytes.to_vec(),
            ops,
            jumpdests,
            fork,
        })
    }

    /// Hex-decodes `text` (an optional `0x` prefix and surrounding
    /// whitespace are accepted) and disassembles it.
    pub fn parse_hex(text: &str, fork: EvmFork) -> Result<Self, EvmHexError> {
        let text = text.trim();
        let text = text
            .strip_prefix("0x")
            .or_else(|| text.strip_prefix("0X"))
            .unwrap_or(text);
        if !text.len().is_multiple_of(2) {
            return Err(EvmHexError::OddLength);
        }
        let mut bytes = Vec::with_capacity(text.len() / 2);
        for (index, pair) in text.as_bytes().chunks(2).enumerate() {
            let digit = |c: u8| (c as char).to_digit(16);
            match (digit(pair[0]), digit(pair[1])) {
                (Some(hi), Some(lo)) => bytes.push((hi * 16 + lo) as u8),
                _ => return Err(EvmHexError::NotHex { index: index * 2 }),
            }
        }
        Self::parse(&bytes, fork).map_err(EvmHexError::Code)
    }

    /// The code bytes.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// The code length in bytes (`CODESIZE`).
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Always false: empty code is rejected.
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// Every instruction of the sweep, in code order.
    pub fn ops(&self) -> &[RawOp] {
        &self.ops
    }

    /// The index into [`Self::ops`] of the instruction starting at `offset`.
    pub fn op_index_at(&self, offset: u32) -> Option<usize> {
        self.ops.binary_search_by_key(&offset, |op| op.offset).ok()
    }

    /// The instruction starting at `offset`.
    pub fn op_at(&self, offset: u32) -> Option<&RawOp> {
        self.op_index_at(offset).map(|index| &self.ops[index])
    }

    /// The valid jump destinations.
    pub fn jumpdests(&self) -> &BTreeSet<u32> {
        &self.jumpdests
    }

    /// The fork the code was decoded under.
    pub const fn fork(&self) -> EvmFork {
        self.fork
    }
}

/// Why hex text could not be admitted as code.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EvmHexError {
    /// An odd number of hex digits.
    OddLength,
    /// A character that is not a hex digit, at this index after the prefix.
    NotHex {
        /// The character index.
        index: usize,
    },
    /// The bytes are not admissible code.
    Code(EvmCodeError),
}

impl fmt::Display for EvmHexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OddLength => write!(f, "odd number of hex digits"),
            Self::NotHex { index } => write!(f, "non-hex character at index {index}"),
            Self::Code(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for EvmHexError {}
