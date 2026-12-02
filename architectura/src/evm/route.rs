//! The ASEM route vocabulary: which generated program lifts an instruction,
//! and the operand layout that program expects.
//!
//! Every stack operand is a 256-bit word of the stack space addressed off
//! `EVM_SP`, which counts the words on the stack: the word `EVM_SP - k` is
//! the memory operand `[EVM_SP * 32 - 32 * k]`. Operands come in one order
//! for every route:
//!
//! 1. the cells an instruction pops, top first: operand `i` is the word at
//!    `EVM_SP - 1 - i`;
//! 2. for an instruction that pushes, the result cell, `EVM_SP - pops`: the
//!    cell the result lands in once the inputs are gone;
//! 3. decoder-supplied immediates.
//!
//! Each program checks the stack bounds itself (`EVM_STACK_UNDERFLOW`,
//! `EVM_STACK_OVERFLOW`) before it reads a cell, and moves `EVM_SP` last.
//!
//! The exceptions to (1)–(3) are documented on their variants: `DUP` and
//! `SWAP` name the two cells they touch, and the jump routes take their
//! resolved target table as immediates.

use crate::evm::{external_generated as external, generated as core, scalar_generated as scalar};
use architectura_core::OperandStackEffect;
use std::fmt;

/// The most jump targets one route instruction dispatches over. A larger
/// target set becomes a chain of [`Route::JumpMore`] steps.
pub const MAX_JUMP_CASES: u8 = 64;

macro_rules! ops {
    ($($(#[$doc:meta])* $name:ident : $unit:ident;)*) => {
        /// A route whose shape is fixed by its opcode.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        #[allow(non_camel_case_types, clippy::upper_case_acronyms)]
        pub enum Op {
            $($(#[$doc])* $name,)*
        }

        impl Op {
            /// Every fixed-shape route.
            pub const ALL: &'static [Op] = &[$(Op::$name,)*];

            /// The route name, as the ASEM `program` line spells it.
            pub const fn name(self) -> &'static str {
                match self {
                    $(Op::$name => stringify!($name),)*
                }
            }

            const fn stack_effect(self) -> OperandStackEffect {
                match self {
                    $(Op::$name => $unit::stack_effects::$name,)*
                }
            }

            /// Words popped.
            pub const fn pops(self) -> u8 {
                self.stack_effect().pops()
            }

            /// Words pushed (zero or one).
            pub const fn pushes(self) -> u8 {
                self.stack_effect().pushes()
            }
        }
    };
}

ops! {
    // Arithmetic, comparison, and bitwise operations.
    ADD: scalar;
    MUL: scalar;
    SUB: scalar;
    DIV: scalar;
    SDIV: scalar;
    MOD: scalar;
    SMOD: scalar;
    ADDMOD: scalar;
    MULMOD: scalar;
    EXP: scalar;
    SIGNEXTEND: scalar;
    LT: scalar;
    GT: scalar;
    SLT: scalar;
    SGT: scalar;
    EQ: scalar;
    ISZERO: scalar;
    AND: scalar;
    OR: scalar;
    XOR: scalar;
    NOT: scalar;
    BYTE: scalar;
    SHL: scalar;
    SHR: scalar;
    SAR: scalar;
    CLZ: scalar;
    POP: scalar;
    // Memory.
    MLOAD: core;
    MSTORE: core;
    MSTORE8: core;
    // Message and block context held in registers.
    ADDRESS: core;
    ORIGIN: core;
    CALLER: core;
    CALLVALUE: core;
    CALLDATASIZE: core;
    GASPRICE: core;
    COINBASE: core;
    TIMESTAMP: core;
    NUMBER: core;
    PREVRANDAO: core;
    GASLIMIT: core;
    CHAINID: core;
    BASEFEE: core;
    BLOBBASEFEE: core;
    RETURNDATASIZE: core;
    MSIZE: core;
    // World state and the environment, as opaque intrinsics.
    BALANCE: external;
    EXTCODESIZE: external;
    EXTCODEHASH: external;
    BLOCKHASH: external;
    BLOBHASH: external;
    SELFBALANCE: external;
    GAS: external;
    CALLDATALOAD: external;
    CALLDATACOPY: external;
    CODECOPY: external;
    EXTCODECOPY: external;
    RETURNDATACOPY: external;
    MCOPY: external;
    KECCAK256: external;
    SLOAD: external;
    SSTORE: external;
    TLOAD: external;
    TSTORE: external;
    LOG0: external;
    LOG1: external;
    LOG2: external;
    LOG3: external;
    LOG4: external;
    CREATE: external;
    CREATE2: external;
    CALL: external;
    CALLCODE: external;
    DELEGATECALL: external;
    STATICCALL: external;
    // Control.
    JUMPDEST: core;
    STOP: core;
    RETURN: core;
    REVERT: core;
    SELFDESTRUCT: external;
    /// `0xFE` and every byte the fork does not define.
    INVALID: core;
    /// Synthetic: where a jump to anything but a `JUMPDEST` goes.
    BAD_JUMP: core;
}

/// Which generated program lifts an instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Route {
    /// A fixed-shape route; operands as the module documents.
    Op(Op),
    /// `PUSH0`–`PUSH32`, and `PC` and `CODESIZE`, whose value the decoder
    /// knows: operand 0 is the result cell, operand 1 the 256-bit value.
    Push,
    /// `DUPn`: operand 0 is the copied cell `EVM_SP - n`, operand 1 the
    /// result cell `EVM_SP`, operand 2 the 64-bit immediate `n`.
    Dup,
    /// `SWAPn`: operand 0 is the top cell, operand 1 the cell
    /// `EVM_SP - 1 - n`, operand 2 the 64-bit immediate `n + 1` (the depth
    /// the bounds check needs).
    Swap,
    /// `JUMP` over `cases` resolved targets: operand 0 is the destination
    /// cell, operands `1..=cases` the targets (64-bit immediates), operand
    /// `cases + 1` where every other destination goes: `BAD_JUMP`, or the
    /// next step of a chain.
    Jump {
        /// Targets dispatched by this step.
        cases: u8,
    },
    /// `JUMPI`: operand 0 is the destination cell, operand 1 the condition
    /// cell, operands `2..2 + cases` the targets, operand `2 + cases` the
    /// default. A zero condition falls through.
    JumpI {
        /// Targets dispatched by this step.
        cases: u8,
    },
    /// A synthetic continuation of a jump whose target set exceeds
    /// [`MAX_JUMP_CASES`]: operand 0 is the destination cell the jump
    /// already popped (the word just above `EVM_SP`, still intact), then the
    /// targets and the default as for [`Route::Jump`]. It moves nothing.
    JumpMore {
        /// Targets dispatched by this step.
        cases: u8,
    },
}

impl Route {
    /// The transport of operand-stack values on successful completion. This
    /// describes neither side effects nor exceptional outcomes.
    pub const fn stack_effect(self) -> OperandStackEffect {
        match self {
            Self::Op(op) => op.stack_effect(),
            Self::Push => scalar::stack_effects::PUSH,
            Self::Dup => scalar::stack_effects::DUP,
            Self::Swap => scalar::stack_effects::SWAP,
            Self::Jump { .. } => core::stack_effects::JUMP_0,
            Self::JumpI { .. } => core::stack_effects::JUMPI_0,
            Self::JumpMore { .. } => core::stack_effects::JUMP_MORE_1,
        }
    }

    /// Minimum stack height before this decoded instruction. A shuffle
    /// references a deep word without popping it; its opcode encodes which.
    pub(crate) const fn required_depth(self, byte: u8) -> u8 {
        match self.stack_effect() {
            OperandStackEffect::Peek => byte - 0x7f,
            OperandStackEffect::Swap => byte - 0x8e,
            OperandStackEffect::Apply { pops, .. } => pops,
        }
    }

    /// Words popped.
    pub const fn pops(self) -> u8 {
        self.stack_effect().pops()
    }

    /// Words pushed.
    pub const fn pushes(self) -> u8 {
        self.stack_effect().pushes()
    }
}

impl fmt::Display for Route {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Op(op) => f.write_str(op.name()),
            Self::Push => f.write_str("PUSH"),
            Self::Dup => f.write_str("DUP"),
            Self::Swap => f.write_str("SWAP"),
            Self::Jump { cases } => write!(f, "JUMP_{cases}"),
            Self::JumpI { cases } => write!(f, "JUMPI_{cases}"),
            Self::JumpMore { cases } => write!(f, "JUMP_MORE_{cases}"),
        }
    }
}

/// Every route name, for coverage checks against the generated programs.
pub fn all_routes() -> Vec<Route> {
    let mut routes: Vec<Route> = Op::ALL.iter().copied().map(Route::Op).collect();
    routes.extend([Route::Push, Route::Dup, Route::Swap]);
    for cases in 0..=MAX_JUMP_CASES {
        routes.push(Route::Jump { cases });
        routes.push(Route::JumpI { cases });
        if cases > 0 {
            routes.push(Route::JumpMore { cases });
        }
    }
    routes
}
