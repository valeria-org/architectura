//! `#[repr(C)]` records and enumeration constants shared with `archsem.h`.
//!
//! Every enumeration crosses the boundary as a fixed-width integer rather than
//! a C `enum`, whose size is implementation-defined. The constants below are
//! the ABI; `tests/header.rs` compiles `archsem.h` and checks every constant,
//! record size, and field offset against [`CONSTANTS`] and [`layout`].

use core::ffi::c_char;
use core::ptr;

/// Declare ABI constants and record them in [`CONSTANTS`].
macro_rules! abi_constants {
    ($($(#[$meta:meta])* pub const $name:ident: $ty:ty = $value:expr;)*) => {
        $($(#[$meta])* pub const $name: $ty = $value;)*

        /// Every ABI constant as `(name, value)`; `archsem.h` spells each one
        /// `ARCHSEM_<name>`. The header conformance test compiles against it.
        #[doc(hidden)]
        pub const CONSTANTS: &[(&str, i64)] = &[$((stringify!($name), $value as i64)),*];
    };
}

abi_constants! {
    /// Bumped whenever a record layout or constant in `archsem.h` changes
    /// incompatibly. Revision 3: fragments may carry `NODE_REQUIRE`, which a
    /// consumer must not skip as an unknown kind (that would silently assume
    /// the requirement), and execution may stop at `EXIT_REQUIREMENT`.
    /// Revision 4: fragments may carry `NODE_PROBE_WRITE`, a write-permission
    /// fault check a consumer must not skip as an unknown kind (that would
    /// silently drop a store's faults).
    pub const ABI_VERSION: u32 = 4;
    /// Bumped by every compatible (additive) revision of ABI [`ABI_VERSION`].
    pub const ABI_MINOR_VERSION: u32 = 12;
    pub const NO_SOURCE_LINE: u32 = u32::MAX;
    pub const GUEST_FAULT_LUA_ERROR: u32 = 7;
    pub const GUEST_FAULT_LUA_GC_ERROR: u32 = 8;

    /// The absent [`ValueIndex`].
    pub const NO_VALUE: u32 = u32::MAX;

    // ─── status ──────────────────────────────────────────────────────────────

    pub const STATUS_OK: i32 = 0;
    pub const STATUS_INVALID_ARGUMENT: i32 = 1;
    pub const STATUS_DECODE_FAILED: i32 = 2;
    pub const STATUS_UNSUPPORTED: i32 = 3;
    pub const STATUS_LIFT_FAILED: i32 = 4;
    pub const STATUS_INCOMPLETE: i32 = 5;
    pub const STATUS_INTERNAL: i32 = 6;

    // ─── architecture selection ──────────────────────────────────────────────

    pub const ARCH_X86_64: u32 = 0;
    pub const ARCH_X86_32: u32 = 1;
    pub const ARCH_X86_16: u32 = 2;
    pub const ARCH_AARCH64: u32 = 3;

    /// Run the instruction-local optimizer and typed simplifier over every lifted
    /// fragment.
    pub const LIFTER_OPTIMIZE: u32 = 1 << 0;
    /// Decode x86 machine code as AMD processors do rather than as Intel's do
    /// (the default). In 64-bit mode AMD honours the `66` operand-size prefix
    /// on near branches (Jcc/JMP/CALL rel, RET, CALL/JMP r/m), which Intel
    /// ignores: `66 E9 rel16` is four bytes and lands on a 16-bit IP. Rejected
    /// by non-x86 architectures. Minor version 9.
    pub const LIFTER_X86_AMD_DECODE: u32 = 1 << 1;
    pub const LIFTER_KNOWN_FLAGS: u32 = LIFTER_OPTIMIZE | LIFTER_X86_AMD_DECODE;

    /// `archsem_lifter_options.segmentation`: effective addresses are guest
    /// addresses (plus FS/GS bases); no segment limit or attribute checks.
    pub const SEGMENTATION_FLAT: u32 = 0;
    /// `archsem_lifter_options.segmentation`: segmented-mode accesses are
    /// translated through the hidden descriptor caches with guarded
    /// limit/attribute faults that carry their error codes.
    pub const SEGMENTATION_ARCHITECTURAL: u32 = 1;

    /// Return the diagnostic function snapshot when CFG discovery fails.
    pub const FUNCTION_KEEP_PARTIAL: u32 = 1 << 0;
    /// Thread empty jumps and merge straight-line blocks of a complete
    /// function.
    pub const FUNCTION_CANONICALIZE_CFG: u32 = 1 << 1;
    pub const FUNCTION_KNOWN_FLAGS: u32 = FUNCTION_KEEP_PARTIAL | FUNCTION_CANONICALIZE_CFG;

    // ─── optimization ────────────────────────────────────────────────────────

    /// Instruction-local passes (`archsem_optimize_options.disabled_fragment_passes`).
    pub const FRAGMENT_PASS_TYPED_SIMPLIFY: u32 = 1 << 0;
    pub const FRAGMENT_PASS_FOLD_CONSTANTS: u32 = 1 << 1;
    pub const FRAGMENT_PASS_SIMPLIFY_IDENTITIES: u32 = 1 << 2;
    pub const FRAGMENT_PASS_ELIMINATE_DEAD_PURE: u32 = 1 << 3;
    pub const FRAGMENT_PASS_SIMPLIFY_FALSE_PREDICATES: u32 = 1 << 4;
    pub const FRAGMENT_PASS_CANONICALIZE_EXPRESSIONS: u32 = 1 << 5;
    pub const FRAGMENT_PASS_ELIMINATE_COMMON_SUBEXPRESSIONS: u32 = 1 << 6;
    pub const FRAGMENT_PASSES_ALL: u32 = (1 << 7) - 1;

    /// Function-level passes (`archsem_optimize_options.disabled_function_passes`).
    pub const FUNCTION_PASS_TYPED_SIMPLIFY: u32 = 1 << 0;
    pub const FUNCTION_PASS_FRAGMENT_LOCAL: u32 = 1 << 1;
    pub const FUNCTION_PASS_EXPRESSION_FORWARD: u32 = 1 << 2;
    pub const FUNCTION_PASS_REGISTER_SCCP: u32 = 1 << 3;
    pub const FUNCTION_PASS_CONSTANT_CONTROL_FLOW: u32 = 1 << 4;
    pub const FUNCTION_PASS_REGISTER_DCE: u32 = 1 << 5;
    pub const FUNCTION_PASSES_ALL: u32 = (1 << 6) - 1;

    /// Fault boundaries whose pre-fault register state is assumed unobserved.
    pub const OPTIMIZE_ASSUME_MEMORY_FAULT_STATE_UNOBSERVED: u32 = 1 << 0;
    pub const OPTIMIZE_ASSUME_INTRINSIC_FAULT_STATE_UNOBSERVED: u32 = 1 << 1;
    pub const OPTIMIZE_ASSUME_EXPLICIT_FAULT_STATE_UNOBSERVED: u32 = 1 << 2;
    pub const OPTIMIZE_ASSUME_TRAP_STATE_UNOBSERVED: u32 = 1 << 3;
    pub const OPTIMIZE_ASSUME_FAULT_STATE_UNOBSERVED: u32 =
        OPTIMIZE_ASSUME_MEMORY_FAULT_STATE_UNOBSERVED
            | OPTIMIZE_ASSUME_INTRINSIC_FAULT_STATE_UNOBSERVED
            | OPTIMIZE_ASSUME_EXPLICIT_FAULT_STATE_UNOBSERVED
            | OPTIMIZE_ASSUME_TRAP_STATE_UNOBSERVED;
    /// Canonicalize the CFG after the function passes.
    pub const OPTIMIZE_CANONICALIZE_CFG: u32 = 1 << 4;
    pub const OPTIMIZE_KNOWN_FLAGS: u32 =
        OPTIMIZE_ASSUME_FAULT_STATE_UNOBSERVED | OPTIMIZE_CANONICALIZE_CFG;

    /// `archsem_bit_demand.flags`: drop every flag register written by the
    /// analyzed fragment or repeat group before applying explicit overrides.
    /// Minor version 12.
    pub const BIT_DEMAND_DROP_FLAGS: u32 = 1 << 0;
    pub const BIT_DEMAND_KNOWN_FLAGS: u32 = BIT_DEMAND_DROP_FLAGS;

    pub const EXIT_LIVENESS_ALL_WRITTEN: u32 = 0;
    pub const EXIT_LIVENESS_EXPLICIT: u32 = 1;
    pub const EXIT_LIVENESS_EXPLICIT_SLICES: u32 = 2;
    pub const EXIT_LIVENESS_PER_EXIT: u32 = 3;
    pub const EXIT_LIVENESS_ABI: u32 = 4;

    pub const EXIT_KIND_RETURN: u32 = 0;
    pub const EXIT_KIND_CALL: u32 = 1;
    pub const EXIT_KIND_DIRECT: u32 = 2;
    pub const EXIT_KIND_INDIRECT: u32 = 3;
    pub const EXIT_KIND_TRAP: u32 = 4;
    pub const EXIT_KIND_STOP: u32 = 5;
    pub const EXIT_KIND_REPEAT: u32 = 6;
    pub const EXIT_KIND_COUNT: u32 = 7;

    pub const EXIT_ROOTS_ALL_WRITTEN: u32 = 0;
    pub const EXIT_ROOTS_EXPLICIT: u32 = 1;
    pub const EXIT_ROOTS_EXPLICIT_SLICES: u32 = 2;
    pub const EXIT_ROOTS_ALL_WRITTEN_EXCEPT_STATUS_FLAGS: u32 = 3;

    /// `archsem_call_summary.flags`: the callee never returns.
    pub const CALL_NO_RETURN: u32 = 1 << 0;
    pub const CALL_KNOWN_FLAGS: u32 = CALL_NO_RETURN;

    // ─── registers and memory ────────────────────────────────────────────────

    pub const REGISTER_ROLE_PHYSICAL: u8 = 0;
    pub const REGISTER_ROLE_FLAG: u8 = 1;
    pub const REGISTER_ROLE_SYSTEM: u8 = 2;
    pub const REGISTER_ROLE_PROGRAM_COUNTER: u8 = 3;
    pub const REGISTER_ROLE_OTHER: u8 = 255;

    pub const ADDRESS_SPACE_DATA: u8 = 0;
    pub const ADDRESS_SPACE_CODE: u8 = 1;
    pub const ADDRESS_SPACE_IO: u8 = 2;
    pub const ADDRESS_SPACE_VENDOR: u8 = 3;
    pub const ADDRESS_SPACE_OTHER: u8 = 255;

    pub const MAY_FAULT_NEVER: u8 = 0;
    pub const MAY_FAULT_MAY: u8 = 1;
    pub const MAY_FAULT_MUST: u8 = 2;
    pub const MAY_FAULT_UNKNOWN: u8 = 3;

    /// `archsem_register_info.flags`.
    pub const REGISTER_INFO_PARENT: u32 = 1 << 0;
    pub const REGISTER_INFO_STACK_POINTER: u32 = 1 << 1;
    pub const REGISTER_INFO_LINK_REGISTER: u32 = 1 << 2;
    pub const REGISTER_INFO_ZERO_REGISTER: u32 = 1 << 3;
    pub const REGISTER_INFO_STATUS_FLAG: u32 = 1 << 4;
    pub const REGISTER_INFO_PROGRAM_COUNTER: u32 = 1 << 5;

    /// `archsem_register_info.flag`: which condition flag a flag register is.
    pub const CPU_FLAG_NONE: u32 = 0;
    pub const CPU_FLAG_CARRY: u32 = 1;
    pub const CPU_FLAG_ZERO: u32 = 2;
    pub const CPU_FLAG_SIGN: u32 = 3;
    pub const CPU_FLAG_OVERFLOW: u32 = 4;
    pub const CPU_FLAG_PARITY: u32 = 5;
    pub const CPU_FLAG_AUX_CARRY: u32 = 6;
    pub const CPU_FLAG_DIRECTION: u32 = 7;
    pub const CPU_FLAG_OTHER: u32 = u32::MAX;

    pub const ENDIAN_LITTLE: u8 = 0;
    pub const ENDIAN_BIG: u8 = 1;
    pub const ENDIAN_UNKNOWN: u8 = 2;
    pub const ENDIAN_OTHER: u8 = 255;
    pub const MEMORY_PRIVILEGE_CURRENT: u8 = 0;
    pub const MEMORY_PRIVILEGE_UNPRIVILEGED: u8 = 1;
    pub const MEMORY_PRIVILEGE_UNKNOWN: u8 = 2;
    pub const MEMORY_PRIVILEGE_OTHER: u8 = 255;

    // ─── nodes ───────────────────────────────────────────────────────────────

    pub const NODE_CONST: u32 = 0;
    pub const NODE_WIDE_CONST: u32 = 1;
    pub const NODE_OPAQUE_VALUE: u32 = 2;
    pub const NODE_CHOICE: u32 = 3;
    pub const NODE_READ_REG: u32 = 4;
    pub const NODE_BINOP: u32 = 5;
    pub const NODE_UNOP: u32 = 6;
    pub const NODE_COMPARE: u32 = 7;
    pub const NODE_CONVERT: u32 = 8;
    pub const NODE_SELECT: u32 = 9;
    pub const NODE_EXTRACT_ELEMENT: u32 = 10;
    pub const NODE_INSERT_ELEMENT: u32 = 11;
    pub const NODE_LOAD: u32 = 12;
    pub const NODE_LOAD_COND: u32 = 13;
    pub const NODE_STORE: u32 = 14;
    pub const NODE_STORE_COND: u32 = 15;
    pub const NODE_WRITE_REG: u32 = 16;
    pub const NODE_INDEXED_REGISTER_READ: u32 = 17;
    pub const NODE_INDEXED_REGISTER_WRITE: u32 = 18;
    pub const NODE_FP_BINOP: u32 = 19;
    pub const NODE_INTRINSIC: u32 = 20;
    pub const NODE_ATOMIC_RMW: u32 = 21;
    pub const NODE_ATOMIC_CMPXCHG: u32 = 22;
    pub const NODE_LOAD_EXCLUSIVE: u32 = 23;
    pub const NODE_STORE_EXCLUSIVE: u32 = 24;
    pub const NODE_FENCE: u32 = 25;
    pub const NODE_COMMIT: u32 = 26;
    pub const NODE_FAULT: u32 = 27;
    pub const NODE_TRAP_IF: u32 = 28;
    /// An explicit modeled-domain requirement: execution continues iff the
    /// one-bit input is set; otherwise it stops at `EXIT_REQUIREMENT`.
    /// `op_name` (and `detail`) name the requirement.
    pub const NODE_REQUIRE: u32 = 29;
    /// A write-permission probe: faults exactly as a store of
    /// `memory.data_bits` at the address would, but moves no data and changes
    /// no memory. Inputs `(address[, cond])`; with `cond` it probes only when
    /// set.
    pub const NODE_PROBE_WRITE: u32 = 30;
    pub const NODE_WRITE_REG_COND: u32 = 31;
    pub const NODE_CLEAR_RESERVATION: u32 = 32;
    pub const NODE_FP_FMA: u32 = 33;
    pub const NODE_FP_FMA_STATUS: u32 = 34;
    pub const NODE_LOAD_TRY: u32 = 35;
    pub const NODE_FP_UNARY: u32 = 36;
    pub const NODE_FP_COMPARE: u32 = 37;
    pub const NODE_FP_BINOP_STATUS: u32 = 38;

    pub const OP_NONE: u32 = 0;
    pub const OP_UNKNOWN: u32 = u32::MAX;

    // BinOp
    pub const BINOP_ADD: u32 = 1;
    pub const BINOP_SUB: u32 = 2;
    pub const BINOP_MUL: u32 = 3;
    pub const BINOP_UDIV: u32 = 4;
    pub const BINOP_SDIV: u32 = 5;
    pub const BINOP_UREM: u32 = 6;
    pub const BINOP_SREM: u32 = 7;
    pub const BINOP_AND: u32 = 8;
    pub const BINOP_OR: u32 = 9;
    pub const BINOP_XOR: u32 = 10;
    pub const BINOP_AND_NOT: u32 = 11;
    pub const BINOP_OR_NOT: u32 = 12;
    pub const BINOP_XNOR: u32 = 13;
    pub const BINOP_SHL: u32 = 14;
    pub const BINOP_LSHR: u32 = 15;
    pub const BINOP_ASHR: u32 = 16;
    pub const BINOP_ROL: u32 = 17;
    pub const BINOP_ROR: u32 = 18;
    pub const BINOP_SMIN: u32 = 19;
    pub const BINOP_SMAX: u32 = 20;
    pub const BINOP_UMIN: u32 = 21;
    pub const BINOP_UMAX: u32 = 22;
    pub const BINOP_ADD_SAT_S: u32 = 23;
    pub const BINOP_ADD_SAT_U: u32 = 24;
    pub const BINOP_SUB_SAT_S: u32 = 25;
    pub const BINOP_SUB_SAT_U: u32 = 26;
    pub const BINOP_MUL_WIDE_U: u32 = 27;
    pub const BINOP_MUL_WIDE_S: u32 = 28;

    // UnOp
    pub const UNOP_NOT: u32 = 1;
    pub const UNOP_NEG: u32 = 2;
    pub const UNOP_POPCNT: u32 = 3;
    pub const UNOP_CLZ: u32 = 4;
    pub const UNOP_CTZ: u32 = 5;
    pub const UNOP_BSWAP: u32 = 6;
    pub const UNOP_BIT_REVERSE: u32 = 7;

    // CmpOp
    pub const CMP_EQ: u32 = 1;
    pub const CMP_NE: u32 = 2;
    pub const CMP_ULT: u32 = 3;
    pub const CMP_ULE: u32 = 4;
    pub const CMP_UGT: u32 = 5;
    pub const CMP_UGE: u32 = 6;
    pub const CMP_SLT: u32 = 7;
    pub const CMP_SLE: u32 = 8;
    pub const CMP_SGT: u32 = 9;
    pub const CMP_SGE: u32 = 10;

    // ConvertKind
    pub const CONVERT_ZEXT: u32 = 1;
    pub const CONVERT_SEXT: u32 = 2;
    pub const CONVERT_TRUNC: u32 = 3;

    // FpOp
    pub const FPOP_ADD: u32 = 1;
    pub const FPOP_SUB: u32 = 2;
    pub const FPOP_MUL: u32 = 3;
    pub const FPOP_DIV: u32 = 4;
    pub const FPOP_MIN: u32 = 5;
    pub const FPOP_MAX: u32 = 6;
    pub const FPOP_REM: u32 = 7;
    pub const FPOP_MULX: u32 = 8;
    pub const FPOP_MIN_NM: u32 = 9;
    pub const FPOP_MAX_NM: u32 = 10;
    pub const FPOP_FMA: u32 = 11;

    // AtomicOp
    pub const ATOMIC_ADD: u32 = 1;
    pub const ATOMIC_SUB: u32 = 2;
    pub const ATOMIC_AND: u32 = 3;
    pub const ATOMIC_OR: u32 = 4;
    pub const ATOMIC_XOR: u32 = 5;
    pub const ATOMIC_XCHG: u32 = 6;
    pub const ATOMIC_NEG: u32 = 7;
    pub const ATOMIC_NOT: u32 = 8;
    pub const ATOMIC_MIN: u32 = 9;
    pub const ATOMIC_MAX: u32 = 10;
    pub const ATOMIC_CLR: u32 = 11;
    pub const ATOMIC_SMAX: u32 = 12;
    pub const ATOMIC_SMIN: u32 = 13;
    pub const ATOMIC_UMAX: u32 = 14;
    pub const ATOMIC_UMIN: u32 = 15;

    // RegisterWritePolicy (WRITE_REG)
    pub const WRITE_POLICY_DEFAULT: u32 = 1;
    pub const WRITE_POLICY_MERGE: u32 = 2;
    pub const WRITE_POLICY_ZERO_UPPER: u32 = 3;

    // ─── instruction-terminal control ────────────────────────────────────────

    pub const CONTROL_FALLTHROUGH: u32 = 0;
    pub const CONTROL_JUMP: u32 = 1;
    pub const CONTROL_BRANCH: u32 = 2;
    pub const CONTROL_SWITCH: u32 = 3;
    pub const CONTROL_CALL: u32 = 4;
    pub const CONTROL_RETURN: u32 = 5;
    pub const CONTROL_TRAP: u32 = 6;
    pub const CONTROL_CONDITIONAL_TRAP: u32 = 7;
    pub const CONTROL_STOP: u32 = 8;
    pub const CONTROL_REPEAT: u32 = 9;
    pub const CONTROL_LOOP_LATCH: u32 = 10;
    pub const CONTROL_OTHER: u32 = u32::MAX;

    pub const ROLE_FALLTHROUGH: u32 = 0;
    pub const ROLE_TRANSFER: u32 = 1;
    pub const ROLE_TAKEN: u32 = 2;
    pub const ROLE_NOT_TAKEN: u32 = 3;
    pub const ROLE_CASE: u32 = 4;
    pub const ROLE_DEFAULT: u32 = 5;
    pub const ROLE_CALL_TARGET: u32 = 6;
    pub const ROLE_RETURN_TARGET: u32 = 7;
    pub const ROLE_REPEAT_EXIT: u32 = 8;
    pub const ROLE_OTHER: u32 = u32::MAX;

    pub const GUARD_ALWAYS: u32 = 0;
    pub const GUARD_WHEN: u32 = 1;
    pub const GUARD_UNLESS: u32 = 2;
    pub const GUARD_SELECTOR_EQUALS: u32 = 3;
    pub const GUARD_SELECTOR_DEFAULT: u32 = 4;
    pub const GUARD_OTHER: u32 = u32::MAX;

    pub const DEST_NEXT_INSTRUCTION: u32 = 0;
    pub const DEST_DIRECT: u32 = 1;
    pub const DEST_INDIRECT: u32 = 2;
    pub const DEST_TRAP: u32 = 3;
    pub const DEST_STOP: u32 = 4;
    pub const DEST_INCOMPLETE: u32 = 5;
    pub const DEST_OTHER: u32 = u32::MAX;

    // ─── functions ───────────────────────────────────────────────────────────

    pub const TARGET_BLOCK: u32 = 1;
    pub const TARGET_DIRECT: u32 = 2;
    pub const TARGET_INDIRECT: u32 = 3;

    pub const TERM_JUMP: u32 = 0;
    pub const TERM_BRANCH: u32 = 1;
    pub const TERM_SWITCH: u32 = 2;
    pub const TERM_CALL: u32 = 3;
    pub const TERM_RETURN: u32 = 4;
    pub const TERM_TRAP: u32 = 5;
    pub const TERM_CONDITIONAL_TRAP: u32 = 6;
    pub const TERM_STOP: u32 = 7;
    pub const TERM_REPEAT: u32 = 8;
    pub const TERM_UNREACHABLE: u32 = 9;
    pub const TERM_OTHER: u32 = u32::MAX;

    // ─── frontends ───────────────────────────────────────────────────────────

    pub const EVM_FORK_FRONTIER: u32 = 0;
    pub const EVM_FORK_HOMESTEAD: u32 = 1;
    pub const EVM_FORK_BYZANTIUM: u32 = 2;
    pub const EVM_FORK_CONSTANTINOPLE: u32 = 3;
    pub const EVM_FORK_ISTANBUL: u32 = 4;
    pub const EVM_FORK_LONDON: u32 = 5;
    pub const EVM_FORK_PARIS: u32 = 6;
    pub const EVM_FORK_SHANGHAI: u32 = 7;
    pub const EVM_FORK_CANCUN: u32 = 8;
    pub const EVM_FORK_PRAGUE: u32 = 9;
    pub const EVM_FORK_OSAKA: u32 = 10;

    // ─── instruction facts ───────────────────────────────────────────────────

    pub const FLOW_SEQUENTIAL: u32 = 0;
    pub const FLOW_UNCONDITIONAL_BRANCH: u32 = 1;
    pub const FLOW_CONDITIONAL_BRANCH: u32 = 2;
    pub const FLOW_CALL: u32 = 3;
    pub const FLOW_INDIRECT_CALL: u32 = 4;
    pub const FLOW_INDIRECT_BRANCH: u32 = 5;
    pub const FLOW_RETURN: u32 = 6;
    pub const FLOW_INTERRUPT: u32 = 7;
    pub const FLOW_EXCEPTION: u32 = 8;
    pub const FLOW_OTHER: u32 = u32::MAX;

    pub const COVERAGE_EXACT: u32 = 0;
    pub const COVERAGE_CONSERVATIVE_OVERAPPROXIMATION: u32 = 1;
    pub const COVERAGE_UNDERAPPROXIMATION: u32 = 2;
    pub const COVERAGE_MIXED_PARTIAL: u32 = 3;
    pub const COVERAGE_OPAQUE_DATAFLOW: u32 = 4;
    pub const COVERAGE_UNSUPPORTED: u32 = 5;
    pub const COVERAGE_UNKNOWN: u32 = 6;

    // ─── concrete execution ──────────────────────────────────────────────────

    /// Read uninitialized registers as zero (and merge partial writes into
    /// zero) instead of stopping at a boundary.
    pub const MACHINE_ZERO_REGISTERS: u32 = 1 << 0;
    /// Read unmapped memory as zero instead of stopping.
    pub const MACHINE_ZERO_MEMORY: u32 = 1 << 1;
    pub const MACHINE_KNOWN_FLAGS: u32 = MACHINE_ZERO_REGISTERS | MACHINE_ZERO_MEMORY;

    pub const EXIT_NEXT: u32 = 0;
    pub const EXIT_FAULT: u32 = 1;
    pub const EXIT_STOP: u32 = 2;
    pub const EXIT_UNMAPPED: u32 = 3;
    pub const EXIT_BOUNDARY: u32 = 4;
    pub const EXIT_BUDGET: u32 = 5;
    pub const EXIT_BREAKPOINT: u32 = 6;
    pub const EXIT_RETURN: u32 = 7;
    pub const EXIT_CALL: u32 = 8;
    /// A modeled-domain requirement was false (`NODE_REQUIRE`); `detail`
    /// names it. The instruction had no effect.
    pub const EXIT_REQUIREMENT: u32 = 9;
    /// `archsem_machine_run_function`'s start block for the function entry.
    pub const ENTRY_BLOCK: u32 = u32::MAX;

    pub const FP_BINARY: u32 = 0;
    pub const FP_FMA: u32 = 1;
    pub const FP_UNARY: u32 = 2;
    pub const FP_COMPARE: u32 = 3;
    pub const FP_CONVERT: u32 = 4;
    pub const FP_TO_INTEGER: u32 = 5;
    pub const FP_FROM_INTEGER: u32 = 6;

    pub const ROUND_DYNAMIC: u32 = 0;
    pub const ROUND_NEAREST_EVEN: u32 = 1;
    pub const ROUND_NEAREST_AWAY: u32 = 2;
    pub const ROUND_ZERO: u32 = 3;
    pub const ROUND_UP: u32 = 4;
    pub const ROUND_DOWN: u32 = 5;
    pub const ROUND_ODD: u32 = 6;

    pub const FPUNOP_SQRT: u32 = 1;
    pub const FPUNOP_NEG: u32 = 2;
    pub const FPUNOP_ABS: u32 = 3;
    pub const FPUNOP_ROUND: u32 = 4;
    pub const FPUNOP_SIN: u32 = 5;
    pub const FPUNOP_COS: u32 = 6;
    pub const FPUNOP_TAN: u32 = 7;
    pub const FPUNOP_EXP2M1: u32 = 8;

    pub const FPCMP_OEQ: u32 = 1;
    pub const FPCMP_ONE: u32 = 2;
    pub const FPCMP_OLT: u32 = 3;
    pub const FPCMP_OLE: u32 = 4;
    pub const FPCMP_OGT: u32 = 5;
    pub const FPCMP_OGE: u32 = 6;
    pub const FPCMP_ORD: u32 = 7;
    pub const FPCMP_UNO: u32 = 8;
    pub const FPCMP_UEQ: u32 = 9;
    pub const FPCMP_UNE: u32 = 10;

    /// IEEE interchange formats (`archsem_fp_info.format`).
    pub const FP_FORMAT_NONE: u8 = 0;
    pub const FP_FORMAT_F16: u8 = 1;
    pub const FP_FORMAT_BF16: u8 = 2;
    pub const FP_FORMAT_F32: u8 = 3;
    pub const FP_FORMAT_F64: u8 = 4;
    pub const FP_FORMAT_F80: u8 = 5;
    pub const FP_FORMAT_F128: u8 = 6;
    pub const FP_FORMAT_OTHER: u8 = 255;

    /// IEEE exception bits an FP handler reports.
    pub const FP_STATUS_INVALID: u32 = 1 << 0;
    pub const FP_STATUS_DIVIDE_BY_ZERO: u32 = 1 << 1;
    pub const FP_STATUS_OVERFLOW: u32 = 1 << 2;
    pub const FP_STATUS_UNDERFLOW: u32 = 1 << 3;
    pub const FP_STATUS_INEXACT: u32 = 1 << 4;
    pub const FP_STATUS_SUBNORMAL_INPUT: u32 = 1 << 5;
    pub const FP_STATUS_ALL: u32 = (1 << 6) - 1;

    /// FP handler results.
    // ─── symbolic execution ──────────────────────────────────────────────────

    pub const SYMEX_MEMORY_NONE: u32 = 0;
    pub const SYMEX_MEMORY_CONCRETE: u32 = 1;
    pub const SYMEX_MEMORY_SYMBOLIC: u32 = 2;
    /// Effect-free opaque operations produce fresh symbols instead of ending
    /// the path.
    pub const SYMEX_HAVOC_INTRINSICS: u32 = 1 << 0;
    /// With `SYMEX_HAVOC_INTRINSICS`: also havoc operations that may fault
    /// (a Wasm call's callee, ...), assuming they do not.
    pub const SYMEX_ASSUME_NO_INTRINSIC_FAULTS: u32 = 1 << 1;
    /// Cross calls that return: the registers the callee may define become
    /// fresh symbols, and a callee that may write memory clobbers it.
    pub const SYMEX_HAVOC_CALLS: u32 = 1 << 2;
    pub const SYMEX_KNOWN_FLAGS: u32 =
        SYMEX_HAVOC_INTRINSICS | SYMEX_ASSUME_NO_INTRINSIC_FAULTS | SYMEX_HAVOC_CALLS;

    pub const SYM_CONSTANT: u32 = 0;
    pub const SYM_SYMBOL: u32 = 1;
    pub const SYM_CHOICE: u32 = 2;
    pub const SYM_BINARY: u32 = 3;
    pub const SYM_UNARY: u32 = 4;
    pub const SYM_COMPARE: u32 = 5;
    pub const SYM_ZEXT: u32 = 6;
    pub const SYM_SEXT: u32 = 7;
    pub const SYM_TRUNC: u32 = 8;
    pub const SYM_SELECT: u32 = 9;
    pub const SYM_SEMANTIC: u32 = 10;
    pub const SYM_OTHER: u32 = u32::MAX;

    pub const PATH_RETURN: u32 = 0;
    pub const PATH_TRAP: u32 = 1;
    pub const PATH_FAULT: u32 = 2;
    pub const PATH_STOP: u32 = 3;
    pub const PATH_EXTERNAL: u32 = 4;
    pub const PATH_CALL: u32 = 5;
    pub const PATH_UNREACHABLE: u32 = 6;
    pub const PATH_UNSUPPORTED: u32 = 7;
    pub const PATH_BUDGET: u32 = 8;
    pub const PATH_ERROR: u32 = 9;
    /// The path violates a modeled-domain requirement; `detail` names it.
    pub const PATH_REQUIREMENT: u32 = 10;
    pub const PATH_OTHER: u32 = u32::MAX;

    // ─── analyses ────────────────────────────────────────────────────────────

    /// Dependency kinds; `SLICE_*` bit `1 << k` selects kind `k`.
    pub const DEP_VALUE: u32 = 0;
    pub const DEP_ADDRESS: u32 = 1;
    pub const DEP_CONTROL_PREDICATE: u32 = 2;
    pub const DEP_INDIRECT_TARGET: u32 = 3;
    pub const DEP_REGISTER_SLICE: u32 = 4;
    pub const DEP_FLAG: u32 = 5;
    pub const DEP_MEMORY_VERSION: u32 = 6;
    pub const DEP_EFFECT_ORDER: u32 = 7;
    pub const DEP_FAULT_ORDER: u32 = 8;
    pub const DEP_REGISTER_INDEX: u32 = 9;
    pub const DEP_OTHER: u32 = u32::MAX;
    /// `source` of a dependency on instruction entry.
    pub const DEP_ENTRY: u32 = u32::MAX;

    pub const SLICE_VALUE: u32 = 1 << 0;
    pub const SLICE_ADDRESS: u32 = 1 << 1;
    pub const SLICE_CONTROL_PREDICATE: u32 = 1 << 2;
    pub const SLICE_INDIRECT_TARGET: u32 = 1 << 3;
    pub const SLICE_REGISTER_SLICE: u32 = 1 << 4;
    pub const SLICE_FLAG: u32 = 1 << 5;
    pub const SLICE_MEMORY_VERSION: u32 = 1 << 6;
    pub const SLICE_EFFECT_ORDER: u32 = 1 << 7;
    pub const SLICE_FAULT_ORDER: u32 = 1 << 8;
    pub const SLICE_REGISTER_INDEX: u32 = 1 << 9;
    pub const SLICE_ALL: u32 = (1 << 10) - 1;

    pub const SSA_DEF_ENTRY: u32 = 0;
    pub const SSA_DEF_RESET: u32 = 1;
    pub const SSA_DEF_WRITE: u32 = 2;
    pub const SSA_DEF_CLOBBER: u32 = 3;
    pub const SSA_DEF_PHI: u32 = 4;
    pub const SSA_DEF_PRECISE_LOAD_FAULT: u32 = 5;
    pub const SSA_DEF_OTHER: u32 = u32::MAX;

    pub const SSA_EDGE_ENTRY: u32 = 0;
    pub const SSA_EDGE_NORMAL: u32 = 1;
    pub const SSA_EDGE_CALL_RETURN: u32 = 2;
    pub const SSA_EDGE_UNWIND: u32 = 3;
    pub const SSA_EDGE_OTHER: u32 = u32::MAX;

    pub const SSA_USE_READ: u32 = 0;
    pub const SSA_USE_WRITE: u32 = 1;

    pub const MEMORY_DEF_ENTRY: u32 = 0;
    pub const MEMORY_DEF_EVENT: u32 = 1;
    pub const MEMORY_DEF_CALL: u32 = 2;
    pub const MEMORY_DEF_PHI: u32 = 3;
    pub const MEMORY_DEF_PERMITTED_SUBSET: u32 = 4;
    pub const MEMORY_DEF_UNKNOWN_IF_NONFAULTING: u32 = 5;
    pub const MEMORY_DEF_OTHER: u32 = u32::MAX;

    pub const MEMORY_AT_READ: u32 = 0;
    pub const MEMORY_AT_WRITE: u32 = 1;
    pub const MEMORY_AT_CALL_INPUT: u32 = 2;
    pub const MEMORY_AT_CALL_OUTPUT: u32 = 3;
    pub const MEMORY_AT_BLOCK_ENTRY: u32 = 4;
    pub const MEMORY_AT_BLOCK_EXIT: u32 = 5;
    pub const MEMORY_AT_EXCEPTIONAL_EXACT: u32 = 6;
    pub const MEMORY_AT_EXCEPTIONAL_KNOWN: u32 = 7;
    pub const MEMORY_AT_EXCEPTIONAL_SUCCESSOR: u32 = 8;

    pub const MEMORY_REQUEST_LOAD: u32 = 0;
    pub const MEMORY_REQUEST_CONDITIONAL_LOAD: u32 = 1;
    pub const MEMORY_REQUEST_STORE: u32 = 2;
    pub const MEMORY_REQUEST_CONDITIONAL_STORE: u32 = 3;
    pub const MEMORY_REQUEST_ATOMIC_RMW: u32 = 4;
    pub const MEMORY_REQUEST_ATOMIC_COMPARE_EXCHANGE: u32 = 5;
    pub const MEMORY_REQUEST_LOAD_EXCLUSIVE: u32 = 6;
    pub const MEMORY_REQUEST_STORE_EXCLUSIVE: u32 = 7;
    pub const MEMORY_REQUEST_FAULT_REPORTING_LOAD: u32 = 8;
    pub const MEMORY_REQUEST_OTHER: u32 = u32::MAX;

    pub const CHOICE_DOMAIN_ANY: u32 = 0;
    pub const CHOICE_DOMAIN_MASKED: u32 = 1;
    pub const CHOICE_DOMAIN_RANGE: u32 = 2;
    pub const CHOICE_DOMAIN_FINITE: u32 = 3;
    pub const CHOICE_DOMAIN_OTHER: u32 = u32::MAX;

    pub const CHOICE_KIND_UNSPECIFIED: u32 = 0;
    pub const CHOICE_KIND_CONSTRAINED_UNPREDICTABLE: u32 = 1;
    pub const CHOICE_KIND_IMPLEMENTATION_DEFINED: u32 = 2;
    pub const CHOICE_KIND_ENVIRONMENT: u32 = 3;
    pub const CHOICE_KIND_ENTROPY: u32 = 4;
    pub const CHOICE_KIND_UNINITIALIZED: u32 = 5;
    pub const CHOICE_KIND_OTHER: u32 = u32::MAX;

    // ─── typed node details ──────────────────────────────────────────────────

    pub const ACCESS_CLASS_NORMAL_DATA: u32 = 0;
    pub const ACCESS_CLASS_INSTRUCTION_FETCH: u32 = 1;
    pub const ACCESS_CLASS_STACK: u32 = 2;
    pub const ACCESS_CLASS_PAGE_TABLE: u32 = 3;
    pub const ACCESS_CLASS_DEVICE: u32 = 4;
    pub const ACCESS_CLASS_PORT_IO: u32 = 5;
    pub const ACCESS_CLASS_TAG: u32 = 6;
    pub const ACCESS_CLASS_CACHE_MAINTENANCE: u32 = 7;
    pub const ACCESS_CLASS_PREFETCH: u32 = 8;
    pub const ACCESS_CLASS_DEBUG: u32 = 9;
    pub const ACCESS_CLASS_OPAQUE: u32 = 10;
    pub const ACCESS_CLASS_VENDOR: u32 = 11;
    pub const ACCESS_CLASS_OTHER: u32 = u32::MAX;

    pub const ALIGNMENT_UNKNOWN: u32 = 0;
    pub const ALIGNMENT_UNALIGNED: u32 = 1;
    pub const ALIGNMENT_AT_LEAST: u32 = 2;
    pub const ALIGNMENT_REQUIRED: u32 = 3;
    pub const ALIGNMENT_OTHER: u32 = u32::MAX;

    pub const ALIGNMENT_UNIT_BIT: u32 = 0;
    pub const ALIGNMENT_UNIT_BYTE: u32 = 1;
    pub const ALIGNMENT_UNIT_ADDRESSABLE_UNIT: u32 = 2;
    pub const ALIGNMENT_UNIT_OTHER: u32 = u32::MAX;

    pub const MEMORY_ORDER_NOT_APPLICABLE: u32 = 0;
    pub const MEMORY_ORDER_UNORDERED: u32 = 1;
    pub const MEMORY_ORDER_UNKNOWN: u32 = 2;
    pub const MEMORY_ORDER_RELAXED: u32 = 3;
    pub const MEMORY_ORDER_ACQUIRE: u32 = 4;
    pub const MEMORY_ORDER_RELEASE: u32 = 5;
    pub const MEMORY_ORDER_ACQ_REL: u32 = 6;
    pub const MEMORY_ORDER_SEQ_CST: u32 = 7;
    pub const MEMORY_ORDER_OTHER: u32 = u32::MAX;

    pub const ATOMICITY_NON_ATOMIC: u32 = 0;
    pub const ATOMICITY_ATOMIC: u32 = 1;
    pub const ATOMICITY_UNKNOWN: u32 = 2;
    pub const ATOMICITY_OTHER: u32 = u32::MAX;

    pub const MEMORY_SCOPE_THREAD: u32 = 0;
    pub const MEMORY_SCOPE_CORE: u32 = 1;
    pub const MEMORY_SCOPE_CLUSTER: u32 = 2;
    pub const MEMORY_SCOPE_DEVICE: u32 = 3;
    pub const MEMORY_SCOPE_SYSTEM: u32 = 4;
    pub const MEMORY_SCOPE_CUSTOM: u32 = 5;
    pub const MEMORY_SCOPE_UNKNOWN: u32 = 6;
    pub const MEMORY_SCOPE_OTHER: u32 = u32::MAX;

    pub const SHAREABILITY_ADDRESS_SPACE: u32 = 0;
    pub const SHAREABILITY_NON_SHAREABLE: u32 = 1;
    pub const SHAREABILITY_INNER: u32 = 2;
    pub const SHAREABILITY_OUTER: u32 = 3;
    pub const SHAREABILITY_DEVICE: u32 = 4;
    pub const SHAREABILITY_FULL_SYSTEM: u32 = 5;
    pub const SHAREABILITY_CUSTOM: u32 = 6;
    pub const SHAREABILITY_UNKNOWN: u32 = 7;
    pub const SHAREABILITY_OTHER: u32 = u32::MAX;

    pub const VOLATILITY_NON_VOLATILE: u32 = 0;
    pub const VOLATILITY_VOLATILE: u32 = 1;
    pub const VOLATILITY_ADDRESS_DEPENDENT: u32 = 2;
    pub const VOLATILITY_UNKNOWN: u32 = 3;
    pub const VOLATILITY_OTHER: u32 = u32::MAX;

    pub const MEMORY_GUARD_UNCONDITIONAL: u32 = 0;
    pub const MEMORY_GUARD_CONDITIONAL: u32 = 1;
    pub const MEMORY_GUARD_OTHER: u32 = u32::MAX;

    pub const FALSE_EFFECT_NONE: u32 = 0;
    pub const FALSE_EFFECT_SUPPRESS_ACCESS_AND_FAULTS: u32 = 1;
    pub const FALSE_EFFECT_SUPPRESS_TRANSFER_ONLY: u32 = 2;
    pub const FALSE_EFFECT_UNKNOWN: u32 = 3;
    pub const FALSE_EFFECT_OTHER: u32 = u32::MAX;

    pub const FALSE_LOAD_NOT_APPLICABLE: u32 = 0;
    pub const FALSE_LOAD_ZERO: u32 = 1;
    pub const FALSE_LOAD_ALL_ONES: u32 = 2;
    pub const FALSE_LOAD_PRESERVE: u32 = 3;
    pub const FALSE_LOAD_CONSTANT: u32 = 4;
    pub const FALSE_LOAD_UNKNOWN: u32 = 5;
    pub const FALSE_LOAD_OTHER: u32 = u32::MAX;

    pub const TRANSFER_MASK_ALL: u32 = 0;
    pub const TRANSFER_MASK_CONSTANT: u32 = 1;
    pub const TRANSFER_MASK_DYNAMIC: u32 = 2;
    pub const TRANSFER_MASK_UNKNOWN: u32 = 3;
    pub const TRANSFER_MASK_OTHER: u32 = u32::MAX;

    pub const RESERVATION_NONE: u32 = 0;
    pub const AARCH64_ASIMD_ACCESS_PRESENT: u32 = 1;
    pub const AARCH64_ASIMD_ACCESS_TAGCHECKED: u32 = 2;
    pub const AARCH64_ASIMD_ACCESS_PAN_APPLIES: u32 = 4;
    pub const AARCH64_ASIMD_ACCESS_STRUCTURED_OFFSET_PRESENT: u32 = 8;
    pub const RESERVATION_ESTABLISH: u32 = 1;
    pub const RESERVATION_TEST_AND_CLEAR: u32 = 2;
    pub const RESERVATION_CLEAR: u32 = 3;
    pub const RESERVATION_TEST: u32 = 4;
    pub const RESERVATION_UNKNOWN: u32 = 5;
    pub const RESERVATION_OTHER: u32 = u32::MAX;

    pub const FENCE_KIND_MEMORY: u32 = 0;
    pub const FENCE_KIND_INSTRUCTION_SYNCHRONIZATION: u32 = 1;
    pub const FENCE_KIND_SPECULATION: u32 = 2;
    pub const FENCE_KIND_COMBINED: u32 = 3;
    pub const FENCE_KIND_CUSTOM: u32 = 4;
    pub const FENCE_KIND_UNKNOWN: u32 = 5;
    pub const FENCE_KIND_OTHER: u32 = u32::MAX;

    pub const FENCE_ACCESS_READS: u32 = 0;
    pub const FENCE_ACCESS_WRITES: u32 = 1;
    pub const FENCE_ACCESS_READS_AND_WRITES: u32 = 2;
    pub const FENCE_ACCESS_INSTRUCTION_FETCH: u32 = 3;
    pub const FENCE_ACCESS_ALL: u32 = 4;
    pub const FENCE_ACCESS_CUSTOM: u32 = 5;
    pub const FENCE_ACCESS_UNKNOWN: u32 = 6;
    pub const FENCE_ACCESS_OTHER: u32 = u32::MAX;

    pub const FENCE_COMPLETION_ORDERING_ONLY: u32 = 0;
    pub const FENCE_COMPLETION_COMPLETE_ACCESSES: u32 = 1;
    pub const FENCE_COMPLETION_SYNCHRONIZE_INSTRUCTION_STREAM: u32 = 2;
    pub const FENCE_COMPLETION_CUSTOM: u32 = 3;
    pub const FENCE_COMPLETION_UNKNOWN: u32 = 4;
    pub const FENCE_COMPLETION_AARCH64_DATA_SYNCHRONIZATION: u32 = 5;
    pub const FENCE_COMPLETION_OTHER: u32 = u32::MAX;
    pub const AARCH64_DSB_MAINTENANCE_NOT_APPLICABLE: u32 = 0;
    pub const AARCH64_DSB_MAINTENANCE_NONE: u32 = 1;
    pub const AARCH64_DSB_MAINTENANCE_NON_SHAREABLE: u32 = 2;
    pub const AARCH64_DSB_MAINTENANCE_INNER_SHAREABLE: u32 = 3;
    pub const AARCH64_DSB_MAINTENANCE_OUTER_SHAREABLE: u32 = 4;
    pub const AARCH64_DSB_MAINTENANCE_OTHER: u32 = u32::MAX;
    pub const AARCH64_DSB_XS_NOT_APPLICABLE: u32 = 0;
    pub const AARCH64_DSB_XS_BY_HCRX_EL2: u32 = 1;
    pub const AARCH64_DSB_XS_ZERO: u32 = 2;
    pub const AARCH64_DSB_XS_OTHER: u32 = u32::MAX;

    pub const CHOICE_SCOPE_FRESH_PER_OBSERVATION: u32 = 0;
    pub const CHOICE_SCOPE_PRODUCED_VALUE: u32 = 1;
    pub const CHOICE_SCOPE_INSTRUCTION_EXECUTION: u32 = 2;
    pub const CHOICE_SCOPE_EXECUTION_SESSION: u32 = 3;
    pub const CHOICE_SCOPE_MACHINE_PROFILE: u32 = 4;
    pub const CHOICE_SCOPE_EXTERNALLY_SUPPLIED: u32 = 5;
    pub const CHOICE_SCOPE_OTHER: u32 = u32::MAX;

    pub const FAULT_TRIGGER_PRIVILEGED: u32 = 0;
    pub const FAULT_TRIGGER_DIVIDE_BY_ZERO: u32 = 1;
    pub const FAULT_TRIGGER_ALIGNMENT: u32 = 2;
    pub const FAULT_TRIGGER_UNDEFINED: u32 = 3;
    pub const FAULT_TRIGGER_PAGE: u32 = 4;
    pub const FAULT_TRIGGER_SOFTWARE: u32 = 5;
    pub const FAULT_TRIGGER_BREAKPOINT: u32 = 6;
    pub const FAULT_TRIGGER_OVERFLOW: u32 = 7;
    pub const FAULT_TRIGGER_OTHER: u32 = u32::MAX;

    pub const FAULT_CLASS_FAULT: u32 = 0;
    pub const FAULT_CLASS_TRAP: u32 = 1;
    pub const FAULT_CLASS_ABORT: u32 = 2;
    pub const FAULT_CLASS_OTHER: u32 = u32::MAX;

    pub const OPAQUE_REASON_LEGACY_ADAPTER: u32 = 0;
    pub const OPAQUE_REASON_MISSING_SEMANTIC_MODEL: u32 = 1;
    pub const OPAQUE_REASON_BACKEND_FALLBACK: u32 = 2;
    pub const OPAQUE_REASON_ARCHITECTURE_INTRINSIC: u32 = 3;
    pub const OPAQUE_REASON_EXTERNAL_ENVIRONMENT: u32 = 4;
    pub const OPAQUE_REASON_IMPLEMENTATION_DEFINED: u32 = 5;
    pub const OPAQUE_REASON_PATTERN_OPAQUE: u32 = 6;
    pub const OPAQUE_REASON_OTHER: u32 = u32::MAX;

    pub const OPAQUE_TARGET_SLICE: u32 = 0;
    pub const OPAQUE_TARGET_FLAG: u32 = 1;
    pub const OPAQUE_TARGET_STORAGE: u32 = 2;
    pub const OPAQUE_TARGET_ALL_REGISTERS: u32 = 3;
    pub const OPAQUE_TARGET_ALL_FLAGS: u32 = 4;
    pub const OPAQUE_TARGET_ALL_STATE: u32 = 5;
    pub const OPAQUE_TARGET_OTHER: u32 = u32::MAX;

    pub const OPAQUE_EFFECT_READ: u32 = 0;
    pub const OPAQUE_EFFECT_WRITE: u32 = 1;
    pub const OPAQUE_EFFECT_PRESERVED: u32 = 2;
    pub const OPAQUE_EFFECT_UNDEFINED: u32 = 3;
    pub const OPAQUE_EFFECT_CLOBBER: u32 = 4;
    pub const OPAQUE_EFFECT_OTHER: u32 = u32::MAX;

    pub const OPAQUE_MEMORY_NONE: u32 = 0;
    pub const OPAQUE_MEMORY_EVENTS: u32 = 1;
    pub const OPAQUE_MEMORY_UNKNOWN: u32 = 2;
    pub const OPAQUE_MEMORY_OTHER: u32 = u32::MAX;

    pub const OPAQUE_FAULTS_NONE: u32 = 0;
    pub const OPAQUE_FAULTS_MAY: u32 = 1;
    pub const OPAQUE_FAULTS_UNKNOWN: u32 = 2;
    pub const OPAQUE_FAULTS_OTHER: u32 = u32::MAX;

    pub const OPAQUE_CONTROL_FALLTHROUGH: u32 = 0;
    pub const OPAQUE_CONTROL_NO_RETURN: u32 = 1;
    pub const OPAQUE_CONTROL_DIRECT_JUMP: u32 = 2;
    pub const OPAQUE_CONTROL_INDIRECT_JUMP: u32 = 3;
    pub const OPAQUE_CONTROL_DIRECT_CALL: u32 = 4;
    pub const OPAQUE_CONTROL_INDIRECT_CALL: u32 = 5;
    pub const OPAQUE_CONTROL_RETURN: u32 = 6;
    pub const OPAQUE_CONTROL_UNKNOWN: u32 = 7;
    pub const OPAQUE_CONTROL_OTHER: u32 = u32::MAX;

    pub const MEMORY_EVENT_READ: u32 = 0;
    pub const MEMORY_EVENT_WRITE: u32 = 1;
    pub const MEMORY_EVENT_READ_MODIFY_WRITE: u32 = 2;
    pub const MEMORY_EVENT_COMPARE_EXCHANGE: u32 = 3;
    pub const MEMORY_EVENT_LOAD_EXCLUSIVE: u32 = 4;
    pub const MEMORY_EVENT_STORE_EXCLUSIVE: u32 = 5;
    pub const MEMORY_EVENT_CACHE_OR_PREFETCH: u32 = 6;
    pub const MEMORY_EVENT_OPAQUE: u32 = 7;
    pub const MEMORY_EVENT_OTHER: u32 = u32::MAX;

    pub const FP_UNSUPPORTED: i32 = 0;
    pub const FP_VALUE: i32 = 1;
    pub const FP_VALUE_AND_STATUS: i32 = 2;
}

/// A fragment-local SSA value index. [`NO_VALUE`] marks an absent value.
pub type ValueIndex = u32;

/// `archsem_read_fn`: copy `len` bytes at `address` into `out`; non-zero on
/// success.
pub type ReadFn = unsafe extern "C" fn(
    context: *mut core::ffi::c_void,
    address: u64,
    out: *mut u8,
    len: usize,
) -> core::ffi::c_int;

/// `archsem_fp_request`: one floating-point operation for the caller's
/// handler. Operands are little-endian limbs (up to 128 bits each).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FpRequest {
    pub kind: u32,
    pub op: u32,
    pub round: u32,
    /// Operand width (the source width for conversions).
    pub bits: u16,
    pub result_bits: u16,
    pub is_signed: u8,
    /// Subnormal inputs are treated as zero (x86 MXCSR.DAZ, AArch64 FPCR.FZ).
    pub denormals_are_zero: u8,
    /// Subnormal results are flushed to zero (x86 MXCSR.FTZ, AArch64 FPCR.FZ).
    pub flush_to_zero: u8,
    pub reserved: [u8; 5],
    pub operand_count: u32,
    pub reserved2: u32,
    pub operands: [[u64; 2]; 3],
}

/// `archsem_memory_access`: the typed contract of one memory node.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MemoryAccess {
    pub struct_size: u32,
    /// `ACCESS_CLASS_*`.
    pub access_class: u32,
    /// For `ACCESS_CLASS_VENDOR`.
    pub vendor_class: u16,
    /// Zero-based index within an AArch64 structured store.
    pub structured_store_member_index: u8,
    /// Number of elements in the store, or zero when this is not a member.
    pub structured_store_member_count: u8,
    /// `ALIGNMENT_*`, with the boundary in `alignment_unit`s.
    pub alignment: u32,
    pub alignment_boundary: u32,
    pub alignment_unit: u32,
    /// `MEMORY_ORDER_*`.
    pub ordering: u32,
    /// `ATOMICITY_*`, and for an atomic access its scope and shareability.
    pub atomicity: u32,
    pub atomic_scope: u32,
    pub atomic_shareability: u32,
    /// `VOLATILITY_*`.
    pub volatility: u32,
    /// `MEMORY_GUARD_*`; a conditional access's guard value and what a false
    /// guard does.
    pub guard: u32,
    pub false_effect: u32,
    pub false_load: u32,
    pub condition: ValueIndex,
    /// `TRANSFER_MASK_*`.
    pub transfer_mask: u32,
    /// `RESERVATION_*`.
    pub reservation: u32,
    /// One if the explicit read is excluded from preceding AArch64 DMB LD/DSB LD reads.
    pub aarch64_load_barrier_read_excluded: u32,
    /// One for an explicit AArch64 LDNP read.
    pub aarch64_non_temporal_pair_read: u32,
    /// A combination of `AARCH64_ASIMD_ACCESS_*` bits.
    pub aarch64_asimd_access: u32,
}

/// `archsem_fence_info`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FenceInfo {
    pub struct_size: u32,
    /// `FENCE_KIND_*`.
    pub kind: u32,
    /// `MEMORY_ORDER_*`.
    pub ordering: u32,
    /// `MEMORY_SCOPE_*`.
    pub scope: u32,
    /// `SHAREABILITY_*`.
    pub shareability: u32,
    /// `FENCE_ACCESS_*`.
    pub access: u32,
    /// `FENCE_COMPLETION_*`.
    pub completion: u32,
    pub reserved: u32,
    /// `AARCH64_DSB_MAINTENANCE_*`.
    pub aarch64_dsb_maintenance: u32,
    /// `AARCH64_DSB_XS_*`.
    pub aarch64_dsb_xs: u32,
}

/// `archsem_fault_info`: a fault or trap a node raises (or may raise).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FaultInfo {
    pub struct_size: u32,
    /// `FAULT_TRIGGER_*`.
    pub trigger: u32,
    /// `FAULT_CLASS_*`.
    pub fault_class: u32,
    /// The value that raises it when non-zero, or `NO_VALUE` (always).
    pub condition: ValueIndex,
    /// "#GP", "#UD", "SVC", ...
    pub name: *const c_char,
}

/// `archsem_choice_info`: an architecturally unspecified value.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ChoiceInfo {
    pub struct_size: u32,
    /// The choice's identity within the instruction.
    pub id: u32,
    /// `CHOICE_SCOPE_*`.
    pub scope: u32,
    /// `correlation` is set: sites with the same key select together.
    pub has_correlation: u8,
    /// The selection outlives one instruction execution.
    pub persistent: u8,
    pub reserved: [u8; 2],
    pub correlation: u64,
    /// The kind and permitted domain, as a choice handler receives them.
    pub request: ChoiceRequest,
}

/// `archsem_intrinsic_register_effect`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct IntrinsicRegisterEffect {
    /// `OPAQUE_TARGET_*`.
    pub target: u32,
    /// `OPAQUE_EFFECT_*`.
    pub effect: u32,
    /// The slice or flag; for `OPAQUE_TARGET_STORAGE` the storage with
    /// `bits` 0; zero for the `ALL_*` targets.
    pub reg: Register,
    /// `OPAQUE_EFFECT_WRITE`: the value written, or `NO_VALUE`.
    pub value: ValueIndex,
    /// `OPAQUE_EFFECT_WRITE`: `WRITE_POLICY_*`.
    pub write_policy: u32,
}

/// `archsem_intrinsic_memory_event`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct IntrinsicMemoryEvent {
    /// `MEMORY_EVENT_*`.
    pub kind: u32,
    /// The address value, or `NO_VALUE`.
    pub address: ValueIndex,
    /// 0 when not known exactly.
    pub address_bits: u16,
    pub data_bits: u16,
    pub vendor_space: u16,
    /// `ADDRESS_SPACE_*` (`OTHER` when unknown).
    pub space: u8,
    /// `MAY_FAULT_*`.
    pub may_fault: u8,
    /// `ENDIAN_*`.
    pub endian: u8,
    pub reserved: [u8; 3],
    /// `ACCESS_CLASS_*`.
    pub access_class: u32,
    /// `MEMORY_ORDER_*`.
    pub ordering: u32,
    /// `ATOMICITY_*`.
    pub atomicity: u32,
    /// `VOLATILITY_*`.
    pub volatility: u32,
}

/// `archsem_intrinsic_info`: the structured descriptor of an opaque operation.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct IntrinsicInfo {
    pub struct_size: u32,
    /// The semantic contract revision of `name`.
    pub revision: u32,
    pub name: *const c_char,
    /// `OPAQUE_REASON_*`.
    pub reason: u32,
    /// `OPAQUE_MEMORY_*`, with the events in `memory_events`.
    pub memory: u32,
    /// `OPAQUE_FAULTS_*`, with the faults in `faults`.
    pub faults: u32,
    /// `OPAQUE_CONTROL_*`.
    pub control: u32,
    /// Must not be removed, duplicated, or reordered.
    pub is_volatile: u8,
    /// `MAY_FAULT_*`: whether the operation, or a memory event of it, may fault.
    pub may_fault: u8,
    pub reserved: [u8; 2],
    pub register_count: u32,
    pub registers: *const IntrinsicRegisterEffect,
    pub memory_event_count: u32,
    pub fault_count: u32,
    pub memory_events: *const IntrinsicMemoryEvent,
    pub fault_list: *const FaultInfo,
    /// Direct jumps and calls: the target address.
    pub control_target: u64,
    /// Indirect jumps and calls, returns: the target value, else `NO_VALUE`.
    pub control_value: ValueIndex,
    pub reserved2: u32,
}

/// `archsem_fp_info`: the typed floating-point operation of one node.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FpInfo {
    pub struct_size: u32,
    /// `FP_BINARY`, `FP_FMA`, `FP_UNARY`, `FP_COMPARE`, `FP_CONVERT`,
    /// `FP_TO_INTEGER`, or `FP_FROM_INTEGER`.
    pub kind: u32,
    /// `FPOP_*`, `FPUNOP_*`, or `FPCMP_*` by kind; else `OP_NONE`.
    pub op: u32,
    /// `ROUND_*`.
    pub round: u32,
    /// Operand width (the source for conversions).
    pub bits: u16,
    pub result_bits: u16,
    /// `FP_FORMAT_*` of the operands and of the result.
    pub format: u8,
    pub result_format: u8,
    /// The integer side of a conversion is signed.
    pub is_signed: u8,
    pub reserved: u8,
    /// The value holding the IEEE exceptions raised (`FP_STATUS_*` bits), or
    /// `NO_VALUE`.
    pub status: ValueIndex,
    pub reserved2: u32,
}

/// `archsem_fp_fn`.
pub type FpFn = unsafe extern "C" fn(
    context: *mut core::ffi::c_void,
    request: *const FpRequest,
    result: *mut u64,
    status: *mut u32,
) -> core::ffi::c_int;

/// `archsem_opaque_call`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct OpaqueCall {
    pub name: *const c_char,
    pub detail: *const c_char,
    pub argument_count: u32,
    pub output_count: u32,
    pub argument_bits: *const u16,
    pub arguments: *const *const u64,
    pub output_bits: *const u16,
}

/// `archsem_opaque_fn`.
pub type OpaqueFn = unsafe extern "C" fn(
    context: *mut core::ffi::c_void,
    call: *const OpaqueCall,
    outputs: *const *mut u64,
) -> core::ffi::c_int;

/// Explicit guest-service mutations. Records and their pointed-to values must
/// remain readable until the handler returns and the machine copies the report.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GuestServiceReport {
    pub struct_size: u32,
    pub fault: u32,
    pub register_writes: *const RegisterWrite,
    pub register_count: u32,
    pub memory_count: u32,
    pub memory_writes: *const MemoryWrite,
    pub fault_class: u32,
    pub reserved: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GuestServiceCall {
    pub struct_size: u32,
    pub revision: u32,
    pub execution: u32,
    pub reserved: u32,
    pub opaque: OpaqueCall,
}
pub type GuestServiceFn = unsafe extern "C" fn(
    context: *mut core::ffi::c_void,
    call: *const GuestServiceCall,
    outputs: *const *mut u64,
    report: *mut GuestServiceReport,
) -> core::ffi::c_int;

/// Optional exact exception value, separate from ordinary result outputs and
/// hardware trap error codes. Existing report/callback layouts stay unchanged.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GuestServiceReportV2 {
    pub struct_size: u32,
    pub reserved: u32,
    pub effects: GuestServiceReport,
    pub fault_bits: u16,
    pub reserved2: u16,
    pub fault_limb_count: u32,
    pub fault_value: *const u64,
}
pub type GuestServiceFnV2 = unsafe extern "C" fn(
    context: *mut core::ffi::c_void,
    call: *const GuestServiceCall,
    outputs: *const *mut u64,
    report: *mut GuestServiceReportV2,
) -> core::ffi::c_int;

/// `archsem_memory_region`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MemoryRegion {
    pub address: u64,
    pub bytes: *const u8,
    pub len: usize,
}

/// `archsem_symex_options`. Zero limits select the defaults.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SymexOptions {
    pub struct_size: u32,
    /// `SYMEX_MEMORY_*`.
    pub memory: u32,
    pub max_paths: u64,
    pub max_steps_per_path: u64,
    pub max_block_visits_per_path: u64,
    /// Known data-memory contents (constants to the executor).
    pub regions: *const MemoryRegion,
    pub region_count: usize,
    /// Registers whose initial value is known.
    pub registers: *const SymRegisterValue,
    pub register_count: usize,
    /// `SYMEX_*` flags.
    pub flags: u32,
    pub reserved: u32,
}

/// `archsem_sym_register_value`: a named full register and its value.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SymRegisterValue {
    pub name: *const c_char,
    pub limbs: *const u64,
    pub limb_count: usize,
}

/// `archsem_sym_expr`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SymExpr {
    pub kind: u32,
    pub op: u32,
    pub bits: u16,
    pub reserved: u16,
    pub operand_count: u32,
    pub operands: *const u32,
    pub limbs: *const u64,
    pub limb_count: u32,
    pub reserved2: u32,
    pub name: *const c_char,
}

/// `archsem_sym_register`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SymRegister {
    pub reg: Register,
    pub initial: u32,
    pub value: u32,
    pub changed: u8,
    pub reserved: [u8; 7],
}

/// `archsem_sym_path`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SymPath {
    pub exit: u32,
    pub target: u32,
    pub address: u64,
    pub has_address: u8,
    pub reserved: [u8; 7],
    pub constraints: *const u32,
    pub constraint_count: u32,
    pub register_count: u32,
    pub registers: *const SymRegister,
    pub steps: u64,
    pub detail: *const c_char,
}

/// `archsem_choice_request`: one architecturally unspecified value.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ChoiceRequest {
    /// `CHOICE_KIND_*`.
    pub kind: u32,
    /// `CHOICE_DOMAIN_*`.
    pub domain: u32,
    pub bits: u16,
    pub reserved: [u16; 3],
    /// MASKED: bits that must be 0 / must be 1.
    pub known_zero: *const u64,
    pub known_one: *const u64,
    /// RANGE: inclusive unsigned bounds.
    pub min: *const u64,
    pub max: *const u64,
    /// FINITE: the permitted values (each `limb_count` limbs).
    pub values: *const *const u64,
    pub value_count: u32,
    /// Limbs in each pointer above (`ceil(bits / 64)`).
    pub limb_count: u32,
    /// The whole specification, rendered.
    pub detail: *const c_char,
}

/// `archsem_choice_fn`.
pub type ChoiceFn = unsafe extern "C" fn(
    context: *mut core::ffi::c_void,
    request: *const ChoiceRequest,
    value: *mut u64,
) -> core::ffi::c_int;

/// `archsem_dependency`: `target` depends on `source` (node indices; the
/// fragment's node count is its terminal control; `DEP_ENTRY` is instruction
/// entry).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Dependency {
    pub source: u32,
    pub target: u32,
    pub kind: u32,
    pub value: u32,
    /// Declared by the semantics rather than derived from dataflow.
    pub declared: u8,
    pub reserved: [u8; 7],
    /// For `DEP_REGISTER_SLICE` and `DEP_FLAG`.
    pub reg: Register,
}

/// `archsem_ssa_value`: one register value definition.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SsaValue {
    /// The (parent) register the value belongs to.
    pub reg: Register,
    /// `SSA_DEF_*`.
    pub def: u32,
    pub block: u32,
    /// For writes and clobbers: the fragment and node that define it.
    pub fragment: u32,
    pub node: u32,
}

/// `archsem_ssa_phi_input`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SsaPhiInput {
    /// The predecessor block, or `u32::MAX` for function entry.
    pub from_block: u32,
    /// `SSA_EDGE_*`.
    pub kind: u32,
    pub value: u32,
    pub reserved: u32,
}

/// `archsem_ssa_phi`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SsaPhi {
    pub block: u32,
    pub output: u32,
    pub input_count: u32,
    pub reserved: u32,
    pub inputs: *const SsaPhiInput,
}

/// `archsem_ssa_use`: a register read (the value it reads) or write (the
/// value it defines and the one it replaces).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SsaUse {
    /// `SSA_USE_*`.
    pub kind: u32,
    pub block: u32,
    pub fragment: u32,
    pub node: u32,
    pub value: u32,
    pub prior: u32,
}

/// `archsem_instance_key`: what a lift-instance fingerprint adds to what the
/// lift itself recorded (architecture, decode context, address, bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct InstanceKey {
    pub struct_size: u32,
    pub specification_revision: u32,
    /// The specification the lift is interpreted under, e.g. `"intel-sdm"`.
    pub specification: *const c_char,
    /// Identifies the code's version (a build id, a snapshot hash); null
    /// for none.
    pub code_epoch: *const u8,
    pub code_epoch_len: usize,
}

/// `archsem_memory_value`: one memory version (token) of one class.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MemoryValue {
    /// `MEMORY_DEF_*`.
    pub def: u32,
    pub class_id: u32,
    pub block: u32,
    /// For event and permitted-subset versions: the defining node.
    pub fragment: u32,
    pub node: u32,
}

/// `archsem_memory_state`: the version of one class current at one point.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MemoryState {
    /// `MEMORY_AT_*`.
    pub point: u32,
    pub block: u32,
    /// For event points: the node (`u32::MAX` otherwise).
    pub fragment: u32,
    pub node: u32,
    pub class_id: u32,
    pub value: u32,
}

/// `archsem_memory_phi`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MemoryPhi {
    pub block: u32,
    pub class_id: u32,
    pub output: u32,
    pub input_count: u32,
    pub inputs: *const SsaPhiInput,
}

/// `archsem_memory_mutation`: a store an exceptional edge may or may not
/// expose, in architectural order.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MemoryMutation {
    /// The exceptional event.
    pub block: u32,
    pub fragment: u32,
    pub node: u32,
    /// Position among the event's optional mutations.
    pub order: u32,
    /// The mutation itself.
    pub mutation_block: u32,
    pub mutation_fragment: u32,
    pub mutation_node: u32,
    pub class_id: u32,
}

/// `archsem_memory_request_event`: one memory access for a partition
/// classifier.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MemoryRequestEvent {
    /// `MEMORY_REQUEST_*`.
    pub kind: u32,
    pub block: u32,
    pub fragment: u32,
    pub node: u32,
}

/// `archsem_memory_classify_fn`: write up to `capacity` classes the access
/// touches into `classes` and return how many; 0 means unclassified (every
/// class).
pub type MemoryClassifyFn = unsafe extern "C" fn(
    context: *mut core::ffi::c_void,
    event: *const MemoryRequestEvent,
    classes: *mut u32,
    capacity: usize,
) -> usize;

/// `archsem_memory_partition`: a caller-asserted partition of memory.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MemoryPartition {
    pub struct_size: u32,
    pub reserved: u32,
    /// Names the assumption or proof the partition rests on; required.
    pub label: *const c_char,
    pub classes: *const u32,
    pub class_count: usize,
    pub classify: Option<MemoryClassifyFn>,
    pub context: *mut core::ffi::c_void,
}

/// `archsem_execution_result`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ExecutionResult {
    pub exit: u32,
    /// `CONTROL_*` of the last instruction that ran.
    pub control: u32,
    /// NEXT/BREAKPOINT: the new program counter; UNMAPPED: the unmapped
    /// byte; otherwise the address of the instruction that stopped.
    pub address: u64,
    /// Instructions that completed.
    pub instructions: u64,
    /// Fault name or reason; owned by the machine until its next mutation.
    pub detail: *const c_char,
    /// CALL from `archsem_machine_run_function`: the block to resume at.
    pub block: u32,
    /// Whether `address` holds a value (a RETURN's target can be unknown).
    pub has_address: u8,
    /// FAULT: whether the fault delivered an architectural error code.
    pub has_error_code: u8,
    pub reserved: [u8; 2],
    /// FAULT with `has_error_code`: the evaluated error code.
    pub error_code: u64,
}

/// `archsem_register_write`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RegisterWrite {
    pub reg: Register,
    pub value: *const u64,
    pub limb_count: u32,
    pub reserved: u32,
}

/// `archsem_memory_write`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MemoryWrite {
    pub address: u64,
    pub bytes: *const u8,
    pub size: u32,
    pub vendor_space: u16,
    pub space: u8,
    pub reserved: u8,
}

/// `archsem_lifter_options`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LifterOptions {
    pub struct_size: u32,
    pub flags: u32,
    /// Enabled decoder extensions by name; null means all of them.
    pub extensions: *const *const c_char,
    pub extension_count: usize,
    /// `SEGMENTATION_*`.
    pub segmentation: u32,
    pub reserved: u32,
    /// Optimize every lift with these settings; null for the default that
    /// `LIFTER_OPTIMIZE` selects.
    pub optimize: *const OptimizeOptions,
}

impl LifterOptions {
    /// The size of the original record, before `segmentation`, `reserved`
    /// and `optimize` were appended; a shorter-but-valid record zero-fills
    /// them (flat segmentation, default optimization).
    pub const V1_SIZE: usize = core::mem::offset_of!(Self, segmentation);
}

/// `archsem_exit_roots`: the registers live at one kind of function exit.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ExitRoots {
    /// `EXIT_ROOTS_*`.
    pub kind: u32,
    pub reserved: u32,
    pub registers: *const Register,
    pub register_count: usize,
}

/// `archsem_call_summary`: what a callee reads and defines.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CallSummary {
    pub inputs: *const Register,
    pub input_count: usize,
    pub outputs: *const Register,
    pub output_count: usize,
    /// `CALL_*`.
    pub flags: u32,
    pub reserved: u32,
}

/// `archsem_optimize_options`. A zeroed record (with `struct_size`) selects
/// exactly what `LIFTER_OPTIMIZE` does.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct OptimizeOptions {
    pub struct_size: u32,
    /// `OPTIMIZE_*`.
    pub flags: u32,
    /// `FRAGMENT_PASS_*` bits to skip.
    pub disabled_fragment_passes: u32,
    /// `FUNCTION_PASS_*` bits to skip.
    pub disabled_function_passes: u32,
    /// Function fixed-point iterations; 0 selects 8.
    pub max_iterations: u32,
    /// `EXIT_LIVENESS_*`.
    pub exit_liveness: u32,
    /// `EXIT_LIVENESS_EXPLICIT` / `EXIT_LIVENESS_EXPLICIT_SLICES` roots.
    pub live_registers: *const Register,
    pub live_register_count: usize,
    /// `EXIT_LIVENESS_PER_EXIT`: indexed by `EXIT_KIND_*`.
    pub exit_roots: *const ExitRoots,
    pub exit_root_count: usize,
    /// `EXIT_LIVENESS_PER_EXIT`: every call's callee, or null.
    pub call_summary: *const CallSummary,
}

/// `archsem_image`: a byte buffer, or a reader callback when `read` is set.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Image {
    pub struct_size: u32,
    pub reserved: u32,
    pub bytes: *const u8,
    pub len: usize,
    pub base: u64,
    pub read: Option<ReadFn>,
    pub context: *mut core::ffi::c_void,
}

/// `archsem_discovery_options`. Zero means "default" for every limit.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DiscoveryOptions {
    pub struct_size: u32,
    pub flags: u32,
    pub additional_entries: *const u64,
    pub additional_entry_count: usize,
    /// `[scope_start, scope_end)`; both zero selects the default scope.
    pub scope_start: u64,
    pub scope_end: u64,
    pub max_instructions: u64,
    pub max_blocks: u64,
    pub max_total_bytes: u64,
    pub max_switch_cases: u64,
    /// Optimize this function with these settings instead of the lifter's.
    pub optimize: *const OptimizeOptions,
    /// `extra_scope_count` further `[start, end)` pairs (2 x u64 each)
    /// decoding may enter besides `[scope_start, scope_end)`. Minor 2.
    pub extra_scopes: *const u64,
    pub extra_scope_count: usize,
}

impl DiscoveryOptions {
    /// The size of the record before `optimize` was added.
    pub const V1_SIZE: usize = core::mem::offset_of!(Self, optimize);
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Register {
    pub cid: u32,
    pub offset: u16,
    pub bits: u16,
    pub bank: u8,
    pub role: u8,
    pub reserved: [u8; 6],
    pub name: *const c_char,
}

impl Register {
    pub const NONE: Self = Self {
        cid: 0,
        offset: 0,
        bits: 0,
        bank: 0,
        role: 0,
        reserved: [0; 6],
        name: ptr::null(),
    };
}

/// `archsem_register_info`: one register view of an architecture.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RegisterInfo {
    /// The identity, access width, and conventional name.
    pub reg: Register,
    /// The index of the storage parent's entry (its own index for a parent).
    pub parent: u32,
    /// `REGISTER_INFO_*`.
    pub flags: u32,
    /// `CPU_FLAG_*`.
    pub flag: u32,
    pub reserved: u32,
    /// The register bank ("gpr", "vec", "flags", "x87", ...).
    pub bank_name: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Memory {
    pub address_bits: u16,
    pub data_bits: u16,
    pub vendor_space: u16,
    pub space: u8,
    pub may_fault: u8,
    pub endian: u8,
    pub privilege: u8,
    pub reserved: [u8; 6],
    /// The complete access contract, rendered as text.
    pub detail: *const c_char,
}

impl Memory {
    pub const NONE: Self = Self {
        address_bits: 0,
        data_bits: 0,
        vendor_space: 0,
        space: 0,
        may_fault: 0,
        endian: 0,
        privilege: MEMORY_PRIVILEGE_UNKNOWN,
        reserved: [0; 6],
        detail: ptr::null(),
    };
}

/// One RTL node. Pointers reference storage owned by the fragment and stay
/// valid until it is freed.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Node {
    pub kind: u32,
    pub op: u32,
    pub op_name: *const c_char,
    pub bits: u16,
    pub reserved: u16,
    pub lane: u32,
    pub outputs: *const ValueIndex,
    pub output_count: u32,
    pub input_count: u32,
    pub inputs: *const ValueIndex,
    pub constant: u64,
    pub limbs: *const u64,
    pub limb_count: u32,
    /// TRAP_IF: the value carrying the fault's error code, or [`NO_VALUE`]
    /// when it delivers none (always [`NO_VALUE`] for other kinds).
    pub error_code: ValueIndex,
    pub reg: Register,
    pub memory: Memory,
    pub detail: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Successor {
    pub role: u32,
    pub case_index: u32,
    pub guard: u32,
    pub guard_value: ValueIndex,
    pub case_value: u64,
    pub destination: u32,
    pub target_value: ValueIndex,
    pub address: u64,
    pub detail: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Control {
    pub kind: u32,
    pub condition: ValueIndex,
    pub successors: *const Successor,
    pub successor_count: u32,
    pub reserved: u32,
    pub detail: *const c_char,
}

// ─── fragments ───────────────────────────────────────────────────────────

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Aarch64NativeFp {
    pub operation: *const c_char,
    pub encoding: u32,
    pub fpcr_mask: u32,
    pub element_bits: u16,
    pub lanes: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FragmentInfo {
    pub address: u64,
    pub length: u32,
    pub has_address: u8,
    pub reserved: [u8; 3],
    pub mnemonic: *const c_char,
    pub disassembly: *const c_char,
    /// `FLOW_*` as the decoder classifies the instruction.
    pub flow: u32,
    /// `COVERAGE_*` of the semantic row's audited fidelity.
    pub coverage: u32,
    /// The semantic-table row ("CMOVcc", "ADD"), or empty.
    pub semantic_row: *const c_char,
    /// "architecture-program", "entry-program", "structured-opaque",
    /// "unsupported", "decoder-branch", ...
    pub provider: *const c_char,
    /// The audited fidelity, rendered.
    pub fidelity: *const c_char,
    /// Architecture-profile names, comma-separated.
    pub profiles: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BlockValue {
    pub fragment: u32,
    pub value: ValueIndex,
}

impl BlockValue {
    pub const NONE: Self = Self {
        fragment: u32::MAX,
        value: NO_VALUE,
    };
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CfgTarget {
    pub kind: u32,
    pub block: u32,
    pub address: u64,
    pub value: BlockValue,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Terminator {
    pub kind: u32,
    pub target_count: u32,
    pub targets: *const CfgTarget,
    pub condition: BlockValue,
    pub case_values: *const u64,
    pub detail: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ExceptionalEdge {
    pub target_block: u32,
    pub reserved: u32,
    pub detail: *const c_char,
}

/// Opaque on the C side; declared here so block records can point at it.
pub use crate::view::FragmentView as Fragment;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Block {
    pub id: u32,
    pub fragment_count: u32,
    pub start_address: u64,
    pub fragments: *const *const Fragment,
    pub terminator: Terminator,
    pub exceptional_edges: *const ExceptionalEdge,
    pub exceptional_edge_count: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RegisterDemand {
    pub reg: Register,
    pub limbs: *const u64,
    pub limb_count: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BitDemand {
    pub struct_size: u32,
    pub flags: u32,
    pub registers: *const RegisterDemand,
    pub register_count: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RegisterReadDemand {
    pub reg: Register,
    pub demanded: *const u64,
    pub limb_count: u32,
    pub demanded_bit_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RegisterWriteFacts {
    pub reg: Register,
    pub write_policy: u32,
    pub conditional: u8,
    pub may_be_invalid: u8,
    pub choice_dependent: u8,
    pub has_unsigned_range: u8,
    pub known_zero: *const u64,
    pub known_one: *const u64,
    pub range_min: *const u64,
    pub range_max: *const u64,
    pub limb_count: u32,
    pub reserved: u32,
}

/// Declare the C name and fields of each record for [`layout`].
macro_rules! record_layouts {
    ($($record:ty => $c_name:literal { $($field:ident),* $(,)? })*) => {
        /// `(record, field, offset)` for every field of every record, plus
        /// `(record, "sizeof", size)`, using the C spellings.
        #[doc(hidden)]
        pub fn layout() -> Vec<(&'static str, &'static str, usize)> {
            let mut out = Vec::new();
            $(
                out.push(($c_name, "sizeof", core::mem::size_of::<$record>()));
                $(out.push(($c_name, stringify!($field), core::mem::offset_of!($record, $field)));)*
            )*
            out
        }
    };
}

record_layouts! {
    Dependency => "archsem_dependency" { source, target, kind, value, declared, reserved, reg }
    SsaValue => "archsem_ssa_value" { reg, def, block, fragment, node }
    SsaPhiInput => "archsem_ssa_phi_input" { from_block, kind, value, reserved }
    SsaPhi => "archsem_ssa_phi" { block, output, input_count, reserved, inputs }
    SsaUse => "archsem_ssa_use" { kind, block, fragment, node, value, prior }
    InstanceKey => "archsem_instance_key" {
        struct_size, specification_revision, specification, code_epoch, code_epoch_len,
    }
    MemoryValue => "archsem_memory_value" { def, class_id, block, fragment, node }
    MemoryState => "archsem_memory_state" { point, block, fragment, node, class_id, value }
    MemoryPhi => "archsem_memory_phi" { block, class_id, output, input_count, inputs }
    MemoryMutation => "archsem_memory_mutation" {
        block, fragment, node, order, mutation_block, mutation_fragment, mutation_node, class_id,
    }
    MemoryRequestEvent => "archsem_memory_request_event" { kind, block, fragment, node }
    MemoryPartition => "archsem_memory_partition" {
        struct_size, reserved, label, classes, class_count, classify, context,
    }
    ChoiceRequest => "archsem_choice_request" {
        kind, domain, bits, reserved, known_zero, known_one, min, max, values, value_count,
        limb_count, detail,
    }
    MemoryRegion => "archsem_memory_region" { address, bytes, len }
    SymexOptions => "archsem_symex_options" {
        struct_size, memory, max_paths, max_steps_per_path, max_block_visits_per_path, regions,
        region_count, registers, register_count, flags, reserved,
    }
    SymRegisterValue => "archsem_sym_register_value" { name, limbs, limb_count }
    SymExpr => "archsem_sym_expr" {
        kind, op, bits, reserved, operand_count, operands, limbs, limb_count, reserved2, name,
    }
    SymRegister => "archsem_sym_register" { reg, initial, value, changed, reserved }
    SymPath => "archsem_sym_path" {
        exit, target, address, has_address, reserved, constraints, constraint_count,
        register_count, registers, steps, detail,
    }
    MemoryAccess => "archsem_memory_access" {
        struct_size, access_class, vendor_class, structured_store_member_index,
        structured_store_member_count, alignment, alignment_boundary,
        alignment_unit, ordering, atomicity, atomic_scope, atomic_shareability, volatility,
        guard, false_effect, false_load, condition, transfer_mask, reservation,
        aarch64_load_barrier_read_excluded, aarch64_non_temporal_pair_read,
        aarch64_asimd_access,
    }
    FenceInfo => "archsem_fence_info" {
        struct_size, kind, ordering, scope, shareability, access, completion, reserved,
        aarch64_dsb_maintenance, aarch64_dsb_xs,
    }
    FaultInfo => "archsem_fault_info" { struct_size, trigger, fault_class, condition, name }
    ChoiceInfo => "archsem_choice_info" {
        struct_size, id, scope, has_correlation, persistent, reserved, correlation, request,
    }
    IntrinsicRegisterEffect => "archsem_intrinsic_register_effect" {
        target, effect, reg, value, write_policy,
    }
    IntrinsicMemoryEvent => "archsem_intrinsic_memory_event" {
        kind, address, address_bits, data_bits, vendor_space, space, may_fault, endian,
        reserved, access_class, ordering, atomicity, volatility,
    }
    IntrinsicInfo => "archsem_intrinsic_info" {
        struct_size, revision, name, reason, memory, faults, control, is_volatile, may_fault,
        reserved, register_count, registers, memory_event_count, fault_count, memory_events,
        fault_list, control_target, control_value, reserved2,
    }
    FpInfo => "archsem_fp_info" {
        struct_size, kind, op, round, bits, result_bits, format, result_format, is_signed,
        reserved, status, reserved2,
    }
    FpRequest => "archsem_fp_request" {
        kind, op, round, bits, result_bits, is_signed, denormals_are_zero, flush_to_zero,
        reserved, operand_count, reserved2, operands,
    }
    OpaqueCall => "archsem_opaque_call" {
        name, detail, argument_count, output_count, argument_bits, arguments, output_bits,
    }
    GuestServiceReport => "archsem_guest_service_report" {
        struct_size, fault, register_writes, register_count, memory_count, memory_writes, fault_class, reserved,
    }
    GuestServiceReportV2 => "archsem_guest_service_report_v2" {
        struct_size, reserved, effects, fault_bits, reserved2, fault_limb_count, fault_value,
    }
    GuestServiceCall => "archsem_guest_service_call" { struct_size, revision, execution, reserved, opaque }
    ExecutionResult => "archsem_execution_result" {
        exit, control, address, instructions, detail, block, has_address, has_error_code,
        reserved, error_code,
    }
    RegisterWrite => "archsem_register_write" { reg, value, limb_count, reserved }
    MemoryWrite => "archsem_memory_write" { address, bytes, size, vendor_space, space, reserved }
    LifterOptions => "archsem_lifter_options" {
        struct_size, flags, extensions, extension_count, segmentation, reserved, optimize,
    }
    ExitRoots => "archsem_exit_roots" { kind, reserved, registers, register_count }
    CallSummary => "archsem_call_summary" {
        inputs, input_count, outputs, output_count, flags, reserved,
    }
    OptimizeOptions => "archsem_optimize_options" {
        struct_size, flags, disabled_fragment_passes, disabled_function_passes, max_iterations,
        exit_liveness, live_registers, live_register_count, exit_roots, exit_root_count,
        call_summary,
    }
    Image => "archsem_image" { struct_size, reserved, bytes, len, base, read, context }
    DiscoveryOptions => "archsem_discovery_options" {
        struct_size, flags, additional_entries, additional_entry_count, scope_start, scope_end,
        max_instructions, max_blocks, max_total_bytes, max_switch_cases, optimize,
        extra_scopes, extra_scope_count,
    }
    Register => "archsem_register" { cid, offset, bits, bank, role, reserved, name }
    RegisterInfo => "archsem_register_info" { reg, parent, flags, flag, reserved, bank_name }
    Memory => "archsem_memory" {
        address_bits, data_bits, vendor_space, space, may_fault, endian, privilege, reserved, detail,
    }
    Node => "archsem_node" {
        kind, op, op_name, bits, reserved, lane, outputs, output_count, input_count, inputs,
        constant, limbs, limb_count, error_code, reg, memory, detail,
    }
    Successor => "archsem_successor" {
        role, case_index, guard, guard_value, case_value, destination, target_value, address,
        detail,
    }
    Control => "archsem_control" { kind, condition, successors, successor_count, reserved, detail }
    Aarch64NativeFp => "archsem_aarch64_native_fp" {
        operation, encoding, fpcr_mask, element_bits, lanes,
    }
    FragmentInfo => "archsem_fragment_info" {
        address, length, has_address, reserved, mnemonic, disassembly, flow, coverage,
        semantic_row, provider, fidelity, profiles,
    }
    BlockValue => "archsem_block_value" { fragment, value }
    CfgTarget => "archsem_cfg_target" { kind, block, address, value }
    Terminator => "archsem_terminator" {
        kind, target_count, targets, condition, case_values, detail,
    }
    ExceptionalEdge => "archsem_exceptional_edge" { target_block, reserved, detail }
    Block => "archsem_block" {
        id, fragment_count, start_address, fragments, terminator, exceptional_edges,
        exceptional_edge_count, reserved,
    }
    RegisterDemand => "archsem_register_demand" { reg, limbs, limb_count, reserved }
    BitDemand => "archsem_bit_demand" { struct_size, flags, registers, register_count }
    RegisterReadDemand => "archsem_register_read_demand" {
        reg, demanded, limb_count, demanded_bit_count,
    }
    RegisterWriteFacts => "archsem_register_write_facts" {
        reg, write_policy, conditional, may_be_invalid, choice_dependent, has_unsigned_range,
        known_zero, known_one, range_min, range_max, limb_count, reserved,
    }
}
