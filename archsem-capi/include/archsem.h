/*
 * archsem.h — C ABI for lifting x86 and AArch64 machine code with archsem.
 *
 * SPDX-License-Identifier: MIT
 *
 * Decode and lift one instruction, or discover and lift every instruction
 * reachable from an entry point in an in-memory image, into archsem's typed,
 * backend-neutral RTL. The result is walked through flat records whose
 * pointers stay valid for the lifetime of the owning object.
 *
 * C++ callers should prefer archsem.hpp, which wraps this header with RAII
 * ownership, exceptions, and range-based iteration.
 *
 * Conventions
 * -----------
 *  - Fallible functions return an archsem_status. When the caller passes a
 *    non-NULL `archsem_error **error`, a failure stores a heap error there
 *    (free it with archsem_error_free); success stores NULL.
 *  - Every pointer returned by an accessor is owned by the object it came
 *    from and remains valid until that object is freed. Objects are immutable
 *    once created: concurrent reads from several threads are safe, and one
 *    lifter may be used by several threads at once.
 *  - Enumerations are fixed-width integers with ARCHSEM_* constants. Treat an
 *    unrecognized value as "unknown" rather than an error: later minor
 *    versions may add kinds. ARCHSEM_ABI_VERSION changes on any incompatible
 *    layout change; ARCHSEM_ABI_MINOR_VERSION counts compatible additions.
 *  - Values are fragment-local SSA indices (archsem_value_id). Their bit
 *    widths come from archsem_fragment_value_bits.
 */
#ifndef ARCHSEM_H
#define ARCHSEM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ─── version ────────────────────────────────────────────────────────────── */

/* Bumped whenever a record layout or constant changes incompatibly. */
#define ARCHSEM_ABI_VERSION 4u
/* Bumped by every compatible revision of the ABI: new functions, constants,
 * and fields appended to options records. Revision 1 added optimization
 * options (archsem_optimize_options). Revision 12 added register and repeat
 * bit-fact analyses (archsem_bit_analysis, archsem_bit_effects). */
#define ARCHSEM_ABI_MINOR_VERSION 12u
#define ARCHSEM_NO_SOURCE_LINE UINT32_MAX

/* The ABI revision the loaded library implements. Compare it against
 * ARCHSEM_ABI_VERSION when loading the library dynamically. */
uint32_t archsem_abi_version(void);
/* The compatible revision the loaded library implements. A library older
 * than the header ignores options fields it does not know (and lacks the
 * functions added since), so check this before relying on them. */
uint32_t archsem_abi_minor_version(void);
/* The library's semantic version, e.g. "0.1.0". Static storage. */
const char *archsem_version(void);

/* ─── scalar types ──────────────────────────────────────────────────────── */

typedef int32_t archsem_status;
typedef uint32_t archsem_value_id;

/* An absent value. */
#define ARCHSEM_NO_VALUE 0xFFFFFFFFu

/* ─── status ────────────────────────────────────────────────────────────── */

#define ARCHSEM_STATUS_OK 0
/* A NULL pointer, unknown architecture/flag, or malformed image range. */
#define ARCHSEM_STATUS_INVALID_ARGUMENT 1
/* The bytes do not decode to a valid instruction in the selected mode, or end
 * before the instruction does. A complete x86 encoding that does not exist in
 * the mode (an invalid opcode, LOCK on a non-lockable instruction or on a
 * register destination) is not a decode failure: it lifts to the #UD trap at
 * its own address, as UD2 does. */
#define ARCHSEM_STATUS_DECODE_FAILED 2
/* The instruction decodes but archsem has no admitted semantics for it. */
#define ARCHSEM_STATUS_UNSUPPORTED 3
/* Lifting, optimization, or record replay failed a checked invariant. */
#define ARCHSEM_STATUS_LIFT_FAILED 4
/* CFG discovery stopped early (unreadable bytes, a resource limit, ...). */
#define ARCHSEM_STATUS_INCOMPLETE 5
/* A bug in archsem; the message carries detail. */
#define ARCHSEM_STATUS_INTERNAL 6

/* ─── errors ────────────────────────────────────────────────────────────── */

typedef struct archsem_error archsem_error;

archsem_status archsem_error_status(const archsem_error *error);
/* NUL-terminated UTF-8, owned by the error. */
const char *archsem_error_message(const archsem_error *error);
void archsem_error_free(archsem_error *error);

/* ─── lifter ────────────────────────────────────────────────────────────── */

typedef uint32_t archsem_arch;
#define ARCHSEM_ARCH_X86_64 0u
#define ARCHSEM_ARCH_X86_32 1u
#define ARCHSEM_ARCH_X86_16 2u
#define ARCHSEM_ARCH_AARCH64 3u

/* Lifter flags. */
/* Run the instruction-local optimizer and typed simplifier over each lifted
 * fragment (and the function-level optimizer over complete functions) with
 * the default archsem_optimize_options. */
#define ARCHSEM_LIFTER_OPTIMIZE (1u << 0)
/* Decode x86 machine code as AMD processors do; Intel's decoding is the
 * default. The vendors differ in 64-bit mode on the 66h operand-size prefix
 * before a near branch (Jcc/JMP/CALL rel, RET, CALL/JMP r/m): Intel ignores
 * it, AMD honours it, so `66 E9 rel16` is a four-byte JMP whose target is
 * truncated to 16 bits (at 0x1000, `66 E9 10 00 00 00` jumps to 0x1014 on AMD
 * and to 0x1016 on Intel), and `66 C3` pops a two-byte IP. It also selects
 * AMD's REX.W far CALL/JMP [mem] and LSS/LFS/LGS (no 64-bit offset), UD0
 * without a ModRM byte, and LOCK MOV CR0 as MOV CR8. A lifter for a non-x86
 * architecture rejects it (ARCHSEM_STATUS_INVALID_ARGUMENT). Minor version 9. */
#define ARCHSEM_LIFTER_X86_AMD_DECODE (1u << 1)
#define ARCHSEM_LIFTER_KNOWN_FLAGS (ARCHSEM_LIFTER_OPTIMIZE | ARCHSEM_LIFTER_X86_AMD_DECODE)

/* archsem_lifter_options.segmentation: the segmentation model x86 address
 * formation follows. Ignored by architectures without descriptor
 * segmentation. */
/* Effective addresses are guest addresses (plus FS/GS bases); no segment
 * limit or attribute checks. The default. */
#define ARCHSEM_SEGMENTATION_FLAT 0u
/* Segmented-mode (32-bit protected, 16-bit real) accesses are translated
 * through, and checked against, the hidden descriptor caches, producing
 * guarded #GP/#SS faults that carry their error codes (ARCHSEM_NODE_TRAP_IF
 * `error_code`). Descriptor-loading instructions (segment loads, descriptor
 * tables, far transfers, interrupt delivery) also carry the modeled-domain
 * assumptions their semantics depend on as ARCHSEM_NODE_REQUIRE nodes. */
#define ARCHSEM_SEGMENTATION_ARCHITECTURAL 1u

typedef struct archsem_lifter archsem_lifter;

/* Create a lifter with the architecture's default decoder extensions.
 * AArch64 opt-in profiles are listed in archsem_lifter_options below. */
archsem_status archsem_lifter_new(archsem_arch arch, uint32_t flags, archsem_lifter **out,
                                  archsem_error **error);
void archsem_lifter_free(archsem_lifter *lifter);

/* The decoder extensions `arch` defines ("sse2", "avx", ... / "neon", "fp",
 * "lse", "flagm", "flagm2", "hinte", "pauth_lr", "lsc64b", "cflt",
 * "sve_lrcpc"). Names are static; an unknown arch has none. */
size_t archsem_arch_extension_count(archsem_arch arch);
const char *archsem_arch_extension_name(archsem_arch arch, size_t index);

/* Optimization settings; see "optimization" below. */
typedef struct archsem_optimize_options archsem_optimize_options;

/*
 * Options records start with `struct_size`: set it to sizeof the record. A
 * library accepts records from the same, an older, or a newer header of the
 * same ABI version: fields an older header lacks take their zero default,
 * and fields a newer header adds are ignored.
 */
typedef struct archsem_lifter_options {
    uint32_t struct_size;
    uint32_t flags; /* ARCHSEM_LIFTER_* */
    /* Decoder extensions to enable, by name; NULL enables all of them except
     * the opt-in AArch64 profiles ("gcs", "apple_apflg", "apple_prsv",
     * "apple_afp", "apple_afp_fmul", "apple_afp_minmax"), which change
     * existing instructions and need guest state; name them to enable them.
     * An instruction needing a disabled extension fails to decode. */
    const char *const *extensions;
    size_t extension_count;
    uint32_t segmentation; /* ARCHSEM_SEGMENTATION_*; any other value is rejected */
    uint32_t reserved;
    /* Optimize every lift with these settings (copied at creation; this
     * enables optimization by itself). NULL: ARCHSEM_LIFTER_OPTIMIZE decides,
     * with the default settings. Minor version 1. */
    const archsem_optimize_options *optimize;
} archsem_lifter_options;

/* `options` may be NULL (default extensions, no flags, flat segmentation). */
archsem_status archsem_lifter_new_with_options(archsem_arch arch,
                                               const archsem_lifter_options *options,
                                               archsem_lifter **out, archsem_error **error);

/* ─── registers and memory ──────────────────────────────────────────────── */

#define ARCHSEM_REGISTER_ROLE_PHYSICAL 0u
#define ARCHSEM_REGISTER_ROLE_FLAG 1u
#define ARCHSEM_REGISTER_ROLE_SYSTEM 2u
#define ARCHSEM_REGISTER_ROLE_PROGRAM_COUNTER 3u
#define ARCHSEM_REGISTER_ROLE_OTHER 255u

/*
 * A register access. The structural identity (bank, role, cid, offset) plus
 * the access width is exact: x86 AL, AH, AX, EAX, and RAX share a cid and
 * differ in offset/bits. `name` ("rax", "ah", "zf", "xmm3", "x0", "c"
 * spellings) is presentation only; unknown registers get a generic unique
 * spelling.
 */
typedef struct archsem_register {
    uint32_t cid;
    uint16_t offset; /* sub-register bit offset (x86 AH = 8) */
    uint16_t bits;   /* access width */
    uint8_t bank;    /* architecture/bank discriminator */
    uint8_t role;    /* ARCHSEM_REGISTER_ROLE_* */
    uint8_t reserved[6];
    const char *name;
} archsem_register;

#define ARCHSEM_ADDRESS_SPACE_DATA 0u
#define ARCHSEM_ADDRESS_SPACE_CODE 1u
#define ARCHSEM_ADDRESS_SPACE_IO 2u
#define ARCHSEM_ADDRESS_SPACE_VENDOR 3u
#define ARCHSEM_ADDRESS_SPACE_OTHER 255u

#define ARCHSEM_MAY_FAULT_NEVER 0u
#define ARCHSEM_MAY_FAULT_MAY 1u
#define ARCHSEM_MAY_FAULT_MUST 2u
#define ARCHSEM_MAY_FAULT_UNKNOWN 3u

#define ARCHSEM_ENDIAN_LITTLE 0u
#define ARCHSEM_ENDIAN_BIG 1u
#define ARCHSEM_ENDIAN_UNKNOWN 2u
#define ARCHSEM_ENDIAN_OTHER 255u
#define ARCHSEM_MEMORY_PRIVILEGE_CURRENT 0u
#define ARCHSEM_MEMORY_PRIVILEGE_UNPRIVILEGED 1u
#define ARCHSEM_MEMORY_PRIVILEGE_UNKNOWN 2u
#define ARCHSEM_MEMORY_PRIVILEGE_OTHER 255u

/*
 * The common facts of a memory access. `detail` renders the complete access
 * contract (alignment, ordering, atomicity, transfer mask, guard, ...).
 * Limited-region orderings retain their distinct names in detail; consumers
 * require a guest LORegion adapter to resolve them.
 */
typedef struct archsem_memory {
    uint16_t address_bits;
    uint16_t data_bits;
    uint16_t vendor_space; /* for ARCHSEM_ADDRESS_SPACE_VENDOR */
    uint8_t space;         /* ARCHSEM_ADDRESS_SPACE_* */
    uint8_t may_fault;     /* ARCHSEM_MAY_FAULT_* */
    uint8_t endian;        /* ARCHSEM_ENDIAN_* */
    uint8_t privilege;     /* ARCHSEM_MEMORY_PRIVILEGE_*; consumes a reserved byte */
    uint8_t reserved[6];
    const char *detail;
} archsem_memory;

/* ─── register files ────────────────────────────────────────────────────── */

/*
 * Every register view of a machine architecture (x86 for all three x86
 * modes, AArch64): each access width of each register, the x86 high-byte
 * registers, and the x87, opmask, tile, MMX, and descriptor-table registers.
 * Each entry names its storage parent: the entry of the same bank, role, and
 * cid at offset 0 and full width (RAX for AL/AH/AX/EAX; X0 for W0; ZMM0 for
 * XMM0/YMM0; Q0, the whole V0, for B0/H0/S0/D0). A register a node names
 * (cid, offset, bits) is bits [offset, offset + bits) of its parent, so one
 * field per parent entry holds the whole machine state. A write narrower than
 * its parent merges into it or zeroes the rest, per the node's write policy.
 * The program counter is not a register: fragments carry addresses.
 * Minor version 1.
 */
#define ARCHSEM_REGISTER_INFO_PARENT (1u << 0)        /* the entry is a storage parent */
#define ARCHSEM_REGISTER_INFO_STACK_POINTER (1u << 1) /* RSP / SP and their views */
#define ARCHSEM_REGISTER_INFO_LINK_REGISTER (1u << 2) /* AArch64 X30 */
#define ARCHSEM_REGISTER_INFO_ZERO_REGISTER (1u << 3) /* AArch64 XZR: reads 0, no storage */
#define ARCHSEM_REGISTER_INFO_STATUS_FLAG (1u << 4)   /* a condition flag (not x86 DF) */
#define ARCHSEM_REGISTER_INFO_PROGRAM_COUNTER (1u << 5)

/* Which flag a flag-role register is. */
#define ARCHSEM_CPU_FLAG_NONE 0u
#define ARCHSEM_CPU_FLAG_CARRY 1u    /* x86 CF, AArch64 C */
#define ARCHSEM_CPU_FLAG_ZERO 2u     /* ZF, Z */
#define ARCHSEM_CPU_FLAG_SIGN 3u     /* SF, N */
#define ARCHSEM_CPU_FLAG_OVERFLOW 4u /* OF, V */
#define ARCHSEM_CPU_FLAG_PARITY 5u   /* PF */
#define ARCHSEM_CPU_FLAG_AUX_CARRY 6u /* AF */
#define ARCHSEM_CPU_FLAG_DIRECTION 7u /* DF */
#define ARCHSEM_CPU_FLAG_OTHER 0xFFFFFFFFu

typedef struct archsem_register_info {
    archsem_register reg; /* identity, access width, and conventional name */
    uint32_t parent;      /* index of the storage parent's entry (its own for a parent) */
    uint32_t flags;       /* ARCHSEM_REGISTER_INFO_* */
    uint32_t flag;        /* ARCHSEM_CPU_FLAG_* */
    uint32_t reserved;
    const char *bank_name; /* "gpr", "vec", "flags", "x87", "opmask", ... */
} archsem_register_info;

/* Every register view of `arch`, parents and views grouped by storage. Static
 * storage; NULL (and 0) for an unknown arch. */
const archsem_register_info *archsem_arch_registers(archsem_arch arch, size_t *count);
/* The entry for exactly `reg` (bank, role, cid, offset, bits; not the name),
 * or NULL. */
const archsem_register_info *archsem_arch_find_register(archsem_arch arch,
                                                        const archsem_register *reg);
/* The storage parent of `reg`, any view or slice of an `arch` register (also
 * one the table does not list, such as an x87 status-word bit), or NULL for
 * storage outside the register file. */
const archsem_register_info *archsem_arch_register_parent(archsem_arch arch,
                                                          const archsem_register *reg);
/* The entry a conventional name ("rax", "ah", "zf", "xmm0", "x0", "n")
 * names, or NULL. */
const archsem_register_info *archsem_arch_find_register_by_name(archsem_arch arch,
                                                                const char *name);

/* ─── optimization ──────────────────────────────────────────────────────── */

/*
 * Which passes run, what register dead-code elimination treats as live where
 * control leaves a function, and which fault boundaries observe register
 * state. A zeroed record (with struct_size set) is exactly what
 * ARCHSEM_LIFTER_OPTIMIZE selects: every pass, every register the function
 * references live at every exit, and every fault boundary observing all
 * registers. Minor version 1.
 */

/* Instruction-local passes (`disabled_fragment_passes` bits). For a function
 * they run over every fragment as ARCHSEM_FUNCTION_PASS_FRAGMENT_LOCAL. */
#define ARCHSEM_FRAGMENT_PASS_TYPED_SIMPLIFY (1u << 0) /* known-bits rewriting */
#define ARCHSEM_FRAGMENT_PASS_FOLD_CONSTANTS (1u << 1)
#define ARCHSEM_FRAGMENT_PASS_SIMPLIFY_IDENTITIES (1u << 2)
#define ARCHSEM_FRAGMENT_PASS_ELIMINATE_DEAD_PURE (1u << 3)
#define ARCHSEM_FRAGMENT_PASS_SIMPLIFY_FALSE_PREDICATES (1u << 4)
#define ARCHSEM_FRAGMENT_PASS_CANONICALIZE_EXPRESSIONS (1u << 5)
#define ARCHSEM_FRAGMENT_PASS_ELIMINATE_COMMON_SUBEXPRESSIONS (1u << 6)
#define ARCHSEM_FRAGMENT_PASSES_ALL ((1u << 7) - 1)

/* Function passes (`disabled_function_passes` bits), in the order they run.
 * The last four iterate to a fixed point (at most `max_iterations` times). */
#define ARCHSEM_FUNCTION_PASS_TYPED_SIMPLIFY (1u << 0)
#define ARCHSEM_FUNCTION_PASS_FRAGMENT_LOCAL (1u << 1) /* the fragment passes */
#define ARCHSEM_FUNCTION_PASS_EXPRESSION_FORWARD (1u << 2) /* within a block */
/* Register constant propagation. Skipped for a function with an indirect
 * jump, call, or branch arm: its CFG is open (any block may be re-entered). */
#define ARCHSEM_FUNCTION_PASS_REGISTER_SCCP (1u << 3)
#define ARCHSEM_FUNCTION_PASS_CONSTANT_CONTROL_FLOW (1u << 4) /* fold branches */
#define ARCHSEM_FUNCTION_PASS_REGISTER_DCE (1u << 5)
#define ARCHSEM_FUNCTION_PASSES_ALL ((1u << 6) - 1)

/* `flags`. By default a memory access, opaque operation, or explicit fault
 * that may fault, and a terminal trap, observe every register (a handler
 * could read them), so writes before one stay live. These assume the state
 * at such a boundary unobserved; the faulting operations themselves stay. */
#define ARCHSEM_OPTIMIZE_ASSUME_MEMORY_FAULT_STATE_UNOBSERVED (1u << 0)
#define ARCHSEM_OPTIMIZE_ASSUME_INTRINSIC_FAULT_STATE_UNOBSERVED (1u << 1)
#define ARCHSEM_OPTIMIZE_ASSUME_EXPLICIT_FAULT_STATE_UNOBSERVED (1u << 2)
#define ARCHSEM_OPTIMIZE_ASSUME_TRAP_STATE_UNOBSERVED (1u << 3)
#define ARCHSEM_OPTIMIZE_ASSUME_FAULT_STATE_UNOBSERVED ((1u << 4) - 1)
/* Canonicalize the CFG after the function passes, as
 * ARCHSEM_FUNCTION_CANONICALIZE_CFG does. */
#define ARCHSEM_OPTIMIZE_CANONICALIZE_CFG (1u << 4)
#define ARCHSEM_OPTIMIZE_KNOWN_FLAGS \
    (ARCHSEM_OPTIMIZE_ASSUME_FAULT_STATE_UNOBSERVED | ARCHSEM_OPTIMIZE_CANONICALIZE_CFG)

/*
 * `exit_liveness`: the registers live where control leaves the function (a
 * return, a call, an edge out of the function, a trap, a stop).
 *  ALL_WRITTEN     every register the function reads or writes (the default)
 *  EXPLICIT        the parents of `live_registers` (EAX roots all of RAX)
 *  EXPLICIT_SLICES exactly the bits of `live_registers`
 *  PER_EXIT        `exit_roots[ARCHSEM_EXIT_KIND_*]` per kind of exit (kinds
 *                  past `exit_root_count` are ALL_WRITTEN), and
 *                  `call_summary` for every call
 *  ABI             preset: status flags (x86 CF PF AF ZF SF OF, AArch64
 *                  N Z C V; not DF) are dead at returns and calls and
 *                  clobbered by callees; every other exit is ALL_WRITTEN.
 * On x86 RET and CALL access the stack, so with the default fault policy
 * a return still observes every register; combine ABI with
 * ARCHSEM_OPTIMIZE_ASSUME_MEMORY_FAULT_STATE_UNOBSERVED to drop dead flags.
 */
#define ARCHSEM_EXIT_LIVENESS_ALL_WRITTEN 0u
#define ARCHSEM_EXIT_LIVENESS_EXPLICIT 1u
#define ARCHSEM_EXIT_LIVENESS_EXPLICIT_SLICES 2u
#define ARCHSEM_EXIT_LIVENESS_PER_EXIT 3u
#define ARCHSEM_EXIT_LIVENESS_ABI 4u

#define ARCHSEM_EXIT_KIND_RETURN 0u
#define ARCHSEM_EXIT_KIND_CALL 1u     /* the state the callee may observe */
#define ARCHSEM_EXIT_KIND_DIRECT 2u   /* an edge out of the function to an address */
#define ARCHSEM_EXIT_KIND_INDIRECT 3u /* an edge out through a computed target */
/* The pre-trap state, while traps observe state (no ASSUME_TRAP flag). */
#define ARCHSEM_EXIT_KIND_TRAP 4u
#define ARCHSEM_EXIT_KIND_STOP 5u
#define ARCHSEM_EXIT_KIND_REPEAT 6u
#define ARCHSEM_EXIT_KIND_COUNT 7u

#define ARCHSEM_EXIT_ROOTS_ALL_WRITTEN 0u
#define ARCHSEM_EXIT_ROOTS_EXPLICIT 1u        /* parents of `registers` */
#define ARCHSEM_EXIT_ROOTS_EXPLICIT_SLICES 2u /* exactly `registers` */
#define ARCHSEM_EXIT_ROOTS_ALL_WRITTEN_EXCEPT_STATUS_FLAGS 3u

/*
 * Registers in these records are structural (cid/offset/bits/bank/role, as a
 * node's `reg`, whose `name` is ignored), or, with `bits` 0, looked up by
 * `name` as archsem_machine_set_register does ("rax", "zf", "x0", "n").
 */
typedef struct archsem_exit_roots {
    uint32_t kind; /* ARCHSEM_EXIT_ROOTS_* */
    uint32_t reserved;
    const archsem_register *registers;
    size_t register_count;
} archsem_exit_roots;

/* `archsem_call_summary.flags`: a call never returns (its continuation is
 * not live through it). */
#define ARCHSEM_CALL_NO_RETURN (1u << 0)
#define ARCHSEM_CALL_KNOWN_FLAGS ARCHSEM_CALL_NO_RETURN

/* What every callee reads (live at the call) and defines on return (so a
 * write before the call that nothing else reads is dead). */
typedef struct archsem_call_summary {
    const archsem_register *inputs;
    size_t input_count;
    const archsem_register *outputs;
    size_t output_count;
    uint32_t flags; /* ARCHSEM_CALL_* */
    uint32_t reserved;
} archsem_call_summary;

struct archsem_optimize_options {
    uint32_t struct_size;
    uint32_t flags;                    /* ARCHSEM_OPTIMIZE_* */
    uint32_t disabled_fragment_passes; /* ARCHSEM_FRAGMENT_PASS_* to skip */
    uint32_t disabled_function_passes; /* ARCHSEM_FUNCTION_PASS_* to skip */
    uint32_t max_iterations;           /* function fixed point; 0 selects 8 */
    uint32_t exit_liveness;            /* ARCHSEM_EXIT_LIVENESS_* */
    const archsem_register *live_registers; /* EXPLICIT, EXPLICIT_SLICES */
    size_t live_register_count;
    const archsem_exit_roots *exit_roots; /* PER_EXIT, by ARCHSEM_EXIT_KIND_* */
    size_t exit_root_count;
    const archsem_call_summary *call_summary; /* PER_EXIT; NULL: none */
};

/* ─── nodes ─────────────────────────────────────────────────────────────── */

/*
 * Node kinds, with the order of `inputs` for each. Outputs are listed in
 * `outputs`; `bits` is the width of the first output (the written width for
 * WRITE_REG).
 *
 *  CONST            ()                     constant = value
 *  WIDE_CONST       ()                     limbs[limb_count], little-endian
 *  OPAQUE_VALUE     ()                     an unconstrained external value
 *  CHOICE           ()                     architectural choice; detail = spec
 *  READ_REG         ()                     reg
 *  BINOP            (a, b)                 op = ARCHSEM_BINOP_*
 *  UNOP             (a)                    op = ARCHSEM_UNOP_*
 *  COMPARE          (a, b)                 op = ARCHSEM_CMP_*; 1-bit result
 *  CONVERT          (a)                    op = ARCHSEM_CONVERT_*
 *  SELECT           (cond, if_true, if_false)
 *  EXTRACT_ELEMENT  (vector)               lane; bits = element width
 *  INSERT_ELEMENT   (vector, element)      lane; bits = vector width
 *  LOAD             (address)              memory
 *  LOAD_COND        (address, cond)        memory; loads only when cond
 *  STORE            (address, value)       memory
 *  STORE_COND       (address, value, cond) memory; stores only when cond
 *  WRITE_REG        (value)                reg; op = ARCHSEM_WRITE_POLICY_*
 *  INDEXED_REGISTER_READ  (index)          reg = bank base; lane = bank size
 *  INDEXED_REGISTER_WRITE (index, value)   reg = bank base; lane = bank size
 *  FP_BINOP         (a, b)                 op = ARCHSEM_FPOP_*
 *  INTRINSIC        (args...)              op_name = intrinsic identity;
 *                                          detail = full opaque descriptor
 *
 * Typed records for what `detail` renders (intrinsic descriptors, memory
 * contracts, choices, fences, faults) and for floating point follow under
 * "typed node details".
 *  ATOMIC_RMW       (address, value, event...)          op = ARCHSEM_ATOMIC_*
 *  ATOMIC_CMPXCHG   (address, expected, desired, event...) outputs (old, ok)
 *  LOAD_EXCLUSIVE   (address, event...)
 *  STORE_EXCLUSIVE  (address, value, event...)          output = status
 *  FENCE            ()                     detail = fence request
 *  FP_FMA           (a, b, c, control?)    op = ARCHSEM_FPOP_FMA;
 *                                          op_name = fma.round; detail = source
 *  FP_FMA_STATUS    (a, b, c, control?)    outputs (fused value, IEEE flags);
 *                                          the flags output is 32 bits
 *  CLEAR_RESERVATION ()                    constant = local ReservationId;
 *                                          no byte access or barrier
 *  COMMIT           ()                     architectural commit point
 *  FAULT            ()                     op_name = fault name (e.g. "#UD")
 *  TRAP_IF          (cond[, error_code])   op_name = fault name; error_code =
 *                                          the error-code value or NO_VALUE
 *  REQUIRE          (pred)                 modeled-domain requirement:
 *                                          execution continues iff pred is
 *                                          set, else it is outside what the
 *                                          semantics model (not a fault);
 *                                          op_name = detail = its reason.
 *                                          Never skip it as unknown.
 *  PROBE_WRITE      (address[, cond])      memory; faults exactly as a store
 *                                          of memory.data_bits would, moves
 *                                          no data, changes no memory; only
 *                                          when cond, if present. Never skip
 *                                          it as unknown.
 *
 * "event..." is the optional predicate, dynamic transfer mask, and false-data
 * / false-status passthrough values of an atomic or exclusive memory event,
 * in that order, when present.
 */
#define ARCHSEM_NODE_CONST 0u
#define ARCHSEM_NODE_WIDE_CONST 1u
#define ARCHSEM_NODE_OPAQUE_VALUE 2u
#define ARCHSEM_NODE_CHOICE 3u
#define ARCHSEM_NODE_READ_REG 4u
#define ARCHSEM_NODE_BINOP 5u
#define ARCHSEM_NODE_UNOP 6u
#define ARCHSEM_NODE_COMPARE 7u
#define ARCHSEM_NODE_CONVERT 8u
#define ARCHSEM_NODE_SELECT 9u
#define ARCHSEM_NODE_EXTRACT_ELEMENT 10u
#define ARCHSEM_NODE_INSERT_ELEMENT 11u
#define ARCHSEM_NODE_LOAD 12u
#define ARCHSEM_NODE_LOAD_COND 13u
#define ARCHSEM_NODE_STORE 14u
#define ARCHSEM_NODE_STORE_COND 15u
#define ARCHSEM_NODE_WRITE_REG 16u
#define ARCHSEM_NODE_INDEXED_REGISTER_READ 17u
#define ARCHSEM_NODE_INDEXED_REGISTER_WRITE 18u
#define ARCHSEM_NODE_FP_BINOP 19u
#define ARCHSEM_NODE_INTRINSIC 20u
#define ARCHSEM_NODE_ATOMIC_RMW 21u
#define ARCHSEM_NODE_ATOMIC_CMPXCHG 22u
#define ARCHSEM_NODE_LOAD_EXCLUSIVE 23u
#define ARCHSEM_NODE_STORE_EXCLUSIVE 24u
#define ARCHSEM_NODE_FENCE 25u
#define ARCHSEM_NODE_COMMIT 26u
#define ARCHSEM_NODE_FAULT 27u
#define ARCHSEM_NODE_TRAP_IF 28u
#define ARCHSEM_NODE_REQUIRE 29u
#define ARCHSEM_NODE_PROBE_WRITE 30u
/* Inputs: [write value, one-bit commit predicate]. False performs no write. */
#define ARCHSEM_NODE_WRITE_REG_COND 31u
#define ARCHSEM_NODE_CLEAR_RESERVATION 32u
#define ARCHSEM_NODE_FP_FMA 33u
/* Outputs: [fused floating result, 32-bit neutral IEEE exception flags]. */
#define ARCHSEM_NODE_FP_FMA_STATUS 34u
/* Guarded load: outputs are data and a one-bit reported access fault. */
#define ARCHSEM_NODE_LOAD_TRY 35u
/* Typed unary FP/conversion and comparison requests, with optional IEEE status.
 * Query archsem_fragment_node_fp for operation, widths, signedness and rounding. */
#define ARCHSEM_NODE_FP_UNARY 36u
#define ARCHSEM_NODE_FP_COMPARE 37u
/* Outputs: [binary floating result, 32-bit neutral IEEE exception flags]. */
#define ARCHSEM_NODE_FP_BINOP_STATUS 38u

/* `op` for kinds without an operation, and for an operation this ABI
 * revision has no constant for (op_name still names it). */
#define ARCHSEM_OP_NONE 0u
#define ARCHSEM_OP_UNKNOWN 0xFFFFFFFFu

#define ARCHSEM_BINOP_ADD 1u
#define ARCHSEM_BINOP_SUB 2u
#define ARCHSEM_BINOP_MUL 3u
#define ARCHSEM_BINOP_UDIV 4u
#define ARCHSEM_BINOP_SDIV 5u
#define ARCHSEM_BINOP_UREM 6u
#define ARCHSEM_BINOP_SREM 7u
#define ARCHSEM_BINOP_AND 8u
#define ARCHSEM_BINOP_OR 9u
#define ARCHSEM_BINOP_XOR 10u
#define ARCHSEM_BINOP_AND_NOT 11u
#define ARCHSEM_BINOP_OR_NOT 12u
#define ARCHSEM_BINOP_XNOR 13u
#define ARCHSEM_BINOP_SHL 14u
#define ARCHSEM_BINOP_LSHR 15u
#define ARCHSEM_BINOP_ASHR 16u
#define ARCHSEM_BINOP_ROL 17u
#define ARCHSEM_BINOP_ROR 18u
#define ARCHSEM_BINOP_SMIN 19u
#define ARCHSEM_BINOP_SMAX 20u
#define ARCHSEM_BINOP_UMIN 21u
#define ARCHSEM_BINOP_UMAX 22u
#define ARCHSEM_BINOP_ADD_SAT_S 23u
#define ARCHSEM_BINOP_ADD_SAT_U 24u
#define ARCHSEM_BINOP_SUB_SAT_S 25u
#define ARCHSEM_BINOP_SUB_SAT_U 26u
#define ARCHSEM_BINOP_MUL_WIDE_U 27u
#define ARCHSEM_BINOP_MUL_WIDE_S 28u

#define ARCHSEM_UNOP_NOT 1u
#define ARCHSEM_UNOP_NEG 2u
#define ARCHSEM_UNOP_POPCNT 3u
#define ARCHSEM_UNOP_CLZ 4u
#define ARCHSEM_UNOP_CTZ 5u
#define ARCHSEM_UNOP_BSWAP 6u
#define ARCHSEM_UNOP_BIT_REVERSE 7u

#define ARCHSEM_CMP_EQ 1u
#define ARCHSEM_CMP_NE 2u
#define ARCHSEM_CMP_ULT 3u
#define ARCHSEM_CMP_ULE 4u
#define ARCHSEM_CMP_UGT 5u
#define ARCHSEM_CMP_UGE 6u
#define ARCHSEM_CMP_SLT 7u
#define ARCHSEM_CMP_SLE 8u
#define ARCHSEM_CMP_SGT 9u
#define ARCHSEM_CMP_SGE 10u

#define ARCHSEM_CONVERT_ZEXT 1u
#define ARCHSEM_CONVERT_SEXT 2u
#define ARCHSEM_CONVERT_TRUNC 3u

#define ARCHSEM_FPOP_ADD 1u
#define ARCHSEM_FPOP_SUB 2u
#define ARCHSEM_FPOP_MUL 3u
#define ARCHSEM_FPOP_DIV 4u
#define ARCHSEM_FPOP_MIN 5u
#define ARCHSEM_FPOP_MAX 6u
#define ARCHSEM_FPOP_REM 7u
#define ARCHSEM_FPOP_MULX 8u
#define ARCHSEM_FPOP_MIN_NM 9u
#define ARCHSEM_FPOP_MAX_NM 10u
#define ARCHSEM_FPOP_FMA 11u

#define ARCHSEM_ATOMIC_ADD 1u
#define ARCHSEM_ATOMIC_SUB 2u
#define ARCHSEM_ATOMIC_AND 3u
#define ARCHSEM_ATOMIC_OR 4u
#define ARCHSEM_ATOMIC_XOR 5u
#define ARCHSEM_ATOMIC_XCHG 6u
#define ARCHSEM_ATOMIC_NEG 7u
#define ARCHSEM_ATOMIC_NOT 8u
#define ARCHSEM_ATOMIC_MIN 9u
#define ARCHSEM_ATOMIC_MAX 10u
#define ARCHSEM_ATOMIC_CLR 11u
#define ARCHSEM_ATOMIC_SMAX 12u
#define ARCHSEM_ATOMIC_SMIN 13u
#define ARCHSEM_ATOMIC_UMAX 14u
#define ARCHSEM_ATOMIC_UMIN 15u

#define ARCHSEM_WRITE_POLICY_DEFAULT 1u
#define ARCHSEM_WRITE_POLICY_MERGE 2u
#define ARCHSEM_WRITE_POLICY_ZERO_UPPER 3u

/* One RTL node. Fields a kind does not use are zero, NULL, or NO_VALUE. */
typedef struct archsem_node {
    uint32_t kind;       /* ARCHSEM_NODE_* */
    uint32_t op;         /* kind-specific operation constant, see above */
    const char *op_name; /* operation name or NULL; "writeback_on_failure" for that CMPXCHG policy */
    uint16_t bits;
    uint16_t reserved;
    uint32_t lane;
    const archsem_value_id *outputs;
    uint32_t output_count;
    uint32_t input_count;
    const archsem_value_id *inputs;
    uint64_t constant; /* CONST value; WIDE_CONST low limb */
    const uint64_t *limbs;
    uint32_t limb_count;
    /* TRAP_IF: the value carrying the fault's error code (x86 #GP(selector)),
     * also its second input; ARCHSEM_NO_VALUE when the fault delivers none
     * and for every other kind. */
    archsem_value_id error_code;
    archsem_register reg;
    archsem_memory memory;
    const char *detail; /* exact rendering of kind-specific metadata, or NULL */
} archsem_node;

/* ─── instruction-terminal control ──────────────────────────────────────── */

#define ARCHSEM_CONTROL_FALLTHROUGH 0u
#define ARCHSEM_CONTROL_JUMP 1u
#define ARCHSEM_CONTROL_BRANCH 2u
#define ARCHSEM_CONTROL_SWITCH 3u
#define ARCHSEM_CONTROL_CALL 4u
#define ARCHSEM_CONTROL_RETURN 5u
#define ARCHSEM_CONTROL_TRAP 6u
#define ARCHSEM_CONTROL_CONDITIONAL_TRAP 7u
#define ARCHSEM_CONTROL_STOP 8u
/* A REP-style repeat: `condition` gates the body, which is a separate
 * program. Single-instruction lifting reports the exit successor only;
 * archsem_lift_function expands body and latch into blocks. */
#define ARCHSEM_CONTROL_REPEAT 9u
/* The latch fragment ending an expanded repeat body. */
#define ARCHSEM_CONTROL_LOOP_LATCH 10u
#define ARCHSEM_CONTROL_OTHER 0xFFFFFFFFu

#define ARCHSEM_ROLE_FALLTHROUGH 0u
#define ARCHSEM_ROLE_TRANSFER 1u
#define ARCHSEM_ROLE_TAKEN 2u
#define ARCHSEM_ROLE_NOT_TAKEN 3u
#define ARCHSEM_ROLE_CASE 4u
#define ARCHSEM_ROLE_DEFAULT 5u
#define ARCHSEM_ROLE_CALL_TARGET 6u
#define ARCHSEM_ROLE_RETURN_TARGET 7u
#define ARCHSEM_ROLE_REPEAT_EXIT 8u
#define ARCHSEM_ROLE_OTHER 0xFFFFFFFFu

#define ARCHSEM_GUARD_ALWAYS 0u
#define ARCHSEM_GUARD_WHEN 1u   /* taken when guard_value != 0 */
#define ARCHSEM_GUARD_UNLESS 2u /* taken when guard_value == 0 */
#define ARCHSEM_GUARD_SELECTOR_EQUALS 3u
#define ARCHSEM_GUARD_SELECTOR_DEFAULT 4u
#define ARCHSEM_GUARD_OTHER 0xFFFFFFFFu

#define ARCHSEM_DEST_NEXT_INSTRUCTION 0u /* address = the next instruction */
#define ARCHSEM_DEST_DIRECT 1u           /* address */
#define ARCHSEM_DEST_INDIRECT 2u         /* target_value */
#define ARCHSEM_DEST_TRAP 3u             /* detail = fault name */
#define ARCHSEM_DEST_STOP 4u             /* detail = stop reason */
#define ARCHSEM_DEST_INCOMPLETE 5u       /* detail = why it is unresolved */
#define ARCHSEM_DEST_OTHER 0xFFFFFFFFu

/* One possible successor of an instruction. */
typedef struct archsem_successor {
    uint32_t role;       /* ARCHSEM_ROLE_* */
    uint32_t case_index; /* for ARCHSEM_ROLE_CASE */
    uint32_t guard;      /* ARCHSEM_GUARD_* */
    archsem_value_id guard_value;
    uint64_t case_value; /* SELECTOR_EQUALS: low 64 bits of the case */
    uint32_t destination; /* ARCHSEM_DEST_* */
    archsem_value_id target_value;
    uint64_t address;
    const char *detail;
} archsem_successor;

/* How control leaves an instruction. A call lists its target and, when the
 * callee returns normally, the return address (ARCHSEM_ROLE_RETURN_TARGET). */
typedef struct archsem_control {
    uint32_t kind;                /* ARCHSEM_CONTROL_* */
    archsem_value_id condition;   /* REPEAT condition, else NO_VALUE */
    const archsem_successor *successors;
    uint32_t successor_count;
    uint32_t reserved;
    const char *detail;           /* call link / repeat body, or NULL */
} archsem_control;

/* ─── fragments ─────────────────────────────────────────────────────────── */

/* One lifted instruction (or one repeat body/latch of an instruction). */
typedef struct archsem_fragment archsem_fragment;

/* How the decoder classifies an instruction's control flow. */
#define ARCHSEM_FLOW_SEQUENTIAL 0u
#define ARCHSEM_FLOW_UNCONDITIONAL_BRANCH 1u
#define ARCHSEM_FLOW_CONDITIONAL_BRANCH 2u
#define ARCHSEM_FLOW_CALL 3u
#define ARCHSEM_FLOW_INDIRECT_CALL 4u
#define ARCHSEM_FLOW_INDIRECT_BRANCH 5u
#define ARCHSEM_FLOW_RETURN 6u
#define ARCHSEM_FLOW_INTERRUPT 7u
#define ARCHSEM_FLOW_EXCEPTION 8u
#define ARCHSEM_FLOW_OTHER 0xFFFFFFFFu

/* The audited coverage of an instruction's semantic row (SEMANTICS.md). */
#define ARCHSEM_COVERAGE_EXACT 0u
#define ARCHSEM_COVERAGE_CONSERVATIVE_OVERAPPROXIMATION 1u
#define ARCHSEM_COVERAGE_UNDERAPPROXIMATION 2u
#define ARCHSEM_COVERAGE_MIXED_PARTIAL 3u
#define ARCHSEM_COVERAGE_OPAQUE_DATAFLOW 4u
#define ARCHSEM_COVERAGE_UNSUPPORTED 5u
#define ARCHSEM_COVERAGE_UNKNOWN 6u

/* A whole fixed-width AArch64 FP instruction with cumulative FPSR and ordered
 * exceptions. Use native lowering when the target supplies the guest's FPCR,
 * FEAT_AFP and streaming-mode semantics, register writes and trap behavior.
 * The semantic program supplies the reference implementation. */
typedef struct archsem_aarch64_native_fp {
    const char *operation; /* Canonical AArch64 mnemonic. */
    uint32_t encoding;     /* Original instruction word, including its operands. */
    uint32_t fpcr_mask;    /* Possible value, FPSR and trap dependencies. */
    uint16_t element_bits; /* Floating-point input element width. */
    uint16_t lanes;        /* Elements per input register. */
} archsem_aarch64_native_fp;

typedef struct archsem_fragment_info {
    uint64_t address;
    uint32_t length; /* decoded length in bytes; 0 when unknown */
    uint8_t has_address;
    uint8_t reserved[3];
    const char *mnemonic;    /* e.g. "ADD"; never NULL, may be empty */
    const char *disassembly; /* e.g. "add rax,rbx"; never NULL, may be empty */
    uint32_t flow;           /* ARCHSEM_FLOW_* */
    uint32_t coverage;       /* ARCHSEM_COVERAGE_* */
    /* The strings below are never NULL and may be empty. */
    const char *semantic_row; /* semantic-table row: "ADD", "CMOVcc", ... */
    /* "architecture-program", "entry-program", "structured-opaque",
     * "unsupported", "decoder-branch" */
    const char *provider;
    const char *fidelity; /* the audited fidelity, rendered */
    const char *profiles; /* architecture-profile names, comma-separated */
} archsem_fragment_info;

/*
 * Decode the first instruction of bytes[0..len) at virtual address `address`
 * and lift it. Trailing bytes are ignored; info->length reports the decoded
 * length. Pure AArch64 branches (B/B.cond/CBZ/TBZ) are lowered from the
 * decoder's exact predicate and target; x86 JMP/Jcc lift through their rows.
 */
archsem_status archsem_lift_instruction(const archsem_lifter *lifter, const uint8_t *bytes,
                                        size_t len, uint64_t address, archsem_fragment **out,
                                        archsem_error **error);
/* Free a fragment from archsem_lift_instruction. Never free a fragment
 * borrowed from a function. */
void archsem_fragment_free(archsem_fragment *fragment);

const archsem_fragment_info *archsem_fragment_get_info(const archsem_fragment *fragment);
/* Borrowed source-instruction identity, or NULL for forms without this contract. */
const archsem_aarch64_native_fp *archsem_fragment_aarch64_native_fp(const archsem_fragment *fragment);
/* Nodes in program order. */
const archsem_node *archsem_fragment_nodes(const archsem_fragment *fragment, size_t *count);
/* Width in bits of each value, indexed by archsem_value_id. */
const uint16_t *archsem_fragment_value_bits(const archsem_fragment *fragment, size_t *count);
const archsem_control *archsem_fragment_control(const archsem_fragment *fragment);
/* A human-readable listing. Cached; owned by the fragment. */
const char *archsem_fragment_text(const archsem_fragment *fragment);
/* The semantic program (micro-op listing) the instruction's row runs; empty
 * for native handlers, opaque rows, and decoder-lowered branches. Cached. */
const char *archsem_fragment_semantics(const archsem_fragment *fragment);
/* The fragment replayed into archsem's checked action record, as JSON. This
 * is exact where the flat records summarize. Cached; owned by the fragment. */
archsem_status archsem_fragment_json(const archsem_fragment *fragment, const char **out,
                                     archsem_error **error);

/* ─── typed node details ────────────────────────────────────────────────── */

/*
 * Records for what a node carries only as a name or as text, by node index
 * (a position in archsem_fragment_nodes). Each starts with struct_size: a
 * newer library may append fields, so read a field only when struct_size
 * covers it. Owned by the fragment; NULL when the node has none or the
 * index is out of range. Minor version 1.
 */

/* IEEE interchange formats. A 16-bit floating-point value is F16: archsem
 * names no bfloat16 operation fp.*, so BF16 is reserved. */
#define ARCHSEM_FP_FORMAT_NONE 0u
#define ARCHSEM_FP_FORMAT_F16 1u
#define ARCHSEM_FP_FORMAT_BF16 2u
#define ARCHSEM_FP_FORMAT_F32 3u
#define ARCHSEM_FP_FORMAT_F64 4u
#define ARCHSEM_FP_FORMAT_F80 5u /* x87 double-extended */
#define ARCHSEM_FP_FORMAT_F128 6u
#define ARCHSEM_FP_FORMAT_OTHER 255u

/*
 * A floating-point operation, in the vocabulary of the machine's FP handler
 * (see "floating point" below): `kind` is ARCHSEM_FP_BINARY, FMA, UNARY,
 * COMPARE, CONVERT, TO_INTEGER, or FROM_INTEGER, and `op` the
 * ARCHSEM_FPOP_*, ARCHSEM_FPUNOP_*, or ARCHSEM_FPCMP_* of the kinds that have
 * one. `round` is ARCHSEM_ROUND_*: DYNAMIC means the mode the architecture's
 * control register holds at run time (MXCSR.RC, x87 FPCW.RC, AArch64
 * FPCR.RMode); a static mode is an encoded one (EVEX {rn-sae}, CVTT*,
 * ROUNDSD's immediate, FCVTZS). A packed operation appears once per lane.
 */
typedef struct archsem_fp_info {
    uint32_t struct_size;
    uint32_t kind;  /* ARCHSEM_FP_* */
    uint32_t op;    /* by kind, else ARCHSEM_OP_NONE */
    uint32_t round; /* ARCHSEM_ROUND_* */
    uint16_t bits;  /* operand width; the integer width for FROM_INTEGER */
    uint16_t result_bits;
    uint8_t format;        /* ARCHSEM_FP_FORMAT_* of the operands (NONE: integer) */
    uint8_t result_format; /* ARCHSEM_FP_FORMAT_* of the result (NONE: integer, predicate) */
    uint8_t is_signed;     /* the integer side of TO/FROM_INTEGER is signed */
    uint8_t reserved;
    /* The 32-bit value holding the IEEE exceptions the operation raised
     * (ARCHSEM_FP_STATUS_* bits), which the semantics then fold into MXCSR
     * or FPSR; ARCHSEM_NO_VALUE when the operation does not report them
     * (suppressed, or not modeled). */
    archsem_value_id status;
    uint32_t reserved2;
} archsem_fp_info;

/* The floating-point operation of node `node`: an FP_BINOP (always
 * ARCHSEM_ROUND_DYNAMIC), or an INTRINSIC named fp.*, sint.to_fp, or
 * uint.to_fp. NULL for any other node. */
const archsem_fp_info *archsem_fragment_node_fp(const archsem_fragment *fragment, size_t node);

/* ── memory accesses ── */

/* The contract of a memory node (LOAD, LOAD_COND, STORE, STORE_COND,
 * ATOMIC_RMW, ATOMIC_CMPXCHG, LOAD_EXCLUSIVE, STORE_EXCLUSIVE) beyond
 * archsem_node.memory. */
#define ARCHSEM_ACCESS_CLASS_NORMAL_DATA 0u
#define ARCHSEM_ACCESS_CLASS_INSTRUCTION_FETCH 1u
#define ARCHSEM_ACCESS_CLASS_STACK 2u
#define ARCHSEM_ACCESS_CLASS_PAGE_TABLE 3u
#define ARCHSEM_ACCESS_CLASS_DEVICE 4u
#define ARCHSEM_ACCESS_CLASS_PORT_IO 5u
#define ARCHSEM_ACCESS_CLASS_TAG 6u
#define ARCHSEM_ACCESS_CLASS_CACHE_MAINTENANCE 7u
#define ARCHSEM_ACCESS_CLASS_PREFETCH 8u
#define ARCHSEM_ACCESS_CLASS_DEBUG 9u
#define ARCHSEM_ACCESS_CLASS_OPAQUE 10u
#define ARCHSEM_ACCESS_CLASS_VENDOR 11u
#define ARCHSEM_ACCESS_CLASS_OTHER 0xFFFFFFFFu

/* `alignment`: none stated, any address, at least / required
 * `alignment_boundary` units of `alignment_unit`. A required alignment's
 * violation behavior is the access's fault/choice contract. */
#define ARCHSEM_ALIGNMENT_UNKNOWN 0u
#define ARCHSEM_ALIGNMENT_UNALIGNED 1u
#define ARCHSEM_ALIGNMENT_AT_LEAST 2u
#define ARCHSEM_ALIGNMENT_REQUIRED 3u
#define ARCHSEM_ALIGNMENT_OTHER 0xFFFFFFFFu
#define ARCHSEM_ALIGNMENT_UNIT_BIT 0u
#define ARCHSEM_ALIGNMENT_UNIT_BYTE 1u
#define ARCHSEM_ALIGNMENT_UNIT_ADDRESSABLE_UNIT 2u
#define ARCHSEM_ALIGNMENT_UNIT_OTHER 0xFFFFFFFFu

/* Ordering of an access or fence. UNORDERED is an ordinary access. */
#define ARCHSEM_MEMORY_ORDER_NOT_APPLICABLE 0u
#define ARCHSEM_MEMORY_ORDER_UNORDERED 1u
#define ARCHSEM_MEMORY_ORDER_UNKNOWN 2u
#define ARCHSEM_MEMORY_ORDER_RELAXED 3u
#define ARCHSEM_MEMORY_ORDER_ACQUIRE 4u
#define ARCHSEM_MEMORY_ORDER_RELEASE 5u
#define ARCHSEM_MEMORY_ORDER_ACQ_REL 6u
#define ARCHSEM_MEMORY_ORDER_SEQ_CST 7u
#define ARCHSEM_MEMORY_ORDER_OTHER 0xFFFFFFFFu

#define ARCHSEM_ATOMICITY_NON_ATOMIC 0u
#define ARCHSEM_ATOMICITY_ATOMIC 1u
#define ARCHSEM_ATOMICITY_UNKNOWN 2u
#define ARCHSEM_ATOMICITY_OTHER 0xFFFFFFFFu

/* The agents an atomic access or fence orders against, and its
 * shareability domain (AArch64 inner/outer shareable). */
#define ARCHSEM_MEMORY_SCOPE_THREAD 0u
#define ARCHSEM_MEMORY_SCOPE_CORE 1u
#define ARCHSEM_MEMORY_SCOPE_CLUSTER 2u
#define ARCHSEM_MEMORY_SCOPE_DEVICE 3u
#define ARCHSEM_MEMORY_SCOPE_SYSTEM 4u
#define ARCHSEM_MEMORY_SCOPE_CUSTOM 5u
#define ARCHSEM_MEMORY_SCOPE_UNKNOWN 6u
#define ARCHSEM_MEMORY_SCOPE_OTHER 0xFFFFFFFFu
#define ARCHSEM_SHAREABILITY_ADDRESS_SPACE 0u
#define ARCHSEM_SHAREABILITY_NON_SHAREABLE 1u
#define ARCHSEM_SHAREABILITY_INNER 2u
#define ARCHSEM_SHAREABILITY_OUTER 3u
#define ARCHSEM_SHAREABILITY_DEVICE 4u
#define ARCHSEM_SHAREABILITY_FULL_SYSTEM 5u
#define ARCHSEM_SHAREABILITY_CUSTOM 6u
#define ARCHSEM_SHAREABILITY_UNKNOWN 7u
#define ARCHSEM_SHAREABILITY_OTHER 0xFFFFFFFFu

#define ARCHSEM_VOLATILITY_NON_VOLATILE 0u
#define ARCHSEM_VOLATILITY_VOLATILE 1u
#define ARCHSEM_VOLATILITY_ADDRESS_DEPENDENT 2u
#define ARCHSEM_VOLATILITY_UNKNOWN 3u
#define ARCHSEM_VOLATILITY_OTHER 0xFFFFFFFFu

/* A conditional access happens only when `condition` is non-zero; a false
 * guard suppresses the access and its faults, or only the data transfer,
 * and a suppressed load yields `false_load`. */
#define ARCHSEM_MEMORY_GUARD_UNCONDITIONAL 0u
#define ARCHSEM_MEMORY_GUARD_CONDITIONAL 1u
#define ARCHSEM_MEMORY_GUARD_OTHER 0xFFFFFFFFu
#define ARCHSEM_FALSE_EFFECT_NONE 0u
#define ARCHSEM_FALSE_EFFECT_SUPPRESS_ACCESS_AND_FAULTS 1u
#define ARCHSEM_FALSE_EFFECT_SUPPRESS_TRANSFER_ONLY 2u
#define ARCHSEM_FALSE_EFFECT_UNKNOWN 3u
#define ARCHSEM_FALSE_EFFECT_OTHER 0xFFFFFFFFu
#define ARCHSEM_FALSE_LOAD_NOT_APPLICABLE 0u
#define ARCHSEM_FALSE_LOAD_ZERO 1u
#define ARCHSEM_FALSE_LOAD_ALL_ONES 2u
#define ARCHSEM_FALSE_LOAD_PRESERVE 3u
#define ARCHSEM_FALSE_LOAD_CONSTANT 4u
#define ARCHSEM_FALSE_LOAD_UNKNOWN 5u
#define ARCHSEM_FALSE_LOAD_OTHER 0xFFFFFFFFu
#define ARCHSEM_TRANSFER_MASK_ALL 0u
#define ARCHSEM_TRANSFER_MASK_CONSTANT 1u
#define ARCHSEM_TRANSFER_MASK_DYNAMIC 2u
#define ARCHSEM_TRANSFER_MASK_UNKNOWN 3u
#define ARCHSEM_TRANSFER_MASK_OTHER 0xFFFFFFFFu
/* Exclusive-monitor action (LOAD_EXCLUSIVE establishes, STORE_EXCLUSIVE
 * tests and clears). */
#define ARCHSEM_RESERVATION_NONE 0u
#define ARCHSEM_RESERVATION_ESTABLISH 1u
#define ARCHSEM_RESERVATION_TEST_AND_CLEAR 2u
#define ARCHSEM_RESERVATION_CLEAR 3u
#define ARCHSEM_RESERVATION_TEST 4u
#define ARCHSEM_RESERVATION_UNKNOWN 5u
#define ARCHSEM_RESERVATION_OTHER 0xFFFFFFFFu

#define ARCHSEM_AARCH64_ASIMD_ACCESS_PRESENT 1u
#define ARCHSEM_AARCH64_ASIMD_ACCESS_TAGCHECKED 2u
#define ARCHSEM_AARCH64_ASIMD_ACCESS_PAN_APPLIES 4u
#define ARCHSEM_AARCH64_ASIMD_ACCESS_STRUCTURED_OFFSET_PRESENT 8u
#define ARCHSEM_AARCH64_ASIMD_ACCESS_STRUCTURED_OFFSET_BYTES(value) (((value) >> 8) & 255u)

typedef struct archsem_memory_access {
    uint32_t struct_size;
    uint32_t access_class; /* ARCHSEM_ACCESS_CLASS_* */
    uint16_t vendor_class; /* ARCHSEM_ACCESS_CLASS_VENDOR */
    uint8_t structured_store_member_index; /* zero-based element within an AArch64 structured store */
    uint8_t structured_store_member_count; /* zero for other accesses */
    uint32_t alignment; /* ARCHSEM_ALIGNMENT_* */
    uint32_t alignment_boundary;
    uint32_t alignment_unit; /* ARCHSEM_ALIGNMENT_UNIT_* */
    uint32_t ordering;       /* ARCHSEM_MEMORY_ORDER_* */
    uint32_t atomicity;      /* ARCHSEM_ATOMICITY_* */
    uint32_t atomic_scope;   /* ARCHSEM_MEMORY_SCOPE_*, for atomic accesses */
    uint32_t atomic_shareability; /* ARCHSEM_SHAREABILITY_*, for atomic accesses */
    uint32_t volatility;     /* ARCHSEM_VOLATILITY_* */
    uint32_t guard;          /* ARCHSEM_MEMORY_GUARD_* */
    uint32_t false_effect;   /* ARCHSEM_FALSE_EFFECT_* */
    uint32_t false_load;     /* ARCHSEM_FALSE_LOAD_* */
    /* The guard: LOAD_COND/STORE_COND's condition input, an atomic or
     * exclusive event's predicate, or ARCHSEM_NO_VALUE. */
    archsem_value_id condition;
    uint32_t transfer_mask; /* ARCHSEM_TRANSFER_MASK_* */
    uint32_t reservation;   /* ARCHSEM_RESERVATION_* */
    /* One if the explicit read is excluded from preceding AArch64 DMB LD/DSB LD reads. */
    uint32_t aarch64_load_barrier_read_excluded;
    /* One for an explicit AArch64 LDNP read. */
    uint32_t aarch64_non_temporal_pair_read;
    /* ARCHSEM_AARCH64_ASIMD_ACCESS_* bits from the static descriptor. */
    uint32_t aarch64_asimd_access;
} archsem_memory_access;

const archsem_memory_access *archsem_fragment_node_memory(const archsem_fragment *fragment,
                                                          size_t node);

/* ── fences ── */

#define ARCHSEM_FENCE_KIND_MEMORY 0u
#define ARCHSEM_FENCE_KIND_INSTRUCTION_SYNCHRONIZATION 1u
#define ARCHSEM_FENCE_KIND_SPECULATION 2u
#define ARCHSEM_FENCE_KIND_COMBINED 3u
#define ARCHSEM_FENCE_KIND_CUSTOM 4u
#define ARCHSEM_FENCE_KIND_UNKNOWN 5u
#define ARCHSEM_FENCE_KIND_OTHER 0xFFFFFFFFu
#define ARCHSEM_FENCE_ACCESS_READS 0u
#define ARCHSEM_FENCE_ACCESS_WRITES 1u
#define ARCHSEM_FENCE_ACCESS_READS_AND_WRITES 2u
#define ARCHSEM_FENCE_ACCESS_INSTRUCTION_FETCH 3u
#define ARCHSEM_FENCE_ACCESS_ALL 4u
#define ARCHSEM_FENCE_ACCESS_CUSTOM 5u
#define ARCHSEM_FENCE_ACCESS_UNKNOWN 6u
#define ARCHSEM_FENCE_ACCESS_OTHER 0xFFFFFFFFu
#define ARCHSEM_FENCE_COMPLETION_ORDERING_ONLY 0u
#define ARCHSEM_FENCE_COMPLETION_COMPLETE_ACCESSES 1u
#define ARCHSEM_FENCE_COMPLETION_SYNCHRONIZE_INSTRUCTION_STREAM 2u
#define ARCHSEM_FENCE_COMPLETION_CUSTOM 3u
#define ARCHSEM_FENCE_COMPLETION_UNKNOWN 4u
#define ARCHSEM_FENCE_COMPLETION_AARCH64_DATA_SYNCHRONIZATION 5u
#define ARCHSEM_FENCE_COMPLETION_OTHER 0xFFFFFFFFu

#define ARCHSEM_AARCH64_DSB_MAINTENANCE_NOT_APPLICABLE 0u
#define ARCHSEM_AARCH64_DSB_MAINTENANCE_NONE 1u
#define ARCHSEM_AARCH64_DSB_MAINTENANCE_NON_SHAREABLE 2u
#define ARCHSEM_AARCH64_DSB_MAINTENANCE_INNER_SHAREABLE 3u
#define ARCHSEM_AARCH64_DSB_MAINTENANCE_OUTER_SHAREABLE 4u
#define ARCHSEM_AARCH64_DSB_MAINTENANCE_OTHER 0xFFFFFFFFu

#define ARCHSEM_AARCH64_DSB_XS_NOT_APPLICABLE 0u
/* Ordinary DSB requires XS=0 completion only when FEAT_XS, EL0/EL1,
 * IsHCRXEL2Enabled(), and HCRX_EL2.FnXS all hold. */
#define ARCHSEM_AARCH64_DSB_XS_BY_HCRX_EL2 1u
/* Explicit DSB nXS always selects XS=0 and requires FEAT_XS. */
#define ARCHSEM_AARCH64_DSB_XS_ZERO 2u
#define ARCHSEM_AARCH64_DSB_XS_OTHER 0xFFFFFFFFu

typedef struct archsem_fence_info {
    uint32_t struct_size;
    uint32_t kind;         /* ARCHSEM_FENCE_KIND_* */
    uint32_t ordering;     /* ARCHSEM_MEMORY_ORDER_* */
    uint32_t scope;        /* ARCHSEM_MEMORY_SCOPE_* */
    uint32_t shareability; /* ARCHSEM_SHAREABILITY_* */
    uint32_t access;       /* ARCHSEM_FENCE_ACCESS_*: what it orders */
    uint32_t completion;   /* ARCHSEM_FENCE_COMPLETION_* */
    uint32_t reserved;
    /* Fields present since ABI 1.10. Check struct_size before reading. */
    uint32_t aarch64_dsb_maintenance; /* ARCHSEM_AARCH64_DSB_MAINTENANCE_* */
    uint32_t aarch64_dsb_xs;          /* ARCHSEM_AARCH64_DSB_XS_* */
} archsem_fence_info;

const archsem_fence_info *archsem_fragment_node_fence(const archsem_fragment *fragment,
                                                      size_t node);

/* ── faults ── */

#define ARCHSEM_FAULT_TRIGGER_PRIVILEGED 0u
#define ARCHSEM_FAULT_TRIGGER_DIVIDE_BY_ZERO 1u
#define ARCHSEM_FAULT_TRIGGER_ALIGNMENT 2u
#define ARCHSEM_FAULT_TRIGGER_UNDEFINED 3u
#define ARCHSEM_FAULT_TRIGGER_PAGE 4u
#define ARCHSEM_FAULT_TRIGGER_SOFTWARE 5u
#define ARCHSEM_FAULT_TRIGGER_BREAKPOINT 6u
#define ARCHSEM_FAULT_TRIGGER_OVERFLOW 7u
#define ARCHSEM_FAULT_TRIGGER_OTHER 0xFFFFFFFFu
#define ARCHSEM_FAULT_CLASS_FAULT 0u
#define ARCHSEM_FAULT_CLASS_TRAP 1u
#define ARCHSEM_FAULT_CLASS_ABORT 2u
#define ARCHSEM_FAULT_CLASS_OTHER 0xFFFFFFFFu

/* A fault or trap: a FAULT or TRAP_IF node's, or one an intrinsic may
 * raise. */
typedef struct archsem_fault_info {
    uint32_t struct_size;
    uint32_t trigger;     /* ARCHSEM_FAULT_TRIGGER_* */
    uint32_t fault_class; /* ARCHSEM_FAULT_CLASS_*: restartable, reported after, abort */
    /* Raised when this value is non-zero (TRAP_IF's condition); NO_VALUE:
     * unconditionally. */
    archsem_value_id condition;
    const char *name; /* "#GP", "#DE", "#UD", ... */
} archsem_fault_info;

const archsem_fault_info *archsem_fragment_node_fault(const archsem_fragment *fragment,
                                                      size_t node);

/* ── choices ── */

/* An architecturally unspecified value: its kind and permitted domain. A
 * CHOICE node's record (archsem_fragment_node_choice) and a machine's choice
 * handler (archsem_machine_set_choice_handler) both use it. */
#define ARCHSEM_CHOICE_DOMAIN_ANY 0u
#define ARCHSEM_CHOICE_DOMAIN_MASKED 1u /* known_zero / known_one bits are fixed */
#define ARCHSEM_CHOICE_DOMAIN_RANGE 2u  /* min <= value <= max, unsigned */
#define ARCHSEM_CHOICE_DOMAIN_FINITE 3u /* one of values[0..value_count) */
#define ARCHSEM_CHOICE_DOMAIN_OTHER 0xFFFFFFFFu

#define ARCHSEM_CHOICE_KIND_UNSPECIFIED 0u
#define ARCHSEM_CHOICE_KIND_CONSTRAINED_UNPREDICTABLE 1u
#define ARCHSEM_CHOICE_KIND_IMPLEMENTATION_DEFINED 2u
#define ARCHSEM_CHOICE_KIND_ENVIRONMENT 3u
#define ARCHSEM_CHOICE_KIND_ENTROPY 4u
#define ARCHSEM_CHOICE_KIND_UNINITIALIZED 5u
#define ARCHSEM_CHOICE_KIND_OTHER 0xFFFFFFFFu

typedef struct archsem_choice_request {
    uint32_t kind;   /* ARCHSEM_CHOICE_KIND_* */
    uint32_t domain; /* ARCHSEM_CHOICE_DOMAIN_* */
    uint16_t bits;
    uint16_t reserved[3];
    const uint64_t *known_zero; /* MASKED */
    const uint64_t *known_one;  /* MASKED */
    const uint64_t *min;        /* RANGE */
    const uint64_t *max;        /* RANGE */
    const uint64_t *const *values; /* FINITE */
    uint32_t value_count;
    uint32_t limb_count; /* limbs behind every pointer above: ceil(bits / 64) */
    const char *detail;  /* the whole specification, rendered */
} archsem_choice_request;

/* How long a selection holds and which sites share it. */
#define ARCHSEM_CHOICE_SCOPE_FRESH_PER_OBSERVATION 0u
#define ARCHSEM_CHOICE_SCOPE_PRODUCED_VALUE 1u
#define ARCHSEM_CHOICE_SCOPE_INSTRUCTION_EXECUTION 2u
#define ARCHSEM_CHOICE_SCOPE_EXECUTION_SESSION 3u
#define ARCHSEM_CHOICE_SCOPE_MACHINE_PROFILE 4u
#define ARCHSEM_CHOICE_SCOPE_EXTERNALLY_SUPPLIED 5u
#define ARCHSEM_CHOICE_SCOPE_OTHER 0xFFFFFFFFu

/* A CHOICE node: the kind and permitted values (the record a choice handler
 * receives, with `detail` the whole specification rendered), plus its
 * identity and correlation. */
typedef struct archsem_choice_info {
    uint32_t struct_size;
    uint32_t id;    /* the choice's identity within the instruction */
    uint32_t scope; /* ARCHSEM_CHOICE_SCOPE_* */
    uint8_t has_correlation; /* sites with the same `correlation` select together */
    uint8_t persistent;      /* the selection outlives one instruction execution */
    uint8_t reserved[2];
    uint64_t correlation;
    archsem_choice_request request;
} archsem_choice_info;

const archsem_choice_info *archsem_fragment_node_choice(const archsem_fragment *fragment,
                                                        size_t node);

/* ── intrinsics ── */

/* Why an operation is opaque. */
#define ARCHSEM_OPAQUE_REASON_LEGACY_ADAPTER 0u
#define ARCHSEM_OPAQUE_REASON_MISSING_SEMANTIC_MODEL 1u
#define ARCHSEM_OPAQUE_REASON_BACKEND_FALLBACK 2u
#define ARCHSEM_OPAQUE_REASON_ARCHITECTURE_INTRINSIC 3u
#define ARCHSEM_OPAQUE_REASON_EXTERNAL_ENVIRONMENT 4u
#define ARCHSEM_OPAQUE_REASON_IMPLEMENTATION_DEFINED 5u
#define ARCHSEM_OPAQUE_REASON_PATTERN_OPAQUE 6u
#define ARCHSEM_OPAQUE_REASON_OTHER 0xFFFFFFFFu
/* What a register effect names: a slice or flag (`reg`), a whole storage
 * cell (`reg` with bits 0), or all registers / flags / state. */
#define ARCHSEM_OPAQUE_TARGET_SLICE 0u
#define ARCHSEM_OPAQUE_TARGET_FLAG 1u
#define ARCHSEM_OPAQUE_TARGET_STORAGE 2u
#define ARCHSEM_OPAQUE_TARGET_ALL_REGISTERS 3u
#define ARCHSEM_OPAQUE_TARGET_ALL_FLAGS 4u
#define ARCHSEM_OPAQUE_TARGET_ALL_STATE 5u
#define ARCHSEM_OPAQUE_TARGET_OTHER 0xFFFFFFFFu
/* CLOBBER is a conservative, unspecified change. */
#define ARCHSEM_OPAQUE_EFFECT_READ 0u
#define ARCHSEM_OPAQUE_EFFECT_WRITE 1u
#define ARCHSEM_OPAQUE_EFFECT_PRESERVED 2u
#define ARCHSEM_OPAQUE_EFFECT_UNDEFINED 3u
#define ARCHSEM_OPAQUE_EFFECT_CLOBBER 4u
#define ARCHSEM_OPAQUE_EFFECT_OTHER 0xFFFFFFFFu
#define ARCHSEM_OPAQUE_MEMORY_NONE 0u
#define ARCHSEM_OPAQUE_MEMORY_EVENTS 1u
#define ARCHSEM_OPAQUE_MEMORY_UNKNOWN 2u
#define ARCHSEM_OPAQUE_MEMORY_OTHER 0xFFFFFFFFu
#define ARCHSEM_OPAQUE_FAULTS_NONE 0u
#define ARCHSEM_OPAQUE_FAULTS_MAY 1u
#define ARCHSEM_OPAQUE_FAULTS_UNKNOWN 2u
#define ARCHSEM_OPAQUE_FAULTS_OTHER 0xFFFFFFFFu
#define ARCHSEM_OPAQUE_CONTROL_FALLTHROUGH 0u
#define ARCHSEM_OPAQUE_CONTROL_NO_RETURN 1u
#define ARCHSEM_OPAQUE_CONTROL_DIRECT_JUMP 2u
#define ARCHSEM_OPAQUE_CONTROL_INDIRECT_JUMP 3u
#define ARCHSEM_OPAQUE_CONTROL_DIRECT_CALL 4u
#define ARCHSEM_OPAQUE_CONTROL_INDIRECT_CALL 5u
#define ARCHSEM_OPAQUE_CONTROL_RETURN 6u
#define ARCHSEM_OPAQUE_CONTROL_UNKNOWN 7u
#define ARCHSEM_OPAQUE_CONTROL_OTHER 0xFFFFFFFFu
#define ARCHSEM_MEMORY_EVENT_READ 0u
#define ARCHSEM_MEMORY_EVENT_WRITE 1u
#define ARCHSEM_MEMORY_EVENT_READ_MODIFY_WRITE 2u
#define ARCHSEM_MEMORY_EVENT_COMPARE_EXCHANGE 3u
#define ARCHSEM_MEMORY_EVENT_LOAD_EXCLUSIVE 4u
#define ARCHSEM_MEMORY_EVENT_STORE_EXCLUSIVE 5u
#define ARCHSEM_MEMORY_EVENT_CACHE_OR_PREFETCH 6u
#define ARCHSEM_MEMORY_EVENT_OPAQUE 7u
#define ARCHSEM_MEMORY_EVENT_OTHER 0xFFFFFFFFu

typedef struct archsem_intrinsic_register_effect {
    uint32_t target; /* ARCHSEM_OPAQUE_TARGET_* */
    uint32_t effect; /* ARCHSEM_OPAQUE_EFFECT_* */
    archsem_register reg;
    archsem_value_id value; /* WRITE: the value written, or NO_VALUE */
    uint32_t write_policy;  /* WRITE: ARCHSEM_WRITE_POLICY_* */
} archsem_intrinsic_register_effect;

typedef struct archsem_intrinsic_memory_event {
    uint32_t kind;            /* ARCHSEM_MEMORY_EVENT_* */
    archsem_value_id address; /* or NO_VALUE */
    uint16_t address_bits;    /* 0 when not exactly known */
    uint16_t data_bits;       /* 0 when not exactly known */
    uint16_t vendor_space;
    uint8_t space;     /* ARCHSEM_ADDRESS_SPACE_* (OTHER: unknown) */
    uint8_t may_fault; /* ARCHSEM_MAY_FAULT_* */
    uint8_t endian;    /* ARCHSEM_ENDIAN_* */
    uint8_t reserved[3];
    uint32_t access_class; /* ARCHSEM_ACCESS_CLASS_* */
    uint32_t ordering;     /* ARCHSEM_MEMORY_ORDER_* */
    uint32_t atomicity;    /* ARCHSEM_ATOMICITY_* */
    uint32_t volatility;   /* ARCHSEM_VOLATILITY_* */
} archsem_intrinsic_memory_event;

/* An INTRINSIC node's structured descriptor. Floating-point intrinsics
 * (fp.*) also have archsem_fragment_node_fp. */
typedef struct archsem_intrinsic_info {
    uint32_t struct_size;
    uint32_t revision; /* the semantic contract revision of `name` */
    const char *name;  /* = the node's op_name */
    uint32_t reason;   /* ARCHSEM_OPAQUE_REASON_* */
    uint32_t memory;   /* ARCHSEM_OPAQUE_MEMORY_*; EVENTS lists them */
    uint32_t faults;   /* ARCHSEM_OPAQUE_FAULTS_*; MAY lists them */
    uint32_t control;  /* ARCHSEM_OPAQUE_CONTROL_* */
    uint8_t is_volatile; /* must not be removed, duplicated, or reordered */
    uint8_t may_fault;   /* ARCHSEM_MAY_FAULT_*: a listed fault or memory event may fault */
    uint8_t reserved[2];
    uint32_t register_count;
    const archsem_intrinsic_register_effect *registers;
    uint32_t memory_event_count;
    uint32_t fault_count;
    const archsem_intrinsic_memory_event *memory_events;
    const archsem_fault_info *fault_list;
    uint64_t control_target;        /* DIRECT_JUMP / DIRECT_CALL */
    archsem_value_id control_value; /* INDIRECT_JUMP / INDIRECT_CALL / RETURN, or NO_VALUE */
    uint32_t reserved2;
} archsem_intrinsic_info;

const archsem_intrinsic_info *archsem_fragment_node_intrinsic(const archsem_fragment *fragment,
                                                              size_t node);

/* ─── functions ─────────────────────────────────────────────────────────── */

/* archsem_lift_function flags. */
/* On a discovery failure, also return the diagnostic snapshot of what was
 * lifted. It reports itself incomplete and may contain placeholder blocks.
 * When discovery succeeds but optimization fails, return the function as the
 * passes before the failing one left it (complete, partially optimized). */
#define ARCHSEM_FUNCTION_KEEP_PARTIAL (1u << 0)
/*
 * Canonicalize a complete function's CFG (after optimization, if any): jumps
 * through empty blocks are threaded, and a block whose only predecessor ends
 * in a plain jump to it is merged into that predecessor (its fragments are
 * appended, so terminator values index the merged fragment list). Merged
 * blocks disappear; the survivors keep their ids and start addresses, and the
 * entry block is kept. A CFG with any indirect jump, call, or branch target
 * is left as is: every block may be re-entered. Minor version 1.
 */
#define ARCHSEM_FUNCTION_CANONICALIZE_CFG (1u << 1)
#define ARCHSEM_FUNCTION_KNOWN_FLAGS \
    (ARCHSEM_FUNCTION_KEEP_PARTIAL | ARCHSEM_FUNCTION_CANONICALIZE_CFG)

#define ARCHSEM_TARGET_BLOCK 1u    /* block */
#define ARCHSEM_TARGET_DIRECT 2u   /* address outside the image */
#define ARCHSEM_TARGET_INDIRECT 3u /* value, when known */

/* A value produced by fragment `fragment` of the same block. */
typedef struct archsem_block_value {
    uint32_t fragment; /* 0xFFFFFFFF when absent */
    archsem_value_id value;
} archsem_block_value;

typedef struct archsem_cfg_target {
    uint32_t kind; /* ARCHSEM_TARGET_* */
    uint32_t block;
    uint64_t address;
    archsem_block_value value;
} archsem_cfg_target;

/*
 * Terminator kinds and their `targets`:
 *  JUMP             [target]
 *  BRANCH           [taken, fallthrough]; condition
 *  SWITCH           [case 0 .. case n-1, default]; condition = selector;
 *                   case_values[0..n) (low 64 bits of each case)
 *  CALL             [target] or [target, continuation]
 *  RETURN           []; condition = return target value, when known
 *  TRAP             []; detail = fault name
 *  CONDITIONAL_TRAP [fallthrough]; condition; detail = fault name
 *  STOP             []; detail = reason
 *  REPEAT           [continuation]
 *  UNREACHABLE      []
 */
#define ARCHSEM_TERM_JUMP 0u
#define ARCHSEM_TERM_BRANCH 1u
#define ARCHSEM_TERM_SWITCH 2u
#define ARCHSEM_TERM_CALL 3u
#define ARCHSEM_TERM_RETURN 4u
#define ARCHSEM_TERM_TRAP 5u
#define ARCHSEM_TERM_CONDITIONAL_TRAP 6u
#define ARCHSEM_TERM_STOP 7u
#define ARCHSEM_TERM_REPEAT 8u
#define ARCHSEM_TERM_UNREACHABLE 9u
#define ARCHSEM_TERM_OTHER 0xFFFFFFFFu

typedef struct archsem_terminator {
    uint32_t kind; /* ARCHSEM_TERM_* */
    uint32_t target_count;
    const archsem_cfg_target *targets;
    archsem_block_value condition;
    const uint64_t *case_values;
    const char *detail;
} archsem_terminator;

/* An edge taken when a fragment of the block faults. */
typedef struct archsem_exceptional_edge {
    uint32_t target_block;
    uint32_t reserved;
    const char *detail;
} archsem_exceptional_edge;

/*
 * A basic block. The discovery driver does not coalesce straight-line code,
 * so a block usually holds one instruction (unless the function was lifted or
 * optimized with CFG canonicalization); an expanded repeat body holds its
 * body and latch fragments.
 */
typedef struct archsem_block {
    uint32_t id;
    uint32_t fragment_count;
    uint64_t start_address;
    const archsem_fragment *const *fragments; /* borrowed from the function */
    archsem_terminator terminator;
    const archsem_exceptional_edge *exceptional_edges;
    uint32_t exceptional_edge_count;
    uint32_t reserved;
} archsem_block;

typedef struct archsem_function archsem_function;

/*
 * Discover and lift every instruction reachable from `entry` within the image
 * [base, base + len). Edges leaving the image become ARCHSEM_TARGET_DIRECT
 * targets rather than being followed.
 */
archsem_status archsem_lift_function(const archsem_lifter *lifter, const uint8_t *image,
                                     size_t len, uint64_t base, uint64_t entry, uint32_t flags,
                                     archsem_function **out, archsem_error **error);

/* Copy `len` bytes at `address` into `out`; return non-zero when every byte
 * was readable. Must not unwind (throw) into archsem. */
typedef int (*archsem_read_fn)(void *context, uint64_t address, uint8_t *out, size_t len);

/* Code to discover: a byte buffer at `base`, or (when `read` is set) a reader
 * callback over a sparse address space. */
typedef struct archsem_image {
    uint32_t struct_size;
    uint32_t reserved;
    const uint8_t *bytes;
    size_t len;
    uint64_t base;
    archsem_read_fn read;
    void *context;
} archsem_image;

/* CFG discovery options. Every zero field selects its default. */
typedef struct archsem_discovery_options {
    uint32_t struct_size;
    uint32_t flags; /* ARCHSEM_FUNCTION_* */
    /* Extra block entries no normal edge reaches (exception handlers, ...). */
    const uint64_t *additional_entries;
    size_t additional_entry_count;
    /* Only instructions starting in [scope_start, scope_end) are decoded;
     * edges leaving the scope become ARCHSEM_TARGET_DIRECT. Both zero: the
     * buffer's range, or unbounded for a reader callback. */
    uint64_t scope_start;
    uint64_t scope_end;
    uint64_t max_instructions; /* default 100000 */
    uint64_t max_blocks;       /* default 100000 */
    uint64_t max_total_bytes;  /* default: buffer length, or 16 MiB */
    uint64_t max_switch_cases; /* default 16384 */
    /* Optimize this function with these settings instead of the lifter's
     * (even when the lifter does not optimize). Minor version 1. */
    const archsem_optimize_options *optimize;
    /* extra_scope_count further [start, end) pairs (two uint64_t each) that
     * decoding may enter besides [scope_start, scope_end), such as a
     * function's out-of-line chunks. Ignored without a scope. Minor 2. */
    const uint64_t *extra_scopes;
    size_t extra_scope_count;
} archsem_discovery_options;

/* archsem_lift_function with full control. `options` may be NULL. */
archsem_status archsem_discover_function(const archsem_lifter *lifter,
                                         const archsem_image *image, uint64_t entry,
                                         const archsem_discovery_options *options,
                                         archsem_function **out, archsem_error **error);
void archsem_function_free(archsem_function *function);

/* Non-zero when discovery finished and the CFG is closed. */
int archsem_function_is_complete(const archsem_function *function);
uint32_t archsem_function_entry_block(const archsem_function *function);
/* Every block, in ascending id order. */
const archsem_block *archsem_function_blocks(const archsem_function *function, size_t *count);
/* The block with `id`, or NULL. */
const archsem_block *archsem_function_find_block(const archsem_function *function, uint32_t id);

/* Optimize a copy of a complete function (ARCHSEM_STATUS_INCOMPLETE
 * otherwise) with `options` (NULL: the defaults). The input is unchanged and
 * may itself be optimized already. Minor version 1. */
archsem_status archsem_function_optimize(const archsem_function *function,
                                         const archsem_optimize_options *options,
                                         archsem_function **out, archsem_error **error);
/* Run the fragment passes of `options` (NULL: the defaults) over a copy of a
 * fragment, owned or borrowed from a function. Free the result with
 * archsem_fragment_free. Minor version 1. */
archsem_status archsem_fragment_optimize(const archsem_fragment *fragment,
                                         const archsem_optimize_options *options,
                                         archsem_fragment **out, archsem_error **error);

/* ─── analyses ──────────────────────────────────────────────────────────── */

/*
 * Node indices here are positions in archsem_fragment_nodes(); the index equal
 * to the node count stands for the fragment's terminal control.
 */

/* Why `target` is ordered after `source`. Slice-edge bit (1u << kind)
 * selects each kind in archsem_fragment_backward_slice. */
#define ARCHSEM_DEP_VALUE 0u             /* consumes `value` */
#define ARCHSEM_DEP_ADDRESS 1u           /* uses `value` as an address */
#define ARCHSEM_DEP_CONTROL_PREDICATE 2u /* `value` decides whether it happens */
#define ARCHSEM_DEP_INDIRECT_TARGET 3u   /* `value` is its control target */
#define ARCHSEM_DEP_REGISTER_SLICE 4u    /* reads `reg`, which source wrote */
#define ARCHSEM_DEP_FLAG 5u              /* reads flag `reg`, which source wrote */
#define ARCHSEM_DEP_MEMORY_VERSION 6u    /* memory ordering between accesses */
#define ARCHSEM_DEP_EFFECT_ORDER 7u
#define ARCHSEM_DEP_FAULT_ORDER 8u
#define ARCHSEM_DEP_REGISTER_INDEX 9u    /* `value` selects an indexed register */
#define ARCHSEM_DEP_OTHER 0xFFFFFFFFu
/* `source` for a dependency on instruction entry (initial state). */
#define ARCHSEM_DEP_ENTRY 0xFFFFFFFFu

typedef struct archsem_dependency {
    uint32_t source; /* node index or ARCHSEM_DEP_ENTRY */
    uint32_t target; /* node index */
    uint32_t kind;   /* ARCHSEM_DEP_* */
    archsem_value_id value;
    uint8_t declared; /* stated by the semantics rather than derived */
    uint8_t reserved[7];
    archsem_register reg;
} archsem_dependency;

/* The fragment's dependency graph. Cached; owned by the fragment. */
archsem_status archsem_fragment_dependencies(const archsem_fragment *fragment,
                                             const archsem_dependency **out, size_t *count,
                                             archsem_error **error);

#define ARCHSEM_SLICE_VALUE (1u << 0)
#define ARCHSEM_SLICE_ADDRESS (1u << 1)
#define ARCHSEM_SLICE_CONTROL_PREDICATE (1u << 2)
#define ARCHSEM_SLICE_INDIRECT_TARGET (1u << 3)
#define ARCHSEM_SLICE_REGISTER_SLICE (1u << 4)
#define ARCHSEM_SLICE_FLAG (1u << 5)
#define ARCHSEM_SLICE_MEMORY_VERSION (1u << 6)
#define ARCHSEM_SLICE_EFFECT_ORDER (1u << 7)
#define ARCHSEM_SLICE_FAULT_ORDER (1u << 8)
#define ARCHSEM_SLICE_REGISTER_INDEX (1u << 9)
#define ARCHSEM_SLICE_ALL ((1u << 10) - 1)

/*
 * Everything the roots (nodes and/or values) depend on through the selected
 * edge kinds. `node_mask` (node count + 1 bytes) and `value_mask` (value
 * count bytes) receive 1 per member; either may be NULL.
 */
archsem_status archsem_fragment_backward_slice(const archsem_fragment *fragment,
                                               const uint32_t *root_nodes,
                                               size_t root_node_count,
                                               const archsem_value_id *root_values,
                                               size_t root_value_count, uint32_t edge_kinds,
                                               uint8_t *node_mask, uint8_t *value_mask,
                                               archsem_error **error);

/* SHA-256 semantic-definition fingerprints (32 bytes): equal for equal
 * semantics, independent of address and encoding. */
archsem_status archsem_fragment_fingerprint(const archsem_fragment *fragment, uint8_t *out,
                                            archsem_error **error);
archsem_status archsem_function_fingerprint(const archsem_function *function, uint8_t *out,
                                            archsem_error **error);

/* What a lift-instance fingerprint adds to what the lift recorded itself
 * (architecture, decode context, address, exact bytes). */
typedef struct archsem_instance_key {
    uint32_t struct_size; /* sizeof(archsem_instance_key) */
    uint32_t specification_revision;
    const char *specification; /* e.g. "intel-sdm"; required */
    const uint8_t *code_epoch; /* the code's version (build id, snapshot hash); NULL for none */
    size_t code_epoch_len;
} archsem_instance_key;

/* SHA-256 lift-instance fingerprints (32 bytes): identify this exact lift
 * (placement, bytes, decode context, specification, code epoch) together
 * with its semantics. A fragment of a function also carries its
 * function-relative instruction group, so it differs from the same
 * instruction lifted alone. ARCHSEM_STATUS_UNSUPPORTED if the lift
 * recorded no instruction origin. */
archsem_status archsem_fragment_instance_fingerprint(const archsem_fragment *fragment,
                                                     const archsem_instance_key *key,
                                                     uint8_t *out, archsem_error **error);
archsem_status archsem_function_instance_fingerprint(const archsem_function *function,
                                                     const archsem_instance_key *key,
                                                     uint8_t *out, archsem_error **error);

/* Register SSA over a function. */
typedef struct archsem_register_ssa archsem_register_ssa;

#define ARCHSEM_SSA_DEF_ENTRY 0u   /* the register's value on function entry */
#define ARCHSEM_SSA_DEF_RESET 1u   /* re-established on an edge (call return, unwind) */
#define ARCHSEM_SSA_DEF_WRITE 2u   /* written by (block, fragment, node) */
#define ARCHSEM_SSA_DEF_CLOBBER 3u /* clobbered by an opaque operation there */
#define ARCHSEM_SSA_DEF_PHI 4u     /* merged at `block` */
#define ARCHSEM_SSA_DEF_PRECISE_LOAD_FAULT 5u /* UNKNOWN on the fault's exceptional edge */
#define ARCHSEM_SSA_DEF_OTHER 0xFFFFFFFFu

#define ARCHSEM_SSA_EDGE_ENTRY 0u
#define ARCHSEM_SSA_EDGE_NORMAL 1u
#define ARCHSEM_SSA_EDGE_CALL_RETURN 2u
#define ARCHSEM_SSA_EDGE_UNWIND 3u
#define ARCHSEM_SSA_EDGE_OTHER 0xFFFFFFFFu

#define ARCHSEM_SSA_USE_READ 0u  /* `value` is what the read sees */
#define ARCHSEM_SSA_USE_WRITE 1u /* `value` is defined; `prior` is replaced */

typedef struct archsem_ssa_value {
    archsem_register reg; /* the parent register */
    uint32_t def;         /* ARCHSEM_SSA_DEF_* */
    uint32_t block;
    uint32_t fragment; /* writes/clobbers; else 0xFFFFFFFF */
    uint32_t node;     /* writes/clobbers; else 0xFFFFFFFF */
} archsem_ssa_value;

typedef struct archsem_ssa_phi_input {
    uint32_t from_block; /* 0xFFFFFFFF for function entry */
    uint32_t kind;       /* ARCHSEM_SSA_EDGE_* */
    uint32_t value;
    uint32_t reserved;
} archsem_ssa_phi_input;

typedef struct archsem_ssa_phi {
    uint32_t block;
    uint32_t output;
    uint32_t input_count;
    uint32_t reserved;
    const archsem_ssa_phi_input *inputs;
} archsem_ssa_phi;

typedef struct archsem_ssa_use {
    uint32_t kind; /* ARCHSEM_SSA_USE_* */
    uint32_t block;
    uint32_t fragment;
    uint32_t node;
    uint32_t value;
    uint32_t prior; /* writes: the value replaced, or ARCHSEM_NO_VALUE */
} archsem_ssa_use;

archsem_status archsem_function_register_ssa(const archsem_function *function,
                                             archsem_register_ssa **out, archsem_error **error);
void archsem_register_ssa_free(archsem_register_ssa *ssa);
/* Indexed by SSA value id. */
const archsem_ssa_value *archsem_register_ssa_values(const archsem_register_ssa *ssa,
                                                     size_t *count);
const archsem_ssa_phi *archsem_register_ssa_phis(const archsem_register_ssa *ssa, size_t *count);
/* Every register read and write, in (block, fragment, node) order. */
const archsem_ssa_use *archsem_register_ssa_uses(const archsem_register_ssa *ssa, size_t *count);

/*
 * Conservative memory SSA over a function. Memory is split into classes, each
 * with its own version chain: by default one class (0) covers all of memory.
 * A caller can partition memory by classifying every access; the analysis
 * trusts the partition without checking it and records its label. Calls,
 * fences, and intrinsics touch every class.
 */
typedef struct archsem_memory_ssa archsem_memory_ssa;

#define ARCHSEM_MEMORY_DEF_ENTRY 0u            /* the class's contents on entry */
#define ARCHSEM_MEMORY_DEF_EVENT 1u            /* written/ordered by (block, fragment, node) */
#define ARCHSEM_MEMORY_DEF_CALL 2u             /* clobbered by the call ending `block` */
#define ARCHSEM_MEMORY_DEF_PHI 3u              /* merged at `block` */
#define ARCHSEM_MEMORY_DEF_PERMITTED_SUBSET 4u /* an unknown permitted subset of stores
                                                  became visible (not an exact version) */
#define ARCHSEM_MEMORY_DEF_UNKNOWN_IF_NONFAULTING 5u /* nonfaulting units of candidate stores
                                                        may have arbitrary values */
#define ARCHSEM_MEMORY_DEF_OTHER 0xFFFFFFFFu

#define ARCHSEM_MEMORY_AT_READ 0u        /* the version the access reads */
#define ARCHSEM_MEMORY_AT_WRITE 1u       /* the version the access defines */
#define ARCHSEM_MEMORY_AT_CALL_INPUT 2u  /* visible to the callee ending `block` */
#define ARCHSEM_MEMORY_AT_CALL_OUTPUT 3u /* returned by it */
#define ARCHSEM_MEMORY_AT_BLOCK_ENTRY 4u
#define ARCHSEM_MEMORY_AT_BLOCK_EXIT 5u
/* On the exceptional edge of (block, fragment, node): either exactly EXACT,
 * or a KNOWN baseline and opaque SUCCESSOR versions. A SUCCESSOR definition
 * distinguishes optional store effects from arbitrary values in nonfaulting
 * units. The latter can include units of the store that reported the fault. */
#define ARCHSEM_MEMORY_AT_EXCEPTIONAL_EXACT 6u
#define ARCHSEM_MEMORY_AT_EXCEPTIONAL_KNOWN 7u
#define ARCHSEM_MEMORY_AT_EXCEPTIONAL_SUCCESSOR 8u

#define ARCHSEM_MEMORY_REQUEST_LOAD 0u
#define ARCHSEM_MEMORY_REQUEST_CONDITIONAL_LOAD 1u
#define ARCHSEM_MEMORY_REQUEST_STORE 2u
#define ARCHSEM_MEMORY_REQUEST_CONDITIONAL_STORE 3u
#define ARCHSEM_MEMORY_REQUEST_ATOMIC_RMW 4u
#define ARCHSEM_MEMORY_REQUEST_ATOMIC_COMPARE_EXCHANGE 5u
#define ARCHSEM_MEMORY_REQUEST_LOAD_EXCLUSIVE 6u
#define ARCHSEM_MEMORY_REQUEST_STORE_EXCLUSIVE 7u
#define ARCHSEM_MEMORY_REQUEST_FAULT_REPORTING_LOAD 8u
#define ARCHSEM_MEMORY_REQUEST_OTHER 0xFFFFFFFFu

typedef struct archsem_memory_value {
    uint32_t def; /* ARCHSEM_MEMORY_DEF_* */
    uint32_t class_id;
    uint32_t block;    /* 0xFFFFFFFF for entry versions */
    uint32_t fragment; /* events/permitted subsets; else 0xFFFFFFFF */
    uint32_t node;     /* events/permitted subsets; else 0xFFFFFFFF */
} archsem_memory_value;

typedef struct archsem_memory_state {
    uint32_t point; /* ARCHSEM_MEMORY_AT_* */
    uint32_t block;
    uint32_t fragment; /* accesses and exceptional edges; else 0xFFFFFFFF */
    uint32_t node;     /* accesses and exceptional edges; else 0xFFFFFFFF */
    uint32_t class_id;
    uint32_t value;
} archsem_memory_state;

typedef struct archsem_memory_phi {
    uint32_t block;
    uint32_t class_id;
    uint32_t output;
    uint32_t input_count;
    const archsem_ssa_phi_input *inputs;
} archsem_memory_phi;

typedef struct archsem_memory_mutation {
    /* The exceptional event. */
    uint32_t block;
    uint32_t fragment;
    uint32_t node;
    uint32_t order; /* authored position among the candidate stores */
    /* A store footprint and one class it touches. Inspect the class's
     * SUCCESSOR definition to distinguish optional writes from UNKNOWN
     * values in the nonfaulting units of that footprint. */
    uint32_t mutation_block;
    uint32_t mutation_fragment;
    uint32_t mutation_node;
    uint32_t class_id;
} archsem_memory_mutation;

typedef struct archsem_memory_request_event {
    uint32_t kind; /* ARCHSEM_MEMORY_REQUEST_* */
    uint32_t block;
    uint32_t fragment;
    uint32_t node; /* the node's `memory` describes the access */
} archsem_memory_request_event;

/* Write up to `capacity` classes `event` touches into `classes`; return how
 * many. Returning 0 means unclassified: the access touches every class. A
 * class outside the partition fails the analysis. Must not unwind. */
typedef size_t (*archsem_memory_classify_fn)(void *context,
                                             const archsem_memory_request_event *event,
                                             uint32_t *classes, size_t capacity);

typedef struct archsem_memory_partition {
    uint32_t struct_size; /* sizeof(archsem_memory_partition) */
    uint32_t reserved;
    const char *label; /* names the assumption or proof; required */
    const uint32_t *classes;
    size_t class_count; /* at least 1 */
    archsem_memory_classify_fn classify; /* NULL: every access is unclassified */
    void *context;
} archsem_memory_partition;

/* `partition` may be NULL for the whole-space default. */
archsem_status archsem_function_memory_ssa(const archsem_function *function,
                                           const archsem_memory_partition *partition,
                                           archsem_memory_ssa **out, archsem_error **error);
void archsem_memory_ssa_free(archsem_memory_ssa *ssa);
/* The partition's label, or NULL for the whole-space default. */
const char *archsem_memory_ssa_label(const archsem_memory_ssa *ssa);
/* Ascending. */
const uint32_t *archsem_memory_ssa_classes(const archsem_memory_ssa *ssa, size_t *count);
/* Indexed by version id. */
const archsem_memory_value *archsem_memory_ssa_values(const archsem_memory_ssa *ssa,
                                                      size_t *count);
/* By block, and in program order within it: the entry state, the accesses
 * (by fragment, node, point, class), then the call and exit states. */
const archsem_memory_state *archsem_memory_ssa_states(const archsem_memory_ssa *ssa,
                                                      size_t *count);
/* Grouped by block, ordered by class within it. */
const archsem_memory_phi *archsem_memory_ssa_phis(const archsem_memory_ssa *ssa, size_t *count);
const archsem_memory_mutation *archsem_memory_ssa_mutations(const archsem_memory_ssa *ssa,
                                                            size_t *count);

/* ─── other frontends ──────────────────────────────────────────────────── */

/* EVM bytecode. Lifts a whole code object (runtime or init code) to a CFG;
 * jump targets come from archsem's value-set analysis. The EVM stack is
 * modeled as memory; registers are "sp", "msize", "caller", "callvalue", ... */
#define ARCHSEM_EVM_FORK_FRONTIER 0u
#define ARCHSEM_EVM_FORK_HOMESTEAD 1u
#define ARCHSEM_EVM_FORK_BYZANTIUM 2u
#define ARCHSEM_EVM_FORK_CONSTANTINOPLE 3u
#define ARCHSEM_EVM_FORK_ISTANBUL 4u
#define ARCHSEM_EVM_FORK_LONDON 5u
#define ARCHSEM_EVM_FORK_PARIS 6u
#define ARCHSEM_EVM_FORK_SHANGHAI 7u
#define ARCHSEM_EVM_FORK_CANCUN 8u
#define ARCHSEM_EVM_FORK_PRAGUE 9u
#define ARCHSEM_EVM_FORK_OSAKA 10u

/* `flags`: ARCHSEM_FUNCTION_*. */
archsem_status archsem_lift_evm(const uint8_t *code, size_t len, uint32_t fork, uint32_t flags,
                                archsem_function **out, archsem_error **error);

/* .NET CIL. A module is an owned copy of a PE image (.dll/.exe); methods are
 * numbered 1..count by their MethodDef row. Lifted methods include their
 * exception handlers and exceptional edges; registers are "stack0",
 * "arg0", "loc0", "sp", "exception", "ret", ... */
typedef struct archsem_cil_module archsem_cil_module;

archsem_status archsem_cil_module_open(const uint8_t *image, size_t len,
                                       archsem_cil_module **out, archsem_error **error);
void archsem_cil_module_free(archsem_cil_module *module);
uint32_t archsem_cil_method_count(const archsem_cil_module *module);
/* Owned by the module; NULL for an unknown id. */
const char *archsem_cil_method_name(const archsem_cil_module *module, uint32_t id);
/* The first method with this name, or 0. */
uint32_t archsem_cil_find_method(const archsem_cil_module *module, const char *name);
/* The entry point's method id, or 0. */
uint32_t archsem_cil_entry_point(const archsem_cil_module *module);
/* `pointer_bits`: 32 or 64, or 0 for the image's own requirement (else 64).
 * `flags`: ARCHSEM_FUNCTION_*. */
archsem_status archsem_lift_cil_method(const archsem_cil_module *module, uint32_t id,
                                       uint32_t pointer_bits, uint32_t flags,
                                       archsem_function **out, archsem_error **error);

/* WebAssembly. A module is validated with every standardized proposal and
 * owns a copy of its bytes. Functions are numbered by the module's function
 * index space (imports first); imported functions have no body. Addresses are
 * byte offsets in the module. Registers are "local0" (parameters first),
 * "stack3", "global1", "sp", and "link"; a `call` exits with the callee's
 * function index as its direct target, and `call_indirect`/`br_table`
 * targets stay opaque. */
typedef struct archsem_wasm_module archsem_wasm_module;

archsem_status archsem_wasm_module_open(const uint8_t *bytes, size_t len,
                                        archsem_wasm_module **out, archsem_error **error);
void archsem_wasm_module_free(archsem_wasm_module *module);
uint32_t archsem_wasm_function_count(const archsem_wasm_module *module);
/* The name-section name ("" without one), or NULL out of range. */
const char *archsem_wasm_function_name(const archsem_wasm_module *module, uint32_t index);
int archsem_wasm_function_is_imported(const archsem_wasm_module *module, uint32_t index);
/* `flags`: ARCHSEM_FUNCTION_*. */
archsem_status archsem_lift_wasm_function(const archsem_wasm_module *module, uint32_t index,
                                          uint32_t flags, archsem_function **out,
                                          archsem_error **error);

/* Lua/LuaJIT binary chunks (Lua 5.1-5.4 and both fLUA LuaJIT 2.1 dialects).
 * Owns a copy of the bytes. Functions are numbered by prototype inventory;
 * Debug line/local metadata is checked across nested prototypes before
 * module publication, with shared inventory/string admission budgets.
 * use root_index rather than assuming zero. Serialized operations use chunk
 * byte offsets; scalar dispatch helpers use a separate logical address range.
 * "modulo" is a 128-bit system temporary (bank 7, cid 3) holding a remainder
 * and divisor across scalar helper blocks; preserve it until that operation ends.
 * "power" is a 128-bit system temporary (bank 7, cid 4) holding converted
 * power operands across Lua 5.4's exponent test and selected square/library row.
 * "compare" is a 128-bit system temporary (bank 7, cid 5) holding mixed
 * comparison integer/float operands; "compare_round" is a 64-bit system
 * temporary (cid 6) holding a rounded float. Both are initialized before use;
 * preserve them across the selected comparison helper blocks.
 * "frame" and "link" are 64-bit activation registers. "loop_limit" is a
 * compiler-owned 64-bit helper temporary (bank 7, system role, cid 2), written
 * before use within a normalized FORPREP; preserve it between helper blocks.
 * Frame slots are 16-byte
 * abstract boxed values. Dynamic operations retain opaque runtime contracts;
 * this is not a Lua interpreter or a complete bytecode verifier. */
typedef struct archsem_lua_module archsem_lua_module;
archsem_status archsem_lua_module_open(const uint8_t *bytes, size_t len,
                                      archsem_lua_module **out, archsem_error **error);
void archsem_lua_module_free(archsem_lua_module *module);
uint32_t archsem_lua_function_count(const archsem_lua_module *module);
/* UINT32_MAX for a NULL module. */
uint32_t archsem_lua_root_index(const archsem_lua_module *module);
/* Source filename, "" when absent, NULL out of range; owned by the module. */
const char *archsem_lua_function_source(const archsem_lua_module *module, uint32_t index);
/* Original instruction's debug line, or NO_SOURCE_LINE for null/invalid index,
 * absent line data, unaligned/out-of-prototype address. origin is an absolute
 * serialized chunk address; synthetic ASEM helpers require their original PC.
 * Zero is a valid line. Owned metadata stays valid until module free. */
uint32_t archsem_lua_function_line(const archsem_lua_module *module, uint32_t index,
                                  uint64_t origin);
/* Original bytes for runtime constant/prototype resolution; owned by module.
 * NULL/length zero for a NULL module; `len` may be NULL. */
const uint8_t *archsem_lua_module_bytes(const archsem_lua_module *module, size_t *len);
/* `flags`: ARCHSEM_FUNCTION_*. Calls summarize their invocation and continue;
 * tail calls and returns exit through this activation's link register. */
archsem_status archsem_lift_lua_function(const archsem_lua_module *module, uint32_t index,
                                       uint32_t flags, archsem_function **out,
                                       archsem_error **error);
/* Original interpreter word saved for a patched LuaJIT trace ID. */
typedef struct archsem_lua_trace_start {
    uint16_t trace_id;
    uint32_t start_word;
} archsem_lua_trace_start;
/* Restore a captured LuaJIT prototype's I/J loop patches before lifting.
 * `traces` may be NULL only when `trace_count` is zero. The function uses the
 * module's constants, captures and frame metadata. Native traces/side exits
 * are not executed. */
archsem_status archsem_lift_lua_function_restored(
    const archsem_lua_module *module, uint32_t index,
    const archsem_lua_trace_start *traces, size_t trace_count, uint32_t flags,
    archsem_function **out, archsem_error **error);
/* Minor version 8. Also validate the live PC-zero function header, which LuaJIT omits from
 * serialized prototypes. J headers require a matching saved original word in
 * `traces`; header frame and fixed/vararg kind must match the prototype. */
archsem_status archsem_lift_lua_function_restored_with_header(
    const archsem_lua_module *module, uint32_t index, uint32_t header_word,
    const archsem_lua_trace_start *traces, size_t trace_count, uint32_t flags,
    archsem_function **out, archsem_error **error);

/* ─── concrete execution ────────────────────────────────────────────────── */

/*
 * A machine is a register file plus sparse byte-addressed memory that lifted
 * code executes against, through archsem's independent reference executor.
 *
 * Registers alias the way the architecture does: writing AL, AH, or AX merges
 * into RAX, writing EAX zero-extends into RAX, a VEX write of XMM0 zeroes the
 * rest of ZMM0 while a legacy SSE write merges, and an AArch64 write of S0/D0
 * zeroes the rest of V0. The machine tracks which bits are known: reading a
 * register any of whose bits were never written stops execution at
 * ARCHSEM_EXIT_BOUNDARY (unless ARCHSEM_MACHINE_ZERO_REGISTERS), and reading
 * unmapped memory stops at ARCHSEM_EXIT_UNMAPPED (unless
 * ARCHSEM_MACHINE_ZERO_MEMORY). Values are never invented otherwise.
 *
 * Every instruction is a transaction: when it stops early (unmapped byte,
 * boundary) it has no effect at all, and when it faults the machine holds
 * exactly the state the architecture makes visible (for example, the
 * iterations a REP instruction completed). Architecturally unspecified
 * values (such as AF after XOR) resolve to the least value their domain
 * permits unless a choice handler says otherwise. A machine is
 * single-threaded: do not share one between threads.
 */
typedef struct archsem_machine archsem_machine;

#define ARCHSEM_MACHINE_ZERO_REGISTERS (1u << 0)
#define ARCHSEM_MACHINE_ZERO_MEMORY (1u << 1)
#define ARCHSEM_MACHINE_KNOWN_FLAGS (ARCHSEM_MACHINE_ZERO_REGISTERS | ARCHSEM_MACHINE_ZERO_MEMORY)

archsem_status archsem_machine_new(archsem_arch arch, uint32_t flags, archsem_machine **out,
                                   archsem_error **error);
/* An independent snapshot (including installed handlers), or NULL. */
archsem_machine *archsem_machine_clone(const archsem_machine *machine);
void archsem_machine_free(archsem_machine *machine);

/* The program counter. x86 RIP/EIP and AArch64 PC are not registers here. */
uint64_t archsem_machine_pc(const archsem_machine *machine);
void archsem_machine_set_pc(archsem_machine *machine, uint64_t pc);

/*
 * Registers by name ("rax", "eax", "ah", "r8d", "zf", "xmm0", "ymm1",
 * "zmm2", "k1", "mxcsr", "fs.base" / "x0", "w0", "sp", "q1", "d1", "s1",
 * "n", "z", "c", "v", "fpcr") or by structural identity (for example a
 * node's `reg`). Values are little-endian 64-bit limbs; fewer limbs than the
 * width are zero-extended. Setting a register is an architectural write of
 * it, with the aliasing described above.
 */
archsem_status archsem_machine_set_register(archsem_machine *machine, const char *name,
                                            const uint64_t *limbs, size_t limb_count,
                                            archsem_error **error);
/* `*bits` (if non-NULL) receives the width even when the read fails; `out`
 * must hold ceil(bits / 64) limbs. */
archsem_status archsem_machine_get_register(const archsem_machine *machine, const char *name,
                                            uint64_t *out, size_t capacity, uint16_t *bits,
                                            archsem_error **error);
archsem_status archsem_machine_set_register_by_id(archsem_machine *machine,
                                                  const archsem_register *reg,
                                                  const uint64_t *limbs, size_t limb_count,
                                                  archsem_error **error);
archsem_status archsem_machine_get_register_by_id(const archsem_machine *machine,
                                                  const archsem_register *reg, uint64_t *out,
                                                  size_t capacity, uint16_t *bits,
                                                  archsem_error **error);

/* Map and write data memory. */
archsem_status archsem_machine_write_memory(archsem_machine *machine, uint64_t address,
                                            const uint8_t *data, size_t len,
                                            archsem_error **error);
/* Copy data memory; returns how many leading bytes were mapped (and copied). */
size_t archsem_machine_read_memory(const archsem_machine *machine, uint64_t address,
                                   uint8_t *out, size_t len);
void archsem_machine_unmap(archsem_machine *machine, uint64_t address, uint64_t len);

#define ARCHSEM_EXIT_NEXT 0u       /* completed; address = new program counter */
#define ARCHSEM_EXIT_FAULT 1u      /* architectural fault; detail = its name; error
                                    * code in error_code when has_error_code */
#define ARCHSEM_EXIT_STOP 2u       /* halt/wait; detail = reason */
#define ARCHSEM_EXIT_UNMAPPED 3u   /* address = the unmapped byte; no effect */
#define ARCHSEM_EXIT_BOUNDARY 4u   /* not modeled here; detail says why; no effect */
#define ARCHSEM_EXIT_BUDGET 5u     /* archsem_machine_run hit max_instructions */
#define ARCHSEM_EXIT_BREAKPOINT 6u /* address = the breakpoint reached */
/* From archsem_machine_run_function only: */
#define ARCHSEM_EXIT_RETURN 7u /* returned; address = target when has_address */
#define ARCHSEM_EXIT_CALL 8u   /* reached a call; address = callee (a Wasm function
                                * index for Wasm); block = where to resume */
#define ARCHSEM_EXIT_REQUIREMENT 9u /* a modeled-domain requirement (NODE_REQUIRE)
                                     * was false; detail = its reason; no effect */
/* archsem_machine_run_function's `start_block` for the function's entry. */
#define ARCHSEM_ENTRY_BLOCK 0xFFFFFFFFu

typedef struct archsem_execution_result {
    uint32_t exit;    /* ARCHSEM_EXIT_* */
    uint32_t control; /* ARCHSEM_CONTROL_* of the last instruction that ran */
    /* NEXT/BREAKPOINT: new program counter; UNMAPPED: the unmapped byte;
     * otherwise the address of the instruction that stopped. */
    uint64_t address;
    uint64_t instructions; /* instructions (fragments, for run_function) completed */
    const char *detail;    /* never NULL; valid until the machine next changes */
    uint32_t block;        /* CALL: the block to resume at, else 0xFFFFFFFF */
    uint8_t has_address;   /* whether `address` holds a value */
    uint8_t has_error_code; /* FAULT: whether the fault delivered an error code */
    uint8_t reserved[2];
    uint64_t error_code;   /* FAULT with has_error_code: the evaluated error code */
} archsem_execution_result;

/* Fetch the instruction at the program counter from machine memory, lift it,
 * and execute it. A REP instruction runs to completion. */
archsem_status archsem_machine_step(archsem_machine *machine, const archsem_lifter *lifter,
                                    archsem_execution_result *out, archsem_error **error);
/* Step until an exit other than NEXT, until the program counter reaches a
 * breakpoint (checked after each instruction), or until `max_instructions`
 * complete. */
archsem_status archsem_machine_run(archsem_machine *machine, const archsem_lifter *lifter,
                                   uint64_t max_instructions, const uint64_t *breakpoints,
                                   size_t breakpoint_count, archsem_execution_result *out,
                                   archsem_error **error);
/* Execute an already-lifted fragment. Its address and length supply the
 * fallthrough; a grouped REP root fragment needs archsem_machine_step. */
archsem_status archsem_machine_execute(archsem_machine *machine,
                                       const archsem_fragment *fragment,
                                       archsem_execution_result *out, archsem_error **error);

/*
 * Machines for every lifted platform. A machine made for a function's
 * platform (x86, AArch64, EVM, CIL, WebAssembly) runs that platform's lifted
 * functions; a machine from archsem_machine_new also runs its platform's
 * functions. Frontend registers whose name several widths share (Wasm/CIL
 * slots) take a width suffix: "local0:32", "arg1:64". EVM names its
 * environment ("caller", "callvalue", ...), "sp", and "msize"; its stack is
 * 32-byte big-endian words in vendor address space 0.
 */
archsem_status archsem_machine_new_for_function(const archsem_function *function,
                                                uint32_t flags, archsem_machine **out,
                                                archsem_error **error);

/*
 * Interpret a lifted function from `start_block` (ARCHSEM_ENTRY_BLOCK for its
 * entry) until control leaves it: NEXT (a jump out; address), RETURN, CALL
 * (address = callee; block = where to resume this function afterwards), or a
 * fault/stop/unmapped/boundary/budget stop. `max_blocks` 0 selects 2^20. A
 * call's result is whatever the instruction models: for Wasm, an opaque value
 * the opaque handler supplies. x86 REP fragments cannot run here; step them.
 */
archsem_status archsem_machine_run_function(archsem_machine *machine,
                                            const archsem_function *function,
                                            uint32_t start_block, uint64_t max_blocks,
                                            archsem_execution_result *out,
                                            archsem_error **error);

/* Memory in any address space (ARCHSEM_ADDRESS_SPACE_*; `vendor_space` for
 * ARCHSEM_ADDRESS_SPACE_VENDOR). */
archsem_status archsem_machine_write_memory_in(archsem_machine *machine, uint32_t space,
                                               uint32_t vendor_space, uint64_t address,
                                               const uint8_t *data, size_t len,
                                               archsem_error **error);
size_t archsem_machine_read_memory_in(const archsem_machine *machine, uint32_t space,
                                      uint32_t vendor_space, uint64_t address, uint8_t *out,
                                      size_t len);

/* The effects committed by the most recent step/run/execute, in order.
 * Valid until the machine next changes. */
typedef struct archsem_register_write {
    archsem_register reg;
    const uint64_t *value; /* limb_count little-endian limbs */
    uint32_t limb_count;
    uint32_t reserved;
} archsem_register_write;

typedef struct archsem_memory_write {
    uint64_t address;
    const uint8_t *bytes;
    uint32_t size;
    uint16_t vendor_space;
    uint8_t space; /* ARCHSEM_ADDRESS_SPACE_* */
    uint8_t reserved;
} archsem_memory_write;

const archsem_register_write *archsem_machine_register_writes(const archsem_machine *machine,
                                                              size_t *count);
const archsem_memory_write *archsem_machine_memory_writes(const archsem_machine *machine,
                                                          size_t *count);

/* ── floating point ── */

/*
 * archsem's reference executor never approximates floating point: it asks
 * the environment. Install a handler to supply IEEE arithmetic (archsem.hpp
 * offers one backed by the host FPU); without one, FP instructions stop at
 * ARCHSEM_EXIT_BOUNDARY.
 */
#define ARCHSEM_FP_BINARY 0u       /* op = ARCHSEM_FPOP_*; operands a, b */
#define ARCHSEM_FP_FMA 1u          /* a * b + c, rounded once */
#define ARCHSEM_FP_UNARY 2u        /* op = ARCHSEM_FPUNOP_*; operand a */
#define ARCHSEM_FP_COMPARE 3u      /* op = ARCHSEM_FPCMP_*; 1-bit result */
#define ARCHSEM_FP_CONVERT 4u      /* float `bits` -> float `result_bits` */
#define ARCHSEM_FP_TO_INTEGER 5u   /* float `bits` -> integer `result_bits` */
#define ARCHSEM_FP_FROM_INTEGER 6u /* integer `bits` -> float `result_bits` */

/* DYNAMIC means the machine could not resolve the control register (for
 * example x87 or an uninitialized MXCSR); x86 MXCSR.RC and AArch64
 * FPCR.RMode are resolved before the handler is called. */
#define ARCHSEM_ROUND_DYNAMIC 0u
#define ARCHSEM_ROUND_NEAREST_EVEN 1u
#define ARCHSEM_ROUND_NEAREST_AWAY 2u
#define ARCHSEM_ROUND_ZERO 3u
#define ARCHSEM_ROUND_UP 4u
#define ARCHSEM_ROUND_DOWN 5u
#define ARCHSEM_ROUND_ODD 6u

#define ARCHSEM_FPUNOP_SQRT 1u
#define ARCHSEM_FPUNOP_NEG 2u
#define ARCHSEM_FPUNOP_ABS 3u
#define ARCHSEM_FPUNOP_ROUND 4u /* round to integral under `round` */
#define ARCHSEM_FPUNOP_SIN 5u
#define ARCHSEM_FPUNOP_COS 6u
#define ARCHSEM_FPUNOP_TAN 7u
#define ARCHSEM_FPUNOP_EXP2M1 8u

#define ARCHSEM_FPCMP_OEQ 1u
#define ARCHSEM_FPCMP_ONE 2u
#define ARCHSEM_FPCMP_OLT 3u
#define ARCHSEM_FPCMP_OLE 4u
#define ARCHSEM_FPCMP_OGT 5u
#define ARCHSEM_FPCMP_OGE 6u
#define ARCHSEM_FPCMP_ORD 7u
#define ARCHSEM_FPCMP_UNO 8u
#define ARCHSEM_FPCMP_UEQ 9u
#define ARCHSEM_FPCMP_UNE 10u

#define ARCHSEM_FP_STATUS_INVALID (1u << 0)
#define ARCHSEM_FP_STATUS_DIVIDE_BY_ZERO (1u << 1)
#define ARCHSEM_FP_STATUS_OVERFLOW (1u << 2)
#define ARCHSEM_FP_STATUS_UNDERFLOW (1u << 3)
#define ARCHSEM_FP_STATUS_INEXACT (1u << 4)
#define ARCHSEM_FP_STATUS_SUBNORMAL_INPUT (1u << 5)
#define ARCHSEM_FP_STATUS_ALL ((1u << 6) - 1)

typedef struct archsem_fp_request {
    uint32_t kind;  /* ARCHSEM_FP_* */
    uint32_t op;    /* per kind */
    uint32_t round; /* ARCHSEM_ROUND_* */
    uint16_t bits;  /* operand width (16/32/64/80/128) */
    uint16_t result_bits;
    uint8_t is_signed;          /* integer side of TO/FROM_INTEGER */
    uint8_t denormals_are_zero; /* x86 MXCSR.DAZ / AArch64 FPCR.FZ */
    uint8_t flush_to_zero;      /* x86 MXCSR.FTZ / AArch64 FPCR.FZ */
    uint8_t reserved[5];
    uint32_t operand_count;
    uint32_t reserved2;
    uint64_t operands[3][2]; /* little-endian limbs */
} archsem_fp_request;

/* Handler results. A handler that cannot say which IEEE exceptions it raised
 * returns ARCHSEM_FP_VALUE; instructions that record the status (MXCSR
 * sticky flags) then stop at a boundary rather than record "none raised". */
#define ARCHSEM_FP_UNSUPPORTED 0
#define ARCHSEM_FP_VALUE 1
#define ARCHSEM_FP_VALUE_AND_STATUS 2

/* Write the result (result_bits wide) into `result[0..2)` and, for
 * ARCHSEM_FP_VALUE_AND_STATUS, the raised ARCHSEM_FP_STATUS_* bits into
 * `*status`. Must not unwind into archsem. */
typedef int (*archsem_fp_fn)(void *context, const archsem_fp_request *request, uint64_t *result,
                             uint32_t *status);
/* NULL removes the handler. */
void archsem_machine_set_fp_handler(archsem_machine *machine, archsem_fp_fn handler,
                                    void *context);

/* ── opaque operations ── */

/* CPUID, RDTSC, system-register moves, AMX, ... are opaque: their dataflow is
 * modeled, their result is the environment's. */
typedef struct archsem_opaque_call {
    const char *name;   /* intrinsic identity, e.g. "x86.cpuid" */
    const char *detail; /* the full descriptor, rendered */
    uint32_t argument_count;
    uint32_t output_count;
    const uint16_t *argument_bits;
    const uint64_t *const *arguments; /* ceil(bits / 64) limbs each */
    const uint16_t *output_bits;
} archsem_opaque_call;

typedef struct archsem_guest_service_call {
    uint32_t struct_size, revision, execution, reserved;
    archsem_opaque_call opaque;
} archsem_guest_service_call;

/* Return actual completed mutations, including any mutations preceding a
 * fault. Buffers must remain readable through the enclosing machine call.
 * fault: 0 none, 1 undefined, 2 privilege/access, 3 alignment, 4 memory,
 * 5 floating point, 6 software. fault_class: 0 fault, 1 trap, 2 abort.
 * Register writes replace the specified view; memory writes contain bytes.
 * All records are copied and validated against the intrinsic descriptor before
 * any machine mutation. reserved fields must be zero. */
typedef struct archsem_guest_service_report {
    uint32_t struct_size, fault;
    const archsem_register_write *register_writes;
    uint32_t register_count, memory_count;
    const archsem_memory_write *memory_writes;
    uint32_t fault_class, reserved;
} archsem_guest_service_report;
typedef int (*archsem_guest_service_fn)(void *context,
    const archsem_guest_service_call *call, uint64_t *const *outputs,
    archsem_guest_service_report *report);

/* v2 adds an optional exact exception value, distinct from hardware error_code.
 * Absent: fault_bits = fault_limb_count = 0 and fault_value = NULL.
 * Present: fault != 0, 1..8192 bits, exactly ceil(bits/64) little-endian limbs,
 * no set bits above fault_bits. All buffers follow the v1 report lifetime.
 * effects.struct_size is sizeof(archsem_guest_service_report); struct_size is
 * sizeof(archsem_guest_service_report_v2). Both reserved fields must be zero.
 * LUA_ERROR and LUA_GC_ERROR additionally require 128 bits and
 * fault_class = 1 (trap).
 * The binding owns validation of Lua handles against its runtime heap. */
#define ARCHSEM_GUEST_FAULT_LUA_ERROR 7u
/* PUC Lua 5.2/5.3 LUA_ERRGCMM; bypasses a surrounding message handler. */
#define ARCHSEM_GUEST_FAULT_LUA_GC_ERROR 8u
typedef struct archsem_guest_service_report_v2 {
    uint32_t struct_size, reserved;
    archsem_guest_service_report effects;
    uint16_t fault_bits, reserved2;
    uint32_t fault_limb_count;
    const uint64_t *fault_value;
} archsem_guest_service_report_v2;
typedef int (*archsem_guest_service_fn_v2)(void *context,
    const archsem_guest_service_call *call, uint64_t *const *outputs,
    archsem_guest_service_report_v2 *report);
/* Takes priority over opaque handlers and built-ins. Return nonzero to accept
 * the report, zero to decline without mutations. max_mutations bounds the sum
 * of register_count and memory_count, checked before invocation. A callback
 * must not reenter the machine and must not unwind across this boundary. */
void archsem_machine_set_guest_service_handler(archsem_machine *machine,
    archsem_guest_service_fn handler, void *context, uint32_t max_mutations);
/* Exact identity/revision registration. A named service overrides the global
 * service handler; unmatched identities continue to the existing built-ins.
 * A null handler removes this registration. */
archsem_status archsem_machine_set_named_guest_service_handler(archsem_machine *machine,
    const char *name, uint32_t revision, archsem_guest_service_fn handler,
    void *context, uint32_t max_mutations, archsem_error **error);

/* v2 setters replace any v1 binding in the same global or named slot. Null
 * removes either version. Priority, bounds and callback rules are unchanged. */
void archsem_machine_set_guest_service_handler_v2(archsem_machine *machine,
    archsem_guest_service_fn_v2 handler, void *context, uint32_t max_mutations);
archsem_status archsem_machine_set_named_guest_service_handler_v2(archsem_machine *machine,
    const char *name, uint32_t revision, archsem_guest_service_fn_v2 handler,
    void *context, uint32_t max_mutations, archsem_error **error);
/* Borrow the most recently published fault's value until the next published
 * execution or machine free. Absent/null machine returns NULL and zero counts.
 * Output pointers may be NULL. Clones start without a published fault value.
 * The built-in AArch64 IEEE trap reports the first enabled cause in one
 * eight-bit value, using the ESR cause positions [7, 4:0]. */
const uint64_t *archsem_machine_fault_value(const archsem_machine *machine,
    uint16_t *bits, uint32_t *limb_count);

/* Fill each `outputs[i]` (zeroed, ceil(output_bits[i] / 64) limbs); return
 * non-zero on success or zero to decline. Must not unwind into archsem. */
typedef int (*archsem_opaque_fn)(void *context, const archsem_opaque_call *call,
                                 uint64_t *const *outputs);
void archsem_machine_set_opaque_handler(archsem_machine *machine, archsem_opaque_fn handler,
                                        void *context);
/* Explicit AArch64 value/state bindings. Feature bits 0..62:
 * SVE, SME, SVE2, SVE2p1, SME2, SME2p1, SME2p2, LUT, LUTv2, FP8,
 * SSVE_AES, SSVE_FEXPA, SME_I16I64, SME_F16F16, SME_F64F64, SME_B16B16,
 * BF16, SME_MOP4, SME_TMOP, SME_I16I32, SME_F8F16, SME_F8F32, AFP, EBF16,
 * SVE2p3, SME2p3, FP16, F16F32DOT, F16MM, F16F32MM, F32MM, F64MM,
 * SVE_B16MM, F8FMA, F8DP2, F8DP4, F8MM4, F8MM8, SSVE_FP8FMA,
 * SSVE_FP8DOT2, SSVE_FP8DOT4, FPMR, LRCPC3, CMH, MOPS, MTE, MOPS_GO,
 * S1POE2, TEV, APPLE_AMX, GXF, FHM, AdvSIMD, SVE_B16B16, FAMINMAX, RPRES,
 * LSCP, SVE_AES2, LSC64B, SVE_LRCPC, RLCS, CFLT, SVE_BFSCALE.
 * Permissions bits 0..6: SVE, SME, SIMD, FA64, ZT0,
 * halted, IsSVEEnabled. VL/SVL are in bits. An opaque handler takes priority;
 * exception routing and other memory/system services retain their handler.
 * Unknown bits or invalid lengths are rejected without changing the policy. */
archsem_status archsem_machine_bind_arm64(archsem_machine *machine, uint16_t vl, uint16_t svl,
                                        uint64_t features, uint8_t permissions, archsem_error **error);
/* Select SVE2.2 on an AArch64 machine after configuring its guest binding.
 * implemented accepts 0 or 1. This capability has its own field. */
archsem_status archsem_machine_bind_arm64_sve2p2(archsem_machine *machine,
    uint8_t implemented, archsem_error **error);
/* Configure FEAT_SVE_BitPerm and FEAT_SSVE_BitPerm on a bound AArch64 guest.
 * Both arguments accept 0 or 1. */
archsem_status archsem_machine_bind_arm64_bit_permute(archsem_machine *machine,
    uint8_t sve, uint8_t streaming, archsem_error **error);
/* Configure FEAT_CHK and effective GCS enablement at the current guest EL.
 * Both arguments accept 0 or 1. */
archsem_status archsem_machine_bind_arm64_chkfeat(archsem_machine *machine,
    uint8_t implemented, uint8_t gcs_enabled, archsem_error **error);
/* Select M1 through M5 AMX value behavior (generation 1..5). SET enables AMX.
 * M5 GENLUT modes 0..6 preserve the register file. Modes 7..15 perform lookups.
 * Its X/Y/Z state is available through the amx_x/amx_y/amx_z register banks.
 * Memory uses this machine's byte image; opaque handlers take priority. */
archsem_status archsem_machine_bind_apple_amx(archsem_machine *machine, uint32_t generation,
                                            archsem_error **error);
/* Resolved memory policy. flags: BE=1, SP align=2, ZT align=4, option A=8,
 * forward non-overlap=16, zero-size check=32, stage zero-size check=64,
 * enable MOPS=128. Allocation tags use vendor space 0xA64, one byte per
 * aligned 16-byte granule. address_mask resolves the guest's TBI regime. */
archsem_status archsem_machine_bind_arm64_memory(archsem_machine *machine, uint32_t flags,
    uint64_t address_mask, uint64_t pre_bytes, uint64_t post_bytes, uint64_t block_bytes,
    archsem_error **error);
/* Select AdvSIMD structure alignment checking (0 or 1) and the Normal-memory
 * LSE2 granule. A zero granule selects pre-LSE2. Use UINT64_MAX for unbounded. */
archsem_status archsem_machine_bind_arm64_asimd_memory(archsem_machine *machine,
    uint8_t alignment_check, uint64_t lse2_granule_bytes, archsem_error **error);
/* Configure checked pointer arithmetic for the current access regime.
 * effective_sctlr2 is the selected SCTLR2 value, or zero when disabled.
 * flags: EL0 controls=1, halted PE=2, checked structured AddressIncrement=4.
 * Bind the AArch64 guest to run CPA instructions.
 * Opaque handlers take priority. */
archsem_status archsem_machine_bind_arm64_cpa(archsem_machine *machine, uint64_t id_aa64isar3_el1,
    uint64_t effective_sctlr2, uint8_t flags, archsem_error **error);
/* Initialize the LORegion descriptors from LORID_EL1 and the effective PA
 * width. Priority is 0 for lowest index or 1 for highest index when ranges
 * overlap. The initial register access context is Non-secure EL1. */
archsem_status archsem_machine_bind_arm64_lor(archsem_machine *machine, uint64_t lorid_el1,
    uint8_t pa_bits, uint8_t descriptor_priority, archsem_error **error);
/* Change the effective LORegion register access controls. Flags are FEAT_LOR
 * enabled=1, EL3 present=2, EL2 enabled=4, effective HCR_EL2.TLOR=8, fine-grained
 * traps enabled=16, EL3 high-priority UNDEFINED=32, EL3 UNDEFINED=64. */
archsem_status archsem_machine_set_arm64_lor_access(archsem_machine *machine, uint8_t current_el,
    uint8_t flags, uint64_t scr_el3, uint64_t hfgrtr_el2, uint64_t hfgwtr_el2,
    archsem_error **error);
/* Query the region of an already translated memory unit. physical_space is
 * Non-secure=0, Secure=1, Realm=2, Root=3. cached_enable is the current bank
 * value=0, cached disabled=1, cached enabled=2. UINT16_MAX denotes no region. */
archsem_status archsem_machine_arm64_loregion(const archsem_machine *machine, uint64_t address,
    uint8_t physical_space, uint8_t cached_enable, uint16_t *region, archsem_error **error);
/* Configure DC ZVA for the flat Normal memory image. bs is DCZID_EL0.BS (0..9).
 * trap_el is 0 when allowed or 1/2 for the effective exception target.
 * Bind the AArch64 guest and memory policy first. Opaque handlers take priority. */
archsem_status archsem_machine_bind_arm64_dczva(archsem_machine *machine, uint8_t bs,
    uint8_t trap_el, archsem_error **error);
/* Single-agent atomic oracle: THE=1, D128=2, LSFE=4, protection=8,
 * WRITEFAILEDRCWCAS=16. No external agent may observe its byte image during
 * prepare/finish. Memory policy must also be configured. */
archsem_status archsem_machine_bind_arm64_atomic(archsem_machine *machine, uint32_t flags,
    uint64_t rcwmask_lo, uint64_t rcwmask_hi, uint64_t rcwsmask_lo, uint64_t rcwsmask_hi,
    archsem_error **error);
/* POE2 implemented=1, POE2 enabled=2, TEV=4, unique vectors=8, FGDT trap=16.
 * Implemented-index bitmap covers all 128 indices. Table entries are supplied
 * individually below; omitted entries refuse execution. */
archsem_status archsem_machine_bind_arm64_tindex(archsem_machine *machine, uint32_t flags,
    uint8_t current_el, uint8_t index, uint8_t saved_index, uint64_t implemented_lo,
    uint64_t implemented_hi, uint64_t enter_vector, archsem_error **error);
archsem_status archsem_machine_arm64_tindex_entry(archsem_machine *machine, uint8_t kind,
    uint8_t old_index, uint8_t target_index, uint8_t flags, archsem_error **error);
/* MTE byte oracle: tag access=1, RRND=2. GMID/DCZID sizes are bytes. Random
 * tags use the choice handler; RGSR seed/TAG have explicit register banks. */
archsem_status archsem_machine_bind_arm64_mte(archsem_machine *machine, uint32_t flags,
    uint8_t current_el, uint16_t exclude, uint16_t seed, uint8_t tag,
    uint16_t gmid_bytes, uint16_t dczid_bytes, archsem_error **error);
/* Single-agent LS64 oracle: LS64=1, LS64_V=2, LS64_ACCDATA=4. Status stores
 * transfer data and return zero; device-specific guests use their handler. */
archsem_status archsem_machine_bind_arm64_ls64(archsem_machine *machine, uint32_t flags,
    uint64_t accdata, archsem_error **error);

/* ── architecturally unspecified values ── */

/* Values the architecture leaves open (flags an instruction leaves undefined,
 * implementation-defined results, ...). Without a handler, or when it
 * declines, the machine takes the least value the domain permits. The
 * request is archsem_choice_request ("typed node details" above). */

/* Write the chosen value (limb_count limbs) and return non-zero, or return
 * zero for the default. A value outside the domain stops execution at
 * ARCHSEM_EXIT_BOUNDARY. Must not unwind into archsem. */
typedef int (*archsem_choice_fn)(void *context, const archsem_choice_request *request,
                                 uint64_t *value);
void archsem_machine_set_choice_handler(archsem_machine *machine, archsem_choice_fn handler,
                                        void *context);

/* ─── symbolic execution ────────────────────────────────────────────────── */

/*
 * Bounded symbolic execution of a lifted function: every path to an exit,
 * with its path constraints and final register values as expressions over
 * the initial registers (named after them) and initial memory.
 *
 * Enabled by default (Cargo `symex` feature / CMake `ARCHSEM_SYMEX=ON`). When
 * built without `symex` (`--no-default-features` / `ARCHSEM_SYMEX=OFF`),
 * archsem_symex_available() returns 0 and archsem_symex_run returns
 * ARCHSEM_STATUS_UNSUPPORTED.
 */
int archsem_symex_available(void);

/* Memory models. Every model uses concrete addresses only (a symbolic
 * address ends the path as unsupported) and assumes accesses do not fault. */
#define ARCHSEM_SYMEX_MEMORY_NONE 0u     /* any load or store ends the path */
#define ARCHSEM_SYMEX_MEMORY_CONCRETE 1u /* only `regions` bytes are readable */
#define ARCHSEM_SYMEX_MEMORY_SYMBOLIC 2u /* unknown bytes are symbols "mem[0x...]" */

/* Policies (by default opaque operations and calls end a path):
 *  HAVOC_INTRINSICS: an opaque operation with no register, memory, fault, or
 *    control effect yields fresh symbols ("name#n.k") instead;
 *  ASSUME_NO_INTRINSIC_FAULTS: with HAVOC_INTRINSICS, also operations that
 *    may fault (a Wasm call's callee), assuming they do not;
 *  HAVOC_CALLS: cross returning calls: registers the callee may define become
 *    symbols ("call@target#n.reg"), and a callee that may write memory makes
 *    the memory model forget what it knew (later unknown bytes are
 *    "mem.1[0x...]"). The callee is not explored.
 * A path that stops at a call reports ARCHSEM_PATH_CALL either way. */
#define ARCHSEM_SYMEX_HAVOC_INTRINSICS (1u << 0)
#define ARCHSEM_SYMEX_ASSUME_NO_INTRINSIC_FAULTS (1u << 1)
#define ARCHSEM_SYMEX_HAVOC_CALLS (1u << 2)
#define ARCHSEM_SYMEX_KNOWN_FLAGS \
    (ARCHSEM_SYMEX_HAVOC_INTRINSICS | ARCHSEM_SYMEX_ASSUME_NO_INTRINSIC_FAULTS | \
     ARCHSEM_SYMEX_HAVOC_CALLS)

typedef struct archsem_memory_region {
    uint64_t address;
    const uint8_t *bytes;
    size_t len;
} archsem_memory_region;

/* A full register (x86 "rsp", AArch64 "sp"/"x0", Wasm "local0:32", ...)
 * with a known initial value; sub-registers such as "eax" are rejected. */
typedef struct archsem_sym_register_value {
    const char *name;
    const uint64_t *limbs;
    size_t limb_count;
} archsem_sym_register_value;

typedef struct archsem_symex_options {
    uint32_t struct_size;
    uint32_t memory; /* ARCHSEM_SYMEX_MEMORY_* */
    uint64_t max_paths;                 /* 0: default */
    uint64_t max_steps_per_path;        /* 0: default */
    uint64_t max_block_visits_per_path; /* 0: default (bounds loop unrolling) */
    const archsem_memory_region *regions;
    size_t region_count;
    const archsem_sym_register_value *registers;
    size_t register_count;
    uint32_t flags; /* ARCHSEM_SYMEX_* */
    uint32_t reserved;
} archsem_symex_options;

typedef struct archsem_symbolic_report archsem_symbolic_report;

/* `options` may be NULL (no memory, default budgets). */
archsem_status archsem_symex_run(const archsem_function *function,
                                 const archsem_symex_options *options,
                                 archsem_symbolic_report **out, archsem_error **error);
void archsem_symbolic_report_free(archsem_symbolic_report *report);

/* Expression kinds. `operands` index the report's expression array and
 * always precede their user. */
#define ARCHSEM_SYM_CONSTANT 0u /* limbs[limb_count] */
#define ARCHSEM_SYM_SYMBOL 1u   /* name: "rdi", "mem[0x8000]", ... */
#define ARCHSEM_SYM_CHOICE 2u   /* an architecturally unspecified value */
#define ARCHSEM_SYM_BINARY 3u   /* op = ARCHSEM_BINOP_*; (a, b) */
#define ARCHSEM_SYM_UNARY 4u    /* op = ARCHSEM_UNOP_*; (a) */
#define ARCHSEM_SYM_COMPARE 5u  /* op = ARCHSEM_CMP_*; (a, b); 1 bit */
#define ARCHSEM_SYM_ZEXT 6u     /* (a) to `bits` */
#define ARCHSEM_SYM_SEXT 7u
#define ARCHSEM_SYM_TRUNC 8u
#define ARCHSEM_SYM_SELECT 9u   /* (cond, if_true, if_false) */
#define ARCHSEM_SYM_SEMANTIC 10u /* a registered semantic operation; op = output */
#define ARCHSEM_SYM_OTHER 0xFFFFFFFFu

typedef struct archsem_sym_expr {
    uint32_t kind; /* ARCHSEM_SYM_* */
    uint32_t op;
    uint16_t bits;
    uint16_t reserved;
    uint32_t operand_count;
    const uint32_t *operands;
    const uint64_t *limbs;
    uint32_t limb_count;
    uint32_t reserved2;
    const char *name; /* symbol/operation name, or NULL */
} archsem_sym_expr;

typedef struct archsem_sym_register {
    archsem_register reg;
    uint32_t initial; /* expression index, or ARCHSEM_NO_VALUE */
    uint32_t value;   /* final value's expression index */
    uint8_t changed;  /* the final value differs from the initial one */
    uint8_t reserved[7];
} archsem_sym_register;

#define ARCHSEM_PATH_RETURN 0u      /* target = return address expression */
#define ARCHSEM_PATH_TRAP 1u        /* detail = trap name */
#define ARCHSEM_PATH_FAULT 2u
#define ARCHSEM_PATH_STOP 3u
#define ARCHSEM_PATH_EXTERNAL 4u    /* left the function: address or target */
#define ARCHSEM_PATH_CALL 5u        /* reached a call: address or target */
#define ARCHSEM_PATH_UNREACHABLE 6u
#define ARCHSEM_PATH_UNSUPPORTED 7u /* detail says what (e.g. a memory access) */
#define ARCHSEM_PATH_BUDGET 8u      /* detail = which budget */
#define ARCHSEM_PATH_ERROR 9u
#define ARCHSEM_PATH_REQUIREMENT 10u /* violates a NODE_REQUIRE; detail = reason */
#define ARCHSEM_PATH_OTHER 0xFFFFFFFFu

typedef struct archsem_sym_path {
    uint32_t exit;   /* ARCHSEM_PATH_* */
    uint32_t target; /* expression index, or ARCHSEM_NO_VALUE */
    uint64_t address;
    uint8_t has_address;
    uint8_t reserved[7];
    const uint32_t *constraints; /* each a 1-bit expression that holds on the path */
    uint32_t constraint_count;
    uint32_t register_count;
    const archsem_sym_register *registers; /* final state */
    uint64_t steps;
    const char *detail; /* never NULL */
} archsem_sym_path;

const archsem_sym_expr *archsem_symbolic_report_exprs(const archsem_symbolic_report *report,
                                                      size_t *count);
const archsem_sym_path *archsem_symbolic_report_paths(const archsem_symbolic_report *report,
                                                      size_t *count);
/* An expression rendered as text (cut off after 4 KiB). Cached. */
const char *archsem_symbolic_expr_text(const archsem_symbolic_report *report, uint32_t index);

/* ─── register & repeat bit facts (minor version 12) ────────────────────── */

/* Flags for archsem_bit_demand.flags. */
/* Drop every flag register written by the fragment or repeat group before
 * applying explicit register overrides. */
#define ARCHSEM_BIT_DEMAND_DROP_FLAGS (1u << 0)
#define ARCHSEM_BIT_DEMAND_KNOWN_FLAGS (ARCHSEM_BIT_DEMAND_DROP_FLAGS)

/* One per-parent register output-demand override. `reg` may be a structural
 * register identity or (with `reg.bits == 0` and `reg.name != NULL`) a register
 * name resolved against the fragment's architecture. `limbs` is a little-endian
 * bit mask in parent-register coordinates (NULL / 0 drops the register). */
typedef struct archsem_register_demand {
    archsem_register reg;
    const uint64_t *limbs;
    uint32_t limb_count;
    uint32_t reserved;
} archsem_register_demand;

typedef struct archsem_bit_demand {
    uint32_t struct_size;
    uint32_t flags; /* ARCHSEM_BIT_DEMAND_* */
    const archsem_register_demand *registers;
    size_t register_count;
} archsem_bit_demand;

/* Demanded bits of one read register slice. */
typedef struct archsem_register_read_demand {
    archsem_register reg;
    const uint64_t *demanded; /* little-endian limbs covering reg.bits */
    uint32_t limb_count;
    uint32_t demanded_bit_count;
} archsem_register_read_demand;

/* Known-bit and unsigned-range facts of one register write, in program order. */
typedef struct archsem_register_write_facts {
    archsem_register reg;
    uint32_t write_policy;      /* ARCHSEM_WRITE_POLICY_* */
    uint8_t conditional;        /* non-zero when guarded by a runtime predicate */
    uint8_t may_be_invalid;     /* non-zero when a partial operation may fail */
    uint8_t choice_dependent;   /* non-zero when influenced by an arch choice */
    uint8_t has_unsigned_range; /* non-zero when range_min/range_max are present */
    const uint64_t *known_zero; /* little-endian limbs covering reg.bits */
    const uint64_t *known_one;  /* little-endian limbs covering reg.bits */
    const uint64_t *range_min;  /* NULL when !has_unsigned_range */
    const uint64_t *range_max;  /* NULL when !has_unsigned_range */
    uint32_t limb_count;
    uint32_t reserved;
} archsem_register_write_facts;

typedef struct archsem_bit_analysis archsem_bit_analysis;
typedef struct archsem_bit_effects archsem_bit_effects;

/* Reusable forward analysis for one standalone fragment or repeat group. */
archsem_status archsem_fragment_bit_analysis(const archsem_fragment *fragment,
                                             archsem_bit_analysis **out, archsem_error **error);
archsem_status archsem_repeat_bit_analysis(const archsem_fragment *root,
                                           const archsem_fragment *body,
                                           const archsem_fragment *latch,
                                           archsem_bit_analysis **out, archsem_error **error);
archsem_status archsem_lifter_repeat_bit_analysis(const archsem_lifter *lifter,
                                                  const uint8_t *bytes, size_t len,
                                                  uint64_t address, archsem_bit_analysis **out,
                                                  archsem_error **error);
/* `demand` may be NULL (every bit of every register is demanded). */
archsem_status archsem_bit_analysis_effects(const archsem_bit_analysis *analysis,
                                            const archsem_bit_demand *demand,
                                            archsem_bit_effects **out, archsem_error **error);
void archsem_bit_analysis_free(archsem_bit_analysis *analysis);

/* One-shot convenience wrappers. `demand` may be NULL. */
archsem_status archsem_fragment_bit_effects(const archsem_fragment *fragment,
                                            const archsem_bit_demand *demand,
                                            archsem_bit_effects **out, archsem_error **error);
archsem_status archsem_repeat_bit_effects(const archsem_fragment *root,
                                          const archsem_fragment *body,
                                          const archsem_fragment *latch,
                                          const archsem_bit_demand *demand,
                                          archsem_bit_effects **out, archsem_error **error);

const archsem_register_read_demand *archsem_bit_effects_reads(const archsem_bit_effects *effects,
                                                              size_t *count);
const archsem_register_write_facts *archsem_bit_effects_writes(const archsem_bit_effects *effects,
                                                               size_t *count);
const archsem_intrinsic_register_effect *
archsem_bit_effects_opaque_registers(const archsem_bit_effects *effects, size_t *count);
uint8_t archsem_bit_effects_indexed_access(const archsem_bit_effects *effects);
void archsem_bit_effects_free(archsem_bit_effects *effects);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ARCHSEM_H */
