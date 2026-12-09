// archsem.hpp — header-only C++17 wrapper over archsem.h.
//
// SPDX-License-Identifier: MIT
//
//   archsem::Lifter lifter(archsem::Arch::X86_64);
//   archsem::Fragment add = lifter.lift({0x48, 0x01, 0xd8}, 0x401000);
//   for (archsem::Node node : add.nodes())
//       if (node.kind() == archsem::NodeKind::WriteReg)
//           std::cout << node.reg().name() << '\n';
//
// Ownership: Lifter, Fragment, and Function own their C objects and are
// move-only. Every other type (Node, Control, Block, FragmentRef, ...) is a
// cheap non-owning view that is valid while its owner is alive.
//
// Errors: Lifter::lift and Lifter::lift_function throw archsem::Error. The
// try_* variants return a Result instead, which is cheaper when sweeping code
// where unsupported instructions are routine.
#ifndef ARCHSEM_HPP
#define ARCHSEM_HPP

#include "archsem.h"

#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <algorithm>
#include <array>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace archsem {

// ─── enumerations ──────────────────────────────────────────────────────────

enum class Arch : std::uint32_t {
    X86_64 = ARCHSEM_ARCH_X86_64,
    X86_32 = ARCHSEM_ARCH_X86_32,
    X86_16 = ARCHSEM_ARCH_X86_16,
    AArch64 = ARCHSEM_ARCH_AARCH64,
};

// The segmentation model x86 address formation follows (lifter option).
enum class Segmentation : std::uint32_t {
    Flat = ARCHSEM_SEGMENTATION_FLAT,
    Architectural = ARCHSEM_SEGMENTATION_ARCHITECTURAL,
};

enum class Status : std::int32_t {
    Ok = ARCHSEM_STATUS_OK,
    InvalidArgument = ARCHSEM_STATUS_INVALID_ARGUMENT,
    DecodeFailed = ARCHSEM_STATUS_DECODE_FAILED,
    Unsupported = ARCHSEM_STATUS_UNSUPPORTED,
    LiftFailed = ARCHSEM_STATUS_LIFT_FAILED,
    Incomplete = ARCHSEM_STATUS_INCOMPLETE,
    Internal = ARCHSEM_STATUS_INTERNAL,
};

enum class NodeKind : std::uint32_t {
    Const = ARCHSEM_NODE_CONST,
    WideConst = ARCHSEM_NODE_WIDE_CONST,
    OpaqueValue = ARCHSEM_NODE_OPAQUE_VALUE,
    Choice = ARCHSEM_NODE_CHOICE,
    ReadReg = ARCHSEM_NODE_READ_REG,
    BinOp = ARCHSEM_NODE_BINOP,
    UnOp = ARCHSEM_NODE_UNOP,
    Compare = ARCHSEM_NODE_COMPARE,
    Convert = ARCHSEM_NODE_CONVERT,
    Select = ARCHSEM_NODE_SELECT,
    ExtractElement = ARCHSEM_NODE_EXTRACT_ELEMENT,
    InsertElement = ARCHSEM_NODE_INSERT_ELEMENT,
    Load = ARCHSEM_NODE_LOAD,
    LoadCond = ARCHSEM_NODE_LOAD_COND,
    Store = ARCHSEM_NODE_STORE,
    StoreCond = ARCHSEM_NODE_STORE_COND,
    WriteReg = ARCHSEM_NODE_WRITE_REG,
    IndexedRegisterRead = ARCHSEM_NODE_INDEXED_REGISTER_READ,
    IndexedRegisterWrite = ARCHSEM_NODE_INDEXED_REGISTER_WRITE,
    FpBinOp = ARCHSEM_NODE_FP_BINOP,
    Intrinsic = ARCHSEM_NODE_INTRINSIC,
    AtomicRmw = ARCHSEM_NODE_ATOMIC_RMW,
    AtomicCmpxchg = ARCHSEM_NODE_ATOMIC_CMPXCHG,
    LoadExclusive = ARCHSEM_NODE_LOAD_EXCLUSIVE,
    StoreExclusive = ARCHSEM_NODE_STORE_EXCLUSIVE,
    Fence = ARCHSEM_NODE_FENCE,
    Commit = ARCHSEM_NODE_COMMIT,
    Fault = ARCHSEM_NODE_FAULT,
    TrapIf = ARCHSEM_NODE_TRAP_IF,
    Require = ARCHSEM_NODE_REQUIRE,
    ProbeWrite = ARCHSEM_NODE_PROBE_WRITE,
    WriteRegCond = ARCHSEM_NODE_WRITE_REG_COND,
    ClearReservation = ARCHSEM_NODE_CLEAR_RESERVATION,
    FpFma = ARCHSEM_NODE_FP_FMA,
    FpFmaStatus = ARCHSEM_NODE_FP_FMA_STATUS,
    LoadTry = ARCHSEM_NODE_LOAD_TRY,
    FpUnary = ARCHSEM_NODE_FP_UNARY,
    FpCompare = ARCHSEM_NODE_FP_COMPARE,
    FpBinOpStatus = ARCHSEM_NODE_FP_BINOP_STATUS,
};

enum class BinOp : std::uint32_t {
    Unknown = ARCHSEM_OP_UNKNOWN,
    Add = ARCHSEM_BINOP_ADD,
    Sub = ARCHSEM_BINOP_SUB,
    Mul = ARCHSEM_BINOP_MUL,
    UDiv = ARCHSEM_BINOP_UDIV,
    SDiv = ARCHSEM_BINOP_SDIV,
    URem = ARCHSEM_BINOP_UREM,
    SRem = ARCHSEM_BINOP_SREM,
    And = ARCHSEM_BINOP_AND,
    Or = ARCHSEM_BINOP_OR,
    Xor = ARCHSEM_BINOP_XOR,
    AndNot = ARCHSEM_BINOP_AND_NOT,
    OrNot = ARCHSEM_BINOP_OR_NOT,
    Xnor = ARCHSEM_BINOP_XNOR,
    Shl = ARCHSEM_BINOP_SHL,
    LShr = ARCHSEM_BINOP_LSHR,
    AShr = ARCHSEM_BINOP_ASHR,
    Rol = ARCHSEM_BINOP_ROL,
    Ror = ARCHSEM_BINOP_ROR,
    SMin = ARCHSEM_BINOP_SMIN,
    SMax = ARCHSEM_BINOP_SMAX,
    UMin = ARCHSEM_BINOP_UMIN,
    UMax = ARCHSEM_BINOP_UMAX,
    AddSatS = ARCHSEM_BINOP_ADD_SAT_S,
    AddSatU = ARCHSEM_BINOP_ADD_SAT_U,
    SubSatS = ARCHSEM_BINOP_SUB_SAT_S,
    SubSatU = ARCHSEM_BINOP_SUB_SAT_U,
    MulWideU = ARCHSEM_BINOP_MUL_WIDE_U,
    MulWideS = ARCHSEM_BINOP_MUL_WIDE_S,
};

enum class UnOp : std::uint32_t {
    Unknown = ARCHSEM_OP_UNKNOWN,
    Not = ARCHSEM_UNOP_NOT,
    Neg = ARCHSEM_UNOP_NEG,
    Popcnt = ARCHSEM_UNOP_POPCNT,
    Clz = ARCHSEM_UNOP_CLZ,
    Ctz = ARCHSEM_UNOP_CTZ,
    Bswap = ARCHSEM_UNOP_BSWAP,
    BitReverse = ARCHSEM_UNOP_BIT_REVERSE,
};

enum class CmpOp : std::uint32_t {
    Unknown = ARCHSEM_OP_UNKNOWN,
    Eq = ARCHSEM_CMP_EQ,
    Ne = ARCHSEM_CMP_NE,
    ULt = ARCHSEM_CMP_ULT,
    ULe = ARCHSEM_CMP_ULE,
    UGt = ARCHSEM_CMP_UGT,
    UGe = ARCHSEM_CMP_UGE,
    SLt = ARCHSEM_CMP_SLT,
    SLe = ARCHSEM_CMP_SLE,
    SGt = ARCHSEM_CMP_SGT,
    SGe = ARCHSEM_CMP_SGE,
};

enum class ConvertOp : std::uint32_t {
    Zext = ARCHSEM_CONVERT_ZEXT,
    Sext = ARCHSEM_CONVERT_SEXT,
    Trunc = ARCHSEM_CONVERT_TRUNC,
};

enum class FpOp : std::uint32_t {
    Unknown = ARCHSEM_OP_UNKNOWN,
    Add = ARCHSEM_FPOP_ADD,
    Sub = ARCHSEM_FPOP_SUB,
    Mul = ARCHSEM_FPOP_MUL,
    Div = ARCHSEM_FPOP_DIV,
    Min = ARCHSEM_FPOP_MIN,
    Max = ARCHSEM_FPOP_MAX,
    Rem = ARCHSEM_FPOP_REM,
    MulX = ARCHSEM_FPOP_MULX,
    MinNm = ARCHSEM_FPOP_MIN_NM,
    MaxNm = ARCHSEM_FPOP_MAX_NM,
    Fma = ARCHSEM_FPOP_FMA,
};

enum class AtomicOp : std::uint32_t {
    Unknown = ARCHSEM_OP_UNKNOWN,
    Add = ARCHSEM_ATOMIC_ADD,
    Sub = ARCHSEM_ATOMIC_SUB,
    And = ARCHSEM_ATOMIC_AND,
    Or = ARCHSEM_ATOMIC_OR,
    Xor = ARCHSEM_ATOMIC_XOR,
    Xchg = ARCHSEM_ATOMIC_XCHG,
    Neg = ARCHSEM_ATOMIC_NEG,
    Not = ARCHSEM_ATOMIC_NOT,
    Min = ARCHSEM_ATOMIC_MIN,
    Max = ARCHSEM_ATOMIC_MAX,
    Clr = ARCHSEM_ATOMIC_CLR,
    SMax = ARCHSEM_ATOMIC_SMAX,
    SMin = ARCHSEM_ATOMIC_SMIN,
    UMax = ARCHSEM_ATOMIC_UMAX,
    UMin = ARCHSEM_ATOMIC_UMIN,
};

enum class WritePolicy : std::uint32_t {
    Default = ARCHSEM_WRITE_POLICY_DEFAULT,
    Merge = ARCHSEM_WRITE_POLICY_MERGE,
    ZeroUpper = ARCHSEM_WRITE_POLICY_ZERO_UPPER,
};

enum class RegisterRole : std::uint8_t {
    Physical = ARCHSEM_REGISTER_ROLE_PHYSICAL,
    Flag = ARCHSEM_REGISTER_ROLE_FLAG,
    System = ARCHSEM_REGISTER_ROLE_SYSTEM,
    ProgramCounter = ARCHSEM_REGISTER_ROLE_PROGRAM_COUNTER,
    Other = ARCHSEM_REGISTER_ROLE_OTHER,
};

enum class AddressSpace : std::uint8_t {
    Data = ARCHSEM_ADDRESS_SPACE_DATA,
    Code = ARCHSEM_ADDRESS_SPACE_CODE,
    Io = ARCHSEM_ADDRESS_SPACE_IO,
    Vendor = ARCHSEM_ADDRESS_SPACE_VENDOR,
    Other = ARCHSEM_ADDRESS_SPACE_OTHER,
};

enum class MayFault : std::uint8_t {
    Never = ARCHSEM_MAY_FAULT_NEVER,
    May = ARCHSEM_MAY_FAULT_MAY,
    Must = ARCHSEM_MAY_FAULT_MUST,
    Unknown = ARCHSEM_MAY_FAULT_UNKNOWN,
};

enum class Endian : std::uint8_t {
    Little = ARCHSEM_ENDIAN_LITTLE,
    Big = ARCHSEM_ENDIAN_BIG,
    Unknown = ARCHSEM_ENDIAN_UNKNOWN,
    Other = ARCHSEM_ENDIAN_OTHER,
};

enum class ControlKind : std::uint32_t {
    Fallthrough = ARCHSEM_CONTROL_FALLTHROUGH,
    Jump = ARCHSEM_CONTROL_JUMP,
    Branch = ARCHSEM_CONTROL_BRANCH,
    Switch = ARCHSEM_CONTROL_SWITCH,
    Call = ARCHSEM_CONTROL_CALL,
    Return = ARCHSEM_CONTROL_RETURN,
    Trap = ARCHSEM_CONTROL_TRAP,
    ConditionalTrap = ARCHSEM_CONTROL_CONDITIONAL_TRAP,
    Stop = ARCHSEM_CONTROL_STOP,
    Repeat = ARCHSEM_CONTROL_REPEAT,
    LoopLatch = ARCHSEM_CONTROL_LOOP_LATCH,
    Other = ARCHSEM_CONTROL_OTHER,
};

enum class SuccessorRole : std::uint32_t {
    Fallthrough = ARCHSEM_ROLE_FALLTHROUGH,
    Transfer = ARCHSEM_ROLE_TRANSFER,
    Taken = ARCHSEM_ROLE_TAKEN,
    NotTaken = ARCHSEM_ROLE_NOT_TAKEN,
    Case = ARCHSEM_ROLE_CASE,
    Default = ARCHSEM_ROLE_DEFAULT,
    CallTarget = ARCHSEM_ROLE_CALL_TARGET,
    ReturnTarget = ARCHSEM_ROLE_RETURN_TARGET,
    RepeatExit = ARCHSEM_ROLE_REPEAT_EXIT,
    Other = ARCHSEM_ROLE_OTHER,
};

enum class Guard : std::uint32_t {
    Always = ARCHSEM_GUARD_ALWAYS,
    When = ARCHSEM_GUARD_WHEN,
    Unless = ARCHSEM_GUARD_UNLESS,
    SelectorEquals = ARCHSEM_GUARD_SELECTOR_EQUALS,
    SelectorDefault = ARCHSEM_GUARD_SELECTOR_DEFAULT,
    Other = ARCHSEM_GUARD_OTHER,
};

enum class Destination : std::uint32_t {
    NextInstruction = ARCHSEM_DEST_NEXT_INSTRUCTION,
    Direct = ARCHSEM_DEST_DIRECT,
    Indirect = ARCHSEM_DEST_INDIRECT,
    Trap = ARCHSEM_DEST_TRAP,
    Stop = ARCHSEM_DEST_STOP,
    Incomplete = ARCHSEM_DEST_INCOMPLETE,
    Other = ARCHSEM_DEST_OTHER,
};

enum class Flow : std::uint32_t {
    Sequential = ARCHSEM_FLOW_SEQUENTIAL,
    UnconditionalBranch = ARCHSEM_FLOW_UNCONDITIONAL_BRANCH,
    ConditionalBranch = ARCHSEM_FLOW_CONDITIONAL_BRANCH,
    Call = ARCHSEM_FLOW_CALL,
    IndirectCall = ARCHSEM_FLOW_INDIRECT_CALL,
    IndirectBranch = ARCHSEM_FLOW_INDIRECT_BRANCH,
    Return = ARCHSEM_FLOW_RETURN,
    Interrupt = ARCHSEM_FLOW_INTERRUPT,
    Exception = ARCHSEM_FLOW_EXCEPTION,
    Other = ARCHSEM_FLOW_OTHER,
};

enum class Coverage : std::uint32_t {
    Exact = ARCHSEM_COVERAGE_EXACT,
    ConservativeOverapproximation = ARCHSEM_COVERAGE_CONSERVATIVE_OVERAPPROXIMATION,
    Underapproximation = ARCHSEM_COVERAGE_UNDERAPPROXIMATION,
    MixedPartial = ARCHSEM_COVERAGE_MIXED_PARTIAL,
    OpaqueDataflow = ARCHSEM_COVERAGE_OPAQUE_DATAFLOW,
    Unsupported = ARCHSEM_COVERAGE_UNSUPPORTED,
    Unknown = ARCHSEM_COVERAGE_UNKNOWN,
};

enum class TargetKind : std::uint32_t {
    Block = ARCHSEM_TARGET_BLOCK,
    Direct = ARCHSEM_TARGET_DIRECT,
    Indirect = ARCHSEM_TARGET_INDIRECT,
};

enum class TerminatorKind : std::uint32_t {
    Jump = ARCHSEM_TERM_JUMP,
    Branch = ARCHSEM_TERM_BRANCH,
    Switch = ARCHSEM_TERM_SWITCH,
    Call = ARCHSEM_TERM_CALL,
    Return = ARCHSEM_TERM_RETURN,
    Trap = ARCHSEM_TERM_TRAP,
    ConditionalTrap = ARCHSEM_TERM_CONDITIONAL_TRAP,
    Stop = ARCHSEM_TERM_STOP,
    Repeat = ARCHSEM_TERM_REPEAT,
    Unreachable = ARCHSEM_TERM_UNREACHABLE,
    Other = ARCHSEM_TERM_OTHER,
};

using ValueId = archsem_value_id;
inline constexpr ValueId kNoValue = ARCHSEM_NO_VALUE;

// ─── errors ────────────────────────────────────────────────────────────────

class Error : public std::runtime_error {
public:
    Error(Status status, const std::string &message)
        : std::runtime_error(message), status_(status) {}
    Status status() const noexcept { return status_; }

private:
    Status status_;
};

namespace detail {

inline std::string_view view(const char *text) noexcept {
    return text != nullptr ? std::string_view(text) : std::string_view();
}

struct ErrorDeleter {
    void operator()(archsem_error *error) const noexcept { archsem_error_free(error); }
};
using ErrorPtr = std::unique_ptr<archsem_error, ErrorDeleter>;

inline std::string take_message(archsem_error *raw) {
    ErrorPtr error(raw);
    return error ? std::string(view(archsem_error_message(error.get()))) : std::string();
}

// A contiguous range of C records yielding a view type per element.
template <class Record, class View>
class RecordRange {
public:
    class iterator {
    public:
        using iterator_category = std::random_access_iterator_tag;
        using value_type = View;
        using difference_type = std::ptrdiff_t;
        using pointer = void;
        using reference = View;

        iterator() = default;
        explicit iterator(const Record *at) : at_(at) {}
        View operator*() const { return View(at_); }
        View operator[](difference_type n) const { return View(at_ + n); }
        iterator &operator++() { ++at_; return *this; }
        iterator operator++(int) { iterator old = *this; ++at_; return old; }
        iterator &operator--() { --at_; return *this; }
        iterator operator--(int) { iterator old = *this; --at_; return old; }
        iterator &operator+=(difference_type n) { at_ += n; return *this; }
        iterator &operator-=(difference_type n) { at_ -= n; return *this; }
        friend iterator operator+(iterator it, difference_type n) { return it += n; }
        friend iterator operator+(difference_type n, iterator it) { return it += n; }
        friend iterator operator-(iterator it, difference_type n) { return it -= n; }
        friend difference_type operator-(iterator a, iterator b) { return a.at_ - b.at_; }
        friend bool operator==(iterator a, iterator b) { return a.at_ == b.at_; }
        friend bool operator!=(iterator a, iterator b) { return a.at_ != b.at_; }
        friend bool operator<(iterator a, iterator b) { return a.at_ < b.at_; }
        friend bool operator>(iterator a, iterator b) { return a.at_ > b.at_; }
        friend bool operator<=(iterator a, iterator b) { return a.at_ <= b.at_; }
        friend bool operator>=(iterator a, iterator b) { return a.at_ >= b.at_; }

    private:
        const Record *at_ = nullptr;
    };

    RecordRange() = default;
    RecordRange(const Record *data, std::size_t size) : data_(data), size_(size) {}

    iterator begin() const { return iterator(data_); }
    iterator end() const { return iterator(data_ + size_); }
    std::size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }
    View operator[](std::size_t i) const { return View(data_ + i); }
    View front() const { return View(data_); }
    View back() const { return View(data_ + size_ - 1); }

private:
    const Record *data_ = nullptr;
    std::size_t size_ = 0;
};

}  // namespace detail

// A minimal read-only std::span stand-in for C++17.
template <class T>
class Span {
public:
    Span() = default;
    Span(const T *data, std::size_t size) : data_(data), size_(size) {}
    const T *begin() const { return data_; }
    const T *end() const { return data_ + size_; }
    const T *data() const { return data_; }
    std::size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }
    const T &operator[](std::size_t i) const { return data_[i]; }
    const T &front() const { return data_[0]; }
    const T &back() const { return data_[size_ - 1]; }
    std::vector<T> to_vector() const { return std::vector<T>(begin(), end()); }

private:
    const T *data_ = nullptr;
    std::size_t size_ = 0;
};

// ─── registers and memory ─────────────────────────────────────────────────

class Register {
public:
    explicit Register(const archsem_register *raw) : raw_(raw) {}
    std::uint32_t cid() const { return raw_->cid; }
    std::uint16_t offset() const { return raw_->offset; }
    std::uint16_t bits() const { return raw_->bits; }
    std::uint8_t bank() const { return raw_->bank; }
    RegisterRole role() const { return static_cast<RegisterRole>(raw_->role); }
    std::string_view name() const { return detail::view(raw_->name); }
    // Same architectural slot and slice, ignoring the access width.
    bool same_slot(const Register &other) const {
        return cid() == other.cid() && bank() == other.bank() && role() == other.role() &&
               offset() == other.offset();
    }
    friend bool operator==(const Register &a, const Register &b) {
        return a.same_slot(b) && a.bits() == b.bits();
    }
    friend bool operator!=(const Register &a, const Register &b) { return !(a == b); }
    const archsem_register &raw() const { return *raw_; }

private:
    const archsem_register *raw_;
};

class Memory {
public:
    explicit Memory(const archsem_memory *raw) : raw_(raw) {}
    std::uint16_t address_bits() const { return raw_->address_bits; }
    std::uint16_t data_bits() const { return raw_->data_bits; }
    AddressSpace space() const { return static_cast<AddressSpace>(raw_->space); }
    std::uint16_t vendor_space() const { return raw_->vendor_space; }
    MayFault may_fault() const { return static_cast<MayFault>(raw_->may_fault); }
    Endian endian() const { return static_cast<Endian>(raw_->endian); }
    // The complete access contract, rendered as text.
    std::string_view detail() const { return detail::view(raw_->detail); }
    const archsem_memory &raw() const { return *raw_; }

private:
    const archsem_memory *raw_;
};

// ─── register files ───────────────────────────────────────────────────────

enum class CpuFlag : std::uint32_t {
    None = ARCHSEM_CPU_FLAG_NONE,
    Carry = ARCHSEM_CPU_FLAG_CARRY,
    Zero = ARCHSEM_CPU_FLAG_ZERO,
    Sign = ARCHSEM_CPU_FLAG_SIGN,
    Overflow = ARCHSEM_CPU_FLAG_OVERFLOW,
    Parity = ARCHSEM_CPU_FLAG_PARITY,
    AuxCarry = ARCHSEM_CPU_FLAG_AUX_CARRY,
    Direction = ARCHSEM_CPU_FLAG_DIRECTION,
    Other = ARCHSEM_CPU_FLAG_OTHER,
};

// One register view of an architecture (archsem_register_info).
class RegisterInfo {
public:
    explicit RegisterInfo(const archsem_register_info *raw) : raw_(raw) {}
    Register reg() const { return Register(&raw_->reg); }
    std::string_view name() const { return detail::view(raw_->reg.name); }
    // Index of the storage parent in RegisterFile::registers().
    std::uint32_t parent_index() const { return raw_->parent; }
    std::uint32_t flags() const { return raw_->flags; }
    bool is_parent() const { return (raw_->flags & ARCHSEM_REGISTER_INFO_PARENT) != 0; }
    bool is_stack_pointer() const {
        return (raw_->flags & ARCHSEM_REGISTER_INFO_STACK_POINTER) != 0;
    }
    bool is_link_register() const {
        return (raw_->flags & ARCHSEM_REGISTER_INFO_LINK_REGISTER) != 0;
    }
    bool is_zero_register() const {
        return (raw_->flags & ARCHSEM_REGISTER_INFO_ZERO_REGISTER) != 0;
    }
    bool is_status_flag() const { return (raw_->flags & ARCHSEM_REGISTER_INFO_STATUS_FLAG) != 0; }
    bool is_program_counter() const {
        return (raw_->flags & ARCHSEM_REGISTER_INFO_PROGRAM_COUNTER) != 0;
    }
    CpuFlag flag() const { return static_cast<CpuFlag>(raw_->flag); }
    std::string_view bank_name() const { return detail::view(raw_->bank_name); }
    friend bool operator==(const RegisterInfo &a, const RegisterInfo &b) { return a.raw_ == b.raw_; }
    friend bool operator!=(const RegisterInfo &a, const RegisterInfo &b) { return a.raw_ != b.raw_; }
    const archsem_register_info &raw() const { return *raw_; }

private:
    const archsem_register_info *raw_;
};

// The register file of an architecture: every register view and its storage
// parent. One state field per parent() holds the whole machine state; a
// node's register (cid, offset, bits) is bits [offset, offset + bits) of it.
class RegisterFile {
public:
    explicit RegisterFile(Arch arch) : arch_(static_cast<std::uint32_t>(arch)) {
        std::size_t count = 0;
        data_ = archsem_arch_registers(arch_, &count);
        count_ = count;
    }
    detail::RecordRange<archsem_register_info, RegisterInfo> registers() const {
        return {data_, count_};
    }
    // The storage parents, one per architectural register.
    std::vector<RegisterInfo> parents() const {
        std::vector<RegisterInfo> out;
        for (RegisterInfo info : registers())
            if (info.is_parent()) out.push_back(info);
        return out;
    }
    RegisterInfo parent(const RegisterInfo &info) const {
        return RegisterInfo(data_ + info.parent_index());
    }
    // The parent of any view or slice (a node's reg()), if it is this
    // architecture's.
    std::optional<RegisterInfo> parent_of(const Register &reg) const {
        return wrap(archsem_arch_register_parent(arch_, &reg.raw()));
    }
    // The entry for exactly this register and width.
    std::optional<RegisterInfo> find(const Register &reg) const {
        return wrap(archsem_arch_find_register(arch_, &reg.raw()));
    }
    std::optional<RegisterInfo> find(const std::string &name) const {
        return wrap(archsem_arch_find_register_by_name(arch_, name.c_str()));
    }
    std::optional<RegisterInfo> stack_pointer() const {
        for (RegisterInfo info : registers())
            if (info.is_parent() && info.is_stack_pointer()) return info;
        return std::nullopt;
    }

private:
    static std::optional<RegisterInfo> wrap(const archsem_register_info *raw) {
        if (raw == nullptr) return std::nullopt;
        return RegisterInfo(raw);
    }

    std::uint32_t arch_;
    const archsem_register_info *data_ = nullptr;
    std::size_t count_ = 0;
};

// ─── optimization ─────────────────────────────────────────────────────────

enum class ExitLiveness : std::uint32_t {
    AllWritten = ARCHSEM_EXIT_LIVENESS_ALL_WRITTEN,
    Explicit = ARCHSEM_EXIT_LIVENESS_EXPLICIT,
    ExplicitSlices = ARCHSEM_EXIT_LIVENESS_EXPLICIT_SLICES,
    PerExit = ARCHSEM_EXIT_LIVENESS_PER_EXIT,
    Abi = ARCHSEM_EXIT_LIVENESS_ABI,
};

enum class ExitKind : std::uint32_t {
    Return = ARCHSEM_EXIT_KIND_RETURN,
    Call = ARCHSEM_EXIT_KIND_CALL,
    Direct = ARCHSEM_EXIT_KIND_DIRECT,
    Indirect = ARCHSEM_EXIT_KIND_INDIRECT,
    Trap = ARCHSEM_EXIT_KIND_TRAP,
    Stop = ARCHSEM_EXIT_KIND_STOP,
    Repeat = ARCHSEM_EXIT_KIND_REPEAT,
};

enum class ExitRootsKind : std::uint32_t {
    AllWritten = ARCHSEM_EXIT_ROOTS_ALL_WRITTEN,
    Explicit = ARCHSEM_EXIT_ROOTS_EXPLICIT,
    ExplicitSlices = ARCHSEM_EXIT_ROOTS_EXPLICIT_SLICES,
    AllWrittenExceptStatusFlags = ARCHSEM_EXIT_ROOTS_ALL_WRITTEN_EXCEPT_STATUS_FLAGS,
};

// A register in optimization options: a structural identity (for example a
// node's reg()), or a name the library resolves ("rax", "zf", "x0").
class RegisterSpec {
public:
    static RegisterSpec named(std::string name) {
        RegisterSpec spec;
        spec.name_ = std::move(name);
        return spec;
    }
    static RegisterSpec of(const archsem_register &raw) {
        RegisterSpec spec;
        spec.raw_ = raw;
        spec.raw_.name = nullptr;
        return spec;
    }
    static RegisterSpec of(const Register &reg) { return of(reg.raw()); }

    // The C record; for a named register, valid while this spec is.
    archsem_register raw() const {
        if (!name_) return raw_;
        archsem_register named{};
        named.name = name_->c_str();
        return named;
    }

private:
    RegisterSpec() = default;
    archsem_register raw_{};
    std::optional<std::string> name_;
};

// The registers live at one kind of exit.
struct ExitRoots {
    ExitRootsKind kind = ExitRootsKind::AllWritten;
    std::vector<RegisterSpec> registers;
};

// What every callee reads and defines.
struct CallSummary {
    std::vector<RegisterSpec> inputs;
    std::vector<RegisterSpec> outputs;
    bool returns = true;
};

// Optimization settings (archsem_optimize_options). The defaults are what
// LifterOptions{true} selects.
struct OptimizeOptions {
    std::uint32_t flags = 0;                    // ARCHSEM_OPTIMIZE_*
    std::uint32_t disabled_fragment_passes = 0; // ARCHSEM_FRAGMENT_PASS_*
    std::uint32_t disabled_function_passes = 0; // ARCHSEM_FUNCTION_PASS_*
    std::uint32_t max_iterations = 0;           // 0: the default (8)
    ExitLiveness exit_liveness = ExitLiveness::AllWritten;
    // Explicit / ExplicitSlices.
    std::vector<RegisterSpec> live_registers;
    // PerExit: roots per ExitKind (unset kinds are AllWritten).
    std::array<ExitRoots, ARCHSEM_EXIT_KIND_COUNT> exit_roots{};
    // PerExit: every call's callee.
    std::optional<CallSummary> call_summary;

    // Status flags dead at returns and calls and clobbered by callees.
    static OptimizeOptions abi() {
        OptimizeOptions options;
        options.exit_liveness = ExitLiveness::Abi;
        return options;
    }
    // Registers at fault boundaries (memory, opaque operations, explicit
    // faults, traps) are unobserved, so writes before them may die.
    OptimizeOptions &assume_fault_state_unobserved(bool assume = true) {
        if (assume)
            flags |= ARCHSEM_OPTIMIZE_ASSUME_FAULT_STATE_UNOBSERVED;
        else
            flags &= ~ARCHSEM_OPTIMIZE_ASSUME_FAULT_STATE_UNOBSERVED;
        return *this;
    }
    // Canonicalize the CFG after the function passes (see
    // DiscoveryOptions::canonicalize_cfg).
    OptimizeOptions &canonicalize_cfg(bool canonicalize = true) {
        if (canonicalize)
            flags |= ARCHSEM_OPTIMIZE_CANONICALIZE_CFG;
        else
            flags &= ~ARCHSEM_OPTIMIZE_CANONICALIZE_CFG;
        return *this;
    }
    OptimizeOptions &roots(ExitKind kind, ExitRoots roots) {
        exit_liveness = ExitLiveness::PerExit;
        exit_roots[static_cast<std::size_t>(kind)] = std::move(roots);
        return *this;
    }
};

namespace detail {

// An archsem_optimize_options record and the arrays it points at. Valid
// while the OptimizeOptions it was built from is; not movable.
class OptimizeRecord {
public:
    explicit OptimizeRecord(const OptimizeOptions &options) {
        record_.struct_size = sizeof record_;
        record_.flags = options.flags;
        record_.disabled_fragment_passes = options.disabled_fragment_passes;
        record_.disabled_function_passes = options.disabled_function_passes;
        record_.max_iterations = options.max_iterations;
        record_.exit_liveness = static_cast<std::uint32_t>(options.exit_liveness);
        live_ = raw(options.live_registers);
        record_.live_registers = live_.data();
        record_.live_register_count = live_.size();
        if (options.exit_liveness == ExitLiveness::PerExit) {
            for (const ExitRoots &roots : options.exit_roots) root_registers_.push_back(raw(roots.registers));
            for (std::size_t i = 0; i < options.exit_roots.size(); ++i) {
                archsem_exit_roots entry{};
                entry.kind = static_cast<std::uint32_t>(options.exit_roots[i].kind);
                entry.registers = root_registers_[i].data();
                entry.register_count = root_registers_[i].size();
                roots_.push_back(entry);
            }
            record_.exit_roots = roots_.data();
            record_.exit_root_count = roots_.size();
            if (options.call_summary) {
                inputs_ = raw(options.call_summary->inputs);
                outputs_ = raw(options.call_summary->outputs);
                call_.inputs = inputs_.data();
                call_.input_count = inputs_.size();
                call_.outputs = outputs_.data();
                call_.output_count = outputs_.size();
                call_.flags = options.call_summary->returns ? 0 : ARCHSEM_CALL_NO_RETURN;
                record_.call_summary = &call_;
            }
        }
    }
    OptimizeRecord(const OptimizeRecord &) = delete;
    OptimizeRecord &operator=(const OptimizeRecord &) = delete;

    const archsem_optimize_options *get() const { return &record_; }

private:
    static std::vector<archsem_register> raw(const std::vector<RegisterSpec> &specs) {
        std::vector<archsem_register> out;
        out.reserve(specs.size());
        for (const RegisterSpec &spec : specs) out.push_back(spec.raw());
        return out;
    }

    archsem_optimize_options record_{};
    std::vector<archsem_register> live_;
    std::vector<std::vector<archsem_register>> root_registers_;
    std::vector<archsem_exit_roots> roots_;
    std::vector<archsem_register> inputs_;
    std::vector<archsem_register> outputs_;
    archsem_call_summary call_{};
};

}  // namespace detail

// ─── nodes ────────────────────────────────────────────────────────────────

class Node {
public:
    explicit Node(const archsem_node *raw) : raw_(raw) {}
    NodeKind kind() const { return static_cast<NodeKind>(raw_->kind); }
    // The raw kind-specific operation; prefer the typed accessors below.
    std::uint32_t op() const { return raw_->op; }
    std::string_view op_name() const { return detail::view(raw_->op_name); }
    BinOp binop() const { return static_cast<BinOp>(raw_->op); }
    UnOp unop() const { return static_cast<UnOp>(raw_->op); }
    CmpOp cmp() const { return static_cast<CmpOp>(raw_->op); }
    ConvertOp convert() const { return static_cast<ConvertOp>(raw_->op); }
    FpOp fpop() const { return static_cast<FpOp>(raw_->op); }
    AtomicOp atomic() const { return static_cast<AtomicOp>(raw_->op); }
    WritePolicy write_policy() const { return static_cast<WritePolicy>(raw_->op); }

    std::uint16_t bits() const { return raw_->bits; }
    std::uint32_t lane() const { return raw_->lane; }
    Span<ValueId> outputs() const { return {raw_->outputs, raw_->output_count}; }
    Span<ValueId> inputs() const { return {raw_->inputs, raw_->input_count}; }
    // The first (usually only) output.
    std::optional<ValueId> output() const {
        if (raw_->output_count == 0) return std::nullopt;
        return raw_->outputs[0];
    }
    ValueId input(std::size_t i) const { return raw_->inputs[i]; }
    std::uint64_t constant() const { return raw_->constant; }
    Span<std::uint64_t> limbs() const { return {raw_->limbs, raw_->limb_count}; }
    Register reg() const { return Register(&raw_->reg); }
    Memory memory() const { return Memory(&raw_->memory); }
    std::string_view detail() const { return detail::view(raw_->detail); }
    // TRAP_IF: the value carrying the fault's error code, when it has one.
    std::optional<ValueId> error_code() const {
        if (raw_->error_code == ARCHSEM_NO_VALUE) return std::nullopt;
        return raw_->error_code;
    }

    bool is_memory() const {
        switch (kind()) {
        case NodeKind::Load:
        case NodeKind::LoadCond:
        case NodeKind::Store:
        case NodeKind::StoreCond:
        case NodeKind::ProbeWrite:
        case NodeKind::AtomicRmw:
        case NodeKind::AtomicCmpxchg:
        case NodeKind::LoadExclusive:
        case NodeKind::StoreExclusive:
            return true;
        default:
            return false;
        }
    }
    const archsem_node &raw() const { return *raw_; }

private:
    const archsem_node *raw_;
};

// ─── control ──────────────────────────────────────────────────────────────

class Successor {
public:
    explicit Successor(const archsem_successor *raw) : raw_(raw) {}
    SuccessorRole role() const { return static_cast<SuccessorRole>(raw_->role); }
    std::uint32_t case_index() const { return raw_->case_index; }
    Guard guard() const { return static_cast<Guard>(raw_->guard); }
    ValueId guard_value() const { return raw_->guard_value; }
    std::uint64_t case_value() const { return raw_->case_value; }
    Destination destination() const { return static_cast<Destination>(raw_->destination); }
    // For NextInstruction and Direct destinations.
    std::optional<std::uint64_t> address() const {
        if (destination() == Destination::NextInstruction ||
            destination() == Destination::Direct)
            return raw_->address;
        return std::nullopt;
    }
    // For Indirect destinations.
    std::optional<ValueId> target_value() const {
        if (destination() != Destination::Indirect) return std::nullopt;
        return raw_->target_value;
    }
    std::string_view detail() const { return detail::view(raw_->detail); }
    const archsem_successor &raw() const { return *raw_; }

private:
    const archsem_successor *raw_;
};

class Control {
public:
    explicit Control(const archsem_control *raw) : raw_(raw) {}
    ControlKind kind() const { return static_cast<ControlKind>(raw_->kind); }
    std::optional<ValueId> condition() const {
        if (raw_->condition == kNoValue) return std::nullopt;
        return raw_->condition;
    }
    detail::RecordRange<archsem_successor, Successor> successors() const {
        return {raw_->successors, raw_->successor_count};
    }
    // The first successor with `role`, if any.
    std::optional<Successor> successor(SuccessorRole role) const {
        for (Successor s : successors())
            if (s.role() == role) return s;
        return std::nullopt;
    }
    std::string_view detail() const { return detail::view(raw_->detail); }
    const archsem_control &raw() const { return *raw_; }

private:
    const archsem_control *raw_;
};

// ─── fragments ────────────────────────────────────────────────────────────

// The outcome of a non-throwing call.
template <class T>
struct Result {
    Status status = Status::Ok;
    std::string message;
    // Set on success. For Lifter::try_lift_function with keep_partial, also
    // set on a discovery failure (the function then reports incomplete) or an
    // optimization failure (the function as the earlier passes left it).
    std::optional<T> value;

    bool ok() const { return status == Status::Ok; }
    explicit operator bool() const { return ok(); }
};

class Fragment;

// What a lift-instance fingerprint adds to what the lift recorded itself
// (architecture, decode context, address, exact bytes).
struct InstanceKey {
    std::string specification; // e.g. "intel-sdm"
    std::uint32_t revision = 0;
    // The code's version (a build id, a snapshot hash), if any.
    std::optional<std::vector<std::uint8_t>> code_epoch;

    archsem_instance_key raw() const {
        archsem_instance_key key{};
        key.struct_size = sizeof key;
        key.specification_revision = revision;
        key.specification = specification.c_str();
        if (code_epoch) {
            static const std::uint8_t empty = 0;
            key.code_epoch = code_epoch->empty() ? &empty : code_epoch->data();
            key.code_epoch_len = code_epoch->size();
        }
        return key;
    }
};

// ─── typed node details ───────────────────────────────────────────────────

enum class FpKind : std::uint32_t {
    Binary = ARCHSEM_FP_BINARY,
    Fma = ARCHSEM_FP_FMA,
    Unary = ARCHSEM_FP_UNARY,
    Compare = ARCHSEM_FP_COMPARE,
    Convert = ARCHSEM_FP_CONVERT,
    ToInteger = ARCHSEM_FP_TO_INTEGER,
    FromInteger = ARCHSEM_FP_FROM_INTEGER,
};

enum class FpUnOp : std::uint32_t {
    None = ARCHSEM_OP_NONE,
    Sqrt = ARCHSEM_FPUNOP_SQRT,
    Neg = ARCHSEM_FPUNOP_NEG,
    Abs = ARCHSEM_FPUNOP_ABS,
    Round = ARCHSEM_FPUNOP_ROUND,
    Sin = ARCHSEM_FPUNOP_SIN,
    Cos = ARCHSEM_FPUNOP_COS,
    Tan = ARCHSEM_FPUNOP_TAN,
    Exp2M1 = ARCHSEM_FPUNOP_EXP2M1,
    Unknown = ARCHSEM_OP_UNKNOWN,
};

enum class FpCmp : std::uint32_t {
    None = ARCHSEM_OP_NONE,
    Oeq = ARCHSEM_FPCMP_OEQ,
    One = ARCHSEM_FPCMP_ONE,
    Olt = ARCHSEM_FPCMP_OLT,
    Ole = ARCHSEM_FPCMP_OLE,
    Ogt = ARCHSEM_FPCMP_OGT,
    Oge = ARCHSEM_FPCMP_OGE,
    Ord = ARCHSEM_FPCMP_ORD,
    Uno = ARCHSEM_FPCMP_UNO,
    Ueq = ARCHSEM_FPCMP_UEQ,
    Une = ARCHSEM_FPCMP_UNE,
    Unknown = ARCHSEM_OP_UNKNOWN,
};

enum class Rounding : std::uint32_t {
    Dynamic = ARCHSEM_ROUND_DYNAMIC,
    NearestEven = ARCHSEM_ROUND_NEAREST_EVEN,
    NearestAway = ARCHSEM_ROUND_NEAREST_AWAY,
    Zero = ARCHSEM_ROUND_ZERO,
    Up = ARCHSEM_ROUND_UP,
    Down = ARCHSEM_ROUND_DOWN,
    Odd = ARCHSEM_ROUND_ODD,
};

enum class FpFormat : std::uint8_t {
    None = ARCHSEM_FP_FORMAT_NONE,
    F16 = ARCHSEM_FP_FORMAT_F16,
    BF16 = ARCHSEM_FP_FORMAT_BF16,
    F32 = ARCHSEM_FP_FORMAT_F32,
    F64 = ARCHSEM_FP_FORMAT_F64,
    F80 = ARCHSEM_FP_FORMAT_F80,
    F128 = ARCHSEM_FP_FORMAT_F128,
    Other = ARCHSEM_FP_FORMAT_OTHER,
};

// The floating-point operation of a node (FragmentRef::fp).
class FpInfo {
public:
    explicit FpInfo(const archsem_fp_info *raw) : raw_(raw) {}
    FpKind kind() const { return static_cast<FpKind>(raw_->kind); }
    std::uint32_t op() const { return raw_->op; }
    FpOp binop() const { return static_cast<FpOp>(raw_->op); }       // Binary
    FpUnOp unop() const { return static_cast<FpUnOp>(raw_->op); }    // Unary
    FpCmp predicate() const { return static_cast<FpCmp>(raw_->op); } // Compare
    Rounding rounding() const { return static_cast<Rounding>(raw_->round); }
    std::uint16_t bits() const { return raw_->bits; }
    std::uint16_t result_bits() const { return raw_->result_bits; }
    FpFormat format() const { return static_cast<FpFormat>(raw_->format); }
    FpFormat result_format() const { return static_cast<FpFormat>(raw_->result_format); }
    bool is_signed() const { return raw_->is_signed != 0; }
    // The value holding the raised IEEE exceptions (ARCHSEM_FP_STATUS_*).
    std::optional<ValueId> status() const {
        if (raw_->status == kNoValue) return std::nullopt;
        return raw_->status;
    }
    const archsem_fp_info &raw() const { return *raw_; }

private:
    const archsem_fp_info *raw_;
};

enum class AccessClass : std::uint32_t {
    NormalData = ARCHSEM_ACCESS_CLASS_NORMAL_DATA,
    InstructionFetch = ARCHSEM_ACCESS_CLASS_INSTRUCTION_FETCH,
    Stack = ARCHSEM_ACCESS_CLASS_STACK,
    PageTable = ARCHSEM_ACCESS_CLASS_PAGE_TABLE,
    Device = ARCHSEM_ACCESS_CLASS_DEVICE,
    PortIo = ARCHSEM_ACCESS_CLASS_PORT_IO,
    Tag = ARCHSEM_ACCESS_CLASS_TAG,
    CacheMaintenance = ARCHSEM_ACCESS_CLASS_CACHE_MAINTENANCE,
    Prefetch = ARCHSEM_ACCESS_CLASS_PREFETCH,
    Debug = ARCHSEM_ACCESS_CLASS_DEBUG,
    Opaque = ARCHSEM_ACCESS_CLASS_OPAQUE,
    Vendor = ARCHSEM_ACCESS_CLASS_VENDOR,
    Other = ARCHSEM_ACCESS_CLASS_OTHER,
};

enum class Alignment : std::uint32_t {
    Unknown = ARCHSEM_ALIGNMENT_UNKNOWN,
    Unaligned = ARCHSEM_ALIGNMENT_UNALIGNED,
    AtLeast = ARCHSEM_ALIGNMENT_AT_LEAST,
    Required = ARCHSEM_ALIGNMENT_REQUIRED,
    Other = ARCHSEM_ALIGNMENT_OTHER,
};

enum class AlignmentUnit : std::uint32_t {
    Bit = ARCHSEM_ALIGNMENT_UNIT_BIT,
    Byte = ARCHSEM_ALIGNMENT_UNIT_BYTE,
    AddressableUnit = ARCHSEM_ALIGNMENT_UNIT_ADDRESSABLE_UNIT,
    Other = ARCHSEM_ALIGNMENT_UNIT_OTHER,
};

enum class MemoryOrder : std::uint32_t {
    NotApplicable = ARCHSEM_MEMORY_ORDER_NOT_APPLICABLE,
    Unordered = ARCHSEM_MEMORY_ORDER_UNORDERED,
    Unknown = ARCHSEM_MEMORY_ORDER_UNKNOWN,
    Relaxed = ARCHSEM_MEMORY_ORDER_RELAXED,
    Acquire = ARCHSEM_MEMORY_ORDER_ACQUIRE,
    Release = ARCHSEM_MEMORY_ORDER_RELEASE,
    AcqRel = ARCHSEM_MEMORY_ORDER_ACQ_REL,
    SeqCst = ARCHSEM_MEMORY_ORDER_SEQ_CST,
    Other = ARCHSEM_MEMORY_ORDER_OTHER,
};

enum class Atomicity : std::uint32_t {
    NonAtomic = ARCHSEM_ATOMICITY_NON_ATOMIC,
    Atomic = ARCHSEM_ATOMICITY_ATOMIC,
    Unknown = ARCHSEM_ATOMICITY_UNKNOWN,
    Other = ARCHSEM_ATOMICITY_OTHER,
};

enum class MemoryScope : std::uint32_t {
    Thread = ARCHSEM_MEMORY_SCOPE_THREAD,
    Core = ARCHSEM_MEMORY_SCOPE_CORE,
    Cluster = ARCHSEM_MEMORY_SCOPE_CLUSTER,
    Device = ARCHSEM_MEMORY_SCOPE_DEVICE,
    System = ARCHSEM_MEMORY_SCOPE_SYSTEM,
    Custom = ARCHSEM_MEMORY_SCOPE_CUSTOM,
    Unknown = ARCHSEM_MEMORY_SCOPE_UNKNOWN,
    Other = ARCHSEM_MEMORY_SCOPE_OTHER,
};

enum class Shareability : std::uint32_t {
    AddressSpace = ARCHSEM_SHAREABILITY_ADDRESS_SPACE,
    NonShareable = ARCHSEM_SHAREABILITY_NON_SHAREABLE,
    Inner = ARCHSEM_SHAREABILITY_INNER,
    Outer = ARCHSEM_SHAREABILITY_OUTER,
    Device = ARCHSEM_SHAREABILITY_DEVICE,
    FullSystem = ARCHSEM_SHAREABILITY_FULL_SYSTEM,
    Custom = ARCHSEM_SHAREABILITY_CUSTOM,
    Unknown = ARCHSEM_SHAREABILITY_UNKNOWN,
    Other = ARCHSEM_SHAREABILITY_OTHER,
};

enum class Volatility : std::uint32_t {
    NonVolatile = ARCHSEM_VOLATILITY_NON_VOLATILE,
    Volatile = ARCHSEM_VOLATILITY_VOLATILE,
    AddressDependent = ARCHSEM_VOLATILITY_ADDRESS_DEPENDENT,
    Unknown = ARCHSEM_VOLATILITY_UNKNOWN,
    Other = ARCHSEM_VOLATILITY_OTHER,
};

enum class MemoryGuard : std::uint32_t {
    Unconditional = ARCHSEM_MEMORY_GUARD_UNCONDITIONAL,
    Conditional = ARCHSEM_MEMORY_GUARD_CONDITIONAL,
    Other = ARCHSEM_MEMORY_GUARD_OTHER,
};

enum class FalseEffect : std::uint32_t {
    None = ARCHSEM_FALSE_EFFECT_NONE,
    SuppressAccessAndFaults = ARCHSEM_FALSE_EFFECT_SUPPRESS_ACCESS_AND_FAULTS,
    SuppressTransferOnly = ARCHSEM_FALSE_EFFECT_SUPPRESS_TRANSFER_ONLY,
    Unknown = ARCHSEM_FALSE_EFFECT_UNKNOWN,
    Other = ARCHSEM_FALSE_EFFECT_OTHER,
};

enum class FalseLoad : std::uint32_t {
    NotApplicable = ARCHSEM_FALSE_LOAD_NOT_APPLICABLE,
    Zero = ARCHSEM_FALSE_LOAD_ZERO,
    AllOnes = ARCHSEM_FALSE_LOAD_ALL_ONES,
    Preserve = ARCHSEM_FALSE_LOAD_PRESERVE,
    Constant = ARCHSEM_FALSE_LOAD_CONSTANT,
    Unknown = ARCHSEM_FALSE_LOAD_UNKNOWN,
    Other = ARCHSEM_FALSE_LOAD_OTHER,
};

enum class TransferMask : std::uint32_t {
    All = ARCHSEM_TRANSFER_MASK_ALL,
    Constant = ARCHSEM_TRANSFER_MASK_CONSTANT,
    Dynamic = ARCHSEM_TRANSFER_MASK_DYNAMIC,
    Unknown = ARCHSEM_TRANSFER_MASK_UNKNOWN,
    Other = ARCHSEM_TRANSFER_MASK_OTHER,
};

enum class Reservation : std::uint32_t {
    None = ARCHSEM_RESERVATION_NONE,
    Establish = ARCHSEM_RESERVATION_ESTABLISH,
    TestAndClear = ARCHSEM_RESERVATION_TEST_AND_CLEAR,
    Clear = ARCHSEM_RESERVATION_CLEAR,
    Test = ARCHSEM_RESERVATION_TEST,
    Unknown = ARCHSEM_RESERVATION_UNKNOWN,
    Other = ARCHSEM_RESERVATION_OTHER,
};

enum class FenceKind : std::uint32_t {
    Memory = ARCHSEM_FENCE_KIND_MEMORY,
    InstructionSynchronization = ARCHSEM_FENCE_KIND_INSTRUCTION_SYNCHRONIZATION,
    Speculation = ARCHSEM_FENCE_KIND_SPECULATION,
    Combined = ARCHSEM_FENCE_KIND_COMBINED,
    Custom = ARCHSEM_FENCE_KIND_CUSTOM,
    Unknown = ARCHSEM_FENCE_KIND_UNKNOWN,
    Other = ARCHSEM_FENCE_KIND_OTHER,
};

enum class FenceAccess : std::uint32_t {
    Reads = ARCHSEM_FENCE_ACCESS_READS,
    Writes = ARCHSEM_FENCE_ACCESS_WRITES,
    ReadsAndWrites = ARCHSEM_FENCE_ACCESS_READS_AND_WRITES,
    InstructionFetch = ARCHSEM_FENCE_ACCESS_INSTRUCTION_FETCH,
    All = ARCHSEM_FENCE_ACCESS_ALL,
    Custom = ARCHSEM_FENCE_ACCESS_CUSTOM,
    Unknown = ARCHSEM_FENCE_ACCESS_UNKNOWN,
    Other = ARCHSEM_FENCE_ACCESS_OTHER,
};

enum class FenceCompletion : std::uint32_t {
    OrderingOnly = ARCHSEM_FENCE_COMPLETION_ORDERING_ONLY,
    CompleteAccesses = ARCHSEM_FENCE_COMPLETION_COMPLETE_ACCESSES,
    SynchronizeInstructionStream = ARCHSEM_FENCE_COMPLETION_SYNCHRONIZE_INSTRUCTION_STREAM,
    Aarch64DataSynchronization = ARCHSEM_FENCE_COMPLETION_AARCH64_DATA_SYNCHRONIZATION,
    Custom = ARCHSEM_FENCE_COMPLETION_CUSTOM,
    Unknown = ARCHSEM_FENCE_COMPLETION_UNKNOWN,
    Other = ARCHSEM_FENCE_COMPLETION_OTHER,
};

enum class Aarch64DsbMaintenance : std::uint32_t {
    NotApplicable = ARCHSEM_AARCH64_DSB_MAINTENANCE_NOT_APPLICABLE,
    None = ARCHSEM_AARCH64_DSB_MAINTENANCE_NONE,
    NonShareable = ARCHSEM_AARCH64_DSB_MAINTENANCE_NON_SHAREABLE,
    InnerShareable = ARCHSEM_AARCH64_DSB_MAINTENANCE_INNER_SHAREABLE,
    OuterShareable = ARCHSEM_AARCH64_DSB_MAINTENANCE_OUTER_SHAREABLE,
    Other = ARCHSEM_AARCH64_DSB_MAINTENANCE_OTHER,
};

enum class Aarch64DsbXs : std::uint32_t {
    NotApplicable = ARCHSEM_AARCH64_DSB_XS_NOT_APPLICABLE,
    ByHcrxEl2 = ARCHSEM_AARCH64_DSB_XS_BY_HCRX_EL2,
    XsZero = ARCHSEM_AARCH64_DSB_XS_ZERO,
    Other = ARCHSEM_AARCH64_DSB_XS_OTHER,
};

enum class FaultTrigger : std::uint32_t {
    Privileged = ARCHSEM_FAULT_TRIGGER_PRIVILEGED,
    DivideByZero = ARCHSEM_FAULT_TRIGGER_DIVIDE_BY_ZERO,
    Alignment = ARCHSEM_FAULT_TRIGGER_ALIGNMENT,
    Undefined = ARCHSEM_FAULT_TRIGGER_UNDEFINED,
    Page = ARCHSEM_FAULT_TRIGGER_PAGE,
    Software = ARCHSEM_FAULT_TRIGGER_SOFTWARE,
    Breakpoint = ARCHSEM_FAULT_TRIGGER_BREAKPOINT,
    Overflow = ARCHSEM_FAULT_TRIGGER_OVERFLOW,
    Other = ARCHSEM_FAULT_TRIGGER_OTHER,
};

enum class FaultClass : std::uint32_t {
    Fault = ARCHSEM_FAULT_CLASS_FAULT,
    Trap = ARCHSEM_FAULT_CLASS_TRAP,
    Abort = ARCHSEM_FAULT_CLASS_ABORT,
    Other = ARCHSEM_FAULT_CLASS_OTHER,
};

enum class ChoiceScope : std::uint32_t {
    FreshPerObservation = ARCHSEM_CHOICE_SCOPE_FRESH_PER_OBSERVATION,
    ProducedValue = ARCHSEM_CHOICE_SCOPE_PRODUCED_VALUE,
    InstructionExecution = ARCHSEM_CHOICE_SCOPE_INSTRUCTION_EXECUTION,
    ExecutionSession = ARCHSEM_CHOICE_SCOPE_EXECUTION_SESSION,
    MachineProfile = ARCHSEM_CHOICE_SCOPE_MACHINE_PROFILE,
    ExternallySupplied = ARCHSEM_CHOICE_SCOPE_EXTERNALLY_SUPPLIED,
    Other = ARCHSEM_CHOICE_SCOPE_OTHER,
};

enum class ChoiceKind : std::uint32_t {
    Unspecified = ARCHSEM_CHOICE_KIND_UNSPECIFIED,
    ConstrainedUnpredictable = ARCHSEM_CHOICE_KIND_CONSTRAINED_UNPREDICTABLE,
    ImplementationDefined = ARCHSEM_CHOICE_KIND_IMPLEMENTATION_DEFINED,
    Environment = ARCHSEM_CHOICE_KIND_ENVIRONMENT,
    Entropy = ARCHSEM_CHOICE_KIND_ENTROPY,
    Uninitialized = ARCHSEM_CHOICE_KIND_UNINITIALIZED,
    Other = ARCHSEM_CHOICE_KIND_OTHER,
};

enum class ChoiceDomain : std::uint32_t {
    Any = ARCHSEM_CHOICE_DOMAIN_ANY,
    Masked = ARCHSEM_CHOICE_DOMAIN_MASKED,
    Range = ARCHSEM_CHOICE_DOMAIN_RANGE,
    Finite = ARCHSEM_CHOICE_DOMAIN_FINITE,
    Other = ARCHSEM_CHOICE_DOMAIN_OTHER,
};

enum class OpaqueReason : std::uint32_t {
    LegacyAdapter = ARCHSEM_OPAQUE_REASON_LEGACY_ADAPTER,
    MissingSemanticModel = ARCHSEM_OPAQUE_REASON_MISSING_SEMANTIC_MODEL,
    BackendFallback = ARCHSEM_OPAQUE_REASON_BACKEND_FALLBACK,
    ArchitectureIntrinsic = ARCHSEM_OPAQUE_REASON_ARCHITECTURE_INTRINSIC,
    ExternalEnvironment = ARCHSEM_OPAQUE_REASON_EXTERNAL_ENVIRONMENT,
    ImplementationDefined = ARCHSEM_OPAQUE_REASON_IMPLEMENTATION_DEFINED,
    PatternOpaque = ARCHSEM_OPAQUE_REASON_PATTERN_OPAQUE,
    Other = ARCHSEM_OPAQUE_REASON_OTHER,
};

enum class OpaqueTarget : std::uint32_t {
    Slice = ARCHSEM_OPAQUE_TARGET_SLICE,
    Flag = ARCHSEM_OPAQUE_TARGET_FLAG,
    Storage = ARCHSEM_OPAQUE_TARGET_STORAGE,
    AllRegisters = ARCHSEM_OPAQUE_TARGET_ALL_REGISTERS,
    AllFlags = ARCHSEM_OPAQUE_TARGET_ALL_FLAGS,
    AllState = ARCHSEM_OPAQUE_TARGET_ALL_STATE,
    Other = ARCHSEM_OPAQUE_TARGET_OTHER,
};

enum class OpaqueEffect : std::uint32_t {
    Read = ARCHSEM_OPAQUE_EFFECT_READ,
    Write = ARCHSEM_OPAQUE_EFFECT_WRITE,
    Preserved = ARCHSEM_OPAQUE_EFFECT_PRESERVED,
    Undefined = ARCHSEM_OPAQUE_EFFECT_UNDEFINED,
    Clobber = ARCHSEM_OPAQUE_EFFECT_CLOBBER,
    Other = ARCHSEM_OPAQUE_EFFECT_OTHER,
};

enum class OpaqueMemory : std::uint32_t {
    None = ARCHSEM_OPAQUE_MEMORY_NONE,
    Events = ARCHSEM_OPAQUE_MEMORY_EVENTS,
    Unknown = ARCHSEM_OPAQUE_MEMORY_UNKNOWN,
    Other = ARCHSEM_OPAQUE_MEMORY_OTHER,
};

enum class OpaqueFaults : std::uint32_t {
    None = ARCHSEM_OPAQUE_FAULTS_NONE,
    May = ARCHSEM_OPAQUE_FAULTS_MAY,
    Unknown = ARCHSEM_OPAQUE_FAULTS_UNKNOWN,
    Other = ARCHSEM_OPAQUE_FAULTS_OTHER,
};

enum class OpaqueControl : std::uint32_t {
    Fallthrough = ARCHSEM_OPAQUE_CONTROL_FALLTHROUGH,
    NoReturn = ARCHSEM_OPAQUE_CONTROL_NO_RETURN,
    DirectJump = ARCHSEM_OPAQUE_CONTROL_DIRECT_JUMP,
    IndirectJump = ARCHSEM_OPAQUE_CONTROL_INDIRECT_JUMP,
    DirectCall = ARCHSEM_OPAQUE_CONTROL_DIRECT_CALL,
    IndirectCall = ARCHSEM_OPAQUE_CONTROL_INDIRECT_CALL,
    Return = ARCHSEM_OPAQUE_CONTROL_RETURN,
    Unknown = ARCHSEM_OPAQUE_CONTROL_UNKNOWN,
    Other = ARCHSEM_OPAQUE_CONTROL_OTHER,
};

enum class MemoryEventKind : std::uint32_t {
    Read = ARCHSEM_MEMORY_EVENT_READ,
    Write = ARCHSEM_MEMORY_EVENT_WRITE,
    ReadModifyWrite = ARCHSEM_MEMORY_EVENT_READ_MODIFY_WRITE,
    CompareExchange = ARCHSEM_MEMORY_EVENT_COMPARE_EXCHANGE,
    LoadExclusive = ARCHSEM_MEMORY_EVENT_LOAD_EXCLUSIVE,
    StoreExclusive = ARCHSEM_MEMORY_EVENT_STORE_EXCLUSIVE,
    CacheOrPrefetch = ARCHSEM_MEMORY_EVENT_CACHE_OR_PREFETCH,
    Opaque = ARCHSEM_MEMORY_EVENT_OPAQUE,
    Other = ARCHSEM_MEMORY_EVENT_OTHER,
};

// The contract of a memory node (FragmentRef::memory_access).
class MemoryAccess {
public:
    explicit MemoryAccess(const archsem_memory_access *raw) : raw_(raw) {}
    AccessClass access_class() const { return static_cast<AccessClass>(raw_->access_class); }
    std::uint16_t vendor_class() const { return raw_->vendor_class; }
    Alignment alignment() const { return static_cast<Alignment>(raw_->alignment); }
    std::uint32_t alignment_boundary() const { return raw_->alignment_boundary; }
    AlignmentUnit alignment_unit() const { return static_cast<AlignmentUnit>(raw_->alignment_unit); }
    MemoryOrder ordering() const { return static_cast<MemoryOrder>(raw_->ordering); }
    Atomicity atomicity() const { return static_cast<Atomicity>(raw_->atomicity); }
    MemoryScope atomic_scope() const { return static_cast<MemoryScope>(raw_->atomic_scope); }
    Shareability atomic_shareability() const {
        return static_cast<Shareability>(raw_->atomic_shareability);
    }
    Volatility volatility() const { return static_cast<Volatility>(raw_->volatility); }
    MemoryGuard guard() const { return static_cast<MemoryGuard>(raw_->guard); }
    FalseEffect false_effect() const { return static_cast<FalseEffect>(raw_->false_effect); }
    FalseLoad false_load() const { return static_cast<FalseLoad>(raw_->false_load); }
    // The guard value of a conditional access.
    std::optional<ValueId> condition() const {
        if (raw_->condition == kNoValue) return std::nullopt;
        return raw_->condition;
    }
    TransferMask transfer_mask() const { return static_cast<TransferMask>(raw_->transfer_mask); }
    Reservation reservation() const { return static_cast<Reservation>(raw_->reservation); }
    const archsem_memory_access &raw() const { return *raw_; }

private:
    const archsem_memory_access *raw_;
};

// A FENCE node's request (FragmentRef::fence).
class FenceInfo {
public:
    explicit FenceInfo(const archsem_fence_info *raw) : raw_(raw) {}
    FenceKind kind() const { return static_cast<FenceKind>(raw_->kind); }
    MemoryOrder ordering() const { return static_cast<MemoryOrder>(raw_->ordering); }
    MemoryScope scope() const { return static_cast<MemoryScope>(raw_->scope); }
    Shareability shareability() const { return static_cast<Shareability>(raw_->shareability); }
    FenceAccess access() const { return static_cast<FenceAccess>(raw_->access); }
    FenceCompletion completion() const { return static_cast<FenceCompletion>(raw_->completion); }
    Aarch64DsbMaintenance aarch64_dsb_maintenance() const {
        if (raw_->struct_size < sizeof(archsem_fence_info)) {
            return Aarch64DsbMaintenance::NotApplicable;
        }
        return static_cast<Aarch64DsbMaintenance>(raw_->aarch64_dsb_maintenance);
    }
    Aarch64DsbXs aarch64_dsb_xs() const {
        if (raw_->struct_size < sizeof(archsem_fence_info)) {
            return Aarch64DsbXs::NotApplicable;
        }
        return static_cast<Aarch64DsbXs>(raw_->aarch64_dsb_xs);
    }
    const archsem_fence_info &raw() const { return *raw_; }

private:
    const archsem_fence_info *raw_;
};

// A fault or trap (FragmentRef::fault, IntrinsicInfo::faults).
class FaultInfo {
public:
    explicit FaultInfo(const archsem_fault_info *raw) : raw_(raw) {}
    std::string_view name() const { return detail::view(raw_->name); }
    FaultTrigger trigger() const { return static_cast<FaultTrigger>(raw_->trigger); }
    FaultClass fault_class() const { return static_cast<FaultClass>(raw_->fault_class); }
    // Raised when this value is non-zero; unset: unconditionally.
    std::optional<ValueId> condition() const {
        if (raw_->condition == kNoValue) return std::nullopt;
        return raw_->condition;
    }
    const archsem_fault_info &raw() const { return *raw_; }

private:
    const archsem_fault_info *raw_;
};

// A CHOICE node's specification (FragmentRef::choice).
class ChoiceInfo {
public:
    explicit ChoiceInfo(const archsem_choice_info *raw) : raw_(raw) {}
    std::uint32_t id() const { return raw_->id; }
    ChoiceScope scope() const { return static_cast<ChoiceScope>(raw_->scope); }
    std::optional<std::uint64_t> correlation() const {
        if (raw_->has_correlation == 0) return std::nullopt;
        return raw_->correlation;
    }
    bool persistent() const { return raw_->persistent != 0; }
    ChoiceKind kind() const { return static_cast<ChoiceKind>(raw_->request.kind); }
    ChoiceDomain domain() const { return static_cast<ChoiceDomain>(raw_->request.domain); }
    std::uint16_t bits() const { return raw_->request.bits; }
    // The domain's bounds and values, as a choice handler receives them.
    const archsem_choice_request &request() const { return raw_->request; }
    std::string_view detail() const { return detail::view(raw_->request.detail); }
    const archsem_choice_info &raw() const { return *raw_; }

private:
    const archsem_choice_info *raw_;
};

class IntrinsicRegisterEffect {
public:
    explicit IntrinsicRegisterEffect(const archsem_intrinsic_register_effect *raw) : raw_(raw) {}
    OpaqueTarget target() const { return static_cast<OpaqueTarget>(raw_->target); }
    OpaqueEffect effect() const { return static_cast<OpaqueEffect>(raw_->effect); }
    // The slice, flag, or (bits 0) storage; meaningless for the All* targets.
    Register reg() const { return Register(&raw_->reg); }
    std::optional<ValueId> value() const {
        if (raw_->value == kNoValue) return std::nullopt;
        return raw_->value;
    }
    WritePolicy write_policy() const { return static_cast<WritePolicy>(raw_->write_policy); }
    const archsem_intrinsic_register_effect &raw() const { return *raw_; }

private:
    const archsem_intrinsic_register_effect *raw_;
};

// An INTRINSIC node's structured descriptor (FragmentRef::intrinsic).
class IntrinsicInfo {
public:
    explicit IntrinsicInfo(const archsem_intrinsic_info *raw) : raw_(raw) {}
    std::string_view name() const { return detail::view(raw_->name); }
    std::uint32_t revision() const { return raw_->revision; }
    OpaqueReason reason() const { return static_cast<OpaqueReason>(raw_->reason); }
    bool is_volatile() const { return raw_->is_volatile != 0; }
    MayFault may_fault() const { return static_cast<MayFault>(raw_->may_fault); }
    detail::RecordRange<archsem_intrinsic_register_effect, IntrinsicRegisterEffect> registers()
        const {
        return {raw_->registers, raw_->register_count};
    }
    OpaqueMemory memory() const { return static_cast<OpaqueMemory>(raw_->memory); }
    Span<archsem_intrinsic_memory_event> memory_events() const {
        return {raw_->memory_events, raw_->memory_event_count};
    }
    OpaqueFaults faults() const { return static_cast<OpaqueFaults>(raw_->faults); }
    detail::RecordRange<archsem_fault_info, FaultInfo> fault_list() const {
        return {raw_->fault_list, raw_->fault_count};
    }
    OpaqueControl control() const { return static_cast<OpaqueControl>(raw_->control); }
    std::uint64_t control_target() const { return raw_->control_target; }
    std::optional<ValueId> control_value() const {
        if (raw_->control_value == kNoValue) return std::nullopt;
        return raw_->control_value;
    }
    const archsem_intrinsic_info &raw() const { return *raw_; }

private:
    const archsem_intrinsic_info *raw_;
};

// A non-owning view of a fragment.
class FragmentRef {
public:
    explicit FragmentRef(const archsem_fragment *raw) : raw_(raw) {}
    // Adapts a `const archsem_fragment *const *` block entry.
    explicit FragmentRef(const archsem_fragment *const *entry) : raw_(*entry) {}

    std::optional<std::uint64_t> address() const {
        const archsem_fragment_info *info = archsem_fragment_get_info(raw_);
        if (info->has_address == 0) return std::nullopt;
        return info->address;
    }
    std::uint32_t length() const { return archsem_fragment_get_info(raw_)->length; }
    std::string_view mnemonic() const {
        return detail::view(archsem_fragment_get_info(raw_)->mnemonic);
    }
    std::string_view disassembly() const {
        return detail::view(archsem_fragment_get_info(raw_)->disassembly);
    }
    Flow flow() const { return static_cast<Flow>(archsem_fragment_get_info(raw_)->flow); }
    Coverage coverage() const {
        return static_cast<Coverage>(archsem_fragment_get_info(raw_)->coverage);
    }
    // The semantic-table row ("ADD", "CMOVcc"), or empty for a decoder branch.
    std::string_view semantic_row() const {
        return detail::view(archsem_fragment_get_info(raw_)->semantic_row);
    }
    std::string_view provider() const {
        return detail::view(archsem_fragment_get_info(raw_)->provider);
    }
    std::string_view fidelity() const {
        return detail::view(archsem_fragment_get_info(raw_)->fidelity);
    }
    // Architecture-profile names, comma-separated.
    std::string_view profiles() const {
        return detail::view(archsem_fragment_get_info(raw_)->profiles);
    }
    // Borrowed native FP identity of the source instruction, when available.
    const archsem_aarch64_native_fp *aarch64_native_fp() const {
        return archsem_fragment_aarch64_native_fp(raw_);
    }
    // The semantic program (micro-op listing) the row runs, or empty.
    std::string_view semantics() const { return detail::view(archsem_fragment_semantics(raw_)); }

    detail::RecordRange<archsem_node, Node> nodes() const {
        std::size_t count = 0;
        const archsem_node *data = archsem_fragment_nodes(raw_, &count);
        return {data, count};
    }
    Span<std::uint16_t> value_bits() const {
        std::size_t count = 0;
        const std::uint16_t *data = archsem_fragment_value_bits(raw_, &count);
        return {data, count};
    }
    std::uint16_t bits_of(ValueId value) const {
        Span<std::uint16_t> bits = value_bits();
        return value < bits.size() ? bits[value] : 0;
    }
    Control control() const { return Control(archsem_fragment_control(raw_)); }

    // The floating-point operation of node `index` (a position in nodes()).
    std::optional<FpInfo> fp(std::size_t index) const {
        const archsem_fp_info *info = archsem_fragment_node_fp(raw_, index);
        if (info == nullptr) return std::nullopt;
        return FpInfo(info);
    }
    // Typed records of what node `index` renders as detail().
    std::optional<IntrinsicInfo> intrinsic(std::size_t index) const {
        const archsem_intrinsic_info *info = archsem_fragment_node_intrinsic(raw_, index);
        if (info == nullptr) return std::nullopt;
        return IntrinsicInfo(info);
    }
    std::optional<MemoryAccess> memory_access(std::size_t index) const {
        const archsem_memory_access *info = archsem_fragment_node_memory(raw_, index);
        if (info == nullptr) return std::nullopt;
        return MemoryAccess(info);
    }
    std::optional<ChoiceInfo> choice(std::size_t index) const {
        const archsem_choice_info *info = archsem_fragment_node_choice(raw_, index);
        if (info == nullptr) return std::nullopt;
        return ChoiceInfo(info);
    }
    std::optional<FenceInfo> fence(std::size_t index) const {
        const archsem_fence_info *info = archsem_fragment_node_fence(raw_, index);
        if (info == nullptr) return std::nullopt;
        return FenceInfo(info);
    }
    std::optional<FaultInfo> fault(std::size_t index) const {
        const archsem_fault_info *info = archsem_fragment_node_fault(raw_, index);
        if (info == nullptr) return std::nullopt;
        return FaultInfo(info);
    }

    // A human-readable listing.
    std::string_view text() const { return detail::view(archsem_fragment_text(raw_)); }
    // The checked action record as JSON; exact where the flat records
    // summarize. Throws archsem::Error if the fragment cannot be replayed.
    std::string_view json() const {
        const char *out = nullptr;
        archsem_error *error = nullptr;
        archsem_status status = archsem_fragment_json(raw_, &out, &error);
        if (status != ARCHSEM_STATUS_OK)
            throw Error(static_cast<Status>(status), detail::take_message(error));
        return detail::view(out);
    }

    // The instruction-local dependency graph (cached by the fragment).
    Span<archsem_dependency> dependencies() const {
        const archsem_dependency *data = nullptr;
        std::size_t count = 0;
        archsem_error *error = nullptr;
        archsem_status status = archsem_fragment_dependencies(raw_, &data, &count, &error);
        if (status != ARCHSEM_STATUS_OK)
            throw Error(static_cast<Status>(status), detail::take_message(error));
        return {data, count};
    }

    struct Slice {
        std::vector<bool> nodes;  // node count + 1 entries; the last is the terminal
        std::vector<bool> values; // value count entries
    };
    // What the root nodes/values depend on through `edge_kinds`
    // (ARCHSEM_SLICE_* bits).
    Slice backward_slice(const std::vector<std::uint32_t> &root_nodes,
                         const std::vector<ValueId> &root_values = {},
                         std::uint32_t edge_kinds = ARCHSEM_SLICE_ALL) const {
        std::vector<std::uint8_t> nodes(this->nodes().size() + 1);
        std::vector<std::uint8_t> values(value_bits().size());
        archsem_error *error = nullptr;
        archsem_status status = archsem_fragment_backward_slice(
            raw_, root_nodes.data(), root_nodes.size(), root_values.data(), root_values.size(),
            edge_kinds, nodes.data(), values.data(), &error);
        if (status != ARCHSEM_STATUS_OK)
            throw Error(static_cast<Status>(status), detail::take_message(error));
        return Slice{std::vector<bool>(nodes.begin(), nodes.end()),
                     std::vector<bool>(values.begin(), values.end())};
    }

    // SHA-256 semantic-definition fingerprint.
    std::array<std::uint8_t, 32> fingerprint() const {
        std::array<std::uint8_t, 32> out{};
        archsem_error *error = nullptr;
        archsem_status status = archsem_fragment_fingerprint(raw_, out.data(), &error);
        if (status != ARCHSEM_STATUS_OK)
            throw Error(static_cast<Status>(status), detail::take_message(error));
        return out;
    }

    // SHA-256 lift-instance fingerprint: this exact lift, placement included.
    std::array<std::uint8_t, 32> instance_fingerprint(const InstanceKey &key) const {
        std::array<std::uint8_t, 32> out{};
        archsem_instance_key raw = key.raw();
        archsem_error *error = nullptr;
        archsem_status status =
            archsem_fragment_instance_fingerprint(raw_, &raw, out.data(), &error);
        if (status != ARCHSEM_STATUS_OK)
            throw Error(static_cast<Status>(status), detail::take_message(error));
        return out;
    }

    // An optimized copy (the fragment passes of `options`).
    Fragment optimize(const OptimizeOptions &options = {}) const;
    Result<Fragment> try_optimize(const OptimizeOptions &options = {}) const;

    // Reusable register bit-fact analysis and one-shot bit effects.
    class BitAnalysis bit_analysis() const;
    class BitEffects bit_effects(const struct BitDemand &demand) const;
    class BitEffects bit_effects() const;

    const archsem_fragment *get() const { return raw_; }

private:
    const archsem_fragment *raw_;
};

// An owned fragment from Lifter::lift.
class Fragment : public FragmentRef {
public:
    explicit Fragment(archsem_fragment *owned) : FragmentRef(owned), owned_(owned) {}

private:
    struct Deleter {
        void operator()(archsem_fragment *fragment) const noexcept {
            archsem_fragment_free(fragment);
        }
    };
    std::unique_ptr<archsem_fragment, Deleter> owned_;
};

inline Result<Fragment> FragmentRef::try_optimize(const OptimizeOptions &options) const {
    detail::OptimizeRecord record(options);
    archsem_fragment *raw = nullptr;
    archsem_error *error = nullptr;
    archsem_status status = archsem_fragment_optimize(raw_, record.get(), &raw, &error);
    Result<Fragment> result;
    result.status = static_cast<Status>(status);
    result.message = detail::take_message(error);
    if (raw != nullptr) result.value.emplace(raw);
    return result;
}

inline Fragment FragmentRef::optimize(const OptimizeOptions &options) const {
    Result<Fragment> result = try_optimize(options);
    if (!result) throw Error(result.status, result.message);
    return std::move(*result.value);
}

// ─── register & repeat bit facts ──────────────────────────────────────────

struct BitDemand {
    struct Entry {
        std::string name;
        archsem_register raw = {};
        bool by_name = true;
        std::vector<std::uint64_t> limbs;
    };

    bool drop_written_flags = false;
    std::vector<Entry> registers;

    static BitDemand all() { return {}; }
    static BitDemand drop_flags() {
        BitDemand demand;
        demand.drop_written_flags = true;
        return demand;
    }

    BitDemand &set_register(std::string name, std::vector<std::uint64_t> mask) {
        Entry entry;
        entry.name = std::move(name);
        entry.by_name = true;
        entry.limbs = std::move(mask);
        registers.push_back(std::move(entry));
        return *this;
    }
    BitDemand &set_register(archsem_register reg, std::vector<std::uint64_t> mask) {
        Entry entry;
        entry.raw = reg;
        entry.by_name = false;
        entry.limbs = std::move(mask);
        registers.push_back(std::move(entry));
        return *this;
    }
    BitDemand &drop_register(std::string name) { return set_register(std::move(name), {}); }
    BitDemand &drop_register(archsem_register reg) { return set_register(reg, {}); }
};

namespace detail {

class BitDemandRecord {
public:
    explicit BitDemandRecord(const BitDemand &demand) {
        entries_.reserve(demand.registers.size());
        for (const BitDemand::Entry &entry : demand.registers) {
            archsem_register_demand raw{};
            if (entry.by_name) {
                raw.reg.name = entry.name.c_str();
                raw.reg.bits = 0;
            } else {
                raw.reg = entry.raw;
            }
            raw.limbs = entry.limbs.empty() ? nullptr : entry.limbs.data();
            raw.limb_count = static_cast<std::uint32_t>(entry.limbs.size());
            entries_.push_back(raw);
        }
        record_.struct_size = sizeof(record_);
        record_.flags = demand.drop_written_flags ? ARCHSEM_BIT_DEMAND_DROP_FLAGS : 0u;
        record_.registers = entries_.empty() ? nullptr : entries_.data();
        record_.register_count = entries_.size();
    }
    const archsem_bit_demand *get() const { return &record_; }

private:
    std::vector<archsem_register_demand> entries_;
    archsem_bit_demand record_{};
};

}  // namespace detail

class BitEffects {
public:
    explicit BitEffects(archsem_bit_effects *owned) : owned_(owned) {}

    Span<archsem_register_read_demand> reads() const {
        std::size_t count = 0;
        const archsem_register_read_demand *data = archsem_bit_effects_reads(owned_.get(), &count);
        return {data, count};
    }
    Span<archsem_register_write_facts> writes() const {
        std::size_t count = 0;
        const archsem_register_write_facts *data = archsem_bit_effects_writes(owned_.get(), &count);
        return {data, count};
    }
    Span<archsem_intrinsic_register_effect> opaque_registers() const {
        std::size_t count = 0;
        const archsem_intrinsic_register_effect *data =
            archsem_bit_effects_opaque_registers(owned_.get(), &count);
        return {data, count};
    }
    bool indexed_access() const { return archsem_bit_effects_indexed_access(owned_.get()) != 0; }
    const archsem_bit_effects *get() const { return owned_.get(); }

private:
    struct Deleter {
        void operator()(archsem_bit_effects *effects) const noexcept {
            archsem_bit_effects_free(effects);
        }
    };
    std::unique_ptr<archsem_bit_effects, Deleter> owned_;
};

class BitAnalysis {
public:
    explicit BitAnalysis(archsem_bit_analysis *owned) : owned_(owned) {}

    BitEffects effects() const {
        archsem_bit_effects *raw = nullptr;
        archsem_error *error = nullptr;
        archsem_status status = archsem_bit_analysis_effects(owned_.get(), nullptr, &raw, &error);
        if (status != ARCHSEM_STATUS_OK)
            throw Error(static_cast<Status>(status), detail::take_message(error));
        return BitEffects(raw);
    }
    BitEffects effects(const BitDemand &demand) const {
        detail::BitDemandRecord record(demand);
        archsem_bit_effects *raw = nullptr;
        archsem_error *error = nullptr;
        archsem_status status =
            archsem_bit_analysis_effects(owned_.get(), record.get(), &raw, &error);
        if (status != ARCHSEM_STATUS_OK)
            throw Error(static_cast<Status>(status), detail::take_message(error));
        return BitEffects(raw);
    }
    const archsem_bit_analysis *get() const { return owned_.get(); }

private:
    struct Deleter {
        void operator()(archsem_bit_analysis *analysis) const noexcept {
            archsem_bit_analysis_free(analysis);
        }
    };
    std::unique_ptr<archsem_bit_analysis, Deleter> owned_;
};

inline BitAnalysis FragmentRef::bit_analysis() const {
    archsem_bit_analysis *raw = nullptr;
    archsem_error *error = nullptr;
    archsem_status status = archsem_fragment_bit_analysis(raw_, &raw, &error);
    if (status != ARCHSEM_STATUS_OK)
        throw Error(static_cast<Status>(status), detail::take_message(error));
    return BitAnalysis(raw);
}

inline BitEffects FragmentRef::bit_effects() const {
    archsem_bit_effects *raw = nullptr;
    archsem_error *error = nullptr;
    archsem_status status = archsem_fragment_bit_effects(raw_, nullptr, &raw, &error);
    if (status != ARCHSEM_STATUS_OK)
        throw Error(static_cast<Status>(status), detail::take_message(error));
    return BitEffects(raw);
}

inline BitEffects FragmentRef::bit_effects(const BitDemand &demand) const {
    detail::BitDemandRecord record(demand);
    archsem_bit_effects *raw = nullptr;
    archsem_error *error = nullptr;
    archsem_status status = archsem_fragment_bit_effects(raw_, record.get(), &raw, &error);
    if (status != ARCHSEM_STATUS_OK)
        throw Error(static_cast<Status>(status), detail::take_message(error));
    return BitEffects(raw);
}

inline BitAnalysis repeat_bit_analysis(FragmentRef root, FragmentRef body, FragmentRef latch) {
    archsem_bit_analysis *raw = nullptr;
    archsem_error *error = nullptr;
    archsem_status status =
        archsem_repeat_bit_analysis(root.get(), body.get(), latch.get(), &raw, &error);
    if (status != ARCHSEM_STATUS_OK)
        throw Error(static_cast<Status>(status), detail::take_message(error));
    return BitAnalysis(raw);
}

inline BitEffects repeat_bit_effects(FragmentRef root, FragmentRef body, FragmentRef latch,
                                     const BitDemand &demand = {}) {
    detail::BitDemandRecord record(demand);
    archsem_bit_effects *raw = nullptr;
    archsem_error *error = nullptr;
    archsem_status status = archsem_repeat_bit_effects(root.get(), body.get(), latch.get(),
                                                       record.get(), &raw, &error);
    if (status != ARCHSEM_STATUS_OK)
        throw Error(static_cast<Status>(status), detail::take_message(error));
    return BitEffects(raw);
}

// ─── functions ────────────────────────────────────────────────────────────

struct BlockValue {
    std::uint32_t fragment;
    ValueId value;
};

class CfgTarget {
public:
    explicit CfgTarget(const archsem_cfg_target *raw) : raw_(raw) {}
    TargetKind kind() const { return static_cast<TargetKind>(raw_->kind); }
    // For Block targets.
    std::optional<std::uint32_t> block() const {
        if (kind() != TargetKind::Block) return std::nullopt;
        return raw_->block;
    }
    // For Direct targets (outside the image).
    std::optional<std::uint64_t> address() const {
        if (kind() != TargetKind::Direct) return std::nullopt;
        return raw_->address;
    }
    // For Indirect targets whose value is known.
    std::optional<BlockValue> value() const {
        if (kind() != TargetKind::Indirect || raw_->value.value == kNoValue) return std::nullopt;
        return BlockValue{raw_->value.fragment, raw_->value.value};
    }
    const archsem_cfg_target &raw() const { return *raw_; }

private:
    const archsem_cfg_target *raw_;
};

class Terminator {
public:
    explicit Terminator(const archsem_terminator *raw) : raw_(raw) {}
    TerminatorKind kind() const { return static_cast<TerminatorKind>(raw_->kind); }
    detail::RecordRange<archsem_cfg_target, CfgTarget> targets() const {
        return {raw_->targets, raw_->target_count};
    }
    // Branch/conditional-trap condition, switch selector, or return target.
    std::optional<BlockValue> condition() const {
        if (raw_->condition.value == kNoValue) return std::nullopt;
        return BlockValue{raw_->condition.fragment, raw_->condition.value};
    }
    // Switch case values; targets()[i] is the target of case_values()[i].
    Span<std::uint64_t> case_values() const {
        if (kind() != TerminatorKind::Switch || raw_->target_count == 0) return {};
        return {raw_->case_values, raw_->target_count - 1};
    }
    std::string_view detail() const { return detail::view(raw_->detail); }
    const archsem_terminator &raw() const { return *raw_; }

private:
    const archsem_terminator *raw_;
};

class ExceptionalEdge {
public:
    explicit ExceptionalEdge(const archsem_exceptional_edge *raw) : raw_(raw) {}
    std::uint32_t target_block() const { return raw_->target_block; }
    std::string_view detail() const { return detail::view(raw_->detail); }

private:
    const archsem_exceptional_edge *raw_;
};

class Block {
public:
    explicit Block(const archsem_block *raw) : raw_(raw) {}
    std::uint32_t id() const { return raw_->id; }
    std::uint64_t start_address() const { return raw_->start_address; }
    detail::RecordRange<const archsem_fragment *, FragmentRef> fragments() const {
        return {raw_->fragments, raw_->fragment_count};
    }
    Terminator terminator() const { return Terminator(&raw_->terminator); }
    detail::RecordRange<archsem_exceptional_edge, ExceptionalEdge> exceptional_edges() const {
        return {raw_->exceptional_edges, raw_->exceptional_edge_count};
    }
    // The fragment that produced a terminator condition or target value.
    FragmentRef fragment(const BlockValue &value) const {
        return FragmentRef(raw_->fragments[value.fragment]);
    }
    const archsem_block &raw() const { return *raw_; }

private:
    const archsem_block *raw_;
};

// Register SSA over a function (Function::register_ssa).
class RegisterSsa {
public:
    explicit RegisterSsa(archsem_register_ssa *owned) : owned_(owned) {}
    // Indexed by SSA value id.
    Span<archsem_ssa_value> values() const {
        std::size_t count = 0;
        const archsem_ssa_value *data = archsem_register_ssa_values(owned_.get(), &count);
        return {data, count};
    }
    Span<archsem_ssa_phi> phis() const {
        std::size_t count = 0;
        const archsem_ssa_phi *data = archsem_register_ssa_phis(owned_.get(), &count);
        return {data, count};
    }
    // Every register read and write, in (block, fragment, node) order.
    Span<archsem_ssa_use> uses() const {
        std::size_t count = 0;
        const archsem_ssa_use *data = archsem_register_ssa_uses(owned_.get(), &count);
        return {data, count};
    }

private:
    struct Deleter {
        void operator()(archsem_register_ssa *ssa) const noexcept { archsem_register_ssa_free(ssa); }
    };
    std::unique_ptr<archsem_register_ssa, Deleter> owned_;
};

// Memory SSA over a function (Function::memory_ssa).
class MemorySsa {
public:
    explicit MemorySsa(archsem_memory_ssa *owned) : owned_(owned) {}
    // Whether a caller partition (rather than the whole-space default) was used.
    bool partitioned() const { return archsem_memory_ssa_label(owned_.get()) != nullptr; }
    // The partition's assumption label; empty for the whole-space default.
    std::string_view label() const {
        const char *label = archsem_memory_ssa_label(owned_.get());
        return label == nullptr ? std::string_view() : std::string_view(label);
    }
    Span<std::uint32_t> classes() const {
        std::size_t count = 0;
        const std::uint32_t *data = archsem_memory_ssa_classes(owned_.get(), &count);
        return {data, count};
    }
    // Indexed by version id.
    Span<archsem_memory_value> values() const {
        std::size_t count = 0;
        const archsem_memory_value *data = archsem_memory_ssa_values(owned_.get(), &count);
        return {data, count};
    }
    // By block; within it the entry state, the accesses, then the call and exit.
    Span<archsem_memory_state> states() const {
        std::size_t count = 0;
        const archsem_memory_state *data = archsem_memory_ssa_states(owned_.get(), &count);
        return {data, count};
    }
    Span<archsem_memory_phi> phis() const {
        std::size_t count = 0;
        const archsem_memory_phi *data = archsem_memory_ssa_phis(owned_.get(), &count);
        return {data, count};
    }
    Span<archsem_memory_mutation> mutations() const {
        std::size_t count = 0;
        const archsem_memory_mutation *data = archsem_memory_ssa_mutations(owned_.get(), &count);
        return {data, count};
    }

private:
    struct Deleter {
        void operator()(archsem_memory_ssa *ssa) const noexcept { archsem_memory_ssa_free(ssa); }
    };
    std::unique_ptr<archsem_memory_ssa, Deleter> owned_;
};

// A caller-asserted partition of memory for Function::memory_ssa. The analysis
// trusts it: `label` names the assumption or proof it rests on.
struct MemoryPartition {
    std::string label;
    std::vector<std::uint32_t> classes;
    // The classes an access touches; empty (or no classifier) means every class.
    std::function<std::vector<std::uint32_t>(const archsem_memory_request_event &)> classify;
};

// An owned lifted CFG from Lifter::lift_function.
class Function {
public:
    explicit Function(archsem_function *owned) : owned_(owned) {}

    bool complete() const { return archsem_function_is_complete(owned_.get()) != 0; }
    std::uint32_t entry_block() const { return archsem_function_entry_block(owned_.get()); }
    detail::RecordRange<archsem_block, Block> blocks() const {
        std::size_t count = 0;
        const archsem_block *data = archsem_function_blocks(owned_.get(), &count);
        return {data, count};
    }
    std::optional<Block> block(std::uint32_t id) const {
        const archsem_block *found = archsem_function_find_block(owned_.get(), id);
        if (found == nullptr) return std::nullopt;
        return Block(found);
    }
    Block entry() const { return *block(entry_block()); }

    // SHA-256 semantic-definition fingerprint of the whole function.
    std::array<std::uint8_t, 32> fingerprint() const {
        std::array<std::uint8_t, 32> out{};
        archsem_error *error = nullptr;
        archsem_status status = archsem_function_fingerprint(owned_.get(), out.data(), &error);
        if (status != ARCHSEM_STATUS_OK)
            throw Error(static_cast<Status>(status), detail::take_message(error));
        return out;
    }

    // SHA-256 lift-instance fingerprint of the whole function.
    std::array<std::uint8_t, 32> instance_fingerprint(const InstanceKey &key) const {
        std::array<std::uint8_t, 32> out{};
        archsem_instance_key raw = key.raw();
        archsem_error *error = nullptr;
        archsem_status status =
            archsem_function_instance_fingerprint(owned_.get(), &raw, out.data(), &error);
        if (status != ARCHSEM_STATUS_OK)
            throw Error(static_cast<Status>(status), detail::take_message(error));
        return out;
    }

    RegisterSsa register_ssa() const {
        archsem_register_ssa *raw = nullptr;
        archsem_error *error = nullptr;
        archsem_status status = archsem_function_register_ssa(owned_.get(), &raw, &error);
        if (status != ARCHSEM_STATUS_OK)
            throw Error(static_cast<Status>(status), detail::take_message(error));
        return RegisterSsa(raw);
    }

    // An optimized copy of this complete function; it may be optimized
    // already. Throws archsem::Error (Status::Incomplete for an incomplete
    // function).
    Function optimize(const OptimizeOptions &options = {}) const {
        Result<Function> result = try_optimize(options);
        if (!result) throw Error(result.status, result.message);
        return std::move(*result.value);
    }
    Result<Function> try_optimize(const OptimizeOptions &options = {}) const;
    // A copy with only the CFG canonicalized: empty jumps threaded and
    // straight-line blocks merged. Surviving blocks keep their ids.
    Function canonicalize_cfg() const {
        OptimizeOptions options;
        options.disabled_fragment_passes = ARCHSEM_FRAGMENT_PASSES_ALL;
        options.disabled_function_passes = ARCHSEM_FUNCTION_PASSES_ALL;
        options.canonicalize_cfg();
        return optimize(options);
    }

    // Memory SSA with one whole-space class (0).
    MemorySsa memory_ssa() const { return build_memory_ssa(nullptr); }
    MemorySsa memory_ssa(const MemoryPartition &partition) const {
        struct State {
            const MemoryPartition *partition;
            std::exception_ptr error;
        } state{&partition, nullptr};
        archsem_memory_partition raw{};
        raw.struct_size = sizeof raw;
        raw.label = partition.label.c_str();
        raw.classes = partition.classes.data();
        raw.class_count = partition.classes.size();
        if (partition.classify) {
            raw.classify = [](void *context, const archsem_memory_request_event *event,
                              std::uint32_t *classes, std::size_t capacity) -> std::size_t {
                auto &state = *static_cast<State *>(context);
                if (state.error) return 0;
                try {
                    std::vector<std::uint32_t> touched = state.partition->classify(*event);
                    std::size_t count = std::min(touched.size(), capacity);
                    std::copy_n(touched.begin(), count, classes);
                    return count;
                } catch (...) {
                    state.error = std::current_exception();
                    return 0;
                }
            };
            raw.context = &state;
        }
        archsem_memory_ssa *built = nullptr;
        archsem_error *error = nullptr;
        archsem_status status = archsem_function_memory_ssa(owned_.get(), &raw, &built, &error);
        MemorySsa result(built);
        if (state.error) {
            archsem_error_free(error);
            std::rethrow_exception(state.error);
        }
        if (status != ARCHSEM_STATUS_OK)
            throw Error(static_cast<Status>(status), detail::take_message(error));
        return result;
    }

    const archsem_function *get() const { return owned_.get(); }

private:
    MemorySsa build_memory_ssa(const archsem_memory_partition *partition) const {
        archsem_memory_ssa *built = nullptr;
        archsem_error *error = nullptr;
        archsem_status status = archsem_function_memory_ssa(owned_.get(), partition, &built, &error);
        if (status != ARCHSEM_STATUS_OK)
            throw Error(static_cast<Status>(status), detail::take_message(error));
        return MemorySsa(built);
    }

    struct Deleter {
        void operator()(archsem_function *function) const noexcept {
            archsem_function_free(function);
        }
    };
    std::unique_ptr<archsem_function, Deleter> owned_;
};

inline Result<Function> Function::try_optimize(const OptimizeOptions &options) const {
    detail::OptimizeRecord record(options);
    archsem_function *raw = nullptr;
    archsem_error *error = nullptr;
    archsem_status status = archsem_function_optimize(owned_.get(), record.get(), &raw, &error);
    Result<Function> result;
    result.status = static_cast<Status>(status);
    result.message = detail::take_message(error);
    if (raw != nullptr) result.value.emplace(raw);
    return result;
}

// ─── lifter ───────────────────────────────────────────────────────────────

struct LifterOptions {
    LifterOptions() = default;
    // `{true}` / `{/*optimize=*/true}` enables the optimizer.
    LifterOptions(bool optimize_rtl) : optimize(optimize_rtl) {}

    // Run the typed simplifier and optimizer over lifted RTL.
    bool optimize = false;
    // Optimize with these settings (implies `optimize`).
    std::optional<OptimizeOptions> optimization;
    // Decoder extensions to enable by name (see archsem::extensions); unset
    // enables all of them.
    std::optional<std::vector<std::string>> extensions;
    // Flat by default; Architectural checks and translates segmented-mode
    // accesses through the descriptor caches and keeps fault error codes.
    Segmentation segmentation = Segmentation::Flat;
    // Decode x86 as AMD processors do (ARCHSEM_LIFTER_X86_AMD_DECODE): in
    // 64-bit mode 66h makes a near branch 16-bit, where Intel (the default)
    // ignores it. Rejected for AArch64.
    bool x86_amd_decode = false;
};

// The decoder extension names `arch` defines.
inline std::vector<std::string_view> extensions(Arch arch) {
    std::vector<std::string_view> names;
    std::size_t count = archsem_arch_extension_count(static_cast<std::uint32_t>(arch));
    for (std::size_t i = 0; i < count; ++i)
        names.push_back(
            detail::view(archsem_arch_extension_name(static_cast<std::uint32_t>(arch), i)));
    return names;
}

// Code for CFG discovery: a byte buffer, or a reader over a sparse address
// space (for example, a loaded binary's mapped sections).
class Image {
public:
    // Returns false when any requested byte is unreadable. Exceptions it
    // throws propagate out of the discovery call.
    using Reader = std::function<bool(std::uint64_t address, std::uint8_t *out, std::size_t len)>;

    static Image buffer(const std::uint8_t *bytes, std::size_t len, std::uint64_t base) {
        Image image;
        image.bytes_ = bytes;
        image.len_ = len;
        image.base_ = base;
        return image;
    }
    template <class Bytes>
    static Image buffer(const Bytes &bytes, std::uint64_t base) {
        return buffer(reinterpret_cast<const std::uint8_t *>(std::data(bytes)),
                      std::size(bytes) * sizeof(*std::data(bytes)), base);
    }
    static Image reader(Reader read) {
        Image image;
        image.reader_ = std::make_shared<Reader>(std::move(read));
        return image;
    }

private:
    friend class Lifter;
    Image() = default;
    const std::uint8_t *bytes_ = nullptr;
    std::size_t len_ = 0;
    std::uint64_t base_ = 0;
    std::shared_ptr<Reader> reader_;
};

struct DiscoveryOptions {
    // Also return the partial CFG when discovery fails (try_discover only).
    bool keep_partial = false;
    // Merge straight-line blocks of the complete CFG (thread empty jumps,
    // coalesce single-predecessor jump targets). Surviving blocks keep their
    // ids; a CFG with an indirect target is left as is.
    bool canonicalize_cfg = false;
    // Block entries no normal edge reaches, such as exception handlers.
    std::vector<std::uint64_t> additional_entries;
    // Decode only instructions starting in [first, second). Unset: the
    // buffer's range, or unbounded for a reader.
    std::optional<std::pair<std::uint64_t, std::uint64_t>> scope;
    // Further [first, second) ranges decoding may enter when `scope` is set.
    std::vector<std::pair<std::uint64_t, std::uint64_t>> extra_scopes;
    // Zero selects each default.
    std::uint64_t max_instructions = 0;
    std::uint64_t max_blocks = 0;
    std::uint64_t max_total_bytes = 0;
    std::uint64_t max_switch_cases = 0;
    // Optimize this function with these settings instead of the lifter's.
    std::optional<OptimizeOptions> optimization;
};

class Lifter {
public:
    explicit Lifter(Arch arch, const LifterOptions &options = {}) {
        archsem_lifter_options raw_options{};
        raw_options.struct_size = sizeof(raw_options);
        raw_options.flags = (options.optimize ? ARCHSEM_LIFTER_OPTIMIZE : 0u) |
                            (options.x86_amd_decode ? ARCHSEM_LIFTER_X86_AMD_DECODE : 0u);
        raw_options.segmentation = static_cast<std::uint32_t>(options.segmentation);
        std::optional<detail::OptimizeRecord> optimization;
        if (options.optimization) {
            optimization.emplace(*options.optimization);
            raw_options.optimize = optimization->get();
        }
        std::vector<const char *> names;
        if (options.extensions) {
            for (const std::string &name : *options.extensions) names.push_back(name.c_str());
            // A non-null array selects "exactly these", even when empty.
            static const char *const none = nullptr;
            raw_options.extensions = names.empty() ? &none : names.data();
            raw_options.extension_count = names.size();
        }
        archsem_lifter *raw = nullptr;
        archsem_error *error = nullptr;
        archsem_status status = archsem_lifter_new_with_options(
            static_cast<std::uint32_t>(arch), &raw_options, &raw, &error);
        if (status != ARCHSEM_STATUS_OK)
            throw Error(static_cast<Status>(status), detail::take_message(error));
        owned_.reset(raw);
    }

    // Decode and lift the first instruction of `bytes` at `address`.
    Fragment lift(const std::uint8_t *bytes, std::size_t len, std::uint64_t address) const {
        Result<Fragment> result = try_lift(bytes, len, address);
        if (!result) throw Error(result.status, result.message);
        return std::move(*result.value);
    }
    Fragment lift(std::initializer_list<std::uint8_t> bytes, std::uint64_t address) const {
        return lift(bytes.begin(), bytes.size(), address);
    }
    template <class Bytes>
    Fragment lift(const Bytes &bytes, std::uint64_t address) const {
        return lift(reinterpret_cast<const std::uint8_t *>(std::data(bytes)),
                    std::size(bytes) * sizeof(*std::data(bytes)), address);
    }

    Result<Fragment> try_lift(const std::uint8_t *bytes, std::size_t len,
                              std::uint64_t address) const {
        archsem_fragment *raw = nullptr;
        archsem_error *error = nullptr;
        archsem_status status =
            archsem_lift_instruction(owned_.get(), bytes, len, address, &raw, &error);
        Result<Fragment> result;
        result.status = static_cast<Status>(status);
        result.message = detail::take_message(error);
        if (raw != nullptr) result.value.emplace(raw);
        return result;
    }
    template <class Bytes>
    Result<Fragment> try_lift(const Bytes &bytes, std::uint64_t address) const {
        return try_lift(reinterpret_cast<const std::uint8_t *>(std::data(bytes)),
                        std::size(bytes) * sizeof(*std::data(bytes)), address);
    }

    // Lift a REP-prefixed instruction into its reusable RepeatBitAnalysis.
    BitAnalysis repeat_bit_analysis(const std::uint8_t *bytes, std::size_t len,
                                    std::uint64_t address) const {
        archsem_bit_analysis *raw = nullptr;
        archsem_error *error = nullptr;
        archsem_status status = archsem_lifter_repeat_bit_analysis(owned_.get(), bytes, len,
                                                                   address, &raw, &error);
        if (status != ARCHSEM_STATUS_OK)
            throw Error(static_cast<Status>(status), detail::take_message(error));
        return BitAnalysis(raw);
    }
    BitAnalysis repeat_bit_analysis(std::initializer_list<std::uint8_t> bytes,
                                    std::uint64_t address) const {
        return repeat_bit_analysis(bytes.begin(), bytes.size(), address);
    }
    template <class Bytes>
    BitAnalysis repeat_bit_analysis(const Bytes &bytes, std::uint64_t address) const {
        return repeat_bit_analysis(reinterpret_cast<const std::uint8_t *>(std::data(bytes)),
                                   std::size(bytes) * sizeof(*std::data(bytes)), address);
    }

    // Discover and lift everything reachable from `entry` within the image
    // [base, base + len).
    Function lift_function(const std::uint8_t *image, std::size_t len, std::uint64_t base,
                           std::uint64_t entry) const {
        Result<Function> result = try_lift_function(image, len, base, entry);
        if (!result) throw Error(result.status, result.message);
        return std::move(*result.value);
    }
    template <class Bytes>
    Function lift_function(const Bytes &image, std::uint64_t base, std::uint64_t entry) const {
        return lift_function(reinterpret_cast<const std::uint8_t *>(std::data(image)),
                             std::size(image) * sizeof(*std::data(image)), base, entry);
    }

    Result<Function> try_lift_function(const std::uint8_t *image, std::size_t len,
                                       std::uint64_t base, std::uint64_t entry,
                                       bool keep_partial = false) const {
        archsem_function *raw = nullptr;
        archsem_error *error = nullptr;
        std::uint32_t flags = keep_partial ? ARCHSEM_FUNCTION_KEEP_PARTIAL : 0;
        archsem_status status =
            archsem_lift_function(owned_.get(), image, len, base, entry, flags, &raw, &error);
        Result<Function> result;
        result.status = static_cast<Status>(status);
        result.message = detail::take_message(error);
        if (raw != nullptr) result.value.emplace(raw);
        return result;
    }
    template <class Bytes>
    Result<Function> try_lift_function(const Bytes &image, std::uint64_t base,
                                       std::uint64_t entry, bool keep_partial = false) const {
        return try_lift_function(reinterpret_cast<const std::uint8_t *>(std::data(image)),
                                 std::size(image) * sizeof(*std::data(image)), base, entry,
                                 keep_partial);
    }

    // Discover and lift everything reachable from `entry` in `image`.
    Function discover(const Image &image, std::uint64_t entry,
                      const DiscoveryOptions &options = {}) const {
        Result<Function> result = try_discover(image, entry, options);
        if (!result) throw Error(result.status, result.message);
        return std::move(*result.value);
    }

    Result<Function> try_discover(const Image &image, std::uint64_t entry,
                                  const DiscoveryOptions &options = {}) const {
        struct ReaderState {
            Image::Reader *read;
            std::exception_ptr error;
        } state{image.reader_.get(), nullptr};

        archsem_image raw_image{};
        raw_image.struct_size = sizeof(raw_image);
        raw_image.bytes = image.bytes_;
        raw_image.len = image.len_;
        raw_image.base = image.base_;
        if (image.reader_) {
            raw_image.read = [](void *context, std::uint64_t address, std::uint8_t *out,
                                std::size_t len) -> int {
                auto *reader = static_cast<ReaderState *>(context);
                if (reader->error) return 0;
                try {
                    return (*reader->read)(address, out, len) ? 1 : 0;
                } catch (...) {
                    reader->error = std::current_exception();
                    return 0;
                }
            };
            raw_image.context = &state;
        }

        archsem_discovery_options raw_options{};
        raw_options.struct_size = sizeof(raw_options);
        raw_options.flags = (options.keep_partial ? ARCHSEM_FUNCTION_KEEP_PARTIAL : 0u) |
                            (options.canonicalize_cfg ? ARCHSEM_FUNCTION_CANONICALIZE_CFG : 0u);
        raw_options.additional_entries = options.additional_entries.data();
        raw_options.additional_entry_count = options.additional_entries.size();
        if (options.scope) {
            raw_options.scope_start = options.scope->first;
            raw_options.scope_end = options.scope->second;
        }
        std::vector<std::uint64_t> extra_scopes;
        for (const auto &[first, second] : options.extra_scopes) {
            extra_scopes.push_back(first);
            extra_scopes.push_back(second);
        }
        raw_options.extra_scopes = extra_scopes.data();
        raw_options.extra_scope_count = options.extra_scopes.size();
        raw_options.max_instructions = options.max_instructions;
        raw_options.max_blocks = options.max_blocks;
        raw_options.max_total_bytes = options.max_total_bytes;
        raw_options.max_switch_cases = options.max_switch_cases;
        std::optional<detail::OptimizeRecord> optimization;
        if (options.optimization) {
            optimization.emplace(*options.optimization);
            raw_options.optimize = optimization->get();
        }

        archsem_function *raw = nullptr;
        archsem_error *error = nullptr;
        archsem_status status = archsem_discover_function(owned_.get(), &raw_image, entry,
                                                          &raw_options, &raw, &error);
        Result<Function> result;
        result.status = static_cast<Status>(status);
        result.message = detail::take_message(error);
        if (raw != nullptr) result.value.emplace(raw);
        if (state.error) std::rethrow_exception(state.error);
        return result;
    }

    const archsem_lifter *get() const { return owned_.get(); }

private:
    struct Deleter {
        void operator()(archsem_lifter *lifter) const noexcept { archsem_lifter_free(lifter); }
    };
    std::unique_ptr<archsem_lifter, Deleter> owned_;
};

// ─── other frontends ──────────────────────────────────────────────────────

enum class EvmFork : std::uint32_t {
    Frontier = ARCHSEM_EVM_FORK_FRONTIER,
    Homestead = ARCHSEM_EVM_FORK_HOMESTEAD,
    Byzantium = ARCHSEM_EVM_FORK_BYZANTIUM,
    Constantinople = ARCHSEM_EVM_FORK_CONSTANTINOPLE,
    Istanbul = ARCHSEM_EVM_FORK_ISTANBUL,
    London = ARCHSEM_EVM_FORK_LONDON,
    Paris = ARCHSEM_EVM_FORK_PARIS,
    Shanghai = ARCHSEM_EVM_FORK_SHANGHAI,
    Cancun = ARCHSEM_EVM_FORK_CANCUN,
    Prague = ARCHSEM_EVM_FORK_PRAGUE,
    Osaka = ARCHSEM_EVM_FORK_OSAKA,
};

// Lift EVM bytecode to a CFG.
inline Result<Function> try_lift_evm(const std::uint8_t *code, std::size_t len,
                                     EvmFork fork = EvmFork::Osaka, bool keep_partial = false) {
    archsem_function *raw = nullptr;
    archsem_error *error = nullptr;
    archsem_status status =
        archsem_lift_evm(code, len, static_cast<std::uint32_t>(fork),
                         keep_partial ? ARCHSEM_FUNCTION_KEEP_PARTIAL : 0, &raw, &error);
    Result<Function> result;
    result.status = static_cast<Status>(status);
    result.message = detail::take_message(error);
    if (raw != nullptr) result.value.emplace(raw);
    return result;
}
template <class Bytes>
Function lift_evm(const Bytes &code, EvmFork fork = EvmFork::Osaka) {
    Result<Function> result =
        try_lift_evm(reinterpret_cast<const std::uint8_t *>(std::data(code)),
                     std::size(code) * sizeof(*std::data(code)), fork);
    if (!result) throw Error(result.status, result.message);
    return std::move(*result.value);
}

// A .NET module (an owned copy of the PE image).
class CilModule {
public:
    template <class Bytes>
    explicit CilModule(const Bytes &image) {
        archsem_cil_module *raw = nullptr;
        archsem_error *error = nullptr;
        archsem_status status = archsem_cil_module_open(
            reinterpret_cast<const std::uint8_t *>(std::data(image)),
            std::size(image) * sizeof(*std::data(image)), &raw, &error);
        if (status != ARCHSEM_STATUS_OK)
            throw Error(static_cast<Status>(status), detail::take_message(error));
        owned_.reset(raw);
    }

    // Method ids run from 1 to method_count().
    std::uint32_t method_count() const { return archsem_cil_method_count(owned_.get()); }
    std::string_view method_name(std::uint32_t id) const {
        return detail::view(archsem_cil_method_name(owned_.get(), id));
    }
    std::optional<std::uint32_t> find(std::string_view name) const {
        std::string key(name);
        std::uint32_t id = archsem_cil_find_method(owned_.get(), key.c_str());
        if (id == 0) return std::nullopt;
        return id;
    }
    std::optional<std::uint32_t> entry_point() const {
        std::uint32_t id = archsem_cil_entry_point(owned_.get());
        if (id == 0) return std::nullopt;
        return id;
    }

    // `pointer_bits`: 32, 64, or 0 for the image's own requirement.
    Result<Function> try_lift(std::uint32_t id, std::uint32_t pointer_bits = 0,
                              bool keep_partial = false) const {
        archsem_function *raw = nullptr;
        archsem_error *error = nullptr;
        archsem_status status = archsem_lift_cil_method(
            owned_.get(), id, pointer_bits, keep_partial ? ARCHSEM_FUNCTION_KEEP_PARTIAL : 0,
            &raw, &error);
        Result<Function> result;
        result.status = static_cast<Status>(status);
        result.message = detail::take_message(error);
        if (raw != nullptr) result.value.emplace(raw);
        return result;
    }
    Function lift(std::uint32_t id, std::uint32_t pointer_bits = 0) const {
        Result<Function> result = try_lift(id, pointer_bits);
        if (!result) throw Error(result.status, result.message);
        return std::move(*result.value);
    }

private:
    struct Deleter {
        void operator()(archsem_cil_module *module) const noexcept {
            archsem_cil_module_free(module);
        }
    };
    std::unique_ptr<archsem_cil_module, Deleter> owned_;
};

// A WebAssembly module (validated; owns a copy of its bytes).
class WasmModule {
public:
    template <class Bytes>
    explicit WasmModule(const Bytes &bytes) {
        archsem_wasm_module *raw = nullptr;
        archsem_error *error = nullptr;
        archsem_status status = archsem_wasm_module_open(
            reinterpret_cast<const std::uint8_t *>(std::data(bytes)),
            std::size(bytes) * sizeof(*std::data(bytes)), &raw, &error);
        if (status != ARCHSEM_STATUS_OK)
            throw Error(static_cast<Status>(status), detail::take_message(error));
        owned_.reset(raw);
    }

    // The function index space, imports first.
    std::uint32_t function_count() const { return archsem_wasm_function_count(owned_.get()); }
    std::string_view function_name(std::uint32_t index) const {
        return detail::view(archsem_wasm_function_name(owned_.get(), index));
    }
    bool is_imported(std::uint32_t index) const {
        return archsem_wasm_function_is_imported(owned_.get(), index) != 0;
    }

    Result<Function> try_lift(std::uint32_t index, bool keep_partial = false) const {
        archsem_function *raw = nullptr;
        archsem_error *error = nullptr;
        archsem_status status = archsem_lift_wasm_function(
            owned_.get(), index, keep_partial ? ARCHSEM_FUNCTION_KEEP_PARTIAL : 0, &raw, &error);
        Result<Function> result;
        result.status = static_cast<Status>(status);
        result.message = detail::take_message(error);
        if (raw != nullptr) result.value.emplace(raw);
        return result;
    }
    Function lift(std::uint32_t index) const {
        Result<Function> result = try_lift(index);
        if (!result) throw Error(result.status, result.message);
        return std::move(*result.value);
    }

private:
    struct Deleter {
        void operator()(archsem_wasm_module *module) const noexcept {
            archsem_wasm_module_free(module);
        }
    };
    std::unique_ptr<archsem_wasm_module, Deleter> owned_;
};

// Lua/LuaJIT binary chunk (owns its bytes; dynamic semantics are opaque).
using LuaTraceStart = archsem_lua_trace_start;
class LuaModule {
public:
    template <class Bytes>
    explicit LuaModule(const Bytes &bytes) {
        archsem_lua_module *raw = nullptr;
        archsem_error *error = nullptr;
        archsem_status status = archsem_lua_module_open(
            reinterpret_cast<const std::uint8_t *>(std::data(bytes)),
            std::size(bytes) * sizeof(*std::data(bytes)), &raw, &error);
        if (status != ARCHSEM_STATUS_OK)
            throw Error(static_cast<Status>(status), detail::take_message(error));
        owned_.reset(raw);
    }
    std::uint32_t function_count() const { return archsem_lua_function_count(owned_.get()); }
    std::uint32_t root_index() const { return archsem_lua_root_index(owned_.get()); }
    std::string_view function_source(std::uint32_t index) const {
        return detail::view(archsem_lua_function_source(owned_.get(), index));
    }
    std::optional<std::uint32_t> function_line(std::uint32_t index, std::uint64_t origin) const {
        const auto line = archsem_lua_function_line(owned_.get(), index, origin);
        return line == ARCHSEM_NO_SOURCE_LINE ? std::nullopt : std::optional<std::uint32_t>(line);
    }
    Result<Function> try_lift(std::uint32_t index, bool keep_partial = false) const {
        archsem_function *raw = nullptr;
        archsem_error *error = nullptr;
        archsem_status status = archsem_lift_lua_function(
            owned_.get(), index, keep_partial ? ARCHSEM_FUNCTION_KEEP_PARTIAL : 0, &raw, &error);
        Result<Function> result;
        result.status = static_cast<Status>(status);
        result.message = detail::take_message(error);
        if (raw != nullptr) result.value.emplace(raw);
        return result;
    }
    Function lift(std::uint32_t index) const {
        Result<Function> result = try_lift(index);
        if (!result) throw Error(result.status, result.message);
        return std::move(*result.value);
    }
    Result<Function> try_lift_restored(
        std::uint32_t index, const std::vector<LuaTraceStart> &starts,
        bool keep_partial = false) const {
        archsem_function *raw = nullptr;
        archsem_error *error = nullptr;
        archsem_status status = archsem_lift_lua_function_restored(
            owned_.get(), index, starts.data(), starts.size(),
            keep_partial ? ARCHSEM_FUNCTION_KEEP_PARTIAL : 0, &raw, &error);
        Result<Function> result;
        result.status = static_cast<Status>(status);
        result.message = detail::take_message(error);
        if (raw != nullptr) result.value.emplace(raw);
        return result;
    }
    Function lift_restored(std::uint32_t index,
                           const std::vector<LuaTraceStart> &starts) const {
        Result<Function> result = try_lift_restored(index, starts);
        if (!result) throw Error(result.status, result.message);
        return std::move(*result.value);
    }
    Result<Function> try_lift_restored_with_header(
        std::uint32_t index, std::uint32_t header_word,
        const std::vector<LuaTraceStart> &starts, bool keep_partial = false) const {
        archsem_function *raw = nullptr;
        archsem_error *error = nullptr;
        archsem_status status = archsem_lift_lua_function_restored_with_header(
            owned_.get(), index, header_word, starts.data(), starts.size(),
            keep_partial ? ARCHSEM_FUNCTION_KEEP_PARTIAL : 0, &raw, &error);
        Result<Function> result;
        result.status = static_cast<Status>(status);
        result.message = detail::take_message(error);
        if (raw != nullptr) result.value.emplace(raw);
        return result;
    }
    Function lift_restored_with_header(
        std::uint32_t index, std::uint32_t header_word,
        const std::vector<LuaTraceStart> &starts) const {
        Result<Function> result = try_lift_restored_with_header(index, header_word, starts);
        if (!result) throw Error(result.status, result.message);
        return std::move(*result.value);
    }
private:
    struct Deleter {
        void operator()(archsem_lua_module *module) const noexcept { archsem_lua_module_free(module); }
    };
    std::unique_ptr<archsem_lua_module, Deleter> owned_;
};

// ─── concrete execution ───────────────────────────────────────────────────

enum class Exit : std::uint32_t {
    Next = ARCHSEM_EXIT_NEXT,
    Fault = ARCHSEM_EXIT_FAULT,
    Stop = ARCHSEM_EXIT_STOP,
    Unmapped = ARCHSEM_EXIT_UNMAPPED,
    Boundary = ARCHSEM_EXIT_BOUNDARY,
    Budget = ARCHSEM_EXIT_BUDGET,
    Breakpoint = ARCHSEM_EXIT_BREAKPOINT,
    Return = ARCHSEM_EXIT_RETURN,
    Call = ARCHSEM_EXIT_CALL,
    Requirement = ARCHSEM_EXIT_REQUIREMENT,
};

struct FaultValue {
    std::uint16_t bits;
    std::vector<std::uint64_t> limbs;
};

struct ExecutionResult {
    Exit exit;
    ControlKind control;       // of the last instruction that ran
    std::optional<std::uint64_t> address; // see archsem_execution_result
    std::uint64_t instructions;
    std::string detail;        // fault name / reason / violated requirement
    std::optional<std::uint32_t> resume_block; // CALL from run_function
    std::optional<std::uint64_t> error_code;   // FAULT: the delivered error code
    std::optional<FaultValue> fault_value;    // owned exact exception value
    bool ok() const { return exit == Exit::Next; }
};

struct MachineOptions {
    // Read never-written register bits as zero instead of stopping.
    bool zero_registers = false;
    // Read unmapped memory as zero instead of stopping.
    bool zero_memory = false;
};

// A floating-point handler's answer. Leave `status` unset when the handler
// cannot say which IEEE exceptions the operation raised.
struct FpResult {
    std::uint64_t value[2] = {0, 0};
    std::optional<std::uint32_t> status;
};
using FpHandler = std::function<std::optional<FpResult>(const archsem_fp_request &)>;

struct OpaqueCall {
    std::string_view name;
    std::string_view detail;
    std::vector<Span<std::uint64_t>> arguments;
    std::vector<std::uint16_t> argument_bits;
    std::vector<std::uint16_t> output_bits;
};
// Return the chosen value's limbs, or nullopt for the default (the least value
// the domain permits).
using ChoiceHandler =
    std::function<std::optional<std::vector<std::uint64_t>>(const archsem_choice_request &)>;

// Return false to decline. `outputs[i]` is zeroed and ceil(bits / 64) long.
using OpaqueHandler =
    std::function<bool(const OpaqueCall &, std::vector<std::vector<std::uint64_t>> &outputs)>;

class RegisterWrite {
public:
    explicit RegisterWrite(const archsem_register_write *raw) : raw_(raw) {}
    Register reg() const { return Register(&raw_->reg); }
    Span<std::uint64_t> value() const { return {raw_->value, raw_->limb_count}; }

private:
    const archsem_register_write *raw_;
};

class MemoryWrite {
public:
    explicit MemoryWrite(const archsem_memory_write *raw) : raw_(raw) {}
    std::uint64_t address() const { return raw_->address; }
    Span<std::uint8_t> bytes() const { return {raw_->bytes, raw_->size}; }
    AddressSpace space() const { return static_cast<AddressSpace>(raw_->space); }

private:
    const archsem_memory_write *raw_;
};

// Register file + sparse memory that lifted code executes against. Move-only;
// clone() takes an independent snapshot. Not thread-safe.
class Machine {
public:
    explicit Machine(Arch arch, MachineOptions options = {}) {
        std::uint32_t flags = (options.zero_registers ? ARCHSEM_MACHINE_ZERO_REGISTERS : 0) |
                              (options.zero_memory ? ARCHSEM_MACHINE_ZERO_MEMORY : 0);
        archsem_machine *raw = nullptr;
        archsem_error *error = nullptr;
        archsem_status status =
            archsem_machine_new(static_cast<std::uint32_t>(arch), flags, &raw, &error);
        if (status != ARCHSEM_STATUS_OK)
            throw Error(static_cast<Status>(status), detail::take_message(error));
        owned_.reset(raw);
        handlers_ = std::make_shared<Handlers>();
    }

    // A machine for the platform of a lifted function (x86, AArch64, EVM,
    // CIL, WebAssembly), to run that platform's functions.
    static Machine for_function(const Function &function, MachineOptions options = {}) {
        std::uint32_t flags = (options.zero_registers ? ARCHSEM_MACHINE_ZERO_REGISTERS : 0) |
                              (options.zero_memory ? ARCHSEM_MACHINE_ZERO_MEMORY : 0);
        archsem_machine *raw = nullptr;
        archsem_error *error = nullptr;
        check(archsem_machine_new_for_function(function.get(), flags, &raw, &error), error);
        return Machine(raw, std::make_shared<Handlers>());
    }

    // An independent copy of registers, memory, and program counter. The copy
    // shares this machine's handlers.
    Machine clone() const {
        Machine copy(archsem_machine_clone(owned_.get()), handlers_);
        return copy;
    }

    std::uint64_t pc() const { return archsem_machine_pc(owned_.get()); }
    void set_pc(std::uint64_t pc) { archsem_machine_set_pc(owned_.get(), pc); }

    // Registers by name ("rax", "ah", "xmm0", "zf", "x0", "q1", ...).
    void set(std::string_view name, std::uint64_t value) { set(name, &value, 1); }
    void set(std::string_view name, std::initializer_list<std::uint64_t> limbs) {
        set(name, limbs.begin(), limbs.size());
    }
    void set(std::string_view name, const std::vector<std::uint64_t> &limbs) {
        set(name, limbs.data(), limbs.size());
    }
    void set(std::string_view name, const std::uint64_t *limbs, std::size_t count) {
        std::string key(name);
        archsem_error *error = nullptr;
        check(archsem_machine_set_register(owned_.get(), key.c_str(), limbs, count, &error), error);
    }
    // The register's value; throws if any of its bits were never written.
    std::vector<std::uint64_t> get_wide(std::string_view name) const {
        std::string key(name);
        std::uint64_t limbs[8] = {};
        std::uint16_t bits = 0;
        archsem_error *error = nullptr;
        auto status = archsem_machine_get_register(
            owned_.get(), key.c_str(), limbs, std::size(limbs), &bits, &error);
        if (status == ARCHSEM_STATUS_INVALID_ARGUMENT && bits > std::size(limbs) * 64) {
            archsem_error_free(error);
            error = nullptr;
            std::vector<std::uint64_t> wide((bits + 63) / 64);
            status = archsem_machine_get_register(
                owned_.get(), key.c_str(), wide.data(), wide.size(), &bits, &error);
            check(status, error);
            return wide;
        }
        check(status, error);
        return std::vector<std::uint64_t>(limbs, limbs + (bits + 63) / 64);
    }
    // The low 64 bits.
    std::uint64_t get(std::string_view name) const { return get_wide(name)[0]; }

    // Registers by structural identity (e.g. Node::reg()).
    void set(const Register &reg, const std::vector<std::uint64_t> &limbs) {
        archsem_error *error = nullptr;
        check(archsem_machine_set_register_by_id(owned_.get(), &reg.raw(), limbs.data(),
                                                 limbs.size(), &error),
              error);
    }
    std::vector<std::uint64_t> get(const Register &reg) const {
        std::vector<std::uint64_t> limbs((reg.bits() + 63) / 64);
        std::uint16_t bits = 0;
        archsem_error *error = nullptr;
        const auto status = archsem_machine_get_register_by_id(
            owned_.get(), &reg.raw(), limbs.data(), limbs.size(), &bits, &error);
        check(status, error);
        return limbs;
    }

    void write(std::uint64_t address, const std::uint8_t *data, std::size_t len) {
        archsem_error *error = nullptr;
        check(archsem_machine_write_memory(owned_.get(), address, data, len, &error), error);
    }
    template <class Bytes>
    void write(std::uint64_t address, const Bytes &bytes) {
        write(address, reinterpret_cast<const std::uint8_t *>(std::data(bytes)),
              std::size(bytes) * sizeof(*std::data(bytes)));
    }
    // The mapped prefix of [address, address + len).
    std::vector<std::uint8_t> read(std::uint64_t address, std::size_t len) const {
        std::vector<std::uint8_t> out(len);
        out.resize(archsem_machine_read_memory(owned_.get(), address, out.data(), len));
        return out;
    }
    void unmap(std::uint64_t address, std::uint64_t len) {
        archsem_machine_unmap(owned_.get(), address, len);
    }

    // Write `code` at `address` and point the program counter at it.
    template <class Bytes>
    void load(std::uint64_t address, const Bytes &code) {
        write(address, code);
        set_pc(address);
    }

    ExecutionResult step(const Lifter &lifter) {
        archsem_execution_result raw{};
        archsem_error *error = nullptr;
        archsem_status status = archsem_machine_step(owned_.get(), lifter.get(), &raw, &error);
        return finish(status, error, raw);
    }
    ExecutionResult run(const Lifter &lifter, std::uint64_t max_instructions,
                        const std::vector<std::uint64_t> &breakpoints = {}) {
        archsem_execution_result raw{};
        archsem_error *error = nullptr;
        archsem_status status =
            archsem_machine_run(owned_.get(), lifter.get(), max_instructions,
                                breakpoints.data(), breakpoints.size(), &raw, &error);
        return finish(status, error, raw);
    }
    // Interpret `function` from `start_block` (its entry by default) until
    // control leaves it; see archsem_machine_run_function.
    ExecutionResult run(const Function &function,
                        std::optional<std::uint32_t> start_block = std::nullopt,
                        std::uint64_t max_blocks = 0) {
        archsem_execution_result raw{};
        archsem_error *error = nullptr;
        archsem_status status = archsem_machine_run_function(
            owned_.get(), function.get(), start_block.value_or(ARCHSEM_ENTRY_BLOCK), max_blocks,
            &raw, &error);
        return finish(status, error, raw);
    }

    // Memory in any address space (e.g. the EVM stack: Vendor, space 0).
    void write(AddressSpace space, std::uint16_t vendor_space, std::uint64_t address,
               const std::uint8_t *data, std::size_t len) {
        archsem_error *error = nullptr;
        check(archsem_machine_write_memory_in(owned_.get(), static_cast<std::uint32_t>(space),
                                              vendor_space, address, data, len, &error),
              error);
    }
    std::vector<std::uint8_t> read(AddressSpace space, std::uint16_t vendor_space,
                                   std::uint64_t address, std::size_t len) const {
        std::vector<std::uint8_t> out(len);
        out.resize(archsem_machine_read_memory_in(owned_.get(),
                                                  static_cast<std::uint32_t>(space), vendor_space,
                                                  address, out.data(), len));
        return out;
    }

    ExecutionResult execute(const FragmentRef &fragment) {
        archsem_execution_result raw{};
        archsem_error *error = nullptr;
        archsem_status status = archsem_machine_execute(owned_.get(), fragment.get(), &raw, &error);
        return finish(status, error, raw);
    }

    // Effects of the most recent step/run/execute; valid until the next one.
    detail::RecordRange<archsem_register_write, RegisterWrite> register_writes() const {
        std::size_t count = 0;
        const archsem_register_write *data = archsem_machine_register_writes(owned_.get(), &count);
        return {data, count};
    }
    detail::RecordRange<archsem_memory_write, MemoryWrite> memory_writes() const {
        std::size_t count = 0;
        const archsem_memory_write *data = archsem_machine_memory_writes(owned_.get(), &count);
        return {data, count};
    }

    // Supply floating-point arithmetic (see host_floating_point()), or pass
    // nullptr to remove it. An exception the handler throws propagates out
    // of the step/run that called it.
    void set_floating_point(FpHandler handler) {
        handlers_->fp = std::move(handler);
        if (handlers_->fp)
            archsem_machine_set_fp_handler(owned_.get(), &Machine::fp_trampoline, handlers_.get());
        else
            archsem_machine_set_fp_handler(owned_.get(), nullptr, nullptr);
    }

    // Supply opaque operations (CPUID, RDTSC, ...), or pass nullptr to remove.
    void bind_arm64(uint16_t vl, uint16_t svl, uint64_t features, uint8_t permissions) {
        archsem_error *error = nullptr;
        const auto status = archsem_machine_bind_arm64(owned_.get(), vl, svl, features, permissions, &error);
        check(status, error);
    }
    void bind_arm64_sve2p2(bool implemented) {
        archsem_error *error = nullptr;
        const auto status = archsem_machine_bind_arm64_sve2p2(owned_.get(), implemented, &error);
        check(status, error);
    }
    void bind_arm64_bit_permute(bool sve, bool streaming) {
        archsem_error *error = nullptr;
        const auto status = archsem_machine_bind_arm64_bit_permute(owned_.get(), sve, streaming, &error);
        check(status, error);
    }
    void bind_arm64_chkfeat(bool implemented, bool gcs_enabled) {
        archsem_error *error = nullptr;
        const auto status = archsem_machine_bind_arm64_chkfeat(
            owned_.get(), implemented, gcs_enabled, &error);
        check(status, error);
    }
    void set_guest_service_handler(archsem_guest_service_fn handler, void *context,
                                   uint32_t max_mutations) {
        archsem_machine_set_guest_service_handler(owned_.get(), handler, context, max_mutations);
    }
    void set_named_guest_service_handler(const char *name, uint32_t revision,
                                         archsem_guest_service_fn handler, void *context,
                                         uint32_t max_mutations) {
        archsem_error *error = nullptr;
        const auto status = archsem_machine_set_named_guest_service_handler(owned_.get(), name, revision,
              handler, context, max_mutations, &error);
        check(status, error);
    }
    void set_guest_service_handler_v2(archsem_guest_service_fn_v2 handler, void *context,
                                      uint32_t max_mutations) {
        archsem_machine_set_guest_service_handler_v2(owned_.get(), handler, context, max_mutations);
    }
    void set_named_guest_service_handler_v2(const char *name, uint32_t revision,
                                            archsem_guest_service_fn_v2 handler, void *context,
                                            uint32_t max_mutations) {
        archsem_error *error = nullptr;
        const auto status = archsem_machine_set_named_guest_service_handler_v2(owned_.get(), name, revision,
              handler, context, max_mutations, &error);
        check(status, error);
    }
    void bind_apple_amx(uint32_t generation) {
        archsem_error *error = nullptr;
        const auto status = archsem_machine_bind_apple_amx(owned_.get(), generation, &error);
        check(status, error);
    }
    void bind_arm64_memory(uint32_t flags, uint64_t address_mask, uint64_t pre_bytes,
                           uint64_t post_bytes, uint64_t block_bytes) {
        archsem_error *error = nullptr;
        const auto status = archsem_machine_bind_arm64_memory(owned_.get(), flags, address_mask,
              pre_bytes, post_bytes, block_bytes, &error);
        check(status, error);
    }
    void bind_arm64_cpa(uint64_t id_aa64isar3_el1, uint64_t effective_sctlr2, uint8_t flags) {
        archsem_error *error = nullptr;
        const auto status = archsem_machine_bind_arm64_cpa(owned_.get(), id_aa64isar3_el1,
                                                          effective_sctlr2, flags, &error);
        check(status, error);
    }
    void bind_arm64_asimd_memory(bool alignment_check, uint64_t lse2_granule_bytes) {
        archsem_error *error = nullptr;
        const auto status = archsem_machine_bind_arm64_asimd_memory(
            owned_.get(), alignment_check, lse2_granule_bytes, &error);
        check(status, error);
    }
    void bind_arm64_dczva(uint8_t bs, uint8_t trap_el) {
        archsem_error *error = nullptr;
        const auto status = archsem_machine_bind_arm64_dczva(owned_.get(), bs, trap_el, &error);
        check(status, error);
    }
    void bind_arm64_atomic(uint32_t flags, uint64_t rcwmask_lo, uint64_t rcwmask_hi,
                           uint64_t rcwsmask_lo, uint64_t rcwsmask_hi) {
        archsem_error *error = nullptr;
        const auto status = archsem_machine_bind_arm64_atomic(owned_.get(), flags, rcwmask_lo,
              rcwmask_hi, rcwsmask_lo, rcwsmask_hi, &error);
        check(status, error);
    }
    void bind_arm64_tindex(uint32_t flags, uint8_t el, uint8_t index, uint8_t saved,
                           uint64_t implemented_lo, uint64_t implemented_hi, uint64_t vector) {
        archsem_error *error = nullptr;
        const auto status = archsem_machine_bind_arm64_tindex(owned_.get(), flags, el, index, saved,
              implemented_lo, implemented_hi, vector, &error);
        check(status, error);
    }
    void arm64_tindex_entry(uint8_t kind, uint8_t old_index, uint8_t target, uint8_t flags) {
        archsem_error *error = nullptr;
        const auto status = archsem_machine_arm64_tindex_entry(owned_.get(), kind, old_index, target, flags, &error);
        check(status, error);
    }
    void bind_arm64_mte(uint32_t flags, uint8_t el, uint16_t exclude, uint16_t seed,
                        uint8_t tag, uint16_t gmid_bytes, uint16_t dczid_bytes) {
        archsem_error *error = nullptr;
        const auto status = archsem_machine_bind_arm64_mte(owned_.get(), flags, el, exclude, seed,
              tag, gmid_bytes, dczid_bytes, &error);
        check(status, error);
    }
    void bind_arm64_ls64(uint32_t flags, uint64_t accdata) {
        archsem_error *error = nullptr;
        const auto status = archsem_machine_bind_arm64_ls64(owned_.get(), flags, accdata, &error);
        check(status, error);
    }

    void set_opaque(OpaqueHandler handler) {
        handlers_->opaque = std::move(handler);
        if (handlers_->opaque)
            archsem_machine_set_opaque_handler(owned_.get(), &Machine::opaque_trampoline,
                                               handlers_.get());
        else
            archsem_machine_set_opaque_handler(owned_.get(), nullptr, nullptr);
    }

    // Choose architecturally unspecified values, or pass nullptr to remove.
    void set_choice(ChoiceHandler handler) {
        handlers_->choice = std::move(handler);
        if (handlers_->choice)
            archsem_machine_set_choice_handler(owned_.get(), &Machine::choice_trampoline,
                                               handlers_.get());
        else
            archsem_machine_set_choice_handler(owned_.get(), nullptr, nullptr);
    }

    const archsem_machine *get() const { return owned_.get(); }

private:
    struct Handlers {
        FpHandler fp;
        OpaqueHandler opaque;
        ChoiceHandler choice;
        std::exception_ptr error;
    };
    struct Deleter {
        void operator()(archsem_machine *machine) const noexcept { archsem_machine_free(machine); }
    };

    Machine(archsem_machine *raw, std::shared_ptr<Handlers> handlers)
        : owned_(raw), handlers_(std::move(handlers)) {
        if (!owned_) throw Error(Status::Internal, "machine clone failed");
    }

    static void check(archsem_status status, archsem_error *error) {
        if (status != ARCHSEM_STATUS_OK)
            throw Error(static_cast<Status>(status), detail::take_message(error));
    }

    ExecutionResult finish(archsem_status status, archsem_error *error,
                           const archsem_execution_result &raw) {
        if (handlers_->error) {
            std::exception_ptr pending = handlers_->error;
            handlers_->error = nullptr;
            detail::take_message(error);
            std::rethrow_exception(pending);
        }
        check(status, error);
        ExecutionResult result{static_cast<Exit>(raw.exit),
                               static_cast<ControlKind>(raw.control),
                               std::nullopt,
                               raw.instructions,
                               std::string(detail::view(raw.detail)),
                               std::nullopt,
                               std::nullopt,
                               std::nullopt};
        if (raw.has_address) result.address = raw.address;
        if (raw.has_error_code) result.error_code = raw.error_code;
        std::uint16_t bits = 0;
        std::uint32_t count = 0;
        const auto *value = archsem_machine_fault_value(owned_.get(), &bits, &count);
        if (value) result.fault_value = FaultValue{bits, {value, value + count}};
        return result;
    }

    static int fp_trampoline(void *context, const archsem_fp_request *request,
                             std::uint64_t *result, std::uint32_t *status) {
        auto *handlers = static_cast<Handlers *>(context);
        if (handlers->error) return ARCHSEM_FP_UNSUPPORTED;
        try {
            std::optional<FpResult> answer = handlers->fp(*request);
            if (!answer) return ARCHSEM_FP_UNSUPPORTED;
            result[0] = answer->value[0];
            result[1] = answer->value[1];
            if (!answer->status) return ARCHSEM_FP_VALUE;
            *status = *answer->status;
            return ARCHSEM_FP_VALUE_AND_STATUS;
        } catch (...) {
            handlers->error = std::current_exception();
            return ARCHSEM_FP_UNSUPPORTED;
        }
    }

    static int choice_trampoline(void *context, const archsem_choice_request *request,
                                 std::uint64_t *value) {
        auto *handlers = static_cast<Handlers *>(context);
        if (handlers->error) return 0;
        try {
            std::optional<std::vector<std::uint64_t>> chosen = handlers->choice(*request);
            if (!chosen) return 0;
            for (std::uint32_t i = 0; i < request->limb_count; ++i)
                value[i] = i < chosen->size() ? (*chosen)[i] : 0;
            return 1;
        } catch (...) {
            handlers->error = std::current_exception();
            return 0;
        }
    }

    static int opaque_trampoline(void *context, const archsem_opaque_call *call,
                                 std::uint64_t *const *outputs) {
        auto *handlers = static_cast<Handlers *>(context);
        if (handlers->error) return 0;
        try {
            OpaqueCall view;
            view.name = detail::view(call->name);
            view.detail = detail::view(call->detail);
            for (std::uint32_t i = 0; i < call->argument_count; ++i) {
                view.argument_bits.push_back(call->argument_bits[i]);
                view.arguments.emplace_back(call->arguments[i],
                                            (call->argument_bits[i] + 63u) / 64u);
            }
            std::vector<std::vector<std::uint64_t>> values;
            for (std::uint32_t i = 0; i < call->output_count; ++i) {
                view.output_bits.push_back(call->output_bits[i]);
                values.emplace_back((call->output_bits[i] + 63u) / 64u, 0);
            }
            if (!handlers->opaque(view, values)) return 0;
            for (std::uint32_t i = 0; i < call->output_count; ++i)
                std::copy_n(values[i].begin(),
                            std::min<std::size_t>(values[i].size(),
                                                  (call->output_bits[i] + 63u) / 64u),
                            outputs[i]);
            return 1;
        } catch (...) {
            handlers->error = std::current_exception();
            return 0;
        }
    }

    std::unique_ptr<archsem_machine, Deleter> owned_;
    std::shared_ptr<Handlers> handlers_;
};

// A floating-point handler backed by the host FPU, for IEEE binary32 and
// binary64: + - * / sqrt fma, compares, conversions between them and to and
// from 32/64-bit integers, under the four IEEE directed/nearest roundings.
//
// It is a convenience, not an oracle: NaN payload propagation follows the
// host, and it declines (so execution stops at a boundary) whatever it
// cannot answer exactly: other widths, other roundings, flush-to-zero or
// denormals-are-zero modes, and out-of-range float-to-integer conversions,
// whose results are architecture-specific. It reports the IEEE status except
// where the host cannot say (a subnormal input's x86 DE flag, NaN compares).
inline FpHandler host_floating_point() {
    return [](const archsem_fp_request &request) -> std::optional<FpResult> {
        if (request.denormals_are_zero || request.flush_to_zero) return std::nullopt;
        int mode;
        switch (request.round) {
        case ARCHSEM_ROUND_NEAREST_EVEN: mode = FE_TONEAREST; break;
        case ARCHSEM_ROUND_ZERO: mode = FE_TOWARDZERO; break;
        case ARCHSEM_ROUND_UP: mode = FE_UPWARD; break;
        case ARCHSEM_ROUND_DOWN: mode = FE_DOWNWARD; break;
        default:
            // Compares take no rounding; the rest need one of the above.
            if (request.kind != ARCHSEM_FP_COMPARE) return std::nullopt;
            mode = FE_TONEAREST;
        }
        auto f32 = [](std::uint64_t bits) {
            float value;
            std::uint32_t narrow = static_cast<std::uint32_t>(bits);
            std::memcpy(&value, &narrow, sizeof value);
            return value;
        };
        auto f64 = [](std::uint64_t bits) {
            double value;
            std::memcpy(&value, &bits, sizeof value);
            return value;
        };
        auto bits_of = [](auto value) -> std::uint64_t {
            if constexpr (sizeof(value) == 4) {
                std::uint32_t out;
                std::memcpy(&out, &value, sizeof out);
                return out;
            } else {
                std::uint64_t out;
                std::memcpy(&out, &value, sizeof out);
                return out;
            }
        };
        auto is_float = [](std::uint16_t bits) { return bits == 32 || bits == 64; };
        // An input's subnormality raises x86 DE, which <cfenv> cannot observe.
        bool status_known = true;
        auto operand = [&](int i, std::uint16_t bits) -> double {
            double value = bits == 32 ? static_cast<double>(f32(request.operands[i][0]))
                                      : f64(request.operands[i][0]);
            if (std::fpclassify(value) == FP_SUBNORMAL ||
                (bits == 32 && std::fpclassify(f32(request.operands[i][0])) == FP_SUBNORMAL))
                status_known = false;
            return value;
        };

        FpResult result;
        const int saved = std::fegetround();
        std::fesetround(mode);
        std::feclearexcept(FE_ALL_EXCEPT);
        bool handled = true;
        switch (request.kind) {
        case ARCHSEM_FP_BINARY:
        case ARCHSEM_FP_FMA: {
            if (!is_float(request.bits)) { handled = false; break; }
            if (request.bits == 32) {
                volatile float a = f32(request.operands[0][0]), b = f32(request.operands[1][0]);
                operand(0, 32), operand(1, 32);
                float r;
                if (request.kind == ARCHSEM_FP_FMA) {
                    volatile float c = f32(request.operands[2][0]);
                    operand(2, 32);
                    r = std::fma(a, b, c);
                } else switch (request.op) {
                    case ARCHSEM_FPOP_ADD: r = a + b; break;
                    case ARCHSEM_FPOP_SUB: r = a - b; break;
                    case ARCHSEM_FPOP_MUL: r = a * b; break;
                    case ARCHSEM_FPOP_DIV: r = a / b; break;
                    default: handled = false; r = 0;
                }
                result.value[0] = bits_of(r);
            } else {
                volatile double a = f64(request.operands[0][0]), b = f64(request.operands[1][0]);
                operand(0, 64), operand(1, 64);
                double r;
                if (request.kind == ARCHSEM_FP_FMA) {
                    volatile double c = f64(request.operands[2][0]);
                    operand(2, 64);
                    r = std::fma(a, b, c);
                } else switch (request.op) {
                    case ARCHSEM_FPOP_ADD: r = a + b; break;
                    case ARCHSEM_FPOP_SUB: r = a - b; break;
                    case ARCHSEM_FPOP_MUL: r = a * b; break;
                    case ARCHSEM_FPOP_DIV: r = a / b; break;
                    default: handled = false; r = 0;
                }
                result.value[0] = bits_of(r);
            }
            break;
        }
        case ARCHSEM_FP_UNARY: {
            if (!is_float(request.bits)) { handled = false; break; }
            std::uint64_t sign = std::uint64_t{1} << (request.bits - 1);
            std::uint64_t raw = request.operands[0][0];
            if (request.op == ARCHSEM_FPUNOP_NEG) { result.value[0] = raw ^ sign; break; }
            if (request.op == ARCHSEM_FPUNOP_ABS) { result.value[0] = raw & ~sign; break; }
            operand(0, request.bits);
            if (request.bits == 32) {
                volatile float a = f32(raw);
                if (request.op == ARCHSEM_FPUNOP_SQRT) result.value[0] = bits_of(std::sqrt(a));
                else if (request.op == ARCHSEM_FPUNOP_ROUND) result.value[0] = bits_of(std::nearbyint(a));
                else handled = false;
            } else {
                volatile double a = f64(raw);
                if (request.op == ARCHSEM_FPUNOP_SQRT) result.value[0] = bits_of(std::sqrt(a));
                else if (request.op == ARCHSEM_FPUNOP_ROUND) result.value[0] = bits_of(std::nearbyint(a));
                else handled = false;
            }
            break;
        }
        case ARCHSEM_FP_COMPARE: {
            if (!is_float(request.bits)) { handled = false; break; }
            double a = operand(0, request.bits), b = operand(1, request.bits);
            bool unordered = std::isnan(a) || std::isnan(b);
            // Signaling vs quiet predicates differ on NaN: report no status.
            if (unordered) status_known = false;
            bool r;
            switch (request.op) {
            case ARCHSEM_FPCMP_OEQ: r = !unordered && a == b; break;
            case ARCHSEM_FPCMP_ONE: r = !unordered && a != b; break;
            case ARCHSEM_FPCMP_OLT: r = !unordered && a < b; break;
            case ARCHSEM_FPCMP_OLE: r = !unordered && a <= b; break;
            case ARCHSEM_FPCMP_OGT: r = !unordered && a > b; break;
            case ARCHSEM_FPCMP_OGE: r = !unordered && a >= b; break;
            case ARCHSEM_FPCMP_ORD: r = !unordered; break;
            case ARCHSEM_FPCMP_UNO: r = unordered; break;
            case ARCHSEM_FPCMP_UEQ: r = unordered || a == b; break;
            case ARCHSEM_FPCMP_UNE: r = unordered || a != b; break;
            default: handled = false; r = false;
            }
            result.value[0] = r ? 1 : 0;
            break;
        }
        case ARCHSEM_FP_CONVERT: {
            if (!is_float(request.bits) || !is_float(request.result_bits)) { handled = false; break; }
            volatile double a = operand(0, request.bits);
            if (request.result_bits == 32) result.value[0] = bits_of(static_cast<float>(a));
            else result.value[0] = bits_of(static_cast<double>(a));
            break;
        }
        case ARCHSEM_FP_TO_INTEGER: {
            if (!is_float(request.bits) ||
                (request.result_bits != 32 && request.result_bits != 64)) { handled = false; break; }
            volatile double a = operand(0, request.bits);
            double integral = std::nearbyint(a);
            double lo = request.is_signed ? -std::ldexp(1.0, request.result_bits - 1) : 0.0;
            double hi = request.is_signed ? std::ldexp(1.0, request.result_bits - 1)
                                          : std::ldexp(1.0, request.result_bits);
            // Out of range or NaN: the result is architecture-specific.
            if (!(integral >= lo && integral < hi)) { handled = false; break; }
            std::uint64_t value = request.is_signed
                                      ? static_cast<std::uint64_t>(static_cast<std::int64_t>(integral))
                                      : static_cast<std::uint64_t>(integral);
            if (request.result_bits == 32) value &= 0xffffffffu;
            result.value[0] = value;
            break;
        }
        case ARCHSEM_FP_FROM_INTEGER: {
            if (!is_float(request.result_bits) || (request.bits != 32 && request.bits != 64)) {
                handled = false;
                break;
            }
            std::uint64_t raw = request.operands[0][0];
            if (request.bits == 32) raw &= 0xffffffffu;
            if (request.result_bits == 32) {
                volatile float r = request.is_signed
                                       ? (request.bits == 32 ? static_cast<float>(static_cast<std::int32_t>(raw))
                                                             : static_cast<float>(static_cast<std::int64_t>(raw)))
                                       : static_cast<float>(raw);
                result.value[0] = bits_of(static_cast<float>(r));
            } else {
                volatile double r = request.is_signed
                                        ? (request.bits == 32 ? static_cast<double>(static_cast<std::int32_t>(raw))
                                                              : static_cast<double>(static_cast<std::int64_t>(raw)))
                                        : static_cast<double>(raw);
                result.value[0] = bits_of(static_cast<double>(r));
            }
            break;
        }
        default:
            handled = false;
        }
        const int raised = std::fetestexcept(FE_ALL_EXCEPT);
        std::fesetround(saved);
        if (!handled) return std::nullopt;
        if (status_known) {
            std::uint32_t status = 0;
            if (raised & FE_INVALID) status |= ARCHSEM_FP_STATUS_INVALID;
            if (raised & FE_DIVBYZERO) status |= ARCHSEM_FP_STATUS_DIVIDE_BY_ZERO;
            if (raised & FE_OVERFLOW) status |= ARCHSEM_FP_STATUS_OVERFLOW;
            if (raised & FE_UNDERFLOW) status |= ARCHSEM_FP_STATUS_UNDERFLOW;
            if (raised & FE_INEXACT) status |= ARCHSEM_FP_STATUS_INEXACT;
            result.status = status;
        }
        return result;
    };
}

// ─── symbolic execution ───────────────────────────────────────────────────

// True when the library was built with the optional `symex` feature.
inline bool symex_available() { return archsem_symex_available() != 0; }

enum class SymMemory : std::uint32_t {
    None = ARCHSEM_SYMEX_MEMORY_NONE,
    Concrete = ARCHSEM_SYMEX_MEMORY_CONCRETE,
    Symbolic = ARCHSEM_SYMEX_MEMORY_SYMBOLIC,
};

enum class SymKind : std::uint32_t {
    Constant = ARCHSEM_SYM_CONSTANT,
    Symbol = ARCHSEM_SYM_SYMBOL,
    Choice = ARCHSEM_SYM_CHOICE,
    Binary = ARCHSEM_SYM_BINARY,
    Unary = ARCHSEM_SYM_UNARY,
    Compare = ARCHSEM_SYM_COMPARE,
    Zext = ARCHSEM_SYM_ZEXT,
    Sext = ARCHSEM_SYM_SEXT,
    Trunc = ARCHSEM_SYM_TRUNC,
    Select = ARCHSEM_SYM_SELECT,
    Semantic = ARCHSEM_SYM_SEMANTIC,
    Other = ARCHSEM_SYM_OTHER,
};

enum class PathExit : std::uint32_t {
    Return = ARCHSEM_PATH_RETURN,
    Trap = ARCHSEM_PATH_TRAP,
    Fault = ARCHSEM_PATH_FAULT,
    Stop = ARCHSEM_PATH_STOP,
    External = ARCHSEM_PATH_EXTERNAL,
    Call = ARCHSEM_PATH_CALL,
    Unreachable = ARCHSEM_PATH_UNREACHABLE,
    Unsupported = ARCHSEM_PATH_UNSUPPORTED,
    Budget = ARCHSEM_PATH_BUDGET,
    Error = ARCHSEM_PATH_ERROR,
    Requirement = ARCHSEM_PATH_REQUIREMENT,
    Other = ARCHSEM_PATH_OTHER,
};

struct SymexOptions {
    SymMemory memory = SymMemory::None;
    std::uint64_t max_paths = 0;
    std::uint64_t max_steps_per_path = 0;
    std::uint64_t max_block_visits_per_path = 0;
    // Known memory contents: (address, bytes).
    std::vector<std::pair<std::uint64_t, std::vector<std::uint8_t>>> regions;
    // Known initial values of full registers: (name, limbs).
    std::vector<std::pair<std::string, std::vector<std::uint64_t>>> registers;
    // Policies; see ARCHSEM_SYMEX_* in archsem.h.
    bool havoc_intrinsics = false;
    bool assume_no_intrinsic_faults = false;
    bool havoc_calls = false;
};

class SymbolicReport;

class SymExpr {
public:
    SymExpr(const SymbolicReport *report, std::uint32_t index, const archsem_sym_expr *raw)
        : report_(report), index_(index), raw_(raw) {}
    std::uint32_t index() const { return index_; }
    SymKind kind() const { return static_cast<SymKind>(raw_->kind); }
    std::uint32_t op() const { return raw_->op; }
    std::uint16_t bits() const { return raw_->bits; }
    Span<std::uint32_t> operands() const { return {raw_->operands, raw_->operand_count}; }
    Span<std::uint64_t> limbs() const { return {raw_->limbs, raw_->limb_count}; }
    std::optional<std::uint64_t> constant() const {
        if (kind() != SymKind::Constant || raw_->limb_count == 0) return std::nullopt;
        for (std::uint32_t i = 1; i < raw_->limb_count; ++i)
            if (raw_->limbs[i] != 0) return std::nullopt;
        return raw_->limbs[0];
    }
    std::string_view name() const { return detail::view(raw_->name); }
    inline std::string_view text() const;
    const archsem_sym_expr &raw() const { return *raw_; }

private:
    const SymbolicReport *report_;
    std::uint32_t index_;
    const archsem_sym_expr *raw_;
};

class SymbolicReport {
public:
    explicit SymbolicReport(archsem_symbolic_report *owned) : owned_(owned) {}

    Span<archsem_sym_path> paths() const {
        std::size_t count = 0;
        const archsem_sym_path *data = archsem_symbolic_report_paths(owned_.get(), &count);
        return {data, count};
    }
    std::size_t expr_count() const {
        std::size_t count = 0;
        archsem_symbolic_report_exprs(owned_.get(), &count);
        return count;
    }
    SymExpr expr(std::uint32_t index) const {
        std::size_t count = 0;
        const archsem_sym_expr *data = archsem_symbolic_report_exprs(owned_.get(), &count);
        return SymExpr(this, index, data + index);
    }
    std::string_view text(std::uint32_t index) const {
        return detail::view(archsem_symbolic_expr_text(owned_.get(), index));
    }
    // A path's final value of a register, by name.
    std::optional<SymExpr> value(const archsem_sym_path &path, std::string_view name) const {
        for (std::uint32_t i = 0; i < path.register_count; ++i)
            if (detail::view(path.registers[i].reg.name) == name)
                return expr(path.registers[i].value);
        return std::nullopt;
    }
    const archsem_symbolic_report *get() const { return owned_.get(); }

private:
    struct Deleter {
        void operator()(archsem_symbolic_report *report) const noexcept {
            archsem_symbolic_report_free(report);
        }
    };
    std::unique_ptr<archsem_symbolic_report, Deleter> owned_;
};

inline std::string_view SymExpr::text() const { return report_->text(index_); }

// Explore `function` symbolically. Throws archsem::Error (Status::Unsupported
// when the library was built without symex).
inline SymbolicReport symex(const Function &function, const SymexOptions &options = {}) {
    std::vector<archsem_memory_region> regions;
    for (const auto &[address, bytes] : options.regions)
        regions.push_back({address, bytes.data(), bytes.size()});
    std::vector<archsem_sym_register_value> registers;
    for (const auto &[name, limbs] : options.registers)
        registers.push_back({name.c_str(), limbs.data(), limbs.size()});
    archsem_symex_options raw{};
    raw.struct_size = sizeof(raw);
    raw.memory = static_cast<std::uint32_t>(options.memory);
    raw.max_paths = options.max_paths;
    raw.max_steps_per_path = options.max_steps_per_path;
    raw.max_block_visits_per_path = options.max_block_visits_per_path;
    raw.regions = regions.data();
    raw.region_count = regions.size();
    raw.registers = registers.data();
    raw.register_count = registers.size();
    raw.flags = (options.havoc_intrinsics ? ARCHSEM_SYMEX_HAVOC_INTRINSICS : 0) |
                (options.assume_no_intrinsic_faults ? ARCHSEM_SYMEX_ASSUME_NO_INTRINSIC_FAULTS : 0) |
                (options.havoc_calls ? ARCHSEM_SYMEX_HAVOC_CALLS : 0);
    archsem_symbolic_report *report = nullptr;
    archsem_error *error = nullptr;
    archsem_status status = archsem_symex_run(function.get(), &raw, &report, &error);
    if (status != ARCHSEM_STATUS_OK)
        throw Error(static_cast<Status>(status), detail::take_message(error));
    return SymbolicReport(report);
}

// ─── names ────────────────────────────────────────────────────────────────

inline std::string_view to_string(Status status) {
    switch (status) {
    case Status::Ok: return "ok";
    case Status::InvalidArgument: return "invalid argument";
    case Status::DecodeFailed: return "decode failed";
    case Status::Unsupported: return "unsupported";
    case Status::LiftFailed: return "lift failed";
    case Status::Incomplete: return "incomplete";
    case Status::Internal: return "internal error";
    }
    return "unknown status";
}

inline std::string_view to_string(NodeKind kind) {
    switch (kind) {
    case NodeKind::Const: return "const";
    case NodeKind::WideConst: return "wide_const";
    case NodeKind::OpaqueValue: return "opaque_value";
    case NodeKind::Choice: return "choice";
    case NodeKind::ReadReg: return "read_reg";
    case NodeKind::BinOp: return "binop";
    case NodeKind::UnOp: return "unop";
    case NodeKind::Compare: return "compare";
    case NodeKind::Convert: return "convert";
    case NodeKind::Select: return "select";
    case NodeKind::ExtractElement: return "extract_element";
    case NodeKind::InsertElement: return "insert_element";
    case NodeKind::Load: return "load";
    case NodeKind::LoadCond: return "load_cond";
    case NodeKind::LoadTry: return "load_try";
    case NodeKind::Store: return "store";
    case NodeKind::StoreCond: return "store_cond";
    case NodeKind::WriteReg: return "write_reg";
    case NodeKind::WriteRegCond: return "write_reg_cond";
    case NodeKind::IndexedRegisterRead: return "indexed_register_read";
    case NodeKind::IndexedRegisterWrite: return "indexed_register_write";
    case NodeKind::FpBinOp: return "fp_binop";
    case NodeKind::FpFma: return "fp_fma";
    case NodeKind::FpFmaStatus: return "fp_fma_status";
    case NodeKind::FpUnary: return "fp_unary";
    case NodeKind::FpCompare: return "fp_compare";
    case NodeKind::FpBinOpStatus: return "fp_binop_status";
    case NodeKind::Intrinsic: return "intrinsic";
    case NodeKind::AtomicRmw: return "atomic_rmw";
    case NodeKind::AtomicCmpxchg: return "atomic_cmpxchg";
    case NodeKind::LoadExclusive: return "load_exclusive";
    case NodeKind::StoreExclusive: return "store_exclusive";
    case NodeKind::Fence: return "fence";
    case NodeKind::ClearReservation: return "clear_reservation";
    case NodeKind::Commit: return "commit";
    case NodeKind::Fault: return "fault";
    case NodeKind::TrapIf: return "trap_if";
    case NodeKind::Require: return "require";
    case NodeKind::ProbeWrite: return "probe_write";
    }
    return "unknown";
}

inline std::string_view to_string(ControlKind kind) {
    switch (kind) {
    case ControlKind::Fallthrough: return "fallthrough";
    case ControlKind::Jump: return "jump";
    case ControlKind::Branch: return "branch";
    case ControlKind::Switch: return "switch";
    case ControlKind::Call: return "call";
    case ControlKind::Return: return "return";
    case ControlKind::Trap: return "trap";
    case ControlKind::ConditionalTrap: return "conditional_trap";
    case ControlKind::Stop: return "stop";
    case ControlKind::Repeat: return "repeat";
    case ControlKind::LoopLatch: return "loop_latch";
    case ControlKind::Other: return "other";
    }
    return "unknown";
}

inline std::string_view to_string(Exit exit) {
    switch (exit) {
    case Exit::Next: return "next";
    case Exit::Fault: return "fault";
    case Exit::Stop: return "stop";
    case Exit::Unmapped: return "unmapped";
    case Exit::Boundary: return "boundary";
    case Exit::Budget: return "budget";
    case Exit::Breakpoint: return "breakpoint";
    case Exit::Return: return "return";
    case Exit::Call: return "call";
    case Exit::Requirement: return "requirement";
    }
    return "unknown";
}

inline std::string_view to_string(TerminatorKind kind) {
    switch (kind) {
    case TerminatorKind::Jump: return "jump";
    case TerminatorKind::Branch: return "branch";
    case TerminatorKind::Switch: return "switch";
    case TerminatorKind::Call: return "call";
    case TerminatorKind::Return: return "return";
    case TerminatorKind::Trap: return "trap";
    case TerminatorKind::ConditionalTrap: return "conditional_trap";
    case TerminatorKind::Stop: return "stop";
    case TerminatorKind::Repeat: return "repeat";
    case TerminatorKind::Unreachable: return "unreachable";
    case TerminatorKind::Other: return "other";
    }
    return "unknown";
}

// The library this header was compiled against must match the one loaded.
inline bool abi_compatible() { return archsem_abi_version() == ARCHSEM_ABI_VERSION; }
// ...and implement every addition this header uses (see ARCHSEM_ABI_MINOR_VERSION).
inline bool abi_current() {
    return abi_compatible() && archsem_abi_minor_version() >= ARCHSEM_ABI_MINOR_VERSION;
}

}  // namespace archsem

#endif  // ARCHSEM_HPP
