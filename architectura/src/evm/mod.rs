//! Ethereum Virtual Machine bytecode decoding and ASEM-backed lifting.
//!
//! Solidity, Vyper, and every other EVM language compile to the same legacy
//! bytecode, so this crate lifts bytecode rather than any source language.
//! Like the WebAssembly and CIL frontends, the decoder starts from a whole
//! analyzed code object rather than pretending that a byte stream is native
//! machine code: [`EvmCode`] disassembles it, [`EvmFunction`] resolves every
//! jump's possible targets with a sound value-set analysis, and every
//! instruction semantic is authored in `archsem-evm/semantics/*.asem`.
//!
//! Instruction decoding comes from [`evm_disassembler`], which is re-exported
//! because [`EvmInsn::opcode`] hands out its [`Opcode`](evm_disassembler::Opcode).

use architectura_core::manifest::{
    AddressingModel, ArchManifest, Architecture, Extension, FlagModel, PrivilegeModel,
    StackDirection, StackModel,
};
use architectura_core::memory::{AddressSpaceAliasGroup, AddressSpaceDesc, MemoryAccessClass};
use architectura_core::mode::{CpuMode, DecoderModeId, ModeDesc, ModeProfile};
use architectura_core::operand::AddrSpace;
use architectura_core::register::{
    RegisterBank, RegisterDesc, RegisterFile, RegisterRole, SubRegMap, WriteRules,
};

mod analysis;
mod cfg;
mod code;
mod normalize;
pub mod route;
mod stack_ssa;
pub use analysis::{
    AnalysisLimits, BlockContext, BlockContexts, ContextDestination, ContextJump, JumpTargets,
};
pub use cfg::*;
pub use code::*;
pub use normalize::*;
pub use route::Route;
pub use stack_ssa::{
    EvmStackSsa, FunctionStackGraph, FunctionStackValue, StackBlockExit, StackBlockId,
    StackGraphBlock, StackInstruction, StackValue,
};

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub mod generated {
    include!(concat!(env!("OUT_DIR"), "/evm/core_programs.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub mod scalar_generated {
    include!(concat!(env!("OUT_DIR"), "/evm/scalar_programs.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub mod external_generated {
    include!(concat!(env!("OUT_DIR"), "/evm/external_programs.rs"));
}

/// The `evm-disassembler` release this crate is built against.
///
/// [`EvmInsn::opcode`] and [`RawOp::opcode`] hand out its `Opcode`, so a
/// consumer must be able to name it without guessing at a version to depend
/// on separately.
pub use evm_disassembler;

/// Architectura's synthetic architecture identity for the EVM.
///
/// `Architecture(4)` is WebAssembly and `Architecture(5)` is CIL; the native
/// ISAs hold 0, 1, and 3.
pub const EVM_ARCHITECTURE: Architecture = Architecture(6);

/// The `arch` byte carried by every EVM register identity.
pub(crate) const EVM_REGISTER_ARCH: u8 = 6;

/// The one EVM execution mode. Program counters, memory offsets, and stack
/// indices are 64 bits: every larger memory offset is unaffordable under any
/// gas budget (see [`MEMORY_LIMIT_BITS`]) and code is far smaller.
pub const EVM: CpuMode = CpuMode(0);

/// The architectural stack limit: at most 1024 words.
pub const STACK_LIMIT: u64 = 1024;

/// A memory access whose offset or length reaches `2^MEMORY_LIMIT_BITS`
/// bytes cannot be paid for: gas is below `2^63` (EIP-1985) and expanding
/// memory to `w` words costs at least `w^2 / 512`, which exceeds `2^63` from
/// `2^37` words (`2^42` bytes) on. The semantics raise `EVM_OUT_OF_GAS`
/// there, which is exact, and every in-range offset fits 64 bits.
pub const MEMORY_LIMIT_BITS: u32 = 42;

const RUNTIME_REGISTER_BASE: u32 = 0x0ff0;
const ENV_REGISTER_BASE: u32 = 0x0100;

/// The stack pointer: the number of words on the stack. Stack operands are
/// the words of [`STACK_SPACE`] just below it, addressed as
/// `EVM_SP * 32 + displacement`.
pub const EVM_SP: RegisterDesc = RegisterDesc::physical(0x0ffe, EVM_REGISTER_ARCH, 64);
/// The active memory size in bytes (`MSIZE`): always a multiple of 32, grown
/// by every memory access to cover it.
pub const EVM_MSIZE: RegisterDesc = RegisterDesc::physical(0x0ffd, EVM_REGISTER_ARCH, 64);
/// The size of the last call's return data (`RETURNDATASIZE`), written by
/// every call and create.
pub const EVM_RETURNDATASIZE: RegisterDesc = RegisterDesc::physical(0x0ffc, EVM_REGISTER_ARCH, 64);

const fn env(index: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(ENV_REGISTER_BASE + index, EVM_REGISTER_ARCH, bits)
}

/// `ADDRESS`: the executing account.
pub const EVM_ADDRESS: RegisterDesc = env(0, 160);
/// `ORIGIN`: the transaction's sender.
pub const EVM_ORIGIN: RegisterDesc = env(1, 160);
/// `CALLER`: the message's sender.
pub const EVM_CALLER: RegisterDesc = env(2, 160);
/// `CALLVALUE`: the wei sent with the message.
pub const EVM_CALLVALUE: RegisterDesc = env(3, 256);
/// `CALLDATASIZE`: the message data's length in bytes.
pub const EVM_CALLDATASIZE: RegisterDesc = env(4, 64);
/// `GASPRICE`: the transaction's effective gas price.
pub const EVM_GASPRICE: RegisterDesc = env(5, 256);
/// `COINBASE`: the block's beneficiary.
pub const EVM_COINBASE: RegisterDesc = env(6, 160);
/// `TIMESTAMP`: the block's timestamp.
pub const EVM_TIMESTAMP: RegisterDesc = env(7, 256);
/// `NUMBER`: the block's number.
pub const EVM_NUMBER: RegisterDesc = env(8, 256);
/// `PREVRANDAO` (`DIFFICULTY` before the merge).
pub const EVM_PREVRANDAO: RegisterDesc = env(9, 256);
/// `GASLIMIT`: the block's gas limit.
pub const EVM_GASLIMIT: RegisterDesc = env(10, 256);
/// `CHAINID`.
pub const EVM_CHAINID: RegisterDesc = env(11, 256);
/// `BASEFEE`: the block's base fee.
pub const EVM_BASEFEE: RegisterDesc = env(12, 256);
/// `BLOBBASEFEE`: the block's blob base fee.
pub const EVM_BLOBBASEFEE: RegisterDesc = env(13, 256);

/// Every message- and block-context register. None of them changes while
/// one message call executes, so no route writes them.
pub const ENVIRONMENT_REGISTERS: [RegisterDesc; 14] = [
    EVM_ADDRESS,
    EVM_ORIGIN,
    EVM_CALLER,
    EVM_CALLVALUE,
    EVM_CALLDATASIZE,
    EVM_GASPRICE,
    EVM_COINBASE,
    EVM_TIMESTAMP,
    EVM_NUMBER,
    EVM_PREVRANDAO,
    EVM_GASLIMIT,
    EVM_CHAINID,
    EVM_BASEFEE,
    EVM_BLOBBASEFEE,
];

const REGISTER_WIDTHS: &[u16] = &[64, 160, 256];

const EVM_REGISTER_BANKS: &[RegisterBank] = &[
    RegisterBank {
        name: "runtime",
        base_cid: RUNTIME_REGISTER_BASE,
        count: 16,
        widths: REGISTER_WIDTHS,
        sub_register_map: SubRegMap::None,
        role: RegisterRole::Physical,
        banked_by: None,
    },
    RegisterBank {
        name: "environment",
        base_cid: ENV_REGISTER_BASE,
        count: 16,
        widths: REGISTER_WIDTHS,
        sub_register_map: SubRegMap::None,
        role: RegisterRole::Physical,
        banked_by: None,
    },
];

const EVM_MODES: &[ModeDesc] = &[ModeDesc {
    id: EVM,
    decoder_mode: DecoderModeId(0),
    profile: ModeProfile {
        endianness: architectura_core::Endian::Big,
        ..ModeProfile::flat(64)
    },
}];

/// The byte-addressed, big-endian memory of one message call (`MLOAD`,
/// `MSTORE`): the default data space.
pub const MEMORY_SPACE: AddrSpace = AddrSpace::Data;
/// The executing code (`CODECOPY`).
pub const CODE_SPACE: AddrSpace = AddrSpace::Code;
/// The operand stack, byte-addressed: word `i` (counted from the bottom)
/// occupies bytes `32 * i` to `32 * i + 31`, big-endian.
pub const STACK_SPACE: AddrSpace = AddrSpace::Vendor(0);
/// The account's persistent storage: one 256-bit word per 256-bit key.
pub const STORAGE_SPACE: AddrSpace = AddrSpace::Vendor(1);
/// Transient storage (EIP-1153): like storage, cleared after the transaction.
pub const TRANSIENT_SPACE: AddrSpace = AddrSpace::Vendor(2);
/// The message's read-only call data, byte-addressed.
pub const CALLDATA_SPACE: AddrSpace = AddrSpace::Vendor(3);
/// The last call's read-only return data, byte-addressed.
pub const RETURNDATA_SPACE: AddrSpace = AddrSpace::Vendor(4);
/// The world state outside this account's storage: every account's
/// balance, code, and nonce, and other accounts' storage. Only opaque
/// intrinsics touch it; a call or create may change any of it.
pub const WORLD_STATE_SPACE: AddrSpace = AddrSpace::Vendor(5);

/// Every EVM data area is disjoint from every other, so each space is its
/// own alias group: an `MSTORE` can never change a stack word, and an
/// `SSTORE` can never change memory.
const EVM_ADDRESS_SPACES: &[AddressSpaceDesc] = &[
    AddressSpaceDesc::fixed(
        MEMORY_SPACE,
        "memory",
        AddressSpaceAliasGroup(0),
        8,
        architectura_core::Endian::Big,
        MemoryAccessClass::NormalData,
    ),
    AddressSpaceDesc::fixed(
        CODE_SPACE,
        "code",
        AddressSpaceAliasGroup(1),
        8,
        architectura_core::Endian::Big,
        MemoryAccessClass::InstructionFetch,
    ),
    AddressSpaceDesc::fixed(
        STACK_SPACE,
        "stack",
        AddressSpaceAliasGroup(2),
        8,
        architectura_core::Endian::Big,
        MemoryAccessClass::Stack,
    ),
    AddressSpaceDesc::fixed(
        STORAGE_SPACE,
        "storage",
        AddressSpaceAliasGroup(3),
        256,
        architectura_core::Endian::Big,
        MemoryAccessClass::NormalData,
    ),
    AddressSpaceDesc::fixed(
        TRANSIENT_SPACE,
        "transient-storage",
        AddressSpaceAliasGroup(4),
        256,
        architectura_core::Endian::Big,
        MemoryAccessClass::NormalData,
    ),
    AddressSpaceDesc::fixed(
        CALLDATA_SPACE,
        "calldata",
        AddressSpaceAliasGroup(5),
        8,
        architectura_core::Endian::Big,
        MemoryAccessClass::NormalData,
    ),
    AddressSpaceDesc::fixed(
        RETURNDATA_SPACE,
        "returndata",
        AddressSpaceAliasGroup(6),
        8,
        architectura_core::Endian::Big,
        MemoryAccessClass::NormalData,
    ),
    AddressSpaceDesc::fixed(
        WORLD_STATE_SPACE,
        "world-state",
        AddressSpaceAliasGroup(7),
        8,
        architectura_core::Endian::Big,
        MemoryAccessClass::NormalData,
    ),
];

const EVM_EXTENSIONS: &[Extension] = &[Extension::new("legacy")];

/// Manifest used by the generic Architectura decoder and lift verifier.
pub const EVM_MANIFEST: ArchManifest = ArchManifest {
    name: "evm",
    id: EVM_ARCHITECTURE,
    modes: EVM_MODES,
    branch_delay_slots: 0,
    register_file: RegisterFile {
        banks: EVM_REGISTER_BANKS,
        zero_register: None,
        link_register: None,
        stack_pointer: EVM_SP,
        write_rules: WriteRules::NONE,
    },
    flag_model: FlagModel::NONE,
    addressing: AddressingModel {
        has_segments: false,
        segment_bases: [None; 6],
        // Stack operands scale `EVM_SP` by the 32-byte word.
        has_index_scale: true,
        has_writeback: architectura_core::WritebackKind::None,
        rip_relative: false,
        max_displacement_bits: 64,
        segment_caches: None,
    },
    privilege: PrivilegeModel::NONE,
    stack_model: StackModel {
        direction: StackDirection::Up,
        alignment_bytes: 1,
        sp: EVM_SP,
    },
    address_spaces: EVM_ADDRESS_SPACES,
    endianness: architectura_core::Endian::Big,
    extensions: EVM_EXTENSIONS,
    profiles: &[],
    architectural_value_kinds: &[],
    architectural_value_operations: &[],
    addressing_granularity_bits: 8,
};

/// The mode profile every EVM lift runs under.
pub const fn evm_profile() -> ModeProfile {
    EVM_MODES[0].profile
}

#[cfg(test)]
mod tests {
    use super::*;
    use architectura_core::memory::AddressSpaceEndianPolicy;
    use architectura_core::{Endian, ResourceLimits};

    #[test]
    fn manifest_spaces_and_profiles_are_valid() {
        EVM_MANIFEST.validate_address_spaces().unwrap();
        EVM_MANIFEST
            .validate_architecture_profiles(&ResourceLimits::STANDARD)
            .unwrap();
        let mut groups = Vec::new();
        for space in [
            MEMORY_SPACE,
            CODE_SPACE,
            STACK_SPACE,
            STORAGE_SPACE,
            TRANSIENT_SPACE,
            CALLDATA_SPACE,
            RETURNDATA_SPACE,
            WORLD_STATE_SPACE,
        ] {
            let desc = EVM_MANIFEST.resolve_address_space(space).unwrap();
            assert!(matches!(
                desc.endian_policy,
                AddressSpaceEndianPolicy::Fixed(Endian::Big)
            ));
            groups.push(desc.alias_group);
        }
        groups.sort_unstable_by_key(|group| group.0);
        groups.dedup();
        assert_eq!(
            groups.len(),
            8,
            "every EVM data area is its own alias group"
        );
        assert!(EVM_MANIFEST
            .resolve_address_space(AddrSpace::Vendor(9))
            .is_none());
    }

    #[test]
    fn register_banks_do_not_overlap_and_hold_every_register() {
        let banks = EVM_MANIFEST.register_file.banks;
        let range = |bank: &RegisterBank| bank.base_cid..bank.base_cid + u32::from(bank.count);
        assert!(range(&banks[1]).end <= range(&banks[0]).start);
        for reg in [EVM_SP, EVM_MSIZE, EVM_RETURNDATASIZE] {
            assert!(range(&banks[0]).contains(&reg.id.cid));
            assert!(banks[0].widths.contains(&reg.bits));
        }
        for reg in ENVIRONMENT_REGISTERS {
            assert!(range(&banks[1]).contains(&reg.id.cid));
            assert!(banks[1].widths.contains(&reg.bits));
            assert_eq!(reg.id.arch, EVM_REGISTER_ARCH);
        }
    }

    #[test]
    fn the_memory_limit_is_unaffordable_and_fits_the_address_width() {
        // 2^(MEMORY_LIMIT_BITS - 5) words cost at least words^2 / 512 gas.
        let words = 1_u128 << (MEMORY_LIMIT_BITS - 5);
        assert!(words * words / 512 > (1_u128 << 63));
        // offset + length stays below 2^64 when both are below the limit.
        const _: () = assert!(MEMORY_LIMIT_BITS < 63);
    }
}
