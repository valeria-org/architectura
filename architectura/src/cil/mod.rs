//! ECMA-335 (.NET CIL) method-body decoding and ASEM-backed lifting.
//!
//! Like the WebAssembly frontend, the public decoder deliberately starts at a
//! validated method body rather than pretending that a byte stream is native
//! machine code. The decoder precomputes CIL evaluation-stack shapes and turns
//! stack values into stable synthetic registers. The arithmetic, memory, and
//! control semantics are generated at build time from `archsem-cil/semantics/*.asem`.
//!
//! Instruction decoding comes from [`fnet`]. Assembly metadata, method headers,
//! signatures, and exception clauses come from [`cildec`]. Both are re-exported
//! so consumers can name the types exposed by this crate's public API.
//!
//! The CIL frontend provides the manifest, per-method context ([`CilModule`]),
//! the evaluation-stack normalizer ([`CilFunction`], [`CilDecoder`]), and the
//! semantics of every CIL instruction in `archsem-cil/semantics/{scalar,core,object}.asem`.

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

mod exceptions;
mod module;
mod normalize;
pub mod route;
pub use exceptions::*;
pub use module::*;
pub use normalize::*;
pub use route::Route;

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub mod generated {
    include!(concat!(env!("OUT_DIR"), "/cil/core_programs.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub mod scalar_generated {
    include!(concat!(env!("OUT_DIR"), "/cil/scalar_programs.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub mod object_generated {
    include!(concat!(env!("OUT_DIR"), "/cil/object_programs.rs"));
}

/// The `cildec` release this crate is built against.
///
/// The module API hands out `cildec` types directly — `Token` on operands,
/// `signature::Type` on locals and arguments, `ExceptionHandler` on bodies —
/// so a consumer must be able to name them without guessing at a version to
/// depend on separately.
pub use cildec;

/// The fNET IL disassembler used by the normalizer. [`CilInsn::opcode`] returns
/// its [`Code`](fnet::Code), including short and macro forms.
pub use fnet;

/// Architectura's synthetic architecture identity for CIL.
///
/// `Architecture(4)` is WebAssembly; the native ISAs hold 0, 1, and 3.
pub const CIL_ARCHITECTURE: Architecture = Architecture(5);

/// The `arch` byte carried by every CIL register identity.
pub(crate) const CIL_REGISTER_ARCH: u8 = 5;

/// CIL executing on a 32-bit runtime: `native int`, object references, and
/// managed pointers are 32 bits wide.
pub const CIL32: CpuMode = CpuMode(0);
/// CIL executing on a 64-bit runtime: `native int`, object references, and
/// managed pointers are 64 bits wide.
pub const CIL64: CpuMode = CpuMode(1);

/// The width in bits of `native int`, `O`, `&`, and `*` values in `mode`.
///
/// Returns `None` for a mode this manifest does not declare.
pub const fn pointer_bits(mode: CpuMode) -> Option<u16> {
    match mode {
        CIL32 => Some(32),
        CIL64 => Some(64),
        _ => None,
    }
}

/// The mode an image's CLI header forces, when it forces one.
///
/// ECMA-335 II.25.3.3.1 lets an image *require* a 32-bit runtime
/// (`32BITREQUIRED` without `32BITPREFERRED`), and a PE32+ image can only be
/// loaded by a 64-bit runtime. Every other combination — plain AnyCPU, or
/// "32-bit preferred" — is decided by the runtime that loads the image, not
/// by the image, so this returns `None` and the caller chooses.
pub fn mode_for_image_flags(flags: cildec::CliFlags, is_pe32_plus: bool) -> Option<CpuMode> {
    if flags.requires_32bit() && !flags.prefers_32bit() {
        Some(CIL32)
    } else if is_pe32_plus {
        Some(CIL64)
    } else {
        None
    }
}

const RUNTIME_REGISTER_BASE: u32 = 0x0ff0;
/// One synthetic register per evaluation-stack depth.
pub const STACK_REGISTER_BASE: u32 = 0x1000;
/// One synthetic register per method argument (`ldarg`/`starg` index).
pub const ARG_REGISTER_BASE: u32 = 0x2000;
/// One synthetic register per method local (`ldloc`/`stloc` index).
pub const LOCAL_REGISTER_BASE: u32 = 0x3000;
/// Depth, argument, and local indices below this bound have a register.
pub const SLOT_REGISTER_COUNT: u16 = 4096;

/// The stack of return addresses: a call pushes the address of its
/// continuation here and `ret`, `endfinally`, and `endfilter` pop it, one
/// pointer-sized slot per activation, so recursion and nested `finally`
/// handlers stay faithful where a single link register would not.
///
/// Declared at the widest mode; a 32-bit runtime uses the low half.
pub const CIL_STACK_POINTER: RegisterDesc = RegisterDesc::physical(0x0ffe, CIL_REGISTER_ARCH, 64);
/// The exception object in flight: written by `throw`, live-in at the entry
/// of every catch and filter handler.
pub const CIL_EXCEPTION: RegisterDesc = RegisterDesc::physical(0x0ffd, CIL_REGISTER_ARCH, 64);
/// The value a `ret` returns, exposed so a consumer relating caller and
/// callee can find it. Declared at the widest width; narrower returns write
/// the low bits.
pub const CIL_RET: RegisterDesc = RegisterDesc::physical(0x0ffc, CIL_REGISTER_ARCH, 64);
/// The `int32` decision an `endfilter` hands back to exception dispatch.
pub const CIL_FILTER: RegisterDesc = RegisterDesc::physical(0x0ffb, CIL_REGISTER_ARCH, 32);

const RUNTIME_WIDTHS: &[u16] = &[32, 64];
/// CIL stack types: `int32`, `int64`, `native int` (32 or 64), `F` (modeled at
/// 64), `O`/`&`/`*` (32 or 64), one-bit comparison results, and 128-bit
/// slots for the value types the object model will carry opaquely.
const SLOT_WIDTHS: &[u16] = &[1, 8, 16, 32, 64, 128];

const CIL_REGISTER_BANKS: &[RegisterBank] = &[
    RegisterBank {
        name: "runtime",
        base_cid: RUNTIME_REGISTER_BASE,
        count: 16,
        widths: RUNTIME_WIDTHS,
        sub_register_map: SubRegMap::None,
        role: RegisterRole::Physical,
        banked_by: None,
    },
    RegisterBank {
        name: "eval-stack",
        base_cid: STACK_REGISTER_BASE,
        count: SLOT_REGISTER_COUNT,
        widths: SLOT_WIDTHS,
        sub_register_map: SubRegMap::None,
        role: RegisterRole::Physical,
        banked_by: None,
    },
    RegisterBank {
        name: "args",
        base_cid: ARG_REGISTER_BASE,
        count: SLOT_REGISTER_COUNT,
        widths: SLOT_WIDTHS,
        sub_register_map: SubRegMap::None,
        role: RegisterRole::Physical,
        banked_by: None,
    },
    RegisterBank {
        name: "locals",
        base_cid: LOCAL_REGISTER_BASE,
        count: SLOT_REGISTER_COUNT,
        widths: SLOT_WIDTHS,
        sub_register_map: SubRegMap::None,
        role: RegisterRole::Physical,
        banked_by: None,
    },
];

const CIL_MODES: &[ModeDesc] = &[
    ModeDesc {
        id: CIL32,
        decoder_mode: DecoderModeId(0),
        profile: ModeProfile::flat(32),
    },
    ModeDesc {
        id: CIL64,
        decoder_mode: DecoderModeId(1),
        profile: ModeProfile::flat(64),
    },
];

/// The managed heap, statics, the frame, and the mapped image share one flat
/// process memory: a von Neumann pair in one alias group, as the native
/// manifests declare. Aliasing between the regions is the consumer's concern;
/// the plan gives each region a stable choice-derived base instead of a
/// separate space precisely so that pointers stay one width.
const PROCESS_MEMORY: AddressSpaceAliasGroup = AddressSpaceAliasGroup(0);

const CIL_ADDRESS_SPACES: &[AddressSpaceDesc] = &[
    AddressSpaceDesc::fixed(
        AddrSpace::Data,
        "process-memory",
        PROCESS_MEMORY,
        8,
        architectura_core::Endian::Little,
        MemoryAccessClass::NormalData,
    ),
    AddressSpaceDesc::fixed(
        AddrSpace::Code,
        "image",
        PROCESS_MEMORY,
        8,
        architectura_core::Endian::Little,
        MemoryAccessClass::InstructionFetch,
    ),
];

const CIL_EXTENSIONS: &[Extension] = &[Extension::new("ecma335")];

/// Manifest used by the generic Architectura decoder and lift verifier.
pub const CIL_MANIFEST: ArchManifest = ArchManifest {
    name: "cil",
    id: CIL_ARCHITECTURE,
    modes: CIL_MODES,
    branch_delay_slots: 0,
    register_file: RegisterFile {
        banks: CIL_REGISTER_BANKS,
        zero_register: None,
        link_register: None,
        stack_pointer: CIL_STACK_POINTER,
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
        sp: CIL_STACK_POINTER,
    },
    address_spaces: CIL_ADDRESS_SPACES,
    endianness: architectura_core::Endian::Little,
    extensions: CIL_EXTENSIONS,
    profiles: &[],
    architectural_value_kinds: &[],
    architectural_value_operations: &[],
    addressing_granularity_bits: 8,
};

#[cfg(test)]
mod tests {
    use super::*;
    use architectura_core::memory::AddressSpaceEndianPolicy;
    use architectura_core::{Endian, ResourceLimits};

    #[test]
    fn manifest_spaces_and_profiles_are_valid() {
        CIL_MANIFEST.validate_address_spaces().unwrap();
        CIL_MANIFEST
            .validate_architecture_profiles(&ResourceLimits::STANDARD)
            .unwrap();
        let data = CIL_MANIFEST.resolve_address_space(AddrSpace::Data).unwrap();
        let code = CIL_MANIFEST.resolve_address_space(AddrSpace::Code).unwrap();
        assert_eq!(data.alias_group, code.alias_group);
        assert!(matches!(
            data.endian_policy,
            AddressSpaceEndianPolicy::Fixed(Endian::Little)
        ));
        assert!(CIL_MANIFEST
            .resolve_address_space(AddrSpace::Vendor(0))
            .is_none());
    }

    #[test]
    fn modes_declare_the_pointer_widths_the_helpers_report() {
        for mode in CIL_MANIFEST.modes {
            let bits = pointer_bits(mode.id).expect("declared mode has a pointer width");
            assert_eq!(bits, mode.profile.addr_bits);
        }
        assert_eq!(pointer_bits(CpuMode(7)), None);
    }

    #[test]
    fn register_banks_do_not_overlap_and_hold_the_runtime_registers() {
        let mut ranges: Vec<(u32, u32)> = CIL_MANIFEST
            .register_file
            .banks
            .iter()
            .map(|bank| (bank.base_cid, bank.base_cid + u32::from(bank.count)))
            .collect();
        ranges.sort_unstable();
        for pair in ranges.windows(2) {
            assert!(pair[0].1 <= pair[1].0, "register banks overlap: {pair:?}");
        }
        let runtime = &CIL_MANIFEST.register_file.banks[0];
        let runtime_range = runtime.base_cid..runtime.base_cid + u32::from(runtime.count);
        for reg in [CIL_STACK_POINTER, CIL_EXCEPTION, CIL_RET, CIL_FILTER] {
            assert!(
                runtime_range.contains(&reg.id.cid),
                "{reg:?} is outside the runtime bank"
            );
            assert!(runtime.widths.contains(&reg.bits));
            assert_eq!(reg.id.arch, CIL_REGISTER_ARCH);
        }
    }

    #[test]
    fn image_flags_force_a_mode_only_when_the_specification_says_so() {
        const IL_ONLY: u32 = 0x1;
        const REQUIRES_32BIT: u32 = 0x2;
        const PREFERS_32BIT: u32 = 0x2_0000;
        let flags = |bits| cildec::CliFlags(bits);

        assert_eq!(
            mode_for_image_flags(flags(IL_ONLY | REQUIRES_32BIT), false),
            Some(CIL32)
        );
        assert_eq!(mode_for_image_flags(flags(IL_ONLY), true), Some(CIL64));
        // AnyCPU: the runtime decides.
        assert_eq!(mode_for_image_flags(flags(IL_ONLY), false), None);
        // "32-bit preferred" is a preference, not a requirement.
        assert_eq!(
            mode_for_image_flags(flags(IL_ONLY | REQUIRES_32BIT | PREFERS_32BIT), false),
            None
        );
    }

    #[test]
    fn the_decoder_dependency_is_reachable_through_the_reexport() {
        let instruction = fnet::Decoder::new(&[0x2a], 0, fnet::DecoderOptions::ECMA335).decode();
        assert_eq!(instruction.code(), fnet::Code::Ret);
    }
}
