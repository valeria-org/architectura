//! Lua 5.1–5.4 and LuaJIT chunk decoding and ASEM-backed lifting.
//!
//! Enable `lua` to use this frontend. [`LuaModule`] retains the complete chunk
//! inventory supplied by [`flua`]; [`LuaFunction`] normalizes instruction words
//! and their inline payloads into the generic Architectura decoder interface.
//! See the crate README for the boxed-value model and opaque runtime boundary.

use architectura_core::manifest::{
    AddressingModel, ArchManifest, Architecture, FlagModel, PrivilegeModel, StackDirection,
    StackModel,
};
use architectura_core::memory::{AddressSpaceAliasGroup, AddressSpaceDesc, MemoryAccessClass};
use architectura_core::mode::{CpuMode, DecoderModeId, ModeDesc, ModeProfile};
use architectura_core::operand::AddrSpace;
use architectura_core::register::{
    RegisterBank, RegisterDesc, RegisterFile, RegisterId, RegisterRole, SubRegMap, WriteRules,
};
use architectura_core::{IrEmitter, LiftCtx, LiftError, ResourceLimits, SemEntry, SemanticControl};

pub mod calls;
mod captures;
mod cfg;
mod constants;
mod debug;
mod lists;
pub mod loops;
mod module;
mod normalize;
pub mod object;
#[cfg(feature = "lua-runtime")]
pub mod runtime;
pub mod scalar;
mod verify;
pub use captures::{CaptureSource, LuaCapture};
pub use cfg::*;
pub use constants::{LuaConstant, LuaConstantPool, LuaTableTemplate};
pub use debug::{LuaDebugInfo, LuaJitLocalName, LuaLocalName, LuaSourceLocation};
/// The matching fLUA codec, including its chunk and instruction types.
pub use flua;
pub use module::*;
pub use normalize::*;

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub mod generated {
    include!(concat!(env!("OUT_DIR"), "/lua/core_programs.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub mod scalar_generated {
    include!(concat!(env!("OUT_DIR"), "/lua/scalar_programs.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub mod loop_generated {
    include!(concat!(env!("OUT_DIR"), "/lua/loop_programs.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub mod object_generated {
    include!(concat!(env!("OUT_DIR"), "/lua/object_programs.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub mod call_generated {
    include!(concat!(env!("OUT_DIR"), "/lua/call_programs.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub mod list_generated {
    include!(concat!(env!("OUT_DIR"), "/lua/list_programs.rs"));
}

/// Synthetic architecture identity for Lua bytecode.
pub const LUA_ARCHITECTURE: Architecture = Architecture(7);
pub const LUA51: CpuMode = CpuMode(0);
pub const LUA52: CpuMode = CpuMode(1);
pub const LUA53: CpuMode = CpuMode(2);
pub const LUA54: CpuMode = CpuMode(3);
pub const LUAJIT21: CpuMode = CpuMode(4);
pub const LUAJIT21_BITOPS: CpuMode = CpuMode(5);

/// Stable base of the current activation's boxed-value slots. Opaque call
/// summaries preserve this register, even when the VM relocates its stack.
pub const LUA_FRAME: RegisterDesc = RegisterDesc::physical(0, 7, 64);
/// The caller's continuation, stable for the current activation.
pub const LUA_LINK: RegisterDesc = RegisterDesc::physical(1, 7, 64);
/// Compiler-owned numerical-loop temporary. Initialized before every read;
/// retained across the synthetic blocks of one FORPREP, never a guest value.
pub const LUA_LIMIT_TEMP: RegisterDesc = RegisterDesc::new(RegisterId::system(2, 7), 64);
/// Compiler-owned pair of floating modulo remainder and divisor. Initialized
/// before use and preserved across one scalar operation's synthetic blocks.
pub const LUA_MOD_TEMP: RegisterDesc = RegisterDesc::new(RegisterId::system(3, 7), 128);
/// Compiler-owned converted base/exponent pair across Lua 5.4 power helpers.
/// Initialized before use; never a guest value or activation identity.
pub const LUA_POWER_TEMP: RegisterDesc = RegisterDesc::new(RegisterId::system(4, 7), 128);
/// Compiler-owned integer/float operand pair for mixed comparisons.
pub const LUA_COMPARE_TEMP: RegisterDesc = RegisterDesc::new(RegisterId::system(5, 7), 128);
/// Compiler-owned rounded float, initialized before range-check helper reads.
pub const LUA_COMPARE_ROUND: RegisterDesc = RegisterDesc::new(RegisterId::system(6, 7), 64);
/// Abstract boxed slots and all VM state (top, upvalues, tables, GC, globals).
pub const LUA_STATE_SPACE: AddrSpace = AddrSpace::Data;
/// Each frame slot has a 64-bit payload and a 64-bit abstract type tag.
pub const VALUE_BITS: u16 = 128;
pub const VALUE_BYTES: i64 = 16;
pub const NIL_VALUE: u128 = 0;
pub const FALSE_VALUE: u128 = 1u128 << 64;
pub const TRUE_VALUE: u128 = FALSE_VALUE | 1;
pub const INTEGER_TAG: u128 = 2u128 << 64;
pub const FLOAT_TAG: u128 = 3u128 << 64;

/// Select a manifest mode from the chunk's encoding dialect.
pub const fn mode_for_version(version: flua::Version) -> CpuMode {
    match version {
        flua::Version::Lua51 => LUA51,
        flua::Version::Lua52 => LUA52,
        flua::Version::Lua53 => LUA53,
        flua::Version::Lua54 => LUA54,
        flua::Version::LuaJit21 => LUAJIT21,
        flua::Version::LuaJit21BitOps => LUAJIT21_BITOPS,
    }
}

const LUA_MODES: &[ModeDesc] = &[
    ModeDesc {
        id: LUA51,
        decoder_mode: DecoderModeId(0),
        profile: ModeProfile::flat(64),
    },
    ModeDesc {
        id: LUA52,
        decoder_mode: DecoderModeId(1),
        profile: ModeProfile::flat(64),
    },
    ModeDesc {
        id: LUA53,
        decoder_mode: DecoderModeId(2),
        profile: ModeProfile::flat(64),
    },
    ModeDesc {
        id: LUA54,
        decoder_mode: DecoderModeId(3),
        profile: ModeProfile::flat(64),
    },
    ModeDesc {
        id: LUAJIT21,
        decoder_mode: DecoderModeId(4),
        profile: ModeProfile::flat(64),
    },
    ModeDesc {
        id: LUAJIT21_BITOPS,
        decoder_mode: DecoderModeId(5),
        profile: ModeProfile::flat(64),
    },
];

/// Generic decoder/lifter manifest. Serialized word endianness is handled by
/// fLUA; abstract VM state always uses the little-endian boxed-slot model.
pub const LUA_MANIFEST: ArchManifest = ArchManifest {
    name: "lua-bytecode",
    id: LUA_ARCHITECTURE,
    modes: LUA_MODES,
    branch_delay_slots: 0,
    register_file: RegisterFile {
        banks: &[
            RegisterBank {
                name: "activation",
                base_cid: 0,
                count: 2,
                widths: &[64],
                sub_register_map: SubRegMap::None,
                role: RegisterRole::Physical,
                banked_by: None,
            },
            RegisterBank {
                name: "loop-temporary",
                base_cid: 2,
                count: 1,
                widths: &[64],
                sub_register_map: SubRegMap::None,
                role: RegisterRole::System,
                banked_by: None,
            },
            RegisterBank {
                name: "scalar-temporary",
                base_cid: 3,
                count: 3,
                widths: &[128],
                sub_register_map: SubRegMap::None,
                role: RegisterRole::System,
                banked_by: None,
            },
            RegisterBank {
                name: "comparison-rounding",
                base_cid: 6,
                count: 1,
                widths: &[64],
                sub_register_map: SubRegMap::None,
                role: RegisterRole::System,
                banked_by: None,
            },
        ],
        zero_register: None,
        link_register: Some(LUA_LINK),
        stack_pointer: LUA_FRAME,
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
        alignment_bytes: 16,
        sp: LUA_FRAME,
    },
    address_spaces: &[
        AddressSpaceDesc::fixed(
            LUA_STATE_SPACE,
            "lua-state",
            AddressSpaceAliasGroup(0),
            8,
            architectura_core::Endian::Little,
            MemoryAccessClass::NormalData,
        ),
        AddressSpaceDesc::fixed(
            AddrSpace::Code,
            "chunk",
            AddressSpaceAliasGroup(1),
            8,
            architectura_core::Endian::Little,
            MemoryAccessClass::NormalData,
        ),
    ],
    endianness: architectura_core::Endian::Little,
    extensions: &[],
    profiles: &[],
    architectural_value_kinds: &[],
    architectural_value_operations: &[],
    addressing_granularity_bits: 8,
};

/// Lift a normalized instruction using the checked-in ASEM programs.
pub fn lift<E: IrEmitter>(
    ctx: &mut LiftCtx<E>,
    insn: &LuaInsn,
) -> Result<SemanticControl<E::Value>, LiftError> {
    lift_with_limits(ctx, insn, &ResourceLimits::STANDARD)
}

/// Lift with caller-selected verifier and VM limits.
pub fn lift_with_limits<E: IrEmitter>(
    ctx: &mut LiftCtx<E>,
    insn: &LuaInsn,
    limits: &ResourceLimits,
) -> Result<SemanticControl<E::Value>, LiftError> {
    let route = insn.route().as_str();
    let program = instruction_program(insn);
    architectura_core::run_program_with_limits(
        program,
        ctx,
        insn,
        &SemEntry::nop(route).program(program),
        limits,
    )
}

/// Begin an externally driven instruction. The cursor retains unfinished ASEM
/// work while its caller completes an opaque service; it does not itself
/// suspend the synchronous runtime driver or implement Lua coroutines.
pub fn lift_cursor<E: IrEmitter>(
    ctx: &mut LiftCtx<E>,
    insn: &LuaInsn,
    limits: &ResourceLimits,
) -> Result<architectura_core::vm::ProgramCursor<E::Value>, LiftError> {
    let program = instruction_program(insn);
    architectura_core::vm::ProgramCursor::new(
        program,
        ctx,
        insn,
        &SemEntry::nop(insn.route().as_str()).program(program),
        limits,
    )
}

fn instruction_program(insn: &LuaInsn) -> &'static architectura_core::SemProgram {
    let route = insn.route().as_str();
    generated::program_for(route)
        .or_else(|| scalar_generated::program_for(route))
        .or_else(|| loop_generated::program_for(route))
        .or_else(|| object_generated::program_for(route))
        .or_else(|| call_generated::program_for(route))
        .or_else(|| list_generated::program_for(route))
        .expect("every normalized Lua route has an ASEM program")
}
