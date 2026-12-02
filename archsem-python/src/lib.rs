//! CPython v3.11.9 baseline wordcode: handler-entry decoding and checked
//! Asem lifting. Object protocols are ordered external services, not integer
//! approximations. See the crate README for admission and binding contracts.

#![cfg(feature = "python")]
#![forbid(unsafe_code)]

use archsem_core::manifest::{
    AddressingModel, ArchManifest, Architecture, FlagModel, PrivilegeModel, StackDirection,
    StackModel,
};
use archsem_core::memory::{AddressSpaceAliasGroup, AddressSpaceDesc, MemoryAccessClass};
use archsem_core::mode::{CpuMode, DecoderModeId, ModeDesc, ModeProfile};
use archsem_core::register::{
    RegisterBank, RegisterDesc, RegisterFile, RegisterRole, SubRegMap, WriteRules,
};
use archsem_core::{
    AddrSpace, Endian, IrEmitter, LiftCtx, LiftError, ResourceLimits, SemEntry, SemanticControl,
};

mod decode;
pub use decode::{
    decode_3119, DecodeError, FrameContext, Handler, NumberOp, PreparedVectorcall, PythonInsn,
    StackSlot,
};

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated {
    include!(concat!(env!("OUT_DIR"), "/handlers_programs.rs"));
}

pub const PYTHON_ARCHITECTURE: Architecture = Architecture(8);
pub const PYTHON_3119: CpuMode = CpuMode(0);
/// Stable base of the current frame's localsplus array; identifies this
/// activation to runtime services during reentrant execution.
pub const PY_LOCALS: RegisterDesc = RegisterDesc::physical(0, 8, 64);
/// Interpreter-local stack_pointer, byte address of the first free slot. It
/// is not a promise that CPython has published frame->stacktop to Python.
pub const PY_SP: RegisterDesc = RegisterDesc::physical(1, 8, 64);
/// Code address corresponding to frame->prev_instr (the final opcode word).
pub const PY_LASTI: RegisterDesc = RegisterDesc::physical(2, 8, 64);

pub const PYTHON_MANIFEST: ArchManifest = ArchManifest {
    name: "cpython-3.11.9-baseline",
    id: PYTHON_ARCHITECTURE,
    modes: &[ModeDesc {
        id: PYTHON_3119,
        decoder_mode: DecoderModeId(0),
        profile: ModeProfile::flat(64),
    }],
    branch_delay_slots: 0,
    register_file: RegisterFile {
        banks: &[RegisterBank {
            name: "interpreter-frame",
            base_cid: 0,
            count: 3,
            widths: &[64],
            sub_register_map: SubRegMap::None,
            role: RegisterRole::Physical,
            banked_by: None,
        }],
        zero_register: None,
        link_register: None,
        stack_pointer: PY_SP,
        write_rules: WriteRules::NONE,
    },
    flag_model: FlagModel::NONE,
    addressing: AddressingModel {
        has_segments: false,
        segment_bases: [None; 6],
        has_index_scale: false,
        has_writeback: archsem_core::WritebackKind::None,
        rip_relative: false,
        max_displacement_bits: 64,
        segment_caches: None,
    },
    privilege: PrivilegeModel::NONE,
    stack_model: StackModel {
        direction: StackDirection::Up,
        alignment_bytes: 8,
        sp: PY_SP,
    },
    address_spaces: &[
        AddressSpaceDesc::fixed(
            AddrSpace::Data,
            "interpreter",
            AddressSpaceAliasGroup(0),
            8,
            Endian::Little,
            MemoryAccessClass::NormalData,
        ),
        AddressSpaceDesc::fixed(
            AddrSpace::Code,
            "wordcode",
            AddressSpaceAliasGroup(1),
            8,
            Endian::Little,
            MemoryAccessClass::NormalData,
        ),
    ],
    endianness: Endian::Little,
    extensions: &[],
    profiles: &[],
    architectural_value_kinds: &[],
    architectural_value_operations: &[],
    addressing_granularity_bits: 8,
};

/// Lift one admitted handler. Both normal (next instruction) and interpreter
/// error continuations are explicit in the resulting control.
pub fn lift<E: IrEmitter>(
    ctx: &mut LiftCtx<E>,
    insn: &PythonInsn,
) -> Result<SemanticControl<E::Value>, LiftError> {
    lift_with_limits(ctx, insn, &ResourceLimits::STANDARD)
}

/// Lift with caller-selected bounds (including CALL's argument-drop loop).
pub fn lift_with_limits<E: IrEmitter>(
    ctx: &mut LiftCtx<E>,
    insn: &PythonInsn,
    limits: &ResourceLimits,
) -> Result<SemanticControl<E::Value>, LiftError> {
    let route = insn.handler().route();
    let program = generated::program_for(route).expect("every admitted handler has an Asem route");
    archsem_core::run_program_with_limits(
        program,
        ctx,
        insn,
        &SemEntry::nop(route).program(program),
        limits,
    )
}
