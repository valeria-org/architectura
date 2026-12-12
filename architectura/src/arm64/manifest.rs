//! The AArch64 [`ArchManifest`] as a compile-time constant. The interesting
//! divergences from x86 are all declarative here: all-or-nothing flag writes,
//! **inverted carry polarity** on subtraction, a real zero register, and a link
//! register instead of a stack-based return.

use architectura_core::{
    AddrSpace, AddressSpaceAliasGroup, AddressSpaceDesc, AddressingModel, ArchManifest,
    Architecture, ArchitectureProfileDesc, ArchitectureProfileId, CarryPolarity, CpuMode,
    DecodeFeature, DecoderModeId, Endian, ExceptionModel, Extension, Flag, FlagDesc, FlagModel,
    FlagWritePolicy, MemoryAccessClass, ModeDesc, ModeProfile, PrivilegeLevel, PrivilegeModel,
    RegisterBank, RegisterFile, RegisterRole, SegSemantics, StackDirection, StackModel, SubRegMap,
    WriteRules, WritebackKind,
};

use crate::arm64::regmap;

/// The single AArch64 execution mode (per exception level; the EL distinction
/// lives in the privilege model, not in decode or semantics).
pub const A64: CpuMode = CpuMode::new(0);

const MODES: &[ModeDesc] = &[ModeDesc {
    id: A64,
    decoder_mode: DecoderModeId(0),
    profile: ModeProfile {
        addr_bits: 64,
        default_operand_bits: 64,
        stack_width: 64,
        pc_read_bias: 0,
        segmentation: SegSemantics::None,
        endianness: Endian::Little,
    },
}];

const BANKS: &[RegisterBank] = &[
    RegisterBank {
        name: "gpr",
        base_cid: 0,
        // X0..X30 plus the dedicated SP slot. XZR is the next cid and must
        // remain outside this bank because it is a non-storage sentinel.
        count: 32,
        widths: &[32, 64],
        sub_register_map: SubRegMap::ArmLowHalf,
        role: RegisterRole::Physical,
        banked_by: None,
    },
    RegisterBank {
        name: "vec",
        base_cid: regmap::VEC_BASE,
        count: 32,
        widths: &[8, 16, 32, 64, 128, 2048],
        sub_register_map: SubRegMap::VectorNested,
        role: RegisterRole::Physical,
        banked_by: None,
    },
    RegisterBank {
        name: "nzcv",
        base_cid: regmap::N,
        count: 4,
        widths: &[1],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::Flag,
        banked_by: None,
    },
    RegisterBank {
        name: "fpstate",
        base_cid: regmap::FP_STATE_BASE,
        count: 2,
        widths: &[32],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "predicate",
        base_cid: regmap::PRED_BASE,
        count: 16,
        widths: &[256],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::Physical,
        banked_by: None,
    },
    RegisterBank {
        name: "ffr",
        base_cid: regmap::FFR,
        count: 1,
        widths: &[256],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "za_rows",
        base_cid: regmap::ZA_BASE,
        count: 256,
        widths: &[2048],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "zt0",
        base_cid: regmap::ZT0,
        count: 1,
        widths: &[512],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "sme_mode",
        base_cid: regmap::STREAMING,
        count: 2,
        widths: &[1],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "pacm",
        base_cid: regmap::PACM,
        count: 1,
        widths: &[1],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "fpmode",
        base_cid: regmap::FPMR,
        count: 1,
        widths: &[64],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "par_el1",
        base_cid: regmap::PAR_EL1,
        count: 1,
        widths: &[64],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "virtual_serror",
        base_cid: regmap::HCR_EL2,
        count: 3,
        widths: &[64],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "amx_x",
        base_cid: regmap::AMX_X_BASE,
        count: 8,
        widths: &[512],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "amx_y",
        base_cid: regmap::AMX_Y_BASE,
        count: 8,
        widths: &[512],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "amx_z",
        base_cid: regmap::AMX_Z_BASE,
        count: 64,
        widths: &[512],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "amx_enabled",
        base_cid: regmap::AMX_ENABLED,
        count: 1,
        widths: &[1],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "tindex",
        base_cid: regmap::TINDEX,
        count: 1,
        widths: &[7],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "saved_tindex",
        base_cid: regmap::SAVED_TINDEX,
        count: 1,
        widths: &[7],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "tenter_return",
        base_cid: regmap::TENTER_RETURN,
        count: 1,
        widths: &[64],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "rgsr_seed",
        base_cid: regmap::RGSR_SEED,
        count: 1,
        widths: &[16],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "rgsr_tag",
        base_cid: regmap::RGSR_TAG,
        count: 1,
        widths: &[4],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "gxf_current_g",
        base_cid: regmap::GXF_CURRENT_G,
        count: 1,
        widths: &[1],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "gxf_pstate",
        base_cid: regmap::GXF_PSTATE,
        count: 1,
        widths: &[64],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "gxf_banks",
        base_cid: regmap::GXF_BANK_BASE,
        count: (2 * regmap::GXF_BANK_SIZE) as u16,
        widths: &[64],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "gxf_stack",
        base_cid: regmap::GXF_STACK_BASE,
        count: 5,
        widths: &[64],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "apple_apflg_enabled",
        base_cid: regmap::REG_APPLE_APFLG_ENABLED.id.cid,
        count: 1,
        widths: &[1],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "apple_apflg_flags",
        base_cid: regmap::REG_APPLE_APFLG_FLAGS.id.cid,
        count: 1,
        widths: &[2],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "apple_aspsr",
        base_cid: super::apple::apflg::REG_ASPSR_EL1.id.cid,
        count: 2,
        widths: &[64],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "apple_prsv_enabled",
        base_cid: super::apple::prsv::REG_APPLE_PRSV_ENABLED.id.cid,
        count: 1,
        widths: &[1],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "apple_afp_enabled",
        base_cid: super::apple::afpcr::REG_APPLE_AFP_ENABLED.id.cid,
        count: 1,
        widths: &[1],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "apple_afpcr_el0",
        base_cid: super::apple::afpcr::REG_AFPCR_EL0.id.cid,
        count: 1,
        widths: &[2],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "rcw_masks",
        base_cid: regmap::REG_RCWMASK_EL1.id.cid,
        count: 2,
        widths: &[128],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
];

const FLAGS: &[FlagDesc] = &[
    FlagDesc::new(Flag::Sign, regmap::flag(regmap::N)),
    FlagDesc::new(Flag::Zero, regmap::flag(regmap::Z)),
    FlagDesc::new(Flag::Carry, regmap::flag(regmap::C)),
    FlagDesc::new(Flag::Overflow, regmap::flag(regmap::V)),
];

const RINGS: &[PrivilegeLevel] = &[
    PrivilegeLevel {
        name: "EL0",
        level: 0,
    },
    PrivilegeLevel {
        name: "EL1",
        level: 1,
    },
    PrivilegeLevel {
        name: "EL2",
        level: 2,
    },
    PrivilegeLevel {
        name: "EL3",
        level: 3,
    },
];

/// Decoder capability for CFINV, RMIF, SETF8 and SETF16.
pub const ARM64_FEATURE_FLAGM: DecodeFeature = DecodeFeature(3);
/// Decoder capability for AXFLAG and XAFLAG. Also enables FlagM instructions.
pub const ARM64_FEATURE_FLAGM2: DecodeFeature = DecodeFeature(4);
/// Decoder capability for extended hints outside the legacy HINT space.
pub const ARM64_FEATURE_HINTE: DecodeFeature = DecodeFeature(5);
/// Decoder capability for pointer authentication with a second modifier.
pub const ARM64_FEATURE_PAUTH_LR: DecodeFeature = DecodeFeature(6);
/// Decoder capability for 64-byte load-acquire and store-release transfers.
pub const ARM64_FEATURE_LSC64B: DecodeFeature = DecodeFeature(7);
/// Decoder capability for conditional faults based on integer comparisons or NZCV.
pub const ARM64_FEATURE_CFLT: DecodeFeature = DecodeFeature(8);
/// Decoder capability for SVE octaword acquire/release transfers.
pub const ARM64_FEATURE_SVE_LRCPC: DecodeFeature = DecodeFeature(9);
/// Decoder capability for the explicit DSB nXS encodings.
pub const ARM64_FEATURE_XS: DecodeFeature = DecodeFeature(10);
/// No-offset load-acquire RCpc instructions.
pub const ARM64_FEATURE_LRCPC: DecodeFeature = DecodeFeature(17);
/// Integer unscaled RCpc transfers, including the no-offset forms.
pub const ARM64_FEATURE_LRCPC2: DecodeFeature = DecodeFeature(18);
/// RCpc writeback, pair and SIMD transfers, including the earlier levels.
pub const ARM64_FEATURE_LRCPC3: DecodeFeature = DecodeFeature(19);
/// Acquire and release register pairs introduced independently by FEAT_LSCP.
pub const ARM64_FEATURE_LSCP: DecodeFeature = DecodeFeature(20);
/// Scalar and SVE checked pointer arithmetic instructions from FEAT_CPA.
pub const ARM64_FEATURE_CPA: DecodeFeature = DecodeFeature(21);
/// Intent-to-read semantics for the specified immediate-form PRFM hint.
pub const ARM64_FEATURE_PCDPHINT: DecodeFeature = DecodeFeature(22);
/// Apple's destructive two-lane 53-bit integer multipliers.
pub const ARM64_FEATURE_APPLE_MUL53: DecodeFeature = DecodeFeature(23);
/// Apple's private page compression and decompression forms.
pub const ARM64_FEATURE_APPLE_WKDM: DecodeFeature = DecodeFeature(24);
/// Apple's private in-place address-translation form.
pub const ARM64_FEATURE_APPLE_AT_AS1ELX: DecodeFeature = DecodeFeature(25);
/// Apple's private SDSB selector forms.
pub const ARM64_FEATURE_APPLE_SDSB: DecodeFeature = DecodeFeature(26);
/// Guarded Control Stack effects of ordinary branches with link and returns.
pub const ARM64_FEATURE_GCS: DecodeFeature = DecodeFeature(27);
/// Apple's documented DC INCPA4K X8 cache-maintenance word.
pub const ARM64_FEATURE_APPLE_DC_INCPA4K: DecodeFeature = DecodeFeature(28);
/// Apple AIDR_EL1.APFLG capability. Effective ACTLR.EnAPFLG is guest state.
pub const ARM64_FEATURE_APPLE_APFLG: DecodeFeature = DecodeFeature(29);
/// FEAT_RPRFM activates range prefetch encodings that otherwise decode as no-ops.
pub const ARM64_FEATURE_RPRFM: DecodeFeature = DecodeFeature(30);
/// Apple AIDR_EL1.PSRV capability. Effective ACTLR_EL1.EnPRSV is guest state.
pub const ARM64_FEATURE_APPLE_PRSV: DecodeFeature = DecodeFeature(31);
/// Apple AIDR_EL1.AFP capability for AFPCR access. EnAFP is guest state.
pub const ARM64_FEATURE_APPLE_AFP: DecodeFeature = DecodeFeature(32);
/// Select the bounded Apple AFP FMUL.S model on an Apple AFP-capable profile.
pub const ARM64_FEATURE_APPLE_AFP_FMUL: DecodeFeature = DecodeFeature(33);
/// Select the bounded Apple AFP scalar min/max model.
pub const ARM64_FEATURE_APPLE_AFP_MINMAX: DecodeFeature = DecodeFeature(34);

/// Decode features that change the semantics of existing encodings under
/// guarded-stack or Apple vendor guest state. A default feature set (the
/// `Lifter` builder or a C lifter without an extension list) leaves them
/// disabled; name them explicitly to opt in.
pub const ARM64_OPT_IN_FEATURES: &[DecodeFeature] = &[
    ARM64_FEATURE_GCS,
    ARM64_FEATURE_APPLE_APFLG,
    ARM64_FEATURE_APPLE_PRSV,
    ARM64_FEATURE_APPLE_AFP,
    ARM64_FEATURE_APPLE_AFP_FMUL,
    ARM64_FEATURE_APPLE_AFP_MINMAX,
];

const EXTENSIONS: &[Extension] = &[
    Extension::new("neon"),
    Extension::new("fp"),
    Extension::new("lse"),
    Extension::new("flagm"),
    Extension::new("flagm2"),
    Extension::new("hinte"),
    Extension::new("pauth_lr"),
    Extension::new("lsc64b"),
    Extension::new("cflt"),
    Extension::new("sve_lrcpc"),
    Extension::new("xs"),
    Extension::new("tlbios"),
    Extension::new("tlbirange"),
    Extension::new("tlbiw"),
    Extension::new("tlbid"),
    Extension::new("d128"),
    Extension::new("rme"),
    Extension::new("lrcpc"),
    Extension::new("lrcpc2"),
    Extension::new("lrcpc3"),
    Extension::new("lscp"),
    Extension::new("cpa"),
    Extension::new("pcdphint"),
    Extension::new("apple_mul53"),
    Extension::new("apple_wkdm"),
    Extension::new("apple_at_as1elx"),
    Extension::new("apple_sdsb"),
    Extension::new("gcs"),
    Extension::new("apple_dc_incpa4k"),
    Extension::new("apple_apflg"),
    Extension::new("rprfm"),
    Extension::new("apple_prsv"),
    Extension::new("apple_afp"),
    Extension::new("apple_afp_fmul"),
    Extension::new("apple_afp_minmax"),
];

pub const ARM64_PROFILE_BASE: ArchitectureProfileId = ArchitectureProfileId::new(0);
pub const ARM64_PROFILE_FIXED_WIDTH_SIMD: ArchitectureProfileId = ArchitectureProfileId::new(1);
pub const ARM64_PROFILE_LSE: ArchitectureProfileId = ArchitectureProfileId::new(2);
pub const ARM64_PROFILE_CRYPTO: ArchitectureProfileId = ArchitectureProfileId::new(3);
pub const ARM64_PROFILE_FP16: ArchitectureProfileId = ArchitectureProfileId::new(4);
pub const ARM64_PROFILE_BF16: ArchitectureProfileId = ArchitectureProfileId::new(5);
pub const ARM64_PROFILE_DOT_PRODUCT: ArchitectureProfileId = ArchitectureProfileId::new(6);
pub const ARM64_PROFILE_COMPLEX: ArchitectureProfileId = ArchitectureProfileId::new(7);
pub const ARM64_PROFILE_SVE: ArchitectureProfileId = ArchitectureProfileId::new(8);
pub const ARM64_PROFILE_SME: ArchitectureProfileId = ArchitectureProfileId::new(9);
pub const ARM64_PROFILE_FP8: ArchitectureProfileId = ArchitectureProfileId::new(10);
pub const ARM64_PROFILE_UNKNOWN_EXTENSION: ArchitectureProfileId = ArchitectureProfileId::new(11);
pub const ARM64_PROFILE_OTHER_EXTENSION: ArchitectureProfileId = ArchitectureProfileId::new(12);

/// Stable semantic-catalog selectors exported by the AArch64 architecture
/// crate. Decoder feature tags and operand shape jointly determine exact form
/// membership, so these descriptors intentionally do not act as decode flags.
pub const ARM64_ARCHITECTURE_PROFILES: &[ArchitectureProfileDesc] = &[
    ArchitectureProfileDesc::new(
        ARM64_PROFILE_BASE,
        "aarch64.base",
        "AArch64 base integer, control, and ordinary memory forms.",
    ),
    ArchitectureProfileDesc::new(
        ARM64_PROFILE_FIXED_WIDTH_SIMD,
        "aarch64.fixed-width-simd",
        "Fixed-width Advanced SIMD and scalar floating-point forms.",
    ),
    ArchitectureProfileDesc::new(
        ARM64_PROFILE_LSE,
        "aarch64.lse",
        "Large System Extensions atomic and ordered-memory forms.",
    ),
    ArchitectureProfileDesc::new(
        ARM64_PROFILE_CRYPTO,
        "aarch64.crypto",
        "AES, SHA, SM3, SM4, polynomial, and related fixed or scalable cryptographic forms.",
    ),
    ArchitectureProfileDesc::new(
        ARM64_PROFILE_FP16,
        "aarch64.fp16",
        "Half-precision scalar, vector, and matrix arithmetic forms.",
    ),
    ArchitectureProfileDesc::new(
        ARM64_PROFILE_BF16,
        "aarch64.bf16",
        "BFloat16 arithmetic, conversion, and atomic forms.",
    ),
    ArchitectureProfileDesc::new(
        ARM64_PROFILE_DOT_PRODUCT,
        "aarch64.dot-product",
        "Fixed-width integer and floating-point dot-product forms.",
    ),
    ArchitectureProfileDesc::new(
        ARM64_PROFILE_COMPLEX,
        "aarch64.complex",
        "Fixed-width complex floating-point arithmetic forms.",
    ),
    ArchitectureProfileDesc::new(
        ARM64_PROFILE_SVE,
        "aarch64.sve",
        "SVE, SVE2, and versioned scalable-vector extension forms.",
    ),
    ArchitectureProfileDesc::new(
        ARM64_PROFILE_SME,
        "aarch64.sme",
        "SME, SME2, ZA, and ZT0 scalable-matrix forms.",
    ),
    ArchitectureProfileDesc::new(
        ARM64_PROFILE_FP8,
        "aarch64.fp8",
        "FP8 arithmetic, conversion, and matrix forms.",
    ),
    ArchitectureProfileDesc::new(
        ARM64_PROFILE_UNKNOWN_EXTENSION,
        "aarch64.unknown-extension",
        "Decoder extensions awaiting an explicit architecture-profile classification.",
    ),
    ArchitectureProfileDesc::new(
        ARM64_PROFILE_OTHER_EXTENSION,
        "aarch64.other-extension",
        "Known optional scalar, memory, system, and vendor extensions outside the named profiles.",
    ),
];

const MAIN_MEMORY: AddressSpaceAliasGroup = AddressSpaceAliasGroup(0);
const IO_NAMESPACE: AddressSpaceAliasGroup = AddressSpaceAliasGroup(1);

/// AArch64 instruction and data views are coherent aliases in the architectural
/// memory model. Endianness is mode/system-state derived rather than fixed by
/// the address-space declaration.
const ADDRESS_SPACES: &[AddressSpaceDesc] = &[
    AddressSpaceDesc::mode_derived(
        AddrSpace::Data,
        "data",
        MAIN_MEMORY,
        8,
        MemoryAccessClass::NormalData,
    ),
    AddressSpaceDesc::mode_derived(
        AddrSpace::Code,
        "code",
        MAIN_MEMORY,
        8,
        MemoryAccessClass::InstructionFetch,
    ),
    AddressSpaceDesc::mode_derived(
        AddrSpace::Io,
        "io",
        IO_NAMESPACE,
        8,
        MemoryAccessClass::PortIo,
    ),
];

/// The AArch64 manifest.
pub const ARM64_MANIFEST: ArchManifest = ArchManifest {
    name: "aarch64",
    id: Architecture::ARM64,
    modes: MODES,
    branch_delay_slots: 0,
    register_file: RegisterFile {
        banks: BANKS,
        zero_register: regmap::ZERO_REGISTER,
        link_register: Some(regmap::REG_LR),
        stack_pointer: regmap::REG_SP,
        // W writes clear the upper half of X. A bare B/H/S/D destination
        // and a Q=0 vector result clear the inactive bits of the fixed Q register.
        write_rules: WriteRules {
            gpr_zero_extend_to: Some(64),
            vec_zero_extend_to: Some(128),
        },
    },
    flag_model: FlagModel {
        flags: FLAGS,
        write_policy: FlagWritePolicy::AllOrNothing,
        // A64 subtraction clears C on borrow.
        carry_polarity: CarryPolarity::BorrowClear,
        vendor_profiles: None,
    },
    addressing: AddressingModel {
        has_segments: false,
        segment_bases: [None; 6],
        has_index_scale: false,
        has_writeback: WritebackKind::Both,
        rip_relative: false,
        max_displacement_bits: 9,
        segment_caches: None,
    },
    privilege: PrivilegeModel {
        rings: RINGS,
        faults: &[],
        exception_entry: ExceptionModel::SyndromeVector,
    },
    stack_model: StackModel {
        direction: StackDirection::Down,
        alignment_bytes: 16,
        sp: regmap::REG_SP,
    },
    address_spaces: ADDRESS_SPACES,
    endianness: Endian::Little,
    extensions: EXTENSIONS,
    profiles: ARM64_ARCHITECTURE_PROFILES,
    architectural_value_kinds: &[],
    architectural_value_operations: &[],
    addressing_granularity_bits: 8,
};

/// The semantic profile of the given mode, if declared.
pub fn profile_of(mode: CpuMode) -> Option<ModeProfile> {
    ARM64_MANIFEST
        .modes
        .iter()
        .find(|m| m.id == mode)
        .map(|m| m.profile)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{
        register_view, BasicBlock, BlockId, Function, Node, RegisterDceConfig, RegisterSsa,
        RtlEmitter, Terminator, WriteKind,
    };
    use architectura_core::{AddressSpaceEndianPolicy, ControlEffect, IrEmitter, RegisterDesc};

    fn rtl_fragment(build: impl FnOnce(&mut RtlEmitter)) -> crate::ir::Fragment {
        let mut emitter = RtlEmitter::new();
        build(&mut emitter);
        emitter.finish_legacy(ControlEffect::FallThrough)
    }

    fn complete_single_block(fragments: Vec<crate::ir::Fragment>) -> Function {
        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block.fragments = fragments;
        block.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function.mark_complete().unwrap();
        function
    }

    fn write_const(reg: RegisterDesc, value: u64) -> crate::ir::Fragment {
        rtl_fragment(|emitter| {
            let value = emitter.imm(value, reg.bits);
            emitter.write_reg(reg, value);
        })
    }

    fn copy_register(source: RegisterDesc, destination: RegisterDesc) -> crate::ir::Fragment {
        rtl_fragment(|emitter| {
            let value = emitter.reg(source);
            emitter.write_reg(destination, value);
        })
    }

    #[test]
    fn manifest_spaces_are_valid_mode_derived_and_von_neumann() {
        ARM64_MANIFEST.validate_address_spaces().unwrap();
        ARM64_MANIFEST
            .validate_architecture_profiles(&architectura_core::ResourceLimits::STANDARD)
            .unwrap();
        let data = ARM64_MANIFEST
            .resolve_address_space(AddrSpace::Data)
            .unwrap();
        let code = ARM64_MANIFEST
            .resolve_address_space(AddrSpace::Code)
            .unwrap();
        assert_eq!(data.alias_group, code.alias_group);
        assert!(matches!(
            data.endian_policy,
            AddressSpaceEndianPolicy::ModeDerived
        ));
        assert_eq!(
            data.resolved_endian(Endian::Little),
            architectura_core::MemoryEndian::Little
        );
        assert_eq!(
            data.resolved_endian(Endian::Big),
            architectura_core::MemoryEndian::Big
        );
        assert!(ARM64_MANIFEST
            .resolve_address_space(AddrSpace::Vendor(99))
            .is_none());
        assert_eq!(
            ARM64_MANIFEST
                .architecture_profile_named("aarch64.sve")
                .map(|profile| profile.id),
            Some(ARM64_PROFILE_SVE)
        );
    }

    #[test]
    fn wsp_and_sp_share_a_parent_but_the_zero_register_is_not_banked() {
        let wsp = regmap::gpr(regmap::SP, 32);
        let sp = regmap::REG_SP;
        let wzr = regmap::gpr(regmap::XZR, 32);
        let xzr = regmap::gpr(regmap::XZR, 64);

        let wsp_view = register_view(wsp, &ARM64_MANIFEST.register_file);
        let sp_view = register_view(sp, &ARM64_MANIFEST.register_file);
        assert_eq!(wsp_view.parent, sp_view.parent);
        assert_eq!(wsp_view.parent.bits, 64);
        assert_eq!(wsp_view.write, WriteKind::ZeroExtend);
        assert_eq!(sp_view.write, WriteKind::Replace);

        let wzr_view = register_view(wzr, &ARM64_MANIFEST.register_file);
        let xzr_view = register_view(xzr, &ARM64_MANIFEST.register_file);
        assert_eq!(wzr_view.write, WriteKind::Exact);
        assert_eq!(xzr_view.write, WriteKind::Exact);
        assert_ne!(wzr_view.parent, xzr_view.parent);
    }

    #[test]
    fn register_ssa_connects_a_wsp_write_to_an_sp_read() {
        let wsp = regmap::gpr(regmap::SP, 32);
        let sp = regmap::REG_SP;
        let x0 = regmap::gpr(0, 64);
        let function = complete_single_block(vec![write_const(wsp, 1), copy_register(sp, x0)]);

        let ssa = RegisterSsa::build(&function, &ARM64_MANIFEST).unwrap();
        let sp_write = ssa
            .writes
            .values()
            .find(|write| write.reg.id.cid == regmap::SP)
            .unwrap();
        assert_eq!(sp_write.reg.bits, 64);
        assert!(ssa.reads.values().any(|read| *read == sp_write.output));
    }

    #[test]
    fn register_dce_keeps_a_wsp_write_read_through_sp() {
        let wsp = regmap::gpr(regmap::SP, 32);
        let sp = regmap::REG_SP;
        let x0 = regmap::gpr(0, 64);
        let mut function = complete_single_block(vec![
            write_const(wsp, 1),
            copy_register(sp, x0),
            write_const(wsp, 2),
        ]);

        let stats = function
            .eliminate_dead_register_writes(&ARM64_MANIFEST, &RegisterDceConfig::default())
            .unwrap();

        assert_eq!(stats.register_writes_eliminated, 0);
        assert!(function.block(BlockId(0)).unwrap().fragments[0]
            .nodes
            .iter()
            .any(|node| matches!(node, Node::WriteReg { reg, .. } if *reg == wsp)));
    }

    #[test]
    fn register_sccp_propagates_a_wsp_constant_into_an_sp_read() {
        let wsp = regmap::gpr(regmap::SP, 32);
        let sp = regmap::REG_SP;
        let x0 = regmap::gpr(0, 64);
        let mut function = complete_single_block(vec![write_const(wsp, 1), copy_register(sp, x0)]);

        let stats = function
            .propagate_register_constants(&ARM64_MANIFEST)
            .unwrap();

        assert_eq!(stats.register_reads_replaced, 1);
        let copy = &function.block(BlockId(0)).unwrap().fragments[1];
        assert!(!copy
            .nodes
            .iter()
            .any(|node| matches!(node, Node::ReadReg { .. })));
        assert!(copy
            .nodes
            .iter()
            .any(|node| matches!(node, Node::Const { value: 1, .. })));
    }
}
