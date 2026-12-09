//! The x86-64 [`ArchManifest`] as a compile-time constant.

use architectura_core::{
    AddrSpace, AddressSpaceAliasGroup, AddressSpaceDesc, AddressingModel, ArchManifest,
    Architecture, ArchitectureProfileDesc, ArchitectureProfileId, CarryPolarity, CpuMode,
    DecodeFeature, DecoderModeId, Endian, ExceptionModel, Extension, FaultClass, FaultKind,
    FaultTrigger, Flag, FlagDesc, FlagModel, FlagWritePolicy, MemoryAccessClass, ModeDesc,
    ModeProfile, PrivilegeLevel, PrivilegeModel, RegisterBank, RegisterFile, RegisterRole,
    SegSemantics, SegmentCacheLayout, StackDirection, StackModel, SubRegMap, WriteRules,
    WritebackKind,
};
use architectura_core::{ExtentCond as C, ExtentExpr as X, OpaqueAccessExtent, SegmentAccess};

use crate::x86::regmap;

// ── CPU modes (one shared semantic table across all of them) ──
pub const REAL16: CpuMode = CpuMode::new(0);
pub const PROT32: CpuMode = CpuMode::new(3);
pub const LONG64: CpuMode = CpuMode::new(5);
pub(crate) const X86_FEATURE_BMI2: DecodeFeature = DecodeFeature(3);
pub(crate) const X86_FEATURE_APX_F: DecodeFeature = DecodeFeature(5);
pub(crate) const X86_FEATURE_APX_NCI_NDD_NF: DecodeFeature = DecodeFeature(6);
pub(crate) const X86_FEATURE_ADX: DecodeFeature = DecodeFeature(7);
pub(crate) const X86_FEATURE_POPCNT: DecodeFeature = DecodeFeature(8);
pub(crate) const X86_FEATURE_BMI1: DecodeFeature = DecodeFeature(9);
pub(crate) const X86_FEATURE_LZCNT: DecodeFeature = DecodeFeature(10);
pub(crate) const X86_FEATURE_MOVBE: DecodeFeature = DecodeFeature(11);
pub(crate) const X86_FEATURE_MOVRS: DecodeFeature = DecodeFeature(12);
pub(crate) const X86_FEATURE_MOVDIRI: DecodeFeature = DecodeFeature(13);
pub(crate) const X86_FEATURE_MOVDIR64B: DecodeFeature = DecodeFeature(14);
pub(crate) const X86_FEATURE_ENQCMD: DecodeFeature = DecodeFeature(15);
pub(crate) const X86_FEATURE_RAO_INT: DecodeFeature = DecodeFeature(16);
pub(crate) const X86_FEATURE_MSR_IMM: DecodeFeature = DecodeFeature(17);
pub(crate) const X86_FEATURE_USER_MSR: DecodeFeature = DecodeFeature(18);
pub(crate) const X86_FEATURE_VMX: DecodeFeature = DecodeFeature(19);
pub(crate) const X86_FEATURE_INVPCID: DecodeFeature = DecodeFeature(20);
pub(crate) const X86_FEATURE_CET_SS: DecodeFeature = DecodeFeature(21);
pub(crate) const X86_FEATURE_AMX_TILE: DecodeFeature = DecodeFeature(22);
pub(crate) const X86_FEATURE_AMX_MOVRS: DecodeFeature = DecodeFeature(23);
pub(crate) const X86_FEATURE_AVX512F: DecodeFeature = DecodeFeature(24);
pub(crate) const X86_FEATURE_AVX512DQ: DecodeFeature = DecodeFeature(25);
pub(crate) const X86_FEATURE_AVX512BW: DecodeFeature = DecodeFeature(26);
pub(crate) const X86_FEATURE_AVX10_1: DecodeFeature = DecodeFeature(27);
pub(crate) const X86_FEATURE_CMPCCXADD: DecodeFeature = DecodeFeature(28);

const MODES: &[ModeDesc] = &[
    ModeDesc {
        id: LONG64,
        decoder_mode: DecoderModeId(64),
        profile: ModeProfile {
            addr_bits: 64,
            default_operand_bits: 32,
            stack_width: 64,
            pc_read_bias: 0,
            segmentation: SegSemantics::None,
            endianness: Endian::Little,
        },
    },
    ModeDesc {
        id: PROT32,
        decoder_mode: DecoderModeId(32),
        profile: ModeProfile {
            addr_bits: 32,
            default_operand_bits: 32,
            stack_width: 32,
            pc_read_bias: 0,
            segmentation: SegSemantics::Descriptor,
            endianness: Endian::Little,
        },
    },
    ModeDesc {
        id: REAL16,
        decoder_mode: DecoderModeId(16),
        profile: ModeProfile {
            addr_bits: 16,
            default_operand_bits: 16,
            stack_width: 16,
            pc_read_bias: 0,
            segmentation: SegSemantics::RealMode,
            endianness: Endian::Little,
        },
    },
];

const BANKS: &[RegisterBank] = &[
    RegisterBank {
        name: "gpr",
        base_cid: 0,
        count: regmap::GPR_COUNT,
        widths: &[8, 16, 32, 64],
        sub_register_map: SubRegMap::X86Nested,
        role: RegisterRole::Physical,
        banked_by: None,
    },
    RegisterBank {
        name: "vec",
        base_cid: regmap::VEC_BASE,
        count: 32,
        widths: &[128, 256, 512],
        sub_register_map: SubRegMap::VectorNested,
        role: RegisterRole::Physical,
        banked_by: None,
    },
    RegisterBank {
        name: "flags",
        base_cid: 1,
        count: 7,
        widths: &[1],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::Flag,
        banked_by: None,
    },
    // TOP is FSW's 3-bit field. The native providers (EMMS, the MMX forms,
    // FXSAVE/FXRSTOR, checked x87) access it at 3 bits, the authored x87
    // programs at 8. Declaring both widths makes the 3-bit access a low slice
    // of the one byte instead of an independent, never-synchronized variable.
    RegisterBank {
        name: "x87-top",
        base_cid: regmap::X87_TOP,
        count: 1,
        widths: &[3, 8],
        sub_register_map: SubRegMap::VectorNested,
        role: RegisterRole::Physical,
        banked_by: None,
    },
    RegisterBank {
        name: "mxcsr",
        base_cid: regmap::MXCSR,
        count: 1,
        widths: &[32],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "mxcsr-mask",
        base_cid: regmap::MXCSR_MASK,
        count: 1,
        widths: &[32],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "fpu-pointers",
        base_cid: regmap::FPU_IP,
        count: 2,
        widths: &[64],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "fpu-opcode",
        base_cid: regmap::FPU_OP,
        count: 1,
        widths: &[16],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "fpu-selectors",
        base_cid: regmap::FPU_CS,
        count: 2,
        widths: &[16],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "fpu-pointer-bits",
        base_cid: regmap::FPU_POINTER_BITS,
        count: 1,
        widths: &[8],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "fpu-restore-sse",
        base_cid: regmap::FPU_RESTORE_SSE,
        count: 1,
        widths: &[1],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "rflags-control",
        base_cid: regmap::RFLAGS_CONTROL,
        count: 1,
        widths: &[64],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "nmi-blocked",
        base_cid: regmap::NMI_BLOCKED,
        count: 1,
        widths: &[1],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "fpu-pointer-known-bits",
        base_cid: regmap::FPU_POINTER_KNOWN_BITS,
        count: 1,
        widths: &[8],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "control",
        base_cid: regmap::CR_BASE,
        count: 16,
        widths: &[32, 64],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "pkru",
        base_cid: regmap::PKRU,
        count: 1,
        widths: &[32],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "debug",
        base_cid: regmap::DR_BASE,
        count: 16,
        widths: &[32, 64],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "segments",
        base_cid: regmap::SEG_BASE,
        count: 6,
        widths: &[16],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "mpx-bounds",
        base_cid: regmap::BND_BASE,
        count: 4,
        widths: &[128],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "mpx-status",
        base_cid: regmap::BNDSTATUS,
        count: 1,
        widths: &[64],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "mpx-control",
        base_cid: regmap::MPX_ENABLED,
        count: 2,
        widths: &[1],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "mpx-configuration",
        base_cid: regmap::BNDCFGU,
        count: 2,
        widths: &[64],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "mpx-user-address-width-adjustment",
        base_cid: regmap::MPX_MAWAU,
        count: 1,
        widths: &[5],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "mpx-xcr0-enabled",
        base_cid: regmap::MPX_XCR0_ENABLED,
        count: 1,
        widths: &[1],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "segment-bases",
        base_cid: regmap::FS_BASE,
        count: 3,
        widths: &[64],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "shadow-stack-pointer",
        base_cid: regmap::SSP,
        count: 1,
        widths: &[64],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "shadow-stack-enabled",
        base_cid: regmap::SHSTK_ENABLED,
        count: 1,
        widths: &[1],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "cet-control",
        base_cid: regmap::IA32_U_CET,
        count: 2,
        widths: &[64],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "privilege-shadow-stack-pointers",
        base_cid: regmap::IA32_PL0_SSP,
        count: 4,
        widths: &[64],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "maximum-linear-address-bits",
        base_cid: regmap::MAX_LINEAR_ADDRESS_BITS,
        count: 1,
        widths: &[8],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "interrupt-shadow-stack-pointer-table",
        base_cid: regmap::IA32_INTERRUPT_SSP_TABLE_ADDR,
        count: 1,
        widths: &[64],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "fred-configuration",
        base_cid: regmap::IA32_FRED_CONFIG,
        count: 2,
        widths: &[64],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "fred-stack-pointers",
        base_cid: regmap::IA32_FRED_RSP0,
        count: 4,
        widths: &[64],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "fred-shadow-stack-pointers",
        base_cid: regmap::IA32_FRED_SSP1,
        count: 3,
        widths: &[64],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "interrupt-block-and-single-step",
        base_cid: regmap::STI_BLOCKED,
        count: 2,
        widths: &[1],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "extended-state-controls",
        base_cid: regmap::XCR0,
        count: 3,
        widths: &[64],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "tile-configuration",
        base_cid: regmap::TILECFG,
        count: 1,
        widths: &[512],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "segment-cache-bases",
        base_cid: regmap::SEG_CACHE_BASE,
        count: 4,
        widths: &[32],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "segment-cache-limits",
        base_cid: regmap::SEG_LIMIT_BASE,
        count: 6,
        widths: &[32],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "segment-cache-attributes",
        base_cid: regmap::SEG_ATTR_BASE,
        count: 6,
        widths: &[32],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "gdtr-idtr",
        base_cid: regmap::GDTR_BASE,
        count: 4,
        widths: &[16, 64],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "ldtr-tr-caches",
        base_cid: regmap::LDTR_BASE,
        count: 6,
        widths: &[32, 64],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "a20m-efer-lma",
        base_cid: regmap::A20M,
        count: 2,
        widths: &[1],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "padlock-ace",
        base_cid: regmap::ACE_CONTROL,
        count: 17,
        widths: &[128],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "cyrix-smhr",
        base_cid: regmap::CYRIX_SMHR,
        count: 1,
        widths: &[32],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
    RegisterBank {
        name: "user-interrupt-flag",
        base_cid: regmap::UIF,
        count: 1,
        widths: &[1],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::System,
        banked_by: None,
    },
];

const FLAGS: &[FlagDesc] = &[
    FlagDesc::new(Flag::Carry, regmap::flag(regmap::CF)),
    FlagDesc::new(Flag::Parity, regmap::flag(regmap::PF)),
    FlagDesc::new(Flag::AuxCarry, regmap::flag(regmap::AF)),
    FlagDesc::new(Flag::Zero, regmap::flag(regmap::ZF)),
    FlagDesc::new(Flag::Sign, regmap::flag(regmap::SF)),
    FlagDesc::new(Flag::Overflow, regmap::flag(regmap::OF)),
];

const RINGS: &[PrivilegeLevel] = &[
    PrivilegeLevel {
        name: "ring0",
        level: 0,
    },
    PrivilegeLevel {
        name: "ring1",
        level: 1,
    },
    PrivilegeLevel {
        name: "ring2",
        level: 2,
    },
    PrivilegeLevel {
        name: "ring3",
        level: 3,
    },
];

const EXTENSIONS: &[Extension] = &[
    Extension::new("sse2"),
    Extension::new("avx"),
    Extension::new("avx2"),
    Extension::new("bmi2"),
    Extension::new("aesni"),
    Extension::new("apx_f"),
    Extension::new("apx_nci_ndd_nf"),
    Extension::new("adx"),
    Extension::new("popcnt"),
    Extension::new("bmi1"),
    Extension::new("lzcnt"),
    Extension::new("movbe"),
    Extension::new("movrs"),
    Extension::new("movdiri"),
    Extension::new("movdir64b"),
    Extension::new("enqcmd"),
    Extension::new("rao_int"),
    Extension::new("msr_imm"),
    Extension::new("user_msr"),
    Extension::new("vmx"),
    Extension::new("invpcid"),
    Extension::new("cet_ss"),
    Extension::new("amx_tile"),
    Extension::new("amx_movrs"),
    Extension::new("avx512f"),
    Extension::new("avx512dq"),
    Extension::new("avx512bw"),
    Extension::new("avx10_1"),
    Extension::new("cmpccxadd"),
];

pub const X86_PROFILE_BASELINE: ArchitectureProfileId = ArchitectureProfileId::new(0);
pub const X86_PROFILE_LEGACY_BASE: ArchitectureProfileId = ArchitectureProfileId::new(1);
pub const X86_PROFILE_SSE: ArchitectureProfileId = ArchitectureProfileId::new(2);
pub const X86_PROFILE_AVX: ArchitectureProfileId = ArchitectureProfileId::new(3);
pub const X86_PROFILE_AVX512: ArchitectureProfileId = ArchitectureProfileId::new(4);
pub const X86_PROFILE_CRYPTO: ArchitectureProfileId = ArchitectureProfileId::new(5);
pub const X86_PROFILE_X87: ArchitectureProfileId = ArchitectureProfileId::new(6);
pub const X86_PROFILE_LEGACY_MMX: ArchitectureProfileId = ArchitectureProfileId::new(7);
pub const X86_PROFILE_MVEX: ArchitectureProfileId = ArchitectureProfileId::new(8);
pub const X86_PROFILE_OTHER_EXTENSION: ArchitectureProfileId = ArchitectureProfileId::new(9);

/// Stable semantic-catalog selectors exported by the x86 architecture crate.
/// Exact encoding membership is decoder-owned and may overlap (for example an
/// AVX-512 crypto form belongs to both the AVX-512 and crypto selectors).
pub const X86_ARCHITECTURE_PROFILES: &[ArchitectureProfileDesc] = &[
    ArchitectureProfileDesc::new(
        X86_PROFILE_BASELINE,
        "x86-64.baseline",
        "Long-mode baseline forms without an optional extension-family selector.",
    ),
    ArchitectureProfileDesc::new(
        X86_PROFILE_LEGACY_BASE,
        "x86.legacy-mode-base",
        "Base instruction forms available in 16-bit or 32-bit execution modes.",
    ),
    ArchitectureProfileDesc::new(
        X86_PROFILE_SSE,
        "x86.sse",
        "Fixed-width SSE-family scalar and packed forms.",
    ),
    ArchitectureProfileDesc::new(
        X86_PROFILE_AVX,
        "x86.avx",
        "VEX-encoded AVX and AVX2 extension-family forms.",
    ),
    ArchitectureProfileDesc::new(
        X86_PROFILE_AVX512,
        "x86.avx512",
        "EVEX AVX-512 foundation and extension-family forms.",
    ),
    ArchitectureProfileDesc::new(
        X86_PROFILE_CRYPTO,
        "x86.crypto",
        "AES, SHA, carry-less multiplication, and related cryptographic forms.",
    ),
    ArchitectureProfileDesc::new(
        X86_PROFILE_X87,
        "x86.x87",
        "x87 stack and floating-point environment forms.",
    ),
    ArchitectureProfileDesc::new(
        X86_PROFILE_LEGACY_MMX,
        "x86.legacy-mmx",
        "Legacy MMX forms requiring the aliased MMX/x87 architectural state profile.",
    ),
    ArchitectureProfileDesc::new(
        X86_PROFILE_MVEX,
        "x86.mvex",
        "Intel MIC MVEX forms with conversion, swizzle, mask, and eviction metadata.",
    ),
    ArchitectureProfileDesc::new(
        X86_PROFILE_OTHER_EXTENSION,
        "x86.other-extension",
        "Optional scalar, system, tile, and vendor-extension forms outside the named profiles.",
    ),
];

const MAIN_MEMORY: AddressSpaceAliasGroup = AddressSpaceAliasGroup(0);
const PORT_IO: AddressSpaceAliasGroup = AddressSpaceAliasGroup(1);

/// x86 is von Neumann: instruction and data names alias the same storage. Port
/// I/O is an architecturally distinct namespace.
const ADDRESS_SPACES: &[AddressSpaceDesc] = &[
    AddressSpaceDesc::fixed(
        AddrSpace::Data,
        "data",
        MAIN_MEMORY,
        8,
        Endian::Little,
        MemoryAccessClass::NormalData,
    ),
    AddressSpaceDesc::fixed(
        AddrSpace::Code,
        "code",
        MAIN_MEMORY,
        8,
        Endian::Little,
        MemoryAccessClass::InstructionFetch,
    ),
    AddressSpaceDesc::fixed(
        AddrSpace::Io,
        "io",
        PORT_IO,
        8,
        Endian::Little,
        MemoryAccessClass::PortIo,
    ),
];

/// The hidden descriptor caches behind `ES..GS`, read and written only under
/// the opt-in architectural segmentation model.
pub const SEGMENT_CACHES: SegmentCacheLayout = SegmentCacheLayout {
    bases: [
        regmap::system(regmap::SEG_CACHE_BASE, 32),
        regmap::system(regmap::SEG_CACHE_BASE + 1, 32),
        regmap::system(regmap::SEG_CACHE_BASE + 2, 32),
        regmap::system(regmap::SEG_CACHE_BASE + 3, 32),
        regmap::system(regmap::FS_BASE, 64),
        regmap::system(regmap::GS_BASE, 64),
    ],
    limits: [
        regmap::system(regmap::SEG_LIMIT_BASE, 32),
        regmap::system(regmap::SEG_LIMIT_BASE + 1, 32),
        regmap::system(regmap::SEG_LIMIT_BASE + 2, 32),
        regmap::system(regmap::SEG_LIMIT_BASE + 3, 32),
        regmap::system(regmap::SEG_LIMIT_BASE + 4, 32),
        regmap::system(regmap::SEG_LIMIT_BASE + 5, 32),
    ],
    attributes: [
        regmap::system(regmap::SEG_ATTR_BASE, 32),
        regmap::system(regmap::SEG_ATTR_BASE + 1, 32),
        regmap::system(regmap::SEG_ATTR_BASE + 2, 32),
        regmap::system(regmap::SEG_ATTR_BASE + 3, 32),
        regmap::system(regmap::SEG_ATTR_BASE + 4, 32),
        regmap::system(regmap::SEG_ATTR_BASE + 5, 32),
    ],
    a20_mask: regmap::system(regmap::A20M, 1),
    protection_enable: regmap::system(regmap::CR_BASE, 64),
    general_protection: FaultKind::new("#GP", FaultTrigger::Privileged, FaultClass::Fault),
    stack_fault: FaultKind::new("#SS", FaultTrigger::Privileged, FaultClass::Fault),
    frame_registers: &[regmap::gpr(regmap::RBP, 64).id],
    opaque_extents: OPAQUE_ACCESS_EXTENTS,
};

const ZERO: X = X::Const(0);

/// VIA REP XCRYPT inputs `(rDX, rBX, rSI, rDI, rCX[, rAX])`: 16 * ECX bytes.
const XCRYPT_DATA: X = X::Scale(&X::Input(4), 16);
/// One 16-byte block, accessed once any block is processed.
const XCRYPT_BLOCK: X = X::Select(&C::Eq(&X::Input(4), &ZERO), &ZERO, &X::Const(16));

/// PadLock/GMI hash inputs `(rSI, rDI, EAX, ECX, ..)`: EAX = FFFFFFFFh selects
/// block mode (ECX 64-byte blocks); otherwise ECX is the total byte count and
/// EAX the bytes already hashed, so ECX - EAX bytes remain at rSI (none for a
/// start state with EAX > ECX, which accesses nothing documented).
const PHE_BLOCK_MODE: C = C::Eq(&X::Input(2), &X::Const(0xffff_ffff));
const PHE_SOURCE: X = X::Select(
    &PHE_BLOCK_MODE,
    &X::Scale(&X::Input(3), 64),
    &X::Select(
        &C::ULe(&X::Input(2), &X::Input(3)),
        &X::Sub(&X::Input(3), &X::Input(2)),
        &ZERO,
    ),
);
/// The hash state at rDI is accessed unless block mode has no block.
const PHE_STATE_ACCESSED: C = C::Not(&C::And(&PHE_BLOCK_MODE, &C::Eq(&X::Input(3), &ZERO)));
const XSHA1_STATE: X = X::Select(&PHE_STATE_ACCESSED, &X::Const(20), &ZERO);
const XSHA256_STATE: X = X::Select(&PHE_STATE_ACCESSED, &X::Const(32), &ZERO);
/// REP XSHA512/384 inputs `(rSI, rDI, ECX)`: ECX 128-byte blocks and a
/// 64-byte state once any block is processed.
const XSHA512_SOURCE: X = X::Scale(&X::Input(2), 128);
const XSHA512_STATE: X = X::Select(&C::Eq(&X::Input(2), &ZERO), &ZERO, &X::Const(64));
/// GMI CCS_HASH (SM3) adds the documented-selection predicate as input 4.
const SM3_DOCUMENTED: C = C::Not(&C::Eq(&X::Input(4), &ZERO));
const SM3_SOURCE: X = X::Select(&SM3_DOCUMENTED, &PHE_SOURCE, &ZERO);
const SM3_STATE: X = X::Select(
    &C::And(&SM3_DOCUMENTED, &PHE_STATE_ACCESSED),
    &X::Const(32),
    &ZERO,
);
/// GMI CCS_ENCRYPT (SM4) inputs `(CW, rBX, rDX, rSI, rDI, rCX, documented)`.
const SM4_DOCUMENTED: C = C::Not(&C::Eq(&X::Input(6), &ZERO));
const SM4_DATA: X = X::Select(&SM4_DOCUMENTED, &X::Scale(&X::Input(5), 16), &ZERO);
const SM4_BLOCK: X = X::Select(
    &C::And(&SM4_DOCUMENTED, &C::Not(&C::Eq(&X::Input(5), &ZERO))),
    &X::Const(16),
    &ZERO,
);
/// An ECX-bit big integer, for the PadLock/Zhaoxin multipliers whose bit
/// count is input 5.
const BIGNUM: X = X::Shr(&X::Input(5), 3);

const fn extent(
    identity: &'static str,
    input: u8,
    access: SegmentAccess,
    bytes: X,
    complete: bool,
) -> OpaqueAccessExtent {
    OpaqueAccessExtent {
        identity,
        input,
        access,
        bytes,
        complete,
    }
}

/// The access extents of address inputs to opaque boundaries, checked
/// against their segments at the call site under the architectural
/// segmentation model. An input is listed when its extent is a function of
/// the boundary's inputs; `complete: false` marks inputs through which the
/// boundary also makes accesses whose extent or occurrence depends on memory
/// contents, hidden state or a vendor choice. Inputs not listed (the XCRYPT
/// control word and key, read only when EFLAGS[30] is clear and sized by
/// CW[7]; the MONTMUL2/XMODEXP scratch area, of undocumented size) are checked
/// by the boundary itself, which the call site declares.
const OPAQUE_ACCESS_EXTENTS: &[OpaqueAccessExtent] = &[
    // Both vendors allow execute-only segments for CLFLUSH and CLFLUSHOPT.
    // Segment permissions and limits cover the addressed byte.
    extent(
        "x86.clflush",
        0,
        SegmentAccess::ReadOrExecute,
        X::Const(1),
        true,
    ),
    extent(
        "x86.clflushopt",
        0,
        SegmentAccess::ReadOrExecute,
        X::Const(1),
        true,
    ),
    // AMD also explicitly permits execute-only segments for CLWB. Intel
    // specifies byte-load checks without that exception. Expose the segment
    // cache to the provider so it can resolve this permission.
    extent(
        "x86.clwb",
        0,
        SegmentAccess::ReadOrExecute,
        X::Const(1),
        false,
    ),
    // MONITOR / MONITORX / UMONITOR: "subject to the permission checking and
    // faults associated with a byte load".
    extent("x86.monitor", 0, SegmentAccess::Read, X::Const(1), true),
    extent("x86.monitorx", 0, SegmentAccess::Read, X::Const(1), true),
    extent("x86.umonitor", 0, SegmentAccess::Read, X::Const(1), true),
    extent(
        "x86.wait.monitor",
        2,
        SegmentAccess::Read,
        X::Input(1),
        true,
    ),
    // REP XCRYPT: source and destination blocks; ECB's odd-count extra source
    // block, CBC/CFB digest mode's fixed destination block and the IV write
    // (vendor and direction dependent) stay the engine's.
    extent(
        "x86.padlock.xcryptecb",
        2,
        SegmentAccess::Read,
        XCRYPT_DATA,
        false,
    ),
    extent(
        "x86.padlock.xcryptecb",
        3,
        SegmentAccess::Write,
        XCRYPT_DATA,
        true,
    ),
    extent(
        "x86.padlock.xcryptcbc",
        2,
        SegmentAccess::Read,
        XCRYPT_DATA,
        true,
    ),
    extent(
        "x86.padlock.xcryptcbc",
        3,
        SegmentAccess::Write,
        XCRYPT_BLOCK,
        false,
    ),
    extent(
        "x86.padlock.xcryptcbc",
        5,
        SegmentAccess::Read,
        XCRYPT_BLOCK,
        false,
    ),
    extent(
        "x86.padlock.xcryptcfb",
        2,
        SegmentAccess::Read,
        XCRYPT_DATA,
        true,
    ),
    extent(
        "x86.padlock.xcryptcfb",
        3,
        SegmentAccess::Write,
        XCRYPT_BLOCK,
        false,
    ),
    extent(
        "x86.padlock.xcryptcfb",
        5,
        SegmentAccess::Read,
        XCRYPT_BLOCK,
        false,
    ),
    extent(
        "x86.padlock.xcryptctr",
        2,
        SegmentAccess::Read,
        XCRYPT_DATA,
        true,
    ),
    extent(
        "x86.padlock.xcryptctr",
        3,
        SegmentAccess::Write,
        XCRYPT_DATA,
        true,
    ),
    extent(
        "x86.padlock.xcryptctr",
        5,
        SegmentAccess::Write,
        XCRYPT_BLOCK,
        true,
    ),
    extent(
        "x86.padlock.xcryptofb",
        2,
        SegmentAccess::Read,
        XCRYPT_DATA,
        true,
    ),
    extent(
        "x86.padlock.xcryptofb",
        3,
        SegmentAccess::Write,
        XCRYPT_DATA,
        true,
    ),
    extent(
        "x86.padlock.xcryptofb",
        5,
        SegmentAccess::Write,
        XCRYPT_BLOCK,
        true,
    ),
    // REP XSHA: the message and the digest (VIA's 128-byte work area beyond
    // it is a vendor choice, so the engine keeps it).
    extent(
        "x86.padlock.xsha1",
        0,
        SegmentAccess::Read,
        PHE_SOURCE,
        true,
    ),
    extent(
        "x86.padlock.xsha1",
        1,
        SegmentAccess::Write,
        XSHA1_STATE,
        false,
    ),
    extent(
        "x86.padlock.xsha256",
        0,
        SegmentAccess::Read,
        PHE_SOURCE,
        true,
    ),
    extent(
        "x86.padlock.xsha256",
        1,
        SegmentAccess::Write,
        XSHA256_STATE,
        false,
    ),
    extent(
        "x86.padlock.xsha512",
        0,
        SegmentAccess::Read,
        XSHA512_SOURCE,
        true,
    ),
    extent(
        "x86.padlock.xsha512",
        1,
        SegmentAccess::Write,
        XSHA512_STATE,
        true,
    ),
    extent(
        "x86.zhaoxin.ccs_hash.sm3",
        0,
        SegmentAccess::Read,
        SM3_SOURCE,
        true,
    ),
    extent(
        "x86.zhaoxin.ccs_hash.sm3",
        1,
        SegmentAccess::Write,
        SM3_STATE,
        false,
    ),
    extent(
        "x86.zhaoxin.ccs_encrypt.sm4",
        1,
        SegmentAccess::Read,
        SM4_BLOCK,
        true,
    ),
    extent(
        "x86.zhaoxin.ccs_encrypt.sm4",
        2,
        SegmentAccess::Write,
        SM4_BLOCK,
        true,
    ),
    extent(
        "x86.zhaoxin.ccs_encrypt.sm4",
        3,
        SegmentAccess::Read,
        SM4_DATA,
        true,
    ),
    extent(
        "x86.zhaoxin.ccs_encrypt.sm4",
        4,
        SegmentAccess::Write,
        SM4_DATA,
        true,
    ),
    // REP MONTMUL: the context prefix both vendors' layouts share; the
    // operands behind its pointers stay the engine's.
    extent(
        "x86.padlock.montmul",
        0,
        SegmentAccess::Read,
        X::Const(20),
        false,
    ),
    // MONTMUL.ir core `(A, B, T, M, scratch, ECX, ..)`: T holds ECX + 128 bits.
    extent(
        "x86.padlock.montmul_core",
        0,
        SegmentAccess::Read,
        BIGNUM,
        true,
    ),
    extent(
        "x86.padlock.montmul_core",
        1,
        SegmentAccess::Read,
        BIGNUM,
        true,
    ),
    extent(
        "x86.padlock.montmul_core",
        2,
        SegmentAccess::Write,
        X::Add(&BIGNUM, &X::Const(16)),
        true,
    ),
    extent(
        "x86.padlock.montmul_core",
        3,
        SegmentAccess::Read,
        BIGNUM,
        true,
    ),
    extent(
        "x86.padlock.montmul_core",
        4,
        SegmentAccess::Write,
        X::Const(32),
        true,
    ),
    // MONTMUL2 / XMODEXP `(A, B, M, scratch, result, ECX)`.
    extent("x86.zhaoxin.montmul2", 0, SegmentAccess::Read, BIGNUM, true),
    extent("x86.zhaoxin.montmul2", 1, SegmentAccess::Read, BIGNUM, true),
    extent("x86.zhaoxin.montmul2", 2, SegmentAccess::Read, BIGNUM, true),
    extent(
        "x86.zhaoxin.montmul2",
        4,
        SegmentAccess::Write,
        BIGNUM,
        true,
    ),
    extent("x86.zhaoxin.xmodexp", 0, SegmentAccess::Read, BIGNUM, true),
    extent("x86.zhaoxin.xmodexp", 1, SegmentAccess::Read, BIGNUM, true),
    extent("x86.zhaoxin.xmodexp", 2, SegmentAccess::Read, BIGNUM, true),
    extent("x86.zhaoxin.xmodexp", 4, SegmentAccess::Write, BIGNUM, true),
];

/// The x86-64 manifest.
pub const X86_MANIFEST: ArchManifest = ArchManifest {
    name: "x86-64",
    id: Architecture::AMD64,
    modes: MODES,
    branch_delay_slots: 0,
    register_file: RegisterFile {
        banks: BANKS,
        zero_register: regmap::ZERO_REGISTER,
        link_register: None,
        stack_pointer: regmap::REG_SP,
        write_rules: WriteRules::ZEXT64,
    },
    flag_model: FlagModel {
        flags: FLAGS,
        write_policy: FlagWritePolicy::PerInstruction,
        carry_polarity: CarryPolarity::BorrowSet,
        vendor_profiles: None,
    },
    addressing: AddressingModel {
        has_segments: true,
        segment_bases: [
            None,
            None,
            None,
            None,
            Some(regmap::system(regmap::FS_BASE, 64)),
            Some(regmap::system(regmap::GS_BASE, 64)),
        ],
        has_index_scale: true,
        has_writeback: WritebackKind::None,
        rip_relative: true,
        max_displacement_bits: 32,
        segment_caches: Some(&SEGMENT_CACHES),
    },
    privilege: PrivilegeModel {
        rings: RINGS,
        faults: &[],
        exception_entry: ExceptionModel::VectorTable,
    },
    stack_model: StackModel {
        direction: StackDirection::Down,
        alignment_bytes: 16,
        sp: regmap::REG_SP,
    },
    address_spaces: ADDRESS_SPACES,
    endianness: Endian::Little,
    extensions: EXTENSIONS,
    profiles: X86_ARCHITECTURE_PROFILES,
    architectural_value_kinds: &[],
    architectural_value_operations: &[],
    addressing_granularity_bits: 8,
};

/// The semantic profile of the given mode, if declared.
pub fn profile_of(mode: CpuMode) -> Option<ModeProfile> {
    X86_MANIFEST
        .modes
        .iter()
        .find(|m| m.id == mode)
        .map(|m| m.profile)
}

#[cfg(test)]
mod tests {
    use super::*;
    use architectura_core::AddressSpaceEndianPolicy;

    #[test]
    fn manifest_spaces_are_valid_and_preserve_x86_aliasing() {
        X86_MANIFEST.validate_address_spaces().unwrap();
        X86_MANIFEST
            .validate_architecture_profiles(&architectura_core::ResourceLimits::STANDARD)
            .unwrap();
        let data = X86_MANIFEST.resolve_address_space(AddrSpace::Data).unwrap();
        let code = X86_MANIFEST.resolve_address_space(AddrSpace::Code).unwrap();
        let io = X86_MANIFEST.resolve_address_space(AddrSpace::Io).unwrap();
        assert_eq!(data.alias_group, code.alias_group);
        assert_ne!(data.alias_group, io.alias_group);
        assert_eq!(data.name, "data");
        assert_eq!(X86_MANIFEST.address_space_named("code"), Some(code));
        assert!(matches!(
            data.endian_policy,
            AddressSpaceEndianPolicy::Fixed(Endian::Little)
        ));
        assert!(X86_MANIFEST
            .resolve_address_space(AddrSpace::Vendor(99))
            .is_none());
        assert_eq!(
            X86_MANIFEST
                .architecture_profile_named("x86.avx512")
                .map(|profile| profile.id),
            Some(X86_PROFILE_AVX512)
        );
    }
}
