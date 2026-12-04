# AArch64 / ARM64 (`architectura::arm64`)

`architectura::arm64` provides the AArch64 architecture manifest (`ARM64_MANIFEST`), register map (`regmap`), semantic table (`ARM64_SEMANTICS`), Asem-generated instruction programs, and—behind the `arm64` feature—the `fARM64` decoder adapter and form catalogs.

```toml
# Pure semantic data only (no decoder dependency):
architectura = { version = "0.1", default-features = false, features = ["arm64-semantics"] }

# With fARM64 decoder adapter and default IR/simplify/record/reference/symex modules:
architectura = { version = "0.1", features = ["arm64"] }
```

## Execution Mode & NZCV Carry Polarity

`ARM64_MANIFEST` declares a single 64-bit execution mode (`A64`, flat little-endian 64-bit addressing, `pc_read_bias = 0`).

### Register Model & `CarryPolarity::BorrowClear`

- **GPRs (`0..32`):** `X0`–`X30` (`X30` = `LR`) plus dedicated `SP` (`cid = 31`). Writing `Wn` (`32` bits) uses `SubRegMap::ArmLowHalf` (`ZeroExtendParent` into `Xn`). `XZR`/`WZR` (`cid = 32`) is a sentinel outside the GPR bank that reads as `imm(0)` and ignores writes.
- **NZCV Flags (`0x80..0x83`) & Inverted Carry Polarity:** `ARM64_MANIFEST` sets `carry_polarity: CarryPolarity::BorrowClear`. Unlike x86 (where `SUB` sets `CF` on borrow, `ULt`), ARM64 `SUBS` sets `C` on **no-borrow** (`UGe`). The shared flag engine (`emit_flags`) and Asem `flags` recipes derive both polarities automatically from the manifest.

## `Farm64Decoder` (`arm64` Feature)

`Farm64Decoder` (`Decoder<Insn = FarmInsn, State = NoDecodeState>`) wraps `fARM64`
and resolves optional instruction encodings from `EnabledFeatures` and the
architecture manifest.

- **Pure Branches (`B`, `B.cond`, `BC.cond`, `CBZ`, `CBNZ`, `TBZ`, `TBNZ`):** Classified by `FlowClass` rather than carrying a `SemProgram`. `conditional_branch_metadata(&Instruction)` extracts exact `ConditionalBranchPredicate` (`Flags(Cond)`, `Zero`, or `Bit`) plus resolved `taken` and `fallthrough` addresses so the generic CFG driver never guesses branch conditions.
- **Pre/Post-Indexed Memory & Pairs (`LDR`/`STR`/`LDP`/`STP`):** Complete the memory transfer before base writeback (`Writeback::Pre` / `Post`) so faults preserve architectural register state.
- **Decoder Extensions (`decoder_extensions`):** Covers exact published instruction words (such as `ZT0` `LDR`/`STR` and `LDAP1`/`STL1` forms) alongside the core `fARM64` catalog.

For `DMB`, the current Arm architecture defines the effective contract with
the low two bits of the option. The deprecated shareability spellings resolve
to `LD`, `ST`, or `SY` behavior, and the reserved `xx00` options execute as
`SY`.
[Arm architecture errata](https://documentation-service.arm.com/static/69aac74fe79f9a1d642aa91f#page=73)

`DSB` records the ordered access classes and the maintenance scope
separately. Full-access options retain the Arm maintenance shareability
scope. Read-only and write-only options carry no maintenance scope.
`FenceCompletion::Aarch64DataSynchronization` exposes the XS policy.
Ordinary `DSB` selects XS=0 completion at EL0 or EL1 when FEAT_XS and the
effective `HCRX_EL2.FnXS` override are enabled. Explicit `DSB nXS` always
selects XS=0 completion and requires the `xs` decode feature. Both keep
the ordering guarantees of their access classes. Each `ISB` option carries
the same local instruction synchronization effect.
[Arm A64 ISA XML](https://developer.arm.com/-/cdn-downloads/permalink/Exploration-Tools-A64-ISA/ISA_A64/ISA_A64_xml_A_profile-2026-09.tar.gz)

For `TLBI` and `TLBIP`, the adapter uses the architecture's separate
selector allocations and gates the forms on the relevant features
(`xs`, `tlbios`, `tlbirange`, `tlbiw`, `tlbid`, `d128`, and `rme`).
`FarmInsn::tlbi()` exposes the operation, source register, encoded scope,
XS completion, and effective broadcast controls. Ordinary operations
that call Arm's `ExcludeXS()` helper can restrict completion at EL1.
The lift preserves the source register for domain-qualified maintenance
even when the decoder omits it from the displayed alias.
`TlbiInvocation::decode` supplies the checked source value to reference
guest bindings. `TlbiInvocation::prepare` checks privilege and trap controls
before resolving the translation regime, VMID matching, and delivery.
The guest supplies effective exception-level, security, and hypervisor
controls. A trap returns the original instruction's ESR with the destination
EL. An EL3 operation can retire without invalidation or fall back to stage 1
when EL2 is disabled. The reference guest fixture returns architectural
faults as `OpaqueResult` fault reports so the syndrome is preserved in the
execution trace.
`Tlbi::resolve_delivery` resolves the operand against
`TLBIDIDR_EL1` and the effective inner and outer virtual domain registers.
It preserves the two choices for a reserved `Rt` and identifies required
recipient PEs from caller-supplied topology and domain membership.
`EntrySelection::requires_pe` also applies the Secure EL1&0 VMID rule.
An in-domain PE with different effective `SCR_EL3.EEL2` is optional for
a VMID-scoped operation. A guest can keep those entries or select
`MixedSecureEl2::InvalidateVmidZero` for the additional VMID-zero evictions
observed on QEMU. The architectural completion requirement still uses
`requires_pe`.
`EntrySelection::receive_secure_smmu` resolves the Secure SMMU broadcast
from the device's BTM, PTM, SEL2, stage support, and VMID controls.
With Secure EL2 disabled on the issuer, a participating SMMU that supports
SEL2 selects VMID zero. With Secure EL2 enabled on both, the SMMU uses the
supplied VMID. The receiver applies the Secure VMID wildcard and CD.ASET
rules to cached entries. `required_before_dsb` exposes the device's
completion obligation for a DSB that reaches it.
[Arm System MMU specification, §3.17](https://documentation-service.arm.com/static/6813b2bbefb0f21122c144c2#page=118)

`Tlbi::entry_selection` and `EntrySelection::apply` match and update the
recipient's translation and GPT caches. They retain the stage, address,
ASID, VMID, descriptor width, granule and lookup-level distinctions.
Supply `TranslationState::ttl_implemented` from `ID_AA64MMFR2_EL1.TTL`.
When FEAT_TTL is absent, the selector treats the single-address RES0
field as zero. The paired forms follow the instruction descriptions,
including the levels available independently of LPA2 and the reserved
hints that select both descriptor widths. The generic ASL match helper
uses the scalar reserved-level rules for both forms.
The stage-2 dirty-state form clears cached write permission while retaining
the translation. A guest selects whether nXS invalidates XS=1 entries
independently of the completion policy. `RangeResolution::FromOperand`
derives scalar, paired, and GPT ranges from the original operand and
effective address controls. It exposes the unpredictable alignment cases
so the guest can supply an outcome. IPA matching keeps all 56 address bits
defined by the Arm pseudocode. The guest supplies exception routing,
page walks, and cache state.
[Arm system-register XML](https://developer.arm.com/-/cdn-downloads/permalink/Exploration-Tools-Arm-Architecture-System-Registers/SysReg/SysReg_xml_A_profile-2026-09.tar.gz)

GPT range invalidations use the five-bit `SIZE` field and the effective
physical granule on the issuing PE. Supply each recipient's effective PGS
through `Recipient::gpt_granule`. With no recipient PGS supplied, the
selector uses the cached entries' granule tags. PAALL and PAALLOS also
invalidate cached GPC control information and translations derived from it.
`EntrySelection::receive_gpt_smmu` uses the device's outer-shareable
membership and `SMMU_ROOT_IDR0` capability bits. `fault_deadline` distinguishes
root fault registers, which are observable by the issuer's completing DSB,
from event queue entries, which are bounded by the subsequent CMD_SYNC.
[Arm GPT cache maintenance](https://documentation-service.arm.com/static/649ae5b238511951cb799288#page=43)
[Arm SMMU fault observability](https://documentation-service.arm.com/static/6813b2bbefb0f21122c144c2#page=160)

QEMU TCG observed HCR_EL2.TTLB trapping EL1 maintenance on all six CPU
models below. The separate TTLBIS control trapped the inner-shareable form
on `cortex-a710`, `neoverse-n2`, and `max`. These models advertise
FEAT_EVT2. `max` also exercised the nXS encoding and the HFGITR_EL2
per-operation trap. `neoverse-n2` and `max` exercised the EL1 nested
virtualization trap for `ALLE2`.
[Arm ID_AA64MMFR2_EL1.EVT](https://support.arm.com/documentation/111107/2026-06/AArch64-Registers/ID-AA64MMFR2-EL1--AArch64-Memory-Model-Feature-Register-2)

## CPU Features and Writeback Choices

Base A64 NZCV semantics are shared across CPUs. For a concrete CPU, use its
`ID_AA64ISAR0_EL1.TS` field to select the optional flag instructions. TS=0
enables neither extension. TS=1 enables `ARM64_FEATURE_FLAGM` (`CFINV`,
`RMIF`, `SETF8`, `SETF16`). TS=2 enables `ARM64_FEATURE_FLAGM2` (`AXFLAG`,
`XAFLAG`) and also admits the FlagM instructions. An explicit feature list
must enable the corresponding extension for these instructions to decode.
[Arm feature descriptions](https://support.arm.com/documentation/109697/2025_06/Feature-descriptions/The-Armv8-5-architecture-extension?lang=en)

`RcpcLevel::from_isar1` resolves `ID_AA64ISAR1_EL1.LRCPC`. Use
`decode_feature` to get the capability for an explicit decode profile.
Each level includes the forms from earlier levels. Supply FEAT_SVE2p3
when interpreting level 4.

| LRCPC field | Decode feature | Additional forms |
| ---: | --- | --- |
| 0 | None | None |
| 1 | `lrcpc` | No-offset `LDAPR`, `LDAPRB`, `LDAPRH` |
| 2 | `lrcpc2` | Integer unscaled `LDAPUR` and `STLUR` forms |
| 3 | `lrcpc3` | Writeback `LDAPR` and `STLR`, `LDIAPP` and `STILP`, SIMD&FP unscaled forms with `fp`, and `LDAP1` and `STL1` with `neon` |
| 4 | `sve_lrcpc` | SVE `LDAPRO` and `STLRO` |

`ID_AA64ISAR3_EL1.LSCP` independently controls `LDAP`, `LDAPP`, and `STLP`.
Select `lscp` for value 1 or `lsc64b` for value 2. Guest execution of
`LDAP1` and `STL1` uses the resolved FP/SIMD access, streaming permission,
SP alignment, and byte order. It retains AcquirePC or Release when their
64-bit access uses the ordered SIMD transfer policy.
[Arm instruction feature registers](https://developer.arm.com/-/cdn-downloads/permalink/Exploration-Tools-Arm-Architecture-System-Registers/SysReg/SysReg_xml_A_profile-2026-09.tar.gz)

For single-register pre- and post-indexed GPR transfers with the same base
and data register, Arm defines four constrained-unpredictable outcomes.
`ChoiceEnvironment` can select an outcome per instruction execution using
`programs::LDR_OVERLAP_CHOICE_KEY` or `programs::STR_OVERLAP_CHOICE_KEY`.
The default concrete environment selects 0. Pair loads also model both
writeback overlap and equal destinations. Pair stores model writeback overlap
for either source. The plain pair programs emit one packed transfer with a
GPR or SIMD atomicity policy. `arm64::pair_memory::PairMemoryPolicy` resolves
the indivisible units from alignment, the guest's LSE2 granule, translated
memory attributes, and LS64WB. The flat Rust reference environment defaults
to the pre-LSE2 profile. Use `with_arm64_pair_memory` to select the profile
for a concrete run. The embedding guest supplies translation, tag checks and
Device page behavior. [Arm alignment rules](https://support.arm.com/documentation/ddi0487/md/-Part-B-The-AArch64-Application-Level-Architecture/-Chapter-B2-The-AArch64-Application-Level-Memory-Model/-B2-8-Alignment-support/-B2-8-2-Alignment-of-data-accesses)

Scalar acquire and release transfers also use `PairMemoryPolicy`. Their
typed requests retain Acquire, AcquirePC, Release, or limited-region
ordering. The policy uses effective `SCTLR_ELx.A` and `nAA`, the selected
LSE2 granule, and the translated memory attributes to resolve data alignment
and the indivisible unit. A permitted misaligned access can split into byte
units. The configured Arm guest byte order applies to the data and the
execution trace. Address preparation checks the original SP and applies CPA
where the instruction calls `AddressAdd`. Pre-indexed `STLR` uses the updated
address, and post-indexed `LDAPR` accesses the original base. The register
writeback follows successful access. The C ABI flat executor selects the
pre-LSE2 alignment policy.
[Arm load and store ordering](https://support.arm.com/documentation/102336/0101/Load-Acquire-and-Store-Release-instructions)

`arm64::limited_order::RegionBank` resolves LORegion scope for translated
memory units. It models the independent descriptor and region counts in
`LORID_EL1`, inclusive 64 KiB-aligned bounds, and the optional Realm PA space
match from FEAT_LORRL. An embedding guest selects which descriptor index has
priority on overlaps and supplies the effective `LORC_EL1.EN` bit when its
translation caches hold it. An anchor with no matching region has ordinary
acquire or release scope. A concurrency model applies `ResolvedOrdering::retains`
to the corresponding ordering cause before combining it with dependencies and
other barrier causes. The Rust reference executor's `LimitedOrderPolicy`
binds checked `MRS` and `MSR` accesses to this bank and reports system access
trap syndromes. The embedding guest supplies the effective EL controls and
translates each access to its physical address and space.
The C ABI provides `archsem_machine_bind_arm64_lor` to initialize the bank,
`archsem_machine_set_arm64_lor_access` to change effective register controls,
and `archsem_machine_arm64_loregion` to query translated addresses.
[Arm architectural register XML](https://developer.arm.com/-/cdn-downloads/permalink/Exploration-Tools-Arm-Architecture-System-Registers/SysReg/SysReg_xml_A_profile-2026-09.tar.gz)
[Arm LORegion ordering and fallback](https://documentation-service.arm.com/static/5fb7d32fd77dd807b9a80c61#page=55)

Scalar `LDTR` and `STTR` requests retain the unprivileged instruction policy.
`arm64::unprivileged::AccessControls` uses the effective UAO, NV/NV1 and host
controls to select the access EL. Address preparation checks the original SP
at the executing EL and selects CPA2 controls for the access EL, including
`CPTA0` for an EL0 access. Byte order continues to follow the executing EL.
The Rust reference guest's `UnprivilegedMemoryPolicy` accepts a resolver for
a contiguous Normal memory transfer. It checks the permissions returned by
that resolver before touching the byte image, and retains the logical address
and unprivileged contract in the trace. `DirectPermissions` can derive the
data permissions from AP, hierarchical restrictions, dirty-state management
and effective PAN. Page-table walking, split translations, MTE tag checks,
and Device effects require a guest adapter.
[Arm unprivileged access pseudocode](https://support.arm.com/documentation/ddi0602/2024-12/Shared-Pseudocode/aarch64-functions-memory?lang=en)

`FEAT_LSUI` adds `LDTP`, `LDTNP`, `STTP`, and `STTNP` for pairs
of X or Q registers. Set bit 63 in the Rust or C ABI guest feature mask.
The Q forms also require the paired FP and AdvSIMD hardware capability.
The checked lift retains unprivileged access and unordered memory effects
with separate GPR and SIMD pair atomicity policies. The guest setup reports
the architectural tag-check condition and non-temporal hint. The flat Rust
guest uses the effective access EL to check each Normal-memory transfer
unit and can report the completed units of a faulting store. A synchronous
fault suppresses base writeback and all load destinations.
Device accesses, MTE tag checking, and a complete page walker require
a guest memory implementation.
[Arm A64 ISA XML, 2026-09](https://developer.arm.com/-/cdn-downloads/permalink/Exploration-Tools-A64-ISA/ISA_A64/ISA_A64_xml_A_profile-2026-09.tar.gz)

LSUI integer read-modify-write and compare-exchange operations call the
Normal-memory adapter as one transaction. The trace records the resolved
byte order, the observed value, any write, and the ordering for a failed
comparison. Even a failed comparison requires write permission.
`with_arm64_failed_cas_writeback` selects the optional rewrite
of the old value after a mismatch. `CASAT` and `CASALT` suppress acquire
when the compared register is XZR. The pair forms retain acquire according
to the encoding.
[Arm atomic instruction overview](https://support.arm.com/documentation/ddi0487/mb/-Part-C-The-AArch64-Instruction-Set/-Chapter-C3-A64-Instruction-Set-Overview/-C3-2-Loads-and-stores/-C3-2-17-Atomic-instructions?lang=en)

`LDTXR` and `LDATXR` establish the local monitor even with a zero-register
destination. `STTXR` and `STLTXR` test and clear it, and `CLREX` clears
it explicitly. The trace distinguishes a failed attempt from a successful
write. The store forms keep Arm's constrained overlap outcomes, including
the outcome that leaves the reservation intact by treating the instruction
as a NOP.

`ExclusiveMemoryPolicy` selects physical, virtual-and-physical, or
physical-granule matching, the fault priority on a monitor miss, and
whether local writes invalidate the monitor. A guest with external
observers can call `notify_arm64_external_exclusive_write` after a
committed write overlaps the reservation granule. The concrete
adapter models a single PE using a Normal-memory byte image. A guest
provides any shared global monitor and exception-entry effects.
[Arm exclusive monitors](https://support.arm.com/documentation/110478/0100/Exclusives/Exclusive-monitors)

| Choice | Load (`LDR`, `LDRB/H`, `LDRSB/SH/SW`) | Store (`STR`, `STRB/H`) |
| --- | --- | --- |
| 0 | Load and suppress writeback | Store the original data register value and write back the base |
| 1 | Load and write an unspecified 64-bit value to the base | Store an unspecified value at the encoded access width and write back the base |
| 2 | Raise an undefined-instruction fault | Raise an undefined-instruction fault |
| 3 | Complete without a memory access or register write | Complete without a memory access or register write |

SIMD&FP `LDAPUR` and `STLUR` carry one ordered request with the
`SIMD_ORDERED` policy. The reference guest checks FP and streaming
permission before checking the original SP and adding the signed offset.
Set the effective SCTLR byte order and SP alignment in
`reference::aarch64_guest::MemoryPolicy` and supply the effective data
alignment controls and LSE2 geometry through `PairMemoryPolicy`.
The flat reference defaults to little-endian data with SP alignment
checks disabled. The request's AcquirePC or Release applies to each
indivisible unit. The returned offsets identify bytes and leave the relative
observation order unspecified. A guest can choose the permitted fault or
successful access for misaligned transfers to other Normal memory.
The configured CPA policy applies checked addition to the signed
offset before the flat guest's address mask. Translation and allocation
tags require guest bindings.
[Arm ordered access alignment rules](https://support.arm.com/documentation/ddi0487/md/-Part-B-The-AArch64-Application-Level-Architecture/-Chapter-B2-The-AArch64-Application-Level-Memory-Model/-B2-8-Alignment-support/-B2-8-2-Alignment-of-data-accesses)

Acquire, AcquirePC, and LOAcquire loads, including LSCP `LDAP` and `LDAPP`, retain their ordering when their
destination is `WZR` or `XZR`, following Arm's current erratum. The extended
hint `HINTE` executes as a no-op when the `hinte` feature is enabled. Its
encoding excludes the legacy HINT space. [Arm architecture errata](https://documentation-service.arm.com/static/69aac74fe79f9a1d642aa91f#page=118)

These are architectural alternatives. In QEMU 11.1.0 TCG, all six models
below returned the computed writeback address for the probed overlapping
loads. This is one permitted value for choice 1. They all stored the original
register value and updated the base for the probed overlapping stores.
For base `SUBS`, every model cleared C on borrow and set it on no borrow.
QEMU reported a larger cache-zero block for `a64fx` through `DCZID_EL0.BS`.
The probe issued `DC ZVA` at offset 87 and observed exactly the aligned
block change on each model. It checked the EL0 trap after clearing
`SCTLR_EL1.DZE` and the EL1 trap to EL2 after setting `HCR_EL2.TDZ`.
`DcZvaPolicy::from_dczid_bs` configures the Rust guest's block size and
effective instruction access. For the flat Normal memory image, use
`archsem_machine_bind_arm64_dczva` in C or `bind_arm64_dczva` in C++. A Rust guest can
supply block translation, access checks, and per-byte tag checks. The resolved
operation writes zero in ascending byte order and records the completed
prefix on a later fault. The generic `DC` callback identity still applies.
Arm requires a Device-memory alignment fault. The probe observed QEMU TCG's
documented omission of this fault on all six models.
[Arm DC ZVA](https://support.arm.com/documentation/ddi0601/2024-06/AArch64-Instructions/DC-ZVA--Data-Cache-Zero-by-VA?lang=en)
[QEMU Device-memory issue](https://gitlab.com/qemu-project/qemu/-/issues/3005)
[Arm A64 ISA XML, 2026-09](https://developer.arm.com/-/cdn-downloads/permalink/Exploration-Tools-A64-ISA/ISA_A64/ISA_A64_xml_A_profile-2026-09.tar.gz)
[Arm DCZID_EL0](https://support.arm.com/documentation/111179/2025-09_ASL1/AArch64-Registers/DCZID-EL0--Data-Cache-Zero-ID-Register)

| QEMU CPU models | Optional flag instructions observed | Cache-zero block |
| --- | --- | ---: |
| `cortex-a53`, `neoverse-n1` | Undefined instruction | 64 B |
| `a64fx` | Undefined instruction | 256 B |
| `cortex-a710`, `neoverse-n2`, `max` | FlagM and FlagM2 | 64 B |

The standalone probe can be run on QEMU's `virt` machine. Change the
`-cpu` argument to compare models. Use `virt,virtualization=on` to run its
EL2 trap probe.

```sh
llvm-mc -triple=aarch64-none-elf -filetype=obj \
  architectura/tests/reference/fixtures/arm64_qemu_probe.S -o arm64-probe.o
ld.lld --image-base=0x40200000 -e _start -o arm64-probe.elf arm64-probe.o
qemu-system-aarch64 -M virt -accel tcg -cpu max -display none -monitor none \
  -serial none -nic none -chardev stdio,id=probe \
  -semihosting-config enable=on,target=native,chardev=probe \
  -device loader,file=arm64-probe.elf,cpu-num=0
```

## Checked pointer arithmetic

`CpaLevel::from_isar3` decodes `ID_AA64ISAR3_EL1.CPA`. Both instruction-capable
levels enable the `cpa` decode feature. It covers scalar `ADDPT`, `SUBPT`,
`MADDPT`, and `MSUBPT`, SVE `ADDPT` and `SUBPT` with and without predication,
and SVE `MADPT` and `MLAPT`. With `FEAT_CPA2`, the guest
uses the `CpaPolicy` built from the SCTLR2 register for the access regime.
Supply zero when access to that register is disabled. The policy selects
the EL0 fields for user accesses, disables checking while halted, and
requires addition checking before multiplication checking can take effect.
The SVE forms use the existing non-streaming SVE permission and vector length.
Arm permits preserving or zeroing vector storage above that length.
The flat reference selects preservation by default.
Set `reference::aarch64_guest::State::cpa` in Rust, or call
`archsem_machine_bind_arm64_cpa` in C or `bind_arm64_cpa` in C++.
[Arm ID register](https://support.arm.com/documentation/ddi0601/2026-09/AArch64-Registers/ID-AA64ISAR3-EL1--AArch64-Instruction-Set-Attribute-Register-3)

Ordinary `LDR`, `STR`, `LDUR`, `STUR`, and the ordinary register-pair
families prepare the access address and the full logical writeback together.
Register-offset extension and scaling come from the decoded operand. A
pre-indexed transfer uses the updated address, and a post-indexed transfer
uses the original base. The guest applies its address mask to the memory
access and retains the full pointer for writeback after a successful
transfer. PC-relative literal loads use PC plus offset.

The configured FP permission check precedes the original-SP alignment
check for ordinary SIMD&FP transfers. The named `aarch64.memory.address`
service can supply guest address policy to another execution environment.
The existing typed memory access carries the transfer width, ordering,
and any pair atomicity policy.

AdvSIMD `LD1`–`LD4`, `LD1R`–`LD4R`, and `ST1`–`ST4` apply the effective
CPTA control to the post-index update after the final successful transfer.
`CpaPolicy::with_checked_address_increment` selects whether element
addressing takes the checked alternative permitted by the architecture.
In C and C++, pass flag `4` in the CPA binding to select that alternative.
The flat guest applies its address mask after checked address formation.
Translation adapters receive the full logical address before masking.
Unaligned structure elements use the effective alignment check and LSE2
granule to select between one access and individual byte accesses. The C
and C++ flat machine accepts those controls through its AdvSIMD memory
binding. The Rust guest adapter also receives each byte's effective virtual
address for translation, Device alignment, and allocation tag checks.

Scalar base-relative prefetch hints form their logical address with checked
addition and retire without synchronous memory faults. Literal `PRFM` uses
its PC-relative target. The `pcdphint` feature enables the immediate
`PRFM IR` form. The flat guest ignores the implementation-defined cache
effect.

## FP/SIMD, SVE/SME Scalable State, and Extensions

`COMPACT` supports byte and halfword elements with SVE2.2 or SME2.2.
SME2.2 enables the streaming execution path. Set SVE2.2 independently of
the existing feature bitmap with `Bindings::with_sve2p2` in Rust or the
`archsem_machine_bind_arm64_sve2p2` binding in C.

The September 2026 Arm A64 XML contains 2,134 non-alias instruction
descriptions, 1,531 distinct canonical mnemonic spellings, and 113
instruction-bearing feature tags. Joining the names to
`archsem-export coverage arm64` initially found 24 without a route. The
adapter now routes those names across HINTE, PAuth_LR, LSC64B, CFLT,
SVE_LRCPC, and RLCS. `FCPY` resolves as an FMOV form. The decoder always
canonicalizes `BFM`, `SBFM`, and `UBFM` to their implemented aliases.
The `formal/arm64_encoding_audit.py` audit then found checked witnesses
for all 4,371 index rows covering 4,369
encoding identities. It found missing SME BF16 and tile forms under existing
mnemonics, a lost `PACM` operand, and seven execution hints with no declared
effect. Checked witnesses establish a decoder and lift route for each row.
Fidelity, exceptions, and the feature-disabled outcomes need their own checks.
[Arm A64 ISA XML, 2026-09](https://developer.arm.com/-/cdn-downloads/permalink/Exploration-Tools-A64-ISA/ISA_A64/ISA_A64_xml_A_profile-2026-09.tar.gz)

The semantic table export reports 357 faithful, 1,137 partial, and 12 opaque
rows. The decoder routes `BFM`, `SBFM`, and `UBFM` through their implemented
aliases. The partial count includes
typed ordinary and ordered transfers with a guest address preparation service.
Using those labels on the checked encoding routes yields 1,090 faithful,
3,255 partial, 17 opaque, and nine control-flow-only index rows. Of the 113
instruction-bearing feature tags, 92 appear on a partial or opaque route.
Pass the coverage export with `--coverage` to reproduce this breakdown.
The remaining guest obligations include translation, tags, Device memory,
concurrent observation, and complete exception delivery.

`LDAPRO` and `STLRO` emit 256-bit events with the
`A64_SVE_LRCPC_OCTAWORD` guest atomicity policy. The guest supplies
alignment, translation, and access policy. `SLBND` and `SRLS` emit scoped
release markers with an explicit feature-enable operand. They execute
as legacy hints when RLCS is absent. `arm64::release_scope::ScopeInstruction`
projects an instruction's checked record. A concurrency model supplies each
PE's program order and resolved matches to `ReleaseScopes::resolve`. This
validates that the matched `SRLS` immediately precedes a release or `DMB`.
Use `ReleaseScopes::retains` on individual ordering causes before forming
the union and transitive closure. The selected scope removes the documented
causes from effects before `SLBND`, while other barriers and dependencies
retain their own effects. Arm's published ASL leaves hint implementation and
the general matching rules open.
[Arm A64 ISA XML, 2026-09](https://developer.arm.com/-/cdn-downloads/permalink/Exploration-Tools-A64-ISA/ISA_A64/ISA_A64_xml_A_profile-2026-09.tar.gz)
[Arm scoped-release example](https://developer.arm.com/community/arm-community-blogs/b/architectures-and-processors-blog/posts/arm-a-profile-architecture-developments-2026)

`FEAT_CFLT` emits a
conditional fault with its original reason after the guest resolves
`CheckCFLTEnabled`. `FLT` has a distinct fault identity for its syndrome bit.

On the six QEMU 11.1.0 CPU models above, `SLBND` and both `SRLS` variants
completed as legacy hints and all sixteen `DMB` encodings executed without
trapping. The sampled HINTE, PAuth_LR, LSC64B, CFLT, and
SVE_LRCPC encodings returned undefined instruction, as did `LDAP`, `LDAPP`,
and `STLP`. The latter emit 128-bit ordered events and use the guest's
pair policy for alignment and indivisibility. QEMU `max` matched both
finite and exceptional results in 32 SME BF16 min/max observations.

| Extension Family | Storage & Semantic Modeling |
| --- | --- |
| **AdvSIMD & FP** | `V0`–`V31` (`VEC_BASE = 0x100`, `SubRegMap::VectorNested`) share the low 128 bits of `Z0`–`Z31`. Writes to `V` registers under SVE use an Asem `write_hook` (`vector_overlap`) to zero or preserve active `Z` bits above bit 127 according to `CurrentVL` and the constrained-unpredictable choice. `FPCR`, `FPSR`, and `FPMR` (`0x200..0x202`) track rounding, controls, and cumulative exceptions. |
| **SVE / SVE2 / SVE2p3** | `Z0`–`Z31` (`2048`-bit storage), `P0`–`P15` (`256`-bit predicates, `0x300+n`), and `FFR` (`256`-bit, `0x310`). Runtime `VL` supports 128–2048 bits in 128-bit increments (including non-powers-of-two). Scalable memory instructions model first-fault/non-fault `FFR` progress and guest-resolved permissions. |
| **SME / SME2 / SME2p3** | `ZA` matrix (`256` rows of `2048` bits, `0x400+row`), `ZT0` (`512`-bit lookup table, `0x500`), `PSTATE.SM` (`0x501`), `PSTATE.ZA` (`0x502`), and `LUTI6` / outer-product / tile operations. |
| **FP16 / BF16 / FP8** | Typed lane formats and integer-only `fp_values::fp8_dot_add` (E5M2/E4M3) primitives without host FPU dependence. |
| **PAC (`PAuth`) & `PSTATE.PACM`** | QARMA3/5 integer rounds, pointer-tag insertion/authentication, explicit faults, and `PSTATE.PACM` (`0x503`) with guest-supplied keys and VA/TBI/MTX masks. |
| **MTE (Memory Tagging)** | Tag arithmetic/packing, `RGSR` seed/tag (`0x680..0x681`), and allocation-tag vendor space (`0xA64`). |
| **MOPS, LS64, RCW/RCWS, FEAT_LOR, Unprivileged** | Ordered copy/set/tag stages with deferred abort delivery (`MOPS`); single-copy 512-bit `LD64B`/`ST64B*` (`LS64`); lease-scoped `RCW`/`RCWS` (`guest_atomicity`); `AcquirePerLocation` (`RCpc`); `*_LimitedRegion` (`FEAT_LOR`); and `unprivileged` (`LDTR`/`STTR`) memory policies. |
| **Apple AMX & GXF** | Explicit M1–M4 AMX `X`/`Y`/`Z` (`0x600+n`, `0x608+n`, `0x620+n`) matrix storage and integer/FP kernels (`AMX_ENABLED` `0x660`), plus `GXF` (`TINDEX`/`SAVED_TINDEX`/`TENTER_RETURN` `0x670..0x672`) with vendor guest callbacks. |

## Executable Guest Bindings (`arm64-guest` Feature)

When running AArch64 semantics concretely in `architectura::reference` (with `features = ["arm64-guest"]`), `ConcreteEnvironment::with_arm64_bindings` and `with_arm64_services` provide exact integer IEEE FP arithmetic/status traces, effective `VL`/`SVL` feature access checks, and byte-level `MOPS`, `MTE`, single-agent `RCW`/`LSFE`, `LS64`, and `TIndex` policies—while keeping OS exception routing, address translation, and multi-agent locking as explicit caller contracts.
