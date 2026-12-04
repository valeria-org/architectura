# Lean verification of directed IR simplification

This Lake project contains a machine-checked model of the strict,
semantics-preserving part of `archsem-simplify`.  It is pinned to Lean 4.32.0
and intentionally depends only on Lean's standard library.

It also contains a narrow whole-function safety-boundary model. That model does
not claim Rust optimizer correspondence or operational semantics: it makes CFG
completion relative to an address scope, code epoch, and generation; requires a
unique block identity and an existing, preserved entry; rejects pending,
unresolved, or missing internal targets; and requires every outer value
reference to be remapped into its block's nonduplicated surviving-producer list
before a destructive result can retain the seal. A transform certificate
exposes the result seal, structural, pending, target-closure, and
reference-production obligations separately, and a theorem derives result
completion from those obligations.

The proof boundary follows the normative semantics contract in [The Architectura Book](../book/src/reference/semantics-contract.md):

- pure evaluation returns either an exact fixed-width value or an explicit
  invalid-partial-operation result;
- architectural choices are looked up by stable correlation identity, so one
  produced/correlated choice has one value at every use;
- a local rewrite is admissible only with a Lean proof that it preserves both
  values and invalid results for every input and choice environment;
- rewriting every live root, control operand, and protected-event operand
  preserves the pointwise architectural observation, hence the modeled behavior
  set under every observation profile;
- protected event identities/order, barriers, the terminal shape, and the
  persistent-choice plan are unchanged structurally; and
- deletion from the modeled dead-definition ledger requires a certificate that
  every entry is removable and absent from the validated set of live value
  identities.

The formal model is a denotational unfolding of validated acyclic SSA, not an
extraction of the Rust implementation or a stateful machine interpreter.  The
Lean result is therefore a kernel-checked proof of the transformation contract
for its architectural-observation projection and of every rewrite instantiated
through its proof-carrying rule API.  Event records retain stable identity and
order, their complete architectural contract and operands, and the provider's
fault/commit/state resolution.  The Rust/Lean correspondence assumptions are
explicit: validation has established unique definitions,
use-before-definition freedom, matching widths in `1..=512`, valid
conversion/lane bounds, and an acyclic pure dependency graph.  The existing
Rust property suite is the executable cross-check that `choose_rewrite` selects
the corresponding proved rules; a mechanical certificate checker for that
selection remains future work.

This boundary matters: the project does **not** prove the compiled Rust
`choose_rewrite` function or independently rederive Rust SSA liveness.  Concrete
Lean lemmas cover the core identity, annihilator, same-operand, shift/division,
double-unary, known-constant, and affine-cancellation families.  Any other
analysis-dependent or structural rule can be used by the fragment theorem only
after supplying an `AnalysisCertificate` containing its full pointwise semantic
proof.  Merely naming one of the 31 Rust `RuleId`s cannot construct a rewrite.
Likewise, `deadPure` is the post-validation deletion ledger; its certificate is
the explicit assumption connecting that ledger to the Rust validator's
dependency analysis.

Run the proof gate from this directory:

```text
lake build
```

Key modules are:

- `Archsem/Word.lean`: concrete `BitVec` semantics and exact invalid reasons;
- `Archsem/Expr.lean`: typed pure expressions, lazy select, inputs, and
  site/correlation-keyed architectural choices;
- `Archsem/Rewrite.lean`: all 31 `RuleId` names plus proof-carrying local steps,
  fixed-point chains, congruence, and guarded cancellation/annihilator rules;
- `Archsem/Behavior.lean`: observation profiles, protected event contracts and
  provider resolutions, roots, control, domain-checked choice plans, modeled
  behavior sets, and certified deletion-ledger cleanup;
- `Archsem/CFG.lean`: scope/epoch/generation-indexed CFG completion, unique
  block and entry obligations, mutation invalidation, closed-target obligations,
  total outer-value remapping, and explicit result-sealing certificates;
- `Archsem/Soundness.lean`: `simplifyFragment_behavior_equiv`, complete mapping
  records, and transactional rollback; and
- `Archsem/Examples.lean`: regression witnesses for correlated-choice
  cancellation and refusal to classify unconstrained division as total.

`AxiomAudit.lean` prints the trusted dependencies of the main results. The build
contains no `sorry`, custom axioms, `unsafe` declarations, or external solver
calls; its printed dependencies are Lean's standard `propext`/`Quot.sound` only.

## ARM64 memory contracts

`arm64_memory_contracts.py` projects exported Asem programs onto a bounded
event model. It uses Z3 to check that acquire and release tags survive decode,
that a selected overlap fault or NOP suppresses memory effects, and that
writeback occurs only after the accesses succeed. It also checks the RCsc
versus RCpc distinction in two-thread store buffering and proves both forms
order the later payload read in message passing. The model
uses the application-level rules from Arm DDI 0487 M.d and reasons over
symbolic choice and access-fault outcomes. Additional checks cover the
LSC64B event width and indivisibility, the SVE octaword ordering and guest
policy selector, the RLCS marker operands, LSCP overlap choices and ordered
128-bit accesses, CFLT predicates and fault payloads at both integer widths,
and the `PACM` and execution hint contracts. The ordering proof covers the
specified litmus outcomes and event contracts. The optional compiled pair
policy table checks physical unit size against the Arm pair rules over address
residue classes and selected guest configurations. It also checks one bounded
torn-read observation for aligned LSE2 and pre-LSE2 pairs. MMU effects, Device
page behavior, and the complete hardware memory model remain outside this
proof.
[Arm application-level concurrency model](https://support.arm.com/documentation/ddi0487/md/-Part-B-The-AArch64-Application-Level-Architecture/-Chapter-B2-The-AArch64-Application-Level-Memory-Model/-B2-3-Ordering-requirements-defined-by-the-formal-concurrency-model?lang=en)

Run from the repository root with Python and the `z3-solver` package:

```sh
cargo run --locked -p archsem-export -- coverage arm64 > arm64-coverage.json
cargo run --locked -p architectura --no-default-features --features arm64-semantics \
  --example arm64_pair_policy > arm64-pair-plans.csv
cargo run --locked -p architectura --no-default-features --features arm64-guest \
  --example arm64_dczva_probe > arm64-dczva-plans.csv
cargo run --locked -p architectura --no-default-features --features arm64,record \
  --example arm64_release_scope_probe > arm64-release-scopes.csv
python formal/arm64_memory_contracts.py arm64-coverage.json \
  --pair-plans arm64-pair-plans.csv --dczva-plans arm64-dczva-plans.csv \
  --release-scopes arm64-release-scopes.csv
```

The DC ZVA probe runs the checked lift for every supported block-size
encoding. It observes successful writes and exact fault prefixes and exports
the compiled alignment results. Z3 proves the aligned interval and the
bounded fault-prefix properties for arbitrary logical addresses. Pass the
optional directory of `dczva-qemu-<cpu>.txt` outputs from the standalone
probe to compare memory footprints and EL0 trap syndromes. Include
`dczva-qemu-el2-<cpu>.txt` outputs from `virt,virtualization=on` to check the
EL1 traps to EL2 as well.

The release-scope probe obtains instruction roles and barrier options from
checked lifts. It compares compiled edge filtering for resolved matches with
the published rule. The two-PE model checks whether a reader that acquires the
published signal can still read a stale value from a write before or within
the scope. It also checks that a separate ordering cause retains the edge.
Scope association, reads-from selection, and full graph generation belong to
the concurrency model supplying these inputs.

The same probe enumerates DSB options, EL0 through EL3, and each combination
of FEAT_XS, effective HCRX_EL2 enable, and FnXS. Z3 checks ordering and
completion independently for arbitrary load, store, and XS classifications.
The probe also checks the decoded maintenance scopes, reserved ISB options,
and speculation aliases. QEMU TCG can verify instruction availability and
preserved NZCV. TCG uses a generic host barrier for DSB nXS, so the Arm
contract supplies the XS completion rule for the solver.

The ordered SIMD probe drives each `LDAPUR` and `STLUR` SIMD&FP width
through the checked lift and reference executor. It checks access width,
AcquirePC or Release, transfer units, and suppression of memory and
register updates on faults. Guest-control cases cover all 512 signed
offsets, SP alignment before the offset, FP and streaming permission,
effective byte order, and the configured address mask. Its Z3 models check
the compiled offset mapping, fault priority, memory gating, and message passing
through each unit, both observation orders of split transfers, and whether
a snapshot can see a torn value. The cases include two 64-bit units, byte
units, and an indivisible access within a larger LSE2 granule. The XML
supplies the instruction descriptors, assembly of the value, and SCTLR.nAA
rules. The Arm application-level rules supply the ordering edges.

```sh
cargo run --locked -p architectura --no-default-features --features arm64-guest \
  --example arm64_ordered_simd_probe > arm64-ordered-simd.csv
python formal/arm64_ordered_simd.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  SysReg_xml_A_profile-2026-09.tar.gz arm64-ordered-simd.csv
```

For simulator observations, assemble `arm64_ordered_simd_probe.S` and
link at `0x80200000` for Arm Base RevC AEM FVP. Fast Models 11.30.27 runs
the fixture with these options. Save the semihosting output and pass it as
`--fvp` to the verifier.

```sh
FVP_Base_RevC-2xAEMvA -C bp.secure_memory=0 -C bp.vis.disable_visualisation=1 \
  -C bp.terminal_0.start_telnet=0 -C bp.terminal_1.start_telnet=0 \
  -C bp.terminal_2.start_telnet=0 -C bp.terminal_3.start_telnet=0 \
  -C cluster0.has_arm_v9-4=1 -C cluster0.has_lrcpc3=1 \
  -C cluster0.NUM_CORES=1 -C cluster1.NUM_CORES=0 -a cluster0.cpu0=probe.elf
```

Link at `0x40200000` for QEMU `virt` with native semihosting and load the
ELF on PE 0. QEMU 11.1 TCG reports LRCPC2 on `max` and `neoverse-n2`.
Pass each log with `--qemu` to verify undefined-instruction behavior for
the unadvertised SIMD forms. FVP checks data and faults in both byte
orders. Assemble a second ELF with `llvm-mc --defsym=RCPC_GUEST=1` and
pass its FVP log as `--fvp-guest` for signed offsets, SCTLR.SA, FPEN,
and priority between FP traps and SP alignment faults. The flat reference
defaults to little-endian data. Z3 covers per-unit ordering that the
single-PE fixture cannot observe.
[Arm memory pseudocode](https://support.arm.com/documentation/ddi0602/2024-12/Shared-Pseudocode/aarch64-functions-memory?lang=en)
[Arm alignment rules](https://support.arm.com/documentation/ddi0487/md/-Part-B-The-AArch64-Application-Level-Architecture/-Chapter-B2-The-AArch64-Application-Level-Memory-Model/-B2-8-Alignment-support/-B2-8-2-Alignment-of-data-accesses)
[Arm Architecture FVPs](https://support.arm.com/tools-and-software/fixed-virtual-platforms/arm-architecture-fvps)

`arm64_rcpc.py` combines Arm's encoding index with the instruction-page
fixed fields. It compares compiled admission across the RCpc, FP, SIMD,
LSCP, and LSC64B feature selections and checks the LRCPC ID field with and
without SVE2p3. It also executes `LDAP1` and `STL1` for each lane and byte
order, with FP and streaming permission, SP and data alignment, and feature
controls. Z3 checks both the compiled profile predicates and message
passing through each unit of the lane transfer.

```sh
cargo build --locked -p architectura --no-default-features --features arm64-guest \
  --example arm64_rcpc_probe
python formal/arm64_rcpc.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  SysReg_xml_A_profile-2026-09.tar.gz target/debug/examples/arm64_rcpc_probe
```

For native observations, assemble the same `arm64_ordered_simd_probe.S`
with `llvm-mc --defsym=RCPC_LANES=1` and use the same load addresses and
emulator settings. Pass each log as `--emulator LEVEL LOG`. QEMU 11.1 TCG
reported levels 0, 1, and 2 on `cortex-a53`, `cortex-a76`, and `neoverse-n2`.
Arm FVP ran the level 3 forms with `cluster0.has_lrcpc3=1`. The fixture
also checks the independent LSCP field against three pair encodings.

`arm64_ordered_gpr.py` checks the scalar Acquire, AcquirePC, Release, and
limited-region forms against the Arm XML. It drives the compiled lifts with
both byte orders, pre-LSE2 and LSE2 granules, and effective SCTLR alignment
settings. Address traces cover stack alignment, CPA2, writeback sequencing,
and faults before writeback. Its bounded Z3 model checks message passing
through the resolved indivisible units, store buffering for RCsc and RCpc,
and the limited-region rule with matching, different, or absent regions.
The model takes the resolved regions as inputs.
[Arm memory ordering guide](https://support.arm.com/documentation/102336/0101/Load-Acquire-and-Store-Release-instructions)

```sh
cargo run --locked -p architectura --no-default-features --features arm64-guest \
  --example arm64_ordered_gpr_probe > arm64-ordered-gpr.csv
python formal/arm64_ordered_gpr.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  SysReg_xml_A_profile-2026-09.tar.gz arm64-ordered-gpr.csv
```

Assemble `arm64_ordered_simd_probe.S` with `--defsym=ORDERED_GPR=1` for the
scalar `LDAR` and `STLR` matrix. Add `--defsym=RCPC_GPR_UNSCALED=1` for
`LDAPUR` and `STLUR` or `--defsym=ORDERED_GPR_LOR=1` for `LDLAR` and
`STLLR`. Pass the logs as `--rcsc`, `--rcpc`, or `--lor` respectively.
The LO matrix also verifies rejection when the simulator reports no FEAT_LOR.
For CPA2 and writeback, assemble `arm64_ordinary_address_probe.S` with
`--defsym=ORDERED_ADDRESS=1`, run the three Arm FVP CPA levels, and pass the
combined log as `--fvp-addresses`.

`arm64_limited_order.py` verifies the checked LOR `MRS` and `MSR` paths against
the Arm register XML, including coarse and fine-grained trap priority and
the syndrome's selector, direction, and `Rt`. It checks the region selected
for typed load and store events with both overlap priorities, physical address
spaces, invalid descriptors, and an effective enable bit cached by translation.
Z3 verifies the inclusive range arithmetic for all 56-bit addresses and checks
message passing with independently resolved writer and reader regions.

```sh
cargo run --locked -p architectura --no-default-features --features arm64-guest \
  --example arm64_lor_probe > arm64-lor.csv
python formal/arm64_limited_order.py SysReg_xml_A_profile-2026-09.tar.gz arm64-lor.csv
```

Assemble `arm64_lor_probe.S` and use the same QEMU and FVP load addresses as
the ordered SIMD fixture. For QEMU, `--defsym=EL2_TRAPS=1` with `virt,virtualization=on`
also captures the `HCR_EL2.TLOR` trap syndromes. Add `--defsym=EL2_FINE_TRAPS=1`
to capture individual register traps through HFGRTR and HFGWTR. QEMU TCG's A64FX, Cortex-A710,
and `max` profiles advertise LOR with zero programmable regions. Arm FVP
supports nonzero `cluster0.num_loregion_descriptors` and
`cluster0.num_loregions`. Prefix multiple FVP captures with
`LOR_COUNTS=<descriptor count>` and pass each log as `--emulator`.
The native probes verify register behavior and traps. Region selection for
Realm addresses and concurrent visibility use the specification and solver.
[QEMU LOR register implementation](https://qemu.googlesource.com/qemu/+/88b1716a407459c8189473e4667653cb8e4c3df7/target/arm/helper.c)

`arm64_unprivileged.py` checks the scalar `LDTR` and `STTR` pages against
the Arm A64 XML. It follows the compiled permission selector, direct
stage 1 data permissions, the address before translation, all imm9 offsets,
and both byte orders. Z3 checks the effective EL and permission gates,
sign-extension of the displacement, and suppression of the transfer and
stores on faults. The native fixture checks AP values at EL1, EL2 and host
EL2, with UAO and PAN where available. Its FVP run also checks priority of the
original-SP alignment check.

```sh
cargo run --locked -p architectura --no-default-features --features arm64-guest \
  --example arm64_unprivileged_probe > arm64-unprivileged.csv
python formal/arm64_unprivileged.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  arm64-unprivileged.csv
```

Assemble `arm64_unprivileged_probe.S` and use the same load addresses as the
ordered SIMD fixture. For QEMU, run `virt,virtualization=on`. Assemble a
variant with `--defsym=NATIVE_NV=1` to exercise effective NV/NV1 on `max`
and pass that log with `-nv-` in the filename. For Arm Base RevC AEM FVP,
assemble with `--defsym=NATIVE_CPA=1` and enable
`cluster0.checked_pointer_arithmetic_support_level=2` and
`cluster0.has_sctlr2=1` to compare CPTA and CPTA0 fault addresses. Pass that
log with `-cpa-` in the filename. The QEMU comparison tracks its SP alignment
divergences separately.

### ARM64 FEAT_LSUI register pairs

`arm64_unprivileged_pair.py` checks the eight Arm instruction pages and
executes all sixteen X and Q encodings through the checked lift. It covers
every immediate, both byte orders, constrained overlap outcomes, feature
and FP gates, the effective access EL, and faults during split stores. Its
bounded SMT model checks signed addressing, register commit guards, and
the visibility of indivisible units without an acquire or release edge.

```sh
cargo run --locked -p architectura --no-default-features --features arm64-guest \
  --example arm64_unprivileged_pair_probe > arm64-unprivileged-pair.csv
python formal/arm64_unprivileged_pair.py \
  --arm-archive ISA_A64_xml_A_profile-2026-09.tar.gz \
  --lifts arm64-unprivileged-pair.csv --fvp-little lsui-le.txt --fvp-big lsui-be.txt \
  --fvp-partial lsui-partial.txt \
  --qemu lsui-qemu-max.txt lsui-qemu-cortex-a53.txt lsui-qemu-neoverse-n2.txt
```

Assemble `arm64_unprivileged_pair_probe.S` using an AArch64 assembler.
Link the FVP variants at `0x80200000`. Assemble the big-endian variant
with `--defsym=BIG=1` and the page-fault variant with `--defsym=PARTIAL=1`.
Run Arm Base RevC AEM FVP with one PE and
`cluster0.has_arm_v9-6=1` and `cluster0.has_lsui=1`. Link the little-endian
variant at `0x40200000` for QEMU `virt,secure=on,virtualization=on` with
native semihosting. The FVP logs cover data, byte order, writeback, SP
alignment and partial stores across an unmapped page. The QEMU logs cover
the feature-disabled outcomes.

### ARM64 FEAT_LSUI atomics

`arm64_unprivileged_atomic.py` checks the Arm instruction pages and
executes the 40 RMW and compare-exchange encodings through the checked
lift. It checks access widths, zero-register acquire suppression,
effective access EL, read and write permissions, alignment under the
selected LSE2 granule, and both outcomes of a failed comparison.
Its bounded SMT checks cover indivisibility, fault suppression, and the
acquire edge on a failed CAS. The native fixture also checks the exclusive
instructions and repeated store-exclusive attempts.

```sh
cargo run --locked -p architectura --no-default-features --features arm64-guest \
  --example arm64_unprivileged_atomic_probe > arm64-unprivileged-atomic.csv
python formal/arm64_unprivileged_atomic.py \
  --arm-archive ISA_A64_xml_A_profile-2026-09.tar.gz \
  --lifts arm64-unprivileged-atomic.csv --fvp-little lsui-atomic-le.txt \
  --fvp-big lsui-atomic-be.txt --qemu lsui-atomic-qemu-max.txt
```

Assemble `arm64_unprivileged_atomic_probe.S` with the same load addresses
and FVP/QEMU controls as the pair probe. The fixture enables the EL3 MMU and
data caching for the supported runs so the instructions target WB shareable
Normal memory. A read-only mapping checks write-permission faults even
when the comparison mismatches. Its QEMU logs cover the feature-disabled
outcomes.

### ARM64 FEAT_LSUI exclusives

`arm64_unprivileged_exclusive.py` checks the instruction and monitor
pseudocode and the `CTR_EL0.ERG` encoding against Arm's XML. The compiled
probe checks all eight forms, both byte orders, monitor matching and
invalidation, fault priority, status results, and constrained register
overlaps. Its bounded SMT checks cover reservation consumption,
suppression on a fault or NOP, and the ordering edge for a successful
store-release. The native fixture compares LSUI on Arm FVP and ordinary
exclusives on QEMU. The atomics fixture also covers native LSUI
feature-disabled outcomes.

```sh
cargo run --locked -p architectura --no-default-features --features arm64-guest \
  --example arm64_unprivileged_exclusive_probe > arm64-unprivileged-exclusive.csv
python formal/arm64_unprivileged_exclusive.py \
  --arm-archive ISA_A64_xml_A_profile-2026-09.tar.gz \
  --sysreg-archive SysReg_xml_A_profile-2026-09.tar.gz \
  --lifts arm64-unprivileged-exclusive.csv --fvp lsui-exclusive-fvp.txt \
  --qemu exclusive-qemu-max.txt
```

Assemble `arm64_unprivileged_exclusive_probe.S` using the FVP and QEMU
load addresses and controls from the pair probe. Assemble the QEMU
variant with `--defsym=BASELINE=1` to select ordinary exclusives. The
fixture maps a writable virtual alias and a read-only alias of one
physical memory block to compare monitor and permission behavior.

## ARM64 checked pointer arithmetic

`arm64_cpa.py` compares the checked scalar and SVE CPA paths with the Arm
instruction pages and ID and control registers. Its reference probe also
records the address generated by SIMD `LDAPUR` and `STLUR` before guest
translation. Z3 checks the preserved pointer fields, the detection bit,
signed multiplication overflow and the compiled ordered transfer addresses.

```sh
cargo run --locked -p architectura --no-default-features --features arm64-guest \
  --example arm64_cpa_probe > arm64-cpa.csv
python formal/arm64_cpa.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  SysReg_xml_A_profile-2026-09.tar.gz arm64-cpa.csv
```

Assemble `arm64_cpa_probe.S` with `llvm-mc -triple=aarch64 -filetype=obj`.
Link at `0x40200000` and use QEMU `virt`, CPU `max`, and native semihosting.
Pass the output as `--qemu`. For Arm Base RevC AEM FVP, link at
`0x80200000` and use the same platform options as the ordered SIMD fixture
with `cluster0.has_sve=1`. Run with
`cluster0.checked_pointer_arithmetic_support_level` set to 0, 1, and 2, put
`CPA_LEVEL=0`, `CPA_LEVEL=1`, and `CPA_LEVEL=2` before the corresponding
captures in one log, and pass it as `--fvp`.
The FVP fixture also compares the fault address from the two ordered SIMD
forms against the compiled guest's address calculation. The high address
inputs give an address-size fault with the MMU off.

## ARM64 ordinary memory address preparation

`arm64_ordinary_address.py` compares ordinary single and pair transfers
against the Arm A64 operation pseudocode. It checks signed and unsigned
register offsets, pre-indexed and post-indexed writeback, the configured
FP permission, original-SP alignment, and PC-relative literals. An
injected data abort checks suppression of writeback and data effects.
Z3 checks the access and writeback positions from the execution trace.

```sh
cargo run --locked -p architectura --no-default-features --features arm64-guest \
  --example arm64_ordinary_address_probe > arm64-ordinary-address.csv
python formal/arm64_ordinary_address.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  arm64-ordinary-address.csv
```

Assemble `arm64_ordinary_address_probe.S` with `llvm-mc -triple=aarch64
-filetype=obj`. Link at `0x40200000` for QEMU `virt,secure=on`, CPU
`max`, and native semihosting. Pass its output as `--qemu`. For Arm
Base RevC AEM FVP, link at `0x80200000` and use the CPA fixture's three
level settings and log framing. Pass that log as `--fvp`. The fixture
checks fault addresses with the MMU and TBI disabled and checks tagged
writeback with TBI and a valid translation. QEMU 11.1 TCG completed the
four cases with an unaligned SP and SCTLR_EL3.SA set. The verifier reports
these separately. Arm FVP raised the SP alignment faults.
Build the probe with the additional `record` feature and pass
`--routes ENCODING_REPORT PROBE` to check which official encoding
witnesses emit the new address operation.

## ARM64 scalar prefetch

`arm64_prefetch.py` checks the four scalar instruction forms and the shared
`Prefetch` and `Hint_Prefetch` helpers in the Arm XML. The compiled matrix
covers every hint encoding, both CPTA settings, checked base-relative
addresses, literal PC-relative addressing, and the absence of synchronous
faults on a prefetch, including an unaligned SP. The `pcdphint` decoder
feature selects the optional immediate-form intent-to-read hint. The flat
guest ignores the cache effect. A cache-aware embedding can act on the
emitted architectural requests.

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_ordinary_address_probe
python formal/arm64_prefetch.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  target/debug/examples/arm64_ordinary_address_probe qemu.log
```

Assemble `arm64_prefetch_probe.S` and link it at `0x40200000` for the
QEMU AArch64 `virt` machine. The fixture executes all 128 instruction
forms with strict SP alignment enabled and reports whether any trapped.

[Arm PRFM instruction reference](https://developer.arm.com/documentation/ddi0602/2026-03/Base-Instructions/PRFM--literal---Prefetch-memory--literal--?lang=en)

## ARM64 translation maintenance

The TLBI probe drives the checked decoder across the single-register and
paired selector namespaces, including every register field. The checker
compares admitted selectors and feature combinations with Arm AARCHMRS,
then derives the expected operation and ordering controls from the
corresponding system-register XML and A64 helper calls.

```sh
cargo run --locked -p architectura --no-default-features --features arm64,record \
  --example arm64_tlbi_probe > arm64-tlbi.csv
python formal/arm64_tlbi_contracts.py AARCHMRS_OPENSOURCE_A_profile_FAT-2026-09.tar.gz \
  SysReg_xml_A_profile-2026-09.tar.gz ISA_A64_xml_A_profile-2026-09.tar.gz arm64-tlbi.csv \
  --barriers arm64-release-scopes.csv
```

The Z3 obligations compare which in-flight accesses must complete under
ordinary TLBI, explicit nXS, and the EL1 FnXS override. With barrier facts
from the release-scope probe, a two-PE model checks whether a recipient
can use a stale cached entry after the issuing PE publishes completion.
The QEMU fixture checks instruction availability and stage-1
break-before-make sequences on the local CPU.

The access probe exports the compiled TLBI and TLBIP privilege decisions
and selected cache contexts. Z3 compares them with the ordered AARCHMRS
permission rules and the regime redirects in the A64 shared helpers. The
checker also extracts system-instruction ISS fields from the Arm ASL and
verifies all register encodings for both exception classes. The reference
guest bindings verify that trapped instructions report their fault before
applying cache effects.

```sh
cargo run --locked -p architectura --no-default-features --features arm64,record \
  --example arm64_tlbi_access_probe > arm64-tlbi-access.csv
python formal/arm64_tlbi_access.py AARCHMRS_OPENSOURCE_A_profile_FAT-2026-09.tar.gz \
  ISA_A64_xml_A_profile-2026-09.tar.gz SysReg_xml_A_profile-2026-09.tar.gz \
  arm64-tlbi-access.csv
```

For emulator observations, assemble `arm64_tlbi_access_qemu_probe.S` and
link at `0x40200000`. Load it on QEMU `virt,virtualization=on` with native
semihosting. Pass `--qemu` the directory containing the resulting
`tlbi-access-qemu-<cpu>.txt` logs. The fixture checks EL1 traps to EL2
and gates the expected scoped, nXS, fine-grained, and nested trap outcomes
on each model's advertised ID fields.

The domain probe passes scalar and paired operands through the checked
reference lift to a guest binding. It then exports the domain selected
by physical and virtual width, the reserved-register choice, and the
required recipients. The checker verifies the register choices against
the system-register XML and uses Z3 to check recipient selection and
completion for two PEs. The optional QEMU logs show the reserved-register
outcome on CPU models that lack FEAT_TLBID.

```sh
cargo run --locked -p architectura --no-default-features --features arm64-guest \
  --example arm64_tlbi_domains_probe > arm64-tlbi-domains.csv
python formal/arm64_tlbi_domains.py AARCHMRS_OPENSOURCE_A_profile_FAT-2026-09.tar.gz \
  SysReg_xml_A_profile-2026-09.tar.gz arm64-tlbi-domains.csv
```

Pass `--qemu` with the directory of `tlbi-domain-qemu-<cpu>.txt` logs from
the standalone fixture to compare emulator observations.

The Secure recipient probe uses the AARCHMRS regime and VMID operands to
classify every TLBI and TLBIP form. It checks which PEs are required to
process a broadcast when `SCR_EL3.EEL2` differs, and exercises the
optional VMID-zero eviction. It uses Arm IHI 0070 G.b §3.17 and the Secure
VMW definition to check SMMU receipt, VMID matching, CD.ASET, supported
stages, and DSB completion. The SMMU path covers unlocked Secure EL1&0
translation entries. The checker uses Z3 to check stale lookups after
DSB and release/acquire publication.

```sh
cargo run --locked -p architectura --no-default-features --features arm64,record \
  --example arm64_tlbi_secure_probe > arm64-tlbi-secure.csv
python formal/arm64_tlbi_secure.py AARCHMRS_OPENSOURCE_A_profile_FAT-2026-09.tar.gz \
  ISA_A64_xml_A_profile-2026-09.tar.gz SysReg_xml_A_profile-2026-09.tar.gz \
  arm-smmu-ihi0070gb.pdf arm64-tlbi-secure.csv
```

The checker requires `pypdf` to read the official Arm specification.
For QEMU observations, assemble `arm64_tlbi_secure_qemu_probe.S` and link
at `0x40200000`. Load the ELF on PE 0 and set PE 1 to the ELF's entry
address. Use `virt,secure=on,virtualization=on,iommu=smmuv3`, two CPUs,
and native semihosting. A loader write of eight bytes to `0x40100000`
selects the case. Bits 0 and 1 set the issuer and recipient EEL2,
bit 2 selects the local form, and bit 3 reads the SMMU's ID register.
Pass `--qemu` the directory containing the resulting
`tlbi-secure-qemu-<cpu>-<case>.txt` logs. The emulator's SMMU advertised
no broadcast maintenance support, so the positive device cases use the
compiled model and Arm's specification.
[Arm System MMU specification, §3.17](https://documentation-service.arm.com/static/6813b2bbefb0f21122c144c2#page=118)

The entry probe applies invalidations to guest translation and GPT caches.
It checks the level qualifiers against the system-register operation pages.
For by-address TLBI and TLBIP, it enumerates both FEAT_TTL states and every
level-hint value against the granule, descriptor width, and level of the
cached entry. The paired cases include TTL64, hints treated as zero,
and the levels specified by the paired instruction pages independently
of LPA2. The ordering model checks when a pre-existing translation can
still be used after DSB and release/acquire publication.
For range TTL, it follows the level requirements in the register descriptions,
including intermediate entries above the hinted level for all-level forms.
The checker exercises both permitted nXS entry policies and uses the
compiled completion choice in a two-PE model. The probe takes effective
address controls from the guest and decodes the range operands.

```sh
cargo run --locked -p architectura --no-default-features --features arm64,record \
  --example arm64_tlbi_entries_probe > arm64-tlbi-entries.csv
python formal/arm64_tlbi_entries.py AARCHMRS_OPENSOURCE_A_profile_FAT-2026-09.tar.gz \
  SysReg_xml_A_profile-2026-09.tar.gz arm64-tlbi-entries.csv
```

Pass `--qemu` with the directory of `tlbi-entry-qemu-<cpu>.txt` logs from the
standalone fixture for the address and range observations. Include
`tlbi-ttl-qemu-<cpu>.txt` logs from `arm64_tlbi_range_qemu_probe.S` to
compare unhinted, matching, mismatching and reserved scalar level hints
on models both with and without FEAT_TTL. QEMU TCG can evict a level
that a mismatched hint does not require, or flush a wider set for large
mappings. The checked reference guest
bindings in the domain probe also apply entry selection to a cache using
the VM-wide, paired-address, range, and feature-dependent level hint
operands captured by the lift.

The range probe compares compiled scalar, paired and GPT geometry with the
Arm ASL field layout and the alignment clauses in the register descriptions.
It covers every TG, SCALE, NUM and TTL combination and additional cases
around format changes, sign boundaries, and PA limits. For GPT, the current
register descriptions specify a five-bit SIZE field, and the probe covers
all 32 encodings. The shared ASL reads four bits. Z3 checks the range lengths
and the completion obligations immediately inside and outside the compiled
interval.

```sh
cargo run --locked -p architectura --no-default-features --features arm64,record \
  --example arm64_tlbi_ranges_probe > arm64-tlbi-ranges.csv
python formal/arm64_tlbi_ranges.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  SysReg_xml_A_profile-2026-09.tar.gz arm64-tlbi-ranges.csv
```

For emulator observations, assemble `arm64_tlbi_range_qemu_probe.S` with
an AArch64 assembler and link it at `0x40200000`. Load it on QEMU `virt`
with native semihosting and a CPU that advertises FEAT_TLBIRANGE. It probes
two 4 KiB pages inside a range and one page immediately outside each
endpoint. Pass `--qemu` the directory containing the resulting
`tlbi-range-boundary-qemu-<cpu>.txt` logs.

The GPT probe uses the four PA maintenance encodings and checks PE and
SMMU receipt, range and walk-level matching, invalidation of separate and
combined entries, and the fault reporting deadlines. Z3 checks bounded
timelines with a pre-existing access and a later lookup or fault report.
The model distinguishes root fault register visibility at DSB from the
event queue guarantee at CMD_SYNC. It includes cases with no required
recipient, an excluded entry, and barriers with insufficient scope or XS
completion. The inputs include Arm DDI 0615 A.d for GPT cache and ordering
rules and IHI 0070 G.b for SMMUv3. The current Arm system-register XML
supplies the operand layout.

```sh
cargo run --locked -p architectura --no-default-features --features arm64,record \
  --example arm64_tlbi_gpt_probe > arm64-tlbi-gpt.csv
python formal/arm64_tlbi_gpt.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  SysReg_xml_A_profile-2026-09.tar.gz arm-rme-ddi0615ad.pdf \
  arm-smmu-ihi0070gb.pdf arm64-tlbi-gpt.csv
```

To reproduce the QEMU observations, assemble `arm64_tlbi_gpt_qemu_probe.S`
and link at `0x40210000`. Run with `virt,secure=on,virtualization=on`,
`-accel tcg -cpu max,x-rme=on -smp 2`, and native semihosting. Load the ELF
on PE 0 and set PE 1 to `_start`. Set the eight-byte loader value at
`0x40100000` to 0 through 5 in separate runs. Save their output as
`tlbi-gpt-qemu-<case>.txt` and pass their directory as `--qemu`.
QEMU TCG uses a whole-cache flush for the PA range commands. The checker
compares the observed granule protection faults with the required effects.
QEMU's SMMU lacks RME support, so the device deadlines are verified in the
compiled model and Z3.
[Arm GPT cache maintenance](https://documentation-service.arm.com/static/649ae5b238511951cb799288#page=43)
[Arm SMMU broadcast and fault rules](https://documentation-service.arm.com/static/6813b2bbefb0f21122c144c2#page=124)
[QEMU RME support](https://www.qemu.org/docs/master/system/arm/cpu-features.html#rme)

## ARM64 load barriers and discarded atomic results

`arm64_load_barriers.py` checks the A64 instruction XML, the Arm ARM M.a
erratum, and Arm's executable memory-model rules. It exercises decoded
register combinations through the checked lifter and verifies the recorded
read-modify-write, compare-exchange, exclusive-read, and barrier contracts.
Its Z3 model checks the message-passing outcome with DMB LD, DSB LD and full
barriers, with and without a register receiving the old value.

```sh
cargo build --locked -p architectura --features arm64-guest,record,ir \
  --example arm64_semantic_probe
python formal/arm64_load_barriers.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  arm-ddi0487ma-errata.pdf aarch64hwreqs.cat target/debug/examples/arm64_semantic_probe
```

For emulator observations, assemble `arm64_load_barrier_probe.S` and link at
`0x40200000`. Run with `virt,secure=on,virtualization=on`, TCG with
`thread=multi`, two CPUs and native semihosting. Load the ELF onto PE 0 and
set PE 1 to the ELF entry address. Set the eight-byte loader value at
`0x40100000` to 0 through 5 in separate runs. Save the output in
`load-barrier-qemu-<cpu>-<case>.txt` and pass their directory as `--qemu`.
Cases 0 and 3 discard the old value and use a load barrier, cases 1 and 4
retain it and use a load barrier, and cases 2 and 5 discard it and use a full
barrier. The first three cases use DMB and the latter three use DSB. QEMU may
execute more strongly than Arm's minimum ordering guarantees.

[Arm ARM M.a known issues](https://documentation-service.arm.com/static/69aac74fe79f9a1d642aa91f#page=123)
[Arm executable memory model](https://github.com/herd/herdtools7/blob/master/herd/libdir/aarch64/ArmARM-M.d/aarch64hwreqs.cat)

## ARM64 non-temporal pair dependency ordering

`arm64_ldnp_ordering.py` checks the read marker on GPR and SIMD LDNP forms
with normal and overlapping destinations. It contrasts Arm ARM C3.2.5,
which permits a dependent LDNP read to be observed out of order, with
ArmARM-M.d-concurrency, which retains the direct address edge in `dob`.
The bounded Z3 witness includes both interpretations along with independent
ordering through DMB LD or an earlier load-acquire. The Rust ordering helper
uses the chosen rule solely for the direct cause between two explicit reads.

```sh
cargo build --locked -p architectura --no-default-features --features arm64,record,ir \
  --example arm64_semantic_probe
python formal/arm64_ldnp_ordering.py arm-ddi0487md.pdf \
  herdtools7/herd/libdir target/debug/examples/arm64_semantic_probe
```

Use the herdtools7 tag `ArmARM-M.d-concurrency`. The functional
`arm64_ldnp_functional_probe.S` checks the values of the five LDNP variants
in QEMU with a loaded pointer as the address. It uses the QEMU machine
and link address described under AdvSIMD structure access order below.

[Arm ARM C3.2.5](https://support.arm.com/documentation/ddi0487/mb/-Part-C-The-AArch64-Instruction-Set/-Chapter-C3-A64-Instruction-Set-Overview/-C3-2-Loads-and-stores/-C3-2-5-Load-store-non-temporal-pair?lang=en)
[Published dependency ordering rule](https://github.com/herd/herdtools7/blob/635efa2/herd/libdir/aarch64hwreqs.cat#L93-L100)

## ARM64 base bitfield moves

`arm64_bitfield.py` checks the UBFM, SBFM and BFM instruction XML and the
shared DecodeBitMasks definition. For each register width, Z3 compares the
compiled program against the architectural expression for all legal immediate
values and all source and destination values.

```sh
cargo run --locked -p archsem-export -- coverage arm64 > arm64-coverage.json
python formal/arm64_bitfield.py ISA_A64_xml_A_profile-2026-09.tar.gz arm64-coverage.json
```

For emulator observations, assemble `arm64_bitfield_probe.S` and link at
`0x40200000`. Load the ELF onto PE 0 of QEMU's `virt` machine with native
semihosting. The probe executes all 15,360 valid immediate combinations with
two sets of register values. Save each run's output and pass the file paths
with `--qemu`.

## ARM64 AdvSIMD structure access order

`arm64_structured_memory.py` checks the A64 instruction XML and the Arm ARM
M.d precise-exception rule. It compares checked-lift reference traces with
the architectural element layout, including an injected fault at each
scheduled access. Z3 checks the mapping between registers, lanes and memory
offsets for every decoded arrangement. The fault traces cover the sequential
reference execution. The fault footprint and exceptional CFG retain the full
group of store accesses, including the reported faulting element when it may
split into multiple units. The SMT model checks that faulting units retain
their prior values and that a nonfaulting unit can take a value outside the
original or authored pair. The compiled reference probe exercises both
observed outcomes for a page-crossing store and checks that they share the
same architectural relation.

On a faulting load the reference execution identifies the complete AdvSIMD
destination list, including register-list wrap, and keeps base writeback at
the checkpoint. The probe checks the handler inputs in register SSA with the
full register file and executes the same exceptional edges with the complete
2,048-bit Z backing.

```sh
cargo build --locked -p architectura --features arm64-guest,ir \
  --example arm64_structured_memory_probe
python formal/arm64_structured_memory.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  arm-ddi0487md.pdf target/debug/examples/arm64_structured_memory_probe
```

For emulator observations, assemble `arm64_structured_memory_probe.S` and
link at `0x40200000`. Load the ELF onto PE 0 of QEMU's
`virt,secure=on,virtualization=on` machine with native semihosting. The probe
executes 18 load and store forms at seven distances from an unmapped page. It
reports ESR, FAR, base writeback, memory bytes, and register values. Save each
run's output and pass its file path with `--qemu`.
For Arm FVP, assemble with `-defsym FVP=1`, link at `0x80200000` and load
the image on cluster 0 CPU 0 of Base RevC AEMvA. Save the semihosting output
between `FVP_BEGIN` and `FVP_DONE=0` markers and pass its path with `--fvp`.
Assemble again with `-defsym UNALIGNED_CUTS=1` for element accesses that
straddle the page boundary. Include both logs to compare destination registers
and writes to the accessible portion of a faulting logical element. The
destination check replays the observed Arm FVP checkpoint and QEMU TCG
completed-load outcomes for this little-endian fixture. In QEMU, contiguous
multiple-structure reads may be combined into eight-byte transfers, and
interleaved loads expose the completed lanes.

[Arm A-profile architecture manual, section D1.4.1.4](https://support.arm.com/documentation/ddi0487/md/)
[Arm A64 instruction data](https://support.arm.com/documentation/109389/)
[QEMU AArch64 translator](https://github.com/qemu/qemu/blob/master/target/arm/tcg/translate-a64.c)

### ARM64 full-width Z register writes

`arm64_wide_registers.py` checks the indexed LD4 operation and V register
accessor against Arm's A64 XML. It lowers the compiled, checked-lift proof
artifact to Z3 and checks that both `SVEZEROUPPER` choices are reachable,
every observed term is defined, each of the four 2,048-bit destination
values has the specified lane and upper bits, and base writeback advances by
32 with ordinary address arithmetic and CPA disabled. The proof covers all
16 architectural vector lengths and both permitted outcomes above the active
length.

The driver also uses Z3 to find a counterexample to an indexed LD4
implementation that incorrectly clears bit 2047 above the active length.
It serializes and re-imports the witness through the checked JSON and RON
instruction validation schema. The importer retains all 32 limbs and
rejects a modified high bit, a truncated value, and an unsupported wide
multiplication.

`ExprFactDb::known_bits` and `known_bits_under` report full-width known-zero
and known-one masks on defined inputs. Z3 verifies 12 masks from the
compiled program, covering the four LD4 destinations with no branch
condition, with `SVEZEROUPPER` true, and with `SVEZEROUPPER` false at a
512-bit active vector length. The fixed-width `ExprFactDb::facts` query
continues to provide known bits and unsigned ranges through 512 bits.

```sh
cargo build --locked -p architectura --features arm64-guest,ir,serde \
  --example arm64_structured_memory_probe
python formal/arm64_wide_registers.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  target/debug/examples/arm64_structured_memory_probe
```

For emulator observations, assemble `arm64_wide_register_probe.S` and link
at `0x40200000`. Load it onto PE 0 of QEMU's
`virt,secure=on,virtualization=on` machine with TCG,
`-cpu max,sve-max-vq=16`, and native semihosting. The probe checks all bytes
of each Z register with a 2,048-bit active vector length. QEMU TCG
`v11.1.0-12130-ge470268ff4` retains bits 2047 through 128 after the indexed LD4. The Arm V
accessor zero-extends to the active vector length even when
`SVEZEROUPPER` is false. Pass the semihosting output with `--qemu` to record
the emulator observation alongside the formal result.

[Arm A64 instruction data](https://support.arm.com/documentation/109389/)
[QEMU AArch64 indexed load translator](https://github.com/qemu/qemu/blob/master/target/arm/tcg/translate-a64.c#L4372-L4408)

### ARM64 SVE predicated integer division

`arm64_sve_division.py` checks the A64 instruction XML and Z register
accessor for SDIV, SDIVR, UDIV, and UDIVR. The compiled probe lifts all eight
32-bit and 64-bit lane forms and supplies a successful SVE access with
symbolic vector length. Z3 checks definedness and the result of every stored
lane for all architectural vector lengths, all governing predicates,
and both `SVEZEROUPPER` choices. The reference checks zero divisors, signed
overflow, truncation toward zero, reversed operands, and inactive-lane
merge. It proves the identities for divisors one and signed minus one
separately and represents general division identically on both sides of
the lane equations.

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64,symex,serde --example arm64_sve_division_probe
python formal/arm64_sve_division.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  target/debug/examples/arm64_sve_division_probe
```

For emulator observations, assemble `arm64_sve_division_probe.S` and link
at `0x40200000`. Load it onto PE 0 of QEMU's
`virt,secure=on,virtualization=on` machine with TCG,
`-cpu max,sve-max-vq=16`, and native semihosting. The probe compares all
384 lanes of the eight forms with scalar division and predicate merge at
VL=2048. Pass the semihosting output with `--qemu`.

[Arm A64 instruction data](https://support.arm.com/documentation/109389/)

### ARM64 SVE COMPACT

`arm64_sve_compact.py` checks the A64 instruction XML for all four lane
widths and the SME2.2-dependent streaming access rule. The compiled probe
checks base-SVE and SME2.2 access, the separate SVE2.2 capability for B/H,
and unchanged destination state on denied access. It checks all four
widths at VL=2048 through the concrete reference, including packed data
crossing each 512-bit storage boundary. Z3 verifies 90 lane equations and
eight each for upper storage and definedness at VL=128 and 256, with
arbitrary predicates, source registers, and prior destination contents.
Rust callers configure standalone SVE2.2 with
`Bindings::with_sve2p2`. C and C++ callers can use
`archsem_machine_bind_arm64_sve2p2` and `bind_arm64_sve2p2`, respectively.

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest,symex,serde --example arm64_sve_compact_probe
python formal/arm64_sve_compact.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  target/debug/examples/arm64_sve_compact_probe
```

For emulator observations, assemble `arm64_sve_compact_probe.S` and link
at `0x40200000` for QEMU's `virt,secure=on,virtualization=on` machine with
TCG, `-cpu max,sve-max-vq=2,sme=on`, and native semihosting. The baseline
profile checks S/D compaction at VL=256, undefined-instruction exceptions on
B/H, and the SME access trap while streaming without FA64. Link at
`0x80200000` for Arm Base RevC AEMvA FVP. Select SVE2.2 with
`cluster0.sve.has_sve2=1` and `cluster0.sve.sve2_version=2`, or SME2.2
with `cluster0.sve.has_sme2=1` and `cluster0.sve.sme2_version=2`, in
addition to the respective base features. Fast Models 11.30.27 checks B/H
results with SME disabled in the standalone SVE2.2 profile and while
streaming without FA64 in the SME2.2 profile. Pass the semihosting captures
with `--qemu` and `--fvp`.

[Arm A64 instruction data](https://support.arm.com/documentation/109389/)

### ARM64 SVE EXPAND

Pass `--expand` to the COMPACT verifier above. It checks
Arm's EXPAND decoding and streaming access pseudocode. The compiled probe
uses P7 and covers all four element widths, the SVE2.2/SME2.2 access rule,
unchanged destination state on denied access, and cross-chunk lane placement
at VL=2048. The Z3 specification selects each active destination's source
lane by counting the prior active predicate elements. At VL=128 and 256,
it verifies 90 lane equations, including inactive-lane zeroing, eight for
the upper-storage choice, and eight for definedness.

Assemble `arm64_sve_expand_probe.S` and use the same QEMU and FVP machine
setup and link addresses as COMPACT. The QEMU baseline reports undefined
instruction exceptions for all four widths. Arm Base RevC AEMvA Fast
Models 11.30.27 executes all four widths with aliased source and destination
at VL=256 with SVE2.2 and SME disabled, and at SVL=256 while streaming with
SME2.2. Pass the semihosting captures with `--qemu` and `--fvp`.

[Arm A64 instruction data](https://support.arm.com/documentation/109389/)

### ARM64 SVE bit permutations

`arm64_sve_bit_permute.py` checks the A64 instruction XML for `BEXT`, `BDEP`,
and `BGRP`. The compiled probe verifies feature denial before the access
trap, destination preservation on denied access, and results at VL=2048
and SVL=256 on all twelve decoded forms. At VL=128, Z3 checks the first live
lane and the full upper-storage choice and definedness. All data bits are
arbitrary. For H, S, and D lanes, the checked masks use the low eight bits.

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest,symex,serde --example arm64_sve_bit_permute_probe
python formal/arm64_sve_bit_permute.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  target/debug/examples/arm64_sve_bit_permute_probe
```

Assemble `arm64_sve_bit_permute_probe.S` and use the same QEMU and FVP
machine setup and link addresses as COMPACT. QEMU TCG's `max` executes all
widths outside streaming mode. With `SMCR_EL3.FA64` initially clear it
reports the streaming access trap, then executes all widths after FA64
is enabled. Arm Base RevC AEMvA Fast Models 11.30.27 exposes the switches
`cluster0.sve.has_sve2_bit_perm` and `cluster0.sve.has_ssve_bit_perm`.
It reports undefined instructions when the first is clear and executes
all widths while streaming with both enabled and FA64 clear. Pass the
semihosting captures with `--native`.

Rust callers configure both feature bits through `Bindings::with_bit_permute`.
C and C++ expose `archsem_machine_bind_arm64_bit_permute` and
`bind_arm64_bit_permute`, respectively.

[Arm A64 instruction data](https://support.arm.com/documentation/109389/)

## ARM64 AdvSIMD structure access checks

`arm64_structured_access.py` checks the guard ordering in Arm's instruction
and shared pseudocode XML. It compares compiled reference traces across
FP permission, streaming mode, FA64, SP alignment and an injected data
abort. The reference checks that an early exception has an empty state
delta and that the access guard precedes the scalable-vector write hook.
Z3 checks the priority relation and unchanged base on each fault branch.

```sh
cargo build --locked -p architectura --features arm64-guest,ir \
  --example arm64_structured_memory_probe
python formal/arm64_structured_access.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  SysReg_xml_A_profile-2026-09.tar.gz target/debug/examples/arm64_structured_memory_probe
```

For emulator observations, assemble `arm64_structured_access_probe.S` and
use the same QEMU and FVP machine setup and link addresses as the preceding
probe. It reads the implementation's SME and FA64 feature bits, then varies
the EL3 controls around each transfer. Pass the semihosting logs with
`--qemu` and `--fvp`. To cover streaming on FVP, enable
`cluster0.has_sve=1` and `cluster0.sve.has_sme=1`. Run with
`cluster0.sve.has_sme_fa64=1` as well to cover both FA64 settings in SMCR_EL3.
Arm FVP implements the SCTLR.SA check. The QEMU TCG
translator omits it. The guest can select either concrete behavior through
`MemoryPolicy.enforce_sp_alignment`. FP trap routing and its optional
syndrome come from the guest binding.

[Arm A64 structured-load pseudocode](https://support.arm.com/documentation/111108/2026-03/SIMD-FP-Instructions/LD1--multiple-structures---Load-multiple-single-element-structures-to-one--two--three--or-four-registers-)
[Arm stack-pointer alignment pseudocode](https://support.arm.com/documentation/ddi0602/2024-12/Shared-Pseudocode/aarch64-functions-memory?lang=en)
[QEMU TCG stack-pointer alignment hook](https://github.com/qemu/qemu/blob/master/target/arm/tcg/translate-a64.c#L1699)

## ARM64 AdvSIMD structure checked pointer arithmetic

`arm64_structured_cpa.py` checks the structured `AddressIncrement` and
post-index `AddressAdd` call sites in the Arm A64 XML. Z3 discharges the
64-bit address reconstruction and poison-bit obligations. The compiled
probe exercises both constrained-unpredictable increment choices, the
effective CPTA setting, wraparound, and the absence of base writeback
when a member faults. Reference traces retain the original arithmetic
footprint. The guest translation adapter receives the selected address.

```sh
cargo build --locked -p architectura --features arm64-guest,ir \
  --example arm64_structured_memory_probe
python formal/arm64_structured_cpa.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  target/debug/examples/arm64_structured_memory_probe qemu.log fvp.log
```

Assemble `arm64_structured_cpa_probe.S` and use the same semihosting setup
and link addresses as the preceding structured probes. The native cases
observe register post-index forms for `LD1`, `ST1`, and an SP-based `LD1`.
Run the FVP with `cluster0.checked_pointer_arithmetic_support_level` set
to 0, 1, and 2. QEMU CPU models that expose no CPA report the unchecked
writeback. The compiled and SMT checks cover the selectable per-member
increment behavior at the tag-byte boundary. Re-lift older saved requests
before using the checked option so every transfer carries its member offset.

`arm64_structured_cpa_bytes_probe.S` maps the last upper EL1 page and first
lower EL1 page to distinct Normal backing pages. It observes checked
writeback, successful transfers across both pages, and precise faults with
no writeback. Link it at the same addresses and pass the logs through
`--native-byte`. FVP with effective CPTA used an unchecked increment for
the crossing data bytes and checked addition for writeback. Across a later
translation fault, FVP wrote the upper-page prefix and QEMU left it unchanged.
The structured store fault contract allows both observations.

`arm64_structured_bytes.py` checks the shared Mem pseudocode and the nested
increment in the compiled structured byte probe. It covers byte order,
alignment, LSE2 granularity, both Device-page outcomes, and allocation-tag
status before and after a later byte faults. Its store checks distinguish
the raw member footprint, effective virtual address, and translated backing.

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_structured_bytes_probe
python formal/arm64_structured_bytes.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  target/debug/examples/arm64_structured_bytes_probe
```

### ARM64 structured Device translations

The concrete ASIMD guest takes typed Normal or Device attributes from its
translation callback. Within a translated stage, Device alignment precedes
permission checks. Normal mappings can use allocation tag checking. The
embedding provides walk faults, earlier-stage results, and peripheral effects.
Device locations can opt into supported unaligned accesses, and the same
DEVPAGE2 choice controls later bytes of an unaligned element.

```sh
python formal/arm64_structured_device.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  target/debug/examples/arm64_structured_bytes_probe qemu.log fvp.log
```

Assemble `arm64_structured_device_probe.S`, link at `0x40200000` for QEMU
or `0x80200000` for Arm Base RevC AEM FVP, and use native semihosting.
The fixture runs at EL1 with Normal, Device, read-only Device, and unmapped
pages. The QEMU `max` run allowed both Normal-to-Device accesses. Base RevC
FVP raised an Alignment fault on the first Device byte of both accesses.
Both models agreed on same-page Device alignment, permission priority, and
early alignment before translation when SCTLR_EL1.A was set.
[Arm alignment rules](https://support.arm.com/documentation/ddi0487/md/-Part-B-The-AArch64-Application-Level-Architecture/-Chapter-B2-The-AArch64-Application-Level-Memory-Model/-B2-8-Alignment-support/-B2-8-2-Alignment-of-data-accesses)

`arm64_structured_cpa_capi.cpp` exercises the public flat C interface using
its C++ header. It checks the byte addresses reported by completed stores,
both byte orders, strict alignment faults, and full-width Z reads. Build the
`archsem-capi` library, compile the fixture against `archsem.hpp` and the
library, and run it with the built shared library on the loader's path.

[Arm A64 instruction data](https://support.arm.com/documentation/109389/)
[Arm architecture reference manual](https://developer.arm.com/documentation/ddi0487/)

## ARM64 AdvSIMD structure allocation tags

`arm64_structured_tags.py` checks the tag eligibility and PAN descriptor
in the Arm instruction XML and checks permission and MTE admission
against the compiled flat reference adapter. The probe configures
guest translation through `AsimdMemoryPolicy`, with permission faults
before tag checks. It exercises both implementation-defined streaming
settings, matching and mismatched tags, and a mismatch at a later member.
The asynchronous cases exercise TCF across exception levels, EL0 under
the EL2 host regime, asymmetric read and write behavior, and TF0/TF1
selection by virtual address. They check sticky status across DMB,
DSB ST, DSB LD, and ITFSB-controlled exception entry.

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_structured_tags_probe
python formal/arm64_structured_tags.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  target/debug/examples/arm64_structured_tags_probe \
  --register-xml SysReg_xml_A_profile-2026-09.tar.gz
```

For the native comparison, assemble `arm64_structured_tags_probe.S`,
link at `0x40200000`, and load it on PE 0 of QEMU's
`virt,secure=on,virtualization=on,mte=on` machine with the `max` CPU
and native semihosting. Pass its output with `--qemu`. The native fixture
compares matching and mismatched tags on X and SP forms, with and without
streaming when FA64 is implemented. QEMU TCG keeps these checks in
streaming mode. The comparison covers status and writeback. The reference
adapter checks tags per architectural member, and the precise-fault
relation retains the original tagged virtual footprint.

Build the same native fixture with `-DASIMD_ASYNC_TAG_PROBE` and pass its
output with `--qemu-async` to compare synchronous exits, writeback, data
bytes and `TFSR_EL3` after DSB LD in asynchronous and asymmetric modes.
The concrete adapter's asynchronous reports are pending until the guest
embedding passes a synchronization event for an accessible status
register. The embedding uses the status accessors for system-register
reads and writes and handles exception delivery.
[Arm abort pseudocode](https://support.arm.com/documentation/111108/2026-03/Shared-Pseudocode/aarch64-exceptions-aborts),
[Arm asynchronous tag-fault synchronization correction](https://documentation-service.arm.com/static/67f9108c725ab804652e87d0#page=75).

### ARM64 checked unaligned AdvSIMD elements

The compiled byte probe crosses from the upper virtual address range into
the lower one with an unaligned 64-bit LD1 or ST1 lane. The guest translation
maps the ranges to disjoint backing locations. The probe checks the two byte
orders, checked pointer poisoning, alignment before translation, both
DEVPAGE2 choices, exact reference progress before a later fault, and the
asynchronous tag status of completed bytes. The formal driver independently
checks the Arm Mem byte fallback and AddressIncrement source.

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_structured_bytes_probe
python formal/arm64_structured_bytes.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  target/debug/examples/arm64_structured_bytes_probe
```

[Arm A64 instruction data](https://support.arm.com/documentation/109389/)

## ARM64 explicit release and acquire ordering

`arm64_release_acquire.py` compares direct edges from checked A64 lifts
with the explicit data-access clauses of `bob` in ArmARM-M.d-concurrency.
It checks that RCpc and RCsc acquire both order later accesses and that
only RCsc acquire gets the direct edge from an earlier store-release.
It also checks that release scoping can remove the prior-to-release cause
while retaining a following-acquire cause for the same pair. The bounded
store-buffering and message-passing models add their own communication edges.

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64,record,ir --example arm64_release_scope_probe
python formal/arm64_release_acquire.py aarch64hwreqs.cat \
  ISA_A64_xml_A_profile-2026-09.tar.gz target/debug/examples/arm64_release_scope_probe
```

For two-PE QEMU observations, assemble `arm64_release_acquire_probe.S`
and link at `0x40200000`. Pass `--qemu QEMU_BINARY ELF` to run the ordinary,
RCsc, RCpc, and RCsc with DMB variants. A QEMU build containing the upstream
RCsc repair can also pass `--expect-rcsc`. The QEMU repair adds a stronger
barrier that can suppress the permitted RCpc witness as well.

[Arm Barrier-ordered-before model](https://github.com/herd/herdtools7/blob/635efa2/herd/libdir/aarch64hwreqs.cat#L127-L138)
[QEMU RCsc ordering repair](https://github.com/qemu/qemu/commit/9567b4d2c3)

## ARM64 direct ordering across data and tags

`arm64_ordering_projection.py` combines the checked lift's address-dependency
profile, release scope, acquire/release class and DMB or DSB access class.
It checks each cause before forming their union. An implicit allocation-tag
read qualifies as a prior read for DMB LD and DSB LD even when the atomic
discards its old data value. DSB ST orders a later read after a prior store.
DMB ST orders a later store in the same position.

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64,record,ir --example arm64_release_scope_probe
python formal/arm64_ordering_projection.py aarch64hwreqs.cat aarch64deps.cat \
  AArch64Sem.ml target/debug/examples/arm64_release_scope_probe
```

Use the files from the same ArmARM-M.d-concurrency release. For emulator
observations, assemble `arm64_release_acquire_probe.S` and
`arm64_ordering_tag_probe.S` and link each at `0x40200000`. Pass
`--qemu QEMU_BINARY BARRIER_ELF --qemu-tag-fixture TAG_ELF`. The two-PE
fixture compares DMB ST, DSB ST and DSB SY. QEMU TCG lowers DMB ST and DSB ST
to the same barrier and can admit an outcome forbidden by Arm for DSB ST.
The tag fixture checks that a mismatched tag still faults on `SWP XZR` and
that the matching-tag operation writes data. The SMT model checks the tag
ordering edges.

[Arm DSB ordering clauses](https://github.com/herd/herdtools7/blob/635efa2/herd/libdir/aarch64hwreqs.cat#L66-L73)
[Arm address-dependency clauses](https://github.com/herd/herdtools7/blob/635efa2/herd/libdir/aarch64deps.cat#L66-L70)
[QEMU DMB and DSB lowering](https://github.com/qemu/qemu/blob/master/target/arm/tcg/translate-a64.c)

`arm64_asimd_observations.py` checks the concrete ASIMD guest's observed
tag reads, including the read that leads to a synchronous fault, suppressed
checks, unavailable allocation tags, and completed bytes around a split
fault. It feeds valid observed tag reads into the direct ordering projection.
The proof uses the checked atomic's explicit `NoRet` classification separately
from the implicit tag read.

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest,ir --example arm64_structured_tags_probe \
  --example arm64_release_scope_probe
python formal/arm64_asimd_observations.py shared_pseudocode.xml aarch64hwreqs.cat \
  aarch64deps.cat AArch64Sem.ml target/debug/examples/arm64_structured_tags_probe \
target/debug/examples/arm64_release_scope_probe
```

## ARM64 resolved local dependencies

`arm64_dependencies.py` compares compiled dependency causes with the
explicit-access and allocation-tag clauses of ArmARM-M.d-concurrency.
It supplies resolved address, data and conditional-branch provenance and
the `same-loc` relation over distinct memory effects. The probe checks the
local read and write successors, including overlapping footprints and
intervening writes. It also checks the causes that compose an address or
data dependency with a successor. `lmrs` itself supplies dependency
provenance for the composed rule.

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64,record,ir --example arm64_dependency_probe
python formal/arm64_dependencies.py aarch64deps.cat aarch64hwreqs.cat aarch64util.cat \
  target/debug/examples/arm64_dependency_probe
```

For functional QEMU observations, assemble `arm64_dependency_probe.S`,
link at `0x40200000`, and pass `--qemu QEMU_BINARY ELF`. It executes the
address-dependent loads, branch-controlled data store and same-location
accesses. The SMT model checks the ordering causes.

[Arm dependency relations](https://github.com/herd/herdtools7/blob/635efa2/herd/libdir/aarch64deps.cat#L48-L71)
[Arm dependency-ordered-before clauses](https://github.com/herd/herdtools7/blob/635efa2/herd/libdir/aarch64hwreqs.cat#L92-L101)

## ARM64 memory observations and coherence

`arm64_observation.py` compares the Rust candidate checker with the pinned
ArmARM-M.d-concurrency model. Give the candidate a reads-from source for
each observed byte or allocation tag, coherence order for the writes to
each location, and the resolved single-copy atomic classes. The checker
combines these relations with checked instruction effects and supplied
provenance. It checks ordered-before cycles, same-location visibility,
and the intervening-write constraint for matched atomic accesses. The
SMT model enumerates the corresponding finite outcome sets independently.

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64,record --example arm64_release_scope_probe
python formal/arm64_observation.py herd/libdir/aarch64.cat \
  target/debug/examples/arm64_release_scope_probe
```

For native comparisons, assemble `arm64_observation_probe.S`, link it at
`0x40200000`, and pass `--qemu QEMU_BINARY ELF`. It runs release/acquire
message passing, two reads of a location with two ordered writes, and two
competing atomic byte exchanges. Existing histogram logs can also be
passed after the probe argument. The checker works from resolved accesses.
Translation and instruction-fetch ordering accept their own resolved relations.

[Arm observed-by and visibility clauses](https://github.com/herd/herdtools7/blob/635efa2/herd/libdir/aarch64.cat#L89-L157)

`arm64_observation_search.py` supplies known byte and tag values while
leaving reads-from and per-location coherence order open. It compares the
bounded search with both exhaustive candidate evaluation and symbolic
outcomes. The compiled probe returns a witness, reports a fully exhausted
search, or reports the resource limit reached. It retains distinct writes
even when they have equal values.

```sh
python formal/arm64_observation_search.py herd/libdir/aarch64.cat \
  target/debug/examples/arm64_release_scope_probe
```

Pass the same `--qemu QEMU_BINARY ELF` options to infer witnesses from the
native fixture's observed values.

## ARM64 translation observation and invalidation ordering

`arm64_translation_observation.py` compares the Rust visibility graph with
finite relational interpretations of ArmARM-M.d `TTD-obs`, `TLBI-ob`,
`tr-ib`, and the translation cases of the DSB, DMB, IFB, and enhanced
translation synchronization rules. It checks sorted candidate relations,
atomic hardware-update interference, and the role of virtual alias and
translation-context matches. Z3 checks the boolean compositions of the
invalidation and fault rules. The verifier checks the hashes of the six
Arm M.d CAT inputs. It also checks the separate break-before-make warning
against cases with missing ordering, invalidation scope, or break values.

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64,record --example arm64_release_scope_probe
python formal/arm64_translation_observation.py herd/libdir/aarch64/ArmARM-M.d \
  target/debug/examples/arm64_release_scope_probe
```

The checker takes one resolved orientation per invalidation and descriptor
read pair. The guest supplies the operand and scope match, the virtual
alias and context relations, and the IFB points for its configured exception
synchronization policy. The walk adapter supplies the physical bytes and
intrinsic edges for a captured descriptor read. The candidate search can
choose byte reads-from and coherence with the translation relations fixed.
An observed walk supplies concrete descriptor bytes. Inferring all possible
concurrent descriptor values and TLB reuse requires additional modeling.
The break-before-make checker takes the descriptor changes that require
the sequence, their invalid or access-flag-clear intermediate effects, and
the invalidation scope. It looks for the ordered witness in the same graph.

The native runner checks the old mapping, the level-3 fault during the
break, the neighboring mapping, and the new mapping on a second PE.
It validates fault origin and syndrome using QEMU's trace. Pass its JSON
report as `--native-report` to compare the matching resolved phase sequence.

```sh
python formal/arm64_tlbi_ordering_native.py --json tlbi-ordering-native.json
python formal/arm64_translation_observation.py herd/libdir/aarch64/ArmARM-M.d \
  target/debug/examples/arm64_release_scope_probe --native-report tlbi-ordering-native.json
```

[Arm AArch64 application-level memory model B2.3](https://support.arm.com/documentation/ddi0487/md/-Part-B-The-AArch64-Application-Level-Architecture/-Chapter-B2-The-AArch64-Application-Level-Memory-Model/-B2-3-Ordering-requirements-defined-by-the-formal-concurrency-model?lang=en)
[Arm M.d executable model](https://github.com/herd/herdtools7/tree/635efa2/herd/libdir/aarch64/ArmARM-M.d)
[Arm break-before-make sequence, D8.17.1](https://developer.arm.com/documentation/ddi0487/md)

### ARM64 TLBI-after orientation search

`arm64_tlbi_order_candidates.py` compares the compiled bounded search with
Z3 over eligible descriptor and invalidation pairs. The search keeps the
eight bytes of a descriptor in one orientation. It rejects choices that
reverse a local-hardware requirement and preserves the candidate budget
across coherence, reads-from, and invalidation choices. With `--scope-probe`,
it compares eligibility for resolved Non-secure EL1&0 stage-1 leaves across
VA, ASID, VMID tagging, shareability, domain, nXS, and completing DSB choices.

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest,record --example arm64_release_scope_probe \
  --example arm64_tlbi_entries_probe
python formal/arm64_tlbi_order_candidates.py herd/libdir/aarch64/ArmARM-M.d \
  target/debug/examples/arm64_release_scope_probe \
  --scope-probe target/debug/examples/arm64_tlbi_entries_probe
```

[Arm TLBI-after enumeration](https://github.com/herd/herdtools7/blob/635efa2/herd/libdir/aarch64/ArmARM-M.d/enumerations.cat)

## ARM64 instruction-fetch ordering

`arm64_fetch_ordering.py` compares the checked instruction-fetch projection
with the Arm ARM M.d CAT artifact and the September 2026 register XML. It
checks fetch program order, instruction-internal data and control, and
resolved explicit dependencies through ISB and exception boundaries.
FEAT_ExS and SCTLR.EIS/EOS select the context-synchronization policy.
The CAT also retains an instruction-fetch barrier effect on non-SVC
exception entries with EIS clear.

The projection takes resolved candidate directions for matching fetches
and IC operations, matching writes and DC operations, and coherence
after a fetch. Fetch-to-IC can order an earlier fetch through DSB or an
instruction-fetch barrier. IC-to-fetch can order maintenance through an
overwritten instruction, with the effective IDC and DIC values deciding
which maintenance edges are required. The verifier compares direction,
endpoint, and each intermediate witness. It checks symbolic exclusion
and policy implications with Z3.
[Arm ARM M.d concurrency model](https://support.arm.com/documentation/ddi0487/md/-Part-B-The-AArch64-Application-Level-Architecture/-Chapter-B2-The-AArch64-Application-Level-Memory-Model/-B2-3-Ordering-requirements-defined-by-the-formal-concurrency-model?lang=en)
[Arm ARM M.d CAT source](https://github.com/herd/herdtools7/tree/635efa2/herd/libdir/aarch64/ArmARM-M.d)

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64,record,ir --example arm64_fetch_ordering_probe
clang --target=aarch64-none-elf -c \
  architectura/tests/reference/fixtures/arm64_fetch_ordering_probe.S -o fetch.o
ld.lld -Ttext=0x40200000 fetch.o -o fetch.elf
python formal/arm64_fetch_ordering.py --cat /path/to/ArmARM-M.d \
  --sysregs SysReg_xml_A_profile-2026-09.tar.gz \
  --probe target/debug/examples/arm64_fetch_ordering_probe \
  --qemu /path/to/qemu-system-aarch64 --elf fetch.elf
```

The optional emulator probe observes EL1 SVC entry and ERET, and verifies
the updated instruction after DC CVAU, DSB, IC IVAU, DSB, and ISB. Its six
TCG CPU models cover the three hardware cache profiles. The compiled CAT
comparison covers the ExS cases and instruction-fetch ordering edges.

## ARM64 MOPS intrinsic ordering

`arm64_mops_order.py` checks the same-virtual-address read-to-write
dependency inside a dynamic Memory Copy instruction. The reference guest
reports byte accesses within each opaque stage, including attempted faults,
their virtual addresses before translation, and traversal offsets. The
offset identifies the source byte of a copy independently of the ordering
edge. The compiled probe checks forward and backward copies, distinct VAs
aliasing to the same PA, pointer tags, injected read and write faults, and
rejection of a trace over the event budget before the service starts. Its
`--ordering-edges` output binds each byte access to a dynamic instruction
and invocation. The verifier compares the resulting edge set with C25582.

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_mops_trace_probe
python formal/arm64_mops_order.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  arm64-encoding-audit.json target/debug/examples/arm64_mops_trace_probe
```

For emulator observations, assemble `arm64_mops_trace_probe.S`, link at
`0x40200000`, and load it on PE 0 of QEMU's
`virt,secure=on,virtualization=on` machine with native semihosting. For Arm
FVP Base RevC AEMvA, link at `0x80200000` and use native semihosting on
cluster 0 CPU 0. Pass the log files after the probe argument. Emulator runs
validate completed byte values and register state. The bounded SMT model
checks the ordering relation.

[Arm erratum C25582](https://support.arm.com/documentation/102105/md-00/Arm-Architecture-Reference-Manual-for-A-profile-architecture/C25582?lang=en)

## ARM64 encoding-index audit

`arm64_encoding_audit.py` reads Arm's A64 XML encoding index, combines its
class diagrams and row selectors, and sends candidate instruction words to
the compiled decoder and checked lift. It enumerates the variable bits of
small encodings and samples deterministic candidates for larger ones. It
stops on the first successful witness for each row. The report retains
the Arm row, feature predicate, instruction word, decoder identity, and lift
result. A successful witness establishes a concrete route for that row. A
rejected row needs review against the instruction's decode constraints and
documented aliases before it can establish a coverage gap.

```sh
cargo build --locked -p architectura --features arm64,record,ir \
  --example arm64_semantic_probe
python formal/arm64_encoding_audit.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  target/debug/examples/arm64_semantic_probe --report arm64-encoding-audit.json
```

On Windows, pass `target/debug/examples/arm64_semantic_probe.exe`.

## ARM64 event and wait hints

`State.hints` enables the reference PE's Event Register and resolved WFx
policy. A set Event Register is consumed before WFE can trap. WFI checks
the effective pending-interrupt state before consulting the wait resolver,
and preserves the Event Register. SEVL latches the local event. SEV does
the same and notifies the embedding to signal the other PEs. YIELD can
notify the scheduler and retains its instruction form.

The default wait policy chooses immediate completion for an empty wait.
The embedding can supply a typed resolved outcome, including a restartable
trap with its syndrome or an event wakeup with a configurable latch
retention choice. The embedding owns exception routing and entry, TWED
delays, low-power scheduling, and timer and interrupt sources. Event
notifications carry only event state. Use the architecture's
separate memory-ordering operations for inter-PE publication.
[Arm WFE instruction](https://support.arm.com/documentation/ddi0602/2026-09/Base-Instructions/WFE--Wait-for-event-?lang=en)
[Arm concurrency model scope](https://support.arm.com/documentation/ddi0487/md/-Part-B-The-AArch64-Application-Level-Architecture/-Chapter-B2-The-AArch64-Application-Level-Memory-Model/-B2-3-Ordering-requirements-defined-by-the-formal-concurrency-model?lang=en)

With the optional FEAT_WFxT service, WFET and WFIT compare the effective
virtual count with the unsigned absolute deadline supplied by the source
register. WFET consumes a pending event before sampling the counter, and
WFIT bypasses sampling when an interrupt is pending. An expired deadline
retires before trap or suspension resolution. The timed resolver receives
the future deadline and sampled count. The embedding can use these to
schedule a wakeup and resolve traps. QEMU completes WFET early for a
pending interrupt, an optional policy the resolver can select using the
effective pending-interrupt state. The service also accepts the resolved
halted-debug choice to execute as a NOP before either fast path. A trapped instruction includes the
timed-wait type, register-valid bit, and encoded source register in ESR.
[Arm WFET instruction](https://support.arm.com/documentation/ddi0602/2026-09/Base-Instructions/WFET--Wait-for-Event-with-Timeout-?lang=en)
[Arm WFIT instruction](https://support.arm.com/documentation/ddi0602/2026-09/Base-Instructions/WFIT--Wait-for-Interrupt-with-Timeout-?lang=en)

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_event_hints_probe
python formal/arm64_event_hints.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  target/debug/examples/arm64_event_hints_probe --qemu event-hints-qemu.log \
  --qemu-timed timed-hints-qemu.log
```

For the native comparison, assemble `arm64_event_hints_probe.S`, link
at `0x40200000`, and load it on PE 0 of QEMU's
`virt,secure=on,virtualization=on` machine with the `max` CPU and native
semihosting. The fixture runs at EL1 and reads ESR_EL3 and ELR_EL3 from its
exception handler. It compares event consumption, trap restart addresses,
and WFI with a masked pending virtual IRQ.
Assemble a second image with `-DTIMED_WFX` to capture the timed
observations. The second image also measures timeout priority with
traps enabled, XZR's zero deadline, and the change to both timed waits
when `CNTVOFF_EL2` moves the virtual count across the deadline.

## ARM64 stage-1 descriptor walks

`ConcreteEnvironment::with_arm64_stage1_load_walk` connects naturally
aligned scalar loads to live translation tables in the physical byte image.
The implemented regime is Non-secure EL1&0, with stage 2 disabled,
48-bit lower virtual addresses, 4 KiB granules, 64-bit descriptors, and
software-managed access flags. It uses direct permissions, including
hierarchical APTable restrictions and PAN, and records the selected ASID.
The translated data event remains associated with the original VA and its
PA appears in the translation sidecar.

`ExecutionOutcome.arm64_translation_attempts` retains each reached walk.
Descriptor records carry their level, physical address, eight bytes in
physical address order, and decoded value. The descriptor index identifies
each implicit read separately from the explicit load. Faulting walks
preserve the prefix of returned descriptors, even when no data event occurs.
The bounded solver checks indexing, block and page offsets, descriptor
decoding and termination, fault priority, direct permissions, and byte order.
[Arm Memory Management](https://developer.arm.com/-/media/Arm%20Developer%20Community/PDF/Learn%20the%20Architecture/LearnTheArchitecture-MemoryManagement-101811_0100_00_en.pdf)

The walk takes resolved controls. Its scope ends at TTBR0 with stage 2
disabled and software-managed descriptors. Cache hits, hardware table
updates, contiguous groups, and other memory operations require their
own execution policy. The concrete byte image supplies passive memory;
the walker returns AttrIdx so the embedding can apply memory attributes.

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_stage1_walk_probe
python formal/arm64_stage1_walk.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  target/debug/examples/arm64_stage1_walk_probe \
  --qemu stage1-little.log --qemu-big stage1-big.log --qemu-pan stage1-pan.log
```

For the native comparison, build `arm64_stage1_walk_probe.S` with
`clang --target=aarch64-none-elf` and link it at `0x40200000`. Load it
on PE 0 of QEMU's `virt,virtualization=on` machine with native
semihosting. The default fixture runs on `max` and `cortex-a53`.
`-DSTAGE1_BIG_ENDIAN` selects big-endian table and payload bytes on
either CPU. `-DSTAGE1_PAN` selects the additional PAN/APTable comparison
on a CPU with FEAT_PAN, such as `max`.

### Single-copy atomic descriptor fetches

The walk adapter returns one eight-byte fetch group per VMSAv8-64
descriptor. If any byte reads from a known single-copy atomic store,
the candidate fails when another overlapping byte still observes a
write that precedes that store in coherence order. The check keeps
each byte's reads-from choice and accepts independent partial stores
and later writes that overwrite part of the descriptor. It preserves
the CAT's TTD observed-by edges. This check covers known explicit
store groups. Hardware update grouping and 128-bit descriptors remain
separate work. [Arm ARM M.d](https://developer.arm.com/documentation/ddi0487/md/)
[Arm M.d CAT](https://github.com/herd/herdtools7/blob/635efa2/herd/libdir/aarch64/ArmARM-M.d/aarch64.cat)

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64,record --example arm64_release_scope_probe
python formal/arm64_descriptor_read_atomicity.py arm-ddi0487md.pdf \
  herd/libdir/aarch64/ArmARM-M.d/aarch64.cat target/debug/examples/arm64_release_scope_probe
```
