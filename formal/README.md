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

## ARM64 transactional memory

The decoded TME probe checks feature and privilege faults, the `TSTART`
syndrome, and the local-monitor clear before the TRIVIAL status write. It
exhausts the resolved access controls, all 255 active nesting depths, and all
65536 cancel immediates. The checkpoint model requires the original
continuation and register destination to survive nesting. It requires atomic
publication only at the outer commit and checkpoint restoration before writing
the abort status. The opaque path uses guest-owned checkpoint, memory, and
inter-thread conflict handling.
[Arm TME supplement, DDI0617 A.a](https://documentation-service.arm.com/static/62ff4dcbc3b04f2bd53e21d5)
[March 2025 Arm A64 instruction set](https://documentation-service.arm.com/static/67e40f3398aa3c3b6eea6a85#page=1034)

```sh
cargo run --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_tme_probe
```

For emulator comparison, link `arm64_tme_probe.S` at `0x40200000` and load
it on PE 0 of QEMU's `virt,secure=on,virtualization=on` machine with native
semihosting. Link at `0x80200000` for the Arm Base RevC AEM FVP with
`cluster0.has_tme=1`. The fixture selects the unsupported or forced-trivial
profile using `ID_AA64ISAR0_EL1.TME`. Define `TEST_ACTIVE_TME` to check
nesting, cancellation, and rollback on a simulator that can start a transaction
with `SCTLR_EL3.TMT` clear. QEMU 11.1.0 returned undefined instruction for
all four operations on `max`, `cortex-a53`, `cortex-a710` and `neoverse-n2`.
FVP 11.18.16 passed the forced-trivial fixture.
FVP 11.18.16 and 11.30.27 both returned TRIVIAL when the active fixture tried
to start after writing `SCTLR_EL3.TMT` clear.
[Arm Base RevC TME support](https://community.arm.com/forums/f/arm-virtual-hardware-forum/53233/how-to-use-transactional-memory-extension-tme-in-fvp-baserevc)

`FlatTme` owns a single PE's flat RAM and the pre-transaction register
image. Its successful profile admits scalar integer operations, ordinary
loads and stores, and simple branches from Non-secure EL0. Nested commit
updates depth. Outer commit publishes a single write batch, and abort
discards the private overlay before writing the outer TSTART destination
and resuming at its continuation. The proof covers this exclusive-owner
publication boundary. Page walks and asynchronous delivery use the guest
binding.

`ObservationCandidate::analyze_flat_tme` checks a resolved byte-level
reads-from and coherence witness against Arm §B1.4. It attaches
transaction membership to the original observation edges and preserves
the originating pair and interval for each derived edge. Empty outer
commits also contribute local ordering. The verdict distinguishes an
ordinary visibility failure, a commit-boundary cycle, and a cycle that
requires a transactional observation edge. An embedding must check the
candidate against the same committed history it publishes. The projection
supplies evidence for a fixed witness; the embedding assigns a failure
cause after validating its actual commit attempt.
[Arm TME supplement, §B1.4 and C1](https://documentation-service.arm.com/static/62ff4dcbc3b04f2bd53e21d5#page=23)

`SharedFlatTme` retires one instruction on a selected PE at a time. Each PE
has immutable code and a private checkpoint. Loads use the latest published
byte version or forward an earlier pending store from that PE. Equal-valued
writes retain distinct identities. A successful outer commit publishes the
PE state, RAM and resolved observation witness together. An external-visibility
cycle introduced by an outer commit returns `MEM` with `RTRY` and discards
its pending changes. Provenance failures and resource limits return host
errors without retiring the instruction. The executable profile admits
aligned scalar loads and stores with fixed address and data register roles,
and branches independent of loaded values. Its fixed schedule and version
selection describe a subset of Arm's allowed concurrent executions.
[Arm TME supplement, §B1.3–B1.4 and C1](https://documentation-service.arm.com/static/62ff4dcbc3b04f2bd53e21d5#page=20)

Gem5 24.1.0.1 with Ruby `MESI_Three_Level_HTM` observed outer and nested
commits, store forwarding, and depth transitions 1, 2, 1, 0. Both tested
CPU models restored SP and the sampled GPR and discarded the transactional
writes after `TCANCEL #0x8123` and `UDF #0`. They retained speculative NZCV.
The reference restores the pre-transaction NZCV as required by Arm §B1.3.2.
The two-PE `arm64_tme_gem5_shared.S` workload uses gem5 syscall emulation
with `clone` and shared memory. Ruby HTM returned `0x28000` after an old read,
a peer overwrite, and the original transaction's attempted overwrite. It
restored the sampled GPR and preserved the peer's store. Two overlapping
transactions writing distinct cache lines both committed. The gem5 runs used
one QEMU virtual CPU, single-thread TCG and 1 GiB of RAM.
[Arm TME supplement, DDI0617 A.a](https://documentation-service.arm.com/static/62ff4dcbc3b04f2bd53e21d5) · [Gem5 TME model](https://www.gem5.org/project/2020/10/27/tme.html)

```sh
cargo run --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_flat_tme_probe
cargo run --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_shared_flat_tme_probe
python formal/arm64_flat_tme.py
python formal/arm64_tme_ordering.py
python formal/arm64_shared_flat_tme.py
```

The two `arm64_tme_gem5_*.S` fixtures are the AArch64 Linux programs used
for the nested commit and rollback traces. A gem5 build needs the Ruby
`MESI_Three_Level_HTM` protocol. With the 24.1.0.1 `ALL` build used for
these traces, the legacy Python configuration names the L0, L1, L2, DMA
and directory controller classes with their `MESI_Three_Level_HTM_`
prefix. The run used that configuration adjustment and the original
simulator code. The later upstream configuration already qualifies these
names. [gem5 24.1.0.1 build profile](https://github.com/gem5/gem5/blob/v24.1.0.1/build_opts/ALL) · [Later Ruby configuration](https://github.com/gem5/gem5/blob/v26.0.0.0/configs/ruby/MESI_Three_Level_HTM.py)

```sh
clang --target=aarch64-linux-gnu -c \
  architectura/tests/reference/fixtures/arm64_tme_gem5_commit.S -o tme-commit.o
clang --target=aarch64-linux-gnu -Wa,-defsym,RUN_NESTED=1 -c \
  architectura/tests/reference/fixtures/arm64_tme_gem5_rollback.S -o tme-rollback.o
ld.lld -m aarch64linux -static -e _start tme-commit.o -o tme-commit.elf
ld.lld -m aarch64linux -static -e _start tme-rollback.o -o tme-rollback.elf
for fixture in tme-commit tme-rollback; do
  gem5 --remote-gdb-port=0 -d "$fixture-out" \
    "$GEM5_SRC/configs/deprecated/example/se.py" --ruby --protocol=MESI_Three_Level_HTM \
    --cpu-type=ArmO3CPU --num-cpus=1 --num-l2caches=1 --mem-size=128MiB \
    --cmd="$PWD/$fixture.elf"
done
```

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

### AArch64 range prefetch

The `rprfm` decode feature controls all 64 RPRFM operation codes.
Absent-feature encodings retire before reading the base or metadata.
Enabled instructions emit a fault-free cache hint with the original
address, signed length and stride, adjusted count, optional reuse
distance, and raw six-bit operation. The reference guest's memory
image ignores the hint while retaining it in the execution trace.
The same scalar prefetch proof checks six range equations against
the September Arm XML and 320 decoded cases. The separate QEMU
fixture enables SP alignment checks and attempts all 64 encodings
from an unmapped, misaligned SP. It records the emulator's advertised
RPRFM feature bit.
[Arm RPRFM instruction reference](https://support.arm.com/documentation/ddi0602/2026-09/Base-Instructions/RPRFM--Range-prefetch-memory-)

### ARM64 SVE prefetch

The `PRFB`, `PRFH`, `PRFW`, and `PRFD` routes retain the lane predicate,
effective address, and encoded hint. The flat guest discards the cache
effect as permitted by Arm's `Hint_Prefetch`. The gather forms require
FEAT_SVE before the non-streaming or FA64 access check.
[Arm SVE load and store instructions](https://support.arm.com/documentation/ddi0487/md/-Part-C-The-AArch64-Instruction-Set/-Chapter-C3-A64-Instruction-Set-Overview/-C3-3-Loads-and-stores---SVE--SVE2)

```sh
cargo test --locked -p architectura --no-default-features \
  --features arm64-guest --lib arm64::sve_prefetch::tests
```

Assemble `arm64_sve_prefetch_probe.S` and link at `0x40200000`. Load it
on PE 0 of QEMU's `virt,secure=on,virtualization=on` machine under TCG
with `max,sve=on` and native semihosting. The fixture executes the 36
forms with active and inactive predicates at addresses unsuitable for
ordinary data loads.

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
cargo build --locked -p architectura --features arm64-guest,ir,symex \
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
cargo build --locked -p architectura --features arm64-guest,ir,symex,serde \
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

### ARM64 scalar FP register conversions

The `fprcvt_scalar_forms_obey_the_effective_merging_policy` check exercises
all 48 `FEAT_FPRCVT` cross-width encodings using independent expected
conversion values. It checks cumulative FPSR updates and the old
destination's upper bits under different AFP, FPCR.NEP, and streaming
controls. It also checks the overlapping Z write at a 256-bit vector
length, including the concrete reference's choice to preserve storage
above the active length.

```sh
cargo test --locked -p architectura --no-default-features \
  --features arm64-guest,record --lib fprcvt_scalar_forms_obey_the_effective_merging_policy
llvm-mc -triple=aarch64 -filetype=obj \
  architectura/tests/reference/fixtures/arm64_fprcvt_probe.S -o fprcvt.o
ld.lld -Ttext=0x40200000 -e _start fprcvt.o -o fprcvt.elf
qemu-system-aarch64 -M virt,secure=on,virtualization=on -cpu max -accel tcg \
  -display none -serial none -monitor none -semihosting-config enable=on,target=native \
  -device loader,file=fprcvt.elf,cpu-num=0
```

Arm's September 2026 instruction definitions use the `*_sisd.xml` entries
for this family and the shared `IsMerging` pseudocode. QEMU 11.1's
`max` profile provides a differential for `FCVTNS` and `SCVTF` in both
non-streaming FPCR.NEP modes.

[Arm A64 instruction data](https://support.arm.com/documentation/109389/)
[QEMU A-profile CPU features](https://qemu.readthedocs.io/en/stable-11.1/system/arm/emulation.html)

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

The opt-in WFx trap policy resolves the EL0 SCTLR, EL2 HCR and EL3 SCR
trap hierarchy, including EL3 debug priority and TGE redirection. Any
enabled WFE or WFET delay uses the originally selected bank. The
embedding supplies timing and delivers the routed exception. The
September ISA and register checks cover the trap and delay predicates.
[Arm machine-readable architecture](https://support.arm.com/documentation/109389/)

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_event_hints_probe
python formal/arm64_wfx_routing.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  SysReg_xml_A_profile-2026-09.tar.gz --native target/debug/examples/arm64_event_hints_probe
```

The bare-metal `arm64_wfx_routing_probe.S` replay verified WFE/WFI
routing to EL1, EL2 and EL3, and WFET/WFIT ESR, source register and ELR.
Link it at `0x40200000` and load it with QEMU's `loader` device on
`virt,secure=on,virtualization=on`, CPU `max`, and native semihosting.
The run used one vCPU with 128 MiB of RAM and single-threaded TCG.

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

For CHKFEAT, supply FEAT_CHK and effective GCS enablement through
`Bindings::with_chkfeat` or `archsem_machine_bind_arm64_chkfeat`. The
checker anchors the 64-bit X16 result in Arm's `AArch64_ChkFeat` helper and
compares all four control combinations with the compiled reference. Build
the hint fixture with `-DCHKFEAT` and pass its QEMU output with
`--qemu-chkfeat` to compare the selector before and after enabling GCS at
EL3 on profiles that implement GCS. [Arm A64 ISA XML](https://support.arm.com/documentation/109389/)

```sh
python formal/arm64_event_hints.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  target/debug/examples/arm64_event_hints_probe --chkfeat-only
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

### Apple MUL53 dataflow

The proof extracts both decoded forms from checked lifting and checks both
output lanes and definedness in Z3. It reproduces the H10 hardware example
and compares compiled results with a `MUL`/`UMULH`/`EXTR` sequence on QEMU.
QEMU 11.1.0 `max` raises Undefined Instruction for the two private opcodes
in the H10 example. [H10 hardware observations](https://gist.github.com/TrungNguyen1909/5b323edda9a21550a1621af506e8ce5f)
[InstrSem, §6.3 and Appendix D](https://misc0110.net/files/instrsem_sec26.pdf)
[Arm A64 arithmetic](https://developer.arm.com/-/media/Files/pdf/graphics-and-multimedia/ARMv8_InstructionSetOverview.pdf#page=25)

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64,symex,serde --example arm64_apple_mul53_probe
python formal/arm64_apple_mul53.py target/debug/examples/arm64_apple_mul53_probe
```

### AT, PAR and NZCV

The SysReg check matches all 17 selectors and the PAR field
positions. The SMT model checks disjoint success and fault fields over
symbolic input and implementation-defined values. The decoded Rust probe
also checks the order and address of each descriptor fetch. The emulator
stage-1 fixture compares eleven PAR results. Both probes exercise all 16 NZCV
values with the reserved source bits set and verify the XZR write case.

The nested fixture executes from Non-secure EL2 outside host mode. It checks
all four S12 selectors, translation of the stage-1 descriptor addresses,
fault precedence, a concatenated stage-2 table, FWB and the VM-disabled
path. It uses resolved `VTCR_EL2` and `VTTBR_EL2` controls for a 4 KiB,
untagged, 64-bit descriptor profile with direct permissions, software-managed
access flags and `HCR_EL2.DC=0`. The Rust probe also injects typed descriptor
read faults and checks the exact prefix up to the exception. The ASL check
covers nested fault reporting. The 170 SMT checks cover initial-table indexes
and alignment for the three stage-2 granules, including concatenation.
[Arm Architecture Reference Manual](https://support.arm.com/documentation/ddi0487/md/) · [Arm SysReg definitions](https://support.arm.com/documentation/111107/2026-09/AArch64-Instructions)

QEMU 11.1 `max` reports FEAT_XS. The reference profile preserves the
combined XS attribute in PAR. The nGnRE result is `0x05` versus QEMU's
`0x04`, and the Normal Non-cacheable result is `0x40` versus QEMU's `0x44`.
On the `HCR_EL2.PTW` Device fault QEMU reports level 0. The Arm walk retains
the rejecting descriptor's level 3. The comparison checks the exact result
pair for each of the three observed differences. [QEMU stage-2 walk source](https://github.com/qemu/qemu/blob/v11.1.0/target/arm/ptw.c#L731-L743)

The EL3 fixture exercises `S1E2R/W/A` against the Non-secure EL2
regime and `S1E3R/W/A` against Secure EL3. It checks read-only leaves,
access flags, inherited read-only permissions, the address range, leaf NS,
and the one-way `NSTable` transition. The Rust probe also puts distinct
data at the same physical address in the two address spaces and compares
the descriptor trace with the expected address space at each level. Six
SMT properties check the descriptor and output address-space selection.
[Arm Architecture Reference Manual](https://support.arm.com/documentation/ddi0487/md/) · [Arm AArch64 Address Translation encodings](https://support.arm.com/documentation/111107/2026-09/AArch64-Instructions)

The geometry fixture checks asymmetric TTBR0/TTBR1 widths, tagged
addresses, 16 KiB block validity and the 64 KiB 52-bit PA layout. Rust
checks the exact address of each descriptor in the three layouts. The
SMT checks cover initial table indexes, upper-range matching and the
extended output bits. With the 64 KiB layout and an effective 48-bit
output size, Arm decodes the descriptor's high address bits and checks
them against that size. QEMU 11.1 gates extraction on an output size
above 48 and therefore returns a truncated address in that case. The
comparison checks the full pair of PAR results for this difference.
[Arm TCR_EL1 geometry](https://support.arm.com/documentation/111107/2026-09/AArch64-Registers/TCR-EL1--Translation-Control-Register--EL1-) · [QEMU descriptor decoding](https://github.com/qemu/qemu/blob/v11.1.0/target/arm/ptw.c#L2066-L2082)

The nested geometry fixture checks a 16 KiB concatenated first table,
read-only page and level-2 block, as well as a 64 KiB page and blocks with
52-bit PAs. Nine of ten PAR results matched QEMU 11.1. With the 64 KiB
descriptor layout and a 48-bit output size, Arm reports a stage-2 address
size fault. QEMU returns the truncated address as it does at stage 1.
[Arm VMSAv8-64 descriptor formats](https://support.arm.com/documentation/ddi0487/latest/-Part-D-The-AArch64-System-Level-Architecture/-Chapter-D8-The-AArch64-Virtual-Memory-System-Architecture/-D8-3-Translation-table-descriptor-formats/-D8-3-1-VMSAv8-64-descriptor-formats) · [QEMU descriptor decoding](https://github.com/qemu/qemu/blob/v11.1.0/target/arm/ptw.c#L2066-L2082)

```sh
cargo run --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_at_probe
clang --target=aarch64-none-elf -DSTAGE1_AT -c \
  architectura/tests/reference/fixtures/arm64_stage1_walk_probe.S -o at.o
ld.lld -Ttext=0x40200000 at.o -o at.elf
qemu-system-aarch64 -M virt -cpu max -accel tcg,thread=single -smp 1 -m 128 \
  -display none -monitor none -serial none -nic none \
  -semihosting-config enable=on,target=native -kernel at.elf

target/debug/examples/arm64_at_probe --stage2 > stage2-reference.txt
clang --target=aarch64-none-elf -c \
  architectura/tests/reference/fixtures/arm64_stage2_at_probe.S -o stage2-at.o
ld.lld -Ttext=0x40200000 stage2-at.o -o stage2-at.elf
qemu-system-aarch64 -M virt,virtualization=on -cpu max -accel tcg,thread=single \
  -smp 1 -m 128 -display none -monitor none -serial none -nic none \
  -semihosting-config enable=on,target=native -kernel stage2-at.elf \
  > stage2-qemu.txt 2>&1
python formal/arm64_at.py SysReg_xml_A_profile-2026-09.tar.gz \
  --isa-archive ISA_A64_xml_A_profile-2026-09.tar.gz \
  --qemu-stage2 stage2-reference.txt stage2-qemu.txt

target/debug/examples/arm64_at_probe --privileged > privileged-reference.txt
clang --target=aarch64-none-elf -c \
  architectura/tests/reference/fixtures/arm64_privileged_at_probe.S -o privileged-at.o
ld.lld -Ttext=0x40200000 privileged-at.o -o privileged-at.elf
qemu-system-aarch64 -M virt,secure=on,virtualization=on -cpu max -accel tcg,thread=single \
  -smp 1 -m 128 -display none -monitor none -serial none -nic none \
  -semihosting-config enable=on,target=native -kernel privileged-at.elf \
  > privileged-qemu.txt 2>&1
python formal/arm64_at.py SysReg_xml_A_profile-2026-09.tar.gz \
  --qemu-privileged privileged-reference.txt privileged-qemu.txt

target/debug/examples/arm64_at_probe --geometry > geometry-reference.txt
clang --target=aarch64-none-elf -c \
  architectura/tests/reference/fixtures/arm64_geometry_at_probe.S -o geometry-at.o
ld.lld -Ttext=0x40200000 geometry-at.o -o geometry-at.elf
qemu-system-aarch64 -M virt,virtualization=on -cpu max -accel tcg,thread=single \
  -smp 1 -m 128 -display none -monitor none -serial none -nic none \
  -semihosting-config enable=on,target=native -kernel geometry-at.elf \
  > geometry-qemu.txt 2>&1
python formal/arm64_at.py SysReg_xml_A_profile-2026-09.tar.gz \
  --isa-archive ISA_A64_xml_A_profile-2026-09.tar.gz \
  --qemu-geometry geometry-reference.txt geometry-qemu.txt

target/debug/examples/arm64_at_probe --stage2-geometry > stage2-geometry-reference.txt
clang --target=aarch64-none-elf -c \
  architectura/tests/reference/fixtures/arm64_stage2_geometry_at_probe.S -o stage2-geometry.o
ld.lld -Ttext=0x40200000 stage2-geometry.o -o stage2-geometry.elf
qemu-system-aarch64 -M virt,virtualization=on -cpu max -accel tcg,thread=single \
  -smp 1 -m 128 -display none -monitor none -serial none -nic none \
  -semihosting-config enable=on,target=native -device loader,file=stage2-geometry.elf,cpu-num=0 \
  > stage2-geometry-qemu.txt 2>&1
python formal/arm64_at.py SysReg_xml_A_profile-2026-09.tar.gz \
  --isa-archive ISA_A64_xml_A_profile-2026-09.tar.gz \
  --qemu-stage2-geometry stage2-geometry-reference.txt stage2-geometry-qemu.txt
```

### Masked virtual SError synchronization

The decoded `ESB` probe checks the two register mutations in order, as
well as the feature-disabled and non-deferral cases. The SMT model checks
the routing and syndrome for arbitrary supplied control bits and register
values. QEMU compares the `AMO` and `PSTATE.A` deferral path, three
non-deferral cases, and feature-disabled retirement. [Arm ARM M.d, D20.5](https://support.arm.com/documentation/ddi0487/md/) · [QEMU ESB helper](https://github.com/qemu/qemu/blob/master/target/arm/tcg/op_helper.c#L1417-L1454)

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_esb_probe
python formal/arm64_esb.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  --native target/debug/examples/arm64_esb_probe
```

### PSB and TSB admission

The decoded probe checks the feature-disabled path and the fine-grained
EL2 trap conditions and syndromes. Arm's ISA and system-register XML
specify the controls and their precedence. QEMU confirms retirement when
the features are absent. Arm Base RevC 11.30.27 matches both EL2 trap
syndromes and the faulting PCs, then retires both instructions when the
corresponding trap bits are cleared. Profiling and trace stream effects
use a guest service.
[Arm September 2026 ISA and pseudocode](https://support.arm.com/documentation/109389/) · [QEMU v11.1.0 hint decoder](https://github.com/qemu/qemu/blob/v11.1.0/target/arm/tcg/a64.decode#L217-L246)

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_profile_sync_probe
python formal/arm64_profile_sync.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  SysReg_xml_A_profile-2026-09.tar.gz --native target/debug/examples/arm64_profile_sync_probe
```

For the positive Arm FVP replay, link
`architectura/tests/reference/fixtures/arm64_profile_sync_fvp.S` at
`0x80200000` and load it with `-a cluster0.cpu0=profile_sync_fvp.elf`.
Use an AArch64 core configured with the following parameters.

```text
bp.secure_memory=0
cluster0.NUM_CORES=1
cluster1.NUM_CORES=0
cluster0.has_arm_v9-6=1
cluster0.has_statistical_profiling=1
cluster0.has_v9_6_spe_extension=2
cluster0.has_self_hosted_trace_extension=2
cluster0.has_trbe=1
cluster0.trbe_implemented_version=2
cluster0.has_fgt=2
cluster0.has_fgt2=2
```

### GCSB ordering and CSDB speculative consumption

The decoded probe projects a distinct GCSB effect from the checked execution.
The Arm model orders it with a preceding or following GCS access on the
same PE. It also checks when ordinary coherence applies to mixed GCS and
explicit accesses to the same location. QEMU checks feature handling and
architectural state preservation. Its TCG barrier is broader than Arm's
GCSB relation, so the Arm manual and SMT checks cover the relation itself.
[Arm ARM M.d, B2.6.12 and D11.10.1](https://support.arm.com/documentation/ddi0487/md/) · [QEMU v11.1.0 GCSB lowering](https://github.com/qemu/qemu/blob/v11.1.0/target/arm/tcg/translate-a64.c#L2113-L2119)

The same probe projects CSDB separately from memory ordering. The decoded
and SMT cases check unresolved data, NZCV and SVE predication consumption,
including the producer and consumer branch exceptions. The QEMU fixture
checks retirement and architectural state preservation.
[Arm ARM M.d, B2.6.4](https://support.arm.com/documentation/ddi0487/md/)

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_gcsb_probe
python formal/arm64_gcsb.py ISA_A64_xml_A_profile-2026-09.tar.gz arm-ddi0487md.pdf \
  --native target/debug/examples/arm64_gcsb_probe
```

### Guarded Control Stack procedure and exception records

`GCSPUSHM` writes one guarded doubleword before decrementing the current
`GCSPR_ELx`. `GCSPOPM` checks the procedure marker before changing the
pointer and destination, and preserves both when GCS is disabled.
`GCSPOPX` checks the exception marker and reads the remaining three words
individually before advancing the pointer. The concrete probe checks each
fault prefix and verifies that revision-0 `GCSPOPM` callbacks still commit
their returned value. `GCSPUSHX` records four writes in descending address
order. `GCSPOPCX` compares the exception marker and saved registers in
ascending address order and stops at the first mismatch. Both defer GCSPR
and EXLOCK mutation until all required memory accesses complete. The SMT
model checks the transitions over symbolic pointers, records and access
outcomes. On successful `GCSSS2`, the trace records the load and reseal,
then the pointer update and a fused GCSB before Xt is written. Disabled
execution leaves Xt untouched. The ordering projection retains the
marker's position within the instruction. `GCSSS1` uses one guarded
compare-and-exchange observation. The backend resolves combined read and
write permissions, watchpoints and shareability, and reports committed
translation and reservation effects even when the data access faults.
The flat reference probe exercises a single PE.
The guarded `BL`, `BLR`, and `RET` cases check the call store and link
register order, `BLR X30` operand capture, `RET` value comparison and
substitution, and the pointer update before a target alignment fault.
The QEMU fixture runs GCS-enabled and GCS-absent CPU models one at a time
with one virtual CPU and 128 MiB each. [Arm machine-readable architecture](https://support.arm.com/documentation/ddi0487/md/251-chdhfbec)
[Arm system-register and instruction definitions](https://support.arm.com/documentation/111107/2026-09/AArch64-Instructions)
[QEMU Guarded Control Stack translation](https://github.com/qemu/qemu/blob/master/target/arm/tcg/translate-a64.c)

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_gcs_stack_probe
python formal/arm64_gcs_stack.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  SysReg_xml_A_profile-2026-09.tar.gz --native target/debug/examples/arm64_gcs_stack_probe
```

### Authenticated guarded procedure branches

The decoded Rust probe exercises the four BLRA variants and six RETA
variants, including the PAuth_LR forms. The Arm model checks authentication
before GCS, call-record publication before LR, and return-target substitution
after the GCS load and comparison. The QEMU fixture exercises real pointer
authentication and both key-specific GCS failure syndromes with one virtual
CPU and 128 MiB of RAM.

A guarded decode selects revision 1 of `aarch64.pauth.transfer.state`.
Its 64-bit result supplies the return target. Authenticated calls branch to
their authenticated operand. The reference guest can opt into this revision
on CPUs without FEAT_BTI. The full transfer owner for a BTI-capable guest
also handles `BTypeNext`. The legacy decode profile uses revision 0, and
exception returns retain their separate state transition.
[Arm Architecture Reference Manual](https://support.arm.com/documentation/ddi0487/md/) · [Arm machine-readable architecture](https://support.arm.com/documentation/ddi0487/md/251-chdhfbec)

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_gcs_pauth_probe
python formal/arm64_gcs_pauth.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  --native target/debug/examples/arm64_gcs_pauth_probe
```

### Guarded ELR and SPSR writes

The probe checks all eight register-source MSR forms for `ELR_ELx` and
`SPSR_ELx`, including the EL12 aliases. It compares normal bank writes,
the EXLOCK exception, and nested-virtualization traps that retain the raw
Rt. The Rust probe also exercises effective VHE and NV combinations,
NVMem delegation, and compatibility with revision-0 callbacks. The QEMU
fixture checks same-EL writes before and after the exception-state lock,
as well as the surrounding exception entry and return behavior. The
guarded register policy owns the MSR effects. The separate exception PE
owns entry and return for its EL0/EL1 configuration.
[Arm SPSR_EL1](https://support.arm.com/documentation/ddi0601/2026-09/AArch64-Registers/SPSR-EL1--Saved-Program-Status-Register--EL1-) · [Arm ESR_EL1](https://support.arm.com/documentation/111107/2026-09/AArch64-Registers/ESR-EL1--Exception-Syndrome-Register--EL1-)

QEMU 11.1 left EXLOCK clear after same-EL entry and after restoring a
saved EXLOCK through ERETAA. Its `pstate_write` complements a 32-bit mask
before storing the 64-bit state, losing bit 34. The probe observes both
transitions separately and acquires the live lock through GCSPUSHX and
GCSPOPCX before checking each of the two MSR exceptions.
[QEMU PSTATE definitions and write](https://github.com/qemu/qemu/blob/v11.1.0/target/arm/cpu.h#L1491-L1544)

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_gcs_exlock_probe
python formal/arm64_gcs_exlock.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  SysReg_xml_A_profile-2026-09.tar.gz --native target/debug/examples/arm64_gcs_exlock_probe
```

### AArch64 EL0/EL1 exception transitions

The reference PE receives routed EL1 exceptions after pre-entry
synchronization. It saves the source state before changing live EXLOCK,
selects the vector from VBAR, changes the live SP bank and records the
resolved syndrome. The return profile covers `ERET` and `ERETAA/B`. With
live GCS controls a synchronizing return makes pending control writes
effective before checking EXLOCK and mode legality. The profile restores saved
state on a legal return and preserves live EXLOCK when setting PSTATE.IL
on an illegal return. The probe checks the bank mutations, target TBI,
and the local exclusive clear and event-latch sequence. For authenticated
returns it also verifies that a trapping PAC failure precedes any return
mutation. The Arm XML and 19 SMT properties cover the profile's ordered
steps. The QEMU comparison above records the high-bit restoration
differences observed on that emulator.
[Arm machine-readable architecture](https://support.arm.com/documentation/ddi0487/md/251-chdhfbec)

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_gcs_exception_pe_probe
python formal/arm64_gcs_exception_pe.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  --native target/debug/examples/arm64_gcs_exception_pe_probe
```

### AArch64 branch target identification

The BTI boundary receives the decoded word and the effective guarded-page
attribute after earlier fetch and debug checks. It checks PSTATE.BTYPE
before executing the target and commits the next BTYPE at retirement.
The Arm XML and 47 SMT obligations cover branch source types, target
compatibility, trap priority and syndrome, and preservation of other
PSTATE fields. The native probe executes decoded BR, BLR and RET and
delivers a Branch Target Exception into the reference exception banks.
The QEMU fixture maps guarded and unguarded code pages and checks
the feature-present and feature-absent paths in separate boots.
[Arm machine-readable architecture](https://support.arm.com/documentation/ddi0487/md/251-chdhfbec)

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_bti_probe
python formal/arm64_bti.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  SysReg_xml_A_profile-2026-09.tar.gz --native target/debug/examples/arm64_bti_probe
```

### Scalar AArch64 pointer authentication context

The reference policy supplies effective key admission and derives PAC
fields from the active translation range, TBI, TBID, MTX, and the
selected PAuth variant. The graph computes QARMA and combines it
with the context fields. The policy includes EPAC's invalid-pointer
rule and FPAC syndrome and writeback behavior. The embedding owns
PACIMP and the complete authenticated control and memory accesses.
When using the BTI fetch boundary, the driver supplies landing
admission there. The proof checks 24 encodings and 11 shared Arm
helpers. The QEMU comparison uses two explicit QARMA configurations.
[Arm machine-readable architecture](https://support.arm.com/documentation/ddi0487/md/251-chdhfbec) · [Arm EPAC erratum](https://documentation-service.arm.com/static/6824b7398f79851ff2c3e6aa#page=24)

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_pauth_context_probe
python formal/arm64_pauth_context.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  --native target/debug/examples/arm64_pauth_context_probe
```

### Standard scalar FP result merging

Scalar FP operations use effective `FPCR.NEP` to select the upper part of
the result. This batch covers scalar arithmetic, indexed multiply and
fused multiply-add, square root, conversions, and reciprocal operations.
It uses the old destination, first source, or addend as specified by the
instruction. The embedding resolves FP access and supplies the effective
AFP and streaming controls. The QEMU replays distinguish each parent and
verify the disabled merge and integer-destination cases.
[Arm September A64 ISA](https://support.arm.com/documentation/109389/)

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_apple_prsv_probe --example arm64_scalar_nep_convert_probe
python formal/arm64_scalar_nep.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  --native target/debug/examples/arm64_apple_prsv_probe
python formal/arm64_scalar_nep_convert.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  SysReg_xml_A_profile-2026-09.tar.gz --native target/debug/examples/arm64_scalar_nep_convert_probe
```

Pass `--include arm64_scalar_nep_cases.inc` to the arithmetic verifier to
generate the instruction list for `arm64_scalar_nep_qemu.S`. Assemble both
fixtures for AArch64 and link them at `0x40200000`. Load each separately
using QEMU's loader device and native semihosting. The conversion fixture
starts at EL3 with `virt,secure=on,virtualization=on`. The arithmetic fixture
starts at EL1 with `virt`. Both ran on CPU `max` with one vCPU, 128 MiB of
RAM and single-threaded TCG.

### Apple scalar FP parent preservation

The Apple `apple_prsv` decode capability and the effective guest
`ACTLR_EL1.EnPRSV` cell independently select the measured behavior.
On the M2 Pro, the eight supported forms preserve upper bits from Vn
for FADD.S, FADD.D, FMUL.S, FDIV.S, FMAX.S and FCSEL.S, from Va for
FMADD.S, and from Vm for scalar FCMEQ.S. FCSEL.S takes its upper bits
from Vn for either condition result. The exact encoding and parent
checks use Arm's September XML and the hardware report. The native
probe exercises the live enable and the independent FPCR.NEP path.
[Apple XNU control definitions](https://github.com/apple-oss-distributions/xnu/blob/f6217f89/osfmk/arm64/proc_reg.h#L2952-L2955) · [M2 Pro measurements](https://github.com/aurora-silicon/linux/pull/870)

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_apple_prsv_probe
python formal/arm64_apple_prsv.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  --native target/debug/examples/arm64_apple_prsv_probe
```

### Apple AFPCR_EL0 access

Select `apple_afp` to route AFPCR_EL0 accesses through the opt-in guest
policy. The measured M2 profile uses live `ACTLR_EL1.EnAFP` to admit EL0
and stores the two exposed DAZ and FTZ bits. The policy accepts a resolved
TIDCP trap and leaves other privileged outcomes with the guest binding.
The probe checks register state, suppressed writes, and existing callback
precedence.
[Apple XNU EnAFP definition](https://github.com/apple-oss-distributions/xnu/blob/f6217f891ac0bb64f3d375211650a4c1ff8ca1ea/osfmk/arm64/proc_reg.h#L2952-L2955) · [M2 Pro and KVM AFP measurements](https://github.com/aurora-silicon/linux/pull/869)

### Apple AFP exact scalar multiplication

Select both `apple_afp` and `apple_afp_fmul` to route scalar single-precision
`FMUL` through the bounded model. With live `ACTLR_EL1.EnAFP` set, the built-in
value path covers EL0 with FPCR zero or FZ only, nonnegative finite inputs,
and a finite exactly representable product after applying AFPCR.DAZ. AFPCR.FTZ
maps an exact subnormal product to zero. The effective PRSV and Arm NEP
controls still select the upper V parent and the destination follows V/Z
overlap.

The m1n1 fixture exercises separate input and result flushing and reads only
the result bits. The embedding supplies `State::apple_afp_fmul_status` to
resolve Apple FPSR and FP traps before destination writeback. An exact guest
extension binding can own further cases. The native probe compares the
disabled path to the standard route and checks custom status and trap
decisions. The formal script checks the Arm instruction shape, 16 concrete
IEEE results and 18 control, status and overlap implications. The fixture
requires Apple hardware to observe FPSR and trap behavior directly.
[Arm ISA XML](https://support.arm.com/documentation/109389/) · [Asahi control notes](https://github.com/AsahiLinux/docs/blob/0301b32b26f5422478b2785fb53a05d9cc965926/docs/hw/cpu/system-registers.md#L604-L631) · [Pinned m1n1 hardware experiment](https://github.com/AsahiLinux/m1n1/blob/ce2b8a43cea4220b602af1005dc9dbfc59c9624e/proxyclient/experiments/fptest.py#L20-L110)

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_apple_afp_fmul_probe
python formal/arm64_apple_afp_fmul.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  --native target/debug/examples/arm64_apple_afp_fmul_probe
```

### Apple AFP scalar min/max

Select both `apple_afp` and `apple_afp_minmax` for scalar FMAX.S and FMIN.S.
With live EnAFP enabled at EL0, the bounded model selects the second source
for a quiet NaN or signed-zero pair and uses the existing numerical ordering
for other admitted values. The control domain is FPCR zero or FZ only,
without subnormal inputs or signaling NaNs. FMAX retains the independently
measured PRSV upper-parent selection. The guest supplies FPSR and fault
resolution before Apple destination writeback. With EnAFP clear, the same
Arm min/max graph and trace contract apply, including legacy effect bindings.

The M2 Pro report describes both mnemonics and both special cases. Its
printed bare-metal and KVM result is the FMAX first-NaN case. The exact
hardware source, NaN payload variants, and status/trap outcomes need a
hardware replay. The formal script checks the September Arm ISA XML and 15
result/control implications. The decoded probe exercises the active and
inactive paths and deliberate guest FP-status and trap policies.
[Arm ISA XML](https://support.arm.com/documentation/109389/) · [Aurora M2 Pro AFP report](https://github.com/aurora-silicon/linux/pull/869)

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_apple_afp_minmax_probe
python formal/arm64_apple_afp_minmax.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  --native target/debug/examples/arm64_apple_afp_minmax_probe
```

### AArch64 instruction exception delivery

After the checked body exit, `dispatch_arm64_instruction_exception`
resolves SVC, HVC, SMC, BRK, UDF and HLT against the live AArch64 PE.
It distinguishes genuine service calls from trapped calls. A genuine
call saves the next PC and clears PACM before PSTATE is saved. The
trapped form saves the instruction PC without that pre-entry clear.
For ExS with EIS clear, the returned fetch boundary distinguishes
genuine calls and BRK from trapped calls and undefined instructions.
A valid HLT returns the instruction's restart address to the external
debug owner. The guest supplies effective controls, software-step
advance and the arbitrary FAR choice. Earlier fetch, debug and
transactional boundaries still belong to the embedding.
[Arm September A64 ISA and ASL](https://support.arm.com/documentation/109389/)

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_instruction_exception_probe
python formal/arm64_instruction_exception.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  --native target/debug/examples/arm64_instruction_exception_probe
```

The bare-metal `arm64_instruction_exception_qemu.S` fixture links at
`0x40200000`. Load it on CPU `max` with QEMU
`virt,secure=on,virtualization=on`, native semihosting, and one vCPU with
128 MiB of RAM. The fixture reports the fine-grained trap path separately.

### Floating-point traps in Streaming SVE

With live PSTATE.SM set and full A64 disabled, the reference and C ABI
execution paths suppress all six FPCR exception trap enables. The raw
FPCR retains its programmed bits. Raised exceptions accumulate in FPSR
under the ordinary arithmetic rules. Exact tiny FMUL and UCVTF results
also use the suppressed underflow trap control during rounding.
The compiled reference probe varies the live SM bit, configured SM
fallback and full A64 state. It checks all six trap gates and both exact
underflow paths. The reference reports the first enabled exception in
trace order as an eight-bit payload using the ESR cause positions.
`dispatch_arm64_fp_exception` uses it to deliver precise EL1 or EL2
entry and save the faulting PC. The embedding chooses the implementation's
VECITR and vector TFV behavior. The formal check discharges 50
obligations against Arm's September ISA and register specifications.
[Arm SME architecture supplement](https://documentation-service.arm.com/static/62015c6c965f7d118e3f5f4c#page=41) · [Arm A64 ISA XML](https://support.arm.com/documentation/109389/)

```sh
cargo build --locked -j 1 -p architectura --no-default-features \
  --features arm64-guest --example arm64_streaming_fp_traps_probe
python formal/arm64_streaming_fp_traps.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  SysReg_xml_A_profile-2026-09.tar.gz --native target/debug/examples/arm64_streaming_fp_traps_probe
```

The `arm64_streaming_fp_traps_probe.S` fixture links at `0x40200000`
for QEMU `virt,secure=on,virtualization=on` with CPU `max,sme_fa64=off`
and native semihosting. The QEMU run used a single vCPU pinned to one host
logical core with 128 MiB of RAM. It verified the value and FPSR cases.
The native Windows Arm Base RevC AEM 11.30.27 run links the same fixture
at `0x80200000`. With SME enabled, FA64 disabled, and `vfp-traps=1`, it
also matched all six nonstreaming traps, their ESR causes and their
return addresses. It used one modeled core on one pinned host logical
core. Pass `--emulator-log` and `--require-traps` to check the full model
result.

### AArch64 EL2/EL3 exception transitions

The resolved per-EL profile adds EL2 and EL3 exception and SP banks,
vector selection, destination address normalization, and NV3 virtual
return selection. For ERETAA/B it checks FGT and nested-virtualization
traps before reading PAC operands, and reads the saved status for the
return after successful authentication. The expanded checked-lift probe
covers routed entry, banked state, security, and NV3. The 27 SMT
implications check the finite control model against the September Arm
ISA and system register descriptions. The bare-metal fixture checks
same-EL vectors from SP0 and SPx, signed returns using the source SP,
and the exact FGT syndromes for ERET, ERETAA, and ERETAB. It boots
EL2 and EL3 sequentially with one vCPU, single-thread TCG and 128 MiB
of guest RAM per boot.
[Arm machine-readable architecture](https://support.arm.com/documentation/ddi0487/md/251-chdhfbec)

```sh
python formal/arm64_gcs_higher_exception.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  SysReg_xml_A_profile-2026-09.tar.gz
```

### AArch64 stack selection and exception level

The reference exception profile shares its live PSTATE and physical SP
banks with `CurrentEL`, `SPSel` and `SP_EL0`–`SP_EL2` access. The decoded
probe exercises bank handoff, privilege checks, virtual `CurrentEL`,
the original register number in trapped accesses, and NVMem delegation.
The formal check covers 10 encoding forms and 42 SMT obligations.

Arm Base RevC AEM 11.30.27 on Windows confirmed the physical bank and
SPSel behavior, EL0 faults, NV remapping of `CurrentEL`, and the ESR and
ELR of trapped `SP_EL1` reads and writes. The bare-metal
`arm64_stack_control_fvp_probe.S` fixture links at `0x80200000` using
one modeled core with `cluster0.has_nested_virtualization=1`.
[Arm A-profile architecture registers](https://support.arm.com/documentation/ddi0601/)

```sh
cargo build --locked -j 1 -p architectura --no-default-features \
  --features arm64-guest --example arm64_stack_control_probe
python formal/arm64_stack_control.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  SysReg_xml_A_profile-2026-09.tar.gz --native target/debug/examples/arm64_stack_control_probe
```

### Guarded stack-pointer registers

The probe checks both directions for every GCSPR name, including the VHE
alias, the shared guarded stack-pointer banks, trap priorities and exact
syndromes, nested-memory delegation, and compatibility with revision-0
callbacks. The September Arm ISA and SysReg checks and 22 SMT implications
cover routing and RES0. The two QEMU boots compare EL1 direct access, EL0
permissions and Rt, and the EL2 VHE aliases. Each uses one virtual CPU and
128 MiB of RAM. The sequential reference makes both register names see
the same bank immediately. Arm permits other orderings of unsynchronized
EL3 accesses through the EL1 and EL12 names in host mode.
[Arm GCSPR_EL1 and GCSPR_EL12](https://support.arm.com/documentation/111107/2026-03/AArch64-Registers/GCSPR-EL1--Guarded-Control-Stack-Pointer-Register--EL1-) · [Arm machine-readable architecture](https://support.arm.com/documentation/ddi0487/md/251-chdhfbec)

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_gcspr_probe
python formal/arm64_gcspr.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  SysReg_xml_A_profile-2026-09.tar.gz --native target/debug/examples/arm64_gcspr_probe
```

### Live guarded stack controls

The probe checks GCSCRE0_EL1 and the GCSCR banks, including VHE and nested
virtualization routing. With synchronized visibility selected, a direct
read sees the latest write. ISB publishes pending writes to indirect reads.
Exception entry and return do the same when the effective EIS or EOS rule
requires context synchronization. Both the immediate and synchronized
profiles keep GCS memory ordering separate from register visibility.
The local ISB path assumes a single PE whose driver owns fetch and profiling.
The XML and SMT checks cover register masks, trap priority and the ordering
of publication before the exception lock checks.
[Arm Architecture Reference Manual, B2.6.1 and D24.11](https://support.arm.com/documentation/ddi0487/md/)

The QEMU fixture checks CHKFEAT, an EL0 GCSPR read after setting nTR and
executing ISB, and the EL2 VHE control aliases. QEMU 11.1 read back all ones
after writing all ones to GCSCR_EL1 and GCSCRE0_EL1. The native reference
applies Arm's RES0 masks to those banks.
[QEMU GCS register definitions](https://github.com/qemu/qemu/blob/v11.1.0/target/arm/cpregs-gcs.c)

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_gcs_control_registers_probe
python formal/arm64_gcs_control_registers.py SysReg_xml_A_profile-2026-09.tar.gz \
  --isa-archive ISA_A64_xml_A_profile-2026-09.tar.gz \
  --native target/debug/examples/arm64_gcs_control_registers_probe
```

### DAIF and live virtual SError masking

DAIF register accesses and immediate updates share the packed PSTATE bank
with exception transitions. EL0 access traps before writing even when
the immediate is zero. The native proof and probe cover the four mask bits,
underlying state preservation, effective EL0 routing, legacy callback shapes
and ESB's live PSTATE.A path. The QEMU fixture checks EL0 and EL2 updates,
traps to EL1 and EL2, and the faulting ELR and saved masks. QEMU 11.1 swaps
Op1 and Op2 in the immediate DAIF trap syndrome. Named DAIF access
syndromes match the Arm encoding.
[Arm PSTATE access rules](https://support.arm.com/documentation/ddi0487/mb/-Part-D-The-AArch64-System-Level-Architecture/-Chapter-D1-The-AArch64-System-Level-Programmers--Model/-D1-5-Process-state--PSTATE/-D1-5-1-PSTATE-fields-that-are-meaningful-in-AArch64-state) · [QEMU DAIF helper](https://github.com/qemu/qemu/blob/master/target/arm/tcg/helper-a64.c)

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_daif_probe
python formal/arm64_daif.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  SysReg_xml_A_profile-2026-09.tar.gz --native target/debug/examples/arm64_daif_probe
```

### Apple private system instruction contracts

The probe checks all 2,084 published WKDMC, WKDMD, AT_AS1ELx, and SDSB
words plus the exact DC INCPA4K X8 word emitted by XNU against their
per-family feature gates. It checks raw register selectors through the
production decoder. Synthetic guest replies check the lifted input contract, fault forwarding, and refusal without a
binding. A standard QEMU `max` guest probes representative raw words
for Undefined Instruction. The check covers decoding and the guest
interface. Codec, address-translation, and ordering behavior require a
resolved Apple hardware or guest policy. The DC INCPA4K case verifies
that the service receives the raw physical X8 value and retains opaque
memory, fault, and ordering facets. XNU uses 4 KiB aligned physical
addresses and issues DSB OSH after the loop.
[Pinned XNU maintenance call](https://github.com/apple-oss-distributions/xnu/blob/f6217f891ac0bb64f3d375211650a4c1ff8ca1ea/osfmk/arm/pmap/pmap_data.c#L4326-L4340)
[Pinned Asahi instruction notes](https://github.com/AsahiLinux/docs/blob/91f1406b16b0cd0d2ff9c08d9f3cabc041b33e47/docs/hw/cpu/apple-instructions.md)
[Apple hardware compression patent](https://patents.google.com/patent/US11500638B1/en)
[Arm Architecture Reference Manual](https://developer.arm.com/documentation/ddi0487/md/)

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_apple_system_probe
python formal/arm64_apple_system.py target/debug/examples/arm64_apple_system_probe --no-qemu
python formal/arm64_apple_system.py target/debug/examples/arm64_apple_system_probe
```


### Apple APFLG parity and adjust flags

The Z3 obligations compare the lifted bit formulas with independent
nibble carry, nibble borrow, and even low-byte parity definitions at both
A64 integer widths. They check conditioned writes and the NZCV bit
layout. The directed native probe compares ordinary register and NZCV
mutations to the baseline lift and checks the optional feature disabled
and enabled, source/destination overlap, compare aliases, XZR, and both
conditions of CCMP. It checks all input NZCV values for AXFLAG/XAFLAG
and the independent FlagM2 feature requirement. Four more obligations
cover ASPSR bank selection, bits 2:1, and restore after a saved flag
update. The exception probe checks the normal M2 profile, EL12 alias
and TIDCP trap on the real lifted instructions. With a pinned Aurora
header and the September Arm ISA XML, the script also checks both raw
directions of all three ASPSR selectors. The Apple hardware measurements
ran on an M2 Pro.
[Arm Architecture Reference Manual](https://developer.arm.com/documentation/ddi0487/md/) · [Apple XNU processor-register fields](https://github.com/apple-oss-distributions/xnu/blob/ac9718fb1af618d5ce8678d0dc6e8a58f252216f/osfmk/arm64/proc_reg.h#L3468-L3477) · [M2 Pro APFLG measurements](https://github.com/aurora-silicon/linux/pull/868)

```sh
python formal/arm64_apple_apflg.py
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_apple_apflg_probe --example arm64_gcs_exception_pe_probe
python formal/arm64_apple_apflg.py --isa-xml ISA_A64_xml_A_profile-2026-09.tar.gz \
  --aspsr-header path/to/apple_cpufeature.h --native target/debug/examples/arm64_apple_apflg_probe \
  --exception-native target/debug/examples/arm64_gcs_exception_pe_probe
```

The bare-metal `arm64_flagm2_qemu_probe.S` fixture checks standard
AXFLAG/XAFLAG against QEMU for every NZCV input. The Apple P/A effects
use the published hardware measurements as their comparison.

### Live AArch64 RCW masks

The opt-in RCW policy exposes both mask registers through MRS, MSR,
MRRS and MSRR. It applies the architectural RES0 fields and preserves
the high half on scalar writes. The guest checks feature availability,
fine-grained traps and EL3 debug priority before accessing a bank.
It snapshots the current masks for the next RCW operation and checks
the effective D128 width before SP and data alignment. The flat
single-agent probe covers protected descriptors in writable Normal
memory. It checks suppressed writes and the optional atomic writeback
of the observed old value when the RCW checks fail. A translated
memory backend must admit read and write jointly before the load.
[Arm machine-readable architecture](https://support.arm.com/documentation/109389/) · [Arm erratum R24849](https://documentation-service.arm.com/static/69aac74fe79f9a1d642aa91f?token=#page=129)

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_rcw_masks_probe
python formal/arm64_rcw_masks.py SysReg_xml_A_profile-2026-09.tar.gz \
  ISA_A64_xml_A_profile-2026-09.tar.gz --native target/debug/examples/arm64_rcw_masks_probe
```

Arm Base RevC AEM FVP 11.30.27 verified scalar and paired accesses,
RES0 masks and high-half preservation. It also checked effective
D128 width before alignment, SCR/HCRX and FGT/FGT2 trap routing,
and the EL0 Undefined Instruction outcomes. The fixture leaves the
memory transfer itself to the decoded reference probe. The emulator
ran one modeled core in a one-vCPU QEMU guest with 1.5 GiB RAM.

```sh
llvm-mc -triple=aarch64-none-elf -filetype=obj \
  architectura/tests/reference/fixtures/arm64_rcw_masks_fvp_probe.S -o rcw-fvp.o
ld.lld -m aarch64elf -Ttext=0x80200000 -e _start rcw-fvp.o -o rcw-fvp.elf
FVP_Base_RevC-2xAEMvA -C bp.secure_memory=0 -C bp.dram_size=2 \
  -C bp.vis.disable_visualisation=1 -C bp.terminal_0.start_telnet=0 \
  -C bp.terminal_1.start_telnet=0 -C bp.terminal_2.start_telnet=0 \
  -C bp.terminal_3.start_telnet=0 -C cluster0.NUM_CORES=1 -C cluster1.NUM_CORES=0 \
  -C cluster0.has_arm_v9-4=1 -C cluster0.has_translation_hardening=2 \
  -C cluster0.has_128_bit_tt_descriptors=2 -C cluster0.has_sysreg128=2 \
  -C cluster0.has_tcr2=2 -C cluster0.has_permission_indirection_s2=2 \
  -C cluster0.has_fgt=2 -C cluster0.has_fgt2=2 -a cluster0.cpu0=rcw-fvp.elf
```

### Joint translation for scalar RCW

The opt-in cold Non-secure EL1&0 profile admits both read and write
permissions during one stage-1 walk and, when enabled, one stage-2 walk
of the final IPA. Stage-1 table fetches also use stage 2. A fault prevents
the physical data read, including when a later compare could have
suppressed the write. Traces keep the original VA, backing addresses,
and the effective sharing domain. Typed aborts retain the failing IPA,
DFSC, WnR and S1PTW for the embedding's exception delivery policy.
The scalar profile uses legacy descriptors, direct permissions,
software-managed descriptor flags, and untagged, write-back shareable
Normal memory. Hardware descriptor updates and multi-PE locking require
another backend.
[Arm September A64 ISA and ASL](https://support.arm.com/documentation/109389/)

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_rcw_translation_probe
python formal/arm64_rcw_translation.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  --native target/debug/examples/arm64_rcw_translation_probe
```

Arm Base RevC AEM FVP 11.30.27 verified a translated CAS, both S2 WnR
outcomes, and an S2 fault while fetching a stage-1 descriptor. The
`arm64_rcw_translation_fvp_probe.S` fixture also checks the hardware
ESR, FAR, HPFAR and exception return address. Link this fixture at
`0x80200000` and use the same one-core model settings as the RCW mask
fixture above. The wrapper used one QEMU vCPU and 1.5 GiB RAM.

### Stage-1 D128 translation for paired RCW

`State::rcw_translation_d128` selects the opt-in cold Non-secure
EL1&0 walk with stage 2 disabled. The 4, 16 and 64 KiB geometries
handle supported levels 0–3, TTBR and descriptor skip levels, both
descriptor byte orders and 56-bit output addresses. D128 uses mandatory
permission indirection through effective PIR_EL1 and PIRE0_EL1. Each
descriptor fetch records one single-copy-atomic 128-bit access. AF,
PAN, permission and dirty-bit faults are resolved before paired RCW
can read or modify its target. The joint lease preserves the width and
orders of the protected data access. Stage 2, hardware descriptor
updates, tags and permission overlays are external to this profile.
The decoded probe covers 30 cases and the formal check discharges 170
obligations. Native Windows Arm Base RevC AEM 11.30.27 matched a 4 KiB
paired CAS, two D128 AT preflights, and invalid skip, AF, permission and
PAN faults. Link `arm64_rcw_d128_fvp_probe.S` at `0x80200000` using the
RCW model settings above with `cluster0.has_permission_indirection_s1=2`.
[Arm September A64 ISA and ASL](https://support.arm.com/documentation/109389/)

```sh
cargo build --locked -j 1 -p architectura --no-default-features \
  --features arm64-guest --example arm64_rcw_d128_probe
python formal/arm64_rcw_d128.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  SysReg_xml_A_profile-2026-09.tar.gz --native target/debug/examples/arm64_rcw_d128_probe
```

### Ordered LS64 guest admission

The four LSC64B forms emit one ordered 512-bit event each. The reference
guest admits the acquire load with a zero-mutation bound and the release
stores with a one-mutation bound. The probe checks both byte orders,
status and ACCDATA forms, and store rejection before mutation when the
budget is zero. Four symbolic encoding equivalences use the September
Arm XML, including the register-group restrictions and the guest event
descriptors. Device response and translation policy remain with the guest.
[Arm A64 ISA XML](https://support.arm.com/documentation/109389/) · [Arm LS64 trap controls](https://support.arm.com/documentation/ddi0601/2026-09/AArch64-Registers/SCTLR-EL1--System-Control-Register--EL1-)

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_ls64_probe
python formal/arm64_lsc64b_admission.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  --native target/debug/examples/arm64_ls64_probe
```

The optional LS64 access controls apply to all eight ordered and
unordered forms. They check feature admission, EL3 debug priority,
EL0 SCTLR, eligible EL2 HCRX gates, and the EL3 ACCDATA restriction
before the instruction enters its memory service. Each baseline form
uses a relaxed, single-copy atomic 512-bit memory request. The access
proof compares the September instruction and register XML and discharges
89 SMT obligations. The 154 decoded access checks cover memory request
ordering, trap syndromes, SP alignment before data alignment, and
callback precedence.

```sh
python formal/arm64_ls64_access.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  SysReg_xml_A_profile-2026-09.tar.gz --native target/debug/examples/arm64_ls64_probe
```

Arm Base RevC AEM FVP 11.30.27 verified baseline FIFO transfers, ACCDATA
substitution, EL1 through EL3 traps, and SP and data alignment priority.
Its `ID_AA64ISAR3_EL1.LSCP` was zero, and all four ordered words raised
Undefined Instruction. Ordered transfer and retirement behavior has
native and SMT evidence. External debug priority has ASL and SMT
evidence. The FVP run used one modeled core in a one-vCPU QEMU guest
with 1.5 GiB RAM.
[Arm FVP platform reference](https://documentation-service.arm.com/static/69a9d61ad8672f544bd03349?token=#page=21)

```sh
llvm-mc -triple=aarch64-none-elf -filetype=obj \
  architectura/tests/reference/fixtures/arm64_ls64_fvp_probe.S -o ls64-fvp.o
ld.lld -m aarch64elf -Ttext=0x80200000 -e _start ls64-fvp.o -o ls64-fvp.elf
FVP_Base_RevC-2xAEMvA -C bp.secure_memory=0 -C bp.dram_size=2 \
  -C bp.vis.disable_visualisation=1 -C bp.terminal_0.start_telnet=0 \
  -C bp.terminal_1.start_telnet=0 -C bp.terminal_2.start_telnet=0 \
  -C bp.terminal_3.start_telnet=0 -C cluster0.NUM_CORES=1 \
  -C cluster1.NUM_CORES=0 -C cluster0.has_arm_v9-4=1 \
  -C cluster0.arm_v8_7_accelerator_support_level=3 \
  -C bp.ls64_testing_fifo.buffer_size=1 -C bp.ls64_testing_fifo.op_type=0 \
  -a cluster0.cpu0=ls64-fvp.elf
```

### QEMU-T8030 WKDM compatibility subset

The differential fixture compares the decoded concrete reference
execution with the pinned fork helper and codec over 29 cases for
each target page size from 1 to 16 KiB. It compares all status bits and
both complete RAM pages. Cases include each dictionary tag, sparse
decompression, noncanonical streams, SP selection, buffer aliasing,
capacity rejection and exact-fill rejection. The reference probe also
checks that unsafe streams leave memory unchanged and verifies the
precedence of registered callbacks. The pinned QEMU-T8030 helper runs
inside stock QEMU with its scratch stack mapped as Normal memory. The
fixtures run one at a time with one virtual CPU and 128 MiB of RAM. The
pinned translator source supplies the private opcode dispatch evidence.
The 78 SMT checks cover the budget, dictionary, packing, and scratch
array bounds. Apple hardware packet format, access rules, faults and
ordering require hardware evidence.
[Pinned QEMU-T8030 memory helpers](https://github.com/TrungNguyen1909/QEMU-T8030/blob/fd4b0f790903044d90b8a35fcf03758401252063/target/arm/helper-a64.c#L1180-L1240)
[Pinned QEMU-T8030 codec source](https://github.com/TrungNguyen1909/QEMU-T8030/tree/fd4b0f790903044d90b8a35fcf03758401252063/target/arm)
[Apple hardware compression patent](https://patents.google.com/patent/US11500638B1/en)

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_wkdm_t8030_probe
python formal/arm64_wkdm_t8030.py target/debug/examples/arm64_wkdm_t8030_probe
python formal/arm64_wkdm_t8030_bounds.py
```



### Apple guarded execution success path

The decoded reference probe exercises all 32 GENTER immediates at EL1 and
EL2. It also checks both GEXIT return modes, a changed saved return address,
the opposite guard bank, a policy-supplied fault and legacy binding
precedence. Z3 checks an independent symbolic relation for bank selection,
saved fields and target selection. Stock QEMU probes the 33 raw words for
Undefined Instruction. The QEMU fork provides source evidence for the
relation. The probe leaves hardware admission, live PSTATE resolution,
SP-bank selection, SPRR and fault precedence to the guest.
[m1n1 GXF bring-up](https://github.com/AsahiLinux/m1n1/blob/1c6e5d8914628250709350418546f6bdc426f8cd/src/gxf_asm.S#L21-L94)
[QEMU fork guarded exception entry](https://github.com/jprx/qemu-sptm/blob/bad6336fb24211f8c4e8e946c259bd5b12417340/target/arm/helper.c#L9556-L9601)
[QEMU fork GEXIT](https://github.com/jprx/qemu-sptm/blob/bad6336fb24211f8c4e8e946c259bd5b12417340/target/arm/tcg/translate-gxf.c#L18-L48)
[Arm Architecture Reference Manual](https://developer.arm.com/documentation/ddi0487/md/)

The EL1h GENTER stack fixture reproduces the two decoded SP writes
from the Apple HVF hardware probe. It checks that GENTER parks the
ordinary live SP, activates the existing guarded stack, and that a
later ordinary decoded SP write accesses the guarded live cell while
the parked ordinary value is preserved. The Z3 check compares the
parked-cell representation with two logical stack banks. The fixture
keeps PSTATE, SPRR, admission and GEXIT stack behavior in the guest
policy.
[HVF starting EL1h control](https://github.com/jprx/gxf-playground/blob/9d2b9f22701429e757b73c17b4383aea88dae410/hvf_utils.c#L90-L91)
[HVF mode encoding](https://github.com/jprx/gxf-playground/blob/9d2b9f22701429e757b73c17b4383aea88dae410/aarch64.h#L11)
[HVF instructions](https://github.com/jprx/gxf-playground/blob/9d2b9f22701429e757b73c17b4383aea88dae410/tests/gxf_sp.s#L5-L14)
[HVF bank readback](https://github.com/jprx/gxf-playground/blob/9d2b9f22701429e757b73c17b4383aea88dae410/main.c#L120-L135)


```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_gxf_probe
python formal/arm64_gxf.py target/debug/examples/arm64_gxf_probe
```

### QEMU-SPTM GEXIT stack-bank projection

The optional source-compatibility profile uses the pinned fork's
save-before-return and restore-after-return stack selection. It
covers resolved same-level AArch64 EL1 and EL2 returns, both SP
selectors, both resulting guard states and shared-bank aliasing.
The guest continues to supply admission, PSTATE and SPRR.

The differential script extracts the pinned fork's helper and its
stack save/restore routines, links them into a small freestanding
C guest and compares the resulting stack and control rows against the
lifted Rust example. It uses one vCPU with single-thread TCG and
128 MiB of RAM. This verifies the bank projection using the fork's
helper. The existing stock-QEMU checks cover raw opcode rejection
on the stock CPU model. Public M1 Max boot output corroborates ordinary
GL2h to EL2h restoration indirectly through successful m1n1 startup.
Other rows are scoped to the pinned emulator convention.
[Pinned GEXIT helper](https://github.com/jprx/qemu-sptm/blob/bad6336fb24211f8c4e8e946c259bd5b12417340/target/arm/tcg/translate-gxf.c#L18-L35)
[Pinned stack-bank helpers](https://github.com/jprx/qemu-sptm/blob/bad6336fb24211f8c4e8e946c259bd5b12417340/target/arm/internals.h#L602-L627)
[Hardware boot transcript](https://gist.github.com/amarioguy/6d14f247f8453517c5491986caf9079b)
[Matching m1n1 stack-dependent return](https://github.com/AsahiLinux/m1n1/blob/e971f99c530bc35674371c60c4bab09218eb5df9/src/gxf_asm.S#L12-L58)

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_gxf_probe
python formal/arm64_gxf.py target/debug/examples/arm64_gxf_probe --no-qemu
python formal/arm64_gxf_sptm_oracle.py target/debug/examples/arm64_gxf_probe
```

### ARM64 DAIF

The DAIF probe executes the named register and immediate forms through the
checked reference lifter. It covers the mask matrix, zero-register operands,
EL0 access and routing, the shared PSTATE bank for ESB and EL1 exception
entry, and existing revision-0 bindings. The Python check selects the exact
September 2026 Arm ISA and system-register XML members. The SMT model checks
the four masks, trap admission and routing, and the syndrome fields.

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-guest --example arm64_daif_probe
llvm-mc -triple=aarch64-none-elf -filetype=obj \
  architectura/tests/reference/fixtures/arm64_daif_qemu_probe.S -o daif.o
ld.lld -Ttext=0x40200000 daif.o -o daif.elf
qemu-system-aarch64 -M virt,virtualization=on -cpu max -smp 1 -m 256 \
  -accel tcg,thread=single -nographic -monitor none -serial none \
  -semihosting-config enable=on,target=native -kernel daif.elf > daif.log 2>&1
python formal/arm64_daif.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  SysReg_xml_A_profile-2026-09.tar.gz --native target/debug/examples/arm64_daif_probe \
  --qemu-log daif.log
```

[Arm A-profile architecture reference manual](https://developer.arm.com/documentation/ddi0487/latest)

### Apple ARM64 TSO observation profile

The checked candidate retains the regular Arm graph for every PE. The
embedding selects the Apple TSO mode per PE and identifies its resolved
Normal-memory bytes. The overlay records preserved program order, completed
DMB SY/ISH, and the incoming or outgoing phase of a resolved SWP, LDADD, or
CAS with the original operation retained. A failed CAS applies incoming
locked-read order and contributes a locked write only where the candidate
contains a same-value writeback witness. LL/SC uses its normal read/store
events and ordinary Arm atomic-pair relation.

The original DMB option identifies the additional full-fence cause because
the existing checked fence contract normalizes the observed domain.
A split sequential-reference LSE trace supplies no indivisible witness.
Mode switches within the candidate, Device accesses, and nondata effects
require an external model.

`analyze_apple_m1_m2` also applies the three measured ordering rules in
both Arm and TSO threads. They cover same-location store to acquire,
store to later data across a completed load barrier, and read to later
write. With complete scalar CAS evidence, it checks that a failed
comparison has a matching same-value writeback phase. The embedding
supplies the resolved base Arm acquire-release AMO edges when those edges
fall outside the plain instruction projection. The pinned models and
directed checks treat the two Apple modes and unrelated PE pairs separately.
The measurements are specific to the studied M1 and M2 processors.

The source/model check pins the authors' CAT files and the September Arm
encoding XML. Its directed Rust probe covers the observation graph, cause
provenance and phase admission using the same profile.

```sh
cargo build --locked -p architectura --no-default-features \
  --features arm64-semantics --example arm64_apple_tso_probe
python formal/arm64_apple_tso.py ISA_A64_xml_A_profile-2026-09.tar.gz \
  path/to/apple-tso-litmus --xnu-registers path/to/proc_reg.h \
  --native target/debug/examples/arm64_apple_tso_probe
```

[Apple per-thread ACTLR.TSOEN documentation](https://developer.apple.com/documentation/virtualization/accelerating-the-performance-of-rosetta) ·
[Apple XNU EnTSO register field](https://github.com/apple-oss-distributions/xnu/blob/ac9718fb1af618d5ce8678d0dc6e8a58f252216f/osfmk/arm64/proc_reg.h#L3474) ·
[Pinned M1/M2 model](https://github.com/vijay-nagarajan/apple-tso-litmus/tree/e97e3941582749c9924312999228c7e6632a9c83/models)
