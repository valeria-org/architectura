# Simplification & Formal Proofs (`architectura::simplify` & `formal/`)

`architectura::simplify` (enabled by default via the `simplify` feature) provides self-contained, effect-aware integer analysis and rewriting over `architectura::ir` fragments and functions. Its directed fragment rewrite contract is backed by a machine-checked **Lean 4** model in `formal/`.

## Contexts, Budgets & Strictness

All scratch state, known-bits facts, and telemetry live in a caller-owned `SimplifyContext`—there are **no process-global interners, caches, or thread-local state**. Every entry point (`simplify_fragment`, `simplify_fragment_with_summary`, `simplify_function`, `simplify_function_with_summary`, `simplify_function_unsummarized`) is **transactional**:

- Incomplete (`Completion::Incomplete`) and observation-bound artifacts are rejected on every destructive path—even when `max_iterations` or `max_node_visits` is `0`.
- Candidate rewrites are validated against `Fragment::validate()` / `Function` invariants and remapped across `OriginGraph` and `EffectSummary` before committing. If validation fails, the input IR and provenance remain untouched.
- A deterministic SSA-user worklist recomputes only definitions affected by a local replacement or alias rather than re-analyzing the whole fragment on every wave.

## Known-Bits & Range Analysis (`architectura::simplify::analysis`)

`analyze_known_bits` computes forward dataflow facts for integer values from 1 to 2048 bits. This covers the full AArch64 Z register that can appear in the lift of a scalar FP or AdvSIMD write.

- **`KnownBits`** stores separate known-zero and known-one masks through 2048 bits. The C bit-effects API returns up to 32 little-endian 64-bit limbs per mask.
- **`UnsignedRange` & `SmallUnsignedRange`:** Exact modular interval tracking for comparison proving (`prove_known_bits_compare`, `prove_known_bits_signed_greater`, `prove_unsigned_range_compare`).
- **Shared Production Evaluator:** Constant folding and known-bit transfer share `architectura::core::bitvec` with `architectura::ir` and `architectura::symex`, guaranteeing identical 1–512-bit modular arithmetic, sign/zero extensions, and explicit invalid partial-operation tracking (division by zero, `INT_MIN / -1`, shift count `>= width`, out-of-bounds lanes).

## Demanded-Bits & Consumer Flag Demand

### Fragment Demanded-Bits (`analyze_demanded_bits`)

`analyze_demanded_bits` performs backward bit-liveness over a `Fragment`, returning a `DemandMask` per `ValueId` and per-register read demand (`RegisterReadDemand`). Callers can supply an `OutputDemand` specifying which parent-register bit slices are observed at fragment exit; by default every bit is demanded.

> [!IMPORTANT]
> **Soundness Contract for Narrowed Demand:** Just like `architectura::core::FlagDemand`, narrowing `OutputDemand` is a **consumer assertion** about the surrounding program. A consumer may drop a bit only when that bit is overwritten before any read on **every** path leaving the instruction—including fault, trap, exception, and unwind edges and any unknown exit. Exceptional checkpoints and side effects inside the fragment always retain full demand on their own operands.

### Register Bit Effects (`register_bit_effects`, `RegisterBitAnalysis`)

`register_bit_effects` summarizes one fragment at register level under an `OutputDemand`: `reads` (one `RegisterReadDemand` per read slice), `writes` (one `RegisterWriteFacts` per `WriteReg`/`WriteRegCond`, in program order, with the forward facts of the written value), `indexed_access`, and `opaque_register_effects`. `RegisterBitAnalysis` validates the fragment and runs the forward analysis once, then answers any number of demands.

- **`opaque_register_effects`** lists the `OpaqueRegisterEffect`s that opaque events in the fragment declare (far returns, VMX accesses, `cpuid`, `rdmsr`, ...), in program order. They are not part of `reads`/`writes`: a consumer must treat every `Read` target as fully read, and every `Write`, `Undefined` or `ConservativeClobber` target as holding an unknown value afterwards. The analysis itself already treats an event that may read a target (`Read`, `Undefined`, `ConservativeClobber`) as observing every bit of it, so every earlier write in the fragment to an overlapping register is demanded there; an aggregate target (`AllRegisters`, `AllFlags`, `AllArchitecturalState`) demands every bit of every earlier write, as an indexed register read does.
- A fragment that needs context it does not carry is refused with `AnalysisError::UnsupportedDemand`: incomplete semantics, observation bindings, transaction regions, and each fragment of a repeat instruction on its own. A grouped root whose control is not a repeat is an ordinary instruction.

### Repeat Instructions (`repeat_register_bit_effects`, `RepeatBitAnalysis`)

A repeat instruction (`rep movs`, `rep stos`, `repe cmps`, `repne scas`, `rep lods`/`ins`/`outs`) lifts into a root whose control is `ControlTransferInner::Repeat`, carrying a static body and latch. `architectura::ir::lift_repeat_part` lifts the body or the latch of such a root into a fragment, exactly as the CFG driver does; the root must be lifted with `RtlEmitter::set_instruction_execution_root`.

`repeat_register_bit_effects(root, body, latch, &demand)` (or `RepeatBitAnalysis::new(root, body, latch)` for several demands) checks that the three fragments are one execution's root, body and latch, and summarizes them for any number of iterations, including none, and for a fault in any of them:

- `reads` is the union of the three fragments' reads. Each fragment is analysed with every register bit read anywhere in the group (register reads and opaque reads) fully demanded at its exit, since a later iteration may read it, and with the consumer's `demand` on every other bit. When the body or the latch may fault, or a fragment reads a register it does not name (an indexed bank access or an aggregate opaque read), every bit is demanded at every exit instead.
- `writes` lists the root's writes, then the body's, then the latch's, each with the forward facts of its own fragment, which hold in every iteration. Body and latch writes are reported `conditional`: they do not happen when the repetition ends before its first iteration.
- `indexed_access` and `opaque_register_effects` combine the three fragments in the same order.

### Static Flag-Demand Inference (`infer_flag_effects_for_insn`)

For consumers lifting one instruction at a time into their own IR, `architectura::core::FlagDemand` (read via `IrEmitter::flag_demand`) lets the micro-op VM suppress entire per-flag computations and dead pure intermediates feeding only undemanded flags—while preserving the exact relative op sequence of every demanded flag. `architectura::core::infer_flag_effects_for_insn` computes a static `FlagEffects` summary (flags read, written, undefined, defined on all paths, or unbounded) for a decoded instruction form without executing it.

## Effect-Aware Rewrite Rules & Telemetry

`architectura::simplify` only replaces or aliases **pure integer definitions**. Loads, stores, probes, atomics, fences, traps, faults, opaque intrinsics, and register writes retain their order and stable `EventId`s.

### The 31 `RuleId` Families

| Category | `RuleId` Variants |
| --- | --- |
| **Constants & Identities** | `ConstantFold`, `AddZero`, `SubZero`, `MulOne`, `MulZero`, `BitwiseIdentity`, `BitwiseAnnihilator`, `ShiftZero`, `DivideOne`, `RemainderOne`, `ConvertNoop` |
| **Same-Operand & Select** | `SameOperand`, `SelectConstant`, `SelectSameArms`, `CompareSameOperand` |
| **Boolean & Comparisons** | `BooleanCompare`, `CompareInversion`, `CompareCanonicalOrder`, `SelectToMask`, `KnownMaskRedundant`, `KnownConstantResult` |
| **Algebraic & Bitwise** | `DoubleUnary`, `AffineCancellation`, `NegatedArithmetic`, `ComplementaryBitwise`, `ConversionChain`, `RotateInverse` |
| **Packed Lanes** | `ExtractInsertedLane`, `ExtractDisjointLane`, `InsertExtractedLane`, `OverwriteInsertedLane` |

### Partial-Operation & Choice Guards

A rewrite **never** erases a partial-operation validity obligation or alters choice correlation:
- `(x + y) - y`, `(x - y) + y`, `x & 0`, `x * 0`, inverse rotates, and packed-lane cancellations drop a retired dependency **only** if that operand is proven defined (cannot divide by zero, overflow signed division, or shift by `>= width`).
- `Unspecified` choices at `ProducedValue` scope without a correlation key may be eliminated by DCE only if all uses are gone; keyed `InstructionExecution`, `FreshPerObservation`, `ConstrainedUnpredictable`, `ImplementationDefined`, `Environment`, `Entropy`, and `Uninitialized` choices are preserved.

### Per-Rule Decision Telemetry

`RuleStats` / `RuleDecisionStats` distinguishes:
- `considered`, `applied`, `declined` (proof refused), `deferred` (another rule fired first)
- `choice_sensitive` and `potentially_invalid` orthogonal flags
- `budget_limited` when stopped at `SimplifyOutcome::IterationLimit` or `SimplifyOutcome::NodeVisitLimit`

## Lean 4 Formal Proofs (`formal/`)

The `formal/` Lake project (pinned to **Lean 4.32.0**, standard-library-only, no `sorry`, no custom axioms, no `unsafe`, verified via `lake build` and `AxiomAudit.lean`) formalizes the strict, semantics-preserving transformation contract of `architectura::simplify` and whole-function CFG sealing:

| Module | Contents |
| --- | --- |
| `Archsem/Word.lean` | Concrete `BitVec` semantics and explicit invalid-partial-operation reasons |
| `Archsem/Expr.lean` | Typed pure expressions, lazy `select`, inputs, and site/correlation-keyed `Choice`s |
| `Archsem/Rewrite.lean` | All 31 `RuleId` names plus proof-carrying local steps, congruence, and guarded cancellation/annihilator rules |
| `Archsem/Behavior.lean` | Observation profiles, protected event contracts, domain-checked choice plans, behavior sets, and certified deletion-ledger cleanup |
| `Archsem/CFG.lean` | Scope/epoch/generation-indexed CFG completion, unique block/entry obligations, closed targets, total outer-value remapping, and sealing certificates |
| `Archsem/Soundness.lean` | Main theorem `simplifyFragment_behavior_equiv`, complete mapping records, and transactional rollback |
| `Archsem/Examples.lean` | Regression witnesses (e.g., correlated-choice cancellation and refusal to totalize unconstrained division) |

> [!NOTE]
> **Proof Boundary:** The Lean development is a denotational unfolding of validated acyclic SSA rather than extracted Rust. It verifies the proof-carrying transformation contract (`AnalysisCertificate`) and modeled architectural projection—not the compiled Rust `choose_rewrite` implementation itself, which is cross-checked by `architectura::simplify` property suites and `architectura::symex`'s `transform-check` feature.
