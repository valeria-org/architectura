# Bitwright 0.34 integration audit

The native workspace, fuzz lockfile and both standalone hosts resolve 0.34.0.
The [upstream changelog](https://github.com/valeria-org/bitwright/blob/d32b89676e8a44ebe1e75ac033a7e7b728170d27/CHANGELOG.md)
includes changes to mixed-width simplification, sparse bit demands and proof
search. Old printed terms, node IDs and expression hashes are unsuitable as
semantic oracles. Rebuild external caches that persist Bitwright hashes.
Callers of `symex-interop` need a matching direct dependency. See the
[consumer guide](../../docs/symbolic-execution.md#bitwright-034).

## Review findings

| Boundary | Invariant and change |
| --- | --- |
| [Translation](../../architectura/src/symex/shadow.rs) and [guarded values](../../architectura/src/symex/guarded.rs) | Exact input width and signed operation select the Bitwright operation. The total payload travels with an invalidity predicate. Keep division by zero, signed minimum divided by −1 and raw out-of-range shift/rotate counts observable. Strict select evaluates both arms. Branch merge evaluates the chosen arm. Compare reach and definedness before payloads. |
| [Facts](../../architectura/src/symex/expr_facts.rs) and [paths](../../architectura/src/symex/feasibility.rs) | Reusing a database across arenas formerly allowed a local ID to hit an unrelated cached value. Cache ownership now follows the arena across moves and includes the semantic generation. Query temporary assumptions via `known_bits_under`. A fixed payload still has a definedness obligation. A contradiction remains infeasible even for a literal or a partial guard. |
| [Extensions](../../architectura/src/symex/semantic_ext.rs) | Reject incomplete result tuples. Block a rejected transfer from re-entering through opaque projection facts. Validation samples signatures and arguments, so the provider still owns totality and correctness for the full input space. |
| [Rewrites](../../architectura/src/symex/simplify.rs) and [saturation](../../architectura/src/symex/saturate.rs) | A cutoff used to settle a root permanently. Keep valid partial progress for the call and leave interrupted results retryable. Include guard checks and arena allocation failures. Require matching invalidity after lifting. A shared budget constructor opts into bounded rewrite work and activates saturation only with a separate search allowance. |
| [Obligations and SMT export](../../architectura/src/symex/smtlib.rs) | Replay completed models against the original guarded pair, including inputs eliminated by simplification. Keep distinct choice labels and both correlated domains. Rotation wraps the payload count while its validity test uses the raw count. Unsupported native path conditions remain undecided and are preserved in SMT export. |
| [Transform validation](../../architectura/src/symex/transform_check.rs) | The checker already evaluates original terms. The regression replays the reported assignment using modular arithmetic. A nonzero operand alone cannot distinguish addition from subtraction at the sign bit. |
| [Foreign IR](../foreign-ir) | Keep a single context for both sides, validate model widths, replay in the independent interpreter and expose the complete unknown through `compare_observing` before the context is released. The compact benchmark report classifies stops. |

### What each result establishes

- A simplification preserves a term under its stated assumptions. A partial
  result may be usable and still merit a retry. Keep expression, path and
  invalidity together. A local simplification cannot enter an unconditional
  cache unless the reliance is empty.
- Validity asks whether every allowed assignment satisfies a one-bit predicate.
  Equivalence asks whether the compared observations agree on every allowed
  assignment. A counterexample refutes the universal claim at one input.
  Only a proof of the opposite polarity can establish universal falsity.
  The native facts API's `Truth::False` explicitly proves that opposite.
- A constant needs one proved value. Variation needs two allowed models
  producing different values. A syntactically nonliteral term can be constant.
  Check path feasibility separately when vacuity matters, especially with
  disjoint domains of correlated choices.
- Retain the full `Unknown`, its originating context and assumptions. For
  `Guarded { unless, exact, why }` the claim holds outside the guard under
  those assumptions. Only an exact guard also identifies failure inside it.
  Use `reason()` solely to classify a stop. A search or circuit limit can
  justify another stage. Cancellation, unsupported operations and opaque
  checks remain distinct. The batch fixture checks returned guards in each
  caller's own context, including warm hits.

### Ownership and resource policy

Native `symex` already reuses one shadow per arena, memoized meanings, a
compiled standard engine and one allowance per `simplify_many` call. Retain
that arrangement. The examples below use `bitwright/prove` in a standalone
Cargo workspace. A batch stage can issue multiple proofs with independent
allowances. Its limits cannot replace the native shared work budget.

Let the engine propagate demand from explicit masks and extracts. The native
regression checks all 256 pairs of four-bit inputs through signed and unsigned
extensions, a carry-producing sum, product, mask and arithmetic shift.
Dropping a high bit before a carry, treating a sign extension as a zero
extension or dropping a fault in an unused payload changes the observation.
Native full-width known-bit queries already handle values wider than the
512-bit scalar boundary. No additional unbudgeted exact-value query is needed
on every rewrite.

Use short-lived sessions scoped to one caller and semantic configuration.
Group only compatible registries and declarations. Ordered assumptions are
part of each request. Do not copy raw expression handles across contexts.
Explicit worker counts bound parallelism within a call. A portfolio keeps
one store per stage, and the 32,768-node threshold is checked between calls.
It provides no hard peak memory bound. Enforce host admission limits separately.

### Behavior change in the paired SMT query

The obligation builder emits definedness roots for partial outputs.
Previously the default equivalence export asserted every such root on both
sides, excluding inputs where validity disagreed. Paired export now compares
the definedness predicates as observations while keeping explicit assumptions
and choice constraints. Single-obligation export is unchanged. Set
`config.smtlib.assert_definedness_roots` explicitly to restrict a paired query
to the common defined domain. Recheck earlier proofs involving partial outputs.

As a concrete check, rotate the 8-bit value 1 by 9 and compare to 2 for
left rotation or 128 for right rotation. The totalized values match and the
raw count is invalid. With Z3 4.15.4, both emitted default queries were
satisfiable. Both explicitly restricted queries were unsatisfiable, as were
both payload-only queries. Native in-process checking retains `Unknown`
for obligations with explicit definedness roots.

## Measurement design

The native fixture in [main.rs](src/main.rs) uses six widths (4, 8, 13,
32, 64 and 128 bits), mixed extensions up to 256 bits, masked products,
arithmetic identities and cancelled signed divisions and shifts. A cold
iteration constructs an arena and simplifies 24 roots with one allowance.
Warm runs repeat the same roots in that arena. The path test alternates
`x == 0` and its negation on a 13-bit input. An independent one-unit
attempt followed by a normal allowance tests retry behavior.

The [batch fixture](src/batch.rs) constructs fresh contexts every round.
Six contexts with widths 8, 13 and 32 twice issue six requests each. A
cycle starts with cleared session stores and `x = 0`, switches to `x = 1`,
then repeats both paths warm. Timings cover just dispatch through replies.
Replay and correctness checks run outside that interval. All variants
validate the simplification against the original expression on all eight-bit
inputs and selected wider inputs. They replay every reported counterexample
and both witnesses of variation, check path membership and exercise every
returned validity guard. The independent square predicate has a counterexample
at `y = 1234` for `x = 0`. It holds for `x = 1` because a square cannot be
3 modulo 4.

Each full-cap proof allows 8,192 circuit nodes, 4,096 conflicts and 200,000
propagations. Random sampling and automatic enumeration are disabled in this
fixture. The small first stage permits 128 nodes and keeps the remaining
settings. Splitting is disabled. Compare physical tasks solved separately
from logical per-question costs, which are charged even for hits.

## Release measurements

Windows x86-64, Intel Core i5-9600KF, Rust 1.100.1 MSVC. Times measure
steady processes after setup. Cold refers to a fresh arena or cleared
session stores, with compiled rules already initialized. Peak memory is
the process peak working set sampled via psutil every 5 ms, including
code pages. It is separate from the foreign fixture's heap counters.

### Native simplification before guard deferral

The [initial run](native.csv) used four processes per build in ABBA BAAB
order. Each timed 500 fresh arenas, 50,000 warm calls and 1,000 alternating
fact queries. These are medians of process means.

| Build | Cold per 24 roots | Warm per 24 roots | Path query | Peak working set |
| --- | ---: | ---: | ---: | ---: |
| v0.5.0 with 0.32.36 | 1.153 ms | 809 ns | 5.79 µs | 12.25 MiB |
| Migrated, 0.34.0 | 1.411 ms | 837 ns | 6.12 µs | 13.52 MiB |

Both reduced 84 reachable nodes to 72, changing 6 of 24 roots. The original
one-unit run prevented a successful later rewrite. The migrated build
recovered it. Cold time rose 22.4% on this mix. The cold process means
ranged from 1.036 to 1.181 ms before and 1.367 to 1.452 ms after.

A second run added a control built from the unmodified v0.5.0 source
with only its Bitwright version changed to 0.34.0. All six permutations
of the three build orders ran once each (rows 9–26 of [native.csv](native.csv)).
Each build also ran the four [families](families.csv) separately. Each
family got its own arena, one warmup, and 500 iterations timing just the
six simplifications. These intervals exclude fixture construction and
destruction and cannot be summed to recover the cold total.

| Build | Cold, ms | Warm, ns | Facts, µs | Carry, µs | Sparse mask, µs | Cancelled SDiv, µs | Cancelled AShr, µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.32.36 | 1.072 | 839 | 5.93 | 112 | 200 | 518 | 102 |
| 0.34.0 dependency only | 1.419 | 826 | 6.78 | 121 | 220 | 797 | 112 |
| 0.34.0 migrated | 1.471 | 841 | 6.48 | 121 | 219 | 779 | 110 |

Cold cost rose 32.4% for the dependency-only build and 37.3% for the
migration. The two 0.34.0 distributions overlap. The signed division
fixture accounts for the largest absolute difference. Its subtraction
cancels the quotient but must retain the fault condition. All builds
changed all six carry roots and left the other three families unchanged.
The dependency-only build still missed the retry. This isolates a cost
already present with the version change. It does not identify a particular
Bitwright pass or establish the impact on production workloads.

The [signed division investigation](division.md) separates the quotient
from its fault predicate. Deferring predicate simplification until a
replacement needs checking and reusing scratch buffers reduced the cold
batch from 1,353 to 452 µs in a new paired run with published 0.34.0.
The definedness and retry requirements remain in force.

### Independent proof sessions on 0.34.0

[Medians across five fresh processes](batch.csv), 25 cycles per mode in the same order.
Each cell is **µs per 36 questions**. The first two columns are cold and
changed assumptions. The next two revisit those exact paths in fresh contexts.

| Schedule | Workers | Cold | Changed | Warm 0 | Warm 1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Interleaved serial calls | 1 | 47,693 | 16,024 | 45,474 | 15,861 |
| One session per width | 1 | 21,493 | 7,352 | 76 | 76 |
| Grouped contexts | 1 | 22,169 | 7,677 | 87 | 81 |
| Grouped contexts | 3 | 12,897 | 3,501 | 98 | 77 |
| Grouped, adaptive | 3 | 11,930 | 3,007 | 89 | 77 |
| Adaptive, 128 nodes only | 3 | 8,280 | 3,002 | 89 | 75 |
| Adaptive, 128 then 8,192 nodes | 3 | 16,779 | 2,933 | 111 | 75 |

- The interleaved control alternates incompatible declarations of the same
  symbols. A session keeps the stores from its most recent call. This order
  defeated reuse and solved 3,600 tasks per process. Sessions partitioned by
  width and grouped contexts both solved 825 first-stage tasks. Grouping
  served 1,950 stored answers and 825 within-call duplicates. The three
  workers improved cold throughput here. A warm caller can stay serial.
- All six rewrites per round changed. The full-cap policies produced the
  same decisions, 24 and 18 replayed models per path, and logical charges of
  30,172 and 360 propagations. One and three workers matched. The process
  peak across all schedules was 24.60 MiB (median peak working set).
- The small stage alone left six guarded unknowns on path 0. Its logical
  charge was 412 propagations there. The second stage retried 300 of 3,600
  requests including warm hits. It resolved all six, with higher cold cost
  than the full-cap adaptive session. Keep retries optional. A separate
  one-node constant detection test exercises a guarded unknown on cache hits.
  Additional tests exercise a still-inconclusive second stage and verify
  that a lone cancelled request never reaches that stage.

### Foreign IR control

The [independent host](../foreign-ir/README.md#bitwright-0340-migration)
compares its original 0.32.50 build to this migration. Across 168,000 timed
calls, verdicts, replayed inputs, expression counts and solver work agreed.
The sum of ten process medians changed by −0.46%, allocation calls per suite
by −1.89%, and the largest peak live heap stayed at 267,345 bytes. The
p95 maximum gaps between cancellation polls increased on the zero-divisor
and truncated-shift cases. These are intervals between host checks and give
no hard bound on latency.

### Recommendation and open questions

For an opt-in proof host, group ready requests in a bounded caller-owned
session. Use compatible session partitions for streaming arrivals. Try
adaptive mode under the host's own quality tests. Keep the existing native
feature set and work accounting. These fixtures do not establish that the
same settings help larger graphs, highly diverse registries or contention
between tenants. The benchmark fixes policy order and does not isolate
memory per session or measure hard cancellation deadlines.

## Reproduce

From the repository root with Rust 1.100.1 or compatible, run these checks.

```sh
python scripts/check-symex-features.py
cargo test --locked -p architectura --features x86,transform-check,symex-interop --lib
cargo test --locked -p archsem-examples --test external_symbolic_consumer
cargo test --locked -p archsem-benchmarks --bench semantics_pipeline -- --check
cargo test --locked --manifest-path experiments/bitwright/Cargo.toml --features batch
cargo run --release --locked --manifest-path experiments/bitwright/Cargo.toml -- native 500
cargo run --release --locked --manifest-path experiments/bitwright/Cargo.toml -- families 500
cargo run --release --locked --manifest-path experiments/bitwright/Cargo.toml --features batch -- batch 25
```

For the native control copy this standalone package to a scratch directory,
point `architectura.path` at a clean v0.5.0 checkout's `architectura` crate
and change only the direct version pin to `=0.32.36`. Regenerate its standalone
lockfile before running the native command. Keep batch disabled for both native
binaries. For the dependency-only control, change just the Bitwright version
in the v0.5.0 workspace manifest and the standalone pin to 0.34.0.
Use separate target directories or save the executables before the next build. The [foreign IR comparison](../foreign-ir/README.md) has its own
runner for saved binaries and tracks allocations and live heap separately.

Timings are observations, never test thresholds. Prefer rerunning the same
workload on the deployment hardware before choosing a scheduling policy.
