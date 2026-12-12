# Cold simplification of signed division

**Use the Architectura change with published Bitwright 0.34.0.** The
[24-root fixture](src/main.rs) took 452 µs cold, down from 1,353 µs
immediately before this fix and 1,031 µs on v0.5.0. The optional Bitwright
experiment helped a direct guard query but did not recover the batch
regression by itself. These are local results for this mix of expressions.

## Where the time went

Let `q = sdiv(x, y)` at width `w`. The benchmark simplifies `q - q`.
Bitwright already folds the subtraction's **payload** to zero during
construction. Architectura still owes the **fault predicate**
`(y == 0) || (x == signed_min(w) && y == -1)`. Returning an unconditional
zero would lose both faults. The same guard applies to signed remainder.

The previous traversal submitted `[zero, fault]`, found no change to the
payload and discarded the simplified guard. It descended into the quotient
and submitted `[q, fault]`. The second submission could use the memo.
The first one paid to optimize a predicate for which there was no use.

[Direct measurements](division-components.csv) time Bitwright alone. Each
entry is the median of seven process means, 350 fresh contexts per shape
and width in each process. Setup and edge checks are outside the timer.
The eager shape includes both submissions in one context. Work units are
deterministic accounting charges and can have different running times.

| 32-bit shape | 0.32.36, µs | 0.34.0, µs | Pass work, old → new |
| --- | ---: | ---: | ---: |
| Quotient alone | 6.05 | 6.12 | 21 → 21 |
| Unsigned zero-divisor test | 13.28 | 14.27 | 34 → 34 |
| Signed fault | 76.23 | 107.55 | 186 → 249 |
| Signed fault without contextual propagation | 69.82 | 103.72 | 186 → 195 |
| Both eager submissions | 81.13 | 116.08 | 192 → 309 |

The older standard strategy already left context propagation off. Its
two corresponding rows measure the same policy and illustrate timing noise.
The new default context pass charged 54 units for this predicate. The 3×3
interval grid charged nine. Counting work alone overstates the contribution
of contextual propagation to elapsed time.

A [separate observer run](division-phases.csv) measured the comparison
phase at 41.4 → 69.0 µs for the 32-bit guard, accounting for about 74% of
the observed increase in total engine time in that run. The guard was
unchanged. This phase now also tries multivariate interval minimization.
To isolate it, four runs used the same instrumented 0.34.0 binary, changing
only where the candidate search stopped in `engine/pass/intervals.rs`.

| Diagnostic build | 32-bit comparison phase, µs | 128-bit comparison phase, µs |
| --- | ---: | ---: |
| `cut`, instrumentation only | 68.1 | 50.2 |
| `synth`, stop just before synthesizing the table | 60.6 | 51.2 |
| `grid`, skip grid search after Boolean normalization | 52.7 | 50.7 |
| `all`, skip interval minimization at entry | 45.1 | 47.6 |

These controls were confined to disposable builds. The grid applies to
interval variables up to 64 bits. The 128-bit guard still cost 240 pass
units, and its remaining slowdown has other contributors. The observer
records 1,000 fresh contexts per width and process, seven rotating orders.
Phase intervals include observer overhead. Work outside phase callbacks,
including context propagation, contributes only to the total column.

## What changed

[Architectura](../../architectura/src/symex/simplify.rs) now simplifies the
payload first. If a partial node already has a literal payload or yields no
replacement, it still visits its inputs. When a candidate exists, identical
guard handles in the same context suffice. Introducing a guard is rejected.
Dropping a guard requires it to simplify to zero. Two distinct guards must
simplify to the same expression. An inconclusive comparison keeps the
original operation and permits simplification of its children. The engine
shares a work allowance and temporary buffers for the call. A cutoff leaves
the result retryable. No divisor or path assumption is added.

The separate Bitwright experiment (`optimized` in the direct measurements)
avoids allocating complements to price simple intervals and skips synthesis
when the current leaf count meets a lower bound. On a fully specified
single-word grid of symbols, k unary tests of one variable distinguish at
most 2^k functions of the remaining variables. Here the dividend needs at
least one test and the divisor needs two. The existing three leaves already
meet that bound. The experiment retains all care checks and work charges.
The direct 32-bit guard fell from 107.55 to 96.69 µs. This optimization
has little opportunity to help this host after deferral. It needs broader
workloads before an upstream adoption decision.

## Native results

[Process data](division-host.csv) use the [original fixture and machine](README.md#measurement-design)
in release mode. Six cyclic orders put each build in each position once.
Values are medians of process means. Each process timed 500 fresh arenas
including construction and destruction, 50,000 warm calls and 1,000
alternating path queries. The division column times only simplification of
six cancelled quotients in fresh arenas at 4, 8, 13, 32, 64 and 128 bits.
Independent family measurements exclude setup and cannot be summed.
Working set is the median process peak in MiB, sampled every 5 ms.

| Build | Cold, µs | Warm, ns | Facts, µs | Division, µs | MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| `old` v0.5.0 + 0.32.36 | 1,031 | 804 | 5.56 | 502.3 | 12.17 |
| `before` initial migration to 0.34.0 | 1,353 | 810 | 6.36 | 749.1 | 13.42 |
| `lazy` guard deferral alone | 474 | 842 | 6.49 | 41.4 | 12.68 |
| `after` deferral + scratch reuse | 452 | 785 | 6.78 | 39.4 | 12.46 |
| `bwfix` initial migration + Bitwright experiment | 1,375 | 803 | 6.43 | 711.2 | 13.58 |
| `both` both changes | 443 | 780 | 6.46 | 38.4 | 12.68 |

Cold process means spanned 1,338–1,454 µs before and 434–480 µs after
the host change. The two builds with deferral and scratch reuse overlap.
Warm calls and alternating facts are separate paths. The facts median
increased and individual samples were noisy. No speedup is claimed for
those queries. All builds reduced 84 reachable nodes to 72, changed the
six carry roots and left the three other families intact. Only the original
v0.5.0 build failed to recover the rewrite after a one-unit attempt.

### When the quotient survives

A [follow-up](division-workloads.csv) compared the same two Architectura
revisions with published 0.34.0. Let `C(a,b) = (a & b) + (a | b)`, which
can become `a + b`. Four processes per build ran in ABBA BAAB order. Each
process interleaved the four cases below, with one warmup and 2,048 fresh
arenas per case. Only the first `simplify_many` call was timed. The first
three cases cycle through the six fixture widths, one root per arena.
The last uses all six roots per generated graph from the extended test.

| Median time per call | Before, µs | After, µs | Reduction |
| --- | ---: | ---: | ---: |
| `sdiv(x,y)` | 127.6 | 12.2 | 90.5% |
| `C(sdiv(x,y),x)` | 144.4 | 28.9 | 80.0% |
| `sdiv(C(x,y),y)` | 286.3 | 285.5 | 0.3% |
| Generated graphs | 663.0 | 577.9 | 12.8% |

When the dividend changes, the overflow predicate changes shape too.
That case still needs a guard comparison and the timing ranges overlap.
Both builds rewrote every carry case and kept every bare quotient.

## Correctness and repeatability

The [regressions](../../architectura/src/symex/simplify/guard_tests.rs)
compare charged work against the bare quotient, check reachable versus
impossible faults, retry after a cutoff, and exhaust four-bit input pairs
for cancelled signed division and remainder with a reducible child.

The extended test uses 2,048 generated graphs at 1, 2, 3, 4, 8, 13, 64
and 100 bits. Each has six roots. It exhausts the two inputs through
four bits and uses 48 assignments per wider graph including boundary cases.
Before and after the host change, cold and warm outputs agreed with the
independent reference evaluator on 817,152 root/input pairs per build,
including 499,233 invalid observations. These samples do not prove
equivalence at all wider widths.

Summing each graph's unique reachable nodes across the corpus gave 44,531
initially, 42,534 after the initial migration and 42,514 with the fix.
Compared with the migration, 16 graphs shrank, five grew and 2,027 had the
same count. Changed roots went from 7,899 to 7,892. The order of engine
queries can change sharing and the resulting normal form.

Run the [native commands](README.md#reproduce) and these probes from the
repository root. The standalone examples also work against 0.32.36 with
the version pins described in the native instructions.

```sh
cargo run --release --locked --manifest-path experiments/bitwright/Cargo.toml --example division -- 350
cargo run --release --locked --manifest-path experiments/bitwright/Cargo.toml --example division_phases
cargo test --locked -p architectura --features symex --lib symex::simplify::guard_tests -- --include-ignored --nocapture
```

The checked-in configuration uses published 0.34.0. The diagnostic controls
and the optional Bitwright experiment require separate builds. No timer
threshold or optimizer bypass is part of the production configuration.
