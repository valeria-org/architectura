# Direct symbolic instruction emission

The [experimental emitter](src/emitter/mod.rs) accepts one checked lift into a
caller-owned Bitwright context. The lifter pushes immutable expressions through
`IrEmitter`. The host keeps the original `SemanticControl<Expr>` and the ordered
effects. This avoids constructing a fragment, a function, register SSA and a
symbolic program for an instruction that needs no later replay.

## Host contract

1. Set a Bitwright node cap and a separate host memory ceiling. Supply the
   matching register file, explicit parent register inputs, a byte memory and
   its entry version. Set persistent choice bindings by scope and key, using
   the complete request and a corresponding expression in this context.
2. Create one `Emitter` per execution. Pass it through the architecture's
   checked lift. Only narrow `flags` if every dropped flag is dead on all
   outgoing edges, including exceptions. Expressions are eager so an unused
   divide can still invalidate a path. Snapshots retain the original handle.
3. Pass the lift result directly to `finish`. Treat every `Err(Stop)` as
   inconclusive and discard the job. The first deferred callback error wins.
   The immutable entry state remains usable. Unreachable arena allocations
   and memory versions still consume space.
4. For each nontrapping successor intersect its guard with `normal` and the
   host's incoming path. Use `normal_state()` only there. Process each
   `failures` guard separately. These already include terminal traps. Keep
   invalid arithmetic distinct from architectural faults. Preserve fault
   kind, error code, trap payload, attempted effects and committed effects.
   The host resolves indirect transfers, calls, stops and decode transitions.
   Completing one lift supplies no whole-program verdict.

The [tests](tests/emitter.rs) show the complete calls. Parent updates use the
manifest's alias map and explicit merge or extension policy. Guarding the
entire parent update preserves upper bits on a suppressed write, including
unselected slots in an indexed register bank. Instruction keys correlate
inside one emitter. Fresh observations stay independent.
Persistent inputs must correspond explicitly across jobs. A missing register
or persistent binding stops execution.

Each event guard describes an attempt. A memory event's `completed` guard
controls the actual transfer. Ignore a failed load's payload. Evaluate the
guards within each exceptional exit's attempted and committed prefixes.
`fault_state(i)` selects the visible state by those checkpoints. Restartable
faults roll back to the last commit or entry. Progressive faults and traps
retain preceding effects. Invalid operations have no fault state.

The [memory policy](src/emitter/access.rs) accepts unordered ordinary RAM in
one byte-addressed data space with explicit endianness. The mandatory host
classifier must resolve address-dependent volatility, reject possible device
I/O and report any access fault as a pure predicate. A known false guard
skips both classification and access. A symbolic guard gates the attempt,
fault and version change. The pilot refuses non-exact fidelity, outstanding
fidelity reasons, constrained choice domains, repeats, delayed control,
opaque effects, atomics, fences, non-exact progress, abort visibility and
unsupported memory contracts. Keep the native path for analyses requiring
its provenance, replay, policy adapters or validation artifacts.

The host budget charges a visit per instruction, steps for value and effect
callbacks, indexed slots and control edges, and one memory operation per
potentially active access. A checked lift that exceeds its limits reports
`Stop::LiftLimit`. Terminal guard, destination and link expressions must
belong to this job. Polls include the final return. Checked lifting, each
Bitwright operation, the host's classifier, control validation and state
materialization are non-preemptible. A latched error suppresses subsequent symbolic work while
the checked lifter unwinds through its remaining callbacks.

## Reproduce

The recorded timings use Bitwright 0.32.50. See the [version comparison](scaling.md#bitwright-034-recheck)
for the corresponding revision and the 0.34.0 checks.

From `experiments/foreign-ir` with Rust 1.100.0 run

```sh
cargo +1.100.0 test --locked --features emitter --test emitter
cargo +1.100.0 test --locked --features emitter,typed-pcode --test emitter
cargo +1.100.0 run --release --locked --features emitter --bin measure-emitter > emitter.csv
```

[Four synthetic AArch64 instructions](src/emitter/fixtures.rs) take X1 and X2
as symbolic inputs and write X0. ADDS also exposes NZCV. Tests compare all
register values with concrete reference execution and native symbolic
execution at four assignments per instruction. Separate fixtures exercise
x86 store and reload against reference memory, x86 DIV with explicit machine
choices, snapshots, aliases, suppressed accesses, fault visibility,
cancellation and budget exhaustion.

With both features enabled a differential test lifts the four instructions
independently into symbolic expressions and raw P-Code. It feeds identical
symbolic inputs to the [typed reader](src/typed_pcode.rs), checks exhaustive
fallthrough, the next address and unchanged RAM, and proves agreement of all
observed registers for every input pair. NZCV is compared over the complete
canonical predicate bytes. This is the only bridge between the two paths.

The [benchmark](src/bin/measure-emitter.rs) starts a fresh job per instruction
after warming each route. Both include decoding, input setup, lifting,
execution and teardown. Native builds and executes a one-block function with
a synthetic return. Direct handles the fallthrough immediately. Neither runs
a solver. All eight timed cases completed with no unsupported or inconclusive
outcomes. [Raw measurements](emitter.csv) were collected on an AMD Ryzen 9
7950X3D. Times are medians of 21 batch means, with 16 jobs per batch and
alternating route order.

| Instruction | Route | µs/job | Allocation calls | Peak live bytes | Arena nodes |
| --- | --- | ---: | ---: | ---: | ---: |
| ADD | Direct | 9.49 | 194 | 12,652 | 5 |
| ADD | Native | 88.53 | 763 | 54,134 | 7 |
| SUB | Direct | 9.26 | 194 | 12,652 | 5 |
| SUB | Native | 84.19 | 761 | 54,134 | 7 |
| EOR | Direct | 10.18 | 194 | 12,652 | 5 |
| EOR | Native | 88.98 | 781 | 54,338 | 7 |
| ADDS | Direct | 12.35 | 201 | 12,652 | 25 |
| ADDS | Native | 248.32 | 2,097 | 135,224 | 34 |

Allocation calls and peak live requested bytes come from a separate warmed
job on the measuring thread. Node counts describe different representations,
the direct Bitwright context and the native expression arena. The native
route also constructs provenance, CFG and replay machinery. The direct route
cost less for these one-shot jobs. Reusing an already built function changes
the comparison. Measure generic graph traversal separately with matched
visitors on borrowed IR.
