# LLVM consumers and Taroo

**Keep LLVM refinement in the LLVM validator.** The experimental guarded
API can compare specific scalar observations after a host has supplied
their semantics. It cannot certify a general LLVM rewrite.

The [LLVM comparison tests](../experiments/foreign-ir/tests/llvm.rs) use Bitwright's
existing LLVM subset in both directions. They cover a shift that can yield
poison and an unconditional division whose result is masked by a select.
The interop build also replays the shift witness through the guarded interface.

## Which path actually runs?

| Consumer | Instruction semantics and lowering | Validation |
|---|---|---|
| Rust with `architectura/llvm` | [`LlvmEmitter`](../architectura/src/llvm/mod.rs) implements `IrEmitter` using LLVM's C API. Register SSA replay is also available. The [arithmetic backend](../architectura/src/llvm/arith.rs) emits direct LLVM division and shift instructions. | `llvm` enables `ir` and `llvm-sys`. It neither requires symbolic execution nor validates arbitrary LLVM input. |
| [Taroo at ea85d871](https://github.com/valeria-org/taroo/tree/ea85d8716929e7f4bcf84533efd4db7b164fb1e4) | Its [C++ lifter](https://github.com/valeria-org/taroo/blob/ea85d8716929e7f4bcf84533efd4db7b164fb1e4/src/sem/lifter.cpp) requests Architectura RTL through `archsem-capi`. Its [translator](https://github.com/valeria-org/taroo/blob/ea85d8716929e7f4bcf84533efd4db7b164fb1e4/src/lift/translator.cpp) builds LLVM 21 IR using Taroo's register state and memory ABI. | [Differential tests](https://github.com/valeria-org/taroo/blob/ea85d8716929e7f4bcf84533efd4db7b164fb1e4/src/testing/difftest.cpp) compare JIT executions with the reference machine on concrete inputs. A separate [Bitwright wrapper](https://github.com/valeria-org/taroo/blob/ea85d8716929e7f4bcf84533efd4db7b164fb1e4/src/expr/bitwright.cpp#L50-L71) checks target refinement of source LLVM functions. |

Taroo already selects safe operands before [shifts and divisions](https://github.com/valeria-org/taroo/blob/ea85d8716929e7f4bcf84533efd4db7b164fb1e4/src/lift/translator_ops.cpp#L487-L530).
Preserve the guest's fault and state effects separately. A safe placeholder
divisor in generated IR does not describe the result of a faulting guest
instruction. Replaying a second Architectura `Function` would also miss the
actual LLVM operations being checked.

## Where a guarded value stops being sufficient

For a pure integer slice with total inputs and a proven common domain, a
Rust adapter can reuse [`Value::differs`](../architectura/src/symex/guarded.rs)
to compare reachability, definedness and bits in one Bitwright context.
Keep prerequisites as explicit obligations. Do not silently drop exceptional
inputs. LLVM adds distinctions a symmetric comparison cannot express.

- **Direction matters.** Dropping `nsw` from `add nsw i8 %x, 1` permits a
  concrete result where the source produced poison. Adding the flag in the
  reverse direction fails at `%x = 127`. Equating the two definedness sets
  would reject both directions. See LLVM 21 [addition](https://releases.llvm.org/21.1.0/docs/LangRef.html#add-instruction)
  and [poison](https://releases.llvm.org/21.1.0/docs/LangRef.html#poison-values).
- **Evaluation matters.** An oversized [shift](https://releases.llvm.org/21.1.0/docs/LangRef.html#shl-instruction)
  produces poison that an unchosen [select](https://releases.llvm.org/21.1.0/docs/LangRef.html#select-instruction)
  operand need not propagate. An already executed [division by zero](https://releases.llvm.org/21.1.0/docs/LangRef.html#udiv-instruction)
  causes immediate undefined behavior even if a later select discards it.
  Branching on poison also has [undefined behavior](https://releases.llvm.org/21.1.0/docs/LangRef.html#br-instruction).
- **Choice identity matters.** Repeated uses of one [freeze](https://releases.llvm.org/21.1.0/docs/LangRef.html#freeze-instruction)
  result agree. Separate freezes may choose differently. Preserve those
  correlations, pointer provenance, memory ordering and call effects in
  the LLVM model. Return an inconclusive outcome for unsupported cases.

Taroo's [validation report](https://github.com/valeria-org/taroo/blob/ea85d8716929e7f4bcf84533efd4db7b164fb1e4/include/taroo/expr/bitwright.hpp#L32-L47)
requires at least one valid function and zero invalid or undecided ones.
Retain the [positive and negative fixtures](https://github.com/valeria-org/taroo/blob/ea85d8716929e7f4bcf84533efd4db7b164fb1e4/tests/core/bitwright_test.cpp#L29-L60).
Concrete differential tests complement those proofs. Neither test establishes
that every generated module was validated.

## Migration to isolated dependencies

1. Rust emitters can use `default-features = false` and `features = ["llvm"]`,
   adding their ISA features separately. The resolved normal and build graph
   for `llvm` alone includes `llvm-sys` and excludes Bitwright. Adding `symex`
   or `symex-interop` enables Bitwright. The latter exposes Rust handles only.
2. Taroo's [Architectura import](https://github.com/valeria-org/taroo/blob/ea85d8716929e7f4bcf84533efd4db7b164fb1e4/cmake/TarooArchsem.cmake#L7-L44)
   pins v0.3.0 and requires C ABI 4.12 or a later 4.x minor. Test the updated
   workspace with `ARCHSEM_DIR` before repinning. The previous workspace
   inherited the Rust defaults even with the C wrapper feature disabled.
3. Taroo's [Cargo helper](https://github.com/valeria-org/taroo/blob/ea85d8716929e7f4bcf84533efd4db7b164fb1e4/cmake/TarooCargo.cmake#L33-L69)
   directly builds `archsem-capi`. It bypasses Architectura's
   `ARCHSEM_SYMEX` CMake option. Forward `--no-default-features` on that
   package only and add `--features symex` only for native symbolic reports.
   Verify `archsem_symex_available()` and the selected Cargo tree in both modes.
4. Taroo's [separate Bitwright FFI import](https://github.com/valeria-org/taroo/blob/ea85d8716929e7f4bcf84533efd4db7b164fb1e4/cmake/TarooBitwright.cmake#L8-L50)
   defaults to v0.32.45. Leave it enabled for LLVM validation. To omit
   Bitwright entirely also set `TAROO_WITH_BITWRIGHT=OFF` and verify that
   the wrapper reports unsupported. Never exchange Rust handles between
   independently built libraries. No new C ABI or Taroo change is part of
   this Architectura experiment.
