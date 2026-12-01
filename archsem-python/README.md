# archsem-python

This frontend lifts **one baseline CPython 3.11.9 handler** at a time: `LOAD_FAST`, `BINARY_OP` (all 26 numeric selectors), or positional `CALL` on ceval's generic vectorcall path. It does not execute Python, read `.pyc` files, or infer the state of an arbitrary frame from bytecode. It has no CPython build or linking dependency.

```toml
[dependencies]
archsem-python = "0.1"
```

The `python` feature is enabled by default.

## Decode, then lift

`decode_3119(bytes, address, FrameContext)` expects bytes starting at a **known instruction boundary** in `code.co_code` from the **v3.11.9** release. This is not an autodetector: check the producer version before supplying raw bytes. Offsets are byte addresses. Begin with the first `EXTENDED_ARG`, not its target opcode or a cache entry. The decoder consumes up to three prefixes, the final two-byte `[opcode, oparg]` word, and exactly the inline cache area: zero words for `LOAD_FAST` (124), one for `BINARY_OP` (122), four for `CALL` (171). Each cache word must be `[0, 0]`. Remaining bytes belong to subsequent instructions. Quickened/specialized/adaptive instructions, superinstructions, populated caches, malformed words, invalid indices/selectors, and unproved operand shapes are not admitted.

For example, the `BINARY_OP +` and its cache in a baseline `return a + b` decode as follows:

```rust
use archsem_core::InsnView;
use archsem_python::{decode_3119, FrameContext, Handler, NumberOp, StackSlot};

let insn = decode_3119(&[122, 0, 0, 0], 6, FrameContext {
    localsplus_count: 2, stack_capacity: 2,
    stack: &[StackSlot::Object, StackSlot::Object],
    call: None, error_target: 0x1_0000,
}).unwrap();
assert_eq!(insn.handler(), Handler::BinaryOp { operation: NumberOp::Add, in_place: false });
assert_eq!(insn.next_address(), 10);
```

`lift(ctx, &insn)` dispatches the decoded route to the generated checked program; use `PYTHON_MANIFEST`, `PYTHON_3119`, the manifest's flat 64-bit profile, and the instruction's `address()` / `next_address()` for `LiftCtx`. `lift_with_limits` bounds expansion of CALL's per-argument cleanup. The input is a handler-entry slice: no neighboring bytecode is silently treated as `PRECALL`, `KW_NAMES`, `RESUME`, or an exception handler.

### Evidence required at entry

* Supply the active frame's `co_nlocalsplus` (locals, cells and free variables, **not** necessarily `co_nlocals`), `co_stacksize`, and value stack shape from bottom to top. `Object` means a live owned reference even for `None`; `Null` means the interpreter's C NULL sentinel. `Unknown` is permitted outside the consumed window. `LOAD_FAST` can read a NULL local even though an `Object` on the operand stack must be non-NULL.
* For CALL, also supply `Some(PreparedVectorcall { precall_argc })` **only** with evidence of the matching completed PRECALL, `call_shape.kwnames == NULL`, tracing disabled, and the actual generic call path. In particular, an exact Python function with `interp->eval_frame == NULL` takes the *inlined* path and transfers ownership to a new frame: do **not** supply the witness. Bound method expansion performed by PRECALL must already be reflected in the stack. If any of these facts is unknown, or there are keywords, leave the witness absent; decoding returns `CallContext`. Other opcodes require `call: None`. No tracing hooks or specialization dispatch are modeled preceding handler entry.
* `error_target` identifies the interpreter's **`error:` label before traceback/exception-table unwinding**, in the consumer's control-address domain. It must be distinct from this instruction and its fallthrough. It is **not** the bytecode address of a Python `except` suite. The caller's continuation owns exception dispatch and stack unwinding. Exceptional outputs are not a synthetic native trap or a fallthrough with an unspecified result.

### Data model

Little-endian data memory holds stable 8-byte object handles (`0` = C NULL) in the current frame's contiguous `localsplus` and evaluation stack. `PY_LOCALS` is the address of slot 0 and identifies the activation; the value stack starts at `PY_LOCALS + 8 * localsplus_count`. `PY_SP` is ceval's *local* `stack_pointer`, one past the last live slot; it is not CPython's published `frame->stacktop`. Entry addresses, mapped storage, non-wrapping arithmetic, stack depth and ownership must match the supplied evidence. `PY_LASTI` tracks the address corresponding to `frame->prev_instr`: the final opcode word, even for an extended instruction. Slots above the current top can contain stale bits; they are not extra owners. Frame registers are preserved across runtime services; reentrant invocations restore their caller's frame. Do not expose the abstract SP as a newly introspectable Python attribute.

## What the checked Asem orders

| Handler | Ordering before the normal/exception edge |
| --- | --- |
| `LOAD_FAST i` | Read borrowed `localsplus[i]`. Acquire an owned reference if bound, then push it. If NULL, format the unbound-local exception using the frame's name for `i`, leave the stack unchanged, take `error`. |
| `BINARY_OP op` | Pop RHS, borrow LHS from the new top, invoke the upstream binary protocol. **DECREF LHS first, then RHS**, waiting for any finalizer at each step. Replace the LHS slot with the returned new reference **or NULL**. Only then test the result and branch. No alias shortcut: `lhs == rhs` still releases two references, and the result may be a new reference to either object. |
| `CALL n` | If the window is `[NULL, callable, args…]`, pass the `n` arguments; for `[callable, self, args…]` pass `self` and the `n` arguments. Vectorcall returns a new reference or NULL; `kwnames` is already NULL. **DECREF callable at the original depth**, then shrink SP by the total argument count. Read and DECREF each argument at increasing addresses (self first when present), completing each drop before loading the next slot. Shrink the remaining callable/sentinel area and **push the result even on error**. A NULL result takes `error` without polling. Success checks the eval breaker; a pending-handler failure takes `error` with the successful result still on the stack. Otherwise continue after all four caches. |

## Runtime binding (revision 0)

All five opaque identities start with `cpython.3119.`. Each takes the same first three 64-bit arguments: `(frame = PY_LOCALS, opcode_address, current_stack_pointer)`. They refer to the same memory and thread state as the lifted instructions. All calls are volatile and synchronous. The host must complete callbacks and reentry before returning; calls can change object/heap/thread state and alias-visible memory. Python exceptions are recorded on the active thread and indicated by the returned bits as specified below. Do **not** throw an emitter fault for a Python exception, since that would skip cleanup. An unbound runtime service must be reported as unsupported, not replaced with an arbitrary handle or success.

| Suffix | Further input → output | Required operation |
| --- | --- | --- |
| `own_fast` | `index, borrowed` → none | If nonzero, `Py_INCREF(borrowed)` once; it is now also owned by the pending push. If zero, perform `unbound_local_error`'s `format_exc_check_arg(..., PyExc_UnboundLocalError, ..., co_localsplusnames[index])`; do not acquire anything. |
| `binary` | `selector, lhs, rhs` → 64-bit handle | Invoke `binary_ops[selector](lhs, rhs)` including reflected/in-place protocols, Python callbacks, coercions, and error propagation. Both operands are borrowed for the call. Return a **new** reference or NULL with the exception set; do not release either stack owner. |
| `vectorcall` | `callable, argv_address, total_args` → 64-bit handle | Perform `PyObject_Vectorcall(callable, argv, total_args \| PY_VECTORCALL_ARGUMENTS_OFFSET, NULL)`. The vector is borrowed from the actual stack. Honor offset scratch semantics (`argv[-1]` must be restored on return), reentry, and new-reference/NULL result conventions. Do not pop the frame or steal slot references. |
| `decref` | `owned` → none | Execute exactly one `Py_DECREF`, including actual zero-count deallocation, weakref callbacks, `__del__`, resurrection, reentry and CPython's handling of unraisable errors / preservation of an active exception. Do not enqueue all drops to run after the handler. The host must implement CPython behavior, not assume every decrement finalizes. |
| `pending_after_success` | `result` → 1-bit predicate | If `result == NULL`, **no poll, no effects**, return false. Otherwise perform `CHECK_EVAL_BREAKER` and, if necessary, `eval_frame_handle_pending(tstate)`; return true with a Python exception on pending-handler failure. Asem separately tests the vectorcall result. |

Tests use an instrumented binding to observe ownership, final releases, errors, and stack mutations through the real `decode_3119` → `lift` path. This is not a production reference-count or Python object implementation.

## Sources and regeneration

* Pinned interpreter: CPython **v3.11.9**, [fast locals](https://github.com/python/cpython/blob/v3.11.9/Python/ceval.c#L1796-L1806), [binary protocol and release order](https://github.com/python/cpython/blob/v3.11.9/Python/ceval.c#L5541-L5557), [PRECALL layouts, inline vs vectorcall, release order](https://github.com/python/cpython/blob/v3.11.9/Python/ceval.c#L4652-L4790), [pending handling](https://github.com/python/cpython/blob/v3.11.9/Python/ceval.c#L1741-L1751), and [unbound/error labels](https://github.com/python/cpython/blob/v3.11.9/Python/ceval.c#L5728-L5750).
* [Opcode numbers](https://github.com/python/cpython/blob/v3.11.9/Include/opcode.h), [numeric selectors and cache layout](https://github.com/python/cpython/blob/v3.11.9/Lib/opcode.py), [vectorcall calling convention](https://docs.python.org/3.11/c-api/call.html#vectorcall-protocol).

```text
cargo +1.88.0 run -p archsemc -- build --emit rust --out archsem-python/src/generated/handlers_programs.rs --write semantics/python/handlers.asem
cargo +1.88.0 test --locked -p archsem-python
```

## License

Licensed under the MIT License.
