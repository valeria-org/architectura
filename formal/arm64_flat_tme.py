"""Finite-state obligations for the exclusive single-PE Arm TME profile.

Arm DDI0617 A.a §§ B1.2–B1.4 and B4 specify the transition and visibility
requirements. This independent model uses all 8-bit nesting depths, arbitrary
X-register indices/values, symbolic SP/NZCV and two arbitrary byte locations.
It verifies the bounded transition contract, not the Rust executable, and
represents no peer, translation effects or asynchronous exceptions. The
separate arm64_flat_tme_probe exercises the checked implementation path.
"""

from dataclasses import dataclass, fields, replace

from z3 import (
    And, ArithRef, Array, ArrayRef, BitVec, BitVecRef, BitVecSort, BitVecVal, Bool, BoolRef,
    BoolVal, If, Int, IntSort, IntVal, Not, Or, Select, Solver, Store,
    ZeroExt, unsat,
)


ERR = 1 << 19
SIZE = 1 << 20
NEST = 1 << 21
DBG = 1 << 22


def byte(value):
    return BitVecVal(value, 8)


def word(value):
    return BitVecVal(value, 64)


@dataclass(frozen=True)
class State:
    pc: BitVecRef
    depth: BitVecRef
    restart: BitVecRef
    outer_rd: ArithRef
    gpr: ArrayRef
    sp: BitVecRef
    nzcv: BitVecRef
    ram_a: BitVecRef
    ram_b: BitVecRef
    work_gpr: ArrayRef
    work_sp: BitVecRef
    work_nzcv: BitVecRef
    work_a: BitVecRef
    work_b: BitVecRef
    dirty_a: BoolRef
    dirty_b: BoolRef


@dataclass(frozen=True)
class Result:
    state: State
    commit: BoolRef
    publish_a: BoolRef
    publish_b: BoolRef


def symbolic(prefix):
    def bits(field, width):
        return BitVec(f"{prefix}.{field}", width)

    return State(
        bits("pc", 64), bits("depth", 8), bits("restart", 64), Int(f"{prefix}.outer_rd"),
        Array(f"{prefix}.gpr", IntSort(), BitVecSort(64)), bits("sp", 64), bits("nzcv", 4),
        bits("ram_a", 8), bits("ram_b", 8), Array(f"{prefix}.work_gpr", IntSort(), BitVecSort(64)),
        bits("work_sp", 64), bits("work_nzcv", 4), bits("work_a", 8), bits("work_b", 8),
        Bool(f"{prefix}.dirty_a"), Bool(f"{prefix}.dirty_b"),
    )


def state_values(state):
    return [getattr(state, field.name) for field in fields(State)]


def state_if(condition, yes, no):
    return State(*(If(condition, a, b) for a, b in zip(state_values(yes), state_values(no))))


def same_state(a, b):
    return And(*(x == y for x, y in zip(state_values(a), state_values(b))))


def same_visible(a, b):
    return And(a.gpr == b.gpr, a.sp == b.sp, a.nzcv == b.nzcv, a.ram_a == b.ram_a, a.ram_b == b.ram_b)


def compare_work(a, b):
    return And(a.work_gpr == b.work_gpr, a.work_sp == b.work_sp, a.work_nzcv == b.work_nzcv,
               a.work_a == b.work_a, a.work_b == b.work_b, a.dirty_a == b.dirty_a, a.dirty_b == b.dirty_b)


def write_x(registers, dst, value):
    return If(dst == 31, registers, Store(registers, dst, value))


def quiet(state):
    return Result(state, BoolVal(False), BoolVal(False), BoolVal(False))


def retire(state):
    return replace(state, pc=state.pc + word(4))


def end_frame(state):
    # Inactive private fields are immaterial. Reset them for a canonical
    # representation, leaving exactly the committed scalar and RAM state.
    return replace(state, depth=byte(0), restart=word(0), outer_rd=IntVal(31),
                   work_gpr=state.gpr, work_sp=state.sp, work_nzcv=state.nzcv,
                   work_a=state.ram_a, work_b=state.ram_b,
                   dirty_a=BoolVal(False), dirty_b=BoolVal(False))


def abort(state, status):
    return end_frame(replace(state, gpr=write_x(state.gpr, state.outer_rd, status), pc=state.restart))


def start(state, dst):
    working = write_x(state.work_gpr, dst, word(0))
    outer = replace(retire(state), depth=byte(1), restart=state.pc + word(4), outer_rd=dst,
                    work_gpr=write_x(state.gpr, dst, word(0)), work_sp=state.sp, work_nzcv=state.nzcv,
                    work_a=state.ram_a, work_b=state.ram_b, dirty_a=BoolVal(False), dirty_b=BoolVal(False))
    nested = replace(retire(state), depth=state.depth + byte(1), work_gpr=working)
    return quiet(state_if(state.depth == byte(0), outer,
                          state_if(state.depth == byte(255), abort(state, word(NEST)), nested)))


def test_depth(state, dst):
    value = ZeroExt(56, state.depth)
    return quiet(state_if(state.depth == byte(0),
                          replace(retire(state), gpr=write_x(state.gpr, dst, value)),
                          replace(retire(state), work_gpr=write_x(state.work_gpr, dst, value))))


def commit(state):
    outer = state.depth == byte(1)
    staged_a = If(state.dirty_a, state.work_a, state.ram_a)
    staged_b = If(state.dirty_b, state.work_b, state.ram_b)
    published = end_frame(replace(retire(state), gpr=state.work_gpr, sp=state.work_sp,
                                  nzcv=state.work_nzcv, ram_a=staged_a, ram_b=staged_b))
    nested = replace(retire(state), depth=state.depth - byte(1))
    next_state = state_if(outer, published, state_if(state.depth == byte(0), state, nested))
    return Result(next_state, outer, And(outer, state.dirty_a), And(outer, state.dirty_b))


def cancel(state, immediate):
    status = word(1 << 16) | ZeroExt(48, immediate)
    return quiet(state_if(state.depth == byte(0), retire(state), abort(state, status)))


def access_fault(state, status):
    return quiet(state_if(state.depth == byte(0), state, abort(state, status)))


def store(state, address, payload):
    candidate = retire(state)
    if address == "A":
        return state_if(state.depth == byte(0), replace(candidate, ram_a=payload),
                        replace(candidate, work_a=payload, dirty_a=BoolVal(True)))
    return state_if(state.depth == byte(0), replace(candidate, ram_b=payload),
                    replace(candidate, work_b=payload, dirty_b=BoolVal(True)))


def load_a(state, dst):
    visible = ZeroExt(56, state.ram_a)
    forwarded = ZeroExt(56, If(state.dirty_a, state.work_a, state.ram_a))
    candidate = retire(state)
    return state_if(state.depth == byte(0), replace(candidate, gpr=write_x(state.gpr, dst, visible)),
                    replace(candidate, work_gpr=write_x(state.work_gpr, dst, forwarded)))


def resolve_host_attempt(before, attempted, successful):
    # The instruction-local working copy is the candidate. A host failure
    # abandons that copy without an architectural abort or PC advance.
    return quiet(state_if(successful, attempted, before))


PROOFS = 0


def prove(name, claim, *assumptions):
    global PROOFS
    solver = Solver()
    solver.add(*assumptions, Not(claim))
    result = solver.check()
    if result != unsat:
        raise AssertionError(f"{name}: {result}; {solver.model() if str(result) == 'sat' else solver.reason_unknown()}")
    PROOFS += 1
    print(f"proved {name}")


before = symbolic("before")
rd, observer = Int("rd"), Int("observer")
rd_ok = And(rd >= 0, rd <= 31)
outer_ok = And(before.outer_rd >= 0, before.outer_rd <= 31)
observer_ok = And(observer >= 0, observer < 31)
inactive = before.depth == byte(0)
active = before.depth != byte(0)
nested = And(active, before.depth != byte(1))

started = start(before, rd)
prove("outer TSTART captures the old visible checkpoint and next PC", And(
    same_visible(before, started.state), started.state.depth == byte(1),
    started.state.pc == before.pc + word(4), started.state.restart == before.pc + word(4),
    started.state.outer_rd == rd, started.state.work_gpr == write_x(before.gpr, rd, word(0)),
    started.state.work_sp == before.sp, started.state.work_nzcv == before.nzcv,
    Not(Or(started.state.dirty_a, started.state.dirty_b, started.commit)),
), inactive, rd_ok)
prove("nested TSTART preserves the outer checkpoint and increments depth", And(
    same_visible(before, started.state), started.state.depth == before.depth + byte(1),
    started.state.restart == before.restart, started.state.outer_rd == before.outer_rd,
    started.state.work_gpr == write_x(before.work_gpr, rd, word(0)),
    compare_work(replace(started.state, work_gpr=before.work_gpr), before), Not(started.commit),
), active, before.depth != byte(255), rd_ok)
prove("depth 255 fails with NEST instead of wrapping or publishing", And(
    started.state.depth == byte(0), started.state.pc == before.restart,
    Select(started.state.gpr, observer) == If(observer == before.outer_rd, word(NEST), Select(before.gpr, observer)),
    started.state.sp == before.sp, started.state.nzcv == before.nzcv,
    started.state.ram_a == before.ram_a, started.state.ram_b == before.ram_b, Not(started.commit),
), before.depth == byte(255), rd_ok, outer_ok, observer_ok)

observed = test_depth(before, rd)
prove("TTEST observes all active nesting depths without publishing", And(
    same_visible(before, observed.state), observed.state.depth == before.depth,
    observed.state.work_gpr == write_x(before.work_gpr, rd, ZeroExt(56, before.depth)), Not(observed.commit),
), active, rd_ok)
prove("TTEST outside a transaction writes zero", And(
    observed.state.gpr == write_x(before.gpr, rd, word(0)), observed.state.depth == byte(0),
    observed.state.ram_a == before.ram_a, observed.state.ram_b == before.ram_b, Not(observed.commit),
), inactive, rd_ok)
prove("TTEST XZR cannot modify SP or any X-register", And(
    observed.state.gpr == before.gpr, observed.state.work_gpr == before.work_gpr,
    observed.state.sp == before.sp, observed.state.work_sp == before.work_sp,
), rd == 31)

finished = commit(before)
prove("TCOMMIT outside a transaction cannot mutate the machine", And(
    same_state(finished.state, before), Not(Or(finished.commit, finished.publish_a, finished.publish_b)),
), inactive)
prove("nested TCOMMIT neither publishes nor changes working bytes", And(
    same_visible(before, finished.state), compare_work(before, finished.state),
    finished.state.depth == before.depth - byte(1), finished.state.restart == before.restart,
    Not(Or(finished.commit, finished.publish_a, finished.publish_b)),
), nested)
prove("outer TCOMMIT publishes one final-byte batch with committed scalar state", And(
    finished.commit, finished.publish_a == before.dirty_a, finished.publish_b == before.dirty_b,
    finished.state.ram_a == If(before.dirty_a, before.work_a, before.ram_a),
    finished.state.ram_b == If(before.dirty_b, before.work_b, before.ram_b),
    finished.state.gpr == before.work_gpr, finished.state.sp == before.work_sp,
    finished.state.nzcv == before.work_nzcv, finished.state.depth == byte(0),
), before.depth == byte(1))
prove("outer TCOMMIT reports an empty group when no bytes were written", And(
    finished.commit, Not(Or(finished.publish_a, finished.publish_b)),
    finished.state.ram_a == before.ram_a, finished.state.ram_b == before.ram_b,
), before.depth == byte(1), Not(before.dirty_a), Not(before.dirty_b))

immediate = BitVec("immediate", 16)
explicit = cancel(before, immediate)
expected_cancel = word(0x10000) | ZeroExt(48, immediate)
prove("TCANCEL restores an outer checkpoint then overwrites only its status register", And(
    Select(explicit.state.gpr, observer) == If(observer == before.outer_rd, expected_cancel, Select(before.gpr, observer)),
    explicit.state.sp == before.sp, explicit.state.nzcv == before.nzcv, explicit.state.depth == byte(0),
    explicit.state.pc == before.restart, explicit.state.ram_a == before.ram_a,
    explicit.state.ram_b == before.ram_b, Not(Or(explicit.commit, explicit.publish_a, explicit.publish_b)),
), active, outer_ok, observer_ok)
prove("TCANCEL 0x8123 returns CNCL plus RTRY and reason", Select(explicit.state.gpr, before.outer_rd) == word(0x18123),
      active, outer_ok, before.outer_rd < 31, immediate == BitVecVal(0x8123, 16))
prove("TCANCEL outside the transaction is a quiet fallthrough", And(
    same_visible(before, explicit.state), explicit.state.depth == byte(0),
    explicit.state.pc == before.pc + word(4), Not(explicit.commit),
), inactive)
prove("cancel after TSTART XZR preserves every X-register and SP", And(
    same_visible(before, explicit.state), explicit.state.pc == before.restart,
), active, before.outer_rd == 31)
for name, code in [("undefined instruction", ERR), ("capacity", SIZE), ("breakpoint", DBG)]:
    faulted = access_fault(before, word(code))
    prove(f"{name} rolls back state, restores NZCV, and seals RAM", And(
        Select(faulted.state.gpr, observer) == If(observer == before.outer_rd, word(code), Select(before.gpr, observer)),
        faulted.state.sp == before.sp, faulted.state.nzcv == before.nzcv, faulted.state.pc == before.restart,
        faulted.state.depth == byte(0), faulted.state.ram_a == before.ram_a, faulted.state.ram_b == before.ram_b,
        Not(Or(faulted.commit, faulted.publish_a, faulted.publish_b)),
    ), active, outer_ok, observer_ok)

first = BitVec("first", 8)
last = BitVec("last", 8)
other = BitVec("other", 8)
sequence = start(before, IntVal(9)).state
sequence = store(sequence, "A", first)
inner = start(sequence, IntVal(15)).state
both = store(store(inner, "B", other), "A", last)
# The rejected instruction may have already written its temporary copy.
# Retrying at the same guest PC must still observe prior speculative bytes.
partial = store(replace(both, work_nzcv=BitVecVal(0, 4)), "A", first)
retry = resolve_host_attempt(both, partial, BoolVal(False))
loaded = load_a(retry.state, IntVal(4))
one_left = commit(loaded)
published = commit(one_left.state)
prove("host refusal preserves the entire pre-step frame and next forwarding", And(
    same_state(retry.state, both), Not(retry.commit), Select(loaded.work_gpr, 4) == ZeroExt(56, last),
), inactive)
prove("nested last-write forwarding and group publication expose no intermediate byte prefix", And(
    same_visible(before, sequence), same_visible(before, inner), same_visible(before, both),
    same_visible(before, loaded), same_visible(before, one_left.state), Not(one_left.commit),
    published.commit, published.publish_a, published.publish_b,
    published.state.ram_a == last, published.state.ram_b == other,
    Select(published.state.gpr, 4) == ZeroExt(56, last),
), inactive)
changed = replace(both, work_sp=before.sp - word(16), work_nzcv=BitVecVal(0, 4))
for which in ["cancel", "UDF"]:
    if which == "cancel":
        rolled_back = cancel(changed, BitVecVal(0x8123, 16))
        status = 0x18123
    else:
        rolled_back = access_fault(changed, word(ERR))
        status = ERR
    prove(f"nested {which} restores the first checkpoint and discards both stores", And(
        rolled_back.state.ram_a == before.ram_a, rolled_back.state.ram_b == before.ram_b,
        rolled_back.state.sp == before.sp, rolled_back.state.nzcv == before.nzcv,
        rolled_back.state.pc == before.pc + word(4), rolled_back.state.depth == byte(0),
        rolled_back.state.gpr == Store(before.gpr, 9, word(status)), Not(rolled_back.commit),
    ), inactive)

print(f"AArch64 flat TME transition model: {PROOFS} obligations")
