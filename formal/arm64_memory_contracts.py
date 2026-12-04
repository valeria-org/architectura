"""Check A64 ordering and fault/writeback contracts from exported Asem programs."""

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from itertools import product

import z3


@dataclass(frozen=True)
class Form:
    widths: tuple[int, ...]
    registers: tuple[int, ...]
    base: int
    writeback: bool = False
    memory_operand: int | None = None


@dataclass(frozen=True)
class Event:
    kind: str
    guard: z3.BoolRef
    ordering: str = "Unordered"
    payload: tuple = ()


def build_predicate(predicate, form):
    if predicate == "EntryHasNarrow":
        return form.widths[0] != form.widths[1]
    name, data = next(iter(predicate.items()))
    if name == "WritebackOverlapsRegister":
        return form.writeback and form.registers[data["register"]] == form.base
    if name == "OperandsSameRegister":
        return form.registers[data["left"]] == form.registers[data["right"]]
    if name == "OperandWidthGe":
        return form.widths[data["op"]] >= data["n"]
    if name == "OperandCountGe":
        return len(form.widths) >= data
    if name == "OperandRegisterInRange":
        first = data["first"]["cid"]
        return first <= form.registers[data["op"]] < first + data["count"]
    if name == "OperandRegisterIs":
        return form.registers[data["op"]] == data["id"]["cid"]
    if name == "OperandHasWriteback":
        return form.writeback
    raise ValueError(f"Unmodeled build predicate {predicate!r}")


def evaluate(program, form, choices, faulting_accesses=(), operands=(), queries=None):
    """Project the selected decoded program to its ordered event guards.

    Every memory effect may independently fault. The projection retains
    guard predicates, ordering, and the prefix before a fault. Value-only
    operations are outside the projection and cannot drive an event guard.
    """
    guards = {}
    events = []
    domain = []
    live = z3.BoolVal(True)
    accesses = 0
    queries = {} if queries is None else queries

    def get(slot):
        return guards[slot]

    def bit(slot):
        value = get(slot)
        return value if z3.is_bool(value) else value != 0

    def conditional(data):
        return z3.And(live, bit(data["cond"])) if "cond" in data else live

    def visit(ops):
        nonlocal live, accesses
        for op in ops:
            name, data = next(iter(op.items()))
            if name == "StaticIf":
                visit(data["then" if build_predicate(data["pred"], form) else "els"])
            elif name == "Transaction" and data == {"model": "PermittedMemorySubset"}:
                # The declared subset concerns the visibility of earlier
                # writes after a fault. It does not activate later effects.
                continue
            elif name == "Choice":
                request = data["request"]
                if request["kind"] == "ConstrainedUnpredictable":
                    bits = data["w"]["Lit"]
                    choice = choices.setdefault(request["correlation"], z3.BitVec(
                        f"choice_{request['correlation']:x}", bits))
                    guards[data["dst"]] = choice
                    if isinstance(request["domain"], dict):
                        values = request["domain"]["Finite"]
                        domain.append(z3.Or(*(choice == item["limbs"][0] for item in values)))
            elif name == "Const" and isinstance(data["w"], dict) and "Lit" in data["w"] \
                    and isinstance(data["val"], dict) and "Lit" in data["val"]:
                guards[data["dst"]] = z3.BitVecVal(data["val"]["Lit"], data["w"]["Lit"])
            elif name == "Const" and isinstance(data["val"], dict) and "ImmOfOperand" in data["val"]:
                guards[data["dst"]] = operands[data["val"]["ImmOfOperand"]]
            elif name == "ReadOp" and data["op"] == form.memory_operand:
                events.append(Event("load", live))
                faults = faulting_accesses[accesses] if accesses < len(faulting_accesses) else False
                live = z3.And(live, z3.Not(faults))
                accesses += 1
            elif name == "ReadOp" and operands:
                guards[data["dst"]] = operands[data["op"]]
            elif name == "Cmp" and data["a"] in guards and data["b"] in guards:
                left, right = get(data["a"]), get(data["b"])
                operators = {
                    "Eq": lambda: left == right, "Ne": lambda: left != right,
                    "ULt": lambda: z3.ULT(left, right), "ULe": lambda: z3.ULE(left, right),
                    "UGt": lambda: z3.UGT(left, right), "UGe": lambda: z3.UGE(left, right),
                    "SLt": lambda: left < right, "SLe": lambda: left <= right,
                    "SGt": lambda: left > right, "SGe": lambda: left >= right,
                }
                guards[data["dst"]] = operators[data["op"]]()
            elif name == "BinOp" and data["a"] in guards and data["b"] in guards:
                op = data["op"]
                left, right = get(data["a"]), get(data["b"])
                if op in ("And", "Or") and data["w"] == {"Lit": 1}:
                    logical = z3.And if op == "And" else z3.Or
                    guards[data["dst"]] = logical(bit(data["a"]), bit(data["b"]))
                elif op in ("Or", "LShr"):
                    guards[data["dst"]] = left | right if op == "Or" else z3.LShR(left, right)
            elif name in ("Trunc", "Zext") and data["a"] in guards and "Lit" in data["w"]:
                value, size = get(data["a"]), data["w"]["Lit"]
                if name == "Trunc":
                    guards[data["dst"]] = z3.Extract(size - 1, 0, value)
                else:
                    guards[data["dst"]] = z3.ZeroExt(size - value.size(), value)
            elif name == "Snapshot" and data["a"] in guards:
                guards[data["dst"]] = get(data["a"])
            elif name == "VExtract" and data["vec"] in guards:
                bits = data["elem_bits"]["Lit"]
                lo = data["lane"]["Lit"] * bits
                guards[data["dst"]] = z3.Extract(lo + bits - 1, lo, get(data["vec"]))
            elif name == "OpaqueIntrinsic":
                descriptor = data["descriptor"]
                identity = descriptor["identity"]["name"]
                if identity == "aarch64.release_scope.marker":
                    assert descriptor["volatile"] and descriptor["memory"] == "None"
                    events.append(Event(identity, live, payload=tuple(get(arg) for arg in data["args"])))
                elif identity == "aarch64.cflt.access":
                    live = z3.And(live, queries[identity])
                elif identity == "aarch64.lscp.setup":
                    choice = get(data["args"][-1])
                    available = queries[identity]
                    undefined = z3.Or(z3.Not(available), choice == 1)
                    original_addr, descriptor_out, base_out = data["dsts"]
                    base = get(data["args"][1])
                    guards[original_addr] = guards[base_out] = base
                    overlap = len(form.registers) == 2 and form.registers[0] == form.registers[1]
                    active = z3.BitVecVal(14 if overlap else 2, 64)
                    guards[descriptor_out] = z3.If(choice == 0, active, z3.BitVecVal(0, 64))
                    events.append(Event("trap", z3.And(live, undefined)))
                    live = z3.And(live, z3.Not(undefined))
                elif identity in ("aarch64.lscp.load", "aarch64.lscp.store"):
                    access, = descriptor["memory"]["Events"]
                    active = z3.And(live, bit(data["args"][0]))
                    kind = "load" if identity.endswith(".load") else "store"
                    events.append(Event(kind, active, access["ordering"],
                                        (access["atomicity"], access["data_width"])))
                    faults = faulting_accesses[accesses] if accesses < len(faulting_accesses) else False
                    live = z3.And(live, z3.Not(z3.And(active, faults)))
                    accesses += 1
                else:
                    result, = data["dsts"]
                    guards[result] = queries[identity]
            elif name == "EvalCond":
                guards[data["dst"]] = queries["condition_holds"]
            elif name == "TrapIf":
                events.append(Event("trap", conditional(data)))
                live = z3.And(live, z3.Not(bit(data["cond"])))
            elif name == "Return" and isinstance(data, dict) and "ConditionalTrap" in data:
                trap = data["ConditionalTrap"]
                events.append(Event("trap", conditional(trap),
                                    payload=(trap["kind"]["name"], trap["payload"])))
            elif name.startswith(("Load", "Store")):
                active = conditional(data)
                contract = data.get("contract", {})
                events.append(Event("load" if name.startswith("Load") else "store",
                                    active, contract.get("ordering", "Unordered"),
                                    (contract.get("atomicity"), data.get("w"))))
                faults = faulting_accesses[accesses] if accesses < len(faulting_accesses) else False
                live = z3.And(live, z3.Not(z3.And(active, faults)))
                accesses += 1
            elif name in ("ApplyWriteback", "ApplyWritebackCond") and form.writeback:
                events.append(Event("writeback", conditional(data)))
            elif name in ("WriteRegCond", "WriteOp"):
                operand = data["reg"]["DecodedOperand"]["operand"] if name == "WriteRegCond" else data["op"]
                if form.registers[operand] != 32:
                    events.append(Event(f"register {operand}", conditional(data)))
            elif name not in ("EffAddr", "ReadOp", "Select", "Return", "Const", "Cmp", "BinOp",
                               "Snapshot", "Trunc", "Zext", "Sext", "ExtendEntry",
                               "VExtract", "VInsert",
                               "ApplyWriteback", "ApplyWritebackCond"):
                raise ValueError(f"Unmodeled event {name}")
    visit(program["ops"])
    return events, domain


def prove(label, conditions, claim):
    solver = z3.Solver()
    solver.add(*conditions, z3.Not(claim))
    result = solver.check()
    if result != z3.unsat:
        detail = solver.model() if result == z3.sat else solver.reason_unknown()
        raise AssertionError(f"{label}: {result} ({detail})")


def resolved_width(width, form):
    if width == "DstWidth":
        return form.widths[0]
    if "Lit" in width:
        return width["Lit"]
    if "Mul" in width:
        left, right = width["Mul"]
        return resolved_width(left, form) * resolved_width(right, form)
    raise ValueError(f"Unmodeled pair width {width!r}")


def check_pair(programs):
    # LDP X0,X0,[X0],#16: both constrained cases are live.
    both = Form((64, 64, 128), (0, 0), 0, True)
    fault = z3.Bool("pair_transfer_fault")
    choices = {}
    events, domain = evaluate(programs["LDP"], both, choices, (fault,))
    wb = choices[0x4136344C44505742]
    rt = choices[0x4136344C44505254]
    access = z3.And(z3.ULT(wb, 2), rt == 0)
    no_fault = z3.Not(fault)
    trap = z3.Or(wb == 2, z3.And(z3.ULT(wb, 2), rt == 1))
    expected = [
        ("trap", trap),
        ("load", access),
        ("register 0", z3.And(access, no_fault)),
        ("register 1", z3.And(access, no_fault)),
        ("register 0", z3.And(wb == 1, rt == 0, no_fault)),
    ]
    check_trace("LDP overlapping base and pair destination", events, domain, expected)

    # STP X1,X0,[X0],#16: partial progress followed by a fault still
    # prevents writeback. The resolver handles the visible physical units.
    stp = Form((64, 64, 128), (1, 0), 0, True)
    choices = {}
    events, domain = evaluate(programs["STP"], stp, choices, (fault,))
    wb = choices[0x4136345354505742]
    access = z3.ULT(wb, 2)
    expected = [
        ("trap", wb == 2),
        ("store", access),
        ("writeback", z3.And(access, no_fault)),
    ]
    check_trace("STP overlapping source and base", events, domain, expected)

    for name in ("LDP", "LDNP", "LDPSW", "STP", "STNP"):
        cases = [(64, 0), (32, 0)] if name != "LDPSW" else [(64, 0)]
        if name != "LDPSW":
            cases += [(32, 256), (64, 256), (128, 256)]
        for width, first in cases:
            form = Form((width, width, width * 2), (first, first + 1), 5,
                        name not in ("LDNP", "STNP"))
            events, domain = evaluate(programs[name], form, {}, (fault,))
            kind = "store" if name.startswith("ST") else "load"
            access, = [event for event in events if event.kind == kind]
            atomicity, transfer = access.payload
            expected_policy = 0x50410002 if first == 256 else 0x50410001
            assert atomicity == {"GuestDefined": {
                "policy": {"architecture": 1, "selector": expected_policy},
                "group": None,
            }}, (name, width, first, atomicity)
            assert access.ordering == "Unordered", name
            prove(f"{name} pair access", domain, access.guard)
            if kind == "load":
                assert resolved_width(transfer, form) == (64 if name == "LDPSW" else width * 2)
            for commit in events[events.index(access) + 1:]:
                prove(f"{name} {commit.kind} after pair", domain, commit.guard == no_fault)


def check_pair_plans(plan_file):
    plans = defaultdict(dict)
    for row in csv.reader(plan_file):
        selector, bits, granule, flags, address, unit = map(int, row)
        group = plans[selector, bits, granule, flags]
        assert address not in group
        group[address] = unit

    expected_cases = {(kind, width, granule, flags)
                      for kind, width in ((0x50410001, 64), (0x50410001, 128),
                                          (0x50410002, 64), (0x50410002, 128), (0x50410002, 256),
                                          (0x50410003, 128))
                      for granule in (0, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, -1)
                      for flags in range(32 if kind == 0x50410003 else 16)}
    assert set(plans) == expected_cases
    address = z3.BitVec("pair_virtual_address", 64)
    for (selector, bits, granule, flags), units in plans.items():
        period = max(32, granule)
        assert set(units) == set(range(period))
        total, half = bits // 8, bits // 16
        quad_pair = selector == 0x50410002 and bits == 256
        double_pair = selector == 0x50410002 and bits == 128
        ls64wb, writeback_shareable, impdef_atomic, check_alignment = [
            bool(flags & bit) for bit in (1, 2, 4, 8)
        ]
        aligned = address & (half - 1) == 0
        within = (granule == -1 or granule >= total
                  and z3.ULE(address & (granule - 1), granule - total))
        indivisible = z3.And(within, z3.Or(writeback_shareable,
                                         z3.And(z3.Not(aligned), impdef_atomic)))
        # Mem() checks alignment, handles special SIMD shapes, then looks
        # for an LSE2 granule before choosing a natural or byte access.
        use_ls64wb = z3.And(quad_pair, ls64wb, address & 31 == 0)
        use_simd_split = z3.And(quad_pair or double_pair, address & 7 == 0)
        within_block = lambda addr: z3.ULE(addr & 15, 16 - half)
        crosses_element_block = z3.Not(z3.And(within_block(address), within_block(address + half)))
        naa_disabled = not bool(flags & 16) or granule == 0
        ordered_alignment_fault = z3.And(selector == 0x50410003, naa_disabled, crosses_element_block)
        alignment_fault = z3.And(z3.Not(aligned), z3.Or(check_alignment, ordered_alignment_fault))
        unit = z3.If(alignment_fault, 0,
                    z3.If(use_ls64wb, 32 if writeback_shareable else 8,
                          z3.If(use_simd_split, 8, z3.If(indivisible, total,
                                                        z3.If(aligned, half, 1)))))
        claims = defaultdict(lambda: defaultdict(list))
        for offset, size in units.items():
            claims[size][offset % 32].append(offset)
        residue = address & (period - 1)
        for size, alignments in claims.items():
            cases = []
            for low, offsets in alignments.items():
                start = end = offsets[0]
                for offset in offsets[1:]:
                    if offset != end + 32:
                        cases.append(z3.And(residue & 31 == low,
                                            z3.UGE(residue, start), z3.ULE(residue, end)))
                        start = offset
                    end = offset
                cases.append(z3.And(residue & 31 == low,
                                    z3.UGE(residue, start), z3.ULE(residue, end)))
            prove(f"pair granularity {selector:x}/{bits}/{granule}/{flags} -> {size}",
                  [z3.Or(*cases)], unit == size)

    # One writer changes both members from 0 to 1 in an indivisible store.
    # An observer that reads the whole pair in one unit must see equal members.
    # If its two reads are separate, the store may land between them.
    low, high, write = z3.Ints("pair_low_read pair_high_read pair_write")
    for name, config, result in (
        ("LSE2 Normal shareable", (0x50410001, 128, 16, 2), z3.unsat),
        ("pre-LSE2 Normal shareable", (0x50410001, 128, 0, 2), z3.sat),
    ):
        solver = z3.Solver()
        solver.add(low < write, write < high)
        if plans[config][0] == 16:
            solver.add(low == high)
        assert solver.check() == result, name
        print(f"{name}, torn aligned GPR pair observation: {result}")
    print(f"Compiled pair resolver: {sum(len(group) for group in plans.values())} address classes")


def check_trace(label, events, domain, expected):
    if [event.kind for event in events] != [kind for kind, _ in expected]:
        raise AssertionError(f"{label}: unexpected order {[event.kind for event in events]}")
    for index, (event, (_, guard)) in enumerate(zip(events, expected)):
        prove(f"{label} event {index}", domain, event.guard == guard)


def check_single(programs):
    form = Form((64, 64), (0,), 0, True)
    fault = z3.Bool("single_fault")
    for name in ("LDR", "STR"):
        choices = {}
        events, domain = evaluate(programs[name], form, choices, (fault,))
        choice, = choices.values()
        active = z3.ULT(choice, 2)
        kind, commit = ("load", "register 0") if name == "LDR" else ("store", "writeback")
        check_trace(f"{name} with writeback overlap", events, domain, [
            ("trap", choice == 2),
            (kind, active),
            (commit, z3.And(active, z3.Not(fault))),
        ])


def check_acquire(programs):
    # These are the tags used by Arm's bob rules. A zero destination
    # discards the register value while retaining the memory event's tag.
    ordinary = ("LDAR", "LDARB", "LDARH")
    rcpc = ("LDAPR", "LDAPRB", "LDAPRH", "LDAPUR", "LDAPURB", "LDAPURH",
            "LDAPURSB", "LDAPURSH", "LDAPURSW")
    limited = ("LDLAR", "LDLARB", "LDLARH")
    for names, ordering in ((ordinary, "Acquire"), (rcpc, "AcquirePerLocation"),
                            (limited, "AcquireLimitedRegion")):
        for name in names:
            for dest in (0, 32):
                events, domain = evaluate(programs[name], Form((64, 64), (dest,), 1), {})
                load, = [event for event in events if event.kind == "load"]
                assert load.ordering == ordering, (name, dest, load.ordering)
                prove(f"{name} load to register {dest}", domain, load.guard)
                assert [event.kind for event in events if event.kind.startswith("register")] == (
                    [] if dest == 32 else ["register 0"])

    choices = {}
    ldiapp, domain = evaluate(programs["LDIAPP"], Form((64, 64, 128), (32, 32), 0), choices)
    load, = [event for event in ldiapp if event.kind == "load"]
    assert load.ordering == "AcquirePerLocation"
    choice, = choices.values()
    prove("LDIAPP with duplicate ZR destination", domain, load.guard == (choice == 0))

    release, domain = evaluate(programs["STLR"], Form((64, 64), (0,), 1), {})
    store, = [event for event in release if event.kind == "store"]
    assert store.ordering == "Release"
    prove("STLR release event", domain, store.guard)

    # Store-buffering litmus restricted to four explicit coherent accesses:
    # each side issues STLR then an acquire of the other location. Two reads
    # of the initial values add from-read edges to the other side's stores.
    # Arm bob adds release -> RCsc acquire on each side. RCpc omits that edge.
    for name in ("LDAR", "LDAPR"):
        events, _ = evaluate(programs[name], Form((64, 64), (32,), 1), {})
        load, = [event for event in events if event.kind == "load"]
        w0, r0, w1, r1 = z3.Ints(f"{name}_w0 {name}_r0 {name}_w1 {name}_r1")
        solver = z3.Solver()
        solver.add(r0 < w1, r1 < w0)
        if store.ordering == "Release" and load.ordering == "Acquire":
            solver.add(w0 < r0, w1 < r1)
        expected = z3.unsat if name == "LDAR" else z3.sat
        result = solver.check()
        assert result == expected, (name, result)
        print(f"{name} after STLR, store buffering with two initial reads: {result}")

    # Message passing: publishing a signal after a payload write must make
    # the payload visible to a reader that acquires the published signal.
    # Check that RCpc still orders this reader's later ordinary load.
    for name in ("LDAR", "LDAPR", "LDR"):
        form = Form((64, 64), (0,), 1, memory_operand=1)
        events, _ = evaluate(programs[name], form, {})
        load, = [event for event in events if event.kind == "load"]
        payload_write, publish, observe, payload_read = z3.Ints(
            f"{name}_payload_write {name}_publish {name}_observe {name}_payload_read")
        solver = z3.Solver()
        solver.add(publish < observe, payload_read < payload_write)
        if store.ordering == "Release":
            solver.add(payload_write < publish)
        if load.ordering in ("Acquire", "AcquirePerLocation"):
            solver.add(observe < payload_read)
        expected = z3.sat if name == "LDR" else z3.unsat
        result = solver.check()
        assert result == expected, (name, result)
        print(f"{name} reading the published signal, stale payload: {result}")


def check_extended_ordering(programs):
    for name, operation, ordering in (
        ("LDAPRO", "LoadContract", "AcquirePerLocation"),
        ("STLRO", "StoreContract", "Release"),
    ):
        ops = programs[name]["ops"]
        first = ops[0]["OpaqueIntrinsic"]["descriptor"]
        assert first["identity"]["name"] == "aarch64.sve.lrcpc.access"
        access, = [op[operation] for op in ops if operation in op]
        if operation == "LoadContract":
            assert access["w"] == {"Lit": 256}, name
        else:
            data, = [op["VExtract"] for op in ops if "VExtract" in op
                     and op["VExtract"]["dst"] == access["src"]]
            assert data["lane"] == {"Lit": 0} and data["elem_bits"] == {"Lit": 256}, name
        contract = access["contract"]
        assert contract["ordering"] == ordering, name
        policy = contract["atomicity"]["GuestDefined"]["policy"]
        assert policy == {"architecture": 1, "selector": 0x53564301}, name

    for name, kind, ordering in (
        ("LDA64B", "Read", "Acquire"),
        ("STL64B", "Write", "Release"),
        ("STL64BV", "Write", "Release"),
        ("STL64BV0", "Write", "Release"),
    ):
        memory = [op["OpaqueIntrinsic"]["descriptor"]["memory"]
                  for op in programs[name]["ops"] if "OpaqueIntrinsic" in op]
        event, = [event for declaration in memory if isinstance(declaration, dict)
                  for event in declaration["Events"]]
        assert (event["kind"], event["ordering"], event["data_width"]) == (
            kind, ordering, {"Exact": 512}), name
        assert event["atomicity"]["Atomic"]["interleaving"] == "EventIndivisible", name

    active, option = z3.BitVecs("rlcs_active stshstrm", 1)
    queries = {"aarch64.release_scope.enabled": active}
    for name, expected in (("SLBND", z3.BitVecVal(0, 2)), ("SRLS", z3.Concat(
            z3.BitVecVal(1, 1), option))):
        events, domain = evaluate(programs[name], Form((), (), 0), {},
                                  operands=(option,), queries=queries)
        marker, = events
        enabled, kind = marker.payload
        prove(name, domain, z3.And(marker.guard, enabled == active, kind == expected))


def check_ordered_pairs(programs):
    implemented, memory_fault = z3.Bools("lscp_implemented lscp_memory_fault")
    queries = {"aarch64.lscp.setup": implemented}
    operands = [z3.BitVec(f"lscp_operand_{i}", bits)
                for i, bits in enumerate((64, 64, 64, 64, 32))]
    for name, kind, ordering in (("LDAP", "load", "Acquire"),
                                 ("LDAPP", "load", "AcquirePerLocation"),
                                 ("STLP", "store", "Release")):
        for registers in ((0, 1), (32, 1), (0, 0), (32, 32)):
            form = Form((64, 64, 128), registers, 2)
            choices = {}
            events, domain = evaluate(programs[name], form, choices, (memory_fault,), operands, queries)
            trap, transfer, *commits = events
            assert (trap.kind, transfer.kind, transfer.ordering) == ("trap", kind, ordering)
            assert transfer.payload == ({"GuestDefined": {
                "policy": {"architecture": 1, "selector": 0x50410003}, "group": None
            }}, {"Exact": 128})
            selected = next(iter(choices.values()), z3.BitVecVal(0, 2))
            assert bool(choices) == (kind == "load" and registers[0] == registers[1])
            active = z3.And(implemented, selected == 0)
            prove(f"{name} {registers} undefined", domain, trap.guard == z3.Or(
                z3.Not(implemented), selected == 1))
            prove(f"{name} {registers} transfer", domain, transfer.guard == active)
            expected = [] if kind == "store" else [
                f"register {index}" for index, reg in enumerate(registers) if reg != 32]
            assert [commit.kind for commit in commits] == expected
            for commit in commits:
                prove(f"{name} {registers} commit", domain, commit.guard == z3.And(
                    active, z3.Not(memory_fault)))


def check_conditional_faults(programs):
    allowed, flags_match = z3.Bools("cflt_access flags_match")
    queries = {"aarch64.cflt.access": allowed, "condition_holds": flags_match}

    def check(name, operands, expected, assumptions=()):
        events, constraints = evaluate(programs[name], Form((), (), 0), {},
                                       operands=operands, queries=queries)
        event, = events
        syndrome, payload = event.payload
        assert syndrome == ("aarch64.conditional_fault.flt" if name == "FLT"
                            else "aarch64.conditional_fault")
        operand = 0 if name == "FLT" else 2
        assert payload["EncodedOperand"] == {
            "role": "ExceptionImmediate", "operand": operand, "bits": 16,
        }
        prove(name, [*constraints, *assumptions], event.guard == z3.And(allowed, expected))

    check("FLT", (), flags_match)
    for width in (32, 64):
        x, y, bit = z3.BitVecs(f"cflt_x{width} cflt_y{width} cflt_bit{width}", width)
        expected = {
            "CFLTGT": x > y, "CFLTGE": x >= y, "CFLTLT": x < y,
            "CFLTHI": z3.UGT(x, y), "CFLTHS": z3.UGE(x, y), "CFLTLO": z3.ULT(x, y),
            "CFLTEQ": x == y, "CFLTNE": x != y,
        }
        for name, comparison in expected.items():
            check(name, (x, y), comparison)
        mask_hit = (x & (1 << bit)) != 0
        check("TFLTZ", (x, bit), z3.Not(mask_hit), (z3.ULT(bit, width),))
        check("TFLTNZ", (x, bit), mask_hit, (z3.ULT(bit, width),))


def check_execution_hints(programs):
    for name in ("WFE", "WFI", "SEV", "SEVL", "ESB", "PSB", "CSDB"):
        operation, terminal = programs[name]["ops"]
        effect = operation["OpaqueIntrinsic"]
        descriptor = effect["descriptor"]
        assert terminal == {"Return": "FallThrough"}
        assert descriptor["identity"]["name"] == f"aarch64.hint.{name.lower()}"
        assert descriptor["volatile"] and descriptor["memory"] == "None"
        assert not effect["args"] and not effect["dsts"]

    read, query, implemented, enabled, commit, terminal = programs["PACM"]["ops"]
    read, query = read["ReadOp"], query["OpaqueIntrinsic"]
    assert read["op"] == 0 and read["w"] == {"Lit": 32}
    assert query["args"] == [read["dst"]] and query["w"] == {"Lit": 2}
    assert query["descriptor"]["identity"]["name"] == "aarch64.pauth.pacm.controls"
    value = z3.BitVec("pacm_guest_controls", 2)
    output, = query["dsts"]
    expressions = {}
    for field in (implemented["VExtract"], enabled["VExtract"]):
        assert field["vec"] == output and field["elem_bits"] == {"Lit": 1}
        lane = field["lane"]["Lit"]
        expressions[field["dst"]] = z3.Extract(lane, lane, value)
    commit = commit["WriteRegCond"]
    assert commit["reg"]["Named"]["cid"] == 0x503 and commit["w"] == {"Lit": 1}
    prove("PACM feature guard", [], expressions[commit["cond"]] == z3.Extract(0, 0, value))
    prove("PACM enable value", [], expressions[commit["src"]] == z3.Extract(1, 1, value))
    assert terminal == {"Return": "FallThrough"}


def check_dc_zva_plans(plan_file):
    seen = defaultdict(set)
    prefixes = (0xa500000040412000, (1 << 64) - 2048)
    for row in csv.reader(plan_file):
        bs, address, start, size = map(int, row)
        prefix, offset = address & ~2047, address & 2047
        assert 0 <= bs <= 9 and prefix in prefixes
        assert offset not in seen[bs, prefix]
        seen[bs, prefix].add(offset)
        assert size == 4 << bs and start == address // size * size
    expected_cases = {(bs, prefix) for bs in range(10) for prefix in prefixes}
    assert set(seen) == expected_cases
    assert all(offsets == set(range(2048)) for offsets in seen.values())

    address, offset, first_fault = z3.BitVecs("zva_address zva_offset zva_first_fault", 64)
    allowed, normal, translated = z3.Bools("zva_allowed zva_normal zva_translated")
    all_checks_pass = z3.And(allowed, normal, translated)
    # Arm aligns the logical address before translating the whole block. The
    # per-byte prefix begins only after instruction and translation checks.
    for bs in range(10):
        size = 4 << bs
        base = address & ~(size - 1)
        last = base + size - 1
        prove(f"DC ZVA BS={bs} interval", [], z3.And(
            base == z3.UDiv(address, size) * size,
            z3.ULE(base, address), z3.ULE(address, last), z3.ULE(base, last),
            base >> 56 == address >> 56,
        ))
        cursor = base + offset
        in_block = z3.ULT(offset, size)
        visible = z3.And(all_checks_pass, in_block, z3.ULT(offset, first_fault))
        prove(f"DC ZVA BS={bs} byte prefix", [z3.ULE(first_fault, size)], z3.And(
            z3.Implies(visible, z3.And(z3.ULE(base, cursor), z3.ULE(cursor, last))),
            z3.Implies(z3.Or(z3.Not(all_checks_pass), z3.UGE(offset, first_fault)),
                       z3.Not(visible)),
        ))
    print(f"Compiled DC ZVA resolver: {sum(len(offsets) for offsets in seen.values())} address classes")


def check_dsb(barriers, speculation_aliases, isb_options):
    # Arm DDI 0602 (2026-09), DSB, DSB nXS, SSBB/PSSBB, and ISB.
    # This table follows the encoded options and their maintenance scopes.
    maintenance_by_option = (
        "alias", "None", "None", "OuterShareable",
        "alias", "None", "None", "NonShareable",
        "OuterShareable", "None", "None", "InnerShareable",
        "OuterShareable", "None", "None", "OuterShareable",
    )
    supported = {
        (0, option): scope for option, scope in enumerate(maintenance_by_option)
        if scope != "alias"
    }
    supported.update({
        (1, option): scope for option, scope in enumerate(
            ("OuterShareable", "NonShareable", "InnerShareable", "OuterShareable"))
    })
    assert speculation_aliases == [0, 4]
    assert isb_options == list(range(16))
    expected_cases = {(nxs, option, el, flags)
                      for (nxs, option), el, flags in product(supported, range(4), range(8))}
    assert set(barriers) == expected_cases
    before_load, after_load, before_xs = z3.Bools("dsb_before_load dsb_after_load dsb_before_xs")
    before_seen, after_seen, before_complete, retire = z3.Ints(
        "dsb_before_seen dsb_after_seen dsb_before_complete dsb_retire")
    solver = z3.Solver()
    solver.add(before_seen <= before_complete)
    witness_cases = {(0, 15, 1, 1): z3.unsat, (0, 15, 1, 7): z3.sat,
                     (1, 3, 1, 1): z3.sat}
    for (nxs, option, el, flags), (access, order, maintenance, policy, selected) in barriers.items():
        assert maintenance == supported[nxs, option]
        assert policy == ("XsZero" if nxs else "ByHcrxEl2")
        # XS applies to completion alone. Ordinary DSB reads FnXS only with
        # XS implemented, effective HCRX_EL2 enable, and execution at EL0/EL1.
        has_xs, hcrx_enabled, fnxs = (bool(flags & (1 << bit)) for bit in range(3))
        if nxs and not has_xs:
            assert selected == "Undefined"
            continue
        assert selected in {"All", "XsZero"}
        restrict = nxs or (has_xs and hcrx_enabled and fnxs and el in (0, 1))
        read_option = not nxs and option in {1, 5, 9, 13}
        write_option = not nxs and option in {2, 6, 10, 14}
        expected_before = before_load if read_option else (
            z3.Not(before_load) if write_option else z3.BoolVal(True))
        expected_after = z3.Not(after_load) if write_option else z3.BoolVal(True)
        expected_order = z3.Implies(z3.And(expected_before, expected_after),
                                    before_seen < after_seen)
        expected_completion = z3.Implies(
            z3.And(expected_before, z3.Not(before_xs) if restrict else z3.BoolVal(True)),
            before_complete <= retire)

        assert (access, order) in {("Reads", "Acquire"), ("Writes", "Release"),
                                   ("ReadsAndWrites", "AcquireRelease")}
        actual_before = {"Reads": before_load, "Writes": z3.Not(before_load),
                         "ReadsAndWrites": z3.BoolVal(True)}[access]
        actual_after = z3.Not(after_load) if order == "Release" else z3.BoolVal(True)
        actual_order = z3.Implies(z3.And(actual_before, actual_after), before_seen < after_seen)
        actual_completion = z3.Implies(
            z3.And(actual_before,
                   z3.Not(before_xs) if selected == "XsZero" else z3.BoolVal(True)),
            before_complete <= retire)
        assert solver.check(z3.Or(actual_order != expected_order,
                                  actual_completion != expected_completion)) == z3.unsat, (
            nxs, option, el, flags)
        key = (nxs, option, el, flags)
        if key in witness_cases:
            # Only the restricted policy admits an XS=1 completion after
            # retirement. Both policies forbid reversing the observations.
            actual = (before_xs, actual_order, actual_completion)
            assert solver.check(*actual, retire < before_complete) == witness_cases[key], key
            assert solver.check(*actual, after_seen < before_seen) == z3.unsat, key
    print(f"DSB: {len(barriers)} compiled decode/completion cases and 6 ordering witnesses, "
          f"plus {len(isb_options)} ISB options and {len(speculation_aliases)} speculative aliases")


def check_release_scopes(compiled):
    fences = {}
    barriers = {}
    speculation_aliases = []
    isb_options = []
    edges = {}
    for kind, *row in csv.reader(compiled):
        if kind == "dmb":
            option, access = map(int, row[:2])
            assert option not in fences
            fences[option] = (access, row[2])
        elif kind == "dsb":
            key = tuple(map(int, row[:4]))
            assert key not in barriers
            barriers[key] = tuple(row[4:])
        elif kind == "dsb-alias":
            speculation_aliases.append(int(row[0]))
        elif kind == "isb":
            isb_options.append(int(row[0]))
        elif kind == "edge":
            *arguments, retained = map(int, row)
            assert retained in (0, 1)
            key = tuple(arguments)
            assert key not in edges
            edges[key] = bool(retained)
        else:
            raise ValueError(f"Unknown release-scope observation {kind}")

    # Arm DDI 0602 DMB uses CRm[1:0]. xx00 has the effective behavior of SY.
    expected_modes = (
        (0, "AcquireRelease"), (1, "Acquire"), (2, "Release"), (0, "AcquireRelease"),
    )
    assert set(fences) == set(range(16))
    for option, (access, ordering) in fences.items():
        assert (access, ordering) == expected_modes[option & 3], (option, access, ordering)
    check_dsb(barriers, speculation_aliases, isb_options)

    expected_edges = set(product((0, 1), (0, 1), (-1, 1, 3), (0, 1), range(9),
                                 (0, 1), range(9), range(5)))
    assert set(edges) == expected_edges
    for key, retained in edges.items():
        target, _, boundary, before_pe, before, after_pe, after, cause = key
        # Both endpoints of the scoped bob edge are program-ordered on the
        # matched PE. Causes supplied by another barrier/PE stay independent.
        eligible = (target == 0 and cause == 0 and after == 6
                    or target == 1 and cause == 1 and after > 6)
        suppressed = (boundary >= 0 and before_pe == after_pe == 0
                      and before < boundary and eligible)
        assert retained != suppressed, key

    for target, boundary, payload_pc, independent_cause in product(
            (0, 1), (-1, 1, 3), (0, 2, 4), (False, True)):
        # PE0 publishes a flag. PE1 reads that write with LDAR, then reads an
        # initial payload value. The from-read edge closes the cycle exactly
        # when PE0's payload write still orders before its publication.
        signal_pc, cause = (6, 0) if target == 0 else (7, 1)
        scope_keeps = edges[target, 0, boundary, 0, payload_pc, 0, signal_pc, cause]
        other_keeps = edges[target, 0, boundary, 0, payload_pc, 0, signal_pc, 4]
        payload_write, publish, observe, payload_read = z3.Ints(
            "rlcs_payload_write rlcs_publish rlcs_observe rlcs_payload_read")
        solver = z3.Solver()
        solver.add(publish < observe, observe < payload_read, payload_read < payload_write)
        if scope_keeps or independent_cause and other_keeps:
            solver.add(payload_write < publish)
        expected = (z3.unsat if boundary < 0 or payload_pc >= boundary or independent_cause
                    else z3.sat)
        assert solver.check() == expected, (target, boundary, payload_pc, independent_cause)
    print(f"Scoped release: {len(edges)} compiled edge cases and 36 two-PE litmus obligations")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coverage", type=argparse.FileType("r", encoding="utf-8-sig"))
    parser.add_argument("--pair-plans", type=argparse.FileType("r", encoding="utf-8-sig"))
    parser.add_argument("--dczva-plans", type=argparse.FileType("r", encoding="utf-8-sig"))
    parser.add_argument("--release-scopes", type=argparse.FileType("r", encoding="utf-8-sig"))
    args = parser.parse_args()
    report = json.load(args.coverage)
    if report["architecture"] != "aarch64":
        raise ValueError("Expected archsem-export coverage arm64")
    programs = {entry["mnemonic"]: entry["resolved_program"] for entry in report["entries"]}
    check_acquire(programs)
    check_single(programs)
    check_pair(programs)
    check_extended_ordering(programs)
    check_ordered_pairs(programs)
    check_conditional_faults(programs)
    check_execution_hints(programs)
    if args.pair_plans:
        check_pair_plans(args.pair_plans)
    if args.dczva_plans:
        check_dc_zva_plans(args.dczva_plans)
    if args.release_scopes:
        check_release_scopes(args.release_scopes)
    print("AArch64 fault-prefix, extended memory ordering, and conditional fault obligations discharged")


if __name__ == "__main__":
    main()
