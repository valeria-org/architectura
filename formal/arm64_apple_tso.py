#!/usr/bin/env python3
"""Check Apple TSO and measured M1/M2 ordering against the pinned models."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import tarfile
import xml.etree.ElementTree as ET

from z3 import And, BitVec, BitVecVal, Bool, Extract, Implies, Int, Not, Or, Solver, sat, unsat


REVISION = "e97e3941582749c9924312999228c7e6632a9c83"
ISA = "ISA_A64_xml_A_profile-2026-09"
NATIVE_PASS = "Apple TSO: mixed modes, preserved ordering, full DMB and LSE witnesses passed"
MEASURED_NATIVE_PASS = "Apple M1/M2: measured ordering causes and CAS writeback passed"


def check_artifact(root):
    # Pin both profiles, the shared axioms and the base Arm AMO composition.
    # Normalize checkout line endings.
    for name, digest in {
        "apple-ppo.cat": "802459ab6b06b88781401127d992b89583290f8e8e86bcaba803b1538f38e7bf",
        "arm-ppo.cat": "44ffde11fc2400d06576f2898e243ba0a3526718c7008987a4bf93393db3bca2",
        "axioms.cat": "9c75cbb0dcc96402744ac695c45f76813f0ec1e275d972060cce26222e8f65e1",
        "compound-apple.cat": "7e951634f9f532af208d2b4e6cf07b02193b408563ac85412343adc8ae1c234b",
        "compound.cat": "a2a8ff564bdf4aca1f2c603e57a8b7b5855ddb5879030d2dd20fccf20dc9aaf5",
        "prelude.cat": "c01779190bb006490f2239060e132be69ceaaa67c1aa61d50933c10329707df5",
        "tso-ppo.cat": "c6118d42ee2757a3b0d9306cd5f3f48724bc70b6646003a1660a80d075cef662",
    }.items():
        contents = (root / "models" / name).read_bytes().replace(b"\r\n", b"\n")
        assert sha256(contents).hexdigest() == digest, name


def check_xnu(path):
    header = path.read_text(encoding="utf-8")
    assert re.search(r"^#define\s+ACTLR_EL1_EnTSO\s+\(1ULL\s*<<\s*1\)", header, re.MULTILINE)


def check_arm_xml(isa_archive):
    def diagram(source, name):
        page = ET.parse(source.extractfile(f"{ISA}/{name}.xml"))
        mask = value = 0
        for box in page.find(".//regdiagram").findall("box"):
            text = "".join((c.text or "").strip() for c in box.findall("c"))
            high = int(box.attrib["hibit"])
            for index, bit in enumerate(text):
                if bit in ("0", "1"):
                    mask |= 1 << (high - index)
                    value |= int(bit) << (high - index)
        return mask, value

    with tarfile.open(isa_archive, "r:*") as source:
        for name, mask, value in [
            ("swp", 0x3F20FC00, 0x38208000),
            ("ldadd", 0x3F20FC00, 0x38200000),
            ("cas", 0x3FA07C00, 0x08A07C00),
        ]:
            for suffix in ("", "b", "h"):
                fixed, bits = diagram(source, name + suffix)
                assert fixed & 0x3FFFFFFF == mask
                assert bits & 0x3FFFFFFF == value
                sizes = {size for size in range(4) if (value | size << 30) & fixed == bits}
                assert sizes == {"": {2, 3}, "b": {0}, "h": {1}}[suffix]

        fixed, bits = diagram(source, "dmb")
        assert fixed == 0xFFFFF0FF and bits == 0xD50330BF
        assert bits | 15 << 8 == 0xD5033FBF
        assert bits | 11 << 8 == 0xD5033BBF
        assert bits | 13 << 8 == 0xD5033DBF
        assert bits | 9 << 8 == 0xD50339BF
        fixed, bits = diagram(source, "dsb")
        assert fixed == 0xFFFFF0FF and bits == 0xD503309F
        assert bits | 13 << 8 == 0xD5033D9F
        assert bits | 9 << 8 == 0xD503399F

        # Acquire annotations and the scalar CASALB example used by the probe.
        for name, snippets in {
            "ldar": ("acquire : boolean = TRUE", "CreateAccDescAcqRel(MemOp_LOAD"),
            "ldapr": ("acquirepc : boolean = TRUE", "CreateAccDescLDAcqPC("),
            "ldaxr": ("CreateAccDescExLDST(MemOp_LOAD, acqrel", "AArch64_SetExclusiveMonitors"),
            "casb": ("A == '1' && s != 31", "R == '1'", "CreateAccDescAtomicOp(MemAtomicOp_CAS"),
        }.items():
            page = ET.parse(source.extractfile(f"{ISA}/{name}.xml"))
            operation = " ".join(line for ps in page.iter("ps") for line in "".join(ps.itertext()).split())
            assert all(snippet in operation for snippet in snippets), name
        fixed, bits = diagram(source, "casb")
        assert 0x08E0FC20 & fixed == bits
        assert (0x08E0FC20 >> 22) & 1 and (0x08E0FC20 >> 15) & 1


def verify_relations():
    checked = 0

    def prove(claim):
        nonlocal checked
        s = Solver()
        s.add(Not(claim))
        assert s.check() == unsat, claim
        checked += 1

    source_pe, target_pe = Int("source_pe"), Int("target_pe")
    before, after = Int("before"), Int("after")
    tso, from_memory, to_memory, w, r, lock_w, lock_r, base = (
        Bool(v) for v in ("tso", "from_memory", "to_memory", "w", "r", "lock_w", "lock_r", "base")
    )
    dmb_option = BitVec("dmb_option", 4)
    completed_dmb = Bool("completed_dmb")
    barrier = Int("barrier")
    actlr = BitVec("actlr", 64)
    prove((actlr & 2 != 0) == (Extract(1, 1, actlr) == 1))

    full = And(completed_dmb, Or(dmb_option == 11, dmb_option == 15), before < barrier, barrier < after)
    po = And(source_pe == target_pe, before < after)
    active = And(tso, from_memory, to_memory, po)
    base_ppo = And(active, Not(And(w, r)))
    read_lock = And(active, w, r, lock_r)
    write_lock = And(active, w, r, lock_w)
    dmb_ppo = And(active, full)
    projected = Or(base, base_ppo, read_lock, write_lock, dmb_ppo)
    cat = Or(
        base,
        And(tso, from_memory, to_memory, po, Or(Not(And(w, r)), full, And(w, lock_r, r), And(w, lock_w, r))),
    )
    prove(projected == cat)
    prove(Implies(base, projected))
    for boundary in (Not(tso), Not(from_memory), Not(to_memory), source_pe != target_pe, before == after):
        prove(Implies(boundary, projected == base))
    for source_write, target_read in ((False, True), (False, False), (True, False)):
        prove(Implies(And(active, w == source_write, r == target_read), base_ppo))
    prove(Implies(And(active, w, r, Not(lock_r), Not(lock_w), Not(full)), projected == base))
    prove(Implies(And(active, w, r, lock_r, lock_w, full), And(read_lock, write_lock, dmb_ppo)))
    for option in (1, 2, 3, 5, 6, 7, 9, 10, 13, 14):
        prove(Implies(And(active, dmb_option == option), Not(dmb_ppo)))
    prove(Implies(And(active, Or(barrier <= before, barrier >= after)), Not(dmb_ppo)))

    word = BitVec("word", 32)
    for mask, value in [
        (0x3F20FC00, 0x38208000), (0x3F20FC00, 0x38200000), (0x3FA07C00, 0x08A07C00)
    ]:
        other = BitVecVal(value, 32)
        masked = word & mask == other
        prove(Implies(masked, (word & 0xC0000000) | other & mask == (word & (0xC0000000 | mask))))
        prove(Implies(masked, Not(Or(word == 0xC85F7C20, word == 0xC8027C20))))
    return checked


def outcome(modes, effects, communication, dmbs=(), locked=(), arm=()):
    """Check acyclicity of a resolved external visibility witness."""
    ranks = [Int(f"rank_{index}") for index in range(len(effects))]
    edges = set(communication) | set(arm)
    for i, (pe, position, source) in enumerate(effects):
        for j, (other, later, target) in enumerate(effects):
            if pe != other or pe not in modes or position >= later:
                continue
            if ((source, target) != ("W", "R")
                    or any(owner == pe and position < fence < later for owner, fence in dmbs)
                    or i in locked or j in locked):
                edges.add((i, j))
    solver = Solver()
    solver.add(*(ranks[i] < ranks[j] for i, j in edges))
    return solver.check()


def verify_litmus():
    both = {0, 1}
    sb = [(0, 0, "W"), (0, 2, "R"), (1, 0, "W"), (1, 2, "R")]
    sb_obs = [(1, 2), (3, 0)]
    mp = [(0, 0, "W"), (0, 1, "W"), (1, 0, "R"), (1, 1, "R")]
    mp_obs = [(1, 2), (3, 0)]
    lb = [(0, 0, "R"), (0, 1, "W"), (1, 0, "R"), (1, 1, "W")]
    lb_obs = [(1, 2), (3, 0)]
    lrw = [(0, 0, "R"), (0, 0, "W"), (0, 2, "R"), (1, 0, "W"), (1, 2, "R")]
    lrw_obs = [(2, 3), (4, 1)]
    cases = [
        (sat, outcome(both, sb, sb_obs)),
        (sat, outcome(both, sb, sb_obs, dmbs=[(1, 1)])),
        (unsat, outcome(both, sb, sb_obs, dmbs=[(0, 1), (1, 1)])),
        (sat, outcome({0}, sb, sb_obs, dmbs=[(0, 1), (1, 1)])),
        (unsat, outcome(both, sb, sb_obs, dmbs=[(1, 1)], locked=[1])),
        (sat, outcome({1}, sb, sb_obs, dmbs=[(1, 1)], locked=[1])),
        (sat, outcome({0}, mp, mp_obs)),
        (sat, outcome({1}, mp, mp_obs)),
        (unsat, outcome(both, mp, mp_obs)),
        (unsat, outcome({0}, mp, mp_obs, arm=[(2, 3)])),
        (unsat, outcome(both, lb, lb_obs)),
        (sat, outcome({1}, lb, lb_obs)),
        (unsat, outcome(both, lrw, lrw_obs, dmbs=[(1, 1)], locked=[0, 1], arm=[(0, 1)])),
        (sat, outcome(both, lrw, lrw_obs, dmbs=[(1, 1)], arm=[(0, 1)])),
    ]
    assert all(expect == result for expect, result in cases), cases
    return len(cases)


def verify_measured_relations():
    checked = 0

    def prove(claim):
        nonlocal checked
        solver = Solver()
        solver.add(Not(claim))
        assert solver.check() == unsat, claim
        checked += 1

    tso, same_pe, po, source_m, target_m, source_w, target_r, same_loc, acq, rcpc, completed = (
        Bool(name) for name in (
            "tso", "same_pe", "po", "source_m", "target_m", "source_w", "target_r",
            "same_loc", "acq", "rcpc", "completed",
        )
    )
    before, barrier, after = (Int(name) for name in ("before", "barrier", "after"))
    word = BitVec("fence_word", 32)
    ld = Or(word == 0xD5033DBF, word == 0xD50339BF,
            word == 0xD5033D9F, word == 0xD503399F)
    across = And(ld, completed, before < barrier, barrier < after)
    active = And(same_pe, po, source_m, target_m)
    a1 = And(active, source_w, target_r, same_loc, Or(acq, rcpc))
    a2 = And(active, source_w, across)
    a3 = And(active, Not(source_w), Not(target_r))
    measured = Or(a1, a2, a3)
    for mode in (tso, Not(tso)):
        prove(Implies(And(mode, active, source_w, target_r, same_loc, acq), a1))
        prove(Implies(And(mode, active, source_w, target_r, same_loc, rcpc), a1))
        prove(Implies(And(mode, active, source_w, across), a2))
        prove(Implies(And(mode, active, Not(source_w), Not(target_r)), a3))
    for boundary in (Not(same_pe), Not(po), Not(source_m), Not(target_m)):
        prove(Implies(boundary, Not(measured)))
    prove(Implies(Not(same_loc), Not(a1)))
    prove(Implies(And(Not(acq), Not(rcpc)), Not(a1)))
    prove(Implies(And(a1, across), a2))
    prove(Implies(Or(Not(completed), barrier <= before, after <= barrier), Not(a2)))
    for other in (0xD50335BF, 0xD503319F, 0xD5033FBF, 0xD5033F9F, 0xD5033ABF):
        prove(Implies(word == other, Not(a2)))

    known, paired, same_phase, same_address, equal = (
        Bool(name) for name in ("known", "paired", "same_phase", "same_address", "equal")
    )
    actual, written = BitVec("actual", 8), BitVec("written", 8)
    admissible_cas = And(known, paired, same_phase, same_address, Or(equal, actual == written))
    prove(Implies(And(known, Not(paired)), Not(admissible_cas)))
    prove(Implies(And(known, Not(equal), actual != written), Not(admissible_cas)))
    prove(Implies(And(known, paired, same_phase, same_address, actual == written), admissible_cas))
    prove(Implies(Or(Not(same_phase), Not(same_address)), Not(admissible_cas)))
    before_rank, atomic_write_rank, after_rank = (
        Int(name) for name in ("before_rank", "atomic_write_rank", "after_rank")
    )
    # This composition comes from the two required Arm edges, not the
    # comparison-failure admission rule or an Apple TSO lock.
    prove(Implies(And(before_rank < atomic_write_rank, atomic_write_rank < after_rank),
                  before_rank < after_rank))
    return checked


def verify_measured_litmus():
    def measured_outcome(
        modes, effects, communication, *, acquires=(), load_barriers=(), arm=(),
        cas_reads=(), writebacks=(),
    ):
        for read, value in cas_reads:
            if not any(
                source == read and observed == value and effects[read][:2] == effects[write][:2]
                and effects[read][2] == "R" and effects[write][2] == "W"
                and effects[read][3] == effects[write][3]
                for source, write, observed in writebacks
            ):
                return unsat
        added = []
        for i, (pe, position, source, address) in enumerate(effects):
            for j, (other, later, target, target_address) in enumerate(effects):
                if pe != other or position >= later:
                    continue
                a1 = source == "W" and target == "R" and address == target_address and j in acquires
                a2 = source == "W" and any(
                    owner == pe and position < fence < later for owner, fence in load_barriers
                )
                a3 = source == "R" and target == "W"
                if a1 or a2 or a3:
                    added.append((i, j))
        return outcome(modes, [effect[:3] for effect in effects], communication, arm=[*arm, *added])

    a1 = [(0, 0, "W", "x"), (0, 1, "R", "x"), (0, 2, "R", "y"), (1, 0, "W", "y"), (1, 2, "R", "x")]
    a1_obs, a1_arm = [(2, 3), (4, 0)], [(1, 2), (3, 4)]
    sb = [(0, 0, "W", "x"), (0, 2, "R", "y"), (1, 0, "W", "y"), (1, 2, "R", "x")]
    lb = [(0, 0, "R", "x"), (0, 1, "W", "y"), (1, 0, "R", "y"), (1, 1, "W", "x")]
    obs = [(1, 2), (3, 0)]
    cas = [(0, 0, "W", "x"), (0, 1, "R", "z"), (0, 1, "W", "z"), (0, 2, "R", "y"),
           (1, 0, "W", "y"), (1, 2, "R", "x")]
    cas_obs = [(3, 4), (5, 0)]
    cas_arm = [(1, 2), (4, 5)]
    cases = [
        (unsat, measured_outcome(set(), a1, a1_obs, acquires=[1], arm=a1_arm)),
        (unsat, measured_outcome({0}, a1, a1_obs, acquires=[1], arm=a1_arm)),
        (sat, measured_outcome({1}, a1, a1_obs, arm=a1_arm)),
        (unsat, measured_outcome(set(), sb, obs, load_barriers=[(0, 1), (1, 1)])),
        (sat, measured_outcome({0}, sb, obs, load_barriers=[(0, 1)])),
        (unsat, measured_outcome(set(), lb, obs)),
        (unsat, measured_outcome({1}, lb, obs)),
        (unsat, measured_outcome(set(), cas, cas_obs, arm=cas_arm, cas_reads=[(1, 0)])),
        (unsat, measured_outcome(set(), cas, cas_obs, arm=cas_arm, cas_reads=[(1, 0)], writebacks=[(1, 2, 1)])),
        (sat, measured_outcome(set(), cas, cas_obs, arm=cas_arm, cas_reads=[(1, 0)], writebacks=[(1, 2, 0)])),
        (unsat, measured_outcome(set(), cas, cas_obs, arm=[*cas_arm, (0, 2), (2, 3)],
                                 cas_reads=[(1, 0)], writebacks=[(1, 2, 0)])),
    ]
    assert all(expect == result for expect, result in cases), cases
    return len(cases)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("isa_archive", type=Path)
    parser.add_argument("artifact", type=Path,
                        help=f"Apple TSO litmus repository files at {REVISION}")
    parser.add_argument("--xnu-registers", type=Path, help="Apple XNU proc_reg.h")
    parser.add_argument("--native", type=Path)
    args = parser.parse_args()
    check_artifact(args.artifact)
    check_arm_xml(args.isa_archive)
    if args.xnu_registers:
        check_xnu(args.xnu_registers)
        print("Apple XNU ACTLR_EL1.EnTSO bit 1 confirmed")
    print(f"Apple TSO: pinned CAT, Arm XML, {verify_relations()} SMT obligations and {verify_litmus()} directed witnesses passed")
    print(f"Apple M1/M2: {verify_measured_relations()} SMT obligations and {verify_measured_litmus()} directed witnesses passed")
    if args.native:
        result = subprocess.run([str(args.native.resolve())], check=True, capture_output=True, text=True)
        assert NATIVE_PASS in result.stdout.splitlines(), result.stdout
        assert MEASURED_NATIVE_PASS in result.stdout.splitlines(), result.stdout
        print(NATIVE_PASS)
        print(MEASURED_NATIVE_PASS)


if __name__ == "__main__":
    main()
