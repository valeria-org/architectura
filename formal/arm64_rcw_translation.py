#!/usr/bin/env python3
"""Verify the cold scalar RCW permission and fault order against Arm September XML."""

from argparse import ArgumentParser
from pathlib import Path
import subprocess
import tarfile
import xml.etree.ElementTree as ET

from z3 import And, BitVec, BitVecVal, Bool, Extract, If, Implies, Int, Not, Or, Solver, ZeroExt, unsat


parser = ArgumentParser(description=__doc__)
parser.add_argument("isa", type=Path)
parser.add_argument("--native", type=Path)
args = parser.parse_args()


def flat(element):
    return " ".join("".join(element.itertext()).split())


def in_order(text, *patterns):
    cursor = 0
    for pattern in patterns:
        cursor = text.index(pattern, cursor) + len(pattern)


release = "ISA_A64_xml_A_profile-2026-09"
with tarfile.open(args.isa) as tar:
    shared = ET.parse(tar.extractfile(f"{release}/shared_pseudocode.xml")).getroot()
    asl = {node.get("name", "").split("/")[-1]: flat(node) for node in shared.iter("ps")}
    page = ET.parse(tar.extractfile(f"{release}/rcwcas.xml")).getroot()
    operation = next(flat(node) for node in page.iter("pstext") if node.get("section") == "Execute")

# RCWCASAL X0, X2, [X10] in both directed fixtures.
word = 0x19E00942
diagram = next(page.iter("regdiagram"))
fields = {"A": 1, "R": 1, "Rs": 0, "Rt": 2, "Rn": 10}
for box in diagram.findall("./box"):
    width = int(box.get("width", "1"))
    low = int(box.get("hibit")) - width + 1
    pattern = "".join(flat(cell) for cell in box.findall("./c"))
    expected = int(pattern, 2) if pattern else fields[box.get("name")]
    assert (word >> low) & ((1 << width) - 1) == expected

in_order(operation, "IsD128Enabled(PSTATE.EL) then Undefined()", "CheckSPAlignment()",
         "MemAtomicRCW{64}", "PSTATE.[N,Z,C,V] = nzcv", "X{64}(s) = readdata")
in_order(asl["CreateAccDescRCW"], "accdesc.rcw = TRUE", "accdesc.atomicop = TRUE",
         "accdesc.read = TRUE", "accdesc.write = TRUE", "accdesc.pan = TRUE")
in_order(asl["MemAtomicRCW"], "AArch64_UnalignedAccessFaults", "AArch64_TranslateAddress",
         "AArch64_Abort(memaddrdesc.fault)", "IsWBShareable", "PhysMemRead",
         "CASCompare", "nzcv = '1010'", "Unpredictable_WRITEFAILEDRCWCAS", "PhysMemWrite")
in_order(asl["AArch64_S1CheckPermissions"], "accdesc.read && s1perms.r == '0'",
         "fault.write = FALSE", "accdesc.write && s1perms.w == '0'", "fault.write = TRUE")
in_order(asl["AArch64_S2DirectBasePermissions"], "let r : bit = permissions.s2ap[0]",
         "permissions.s2ap[1] == '1'", "s2perms.r_rcw = r", "s2perms.w_rcw = w")
in_order(asl["AArch64_S2CheckPermissions"], "r = s2perms.r_rcw", "w = s2perms.w_rcw",
         "accdesc.acctype == AccessType_TTW", "walkparams.ptw == '1' && memtype == MemType_Device",
         "fault.statuscode = Fault_Permission", "elsif r == '0'",
         "accdesc.read && r == '0'", "fault.write = FALSE",
         "accdesc.write && w == '0'", "fault.write = TRUE")
in_order(asl["AArch64_S1Walk"], "AArch64_S2Translate", "fault.statuscode = Fault_AccessFlag")
in_order(asl["AArch64_S2Translate"], "fault.s2fs1walk = accdesc.acctype == AccessType_TTW",
         "fault.ipaddress = ipa.paddress", "AArch64_S2Walk", "if fault.statuscode != Fault_None then",
         "AArch64_S2CheckPermissions")
assert "fault.statuscode = Fault_AccessFlag" in asl["AArch64_S2Walk"]
assert "isstype.iss[6] = if fault.write then '1' else '0'" in asl["AArch64_FaultSyndrome"]
assert "isstype.iss[7] = if fault.s2fs1walk then '1' else '0'" in asl["AArch64_FaultSyndrome"]

proof_count = 0


def prove(claim):
    global proof_count
    solver = Solver()
    solver.add(Not(claim))
    assert solver.check() == unsat, claim
    proof_count += 1


s1_r, s1_w, s1_af, s2_af, nested, compare, writeback, wb_shareable, protection_pass = (
    Bool(name) for name in (
        "s1_r", "s1_w", "s1_af", "s2_af", "nested", "compare", "writeback",
        "wb_shareable", "protection_pass",
    )
)
s2ap = BitVec("s2ap", 2)
s2_r = Extract(0, 0, s2ap) == 1
s2_w = Extract(1, 1, s2ap) == 1
ptw, desc_device, desc_readable = (Bool(name) for name in ("ptw", "desc_device", "desc_readable"))
ptw_fault = And(nested, Or(And(ptw, desc_device), Not(desc_readable)))
allowed = And(s1_af, s1_r, s1_w, Or(Not(nested), And(s2_af, s2_r, s2_w)), Not(ptw_fault))
admit, s1_access, s1_read, s1_write, s2_access, s2_read, s2_write, s2_table = range(8)
data_permission = If(Not(s2_r), s2_read, If(s2_w, admit, s2_write))
stage2 = If(Not(nested), admit, If(s2_af, data_permission, s2_access))
stage1 = If(Not(s1_af), s1_access, If(Not(s1_r), s1_read, If(s1_w, stage2, s1_write)))
phase = If(ptw_fault, s2_table, stage1)

prove((phase == admit) == allowed)
prove((phase == s2_table) == ptw_fault)
prove(Implies(And(Not(ptw_fault), Not(s1_af)), phase == s1_access))
prove(Implies(And(Not(ptw_fault), s1_af, Not(s1_r)), phase == s1_read))
prove(Implies(And(Not(ptw_fault), s1_af, s1_r, Not(s1_w)), phase == s1_write))
s2_active = And(nested, Not(ptw_fault), s1_af, s1_r, s1_w)
prove(Implies(And(s2_active, Not(s2_af)), phase == s2_access))
for ap, result in [(0, s2_read), (1, s2_write), (2, s2_read), (3, admit)]:
    prove(Implies(And(s2_active, s2_af, s2ap == ap), phase == result))

table_level = BitVec("table_level", 2)
level = If(phase == s2_table, table_level, BitVecVal(3, 2))
fault_class = If(Or(phase == s1_access, phase == s2_access), BitVecVal(8, 8), BitVecVal(12, 8))
wnr = Or(phase == s1_write, phase == s2_write)
iss = (fault_class | If(wnr, BitVecVal(0x40, 8), BitVecVal(0, 8))
       | If(phase == s2_table, BitVecVal(0x80, 8), BitVecVal(0, 8)) | ZeroExt(6, level))
for outcome, expected in [(s1_access, 0x0B), (s2_access, 0x0B), (s1_read, 0x0F),
                          (s1_write, 0x4F), (s2_read, 0x0F), (s2_write, 0x4F)]:
    prove(Implies(phase == outcome, iss == expected))
prove(Implies(And(phase == s2_table, table_level == 3), iss == 0x8F))
prove(Implies(phase != admit, (iss & 0x40 != 0) == wnr))

data_read = And(phase == admit, wb_shareable)
modified = And(compare, protection_pass)
data_store = And(data_read, Or(modified, writeback))
old, desired, data_ipa, data_pa, descriptor_ipa, va = (
    BitVec(name, 64) for name in ("old", "desired", "data_ipa", "data_pa", "descriptor_ipa", "va")
)
# Arm erratum R24849 requires an optional failed-check write to restore old.
payload = If(modified, desired, old)
reported_ipa = If(phase == s2_table, descriptor_ipa, data_ipa)
read_backing = If(nested, data_pa, data_ipa)
store_backing = If(nested, data_pa, data_ipa)
prove(Implies(phase != admit, And(Not(data_read), Not(data_store))))
prove(Implies(data_read, And(s1_r, s1_w, Or(Not(nested), And(s2_r, s2_w)))))
prove(Implies(data_store, And(data_read, store_backing == read_backing)))
prove(Implies(And(data_store, Not(modified)), payload == old))
prove(Implies(And(data_read, Not(compare), Not(writeback)), Not(data_store)))
prove(Implies(phase == s2_table, reported_ipa == descriptor_ipa))
prove(Implies(Or(phase == s2_access, phase == s2_read, phase == s2_write), reported_ipa == data_ipa))
prove(Implies(And(data_store, nested, data_pa != va), store_backing != va))

# Each S1 descriptor fetch issues its nested reads before the physical read.
# Final stage-2 data translation and the admitted data load follow the S1 leaf.
s2_depth, s1_depth, descriptor = (Int(name) for name in ("s2_depth", "s1_depth", "descriptor"))
shape = And(s2_depth >= 0, s2_depth <= 4, s1_depth >= 1, s1_depth <= 4)
selected = And(shape, descriptor >= 0, descriptor < s1_depth)
nested_start = descriptor * (s2_depth + 1)
physical_descriptor = nested_start + s2_depth
data_walk = s1_depth * (s2_depth + 1)
issued_read = data_walk + s2_depth
prove(Implies(And(selected, s2_depth > 0), nested_start < physical_descriptor))
prove(Implies(selected, physical_descriptor < data_walk))
prove(Implies(And(shape, s2_depth > 0), data_walk < issued_read))
prove(Implies(shape, issued_read < 4 * (s2_depth + 1) + s2_depth + 1))

print(f"translated RCW September XML and {proof_count} SMT obligations passed")
if args.native:
    output = subprocess.check_output([str(args.native.resolve())], text=True)
    assert output.strip() == "translated RCW: 14 decoded cases passed", output
    print(output.strip())
