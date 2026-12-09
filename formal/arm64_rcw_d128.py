#!/usr/bin/env python3
"""Verify the cold 4, 16 and 64 KiB D128 RCW geometry against September Arm XML."""

from argparse import ArgumentParser
from pathlib import Path
import re
import subprocess
import tarfile
import xml.etree.ElementTree as ET

from z3 import (
    And, BitVec, BitVecVal, Bool, Extract, If, Implies, Int, LShR, Not, Or,
    Solver, ULE, URem, ZeroExt, unsat,
)


parser = ArgumentParser(description=__doc__)
parser.add_argument("isa", type=Path)
parser.add_argument("sysreg", type=Path)
parser.add_argument("--native", type=Path)
parser.add_argument("--fvp-log", type=Path)
args = parser.parse_args()


def flat(element):
    return " ".join("".join(element.itertext()).split())


def in_order(text, *patterns):
    cursor = 0
    for pattern in patterns:
        cursor = text.index(pattern, cursor) + len(pattern)


isa = "ISA_A64_xml_A_profile-2026-09"
with tarfile.open(args.isa) as tar:
    shared = ET.parse(tar.extractfile(f"{isa}/shared_pseudocode.xml")).getroot()
    asl = {node.get("name", "").split("/")[-1]: flat(node) for node in shared.iter("ps")}
    page = ET.parse(tar.extractfile(f"{isa}/rcwcasp.xml")).getroot()
    execute = next(flat(node) for node in page.iter("pstext") if node.get("section") == "Execute")
    diagram = next(page.iter("regdiagram"))

word = 0x19E00D42
fields = {"A": 1, "R": 1, "Rs": 0, "Rt": 2, "Rn": 10}
for box in diagram.findall("./box"):
    width = int(box.get("width", "1"))
    low = int(box.get("hibit")) - width + 1
    pattern = "".join(flat(cell) for cell in box.findall("./c"))
    expected = int(pattern, 2) if pattern else fields[box.get("name")]
    assert (word >> low) & ((1 << width) - 1) == expected

in_order(execute, "!IsD128Enabled(PSTATE.EL) then Undefined()", "CheckSPAlignment()", "MemAtomicRCW{128}")
in_order(asl["IsD128Enabled"], "FEAT_D128", "when EL1", "IsTCR2EL1Enabled() && TCR2_EL1().D128")
in_order(asl["ProtectionEnabled"], "!IsD128Enabled", "else return TRUE")
in_order(asl["AArch64_S1StartLevel"], "descsizelog2", "then 4 else 3", "DIVRM stride",
         "s1startlevel + UInt(walkparams.skl)")
in_order(asl["AArch64_S1TTBaseAddress"], "tsize = Max(tsize, 5)", "ttbr[87:80]::ttbr[47:5]",
         "AlignDownP2")
in_order(asl["AArch64_DecodeDescriptorType"], "descriptor[0] == '0'", "d128 == '1'",
         "descriptor[110:109]", "tgx IN {TGx_16KB, TGx_64KB} && UInt(skl) == 3",
         "return DescriptorType_Invalid", "level + UInt(skl)", "effective_level > FINAL_LEVEL",
         "effective_level == FINAL_LEVEL", "return DescriptorType_Leaf", "return DescriptorType_Table")
in_order(asl["AArch64_S1NextWalkStateTable"], "descriptor[110:109]", "AArch64_NextTableBase",
         "currentstate.level + UInt(skl) + 1", "AArch64_S1ApplyTablePerms")
in_order(asl["AArch64_NextTableBase"], "tablesize = stride*(1 + UInt(skl)) + descsizelog2",
         "TGx_4KB => tablebase[47:12]", "TGx_16KB => tablebase[47:14]",
         "TGx_64KB => tablebase[47:16]",
         "AlignDownP2", "tablebase[55:48] = descriptor[55:48]")
in_order(asl["AArch64_S1TTEntryAddress"], "UInt(skl) + 1", "AArch64_TTEntryAddressBounds",
         "Zeros{descsizelog2}", "tablebase.address OR index")
in_order(asl["AArch64_S1LeafBase"], "leafsize", "AlignDownP2{48}", "leafbase[55:48] = descriptor[55:48]")
in_order(asl["Stage1OA"], "TranslationSize", "walkstate.baseaddress.address[NUM_PABITS-1:ia_msb]::ia")
in_order(asl["TranslationSize"], "then 4 else 3", "(FINAL_LEVEL - level) * (granulebits - descsizelog2)",
         "granulebits + blockbits")
in_order(asl["AArch64_MaxTxSZ"], "when TGx_4KB => return 48", "when TGx_16KB => return 48",
         "when TGx_64KB => return 47")
in_order(asl["AArch64_S1Walk"], "FetchDescriptor{N}", "AArch64_DecodeDescriptorType",
         "AArch64_S1NextWalkStateTable", "AArch64_S1OAOutOfRange(descaddress.address", "AArch64_nTFaults",
         "Stage1OA(va", "AArch64_nTFaults", "AArch64_S1OAOutOfRange(oa.address",
         "fault.statuscode = Fault_AccessFlag")
assert "if d128 == '1' then descriptor[6]" in asl["AArch64_nTFaults"]
assert "ImpDefBool(\"Treat Contiguous bit as 0\")" in asl["AArch64_ContiguousBit"]
in_order(asl["FetchDescriptor"], "PhysMemRead{N}", "BigEndianReverse{N}")
in_order(asl["AArch64_S1TTWParamsEL10"], "if walkparams.d128 == '1' then walkparams.pie = '1'",
         "walkparams.pir = PIR_EL1()", "walkparams.pire0 = PIRE0_EL1()")
assert asl["AArch64_S1TTWParamsEL10"].count("if walkparams.pie == '1' then walkparams.hpd = '1'") == 2
in_order(asl["AArch64_S1ApplyOutputPerms"], "pi_index = descriptor[118:115]",
         "permissions.ppi = walkparams.pir[UInt(pi_index)*:4]",
         "permissions.upi = walkparams.pire0[UInt(pi_index)*:4]",
         "permissions.ndirty = descriptor[7]")
in_order(asl["AArch64_S1NextWalkStateTable"], "walkparams.hpd == '0' && walkparams.pie == '0'",
         "AArch64_S1ApplyTablePerms")
in_order(asl["AArch64_S1CheckPermissions"], "accdesc.read && s1perms.r == '0'", "fault.write = FALSE",
         "accdesc.write && s1perms.w == '0'", "fault.write = TRUE",
         "permissions.ndirty == '1'", "fault.dirtybit = TRUE", "fault.write = TRUE")
assert "isstype.iss2[5] = if fault.dirtybit then '1' else '0'" in asl["AArch64_FaultSyndrome"]

indirect = asl["AArch64_S1IndirectBasePermissions"]
in_order(indirect, "case permissions.ppi of", "case permissions.upi of",
         "(px == '1' || pgcs == '1') && (uw == '1' || ugcs == '1')",
         "PSTATE.PAN == '1' && !IsZero(permissions.upi)",
         'ImpDefBool("PAN applies when S1UnprivBasePerm is reserved")',
         "!IsZero(ur::uw::ux::ugcs)")
read, write, execute, guarded_stack = 1, 2, 4, 8
permission_bits = (
    0, read, execute, read | execute, 0, read | write, read | write | execute,
    read | write | execute, read, read | guarded_stack, read | execute, 0,
    read | write, 0, read | write | execute, 0,
)
for bank, prefix in [("ppi", "p"), ("upi", "u")]:
    cases = indirect.split(f"case permissions.{bank} of", 1)[1].split(f"{prefix}_overlay =", 1)[0]
    for encoding, expected in enumerate(permission_bits):
        body = cases.split(f"when '{encoding:04b}' =>", 1)[1].split("when '", 1)[0]
        pattern = rf"\({prefix}r,{prefix}w,{prefix}x,{prefix}gcs\)\s*=\s*\('([01])','([01])','([01])','([01])'\)"
        masks = [sum(int(bit) << i for i, bit in enumerate(m)) for m in re.findall(pattern, body)]
        if encoding == 9:
            assert 'if IsFeatureImplemented(FEAT_GCS)' in body
            assert masks[:2] == [expected, 0]
        else:
            assert masks[0] == expected

sysreg = "SysReg_xml_A_profile-2026-09"
with tarfile.open(args.sysreg) as tar:
    for register, fields in {
        "tcr2_el1": {"D128": (5, 5), "HAFT": (11, 11), "AIE": (4, 4), "PIE": (1, 1)},
        "hcrx_el2": {"TCR2En": (14, 14), "D128En": (17, 17)},
        "ttbr0_el1": {"SKL": (2, 1), "BADDR": (87, 80)},
        "ttbr1_el1": {"SKL": (2, 1), "BADDR": (87, 80)},
        "id_aa64mmfr0_el1": {"TGran16": (23, 20), "TGran64": (27, 24)},
        "id_aa64mmfr3_el1": {"D128": (35, 32)},
    }.items():
        root = ET.parse(tar.extractfile(f"{sysreg}/AArch64-{register}.xml")).getroot()
        observed = {(node.findtext("field_name"), node.findtext("field_msb"),
                     node.findtext("field_lsb")) for node in root.iter("field")}
        assert all((name, str(high), str(low)) in observed for name, (high, low) in fields.items())
        if register in ("ttbr0_el1", "ttbr1_el1"):
            field = next(node for node in root.iter("field") if node.findtext("field_name") == "SKL")
            assert "0b11 Skip 3 levels" in flat(field)

proof_count = 0


def prove(claim):
    global proof_count
    solver = Solver()
    solver.add(Not(claim))
    assert solver.check() == unsat, claim
    proof_count += 1


valid = Bool("valid")
level, skip = Int("level"), Int("skip")
geometry = And(level >= 0, level <= 3, skip >= 0, skip <= 3)
table, leaf, fault = range(3)


def kind(granule_bits, level, skip, valid):
    return If(Or(Not(valid), And(granule_bits != 12, skip == 3)), fault,
              If(level + skip == 3, leaf, If(level + skip < 3, table, fault)))


raw = BitVec("raw_descriptor_low", 64)
cleared = raw & ~2
prove((Extract(0, 0, raw) == 1) == (Extract(0, 0, cleared) == 1))
va, descriptor = BitVec("va", 64), BitVec("descriptor_low", 64)
pa_mask = (1 << 56) - 1
input_bits, initial_skip = Int("input_bits"), Int("initial_skip")
for granule_bits in (12, 14, 16):
    stride = granule_bits - 4
    decoded = kind(granule_bits, level, skip, valid)
    prove(Implies(And(geometry, decoded == table), And(level + skip + 1 > level, level + skip + 1 <= 3)))
    prove(Implies(And(geometry, decoded == leaf), skip == 3 - level))
    prove(Implies(And(geometry, level + skip > 3), decoded == fault))
    prove(kind(granule_bits, 0, 3, True) == (leaf if granule_bits == 12 else fault))

    start = 3 - (input_bits - 1 - granule_bits) / stride + initial_skip
    initial_index_bits = input_bits - (granule_bits + (3 - start) * stride)
    limit = And(input_bits >= max(16, granule_bits + 1), input_bits <= 55,
                initial_skip >= 0, initial_skip <= 3, start >= 0, start <= 3)
    prove(Implies(limit, And(initial_index_bits >= 1, initial_index_bits <= 55 - granule_bits)))
    prove(Implies(And(limit, initial_skip == 0), initial_index_bits <= stride))
    prove(Implies(And(limit, initial_skip == 3, start == 3),
                  initial_index_bits == input_bits - granule_bits))

    for lookup_level in range(4):
        offset_bits = granule_bits + stride * (3 - lookup_level)
        if lookup_level > 0 or granule_bits == 12:
            offset_mask = (1 << offset_bits) - 1
            pa = (descriptor & pa_mask & ~offset_mask) | (va & offset_mask)
            prove(Extract(55, 48, pa) == Extract(55, 48, descriptor))
            prove(pa & offset_mask == va & offset_mask)
            prove(Implies(va & 15 == 0, pa & 15 == 0))
        for table_skip in range(3 - lookup_level):
            index_bits = stride * (table_skip + 1)
            next_shift = granule_bits + stride * (3 - (lookup_level + table_skip + 1))
            table_mask = (1 << (index_bits + 4)) - 1
            index = Extract(next_shift + index_bits - 1, next_shift, va)
            offset = (va >> next_shift) & ((1 << index_bits) - 1)
            base = descriptor & pa_mask & ~table_mask
            physical = base | (offset << 4)
            prove(Extract(55, 48, base) == Extract(55, 48, descriptor))
            prove(physical & ~table_mask == base)
            prove(Extract(index_bits + 3, 4, physical) == index)
            prove(URem(physical, BitVecVal(16, 64)) == 0)
            prove(ULE(physical & table_mask, table_mask - 15))

user, pan, gcs, af, address_size, ndirty = (
    Bool(n) for n in ("el0", "pan", "gcs", "af", "address_size", "ndirty")
)
pir, pire0 = BitVec("pir", 64), BitVec("pire0", 64)
index = BitVec("pi_index", 4)
shift = ZeroExt(60, index) << 2
ppi = Extract(3, 0, LShR(pir, shift))
upi = Extract(3, 0, LShR(pire0, shift))
for entry in range(16):
    offset = entry * 4
    prove(Implies(index == entry, And(ppi == Extract(offset + 3, offset, pir),
                                      upi == Extract(offset + 3, offset, pire0))))


def decode(encoding, gcs):
    mask = BitVecVal(0, 4)
    for code, permissions in enumerate(permission_bits):
        implemented = gcs if code == 9 else True
        mask = If(And(encoding == code, implemented), BitVecVal(permissions, 4), mask)
    return mask


privileged, unprivileged = decode(ppi, gcs), decode(upi, gcs)
conflict = And(privileged & (execute | guarded_stack) != 0,
               unprivileged & (write | guarded_stack) != 0)
# Choose the architectural option in which a reserved UPI does not block
# privileged access via PAN. The earlier conflict check clears both banks.
effective = If(conflict, 0,
               If(user, unprivileged, If(And(pan, unprivileged != 0), 0, privileged)))
readable = effective & read != 0
writable = effective & write != 0
prove(Implies(conflict, And(Not(readable), Not(writable))))
prove(Implies(And(Not(user), pan, unprivileged != 0), Not(readable)))
prove(Implies(And(Not(user), unprivileged == 0), effective == privileged))
prove(Implies(And(user, Not(conflict)), effective == unprivileged))
prove(Implies(writable, readable))
prove(Implies(And(Not(user), ppi == 9, upi == 0), readable == gcs))

admitted, address_fault, af_fault, read_fault, write_fault, dirty_fault = range(6)
phase = If(address_size, address_fault, If(Not(af), af_fault,
           If(Not(readable), read_fault, If(Not(writable), write_fault,
              If(ndirty, dirty_fault, admitted)))))
iss = If(phase == address_fault, 0x03, If(phase == af_fault, 0x0B,
         If(phase == read_fault, 0x0F, If(phase == admitted, 0, 0x4F))))
iss2 = If(phase == dirty_fault, 1 << 5, 0)
prove((phase == admitted) == And(Not(address_size), af, readable, writable, Not(ndirty)))
prove(Implies(And(Not(address_size), Not(af)), And(iss == 0x0B, iss2 == 0)))
prove(Implies(And(Not(address_size), af, Not(readable)), And(iss == 0x0F, iss2 == 0)))
prove(Implies(And(Not(address_size), af, readable, Not(writable)), And(iss == 0x4F, iss2 == 0)))
prove(Implies(And(Not(address_size), af, readable, writable, ndirty), And(iss == 0x4F, iss2 == 32)))
prove((iss2 == 32) == And(Not(address_size), af, readable, writable, ndirty))

print(f"D128 RCW September ISA/SysReg XML and {proof_count} SMT obligations passed")
if args.native:
    output = subprocess.check_output([str(args.native.resolve())], text=True)
    assert output.strip() == "D128 RCW: 30 decoded cases passed", output
    print(output.strip())
if args.fvp_log:
    output = args.fvp_log.read_text(encoding="utf-8", errors="replace")
    assert "D128 RCW FVP passed: paired CAS and invalid SKL, AF, PIE, PAN aborts" in output
    print("Arm FVP 4 KiB translated paired RCW log matched")
