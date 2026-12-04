#!/usr/bin/env python3
"""Check compiled A64 LDTR/STTR permission, address and value semantics."""

import argparse
import csv
import pathlib
import tarfile
import xml.etree.ElementTree as ET
from itertools import product

import z3

from arm64_cpa import checked
from arm64_ordinary_address import numbers
from arm64_tlbi_contracts import archive_member


FORMS = (0x38400820, 0x78400820, 0xb8400820, 0xf8400820, 0x38800820,
         0x38c00820, 0x78800820, 0x78c00820, 0xb8800820, 0x38000820,
         0x78000820, 0xb8000820, 0xf8000820)
WORD, STORE_WORD = 0xf8400820, 0xf8000820
BLOCK = 0x200000
VALUE, SENTINEL, STORE = 0x8877665544332280, 0x9999, 0xfedcba9876543210
POINTER = 0x20fffffffffffff8


def read_arm(archive):
    with tarfile.open(archive) as files:
        for name in ("ldtr", "ldtrb", "ldtrh", "ldtrsb", "ldtrsh", "ldtrsw", "sttr", "sttrb", "sttrh"):
            page = ET.parse(archive_member(files, f"/{name}.xml"))
            parts = {section: "\n".join("".join(node.itertext()) for node in page.iter("pstext")
                                         if node.get("section") == section)
                     for section in ("Decode", "Postdecode", "Execute")}
            assert "SignExtend{}(imm9)" in parts["Decode"]
            assert "tagchecked : boolean = n != 31" in parts["Postdecode"]
            code = parts["Execute"]
            assert code.index("AArch64_IsUnprivAccessPriv()") < code.index("CreateAccDescGPR(")
            assert code.index("CheckSPAlignment()") < code.index("AddressAdd(") < code.index("Mem{")
            assert "SP{64}() =" not in code
        shared = ET.parse(archive_member(files, "/shared_pseudocode.xml"))
    functions = {node.get("name", "").split("/")[-1]: "".join(node.itertext()) for node in shared.iter("ps")}
    access = functions["AArch64_IsUnprivAccessPriv"]
    assert "EffectiveHCR_EL2_NVx()[1:0] == '11'" in access
    assert "when EL2 => privileged = !ELIsInHost(EL0)" in access
    assert "privileged = PSTATE.EL != EL0" in access and "IsFeatureImplemented(FEAT_UAO)" in access
    assert "if !privileged then EL0 else PSTATE.EL" in functions["CreateAccDescGPR"]
    assert "PointerAddCheckAtEL(accdesc.el" in functions["AddressAdd"]
    assert "if el == EL0 then SCTLR2_EL1().CPTA0 else SCTLR2_EL1().CPTA" in functions["EffectiveCPTA"]
    assert "if el == EL0 then SCTLR2_EL2().CPTA0 else SCTLR2_EL2().CPTA" in functions["EffectiveCPTA"]
    assert "TranslationRegime(PSTATE.EL)" in functions["AlignmentEnforced"]
    assert "PSTATE.EL == EL0" in functions["BigEndian"] and "SCTLR_ELx().EE" in functions["BigEndian"]
    permissions = functions["AArch64_S1DirectBasePermissions"]
    assert "permissions.dbm == '1' && walkparams.hd == '1'" in permissions
    assert "case permissions.ap_table of" in permissions
    assert "PSTATE.PAN AND (ur OR uw OR (walkparams.epan AND ux))" in permissions
    assert "walkparams.nv1 == '1'" in permissions


def access_el(el, state):
    if el == 0 or el == 1 and not (state & 3) or el == 2 and state & 4 and not state & 1:
        return 0
    return el


def permissions(el, ap, table, flags):
    if flags & 2:
        ap &= 1
    pr, pw, ur, uw = ((1, 1, 0, 0), (1, 1, 1, 1), (1, 0, 0, 0), (1, 0, 1, 0))[ap]
    if table & 1 or not flags & 1:
        ur = uw = 0
    if table & 2:
        pw = uw = 0
    if flags & 1 and flags & 4 and (ur or uw or flags & 8):
        pr = pw = 0
    return (pr, pw) if el else (ur, uw)


def expected_lift(mode, ap, word, base, big):
    sp = word >> 5 & 31 == 31
    delta = (word >> 12 & 511) - (512 if word & (1 << 20) else 0)
    opc = word >> 22 & 3
    load = opc != 0
    initial = SENTINEL if load else STORE
    width = 8 << (word >> 30)
    el = 1 if mode in (1, 3, 4, 9) else 2 if mode in (5, 7) else 0
    logical = base + delta
    tagchecked = int(not sp)
    if sp:
        return el, "aarch64.sp.alignment", 0, initial, VALUE, 0, tagchecked
    if mode in (8, 9):
        enabled = (ap & 2 != 0) if el == 0 else (ap & 1 != 0)
        logical = checked(logical, base, int(enabled))
        return el, "probe.translation", logical, initial, VALUE, 0, tagchecked
    if mode == 11:
        return el, "aarch64.unprivileged.alignment", logical, initial, VALUE, 0, tagchecked
    if mode < 8 or mode == 12:
        flags = int(mode != 5) | (4 if mode in (2, 3) else 0)
        granted = permissions(el, ap, 0, flags)[int(not load)]
        if not granted:
            return el, "aarch64.unprivileged.permission", logical, initial, VALUE, 0, tagchecked
    order = "big" if big else "little"
    original = VALUE.to_bytes(8, "little")
    size = width // 8
    zero_register = word & 31 == 31
    if load:
        value = int.from_bytes(original[:size], order, signed=opc >= 2)
        regsize = 32 if opc == 3 or (opc == 1 and width < 64) else 64
        return el, "-", logical, initial if zero_register else value % (1 << regsize), VALUE, 1, tagchecked
    inserted = (0 if zero_register else STORE % (1 << width)).to_bytes(size, order)
    return el, "-", logical, STORE, int.from_bytes(inserted + original[size:], "little"), 1, tagchecked


def compiled_result(log):
    plans, lifts = {}, {}
    for kind, *row in csv.reader(log):
        if kind == "plan":
            el, state, ap, table, flags, access, read, write = map(int, row)
            key = el, state, ap, table, flags
            assert key not in plans
            assert access == access_el(el, state) and (read, write) == permissions(access, ap, table, flags), row
            plans[key] = access, read, write
        else:
            assert kind == "lift"
            mode, ap, word, base, access, fault, logical, reg, memory, ran, tagcheck, big = row
            key = int(mode), int(ap), int(word, 16), int(base, 16), int(big)
            result = int(access), fault, int(logical, 16), int(reg, 16), int(memory, 16), int(ran), int(tagcheck)
            assert key not in lifts and result == expected_lift(*key), (key, result, expected_lift(*key))
            lifts[key] = result
    assert set(plans) == set(product(range(4), range(8), range(4), range(4), range(16)))
    assert len(lifts) == 8 * 5 * 2 + 2 * 4 * 2 + 13 * 512 * 2 + 2 + 4
    return plans, lifts


def verify(plans, lifts):
    el, actual = z3.Ints("el actual_access_el")
    uao, nested, host = z3.Bools("uao nested host")
    solver = z3.Solver()
    solver.add(z3.Or([
        z3.And(el == mode, uao == bool(state & 1), nested == bool(state & 2),
               host == bool(state & 4), actual == plans[mode, state, 0, 0, 0][0])
        for mode, state in product(range(4), range(8))
    ]))
    invalid = (
        z3.And(el == 0, actual != 0), z3.And(el == 3, actual != 3),
        z3.And(el == 1, nested, actual != 1), z3.And(el != 0, uao, actual != el),
        z3.And(el == 1, z3.Not(uao), z3.Not(nested), actual != 0),
        z3.And(el == 2, actual != z3.If(z3.And(host, z3.Not(uao)), 0, 2)),
    )
    for bad in invalid:
        assert solver.check(bad) == z3.unsat

    # Compare sampled permission bits for the complete direct descriptor domain.
    pw, pr, user, pan, epan, user_allowed = z3.Bools("pw pr user pan epan user_allowed")
    flags, ap, table = z3.Ints("permissions_flags leaf_ap table_ap")
    privilege = z3.Solver()
    privilege.add(z3.Or([
        z3.And(flags == controls, ap == leaf, table == hierarchy,
               user == bool(controls & 1), pan == bool(controls & 4), epan == bool(controls & 8),
               pr == bool(plans[3, 0, leaf, hierarchy, controls][1]),
               pw == bool(plans[3, 0, leaf, hierarchy, controls][2]),
               user_allowed == bool(plans[0, 0, leaf, hierarchy, controls][1]))
        for leaf, hierarchy, controls in product(range(4), range(4), range(16))
    ]))
    bad_permissions = (z3.And(pw, z3.Not(pr)), z3.And(user, pan, epan, pr),
                       z3.And(user, pan, user_allowed, pr), z3.And(z3.Not(user), z3.Not(pr)))
    for bad in bad_permissions:
        assert privilege.check(bad) == z3.unsat

    # Bind the complete observed imm9 table to unsigned decoding followed by
    # subtraction of 512 when the sign bit is set. Prove that arithmetic is
    # equivalent to the architectural sign extension for every imm9.
    offsets = {ap: result[2] for (mode, ap, word, _, big), result in lifts.items()
               if mode == 10 and (word & ~(511 << 12)) == WORD and not big}
    assert {offset % 512: address for offset, address in offsets.items()} == {
        raw: 0x8000 + raw - (512 if raw & 256 else 0) for raw in range(512)
    }
    imm = z3.BitVec("imm9", 9)
    raw = z3.ZeroExt(55, imm)
    signed = z3.If(z3.Extract(8, 8, imm) == 1, raw - 512, raw)
    assert z3.Solver().check(signed != z3.SignExt(55, imm)) == z3.unsat

    # Bind both the actual fault and memory witness for every policy/CPA case.
    fault, ran, modified = z3.Bools("fault ran modified")
    memory = z3.Solver()
    memory.add(z3.Or([
        z3.And(fault == (row[1] != "-"), ran == bool(row[5]), modified == (row[4] != VALUE))
        for (mode, *_), row in lifts.items() if mode != 10
    ]))
    assert memory.check(fault, ran) == z3.unsat
    assert memory.check(fault, modified) == z3.unsat
    return len(invalid) + len(bad_permissions) + 3


def check_native(path, lifts, fvp):
    uao, vhe, pan, nv, *observations = numbers(path.read_text(errors="replace"))
    keys = set()
    skipped_sp = 0
    assert len(observations) % 7 == 0
    for i in range(0, len(observations), 7):
        mode, ap, esr, far, reg, st_esr, st_far = observations[i:i + 7]
        assert (mode, ap) not in keys
        keys.add((mode, ap))
        sp = mode < 8 and ap == 4
        delta = 8 if mode >= 8 else -1 if sp else -8
        base = POINTER if mode >= 8 else 2 * BLOCK + 1 if sp else (ap + 1) * BLOCK + 8
        bits = (delta & 511) << 12
        mask, rn = (31 << 5, 31 << 5) if sp else (0, 0)
        load, store = (lifts[mode, ap, (word & ~mask) | rn | bits, base, 0] for word in (WORD, STORE_WORD))
        if sp and not fvp:
            # QEMU does not apply the original-SP alignment check. The aligned
            # effective address then takes the ordinary permission path.
            skipped_sp += 1
            access = lifts[mode, 1, WORD | ((-8) & 511) << 12, 2 * BLOCK + 8, 0]
            s_access = lifts[mode, 1, STORE_WORD | ((-8) & 511) << 12, 2 * BLOCK + 8, 0]
            load, store = access, s_access
        assert reg == load[3], (path, mode, ap, hex(reg), load)
        for result, syndrome, address, write in ((load, esr, far, False), (store, st_esr, st_far, True)):
            if result[1] == "-":
                assert (syndrome, address) == (0, 0), (path, mode, ap, result)
            elif result[1] == "aarch64.sp.alignment":
                assert syndrome == 0x9a000000, (path, mode, ap, result)
            else:
                kind = 4 if result[1] == "probe.translation" else 0xe
                assert (syndrome, address) == (0x96000000 | int(write) << 6 | kind, result[2]), (path, mode, ap, result)
    ordinary = {0, 5} | ({1} if uao else set()) | ({2} if pan else set())
    ordinary |= ({3} if pan and uao else set()) | ({6} if vhe else set()) | ({7} if vhe and uao else set())
    expected = set(product(ordinary, range(5)))
    if "-nv-" in path.name and nv:
        expected.add((4, 0))
    if "-cpa-" in path.name:
        expected.update(product((8, 9) if uao else (8,), range(4)))
    assert keys == expected
    print(f"{path.name} matched {len(keys) - skipped_sp} cases and identified {skipped_sp} SP alignment differences")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("isa_xml")
    parser.add_argument("compiled", type=argparse.FileType("r", encoding="utf-8-sig"))
    parser.add_argument("--qemu", type=pathlib.Path, action="append", default=[])
    parser.add_argument("--fvp", type=pathlib.Path, action="append", default=[])
    args = parser.parse_args()
    read_arm(args.isa_xml)
    plans, lifts = compiled_result(args.compiled)
    print(f"Checked nine Arm instruction pages, {len(plans)} permission cases and {len(lifts)} compiled executions")
    print(f"Z3 discharged {verify(plans, lifts)} bounded permission, address and fault obligations")
    for path in args.qemu:
        check_native(path, lifts, False)
    for path in args.fvp:
        check_native(path, lifts, True)


if __name__ == "__main__":
    main()
