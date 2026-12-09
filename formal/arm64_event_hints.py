#!/usr/bin/env python3
"""Verify A64 hint forms, event-latch ordering and observed WFx syndromes."""

import argparse
from pathlib import Path
import re
import subprocess
import tarfile
import xml.etree.ElementTree as ET

import z3

from arm64_tlbi_contracts import archive_member


OPERATIONS = {
    "wfe": "Hint_WFE();",
    "wfi": "Hint_WFI();",
    "sev": "SendEvent();",
    "sevl": "SendEventLocal();",
    "yield": "Hint_Yield();",
}
for mnemonic in ("wfet", "wfit"):
    OPERATIONS[mnemonic] = (
        "let localtimeout : integer = UInt(X{64}(d)); "
        "if Halted() && ConstrainUnpredictableBool(Unpredictable_WFxTDEBUG) "
        f"then ExecuteAsNOP(); end; Hint_{mnemonic.upper()}(localtimeout);")


def verify_arm(archive):
    with tarfile.open(archive) as source:
        for mnemonic, operation in OPERATIONS.items():
            page = ET.parse(archive_member(source, f"/{mnemonic}.xml"))
            execute = next(section for section in page.iter("pstext")
                           if section.get("section") == "Execute")
            assert " ".join("".join(execute.itertext()).split()) == operation
            if mnemonic in ("wfet", "wfit"):
                assert page.find(".//arch_variant").get("feature") == "FEAT_WFxT"
                decode = next(section for section in page.iter("pstext")
                              if section.get("section") == "Decode")
                assert "EndOfDecode(Decode_UNDEF)" in "".join(decode.itertext())
        shared = ET.parse(archive_member(source, "/shared_pseudocode.xml"))
        functions = {
            entry.get("name", "").rsplit("/", 1)[-1]: " ".join(
                "".join(entry.find("pstext").itertext()).split())
            for entry in shared.iter("ps") if entry.find("pstext") is not None
        }
    wfe = functions["Hint_WFE"]
    assert wfe.index("ClearEventRegister(); return;") < wfe.index("AArch64_CheckForWFxTrap(")
    wfi = functions["Hint_WFI"]
    assert wfi.index("if AArch64_InterruptPending()") < wfi.index("AArch64_CheckForWFxTrap(")
    assert "ClearEventRegister" not in wfi
    assert "all PEs in a multiprocessor system" in functions["SendEvent"]
    assert "SendEventLocal();" in functions["SendEvent"]
    assert "EventRegister = '1';" in functions["SendEventLocal"]
    assert "IMPLEMENTATION DEFINED" in functions["WaitForEvent"]
    assert "impdef func Hint_Yield() begin return; end;" in functions["Hint_Yield"]
    trap = functions["AArch64_WFxTrap"]
    assert "preferred_exception_return : bits(64) = ThisInstrAddr{}();" in trap
    assert "when WFxType_WFI => except.syndrome.iss[1:0] = '00';" in trap
    assert "when WFxType_WFE => except.syndrome.iss[1:0] = '01';" in trap
    assert "else syndrome[4] = '1'; syndrome[3:0] = '1110';" in functions["ConditionSyndrome"]
    for mnemonic, fast_path, ti in (
        ("WFET", "ClearEventRegister(); return;", "11"),
        ("WFIT", "AArch64_InterruptPending()", "10"),
    ):
        instruction = functions[f"Hint_{mnemonic}"]
        assert instruction.index(fast_path) < instruction.index("LocalTimeoutEvent(")
        assert instruction.index("LocalTimeoutEvent(") < instruction.index("AArch64_CheckForWFxTrap(")
        assert (f"when WFxType_{mnemonic} => except.syndrome.iss[1:0] = '{ti}'; "
                "except.syndrome.iss[2] = '1'; // Register field is valid "
                "except.syndrome.iss[9:5] = ThisInstr()[4:0];") in trap
    assert "let cntvct : bits(64) = VirtualCounterTimer();" in functions["LocalTimeoutEvent"]
    assert "if UInt(cntvct) >= localtimeout then return TRUE;" in functions["LocalTimeoutEvent"]
    assert "PhysicalCountInt() - CNTVOFF_EL2()" in functions["VirtualCounterTimer"]


def prove_event_order():
    event, interrupt, trap, wake, retention = z3.Bools("event interrupt trap wake retention")
    instruction = z3.Int("hint")
    wfe, wfi, sev, sevl, yld = [instruction == value for value in range(5)]
    consult = z3.Or(z3.And(wfe, z3.Not(event)), z3.And(wfi, z3.Not(interrupt)))
    fault = z3.And(consult, trap)
    after = z3.If(z3.Or(sev, sevl), True,
                  z3.If(wfe, z3.And(z3.Not(event), wake, retention, z3.Not(fault)), event))
    sent = z3.substitute(after, (instruction, z3.IntVal(3)))
    sent_twice = z3.substitute(sent, (event, sent))
    first_wait = z3.substitute(after, (instruction, z3.IntVal(0)), (event, sent_twice))
    first_consult = z3.substitute(consult, (instruction, z3.IntVal(0)), (event, sent_twice))
    next_consult = z3.substitute(consult, (instruction, z3.IntVal(0)), (event, first_wait))
    cases = (
        [wfe, event, z3.Or(consult, fault, after)],
        [wfi, interrupt, z3.Or(consult, fault)],
        [wfi, after != event],
        [sev, z3.Not(after)],
        [sevl, z3.Not(after)],
        [yld, z3.Or(consult, fault, after != event)],
        [wfe, z3.Not(event), wake, z3.Not(trap), after != retention],
        [wfe, fault, after],
        [first_consult],
        [z3.Not(next_consult)],
    )
    for violation in cases:
        solver = z3.Solver()
        solver.add(*violation)
        assert solver.check() == z3.unsat
    return len(cases)


def prove_timed_order():
    wfet, event, interrupt, trap, wake, retention, debug_nop = z3.Bools(
        "wfet event interrupt trap wake retention debug_nop")
    counter, source = z3.BitVecs("virtual_counter timeout_source", 64)
    register = z3.BitVec("timeout_register", 5)
    deadline = z3.If(register == 31, z3.BitVecVal(0, 64), source)
    sample = z3.And(z3.Not(debug_nop), z3.Not(z3.If(wfet, event, interrupt)))
    consult = z3.And(sample, z3.ULT(counter, deadline))
    fault = z3.And(consult, trap)
    after = z3.If(z3.And(wfet, z3.Not(debug_nop)),
                  z3.And(consult, z3.Not(trap), wake, retention), event)
    esr = (z3.BitVecVal(0x07e00006, 32) | (z3.ZeroExt(27, register) << 5)
           | z3.If(wfet, z3.BitVecVal(1, 32), z3.BitVecVal(0, 32)))
    hi = 1 << 63
    cases = (
        [wfet, event, z3.Not(debug_nop), z3.Or(sample, consult, fault, after)],
        [debug_nop, z3.Or(sample, consult, fault, after != event)],
        [z3.Not(wfet), interrupt, z3.Or(sample, consult, fault)],
        [wfet, interrupt, z3.Not(event), z3.Not(debug_nop),
         z3.ULT(counter, deadline), z3.Not(consult)],
        [z3.Not(wfet), after != event],
        [sample, deadline == counter, consult],
        [sample, z3.UGT(counter, deadline), consult],
        [sample, z3.ULT(counter, deadline), trap, z3.Not(fault)],
        [z3.Not(trap), fault],
        [register == 31, consult],
        [sample, deadline == hi, counter == hi - 1, z3.Not(consult)],
        [sample, deadline == hi - 1, counter == hi, consult],
        [wfet, consult, z3.Not(trap), wake, after != retention],
        [fault, z3.Extract(9, 5, esr) != register],
        [fault, z3.Extract(2, 0, esr) != z3.If(wfet, z3.BitVecVal(7, 3), z3.BitVecVal(6, 3))],
        [fault, esr & 0xfffffc18 != 0x07e00000],
    )
    for violation in cases:
        solver = z3.Solver()
        solver.add(*violation)
        assert solver.check() == z3.unsat
    return len(cases)


def words(text):
    return tuple(int(row, 16) for row in text.splitlines()
                 if re.fullmatch(r"[a-f0-9]{16}", row.strip()))


def verify_chkfeat(archive, probe, native):
    with tarfile.open(archive) as source:
        page = ET.parse(archive_member(source, "/chkfeat.xml"))
        pseudocode = [" ".join("".join(section.itertext()).split())
                      for section in page.iter("pstext")]
        assert any("!IsFeatureImplemented(FEAT_CHK)" in section
                   and "EndOfDecode(Decode_NOP)" in section for section in pseudocode)
        assert "X{64}(16) = AArch64_ChkFeat(X{64}(16));" in pseudocode
        shared = ET.parse(archive_member(source, "/shared_pseudocode.xml"))
        helper = next(entry for entry in shared.iter("ps")
                      if entry.get("name", "").endswith("/AArch64_ChkFeat"))
        body = " ".join("".join(helper.itertext()).split())
        assert "feat_en[0] = if IsFeatureImplemented(FEAT_GCS) && GCSEnabled(PSTATE.EL)" in body
        assert "return feat_select AND NOT(feat_en);" in body

    original = z3.BitVec("chkfeat_selector", 64)
    implemented, gcs = z3.Bools("feat_chk effective_gcs")
    feature_mask = z3.If(gcs, z3.BitVecVal(1, 64), z3.BitVecVal(0, 64))
    expected = z3.If(implemented, original & ~feature_mask, original)
    selected_bit = z3.If(z3.And(implemented, gcs), z3.BitVecVal(0, 1),
                         z3.Extract(0, 0, original))
    solver = z3.Solver()
    solver.add(z3.Concat(z3.Extract(63, 1, original), selected_bit) != expected)
    assert solver.check() == z3.unsat

    unsigned_max = (1 << 64) - 1
    inputs = 0, 1, 0x8000000000000003, unsigned_max
    output = subprocess.run([probe, "--chkfeat"], capture_output=True, text=True, check=True)
    compiled = words(output.stdout)
    assert compiled == inputs * 3 + tuple(value & ~1 for value in inputs)
    for path in native:
        gcs_level, disabled, enabled = words(path.read_text())
        assert disabled == unsigned_max, path
        if gcs_level == 0:
            assert enabled == unsigned_max, path
        else:
            assert enabled in (unsigned_max, unsigned_max - 1), path
        print(f"{path.name}: GCS level {gcs_level}, active selector {enabled:016x}")
    print(f"Arm CHKFEAT pseudocode, {len(compiled)} compiled cases, one 64-bit SMT obligation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("probe")
    parser.add_argument("--qemu", type=Path)
    parser.add_argument("--qemu-timed", type=Path)
    parser.add_argument("--chkfeat-only", action="store_true")
    parser.add_argument("--qemu-chkfeat", type=Path, action="append", default=[])
    options = parser.parse_args()
    if options.chkfeat_only:
        verify_chkfeat(options.archive, options.probe, options.qemu_chkfeat)
        raise SystemExit(0)
    verify_arm(options.archive)
    count = prove_event_order() + prove_timed_order()
    compiled = words(subprocess.run([options.probe], capture_output=True, text=True, check=True).stdout)
    wfe, wfi = 0x07e00001, 0x07e00000
    assert compiled == (0, wfe, 0, wfe, 0, wfe, wfi, 0, wfe, 0, wfi), compiled
    if options.qemu:
        assert words(options.qemu.read_text()) == compiled
    timed = words(subprocess.run([options.probe, "--timed"],
                                  capture_output=True, text=True, check=True).stdout)
    assert timed == (0, 0x07e000e7, 0, 0x07e00146, 0, 0, 0, 0x07e00146, 0,
                     0x07e00107, 0x07e00126, 0, 0), timed
    if options.qemu_timed:
        assert words(options.qemu_timed.read_text()) == timed
    comparisons = (len(compiled) if options.qemu else 0) + (len(timed) if options.qemu_timed else 0)
    print(f"{len(OPERATIONS)} Arm instruction pages, {count} SMT obligations and "
          f"{comparisons} QEMU syndrome comparisons")
