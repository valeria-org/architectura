#!/usr/bin/env python3
"""Check Arm's FP trap gating, exact underflow, and syndrome rules."""

import argparse
from pathlib import Path
import re
import subprocess
import tarfile
from xml.etree import ElementTree as ET

from z3 import And, BitVec, BitVecVal, Bool, Extract, If, Implies, Not, Or, Solver, unsat


ISA = "ISA_A64_xml_A_profile-2026-09"
SYSREG = "SysReg_xml_A_profile-2026-09"
POSITIONS = {"IOE": 8, "DZE": 9, "OFE": 10, "UFE": 11, "IXE": 12, "IDE": 15}


def load(archive, path):
    with archive.extractfile(path) as file:
        return ET.parse(file).getroot()


def normalized(node):
    return " ".join("".join(node.itertext()).split())


def verify_arm(isa_path, sysreg_path):
    with tarfile.open(isa_path) as archive:
        shared = load(archive, f"{ISA}/shared_pseudocode.xml")
        library = {
            node.get("name", "").split("/")[-1]: normalized(node)
            for node in shared.findall(".//ps")
            if node.get("name", "").split("/")[-1] in ("FPProcessException", "FPRoundBase", "AArch64_FPTrappedException")
        }
        process = library["FPProcessException"]
        assert "let enable : integer = cumul + 8;" in process
        assert re.search(r"if \(fpcr\[enable\] == '1' && \(!IsFeatureImplemented\(FEAT_SME\) \|\| PSTATE\.SM == '0' \|\| IsFullA64Enabled\(\)\)\)", process)
        assert "FPSR()[cumul] = '1';" in process
        assert "IMPLEMENTATION DEFINED" in process and "Accumulate floating-point exceptions before trapping" in process
        rounding = library["FPRoundBase"]
        assert "fpcr.UFE == '1' && (!InStreamingMode() || IsFullA64Enabled())" in rounding
        assert "error != 0.0 || trapped_UF" in rounding
        trapped = library["AArch64_FPTrappedException"]
        assert "except.syndrome.iss[23] = '1'" in trapped
        assert "accumulated_exceptions[7,4:0]" in trapped and "ThisInstrAddr{}()" in trapped
        assert "except.syndrome.iss[10:8] = ARBITRARY : bits(3)" in trapped
        assert "except.syndrome.iss[7,4:0] = ARBITRARY : bits(6)" in trapped
        assert "PSTATE.EL == EL0 && EL2Enabled() && HCR_EL2().TGE == '1'" in trapped
        assert "AArch64_TakeException(EL2, except, preferred_exception_return, vect_offset)" in trapped
        for mnemonic, word in (("fdiv_float", 0x1e221820), ("fmul_float", 0x1e220820), ("ucvtf_float_fix", 0x1ec3a020)):
            instruction = load(archive, f"{ISA}/{mnemonic}.xml")
            assert "AArch64_CheckFPEnabled()" in normalized(instruction.find(".//pstext[@section='Execute']"))
            diagram = instruction.find(".//regdiagram")
            for box in diagram.findall("box"):
                width = int(box.get("width", "1"))
                shift = int(box.get("hibit")) + 1 - width
                pattern = "".join((cell.text or "x").strip() * int(cell.get("colspan", "1")) for cell in box.findall("c"))
                if len(pattern) == width:
                    bits = f"{(word >> shift) & ((1 << width) - 1):0{width}b}"
                    assert all(required not in "01" or required == actual for required, actual in zip(pattern, bits))

    with tarfile.open(sysreg_path) as archive:
        fpcr = load(archive, f"{SYSREG}/AArch64-fpcr.xml")
        for name, position in POSITIONS.items():
            field = next(field for field in fpcr.findall(".//field") if field.findtext("field_name") == name)
            assert field.findtext("field_msb") == field.findtext("field_lsb") == str(position)
            assert "FEAT_TRAPFPE" in normalized(field)
        esr = load(archive, f"{SYSREG}/AArch64-esr_el1.xml")
        for name, high, low in (("TFV", 23, 23), ("VECITR", 10, 8), ("IDF", 7, 7), ("IOF", 0, 0)):
            field = next(field for field in esr.findall(".//field") if field.findtext("field_name") == name)
            assert field.findtext("field_msb") == str(high) and field.findtext("field_lsb") == str(low)
    print("Arm September 2026 ISA and SysReg XML checked all six streaming FP trap enables")


def verify_model():
    raw = BitVec("architectural_FPCR", 32)
    old_fpsr = BitVec("old_FPSR", 32)
    sme, live_sm, fa64, trapped_feature, raised = [
        Bool(name) for name in ("sme", "live_sm", "fa64", "feat_trapfpe", "raised")
    ]
    suppressed = And(sme, live_sm, Not(fa64))
    mask = sum(1 << position for position in POSITIONS.values())
    effective = If(suppressed, raw & ~mask, raw)
    claims = [effective & ~mask == raw & ~mask]
    for position in POSITIONS.values():
        raw_enabled = Extract(position, position, raw) == 1
        enabled = Extract(position, position, effective) == 1
        trap = And(raised, trapped_feature, enabled)
        cumulative = BitVecVal(1 << (position - 8), 32)
        fpsr = If(And(raised, Not(trap)), old_fpsr | cumulative, old_fpsr)
        claims += [
            Implies(suppressed, Not(enabled)),
            Implies(Not(suppressed), enabled == raw_enabled),
            Implies(And(suppressed, raised), And(Not(trap), (fpsr & cumulative) == cumulative)),
            Implies(And(Not(suppressed), raised, raw_enabled, trapped_feature), trap),
            Implies(Not(trapped_feature), Not(trap)),
            fpsr & ~cumulative == old_fpsr & ~cumulative,
        ]
    tiny, inexact = Bool("tiny"), Bool("inexact")
    underflow_enabled = Extract(POSITIONS['UFE'], POSITIONS['UFE'], effective) == 1
    underflow = And(tiny, Or(inexact, And(trapped_feature, underflow_enabled)))
    claims += [
        Implies(And(suppressed, tiny, Not(inexact)), Not(underflow)),
        Implies(And(suppressed, tiny, inexact), underflow),
        Implies(And(Not(suppressed), trapped_feature, tiny, Extract(11, 11, raw) == 1), underflow),
    ]
    source = BitVec("source_el", 2)
    el2, tge, valid = Bool("el2_enabled"), Bool("tge"), Bool("trapped_fault_valid")
    target = If(source == 0, If(And(el2, tge), BitVecVal(2, 2), BitVecVal(1, 2)), source)
    causes, arbitrary = BitVec("trap_causes", 32), BitVec("unknown_causes", 32)
    vecitr = BitVec("vecitr", 32)
    syndrome = 0xb2000000 | ((vecitr & 7) << 8) | If(
        valid, 0x800000 | (causes & 0x9f), arbitrary & 0x9f,
    )
    claims += [
        Implies(And(source == 0, el2, tge), target == 2),
        Implies(And(source == 0, Not(And(el2, tge))), target == 1),
        Implies(source != 0, target == source),
        Extract(31, 26, syndrome) == 0x2c,
        Extract(25, 25, syndrome) == 1,
        Extract(23, 23, syndrome) == If(valid, BitVecVal(1, 1), BitVecVal(0, 1)),
        Extract(10, 8, syndrome) == Extract(2, 0, vecitr),
        Implies(valid, syndrome & 0x9f == causes & 0x9f),
        Implies(Not(valid), syndrome & 0x9f == arbitrary & 0x9f),
        syndrome & ~0xfe80079f == 0,
    ]
    for claim in claims:
        solver = Solver()
        solver.add(Not(claim))
        assert solver.check() == unsat, claim
    print(f"{len(claims)} SMT obligations about trap gating, exact underflow and exception delivery")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("isa", type=Path)
    parser.add_argument("sysreg", type=Path)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--emulator-log", type=Path)
    parser.add_argument("--require-traps", action="store_true")
    args = parser.parse_args()
    verify_arm(args.isa, args.sysreg)
    verify_model()
    if args.native:
        output = subprocess.check_output([args.native.resolve()], text=True)
        assert "Streaming FP matched all six trap gates and both exact-underflow paths" in output
        assert "FP trap cause and EL1/EL2 entry matched 16 decoded cases" in output
        print(output, end="")
    if args.emulator_log:
        output = args.emulator_log.read_text(encoding="utf-8", errors="replace")
        if "Streaming FP cumulative flags and all six nonstreaming FP traps matched" in output:
            print("Emulator verified streaming FPSR and all six nonstreaming traps")
        else:
            assert not args.require_traps and "Streaming FP cumulative flags matched, emulator trap enables read as zero or partial" in output
            print("Emulator verified streaming FPSR, with reduced trap-enable support")


if __name__ == "__main__":
    main()
