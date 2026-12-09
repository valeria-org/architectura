#!/usr/bin/env python3
"""Verify scalar A64 PAuth fields against Arm XML, SMT, and QEMU QARMA."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile
import xml.etree.ElementTree as ET

from z3 import And, BitVec, BitVecVal, Bool, Extract, If, Implies, Not, Or, Solver, unsat


ROOT = "ISA_A64_xml_A_profile-2026-09"
FIXTURE = Path(__file__).resolve().parents[1] / "architectura/tests/reference/fixtures/arm64_pauth_context_qemu_probe.S"


def verify_arm(path):
    with tarfile.open(path) as archive:
        def page(name):
            with archive.extractfile(f"{ROOT}/{name}.xml") as file:
                return ET.parse(file)

        helpers = {
            entry.get("name").rsplit("/", 1)[-1]: " ".join(
                "".join(entry.find("pstext").itertext()).split()
            )
            for entry in page("shared_pseudocode").findall(".//ps")
        }
        fragments = {
            "EffectiveTBI": ("address[55]", "TBI1", "TBID1", "!IsInstr"),
            "EffectiveMTX": ("if is_instr then", "address[55]", "MTX1", "MTX0"),
            "CalculateBottomPACBit": ("TranslationRegime(PSTATE.EL)", "AArch64_PACEffectiveTxSZ"),
            "AArch64_PACEffectiveTxSZ": ("Unpredictable_RESTnSZ", "s1mintxsz", "s1maxtxsz"),
            "InsertPAC": ("PtrHasUpperAndLowerAddRanges()", "FEAT_CONSTPACFIELD",
                          "PAC[top_bit-1] = NOT(PAC[top_bit-1])",
                          "bit55 = ptr[55] XOR PAC[55]", "ptr[63:60] XOR PAC[63:60]"),
            "Authenticate": ("CalculateBottomPACBit(ptr[55])", "key_number::NOT(key_number)",
                             "FEAT_FPACCOMBINE", "FEAT_FPAC) && !is_combined",
                             "AArch64_PACFailException(error_code)"),
            "Strip": ("CalculateBottomPACBit(A[55])", "EffectiveMTX", "extfield[55:bottom_PAC_bit]"),
            "AArch64_PACFailException": ("HCR_EL2().TGE", "preferred_exception_return",
                                        "except.syndrome.iss[1:0] = syndrome"),
            "TrapPACUse": ("ExceptionSyndrome(Exception_PACTrap)", "AArch64_TakeException(target_el"),
            "ComputePAC2QARMA": ("modifier2[36:5]::modifier1[35:4]",),
            "IsAPIAKeyEnabled": ("Enable XOR enia2", "if Enable == '0' then",
                                "EL3SDDUndefPriority()", "TrapPACUse(EL2)", "TrapPACUse(EL3)"),
        }
        for name, tokens in fragments.items():
            for token in tokens:
                assert token in helpers[name], (name, token)

        words = {
            "pacia": (0xdac10128, 0xd503211f, 0xd503233f),
            "pacib": (0xdac10528,),
            "pacda": (0xdac10928,),
            "pacdb": (0xdac10d28,),
            "autia": (0xdac11128,),
            "autdb": (0xdac11d28,),
            "xpac": (0xdac143e8, 0xdac147e8),
            "pacga": (0x9ac93108,),
            "pacia171615": (0xdac18bfe,),
            "autia171615": (0xdac1bbfe,),
            "pacm": (0xd50324ff,),
            "ldra": (0xf8200420, 0xf8a00c20),
            "bra": (0xd71f0801,),
            "blra": (0xd73f0801,),
            "reta": (0xd65f0bff,),
            "ereta": (0xd69f0bff,),
            "retasppc_imm": (0x5500007f, 0x5520007f),
            "retasppcr_reg": (0xd65f0be9, 0xd65f0fe9),
        }

        def matches(word, diagram):
            for box in diagram.findall("box"):
                width = int(box.get("width", "1"))
                low = int(box.get("hibit")) + 1 - width
                cells = box.findall("c")
                excluded = (cells[0].text or "").strip() if cells else ""
                if excluded.startswith("!="):
                    if (word >> low) & ((1 << width) - 1) == int(excluded[2:], 2):
                        return False
                    continue
                field = "".join(
                    (cell.text or "x").strip() * int(cell.get("colspan", "1"))
                    for cell in cells
                )
                if len(field) == width and any(
                    bit in "01" and int(bit) != (word >> (low + width - 1 - index)) & 1
                    for index, bit in enumerate(field)
                ):
                    return False
            return True

        for name, samples in words.items():
            diagrams = page(name).findall(".//regdiagram")
            for word in samples:
                assert any(matches(word, diagram) for diagram in diagrams), (name, hex(word))
    print(f"Arm September 2026 XML checked {sum(map(len, words.values()))} words and {len(fragments)} helpers")


def verify_model():
    pointer = BitVec("pointer", 64)
    pac = BitVec("pac", 64)
    wire = BitVec("wire_pointer", 64)
    sign = Extract(55, 55, pointer) == 1
    tag_mask = 0xff00000000000000
    mtx_tag_mask = 0x0f00000000000000
    range_bit = 1 << 55
    bit_mask = (1 << 64) - 1
    cases = []
    for bottom, tbi, mtx, lva3, va56 in (
        (48, False, False, False, False), (48, True, False, False, False),
        (48, False, True, False, False), (52, False, False, False, False),
        (55, True, False, False, False), (55, False, True, False, False),
        (54, False, False, True, False), (54, True, False, True, False),
        (54, False, True, True, False), (56, False, False, True, True),
        (56, True, False, True, True), (56, False, True, True, True),
    ):
        preserved_tag = tag_mask if tbi else mtx_tag_mask if mtx else 0
        extension = (bit_mask << bottom) & bit_mask & ~preserved_tag
        insertion = extension & ~range_bit
        if lva3 and not va56:
            insertion |= range_bit
        fill = False if lva3 else sign
        canonical = (pointer & (bit_mask ^ extension)) | If(
            fill, BitVecVal(extension, 64), BitVecVal(0, 64)
        )
        addressed = [bit for bit in range(bottom, 64)
                     if (bit < 56 or not tbi) and (not 56 <= bit < 60 or not mtx)]
        for bit in addressed:
            cases.append(Extract(bit, bit, canonical) == If(fill, BitVecVal(1, 1), BitVecVal(0, 1)))
        cases.append(Extract(bottom - 1, 0, canonical) == Extract(bottom - 1, 0, pointer))
        signed = canonical ^ (pac & insertion)
        recovered = signed ^ (pac & insertion)
        cases.append(recovered == canonical)
        if preserved_tag:
            cases.append(signed & preserved_tag == pointer & preserved_tag)
        if bottom < 55 or lva3 and not va56 or not (tbi or mtx):
            authenticated = wire ^ (pac & insertion)
            auth_fill = False if lva3 else Extract(55, 55, wire) == 1
            actual = authenticated & extension != If(
                auth_fill, BitVecVal(extension, 64), BitVecVal(0, 64)
            )
            expected_bit = If(auth_fill, BitVecVal(1, 1), BitVecVal(0, 1))
            expected = Or(*[Extract(bit, bit, authenticated) != expected_bit
                            for bit in addressed])
            cases.append(actual == expected)

    enabled, fpac, fpac_combine, combined, mismatch = (
        Bool(name) for name in ("enabled", "fpac", "fpac_combine", "combined", "mismatch")
    )
    fault = And(enabled, Or(fpac_combine, And(fpac, Not(combined))), mismatch)
    cases.extend([
        Not(And(fault, Not(enabled))),
        Not(And(fault, combined, Not(fpac_combine))),
        fault == If(combined, And(enabled, mismatch, fpac_combine),
                    And(enabled, mismatch, Or(fpac, fpac_combine))),
    ])
    xor, epac, noncanonical = (Bool(name) for name in ("xor_pac", "epac", "noncanonical"))
    corrupt = And(Not(xor), noncanonical)
    flipped = pac ^ (1 << 62)
    legacy_pac = If(And(corrupt, epac), BitVecVal(0, 64), If(corrupt, flipped, pac))
    cases.extend([
        Implies(And(Not(xor), epac, noncanonical), legacy_pac == 0),
        Implies(And(Not(xor), Not(epac), noncanonical), legacy_pac == flipped),
        Implies(Or(xor, Not(noncanonical)), legacy_pac == pac),
    ])
    for case in cases:
        solver = Solver()
        solver.add(Not(case))
        assert solver.check() == unsat, case
    print(f"{len(cases)} SMT obligations about PAC extension, insertion, round-trip and failure gates")


def verify_qemu(args):
    names = {1: "pauth", 2: "epac", 3: "pauth2", 4: "fpac", 5: "fpac-combine",
             6: "fpac-combine"}
    with tempfile.TemporaryDirectory(prefix="arm64-pauth-context-") as directory:
        obj = Path(directory) / "probe.o"
        image = obj.with_suffix(".elf")
        subprocess.run([args.assembler, "-triple=aarch64-none-elf", "-filetype=obj",
                        str(FIXTURE), "-o", str(obj)], check=True)
        subprocess.run([args.linker, "-Ttext=0x40200000", str(obj), "-o", str(image)], check=True)
        for algorithm in ("qarma3", "qarma5"):
            cpu = f"max,pauth=on,pauth-impdef=off,pauth-{algorithm}=on"
            command = [args.qemu, "-M", "virt", "-cpu", cpu, "-accel", "tcg,thread=single",
                       "-smp", "1", "-m", "128", "-nographic", "-monitor", "none", "-serial", "none", "-nic", "none",
                       "-semihosting-config", "enable=on,target=native", "-kernel", str(image)]
            result = subprocess.run(command, capture_output=True, text=True, timeout=12)
            assert result.returncode == 0, (result.stderr, result.stdout)
            level, *oracle = re.findall(r"^pauth ([0-9a-f]{16})$", result.stderr, re.MULTILINE)
            level = int(level, 16)
            if level >= 4:
                assert oracle.pop() == "0000000072000003", result.stderr
            assert len(oracle) == 8, result.stderr
            if args.native:
                native = subprocess.run([str(args.native.resolve()), algorithm, names[level]],
                                        capture_output=True, text=True, check=True)
                local = re.findall(r"^pauth ([0-9a-f]{16})$", native.stdout, re.MULTILINE)
                assert oracle == local, (algorithm, names[level], oracle, local)
                print(f"{algorithm}: 8 decoded native values match QEMU ({names[level]})")
            else:
                print(f"{algorithm}: 8 QEMU values ({names[level]})")
            if level >= 4:
                print(f"{algorithm}: QEMU confirmed APDB FPAC ESR and suppressed writeback")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("isa_archive", type=Path)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--qemu", default="qemu-system-aarch64")
    parser.add_argument("--assembler", default="llvm-mc")
    parser.add_argument("--linker", default="ld.lld.exe" if os.name == "nt" else "ld.lld")
    parser.add_argument("--skip-qemu", action="store_true")
    args = parser.parse_args()
    verify_arm(args.isa_archive)
    verify_model()
    if args.native:
        subprocess.run([str(args.native.resolve())], check=True)
    if not args.skip_qemu:
        verify_qemu(args)


if __name__ == "__main__":
    main()
