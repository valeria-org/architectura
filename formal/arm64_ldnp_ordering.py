#!/usr/bin/env python3
"""Verify LDNP marking and the direct address-ordering profile distinction."""

import argparse
from itertools import product
from pathlib import Path
import re
import subprocess

from pypdf import PdfReader
import z3


def verify_sources(manual, cat_directory):
    page = "".join(PdfReader(manual).pages[384].extract_text().split())
    assert "Ifanaddressdependencyexistsbetweentwomemoryreads" in page
    assert "aLoadNon-temporalPairinstructiongeneratedthesecondread" in page
    assert "intheabsenceofanyotherbarriermechanismtoachieveorder" in page
    assert "thememoryaccessescanbeobservedinanyorderbytheotherobservers" in page

    dependencies = (cat_directory / "aarch64deps.cat").read_text()
    requirements = (cat_directory / "aarch64hwreqs.cat").read_text()
    assert re.search(r"(?m)^let addr\s*=.*iico_data & ii_addr; \[Exp & M", dependencies)
    dob = requirements.split("let dob =", 1)[1].split("(* Fetch-ordered-before *)", 1)[0].strip()
    assert dob.splitlines()[0] == "addr"
    assert not re.search(r"\bNT\b", dependencies + requirements)
    assert r"[Exp & (R \ NoRet) | Imp & Tag & R]; po; [dmb.ld]; po;" in requirements
    assert "[(Exp & R & A) | (Exp & R & Q)]; po;" in requirements


def verify_checked_lifts(probe):
    queries = []
    for form, displacement, base, overlap, temporal in product(
        (0x28400000, 0xA8400000, 0x2C400000, 0x6C400000, 0xAC400000),
        (0, 1, 63, 64, 127),
        (0, 31),
        (False, True),
        (False, True),
    ):
        word = form | (displacement << 15) | (base << 5) | (1 << 10)
        if overlap:
            word |= 1
        if temporal:
            queries.append(("LDP", word | 0x01000000, False))
        else:
            queries.append(("LDNP", word, True))
    queries += [
        ("LDTNP", 0xE8400400, False),
        ("LDTNP", 0xEC400400, False),
        ("LDNT1W", 0x8500A000, False),
        ("STNP", 0xA8000801, False),
    ]
    input_rows = "".join(
        f"{index}\t{mnemonic}\t{word:08x}\n" for index, (mnemonic, word, _) in enumerate(queries)
    )
    run = subprocess.run(
        [probe, "--encoding-audit", "--address-dependencies"],
        input=input_rows,
        text=True,
        capture_output=True,
        check=True,
    )
    rows = run.stdout.splitlines()
    assert len(rows) == len(queries)
    for index, row in enumerate(rows):
        mnemonic, word, marked = queries[index]
        key, actual_word, status, identity, detail = row.split("\t")
        assert int(key) == index and int(actual_word, 16) == word, row
        assert status == "lifted" and identity.startswith(mnemonic + "/"), row
        decoded, *reads = detail.split(";")
        assert decoded == f"decoded:{str(marked).lower()}", row
        if mnemonic in {"LDNP", "LDP", "LDTNP"}:
            assert reads == ["read:true:true:false" if marked else "read:false:true:true"], row
        else:
            assert all(read == "read:false:true:true" for read in reads), row
    return len(rows)


def stale_message(ordered):
    # P0 initializes data and publishes its address with a release store.
    # P1 observes the publication and reads stale data through that address.
    # The second member of the pair is to a separate, unchanged location.
    write_data, publish, read_pointer, read_data = z3.Ints("W_data W_release R_pub R_old")
    solver = z3.Solver()
    solver.add(write_data < publish, publish < read_pointer, read_data < write_data)
    if ordered:
        solver.add(read_pointer < read_data)
    return solver.check()


def verify_smt():
    cases = (
        ("LDP with an address dependency", True, z3.unsat),
        ("LDNP under C3.2.5 without independent order", False, z3.sat),
        ("LDNP under the published CAT rule", True, z3.unsat),
        ("LDNP under C3.2.5 with DMB LD", True, z3.unsat),
        ("LDNP under C3.2.5 after load-acquire", True, z3.unsat),
    )
    for name, ordered, expected in cases:
        result = stale_message(ordered)
        assert result == expected, (name, result)
        print(f"{name}: {result}")
    return len(cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manual", type=Path, help="Arm DDI 0487 M.d PDF")
    parser.add_argument("cat_directory", type=Path, help="herd/libdir from ArmARM-M.d-concurrency")
    parser.add_argument("probe", type=Path, help="compiled arm64_semantic_probe")
    args = parser.parse_args()
    verify_sources(args.manual, args.cat_directory)
    decoded = verify_checked_lifts(args.probe)
    obligations = verify_smt()
    print(f"{decoded} checked lifts and {obligations} ordering obligations")


if __name__ == "__main__":
    main()
