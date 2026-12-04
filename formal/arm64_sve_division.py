#!/usr/bin/env python3
"""Verify the checked-lift SVE predicated divide forms against Arm A64 XML."""

import argparse
import json
import pathlib
import subprocess
import tarfile
import xml.etree.ElementTree as ET

import z3

from arm64_tlbi_contracts import archive_member
from arm64_wide_registers import lower, named_outputs


FORMS = ("SDIV", "SDIVR", "UDIV", "UDIVR")


def verify_arm(archive):
    with tarfile.open(archive, "r:gz") as source:
        for mnemonic in FORMS:
            doc = ET.parse(archive_member(source, f"/{mnemonic.lower()}_z_p_zz.xml"))
            operation = next(ps for ps in doc.findall(".//ps") if ps.get("secttype") == "Operation")
            text = "".join(operation.itertext())
            signed, reverse = mnemonic.startswith("S"), mnemonic.endswith("R")
            conversion = "SInt" if signed else "UInt"
            numerator, denominator = (2, 1) if reverse else (1, 2)
            assert f"dividend : integer = {conversion}(operand{numerator}[e*:esize]);" in text
            assert f"divisor : integer = {conversion}(operand{denominator}[e*:esize]);" in text
            assert "CheckSVEEnabled();" in text and "CurrentVL();" in text
            assert "if divisor == 0 then" in text and "quotient = 0;" in text
            assert "if ActivePredicateElement{PL}(mask, e, esize) then" in text
            assert "result[e*:esize] = quotient[esize-1:0];" in text
            assert "result[e*:esize] = operand1[e*:esize];" in text
            assert "Z{VL}(dn) = result;" in text
            if signed:
                assert "quotient = Abs(dividend) DIVRM Abs(divisor);" in text
                assert "quotient = -(Abs(dividend) DIVRM Abs(divisor));" in text
            else:
                assert "quotient = dividend DIVRM divisor;" in text
        shared = ET.parse(archive_member(source, "/shared_pseudocode.xml"))
        setter = next(
            "".join(ps.itertext())
            for ps in shared.findall(".//ps")
            if "accessor Z{width}(n : integer)" in "".join(ps.itertext())
        )
        assert "ConstrainUnpredictableBool(Unpredictable_SVEZEROUPPER)" in setter
        assert "_Z[[n]] = ZeroExtend{MAX_VL}(value);" in setter
        assert "_Z[[n]][width-1:0] = value;" in setter


def prove_unsat(failure, description):
    solver = z3.Solver()
    solver.set(timeout=20_000)
    solver.add(z3.simplify(failure))
    result = solver.check()
    assert result == z3.unsat, (description, result, solver.reason_unknown())


def division_for_width(bits, signed):
    word = z3.BitVecSort(bits)
    value = z3.BitVec("division_identity", bits)
    native = (lambda a, b: a / b) if signed else z3.UDiv
    prove_unsat(native(value, 1) != value, "division by one")
    if signed:
        prove_unsat(native(value, -1) != -value, "division by minus one wraps")

    divide = z3.Function(f"division_{bits}", word, word, word)

    def checked_divide(op, left, right):
        if left.size() != bits:
            # The other division is the 16-bit active-length calculation.
            assert op == "udiv" and left.size() == 16
            return z3.UDiv(left, right)
        assert op == ("sdiv" if signed else "udiv")
        # Abstract general division identically on both sides. Keep the
        # proved identities for the inputs handled by the implementation.
        quotient = z3.If(right == 1, left, divide(left, right))
        return z3.If(right == -1, -left, quotient) if signed else quotient

    return checked_divide


def verify_compiled(record):
    mnemonic, bits = record["instruction"], record["lane_bits"]
    signed, reverse = mnemonic.startswith("S"), mnemonic.endswith("R")
    proof = record["proof"]["payload"]
    division = division_for_width(bits, signed)
    values, valid = lower(proof, division)
    named = named_outputs(proof, values)
    destination, source = named["destination_before"], named["source"]
    predicate, active_vl, zero_upper = named["predicate"], named["active_vl"], named["zero_upper"]
    result = named["destination_after"]
    assert destination.size() == source.size() == result.size() == 2048
    assert predicate.size() == 256 and active_vl.size() == 16 and zero_upper.size() == 1
    assert not proof["faults"]
    assert not any(root["kind"] == "assumption" for root in proof["roots"])

    operators = [term for term in proof["terms"] if "binary" in term["op"]]
    widths = {
        term["bits"] for term in operators
        if term["op"]["binary"]["op"] in ("SDiv", "UDiv")
    }
    assert bits in widths and widths <= {16, bits}, widths
    defined = [
        values[root["term"]] == 1
        for root in proof["roots"]
        if isinstance(root["kind"], dict) and "definedness" in root["kind"]
    ]
    assert defined
    output = next(
        root["term"] for root in proof["roots"]
        if root["kind"] == {"output": {"named": "destination_after"}}
    )
    allowed_lengths = z3.Or(*(active_vl == length for length in range(128, 2049, 128)))
    prove_unsat(
        z3.And(allowed_lengths, z3.Not(z3.And(valid[output], *defined))),
        (mnemonic, bits, "definedness"),
    )

    zero = z3.BitVecVal(0, bits)
    for lane in range(2048 // bits):
        low, high = lane * bits, (lane + 1) * bits - 1
        old, other = (z3.Extract(high, low, vector) for vector in (destination, source))
        numerator, denominator = (other, old) if reverse else (old, other)
        quotient = division("sdiv" if signed else "udiv", numerator, denominator)
        if signed:
            minimum = z3.BitVecVal(1 << (bits - 1), bits)
            quotient = z3.If(z3.And(numerator == minimum, denominator == -1), minimum, quotient)
        quotient = z3.If(denominator == 0, zero, quotient)
        position = lane * (bits // 8)
        governing = z3.Extract(position, position, predicate) == 1
        expected = z3.If(
            z3.UGE(active_vl, (lane + 1) * bits),
            z3.If(governing, quotient, old),
            z3.If(zero_upper == 1, zero, old),
        )
        actual = z3.Extract(high, low, result)
        prove_unsat(z3.And(allowed_lengths, actual != expected), (mnemonic, bits, lane))
    return 2048 // bits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=pathlib.Path)
    parser.add_argument("probe", type=pathlib.Path)
    parser.add_argument("--qemu", type=pathlib.Path, help="semihosting output of arm64_sve_division_probe.S")
    args = parser.parse_args()
    verify_arm(args.archive)
    output = subprocess.run([args.probe], stdout=subprocess.PIPE, check=True, text=True)
    records = [json.loads(line) for line in output.stdout.splitlines()]
    assert len(records) == 8
    assert {(record["instruction"], record["lane_bits"]) for record in records} == {
        (mnemonic, bits) for mnemonic in FORMS for bits in (32, 64)
    }
    lanes = sum(verify_compiled(record) for record in records)
    print(f"Z3 verified {lanes} lane equations and 8 definedness obligations across all 16 vector lengths")
    if args.qemu:
        result = args.qemu.read_text().strip()
        assert result == "SVE predicated division verified 384 lanes at VL=2048", result
        print(result)


if __name__ == "__main__":
    main()
