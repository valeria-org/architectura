#!/usr/bin/env python3
"""Verify the checked-lift LD4 lane write through full 2048-bit Z storage."""

import argparse
import json
import pathlib
import subprocess
import tarfile
import tempfile
import xml.etree.ElementTree as ET

import z3

from arm64_tlbi_contracts import archive_member


def verify_arm(archive):
    with tarfile.open(archive, "r:gz") as source:
        ld4 = ET.parse(archive_member(source, "/ld4_advsimd_sngl.xml"))
        operation = next(ps for ps in ld4.findall(".//ps") if ps.get("secttype") == "Operation")
        lane = "".join(operation.itertext())
        assert "rval[index *: esize] = Mem{esize}(eaddr, accdesc);" in lane
        assert "V{128}(t) = rval;" in lane
        assert "t = (t + 1) MOD 32;" in lane
        assert "address = AddressAdd(address, offs, accdesc);" in lane
        shared = ET.parse(archive_member(source, "/shared_pseudocode.xml"))
        setter = next(
            "".join(ps.itertext())
            for ps in shared.findall(".//ps")
            if "accessor V{width : ESize}" in "".join(ps.itertext())
        )
        assert "ConstrainUnpredictableBool(Unpredictable_SVEZEROUPPER)" in setter
        assert "_Z[[n]] = ZeroExtend{MAX_VL}(value);" in setter
        assert "if IsSVEEnabled(PSTATE.EL) then CurrentVL() else 128" in setter
        assert "_Z[[n]][vlen-1:0] = ZeroExtend{vlen}(value);" in setter


def lower(proof, division=None):
    terms, valid = {}, {}
    for term in proof["terms"]:
        name, width, variant = term["name"], term["bits"], term["op"]
        tag, fields = next(iter(variant.items()))
        guards = []

        def child(key):
            dependency = fields[key]
            guards.append(valid[dependency])
            return terms[dependency]

        if tag == "constant":
            integer = sum(word << (64 * i) for i, word in enumerate(fields["limbs"]))
            value = z3.BitVecVal(integer, width)
        elif tag in ("symbol", "choice"):
            if tag == "choice":
                assert fields["domain"] == "any", fields
            value = z3.BitVec(name, width)
        elif tag == "binary":
            left, right = child("left"), child("right")
            instruction = fields["op"].lower()
            if instruction in ("shl", "lshr", "ashr"):
                guards.append(z3.ULT(right, width))
            if instruction in ("sdiv", "udiv"):
                guards.append(right != 0)
                if instruction == "sdiv":
                    guards.append(z3.Or(left != 1 << (width - 1), right != -1))
            operators = {
                "add": lambda a, b: a + b,
                "mul": lambda a, b: a * b,
                "and": lambda a, b: a & b,
                "or": lambda a, b: a | b,
                "umin": lambda a, b: z3.If(z3.ULE(a, b), a, b),
                "umax": lambda a, b: z3.If(z3.UGE(a, b), a, b),
                "shl": lambda a, b: a << b,
                "lshr": z3.LShR,
                "ashr": lambda a, b: a >> b,
                "sdiv": lambda a, b: a / b,
                "udiv": z3.UDiv,
            }
            if instruction in ("sdiv", "udiv") and division is not None:
                value = division(instruction, left, right)
            else:
                value = operators[instruction](left, right)
        elif tag == "unary":
            original = child("value")
            if fields["op"] == "Neg":
                value = -original
            else:
                assert fields["op"] == "Popcnt", fields["op"]
                value = sum(z3.ZeroExt(width - 1, z3.Extract(i, i, original)) for i in range(width))
        elif tag == "compare":
            left, right = child("left"), child("right")
            compare = {
                "Eq": lambda a, b: a == b,
                "Ne": lambda a, b: a != b,
                "ULt": z3.ULT,
                "ULe": z3.ULE,
                "UGt": z3.UGT,
                "UGe": z3.UGE,
            }[fields["op"]]
            value = z3.If(compare(left, right), z3.BitVecVal(1, 1), z3.BitVecVal(0, 1))
        elif tag == "select":
            condition, yes, no = child("condition"), child("if_true"), child("if_false")
            value = z3.If(condition == 1, yes, no)
        elif tag == "truncate":
            value = z3.Extract(width - 1, 0, child("value"))
        elif tag == "zero_extend":
            original = child("value")
            value = z3.ZeroExt(width - original.size(), original)
        elif tag == "defined":
            value = z3.If(valid[fields["value"]], z3.BitVecVal(1, 1), z3.BitVecVal(0, 1))
        else:
            raise AssertionError(f"unhandled proof term {tag}")
        assert value.size() == width
        terms[name], valid[name] = value, z3.And(*guards)
    return terms, valid


def named_outputs(payload, values):
    return {
        kind["output"]["named"]: values[root["term"]]
        for root in payload["roots"]
        if isinstance(kind := root["kind"], dict)
        and "named" in kind.get("output", {})
    }


def verify_z3(payload):
    values, _ = lower(payload)
    named = named_outputs(payload, values)
    assumptions = [
        values[root["term"]] == 1
        for root in payload["roots"]
        if root["kind"] == "assumption"
    ]
    defined = [
        values[root["term"]] == 1
        for root in payload["roots"]
        if isinstance(root["kind"], dict) and "definedness" in root["kind"]
    ]
    assert len(defined) >= 12

    def claim(assertion, expected):
        solver = z3.Solver()
        solver.add(*assumptions, assertion)
        assert solver.check() == expected

    choice, active_vl = named["zero_upper"], named["active_vl"]
    lengths = range(128, 2049, 128)
    assumptions.append(z3.Or(*(active_vl == length for length in lengths)))
    for length in lengths:
        for selector in (0, 1):
            claim(z3.And(active_vl == length, choice == selector), z3.sat)
    claim(z3.Not(z3.And(*defined)), z3.unsat)
    for index in range(4):
        before, after = named[f"z{index}_before"], named[f"z{index}_after"]
        assert before.size() == after.size() == 2048
        high = [
            z3.If(
                z3.Or(choice == 1, z3.ULT(offset, active_vl)),
                z3.BitVecVal(0, 128),
                z3.Extract(offset + 127, offset, before),
            )
            for offset in range(1920, 127, -128)
        ]
        expected = z3.Concat(
            *high, z3.BitVecVal(0x5A, 64), z3.Extract(63, 0, before)
        )
        claim(after != expected, z3.unsat)
    claim(named["base_after"] != named["base_before"] + 32, z3.unsat)
    print(
        "Z3 verified six obligations on the compiled LD4 trace "
        "for all 16 vector lengths and both upper-bit choices",
        flush=True,
    )


def verify_known_bits(payload, records):
    values, _ = lower(payload)
    named = named_outputs(payload, values)
    active_vl, choice = named["active_vl"], named["zero_upper"]
    allowed_lengths = z3.Or(*(active_vl == length for length in range(128, 2049, 128)))
    guards = {
        "unconditional": z3.BoolVal(True),
        "zero_upper": choice == 1,
        "keep_upper_at_512": z3.And(choice == 0, active_vl == 512),
    }

    word_mask = (1 << 64) - 1
    expected_zeros = {
        "unconditional": [0, word_mask ^ 0x5A] + [0] * 30,
        "zero_upper": [0, word_mask ^ 0x5A] + [word_mask] * 30,
        "keep_upper_at_512": [0, word_mask ^ 0x5A] + [word_mask] * 6 + [0] * 24,
    }
    expected_ones = [0, 0x5A] + [0] * 30

    def encode(words):
        return z3.BitVecVal(sum(word << (64 * index) for index, word in enumerate(words)), 2048)

    assert len(records) == 12
    assert {(record["register"], record["case"]) for record in records} == {
        (register, case) for register in range(4) for case in guards
    }
    for record in records:
        case = record["case"]
        assert record["known_zero"] == expected_zeros[case], record
        assert record["known_one"] == expected_ones, record
        zero, one = encode(record["known_zero"]), encode(record["known_one"])
        register = named[f"z{record['register']}_after"]
        solver = z3.Solver()
        solver.add(allowed_lengths, guards[case], z3.Or(register & zero != 0, register & one != one))
        assert solver.check() == z3.unsat, record
    print("Z3 verified 12 full-width known-bit masks from the compiled LD4 trace", flush=True)


def build_counterexample(validation):
    proof = validation["proof"]
    values, valid = lower(proof)
    active_vl = next(row["term"] for row in validation["inputs"] if row["name"] == "active_vl")
    choice, = validation["choices"]
    destination = next(
        row for row in validation["state_delta"]["complete"]["registers"]
        if row["bits"] == 2048
    )
    before, after = values[destination["before"]], values[destination["after"]]
    # Counterexample to a candidate implementation that incorrectly clears
    # bit 2047 while retaining the other bits above the active length.
    expected = z3.Concat(
        z3.BitVecVal(0, 1),
        z3.Extract(2046, 512, before),
        z3.BitVecVal(0, 384),
        z3.BitVecVal(0x5A, 64),
        z3.Extract(63, 0, before),
    )
    solver = z3.Solver()
    solver.add(values[active_vl] == 512, values[choice["term"]] == 0, after != expected)
    for root in proof["roots"]:
        kind = root["kind"]
        if kind == "assumption" or isinstance(kind, dict) and "definedness" in kind:
            solver.add(values[root["term"]] == 1)
    assert solver.check() == z3.sat
    model = solver.model()

    def concrete(expression):
        integer = model.eval(expression, model_completion=True).as_long()
        bits = expression.size()
        mask = (1 << 64) - 1
        return {"bits": bits, "limbs": [(integer >> offset) & mask for offset in range(0, bits, 64)]}

    inputs = [
        {"selector": row["sources"][0], "term": row["term"], "value": concrete(values[row["term"]])}
        for row in validation["inputs"]
    ]
    descriptor = choice["choice"]
    selector = {key: descriptor[key] for key in ("kind", "scope", "correlation")}
    selector["occurrence"] = 0
    choices = [
        {"selector": selector, "term": choice["term"], "value": concrete(values[choice["term"]])}
    ]
    terms = [
        {
            "term": name,
            "value": {"value": concrete(value)}
            if z3.is_true(model.eval(valid[name], model_completion=True)) else "invalid",
        }
        for name, value in values.items()
    ]
    return {
        "inputs": inputs,
        "choices": choices,
        "terms": terms,
        "claims": [{"term": destination["after"], "expected": concrete(expected)}],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=pathlib.Path)
    parser.add_argument("probe", type=pathlib.Path)
    parser.add_argument("--qemu", type=pathlib.Path, help="semihosting output of arm64_wide_register_probe.S")
    args = parser.parse_args()
    verify_arm(args.archive)
    with tempfile.TemporaryDirectory() as scratch:
        proof = pathlib.Path(scratch) / "wide-proof.json"
        validation = pathlib.Path(scratch) / "wide-validation.json"
        model = pathlib.Path(scratch) / "wide-model.json"
        known_bits = pathlib.Path(scratch) / "wide-known-bits.json"
        subprocess.run([args.probe, "--wide-proof", proof, validation, known_bits], check=True)
        with proof.open(encoding="utf-8") as stream:
            payload = json.load(stream)["payload"]
        verify_z3(payload)
        with known_bits.open(encoding="utf-8") as stream:
            verify_known_bits(payload, json.load(stream))
        with validation.open(encoding="utf-8") as stream:
            model.write_text(
                json.dumps(build_counterexample(json.load(stream)["payload"])), encoding="utf-8"
            )
        subprocess.run([args.probe, "--import-wide-counterexample", validation, model], check=True)
    if args.qemu:
        observation = args.qemu.read_text().strip()
        known_observations = {
            "LD4 2048-bit Z-register upper bytes preserved": "retained",
            "LD4 2048-bit Z-register upper bytes cleared": "cleared",
        }
        assert observation in known_observations, observation
        print(f"QEMU TCG {known_observations[observation]} the upper bytes for the indexed LD4 form")


if __name__ == "__main__":
    main()
