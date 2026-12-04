#!/usr/bin/env python3
"""Check SVE BitPerm access and bounded lane semantics against Arm XML."""

import argparse
from functools import lru_cache
import json
import pathlib
import subprocess
import tarfile
import xml.etree.ElementTree as ET

import z3

from arm64_sve_division import prove_unsat
from arm64_tlbi_contracts import archive_member
from arm64_wide_registers import lower, named_outputs


ARM_OPERATIONS = {"BEXT": "BitExtract", "BDEP": "BitDeposit", "BGRP": "BitGroup"}


def verify_arm(archive):
    with tarfile.open(archive, "r:gz") as source:
        for mnemonic, operation in ARM_OPERATIONS.items():
            path = f"/{mnemonic.lower()}_z_zz.xml"
            xml = ET.parse(archive_member(source, path))
            pseudocode = {ps.get("secttype"): "".join(ps.itertext()) for ps in xml.findall(".//ps")}
            decode = pseudocode["noheading"]
            assert "if !IsFeatureImplemented(FEAT_SVE_BitPerm) then EndOfDecode(Decode_UNDEF);" in decode
            assert "8 << UInt(size)" in decode
            execute = pseudocode["Operation"]
            assert "if IsFeatureImplemented(FEAT_SSVE_BitPerm) then" in execute
            assert "CheckSVEEnabled();\nelse\n    CheckNonStreamingSVEEnabled();" in execute
            assert f"{operation}{{esize}}(data[e*:esize], mask[e*:esize])" in execute
        shared = ET.parse(archive_member(source, "/shared_pseudocode.xml"))
        pieces = {ps.get("name"): "".join(ps.itertext()) for ps in shared.findall(".//ps")}
        prefix = "aarch64/functions/sve/"
        assert "res[rb] = data[db];" in pieces[prefix + "BitDeposit"]
        assert "res[rb] = data[db];" in pieces[prefix + "BitExtract"]
        group = pieces[prefix + "BitGroup"]
        assert group.index("if mask[db] == '1'") < group.index("if mask[db] == '0'")
        guard = pieces[prefix + "CheckNonStreamingSVEEnabled"]
        assert guard.index("CheckSVEEnabled();") < guard.index("!IsFullA64Enabled()")
        assert "SMEAccessTrap(SMEExceptionType_Streaming, PSTATE.EL);" in guard


@lru_cache(maxsize=None)
def prove_bound_rules(width):
    a, b, bound = z3.BitVecs("a b bound", width)
    choose = z3.Bool("choose")
    within = z3.ULE(a, bound), z3.ULE(b, bound)
    minimum = z3.If(z3.ULE(a, b), a, b)
    prove_unsat(z3.And(z3.Or(*within), z3.UGT(minimum, bound)), ("minimum bound", width))
    prove_unsat(
        z3.And(*within, z3.UGT(z3.If(choose, a, b), bound)), ("select bound", width)
    )


def bounded_shifts(terms):
    # Carry unconditional unsigned bounds through the compiled constants,
    # clamps and selects. Each shift needs its own amount below its width.
    bounds = {}
    for term in terms:
        width = term["bits"]
        largest = (1 << width) - 1
        tag, fields = next(iter(term["op"].items()))
        if tag == "constant":
            largest = sum(limb << (64 * index) for index, limb in enumerate(fields["limbs"]))
        elif tag == "select":
            prove_bound_rules(width)
            largest = max(bounds[fields["if_true"]], bounds[fields["if_false"]])
        elif tag == "binary":
            operation = fields["op"].lower()
            if operation == "umin":
                prove_bound_rules(width)
                largest = min(bounds[fields["left"]], bounds[fields["right"]])
            if operation in ("shl", "lshr", "ashr") and bounds[fields["right"]] >= width:
                return False
            if operation in ("sdiv", "udiv"):
                return False
        bounds[term["name"]] = largest
    return True


def verify_defined(terms, guard, description):
    if bounded_shifts(terms):
        return
    # The lowerer shares validity predicates between terms. Proving the
    # distinct conjuncts avoids bit-blasting unrelated lanes in one query.
    remaining = [guard]
    visited = set()
    while remaining:
        term = remaining.pop()
        if term.get_id() in visited:
            continue
        visited.add(term.get_id())
        if z3.is_and(term):
            remaining.extend(term.children())
        elif not z3.is_true(term):
            prove_unsat(z3.Not(term), description)


def verify_compiled(record):
    width, mnemonic = record["lane_bits"], record["op"]
    proof = record["proof"]["payload"]
    values, valid = lower(proof)
    roots = named_outputs(proof, values)
    destination = roots["result"]
    assert not proof["faults"]
    result_name = next(root["term"] for root in proof["roots"] if root["kind"] == {"output": {"named": "result"}})
    verify_defined(proof["terms"], valid[result_name], (mnemonic, width, "definedness"))
    upper = z3.Extract(2047, 128, destination)
    expected_upper = z3.If(
        roots["zero_upper"] == 1,
        z3.BitVecVal(0, 2048 - 128),
        z3.Extract(2047, 128, roots["destination_before"]),
    )
    prove_unsat(upper != expected_upper, (mnemonic, width, "upper storage"))

    # Use the first live lane at each width. For wide elements bound the mask
    # to its eight low bits while keeping every data bit symbolic.
    data = z3.Extract(width - 1, 0, roots["data"])
    mask = z3.Extract(width - 1, 0, roots["mask"])
    active_bits = min(width, 8)
    if width > active_bits:
        # Substitute the fixed bits of the mask symbol before simplification.
        # All other bits stay symbolic and the definedness proof above still
        # covers every mask.
        full_mask = roots["mask"]
        limited_mask = z3.Concat(
            z3.Extract(full_mask.size() - 1, width, full_mask),
            z3.BitVecVal(0, width - active_bits),
            z3.Extract(active_bits - 1, 0, full_mask),
        )
        destination = z3.substitute(destination, (full_mask, limited_mask))
        mask = z3.ZeroExt(width - active_bits, z3.Extract(active_bits - 1, 0, mask))
    mask_bits = [z3.Extract(index, index, mask) for index in range(active_bits)]
    one = z3.BitVecVal(1, 1)
    zero = z3.BitVecVal(0, 1)
    chosen = [bit == one for bit in mask_bits]
    ranks = [z3.BitVecVal(0, width)]
    for bit in mask_bits:
        ranks.append(ranks[-1] + z3.ZeroExt(width - 1, bit))
    for output in range(width):
        expected = zero
        if mnemonic == "BDEP":
            if output < active_bits:
                candidate = z3.Extract(0, 0, z3.LShR(data, ranks[output]))
                expected = z3.If(chosen[output], candidate, zero)
        else:
            # A selected source goes to its rank among earlier selected bits.
            # BGRP appends unselected bits in original order after that group.
            for index in range(width if mnemonic == "BGRP" else active_bits):
                prior = ranks[min(index, active_bits)]
                selected = chosen[index] if index < active_bits else z3.BoolVal(False)
                hits = z3.And(selected, prior == output)
                if mnemonic == "BGRP":
                    rejected_rank = ranks[-1] + index - prior
                    hits = z3.Or(hits, z3.And(z3.Not(selected), rejected_rank == output))
                input_bit = z3.Extract(index, index, data)
                expected = z3.If(hits, input_bit, expected)
        actual = z3.Extract(output, output, destination)
        prove_unsat(actual != expected, (mnemonic, width, output))
    return width


def verify_native(path):
    log = path.read_text(errors="replace")
    disabled = "BDEP, BEXT and BGRP trapped without SVE_BitPerm"
    enabled = "Non-streaming BDEP, BEXT and BGRP matched all widths"
    streaming = "Streaming BDEP, BEXT and BGRP matched all widths with SSVE_BitPerm"
    restricted = "Streaming BDEP, BEXT and BGRP trapped without SSVE_BitPerm or FA64"
    full_a64 = "Streaming BDEP, BEXT and BGRP matched all widths with FA64 enabled"
    assert "Unexpected SVE BitPerm" not in log, path
    assert any(line in log for line in (disabled, streaming, restricted)), path
    if disabled not in log:
        assert enabled in log, path
    if "FVP_BEGIN" in log:
        assert "FVP_DONE=0" in log, path
    for observation in (disabled, enabled, restricted, full_a64, streaming):
        if observation in log:
            print(observation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=pathlib.Path)
    parser.add_argument("probe", type=pathlib.Path)
    parser.add_argument("--native", type=pathlib.Path, nargs="+")
    args = parser.parse_args()
    verify_arm(args.archive)
    output = subprocess.run([args.probe], stdout=subprocess.PIPE, check=True, text=True)
    records = [json.loads(line) for line in output.stdout.splitlines()]
    assert len(records) == 12
    assert {(record["op"], record["lane_bits"]) for record in records} == {
        (op, width) for op in ARM_OPERATIONS for width in (8, 16, 32, 64)
    }
    count = 0
    for record in records:
        count += verify_compiled(record)
        print(f"Verified {record['op']} at element width {record['lane_bits']}", flush=True)
    print(f"Z3 verified {count} BitPerm output bits, 12 upper-storage and 12 definedness obligations")
    for log in args.native or []:
        verify_native(log)


if __name__ == "__main__":
    main()
