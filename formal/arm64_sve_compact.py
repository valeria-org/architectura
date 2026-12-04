#!/usr/bin/env python3
"""Verify bounded SVE COMPACT/EXPAND dataflow and streaming access policies."""

import argparse
import json
import pathlib
import subprocess
import tarfile
import xml.etree.ElementTree as ET

import z3

from arm64_sve_division import prove_unsat
from arm64_tlbi_contracts import archive_member
from arm64_wide_registers import lower, named_outputs


def verify_arm(archive, expand):
    with tarfile.open(archive, "r:gz") as source:
        leaf = "/expand_z_p_z.xml" if expand else "/compact_z_p_z.xml"
        instruction = ET.parse(archive_member(source, leaf))
        pseudocode = ["".join(ps.itertext()) for ps in instruction.findall(".//ps")]
        if expand:
            decode = next(text for text in pseudocode if "EndOfDecode" in text)
            assert "!IsFeatureImplemented(FEAT_SVE2p2) && !IsFeatureImplemented(FEAT_SME2p2)" in decode
            assert "8 << UInt(size)" in decode
            assert instruction.find('.//regdiagram/box[@name="Pg"]').get("hibit") == "12"
            operation = next(text for text in pseudocode if "result[e*:esize] = operand1[x*:esize];" in text)
            assert "result[e*:esize] = Zeros{esize};" in operation
        else:
            assert any("FEAT_SVE2p2" in text and "8 << UInt(sz)" in text for text in pseudocode)
            assert any("FEAT_SME2p2" in text and "32 << UInt(sz)" in text for text in pseudocode)
            operation = next(text for text in pseudocode if "result[x*:esize] = element;" in text)
            assert "var result : bits(VL) = Zeros{};" in operation
        assert "if IsFeatureImplemented(FEAT_SME2p2) then" in operation
        assert "CheckSVEEnabled();" in operation and "CheckNonStreamingSVEEnabled();" in operation
        assert "ActivePredicateElement{PL}(mask, e, esize)" in operation
        assert "x = x + 1;" in operation
        assert "Z{VL}(d) = result;" in operation
        shared = ET.parse(archive_member(source, "/shared_pseudocode.xml"))
        guard = next(
            "".join(ps.itertext()) for ps in shared.findall(".//ps")
            if "func CheckNonStreamingSVEEnabled()" in "".join(ps.itertext())
        )
        assert "PSTATE.SM == '1' && !IsFullA64Enabled()" in guard
        assert "SMEAccessTrap(SMEExceptionType_Streaming, PSTATE.EL);" in guard


def verify_compiled(record, expand):
    width, length = record["lane_bits"], record["vl"]
    proof = record["proof"]["payload"]
    values, valid = lower(proof)
    roots = named_outputs(proof, values)
    source, predicate = roots["source"], roots["predicate"]
    before, after = roots["destination_before"], roots["destination_after"]
    zero_upper = roots["zero_upper"]
    assert before.size() == after.size() == source.size() == 2048
    assert predicate.size() == 256 and zero_upper.size() == 1
    assert not proof["faults"]
    assert not any(root["kind"] == "assumption" for root in proof["roots"])
    result_name = next(
        root["term"] for root in proof["roots"]
        if root["kind"] == {"output": {"named": "destination_after"}}
    )
    prove_unsat(z3.Not(valid[result_name]), (width, length, "definedness"))
    upper = z3.Extract(2047, length, after)
    expected_upper = z3.If(
        zero_upper == 1,
        z3.BitVecVal(0, 2048 - length),
        z3.Extract(2047, length, before),
    )
    prove_unsat(upper != expected_upper, (width, length, "upper storage"))

    lanes = length // width
    predicate_bits = [
        z3.Extract(position, position, predicate)
        for position in range(0, length // 8, width // 8)
    ]
    governing = [bit == 1 for bit in predicate_bits]
    # At the two proof lengths every live rank fits inside the first source
    # chunk, regardless of the predicate. Use that bound for the SMT encoding.
    if expand:
        assert length <= 512
        bit_scale = width.bit_length() - 1
        rank_terms = [z3.ZeroExt(15, bit) for bit in predicate_bits]
        source_chunk = z3.Extract(511, 0, source)
    else:
        one = z3.BitVecVal(1, 16)
        zero = z3.BitVecVal(0, 16)
        rank_terms = [z3.If(active, one, zero) for active in governing]
        source_lanes = [z3.Extract((index + 1) * width - 1, index * width, source) for index in range(lanes)]
    ranks = [z3.Sum(rank_terms[:index]) for index in range(lanes)]
    for output in range(lanes):
        expected = z3.BitVecVal(0, width)
        if expand:
            rank = ranks[output] if output else z3.BitVecVal(0, 16)
            offset = z3.ZeroExt(496, rank << bit_scale)
            element = z3.Extract(width - 1, 0, z3.LShR(source_chunk, offset))
            expected = z3.If(governing[output], element, expected)
        else:
            for rank, active, element in zip(ranks, governing, source_lanes):
                expected = z3.If(z3.And(active, rank == output), element, expected)
        actual = z3.Extract((output + 1) * width - 1, output * width, after)
        prove_unsat(actual != expected, (width, length, output))
    return lanes


def verify_fvp(paths, expand):
    for path in paths:
        log = path.read_text(errors="replace")
        if expand:
            assert "Non-streaming EXPAND matched all four widths at VL=256" in log, path
            for observation in (
                "SME2.2 streaming EXPAND matched all four widths at SVL=256",
                "SVE2.2 streaming EXPAND raised SME access trap",
                "Standalone SVE profile completed without SME",
            ):
                if observation in log:
                    assert "FVP_DONE=0" in log, path
                    print(f"Arm FVP confirmed {observation}")
                    break
            else:
                raise AssertionError(path)
            continue
        lane_result = "COMPACT .B and .H lane results matched at VL=256"
        streaming = "SME2.2 streaming COMPACT completed"
        result = log.split("FVP_SME2P2_BEGIN", 1)[-1]
        assert lane_result in result, path
        if streaming in result:
            if "FVP_SME2P2_BEGIN" in log:
                assert "FVP_SME2P2_DONE=0" in result, path
            print("Arm FVP confirmed B/H dataflow and SME2.2 streaming access")
        else:
            assert "Standalone SVE profile completed without SME" in result, path
            if "FVP_DONE=" in result:
                assert "FVP_DONE=0" in result, path
            print("Arm FVP confirmed B/H dataflow with SVE2.2 and SME disabled")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=pathlib.Path)
    parser.add_argument("probe", type=pathlib.Path)
    parser.add_argument("--expand", action="store_true")
    parser.add_argument("--qemu", type=pathlib.Path)
    parser.add_argument("--fvp", type=pathlib.Path, nargs="+")
    args = parser.parse_args()
    instruction = "EXPAND" if args.expand else "COMPACT"
    verify_arm(args.archive, args.expand)
    command = [args.probe, "--expand"] if args.expand else [args.probe]
    output = subprocess.run(command, stdout=subprocess.PIPE, check=True, text=True)
    records = [json.loads(line) for line in output.stdout.splitlines()]
    assert len(records) == 8
    assert {(record["lane_bits"], record["vl"]) for record in records} == {
        (width, length) for width in (8, 16, 32, 64) for length in (128, 256)
    }
    lanes = 0
    for record in records:
        lanes += verify_compiled(record, args.expand)
        print(f"Verified {instruction} {record['lane_bits']}-bit elements at VL={record['vl']}", flush=True)
    print(f"Z3 verified {lanes} {instruction} lane equations, eight upper-storage and eight definedness obligations")
    if args.qemu:
        observation = args.qemu.read_text().splitlines()
        if args.expand:
            assert observation == ["All EXPAND widths trapped without SVE2.2 or SME2.2"], observation
        else:
            assert observation[0] == "COMPACT .S and .D lane results matched at VL=256", observation
            assert observation[1] in (
                "COMPACT .B and .H trapped without SVE2.2 or SME2.2",
                "COMPACT .B and .H lane results matched at VL=256",
            ), observation
            assert observation[2] in (
                "Baseline streaming COMPACT raised SME access trap",
                "SME2.2 streaming COMPACT completed",
            ), observation
        print(*observation, sep="\n")
    if args.fvp:
        verify_fvp(args.fvp, args.expand)


if __name__ == "__main__":
    main()
