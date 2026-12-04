#!/usr/bin/env python3
"""Compare checked TLBI/TLBIP lifts with Arm's AARCHMRS and ASL releases."""

import argparse
import csv
import json
import re
import tarfile
import xml.etree.ElementTree as ET
from itertools import product

import z3


FEATURES = (
    "FEAT_XS", "FEAT_TLBIOS", "FEAT_TLBIRANGE", "FEAT_TLBIW", "FEAT_TLBID",
    "FEAT_D128", "FEAT_RME",
)
PAIR = 1 << 22
NXS = 1 << 12
OPERATIONS = {
    "ALL": "All", "ASID": "Asid", "IPAS2": "Ipa", "RIPAS2": "RangeIpa", "PAALL": "GptAll",
    "RPA": "GptRange", "RVA": "RangeVa", "RVAA": "RangeVaAllAsids", "VA": "Va",
    "VAA": "VaAllAsids", "VMALL": "VmAll", "VMALLS12": "VmAllStages",
    "VMALLWS2": "VmDirtyStage2",
}


def archive_member(archive, suffix):
    if suffix in archive.getnames():
        return archive.extractfile(suffix)
    matches = [path for path in archive.getnames() if path.endswith(suffix)]
    current = [path for path in matches if "2026-09/" in path]
    if current:
        matches = current
    assert len(matches) == 1, (suffix, matches)
    return archive.extractfile(matches[0])


def evaluate_feature(node, features):
    match node["_type"]:
        case "AST.Bool":
            return node["value"]
        case "AST.Function":
            assert node["name"] == "IsFeatureImplemented"
            return node["arguments"][0]["value"] in features
        case "AST.BinaryOp":
            left = evaluate_feature(node["left"], features)
            right = evaluate_feature(node["right"], features)
            return {"&&": left and right, "||": left or right}[node["op"]]
        case "AST.UnaryOp":
            assert node["op"] == "!"
            return not evaluate_feature(node["expr"], features)
        case _:
            raise ValueError(f"Unrecognized feature expression {node}")


def read_selectors(path):
    with tarfile.open(path) as archive:
        registers = json.load(archive_member(archive, "Registers.json"))
    selectors = {}
    for register in registers:
        for accessor in register["accessors"] or ():
            name = accessor.get("name")
            if name not in {"A64.TLBI", "A64.TLBIP"}:
                continue
            for entry in accessor["encoding"]:
                word = 0xd5000000 | (PAIR if name == "A64.TLBIP" else 0)
                for field, offset in (("op0", 19), ("op1", 16), ("CRn", 12), ("CRm", 8), ("op2", 5)):
                    value = entry["encodings"][field]["value"]
                    word |= int(value.strip("'"), 2) << offset
                assert word not in selectors, hex(word)
                # TLBIP nXS can also carry its XS gate in the permission chain.
                conditional_undef = []
                for rule in accessor["access"]["access"]:
                    action = rule["access"]
                    if not isinstance(action, dict) or action.get("name") != "Undefined":
                        continue
                    condition = rule["condition"]
                    if "FEAT_XS" in str(condition):
                        conditional_undef.append(condition)
                assert len(conditional_undef) == int(entry["asmvalue"].endswith("NXS")), entry
                allowed = 0
                for mask in range(128):
                    features = {"FEAT_AA64"} | {
                        feature for bit, feature in enumerate(FEATURES) if mask >> bit & 1
                    }
                    if (evaluate_feature(register["condition"], features)
                            and evaluate_feature(accessor["condition"], features)
                            and not any(evaluate_feature(c, features) for c in conditional_undef)):
                        allowed |= 1 << mask
                selectors[word] = (name[4:], entry["asmvalue"], allowed)
    return selectors


def read_operation_rules(sysreg_path, isa_path, selectors):
    with tarfile.open(isa_path) as archive:
        shared = ET.parse(archive_member(archive, "/shared_pseudocode.xml"))
    functions = {
        node.attrib["name"].rsplit("/", 1)[-1]: "".join(node.itertext())
        for node in shared.iter("ps") if node.attrib.get("name", "").startswith("aarch64/")
    }
    rules = {}
    with tarfile.open(sysreg_path) as archive:
        for _, (mnemonic, token, _) in selectors.items():
            path = f"/AArch64-{mnemonic.lower()}-{token.removesuffix('NXS').lower()}.xml"
            if path in rules:
                continue
            document = ET.parse(archive_member(archive, path))
            code = "\n".join("".join(node.itertext()) for node in document.findall(".//pstext"))
            scopes = re.findall(r"\bBroadcast_(NSH|ISH|OSH)\b", code)
            assert scopes and len(set(scopes)) == 1, path
            called = set(re.findall(r"\b(AArch64_TLBIP?_[A-Z0-9]+)\(", code))
            # VMALLS12 can fall back to VMALL from EL2 in host mode.
            if len(called) == 2:
                assert called == {"AArch64_TLBI_VMALLS12", "AArch64_TLBI_VMALL"}
                called.remove("AArch64_TLBI_VMALL")
            function, = called
            helper = functions[function]
            rules[path] = (
                OPERATIONS[function.rsplit("_", 1)[1]], scopes[0],
                "ExcludeXS()" in helper, "AArch64_EffectiveBroadcast(" in helper,
                "TLBIDomains(" in helper, "IsBroadcast_OSHnISH()" in helper,
            )
    return {
        word: rules[f"/AArch64-{mnemonic.lower()}-{token.removesuffix('NXS').lower()}.xml"]
        for word, (mnemonic, token, _) in selectors.items()
    }


def reference_broadcast(scope, el, flags, use_el1, use_domains, use_outer_control):
    el2, tlbid, fb, fnb, excludes_inner, exceeds_width = (
        bool(flags >> bit & 1) for bit in range(6)
    )
    if use_el1 and el == 1:
        if tlbid:
            override = {
                (True, False, "NSH"): "F",
                (False, True, "ISH"): "L",
                (True, True, "ISH"): "C",
            }.get((fb, fnb, scope))
            if override is not None:
                return override
        elif el2 and fb and scope == "NSH":
            return "F"
    if scope == "OSH" and (use_outer_control and excludes_inner or use_domains and exceeds_width):
        return "X"
    return {"NSH": "L", "ISH": "I", "OSH": "O"}[scope]


def check_ordering_witnesses(forms):
    # Model the completed invalidation and the in-flight access on the same PE.
    # nXS selects which issue-time accesses must drain by completion.
    retire, inflight = z3.Ints("tlbi_completed tlbi_inflight_complete")
    xs = z3.Bool("tlbi_inflight_xs")
    solver = z3.Solver()
    for word, el, fnxs, nxs_wait in [
        (0xd5088320, 1, 0, False), (0xd5088320, 1, 1, True),
        (0xd5089320, 1, 0, True), (0xd50c8020, 2, 1, False),
        (0xd54c9020, 2, 0, True),
    ]:
        restricted = bool(int(forms[word][-2], 16) >> (2 * el + fnxs) & 1)
        completion = z3.Implies(
            z3.Not(xs) if restricted else z3.BoolVal(True), inflight <= retire)
        assert solver.check(xs, completion, retire < inflight) == (
            z3.sat if nxs_wait else z3.unsat), hex(word)
        assert solver.check(z3.Not(xs), completion, retire < inflight) == z3.unsat, hex(word)
    print("Z3 verified 10 late-completion obligations for ordinary, nXS, and hypervisor control")


def check_break_before_make(forms, barriers):
    completions = {
        tuple(map(int, row[1:5])): row[5:]
        for row in csv.reader(barriers) if row[0] == "dsb"
    }
    # EL1 with XS available and FnXS clear. ISHST completes the break store.
    # ISH waits for the scoped maintenance operation before publishing.
    assert completions[0, 10, 1, 1] == [
        "Writes", "Release", "None", "ByHcrxEl2", "All"]
    assert completions[0, 11, 1, 1] == [
        "ReadsAndWrites", "AcquireRelease", "InnerShareable", "ByHcrxEl2", "All"]

    store, issue, invalidate, publish, acquire, lookup = z3.Ints(
        "bbm_break bbm_issue bbm_invalidate bbm_publish bbm_acquire bbm_lookup")
    solver = z3.Solver()
    # PE1 acquires the release publication and performs ISB before using
    # a translation. The attempted stale lookup needs an old, still-valid
    # cached entry. The simplified model has no speculative page walks.
    solver.add(store < issue, issue < invalidate, publish < acquire, acquire < lookup)
    for word, flags, in_cnp, targeted in [
        (0xd5088320, 0, False, True),    # Encoded ISH
        (0xd5088720, 0, False, False),   # Local only
        (0xd5088720, 5, False, True),    # EL2 FB forces ISH
        (0xd5088320, 10, False, False), # TLBID FNB localizes ISH
        (0xd5088320, 14, False, False), # CnP excludes the observer
        (0xd5088320, 14, True, True),   # CnP includes the observer
    ]:
        broadcast = forms[word][-1][64 + flags]
        included = broadcast in "IF" or broadcast == "C" and in_cnp
        with_maintenance_completion = [invalidate < publish] if included else []
        assert solver.check(lookup < invalidate, *with_maintenance_completion) == (
            z3.unsat if targeted else z3.sat), (hex(word), flags, in_cnp)
    print("Z3 verified 6 two-PE break-before-make obligations for the compiled barrier scopes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aarchmrs")
    parser.add_argument("sysreg_xml")
    parser.add_argument("isa_xml")
    parser.add_argument("compiled", type=argparse.FileType("r", encoding="utf-8-sig"))
    parser.add_argument("--barriers", type=argparse.FileType("r", encoding="utf-8-sig"))
    args = parser.parse_args()
    selectors = read_selectors(args.aarchmrs)
    rules = read_operation_rules(args.sysreg_xml, args.isa_xml, selectors)
    forms, words = {}, {}
    for tag, word_text, *row in csv.reader(args.compiled):
        word = int(word_text, 16)
        if tag == "word":
            assert word not in words
            words[word] = bool(int(row[0]))
        elif tag == "form":
            assert word not in forms
            forms[word] = row
        else:
            raise ValueError(f"Unknown observation {tag}")
    expected_words = {
        0xd5088000 | pair | nxs | op1 << 16 | crm_op2 << 5 | rt
        for pair, nxs, op1, crm_op2, rt in product(
            (0, PAIR), (0, NXS), range(8), range(128), range(32))
    }
    assert set(words) == expected_words
    assert set(forms) == set(selectors)
    for word, accepted in words.items():
        rt = word & 31
        invalid_pair = bool(word & PAIR and rt & 1 and rt != 31)
        assert accepted == ((word & ~31) in selectors and not invalid_pair), hex(word)
    for word, (_, token, gate) in selectors.items():
        name, operation, scope, domains, observed_gate, completion, broadcasts = forms[word]
        expected, aslscope, apply_fnxs, apply_el1, use_domains, use_outer = rules[word]
        assert name == token.removesuffix("NXS"), hex(word)
        assert operation == expected, hex(word)
        assert scope == {"NSH": "Local", "ISH": "InnerShareable", "OSH": "OuterShareable"}[aslscope]
        assert bool(int(domains)) == use_domains, hex(word)
        assert int(observed_gate, 16) == gate, (hex(word), token)
        assert int(completion, 16) == (0xff if word & NXS else 8 if apply_fnxs else 0), hex(word)
        assert broadcasts == "".join(
            reference_broadcast(aslscope, el, flags, apply_el1, use_domains, use_outer)
            for el, flags in product(range(4), range(64))
        ), hex(word)
    print(f"Arm comparison covered {len(words)} words, {sum(words.values())} checked lifts "
          f"across {len(forms)} selectors, "
          f"{len(forms) * 128} feature checks and {len(forms) * 256} broadcast inputs")
    check_ordering_witnesses(forms)
    if args.barriers:
        check_break_before_make(forms, args.barriers)


if __name__ == "__main__":
    main()
