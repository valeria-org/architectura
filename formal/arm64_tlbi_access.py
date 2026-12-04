#!/usr/bin/env python3
"""Verify compiled AArch64 TLBI access against Arm's ordered permission rules."""

import argparse
import csv
import json
import pathlib
import re
import tarfile
import xml.etree.ElementTree as ET
from functools import lru_cache

import z3

from arm64_tlbi_contracts import FEATURES, PAIR, archive_member, read_selectors


OUTCOMES = "UNTSXE"
EL_CASES = (1, 8192, 32, 32)
FLAGS = z3.Bools(" ".join(f"control{bit}" for bit in range(13)))


def register_fields(archive, name):
    root = ET.parse(archive_member(archive, f"/AArch64-{name.lower()}.xml"))
    return {f.findtext("field_name"): int(f.findtext("field_lsb"))
            for f in root.findall(".//field")
            if f.findtext("field_lsb") is not None}


def read_arm(arch, isa, registers):
    with tarfile.open(arch) as archive:
        rows = json.load(archive_member(archive, "Registers.json"))
    selectors = read_selectors(arch)
    rules = {}
    for row in rows:
        for accessor in row["accessors"] or ():
            name = accessor.get("name")
            if name not in ("A64.TLBI", "A64.TLBIP"):
                continue
            for entry in accessor["encoding"]:
                word = 0xd5000000 | (PAIR if name == "A64.TLBIP" else 0)
                for field, offset in (("op0", 19), ("op1", 16), ("CRn", 12), ("CRm", 8), ("op2", 5)):
                    word |= int(entry["encodings"][field]["value"].strip("'"), 2) << offset
                rules[word] = accessor["access"]["access"]
    assert rules.keys() == selectors.keys()
    with tarfile.open(registers) as archive:
        fgt = register_fields(archive, "HFGITR_EL2")
        hcr = register_fields(archive, "HCR_EL2")
        hcrx = register_fields(archive, "HCRX_EL2")
        mmfr2 = ET.parse(archive_member(archive, "/AArch64-id_aa64mmfr2_el1.xml"))
        evt = next(field for field in mmfr2.findall(".//field")
                   if field.findtext("field_name") == "EVT" and field.findtext("field_lsb") == "56")
        assert "FEAT_EVT2" in "".join(evt.itertext()) and "TTLBIS" in "".join(evt.itertext())
    assert [hcr[name] for name in ("TTLB", "TTLBIS", "TTLBOS")] == [25, 54, 55]
    assert [hcrx[name] for name in ("NVnTTLB", "NVnTTLBIS", "NVnTTLBOS", "FGTnXS")] == [32, 33, 34, 4]
    with tarfile.open(isa) as archive:
        shared = ET.parse(archive_member(archive, "/shared_pseudocode.xml"))
    functions = {n.get("name", "").rsplit("/", 1)[-1]: "".join(n.itertext())
                 for n in shared.iter("ps")}
    syndrome = functions["AArch64_SystemAccessTrapSyndrome"]
    iss = {}
    for ec, next_ec in ((0x14, 0x18), (0x18, 0x19)):
        code = syndrome.split(f"when 0x{ec:x} =>")[1].split(f"when 0x{next_ec:x} =>")[0]
        fields = re.findall(r"iss\[(\d+)(?::(\d+))?\]\s*= instr\[(\d+)(?::(\d+))?\]", code)
        assert len(fields) == 7
        iss[ec] = [(int(c or h), int(d or s), int(s) - int(d or s) + 1)
                   for h, c, s, d in fields]
    assert "return regime == Regime_EL10 && EL2Enabled();" in functions["UseVMID"]
    return selectors, rules, fgt, iss, functions


def descendants(node):
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from descendants(value)
    elif isinstance(node, list):
        for value in node:
            yield from descendants(value)


def fgt_field(rules):
    fields = {n["value"]["field"] for n in descendants(rules)
              if n.get("_type") == "Types.Field" and n["value"]["name"] == "HFGITR_EL2"}
    assert len(fields) <= 1
    return next(iter(fields), None)


def controls(el, token, full, flags):
    b = flags.__getitem__
    suffix = re.search("(IS|OS)$", token.removesuffix("NXS"))
    suffix = suffix[0] if suffix else ""
    features = {name: full for name in FEATURES}
    features.update(FEAT_AA64=True, FEAT_NV3=True, FEAT_FGT=b(7),
                    FEAT_HCX=b(8), FEAT_S1POE2=True)
    fields = {
        ("HCR_EL2", "TTLB"): b(1),
        ("HCR_EL2", "TTLBIS"): z3.And(b(2), b(12)) if suffix == "IS" else False,
        ("HCR_EL2", "TTLBOS"): z3.And(b(2), b(12)) if suffix == "OS" else False,
        ("HCRX_EL2", "FGTnXS"): b(10),
        ("SCR_EL3", "FGTEn"): True,
        ("NVHCR_EL2", "TGE"): b(5),
        ("HCRX_EL2", "NVnTTLB" + suffix): b(3),
    }
    return features, fields, el


def predicate(node, config, flags):
    features, fields, el = config
    b = flags.__getitem__
    match node["_type"]:
        case "AST.Bool" | "AST.Integer" | "AST.Identifier":
            return node["value"]
        case "Values.Value":
            return {"'1'": True, "'0'": False, "'xx1'": True}[node["value"]]
        case "AST.Set":
            values = node["values"]
            assert len(values) == 1
            return predicate(values[0], config, flags)
        case "AST.DotAtom":
            path = ".".join(n["value"] for n in node["values"])
            return {"PSTATE.EL": f"EL{el}", "FGDTState.E0": z3.And(el == 3, b(1))}[path]
        case "Types.Field":
            key = node["value"]["name"], node["value"]["field"]
            return b(6) if key[0] == "HFGITR_EL2" else fields[key]
        case "AST.UnaryOp":
            assert node["op"] == "!"
            return z3.Not(predicate(node["expr"], config, flags))
        case "AST.BinaryOp":
            left = predicate(node["left"], config, flags)
            right = predicate(node["right"], config, flags)
            return {"&&": z3.And, "||": z3.Or, "==": lambda a, b: a == b,
                    "IN": lambda a, b: a == b}[node["op"]](left, right)
        case "AST.Function":
            name = node["name"]
            args = [predicate(n, config, flags) for n in node["arguments"]]
            if name == "IsFeatureImplemented":
                return features[args[0]]
            if name == "ValidSecurityStateAtEL":
                return z3.Not(b(2)) if args[0] != "EL3" else True
            return {
                "EffectivelyAtEL0InHost": False,
                "EffectivelyAtEL0NotInHost": el == 0,
                "EL2Enabled": b(0), "HaveEL": True, "IsHCRXEL2Enabled": b(9),
                "EffectiveHCR_EL2_NVx": z3.And(b(0), b(11)),
                "EffectiveHCRX_EL2_NVTGE": b(4),
            }[name]
        case _:
            raise ValueError(node)


def result(action, token):
    if action["_type"] == "AST.Return":
        return "N"
    name = action["name"]
    if name == "Undefined":
        return "U"
    if name == "AArch64_SystemAccessTrap":
        return {"EL2": "T", "EL3": "X"}[action["arguments"][0]["value"]]
    assert name.startswith(("AArch64_TLBI_", "AArch64_TLBIP_"))
    return "S" if token.startswith("VMALLS12") and name == "AArch64_TLBI_VMALL" else "E"


def reference(rules, token, config, flags, leaf, fallback):
    for rule in reversed(rules):
        action = rule["access"]
        yes = (reference(action, token, config, flags, leaf, fallback) if isinstance(action, list)
               else leaf(action))
        fallback = z3.If(predicate(rule["condition"], config, flags), yes, fallback)
    return fallback


def context_for(action, token, flags, functions):
    out = result(action, token)
    if out not in ("E", "S"):
        return ord("-")
    if token.startswith(("RPA", "PAALL")):
        return ord("G")
    helper = functions[action["name"]]
    regimes = [n["value"] for n in action["arguments"]
               if str(n.get("value", "")).startswith("Regime_")]
    base, = regimes
    regime = {"Regime_EL10": 0, "Regime_EL2": 2, "Regime_EL3": 4}[base]
    security = 3 if base == "Regime_EL3" else 0
    redirect = re.findall(r"(?:if|elsif) (.+?) then\s*regime = Regime_EL20;", helper)
    conditions = {
        "ELIsInHost(EL0)": flags[3],
        "regime == Regime_EL10 && ELIsInHost(EL0)": z3.And(regime == 0, flags[3]),
        "regime == Regime_EL2 && ELIsInHost(EL2)": z3.And(regime == 2, flags[4]),
    }
    selected = z3.If(z3.Or(*(conditions[c] for c in redirect)), 1, regime)
    vmid = re.search(r"r.use_vmid\s*= (.*?);", helper)
    if vmid is None:
        assert action["name"] == "AArch64_TLBI_ALL"
        use_vmid = False
    else:
        value = vmid[1]
        assert value in ("TRUE", "UseVMID(regime)")
        use_vmid = True if value == "TRUE" else z3.And(selected == 0, flags[0])
    return ord("A") + 8 * selected + 2 * security + z3.If(use_vmid, 1, 0)


@lru_cache(maxsize=16384)
def observed_expression(table, bit=0):
    if all(value == table[0] for value in table):
        return z3.IntVal(ord(table[0]))
    return z3.If(FLAGS[bit], observed_expression(table[1::2], bit + 1),
                 observed_expression(table[::2], bit + 1))


def compare_expression(spec, compiled, proved):
    spec, compiled = z3.simplify(spec), z3.simplify(compiled)
    pair = spec.sexpr(), compiled.sexpr()
    if pair in proved:
        return
    solver = z3.Solver()
    solver.add(spec != compiled)
    assert solver.check() == z3.unsat, (spec, compiled, solver.model())
    proved.add(pair)


def syndrome_for(word, iss):
    ec = 0x14 if word & PAIR else 0x18
    result = ec << 26 | 1 << 25
    for dest, source, width in iss[ec]:
        result |= (word >> source & ((1 << width) - 1)) << dest
    return result


def qemu_logs(path, syndromes):
    local, inner, nested = 0xd5088727, 0xd5088327, 0xd50c871f
    logs = sorted(path.glob("tlbi-access-qemu-*.txt"))
    assert logs
    counts = dict(base=0, evt2=0, xs=0, fgt=0, nv=0)
    for log in logs:
        entries = {name: int(value, 16) for name, value in
                   (line.split("=") for line in log.read_text().splitlines())}
        evt2 = entries["evt"] == 2
        expected = {"clear.local": 0, "coarse.local": syndromes[local],
                    "coarse.inner": syndromes[inner], "scoped.local": 0,
                    "scoped.inner": syndromes[inner] if evt2 else 0}
        counts["base"] += 1
        counts["evt2"] += evt2
        if entries["xs"]:
            expected["scoped.nxs"] = syndromes[inner | 0x1000] if evt2 else 0
            counts["xs"] += 1
        if entries["fgt"]:
            expected.update({"fine.local": 0, "fine.inner": syndromes[inner]})
            counts["fgt"] += 1
        if entries["nv"]:
            expected.update({"nested.alle2": syndromes[nested], "nested.local": 0})
            counts["nv"] += 1
        ids = {feature: entries[feature] for feature in ("evt", "xs", "fgt", "nv")}
        assert entries == expected | ids, (log, expected, entries)
    print("QEMU models matched: " + ", ".join(f"{key}={value}" for key, value in counts.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("aarchmrs", "isa", "sysreg", "compiled"):
        parser.add_argument(name, type=pathlib.Path)
    parser.add_argument("--qemu", type=pathlib.Path)
    args = parser.parse_args()
    selectors, rules, fgt, iss, functions = read_arm(args.aarchmrs, args.isa, args.sysreg)
    proved, access_keys, contexts, bits, syndromes = set(), set(), set(), set(), {}
    with args.compiled.open(newline="") as stream:
        for what, word_hex, *row in csv.reader(stream):
            word = int(word_hex, 16)
            mnemonic, token, profiles = selectors[word & ~31]
            tree = rules[word & ~31]
            match what:
                case "bit":
                    field = fgt_field(tree)
                    assert int(row[0]) == (fgt[field] if field else -1), token
                    bits.add(word)
                case "esr":
                    value, = row
                    syndromes[word] = int(value, 16)
                    assert syndromes[word] == syndrome_for(word, iss)
                case "context" | "access":
                    el, data, *base = row
                    el = int(el)
                    assert len(data) == EL_CASES[el]
                    config = controls(el, token, True, FLAGS)
                    if what == "access":
                        access_keys.add((word, el))
                        spec = reference(tree, token, config, FLAGS,
                                         lambda a: ord(result(a, token)), ord("U"))
                        reduced, = base
                        assert set(data + reduced) <= set(OUTCOMES)
                        for flag_value, observed in zip([0, len(data) - 1], reduced, strict=True):
                            booleans = [bool(flag_value >> bit & 1) for bit in range(len(FLAGS))]
                            base_config = controls(el, token, False, booleans)
                            expected = (reference(tree, token, base_config, booleans,
                                                  lambda a: ord(result(a, token)), ord("U"))
                                        if profiles & 1 else z3.IntVal(ord("U")))
                            assert z3.simplify(expected).as_long() == ord(observed), (token, el, reduced)
                    else:
                        contexts.add((word, el))
                        spec = reference(tree, token, config, FLAGS,
                                         lambda a: context_for(a, token, FLAGS, functions), ord("-"))
                    limit = (len(data) - 1).bit_length()
                    fixed = [(flag, z3.BoolVal(False)) for flag in FLAGS[limit:]]
                    if fixed:
                        spec = z3.substitute(spec, fixed)
                    try:
                        compare_expression(spec, observed_expression(data), proved)
                    except AssertionError as error:
                        raise AssertionError((what, mnemonic, token, el, error)) from error
                case _:
                    raise ValueError(what)
    assert bits == selectors.keys()
    assert access_keys == {(word, el) for word in selectors for el in range(4)}
    assert contexts == {(word, el) for word in selectors for el in (0, 2, 3)}
    assert syndromes.keys() == {word | rt for word in selectors for rt in range(32)
                                if not word & PAIR or not rt & 1 or rt == 31}
    print(f"Verified {len(bits)} selector predicates and {len(syndromes)} encoded trap syndromes")
    print(f"Z3 proved equivalence for {len(proved)} distinct access or regime formulas "
          f"over {len(access_keys)} selector/EL cases")
    if args.qemu:
        qemu_logs(args.qemu, syndromes)


if __name__ == "__main__":
    main()
