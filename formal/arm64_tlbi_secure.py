#!/usr/bin/env python3
"""Verify Secure EL1&0 broadcast effects using Arm AARCHMRS and IHI 0070 G.b."""

import argparse
import csv
import pathlib
import re
from itertools import product

import z3
from pypdf import PdfReader

import arm64_tlbi_access as arm_access
from arm64_tlbi_contracts import read_operation_rules


FORMS = ("all", "vmall", "nxs", "fnxs", "va", "vaa", "asid", "range", "ipa", "both", "dirty", "local")
TAGS = (None, 0, 1, 44, 45, 48, 0x12c, 0x12d)
SHAPES = tuple(product(range(3), TAGS, (False, True)))


def spec_smmu(path):
    pdf = PdfReader(path)

    def pages(*indices):
        return " ".join(" ".join(pdf.pages[p].extract_text() for p in indices).split())

    participation = pages(117, 118)
    assert "Support for broadcast invalidation is indicated by SMMU_IDR0.BTM" in participation
    assert "permitted but not required to ignore broadcast TLB invalidation" in participation
    assert "must affect the implemented stages and ignore any unimplemented stage" in participation
    assert "CD.ASET does not affect the invalidation of stage 2 translation" in participation
    assert re.search(r"V\s?A\{L\}ExIS and ASIDExIS", participation)
    secure = pages(119, 120)
    assert "ALLE1" in secure and "supplied VMID" in secure
    assert "interpreted as though they have VMID 0" in secure
    assert "scope of stage 1 and VMID == 0" in secure
    assert "SMMU TLB entries are not required to be affected" in secure
    wildcard = pages(446, 447)
    known_id_slices = {int(value, 2): int(low) for value, low in
                       re.findall(r"0b([01]{3}) TLB invalidations match VMID\[N:(\d+)\]", wildcard)}
    assert set(known_id_slices) == {1, 2, 3, 4}
    assert "All other values are reserved, and behave as 0b000" in wildcard
    ordering = pages(123, 124).replace("TLBInXS", "TLBI nXS")
    assert "the XS attribute for cached translations is 0" in ordering
    assert "effects of the nXS qualifier" in ordering
    assert "requirements for previously-received TLBI nXS operations are complete" in ordering
    assert "requirements for previously-received TLBI and TLBI nXS operations are complete" in ordering
    assert "CR2.PTM == 0" in ordering
    return known_id_slices


def secure_vmid_operand(tree):
    for action in arm_access.descendants(tree):
        if not action.get("name", "").startswith(("AArch64_TLBI_", "AArch64_TLBIP_")):
            continue
        args = action["arguments"]
        if any(n.get("value") == "Regime_EL10" for n in args) and any(n.get("name") == "VMID" for n in args):
            return True
    return False


def pe_expected(mode, token, tree, scope):
    secure, issuer_has_sel2 = bool(mode & 1), bool(mode & 2)
    flags = [issuer_has_sel2] + [False] * (len(arm_access.FLAGS) - 1)
    config = arm_access.controls(3, token, True, flags)
    access = arm_access.reference(tree, token, config, flags,
                                  lambda a: ord(arm_access.result(a, token)), ord("U"))
    if chr(z3.simplify(access).as_long()) not in ("E", "S"):
        return ("-", 0, 0)
    filtered = secure and secure_vmid_operand(tree)
    masks = []
    for restricted in (False, True):
        compatible = 0
        for peer, (peer_in_sel2, is_member, _, outer, inner, issuer) in enumerate(
                product((False, True), repeat=6)):
            reached = {"NSH": False, "ISH": inner, "OSH": outer}[scope]
            if issuer or (reached and (not restricted or is_member) and
                          (not filtered or issuer_has_sel2 == peer_in_sel2)):
                compatible |= 1 << peer
        masks.append(compatible)
    return ({"NSH": "Local", "ISH": "InnerShareable", "OSH": "OuterShareable"}[scope], *masks)


def smmu_expected(form, sender, vmid, flags, vmw, wildcards):
    btm, ptm, ptm_accepts, s1, sel2, wide, wildcard_enabled = (
        bool(flags & (1 << bit)) for bit in range(7))
    if not btm or ptm and not ptm_accepts or form in ("local", "dirty"):
        return 0, 0, 0
    if sender and not sel2 and form != "all":
        return 0, 0, 0
    if form == "ipa":
        if not (sender and sel2):
            return 0, 0, 0
        stages = {1}
    elif form == "all" or form == "both" and sender:
        stages = {0, 1, 2}
    else:
        stages = {0, 2}
    supported = {stage for stage, supported in enumerate((s1, sel2, s1 and sel2)) if supported}
    stages &= supported
    if not stages:
        return 0, 0, 0

    compare_vmid = vmid if sender else 0
    wildcard_bits = wildcards.get(vmw, 0) if wildcard_enabled else 0
    evicted = 0
    for index, (stage, tag, private) in enumerate(SHAPES):
        if stage not in stages or (private and form in ("va", "asid", "range")):
            continue
        if form != "all":
            if not sel2 and tag is not None:
                continue
            if sel2:
                limit = 2 ** (16 if wide else 8)
                group = 2 ** wildcard_bits
                if (tag is None or max(compare_vmid, tag) >= limit or
                        compare_vmid // group != tag // group):
                    continue
        evicted |= 1 << index
    order = 4 if ptm else 7 if form in ("nxs", "fnxs") else 5
    return order, evicted, 0


def check_ordering(policies, smmu):
    issued, finished, dsb, publish, acquire, lookup = z3.Ints(
        "secure_tlbi secure_eviction secure_dsb secure_release secure_acquire secure_lookup")
    solver = z3.Solver()
    solver.add(issued <= finished, issued < dsb, dsb < publish, publish < acquire, acquire < lookup)

    def stale_allowed(wait, evicted):
        barriers = [finished <= dsb] if wait else []
        can_use_old = [lookup < finished] if evicted else []
        return solver.check(*barriers, *can_use_old)

    pe_witnesses = [
        ((0, 0, 0, 0, 0), False),  # Both PEs use untagged Secure EL1&0.
        ((0, 1, 1, 44, 0), False),
        ((0, 1, 0, 0, 0), True),   # Mixed EEL2, architectural minimum.
        ((0, 0, 1, 0, 0), True),
        ((1, 0, 0, 0, 0), True),   # Local instruction on a remote peer.
    ]
    for key, stale in pe_witnesses:
        required, evicted = policies[key]
        assert stale_allowed(required, evicted) == (z3.sat if stale else z3.unsat)

    tagged_zero = (0, 0, False)
    tagged_one = (0, 1, False)
    candidates = [
        ("vmall", 0, 44, 25, 0, tagged_zero, 1, False), # VMID zero despite issuer input.
        ("vmall", 0, 44, 25, 0, tagged_one, 1, True),
        ("vmall", 0, 44, 89, 1, tagged_one, 1, False), # VMID wildcard.
        ("vmall", 0, 44, 89, 5, tagged_one, 1, True),  # Reserved VMW behaves as 0.
        ("vmall", 0, 44, 25, 0, tagged_zero, 2, True), # DSB nXS after ordinary TLBI.
        ("nxs", 0, 44, 25, 0, tagged_zero, 2, False),
        ("fnxs", 1, 0, 25, 0, tagged_zero, 2, False),
        ("nxs", 0, 44, 31, 0, tagged_zero, 1, True),   # Optional delivery, PTM set.
        ("va", 0, 44, 25, 0, (0, 0, True), 1, True),  # Non-shared ASID.
        ("vaa", 0, 44, 25, 0, (0, 0, True), 1, False),
    ]
    for form, sender, vmid, flags, vmw, shape, dsb_kind, stale in candidates:
        order, mask, _ = smmu[form, sender, vmid, flags, vmw]
        evicts = bool(mask & (1 << SHAPES.index(shape)))
        assert stale_allowed(order & dsb_kind, evicts) == (z3.sat if stale else z3.unsat), form
    return len(pe_witnesses) + len(candidates)


def check_qemu(path, policy):
    logs = sorted(path.glob("tlbi-secure-qemu-*.txt"))
    assert logs
    narrower = optional = no_btm = 0
    for log in logs:
        observed = {key: int(value, 16) for key, value in
                    (line.split("=", 1) for line in log.read_text().splitlines())}
        config = observed["config"]
        sender, target, local = (int(bool(config & 1 << bit)) for bit in range(3))
        assert observed["issuer.eel2"] == sender and observed["receiver.eel2"] == target
        assert observed["sel2"] or (sender == target == 0)
        assert observed["receiver.warm"] == 0x55
        faulted = observed["receiver.trap"] == 0x26
        assert observed["receiver.trap"] in (0, 0x26)
        assert observed["receiver.value"] == (0 if faulted else 0x55)
        _, minimum = policy[local, sender, target, 0, 0]
        _, extended = policy[local, sender, target, 0, 1]
        assert min(minimum, extended) <= faulted <= max(minimum, extended), log
        narrower += minimum == faulted
        optional += minimum != faulted
        no_btm += not observed["smmu.idr0"] & (1 << 5)
    print(f"QEMU matched {narrower} minimum and {optional} optional PE outcomes across {len(logs)} runs")
    print(f"The QEMU System MMU had BTM clear in {no_btm} of those runs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("aarchmrs", "isa", "sysreg", "smmu_pdf", "compiled"):
        parser.add_argument(name, type=pathlib.Path)
    parser.add_argument("--qemu", type=pathlib.Path)
    args = parser.parse_args()
    selectors, access, _, _, _ = arm_access.read_arm(args.aarchmrs, args.isa, args.sysreg)
    operations = read_operation_rules(args.sysreg, args.isa, selectors)
    wildcards = spec_smmu(args.smmu_pdf)
    pe, policy, smmu = set(), {}, {}
    with args.compiled.open(newline="") as stream:
        for category, *row in csv.reader(stream):
            if category == "pe":
                word, mode, scope, plain, restricted = row
                word, mode = int(word, 16), int(mode)
                assert (word, mode) not in pe
                observed = scope, int(plain, 16), int(restricted, 16)
                expected = pe_expected(mode, selectors[word][1], access[word], operations[word][1])
                assert observed == expected, (hex(word), mode, observed, expected)
                pe.add((word, mode))
            elif category == "policy":
                *key, required, effect = map(int, row)
                local, sender, target, vmid, optional = key
                wanted = not local and sender == target
                evicted = wanted or (not local and optional and (not sender or vmid == 0))
                assert (required, effect) == (wanted, evicted)
                assert tuple(key) not in policy
                policy[tuple(key)] = required, effect
            elif category == "smmu":
                form, sender, vmid, flags, vmw, wait, evict, write = row
                key = (form, int(sender), int(vmid), int(flags), int(vmw))
                assert key not in smmu
                observed = int(wait), int(evict, 16), int(write, 16)
                expected = smmu_expected(*key, wildcards)
                assert observed == expected, (key, observed, expected)
                smmu[key] = observed
            else:
                raise ValueError(category)
    assert pe == set(product(selectors, range(4)))
    assert policy.keys() == set(product(range(2), range(2), range(2), (0, 44), range(2)))
    assert smmu.keys() == set(product(FORMS, range(2), (0, 44, 0x12c), range(128), range(8)))
    print(f"Verified {len(pe) * 128} PE recipient and {len(smmu)} SMMU configuration cases")
    print(f"Verified {len(smmu) * len(SHAPES)} SMMU cache outcomes")
    print(f"Z3 verified {check_ordering(policy, smmu)} Secure broadcast ordering obligations")
    if args.qemu:
        check_qemu(args.qemu, policy)


if __name__ == "__main__":
    main()
