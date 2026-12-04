#!/usr/bin/env python3
"""Verify canonical AdvSIMD structure accesses and their sequential fault traces."""

import argparse
import re
import subprocess
import tarfile
import xml.etree.ElementTree as ET
from itertools import product
from pathlib import Path

import z3
from pypdf import PdfReader

from arm64_tlbi_contracts import archive_member


MULTIPLE = {7: 1, 10: 2, 6: 3, 2: 4, 8: 2, 4: 3, 0: 4}


def verify_arm(archive, manual):
    with tarfile.open(archive) as source:
        pages = [f"{op}{registers}_advsimd_{form}"
                 for op, registers, form in product(("ld", "st"), range(1, 5), ("mult", "sngl"))]
        pages += [f"ld{registers}r_advsimd" for registers in range(1, 5)]
        for name in pages:
            page = ET.parse(archive_member(source, f"/{name}.xml"))
            operation = next(ps for ps in page.iter("ps") if ps.get("secttype") == "Operation")
            text = " ".join("".join(operation.find("pstext").itertext()).split())
            assert "AArch64_CheckFPAdvSIMDEnabled()" in text
            assert "CheckSPAlignment()" in text
            assert "eaddr = AddressIncrement(address, offs, accdesc)" in text
            assert "offs = offs + ebytes" in text
            if name.endswith("_mult"):
                assert text.index("for r = 0 to rpt - 1") < text.index("for e = 0 to elements - 1")
                assert text.index("for e = 0 to elements - 1") < text.index("for s = 0 to selem - 1")
            assert text.index("if wback") > text.rindex("offs = offs + ebytes")
    pdf = PdfReader(manual)
    precise = re.sub(r"\s+", "", pdf.pages[7213].extract_text() + pdf.pages[7214].extract_text())
    assert "RTNVSL" in precise and "thevaluesinregistersormemoryaffectedbytheinstructioncanbeUNKNOWN" in precise
    assert "themselves,generateexceptionsordebugevents" in precise
    assert ("Iftheinstructionwasaloadthatdoesnotloadthebaseaddressregisterortheoffsetregister,"
            "thenthedestinationregistersbecomeUNKNOWN.") in precise


def geometry(word):
    q, size = word >> 30 & 1, word >> 10 & 3
    if not word & (1 << 24):
        opcode = word >> 12 & 15
        interleave = opcode in {8, 4, 0}
        return MULTIPLE[opcode], (8 << q) >> size, 1 << size, interleave, None, False
    registers = ((word >> 13 & 1) << 1 | (word >> 21 & 1)) + 1
    scale, s = word >> 14 & 3, word >> 12 & 1
    if scale == 3:
        return registers, (8 << q) >> size, 1 << size, False, None, True
    if scale == 0:
        lane = q * 8 + s * 4 + size
    elif scale == 1:
        lane = q * 4 + s * 2 + (size >> 1)
    elif size == 0:
        lane = q * 2 + s
    else:
        scale, lane = 3, q
    return registers, 1, 1 << scale, False, lane, False


def encoding_corpus():
    # Include vector register-list wrap, SP on the successful flat path,
    # and both immediate and independent register post-index forms.
    address_forms = ((0, 0, 2, 0), (1, 31, 2, 30), (1, 3, 2, 31), (1, 31, 31, 0))
    for load, q, size, opcode in product(range(2), range(2), range(4), MULTIPLE):
        if opcode in {8, 4, 0} and not q and size == 3:
            continue
        for post, rm, rn, rt in address_forms:
            yield (0x0C000000 | q << 30 | post << 23 | load << 22 | rm << 16
                   | opcode << 12 | size << 10 | rn << 5 | rt)
    for load, q, r, opcode, s, size in product(range(2), range(2), range(2), range(8), range(2), range(4)):
        scale = opcode >> 1
        if scale == 1 and size & 1 or scale == 2 and (size & 2 or (size & 1 and s)):
            continue
        if scale == 3 and (not load or s):
            continue
        for post, rm, rn, rt in address_forms:
            yield (0x0D000000 | q << 30 | post << 23 | load << 22 | r << 21 | rm << 16
                   | opcode << 13 | s << 12 | size << 10 | rn << 5 | rt)


def elements(word):
    registers, lanes, width, interleave, indexed, replicate = geometry(word)
    if indexed is not None:
        return width, [(r, indexed) for r in range(registers)]
    if replicate:
        return width, [(r, 0) for r in range(registers)]
    if interleave:
        return width, [(r, lane) for lane, r in product(range(lanes), range(registers))]
    return width, list(product(range(registers), range(lanes)))


def initial_vector(reg):
    return bytes((16 * reg + lane + 1) & 255 for lane in range(16))


def expected(word, initial):
    registers, lanes, width, _, indexed, replicate = geometry(word)
    _, members = elements(word)
    vectors = [bytearray(initial_vector((word + r) & 31)) for r in range(4)]
    load = bool(word & (1 << 22))
    memory = bytearray(range(0x80 + initial, 0x80 + initial + 64))
    if load and indexed is None:
        for vector in vectors[:registers]:
            vector[lanes * width :] = bytes(16 - lanes * width)
    accesses = []
    for index, (r, lane) in enumerate(members):
        offset = index * width
        if load:
            data = memory[offset : offset + width]
            if replicate:
                vectors[r][: lanes * width] = data * lanes
            else:
                vectors[r][lane * width : (lane + 1) * width] = data
        else:
            data = vectors[r][lane * width : (lane + 1) * width]
            memory[offset : offset + width] = data
        accesses.append((offset, width, bytes(data)))
    post = bool(word & (1 << 23))
    writeback = (len(members) * width if word >> 16 & 31 == 31 else 73) if post else 0
    return accesses, writeback, b"".join(vectors), memory


def verify_compiled(probe, corpus, native_words):
    queries, wants = [], {}
    for word in sorted(corpus | native_words):
        full, increment, vectors, _ = expected(word, 0)
        # A fault at every scheduled member plus an ordinary completion.
        for fault in range(len(full) + 1):
            key = word, fault
            trace = full[: fault - 1] if fault else full
            where = full[fault - 1][0] if fault else None
            wants[key] = trace, 0 if fault else increment, where, vectors
            queries.append(f"{word:08x} {fault} 0")
    result = subprocess.run([probe], input="\n".join(queries) + "\n", text=True,
                            capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError(result.stderr)
    footprints = set()
    for row in result.stdout.splitlines():
        word, fault, state, writeback, location, observed, registers, footprint = row.split("\t")
        key = int(word, 16), int(fault)
        trace, increment, where, vectors = wants.pop(key)
        assert state == ("fault" if where is not None else "complete"), (key, row)
        assert int(writeback) == increment, (key, row)
        assert (None if location == "-" else int(location)) == where, (key, row)
        memory_kind = "L" if key[0] & (1 << 22) else "S"
        desired = ",".join(f"{memory_kind}:{offset}:{width * 8}:{int.from_bytes(data, 'little'):x}"
                           for offset, width, data in trace)
        assert observed == desired, (key, desired, row)
        if where is not None and memory_kind == "S":
            width, members = elements(key[0])
            assert footprint == f"{key[1] - 1}:{len(members)}:{width * 8}", (key, row)
            footprints.add((width, len(members)))
        elif where is not None and memory_kind == "L":
            count, *_ = geometry(key[0])
            destination_list = ",".join(str((key[0] + register) & 31) for register in range(count))
            assert footprint == destination_list, (key, row)
        else:
            assert footprint == "-", (key, row)
        vector_bytes = b"".join(int(v, 16).to_bytes(16, "little") for v in registers.split(","))
        if where is None:
            assert vector_bytes == vectors, (key, vectors.hex(), row)
    assert not wants, list(wants)[:10]
    return len(queries), footprints


def verify_indexing(corpus):
    arrangements = {(n, lanes, width, interleave)
                    for n, lanes, width, interleave, _, _ in map(geometry, corpus)}
    for n, lanes, width, interleave in arrangements:
        register, lane = z3.Ints("register lane")
        index = lane * n + register if interleave else register * lanes + lane
        got_reg, got_lane = (index % n, index / n) if interleave else (index / lanes, index % lanes)
        base = z3.BitVec("base", 64)
        arm = base + z3.Int2BV(index * width, 64)
        stride = z3.Int2BV(index, 64) * width
        solver = z3.Solver()
        solver.add(register >= 0, register < n, lane >= 0, lane < lanes)
        solver.add(z3.Or(got_reg != register, got_lane != lane, base + stride != arm,
                         index < 0, index >= lanes * n))
        assert solver.check() == z3.unsat, (n, lanes, width, interleave)
    return len(arrangements)


def verify_unknown_bytes(footprints):
    obligations = 0
    for width, count in sorted(footprints):
        # Keep distinct single-copy units within an element when the guest
        # permits a split. The reported failing element does not determine
        # which accessible units of that element or of later elements exist.
        for unit_bytes in sorted({1, width}):
            units = width * count // unit_bytes
            if units < 2:
                continue
            before = [z3.BitVec(f"before_{n}", unit_bytes * 8) for n in range(units)]
            after = [z3.BitVec(f"after_{n}", unit_bytes * 8) for n in range(units)]
            authored = [z3.BitVec(f"store_value_{n}", unit_bytes * 8) for n in range(units)]
            faulting = [z3.Bool(f"fault_{n}") for n in range(units)]
            solver = z3.Solver()
            solver.add(faulting[0])
            solver.add(*(z3.Implies(fault, a == b) for fault, a, b in zip(faulting, after, before)))
            solver.push()
            solver.add(z3.Or(*(z3.And(fault, a != b) for fault, a, b in zip(faulting, after, before))))
            assert solver.check() == z3.unsat
            solver.pop()
            solver.add(z3.Not(faulting[-1]), after[-1] != before[-1], after[-1] != authored[-1])
            assert solver.check() == z3.sat
            obligations += 2
    return obligations


def verify_unknown_registers():
    first, reg = z3.BitVecs("first reg", 5)
    before, selected, loaded = z3.BitVecs("register_before unknown_destination_value loaded", 128)
    simd = z3.Bool("is_simd_register")
    obligations = 0
    for count in range(1, 5):
        explicit_list = z3.And(simd, z3.Or(*(reg == first + i for i in range(count))))
        is_destination = z3.And(simd, z3.ULT(reg - first, count))
        after = z3.If(is_destination, selected, before)
        for impossible in (
            is_destination != explicit_list,
            z3.And(is_destination, after != selected),
            z3.And(z3.Not(is_destination), after != before),
            z3.And(z3.Not(simd), after != before),
        ):
            solver = z3.Solver()
            solver.add(impossible)
            assert solver.check() == z3.unsat
            obligations += 1
        solver = z3.Solver()
        solver.add(is_destination, after != before, after != loaded)
        assert solver.check() == z3.sat
        obligations += 1
    return obligations


def load_fault_observation(word, cut, memory, fvp):
    count, lanes, width, interleave, indexed, replicate = geometry(word)
    vectors = [bytearray(initial_vector((word + index) & 31)) for index in range(4)]
    if not fvp:
        # QEMU TCG promotes contiguous little-endian multiple-structure
        # transfers to 8 bytes. The clearing pass for multiple structures
        # happens after every member; replicate loads write a full register
        # as soon as the source element completes.
        completed_bytes = cut
        if indexed is None and not replicate and not interleave:
            completed_bytes &= ~7
        _, members = elements(word)
        for index, (register, lane) in enumerate(members[: completed_bytes // width]):
            assert register < count
            offset = 64 - cut + index * width
            data = memory[offset : offset + width]
            if replicate:
                vectors[register][:] = data * lanes + bytes(16 - width * lanes)
            else:
                vectors[register][lane * width : (lane + 1) * width] = data
    return b"".join(vectors)


def emulator_records(path, fvp):
    log = path.read_text()
    if fvp:
        assert "FVP_DONE=0" in log
        log = log.split("FVP_BEGIN", 1)[1].split("FVP_DONE=", 1)[0]
        lines = (line for line in log.splitlines() if re.fullmatch(r"[0-9a-f]{16}", line.strip()))
    else:
        lines = (line for line in log.splitlines() if line.strip())
    values = list(map(lambda line: int(line, 16), lines))
    assert values
    assert len(values) % 21 == 0
    for row in range(0, len(values), 21):
        word, cut, esr, far, writeback = values[row : row + 5]
        memory = b"".join(x.to_bytes(8, "little") for x in values[row + 5 : row + 13])
        vectors = b"".join(x.to_bytes(8, "little") for x in values[row + 13 : row + 21])
        yield word, cut, esr, far, writeback, memory, vectors


def verify_emulator(paths, fvp=False):
    comparisons = faults = store_faults = canonical_prefixes = 0
    crossing_elements = written_crossing_elements = 0
    words = set()
    faulting_loads = {}
    initial = bytes(range(0x80, 0xC0))
    guard_page = 0x80401000 if fvp else 0x40401000
    for path in paths:
        for word, cut, esr, far, writeback, memory, vectors in emulator_records(path, fvp):
            words.add(word)
            accesses, increment, vector_result, memory_result = expected(word, 64 - cut)
            extent = sum(width for _, width, _ in accesses)
            load = bool(word & (1 << 22))
            if extent <= cut:
                assert esr == far == 0 and writeback == increment, (path, word, cut, esr)
                assert vectors == vector_result
                assert memory == initial[: 64 - cut] + memory_result[:cut]
            else:
                faults += 1
                assert esr >> 26 == 0x25 and esr & 63 == 7, (path, word, cut, esr)
                assert far == guard_page and writeback == 0
                assert bool(esr & 64) != load
                if load:
                    assert memory == initial
                    assert vectors == load_fault_observation(word, cut, memory, fvp), (path, word, cut)
                    faulting_loads.setdefault((word, cut), set()).add(vectors)
                else:
                    store_faults += 1
                    assert memory[: 64 - cut] == initial[: 64 - cut]
                    for offset, width, data in accesses:
                        if offset + width <= cut:
                            start = 64 - cut + offset
                            assert memory[start : start + width] in (data, initial[start : start + width])
                    crossing = cut % accesses[0][1]
                    if crossing:
                        crossing_elements += 1
                        written_crossing_elements += memory[-crossing:] != initial[-crossing:]
                    canonical_prefixes += memory == initial[: 64 - cut] + memory_result[:cut]
            comparisons += 1
    return (words, comparisons, faults, store_faults, canonical_prefixes,
            faulting_loads, (written_crossing_elements, crossing_elements))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("manual")
    parser.add_argument("probe")
    parser.add_argument("--qemu", type=Path, nargs="*")
    parser.add_argument("--fvp", type=Path, nargs="*")
    args = parser.parse_args()
    verify_arm(args.archive, args.manual)
    emulators = [("QEMU", verify_emulator(args.qemu or ())),
                 ("Arm FVP", verify_emulator(args.fvp or (), fvp=True))]
    words = set().union(*(result[0] for _, result in emulators))
    corpus = set(encoding_corpus())
    cases, footprints = verify_compiled(args.probe, corpus, words)
    checks = verify_indexing(corpus)
    unknown_checks = verify_unknown_bytes(footprints)
    register_checks = verify_unknown_registers()
    print(f"{len(corpus | words):,} decoded forms, {cases:,} reference executions, "
          f"{checks} SMT indexing obligations, {unknown_checks} SMT store-fault obligations "
          f"and {register_checks} SMT load-fault obligations")
    subprocess.run([args.probe, "--fault-cfg"], check=True)
    for emulator, (_, comparisons, faults, store_faults, prefixes, _, crossing) in emulators:
        if comparisons:
            print(f"{comparisons} {emulator} executions, including {faults} translation faults and "
                  f"{prefixes} of {store_faults} store faults with the canonical visible prefix")
            print(f"{emulator} destination profile matched {faults - store_faults} faulting loads")
        written, eligible = crossing
        if eligible:
            print(f"{emulator} changed accessible bytes of the faulting logical store element "
                  f"in {written} of {eligible} page-crossing cases")
    qemu_loads, fvp_loads = (result[-2] for _, result in emulators)
    common = qemu_loads.keys() & fvp_loads.keys()
    differences = sum(qemu_loads[form] != fvp_loads[form] for form in common)
    if common:
        print(f"QEMU and Arm FVP observed different destination values in "
              f"{differences} of {len(common)} faulting load cases")


if __name__ == "__main__":
    main()
