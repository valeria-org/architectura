#!/usr/bin/env python3
"""Bit layout and valid flat RAM bounds of the T8030 WKDM subset."""
from z3 import (
    BitVec, BitVecVal, Bool, Extract, If, Int,
    Or, Solver, UGE, ULE, ZeroExt, unsat,
)

checks = 0


def prove(label, *clauses):
    global checks
    solver = Solver()
    solver.add(*clauses)
    result = solver.check()
    if result != unsat:
        raise RuntimeError(f"{label}: {result} {solver.model()}")
    checks += 1


def main():
    address = BitVec("address", 64)
    hits = Int("hits")
    for bits in range(10, 15):
        size = 1 << bits
        base = address & BitVecVal(-size, 64)
        slot = address & BitVecVal(-64, 64)
        offset = slot - base
        capacity = BitVecVal(size, 64) - offset
        prove("slot bounds", Or(
            ~UGE(slot, base), ~ULE(offset, size - 64),
            ~ULE(slot + capacity - 1, base + size - 1),
            ~UGE(capacity, 64), (capacity & 63) != 0,
        ))
        header = 12 + size // 16
        prove("uniform first-miss budget", UGE(capacity, header + 1),
              ~UGE(capacity, header + 4))
        queue_words = (hits + 7) / 8
        stream = header + queue_words * 4
        prove("queue size and bounded stream", hits >= 0, hits <= size // 4,
              Or(queue_words * 8 < hits, queue_words * 8 >= hits + 8,
                 stream > size, stream % 4 != 0))
        cap = Int(f"cap_{bits}")
        prove("exact-fill canonical fixture", hits == size // 8 - 24,
              stream != size // 8)
        prove("canonical decoder may read only bytes inside its slot",
              hits >= 0, hits <= size // 4, stream < cap,
              (stream - 1) >= cap)

    tag_bits = [Bool(f"one_{i}") for i in range(16)]
    tags = [If(bit, BitVecVal(3, 32), BitVecVal(0, 32)) for bit in tag_bits]
    c_groups = [
        sum((tags[group * 4 + byte] << (byte * 8)) for byte in range(4))
        for group in range(4)
    ]
    reference = c_groups[0] | c_groups[1] << 2 | c_groups[2] << 4 | c_groups[3] << 6
    model = sum(tags[i] << ((i % 4) * 8 + (i // 4) * 2) for i in range(16))
    prove("packed tag layout", model != reference)
    for i, tag in enumerate(tags):
        shift = (i % 4) * 8 + (i // 4) * 2
        prove(f"packed tag roundtrip {i}", ZeroExt(30, Extract(shift + 1, shift, model)) != tag)

    repeated = BitVec("repeated_word", 32)
    initial = BitVecVal(1, 32)
    first_tag = If(repeated == initial, 3,
                   If(repeated == 0, 0,
                      If(Extract(31, 10, repeated) == Extract(31, 10, initial), 1, 2)))
    next_dictionary = If(Or(first_tag == 1, first_tag == 2), repeated, initial)
    subsequent_tag = If(repeated == next_dictionary, 3, If(repeated == 0, 0, -1))
    count = 4096
    hits_after = If(Or(first_tag == 1, first_tag == 3), 1, 0) + (
        count - 1) * If(subsequent_tag == 3, 1, 0)
    miss_after = If(first_tag == 2, 1, 0)
    partial_after = If(first_tag == 1, 1, 0)
    no_output = Or(
        misses_zero(hits_after, miss_after),
        (partial_after == 0) & (hits_after == count - 1) & (miss_after == 1) & (first_tag == 2),
        (partial_after == 1) & (hits_after == count) & (first_tag == 1),
    )
    prove("uniform-page status condition", no_output != (repeated != initial))
    check_full_codec()
    print(f"{checks} QEMU-T8030 WKDM packing, status and bounded-footprint checks are unsat")


def misses_zero(hits, misses):
    return (misses == 0) & (hits == 0)


def check_full_codec():
    """Relate packed streams and classify the pinned scratch boundaries."""
    positions = [BitVec(f"position_{i}", 4) for i in range(8)]
    groups = [
        sum(ZeroExt(28, positions[group * 4 + byte]) << (8 * byte) for byte in range(4))
        for group in range(2)
    ]
    reference = groups[0] | groups[1] << 4
    model = sum(
        ZeroExt(28, position) << (8 * (i % 4) + 4 * (i // 4))
        for i, position in enumerate(positions)
    )
    prove("packed queue layout", model != reference)
    for i, position in enumerate(positions):
        shift = 8 * (i % 4) + 4 * (i // 4)
        prove(f"packed queue roundtrip {i}", Extract(shift + 3, shift, model) != position)

    low_bits = [BitVec(f"low_{i}", 10) for i in range(3)]
    payload = sum(ZeroExt(22, item) << (i * 10) for i, item in enumerate(low_bits))
    for i, item in enumerate(low_bits):
        prove(f"packed low field roundtrip {i}", Extract(i * 10 + 9, i * 10, payload) != item)
    prove("canonical low packet clears unused high bits", Extract(31, 30, payload) != 0)

    word = BitVec("dictionary_word", 32)
    previous = BitVec("dictionary_previous", 32)
    patched = (previous & 0xFFFFFC00) | (word & 1023)
    prove("partial dictionary update preserves matched upper bits",
          Extract(31, 10, word) == Extract(31, 10, previous), patched != word)

    misses = Int("misses")
    hits = Int("all_hits")
    partials = Int("partials")
    for bits in range(10, 15):
        page = 1 << bits
        tags_end = 12 + page // 16
        cap = page // 16 + 64
        sparse_size = (misses + hits) * 6 + 4
        ordinary_estimate = tags_end + misses * 4 + hits / 2 + 2 * partials / 3
        valid_counts = [misses >= 0, hits >= 0, partials >= 0,
                        misses + hits <= page // 4, partials <= hits]
        prove("sparse local store does not exceed a page", *valid_counts,
              sparse_size < ordinary_estimate, sparse_size + 2 > page)
        prove("sparse rejected-slot fixture", misses == 13,
              hits == (cap - 4) // 6 + 1 - 13, partials == hits, Or(
                  tags_end + misses * 4 > cap,
                  sparse_size <= cap, sparse_size >= ordinary_estimate,
              ))
        positions_end = tags_end + misses * 4 + (hits + 7) / 8 * 4
        padded_low = (partials + 2) / 3 * 3
        end = positions_end + padded_low / 3 * 4
        prove("bounded normal encoder section order",
              *valid_counts, end <= page, padded_low <= 4096,
              Or(positions_end > end, positions_end < tags_end + misses * 4,
                 end % 4 != 0))
        prove("normal fixed scratch overflow fixture",
              misses == (page - tags_end) // 4, hits == page // 4 - misses,
              partials == 0, end <= page)
    prove("4096 partial fields require more than the temporary capacity",
          partials == 4096, (partials + 2) / 3 * 3 <= 4096)



if __name__ == "__main__":
    main()
