"""Verify fused vector and matrix arithmetic using packed indices into an AMX operand bank."""
from dataclasses import dataclass
import hashlib
import struct

from check import SIZE
from register_cases import run

SEEDS = 3


@dataclass(frozen=True)
class Indexed:
    op: int
    table_y: bool
    bits: int
    layout: int
    rows: int
    broadcast: int
    shuffle_x: int
    shuffle_y: int

    @property
    def coord(self):
        return {1: 7, 2: 11, 4: 43}[self.rows]

    @property
    def width(self):
        return 2 if self.layout == 2 else 4 if self.layout == 4 else 8

    @property
    def offsets(self):
        # Cross the boundary of the indexed bank. Keep the ordinary operand
        # on an element boundary to preserve the exact-integer FP fixture.
        index = 505 if self.rows == 1 else 477
        data = 136 if self.rows == 1 else 184
        return (data, index) if self.table_y else (index, data)

    @property
    def steps(self):
        x, y = self.offsets
        v = (1 << 53) | (3 << 49) | int(self.bits == 4) << 48 | int(self.table_y) << 47
        v |= self.coord << 20 | x << 10 | y
        v |= self.shuffle_x << 29 | self.shuffle_y << 27
        if self.op % 2:
            v |= self.layout << 42
        if self.rows > 1:
            v |= (1 << 31) | self.broadcast << 32
        return [(self.op, v)]


def forms():
    cases = []
    for op in (18, 19, 20, 21):
        for layout in ((2, 4, 7) if op % 2 else (2,)):
            for table_y in (False, True):
                for bits in (2, 4):
                    for sx, sy in ((0, 0), (1, 2), (3, 1)):
                        cases.append(Indexed(op, table_y, bits, layout, 1, 0, sx, sy))
                    if op < 20:
                        for rows in (2, 4):
                            for broadcast in (0, 2, 3, 6, 7):
                                cases.append(Indexed(op, table_y, bits, layout, rows, broadcast, 2, 1))
    assert len({tuple(c.steps) for c in cases}) == len(cases)
    return cases


def codec(case):
    return {2: "<e", 4: "<f", 8: "<d"}[case.width] if case.op % 2 else "<H"


def fixture(case, seed):
    # FP operands and accumulators are small exact integers, including zeros
    # and negative values. Their fused results are exactly representable.
    code = codec(case)
    width = case.width
    numbers = hashlib.shake_256(f"amx-routes-v1-{seed}".encode()).digest(SIZE // width)
    all_bytes = bytearray().join(struct.pack(code, (n % 23) - 11 if case.op % 2 else n * 257) for n in numbers)
    # Overwrite only the bank containing the packed index stream. Table row 3
    # stays outside this region, including when the stream wraps through zero.
    bank = 512 if case.table_y else 0
    stream = hashlib.shake_256(f"amx-index-bank-{seed}".encode()).digest(192)
    for i, b in enumerate(stream):
        all_bytes[bank + (448 + i) % 512] = b
    return bytes(all_bytes)


def operands(case, before, iteration, y_side):
    width = case.width
    count = 64 // width
    bank = 512 if y_side else 0
    index = case.table_y == y_side
    offset = case.offsets[y_side]
    lanes_broadcast = case.rows > 1 and case.broadcast == (7 if y_side else 6)
    fixed = case.rows > 1 and case.broadcast in ((3, 7) if y_side else (2, 6))
    stride = count * case.bits // 8 if index else 64
    if case.rows > 1:
        # Packed groups and scalar broadcast operands have different base
        # alignment from complete vectors on the M5.
        align = min(64, case.rows * stride) if index else width if lanes_broadcast else 64
        offset -= offset % align
    if not fixed:
        offset += stride * iteration
    window = bytes(before[bank + (offset + i) % 512] for i in range(64))
    if index:
        packed = int.from_bytes(window, "little")
        table = before[bank + 3 * 64:bank + 4 * 64]
        indices = [((packed >> (case.bits * i)) & ((1 << case.bits) - 1)) % count for i in range(count)]
        values = [struct.unpack_from(codec(case), table, width * i)[0] for i in indices]
    else:
        values = [v for (v,) in struct.iter_unpack(codec(case), window)]
    factor = 1 << (case.shuffle_y if y_side else case.shuffle_x)
    ordered = [values[i // factor + (i % factor) * (count // factor)] for i in range(count)]
    return [ordered[0]] * count if lanes_broadcast else ordered


def expected(case, before, _stats):
    out = bytearray(before)
    width = case.width
    lanes = 64 // width
    code = codec(case)
    for iteration in range(case.rows):
        xs = operands(case, before, iteration, False)
        ys = operands(case, before, iteration, True)
        row = case.coord % (64 // case.rows) + iteration * (64 // case.rows)
        for j in range(lanes if case.op >= 20 else 1):
            zrow = (j * width + (row % width)) if case.op >= 20 else row
            for i in range(lanes):
                pos = (16 + zrow) * 64 + i * width
                acc = struct.unpack_from(code, before, pos)[0]
                result = acc + xs[i] * ys[j if case.op >= 20 else i]
                struct.pack_into(code, out, pos, result if case.op % 2 else result % 65536)
    return bytes(out)


if __name__ == "__main__":
    raise SystemExit(run("indexed_check.py", __doc__, SEEDS, forms, fixture, expected))
