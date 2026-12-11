"""Fixed controls from corsix/amx vecint.md, matint.md and genlut.md (483714bb)."""

from dataclasses import dataclass
import struct


@dataclass(frozen=True)
class Case:
    name: str
    steps: tuple


def arithmetic(
    op, mode, width, row, shift=0, xsign=False, ysign=False, rounding=False, saturate=False
):
    return (
        op,
        (int(xsign) << 63)
        | (shift << 58)
        | (mode << 47)
        | (width << 42)
        | (int(saturate) << 30)
        | (int(rounding) << 29)
        | (int(ysign) << 26)
        | (row << 20),
    )


def lut(mode, table, source, offset, destination):
    bank, row = destination
    return (
        22,
        (int(table[0] == "y") << 59)
        | (table[1] << 60)
        | (mode << 53)
        | (int(bank == "z") << 26)
        | (int(bank == "y") << 25)
        | (row << 20)
        | (int(source == "y") << 10)
        | offset,
    )


def catalog():
    cases = []

    def add(name, *steps):
        cases.append(Case(name, steps))

    # Historical M1-M4 fixture controls, captured through the same complete row ABI.
    add("vec-u16-mac", arithmetic(18, 0, 0, 0))
    add("mat-u16-mac", arithmetic(20, 0, 0, 0))
    add("gen-i32-self", (22, 3 << 53))
    for mode, name in [(5, "q15-rounded-add"), (6, "q15-rounded-sub")]:
        add("vec-" + name, arithmetic(18, mode, 0, 11, xsign=True, ysign=True))
        add("mat-" + name, arithmetic(20, mode, 0, 1, xsign=True, ysign=True))
    for sx, sy in [(False, False), (False, True), (True, False), (True, True)]:
        add(
            f"vec-{'s' if sx else 'u'}8-{'s' if sy else 'u'}8-mac-shift7",
            arithmetic(18, 0, 10, 11, 7, sx, sy),
        )
    add("vec-s8-u16-sub-shift3", arithmetic(18, 1, 12, 11, 3, True, False))
    add("vec-u16-s8-product-shift3", arithmetic(18, 10, 13, 11, 3, False, True))
    for sx, sy, rnd, sat in [
        (True, True, False, True),
        (True, True, True, True),
        (True, False, True, True),
        (False, True, True, True),
        (True, True, True, False),
    ]:
        name = f"vec-shift3-{'s' if sx else 'u'}32-{'s' if sy else 'u'}8-{'round' if rnd else 'trunc'}-{'sat' if sat else 'raw'}"
        add(name, arithmetic(18, 4, 10, 13, 3, sx, sy, rnd, sat))
    add("mat-reduce-s32-to-u8", arithmetic(20, 4, 10, 3, 3, True, False, True, True))
    add("mat-s8-s16-mac", arithmetic(20, 8, 12, 1, 0, True, True))
    add("mat-xnor-popcount-32", arithmetic(20, 9, 4, 3))
    table = ("x", 3)
    for mode, kind in [(3, "i32"), (4, "i16"), (5, "u32"), (6, "u16")]:
        add("gen-" + kind, lut(mode, table, "y", 507, ("x", 3)))  # Destination aliases the table.
    for mode, kind in [
        (0, "f32"),
        (1, "f16"),
        (2, "f64"),
        (3, "i32"),
        (4, "i16"),
        (5, "u32"),
        (6, "u16"),
    ]:
        add("gen-distinct-" + kind, lut(mode, ("y", 3), "x", 0, ("x", 2)))
    op, bf = lut(1, ("y", 3), "x", 0, ("y", 6))
    add("gen-distinct-bf16", (op, bf | (1 << 30)))
    for mode, bits, width in [
        (7, 2, 32),
        (8, 2, 16),
        (9, 2, 8),
        (10, 4, 64),
        (11, 4, 32),
        (12, 4, 16),
        (13, 4, 8),
        (14, 5, 16),
        (15, 5, 8),
    ]:
        dest = ("y", 7) if mode in (7, 14) else (("x", 3) if mode in (10, 15) else ("z", 37))
        add(f"lookup-u{bits}-to-{width}", lut(mode, table, "y", 507, dest))
    add(
        "generate-i16-then-lookup-u5",
        lut(4, table, "y", 507, ("x", 6)),
        lut(14, ("y", 2), "x", 6 * 64, ("z", 37)),
    )
    add("lookup-preseeded-x6", lut(14, ("y", 2), "x", 6 * 64, ("z", 37)))
    add("lookup-distinct-u4-u32", lut(11, ("y", 3), "x", 0, ("x", 2)))
    return cases


def read(data, offset, size, signed=False):
    return int.from_bytes(data[offset : offset + size], "little", signed=signed)


def store(data, offset, size, value):
    data[offset : offset + size] = (value & ((1 << (size * 8)) - 1)).to_bytes(size, "little")


def sizes(op, mode, width, generation):
    if mode == 4:
        z, sat = {3: (4, 16), 10: (4, 8), 11: (2, 8)}[width]
        return 0, 0, z, sat
    if op == 20 and mode == 8:
        return (1, 2, 4, 0) if generation >= 3 else (1, 1, 2, 0)
    if mode == 9:
        return 4, 4, 4, 0
    return {0: (2, 2, 2, 0), 10: (1, 1, 4, 0), 12: (1, 2, 4, 0), 13: (2, 1, 4, 0)}[width]


def mutate_alu(data, op, control, generation):
    mode, width, shift = (control >> 47) & 63, (control >> 42) & 15, (control >> 58) & 31
    row = (control >> 20) & 63
    sx, sy = bool(control >> 63), bool((control >> 26) & 1)
    xb, yb, zb, sat = sizes(op, mode, width, generation)
    if op == 18 and mode == 10 and generation == 1:
        return
    if mode == 4:
        rows = [row] if op == 18 else range(row % zb, 64, zb)
        for zr in rows:
            for col in range(0, 64, zb):
                p = (16 + zr) * 64 + col
                v = read(data, p, zb, sx)
                if shift and (control >> 29) & 1:
                    v += 1 << (shift - 1)
                v >>= shift
                if (control >> 30) & 1:
                    low = -(1 << (sat - 1)) if sy else 0
                    high = (1 << (sat - int(sy))) - 1
                    v = max(low, min(high, v))
                store(data, p, zb, v)
        return
    step = min(xb, yb) if op == 18 else xb
    interleave = zb // step
    for j in [0] if op == 18 else range(0, 64, zb if xb == 1 else xb):
        for k in range(64 // step):
            i = k * step
            x = read(data, (i // xb) * xb, xb, sx)
            ypos = (i // yb) * yb if op == 18 else j
            y = read(data, 512 + ypos, yb, sy)
            first = row if op == 18 else j + row % xb
            zr = (first // interleave) * interleave + k % interleave
            p = (16 + zr) * 64 + (i // zb) * zb
            z = read(data, p, zb, True)
            if mode == 9:
                v = z + ((~(x ^ y)) & ((1 << (8 * xb)) - 1)).bit_count()
            elif mode in (5, 6):
                product = (x * y + (1 << 14)) >> 15
                v = max(-32768, min(32767, z + (product if mode == 5 else -product)))
            else:
                product = (x * y) >> shift
                v = product if mode == 10 else z + (product if mode in (0, 8) else -product)
            store(data, p, zb, v)


LUT_LAYOUT = {
    0: (4, 4),
    1: (5, 2),
    2: (4, 8),
    3: (4, 4),
    4: (5, 2),
    5: (4, 4),
    6: (5, 2),
    7: (2, 4),
    8: (2, 2),
    9: (2, 1),
    10: (4, 8),
    11: (4, 4),
    12: (4, 2),
    13: (4, 1),
    14: (5, 2),
    15: (5, 1),
}


def lut_operands(v):
    mode = (v >> 53) & 15
    trow = ((v >> 60) & 7) + (8 if (v >> 59) & 1 else 0)
    bank = 512 if (v >> 10) & 1 else 0
    dest = (
        (16 + ((v >> 20) & 63))
        if mode >= 7 and (v >> 26) & 1
        else (((v >> 20) & 7) + (8 if (v >> 25) & 1 else 0))
    )
    return mode, trow, bank, v & 511, dest


def mutate_lut(data, v, generation):
    mode, trow, bank, offset, dest = lut_operands(v)
    if generation == 5 and mode <= 6:
        return
    n, size = LUT_LAYOUT[mode]
    lanes = 64 // size
    src = bytes(data[bank + (offset + i) % 512] for i in range(64))
    table = data[trow * 64 : trow * 64 + 64]
    signed = mode in (3, 4)

    def scalar(buf, i):
        if mode <= 2:
            block = buf[i * size : (i + 1) * size]
            if mode == 1 and generation >= 2 and v & (1 << 30):
                return struct.unpack("<f", b"\0\0" + block)[0]
            return struct.unpack({2: "<e", 4: "<f", 8: "<d"}[size], block)[0]
        return read(buf, i * size, size, signed)

    values = [scalar(table, i) for i in range(lanes)]
    if mode <= 6:
        stream = 0
        for k in range(lanes):
            key = scalar(src, k)
            first = next((i for i, t in enumerate(values) if t > key), lanes)
            stream |= ((first - 1) & (lanes - 1)) << (k * n)
        output = stream.to_bytes(64, "little")
    else:
        packed = int.from_bytes(src, "little")
        output = bytearray(64)
        for k in range(lanes):
            index = ((packed >> (n * k)) & ((1 << n) - 1)) % lanes
            store(output, k * size, size, values[index])
    data[dest * 64 : dest * 64 + 64] = output


def fixture(case, seed):
    # Seed zero reproduces the historical upstream fixture's byte layout.
    data = bytearray((i * 37 + (i >> 5) * 11 + seed) & 255 for i in range(5120))
    if seed == 0:
        return data
    op, v = case.steps[0]
    if case.name == "lookup-preseeded-x6":
        op, v = lut(4, ("x", 3), "y", 507, ("x", 6))
    if op == 22:
        mode, trow, bank, offset, _ = lut_operands(v)
        n, size = LUT_LAYOUT[mode]
        lanes = 64 // size
        if case.name == "gen-i32-self":
            return data
        if mode <= 2:
            dtype = {2: "<e", 4: "<f", 8: "<d"}[size]

            def packed(value):
                return (
                    struct.pack("<f", value)[2:]
                    if mode == 1 and v & (1 << 30)
                    else struct.pack(dtype, value)
                )

            ts = [float(i // 2 - lanes // 4) for i in range(lanes)]
            src = bytearray(64)
            for i, t in enumerate(ts):
                data[64 * trow + size * i : 64 * trow + size * (i + 1)] = packed(t)
                src[size * i : size * (i + 1)] = packed(
                    ts[(i * 3 + seed) % lanes] + (-0.25, 0.0, 0.25)[(i + seed) % 3]
                )
        elif mode <= 6:
            # Sorted/unsorted tables, equal adjacent thresholds, queries on either side.
            span = 1 << (8 * size)
            values = [
                (i // 2 if seed & 1 else i) * (span // lanes) - span // 2 for i in range(lanes)
            ]
            if seed % 3 == 0:
                values[2], values[-2] = values[-2], values[2]
            src = bytearray(64)
            for i, t in enumerate(values):
                store(data, 64 * trow + size * i, size, t)
                key = values[(i * 3 + seed) % lanes] + (-1, 0, 1)[(i + seed) % 3]
                store(src, size * i, size, key)
        else:
            src = sum(
                ((i * 11 + seed * 3) & ((1 << n) - 1)) << (i * n) for i in range(lanes)
            ).to_bytes(64, "little")
        for i, b in enumerate(src):
            data[bank + (offset + i) % 512] = b
        return data
    mode, width, shift = (v >> 47) & 63, (v >> 42) & 15, (v >> 58) & 31
    xb, yb, zb, sat = sizes(op, mode, width, 4)

    def bounds(size):
        s = 1 << (size * 8 - 1)
        return [0, 1, -1, s - 1, -s, -s + 1, s // 2, -s // 2, s // 2 - 1, -s // 2 - 1, 3, -3]

    if mode != 4:
        for bank, size in [(0, xb), (512, yb)]:
            values = bounds(size)
            for i in range(64 // size):
                store(
                    data,
                    bank + i * size,
                    size,
                    values[(i * (5 if bank else 1) + seed * (3 if bank else 1)) % len(values)],
                )
    zv = bounds(zb)
    if mode == 4:
        half = 1 << (shift - 1)
        for limit in [0, -(1 << (sat - 1)), (1 << (sat - 1)) - 1, (1 << sat) - 1]:
            zv.extend(
                (limit << shift) + d
                for d in (-half - 1, -half, -half + 1, half - 1, half, half + 1)
            )
    for zr in range(64):
        for col in range(0, 64, zb):
            store(data, (16 + zr) * 64 + col, zb, zv[(col // zb + 3 * zr + seed * 7) % len(zv)])
    return data


def expected(case, initial, generation=5):
    result = bytearray(initial)
    for op, control in case.steps:
        if op == 22:
            mutate_lut(result, control, generation)
        else:
            mutate_alu(result, op, control, generation)
    return bytes(result)
