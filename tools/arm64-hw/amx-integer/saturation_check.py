"""Verify AMX narrowing, rounding, saturation and accumulator overflow at exact boundaries."""
from dataclasses import dataclass
import hashlib

from cases import arithmetic, read, store
from check import SIZE
from register_cases import run

SEEDS = 8
WIDTHS = {0: (2, 16), 3: (4, 16), 4: (4, 32), 9: (1, 8), 10: (4, 8), 11: (2, 8)}
PRODUCTS = [(1, 16383), (1, 16384), (1, 16385), (-1, 16383), (-1, 16384),
            (-1, 16385), (-32768, -32768), (-32768, 32767), (32767, 32767),
            (-1, -1), (-32768, 1), (0, 0), (3, 5461), (3, 5462), (32767, 1)]


@dataclass(frozen=True)
class Boundary:
    op: int
    mode: int
    width: int
    shift: int
    signed: bool
    signed_y: bool
    rounding: bool = False
    saturate: bool = False

    @property
    def row(self):
        return 13 if self.op == 18 else 1

    @property
    def steps(self):
        return [arithmetic(self.op, self.mode, self.width, self.row, self.shift,
                           self.signed, self.signed_y, self.rounding, self.saturate)]


def forms():
    cases = []
    for op in (18, 20):
        for width, (src, dest) in WIDTHS.items():
            if op == 20 and width == 9:
                continue  # The 8-bit Z width is vector-only.
            shifts = sorted({0, 1, dest - 1, 8 * src - 1, 31})
            for shift in shifts:
                for signed in (False, True):
                    for signed_y in (False, True):
                        controls = [(False, True), (False, False)]
                        if shift:
                            controls += [(True, True), (True, False)]
                        for rounding, saturate in controls:
                            cases.append(Boundary(op, 4, width, shift, signed, signed_y, rounding, saturate))
        for mode in (0, 1, 5, 6):
            for width in ((0, 3) if mode < 2 else (0,)):
                for signed in (False, True):
                    for signed_y in (False, True):
                        cases.append(Boundary(op, mode, width, 0, signed, signed_y))
    assert len({tuple(c.steps) for c in cases}) == len(cases)
    return cases


def bounds(bits, signed):
    return (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if signed else (0, (1 << bits) - 1)


def z_positions(c):
    source, _ = WIDTHS[c.width]
    rows = (c.row,) if c.op == 18 else range(c.row % source, 64, source)
    return ((16 + row) * 64 + col for row in rows for col in range(0, 64, source))


def product_lanes(c):
    # 32 i16 source lanes per X/Y row. Widening distributes adjacent
    # products into consecutive Z rows and halves the number of columns.
    wide = c.width == 3
    for j in range(32 if c.op == 20 else 1):
        for i in range(32):
            if c.op == 20:
                zr = 2 * j + (i % 2 if wide else c.row % 2)
            else:
                zr = (c.row // 2 * 2 + i % 2) if wide else c.row
            yield i, j if c.op == 20 else i, (16 + zr) * 64 + (4 * (i // 2) if wide else 2 * i)


def threshold_inputs(c):
    source, dest = WIDTHS[c.width]
    lo, hi = bounds(source * 8, c.signed)
    outlo, outhi = bounds(dest, c.signed_y)
    values = [lo, lo + 1, hi - 1, hi, -1, 0, 1]
    step = 1 << c.shift
    half = step // 2
    for q in (outlo - 1, outlo, outlo + 1, -2, -1, 0, 1, outhi - 1, outhi, outhi + 1):
        values.extend(q * step + d for d in (0, half - 1, half, half + 1, step - 1))
    return list(dict.fromkeys(v for v in values if lo <= v <= hi))


def fixture(c, seed):
    state = bytearray(hashlib.shake_256(f"amx-boundary-{seed}".encode()).digest(SIZE))
    source, _ = WIDTHS[c.width]
    if c.mode == 4:
        values = threshold_inputs(c)
        for n, pos in enumerate(z_positions(c)):
            store(state, pos, source, values[(n + seed * (64 // source)) % len(values)])
        return bytes(state)
    for i in range(32):
        # Cover the chosen pairs on vector lanes and on the matrix diagonal.
        pair = PRODUCTS[(i + 3 * seed) % len(PRODUCTS)]
        store(state, 2 * i, 2, pair[0])
        store(state, 512 + 2 * i, 2, pair[1])
    lo, hi = bounds(8 * source, True)
    for i, j, pos in product_lanes(c):
        x = read(state, 2 * i, 2, c.signed)
        y = read(state, 512 + 2 * j, 2, c.signed_y)
        delta = (x * y + 16384) // 32768 if c.mode in (5, 6) else x * y
        if c.mode in (1, 6):
            delta = -delta
        target = (lo - 1, lo, lo + 1, 0, hi - 1, hi, hi + 1)[(seed + i + 2 * j) % 7]
        # If the ideal accumulator falls outside its storage domain, use the
        # nearest limit. Its stored value is read afresh by the oracle.
        store(state, pos, source, max(lo, min(hi, target - delta)))
    return bytes(state)


def witness(stats, key, yes):
    if yes:
        stats[key] = stats.get(key, 0) + 1


def expected(c, before, stats):
    out = bytearray(before)
    source, dest = WIDTHS[c.width]
    if c.mode == 4:
        lo, hi = bounds(dest, c.signed_y)
        step = 1 << c.shift
        for pos in z_positions(c):
            z = read(before, pos, source, c.signed)
            quotient, remainder = divmod(z, step)
            half = step // 2
            value = quotient + int(c.rounding and c.shift and remainder >= half)
            witness(stats, "narrow_halfway", c.rounding and c.shift and remainder == half)
            witness(stats, "narrow_just_below_halfway", c.rounding and c.shift > 1 and remainder == half - 1)
            witness(stats, "narrow_just_above_halfway", c.rounding and c.shift > 1 and remainder == half + 1)
            witness(stats, "rounding_changes_shift_result", value != quotient)
            if c.saturate:
                witness(stats, "narrow_clamped_low", value < lo)
                witness(stats, "narrow_clamped_high", value > hi)
                witness(stats, "rounded_past_upper_endpoint", quotient == hi and value > hi)
                value = max(lo, min(hi, value))
            store(out, pos, source, value)
    else:
        lo, hi = bounds(8 * source, True)
        for i, j, pos in product_lanes(c):
            x = read(before, 2 * i, 2, c.signed)
            y = read(before, 512 + 2 * j, 2, c.signed_y)
            z = read(before, pos, source, True)
            product = x * y
            if c.mode in (5, 6):
                q, remainder = divmod(product, 32768)
                delta = q + int(remainder >= 16384)
                witness(stats, "positive_q15_halfway", product > 0 and remainder == 16384)
                witness(stats, "negative_q15_halfway", product < 0 and remainder == 16384)
                witness(stats, "q15_just_below_halfway", remainder == 16383)
                witness(stats, "q15_just_above_halfway", remainder == 16385)
                value = z + (delta if c.mode == 5 else -delta)
                witness(stats, "q15_accumulator_clamped_low", value < lo)
                witness(stats, "q15_accumulator_clamped_high", value > hi)
                value = max(lo, min(hi, value))
            else:
                value = z + (product if c.mode == 0 else -product)
                witness(stats, "modular_accumulator_underflow", value < lo)
                witness(stats, "modular_accumulator_overflow", value > hi)
            store(out, pos, source, value)
    return bytes(out)


if __name__ == "__main__":
    raise SystemExit(run("saturation_check.py", __doc__, SEEDS, forms, fixture, expected))
