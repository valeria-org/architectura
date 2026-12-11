"""Replay default-control M5 half results with exact integer arithmetic."""
import argparse
from bisect import bisect_left
from functools import cache
import gzip
import hashlib
import json
from pathlib import Path
import struct
import sys

from grid import BLOCK, COUNT, NZCV, Q0, WORDS, X0, save, summarize


def units(magnitude):
    """Finite positive binary16 in units of its least subnormal, 2^-24."""
    e, f = divmod(magnitude, 1024)
    return f if e == 0 else (1024 + f) << (e - 1)


VALUES = [units(h) for h in range(0x7c00)]
SQUARES = [v * v for v in VALUES]


def widen(h, width):
    fraction, bias = (23, 127) if width == 32 else (52, 1023)
    sign = (h >> 15) << (width - 1)
    exp, trailing = divmod(h & 0x7fff, 1024)
    if exp == 31:
        nan = bool(trailing)
        mant = (trailing | (0x200 if nan else 0)) << (fraction - 10)
        return sign | ((2 * bias + 1) << fraction) | mant, int(nan and trailing < 0x200)
    significand = trailing if exp == 0 else trailing + 1024
    if not significand:
        return sign, 0
    top = significand.bit_length() - 1
    power = (-24 if exp == 0 else exp - 25) + top
    return sign | ((power + bias) << fraction) | ((significand ^ (1 << top)) << (fraction - top)), 0


def root(h):
    mag = h & 0x7fff
    if mag > 0x7c00:
        return h | 0x200, int((mag & 0x200) == 0)
    if mag == 0 or h == 0x7c00:
        return h, 0
    if h & 0x8000:
        return 0x7e00, 1
    # Compare exact squares at both neighboring half values, then at their midpoint.
    square = VALUES[mag] << 24
    hi = bisect_left(SQUARES, square)
    if SQUARES[hi] == square:
        return hi, 0
    low = hi - 1
    midpoint = (VALUES[low] + VALUES[hi]) ** 2
    return (hi if 4 * square > midpoint or 4 * square == midpoint and hi % 2 == 0 else low), 0x10


@cache
def estimate_oracle():
    # Reuse the repository's exact-rational fixture generator. Import it only
    # when computing estimates, so standalone native capture needs no fixtures.
    fixtures = Path(__file__).resolve().parents[3] / "architectura-lang/tests/fixtures"
    sys.path.insert(0, str(fixtures))
    from generate_arm64_estimates import estimate
    return estimate


def reciprocal(h, op):
    sign, mag = h & 0x8000, h & 0x7fff
    if mag > 0x7c00:
        return h | 0x200, int((mag & 0x200) == 0)
    if op == "frecpx":
        exponent = mag >> 10
        return sign | ((31 - exponent if exponent else 30) << 10), 0
    if mag == 0:
        return sign | 0x7c00, 2  # division by zero
    if op == "frsqrte" and sign:
        return 0x7e00, 1
    if mag == 0x7c00:
        return sign, 0
    if op == "frecpe" and mag < 256:  # abs(source) < 2^-16
        return sign | 0x7c00, 0x14  # overflow and inexact
    # Baseline H and S use the same eight-bit significand estimate. Widening
    # each input exactly lets the existing rational bucket oracle handle both.
    raw = estimate_oracle()(widen(h, 32)[0], 32, op == "frsqrte", 0, False)
    value, = struct.unpack("<f", struct.pack("<I", raw))
    half, = struct.unpack("<H", struct.pack("<e", value))
    return half, 0


def rounded(h, op):
    mag = h & 0x7fff
    sign = h >> 15
    to_gpr = op.endswith("_w")
    unsigned = op in ("fcvtmu_w", "fcvtzu_w")
    if mag >= 0x7c00:
        if not to_gpr:
            return (h if mag == 0x7c00 else h | 0x200), int(0x7c00 < mag < 0x7e00)
        if mag > 0x7c00:
            return 0, 1
        if unsigned:
            return (0 if sign else 0xffffffff), 1
        return (0x80000000 if sign else 0x7fffffff), 1
    whole, remainder = divmod(VALUES[mag], 1 << 24)
    if op in ("frintn", "frintx"):
        increment = remainder > (1 << 23) or remainder == (1 << 23) and whole % 2 == 1
    elif op in ("frinta", "fcvtas_w"):
        increment = remainder >= (1 << 23)
    elif op == "fcvtmu_w":
        increment = bool(sign and remainder)
    else:
        increment = False
    whole += increment
    if to_gpr:
        if unsigned and sign and whole:
            return 0, 1
        return (-whole if sign else whole) & 0xffffffff, 0x10 if remainder else 0
    return (sign << 15) | bisect_left(VALUES, whole << 24), 0x10 if op == "frintx" and remainder else 0


class Arithmetic:
    def setup(self, op, profile):
        if profile != "default" or op not in WORDS:
            raise ValueError(f"unmodeled arithmetic case {op}/{profile}")
        self.op = op

    def case(self, h):
        if self.op == "fabs":
            value, status = h & 0x7fff, 0
        elif self.op == "fneg":
            value, status = h ^ 0x8000, 0
        elif self.op == "fsqrt":
            value, status = root(h)
        elif self.op in ("fcvt_s", "fcvt_d"):
            value, status = widen(h, 32 if self.op == "fcvt_s" else 64)
        elif self.op in ("frecpe", "frecpx", "frsqrte"):
            value, status = reciprocal(h, self.op)
        else:
            value, status = rounded(h, self.op)
        return (value, *Q0, NZCV, status) if self.op.endswith("_w") else (X0, value, 0, NZCV, status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    data = args.observations.read_bytes()
    capture = json.loads(gzip.decompress(data))
    if capture["version"] != 1 or capture["block_size"] != BLOCK:
        raise ValueError("unexpected capture format")
    report = {"observations_sha256": hashlib.sha256(data).hexdigest(), "rows": {}}
    for op in WORDS:
        row = capture["rows"][op + "/default"]
        got = summarize(Arithmetic(), op, "default")
        for field in ("word", "fpcr", "cases"):
            if got[field] != row[field]:
                raise ValueError(f"{op}: mismatched {field}")
        if len(row["digests"]) != COUNT // BLOCK or set(row["witnesses"]) != set(got["witnesses"]):
            raise ValueError("incomplete native block or witness table")
        bad = [i * BLOCK for i, (a, b) in enumerate(zip(got["digests"], row["digests"])) if a != b]
        differences = {h: (row["witnesses"][h], v) for h, v in got["witnesses"].items()
                       if v != row["witnesses"][h]}
        report["rows"][op] = {"cases": COUNT, "matched_blocks": COUNT // BLOCK - len(bad),
                              "differing_block_starts": bad, "differing_witnesses": differences}
    save(args.report, report)
    return int(any(r["differing_block_starts"] or r["differing_witnesses"] for r in report["rows"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
