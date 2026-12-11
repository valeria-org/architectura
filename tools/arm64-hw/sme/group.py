"""Verify SME tile moves, grouped integer operations, widening multiplies and ZT0 lookups.

The native response contains the complete active ZA, Z0 through Z7, and ZT0.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import zlib

import check


def forms(filename="group.def"):
    text = Path(__file__).with_name(filename).read_text()
    for fields in re.findall(r"^FORM\(([^)]+)\)", text, re.M):
        id_, name, word, kind, *args = (s.strip() for s in fields.split(","))
        yield int(id_), name, int(word, 16), (kind, *map(int, args))


def tile_move(n, kind, args, za, z, predicate):
    bits, tile, offset, count, vertical, reg = args
    c = bits//8
    first = ((59+offset) % (n//c)) // count * count
    for member in range(count):
        for lane in range(n//c):
            pos = lane*c
            if count == 1 and kind != "tileclear" and not predicate[pos//8] & (1 << (pos%8)):
                continue
            row, col = (lane, first+member) if vertical else (first+member, lane)
            i = (row*c+tile)*n+col*c
            if kind == "tilein":
                za[i:i+c] = z[reg+member][pos:pos+c]
            else:
                z[reg+member][pos:pos+c] = za[i:i+c]
                if kind == "tileclear":
                    za[i:i+c] = bytes(c)


def array_move(n, kind, args, za, z):
    if kind == "rowzero":
        count, span, offset = args
        reg = 0
    else:
        count, offset, reg = args
        span = 1
    stride = n//count
    first = ((61+offset) % stride) // span * span
    for member in range(count):
        for d in range(span):
            start = (first+member*stride+d)*n
            if kind in ("rowout", "rowclear"):
                z[reg+member][:] = za[start:start+n]
            if kind in ("rowzero", "rowclear"):
                za[start:start+n] = bytes(n)
            elif kind == "rowin":
                za[start:start+n] = z[reg+member]


def permute(n, kind, args, z):
    bits, count, dest, first = args
    c = bits//8
    # Snapshot all source elements before the may-overlap group write.
    elements = [bytes(z[k][i:i+c]) for k in range(first, first+count) for i in range(0,n,c)]
    lanes = n//c
    if kind == "zip":
        ordered = [elements[r*lanes+i] for i in range(lanes) for r in range(count)]
    else:
        ordered = [elements[i*count+r] for r in range(count) for i in range(lanes)]
    data = b"".join(ordered)
    for r in range(count):
        z[dest+r][:] = data[r*n:(r+1)*n]


def integer(n, kind, args, z):
    bits, count, grouped_rhs = args
    c = bits//8
    signed = kind in ("smax", "smin")
    for r in range(count):
        rhs = z[4+(r if grouped_rhs else 0)]
        for p in range(0,n,c):
            a = int.from_bytes(z[r][p:p+c], "little", signed=signed)
            b = int.from_bytes(rhs[p:p+c], "little", signed=signed)
            if kind == "add":
                value = a+b
            elif kind in ("smin", "umin"):
                value = min(a,b)
            else:
                value = max(a,b)
            z[r][p:p+c] = (value % (1<<bits)).to_bytes(c,"little")


def lookup(n, args, z, table):
    index_bits, bits, count, selector = args
    c = bits//8
    lanes = n//c
    segment = selector % (bits//(index_bits*count))
    packed = int.from_bytes(z[2],"little")
    for r in range(count):
        for lane in range(lanes):
            shift = ((segment*count+r)*lanes+lane)*index_bits
            index = (packed >> shift) & ((1<<index_bits)-1)
            # ZT0 entries have 32-bit spacing at every output element width.
            z[4+r][lane*c:(lane+1)*c] = table[index*4:index*4+c]


def long_multiply(n, args, za, z):
    bits, src_bits, groups, offset, signed_a, signed_b, subtract, grouped_rhs, index = args
    acc_bytes, src_bytes = bits // 8, src_bits // 8
    span, stride = acc_bytes // src_bytes, n // groups
    first = ((61 + offset) % stride) // span * span
    for member in range(groups):
        a = z[2 if groups == 1 else member]
        b = z[3 if groups == 1 else 4 + (member if grouped_rhs else 0)]
        for lane in range(n // src_bytes):
            # Adjacent source lanes update separate rows at the same column.
            row = first + member * stride + lane % span
            col = lane // span
            i = lane * src_bytes
            j = i if index < 0 else (i // 16) * 16 + index * src_bytes
            lhs = int.from_bytes(a[i:i + src_bytes], "little", signed=bool(signed_a))
            rhs = int.from_bytes(b[j:j + src_bytes], "little", signed=bool(signed_b))
            dest = row * n + col * acc_bytes
            old = int.from_bytes(za[dest:dest + acc_bytes], "little")
            product = lhs * rhs
            total = (old - product if subtract else old + product) % (1 << bits)
            za[dest:dest + acc_bytes] = total.to_bytes(acc_bytes, "little")


MULTIPLY_CASES = ((11, "random"), (73, "random"), (113, "signed_edges"), (127, "wrap"))


def multiply_frame(n, seed, mode):
    za, a, b, pa, pb = check.frame(n, seed, "random")
    if mode == "wrap":
        return bytes([255])*(n*n), bytes([255])*n, bytes([255])*n, pa, pb
    if mode == "signed_edges":
        pattern = bytes.fromhex("0080ff7fff00817f0100fffe0101fe80")
        deck = bytearray(za)
        for row in range(n):
            shift = row%len(pattern)
            deck[row*n:(row+1)*n] = (pattern[shift:] + pattern[:shift])*(n//16)
        return bytes(deck), pattern*(n//16), pattern[::-1]*(n//16), pa, pb
    return za, a, b, pa, pb


def expected(n, config, parts):
    kind, *args = config
    za = bytearray(parts[0])
    rows = [za[r*n:(r+1)*n] for r in range(6)]
    z = [*rows[:2], bytearray(parts[1]), bytearray(parts[2]), *rows[2:]]
    table = za[:64]
    if kind == "mask":
        for row in range(n):
            if args[0] & (1<<(row%8)):
                za[row*n:(row+1)*n] = bytes(n)
    elif kind == "ztzero":
        table[:] = bytes(64)
    elif kind.startswith("tile"):
        tile_move(n, kind, args, za, z, parts[3])
    elif kind.startswith("row"):
        array_move(n, kind, args, za, z)
    elif kind in ("zip", "uzp"):
        permute(n, kind, args, z)
    elif kind == "lookup":
        lookup(n, args, z, table)
    elif kind == "longmul":
        long_multiply(n, args, za, z)
    elif kind in ("add", "smin", "umin", "smax", "umax"):
        integer(n, kind, args, z)
    else:
        raise ValueError(f"unknown group operation {kind}")
    return bytes(za) + b"".join(z) + bytes(table)


def checked(native_call, model, suite="moves"):
    if suite == "multiply":
        return check.checked_state(native_call, model, lambda: forms("multiply.def"), expected,
                                   "group", MULTIPLY_CASES, multiply_frame)
    return check.checked_state(native_call, model, forms, expected, "group")


def replay_capture(path, operation="group"):
    """Open a zlib-compressed M5 capture keyed by the SHA-256 of each native input."""
    data = zlib.decompress(path.read_bytes())
    header = struct.Struct("<8sQQI")
    magic, svcr, n, count = header.unpack_from(data)
    expected_magic = {"group": b"SMEGRP1\0", "pred": b"SVEPRED1",
                      "fp": b"SMEFPMA1", "convert": b"SMECVT1\0"}[operation]
    if magic != expected_magic or svcr or n not in range(16, 257, 16):
        raise ValueError("invalid SME capture header")
    item = struct.Struct("<32siI")
    pos = header.size
    records = {}
    for _ in range(count):
        key, status, size = item.unpack_from(data, pos)
        pos += item.size
        if key in records or pos+size > len(data):
            raise ValueError("invalid SME capture record")
        records[key] = status, data[pos:pos+size]
        pos += size
    if pos != len(data):
        raise ValueError("unexpected bytes after SME capture")

    def call(extra, frame):
        if extra == ["info"]:
            return struct.pack("<2Q", svcr, n)
        if extra != [operation]:
            raise ValueError(f"unknown capture operation {extra}")
        status, output = records[hashlib.sha256(frame).digest()]
        if status:
            raise subprocess.CalledProcessError(status, "native capture")
        return output
    return call


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--native", type=Path)
    source.add_argument("--capture", type=Path, help="replay archived native outputs")
    parser.add_argument("--suite", choices=["moves", "multiply"], default="moves")
    for flag in ("model", "report"):
        parser.add_argument("--"+flag, required=True, type=Path)
    args = parser.parse_args()

    def native_call(extra, data):
        return subprocess.run([str(args.native.resolve()), *extra], input=data, capture_output=True,
                              check=True, timeout=30).stdout

    report = checked(replay_capture(args.capture) if args.capture else native_call, args.model, args.suite)
    args.report.write_text(json.dumps(report, indent=2)+"\n")
    raise SystemExit(int(any(not row.get("pass") for rows in report["forms"].values() for row in rows)))
