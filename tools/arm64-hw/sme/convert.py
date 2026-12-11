"""Verify fixed SME2 FP16/BF16 group packing, widening and floating status."""
import argparse
from bisect import bisect_left
from datetime import datetime, timezone
from functools import cache
import hashlib
import json
from pathlib import Path
import struct
import subprocess

import check
import group


def decode_half(bits, bf):
    raw = struct.pack("<H", bits)
    return struct.unpack("<f", bytes(2) + raw)[0] if bf else struct.unpack("<e", raw)[0]


@cache
def magnitudes(bf):
    # All positive finite destination values are exact in Python binary64.
    return [decode_half(i, bf) for i in range(0x7f80 if bf else 0x7c00)]


def narrow(word, bf, mode):
    """Round a finite binary32 with exact comparisons to its two neighbors."""
    if word & 0x7f800000 == 0x7f800000:
        raise ValueError("the conversion oracle expects a finite binary32 operand")
    val = abs(struct.unpack("<f", struct.pack("<I", word))[0])
    sign = word >> 31
    table = magnitudes(bf)
    upper = bisect_left(table, val)
    if upper < len(table) and table[upper] == val:
        return (sign << 15) | upper, 0
    lower = upper - 1
    high = table[upper] if upper < len(table) else table[-1] + (table[-1] - table[-2])
    up = (mode == 1 and not sign) or (mode == 2 and sign)
    if mode == 0:
        up = val - table[lower] > high - val or (val - table[lower] == high - val and upper % 2 == 0)
    bits = upper if up else lower
    status = 0x10  # Inexact.
    if upper == len(table) and (bits == upper or val >= high):
        status |= 4  # Overflow after rounding to the destination precision.
    if val < table[0x80 if bf else 0x400]:
        status |= 8  # Tiny and inexact.
    return (sign << 15) | bits, status


def cases(widen):
    if widen:
        return (("exact", 0, 0), ("edges", 0, 0), ("edges", 1, 0x08000090))
    return [("exact", 0, 0)] + [
        (kind, mode, (0, 0x80, 1, 0x08000000)[mode])
        for kind in ("ties", "tiny", "near_normal", "near_max", "max") for mode in range(4)
    ]


def inputs(count, kind, bf, widen):
    table = magnitudes(bf)
    for lane in range(count):
        sign = lane % 3 == 1
        if widen:
            bits = ((0, 1, 0x3ff, 0x400, 0x7bfe, 0x7bff)[lane % 6] if kind == "edges"
                    else (0x3421 + 29 * lane) % len(table))
            yield (sign << 15) | bits
            continue
        one = 0x3f80 if bf else 0x3c00
        if kind == "exact":
            value = table[one + lane]
        elif kind == "ties":
            i = one + lane
            value = (table[i] + table[i+1]) / 2
        elif kind == "tiny":
            value = table[1] * (0.25, 0.5, 0.75, 1, 1.5, 2.5)[lane % 6]
        elif kind == "near_normal":
            # Tiny before rounding, normal under nearest-even.
            value = table[0x80 if bf else 0x400] - table[1] * (0.125, 0.25, 0.375)[lane % 3]
        elif kind == "near_max":
            # Above the largest finite value but below the overflow midpoint.
            value = table[-1] + (table[-1] - table[-2]) * (0.125, 0.25, 0.375)[lane % 3]
        else:
            value = (table[-1], table[-2], table[-1] + (table[-1]-table[-2])/2,
                     struct.unpack("<f", bytes.fromhex("ffff7f7f"))[0])[lane % 4]
        yield struct.unpack("<I", struct.pack("<f", -value if sign else value))[0]


def fixture(n, config, kind, mode):
    form, widen, interleaved, dest = config
    bf = form == "bf16"
    za, a, b, pa, pb = check.frame(n, 211, "random")
    words = list(inputs(n//2, kind, bf, widen))
    fmt = "H" if widen else "I"
    sources = struct.pack(f"<{len(words)}{fmt}", *words)
    a = sources[:n]
    if not widen:
        b = sources[n:]
    z = [za[:n], za[n:2*n], a, b, *(za[i*n:(i+1)*n] for i in range(2, 6))]
    flags = 0
    if widen:
        converted = [struct.pack("<f", decode_half(w, False)) for w in words]
        if interleaved:
            z[dest:dest+2] = [b"".join(converted[r::2]) for r in range(2)]
        else:
            packed = b"".join(converted)
            z[dest:dest+2] = [packed[:n], packed[n:]]
    else:
        half = len(words)//2
        if interleaved:
            words = [w for pair in zip(words[:half], words[half:]) for w in pair]
        result = bytearray()
        for word in words:
            value, status = narrow(word, bf, mode)
            flags |= status
            result.extend(struct.pack("<H", value))
        z[dest] = bytes(result)
    return za+a+b+pa+pb, za+b"".join(z)+za[:64], flags


def checked(native_call, model):
    initial, n = struct.unpack("<2Q", native_call(["info"], b""))
    assert initial == 0 and n in range(16, 257, 16)
    report = {"utc": datetime.now(timezone.utc).isoformat(), "svl_bytes": n, "forms": {}}
    for id_, name, word, config in group.forms("convert.def"):
        rows = report["forms"][name] = []
        for kind, mode, fpsr in cases(config[1]):
            data, want, flags = fixture(n, config, kind, mode)
            fpcr = mode << 22
            payload = struct.pack("<Q", id_) + data + struct.pack("<2Q", fpcr, fpsr)
            row = {"case": kind, "word": f"{word:08x}", "initial": [fpcr, fpsr], "pass": False}
            rows.append(row)
            try:
                raw = native_call(["convert"], payload)
            except subprocess.CalledProcessError as e:
                row["native_exit"] = e.returncode
                break
            ctr = list(struct.unpack_from("<15Q", raw))
            hw = raw[120:]
            model_out = subprocess.run([str(model.resolve()), f"{word:x}", str(n), "convert",
                                        f"{fpcr:x}", f"{fpsr:x}"], input=data, capture_output=True,
                                       timeout=60, check=True).stdout
            assert len(hw) == len(want) and len(model_out) == len(hw) + 8
            vm = model_out[:n*n] + model_out[n*n+8:]
            vm_fp = list(struct.unpack_from("<2I", model_out, n*n))
            want_fp = [fpcr, fpsr | flags]
            row.update(native_controls=ctr, model_fp=vm_fp, oracle_fp=want_fp,
                       sha256={k: hashlib.sha256(v).hexdigest() for k, v in
                               (("native", hw), ("model", vm), ("oracle", want))})
            row["pass"] = (hw == vm == want and ctr[9:11] == vm_fp == want_fp and
                           ctr[:5] == [0,n,n,3,0] and ctr[5:7] == ctr[11:13] and
                           ctr[7:9] == [fpcr,fpsr] and ctr[13:] == [0x0800009f]*2)
            for label, other in (("model",vm), ("oracle",want)):
                if hw != other:
                    pos = next(i for i, (x, y) in enumerate(zip(hw, other)) if x != y)
                    row[label+"_first_byte"] = [pos, hw[pos], other[pos]]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--native", type=Path)
    source.add_argument("--capture", type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    def native_call(extra, payload):
        return subprocess.run([str(args.native.resolve()), *extra], input=payload, capture_output=True,
                              check=True, timeout=30).stdout

    report = checked(group.replay_capture(args.capture, "convert") if args.capture else native_call, args.model)
    args.report.write_text(json.dumps(report, indent=2)+"\n")
    raise SystemExit(int(any(not row["pass"] for rows in report["forms"].values() for row in rows)))
