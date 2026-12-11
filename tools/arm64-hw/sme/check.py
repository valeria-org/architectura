"""Verify whole active ZA against the public lift and an independent scalar calculation.

On macOS compile outer.c and outer.S using -arch arm64 -march=armv9.2-a+sme2+sme-i16i64.
Build the reference executable with cargo build --release -p arm64-hw --example sme_model.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import struct
import subprocess

def forms():
    for filename, oracle in (("outer.def", scalar), ("dot.def", dot)):
        text = Path(__file__).with_name(filename).read_text()
        for fields in re.findall(r"^FORM\(([^)]+)\)", text, re.M):
            id_, name, word, *config = (s.strip() for s in fields.split(","))
            yield (int(id_), name, int(word, 16), oracle, *map(int, config))


def frame(n, seed, mode):
    rng = random.Random(seed)
    za = rng.randbytes(n*n)
    a, b = rng.randbytes(n), rng.randbytes(n)
    if mode == "all":
        pa = pb = bytes([255]) * (n//8)
    elif mode == "inactive":
        pa, pb = bytes(n//8), bytes([255]) * (n//8)
    elif mode == "alternating":
        pa, pb = bytes([0xA5]) * (n//8), bytes([0x69]) * (n//8)
    else:
        pa, pb = rng.randbytes(n//8), rng.randbytes(n//8)
    return za, a, b, pa, pb


def scalar(n, config, parts):
    tile, bits, source, sign_a, sign_b, subtract, operation = config
    c, s = bits//8, source//8
    za, a, b, pa, pb = parts
    result = bytearray(za)

    def active(p, i):
        return (p[i//8] >> (i%8)) & 1

    for row in range(n//c):
        for col in range(n//c):
            total = 0
            for term in range(c//s):
                i, j = row*c+term*s, col*c+term*s
                if active(pa, i) and active(pb, j):
                    av = int.from_bytes(a[i:i+s], "little", signed=bool(sign_a))
                    bv = int.from_bytes(b[j:j+s], "little", signed=bool(sign_b))
                    if operation == 0:
                        total += av * bv
                    elif operation == 1:
                        total += bits - (av ^ bv).bit_count()
                    elif operation == 2:
                        total += int.from_bytes(a[j:j+s], "little")
                    elif operation == 3:
                        total += av
                    else:
                        raise ValueError(f"unknown matrix operation {operation}")
            off = (row*c+tile)*n + col*c
            old = int.from_bytes(za[off:off+c], "little")
            value = (old - total if subtract else old + total) % (1 << bits)
            result[off:off+c] = value.to_bytes(c, "little")
    return bytes(result)


def dot(n, config, frame):
    offset, count, bits, src, sign_a, sign_b, vertical, rhs_z, group, index = config
    za, a, b, _, _ = frame
    out = bytearray(za)
    rows = [za[i*n:(i+1)*n] for i in range(6)]
    zregs = [*rows[:2], a, b, *rows[2:]]
    c, s, stride = bits//8, src//8, n//count
    for reg in range(count):
        row = (61 + offset) % stride + reg*stride
        zv = zregs[rhs_z + (reg if group else 0)]
        for lane in range(n//c):
            pos = row*n + lane*c
            accum = int.from_bytes(za[pos:pos+c], "little")
            for term in range(c//s):
                lhs = zregs[term if vertical else reg]
                i = lane*c + (reg if vertical else term)*s
                j = lane*c if index < 0 else (lane*c//16)*16 + index*c
                j += term*s
                x = int.from_bytes(lhs[i:i+s], "little", signed=bool(sign_a))
                y = int.from_bytes(zv[j:j+s], "little", signed=bool(sign_b))
                accum += x*y
            out[pos:pos+c] = (accum % (1 << bits)).to_bytes(c,"little")
    return bytes(out)


def checked(native_call, model, selected=None, cases=None):
    info = native_call(["info"], b"")
    prior, n = struct.unpack("<2Q", info)
    if prior != 0 or n not in range(16, 257, 16):
        raise ValueError(f"unexpected initial SVCR/SVL {(prior, n)}")
    cases = cases or [(11, "all"), (29, "inactive"), (37, "alternating"), (73, "random")]
    results = {}
    for id_, name, word, oracle, *config in forms():
        if selected is not None and name not in selected:
            continue
        rows = results[name] = []
        for seed, mode in cases:
            parts = frame(n, seed, mode)
            data = b"".join(parts)
            golden = oracle(n, config, parts)
            lifted = subprocess.run([str(model.resolve()), f"{word:08x}", str(n)], input=data,
                                    capture_output=True, timeout=120)
            r = {"seed": seed, "predicate": mode, "word": f"{word:08x}",
                 "scalar_sha256": hashlib.sha256(golden).hexdigest()}
            rows.append(r)
            if lifted.returncode or len(lifted.stdout) != n*n:
                r["model_error"] = f"{lifted.returncode}: {lifted.stderr.decode(errors='replace')[-600:]}"
                break
            r["model_sha256"] = hashlib.sha256(lifted.stdout).hexdigest()
            try:
                raw = native_call([], struct.pack("<Q", id_) + data)
            except subprocess.CalledProcessError as e:
                r["native_exit"] = e.returncode
                break
            if len(raw) != 40+n*n:
                raise ValueError(f"{name}: truncated native response")
            control = list(struct.unpack("<5Q", raw[:40]))
            hw = raw[40:]
            r["svcr_before_rdsvl_cntb_svcr_active_svcr_after"] = control
            r["hardware_sha256"] = hashlib.sha256(hw).hexdigest()
            r["pass"] = control == [0,n,n,3,0] and golden == hw == lifted.stdout
            if not r["pass"]:
                for off, (g, m, h) in enumerate(zip(golden, lifted.stdout, hw, strict=True)):
                    if not g == m == h:
                        r["first_byte"] = {"za_row": off//n, "byte": off%n,
                                           "scalar": g, "model": m, "hardware": h}
                        break
    return {"verified_utc": datetime.now(timezone.utc).isoformat(),
            "svl_bytes": n, "initial_svcr": prior, "za_bytes_compared_per_case": n*n,
            "forms": results}


def checked_state(native_call, model, forms, expected, capture,
                  cases=((11, "all"), (29, "inactive"), (37, "alternating"), (73, "random")),
                  make_frame=frame):
    initial, n = struct.unpack("<2Q", native_call(["info"], b""))
    assert initial == 0 and n in range(16, 257, 16)
    report = {"utc": datetime.now(timezone.utc).isoformat(), "svl_bytes": n, "forms": {}}
    for id_, name, word, config in forms():
        rows = report["forms"][name] = []
        for seed, mode in cases:
            parts = make_frame(n, seed, mode)
            data = b"".join(parts)
            row = {"seed": seed, "predicate": mode, "word": f"{word:08x}"}
            rows.append(row)
            try:
                hw = native_call([capture], struct.pack("<Q", id_) + data)
            except subprocess.CalledProcessError as e:
                row["native_exit"] = e.returncode
                break
            want = expected(n, config, parts)
            row["oracle_sha256"] = hashlib.sha256(want).hexdigest()
            flags = list(struct.unpack("<5Q", hw[:40]))
            hw = hw[40:]
            assert len(hw) == len(want)
            row["svcr_rdsvl_cntb_active_restored"] = flags
            row["hardware_sha256"] = hashlib.sha256(hw).hexdigest()
            vm = subprocess.run([str(model.resolve()), f"{word:x}", str(n), capture],
                                input=data, capture_output=True, timeout=60)
            if vm.returncode or len(vm.stdout) != len(want):
                row["model_error"] = f"{vm.returncode}: {vm.stderr.decode(errors='replace')[-350:]}"
                break
            row["model_sha256"] = hashlib.sha256(vm.stdout).hexdigest()
            row["pass"] = flags == [0,n,n,3,0] and hw == vm.stdout == want
            if not row["pass"]:
                for i, (h, v, s) in enumerate(zip(hw, vm.stdout, want, strict=True)):
                    if not h == v == s:
                        row["first_byte"] = [i, h, v, s]
                        break
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("native", "model", "report"):
        parser.add_argument("--"+flag, required=True, type=Path)
    args = parser.parse_args()

    def native_call(extra, data):
        return subprocess.run([str(args.native.resolve()), *extra], input=data, capture_output=True,
                              check=True, timeout=30).stdout

    report = checked(native_call, args.model)
    args.report.write_text(json.dumps(report, indent=2)+"\n")
    raise SystemExit(int(any(not row.get("pass") for rows in report["forms"].values() for row in rows)))
