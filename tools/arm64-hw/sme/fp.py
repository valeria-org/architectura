"""Compare floating outer products and indexed widening multiplies on streaming ZA.

Run with the same --native, --model and --report paths as check.py.
Use --suite indexed to check per-segment FP16 and BF16 broadcasts.
The native probe captures FPCR and FPSR immediately after the matrix instruction.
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


def forms(filename="fp.def"):
    lines = Path(__file__).with_name(filename).read_text()
    for fields in re.findall(r"^FORM\(([^)]+)\)", lines, re.M):
        id_, name, word, *config = (s.strip() for s in fields.split(","))
        yield int(id_), name, int(word, 16), tuple(map(int, config))


def value(name, bits, bf):
    """Canonical source or destination encoding for exact values and special operands."""
    frac = 7 if bf and bits == 16 else {16: 10, 32: 23, 64: 52}[bits]
    sign = 1 << (bits-1)
    bias = (1 << (bits-frac-2)) - 1
    one = bias << frac
    inf = (sign-1) ^ ((1<<frac)-1)
    return {"zero": 0, "negzero": sign, "one": one, "two": one+(1<<frac),
            "three": one+(3<<(frac-1)), "four": one+(2<<frac),
            "ten": one+(3<<frac)+(1<<(frac-2)), "minus_two": sign | (one+(1<<frac)),
            "sixteen": one+(4<<frac), "minus_eight": sign | (one+(3<<frac)),
            "snan": inf+1, "qnan": inf+(1<<(frac-1))+9, "default_nan": inf+(1<<(frac-1)),
            "inf": inf, "neginf": sign|inf,
            "min_sub": 1, "neg_sub": sign|1, "max_finite": inf-1,
            "min_norm": 1<<frac, "half_ulp": (bias-frac-1)<<frac}[name]


# (case, FPCR, pre-existing FPSR). Unpredicated exceptional cases use both
# cleared and pre-set FPSR, exposing an unexpected set or clear.
CASES = (
    ("exact", 0, 0), ("snan", 0, 0), ("zero_inf", 0, 0x08000090),
    ("infinity", 0, 0x1f), ("inactive", 0, 0x0800009f),
    ("edges", 0, 0), ("edges", 1<<22, 0x80), ("edges", 2<<22, 0x10),
    ("edges", (1<<24)|(1<<19), 0x08000000), ("edges", 3, 0x80),
    ("edges", (1<<13)|3, 1),
    ("partial_pair", 0, 0), ("disjoint_pairs", 0, 0x80),
)


def frame(n, conf, case):
    tile, bits, src, bf, sub = conf
    c, s = bits//8, src//8
    shape = {
        "exact": ("two", "three", "four"), "snan": ("snan", "one", "four"),
        "zero_inf": ("zero", "inf", "one"), "infinity": ("inf", "one", "four"),
        "inactive": ("snan", "inf", "qnan"),
    }
    if case in ("partial_pair", "disjoint_pairs"):
        shapes = [("two", "inf"), ("three", "inf"), ("qnan",) if case == "disjoint_pairs" else ("one",)]
    elif case == "edges":
        shapes = [
            ("one", "negzero", "zero", "inf", "snan", "neg_sub", "max_finite",
             "min_norm", "qnan", "minus_two", "min_sub", "half_ulp"),
            ("negzero", "one", "min_norm", "qnan", "two", "min_sub", "max_finite",
             "inf", "snan", "half_ulp", "minus_two", "neginf"),
            ("one", "qnan", "min_sub", "negzero", "zero", "inf", "max_finite", "snan"),
        ]
    else:
        shapes = [(v,) for v in shape[case]]

    def packed(pattern, count, width, bf16):
        return b"".join(value(pattern[i%len(pattern)], width, bf16).to_bytes(width//8, "little")
                        for i in range(count))

    za = bytearray(random.Random(873).randbytes(n*n))
    for row in range(n//c):
        pos = (row*c+tile)*n
        pattern = shapes[2][row%len(shapes[2]):]+shapes[2][:row%len(shapes[2])]
        za[pos:pos+n] = packed(pattern, n//c, bits, bf)
    a = packed(shapes[0], n//s, src, bf)
    b = packed(shapes[1], n//s, src, bf)
    pa = bytes(n//8) if case == "inactive" else bytes([255])*(n//8)
    pb = bytes([255])*(n//8)
    if case in ("partial_pair", "disjoint_pairs"):
        # Halfword sources. The first pair is fully active only in partial_pair.
        pa = bytes([0x11])*(n//8)
        if case == "disjoint_pairs":
            pb = bytes([0x44])*(n//8)

    # Exact controls, infinities and masked cells have a direct arithmetic oracle.
    # Mixed exception inputs retain hardware and lift results independently.
    expected = None
    if case in ("inactive", "disjoint_pairs"):
        expected = bytes(za)
    if case in ("exact", "infinity", "partial_pair"):
        want = bytearray(za)
        if case == "partial_pair":
            # The inactive second A becomes +0, and its active B is infinity.
            word = "default_nan"
        elif case == "infinity":
            word = "neginf" if sub else "inf"
        elif bits == src:
            word = "minus_two" if sub else "ten"
        else:
            word = "minus_eight" if sub else "sixteen"
        row_bytes = packed((word,), n//c, bits, bf)
        for row in range(n//c):
            pos = (row*c+tile)*n
            want[pos:pos+n] = row_bytes
        expected = bytes(want)
    return bytes(za)+a+b+pa+pb, expected


INDEXED_CASES = ((11, 0, 0), (23, 0, 0x08000090), (37, 1 << 22, 0x10))


def indexed_frame(n, config, seed):
    groups, _, _, bf, subtract, offset, index = config
    stride = n // groups
    first = ((61 + offset) % stride) & ~1
    rows = {first + g * stride + r for g in range(groups) for r in range(2)}
    za = bytearray(struct.pack("<f", 4096) * (n*n//4))

    def vector(reg):
        # Every halfword lane and all four 128-bit segments differ on the M5.
        vals = [(17 * lane + 11 * reg + seed) % 61 - 30 for lane in range(n//2)]
        if bf:
            return b"".join(struct.pack("<f", v)[2:] for v in vals)
        return struct.pack(f"<{len(vals)}e", *vals)

    # Native Z0/Z1/Z4..Z7 initially alias the input bytes for ZA rows 0..5.
    # At shorter SVLs an updated row may overlap these fixtures: leave that
    # row initialized to exact 4096 so its two interpretations remain finite.
    for row, reg in enumerate((0, 1, 4, 5, 6, 7)):
        if row not in rows:
            za[row*n:(row+1)*n] = vector(reg)
    a, b = vector(2), vector(3)
    zs = [za[:n], za[n:2*n], a, b, za[2*n:3*n]]
    want = bytearray(za)

    def half(z, lane):
        raw = z[2*lane:2*lane+2]
        return struct.unpack("<f", bytes(2) + raw)[0] if bf else struct.unpack("<e", raw)[0]

    rhs = zs[3 if groups == 1 else 4]
    for member in range(groups):
        lhs = zs[2 if groups == 1 else member]
        for lane in range(n//2):
            row, col = first + member * stride + lane % 2, lane // 2
            product = half(lhs, lane) * half(rhs, (lane // 8) * 8 + index)
            struct.pack_into("<f", want, row*n + col*4, 4096 - product if subtract else 4096 + product)
    return bytes(za) + a + b + bytes(n//4), bytes(want)


def checked(native_call, model, selected=None, cases=CASES, catalog=forms, make_frame=frame):
    prior, n = struct.unpack("<2Q", native_call(["info"], b""))
    assert prior == 0 and n in range(16, 257, 16)
    report = {"utc": datetime.now(timezone.utc).isoformat(), "svl_bytes": n, "forms": {}}
    for id_, name, word, conf in catalog():
        if selected is not None and name not in selected:
            continue
        rows = report["forms"][name] = []
        for case, fpcr, fpsr in cases:
            if case in ("partial_pair", "disjoint_pairs") and conf[1:3] != (32,16):
                continue
            data, exact = make_frame(n, conf, case)
            row = {"case": case, "word": f"{word:08x}", "fpcr": fpcr, "fpsr": fpsr}
            rows.append(row)
            try:
                hw = native_call(["fp"], struct.pack("<Q", id_) + data + struct.pack("<2Q", fpcr, fpsr))
            except subprocess.CalledProcessError as e:
                row["native_exit"] = e.returncode
                break
            assert len(hw) == 120+n*n
            ctr = list(struct.unpack("<15Q", hw[:120]))
            hw = hw[120:]
            row["svcr_rdsvl_cntb_active_restored"] = ctr[:5]
            row["fpcr_fpsr_before_applied_observed_restored"] = ctr[5:13]
            row["fpsr_after_smstart_smstop"] = ctr[13:]
            row["hardware_sha256"] = hashlib.sha256(hw).hexdigest()
            p = subprocess.run([str(model.resolve()), f"{word:x}", str(n), f"{fpcr:x}", f"{fpsr:x}"],
                               input=data, capture_output=True, timeout=160)
            if p.returncode or len(p.stdout) != n*n+8:
                row["model_error"] = f"{p.returncode}: {p.stderr.decode(errors='replace')[-350:]}"
                break
            vm = p.stdout[:-8]
            observed = list(struct.unpack("<2I", p.stdout[-8:]))
            row["model_sha256"] = hashlib.sha256(vm).hexdigest()
            row["model_fpcr_fpsr"] = observed
            if exact is not None:
                row["oracle_sha256"] = hashlib.sha256(exact).hexdigest()
            row["pass"] = (ctr[:5] == [0,n,n,3,0] and ctr[7:9] == ctr[9:11] == observed == [fpcr,fpsr]
                           and ctr[5:7] == ctr[11:13] and ctr[13:] == [0x0800009f]*2
                           and hw == vm and (exact is None or hw == exact))
            if hw != vm:
                c = conf[1]//8
                changed = [i for i in range(0,n*n,c) if hw[i:i+c] != vm[i:i+c]]
                i = changed[0]
                row.update(different_cells=len(changed), first_cell=[i//n, (i%n)//c],
                           hardware_cell=hw[i:i+c][::-1].hex(), model_cell=vm[i:i+c][::-1].hex())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--native", type=Path)
    source.add_argument("--capture", type=Path)
    parser.add_argument("--suite", choices=["outer", "indexed"], default="outer")
    for flag in ("model", "report"):
        parser.add_argument("--"+flag, required=True, type=Path)
    args = parser.parse_args()

    def native_call(extra, data):
        return subprocess.run([str(args.native.resolve()), *extra], input=data, capture_output=True,
                              check=True, timeout=30).stdout

    if args.capture:
        from group import replay_capture
        native_call = replay_capture(args.capture, "fp")
    if args.suite == "indexed":
        report = checked(native_call, args.model, cases=INDEXED_CASES,
                         catalog=lambda: forms("fp_multiply.def"), make_frame=indexed_frame)
    else:
        report = checked(native_call, args.model)
    args.report.write_text(json.dumps(report, indent=2)+"\n")
    raise SystemExit(int(any(not row.get("pass") for rows in report["forms"].values() for row in rows)))
