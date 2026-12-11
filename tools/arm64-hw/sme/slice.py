"""Verify predicated SME tile-slice loads and stores in a private buffer."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess

import check


def forms():
    text = Path(__file__).with_name("slice.def").read_text()
    for fields in re.findall(r"^FORM\(([^)]+)\)", text, re.M):
        id_, name, word, *config = (s.strip() for s in fields.split(","))
        yield int(id_), name, int(word, 16), tuple(map(int, config))


def expected(n, config, parts):
    tile, offset, bits, vertical, store = config
    c = bits//8
    selected = (59 + offset) % (n//c)
    za = bytearray(parts[0])
    memory = bytearray(parts[1])
    for lane in range(n//c):
        pos = lane*c
        active = (parts[3][pos//8] >> (pos%8)) & 1
        row, col = (lane, selected) if vertical else (selected, lane)
        i = (row*c+tile)*n+col*c
        if store:
            if active:
                memory[pos:pos+c] = za[i:i+c]
        else:
            za[i:i+c] = memory[pos:pos+c] if active else bytes(c)
    return bytes(za+memory)


def checked(native_call, model):
    initial, n = struct.unpack("<2Q", native_call(["info"], b""))
    assert initial == 0 and n in range(16, 257, 16)
    report = {"utc": datetime.now(timezone.utc).isoformat(), "svl_bytes": n, "forms": {}}
    for id_, name, word, config in forms():
        rows = report["forms"][name] = []
        for seed, mode in ((11, "all"), (29, "inactive"), (37, "alternating"), (73, "random")):
            parts = check.frame(n, seed, mode)
            data = b"".join(parts)
            want = expected(n, config, parts)
            row = {"seed": seed, "predicate": mode, "word": f"{word:08x}",
                   "oracle_sha256": hashlib.sha256(want).hexdigest()}
            rows.append(row)
            hw = native_call(["mem"], struct.pack("<Q", id_) + data)
            flags = list(struct.unpack("<5Q", hw[:40]))
            hw = hw[40:]
            assert len(hw) == n*n+n
            row["svcr_rdsvl_cntb_active_restored"] = flags
            row["hardware_sha256"] = hashlib.sha256(hw).hexdigest()
            vm = subprocess.run([str(model.resolve()), f"{word:x}", str(n), "mem"],
                                input=data, capture_output=True, timeout=60)
            if vm.returncode or len(vm.stdout) != n*n+n:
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
