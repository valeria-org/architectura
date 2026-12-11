"""Compare successor addresses and register state using Architectura's public C API.

On an arm64 Mac, build native.c with clang -O2 and pass its executable to verify:
    python check.py verify --native ./control-flow --library ./libarchsem.dylib --report result.json
For separate hosts, use 'inputs' to write the binary input stream to stdout,
run control-flow on that stream, then pass its stdout file via --observations.
"""
import argparse
import ctypes as c
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import sys

CATALOG = Path(__file__).with_name("forms.def")
MASK = (1 << 64) - 1
PC = 0x7FFC
X0 = 0x456789ABDEADBEEF
LR = 0x1234
BIT_POSITIONS = [0, 1, 7, 15, 30, 31, 32, 47, 62, 63]
DATA = [0, MASK, 0xFFFFFFFF, 0xFFFFFFFF00000000] + [
    v for bit in BIT_POSITIONS for v in (1 << bit, MASK ^ (1 << bit))]


def forms():
    return [(name, int(word, 16), int(kind)) for name, word, kind in
            re.findall(r"^FORM\((\w+), 0x([0-9a-f]{8}), ([0-3])\)", CATALOG.read_text(), re.M)]


def samples(name):
    # Check every NZCV state. Each TBZ/TBNZ bit sees set/clear cases and
    # both CBZ widths see a zero low half with a nonzero high half.
    for data in DATA if name.startswith(("cb", "tb")) else DATA[:2]:
        for flags in range(16):
            yield data, flags << 28


def inputs():
    return b"".join(struct.pack("<3Q", word, data, flags)
                    for name, word, _ in forms() for data, flags in samples(name))


class Step(c.Structure):
    _fields_ = [("exit", c.c_uint32), ("control", c.c_uint32), ("address", c.c_uint64),
                ("instructions", c.c_uint64), ("detail", c.c_char_p), ("block", c.c_uint32),
                ("has_address", c.c_uint8), ("has_error_code", c.c_uint8),
                ("reserved", c.c_uint8 * 2), ("error_code", c.c_uint64)]


def check_status(status):
    if status != 0:
        raise RuntimeError(f"Architectura returned status {status}")


class Machine:
    def __init__(self, path):
        lib = c.CDLL(str(path.resolve()))
        p, pp, q = c.c_void_p, c.POINTER(c.c_void_p), c.c_uint64
        ptr = c.POINTER(q)

        def bind(name, args, result=c.c_int):
            fn = getattr(lib, "archsem_" + name)
            fn.argtypes, fn.restype = args, result
            return fn

        self.free = bind("machine_free", [p], None)
        self.free_lifter = bind("lifter_free", [p], None)
        self.machine, self.lifter = p(), p()
        check_status(bind("machine_new", [c.c_uint32, c.c_uint32, pp, pp])(3, 0, c.byref(self.machine), None))
        check_status(bind("lifter_new", [c.c_uint32, c.c_uint32, pp, pp])(3, 0, c.byref(self.lifter), None))
        self.set_reg = bind("machine_set_register", [p, c.c_char_p, ptr, c.c_size_t, pp])
        self.get_reg = bind("machine_get_register", [p, c.c_char_p, ptr, c.c_size_t, c.POINTER(c.c_uint16), pp])
        self.write = bind("machine_write_memory", [p, q, c.c_char_p, c.c_size_t, pp])
        self.set_pc = bind("machine_set_pc", [p, q], None)
        self.pc = bind("machine_pc", [p], q)
        self.step = bind("machine_step", [p, p, c.POINTER(Step), pp])

    def reg(self, name):
        v = c.c_uint64()
        check_status(self.get_reg(self.machine, name, c.byref(v), 1, None, None))
        return v.value

    def load(self, word):
        check_status(self.write(self.machine, PC, word.to_bytes(4, "little"), 4, None))

    def observe(self, data, flags, kind):
        flag_names = (b"n", b"z", b"c", b"v")
        for name, value in [(b"x0", X0), (b"x1", data), (b"x30", LR),
                            *((name, (flags >> (31-i)) & 1) for i, name in enumerate(flag_names))]:
            check_status(self.set_reg(self.machine, name, c.byref(c.c_uint64(value)), 1, None))
        self.set_pc(self.machine, PC)
        step = Step()
        check_status(self.step(self.machine, self.lifter, c.byref(step), None))
        if step.exit != 0 or step.instructions != 1:
            raise ValueError(f"exit={step.exit}, completed={step.instructions}, detail={step.detail!r}")
        pc = self.pc(self.machine)
        assert step.has_address and step.address == pc
        base = PC if kind == 2 else (PC & ~4095) if kind == 3 else 0
        nzcv = sum(self.reg(name) << (31-i) for i, name in enumerate(flag_names))
        return ((pc - PC) & MASK, (self.reg(b"x0") - base) & MASK, self.reg(b"x1"),
                nzcv, (self.reg(b"x30") - (PC if kind == 1 else 0)) & MASK)

    def close(self):
        self.free_lifter(self.lifter)
        self.free(self.machine)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inputs")
    verify = sub.add_parser("verify")
    group = verify.add_mutually_exclusive_group(required=True)
    group.add_argument("--native", type=Path)
    group.add_argument("--observations", type=Path)
    verify.add_argument("--library", type=Path, required=True)
    verify.add_argument("--report", type=Path, required=True)
    args = ap.parse_args()
    challenge = inputs()
    if args.cmd == "inputs":
        sys.stdout.buffer.write(challenge)
        return 0
    if args.native:
        actual = subprocess.run([str(args.native.resolve())], input=challenge, capture_output=True,
                                check=True, timeout=120).stdout
    else:
        actual = args.observations.read_bytes()
    assert len(actual) == len(challenge) // 24 * 40, "truncated or unexpected observation stream"
    records = iter(struct.iter_unpack("<5Q", actual))
    results = {}
    machine = Machine(args.library)
    try:
        for name, word, kind in forms():
            machine.load(word)
            row = results[name] = {"tested": 0, "mismatches": 0}
            for data, flags in samples(name):
                observed = next(records)
                try:
                    expected = machine.observe(data, flags, kind)
                except ValueError as exc:
                    row["error"] = str(exc)
                    continue
                row["tested"] += 1
                if observed != expected:
                    row["mismatches"] += 1
                    if "first" not in row:
                        row["first"] = {"x1": hex(data), "nzcv": hex(flags),
                                        "model": list(map(hex, expected)), "hardware": list(map(hex, observed))}
    finally:
        machine.close()
    with args.library.open("rb") as f:
        model_sha = hashlib.file_digest(f, "sha256").hexdigest()
    result = {"verified_utc": datetime.now(timezone.utc).isoformat(), "model_pc": hex(PC),
              "input_sha256": hashlib.sha256(challenge).hexdigest(),
              "native_output_sha256": hashlib.sha256(actual).hexdigest(), "library_sha256": model_sha,
              "forms": results}
    args.report.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    return int(any(r["mismatches"] or "error" in r for r in results.values()))


if __name__ == "__main__":
    sys.exit(main())
