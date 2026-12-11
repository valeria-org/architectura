"""Verify three-instruction sequences against both public C API lifter modes.

Use "inputs" to produce the stream for the native capture executable. Use
"verify" with its output and a current libarchsem build to compare the results.
"""
import argparse
import hashlib
import json
import random
import re
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from capi_machine import Machine

PC = 0x1000
FLAGS = (b"n", b"z", b"c", b"v")
FORM = re.compile(r"^SEQ\((\w+), (\d+), (0x\w+), (0x\w+), (0x\w+)\)", re.M)
CATALOG = Path(__file__).with_name("forms.def")
EDGES = (0, 1, 0xffffffffffffffff, 0x8000000000000000, 0x7fffffffffffffff,
         0x7ff0000000000000, 0xfff0000000000000, 0x7ff0000000000001,
         0x7fc0000180000000, 0x007fffff00800000, 0x807f807f807f807f)


def samples(count):
    for name, tag, *encoded in FORM.findall(CATALOG.read_text()):
        words = tuple(int(word, 16) for word in encoded)
        for seed in range(count):
            rng = random.Random((int(tag) << 32) + seed)
            registers = [rng.getrandbits(64) if seed % 4 else EDGES[(seed // 4 + i) % len(EDGES)]
                         for i in range(9)]
            nzcv = (seed & 15) << 28
            fpcr = (seed & 15) << 22
            fpsr = 0 if seed & 1 else rng.getrandbits(32) & 0x0800009f
            yield name, int(tag), words, seed, (*registers, nzcv, fpcr, fpsr)


def evaluate(machine, inputs):
    for i in range(3):
        machine.set_limbs(f"x{i}".encode(), inputs[i])
        machine.set_limbs(f"q{i}".encode(), *inputs[3 + i * 2:5 + i * 2])
    for i, flag in enumerate(FLAGS):
        machine.set_limbs(flag, (inputs[9] >> (31 - i)) & 1)
    machine.set_limbs(b"fpcr", inputs[10])
    machine.set_limbs(b"fpsr", inputs[11])
    machine.set_pc(machine.machine, PC)
    for i in range(3):
        machine.step_one()
        if machine.pc(machine.machine) != PC + 4 * (i + 1):
            raise ValueError(f"unexpected control flow at instruction {i + 1}")
    x = tuple(machine.reg(f"x{i}".encode()) for i in range(3))
    q = tuple(limb for i in range(3) for limb in machine.read_limbs(f"q{i}".encode(), 2))
    flags = sum(machine.reg(flag) << (31 - i) for i, flag in enumerate(FLAGS))
    return (*x, *q, flags, machine.reg(b"fpsr"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=128)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("inputs")
    verify = commands.add_parser("verify")
    verify.add_argument("--observations", type=Path, required=True)
    verify.add_argument("--library", type=Path, required=True)
    verify.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.cases <= 65536:
        parser.error("--cases must be between 1 and 65536")
    if args.command == "inputs":
        for _, tag, _, _, inputs in samples(args.cases):
            sys.stdout.buffer.write(struct.pack("<13Q", tag, *inputs))
        return 0

    results = {}
    with args.library.open("rb") as stream:
        library_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    for optimize in (False, True):
        rows = results["optimized" if optimize else "plain"] = {}
        machine = Machine(args.library, optimize=optimize)
        machine.enable_fixed_simd()
        challenge, observation = hashlib.sha256(), hashlib.sha256()
        try:
            with args.observations.open("rb") as stream:
                for name, tag, words, seed, inputs in samples(args.cases):
                    if name not in rows:
                        machine.load_code(PC, struct.pack("<3I", *words))
                        rows[name] = {"passed": 0, "mismatches": 0, "errors": 0}
                    row = rows[name]
                    raw = stream.read(88)
                    if len(raw) != 88:
                        raise ValueError("short native output")
                    actual = struct.unpack("<11Q", raw)
                    observation.update(raw)
                    challenge.update(struct.pack("<13Q", tag, *inputs))
                    try:
                        expected = evaluate(machine, inputs)
                    except (ValueError, RuntimeError) as err:
                        row["errors"] += 1
                        row.setdefault("first_error", {"seed": seed, "detail": str(err)})
                        continue
                    if expected == actual:
                        row["passed"] += 1
                    else:
                        row["mismatches"] += 1
                        row.setdefault("first_mismatch", {"seed": seed, "input": list(map(hex, inputs)),
                                                         "model": list(map(hex, expected)),
                                                         "hardware": list(map(hex, actual))})
                if stream.read(1):
                    raise ValueError("extra native output")
        finally:
            machine.close()
    report = {"cases_per_sequence": args.cases, "library_sha256": library_hash,
              "catalog_sha256": hashlib.sha256(CATALOG.read_bytes()).hexdigest(),
              "input_sha256": challenge.hexdigest(), "native_output_sha256": observation.hexdigest(),
              "forms": results}
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return int(any(row["errors"] or row["mismatches"] for mode in results.values() for row in mode.values()))


if __name__ == "__main__":
    sys.exit(main())
