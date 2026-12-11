"""Exhaust the integer and floating-point AdvSIMD modified-immediate encodings.

On Apple Silicon, generate and assemble the fixed table, then capture its results:
    python3 mod_immediates.py assembly > grid.S
    clang -dynamiclib grid.S -o libmod.dylib
    python3 mod_immediates.py capture --native ./libmod.dylib --observations observed.zip

On the model host, run the replay once per lifter mode:
    python3 mod_immediates.py replay --library PATH --observations observed.zip --report plain.json
    python3 mod_immediates.py replay --library PATH --observations observed.zip --report opt.json --optimized
"""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import struct
import zipfile

from campaign import signature


MASK64 = (1 << 64) - 1
MASK128 = (1 << 128) - 1
OLD = (0, MASK128, 0xdeadbeef13572468_55aa33cc0ff09669, 0x0123456789abcdef_f0e1d2c3b4a59687)
NATIVE = struct.Struct("<4Q")
PC = 0x1000


def forms():
    for q in (0, 1):
        for op in (0, 1):
            for cmode in range(16):
                if cmode == 15 and op and not q:  # no one-lane double-precision vector FMOV
                    continue
                halves = (False, True) if cmode == 15 and not op else (False,)
                for half in halves:
                    for imm in range(256):
                        word = (0x0f000400 | q << 30 | op << 29 | cmode << 12 | int(half) << 11
                                | (imm >> 5) << 16 | (imm & 31) << 5)
                        yield word, q, op, cmode, half, imm


def assembly():
    words = [form[0] for form in forms()]
    # Each eight-byte table entry executes one fixed word and returns to a common epilogue.
    # The unsigned bounds check precedes the only indirect branch.
    print(f"""
#if defined(__APPLE__)
#define ENTRY _observe_modified
#else
#define ENTRY observe_modified
#endif
.text
.p2align 2
.globl ENTRY
ENTRY:
    mrs x13, nzcv
    mov w9, #{len(words)}
    cmp w0, w9
    b.hs Linvalid
    mrs x14, fpsr
    ldr q0, [x1]
    ldp x10, x11, [x1, #16]
    msr nzcv, x10
    msr fpsr, x11
    adr x9, Ltable
    add x9, x9, w0, uxtw #3
    br x9
Linvalid:
    msr nzcv, x13
    mov w0, #1
    ret
Ldone:
    mrs x10, nzcv
    mrs x11, fpsr
    str q0, [x2]
    stp x10, x11, [x2, #16]
    msr nzcv, x13
    msr fpsr, x14
    mov w0, #0
    ret
.p2align 3
Ltable:""")
    for word in words:
        print(f"    .long 0x{word:08x}\n    b Ldone")


def expected(q, op, cmode, half, imm, old):
    keep = False
    if cmode < 12:
        width = 32 if cmode < 8 else 16
        shift = ((cmode & 7) // 2) * 8
        element = imm << shift
        keep = bool(cmode & 1)
        if op:
            element ^= (1 << width) - 1
    elif cmode < 14:
        width = 32
        shift = (cmode - 11) * 8
        element = (imm << shift) | ((1 << shift) - 1)
        if op:
            element ^= (1 << width) - 1
    elif cmode == 14:
        width = 64 if op else 8
        element = sum(((imm >> i) & 1) * (255 << (8 * i)) for i in range(8)) if op else imm
    else:
        exponent, fraction = (5, 10) if half else (11, 52) if op else (8, 23)
        b6 = (imm >> 6) & 1
        middle = ((1 << (exponent - 3)) - 1) if b6 else 0
        exp = ((1 - b6) << (exponent - 1)) | (middle << 2) | ((imm >> 4) & 3)
        width = 1 + exponent + fraction
        element = ((imm >> 7) << (width - 1)) | (exp << fraction) | ((imm & 15) << (fraction - 4))
    active = 128 if q else 64
    mask = (1 << active) - 1
    vector = element * (mask // ((1 << width) - 1))
    if keep:
        vector = (old & vector) if op else (old | vector) & mask
    return vector


def inputs(word, index):
    old = OLD[index]
    flags = ((word >> 5 ^ index) & 15) << 28
    status = (0, 0x08000000, 0x85, 0x0800009f)[index]
    return old & MASK64, old >> 64, flags, status


def capture(args):
    dll = ctypes.CDLL(str(args.native.resolve()))
    ptr = ctypes.POINTER(ctypes.c_uint64)
    dll.observe_modified.argtypes = [ctypes.c_uint32, ptr, ptr]
    dll.observe_modified.restype = ctypes.c_int
    output = (ctypes.c_uint64 * 4)()
    data = bytearray()
    report = {"version": 1, "identity": signature(args.native), "words": 0, "states": 0,
              "arithmetic_mismatches": 0, "first": {}}
    for tag, (word, *fields) in enumerate(forms()):
        report["words"] += 1
        for index, old in enumerate(OLD):
            before = inputs(word, index)
            if dll.observe_modified(tag, (ctypes.c_uint64 * 4)(*before), output):
                raise ValueError(f"native table rejected {tag}")
            actual = tuple(output)
            expected_q = expected(*fields, old)
            target = (expected_q & MASK64, expected_q >> 64, *before[2:])
            if actual != target:
                report["arithmetic_mismatches"] += 1
                report["first"].setdefault(str(fields[:-1]), {"word": hex(word), "index": index,
                                                            "actual": list(map(hex, actual)),
                                                            "oracle": list(map(hex, target))})
            data.extend(NATIVE.pack(*actual))
            report["states"] += 1
    report["raw_sha256"] = hashlib.sha256(data).hexdigest()
    tmp = args.observations.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifest.json", json.dumps(report, indent=2))
        z.writestr("states.bin", data)
    os.replace(tmp, args.observations)
    return int(bool(report["arithmetic_mismatches"]))


def replay(args):
    from capi_compare import file_hash
    from capi_machine import FLAGS, Machine
    with zipfile.ZipFile(args.observations) as z:
        manifest = json.loads(z.read("manifest.json"))
        raw = z.read("states.bin")
    if (manifest["version"] != 1 or manifest["words"] != 16640 or manifest["states"] != 66560
            or len(raw) != manifest["states"] * NATIVE.size or hashlib.sha256(raw).hexdigest() != manifest["raw_sha256"]):
        raise ValueError("invalid native corpus")
    report = {"library_sha256": file_hash(args.library), "observations_sha256": file_hash(args.observations),
              "optimized": args.optimized, "states": 0, "passed": 0, "groups": {}}
    machine = Machine(args.library, optimize=args.optimized)
    try:
        machine.enable_fixed_simd()
        for word, q, op, cmode, half, imm in forms():
            machine.load_code(PC, struct.pack("<I", word))
            group = f"q{q}-op{op}-cmode{cmode}-half{int(half)}"
            row = report["groups"].setdefault(group, {"states": 0, "mismatches": 0, "errors": 0})
            for index in range(len(OLD)):
                lo, hi, flags, fpsr = inputs(word, index)
                machine.set_limbs(b"q0", lo, hi)
                machine.set_limbs(b"fpsr", fpsr)
                for bit, name in enumerate(FLAGS):
                    machine.set_limbs(name, (flags >> (31 - bit)) & 1)
                machine.set_pc(machine.machine, PC)
                actual = NATIVE.unpack_from(raw, report["states"] * NATIVE.size)
                try:
                    machine.step_one()
                    if machine.pc(machine.machine) != PC + 4:
                        raise ValueError("unexpected control transfer")
                    model = (*machine.read_limbs(b"q0", 2), machine.nzcv(), machine.reg(b"fpsr"))
                    if model != actual:
                        row["mismatches"] += 1
                        row.setdefault("first", {"word": hex(word), "imm": imm, "index": index,
                                                 "hardware": list(map(hex, actual)), "model": list(map(hex, model))})
                    else:
                        report["passed"] += 1
                except (RuntimeError, ValueError) as err:
                    row["errors"] += 1
                    row.setdefault("first_error", {"word": hex(word), "index": index, "detail": str(err)})
                report["states"] += 1
                row["states"] += 1
    finally:
        machine.close()
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return int(report["states"] != report["passed"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("assembly")
    native = commands.add_parser("capture")
    native.add_argument("--native", type=Path, required=True)
    model = commands.add_parser("replay")
    model.add_argument("--library", type=Path, required=True)
    model.add_argument("--optimized", action="store_true")
    model.add_argument("--report", type=Path, required=True)
    for command in (native, model):
        command.add_argument("--observations", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "assembly":
        assembly()
        return 0
    return capture(args) if args.command == "capture" else replay(args)


if __name__ == "__main__":
    raise SystemExit(main())
