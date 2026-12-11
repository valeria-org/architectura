"""Verify scalar floating-point conditional selects and comparisons against hardware.

From this directory on Apple Silicon:
    python3 condition_grid.py assembly > conditions.S
    clang -dynamiclib conditions.S -o libconditions.dylib
    python3 condition_grid.py capture --native ./libconditions.dylib --observations observed.zip

Replay on the model host. Run again with --optimized and a separate report
to compare the optimizing lifter:
    python condition_grid.py replay --library PATH --observations observed.zip --report plain.json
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


OLD = 0x5ca7f30dcf194089_bdf51541f42ceb6f
MASK64 = (1 << 64) - 1
RECORD = struct.Struct("<4Q")  # Q0 (low then high), NZCV and FPSR
PC = 0x1000


def forms():
    for width, base in ((16, 0x1ee00000), (32, 0x1e200000), (64, 0x1e600000)):
        for cond in range(16):
            for rn, rm in ((1, 2), (0, 2), (1, 0), (0, 0)):
                word = base | rm << 16 | cond << 12 | 0xc00 | rn << 5
                yield word, "fcsel", width, cond, rn, rm, 0
            for imm in range(16):
                for op, signal in (("fccmp", 0), ("fccmpe", 1)):
                    word = base | 2 << 16 | cond << 12 | 0x420 | signal << 4 | imm
                    yield word, op, width, cond, 1, 2, imm


def assembly():
    words = [f[0] for f in forms()]
    # Each entry is one fixed encoding and a branch to the common epilogue.
    # Incoming pointers address only the supplied register files.
    print(f"""
#if defined(__APPLE__)
#define ENTRY _observe_condition
#else
#define ENTRY observe_condition
#endif
.text
.p2align 2
.globl ENTRY
ENTRY:
    mrs x13, nzcv
    cmp w0, #{len(words)}
    b.hs Linvalid
    mrs x14, fpsr
    mrs x15, fpcr
    ldp q0, q1, [x1]
    ldr q2, [x1, #32]
    ldp x10, x11, [x1, #48]
    msr fpcr, xzr
    msr fpsr, x11
    msr nzcv, x10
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
    msr fpcr, x15
    msr fpsr, x14
    msr nzcv, x13
    mov w0, #0
    ret
.p2align 3
Ltable:""")
    for word in words:
        print(f"    .long 0x{word:08x}\n    b Ldone")


def condition(cond, flags):
    n, z, c, v = (bool(flags & (1 << bit)) for bit in (3, 2, 1, 0))
    return (z, not z, c, not c, n, not n, v, not v, c and not z,
            not c or z, n == v, n != v, not z and n == v, z or n != v,
            True, True)[cond]


def scenarios(width):
    fraction = {16: 10, 32: 23, 64: 52}[width]
    sign = 1 << (width - 1)
    infinity = sign - (1 << fraction)
    one = ((1 << (width - fraction - 2)) - 1) << fraction
    qnan = infinity | (1 << (fraction - 1)) | 3
    snan = infinity | 7
    # Input pairs with known NZCV on an executed comparison and NaN type.
    # Cover equality, ordering, signed zero, infinity and NaNs in either input.
    return ((one, one, 6, ""), (sign | one, one, 8, ""), (one, sign | one, 2, ""),
            (sign, 0, 6, ""), (infinity, one, 2, ""), (qnan, one, 3, "quiet"),
            (one, sign | snan, 3, "signaling"), (snan, qnan, 3, "signaling"))


def cases(width):
    mask = (1 << width) - 1
    for flags in range(16):
        for i, (a, b, compared, nan) in enumerate(scenarios(width)):
            q1 = ((OLD ^ (1 << 127)) & ~mask) | a
            q2 = ((~OLD & ((1 << 128) - 1)) & ~mask) | b
            status = (0, 0x08000000, 0x80, 0x08000011)[(i + flags) % 4]
            yield (OLD, q1, q2), flags, status, compared, nan


def parts(q):
    return q & MASK64, q >> 64


def expected(form, case):
    _, op, width, cond, rn, rm, immediate = form
    vectors, flags, status, compared, nan = case
    taken = condition(cond, flags)
    if op == "fcsel":
        value = vectors[rn if taken else rm] & ((1 << width) - 1)
        return *parts(value), flags << 28, status
    raises_invalid = taken and (nan == "signaling" or bool(nan) and op == "fccmpe")
    return *parts(vectors[0]), (compared if taken else immediate) << 28, status | int(raises_invalid)


def inputs(case):
    vectors, flags, status, _, _ = case
    return [limb for q in vectors for limb in parts(q)] + [flags << 28, status]


def capture(args):
    lib = ctypes.CDLL(str(args.native.resolve()))
    ptr = ctypes.POINTER(ctypes.c_uint64)
    lib.observe_condition.argtypes = [ctypes.c_uint32, ptr, ptr]
    lib.observe_condition.restype = ctypes.c_int
    out = (ctypes.c_uint64 * 4)()
    data = bytearray()
    manifest = {"version": 1, "identity": signature(args.native), "words": 0, "states": 0,
                "oracle_mismatches": 0, "first_by_operation": {}}
    for tag, form in enumerate(forms()):
        manifest["words"] += 1
        for case in cases(form[2]):
            if lib.observe_condition(tag, (ctypes.c_uint64 * 8)(*inputs(case)), out):
                raise ValueError(f"native table rejected {tag}")
            actual, target = tuple(out), expected(form, case)
            if actual != target:
                manifest["oracle_mismatches"] += 1
                manifest["first_by_operation"].setdefault(form[1], {
                    "word": hex(form[0]), "input": inputs(case), "actual": actual, "oracle": target})
            data.extend(RECORD.pack(*actual))
            manifest["states"] += 1
    manifest["raw_sha256"] = hashlib.sha256(data).hexdigest()
    temporary = args.observations.with_suffix(".tmp")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))
        archive.writestr("states.bin", data)
    os.replace(temporary, args.observations)
    return int(bool(manifest["oracle_mismatches"]))


def replay(args):
    from capi_compare import file_hash, state
    from capi_machine import Machine

    with zipfile.ZipFile(args.observations) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        raw = archive.read("states.bin")
    words = list(forms())
    count = len(words) * 16 * len(scenarios(16))
    if (manifest["version"] != 1 or manifest["words"] != len(words) or manifest["states"] != count
            or len(raw) != count * RECORD.size or hashlib.sha256(raw).hexdigest() != manifest["raw_sha256"]):
        raise ValueError("invalid native corpus")
    report = {"library_sha256": file_hash(args.library), "observations_sha256": file_hash(args.observations),
              "optimized": args.optimized, "states": 0, "errors": 0, "mismatches": 0, "first_by_operation": {}}
    machine = Machine(args.library, optimize=args.optimized)
    try:
        machine.enable_fixed_simd()
        for word, op, width, *_ in words:
            machine.load_code(PC, struct.pack("<I", word))
            for case in cases(width):
                values = inputs(case)
                registers = (0, 0, 0, *values[:7], 0, values[7])
                actual = RECORD.unpack_from(raw, report["states"] * RECORD.size)
                try:
                    model = state(machine, registers)[1:]
                    mismatch = model != actual
                    report["mismatches"] += int(mismatch)
                except (RuntimeError, ValueError) as err:
                    mismatch, model = True, str(err)
                    report["errors"] += 1
                if mismatch:
                    report["first_by_operation"].setdefault(op, {
                        "word": hex(word), "input": values, "hardware": actual, "model": model})
                report["states"] += 1
    finally:
        machine.close()
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return int(bool(report["mismatches"] or report["errors"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("assembly")
    native = commands.add_parser("capture")
    native.add_argument("--native", type=Path, required=True)
    model = commands.add_parser("replay")
    model.add_argument("--library", type=Path, required=True)
    model.add_argument("--report", type=Path, required=True)
    model.add_argument("--optimized", action="store_true")
    for command in (native, model):
        command.add_argument("--observations", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "assembly":
        assembly()
        return 0
    return capture(args) if args.command == "capture" else replay(args)


if __name__ == "__main__":
    raise SystemExit(main())
