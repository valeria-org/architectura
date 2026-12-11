"""Check predicated streaming Z-register memory transfers on private byte arrays."""
import argparse
import base64
import ctypes as c
from dataclasses import dataclass
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import platform
import random
import re
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ZREGS = (31, 0, 1, 2)
PREGS = (0, 3, 7)
FIELDS = struct.Struct("<QqQ")
MODE = struct.Struct("<6Q")
PREDICATES = ("empty", "all", "first", "last", "alternating", "middle", "sparse", "ignored_bits")
BASE = 0x8000
PC = 0x1000


@dataclass(frozen=True)
class Form:
    word: int
    asm: str
    load: bool
    regs: int
    sign: bool
    mem: int
    lane: int
    predicate: int
    immediate: int
    indexed: bool


def catalog():
    forms = []
    for line in (HERE / "forms.def").read_text().splitlines():
        idx, hexword, asm = re.fullmatch(r'FORM\((\d+), (0x[0-9a-f]{8}), "(.*?)"\)', line).groups()
        if int(idx) != len(forms):
            raise ValueError("noncontiguous catalog id")
        op, count, sign, width = re.match(r"(ld|st)([1-4])(s?)([bhwd])", asm).groups()
        z = re.findall(r"z(\d+)\.([bhsd])", asm)
        if tuple(int(k) for k, _ in z) != ZREGS[:int(count)]:
            raise ValueError(asm)
        pred = int(re.search(r", p([037])", asm)[1])
        imm = re.search(r"#(-?\d+), mul vl", asm)
        forms.append(Form(int(hexword, 16), asm, op == "ld", int(count), bool(sign),
                          1 << "bhwd".index(width), 1 << "bhsd".index(z[0][1]), pred,
                          int(imm[1]) if imm else 0, "x13" in asm))
    return forms


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def initial(f, case, n):
    rng = random.Random((f.word << 32) + case)
    z = rng.randbytes(4 * n)
    p = bytearray(rng.randbytes(3 * n // 8))
    lanes = n // f.lane
    mode = PREDICATES[case % len(PREDICATES)]
    selected = 0
    for i in range(lanes):
        on = (mode == "all" or mode == "first" and i == 0 or mode == "last" and i == lanes - 1
              or mode == "alternating" and i % 2 == (case // 8) % 2
              or mode == "middle" and lanes // 4 <= i < 3 * lanes // 4
              or mode == "sparse" and rng.randrange(4) == 0)
        selected |= int(on) << (i * f.lane)
        if mode == "ignored_bits":
            selected |= ((1 << (f.lane - 1)) - 1) << (i * f.lane + 1)
    k = PREGS.index(f.predicate) * n // 8
    p[k:k + n // 8] = selected.to_bytes(n // 8, "little")
    index = (-3, -1, 0, 2, 3)[case % 5]
    misalign = case % 4
    memory = bytearray(rng.randbytes(14 * n + 64))
    start = address(f, n, index, misalign)
    # Include the boundaries for every memory element width in the source.
    endpoints = (0, (1 << (8 * f.mem - 1)) - 1, 1 << (8 * f.mem - 1), (1 << (8 * f.mem)) - 1)
    if case < 8:
        for i in range(lanes * f.regs):
            pos = start + i * f.mem
            memory[pos:pos + f.mem] = endpoints[(i + case) % 4].to_bytes(f.mem, "little")
    return index, misalign, z + bytes(p) + bytes(memory)


def address(f, n, index, misalign):
    pos = 6 * n + 32 + misalign + f.immediate * (n // f.lane * f.mem)
    if f.indexed:
        pos += index * f.mem
    if not 0 <= pos <= 14 * n + 64 - (n // f.lane * f.mem * f.regs):
        raise ValueError("transfer footprint exceeds private arena")
    return pos


def split(data, n):
    end = 4 * n + 3 * n // 8
    return data[:4 * n], data[4 * n:end], data[end:]


def expected(f, n, index, misalign, data):
    z, p, mem = split(data, n)
    out, arena = bytearray(z), bytearray(mem)
    pos = address(f, n, index, misalign)
    k = PREGS.index(f.predicate) * n // 8
    pred = int.from_bytes(p[k:k + n // 8], "little")
    for lane in range(n // f.lane):
        active = (pred >> (lane * f.lane)) & 1
        for r in range(f.regs):
            off = r * n + lane * f.lane
            if f.load:
                v = int.from_bytes(mem[pos:pos + f.mem], "little", signed=f.sign) if active else 0
                out[off:off + f.lane] = v.to_bytes(f.lane, "little", signed=f.sign)
            elif active:
                arena[pos:pos + f.mem] = z[off:off + f.mem]
            pos += f.mem
    return bytes(out + p + arena)


def xor(a, b):
    return bytes(x ^ y for x, y in zip(a, b, strict=True))


def capture(args):
    native = args.native.resolve()
    before = file_hash(native)
    header = subprocess.run([native], input=b"", capture_output=True, check=True).stdout
    prior, n = struct.unpack("<2Q", header)
    if prior or n not in range(16, 257, 16):
        raise ValueError("unexpected entry mode or streaming vector length")
    forms = catalog()
    inputs, observed, modes = (hashlib.sha256() for _ in range(3))
    deltas = []
    for i, f in enumerate(forms):
        cases = [initial(f, j, n) for j in range(args.count)]
        raw = b"".join(FIELDS.pack(i, idx, off) + data for idx, off, data in cases)
        result = subprocess.run([native], input=raw, capture_output=True)
        size = len(cases[0][2]) + MODE.size
        if result.returncode or result.stdout[:16] != header or len(result.stdout) != 16 + size * args.count:
            raise ValueError(f"{f.asm}: native rc={result.returncode}, bytes={len(result.stdout)}")
        inputs.update(raw)
        for case, (_, _, data) in enumerate(cases):
            pos = 16 + case * size
            ctrl = result.stdout[pos:pos + MODE.size]
            if MODE.unpack(ctrl) != (0, n, n, 1, 0, 0):
                raise ValueError(f"{f.asm}: unexpected SVCR/SVL/CNTB/base: {MODE.unpack(ctrl)}")
            modes.update(ctrl)
            actual = result.stdout[pos + MODE.size:pos + size]
            observed.update(actual)
            deltas.append(xor(actual, data))
    if file_hash(native) != before:
        raise ValueError("native binary changed during capture")
    source = {"native_sha256": before, "machine": platform.machine(), "utc": datetime.now(timezone.utc).isoformat()}
    if platform.system() == "Darwin":
        source["cpu"] = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        source["macos"] = subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip()
        source["macos_build"] = subprocess.check_output(["sw_vers", "-buildVersion"], text=True).strip()
    result = {"format": "arm64-streaming-memory-v1", "source": source, "svl": n, "count": args.count,
              "forms": [(f.word, f.asm) for f in forms], "mode_per_case": [0, n, n, 1, 0, 0],
              "mode_sha256": modes.hexdigest(), "input_sha256": inputs.hexdigest(),
              "hardware_sha256": observed.hexdigest(),
              "xor_state": base64.b64encode(b"".join(deltas)).decode("ascii")}
    args.output.write_bytes(gzip.compress(json.dumps(result, separators=(",", ":")).encode(), mtime=0))


class Register(c.Structure):
    _fields_ = [("cid", c.c_uint32), ("offset", c.c_uint16), ("bits", c.c_uint16),
                ("bank", c.c_uint8), ("role", c.c_uint8), ("reserved", c.c_uint8 * 6),
                ("name", c.c_char_p)]


class Model:
    def __init__(self, path, n, optimize):
        sys.path.insert(0, str(HERE.parent))
        from capi_machine import Machine, Step, check_status
        self.api = Machine(path, optimize=optimize)
        self.Step = Step
        self.n = n
        lib = c.CDLL(str(path.resolve()))
        p, q = c.c_void_p, c.c_uint64
        def bind(name, args, restype=c.c_int):
            fn = getattr(lib, "archsem_" + name)
            fn.restype, fn.argtypes = restype, args
            return fn
        self.lift = bind("lift_instruction", [p, c.c_char_p, c.c_size_t, q, c.POINTER(p), p])
        self.free = bind("fragment_free", [p], None)
        self.execute = bind("machine_execute", [p, p, c.POINTER(Step), p])
        self.read = bind("machine_read_memory", [p, q, p, c.c_size_t], c.c_size_t)
        by_id = bind("machine_set_register_by_id", [p, c.POINTER(Register), c.POINTER(q), c.c_size_t, p])
        # AArch64 system register descriptors from the public ABI and registers.asem.
        # SME implemented/permitted, nonstreaming SVE unavailable, SM=1, ZA_EN=0.
        check_status(self.api.bind_arm64(self.api.machine, 128, n * 8, 2, 2, None))
        for cid, value in ((1281, 1), (1282, 0)):
            desc = Register(cid=cid, bits=1, bank=1, role=2)
            check_status(by_id(self.api.machine, c.byref(desc), c.byref(q(value)), 1, None))

    def fragment(self, word):
        frag = c.c_void_p()
        if self.lift(self.api.lifter, struct.pack("<I", word), 4, PC, c.byref(frag), None):
            raise RuntimeError(f"unable to lift {word:08x}")
        return frag

    def run(self, frag, index, misalign, data):
        api, n = self.api, self.n
        z, p, mem = split(data, n)
        for prefix, nums, values, active, width in (
            ("z", ZREGS, z, n, 256), ("p", PREGS, p, n // 8, 32)
        ):
            for i, reg in enumerate(nums):
                part = values[i * active:(i + 1) * active]
                api.set_limbs(f"{prefix}{reg}".encode(), *struct.unpack(f"<{width // 8}Q", part.ljust(width, b"\0")))
        base = BASE + 6 * n + 32 + misalign
        api.set_limbs(b"x12", base)
        api.set_limbs(b"x13", index % 2**64)
        api.load_code(BASE, mem)
        api.set_pc(api.machine, PC)
        step = self.Step()
        rc = self.execute(api.machine, frag, c.byref(step), None)
        if rc or step.exit or api.pc(api.machine) != PC + 4:
            raise RuntimeError(f"status={rc}, exit={step.exit}, detail={step.detail!r}")
        if api.reg(b"x12") != base or api.reg(b"x13") != index % 2**64:
            raise RuntimeError("scalar address register changed")
        out = bytearray()
        for prefix, nums, active, size in (("z", ZREGS, n, 32), ("p", PREGS, n // 8, 4)):
            for r in nums:
                out.extend(struct.pack(f"<{size}Q", *api.read_limbs(f"{prefix}{r}".encode(), size))[:active])
        arena = c.create_string_buffer(len(mem))
        if self.read(api.machine, BASE, arena, len(mem)) != len(mem):
            raise RuntimeError("incomplete model arena")
        return bytes(out) + arena.raw


def compare(stats, f, case, n, actual, hardware):
    stats["cases"] += 1
    if actual == hardware:
        return
    stats["mismatches"] += 1
    if f.asm in stats["first_per_form"]:
        return
    if isinstance(actual, str):
        witness = {"error": actual}
    else:
        offset = next(i for i, (a, b) in enumerate(zip(actual, hardware, strict=True)) if a != b)
        z, p, _ = split(hardware, n)
        region = (f"z{ZREGS[offset // n]}" if offset < len(z) else
                  f"p{PREGS[(offset - len(z)) // (n // 8)]}" if offset < len(z) + len(p) else "arena")
        witness = {"region": region, "offset": offset, "model_or_oracle_byte": actual[offset],
                   "hardware_byte": hardware[offset]}
    stats["first_per_form"][f.asm] = {"case": case, **witness}


def replay(args):
    doc = json.loads(gzip.decompress(args.observations.read_bytes()))
    forms, count, n = catalog(), doc["count"], doc["svl"]
    if (doc["format"] != "arm64-streaming-memory-v1"
            or doc["forms"] != [[f.word, f.asm] for f in forms]
            or n not in range(16, 257, 16) or not 1 <= count <= 64
            or doc["mode_per_case"] != [0, n, n, 1, 0, 0]):
        raise ValueError("unexpected capture format, catalog, or control state")
    delta = base64.b64decode(doc["xor_state"], validate=True)
    ptr = 0
    lib_hash = file_hash(args.library)
    models = {k: Model(args.library, n, k == "optimized") for k in ("plain", "optimized")}
    stats = {k: {"cases": 0, "mismatches": 0, "first_per_form": {}} for k in ("independent", *models)}
    inputs, observed, modes = (hashlib.sha256() for _ in range(3))
    try:
        for i, f in enumerate(forms):
            fragments = {}
            try:
                for kind, model in models.items():
                    fragments[kind] = model.fragment(f.word)
                for case in range(count):
                    idx, off, data = initial(f, case, n)
                    actual = xor(data, delta[ptr:ptr + len(data)])
                    ptr += len(data)
                    inputs.update(FIELDS.pack(i, idx, off) + data)
                    observed.update(actual)
                    modes.update(MODE.pack(*doc["mode_per_case"]))
                    compare(stats["independent"], f, case, n, expected(f, n, idx, off, data), actual)
                    for kind, model in models.items():
                        try:
                            got = model.run(fragments[kind], idx, off, data)
                        except (ValueError, RuntimeError) as error:
                            got = str(error)
                        compare(stats[kind], f, case, n, got, actual)
            finally:
                for kind, frag in fragments.items():
                    models[kind].free(frag)
            if (i + 1) % 25 == 0:
                print(f"{i + 1}/{len(forms)} forms replayed", file=sys.stderr, flush=True)
    finally:
        for model in models.values():
            model.api.close()
    if (ptr != len(delta) or observed.hexdigest() != doc["hardware_sha256"]
            or inputs.hexdigest() != doc["input_sha256"] or modes.hexdigest() != doc["mode_sha256"]):
        raise ValueError("capture digest mismatch")
    if file_hash(args.library) != lib_hash:
        raise ValueError("model library changed during replay")
    print(json.dumps({"forms": len(forms), "inputs_per_form": count, "predicate_patterns": PREDICATES,
                      "source": doc["source"], "svl_bytes": n, "svcr_before_active_after": [0, 1, 0],
                      "z_registers": ZREGS, "predicate_registers": PREGS, "arena_bytes": 14 * n + 64,
                      "oracle_sha256": file_hash(args.observations), "library_sha256": lib_hash,
                      "hardware_sha256": observed.hexdigest(), "input_sha256": inputs.hexdigest(),
                      "checks": stats}, indent=2))
    return int(any(s["mismatches"] for s in stats.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="cmd", required=True)
    cap = cmds.add_parser("capture")
    cap.add_argument("--native", type=Path, required=True)
    cap.add_argument("--count", type=int, default=16)
    cap.add_argument("--output", type=Path, required=True)
    model = cmds.add_parser("replay")
    model.add_argument("--observations", type=Path, required=True)
    model.add_argument("--library", type=Path, required=True)
    if (args := parser.parse_args()).cmd == "replay":
        return replay(args)
    if not 1 <= args.count <= 64:
        parser.error("use 1–64 inputs per form")
    capture(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
