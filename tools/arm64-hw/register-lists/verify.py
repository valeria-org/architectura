"""Verify overlapping vector tables and wrapping register lists against saved ARM64 hardware."""

import argparse
import base64
import ctypes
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
ROW = struct.Struct("<Q512s128s")
PAIR = struct.Struct("<2Q")
BASE = 0x8000
PC = 0x1000
SIZE = {"b": 1, "h": 2, "s": 4, "d": 8}


def catalog():
    rows = re.findall(r'^FORM\((\d+), (0x[0-9a-f]{8}), "([^"]+)"\)$',
                      (HERE / "forms.def").read_text(), re.M)
    if not rows or [int(row[0]) for row in rows] != list(range(len(rows))):
        raise ValueError("invalid catalog")
    return [(int(word, 16), asm) for _, word, asm in rows]


def initial(word, asm, case):
    rng = random.Random((word << 32) | case)
    q = bytearray(rng.randbytes(512))
    mem = rng.randbytes(128)
    if asm.startswith(("tbl", "tbx")):
        idx = int(re.search(r"}, v(\d+)\.", asm)[1])
        bounds = [0, 1, 7, 8, 15, 16, 31, 32, 47, 48, 63, 64, 127, 128, 254, 255]
        if case % 3 != 2:
            q[idx * 16:(idx + 1) * 16] = bytes(bounds[(i + case) % 16] for i in range(16))
    return bytes(q), mem


def expected(asm, q, memory):
    regs = [int(x) for x in re.findall(r"v(\d+)\.", re.search(r"{(.*?)}", asm)[1])]
    out, mem = bytearray(q), bytearray(memory)
    if asm.startswith(("tbl", "tbx")):
        dst, lanes = map(int, re.match(r"tb[lx] v(\d+)\.(\d+)b", asm).groups())
        idx = int(re.search(r"}, v(\d+)\.", asm)[1])
        table = b"".join(q[r * 16:(r + 1) * 16] for r in regs)
        out[dst * 16:(dst + 1) * 16] = bytes(16)
        for i, index in enumerate(q[idx * 16:idx * 16 + lanes]):
            fallback = q[dst * 16 + i] if asm.startswith("tbx") else 0
            out[dst * 16 + i] = table[index] if index < len(table) else fallback
        return ROW.pack(0, out, mem)
    access, rank, replicate = re.match(r"(ld|st)([1-4])(r?) ", asm).groups()
    _, lanes, suffix = re.search(r"{v(\d+)\.(\d*)([bhsd])", asm).groups()
    elem = SIZE[suffix]
    lane = re.search(r"}\[(\d+)\]", asm)
    pos = 32
    if replicate:
        for reg in regs:
            repeated = mem[pos:pos + elem] * int(lanes)
            out[reg * 16:(reg + 1) * 16] = repeated.ljust(16, b"\0")
            pos += elem
    else:
        if lane:
            transfers = [(reg, int(lane[1])) for reg in regs]
        elif int(rank) == 1:
            transfers = [(reg, i) for reg in regs for i in range(int(lanes))]
        else:
            transfers = [(reg, i) for i in range(int(lanes)) for reg in regs]
        if not lane and access == "ld":
            for reg in regs:
                out[reg * 16:(reg + 1) * 16] = bytes(16)
        for reg, i in transfers:
            offset = reg * 16 + i * elem
            if access == "ld":
                out[offset:offset + elem] = memory[pos:pos + elem]
            else:
                mem[pos:pos + elem] = q[offset:offset + elem]
            pos += elem
    suffix = asm.split("[x3]")[1]
    writeback = 24 if suffix == ", x5" else int(suffix[3:]) if suffix else 0
    return ROW.pack(writeback, out, mem)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def xor(left, right):
    return bytes(a ^ b for a, b in zip(left, right, strict=True))


def capture(args):
    forms = catalog()
    inputs, initial_rows = bytearray(), bytearray()
    for form_id, (word, asm) in enumerate(forms):
        for case in range(args.count):
            q, mem = initial(word, asm, case)
            inputs.extend(ROW.pack(form_id, q, mem))
            initial_rows.extend(ROW.pack(0, q, mem))
    raw = subprocess.run([args.native.resolve()], input=inputs, capture_output=True, check=True).stdout
    if len(raw) != len(initial_rows):
        raise ValueError("unexpected native output length")
    source = {"system": platform.system(), "machine": platform.machine(),
              "native_sha256": digest(args.native.read_bytes())}
    if platform.system() == "Darwin":
        source["cpu"] = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        source["macos"] = subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip()
        source["macos_build"] = subprocess.check_output(["sw_vers", "-buildVersion"], text=True).strip()
    doc = {"format": "arm64-list-observations-v1", "source": source, "count": args.count,
           "forms": forms, "input_sha256": digest(inputs), "hardware_sha256": digest(raw),
           "xor_registers_and_arena": base64.b64encode(xor(initial_rows, raw)).decode("ascii")}
    args.output.write_bytes(gzip.compress(json.dumps(doc, separators=(",", ":")).encode(), mtime=0))


class Model:
    def __init__(self, path, optimized):
        sys.path.insert(0, str(HERE.parent))
        from capi_machine import Machine
        self.api = Machine(path, optimize=optimized)
        self.api.enable_fixed_simd()
        for i in range(32):
            self.api.set_limbs(f"z{i}".encode(), *([0] * 32))
        read = ctypes.CDLL(str(path.resolve())).archsem_machine_read_memory
        read.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
        read.restype = ctypes.c_size_t
        self.read = read

    def run(self, word, q, mem):
        api = self.api
        for i, limbs in enumerate(PAIR.iter_unpack(q)):
            api.set_limbs(f"q{i}".encode(), *limbs)
        api.set_limbs(b"x3", BASE + 32)
        api.set_limbs(b"x5", 24)
        api.load_code(BASE, mem)
        api.load_code(PC, struct.pack("<I", word))
        api.set_pc(api.machine, PC)
        api.step_one()
        if api.pc(api.machine) != PC + 4:
            raise RuntimeError("unexpected next PC")
        registers = b"".join(PAIR.pack(*api.read_limbs(f"q{i}".encode(), 2)) for i in range(32))
        arena = ctypes.create_string_buffer(128)
        if self.read(api.machine, BASE, arena, 128) != 128:
            raise RuntimeError("arena read was incomplete")
        return ROW.pack(api.reg(b"x3") - (BASE + 32), registers, arena.raw)


def record(stats, asm, case, actual, hardware):
    stats["cases"] += 1
    if actual == hardware:
        return
    prior = stats["differences"].get(asm)
    if prior:
        prior["cases"] += 1
        return
    if isinstance(actual, str):
        witness = {"error": actual}
    else:
        positions = [i for i in range(ROW.size) if actual[i] != hardware[i]]
        first = positions[0]
        region = "x3 writeback" if first < 8 else f"q{(first - 8)//16}" if first < 520 else "arena"
        witness = {"differing_bytes": len(positions), "first_offset": first, "first_region": region,
                   "model_or_oracle_byte": actual[first], "hardware_byte": hardware[first]}
    stats["differences"][asm] = {"cases": 1, "first_case": case, **witness}


def replay(args):
    doc = json.loads(gzip.decompress(args.observations.read_bytes()))
    forms = catalog()
    if doc["format"] != "arm64-list-observations-v1" or [tuple(f) for f in doc["forms"]] != forms:
        raise ValueError("capture catalog differs from source")
    count = doc["count"]
    delta = base64.b64decode(doc["xor_registers_and_arena"], validate=True)
    if len(delta) != len(forms) * count * ROW.size:
        raise ValueError("truncated capture")
    inputs, observed = hashlib.sha256(), hashlib.sha256()
    stats = {kind: {"cases": 0, "differences": {}} for kind in ["independent", "plain", "optimized"]}
    models = {kind: Model(args.library, kind == "optimized") for kind in ("plain", "optimized")}
    try:
        for form_id, (word, asm) in enumerate(forms):
            for case in range(count):
                q, mem = initial(word, asm, case)
                pos = (form_id * count + case) * ROW.size
                hw = xor(ROW.pack(0, q, mem), delta[pos:pos + ROW.size])
                inputs.update(ROW.pack(form_id, q, mem))
                observed.update(hw)
                record(stats["independent"], asm, case, expected(asm, q, mem), hw)
                for kind, model in models.items():
                    try:
                        got = model.run(word, q, mem)
                    except (ValueError, RuntimeError, struct.error) as error:
                        got = str(error)
                    record(stats[kind], asm, case, got, hw)
    finally:
        for model in models.values():
            model.api.close()
    if inputs.hexdigest() != doc["input_sha256"] or observed.hexdigest() != doc["hardware_sha256"]:
        raise ValueError("capture input/observed data hash mismatch")
    print(json.dumps({"forms": len(forms), "seeds_per_form": count, "hardware": doc["source"],
                      "input_sha256": inputs.hexdigest(), "hardware_sha256": observed.hexdigest(),
                      "library_sha256": digest(args.library.read_bytes()), "checks": stats}, indent=2))
    return int(any(s["differences"] for s in stats.values()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest="cmd", required=True)
    cap = cmds.add_parser("capture")
    cap.add_argument("--native", type=Path, required=True)
    cap.add_argument("--count", type=int, default=24)
    cap.add_argument("--output", type=Path, required=True)
    model = cmds.add_parser("replay")
    model.add_argument("--observations", type=Path, required=True)
    model.add_argument("--library", type=Path, required=True)
    args = p.parse_args()
    if args.cmd == "replay":
        return replay(args)
    if not 1 <= args.count <= 256:
        p.error("use 1–256 seeds per form")
    capture(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
