"""Verify the independently selected SM and ZA transitions at SVL=512."""
import argparse
import base64
import gzip
import hashlib
import json
import platform
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FORMS = (("smstart sm", 0xd503437f), ("smstart za", 0xd503457f), ("smstart", 0xd503477f),
         ("smstop sm", 0xd503427f), ("smstop za", 0xd503447f), ("smstop", 0xd503467f))
WIRE_SIZE = 6336
CONTROL = struct.Struct("<11Q")
FPCR = (0, 0x00400000, 0x00800000, 0x00c00000, 0x01000000, 0x02000000, 0x00080000, 0x03c80000)
FPSR = (0, 1, 2, 4, 8, 0x10, 0x80, 0x08000000)
PC = 0x1000


def seeds(i):
    fpcr, fpsr, nzcv = FPCR[i], FPSR[i], ((i * 3 + 5) & 15) << 28
    data = hashlib.shake_256(f"architectura-sme-transition-v1/{i}".encode()).digest(WIRE_SIZE)
    return (fpcr, fpsr, nzcv), data


def sections(data, mode):
    if mode & 1:
        values = {"z": data[:2048], "p": data[2048:2176]}
    else:
        values = {"q": b"".join(data[r:r + 16] for r in range(0, 2048, 64))}
    if mode & 2:
        values.update(za=data[2176:6272], zt0=data[6272:6336])
    return values


def expected(initial, op, seed):
    (fpcr, fpsr, flags), data = seeds(seed)
    mask = op % 3 + 1
    final = initial | mask if op < 3 else initial & ~mask
    values = sections(data, final)
    if (initial ^ final) & 1:
        for key in ("q", "z", "p"):
            if key in values:
                values[key] = bytes(len(values[key]))
        fpsr = 0x0800009f
    if final & 2 and not initial & 2:
        values.update(za=bytes(4096), zt0=bytes(64))
    return [final, fpcr, fpsr, flags], values


def ids():
    for mode in range(4):
        for op in range(len(FORMS)):
            for seed in range(8):
                yield mode, op, seed


def capture(args):
    result = {"version": 1, "forms": FORMS, "macos": platform.mac_ver()[0],
              "host": subprocess.check_output(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
              "native_sha256": hashlib.sha256(args.native.read_bytes()).hexdigest(), "cases": [], "blocks": {}}
    inputs = bytearray()
    for initial, op, seed in ids():
        fp, data = seeds(seed)
        inputs.extend(struct.pack("<5Q", initial, op, *fp))
        inputs.extend(data)
    p = subprocess.run([str(args.native.resolve())], input=inputs, capture_output=True, timeout=90)
    n = len(list(ids()))
    stride = CONTROL.size + WIRE_SIZE
    if p.returncode or len(p.stdout) != n * stride:
        raise ValueError(f"runner exit {p.returncode}, received {len(p.stdout)} bytes for {n} cases")
    for index, (initial, op, seed) in enumerate(ids()):
        raw = p.stdout[index * stride:(index + 1) * stride]
        ctrl = CONTROL.unpack_from(raw)
        if ctrl[:6] != (0, 64, initial, *seeds(seed)[0]) or ctrl[-1] != 0:
            raise ValueError(f"preparation or final cleanup differed for {(initial, op, seed)}: {ctrl}")
        values = sections(raw[CONTROL.size:], ctrl[6])
        blocks = {}
        for name, data in values.items():
            digest = hashlib.sha256(data).hexdigest()
            blocks[name] = digest
            result["blocks"].setdefault(digest, base64.b64encode(data).decode())
        result["cases"].append({"initial": initial, "op": op, "seed": seed, "controls": ctrl, "blocks": blocks})
    result["input_sha256"] = hashlib.sha256(inputs).hexdigest()
    args.observations.write_bytes(gzip.compress(json.dumps(result, separators=(",", ":")).encode(), mtime=0))


def limbs(data, full_size):
    return struct.unpack(f"<{full_size // 8}Q", data.ljust(full_size, b"\0"))


class RegisterFile:
    def __init__(self, path, optimized):
        sys.path.insert(0, str(HERE.parent))
        from capi_machine import Machine, check_status
        self.api = Machine(path, optimize=optimized)
        check_status(self.api.bind_arm64(self.api.machine, 128, 512, (1 << 1) | (1 << 4) | (1 << 52), 22, None))
        # Initialize the modeled 2048-bit storage once. Only implemented bytes
        # and accessible banks are read back for each actual hardware mode.
        for r in range(256):
            self.api.set_limbs(f"za.row{r}".encode(), *([0] * 32))
        self.api.set_limbs(b"ffr", 0, 0, 0, 0)
        self.api.set_limbs(b"fpmr", 0)

    def run(self, before, form, seed):
        fp, data = seeds(seed)
        name, word = FORMS[form]
        return self.execute(before, name, word, fp, data)

    def execute(self, before, name, word, fp, data):
        api = self.api
        api.load_code(PC, struct.pack("<I", word))
        api.set_pc(api.machine, PC)
        api.set_limbs(b"pstate.sm", before & 1)
        api.set_limbs(b"pstate.za", before >> 1)
        api.set_limbs(b"fpcr", fp[0])
        api.set_limbs(b"fpsr", fp[1])
        for bit, flag in enumerate(("v", "c", "z", "n")):
            api.set_limbs(flag.encode(), (fp[2] >> (28 + bit)) & 1)
        for r in range(32):
            api.set_limbs(f"z{r}".encode(), *limbs(data[r * 64:(r + 1) * 64], 256))
        for r in range(16):
            start = 2048 + r * 8
            api.set_limbs(f"p{r}".encode(), *limbs(data[start:start + 8], 32))
        for r in range(64):
            start = 2176 + r * 64
            api.set_limbs(f"za.row{r}".encode(), *limbs(data[start:start + 64], 256))
        api.set_limbs(b"zt0", *limbs(data[6272:], 64))
        api.step_one()
        if api.pc(api.machine) != PC + 4:
            raise ValueError(f"{name}: unexpected PC")
        final = api.reg(b"pstate.sm") | (api.reg(b"pstate.za") << 1)
        if final not in range(4):
            raise ValueError(f"{name}: invalid SVCR {final}")
        controls = [final, api.reg(b"fpcr"), api.reg(b"fpsr"), api.nzcv()]

        def registers(prefix, count, bits, active):
            return b"".join(struct.pack(f"<{bits // 64}Q", *api.read_limbs(f"{prefix}{r}".encode(), bits // 64))[:active]
                            for r in range(count))

        if final & 1:
            values = {"z": registers("z", 32, 2048, 64), "p": registers("p", 16, 256, 8)}
        else:
            values = {"q": registers("q", 32, 128, 16)}
        if final & 2:
            values.update(za=registers("za.row", 64, 2048, 64), zt0=struct.pack("<8Q", *api.read_limbs(b"zt0", 8)))
        return controls, values


def replay(args):
    doc = json.loads(gzip.decompress(args.observations.read_bytes()))
    if (doc["version"] != 1 or doc["forms"] != [list(f) for f in FORMS]
            or list(ids()) != [(c["initial"], c["op"], c["seed"]) for c in doc["cases"]]):
        raise ValueError("inconsistent capture manifest")
    blocks = {k: base64.b64decode(v, validate=True) for k, v in doc["blocks"].items()}
    if any(hashlib.sha256(data).hexdigest() != k for k, data in blocks.items()):
        raise ValueError("invalid native data")
    inputs = hashlib.sha256()
    for initial, op, seed in ids():
        fp, data = seeds(seed)
        inputs.update(struct.pack("<5Q", initial, op, *fp))
        inputs.update(data)
    if inputs.hexdigest() != doc["input_sha256"]:
        raise ValueError("capture uses different inputs")
    stats = {"capture_sha256": hashlib.sha256(args.observations.read_bytes()).hexdigest(),
             "library_sha256": hashlib.sha256(args.library.read_bytes()).hexdigest(), "paths": {}}
    for name in ("independent", "plain", "optimized"):
        model = None if name == "independent" else RegisterFile(args.library, name == "optimized")
        result = stats["paths"][name] = {"tested": 0, "mismatches": 0, "first_by_instruction": {}}
        try:
            for c in doc["cases"]:
                initial, op, seed = c["initial"], c["op"], c["seed"]
                actual = c["controls"][6:10], {k: blocks[h] for k, h in c["blocks"].items()}
                try:
                    prediction = (model.run if model else expected)(initial, op, seed)
                    differences = []
                    if actual[0] != prediction[0]:
                        differences.append(["controls", actual[0], prediction[0]])
                    for k in sorted(actual[1].keys() | prediction[1].keys()):
                        a, b = actual[1].get(k, b""), prediction[1].get(k, b"")
                        if a != b:
                            i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                            differences.append([k, i, a[i:i+8].hex(), b[i:i+8].hex()])
                except (ValueError, RuntimeError) as err:
                    differences = [str(err)]
                if differences:
                    result["mismatches"] += 1
                    result["first_by_instruction"].setdefault(FORMS[op][0], {"initial": initial, "seed": seed, "differences": differences})
                result["tested"] += 1
        finally:
            if model:
                model.api.close()
    args.report.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return any(s["mismatches"] for s in stats["paths"].values())


def probe(args):
    results = {"native_sha256": hashlib.sha256(args.native.read_bytes()).hexdigest(), "reads": []}
    for i in range(4):
        run = subprocess.run([str(args.native.resolve()), str(i)], capture_output=True, timeout=15)
        if run.returncode not in (0, 132) or run.stdout != struct.pack("<I", i & 1):
            raise ValueError(f"optional read {i} returned {run.returncode}, receipt {run.stdout.hex()}")
        results["reads"].append({"instruction": "rdffr p0.b" if i < 2 else "mrs x15,fpmr",
                                 "svcr": i & 1, "exit": run.returncode,
                                 "outcome": "SIGILL" if run.returncode else "executed"})
    args.report.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    subs = cmd.add_subparsers(dest="action", required=True)
    p = subs.add_parser("capture")
    p.add_argument("--native", type=Path, required=True)
    p.add_argument("--observations", type=Path, required=True)
    p = subs.add_parser("replay")
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--observations", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p = subs.add_parser("probe")
    p.add_argument("--native", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    args = cmd.parse_args()
    sys.exit({"capture": capture, "replay": replay, "probe": probe}[args.action](args))
