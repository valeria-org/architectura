"""Verify fixed scalable permutation words in SME streaming mode at SVL=512."""
import argparse
import hashlib
import json
import re
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sme-transitions"))
import verify as frame


def forms():
    rows = []
    for line in (HERE / "forms.def").read_text().splitlines():
        match = re.fullmatch(r'FORM\((\d+), (0x[0-9a-f]{8}), "([^"]+)"\)', line)
        if not match or int(match[1]) != len(rows):
            raise ValueError(f"invalid form: {line}")
        rows.append((int(match[2], 16), match[3]))
    return rows


def setup(asm, seed):
    fp, original = frame.seeds(seed)
    data = bytearray(original)
    if seed == 0:
        for r in range(32):
            data[r * 64:(r + 1) * 64] = bytes((r * 53 + i) % 256 for i in range(64))
    op, suffix, regs = fields(asm)
    width = {"b": 1, "h": 2, "s": 4, "d": 8}[suffix]
    lanes = 64 // width
    if op in ("tbl", "tbx", "tblq", "tbxq"):
        # Valid and out-of-range indices for full, double and segmented tables.
        n = lanes
        indices = [0, 1, n // 4 - 1, n // 4, n // 2, n - 1, n, 2 * n - 1,
                   2 * n, 2 * n + 1, (1 << (width * 8)) - 1]
        data[64:128] = b"".join(indices[(i + 3 * seed) % len(indices)].to_bytes(width, "little")
                                for i in range(lanes))
    mask = (0, (1 << 64) - 1, 0x0000ffff00000000, 0x01000001_00010010,
            1, 1 << (64 - width), 0x8040201008040201, 0x0f3cf33c0f00c00f)[seed]
    data[2048 + 3 * 8:2048 + 4 * 8] = mask.to_bytes(8, "little")
    return fp, bytes(data)


def fields(asm):
    return asm.split()[0], re.search(r"z\d+\.([bhsd])", asm)[1], [int(i) for i in re.findall(r"z(\d+)\.", asm)]


def oracle(asm, fp, data):
    op, suffix, operands = fields(asm)
    width = {"b": 1, "h": 2, "s": 4, "d": 8}[suffix]
    n = 64 // width
    dst = operands[0]
    def elements(reg):
        source = data[reg * 64:(reg + 1) * 64]
        return [source[i:i + width] for i in range(0, 64, width)]
    first = elements(operands[1])
    second = elements(operands[-1])
    if op.startswith(("zip", "uzp", "trn")):
        high = int(op[-1]) - 1
        if op.startswith("zip"):
            start = high * (n // 2)
            result = [value for i in range(start, start + n // 2) for value in (first[i], second[i])]
        elif op.startswith("uzp"):
            result = first[high::2] + second[high::2]
        else:
            result = [value for i in range(high, n, 2) for value in (first[i], second[i])]
    elif op == "rev":
        result = first[::-1]
    elif op == "ext":
        start = int(asm.rsplit("#", 1)[1])
        start = 0 if start >= n else start
        result = (first + second)[start:start + n]
    elif op == "splice":
        pred = int.from_bytes(data[2048 + 3 * 8:2048 + 4 * 8], "little")
        active = [i for i in range(n) if pred & (1 << (i * width))]
        middle = first[active[0]:active[-1] + 1] if active else []
        result = middle + second[:n - len(middle)]
    elif op in ("tbl", "tbx", "tblq", "tbxq"):
        table = first + (elements(operands[2]) if len(operands) == 4 else [])
        segment = 16 // width if op.endswith("q") else len(table)
        old = elements(dst)
        result = []
        for lane, raw in enumerate(second):
            index = int.from_bytes(raw, "little")
            base = (lane // segment) * segment if op.endswith("q") else 0
            result.append(table[base + index] if index < segment else old[lane] if op.startswith("tbx") else bytes(width))
    else:
        raise ValueError(asm)
    registers = bytearray(data[:2176])
    registers[dst * 64:(dst + 1) * 64] = b"".join(result)
    return [1, *fp], bytes(registers)


def xor(left, right):
    return bytes(a ^ b for a, b in zip(left, right, strict=True))


def capture(args):
    result = {"version": 1, "forms": [], "macos": subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip(),
              "host": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
              "sme2p1": subprocess.check_output(["sysctl", "-n", "hw.optional.arm.FEAT_SME2p1"], text=True).strip(),
              "native_sha256": hashlib.sha256(args.native.read_bytes()).hexdigest()}
    deltas = bytearray()
    control = frame.CONTROL
    stride = control.size + frame.WIRE_SIZE
    for index, (word, asm) in enumerate(forms()):
        batch = bytearray()
        for seed in range(8):
            fp, data = setup(asm, seed)
            batch.extend(struct.pack("<5Q", 1, index, *fp) + data)
        native = subprocess.run([str(args.native.resolve())], input=batch, capture_output=True, timeout=30)
        row = {"word": f"{word:08x}", "asm": asm, "exit": native.returncode,
               "input_sha256": hashlib.sha256(batch).hexdigest(),
               "native_sha256": hashlib.sha256(native.stdout).hexdigest(), "controls": []}
        if native.returncode == 132 and native.stdout == struct.pack("<6Q", 0, 64, 1, *setup(asm, 0)[0]):
            row["status"] = "SIGILL"
        elif native.returncode == 0 and len(native.stdout) == stride * 8:
            row["status"] = "executed"
            for seed in range(8):
                fp, data = setup(asm, seed)
                raw = native.stdout[seed * stride:(seed + 1) * stride]
                ctrl = control.unpack_from(raw)
                if ctrl[:6] != (0, 64, 1, *fp) or ctrl[6] != 1 or ctrl[-1] != 0:
                    raise ValueError(f"{asm}: unexpected SVCR or initial flags: {ctrl}")
                row["controls"].append(ctrl)
                actual = raw[control.size:control.size + 2176]
                if any(raw[control.size + 2176:]):
                    raise ValueError("unexpected disabled ZA storage in wire padding")
                deltas.extend(xor(data[:2176], actual))
        else:
            raise ValueError(f"{asm}: exit {native.returncode}, stdout bytes {len(native.stdout)}")
        result["forms"].append(row)
    if not any(row["status"] == "executed" for row in result["forms"]):
        raise ValueError("no successful hardware controls")
    with zipfile.ZipFile(args.observations, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(result, separators=(",", ":")))
        archive.writestr("registers.xor", deltas)


def replay(args):
    with zipfile.ZipFile(args.observations) as archive:
        doc = json.loads(archive.read("manifest.json"))
        raw = archive.read("registers.xor")
    spec = forms()
    if doc["version"] != 1 or [(int(r["word"], 16), r["asm"]) for r in doc["forms"]] != spec:
        raise ValueError("capture differs from catalog")
    result = {"capture_sha256": hashlib.sha256(args.observations.read_bytes()).hexdigest(),
              "library_sha256": hashlib.sha256(args.library.read_bytes()).hexdigest(),
              "unavailable": [r["asm"] for r in doc["forms"] if r["status"] == "SIGILL"], "paths": {}}
    for path in ("oracle", "plain", "optimized"):
        model = None if path == "oracle" else frame.RegisterFile(args.library, path == "optimized")
        if model and doc["sme2p1"] == "1":
            from capi_machine import check_status
            check_status(model.api.bind_arm64(model.api.machine, 128, 512, (1 << 52) | 2 | 16 | 32, 22, None))
        stats = result["paths"][path] = {"states": 0, "mismatches": 0, "first_by_instruction": {}}
        offset = 0
        try:
            for index, ((word, asm), row) in enumerate(zip(spec, doc["forms"])):
                input_hash, output_hash = hashlib.sha256(), hashlib.sha256()
                for seed in range(8):
                    fp, data = setup(asm, seed)
                    input_hash.update(struct.pack("<5Q", 1, index, *fp) + data)
                    if row["status"] == "SIGILL":
                        if seed == 0:
                            output_hash.update(struct.pack("<6Q", 0, 64, 1, *fp))
                        continue
                    if row["status"] != "executed":
                        raise ValueError("invalid native status")
                    ctrl = row["controls"][seed]
                    actual = xor(raw[offset:offset + 2176], data[:2176])
                    offset += 2176
                    output_hash.update(frame.CONTROL.pack(*ctrl) + actual + bytes(frame.WIRE_SIZE - 2176))
                    problem = None
                    try:
                        if model:
                            flags, files = model.execute(1, asm, word, fp, data)
                            pred = files["z"] + files["p"]
                        else:
                            flags, pred = oracle(asm, fp, data)
                        if pred != actual or flags != ctrl[6:10]:
                            byte = next((i for i, (a, b) in enumerate(zip(actual, pred)) if a != b), None)
                            problem = {"byte": byte, "actual_controls": ctrl[6:10], "expected_controls": flags}
                            if byte is not None:
                                problem.update(hardware=actual[byte:byte + 8].hex(), predicted=pred[byte:byte + 8].hex())
                    except (ValueError, RuntimeError) as err:
                        problem = {"error": str(err)}
                    if problem:
                        stats["mismatches"] += 1
                        stats["first_by_instruction"].setdefault(asm, {"seed": seed, **problem})
                    stats["states"] += 1
                if (input_hash.hexdigest(), output_hash.hexdigest()) != (row["input_sha256"], row["native_sha256"]):
                    raise ValueError(f"{asm}: hardware identity differs from replay")
            if offset != len(raw):
                raise ValueError("trailing register observations")
        finally:
            if model:
                model.api.close()
    args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return any(s["mismatches"] for s in result["paths"].values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    p = subs.add_parser("capture")
    p.add_argument("--native", type=Path, required=True)
    p.add_argument("--observations", type=Path, required=True)
    p = subs.add_parser("replay")
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--observations", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    sys.exit((capture if args.action == "capture" else replay)(args))
