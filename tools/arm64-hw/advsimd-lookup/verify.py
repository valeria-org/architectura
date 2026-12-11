"""Capture fixed AdvSIMD lookup behavior per encoding, and replay both model profiles."""
import argparse
import ctypes
import gzip
import hashlib
import json
import platform
import re
import signal
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REGS = (0, 1, 2, 31)
PC = 0x1000
Q = struct.Struct("<QQ")


def forms():
    rows = []
    for line in (HERE / "forms.def").read_text().splitlines():
        match = re.fullmatch(r'FORM\((\d+), (0x[0-9a-f]{8}), "([^"]+)"\)', line)
        if not match or int(match[1]) != len(rows):
            raise ValueError(f"invalid form: {line}")
        rows.append((int(match[2], 16), match[3]))
    if len(set(word for word, _ in rows)) != len(rows):
        raise ValueError("duplicate word")
    return rows


def check_encodings(args):
    rows = forms()
    result = subprocess.run([str(args.assembler), "-triple=aarch64", "-mattr=+lut", "-show-encoding"],
                            input="\n".join(asm for _, asm in rows) + "\n",
                            capture_output=True, text=True, check=True)
    encoded = [bytes(int(b, 16) for b in item.split(","))
               for item in re.findall(r"encoding: \[([^\]]+)\]", result.stdout)]
    if encoded != [word.to_bytes(4, "little") for word, _ in rows]:
        raise ValueError("fixed words differ from assembled mnemonics")
    print(f"Verified the LLVM encodings of all {len(rows)} mnemonics")


def registers(seed):
    values = {r: hashlib.sha256(f"lookup-v1/{r}/{seed}".encode()).digest()[:16] for r in REGS}
    if seed == 0:
        values[31] = bytes([0, 1, 15, 16, 17, 29, 30, 31, 32, 127, 128, 255, 8, 24, 4, 20])
        values[1] = values[31][::-1]
    elif seed < 5:
        # Every 2-bit or 4-bit packed-index slice has a distinguishable pattern.
        values[1] = bytes((0x31 * i + seed * 0x47) & 255 for i in range(16))
    return values


def expected(asm, before):
    match = re.fullmatch(r"(tbl|tbx|luti2|luti4) v(\d+)\.(16b|8h),\{([^}]+)\},v(\d+)(?:\.16b|\[(\d+)\])", asm)
    if not match:
        raise ValueError(asm)
    op, dst, layout, registers_, src, group = match.groups()
    table_regs = [int(n) for n in re.findall(r"v(\d+)\.", registers_)]
    table = b"".join(before[n] for n in table_regs)
    dst, src = int(dst), before[int(src)]
    if op in ("tbl", "tbx"):
        result = bytes(table[i] if i < len(table) else before[dst][j] if op == "tbx" else 0
                       for j, i in enumerate(src))
    else:
        index_bits = int(op[-1])
        element_bytes = 1 if layout == "16b" else 2
        lanes = 16 // element_bytes
        packed = int.from_bytes(src, "little") >> (lanes * index_bits * int(group))
        indices = [(packed >> (j * index_bits)) & ((1 << index_bits) - 1) for j in range(lanes)]
        result = b"".join(table[i * element_bytes:(i + 1) * element_bytes] for i in indices)
    return before | {dst: result}


def packed(values):
    return b"".join(values[r] for r in REGS)


def capture(args):
    def sysctl(name):
        p = subprocess.run(["/usr/sbin/sysctl", "-n", name], capture_output=True, text=True)
        return p.stdout.strip() if p.returncode == 0 else None

    capabilities = {name: sysctl(name) for name in
                    ("machdep.cpu.brand_string", "hw.optional.arm.FEAT_LUT", "hw.optional.arm.FEAT_SME")}
    command = [str(args.native.resolve())]
    if capabilities["hw.optional.arm.FEAT_SME"] == "1":
        command.append("--svcr")
    result = {"version": 1, "machine": platform.machine(), "macos": platform.mac_ver()[0],
              "capabilities": capabilities, "native_sha256": hashlib.sha256(args.native.read_bytes()).hexdigest(),
              "states_per_executable_word": args.count, "forms": []}
    for number, (word, asm) in enumerate(forms()):
        batch = b"".join(struct.pack("<Q", number) + packed(registers(i)) for i in range(args.count))
        p = subprocess.run(command, input=batch, capture_output=True, timeout=20)
        if len(p.stdout) < 8:
            raise ValueError(f"{asm}: native runner failed before SVCR receipt, exit {p.returncode}")
        svcr = struct.unpack_from("<Q", p.stdout)[0]
        if command[-1] == "--svcr" and svcr != 0:
            raise ValueError(f"{asm}: unexpected SVCR {svcr}")
        row = {"word": f"{word:08x}", "asm": asm, "svcr": svcr, "exit": p.returncode}
        data = p.stdout[8:]
        if p.returncode in (128 + signal.SIGILL, -signal.SIGILL) and not data:
            row["status"] = "SIGILL"
        elif p.returncode == 0 and len(data) == args.count * 64:
            row.update(status="executed", outputs=data.hex())
        else:
            raise ValueError(f"{asm}: unexpected exit {p.returncode}, {len(data)} result bytes")
        result["forms"].append(row)
    if any(row["status"] != "executed" for row in result["forms"][:2]):
        raise ValueError("TBL or TBX control failed")
    args.observations.write_bytes(gzip.compress(json.dumps(result, separators=(",", ":")).encode(), mtime=0))


def replay(args):
    sys.path.insert(0, str(HERE.parent))
    from capi_machine import Machine, Step, check_status
    observation = json.loads(gzip.decompress(args.observations.read_bytes()))
    catalog = forms()
    if (observation["version"] != 1 or len(observation["forms"]) != len(catalog)
            or not 1 <= observation["states_per_executable_word"] <= 256):
        raise ValueError("incorrect capture format")
    report = {"capture_sha256": hashlib.sha256(args.observations.read_bytes()).hexdigest(),
              "library_sha256": hashlib.sha256(args.library.read_bytes()).hexdigest(),
              "words": len(catalog), "hardware_states": 0, "oracle_vs_hardware_mismatches": 0,
              "unavailable_words": [], "profiles": {}, "first": {}}
    for (word, asm), native in zip(catalog, observation["forms"]):
        if (native["asm"], native["word"]) != (asm, f"{word:08x}"):
            raise ValueError("capture differs from catalog")
        if native["status"] == "SIGILL":
            report["unavailable_words"].append(native["word"])
            continue
        raw = bytes.fromhex(native["outputs"])
        count = observation["states_per_executable_word"]
        if native["status"] != "executed" or len(raw) != count * 64:
            raise ValueError("unexpected result size or status")
        for seed in range(count):
            src = registers(seed)
            predicted = packed(expected(asm, src))
            actual = raw[seed * 64:(seed + 1) * 64]
            report["hardware_states"] += 1
            if actual != predicted:
                report["oracle_vs_hardware_mismatches"] += 1
                report["first"].setdefault("hardware", [asm, seed, actual.hex(), predicted.hex()])
    for optimized in (False, True):
        for enabled in (False, True):
            profile = f"{'optimized' if optimized else 'plain'}-lut-{'enabled' if enabled else 'disabled'}"
            row = report["profiles"][profile] = {
                "model_vs_oracle_states": 0, "model_vs_hardware_states": 0,
                "feature_rejections": 0, "mismatches": 0}
            machine = Machine(args.library, optimize=optimized)
            try:
                features = (1 << 52) | (int(enabled) << 7)  # AdvSIMD, LUT
                check_status(machine.bind_arm64(machine.machine, 128, 128, features, 4, None))
                for r in REGS:
                    machine.set_limbs(f"z{r}".encode(), *([0] * 32))
                for (word, asm), native in zip(catalog, observation["forms"]):
                    machine.load_code(PC, struct.pack("<I", word))
                    tested = observation["states_per_executable_word"]
                    feature_disabled = not enabled and asm.startswith("luti")
                    data = bytes.fromhex(native.get("outputs", ""))
                    for seed in range(1 if feature_disabled else tested):
                        before = registers(seed)
                        for r, value in before.items():
                            machine.set_limbs(f"q{r}".encode(), *Q.unpack(value))
                        machine.set_pc(machine.machine, PC)
                        step = Step()
                        check_status(machine.step(machine.machine, machine.lifter, ctypes.byref(step), None))
                        if feature_disabled:
                            unchanged = all(Q.pack(*machine.read_limbs(f"q{r}".encode(), 2)) == value
                                            for r, value in before.items())
                            if (step.instructions == 0 and step.exit == 1
                                    and step.detail == b"aarch64.undefined_instruction" and unchanged):
                                row["feature_rejections"] += 1
                                continue
                            actual = f"exit={step.exit}, instructions={step.instructions}, detail={step.detail!r}"
                            target = "undefined instruction, no register change"
                        elif step.exit != 0 or step.instructions != 1 or machine.pc(machine.machine) != PC + 4:
                            actual = f"exit={step.exit}, instructions={step.instructions}, detail={step.detail!r}"
                            target = "completed lookup"
                        else:
                            out = b"".join(Q.pack(*machine.read_limbs(f"q{r}".encode(), 2)) for r in REGS)
                            oracle = packed(expected(asm, before))
                            row["model_vs_oracle_states"] += 1
                            if data:
                                row["model_vs_hardware_states"] += 1
                            if out == oracle and (not data or out == data[seed * 64:(seed + 1) * 64]):
                                continue
                            actual, target = out.hex(), oracle.hex()
                        row["mismatches"] += 1
                        report["first"].setdefault(profile, [asm, seed, actual, target])
            finally:
                machine.close()
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return bool(report["first"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parsers = parser.add_subparsers(dest="action", required=True)
    p = parsers.add_parser("capture")
    p.add_argument("--native", type=Path, required=True)
    p.add_argument("--count", type=int, default=16, choices=range(1, 257), metavar="N")
    p.add_argument("--observations", type=Path, required=True)
    p = parsers.add_parser("replay")
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--observations", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p = parsers.add_parser("check-encodings")
    p.add_argument("--assembler", type=Path, default="llvm-mc")
    args = parser.parse_args()
    sys.exit({"capture": capture, "replay": replay, "check-encodings": check_encodings}[args.action](args))
