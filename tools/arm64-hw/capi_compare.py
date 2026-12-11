"""Replay raw hardware observations through ordinary and optimized AArch64 C API lifts."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess

from campaign import signature

HERE = Path(__file__).resolve().parent
RECORD = struct.Struct("<I18Q")
PC = 0x1000


def catalog():
    forms = {}
    for path in sorted(HERE.glob("*.def")):
        for name, word in re.findall(r"^OP\((\w+),\s*(0x[0-9a-f]+)\)", path.read_text(), re.M):
            if not path.name.startswith("memory") and not name.startswith("amx_") and name != "apple_afpcr_roundtrip":
                forms[name] = int(word, 16)
    return forms


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def capture(args):
    forms = catalog()
    names = args.forms_file.read_text().splitlines()
    if not names or len(set(names)) != len(names) or any(n not in forms for n in names):
        raise ValueError("select unique, single-instruction register-only catalog forms")
    if not 0 <= args.first < 1 << 64 or not 1 <= args.cases <= 65536 or args.first + args.cases > 1 << 64:
        raise ValueError("invalid input range")
    manifest = {"identity": signature(args.worker), "seed": args.first, "count": args.cases,
                "forms": {}, "capture_errors": {}}
    tmp = args.observations.with_suffix(".tmp")
    with gzip.open(tmp, "wb", compresslevel=3) as out:
        for name in names:
            p = subprocess.run([str(args.worker.resolve()), "capture", name, str(args.first),
                                str(args.cases)], capture_output=True, timeout=60)
            if p.returncode:
                manifest["capture_errors"][name] = {"returncode": p.returncode,
                                                    "detail": p.stderr[-512:].decode(errors="replace")}
                continue
            if len(p.stdout) != RECORD.size * args.cases:
                raise ValueError(f"{name}: wrong capture size")
            for i, record in enumerate(RECORD.iter_unpack(p.stdout)):
                if record[:2] != (forms[name], args.first + i):
                    raise ValueError(f"{name}: wrong word or seed")
            out.write(p.stdout)
            manifest["forms"][name] = forms[name]
    os.replace(tmp, args.observations)
    manifest["observations_sha256"] = file_hash(args.observations)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return int(bool(manifest["capture_errors"]))


def state(machine, registers):
    machine.seed_registers(registers)
    machine.set_pc(machine.machine, PC)
    machine.step_one()
    if machine.pc(machine.machine) != PC + 4:
        raise ValueError("unexpected control transfer")
    return (machine.reg(b"x0"), *machine.read_limbs(b"q0", 2), machine.nzcv(), machine.reg(b"fpsr"))


def compare(args):
    from capi_machine import Machine
    manifest = json.loads(args.manifest.read_bytes())
    if any(name.startswith("amx_") for name in manifest["forms"]):
        raise ValueError("composite AMX probes require the worker replay")
    if manifest["observations_sha256"] != file_hash(args.observations):
        raise ValueError("observations differ from the capture manifest")
    profile = manifest["identity"]["profile_environment"]
    if any(profile.get(key) is not None for key in ("ARM64_HW_APFLG", "ARM64_HW_PRSV")):
        raise ValueError("custom Apple control profiles are unsupported in the C API replay")
    report = {"capture_manifest_sha256": file_hash(args.manifest), "library_sha256": file_hash(args.library),
              "observations_sha256": manifest["observations_sha256"], "modes": {}}
    for optimize in (False, True):
        mode = report["modes"]["optimized" if optimize else "plain"] = {
            "passed": 0, "mismatches": 0, "errors": 0, "failures": {}}
        machine = Machine(args.library, optimize=optimize)
        try:
            machine.enable_fixed_simd(m5=profile.get("ARM64_HW_FP_PROFILE") == "m5-pro")
            with gzip.open(args.observations, "rb") as stream:
                for name, word in manifest["forms"].items():
                    machine.load_code(PC, struct.pack("<I", word))
                    for seed in range(manifest["seed"], manifest["seed"] + manifest["count"]):
                        data = RECORD.unpack(stream.read(RECORD.size))
                        if data[:2] != (word, seed):
                            raise ValueError("manifest and record identities disagree")
                        inputs, actual = data[2:14], data[14:]
                        try:
                            expected = state(machine, inputs)
                        except (RuntimeError, ValueError) as err:
                            mode["errors"] += 1
                            mode["failures"].setdefault(name, {"seed": seed, "error": str(err)})
                            continue
                        if expected == actual:
                            mode["passed"] += 1
                        else:
                            mode["mismatches"] += 1
                            mode["failures"].setdefault(name, {"seed": seed, "input": list(map(hex, inputs)),
                                                              "model": list(map(hex, expected)),
                                                              "hardware": list(map(hex, actual))})
                if stream.read(1):
                    raise ValueError("undeclared observations")
        finally:
            machine.close()
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return int(any(m["errors"] or m["mismatches"] for m in report["modes"].values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser("capture")
    collect.add_argument("--worker", type=Path, required=True)
    collect.add_argument("--forms-file", type=Path, required=True)
    collect.add_argument("--first", type=int, default=0)
    collect.add_argument("--cases", type=int, default=8)
    verify = commands.add_parser("compare")
    verify.add_argument("--library", type=Path, required=True)
    verify.add_argument("--report", type=Path, required=True)
    for command in (collect, verify):
        command.add_argument("--observations", type=Path, required=True)
        command.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    return capture(args) if args.command == "capture" else compare(args)


if __name__ == "__main__":
    raise SystemExit(main())
