"""Reproduce the fixed Apple AMX integer and lookup states on macOS, or replay a saved ZIP."""

import argparse
import csv
import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import zipfile

from cases import catalog, expected, fixture


HERE = Path(__file__).resolve().parent
REPO = Path.cwd()
SEEDS = 12
SIZE = 5120


def sha(b):
    return hashlib.sha256(b).hexdigest()


def materialize(work, forms):
    work.mkdir(parents=True, exist_ok=True)
    inc, rust = [], []
    for i, case in enumerate(forms):
        steps = [(0x201000 + (op << 5), v) for op, v in case.steps]
        assert all(op in (8, 9, 18, 19, 20, 21, 22) for op, _ in case.steps)
        params = ",".join(f"0x{word:08x},0x{v:016x}ULL" for word, v in steps)
        inc.append(f"{'ONE' if len(steps)==1 else 'TWO'}({i},{params})")
        rust.append("&[" + ",".join(f"(0x{word:08x},0x{v:016x})" for word, v in steps) + "]")
    (work / "cases.inc").write_text("\n".join(inc) + "\n")
    (work / "cases.rs").write_text("&[" + ",\n".join(rust) + "]")
    for name in ("native.c", "model.rs"):
        shutil.copyfile(HERE / name, work / name)


def build_model(work):
    artifacts = [
        json.loads(line)
        for line in subprocess.check_output(
            ["cargo", "build", "--locked", "-p", "arm64-hw", "--message-format=json"], text=True
        ).splitlines()
        if line.startswith("{")
    ]
    files = [Path(p) for item in artifacts for p in item.get("filenames", [])]
    (lib,) = [f for f in files if f.name.startswith("libarchitectura-") and f.suffix == ".rlib"]
    exe = work / ("model.exe" if os.name == "nt" else "model")
    args = [
        "--edition=2021",
        str(work / "model.rs"),
        "-Cdebuginfo=0",
        "-o",
        str(exe),
        "--extern",
        f"architectura={lib}",
    ]
    args += [f"-Ldependency={d}" for d in sorted({p.parent for p in files})]
    if os.name == "nt":
        args.append("-Clink-arg=/DEBUG:NONE")
    rsp = work / "args"
    rsp.write_text("\n".join(args))
    subprocess.run(["rustc", "@" + str(rsp)], check=True)
    return exe


def capture_native(work, packet):
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        raise ValueError("capture requires an Apple Silicon Mac")
    binary = work / "observe"
    subprocess.run(["cc", "-O2", str(work / "native.c"), "-o", str(binary)], check=True)
    native = subprocess.check_output([str(binary)], input=packet)
    identity = dict(
        cpu=subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
        macos=subprocess.check_output(["sw_vers", "-buildVersion"], text=True).strip(),
        native_sha256=sha(binary.read_bytes()),
        utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    )
    return native, identity


def stimuli(forms):
    states = [bytes(fixture(f, s)) for f in forms for s in range(SEEDS)]
    packet = b"".join(struct.pack("<I", i // SEEDS) + v for i, v in enumerate(states))
    return states, packet


def xor(a, b):
    assert len(a) == len(b)
    return bytes(x ^ y for x, y in zip(a, b))


def historical(forms, raw):
    path = REPO / "architectura/tests/arm64/fixtures/amx_integer.csv"
    previous = list(
        csv.reader(line for line in path.read_text().splitlines() if not line.startswith("#"))
    )
    matches = []
    for i, case in enumerate(forms):
        if len(case.steps) != 1:
            continue
        op, ctrl = case.steps[0]
        for g, old_op, seed, old_ctrl, want in previous:
            if int(old_op) != op or int(seed) != 0 or int(old_ctrl, 16) != ctrl:
                continue
            value = 0xCBF29CE484222325
            for byte in raw[i * SEEDS * SIZE : (i * SEEDS + 1) * SIZE]:
                value = ((value ^ byte) * 0x100000001B3) & ((1 << 64) - 1)
            matches.append(
                dict(
                    case=case.name,
                    historical_generation=g,
                    fnv_match=value == int(want, 16),
                    m5_fnv64=f"{value:016x}",
                )
            )
    return matches


def distinguish_lookup_modes(forms, states, native):
    observations = {}
    for i, case in enumerate(forms):
        steps = case.steps
        if len(steps) != 1 or steps[0][0] != 22:
            continue
        mode = (steps[0][1] >> 53) & 15
        start = i * SEEDS
        unchanged = legacy_changed = 0
        for j in range(start, start + SEEDS):
            output = native[j * SIZE : (j + 1) * SIZE]
            unchanged += output == states[j]
            legacy_changed += expected(case, states[j], 4) != states[j]
        observations[case.name] = dict(
            selector=mode,
            native_preserved_all_rows=unchanged,
            legacy_oracle_changed_destination=legacy_changed,
        )
        assert unchanged == (SEEDS if mode <= 6 else 0), case.name
        assert legacy_changed == SEEDS, case.name
    names = [f.name for f in forms]
    sequence = names.index("generate-i16-then-lookup-u5") * SEEDS
    direct = names.index("lookup-preseeded-x6") * SEEDS
    assert states[sequence : sequence + SEEDS] == states[direct : direct + SEEDS]
    assert (
        native[sequence * SIZE : (sequence + SEEDS) * SIZE]
        == native[direct * SIZE : (direct + SEEDS) * SIZE]
    )
    return dict(single_operations=observations, generate_then_lookup_equals_direct_states=SEEDS)


def run_report(forms, states, packet, native, model):
    assert len(native) == len(states) * SIZE
    details = {
        f.name: dict(
            states=SEEDS,
            steps=[dict(op=op, control=f"{v:016x}") for op, v in f.steps],
            native_vs_integer_oracle=0,
            generations={},
        )
        for f in forms
    }
    witnesses = []
    for g in (1, 2, 3, 4, 5):
        modeled = subprocess.check_output([str(model), str(g)], input=packet)
        assert len(modeled) == len(native)
        for i, case in enumerate(forms):
            ordinary, physical = 0, 0
            for seed in range(SEEDS):
                j = i * SEEDS + seed
                hw = native[j * SIZE : (j + 1) * SIZE]
                prod = modeled[j * SIZE : (j + 1) * SIZE]
                ref = expected(case, states[j], g)
                ordinary += prod == ref
                physical += prod == hw
                if g == 5:
                    details[case.name]["native_vs_integer_oracle"] += hw != ref
                if (prod != ref or (g == 5 and hw != ref)) and len(witnesses) < 24:
                    byte = next(k for k in range(SIZE) if prod[k] != ref[k] or hw[k] != ref[k])
                    witnesses.append(
                        dict(
                            case=case.name,
                            generation=g,
                            seed=seed,
                            row=byte // 64,
                            byte=byte % 64,
                            model=prod[byte],
                            reference=ref[byte],
                            hardware=hw[byte],
                        )
                    )
            details[case.name]["generations"][str(g)] = dict(
                model_vs_own_oracle_matches=ordinary, model_vs_M5_matches=physical
            )
    return dict(
        cases=len(forms),
        seeds_per_case=SEEDS,
        register_states=len(states),
        input_sha256=sha(packet),
        native_sha256=sha(native),
        forms=details,
        witnesses=witnesses,
        historical_fixture=historical(forms, native),
        lookup_observations=distinguish_lookup_modes(forms, states, native),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "capture", "compare", "replay"))
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument("--raw-native", type=Path)
    p.add_argument("--identity", type=Path)
    p.add_argument("--archive", type=Path)
    args = p.parse_args()
    if args.action != "prepare" and args.archive is None:
        p.error("--archive is required")
    if args.action == "compare" and (args.raw_native is None or args.identity is None):
        p.error("compare requires --raw-native and --identity")
    forms = catalog()
    work = args.scratch.resolve()
    materialize(work, forms)
    states, packet = stimuli(forms)
    if args.action == "prepare":
        (work / "input.bin").write_bytes(packet)
        return
    if args.action == "replay":
        with zipfile.ZipFile(args.archive) as z:
            old = json.loads(z.read("report.json"))
            assert sha(packet) == old["input_sha256"]
            native = xor(z.read("hardware-xor-input.bin"), b"".join(states))
            assert sha(native) == old["native_sha256"]
    elif args.action == "capture":
        native, identity = capture_native(work, packet)
    else:
        native = args.raw_native.read_bytes()
        identity = json.loads(args.identity.read_text())
    report = run_report(forms, states, packet, native, build_model(work))
    if args.action in ("capture", "compare"):
        report["hardware"] = identity
        report["layout"] = (
            "Little-endian rows X0..7, Y0..7, Z0..63. Each row has 64 bytes. All fixture and captured bytes are retained losslessly through XOR with the deterministic initial state."
        )
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_LZMA) as z:
            z.writestr("report.json", json.dumps(report, indent=2))
            z.writestr("hardware-xor-input.bin", xor(native, b"".join(states)))
            for name in ("cases.py", "check.py", "native.c", "model.rs"):
                z.write(HERE / name, "replay/" + name)
            z.writestr(
                "REPLAY.txt",
                "From the workspace root: python tools/arm64-hw/amx-integer/check.py replay --scratch target/amx-integer-replay --archive <absolute-zip-path>. Or extract replay/ and call its check.py. Cargo, rustc and Python required. No rental or network required with a populated local Cargo cache.",
            )
        if len(out.getvalue()) > 256 * 1024:
            raise ValueError(f"archive exceeds budget: {len(out.getvalue())}")
        args.archive.write_bytes(out.getvalue())
    print(
        "full states",
        report["register_states"],
        "input",
        report["input_sha256"],
        "native",
        report["native_sha256"],
    )
    print(
        "native vs independent differences",
        sum(v["native_vs_integer_oracle"] for v in report["forms"].values()),
    )
    print(
        "model vs hardware matches",
        {
            g: sum(v["generations"][g]["model_vs_M5_matches"] for v in report["forms"].values())
            for g in ("1", "2", "3", "4", "5")
        },
    )
    print(
        "historical anchors",
        len(report["historical_fixture"]),
        "witnesses",
        report["witnesses"][:4],
    )
    assert len(report["historical_fixture"]) == 12
    assert all(
        v["fnv_match"] == (v["case"] != "gen-i32-self") for v in report["historical_fixture"]
    )
    if report["witnesses"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
