"""Capture and replay complete AMX arithmetic register states for a fixed catalog."""
import argparse
import io
import json
from pathlib import Path
import struct
import subprocess
import zipfile

from check import HERE, SIZE, build_model, capture_native, materialize, sha, xor


def run(suite_file, description, seeds, forms, fixture, expected):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("action", choices=("capture", "compare", "replay", "prepare"))
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument("--raw-native", type=Path)
    p.add_argument("--identity", type=Path)
    p.add_argument("--archive", type=Path)
    a = p.parse_args()
    cases, work = forms(), a.scratch.resolve()
    materialize(work, cases)
    inputs = [fixture(c, seed) for c in cases for seed in range(seeds)]
    packet = b"".join(struct.pack("<I", i // seeds) + s for i, s in enumerate(inputs))
    if a.action == "prepare":
        (work / "input.bin").write_bytes(packet)
        return
    if a.archive is None:
        p.error("--archive is required")
    if a.action == "replay":
        with zipfile.ZipFile(a.archive) as z:
            saved = json.loads(z.read("report.json"))
            assert saved["input_sha256"] == sha(packet)
            raw = xor(z.read("hardware-xor-input.bin"), b"".join(inputs))
            assert sha(raw) == saved["hardware_sha256"]
    elif a.action == "capture":
        raw, identity = capture_native(work, packet)
    else:
        if a.raw_native is None or a.identity is None:
            p.error("compare requires --raw-native and --identity")
        raw = a.raw_native.read_bytes()
        identity = json.loads(a.identity.read_text())
    assert len(raw) == SIZE * len(inputs)
    model = build_model(work)
    modeled = subprocess.check_output([str(model), "5"], input=packet)
    assert len(modeled) == len(raw)
    rows = [{"op": c.op, "control": hex(c.steps[0][1]), "m5_matches": 0, "oracle_matches": 0} for c in cases]
    errors = []
    stats = {}
    for i, before in enumerate(inputs):
        ci, seed = divmod(i, seeds)
        start = i * SIZE
        native, actual = raw[start:start + SIZE], modeled[start:start + SIZE]
        oracle = expected(cases[ci], before, stats)
        rows[ci]["m5_matches"] += actual == native
        rows[ci]["oracle_matches"] += oracle == native
        if (native != actual or native != oracle) and len(errors) < 20:
            pos = next(p for p in range(SIZE) if actual[p] != native[p] or native[p] != oracle[p])
            errors.append(dict(case=ci, seed=seed, byte=pos, hardware=native[pos], oracle=oracle[pos], model=actual[pos]))
    report = dict(cases=len(cases), states=len(inputs), seeds=seeds, input_sha256=sha(packet),
                  hardware_sha256=sha(raw), results=rows, errors=errors, lane_witnesses=stats)
    if a.action != "replay":
        report["identity"] = identity
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w", zipfile.ZIP_LZMA) as z:
            z.writestr("report.json", json.dumps(report, indent=2))
            z.writestr("hardware-xor-input.bin", xor(raw, b"".join(inputs)))
            for src in (suite_file, "register_cases.py", "check.py", "cases.py", "native.c", "model.rs"):
                z.write(HERE / src, "replay/" + src)
        if len(data.getvalue()) > 300 * 1024:
            raise ValueError("archive exceeds 300 KiB")
        a.archive.write_bytes(data.getvalue())
    print("controls", len(cases), "states", len(inputs), "M5 model", sum(r["m5_matches"] for r in rows),
          "independent lane oracle", sum(r["oracle_matches"] for r in rows), "first errors", errors[:4])
    if stats:
        print("lane witnesses", stats)
    return int(bool(errors))
