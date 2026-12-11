"""Verify AMX private-buffer transfers, row lists, interleaving and adjacent canaries."""
import argparse
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import shutil
import struct
import subprocess
import zipfile

from check import HERE, SIZE, build_model, capture_native, sha, xor

SEEDS = 3
FRAME = SIZE + 768


@dataclass(frozen=True)
class Transfer:
    op: int
    row: int
    offset: int
    pair: bool = False
    four: bool = False
    strided: bool = False

    @property
    def word(self):
        return 0x00201000 | (self.op << 5)

    @property
    def selector(self):
        return self.row << 56 | int(self.pair) << 62 | int(self.strided) << 61 | int(self.four) << 60


def forms():
    cases = []
    for op in range(8):
        indices = (0, 3, 6, 7) if op < 4 else (0, 1, 29, 62, 63)
        for row in indices:
            for offset in (128, 257, 509):
                cases.append(Transfer(op, row, offset))
            if op < 2:
                for four, strided in ((False, False), (False, True), (True, False), (True, True)):
                    cases.append(Transfer(op, row, 256, True, four, strided))
            elif op < 6:
                cases.append(Transfer(op, row, 256, True))
    return cases


def materialize(work, cases):
    work.mkdir(parents=True, exist_ok=True)
    with (work / "native.c").open("w") as f:
        f.write("#define AMX_TRANSFER_CASES\n")
        f.write((HERE / "native.c").read_text())
    shutil.copyfile(HERE / "model.rs", work / "model.rs")
    (work / "cases.inc").write_text("".join(
        f"TRANSFER_CASE({i},0x{c.word:08x},0x{c.selector:016x}ULL,{c.offset})\n"
        for i, c in enumerate(cases)))
    (work / "cases.rs").write_text("&[" + ",".join(
        f"&[(0x{c.word:08x},0x{c.selector | c.offset:016x})]" for c in cases) + "]")


def expected(case, before, generation):
    state = bytearray(before)
    load = case.op in (0, 1, 4, 6)
    base = (0, 8, 0, 8, 16, 16, 16, 16)[case.op]
    mem = SIZE + case.offset

    def copy(reg, addr, size):
        dest, src = (reg, addr) if load else (addr, reg)
        state[dest:dest + size] = before[src:src + size]

    if case.op in (6, 7):
        # Even/odd words go to the corresponding rows. The low row index
        # selects which 32-byte half of both rows supplies the eight words.
        pair = (base + case.row // 2 * 2) * 64
        half = 32 * (case.row % 2)
        for i in range(8):
            for odd in (0, 1):
                copy(pair + odd * 64 + half + 4 * i, mem + 8 * i + 4 * odd, 4)
    else:
        count = 4 if case.four and generation >= 2 else 2 if case.pair else 1
        gap = 8 // count if case.strided and generation >= 3 else 1
        bank_rows = 8 if case.op < 4 else 64
        for i in range(count):
            row = (case.row + i * gap) % bank_rows
            copy((base + row) * 64, mem + i * 64, 64)
    return bytes(state)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("capture", "compare", "replay", "prepare"))
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument("--raw-native", type=Path)
    p.add_argument("--identity", type=Path)
    p.add_argument("--archive", type=Path)
    a = p.parse_args()
    cases = forms()
    work = a.scratch.resolve()
    materialize(work, cases)
    fixtures = [hashlib.shake_256(f"amx-transfers-{i}".encode()).digest(FRAME) for i in range(SEEDS)]
    inputs = fixtures * len(cases)
    packet = b"".join(struct.pack("<I", i // SEEDS) + s for i, s in enumerate(inputs))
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
    assert len(raw) == FRAME * len(inputs)
    model = build_model(work)
    rows = [{"word": hex(c.word), "selector": hex(c.selector), "scratch_offset": c.offset,
             "model_matches_hardware": {}, "m5_oracle_matches_hardware": 0} for c in cases]
    errors = []
    for g in range(1, 6):
        modeled = subprocess.check_output([str(model), str(g), "private-memory"], input=packet)
        assert len(modeled) == len(raw)
        for i, before in enumerate(inputs):
            ci, seed = divmod(i, SEEDS)
            row = rows[ci]
            start = i * FRAME
            native, actual = raw[start:start + FRAME], modeled[start:start + FRAME]
            oracle = expected(cases[ci], before, g)
            row["model_matches_hardware"][g] = row["model_matches_hardware"].get(g, 0) + (actual == native)
            if g == 5:
                row["m5_oracle_matches_hardware"] += native == oracle
            if actual != oracle or g == 5 and actual != native:
                if len(errors) < 16:
                    pos = next(p for p in range(FRAME) if actual[p] != oracle[p] or g == 5 and actual[p] != native[p])
                    errors.append(dict(case=ci, generation=g, seed=seed, byte=pos, hardware=native[pos],
                                       expected=oracle[pos], actual=actual[pos]))
    report = dict(cases=len(cases), states=len(inputs), seeds=SEEDS, input_sha256=sha(packet),
                  hardware_sha256=sha(raw), results=rows, errors=errors,
                  layout="5,120 X/Y/Z bytes followed by all 768 private scratch and guard bytes")
    if a.action != "replay":
        report["identity"] = identity
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w", zipfile.ZIP_LZMA) as z:
            z.writestr("report.json", json.dumps(report, indent=2))
            z.writestr("hardware-xor-input.bin", xor(raw, b"".join(inputs)))
            for src in ("transfer_check.py", "check.py", "cases.py", "native.c", "model.rs"):
                z.write(HERE / src, "replay/" + src)
        if len(data.getvalue()) > 300 * 1024:
            raise ValueError("archive exceeds 300 KiB")
        a.archive.write_bytes(data.getvalue())
    print("controls", len(cases), "states", len(inputs), "model vs hardware",
          {g: sum(r["model_matches_hardware"][g] for r in rows) for g in range(1, 6)}, "first errors", errors[:4])
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
