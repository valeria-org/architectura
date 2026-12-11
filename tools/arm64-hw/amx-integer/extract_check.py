"""Verify fixed EXTRX/EXTRY forms, including EXTRH/EXTRV, against complete AMX states."""
import argparse
from dataclasses import dataclass, replace
import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
import zipfile

from check import HERE, SIZE, build_model, capture_native, materialize, sha, xor

SEEDS = 4
MASKS = (0, 1, 2, 3, 5, 6, 65, 81, 128, 131, 192, 195, 256, 261, 320, 326, 390, 448)


@dataclass(frozen=True)
class Extract:
    family: str
    axis: str
    coordinate: int
    offset: int
    width: int = 0
    to_y: bool = False
    mask: int = 0
    multi: bool = False
    shift: int = 0
    signed: bool = False
    signed_out: bool = False
    clamp: bool = False
    rounding: bool = False
    bf16: bool = False

    @property
    def steps(self):
        vertical = self.axis == "v"
        op = 9 if vertical else 8
        ctrl = self.coordinate << 20
        if self.family == "cross-bank":
            ctrl |= (1 << 27) | self.offset << (6 if vertical else 16)
        elif self.family == "legacy":
            ctrl |= self.width << 28 | self.offset << (0 if vertical else 10)
            ctrl |= self.mask << (32 if vertical else 41)
        else:
            ctrl |= (1 << 26) | (self.width >> 4) << 63 | (self.width & 15) << 11
            ctrl |= self.offset | int(self.to_y) << 10 | self.mask << 32 | int(self.multi) << 31
            if self.width >= 16:
                ctrl |= int(self.bf16) << 62
            else:
                ctrl |= self.shift << 58 | int(self.signed) << 57 | int(self.signed_out) << 56
                ctrl |= int(self.clamp) << 55 | int(self.rounding) << 54
        return [(op, ctrl)]


def forms():
    cases = []
    for axis in ("h", "v"):
        for src, dst in ((0, 7), (7, 0), (3, 5)):
            cases.append(Extract("cross-bank", axis, src, dst))
        for width in range(4):
            for mask in (0, 1, 2, 3, 33, 64, 67, 99):
                cases.append(Extract("legacy", axis, 49, 501, width, mask=mask))
        for width in (0, 1, 8, 9, 10, 11, 13, 17, 24, 25, 26):
            base = Extract("extended", axis, 47, 489, width)
            cases.extend([base, replace(base, to_y=True)])
            if width in (25, 26):
                cases.append(replace(base, bf16=True, to_y=True))
            if width in (9, 10, 11, 13):
                for shift, signed, signed_out, clamp, rounding in (
                    (1, True, True, True, True), (7, True, False, True, False),
                    (11, False, True, True, True), (31, True, False, False, False),
                ):
                    cases.append(replace(base, shift=shift, signed=signed, signed_out=signed_out,
                                         clamp=clamp, rounding=rounding))
        for width in (0, 8):
            for mask in MASKS[1:]:
                cases.append(Extract("extended", axis, 43, 489, width, to_y=True, mask=mask))
        for coordinate in (11, 43):  # two vectors and four vectors
            for offset in (449, 463, 464, 479, 480, 496, 511):
                cases.append(Extract("extended", axis, coordinate, offset, 8, to_y=True,
                                     mask=65, multi=True))
        for width in (9, 10, 11, 13, 25, 26):
            cases.append(Extract("extended", axis, 45, 505, width, multi=True, bf16=width == 26))
    assert len({tuple(c.steps) for c in cases}) == len(cases)
    return cases


def initial(case, seed):
    # Distinct bytes across rows make shifts in the destination and Z routing observable.
    state = bytearray(hashlib.shake_256(f"amx-extract-v1-{seed}".encode()).digest(SIZE))
    if case.family == "extended" and case.width in (25, 26):
        # Finite normal binary32 values with varied signs and rounding residues.
        for position in range(1024, SIZE, 4):
            word = int.from_bytes(state[position:position + 4], "little")
            exp = 121 + (word >> 27) % 12
            struct.pack_into("<I", state, position, (word & 0x807fffff) | exp << 23)
    return bytes(state)


def enabled(mask, lane, count, bits):
    mode, value = divmod(mask, 64 if bits == 9 else 32)
    if not mode:
        if value in (1, 2):
            return lane % 2 == (value == 1)
        return value == 0 or bits == 9 and value in (3, 4, 5)
    limit = value % count
    if mode == 1:
        return lane == limit
    if mode in (2, 3) and not limit:
        return True
    if mode in (2, 4):
        return lane < limit
    if mode in (3, 5):
        return lane >= count - limit
    return False


def widths(case, generation):
    if case.family == "legacy":
        width = (8, 4, 2, 2)[case.width]
        return width, width, 0
    if case.width in (25, 26) and generation < 2:
        return 2, 2, 0
    return {0: (1, 1, 0), 8: (4, 4, 0), 9: (2, 4, 1), 10: (2, 4, 2),
            11: (1, 4, 1), 13: (1, 2, 1), 17: (8, 8, 0), 24: (4, 4, 0),
            25: (2, 4, 1), 26: (2, 4, 2)}.get(case.width, (2, 2, 0))


def narrow(case, source, output_bytes):
    if case.width in (25, 26):
        if case.bf16:
            half, remainder = divmod(int.from_bytes(source, "little"), 1 << 16)
            return struct.pack("<H", half + int(remainder > 32768 or remainder == 32768 and half % 2))
        return struct.pack("<e", struct.unpack("<f", source)[0])
    value = int.from_bytes(source, "little", signed=case.signed)
    if case.shift:
        if case.rounding:
            value += 1 << (case.shift - 1)
        value //= 1 << case.shift
    modulus = 1 << (output_bytes * 8)
    if case.clamp:
        top = modulus // 2 if case.signed_out else modulus
        value = max(-top if case.signed and case.signed_out else 0, min(top - 1, value))
    return (value % modulus).to_bytes(output_bytes, "little")


def expected(case, before, generation, alignment=None):
    state = bytearray(before)
    vertical = case.axis == "v"
    if case.family == "cross-bank":
        source = (0 if vertical else 512) + 64 * case.coordinate
        dest = (512 if vertical else 0) + 64 * case.offset
        state[dest:dest + 64] = before[source:source + 64]
        return bytes(state)
    dest_bank = 512 if (vertical if case.family == "legacy" else case.to_y) else 0
    xybytes, zbytes, spacing = widths(case, generation)
    vectors = (4 if case.coordinate >= 32 else 2) if case.multi and generation >= 2 else 1
    step = 64 // vectors
    target = case.offset
    if vectors > 1:
        quantum = alignment if alignment is not None else (64 if generation >= 4 else 1)
        target = (target // quantum) * quantum
    mask = 0 if vectors > 1 else case.mask
    for k in range(vectors):
        coordinate = case.coordinate % step + k * step
        for lane in range(64 // xybytes):
            if not enabled(mask, lane, 64 // xybytes, 7 if case.family == "legacy" else 9):
                continue
            cell, sub = divmod(lane, zbytes // xybytes)
            within = (coordinate + sub * spacing) % zbytes
            if vertical:
                row, col = cell * zbytes + within, coordinate // zbytes
            else:
                row, col = coordinate // zbytes * zbytes + within, cell
            start = 1024 + row * 64 + col * zbytes
            source = before[start:start + zbytes]
            value = narrow(case, source, xybytes) if spacing else source
            if case.family == "extended" and mask == 3:
                value = bytes(xybytes)
            if case.family == "legacy" and case.width == 3:
                value = value[:1]
            for j, b in enumerate(value):
                state[dest_bank + (target + k * 64 + lane * xybytes + j) % 512] = b
    return bytes(state)


def verify(cases, states, packet, raw, work):
    assert len(raw) == len(states) * SIZE
    model = build_model(work)
    hardware = [raw[i * SIZE:(i + 1) * SIZE] for i in range(len(states))]
    results = [{"axis": c.axis, "family": c.family, "control": hex(c.steps[0][1]),
                "model_vs_native": {}, "oracle_vs_native": 0} for c in cases]
    errors = []
    for gen in (1, 2, 3, 4, 5):
        modeled = subprocess.check_output([str(model), str(gen)], input=packet)
        assert len(modeled) == len(raw)
        for j, (before, native) in enumerate(zip(states, hardware)):
            index, seed = divmod(j, SEEDS)
            case, row = cases[index], results[index]
            oracle = expected(case, before, gen)
            actual = modeled[j * SIZE:(j + 1) * SIZE]
            row["model_vs_native"][str(gen)] = row["model_vs_native"].get(str(gen), 0) + (actual == native)
            if gen == 5:
                row["oracle_vs_native"] += oracle == native
            if actual != oracle or gen == 5 and actual != native:
                pos = next(i for i in range(SIZE) if actual[i] != oracle[i] or gen == 5 and actual[i] != native[i])
                if len(errors) < 30:
                    errors.append(dict(case=index, seed=seed, generation=gen, row=pos//64, byte=pos%64,
                                       model=actual[pos], oracle=oracle[pos], hardware=native[pos]))
    # Distinguish the low six ignored offset bits from a 16-byte alignment.
    align = {}
    for unit in (1, 16, 32, 64):
        comparisons = [expected(cases[i // SEEDS], before, 5, unit) == hardware[i]
                       for i, before in enumerate(states) if cases[i // SEEDS].multi]
        align[str(unit)] = {"matches": sum(comparisons), "states": len(comparisons)}
    return dict(cases=len(cases), states=len(states), seeds=SEEDS, input_sha256=sha(packet),
                hardware_sha256=sha(raw), results=results, errors=errors,
                multi_vector_destination_alignment=align)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "capture", "compare", "replay"))
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument("--raw-native", type=Path)
    p.add_argument("--identity", type=Path)
    p.add_argument("--archive", type=Path)
    args = p.parse_args()
    cases = forms()
    work = args.scratch.resolve()
    materialize(work, cases)
    states = [initial(case, seed) for case in cases for seed in range(SEEDS)]
    packet = b"".join(struct.pack("<I", i // SEEDS) + s for i, s in enumerate(states))
    if args.action == "prepare":
        (work / "input.bin").write_bytes(packet)
        return
    if args.archive is None:
        p.error("--archive is required")
    if args.action == "replay":
        with zipfile.ZipFile(args.archive) as z:
            saved = json.loads(z.read("report.json"))
            assert saved["input_sha256"] == sha(packet)
            raw = xor(z.read("hardware-xor-input.bin"), b"".join(states))
            assert saved["hardware_sha256"] == sha(raw)
    elif args.action == "capture":
        raw, identity = capture_native(work, packet)
    else:
        if args.raw_native is None or args.identity is None:
            p.error("compare requires --raw-native and --identity")
        raw = args.raw_native.read_bytes()
        identity = json.loads(args.identity.read_text())
    report = verify(cases, states, packet, raw, work)
    if args.action in ("capture", "compare"):
        report["identity"] = identity
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w", zipfile.ZIP_LZMA) as z:
            z.writestr("report.json", json.dumps(report, indent=2))
            z.writestr("hardware-xor-input.bin", xor(raw, b"".join(states)))
            for source in ("extract_check.py", "check.py", "cases.py", "native.c", "model.rs"):
                z.write(HERE / source, "replay/" + source)
        if len(data.getvalue()) > 300 * 1024:
            raise ValueError("archive exceeds 300 KiB")
        args.archive.write_bytes(data.getvalue())
    print("controls", len(cases), "states", len(states), "M5 matches",
          sum(r["model_vs_native"]["5"] for r in report["results"]), "first discrepancies", report["errors"][:4])
    print("multi-vector destination alignment", report["multi_vector_destination_alignment"])
    return int(bool(report["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
