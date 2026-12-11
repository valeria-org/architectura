"""Three-way comparison for private, aligned ARM64 exclusive and CASP transfers."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import re
import struct
import subprocess

HERE = Path(__file__).resolve().parent
ROW = struct.Struct("<16Q")
MASK64 = (1 << 64) - 1
CLREX = 0xd5033f5f


@dataclass(frozen=True)
class Form:
    case_id: int
    name: str
    width: int
    members: int
    words: tuple
    cas: bool
    cleared: bool = False


def forms():
    for line in (HERE / "forms.def").read_text().splitlines():
        if line.startswith("//"):
            continue
        kind, data = re.fullmatch(r"(CAS|EX)\(([^)]+)\) // .+", line).groups()
        number, name, size, count, *words = data.split(", ")
        ops = tuple(int(w, 16) for w in words)
        yield Form(int(number), name, int(size), int(count), ops, kind == "CAS")
        if kind == "EX":
            yield Form(int(number) + 256, name + "_clrex", int(size), int(count),
                       (ops[0], CLREX, *ops[1:]), False, True)


def mask(bits):
    return (1 << bits) - 1


def initial(form, seed):
    rng = random.Random((form.case_id << 64) | seed)
    row = [rng.getrandbits(64) for _ in range(16)]
    row[0], row[7] = form.case_id, row[7] & 0xf0000000
    data = struct.pack("<8Q", *row[8:])
    width_mask = mask(form.width * 8)
    for i in range(form.members):
        off = 16 + i * form.width
        old = int.from_bytes(data[off:off+form.width], "little")
        if form.cas:
            # Exercise each half independently; W comparands also carry random X high bits.
            differ = bool((seed % 4) & (1 << i))
            row[1+i] = (row[1+i] & ~width_mask) | (old ^ int(differ))
        if (row[3+i] & width_mask) == old:
            row[3+i] ^= 1
    return tuple(row)


def expected(form, row, lost=False):
    """Architectural result, given whether the PE lost a matching live monitor."""
    out = list(row)
    data = bytearray(struct.pack("<8Q", *row[8:]))
    old = []
    for i in range(form.members):
        off = 16 + i * form.width
        old.append(int.from_bytes(data[off:off+form.width], "little"))
    width_mask = mask(form.width * 8)
    if form.cas:
        store = all((row[1+i] & width_mask) == v for i, v in enumerate(old))
    else:
        store = not form.cleared and not lost
        out[5], out[6] = int(not store), 1
    for i, v in enumerate(old):
        out[1+i] = v
        if store:
            off = 16 + i * form.width
            data[off:off+form.width] = (row[3+i] & width_mask).to_bytes(form.width, "little")
    out[8:] = struct.unpack("<8Q", data)
    return tuple(out)


def execute(records, form, row, lost=False):
    """Execute the recorded scalar actions and bounded local-memory events."""
    regs = dict(enumerate([*row[1:6], 16, row[6]]))
    mem = bytearray(struct.pack("<8Q", *row[8:]))
    mark = None
    for word in form.words:
        temps = {}

        def value(v):
            kind, data = next(iter(v.items()))
            if kind == "Temp":
                return temps[data]
            if kind == "Imm":
                return data["value"]
            if kind == "Reg":
                reg = data["id"]
                assert reg["role"] == "Physical" and reg["arch"] == 1 and reg["offset"] == 0
                return regs[reg["cid"]] & mask(data["bits"])
            raise ValueError(f"unhandled value {v}")

        for action in records[f"{word:08x}"]:
            kind, fields = next(iter(action.items()))
            if kind == "Convert":
                assert fields["kind"] in ("Trunc", "Zext")
                temps[fields["dst"]] = value(fields["a"]) & mask(fields["to_bits"])
            elif kind == "BinOp":
                a, b = value(fields["a"]), value(fields["b"])
                op = fields["op"]
                if op == "Xor":
                    z = a ^ b
                elif op == "Or":
                    z = a | b
                elif op == "LShr":
                    z = a >> b
                elif op == "Shl":
                    z = a << b
                else:
                    raise ValueError(f"unhandled operation {op}")
                temps[fields["dst"]] = z & mask(fields["bits"])
            elif kind == "WriteReg":
                reg = fields["reg"]
                assert reg["bits"] == 64 and reg["id"]["arch"] == 1 and reg["id"]["offset"] == 0
                index = reg["id"]["cid"]
                assert index in (0, 1, 4, 6)
                regs[index] = value(fields["value"]) & MASK64
            elif kind == "ClearReservation":
                assert fields["reservation"] == 0
                mark = None
            elif kind in ("LoadExcl", "StoreExcl", "AtomicCmpxchg"):
                req = fields["event"]["request"]
                addr = value(fields["addr"])
                size = req["data_width_bits"] // 8
                assert size in (1, 2, 4, 8, 16) and addr % size == 0 and 0 <= addr <= len(mem) - size
                assert req["address_space"] == "Data" and req["endian"] == "Little"
                assert req["guard"] == "Unconditional" and req["transfer_mask"] == "All"
                old = int.from_bytes(mem[addr:addr+size], "little")
                if kind == "LoadExcl":
                    mark = (req["reservation"]["Establish"], addr, size)
                    temps[fields["dst"]] = old
                elif kind == "StoreExcl":
                    granted = mark == (req["reservation"]["TestAndClear"], addr, size) and not lost
                    temps[fields["dst"]] = int(granted)
                    if granted:
                        mem[addr:addr+size] = value(fields["value"]).to_bytes(size, "little")
                    mark = None
                else:
                    ok = old == value(fields["expected"])
                    temps[fields["old"]], temps[fields["ok"]] = old, int(ok)
                    if ok:
                        mem[addr:addr+size] = value(fields["desired"]).to_bytes(size, "little")
            else:
                raise ValueError(f"unhandled action {kind}")
    out = list(row)
    out[1:7] = [regs[i] for i in (0, 1, 2, 3, 4, 6)]
    out[8:] = struct.unpack("<8Q", mem)
    return tuple(out)


def run(exe, args, data=b""):
    return subprocess.run([exe, *args], input=data, capture_output=True, check=True).stdout


def check(model, native, cases, start):
    catalog = list(forms())
    words = sorted({w for form in catalog for w in form.words})
    raw_records = run(model, ["records", *(f"{w:08x}" for w in words)])
    records = json.loads(raw_records)
    coverage = {}
    digests = {name: hashlib.sha256() for name in ("input", "hardware", "concrete_casp")}
    for form in catalog:
        rows = [initial(form, seed) for seed in range(start, start + cases)]
        data = b"".join(ROW.pack(*r) for r in rows)
        raw_hw = native(data)
        assert len(raw_hw) == len(data)
        observed = ROW.iter_unpack(raw_hw)
        digests["input"].update(data)
        digests["hardware"].update(raw_hw)
        concrete = None
        if form.cas:
            raw = run(model, ["cas", f"{form.words[0]:08x}"], data)
            assert len(raw) == len(data)
            concrete = list(ROW.iter_unpack(raw))
            digests["concrete_casp"].update(raw)
        result = dict(cases=cases, replaced=0, compare_failed=0, spurious_failures=0,
                      cleared_failures=0, retry_failures=0, disagreements=0)
        for i, (row, hw) in enumerate(zip(rows, observed)):
            standard = expected(form, row)
            recorded = execute(records, form, row)
            acceptable = {standard}
            model_ok = recorded == standard
            if not form.cas and not form.cleared:
                failure = expected(form, row, lost=True)
                acceptable.add(failure)
                model_ok &= execute(records, form, row, lost=True) == failure
            if form.cas:
                equal = hw[8:] != row[8:]
                result["replaced" if equal else "compare_failed"] += 1
                model_ok &= concrete[i] == hw
            else:
                if hw[5] == 0:
                    result["replaced"] += 1
                elif hw[5] == 1:
                    result["cleared_failures" if form.cleared else "spurious_failures"] += 1
                result["retry_failures"] += hw[6] == 1
            if hw not in acceptable or not model_ok:
                result["disagreements"] += 1
                if "first" not in result:
                    result["first"] = dict(seed=start+i, hardware=list(hw), recorded=list(recorded),
                                           expected=list(standard), concrete=concrete[i] if concrete else None)
        coverage[form.name] = result
    return dict(cases_per_sequence=cases, start=start, sequences=len(catalog), unique_words=len(words),
                record_sha256=hashlib.sha256(raw_records).hexdigest(),
                hashes={k: v.hexdigest() for k,v in digests.items()}, coverage=coverage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=128)
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()
    if not 0 < args.cases <= 4096 or args.start < 0:
        parser.error("requires 1–4096 cases and a nonnegative start")
    report = check(args.model.resolve(), lambda data: run(args.native.resolve(), [], data),
                   args.cases, args.start)
    print(json.dumps(report, indent=2))
    if any(v["disagreements"] for v in report["coverage"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
