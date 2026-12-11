"""Exhaust scalar half inputs against a fixed native adapter and the public A64 C API."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes
import gzip
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from campaign import signature


COUNT = 1 << 16
BLOCK = 1024
PC = 0x1000
RECORD = struct.Struct("<5Q")
WORDS = {
    "fabs": 0x1ee0c020, "fneg": 0x1ee14020, "fsqrt": 0x1ee1c020,
    "frintn": 0x1ee44020, "frintx": 0x1ee74020, "frinta": 0x1ee64020,
    "fcvt_s": 0x1ee24020, "fcvt_d": 0x1ee2c020,
    "fcvtzs_w": 0x1ef80020, "fcvtzu_w": 0x1ef90020,
    "fcvtas_w": 0x1ee40020, "fcvtmu_w": 0x1ef10020,
    "frecpe": 0x5ef9d820, "frecpx": 0x5ef9f820, "frsqrte": 0x7ef9d820,
}
AH, FIZ, NEP = 2, 1, 4
FZ16, FZ, DN, AHP = 1 << 19, 1 << 24, 1 << 25, 1 << 26
RP, RM, RZ = 1 << 22, 2 << 22, 3 << 22
CONTROLS = {
    "default": 0, "ah": AH, "nep": NEP, "dn": DN, "fz16": FZ16,
    "ah_nep": AH | NEP, "ah_fz16": AH | FZ16, "ah_dn": AH | DN,
    "ahp": AHP, "ahp_dn_fz16": AHP | DN | FZ16,
    "ah_fiz_fz": AH | FIZ | FZ, "rp": RP, "rm": RM, "rz": RZ,
}
BASE = ("default", "ah", "nep", "dn", "fz16", "ah_nep")
EXTRA = {
    "fsqrt": ("rp", "rm", "rz", "ah_fz16"),
    "frintx": ("rp", "rm", "rz", "ah_fz16"),
    "fcvt_s": ("ahp", "ahp_dn_fz16", "ah_fz16", "ah_fiz_fz"),
    "fcvt_d": ("ahp", "ahp_dn_fz16", "ah_fz16", "ah_fiz_fz"),
    "frecpe": ("ah_dn", "ah_fz16"), "frsqrte": ("ah_dn", "ah_fz16"),
}
WITNESSES = (0, 1, 0x03ff, 0x0400, 0x3800, 0x3bff, 0x3c00, 0x3c01,
             0x7bff, 0x7c00, 0x7c01, 0x7e35, 0x8000, 0x8001, 0xfc00, 0xfd27, 0xfe35)
X0 = 0x83a10f396ebc1205
Q0 = (0x4ab724d9e3f68051, 0xcaa139074ee82167)
Q1LOW = 0xb527d3a9c8ef0000
Q1HIGH = 0x9c7d31f4b812e0a6
NZCV = 0xb0000000


def pairs():
    return [(op, profile) for op in WORDS for profile in BASE + EXTRA.get(op, ())]


def inputs(h, profile):
    # Distinct source/destination upper lanes distinguish NEP merging from zeroing.
    # All exception flags start clear so every raised flag is observable.
    return (X0, 0, 0, *Q0, Q1LOW | h, Q1HIGH, 0, 0, NZCV, CONTROLS[profile], 0)


class Native:
    def __init__(self, path):
        self.lib = ctypes.CDLL(str(path.resolve()))
        ptr = ctypes.POINTER(ctypes.c_uint64)
        self.lib.archsem_native.argtypes = [ctypes.c_uint32, ptr, ptr]
        self.lib.archsem_native.restype = ctypes.c_int
        self.before = (ctypes.c_uint64 * 12)()
        self.after = (ctypes.c_uint64 * 5)()

    def setup(self, op, profile):
        self.setup_word(WORDS[op], CONTROLS[profile])

    def setup_word(self, word, fpcr):
        self.word = word
        self.before[:] = inputs(0, "default")
        self.before[10] = fpcr

    def observe(self, source, *, fetch=False):
        self.before[5] = source
        code = self.lib.archsem_native(self.word, self.before, self.after)
        if code:
            raise RuntimeError(f"native status {code} at {source:#018x}")
        return tuple(self.after)

    def case(self, h):
        return self.observe(Q1LOW | h)


class Model:
    def __init__(self, path, optimize):
        from capi_machine import Machine, Step
        self.api = ctypes.CDLL(str(path.resolve()))
        p = ctypes.c_void_p
        self.lift = self.api.archsem_lift_instruction
        self.lift.argtypes = [p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint64, ctypes.POINTER(p), p]
        self.free = self.api.archsem_fragment_free
        self.free.argtypes, self.free.restype = [p], None
        self.execute = self.api.archsem_machine_execute
        self.execute.argtypes = [p, p, ctypes.POINTER(Step), p]
        self.machine = Machine(path, optimize=optimize)
        self.machine.enable_fixed_simd(m5=True)
        self.fragment = p()
        self.step = Step()

    def setup(self, op, profile):
        self.setup_word(WORDS[op], CONTROLS[profile])

    def setup_word(self, opcode, fpcr):
        if self.fragment:
            self.free(self.fragment)
            self.fragment = ctypes.c_void_p()
        word = struct.pack("<I", opcode)
        self.machine.load_code(PC, word)
        registers = list(inputs(0, "default"))
        registers[10] = fpcr
        self.machine.seed_registers(registers)
        if self.lift(self.machine.lifter, word, len(word), PC, ctypes.byref(self.fragment), None):
            raise RuntimeError(f"unable to lift {opcode:#010x}")

    def close(self):
        if self.fragment:
            self.free(self.fragment)
        self.machine.close()

    def observe(self, source, *, fetch=False):
        m = self.machine
        m.set_limbs(b"x0", X0)
        m.set_limbs(b"q0", *Q0)
        m.set_limbs(b"q1", source, Q1HIGH)
        m.set_limbs(b"fpsr", 0)
        m.set_pc(m.machine, PC)
        # Witnesses go through the public fetch/decode/step path; the full grid
        # executes the already-lifted instruction through the same public ABI.
        if fetch:
            m.step_one()
        elif self.execute(m.machine, self.fragment, ctypes.byref(self.step), None) or self.step.exit:
            raise ValueError(f"fragment execution failed at {source:#018x}")
        if m.pc(m.machine) != PC + 4:
            raise ValueError(f"unexpected control transfer at {source:#018x}")
        flags = m.nzcv()
        result = (m.reg(b"x0"), *m.read_limbs(b"q0", 2), flags, m.reg(b"fpsr"))
        if flags != NZCV:
            # Keep each trial independent even if a future regression alters NZCV.
            for bit, reg in enumerate((b"n", b"z", b"c", b"v")):
                m.set_limbs(reg, (NZCV >> (31 - bit)) & 1)
        return result

    def case(self, h):
        return self.observe(Q1LOW | h, fetch=h in WITNESSES)


def summarize(runner, op, profile):
    runner.setup(op, profile)
    record = {"word": f"{WORDS[op]:08x}", "fpcr": CONTROLS[profile],
              "cases": COUNT, "digests": [], "witnesses": {}}
    for first in range(0, COUNT, BLOCK):
        block = bytearray()
        for h in range(first, first + BLOCK):
            output = runner.case(h)
            block.extend(RECORD.pack(*output))
            if h in WITNESSES:
                record["witnesses"][f"{h:04x}"] = list(output)
        record["digests"].append(hashlib.sha256(block).hexdigest())
    return record


def save(path, doc):
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(gzip.compress(json.dumps(doc, separators=(",", ":")).encode(), mtime=0))
    os.replace(temporary, path)


def capture(args):
    runner = Native(args.native)
    report = {"version": 1, "identity": signature(args.native), "block_size": BLOCK, "rows": {}}
    for op, profile in pairs():
        report["rows"][op + "/" + profile] = summarize(runner, op, profile)
    save(args.observations, report)


def replay_row(task):
    library, optimized, witnesses_only, row, op, profile = task
    runner = Model(library, optimized)
    try:
        if witnesses_only:
            runner.setup(op, profile)
            got = {f"{h:04x}": list(runner.case(h)) for h in WITNESSES}
            mismatches = {h: {"hardware": row["witnesses"][h], "model": v}
                          for h, v in got.items() if v != row["witnesses"][h]}
            return op + "/" + profile, {"cases": len(got), "differing_witnesses": mismatches}
        got = summarize(runner, op, profile)
    finally:
        runner.close()
    if (got["word"], got["fpcr"], got["cases"]) != (row["word"], row["fpcr"], row["cases"]):
        raise ValueError("native corpus configuration differs")
    if len(row["digests"]) != COUNT // BLOCK or set(row["witnesses"]) != set(got["witnesses"]):
        raise ValueError("incomplete native block or witness table")
    bad = [i * BLOCK for i, (a, b) in enumerate(zip(got["digests"], row["digests"])) if a != b]
    witnesses = {h: {"hardware": row["witnesses"][h], "model": v}
                 for h, v in got["witnesses"].items() if v != row["witnesses"][h]}
    return op + "/" + profile, {"cases": COUNT, "matched_blocks": COUNT // BLOCK - len(bad),
                                 "differing_block_starts": bad, "differing_witnesses": witnesses}


def replay(args):
    with gzip.open(args.observations, "rt", encoding="utf-8") as stream:
        capture = json.load(stream)
    if (capture["version"] != 1 or capture["block_size"] != BLOCK
            or set(capture["rows"]) != {f"{op}/{profile}" for op, profile in pairs()}):
        raise ValueError("unexpected corpus format or coverage")
    with args.library.open("rb") as stream:
        library_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    report = {"library_sha256": library_hash, "optimized": args.optimized, "witnesses_only": args.witnesses_only,
              "observations_sha256": hashlib.sha256(args.observations.read_bytes()).hexdigest(),
              "rows": {}, "completed": False}
    if args.report.exists():
        existing = json.loads(gzip.decompress(args.report.read_bytes()))
        if any(existing.get(key) != value for key, value in report.items() if key not in ("rows", "completed")):
            raise ValueError("the report belongs to a different replay; use a fresh path")
        for key, value in existing["rows"].items():
            if key not in capture["rows"] or value["cases"] != (len(WITNESSES) if args.witnesses_only else COUNT):
                raise ValueError("invalid existing replay row")
        report["rows"].update(existing["rows"])
    tasks = [(args.library, args.optimized, args.witnesses_only, capture["rows"][f"{op}/{profile}"], op, profile)
             for op, profile in pairs() if f"{op}/{profile}" not in report["rows"]]
    with ProcessPoolExecutor(args.jobs) as pool:
        for key, row in pool.map(replay_row, tasks):
            report["rows"][key] = row
            save(args.report, report)
    report["completed"] = True
    save(args.report, report)
    return int(any(r.get("differing_block_starts") or r["differing_witnesses"] for r in report["rows"].values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="command", required=True)
    sample = cmd.add_parser("capture")
    sample.add_argument("--native", type=Path, required=True)
    verify = cmd.add_parser("replay")
    verify.add_argument("--library", type=Path, required=True)
    verify.add_argument("--optimized", action="store_true")
    verify.add_argument("--witnesses-only", action="store_true")
    verify.add_argument("--jobs", type=int, default=1)
    verify.add_argument("--report", type=Path, required=True)
    for sub in (sample, verify):
        sub.add_argument("--observations", type=Path, required=True)
    one = cmd.add_parser("case")
    source = one.add_mutually_exclusive_group(required=True)
    source.add_argument("--native", type=Path)
    source.add_argument("--library", type=Path)
    one.add_argument("op", choices=WORDS)
    one.add_argument("profile", choices=CONTROLS)
    one.add_argument("input", type=lambda s: int(s, 0), choices=range(COUNT), metavar="HALF")
    args = parser.parse_args()
    if args.command == "case":
        runner = Native(args.native) if args.native else Model(args.library, False)
        try:
            runner.setup(args.op, args.profile)
            print(json.dumps({"input": list(inputs(args.input, args.profile)),
                              "output": list(runner.case(args.input))}))
        finally:
            if isinstance(runner, Model):
                runner.close()
        return 0
    return capture(args) if args.command == "capture" else replay(args)


if __name__ == "__main__":
    raise SystemExit(main())
