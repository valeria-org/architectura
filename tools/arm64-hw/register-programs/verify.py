"""Capture static register-only ARM64 programs and replay eight-instruction checkpoints."""
import argparse
import base64
import ctypes as c
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import platform
import struct
import subprocess
import sys

from programs import COUNT, HERE, STATE, STAGES, WIDTH, initial, programs

PC = 0x1000
PAIR = struct.Struct("<QQ")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def image(words):
    return struct.pack(f"<{len(words)}I", *words)


def rows(cases):
    return [struct.pack("<Q", pid) + initial(pid, case)
            for pid in range(COUNT) for case in range(cases)]


def transform(data, seeds, unpack):
    result = bytearray()
    pos = 0
    for seed in seeds:
        previous = seed[8:]
        for _ in range(STAGES):
            part = data[pos:pos + STATE.size]
            change = bytes(x ^ y for x, y in zip(part, previous, strict=True))
            result.extend(change)
            previous = change if unpack else part
            pos += STATE.size
    if pos != len(data):
        raise ValueError("unexpected checkpoint array length")
    return bytes(result)


def capture(args):
    seeds = rows(args.cases)
    blob = b"".join(seeds)
    native = args.native.resolve()
    digest = file_hash(native)
    result = subprocess.run([native], input=blob, capture_output=True, check=True).stdout
    if file_hash(native) != digest:
        raise ValueError("native binary changed during capture")
    source = {"native_sha256": digest, "system": platform.system(), "machine": platform.machine(),
              "utc": datetime.now(timezone.utc).isoformat()}
    if platform.system() == "Darwin":
        source["cpu"] = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        source["macos"] = subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip()
        source["macos_build"] = subprocess.check_output(["sw_vers", "-buildVersion"], text=True).strip()
    doc = {"format": "arm64-reg-programs-v1", "source": source, "cases": args.cases,
           "width": WIDTH, "programs": programs(), "input_sha256": sha(blob),
           "hardware_sha256": sha(result), "xor_checkpoints": base64.b64encode(
               transform(result, seeds, False)).decode("ascii")}
    args.output.write_bytes(gzip.compress(json.dumps(doc, separators=(",", ":")).encode(), mtime=0))


class Options(c.Structure):
    _fields_ = [(name, c.c_uint32) for name in (
        "struct_size", "flags", "disabled_fragment_passes", "disabled_function_passes",
        "max_iterations", "exit_liveness")] + [
        ("live_registers", c.c_void_p), ("live_register_count", c.c_size_t),
        ("exit_roots", c.c_void_p), ("exit_root_count", c.c_size_t),
        ("call_summary", c.c_void_p)]


class Functions:
    def __init__(self, path):
        sys.path.insert(0, str(HERE.parent))
        from capi_machine import Machine, Step
        self.api = Machine(path)
        self.api.enable_fixed_simd()
        for i in range(8):
            self.api.set_limbs(f"z{i}".encode(), *([0] * 32))
        lib = c.CDLL(str(path.resolve()))
        p, q, u = c.c_void_p, c.c_uint64, c.c_uint32
        def bind(name, args, restype=c.c_int):
            fn = getattr(lib, "archsem_" + name)
            fn.restype, fn.argtypes = restype, args
            return fn
        self.lift = bind("lift_function", [p, c.c_char_p, c.c_size_t, q, q, u, c.POINTER(p), p])
        self.complete = bind("function_is_complete", [p])
        self.free = bind("function_free", [p], None)
        self.optimize = bind("function_optimize", [p, p, c.POINTER(p), p])
        self.execute = bind("machine_run_function", [p, p, u, q, c.POINTER(Step), p])
        self.blocks = bind("function_blocks", [p, c.POINTER(c.c_size_t)], p)
        self.Step = Step

    def lift_variants(self, code):
        plain, opt, merged = c.c_void_p(), c.c_void_p(), c.c_void_p()
        if self.lift(self.api.lifter, code, len(code), PC, PC, 0, c.byref(plain), None):
            raise RuntimeError("function lift failed")
        try:
            if not self.complete(plain):
                raise RuntimeError("function is incomplete")
            if self.optimize(plain, None, c.byref(opt), None):
                raise RuntimeError("whole-function optimization failed")
            options = Options(struct_size=c.sizeof(Options), flags=1 << 4)  # CANONICALIZE_CFG
            if self.optimize(plain, c.byref(options), c.byref(merged), None):
                raise RuntimeError("function optimization with CFG canonicalization failed")
        except Exception:
            self.free(plain)
            if opt.value:
                self.free(opt)
            raise
        return plain, opt, merged

    def block_count(self, function):
        count = c.c_size_t()
        self.blocks(function, c.byref(count))
        return count.value

    def run(self, function, seed, length):
        api = self.api
        *gpr, nzcv, fpcr, fpsr, _, q = STATE.unpack(seed)
        for i, value in enumerate(gpr, 4):
            api.set_limbs(f"x{i}".encode(), value)
        for i, name in enumerate((b"n", b"z", b"c", b"v")):
            api.set_limbs(name, (nzcv >> (31 - i)) & 1)
        api.set_limbs(b"fpcr", fpcr)
        api.set_limbs(b"fpsr", fpsr)
        for i, limbs in enumerate(PAIR.iter_unpack(q)):
            api.set_limbs(f"q{i}".encode(), *limbs)
        api.set_pc(api.machine, PC)
        result = self.Step()
        status = self.execute(api.machine, function, 0xffffffff, 512, c.byref(result), None)
        if status or result.exit != 0 or api.pc(api.machine) != PC + 4 * length:
            raise ValueError(f"status={status}, exit={result.exit}, pc={api.pc(api.machine):x}, "
                             f"detail={result.detail!r}")
        return STATE.pack(*(api.reg(f"x{i}".encode()) for i in range(4, 8)), api.nzcv(),
                          api.reg(b"fpcr"), api.reg(b"fpsr"), 0,
                          b"".join(PAIR.pack(*api.read_limbs(f"q{i}".encode(), 2)) for i in range(8)))


def replay(args):
    doc = json.loads(gzip.decompress(args.observations.read_bytes()))
    code = programs()
    if doc["format"] != "arm64-reg-programs-v1" or doc["programs"] != code or doc["width"] != WIDTH:
        raise ValueError("capture contains different program words or checkpoint locations")
    cases = doc["cases"]
    seeds = rows(cases)
    delta = base64.b64decode(doc["xor_checkpoints"], validate=True)
    raw = transform(delta, seeds, True)
    if sha(b"".join(seeds)) != doc["input_sha256"] or sha(raw) != doc["hardware_sha256"]:
        raise ValueError("capture input/observed data hash mismatch")
    lib_hash = file_hash(args.library)
    fns = Functions(args.library)
    stats = {kind: {"lifted_prefixes": 0, "cfg_blocks": 0, "checkpoints": 0,
                    "mismatches": 0, "first_by_program": {}}
             for kind in ("plain", "optimized", "optimized_canonicalized_cfg")}
    try:
        for pid, words in enumerate(code):
            for stage in range(STAGES):
                length = (stage + 1) * WIDTH
                functions = fns.lift_variants(image(words[:length]))
                try:
                    for kind, function in zip(stats, functions, strict=True):
                        result = stats[kind]
                        result["lifted_prefixes"] += 1
                        result["cfg_blocks"] += fns.block_count(function)
                        for case in range(cases):
                            idx = pid * cases + case
                            pos = (idx * STAGES + stage) * STATE.size
                            hw = raw[pos:pos + STATE.size]
                            try:
                                got = fns.run(function, seeds[idx][8:], length)
                                diff = [i for i in range(STATE.size) if hw[i] != got[i]]
                                detail = ({"offset": diff[0], "model_byte": got[diff[0]],
                                           "hardware_byte": hw[diff[0]]} if diff else None)
                            except (ValueError, RuntimeError) as error:
                                detail = {"error": str(error)}
                            result["checkpoints"] += 1
                            if detail is not None:
                                result["mismatches"] += 1
                                result["first_by_program"].setdefault(pid, {
                                    "case": case, "after_instructions": length, **detail})
                finally:
                    for fn in functions:
                        fns.free(fn)
            if (pid + 1) % 8 == 0:
                print(f"{pid + 1}/{COUNT} programs replayed", file=sys.stderr, flush=True)
    finally:
        fns.api.close()
    if file_hash(args.library) != lib_hash:
        raise ValueError("model library changed during replay")
    report = {"programs": COUNT, "words_per_program": STAGES * WIDTH,
              "distinct_words": len({w for program in code for w in program}), "cases_per_program": cases,
              "source": doc["source"], "oracle_sha256": file_hash(args.observations),
              "library_sha256": lib_hash, "hardware_sha256": doc["hardware_sha256"],
              "input_sha256": doc["input_sha256"], "results": stats}
    print(json.dumps(report, indent=2))
    return int(any(s["mismatches"] for s in stats.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="cmd", required=True)
    cap = cmds.add_parser("capture")
    cap.add_argument("--native", type=Path, required=True)
    cap.add_argument("--cases", type=int, default=8)
    cap.add_argument("--output", type=Path, required=True)
    model = cmds.add_parser("replay")
    model.add_argument("--observations", type=Path, required=True)
    model.add_argument("--library", type=Path, required=True)
    args = parser.parse_args()
    if args.cmd == "replay":
        return replay(args)
    if not 1 <= args.cases <= 64:
        parser.error("use 1–64 initial states per program")
    capture(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
