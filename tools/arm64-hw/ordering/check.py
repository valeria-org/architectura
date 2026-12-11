"""Capture Darwin store-buffering outcomes or check a saved run and its A64 words."""

import argparse
import ctypes as c
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import time


ROOT = Path(__file__).resolve().parent
REPEATS = 4
ROUNDS = 65536

# Public recorded fragment fields, independently specified for each tested encoding.
WORDS = {
    0xF9000002: ("str x2, [x0]", "Store", {"ordering": "Unordered", "data_width_bits": 64}),
    0xF9400020: ("ldr x0, [x1]", "Load", {"ordering": "Unordered", "data_width_bits": 64}),
    0xC89FFC02: ("stlr x2, [x0]", "Store", {"ordering": "Release", "data_width_bits": 64}),
    0xC8DFFC20: ("ldar x0, [x1]", "Load", {"ordering": "Acquire", "data_width_bits": 64}),
    0xF8BFC020: ("ldapr x0, [x1]", "Load", {"ordering": "AcquirePerLocation", "data_width_bits": 64}),
    0xD5033BBF: ("dmb ish", "Fence", {
        "kind": "Memory", "ordering": "AcquireRelease", "scope": "System",
        "domain": "FullSystem", "access": "ReadsAndWrites", "completion": "OrderingOnly",
    }),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def capture(worker):
    start_utc = datetime.now(timezone.utc).isoformat()
    start = time.monotonic()
    raw = subprocess.check_output([str(worker.resolve())], timeout=240)
    elapsed = time.monotonic() - start
    return {
        "start_utc": start_utc,
        "duration_seconds": elapsed,
        "chip": subprocess.check_output(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"]).decode().strip(),
        "macos_build": subprocess.check_output(["/usr/bin/sw_vers", "-buildVersion"]).decode().strip(),
        "exe_sha256": hashlib.sha256(worker.read_bytes()).hexdigest(),
        "repetitions": [json.loads(line) for line in raw.splitlines()],
    }


def verify_sequences(worker, observation):
    data = worker.read_bytes()
    require(hashlib.sha256(data).hexdigest() == observation["exe_sha256"], "worker SHA-256 differs")
    forms = {}
    for line in (ROOT / "forms.def").read_text().splitlines():
        if not line.startswith(("PAIR(", "FENCED(")):
            continue
        name, *encodings = line.split("(", 1)[1].rstrip(")").split(",")
        words = [int(x, 16) for x in encodings]
        # Match the entire standalone function including MOV x2,#1 and RET.
        body = [0xD2800022, *words, 0xD65F03C0]
        packed = struct.pack(f"<{len(body)}I", *body)
        require(data.count(packed) == 1, f"{name}: literal machine-code body missing or ambiguous")
        require(name not in forms and all(w in WORDS for w in words), f"unexpected form {line}")
        forms[name] = words
    require(len(forms) == 7, "expected seven litmus sequences")
    return forms


def verify_histograms(observation, forms):
    totals = {name: [0] * 4 for name in forms}
    pending = {(name, repeat) for name in forms for repeat in range(REPEATS)}
    for row in observation["repetitions"]:
        name, repeat = row["sequence"], row["repeat"]
        require((name, repeat) in pending, f"unexpected or duplicate repetition {name}/{repeat}")
        pending.remove((name, repeat))
        counts = row["outcomes"]
        require(len(counts) == 4 and all(type(n) is int and n >= 0 for n in counts),
                f"invalid histogram {name}/{repeat}")
        require(row["invalid"] == 0 and sum(counts) == row["rounds"] == ROUNDS,
                f"invalid or missing native observations {name}/{repeat}")
        totals[name] = [x + y for x, y in zip(totals[name], counts)]
    require(not pending, "missing repetitions")
    return totals


def check_status(status, call):
    require(status == 0, f"{call} returned {status}")


def verify_annotations(library):
    lib = c.CDLL(str(library.resolve()))
    ptr = c.c_void_p
    lib.archsem_lifter_new.argtypes = [c.c_uint32, c.c_uint32, c.POINTER(ptr), ptr]
    lib.archsem_lift_instruction.argtypes = [ptr, c.c_char_p, c.c_size_t, c.c_uint64, c.POINTER(ptr), ptr]
    lib.archsem_fragment_json.argtypes = [ptr, c.POINTER(c.c_char_p), ptr]
    for free in (lib.archsem_fragment_free, lib.archsem_lifter_free):
        free.argtypes = [ptr]
        free.restype = None

    annotations = {}
    for flags, mode in enumerate(("plain", "optimized")):
        lifter = ptr()
        # ARCHSEM_ARCH_AARCH64 = 3; ARCHSEM_LIFTER_OPTIMIZE = 1.
        check_status(lib.archsem_lifter_new(3, flags, c.byref(lifter), None), "archsem_lifter_new")
        try:
            requests = {}
            for word, (asm, kind, expected) in WORDS.items():
                fragment = ptr()
                encoded = struct.pack("<I", word)
                check_status(lib.archsem_lift_instruction(lifter, encoded, 4, 0x1000, c.byref(fragment), None),
                             "archsem_lift_instruction")
                try:
                    buf = c.c_char_p()
                    check_status(lib.archsem_fragment_json(fragment, c.byref(buf), None), "archsem_fragment_json")
                    actions = [event["kind"].get("Action", {}) for event in json.loads(buf.value)["events"]]
                    memory = [(k, action[k]["request"]) for action in actions for k in ("Store", "Load", "Fence")
                              if k in action]
                    require(len(memory) == 1 and memory[0][0] == kind, f"{mode}: wrong event for {asm}")
                    request = memory[0][1]
                    require(all(request.get(k) == v for k, v in expected.items()),
                            f"{mode}: wrong descriptor for {asm}: {request}")
                    requests[f"{word:08x}"] = {"asm": asm, "kind": kind, "request": request}
                finally:
                    lib.archsem_fragment_free(fragment)
            annotations[mode] = requests
        finally:
            lib.archsem_lifter_free(lifter)
    return annotations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_subparsers(dest="action", required=True)
    run = mode.add_parser("capture")
    run.add_argument("worker", type=Path)
    run.add_argument("observations", type=Path)
    check = mode.add_parser("verify")
    check.add_argument("worker", type=Path)
    check.add_argument("observations", type=Path)
    check.add_argument("library", type=Path)
    check.add_argument("report", type=Path)
    args = parser.parse_args()
    if args.action == "capture":
        observation = capture(args.worker)
        verify_histograms(observation, verify_sequences(args.worker, observation))
        args.observations.write_text(json.dumps(observation, indent=2) + "\n")
        return
    observation = json.loads(args.observations.read_bytes())
    forms = verify_sequences(args.worker, observation)
    totals = verify_histograms(observation, forms)
    report = {
        "forms": {name: [f"{w:08x}" for w in words] for name, words in forms.items()},
        "outcome_order": ["00", "01", "10", "11"],
        "totals": totals,
        "annotations": verify_annotations(args.library),
        "capi_sha256": hashlib.sha256(args.library.read_bytes()).hexdigest(),
        "observations_sha256": hashlib.sha256(args.observations.read_bytes()).hexdigest(),
        "worker_sha256": observation["exe_sha256"],
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
