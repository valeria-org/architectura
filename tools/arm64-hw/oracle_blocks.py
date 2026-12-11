#!/usr/bin/env python3
"""Capture native ARM64 observations as block digests, then replay them off-target."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import struct
import subprocess
import sys
import tempfile


FORMAT = "arm64-hw-block-oracle-v1"
RECORD = struct.Struct("<I18Q")
PREFIX = struct.calcsize("<I13Q")
AMX_GENERATION = "ARM64_HW_AMX_GENERATION"
CONTROLS = ("ARM64_HW_FP_PROFILE", "ARM64_HW_PRSV", "ARM64_HW_APFLG", AMX_GENERATION)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def environment(profile, generation="2"):
    if generation not in ("1", "2", "3", "4", "5"):
        raise ValueError(f"{AMX_GENERATION} must be a generation from 1 through 5")
    env = os.environ.copy()
    for key in CONTROLS:
        env.pop(key, None)
    if profile == "m5-pro":
        env["ARM64_HW_FP_PROFILE"] = profile
    elif profile != "default":
        raise ValueError(f"unknown profile {profile}")
    env[AMX_GENERATION] = generation
    return env


def provenance(worker):
    data = {"worker_sha256": file_hash(worker), "worker_bytes": worker.stat().st_size,
            "system": platform.system(), "machine": platform.machine(), "started_utc": utc()}
    if platform.system() == "Darwin":
        for key, command in (("cpu", ["sysctl", "-n", "machdep.cpu.brand_string"]),
                             ("macos", ["sw_vers", "-productVersion"]),
                             ("macos_build", ["sw_vers", "-buildVersion"])):
            data[key] = subprocess.check_output(command, text=True).strip()
    return data


def write_document(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(document, separators=(",", ":"), allow_nan=False).encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        temp.write_bytes(gzip.compress(raw, compresslevel=6, mtime=0))
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def check_limits(first, block_size, blocks, jobs):
    if not (1 <= block_size <= 4096 and 1 <= blocks <= 16 and block_size * blocks <= 16384):
        raise ValueError("use 1–16 blocks of 1–4096 seeds, at most 16384 seeds per form")
    if not (0 <= first <= 2**64 - block_size * blocks and 1 <= jobs <= 64):
        raise ValueError("invalid u64 range or job count")


def names_from(catalog):
    names = catalog.decode("ascii").splitlines()
    if not names or len(set(names)) != len(names) or any(
        re.fullmatch(r"[a-zA-Z0-9_]+", name) is None for name in names
    ):
        raise ValueError("catalog requires one unique form name per line")
    return names


def observe(worker, command, name, first, block_size, blocks, env):
    count = block_size * blocks
    result = subprocess.run([worker, command, name, str(first), str(count)], env=env,
                            capture_output=True, timeout=300)
    if result.returncode or len(result.stdout) != count * RECORD.size:
        detail = result.stderr.decode(errors="replace")[-512:]
        raise ValueError(f"{name}: {command} exited {result.returncode}, "
                         f"{len(result.stdout)} bytes, expected {count * RECORD.size}: {detail}")
    buf = memoryview(result.stdout)
    word = struct.unpack_from("<I", buf)[0]
    digests = []
    for block in range(blocks):
        inputs, outputs = hashlib.sha256(), hashlib.sha256()
        for index in range(block * block_size, (block + 1) * block_size):
            pos = index * RECORD.size
            actual_word, seed = struct.unpack_from("<IQ", buf, pos)
            if actual_word != word or seed != first + index:
                raise ValueError(f"{name}: record {index} contains unexpected word or seed")
            inputs.update(buf[pos:pos + PREFIX])
            outputs.update(buf[pos + PREFIX:pos + RECORD.size])
        digests.append([inputs.hexdigest(), outputs.hexdigest()])
    witness = base64.b64encode(buf[:RECORD.size]).decode("ascii")
    return {"name": name, "word": f"{word:08x}", "blocks": digests, "witness": witness}


def completed(pool, operation, entries):
    for index, result in enumerate(pool.map(operation, entries), 1):
        if index % 128 == 0 or index == len(entries):
            print(f"{index}/{len(entries)} forms", file=sys.stderr, flush=True)
        yield result


def capture(args):
    catalog = args.forms.read_bytes()
    names = names_from(catalog)
    check_limits(args.first, args.block_size, args.blocks, args.jobs)
    worker = args.worker.resolve(strict=True)
    source = provenance(worker)
    env = environment(args.profile, args.amx_generation or os.getenv(AMX_GENERATION, "2"))

    def run(name):
        return observe(worker, "capture", name, args.first, args.block_size, args.blocks, env)

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        records = list(completed(pool, run, names))
    if file_hash(worker) != source["worker_sha256"]:
        raise ValueError("hardware worker changed during capture")
    write_document(args.output, {"format": FORMAT, "source": source, "finished_utc": utc(),
                   "catalog_file": args.forms.name, "catalog_sha256": sha(catalog),
                   "profile": args.profile, "environment": {k: env.get(k) for k in CONTROLS},
                   "schema": "<I18Q: word, seed, 12 inputs, 5 observed outputs",
                   "digests": "SHA-256 of concatenated record [0:108], [108:148] respectively",
                   "first": args.first, "block_size": args.block_size, "block_count": args.blocks,
                   "forms": records})


def load_oracle(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        data = json.load(stream)
    if data["format"] != FORMAT:
        raise ValueError(f"{path}: unsupported oracle format")
    check_limits(data["first"], data["block_size"], data["block_count"], 1)
    # V1 oracles predating AMX generation profiles used the M2 model.
    saved = {AMX_GENERATION: "2", **data["environment"]}
    env = environment(data["profile"], saved[AMX_GENERATION])
    if saved != {key: env.get(key) for key in CONTROLS}:
        raise ValueError("oracle uses an unsupported combination of profile controls")
    names = [entry["name"] for entry in data["forms"]]
    names_from(("\n".join(names) + "\n").encode("ascii"))
    for entry in data["forms"]:
        blocks = entry["blocks"]
        if len(blocks) != data["block_count"] or any(
            len(pair) != 2 or any(re.fullmatch(r"[a-f0-9]{64}", digest) is None for digest in pair)
            for pair in blocks
        ):
            raise ValueError(f"{entry['name']}: malformed block digest")
        witness = base64.b64decode(entry["witness"], validate=True)
        if len(witness) != RECORD.size or struct.unpack_from("<IQ", witness) != (
            int(entry["word"], 16), data["first"]
        ):
            raise ValueError(f"{entry['name']}: malformed witness record")
    return data


def replay(args):
    data = load_oracle(args.oracle)
    first, size, blocks = data["first"], data["block_size"], data["block_count"]
    check_limits(first, size, blocks, args.jobs)
    worker = args.worker.resolve(strict=True)
    source = provenance(worker)
    env = environment(data["profile"], data["environment"].get(AMX_GENERATION, "2"))
    report = {"format": "arm64-hw-block-replay-v1", "oracle_sha256": file_hash(args.oracle),
              "catalog_sha256": data["catalog_sha256"], "hardware": data["source"],
              "model": source, "profile": data["profile"], "environment": {k: env.get(k) for k in CONTROLS},
              "first": first, "block_size": size,
              "block_count_per_form": blocks, "forms": len(data["forms"]),
              "matched_blocks": 0, "input_drift_blocks": 0, "output_mismatch_blocks": 0,
              "unavailable_blocks": 0, "witnesses_matched": 0, "differences": []}

    def run(entry):
        name = entry["name"]
        try:
            model = observe(worker, "capture-model", name, first, size, blocks, env)
        except (ValueError, OSError, subprocess.SubprocessError) as error:
            return entry, None, str(error)[:640]
        return entry, model, None

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for entry, model, error in completed(pool, run, data["forms"]):
            if error is not None:
                report["unavailable_blocks"] += blocks
                report["differences"].append({"name": entry["name"], "word": entry["word"],
                                              "first": first, "count": size * blocks, "error": error})
                continue
            differences = []
            for i, (actual, predicted) in enumerate(zip(entry["blocks"], model["blocks"])):
                if actual == predicted and entry["word"] == model["word"]:
                    report["matched_blocks"] += 1
                    continue
                if actual[0] != predicted[0] or entry["word"] != model["word"]:
                    report["input_drift_blocks"] += 1
                else:
                    report["output_mismatch_blocks"] += 1
                differences.append({"first": first + i * size, "count": size,
                                    "input_match": actual[0] == predicted[0],
                                    "output_match": actual[1] == predicted[1],
                                    "model_input_sha256": predicted[0],
                                    "model_output_sha256": predicted[1]})
            evidence = {"name": entry["name"], "word": entry["word"], "model_word": model["word"],
                        "blocks": differences}
            if entry["witness"] == model["witness"]:
                report["witnesses_matched"] += 1
            else:
                evidence.update({"hardware_witness": entry["witness"], "model_witness": model["witness"]})
            if differences or "model_witness" in evidence:
                report["differences"].append(evidence)
    if file_hash(worker) != source["worker_sha256"]:
        raise ValueError("model worker changed during replay")
    report["status"] = "passed" if not report["differences"] else "failed"
    report["matched_seeds"] = report["matched_blocks"] * size
    report["finished_utc"] = utc()
    write_document(args.output, report)
    print(f"{report['status']}: {report['matched_blocks']}/{blocks * len(data['forms'])} blocks, "
          f"{report['matched_seeds']} seeds matched", file=sys.stderr)
    return int(bool(report["differences"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    native = commands.add_parser("capture")
    native.add_argument("--forms", type=Path, required=True)
    native.add_argument("--profile", choices=["default", "m5-pro"], required=True)
    native.add_argument("--amx-generation", choices=("1", "2", "3", "4", "5"),
                        help=f"AMX model used for replay (default: {AMX_GENERATION} or 2)")
    native.add_argument("--first", type=lambda n: int(n, 0), required=True)
    native.add_argument("--block-size", type=int, default=1024)
    native.add_argument("--blocks", type=int, default=4)
    model = commands.add_parser("replay")
    model.add_argument("--oracle", type=Path, required=True)
    for subcommand in (native, model):
        subcommand.add_argument("--worker", type=Path, required=True)
        subcommand.add_argument("--output", type=Path, required=True)
        subcommand.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    inputs = [args.worker, args.forms if args.command == "capture" else args.oracle]
    if any(path.resolve() == args.output.resolve() for path in inputs):
        parser.error("output must be a separate file from every input")
    if args.command == "capture":
        capture(args)
        return 0
    return replay(args)


if __name__ == "__main__":
    sys.exit(main())
