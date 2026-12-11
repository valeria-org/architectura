#!/usr/bin/env python3
"""Time-boxed differential campaign. report.json is also the resume checkpoint."""
import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import contextlib
import hashlib
import json
import math
import os
import platform
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

UINT64_LIMIT = 1 << 64
AMX_GENERATION = "ARM64_HW_AMX_GENERATION"


def amx_generation(value):
    """Missing generation in historical artifacts and raw worker invocations means M2."""
    if value is None:
        return "2"
    if value not in ("1", "2", "3", "4", "5"):
        raise ValueError(f"{AMX_GENERATION} must be a generation from 1 through 5")
    return value


def normalized_identity(identity):
    controls = identity["profile_environment"]
    return {**identity, "profile_environment": {
        **controls, AMX_GENERATION: amx_generation(controls.get(AMX_GENERATION))}}


def macos_amx_generation(output):
    if AMX_GENERATION in os.environ:
        return amx_generation(os.environ[AMX_GENERATION])
    # Resume with the effective generation that produced the saved observations.
    for path in (output / "os-scheduled" / "report.json", output / "fcsel-seed-0.json"):
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))["identity"]["profile_environment"]
            return amx_generation(saved.get(AMX_GENERATION))
    result = invoke(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], 2)
    match = re.match(r"^Apple M([1-5])(?:\s|$)", result.stdout.strip())
    if result.returncode == 0 and match:
        return match.group(1)
    raise ValueError(f"unrecognized Apple CPU brand {result.stdout.strip()!r}; set {AMX_GENERATION} explicitly")


@contextlib.contextmanager
def amx_profile(generation):
    previous = os.environ.get(AMX_GENERATION)
    os.environ[AMX_GENERATION] = amx_generation(generation)
    try:
        yield
    finally:
        if previous is None:
            del os.environ[AMX_GENERATION]
        else:
            os.environ[AMX_GENERATION] = previous


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return number


@contextlib.contextmanager
def exclusive_run(directory):
    # Kernel-owned lock is released even after SIGKILL. Keep the inode in place.
    with (directory / "campaign.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError(f"cannot lock {directory} ({exc})") from exc
        yield


def save(path, state):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(state, file, indent=2, allow_nan=False)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)
    if os.name == "posix":
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


def signature(worker):
    digest = hashlib.sha256()
    with worker.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    identity = {
        "worker_sha256": digest.hexdigest(),
        "system": platform.system(),
        "kernel": platform.release(),
        "architecture": platform.machine(),
        "host": platform.node(),
        "profile_environment": {key: os.getenv(key) for key in ("ARM64_HW_PRSV", "ARM64_HW_APFLG")},
    }
    if os.getenv("ARM64_HW_FP_PROFILE") is not None:
        identity["profile_environment"]["ARM64_HW_FP_PROFILE"] = os.environ["ARM64_HW_FP_PROFILE"]
    if identity["system"] == "Linux":
        identity["allowed_cpus"] = sorted(os.sched_getaffinity(0))
        tree = Path("/sys/firmware/devicetree/base")
        for key in ("model", "compatible"):
            try:
                data = (tree / key).read_bytes().rstrip(b"\0")
            except OSError:
                continue
            identity[key] = data.decode("utf-8", errors="replace").split("\0")
    elif identity["system"] == "Darwin":
        for key in ("hw.model", "machdep.cpu.brand_string"):
            try:
                result = invoke(["/usr/sbin/sysctl", "-n", key], 2)
            except (OSError, subprocess.SubprocessError):
                continue
            if result.returncode == 0:
                identity[key] = result.stdout.strip()
    identity["profile_environment"][AMX_GENERATION] = amx_generation(os.environ.get(AMX_GENERATION))
    return identity


def invoke(command, timeout):
    if sys.platform.startswith("linux"):
        # Set the child's limits without running Python after fork in a threaded parent.
        command = ["/bin/sh", "-c", 'ulimit -c 0 && exec "$@"', "arm64-hw", *command]
    return subprocess.run(command, capture_output=True, timeout=timeout,
                          encoding="utf-8", errors="replace", check=False)


def list_forms(command, timeout):
    result = invoke([*command, "list"], timeout)
    if result.returncode:
        raise ValueError(f"worker list failed ({result.returncode}): {result.stderr[-2048:]}")
    forms = result.stdout.splitlines()
    if not forms or any(not name or name.strip() != name for name in forms):
        raise ValueError("invalid or empty worker instruction list")
    if len(set(forms)) != len(forms):
        raise ValueError("duplicate names in worker instruction list")
    return forms


def run_batch(command, name, seed, count, timeout, probe):
    process = invoke([*command, "run", name, str(seed), str(count)], timeout)
    if probe and process.returncode == -signal.SIGILL:
        return {"status": "unsupported", "tested": 0, "reason": "SIGILL on first probe"}
    if process.returncode:
        return {"status": "error", "tested": 0, "returncode": process.returncode,
                "stderr": process.stderr[-2048:], "stdout": process.stdout[-2048:]}
    try:
        result = json.loads(process.stdout)
        status = result["status"]
        tested = result["tested"]
        if type(tested) is not int or not 0 <= tested <= count:
            raise ValueError("invalid tested count")
        if status == "pass" and tested != count:
            raise ValueError("worker passed a partial batch")
        if status == "unsupported" and (not probe or tested):
            raise ValueError("unsupported after a successful probe")
        if status == "mismatch":
            if tested >= count:
                raise ValueError("mismatch outside batch")
            if "seed" in result and (type(result["seed"]) is not int or result["seed"] != seed + tested):
                raise ValueError("mismatch seed disagrees with tested count")
        if status not in ("pass", "unsupported", "mismatch", "error"):
            raise ValueError("unknown worker status")
        return result
    except (ValueError, KeyError, TypeError) as exc:
        return {"status": "error", "tested": 0, "reason": f"invalid worker result: {exc}",
                "stdout": process.stdout[-2048:], "stderr": process.stderr[-2048:]}


def outcome(state):
    entries = state["forms"].values()
    if any(entry["status"] in ("error", "mismatch") for entry in entries):
        return "failed", 1
    floor = state["config"]["cases_per_form"] or state["config"]["min_cases"]
    if any(entry["status"] != "pass" or entry["tested"] < floor for entry in entries):
        return "incomplete", 2
    return "passed", 0


def timed_batch(command, name, seed, count, probe, timeout, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return None
    if count == 0:
        return {"status": "error", "tested": 0, "reason": "u64 seed range exhausted"}
    try:
        return run_batch(command, name, seed, count, min(timeout, remaining), probe=probe)
    except subprocess.TimeoutExpired:
        if remaining <= timeout:
            return None  # The campaign deadline interrupted an uncommitted batch.
        return {"status": "error", "tested": 0, "reason": "worker timeout"}


def schedule(command, path, state, timeout, jobs=1, batch_size=None):
    config = state["config"]
    remaining = max(0, state["expires_at_unix"] - time.time())
    deadline = time.monotonic() + min(config["hours"] * 3600, remaining)
    target = config["cases_per_form"]
    names = list(state["forms"])
    start = state["next_form"]
    ready = deque()
    for offset in range(len(names)):
        index = (start + offset) % len(names)
        entry = state["forms"][names[index]]
        if entry["status"] in ("pending", "pass") and (not target or entry["tested"] < target):
            ready.append(index)
    if batch_size is None:
        batch_size = state.get("execution", {}).get("batch_size", config["batch_size"])
    state["execution"] = {"jobs": jobs, "batch_size": batch_size}
    state["status"] = "running"
    pending = {}
    deadline_reached = False
    next_save = time.monotonic()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        while ready or pending:
            while ready and len(pending) < jobs and not deadline_reached and time.monotonic() < deadline:
                index = ready.popleft()
                name = names[index]
                entry = state["forms"][name]
                seed = config["seed"] + entry["tested"]
                probe = entry["status"] == "pending"
                count = min(1 if probe else batch_size, UINT64_LIMIT - seed)
                if target:
                    count = min(count, target - entry["tested"])
                future = pool.submit(timed_batch, command, name, seed, count, probe, timeout, deadline)
                pending[future] = (index, seed, count, probe)
                state["next_form"] = (index + 1) % len(names)
            if not pending:
                break
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            flush = jobs == 1 or time.monotonic() >= next_save
            for future in done:
                index, seed, count, probe = pending.pop(future)
                result = future.result()
                if result is None:
                    deadline_reached = True
                    continue
                name = names[index]
                entry = state["forms"][name]
                entry["tested"] += result["tested"]
                entry["status"] = result["status"]
                if result["status"] != "pass":
                    entry["batch"] = {"seed": seed, "count": count, "probe": probe}
                    entry["result"] = result
                    print(f"{name}: {result['status']} (seed {seed})", file=sys.stderr, flush=True)
                    flush = True
                elif not target or entry["tested"] < target:
                    # Dispatch this form again only after accounting for its completed batch.
                    ready.append(index)
            if flush:
                state["updated_at_unix"] = time.time()
                save(path, state)
                next_save = time.monotonic() + 2.0
    reason = "deadline" if ready or deadline_reached else "no remaining batches"
    state["status"], code = outcome(state)
    state["stop_reason"] = reason
    state["updated_at_unix"] = time.time()
    entries = state["forms"].values()
    counts = sum(entry["tested"] for entry in entries)
    state["summary"] = {
        "catalog_forms": len(names), "passing_comparisons": counts,
        "forms_by_status": dict(Counter(entry["status"] for entry in entries)),
        "forms_meeting_target": sum(entry["status"] == "pass" and
                                    entry["tested"] >= (target or config["min_cases"])
                                    for entry in entries),
    }
    save(path, state)
    print(f"{state['status']}: {counts} passing cases, "
          f"{state['summary']['forms_meeting_target']}/{len(names)} forms met target. {path}")
    return code


def replay(command, state, name, timeout):
    entry = state["forms"].get(name, {})
    if "batch" not in entry:
        raise ValueError(f"no recorded failure or unsupported probe for {name!r}")
    batch = entry["batch"]
    if entry["status"] == "mismatch":
        seed, count = batch["seed"] + entry["result"]["tested"], 1
    else:
        seed, count = batch["seed"], batch["count"]
    result = run_batch(command, name, seed, count, timeout, batch["probe"])
    print(json.dumps({"form": name, "seed": seed, "count": count, "result": result}))
    return {"pass": 0, "unsupported": 2}.get(result["status"], 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True, help="compiled native differential worker")
    parser.add_argument("--output", type=Path, required=True, help="campaign directory (reuse to resume)")
    parser.add_argument("--hours", type=positive_float, default=22, help="wall-clock budget from first launch")
    parser.add_argument("--seed", type=int, default=0, help="first unsigned 64-bit case seed")
    parser.add_argument("--forms-file", type=Path,
                        help="run these catalog forms in order (one name per line)")
    parser.add_argument("--jobs", type=positive_int, default=1, help="maximum concurrent native worker processes")
    parser.add_argument("--batch-size", type=positive_int,
                        help="cases per batch (default 256 for a new run, or the last saved size on resume)")
    parser.add_argument("--min-cases", type=positive_int, default=256,
                        help="minimum passes per form at deadline for a successful campaign")
    parser.add_argument("--cases-per-form", type=positive_int,
                        help="stop early at this exact target per form (overrides --min-cases)")
    parser.add_argument("--timeout", type=positive_float, default=90, help="worker timeout in seconds")
    parser.add_argument("--replay", metavar="FORM", help="replay a stored failure using the supplied worker")
    args = parser.parse_args()
    if not 0 <= args.seed < UINT64_LIMIT:
        parser.error("--seed must fit in an unsigned 64-bit integer")
    if args.seed + (args.cases_per_form or args.min_cases) > UINT64_LIMIT:
        parser.error("case seed range overflows u64")
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "report.json"
    command = [str(args.worker.resolve(strict=True))]
    with exclusive_run(args.output):
        state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        if args.replay:
            if state is None:
                raise ValueError("no report to replay")
            saved = normalized_identity(state["identity"])
            with amx_profile(os.getenv(AMX_GENERATION, saved["profile_environment"][AMX_GENERATION])):
                identity = signature(args.worker)
                different = sorted(key for key in saved.keys() | identity.keys()
                                   if saved.get(key) != identity.get(key))
                if different:
                    print("Replay differs from the original run in " + ", ".join(different), file=sys.stderr)
                return replay(command, state, args.replay, args.timeout)
        identity = signature(args.worker)
        started = time.time()
        config = {key: getattr(args, key) for key in ("seed", "hours", "min_cases", "cases_per_form")}
        if args.forms_file:
            selected = args.forms_file.read_text(encoding="utf-8").splitlines()
            if not selected or len(selected) != len(set(selected)):
                parser.error("--forms-file must contain a nonempty list of unique names")
            config["selected_forms"] = selected
        if state is not None:
            saved = {key: value for key, value in state["config"].items() if key != "batch_size"}
            if state.get("version") != 1 or normalized_identity(state["identity"]) != identity or saved != config:
                raise ValueError("worker, host, or campaign settings changed; use a fresh output directory")
        else:
            config["batch_size"] = args.batch_size or 256
            forms = list_forms(command, min(args.timeout, args.hours * 3600))
            if args.forms_file:
                unknown = set(selected) - set(forms)
                if unknown:
                    parser.error("unknown form in --forms-file: " + sorted(unknown)[0])
                forms = selected
            state = {"version": 1, "identity": identity, "config": config, "started_at_unix": started,
                     "expires_at_unix": started + args.hours * 3600, "next_form": 0, "status": "running",
                     "forms": {name: {"status": "pending", "tested": 0} for name in forms}}
            save(path, state)
        return schedule(command, path, state, args.timeout, jobs=args.jobs, batch_size=args.batch_size)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("Interrupted. Rerun the same command to resume.", file=sys.stderr)
        sys.exit(130)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"campaign error: {error}", file=sys.stderr)
        sys.exit(1)
