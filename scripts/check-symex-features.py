"""Check each consumer in a separate Cargo resolution to avoid feature unification."""

import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def resolve(*args):
    # The lockfile includes optional packages even when no build edge uses them.
    command = ["cargo", "tree", "--locked", "--color", "never", "--edges", "normal,build"]
    # Put Cargo's optional duplicate marker after the second tab.
    command.extend(["--prefix", "none", "--format", "{p}\t{f}\t", *args])
    tree = subprocess.check_output(command, cwd=ROOT, text=True)
    packages = {}
    bitwright = set()
    for line in tree.splitlines():
        if not line:
            continue
        package, features, _ = line.split("\t", 2)
        name = package.split()[0]
        packages.setdefault(name, set()).update(filter(None, features.split(",")))
        if name == "bitwright":
            bitwright.add((package, features))
    return tree, packages, bitwright


def check_bitwright(packages, versions, *, proofs):
    expected = {"eqsat", "mba"} | ({"prove"} if proofs else set())
    if (
        len(versions) != 1
        or {package for package, _ in versions} != {"bitwright v0.34.0"}
        or packages.get("bitwright") != expected
    ):
        raise SystemExit(f"Unexpected Bitwright resolution for {expected}: {versions}")


def check_experiment():
    manifest = ("--manifest-path", "experiments/foreign-ir/Cargo.toml")
    control, direct, baseline = resolve(*manifest, "--no-default-features")
    shared, interop, actual = resolve(*manifest)
    if "architectura" in direct or len(baseline) != 1 or actual != baseline:
        raise SystemExit(f"Unmatched Bitwright control and shared builds\n{control}\n{shared}")
    if interop.get("architectura") != {"ir", "simplify", "symex", "symex-interop"}:
        raise SystemExit(f"Unexpected foreign IR features\n{shared}")
    for feature in ("emitter", "live-llvm", "typed-pcode"):
        tree, packages, engine = resolve(*manifest, "--no-default-features", "--features", feature)
        flags = packages.get("architectura", set())
        if engine != baseline or "symex-interop" not in flags or (
            ("llvm-sys" in packages) != (feature == "live-llvm")
            or ("pcode" in flags) != (feature == "typed-pcode")
        ):
            raise SystemExit(f"Unexpected dependencies for {feature}\n{tree}")
    check_bitwright(interop, actual, proofs=True)
    for proofs in (False, True):
        flags = ["--features", "batch"] if proofs else []
        _, packages, versions = resolve("--manifest-path", "experiments/bitwright/Cargo.toml", *flags)
        check_bitwright(packages, versions, proofs=proofs)
        if proofs and versions != baseline:
            raise SystemExit(f"Batch and foreign IR use different versions: {versions} {baseline}")
    print("OK foreign IR and isolated batch feature controls")


def check_pcode():
    for args in (
        ("-p", "architectura", "--no-default-features", "--features", "pcode"),
        ("--manifest-path", "experiments/ghidra/Cargo.toml"),
    ):
        tree, packages, engine = resolve(*args)
        if "pcode" not in packages.get("architectura", set()) or engine or "llvm-sys" in packages:
            raise SystemExit(f"Expected standalone raw P-Code export for {args}\n{tree}")
        print(f"OK raw P-Code without Bitwright or LLVM: {' '.join(args)}")


def check(enabled, *args):
    tree, packages, versions = resolve(*args)
    if enabled:
        check_bitwright(packages, versions, proofs=False)
    flags = packages.get("architectura", set())
    if (
        "architectura" not in packages
        or ("symex" in flags) != enabled
        or ("bitwright" in packages) != enabled
    ):
        raise SystemExit(f"Expected symex and Bitwright enabled={enabled} for {args}\n{tree}")
    if "archsem-capi" in packages and (
        ("symex" in packages["archsem-capi"]) != enabled or "default" in flags
    ):
        raise SystemExit(f"C API must select Architectura features explicitly for {args}\n{tree}")
    if ("symex-interop" in flags) != ("symex-interop" in args):
        raise SystemExit(f"Unexpected interop activation for {args}\n{tree}")
    if "llvm" in args and "llvm-sys" not in packages:
        raise SystemExit(f"LLVM adapter missing from {args}\n{tree}")
    print(f"OK symex={enabled}: {' '.join(args) or 'default members'}")


if __name__ == "__main__":
    check_experiment()
    check_pcode()
    check(False)
    check(False, "-p", "architectura")
    check(False, "-p", "architectura", "--no-default-features")
    check(False, "-p", "architectura", "--features", "arm64,x86")
    check(False, "-p", "architectura", "--features", "llvm")
    check(False, "-p", "architectura", "--no-default-features", "--features", "llvm")
    for feature in ("symex", "symex-interop", "transform-check", "full"):
        check(True, "-p", "architectura", "--no-default-features", "--features", feature)
    check(False, "-p", "archsem-capi", "--no-default-features")
    check(True, "-p", "archsem-capi", "--no-default-features", "--features", "symex")
    check(True, "-p", "archsem-capi")
    for tool in ("archsem-export", "archsem-examples", "archsem-benchmarks"):
        check(True, "-p", tool)
    check(False, "--manifest-path", "fuzz/Cargo.toml")
    check(True, "--manifest-path", "fuzz/Cargo.toml", "--features", "transform-check")
