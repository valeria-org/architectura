"""Package a linked Darwin worker and a pinned, relocatable CPython runtime."""
import argparse
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PREFIX = "arm64-hw-macos-arm64"
PYTHON_RELEASE = "https://github.com/astral-sh/python-build-standalone/releases/tag/20261210"
PYTHON_SHA256 = "8c4a13c2e1f8cd5baad0c25c9a0d8a68b916805d0aa1078a62861d32ec0058f1"


def sha256(path):
    with path.open("rb") as file:
        digest = hashlib.sha256()
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
        return digest.hexdigest()


def notices():
    yield ROOT / "LICENSE", "Architectura-MIT.txt"
    yield ROOT / "architectura/src/arm64/apple/LICENSE-MIT-amx", "AMX-MIT.txt"
    sysroot = subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip()
    yield Path(sysroot) / "share/doc/rust/COPYRIGHT-library.html", "Rust-library.html"
    target = "aarch64-apple-darwin"
    metadata = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--locked", "--format-version=1", "--filter-platform", target], cwd=ROOT))
    tree = subprocess.check_output(["cargo", "tree", "--locked", "--target", target,
                                    "-p", "arm64-hw", "-e", "normal", "--prefix", "none",
                                    "--no-dedupe"], text=True, cwd=ROOT).splitlines()
    for package in metadata["packages"]:
        name, version = package["name"], package["version"]
        if package["source"] and f"{name} v{version}" in tree:
            for path in sorted(Path(package["manifest_path"]).parent.glob("LICENSE*")):
                if path.is_file():
                    yield path, f"{name}-{version}/{path.name}"


def pack(archive, worker, runtime):
    def add(data, name, mode=0o644):
        member = tarfile.TarInfo(f"{PREFIX}/{name}")
        member.size, member.mode = len(data), mode
        archive.addfile(member, io.BytesIO(data))

    add(worker.read_bytes(), "arm64-hw", 0o755)
    for name in ("run.command", "start.py", "README.md", "day.py", "campaign.py",
                 "catalog.def", "memory.def", "integer-extra.def", "scalar-extra.def",
                 "vector-extra.def", "alias-extra.def", "memory-extra.def", "apple-extra.def"):
        directory = HERE / "macos" if name in ("run.command", "start.py", "README.md") else HERE
        add((directory / name).read_bytes().replace(b"\r\n", b"\n"), name,
            0o755 if name == "run.command" else 0o644)
    for path, name in notices():
        add(path.read_bytes(), "licenses/" + name)
    # Keep upstream Mach-O files, permissions and relative symlinks intact.
    with tarfile.open(runtime, "r:gz") as source:
        for member in source:
            renamed = copy.copy(member)
            renamed.name = f"{PREFIX}/{member.name}"
            archive.addfile(renamed, source.extractfile(member) if member.isfile() else None)
    add((f"Worker SHA-256: {sha256(worker)}\n"
         f"Python 3.13.18, standalone arm64 Darwin, install_only_stripped\n"
         f"{PYTHON_RELEASE}\nPython release archive SHA-256: {PYTHON_SHA256}\n").encode(),
        "BUILD.txt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--python-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if sha256(args.python_archive) != PYTHON_SHA256:
        parser.error("Python archive differs from the pinned upstream release digest")
    with args.worker.open("rb") as file:
        if file.read(8) != bytes.fromhex("cffaedfe0c000001"):
            parser.error("worker must be an arm64 Mach-O executable")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        path = Path(temp) / args.output.name
        with tarfile.open(path, "w:gz", compresslevel=5) as archive:
            pack(archive, args.worker, args.python_archive)
        os.replace(path, args.output)
    print(f"{sha256(args.output)}  {args.output.name}")


if __name__ == "__main__":
    main()
