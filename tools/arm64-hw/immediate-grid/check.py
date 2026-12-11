"""Prepare, compare, or replay the fixed A64 immediate encoding grid.

Run from the Architectura workspace root. All generated files go in --scratch.
"""
import argparse
import collections
import concurrent.futures
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import zipfile

from grid import forms, patterns, reference

HERE = Path(__file__).resolve().parent
REPO = Path.cwd()
STRIDE = 12  # little-endian X0, NZCV


def sha(data):
    return hashlib.sha256(data).hexdigest()


def catalog():
    rows = list(forms())
    assert len({f.word for f in rows}) == len(rows)
    for width, nlogical in [(32, 3648), (64, 7680)]:
        counts = collections.Counter(f.op for f in rows if not f.extra and f.width == width)
        assert counts == {"bfm": width**2, "ubfm": width**2, "sbfm": width**2, "extr": width,
                          "and": nlogical, "orr": nlogical, "eor": nlogical, "ands": nlogical}
        masks = {f.mask for f in rows if f.op == "and" and f.width == width}
        assert len(masks) == (1302 if width == 32 else 5334)
    return rows


def prepare(work, rows, states):
    work.mkdir(parents=True, exist_ok=True)
    (work / "words.inc").write_text("".join(f".inst 0x{f.word:08x}\nb Lcapture\n" for f in rows))
    with (work / "inputs.h").open("w") as out:
        out.write(f"#define WORDS {len(rows)}\nstatic const u64 patterns[][4] = {{\n")
        for state in states:
            out.write(" {" + ",".join(hex(x) + "ULL" for x in state) + "},\n")
        out.write("};\n")
    for name in ("dispatch.S", "native.c"):
        shutil.copyfile(HERE / name, work / name)


def model_binary(work):
    # Cargo's JSON metadata locates the correct feature build, also when the
    # workspace uses build.build-dir and the rlibs span multiple directories.
    command = ["cargo", "build", "-p", "arm64-hw", "--message-format=json"]
    artifacts = [json.loads(line) for line in subprocess.check_output(command, text=True).splitlines() if line.startswith("{")]
    files = [Path(p) for item in artifacts for p in item.get("filenames", [])]
    deps = sorted({str(f.parent) for f in files})
    lib, = [f for f in files if f.name.startswith("libarchitectura-") and f.suffix == ".rlib"]
    path = work / ("reference.exe" if os.name == "nt" else "reference")
    src = work / "local.rs"
    src.write_text("".join(f'#[path=r"{REPO / "tools/arm64-hw/src" / (name + ".rs")}"] mod {name};\n'
                           for name in ("model", "afpcr")) + (HERE / "reference.rs").read_text())
    args = ["--edition=2024", str(src), "-Cdebuginfo=0", "-o", str(path),
            "--extern", f"architectura={lib}", *[f"-Ldependency={d}" for d in deps]]
    if os.name == "nt":
        args.append("-Clink-arg=/DEBUG:NONE")
    rsp = work / "rustc.rsp"
    rsp.write_text("\n".join(args))
    subprocess.run(["rustc", "@" + str(rsp)], check=True)
    return path


def project_model(exe, rows, states, jobs):
    header = struct.pack("<I", len(states)) + b"".join(struct.pack("<4Q", *state) for state in states)
    chunk = (len(rows) + jobs - 1) // jobs
    env = os.environ.copy()
    for name in ("ARM64_HW_APFLG", "ARM64_HW_PRSV"):
        env.pop(name, None)

    def run(group):
        data = header + b"".join(struct.pack("<I", f.word) for f in group)
        proc = subprocess.run([str(exe)], input=data, capture_output=True, env=env, check=True)
        if proc.stderr.strip() != b"0 model errors":
            print(proc.stderr.decode(), file=sys.stderr)
        assert len(proc.stdout) == len(group) * len(states) * STRIDE
        return proc.stdout

    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        return b"".join(pool.map(run, (rows[i:i+chunk] for i in range(0, len(rows), chunk))))


def encode_outputs(raw, nstate):
    # Transpose fixed-size records by input and byte position. This losslessly
    # compresses repeated effective masks, W high halves and unchanged flags.
    stride = nstate * STRIDE
    return b"".join(raw[i::stride] for i in range(stride))


def decode_outputs(raw, nstate):
    stride = nstate * STRIDE
    result = bytearray(len(raw))
    nwords, mod = divmod(len(raw), stride)
    assert mod == 0
    for i in range(stride):
        result[i::stride] = raw[i*nwords:(i+1)*nwords]
    return bytes(result)


def compare(rows, states, actual, model):
    assert len(actual) == len(model) == len(rows) * len(states) * STRIDE
    report = {"words": len(rows), "patterns": len(states), "states": len(rows)*len(states),
              "whitelist_sha256": sha(b"".join(struct.pack("<I", f.word) for f in rows)),
              "native_sha256": sha(actual), "model_sha256": sha(model), "groups": {}, "witnesses": []}
    oracle = hashlib.sha256()
    for ix, form in enumerate(rows):
        key = f"{form.op}.{form.width}"
        group = report["groups"].setdefault(key, {"all_words":0, "core_words":0, "states":0,
            "native_vs_oracle":0, "model_vs_native":0, "model_errors":0})
        group["all_words"] += 1
        group["core_words"] += not form.extra
        for seed, state in enumerate(states):
            begin = (ix * len(states) + seed) * STRIDE
            hw = actual[begin:begin+STRIDE]
            prod = model[begin:begin+STRIDE]
            ref = reference(form, state)
            oracle.update(ref)
            group["states"] += 1
            group["native_vs_oracle"] += hw != ref
            group["model_vs_native"] += prod != hw
            group["model_errors"] += prod[-4:] == b"\1\0\0\0"
            if (hw != ref or prod != hw) and len(report["witnesses"]) < 24:
                report["witnesses"].append({"word":f"{form.word:08x}","group":key,"input":seed,
                    "native":hw.hex(),"oracle":ref.hex(),"model":prod.hex()})
    report["oracle_sha256"] = oracle.hexdigest()
    existing = set()
    for path in (REPO / "tools/arm64-hw").glob("*.def"):
        existing.update(int(word, 16) for word in re.findall(r"^OP\(\w+,\s*(0x[0-9a-fA-F]+)", path.read_text(), re.M))
    report["exact_words_in_fixed_catalogs_at_replay"] = sum(f.word in existing for f in rows)
    return report


def archive(path, report, native, states, identity, previous=None):
    report["identity"] = identity
    report["capture"] = "One compiled arithmetic word per slot. Each raw record is little-endian X0:u64,NZCV:u32. Flags seeded through user MSR NZCV and read with MRS NZCV."
    report["scope"] = "All allocated bitfield (immr,imms), EXTR shifts and logical-immediate (N,immr,imms) in W/X for the base register layout. Additional fixed overlaps, zero-register sources, ROR and TST."
    report["logical_immediates"] = {"32":{"encodings_per_op":3648,"distinct_masks":1302},
                                    "64":{"encodings_per_op":7680,"distinct_masks":5334}}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf,"w",compression=zipfile.ZIP_LZMA) as z:
        z.writestr("report.json",json.dumps(report,indent=2))
        if previous is not None:
            z.writestr("pre-fix.json",json.dumps(previous,indent=2))
        z.writestr("native-transposed.bin",encode_outputs(native,len(states)))
        for name in ("check.py","grid.py","reference.rs","native.c","dispatch.S"):
            z.write(HERE/name, "replay/"+name)
        z.writestr("REPLAY.txt", "From the workspace root: python tools/arm64-hw/immediate-grid/check.py replay --archive <absolute-zip-path> --scratch target/immediate-offline. Or extract replay/ and call its check.py. Requires Python, Cargo and Rust, no Mac. To build the native worker, run check.py prepare --scratch DIR, then on arm64 macOS in DIR run clang -O2 native.c dispatch.S -o observe; ./observe produces the raw records. The native worker accepts no input.\n")
    if len(buf.getvalue()) > (1 << 20):
        raise RuntimeError(f"archive {len(buf.getvalue())} bytes exceeds 1 MiB")
    path.write_bytes(buf.getvalue())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare","compare","replay"))
    p.add_argument("--scratch",type=Path,required=True)
    p.add_argument("--archive",type=Path)
    p.add_argument("--raw-native",type=Path)
    p.add_argument("--identity",type=Path)
    p.add_argument("--previous-report",type=Path)
    p.add_argument("--jobs",type=int,default=3)
    args=p.parse_args()
    if not 1<=args.jobs<=8:
        p.error("--jobs must be 1..8")
    work=args.scratch.resolve();work.mkdir(parents=True,exist_ok=True)
    rows,states=catalog(),patterns()
    if args.action=="prepare":
        prepare(work,rows,states)
        print(f"{len(rows)} fixed words, {len(states)} input states per word")
        return
    if args.action=="replay":
        with zipfile.ZipFile(args.archive) as z:
            old=json.loads(z.read("report.json"))
            actual=decode_outputs(z.read("native-transposed.bin"),len(states))
            assert sha(actual)==old["native_sha256"]
    else:
        actual=args.raw_native.read_bytes()
    model=project_model(model_binary(work),rows,states,args.jobs)
    report=compare(rows,states,actual,model)
    if args.action=="compare":
        previous=json.loads(args.previous_report.read_text()) if args.previous_report else None
        archive(args.archive,report,actual,states,json.loads(args.identity.read_text()),previous)
    for k,g in report["groups"].items():
        print(k, g["all_words"],g["states"],g["native_vs_oracle"],g["model_vs_native"],g["model_errors"])
    print("states",report["states"],"native",report["native_sha256"],"model",report["model_sha256"])
    if report["witnesses"]:
        print(report["witnesses"][:2])
        raise SystemExit(1)


if __name__=="__main__":
    main()
