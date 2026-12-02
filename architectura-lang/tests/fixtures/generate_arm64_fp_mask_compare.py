"""Regenerate independently assembled fixed-width FP mask comparison forms.

Requires LLVM 21+ llvm-mc with AArch64 support. Run with --check to verify the
checked-in fixture without rewriting it.
"""
import argparse
from pathlib import Path
import re
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--llvm-mc", default="llvm-mc")
parser.add_argument("--check", action="store_true")
args = parser.parse_args()
names = ["fcmeq", "fcmgt", "fcmge", "fcmlt", "fcmle", "facge", "facgt"]
shapes = [(16, None, "h"), (32, None, "s"), (64, None, "d"),
          (16, 4, "4h"), (16, 8, "8h"), (32, 2, "2s"),
          (32, 4, "4s"), (64, 2, "2d")]
metadata, assembly = [], []
for kind, name in enumerate(names):
    for bits, lanes, suffix in shapes:
        for zero in ([False, True] if kind < 3 else [kind < 5]):
            operand = (lambda n: f"{suffix}{n}") if lanes is None else (lambda n: f"v{n}.{suffix}")
            assembly.append(f"{name} {operand(0)}, {operand(1)}, " + ("#0.0" if zero else operand(2)))
            metadata.append((kind, bits, lanes, zero))
result = subprocess.run([args.llvm_mc, "-triple=aarch64", "-mattr=+fullfp16", "-show-encoding"],
                        input="\n".join(assembly) + "\n", text=True, capture_output=True, check=True)
encodings = re.findall(r"encoding: \[([^\]]+)\]", result.stdout)
assert len(encodings) == len(metadata) == 80
lines = ["// Independently assembled with LLVM 21 llvm-mc -mattr=+fullfp16.",
         "// kind, bits, vector lanes, zero form, word (destination 0, first 1, second 2).",
         "const FORMS: &[(usize, u16, Option<u16>, bool, u32)] = &["]
for (kind, bits, lanes, zero), encoding in zip(metadata, encodings):
    word = int.from_bytes(bytes(int(byte, 16) for byte in encoding.split(",")), "little")
    lane_text = "None" if lanes is None else f"Some({lanes})"
    lines.append(f"    ({kind}, {bits}, {lane_text}, {str(zero).lower()}, 0x{word:08x}),")
lines.append("];")
text = "\n".join(lines) + "\n"
path = Path(__file__).with_name("arm64_fp_mask_compare_forms.rs")
if args.check:
    assert path.read_text() == text, "fixture differs; regenerate it"
else:
    path.write_text(text)
