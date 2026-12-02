"""Regenerate pairwise/reduction forms with LLVM llvm-mc; --check verifies."""
import argparse
from pathlib import Path
import re
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--llvm-mc', default='llvm-mc')
parser.add_argument('--check', action='store_true')
args = parser.parse_args()
names = ['fminp', 'fmaxp', 'fminnmp', 'fmaxnmp',
         'fminv', 'fmaxv', 'fminnmv', 'fmaxnmv']
pair = [(16, 2, True, '2h'), (32, 2, True, '2s'), (64, 2, True, '2d'),
        (16, 4, False, '4h'), (16, 8, False, '8h'),
        (32, 2, False, '2s'), (32, 4, False, '4s'), (64, 2, False, '2d')]
across = [(16, 4, True, '4h'), (16, 8, True, '8h'), (32, 4, True, '4s')]
assembly, metadata = [], []
for kind, name in enumerate(names):
    for bits, lanes, scalar, suffix in pair if kind < 4 else across:
        dest = f'{ {16:"h", 32:"s", 64:"d"}[bits]}0' if scalar else f'v0.{suffix}'
        operands = f'{dest}, v1.{suffix}'
        if not scalar:
            operands += f', v2.{suffix}'
        assembly.append(f'{name} {operands}')
        metadata.append((kind, bits, lanes, scalar))
result = subprocess.run([args.llvm_mc, '-triple=aarch64', '-mattr=+fullfp16',
                         '-show-encoding'], input='\n'.join(assembly)+'\n',
                        text=True, capture_output=True, check=True)
encodings = re.findall(r'encoding: \[([^\]]+)\]', result.stdout)
assert len(encodings) == len(metadata) == 44
lines = ['// Independently assembled with LLVM 21 llvm-mc -mattr=+fullfp16.',
         'const FORMS: &[(usize, u16, u16, bool, u32)] = &[']
for (kind, bits, lanes, scalar), encoding in zip(metadata, encodings):
    word = int.from_bytes(bytes(int(x, 16) for x in encoding.split(',')), 'little')
    lines.append(f'    ({kind}, {bits}, {lanes}, {str(scalar).lower()}, 0x{word:08x}),')
lines.append('];')
text = '\n'.join(lines)+'\n'
path = Path(__file__).with_name('arm64_fp_minmax_reduce_forms.rs')
if args.check:
    assert path.read_text() == text, 'fixture differs; regenerate it'
else:
    path.write_text(text)
