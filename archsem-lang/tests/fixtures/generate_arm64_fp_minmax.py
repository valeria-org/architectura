"""Regenerate min/max forms independently with LLVM llvm-mc; --check verifies."""
import argparse
from pathlib import Path
import re
import subprocess
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--llvm-mc',default='llvm-mc')
parser.add_argument('--check',action='store_true')
args=parser.parse_args()
names=['fmin','fmax','fminnm','fmaxnm']
shapes=[(16,None,'h'),(32,None,'s'),(64,None,'d'),(16,4,'4h'),(16,8,'8h'),(32,2,'2s'),(32,4,'4s'),(64,2,'2d')]
assembly=[];metadata=[]
for kind,name in enumerate(names):
    for bits,lanes,suffix in shapes:
        op=(lambda n:f'{suffix}{n}') if lanes is None else (lambda n:f'v{n}.{suffix}')
        assembly.append(f'{name} {op(0)}, {op(1)}, {op(2)}');metadata.append((kind,bits,lanes))
result=subprocess.run([args.llvm_mc,'-triple=aarch64','-mattr=+fullfp16','-show-encoding'],input='\n'.join(assembly)+'\n',text=True,capture_output=True,check=True)
encodings=re.findall(r'encoding: \[([^\]]+)\]',result.stdout)
assert len(encodings)==len(metadata)==32
lines=['// Independently assembled with LLVM 21 llvm-mc -mattr=+fullfp16.',
       'const FORMS: &[(usize, u16, Option<u16>, bool, u32)] = &[']
for (kind,bits,lanes),encoding in zip(metadata,encodings):
    word=int.from_bytes(bytes(int(x,16) for x in encoding.split(',')),'little')
    lane_text='None' if lanes is None else f'Some({lanes})'
    lines.append(f'    ({kind}, {bits}, {lane_text}, false, 0x{word:08x}),')
lines.append('];');text='\n'.join(lines)+'\n'
path=Path(__file__).with_name('arm64_fp_minmax_forms.rs')
if args.check:assert path.read_text()==text,'fixture differs; regenerate it'
else:path.write_text(text)
