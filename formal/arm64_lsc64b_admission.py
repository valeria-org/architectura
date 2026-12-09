#!/usr/bin/env python3
"""Check FEAT_LSC64B encodings and admission against September Arm XML."""
from argparse import ArgumentParser
import re
import subprocess
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path

from z3 import And, BitVec, Extract, Solver, UGT, unsat

parser = ArgumentParser(description=__doc__)
parser.add_argument("isa_archive", type=Path)
parser.add_argument("--native", type=Path, help="run the decoded reference probe")
args = parser.parse_args()
repo = Path(__file__).resolve().parents[1]
prefix = 'ISA_A64_xml_A_profile-2026-09/'


def diagram_mask(root):
    mask = value = 0
    for box in root.find('.//regdiagram').findall('box'):
        bit = int(box.attrib['hibit'])
        for cell in box.findall('c'):
            width = int(cell.attrib.get('colspan', 1))
            value_text = (cell.text or '').strip()
            if value_text in ('0', '1'):
                assert width == 1
                mask |= 1 << bit
                value |= int(value_text) << bit
            bit -= width
    return mask, value


def hex_value(digits):
    return int(digits.replace('_', ''), 16)


decoder = (repo / 'architectura/src/arm64/ls64.rs').read_text(encoding='utf-8')
guest = (repo / 'architectura/src/reference/aarch64_guest.rs').read_text(encoding='utf-8')
semantics = (repo / 'architectura/semantics/arm64/memext_ls64.asem').read_text(encoding='utf-8')
core = (repo / 'architectura/src/reference/execution.rs').read_text(encoding='utf-8')
matcher = r'word & (0x[0-9a-f_]+) \{'
mask_full, mask_status = [hex_value(v) for v in re.findall(matcher, decoder)[:2]]
values = {
    kind: hex_value(value)
    for value, kind in re.findall(r'(0x[0-9a-f_]+) => Self::(\w+)', decoder)
}
assert 'let rt = word & 31;' in decoder and 'rt > 22 || rt & 1 != 0' in decoder
bounds = guest[guest.index('if self.ls64.is_some()'):]
bounds = bounds.split('if self.mte.is_some()', 1)[0]
assert 'if self.effect_bound(i).is_none()' in guest
assert 'let bound = self.environment.opaque_effect_bound(invocation)?;' in core
assert re.search(r'ExecutionLimit::StateDeltas,\s*self.state_delta\.mutation_count\(\),\s*bound,', core)
word = BitVec('instruction', 32)
rt = Extract(4, 0, word)
checks = 0

with tarfile.open(args.isa_archive) as tar:
    for name, kind, event, width, order, bound, feature, route in (
        ('LDA64B', 'Load', 'load_acquire', 'read', 'acquire', 0, 'LS64', '1,0,0,1'),
        ('STL64B', 'Store', 'store_release', 'write', 'release', 1, 'LS64', '0,0,0,1'),
        ('STL64BV', 'StoreStatus', 'store_status_release', 'write', 'release', 1, 'LS64_V', '0,1,0,1'),
        ('STL64BV0', 'StoreAccdata', 'store_status_release', 'write', 'release', 1, 'LS64_ACCDATA', '0,1,1,1'),
    ):
        root = ET.fromstring(tar.extractfile(prefix + name.lower() + '.xml').read())
        decode, operation = [''.join(p.itertext()) for p in root.findall('.//ps')]
        assert 'FEAT_LSC64B' in decode and f'FEAT_{feature})' in decode
        assert "Rt[4:3] == '11' || Rt[0] == '1'" in decode and 'acqrel : boolean = TRUE' in decode
        assert f'CreateAccDescLS64(MemOp_{"LOAD" if width == "read" else "STORE"}' in operation
        assert f'= ls64({route});' in re.sub(r'\(\d(?:, \d){3}\)', lambda m: m[0].replace(' ', ''), semantics)
        xml_mask, xml_value = diagram_mask(root)
        implementation_mask = mask_status if kind in ('StoreStatus', 'StoreAccdata') else mask_full
        official = And(word & xml_mask == xml_value, Extract(4, 3, rt) != 3, rt & 1 == 0)
        impl = And(word & implementation_mask == values[kind], ~UGT(rt, 22), rt & 1 == 0)
        solver = Solver()
        solver.add(official != impl)
        assert solver.check() == unsat, (name, solver.model())
        checks += 1
        ident = 'aarch64.ls64.' + event
        assert re.search(rf'"{re.escape(ident)}"(?:\s*\|\s*"[^"\n]+")*\s*=>\s*(?:{{\s*)?return Some\({bound}\)', bounds)
        identity = semantics.split(f'identity: "{ident}";', 1)[1].split('opaque intrinsic', 1)[0]
        assert f'event {width}' in identity and f'ordering: {order};' in identity
        assert 'data_width: exact(512);' in identity and 'atomic(access, system, full_system);' in identity
        print(f'{name} unrestricted encoding equivalence and one {width}/{order} event admitted, mutation bound {bound}')

    shared = ET.fromstring(tar.extractfile(prefix + 'shared_pseudocode.xml').read())
    helper = next(p for p in shared.iter('ps') if p.get('name', '').endswith('/CreateAccDescLS64'))
    text = ' '.join(''.join(helper.itertext()).split())
    assert 'accdesc.acqsc = memop == MemOp_LOAD && acqrel' in text
    assert 'accdesc.relsc = memop == MemOp_STORE && acqrel' in text

print(f'{checks} SMT queries were unsatisfiable, with XML and source contracts checked')
if args.native:
    probe = subprocess.run([str(args.native.resolve())], check=True, capture_output=True, text=True)
    assert "LSC64B verified 22 directed decoded cases" in probe.stdout.splitlines(), probe.stdout
    print(probe.stdout.strip())
