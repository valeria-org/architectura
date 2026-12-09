#!/usr/bin/env python3
"""Check Arm's scalar NEP source selectors and exercise the decoded replay."""
import argparse
from pathlib import Path
import re
import subprocess
import tarfile
import xml.etree.ElementTree as ET

from z3 import And, BitVec, BitVecVal, Bool, Extract, If, Implies, Not, Solver, ZeroExt, unsat

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = 'ISA_A64_xml_A_profile-2026-09'
MARKER = 'QEMU verified standard scalar NEP for all 39 words'


def words():
    source = (ROOT / 'architectura/examples/arm64_apple_prsv_probe.rs').read_text()
    table = source.split('const STANDARD:', 1)[1].split('fn standard_nep', 1)[0]
    for name, raw, parent in re.findall(
        r'\(\s*"([a-z0-9_]+)",\s*\[([^\]]+)\],\s*(\d),?\s*\)', table,
    ):
        for word, width in zip(re.findall(r'0x[0-9a-f_]+', raw), (32, 64, 16), strict=True):
            yield name, int(word, 16), width, int(parent)


def text(element):
    return ' '.join(''.join(element.itertext()).split())


def matches(diagram, word):
    for box in diagram.findall('box'):
        size = int(box.get('width', '1'))
        lo = int(box.get('hibit')) + 1 - size
        cells = ''.join((c.text or 'x').strip() * int(c.get('colspan', '1')) for c in box.findall('c'))
        if len(cells) == size:
            for expected, observed in zip(cells, f'{(word >> lo) & ((1 << size) - 1):0{size}b}'):
                if expected in ('0', '1') and expected != observed:
                    return False
    return True


def verify_xml(archive, cases):
    with tarfile.open(archive) as source:
        for name, word, _, parent in cases:
            page = ET.parse(source.extractfile(f'{ARCHIVE}/{name}.xml'))
            assert any(matches(diagram, word) for diagram in page.findall('.//regdiagram')), (name, hex(word))
            execute = next(text(p) for p in page.iter('pstext') if p.get('section') == 'Execute')
            register = {0: 'd', 1: 'n', 3: 'a'}[parent]
            assert 'IsMerging(' in execute and f'then V{{128}}({register})' in execute, name
        shared = ET.parse(source.extractfile(f'{ARCHIVE}/shared_pseudocode.xml'))
        merging = next(text(p) for p in shared.iter('ps') if p.get('name', '').endswith('/IsMerging'))
        assert "IsFeatureImplemented(FEAT_SME) && PSTATE.SM == '1'" in merging
        assert "!IsFullA64Enabled() then '0' else fpcr.NEP" in merging
        assert "IsFeatureImplemented(FEAT_AFP) && !UsingAArch32()" in merging


def verify_merge():
    enabled, nep, streaming, full = [Bool(name) for name in ('afp', 'nep', 'streaming', 'full_a64')]
    merge = And(enabled, nep, Not(And(streaming, Not(full))))
    parent = BitVec('parent', 128)
    count = 0
    for width in (16, 32, 64):
        scalar = BitVec('scalar', width)
        mask = (1 << width) - 1
        result = If(merge, parent & ~mask | ZeroExt(128 - width, scalar), ZeroExt(128 - width, scalar))
        high = Extract(127, width, result)
        claims = [
            Extract(width - 1, 0, result) == scalar,
            Implies(merge, high == Extract(127, width, parent)),
            Implies(Not(enabled), high == BitVecVal(0, 128 - width)),
            Implies(Not(nep), high == BitVecVal(0, 128 - width)),
            Implies(And(streaming, Not(full)), high == BitVecVal(0, 128 - width)),
        ]
        for claim in claims:
            solver = Solver()
            solver.add(Not(claim))
            assert solver.check() == unsat
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--native', type=Path)
    parser.add_argument('--qemu', type=Path)
    parser.add_argument('--include', type=Path)
    args = parser.parse_args()
    cases = list(words())
    assert len(cases) == 39
    verify_xml(args.archive, cases)
    print(f'{len(cases)} standard scalar encodings and {verify_merge()} SMT obligations passed', flush=True)
    if args.include:
        args.include.write_text(''.join(f'probe 0x{word:08x}, {width}, {parent}\n' for _, word, width, parent in cases))
    if args.native:
        subprocess.run([args.native.resolve(), '--standard-nep'], check=True)
    if args.qemu:
        assert MARKER in args.qemu.read_text(), 'missing QEMU pass marker'
        print(MARKER)


if __name__ == '__main__':
    main()
