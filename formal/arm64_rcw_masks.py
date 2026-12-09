#!/usr/bin/env python3
"""Check Arm September RCW mask register access, trapping and state updates."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess
import tarfile
import xml.etree.ElementTree as ET
from z3 import And, BitVec, BitVecVal, Bool, Concat, Extract, If, Implies, Not, Or, Solver, unsat

parser = ArgumentParser(description=__doc__)
parser.add_argument('sysreg', type=Path)
parser.add_argument('isa', type=Path)
parser.add_argument('--native', type=Path)
args = parser.parse_args()


def flat(element):
    return ' '.join(''.join(element.itertext()).split())


def parse(tar, name):
    return ET.parse(tar.extractfile(name)).getroot()


def in_order(text, *patterns):
    cursor = 0
    for pattern in patterns:
        cursor = text.index(pattern, cursor) + len(pattern)


with tarfile.open(args.sysreg) as tar:
    for register, selector, ext, fgt, name in (
        ('rcwmask', 0xc686, '', 'FEAT_FGT', 'RCWMASK'),
        ('rcwsmask', 0xc683, '2', 'FEAT_FGT2', 'RCWSMASK'),
    ):
        page = parse(tar, f'SysReg_xml_A_profile-2026-09/AArch64-{register}_el1.xml')
        fields = [flat(field) for field in page.findall('.//field')]
        direct_low = '52, 49:18, 0' if not ext else '49:18, 0'
        assert f'{{126:125, 120:119, 114, 107:101, 90:64, {direct_low}}} are RES0' in fields[0]
        assert '{124:121} are RES0' in fields[0] and '[108] is RES0' in fields[0]
        assert f'{{{direct_low}}} are RES0' in fields[1]
        mechanisms = page.findall('.//access_mechanism')
        assert len(mechanisms) == 4
        for entry in mechanisms:
            op, _ = entry.get('accessor').split()
            read = op in ('MRS', 'MRRS')
            paired = op in ('MRRS', 'MSRRregister')
            bits = {enc.get('n'): int(enc.get('v'), 2) for enc in entry.iter('enc')}
            assert (bits['op0'] << 14 | bits['op1'] << 11 | bits['CRn'] << 7 |
                    bits['CRm'] << 3 | bits['op2']) == selector
            access = flat(entry.find('.//access_permission'))
            fgt_reg = f'HFG{"R" if read else "W"}TR{ext}_EL2().n{name}_EL1'
            ec = '0x14' if paired else '0x18'
            in_order(access, 'FEAT_THE', "EL3SDDUndefPriority() && SCR_EL3().RCWMASKEn == '0'",
                     'PSTATE.EL == EL0 then Undefined()', 'PSTATE.EL == EL1 then', fgt,
                     fgt_reg, f'AArch64_SystemAccessTrap(EL2, {ec})',
                     "SCR_EL3().RCWMASKEn == '0' then if EL3SDDUndef()",
                     f'AArch64_SystemAccessTrap(EL3, {ec})', 'PSTATE.EL == EL2 then',
                     'PSTATE.EL == EL3 then')
            if paired:
                in_order(access, "EL3SDDUndefPriority() && SCR_EL3().D128En == '0'",
                         fgt_reg, "!IsHCRXEL2Enabled() || HCRX_EL2().D128En == '0'",
                         "SCR_EL3().RCWMASKEn == '0' then if EL3SDDUndef()",
                         "SCR_EL3().D128En == '0' then if EL3SDDUndef()")
            if ext:
                assert f"((HaveEL(EL3) && SCR_EL3().FGTEn2 == '0') || {fgt_reg} == '0')" in access
            else:
                assert f"(!HaveEL(EL3) || SCR_EL3().FGTEn == '1') && {fgt_reg} == '0'" in access
            source = f'{name}_EL1()[127:0]' if paired else f'{name}_EL1()[63:0]'
            assert (source + ' = ') in access if not read else (' = ' + source) in access

with tarfile.open(args.isa) as tar:
    shared = parse(tar, 'ISA_A64_xml_A_profile-2026-09/shared_pseudocode.xml')
    syndrome = next(flat(e) for e in shared.iter('ps')
                    if e.get('name', '').endswith('/AArch64_SystemAccessTrapSyndrome'))
    in_order(syndrome, 'when 0x14', 'iss[9:6] = instr[4:1]', 'when 0x18', 'iss[9:5] = instr[4:0]')
    rcw = next(flat(e) for e in shared.iter('ps') if e.get('name', '').endswith('/MemAtomicRCW'))
    in_order(rcw, 'AArch64_UnalignedAccessFaults', 'AArch64_TranslateAddress',
             'Unpredictable_Atomic_NOP', 'PhysMemRead', 'RCWCheck', 'PhysMemWrite')
    for kind in ('cas', 'clr', 'set', 'swp'):
        for software in ('', 's'):
            for paired in (False, True):
                path = f'rcw{software}{kind}{"p" if paired else ""}.xml'
                page = parse(tar, f'ISA_A64_xml_A_profile-2026-09/{path}')
                operation = next(flat(e) for e in page.iter('pstext') if e.get('section') == 'Execute')
                active = '!IsD128Enabled' if paired else 'IsD128Enabled'
                in_order(operation, f'if {active}(PSTATE.EL) then Undefined()',
                         'CheckSPAlignment()', f'MemAtomicRCW{{{128 if paired else 64}}}')

proof_count = 0


def prove(claim):
    global proof_count
    solver = Solver()
    solver.add(Not(claim))
    assert solver.check() == unsat, claim
    proof_count += 1


level = BitVec('el', 2)
the, d128, paired, odd, el2, el3, rcwen, d128en, sdd, priority, fgt, fgt2, fgt_en, fgt_en2, n, hcrx_enabled, hcrx_d128_en = (
    Bool(name) for name in ('the', 'd128', 'paired', 'odd', 'el2', 'el3', 'rcwen', 'd128en', 'sdd',
                            'priority', 'fgt', 'fgt2', 'fgt_en', 'fgt_en2', 'n', 'hcrx_enabled', 'hcrx_d128_en')
)
allow, undef, to_el2, to_el3 = (BitVecVal(value, 2) for value in range(4))
for software in (False, True):
    disabled = Or(Not(the), And(paired, Or(Not(d128), odd)), level == 0)
    outer = And(el3, level != 3, Or(Not(rcwen), And(paired, Not(d128en))))
    first = And(outer, sdd, priority)
    fine = (And(fgt2, Or(And(el3, Not(fgt_en2)), Not(n))) if software
            else And(fgt, Or(Not(el3), fgt_en), Not(n)))
    pair_disabled = And(paired, Not(And(hcrx_enabled, hcrx_d128_en)))
    inner = And(level == 1, el2, Or(fine, pair_disabled))
    actual = If(Or(disabled, first), undef,
                If(inner, to_el2, If(outer, If(sdd, undef, to_el3), allow)))
    prove((actual == allow) == And(Not(disabled), Not(inner), Not(outer)))
    prove((actual == to_el2) == And(Not(disabled), Not(first), inner))
    prove((actual == to_el3) == And(Not(disabled), Not(inner), outer, Not(sdd)))
    prove(Implies(And(Not(disabled), level == 3), actual == allow))
    prove(Implies(And(Not(disabled), level == 2, Not(outer)), actual == allow))
    prove(Implies(And(Not(disabled), first), actual == undef))
    old, source = (BitVec(name, 128) for name in ('register_before', 'source'))
    reserved_low = ((1 << 50) - (1 << 18)) | 1 | (0 if software else (1 << 52))
    low_mask = ((1 << 64) - 1) & ~reserved_low
    scalar = (old & ~((1 << 64) - 1)) | (source & low_mask)
    prove(scalar == Concat(Extract(127, 64, old), Extract(63, 0, source) & low_mask))
    prove(Extract(0, 0, scalar) == 0)
    s1poe, mec = Bool('s1poe'), Bool('mec')
    fixed_high = 0x807be01ff8000000
    all_implemented = fixed_high | 0x1e00100000000000
    live_high = (BitVecVal(fixed_high, 64)
                 | If(s1poe, BitVecVal(0x1e00000000000000, 64), BitVecVal(0, 64))
                 | If(mec, BitVecVal(1 << 44, 64), BitVecVal(0, 64)))
    pair = source & Concat(live_high, BitVecVal(low_mask, 64))
    prove(Extract(63, 0, pair) == Extract(63, 0, scalar))
    prove(Extract(127, 64, pair) & ~all_implemented == 0)
    prove(Implies(Not(s1poe), Extract(124, 121, pair) == 0))
    prove(Implies(Not(mec), Extract(108, 108, pair) == 0))

effective_d128 = Bool('effective_d128')
configured_128 = And(d128, effective_d128)
admit64 = And(the, Not(configured_128))
admit128 = And(the, configured_128)
prove(Not(And(admit64, admit128)))
prove(Or(admit64, admit128) == the)
prove(Implies(admit128, d128))

# Arm erratum R24849 permits an atomic writeback of the observed value.
active, success, failed_writeback = (Bool(name) for name in ('active', 'success', 'failed_writeback'))
source = Path(__file__).resolve().parents[1] / 'architectura/semantics/arm64/memext_rcw.asem'
in_order(source.read_text(), 'let accepted = cmp eq(nzcv, k4)',
         'select(accepted, candidate, old)', 'binop or(accepted, write_fail_choice)',
         'binop and(require_write, active)', 'rcw_finish(word, lease, write_value, require_write')
for width in (64, 128):
    observed, candidate = BitVec('observed', width), BitVec('candidate', width)
    writes = And(active, Or(success, failed_writeback))
    payload = If(success, candidate, observed)
    prove(Implies(And(writes, Not(success)), payload == observed))
    prove(Implies(And(active, success), And(writes, payload == candidate)))
    prove(Implies(And(active, Not(success), Not(failed_writeback)), Not(writes)))
print(f'RCW mask September XML and {proof_count} SMT obligations passed')

if args.native:
    subprocess.run([args.native.resolve()], check=True)
