#!/usr/bin/env python3
"""Check September Arm exception-generating instructions and their routing."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess
import tarfile
import xml.etree.ElementTree as ET

from z3 import And, BitVec, BitVecVal, Bool, If, Implies, Not, Or, Solver, UGE, unsat

RELEASE = 'ISA_A64_xml_A_profile-2026-09'
FORMS = (
    ('svc', 0xd4000001, 0xffe0001f),
    ('hvc', 0xd4000002, 0xffe0001f),
    ('smc', 0xd4000003, 0xffe0001f),
    ('brk', 0xd4200000, 0xffe0001f),
    ('hlt', 0xd4400000, 0xffe0001f),
    ('udf_perm_undef', 0, 0xffff0000),
)


def text(element):
    return ' '.join(''.join(element.itertext()).split())


def fields(diagram):
    mask = value = 0
    for box in diagram.findall('box'):
        n = int(box.get('width', '1'))
        lo = int(box.get('hibit')) + 1 - n
        field = ''.join((c.text or 'x').strip() * int(c.get('colspan', '1')) for c in box.findall('c'))
        if len(field) == n:
            for bit, fixed in enumerate(reversed(field), lo):
                if fixed in '01':
                    mask |= 1 << bit
                    value |= int(fixed) << bit
    return value, mask


def in_order(source, *tokens):
    cursor = 0
    for token in tokens:
        cursor = source.index(token, cursor) + len(token)


def verify_xml(archive):
    with tarfile.open(archive) as source:
        for name, value, mask in FORMS:
            page = ET.parse(source.extractfile(f'{RELEASE}/{name}.xml'))
            assert any(fields(diagram) == (value, mask) for diagram in page.findall('.//regdiagram')), name
            if name == 'hvc':
                operation = ' '.join(text(p) for p in page.iter('pstext'))
                in_order(operation, 'HaveEL(EL2)', 'PSTATE.EL == EL0', '!EL2Enabled()',
                         'HCR_EL2().HCD', 'SCR_EL3().HCE', 'AArch64_CallHypervisor')
            if name == 'hlt':
                operation = ' '.join(text(p) for p in page.iter('pstext'))
                in_order(operation, "EDSCR().HDE == '0'", '!HaltingAllowed()', 'DebugHalt_HaltInstruction')
        shared = ET.parse(source.extractfile(f'{RELEASE}/shared_pseudocode.xml'))
        helpers = {p.get('name', '').rsplit('/', 1)[-1]: text(p) for p in shared.iter('ps')}
        svc = helpers['AArch64_CheckForSVCTrap']
        in_order(svc, 'FEAT_FGT', 'PSTATE.EL == EL0', 'HFGITR_EL2().SVC_EL0', '!IsInHost()',
                 'HFGITR_EL2().SVC_EL1', 'except.trappedsyscallinst = TRUE', 'ThisInstrAddr')
        smc = helpers['AArch64_CheckForSMCUndefOrTrap']
        in_order(smc, 'PSTATE.EL == EL0', 'HCR_EL2().TSC', 'SCR_EL3().SMD', '!HaveEL(EL3)',
                 'EffectiveHCR_EL2_NVx()', 'ImpDefBool', 'ThisInstrAddr', 'except.trappedsyscallinst = TRUE')
        for name in ('Supervisor', 'Hypervisor', 'SecureMonitor'):
            in_order(helpers['AArch64_Call' + name], 'SSAdvance()', 'NextInstrAddr', "PSTATE.PACM = '0'",
                     'AArch64_TakeException')
        in_order(helpers['AArch64_SoftwareBreakpoint'], 'HCR_EL2().TGE', 'MDCR_EL2().TDE', 'ThisInstrAddr', 'iss[15:0]')
        entry = helpers['AArch64_TakeException']
        in_order(entry, 'FEAT_ExS', 'SCTLR_EL(target_el).EIS', 'SynchronizeContext', 'Exception_SoftwareBreakpoint',
                 'except.trappedsyscallinst', 'InstructionFetchBarrier')
        report = helpers['AArch64_ReportException']
        in_order(report, 'ESR_EL(target_el)', 'FAR_EL(target_el) = except.vaddress',
                 'FAR_EL(target_el) = ARBITRARY')


def verify_model():
    el = BitVec('el', 2)
    enabled, el2, el3, tge, host, fgt, fgten, fgt0, fgt1, hce, hcd, smd, tsc, nv, no_el3, tde = (
        Bool(n) for n in ('enabled', 'el2', 'el3', 'tge', 'host', 'fgt', 'fgten', 'fgt0', 'fgt1',
                         'hce', 'hcd', 'smd', 'tsc', 'nv', 'no_el3', 'tde')
    )
    on = And(el2, enabled)
    svc_trap = And(on, fgt, Or(Not(el3), fgten),
                   Or(And(el == 0, fgt0, Not(host)), And(el == 1, fgt1)))
    svc_route = If(Or(svc_trap, And(el == 0, on, tge)), 2, If(el == 0, 1, el))
    hvc = And(el2, el != 0, Or(el != 1, on), If(el3, hce, Not(hcd)))
    smc_trap = And(el == 1, on, tsc, Or(el3, nv, no_el3))
    smc_call = And(el != 0, el3, Not(smd), Not(smc_trap))
    brk_to_el2 = And(Or(el == 0, el == 1), on, Or(tge, tde))
    brk_target = If(brk_to_el2, BitVecVal(2, 2), If(el == 0, BitVecVal(1, 2), el))
    pc = BitVec('pc', 64)
    pacm, normal_svc, normal_hvc, normal_smc = (Bool(n) for n in ('pacm', 'svc', 'hvc', 'smc'))
    call = Or(normal_svc, normal_hvc, normal_smc)
    saved_pc = If(call, pc + 4, pc)
    saved_pacm = And(pacm, Not(call))
    exs, eis, trapped, undefined, brk = (Bool(n) for n in ('exs', 'eis', 'trapped', 'undefined', 'brk'))
    synchronize = Or(Not(exs), eis)
    fetch = Or(synchronize, trapped, undefined)
    claims = [
        Implies(And(el == 0, tge, on, Not(svc_trap)), svc_route == 2),
        Implies(And(el == 0, host), Not(svc_trap)),
        Implies(And(el3, Not(fgten)), Not(svc_trap)),
        Implies(svc_trap, svc_route == 2),
        Implies(UGE(el, 2), Not(svc_trap)),
        Implies(Not(el2), Not(hvc)),
        Implies(el == 0, Not(hvc)),
        Implies(And(el3, Not(hce)), Not(hvc)),
        Implies(And(Not(el3), hcd), Not(hvc)),
        Implies(And(el == 1, on, tsc, el3, smd), And(smc_trap, Not(smc_call))),
        Implies(And(el == 1, on, tsc, Not(el3), nv), smc_trap),
        Implies(And(Not(el3), Not(nv), Not(no_el3)), Not(smc_trap)),
        Implies(el == 0, And(Not(smc_call), Not(smc_trap))),
        Implies(smc_call, Not(smc_trap)),
        Implies(And(el == 1, tde, on), brk_target == 2),
        Implies(UGE(el, 2), brk_target == el),
        Implies(call, And(saved_pc == pc + 4, Not(saved_pacm))),
        Implies(Not(call), And(saved_pc == pc, saved_pacm == pacm)),
        Implies(And(exs, Not(eis), Or(trapped, undefined)), And(fetch, Not(synchronize))),
        Implies(And(exs, Not(eis), Or(call, brk), Not(trapped), Not(undefined)), Not(fetch)),
        Implies(eis, And(synchronize, fetch)),
    ]
    for claim in claims:
        solver = Solver()
        solver.add(Not(claim))
        assert solver.check() == unsat, claim
    return len(claims)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--native', type=Path)
    parser.add_argument('--qemu', type=Path)
    args = parser.parse_args()
    verify_xml(args.archive)
    print(f'{len(FORMS)} instruction encodings and {verify_model()} SMT obligations passed', flush=True)
    if args.native:
        subprocess.run([args.native.resolve()], check=True)
    if args.qemu:
        log = args.qemu.read_text()
        assert 'A64 instruction exceptions matched ESR, ELR, target EL and vector' in log, log
        assert 'A64 SVC fine-grained traps ' in log, log
        print(log.strip())


if __name__ == '__main__':
    main()
