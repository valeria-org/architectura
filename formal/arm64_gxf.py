#!/usr/bin/env python3
"""Check resolved GXF bank and control relations and the stock QEMU boundary."""

import argparse
import os
from pathlib import Path
import subprocess

import z3

from arm64_apple_system import verify_qemu


# Independent symbolic relation for successful transitions, from m1n1 and
# the pinned fork's GENTER entry and GEXIT helper. It does not model guest
# admission, PSTATE/ASPSR upper fields, or SP/SPRR publication.
def verify_relation():
    level2 = z3.Bool("el2")
    immediate = z3.BitVec("immediate", 5)
    next_pc, entry1, entry2, return1, return2 = z3.BitVecs(
        "next_pc entry1 entry2 return1 return2", 64
    )
    spsr1, aspsr1, esr1, spsr2, aspsr2, esr2 = z3.BitVecs(
        "spsr1 aspsr1 esr1 spsr2 aspsr2 esr2", 64
    )
    saved_spsr, saved_aspsr_high, esr_high = z3.BitVecs(
        "saved_spsr saved_aspsr_high esr_high", 64
    )
    gl1 = (spsr1, aspsr1, esr1, return1)
    gl2 = (spsr2, aspsr2, esr2, return2)
    entry_pc = z3.If(level2, entry2, entry1)
    new_frame = (
        saved_spsr,
        saved_aspsr_high & ~1,
        (esr_high & ~0x3f) | z3.ZeroExt(59, immediate),
        next_pc,
    )
    new_gl1 = tuple(z3.If(level2, old, updated) for old, updated in zip(gl1, new_frame))
    new_gl2 = tuple(z3.If(level2, updated, old) for old, updated in zip(gl2, new_frame))
    return_pc = z3.If(level2, gl2[3], gl1[3])
    return_guarded = z3.Extract(0, 0, z3.If(level2, gl2[1], gl1[1])) == 1

    def prove(condition):
        solver = z3.Solver()
        solver.add(z3.Not(condition))
        assert solver.check() == z3.unsat

    for use_el2, old_opposite, new_opposite, selected, entry, elr, aspsr in (
        (True, gl1, new_gl1, new_gl2, entry2, return2, aspsr2),
        (False, gl2, new_gl2, new_gl1, entry1, return1, aspsr1),
    ):
        admit = level2 == use_el2
        prove(z3.Implies(admit, z3.And(*(
            actual == old for actual, old in zip(new_opposite, old_opposite)
        ))))
        prove(z3.Implies(admit, z3.And(
            entry_pc == entry,
            selected[0] == saved_spsr,
            z3.Extract(0, 0, selected[1]) == 0,
            z3.Extract(63, 1, selected[1]) == z3.Extract(63, 1, saved_aspsr_high),
            z3.Extract(5, 0, selected[2]) == z3.ZeroExt(1, immediate),
            z3.Extract(63, 6, selected[2]) == z3.Extract(63, 6, esr_high),
            selected[3] == next_pc,
        )))
        prove(z3.Implies(admit, z3.And(
            return_pc == elr,
            return_guarded == (z3.Extract(0, 0, aspsr) == 1),
        )))
    print("Z3 verified the independent resolved GXF bank and control relation")


def verify_el1h_genter_stack_relation():
    """Relate parked-cell writes to the observed two logical stack banks."""
    pstate, entry_pstate = z3.BitVecs("prior_pstate entry_pstate", 64)
    level1, genter, guarded = z3.Bools("level1 genter guarded")
    live, parked_el1, parked_gl1, gl1_write = z3.BitVecs(
        "live parked_el1 parked_gl1 gl1_write", 64
    )
    selects_banks = z3.And(
        level1, genter, z3.Not(guarded),
        z3.Extract(4, 0, pstate) == 5,
        z3.Extract(4, 0, entry_pstate) == 5,
    )

    # The pure relation uses a two-cell logical bank. Initial live SP
    # supplies the ordinary bank; a later GL1 write selects the guarded bank.
    bank = z3.K(z3.BoolSort(), live)
    bank = z3.Store(bank, True, parked_gl1)
    after_gl1_write = z3.Store(bank, True, gl1_write)

    # The reference adapter parks the old live SP and loads the other cell.
    model_el1 = z3.If(selects_banks, live, parked_el1)
    model_live = z3.If(selects_banks, parked_gl1, live)
    solver = z3.Solver()
    solver.add(selects_banks, z3.Or(
        model_live != z3.Select(bank, True),
        model_el1 != z3.Select(after_gl1_write, False),
        gl1_write != z3.Select(after_gl1_write, True),
    ))
    assert solver.check() == z3.unsat

    solver = z3.Solver()
    solver.add(z3.Not(selects_banks),
               z3.Or(model_el1 != parked_el1, model_live != live))
    assert solver.check() == z3.unsat
    print("Z3 verified the opt-in EL1h GENTER stack-bank relation")



def verify_qemu_sptm_gexit_stack_relation():
    """Compare the opt-in projection with the pinned helper's two steps."""
    bank = z3.Array("old_stacks", z3.IntSort(), z3.BitVecSort(64))
    live = z3.BitVec("old_live_sp", 64)
    level = z3.Int("level")
    before_h, after_h, after_guarded = z3.Bools("before_h after_h after_guarded")
    # Bank indices correspond to the fixture order SP_EL0, SP_EL1, SP_EL2,
    # SP_GL1 and SP_GL2.
    source = z3.If(before_h, level + 2, 0)
    target = z3.If(after_h, z3.If(after_guarded, level + 2, level), 0)
    qemu_saved_bank = z3.Store(bank, source, live)
    qemu_live = z3.Select(qemu_saved_bank, target)

    def verify(condition):
        solver = z3.Solver()
        solver.add(z3.Or(level == 1, level == 2), z3.Not(condition))
        assert solver.check() == z3.unsat

    # The adapter stages both changes. If the two selectors alias, the
    # second read uses the outgoing live value, not the parked old cell.
    rust_live = z3.If(source == target, live, z3.Select(bank, target))
    verify(rust_live == qemu_live)
    for index in range(5):
        rust_saved = z3.If(source == index, live, z3.Select(bank, index))
        verify(rust_saved == z3.Select(qemu_saved_bank, index))
    print("Z3 verified the QEMU-SPTM GEXIT stack-bank projection")



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("--no-qemu", action="store_true")
    parser.add_argument("--qemu", default="qemu-system-aarch64")
    parser.add_argument("--assembler", default="llvm-mc")
    parser.add_argument("--linker", default="ld.lld.exe" if os.name == "nt" else "ld.lld")
    args = parser.parse_args()
    subprocess.run([str(args.probe.resolve())], check=True)
    verify_relation()
    verify_el1h_genter_stack_relation()
    verify_qemu_sptm_gexit_stack_relation()
    if not args.no_qemu:
        verify_qemu(args, (0x00201400, *range(0x00201420, 0x00201440)))


if __name__ == "__main__":
    main()
