#!/usr/bin/env python3
"""Check guarded-stack transitions against Arm ASL, SMT, and QEMU."""

import argparse
import os
import re
import subprocess
import tarfile
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import z3


FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "architectura/tests/reference/fixtures/arm64_gcs_stack_qemu_probe.S"
)


def document(archive, name, release):
    paths = [entry for entry in archive.getmembers() if entry.name.lower() == f"{release}/{name}"]
    assert len(paths) == 1, (name, paths)
    return ET.parse(archive.extractfile(paths[0])).getroot()


def asl(element):
    return " ".join("".join(element.itertext()).split())


def ordered(program, *statements):
    offsets = [program.index(statement) for statement in statements]
    assert offsets == sorted(offsets), (program, statements)


def verify_xml(isa_path, sysreg_path):
    with tarfile.open(sysreg_path) as sysregs:
        release = "sysreg_xml_a_profile-2026-09"
        for mnemonic, base, read in (
            ("gcspushm", 0xD50B7700, False),
            ("gcspopm", 0xD52B7720, True),
            ("gcspopx", 0xD50877C0, False),
            ("gcspushx", 0xD5087780, False),
            ("gcspopcx", 0xD50877A0, False),
            ("gcsss1", 0xD50B7740, False),
            ("gcsss2", 0xD52B7760, True),
        ):
            instruction = document(sysregs, f"aarch64-{mnemonic}.xml", release)
            access = instruction.find(".//access_mechanism")
            fields = {e.attrib["n"]: int(e.attrib["v"], 2) for e in access.findall("encoding/enc")}
            word = 0xD5000000 | int(read) << 21
            for name, shift in (("op0", 19), ("op1", 16), ("CRn", 12), ("CRm", 8), ("op2", 5)):
                word |= fields[name] << shift
            assert word == base
            semantics = asl(access.find(".//pstext"))
            assert "if !(IsFeatureImplemented(FEAT_GCS) && IsFeatureImplemented(FEAT_AA64)) then Undefined();" in semantics
            if mnemonic == "gcspushm":
                ordered(semantics, "GCSCR_EL1().PUSHMEn", "HFGITR_EL2().nGCSPUSHM_EL1", "elsif GCSEnabled(EL1)")
                assert "GCSCRE0_EL1().PUSHMEn" in semantics
                assert "AArch64_SystemAccessTraptoEL1orEL2(0x18)" in semantics
            elif mnemonic == "gcsss1":
                for el in range(4):
                    assert f"if GCSEnabled(EL{el}) then GCSSS1(X{{64}}(t));" in semantics
            elif mnemonic in ("gcspopm", "gcsss2"):
                for el in range(4):
                    assert f"if GCSEnabled(EL{el}) then X{{64}}(t) = {mnemonic.upper()}(); end;" in semantics
            else:
                assert "elsif PSTATE.EL == EL0 then Undefined();" in semantics
                assert access.findtext("encoding/access_instruction") == mnemonic.upper()
                assert "Rt should be encoded as 0b11111" in asl(instruction)
                assert "The instruction is UNDEFINED" in asl(instruction)
                if mnemonic != "gcspopx":
                    lock = "0" if mnemonic == "gcspushx" else "1"
                    ordered(semantics, "elsif PSTATE.EL == EL0 then Undefined();",
                            f"GetCurrentEXLOCKEN() && !Halted() && PSTATE.EXLOCK == '{lock}'",
                            "EXLOCKException();", "HFGITR_EL2().nGCSEPP",
                            "elsif GCSEnabled(EL1)")
        for el in range(4):
            pointer = document(sysregs, f"aarch64-gcspr_el{el}.xml", release)
            assert any(f.findtext("field_msb") == "2" and f.findtext("field_lsb") == "0"
                       and f.attrib.get("rwtype") == "RES0" for f in pointer.findall(".//field"))

    with tarfile.open(isa_path) as isa:
        release = "isa_a64_xml_a_profile-2026-09"
        ops = {name: " ".join(asl(e) for e in document(isa, name + ".xml", release).iter("pstext"))
               for name in ("bl", "blr", "ret", "blra", "reta", "retasppc_imm", "retasppcr_reg")}
        gate = "IsFeatureImplemented(FEAT_GCS) && GCSPCREnabled(PSTATE.EL)"
        ordered(ops["bl"], gate, "AddGCSRecord(PC64() + 4)", "X{64}(d) = PC64() + 4",
                "BranchTo{64}(PC64() + offset, BranchType_DIRCALL")
        ordered(ops["blr"], "target : bits(64) = X{}(n)", gate, "AddGCSRecord(PC64() + 4)",
                "BTypeNext = '10'", "X{64}(30) = PC64() + 4", "BranchTo{64}(target, BranchType_INDCALL")
        ordered(ops["ret"], "target : bits(64) = X{}(n)", gate, "LoadCheckGCSRecord(target, GCSInstType_PRET)",
                "SetCurrentGCSPointer(GetCurrentGCSPointer() + 8)", "BTypeNext = '00'",
                "BranchTo{64}(target, BranchType_RET")
        ordered(ops["blra"], "AuthIB(target, modifier, auth_then_branch)", gate,
                "AddGCSRecord(PC64() + 4)", "X{64}(30) = PC64() + 4")
        for name, auth_b in (("reta", "AuthIB(target, modifier, auth_then_branch)"),
                             ("retasppc_imm", "AuthIB2(target, modifier, modifier2, auth_then_branch)"),
                             ("retasppcr_reg", "AuthIB2(target, modifier, modifier2, auth_then_branch)")):
            ordered(ops[name], auth_b, gate, "LoadCheckGCSRecord(target, inst_type)",
                    "SetCurrentGCSPointer(GetCurrentGCSPointer() + 8)", "BranchTo{64}(target, BranchType_RET")
        shared = {
            entry.attrib["name"].rsplit("/", 1)[-1]: asl(entry.find("pstext"))
            for entry in document(isa, "shared_pseudocode.xml", "isa_a64_xml_a_profile-2026-09").iter("ps")
        }
    assert "return GCSPCRSelected(el) && GCSEnabled(el)" in shared["GCSPCREnabled"]
    ordered(shared["LoadCheckGCSRecord"], "Mem{64}(ptr, accdesc)",
            "GCSReturnValueCheckEnabled(PSTATE.EL) && (recorded_va != vaddress)",
            "GCSDataCheckException(gcsinst_type)", "return recorded_va")
    for el in range(4):
        register = "GCSCRE0_EL1" if el == 0 else f"GCSCR_EL{el}"
        assert f"when EL{el} => return {register}().RVCHKEN" in shared["GCSReturnValueCheckEnabled"]
    assert "PSTATE.EXLOCK == '0' && PSTATE.EL == target && GetCurrentEXLOCKEN()" in shared["IllegalExceptionReturn"]
    ordered(shared["AddGCSRecord"], "CreateAccDescGCS(MemOp_STORE", "Mem{64}(ptr-8, accdesc) = vaddress",
            "ptr = ptr - 8", "SetCurrentGCSPointer(ptr)")
    ordered(shared["GCSPOPM"], "Mem{64}(ptr, accdesc)", "gcs_entry[1:0] != '00'", "GCSDataCheckException(GCSInstType_POPM)",
            "ptr = ptr + 8", "SetCurrentGCSPointer(ptr)", "return gcs_entry")
    ordered(shared["GCSPOPX"], "Mem{64}(ptr, accdesc)", "recorded_first_dword != Zeros{60}::'1001'",
            "GCSDataCheckException(GCSInstType_POPX)", "Mem{64}(ptr+8, accdesc)", "Mem{64}(ptr+16, accdesc)",
            "Mem{64}(ptr+24, accdesc)", "ptr = ptr + 32", "SetCurrentGCSPointer(ptr)")
    ordered(shared["AddGCSExRecord"], "Mem{64}(ptr-8, accdesc) = lr",
            "Mem{64}(ptr-16, accdesc) = spsr", "Mem{64}(ptr-24, accdesc) = elr",
            "Mem{64}(ptr-32, accdesc) = Zeros{60}::'1001'", "SetCurrentGCSPointer(ptr)")
    ordered(shared["GCSPUSHX"], "spsr : bits(64) = SPSR_ELx()", "AddGCSExRecord(ELR_ELx(), spsr, X{64}(30))",
            "PSTATE.EXLOCK = '0'")
    ordered(shared["CheckGCSExRecord"], "Mem{64}(ptr, accdesc)", "recorded_first_dword != Zeros{60}::'1001'",
            "Mem{64}(ptr+8, accdesc)", "recorded_elr != elr", "Mem{64}(ptr+16, accdesc)",
            "recorded_spsr != spsr", "Mem{64}(ptr+24, accdesc)", "recorded_lr != lr",
            "SetCurrentGCSPointer(ptr)")
    ordered(shared["GCSPOPCX"], "CheckGCSExRecord(ELR_ELx(), spsr, X{64}(30), GCSInstType_POPCX)",
            "PSTATE.EXLOCK = if GetCurrentEXLOCKEN() then '1' else '0'")
    assert "Halted() || Restarting() then return FALSE" in shared["GetCurrentEXLOCKEN"]
    exlock = shared["EXLOCKException"]
    assert "ExceptionSyndrome(Exception_GCSFail)" in exlock
    assert "except.syndrome.iss[23:20] = '0001'" in exlock
    assert "AArch64_TakeException(PSTATE.EL, except" in exlock
    ordered(shared["GCSSS1"], "cmpoperand = incoming_pointer[63:12]::'000000000001'",
            "operand = outgoing_pointer[63:3]::'101'",
            "MemAtomic{64}(incoming_pointer, cmpoperand, operand, accdesc)",
            "if data == cmpoperand", "SetCurrentGCSPointer(incoming_pointer[63:3]::'000')",
            "GCSDataCheckException(GCSInstType_SS1)")
    atomic = shared["CreateAccDescGCSSS1"]
    for field in ("NewAccDesc(AccessType_GCS)", "MemAtomicOp_GCSSS1", "accdesc.atomicop = TRUE",
                  "accdesc.read = TRUE", "accdesc.write = TRUE"):
        assert field in atomic
    for field in ("accdesc.acqsc = FALSE", "accdesc.acqpc = FALSE", "accdesc.relsc = FALSE",
                  "accdesc.tagchecked = FALSE"):
        assert field in shared["NewAccDesc"]
    ordered(shared["MemAtomic"], "AlignmentFault(accdesc, address)",
            "AArch64_TranslateAddress(address, accdesc", "ClearExclusiveByAddress(memaddrdesc.paddress",
            "PhysMemRead{size}(memaddrdesc, accdesc)", "Unpredictable_WRITEFAILEDCAS",
            "PhysMemWrite{size}(memaddrdesc, accdesc, newvalue)")
    assert "accdesc.acctype == AccessType_GCS then return TRUE" in shared["AArch64_UnalignedAccessFaults"]
    ordered(shared["GCSSS2"], "Mem{64}(incoming_pointer, accdesc_ld)",
            "outgoing_value[2:0] == '101'",
            "outgoing_pointer[63:3] = (outgoing_value[63:3]) - 1",
            "outgoing_value = outgoing_pointer[63:12]::'000000000001'",
            "Mem{64}(outgoing_pointer, accdesc_st) = outgoing_value",
            "SetCurrentGCSPointer(incoming_pointer + 8)", "GCSSynchronizationBarrier()",
            "return outgoing_pointer")
    assert "else GCSDataCheckException(GCSInstType_SS2); end;" in shared["GCSSS2"]
    syndrome = shared["GCSDataCheckException"]
    assert "GCSInstType_SS1 => except.syndrome.iss[4:0] = '00100'" in syndrome
    assert "when GCSInstType_SS2 => except.syndrome.iss[4:0] = '00101'; rn_unknown = TRUE" in syndrome
    assert "EL2Enabled() && HCR_EL2().TGE == '1'" in syndrome
    assert "when GCSInstType_POPM => except.syndrome.iss[4:0] = '00001'" in syndrome
    assert "when GCSInstType_POPX => except.syndrome.iss[4:0] = '01001'" in syndrome
    assert "when GCSInstType_POPCX => rn_unknown = TRUE; except.syndrome.iss[4:0] = '01000'" in syndrome
    assert "except.syndrome.iss[9:5] = ThisInstr()[4:0]" in syndrome
    assert re.search(r"Exception_GCSFail\s*=>\s*ec = 0x2D", shared["AArch64_ExceptionClass"])
    trap_syndrome = shared["AArch64_SystemAccessTrapSyndrome"].split("when 0x18 =>", 1)[1].split("when 0x19 =>", 1)[0]
    for field in ("[21:20] = instr[20:19]", "[19:17] = instr[7:5]", "[16:14] = instr[18:16]",
                  "[13:10] = instr[15:12]", "[9:5] = instr[4:0]", "[4:1] = instr[11:8]", "[0] = instr[21]"):
        assert "iss" + field in trap_syndrome
    print("Arm September 2026 ISA and SysReg XML match the seven encodings and ordered ASL transitions")


def prove_transitions():
    raw_pointer, old_destination, record = z3.BitVecs("raw_pointer old_destination record", 64)
    enabled, implemented, push_access, store_ok = z3.Bools("enabled implemented push_access store_ok")
    load_ok = z3.Bools("load_0_ok load_1_ok load_2_ok load_3_ok")
    el = z3.BitVec("el", 2)
    zero_register, popx_canonical = z3.Bools("zero_register popx_canonical")
    pointer = raw_pointer & ~7
    active = z3.And(implemented, enabled)

    push_commits = z3.And(active, push_access, store_ok)
    push_after = z3.If(push_commits, pointer - 8, pointer)
    popm_commits = z3.And(active, load_ok[0], record & 3 == 0)
    popm_after = z3.If(popm_commits, pointer + 8, pointer)
    xt_after = z3.If(z3.And(popm_commits, z3.Not(zero_register)), record, old_destination)

    popx_attempts = [z3.And(active, el != 0, popx_canonical)]
    marker = z3.And(popx_attempts[0], load_ok[0], record == 9)
    popx_attempts.append(marker)
    for previous_ok in load_ok[1:3]:
        popx_attempts.append(z3.And(popx_attempts[-1], previous_ok))
    popx_commits = z3.And(popx_attempts[-1], load_ok[-1])
    popx_after = z3.If(popx_commits, pointer + 32, pointer)

    obligations = [
        (z3.Not(push_access), push_after != pointer),
        (z3.Not(store_ok), push_after != pointer),
        (push_commits, push_after != pointer - 8),
        (z3.Not(enabled), popm_after != pointer),
        (z3.Not(enabled), xt_after != old_destination),
        (zero_register, xt_after != old_destination),
        (record & 3 != 0, popm_after != pointer),
        (z3.Not(load_ok[0]), xt_after != old_destination),
        (el == 0, popx_attempts[0]),
        (z3.Not(popx_canonical), popx_attempts[0]),
        (record != 9, popx_attempts[1]),
        (popx_commits, popx_after != pointer + 32),
        (push_after & 7 != 0,),
        (popm_after & 7 != 0,),
        (popx_after & 7 != 0,),
    ]
    for index, attempted in enumerate(popx_attempts):
        obligations.append((attempted, z3.Not(load_ok[index]), popx_after != pointer))
        for later in popx_attempts[index + 1:]:
            obligations.append((attempted, z3.Not(load_ok[index]), later))
    for clauses in obligations:
        solver = z3.Solver()
        solver.add(*clauses)
        assert solver.check() == z3.unsat, (clauses, solver)
    print(f"{len(obligations)} SMT obligations on commit, destination preservation, alignment, and POPX fault prefixes")


def prove_exception_records():
    pointer = z3.BitVec("exception_pointer", 64)
    el = z3.BitVec("exception_el", 2)
    implemented, enabled, canonical, exlock_en, locked, fgt = z3.Bools(
        "exception_implemented exception_enabled exception_canonical exlock_en locked fgt"
    )
    access_ok = z3.Bools("word_0_access word_1_access word_2_access word_3_access")
    compares = z3.Bools("marker_matches elr_matches spsr_matches lr_matches")
    illegal = z3.Or(z3.Not(implemented), z3.Not(canonical), el == 0)
    obligations = []
    for pop in (False, True):
        exlock_fault = z3.And(z3.Not(illegal), exlock_en, locked == pop)
        fgt_fault = z3.And(z3.Not(illegal), z3.Not(exlock_fault), el == 1, fgt)
        active = z3.And(z3.Not(illegal), z3.Not(exlock_fault), z3.Not(fgt_fault), enabled)
        attempts = [active]
        checks = [z3.And(access_ok[i], compares[i]) if pop else access_ok[i] for i in range(4)]
        for checked in checks[:-1]:
            attempts.append(z3.And(attempts[-1], checked))
        completed = z3.And(attempts[-1], checks[-1])
        new_pointer = z3.If(completed, pointer + (32 if pop else -32), pointer)
        new_lock = z3.If(completed, exlock_en if pop else False, locked)
        obligations.extend([
            (illegal, z3.Or(exlock_fault, fgt_fault, active)),
            (exlock_fault, z3.Or(fgt_fault, active)),
            (fgt_fault, active),
            (z3.Not(enabled), active),
            (completed, new_lock != (exlock_en if pop else False)),
        ])
        for i, attempted in enumerate(attempts):
            faulted = z3.And(attempted, z3.Not(checks[i]))
            obligations.append((faulted, z3.Or(new_pointer != pointer, new_lock != locked)))
            obligations.extend((faulted, later) for later in attempts[i + 1:])
    for clauses in obligations:
        solver = z3.Solver()
        solver.add(*clauses)
        assert solver.check() == z3.unsat, (clauses, solver)
    print(f"{len(obligations)} SMT obligations on exception-record trap priority, transfer prefixes, and state writeback")


def prove_switch_completion():
    pointer, entry, old_xt = z3.BitVecs("incoming_pointer token old_xt", 64)
    enabled, implemented, load_ok, store_ok, discard_xt = z3.Bools(
        "switch_enabled switch_implemented switch_load_ok switch_store_ok discard_xt"
    )
    load_attempt = z3.And(enabled, implemented)
    check_token = z3.And(load_attempt, load_ok)
    data_fault = z3.And(check_token, entry & 7 != 5)
    store_attempt = z3.And(check_token, entry & 7 == 5)
    outgoing = (entry & ~7) - 8
    sealed = (outgoing & ~0xfff) | 1
    sealed_ok = z3.And(store_attempt, store_ok)
    pointer_after = z3.If(sealed_ok, pointer + 8, pointer)
    barrier = sealed_ok
    xt_after = z3.If(z3.And(barrier, z3.Not(discard_xt)), outgoing, old_xt)
    unaffected = z3.And(pointer_after == pointer, z3.Not(barrier), xt_after == old_xt)
    fault = z3.Or(z3.Not(load_ok), data_fault, z3.Not(store_ok))

    obligations = [
        (z3.Not(load_attempt), z3.Or(store_attempt, z3.Not(unaffected))),
        (load_attempt, z3.Not(load_ok), z3.Or(store_attempt, z3.Not(unaffected))),
        (data_fault, z3.Or(store_attempt, z3.Not(unaffected))),
        (store_attempt, z3.Not(store_ok), z3.Not(unaffected)),
        (fault, z3.Not(unaffected)),
        (outgoing != z3.Concat(z3.Extract(63, 3, entry) - 1, z3.BitVecVal(0, 3)),),
        (sealed != z3.Concat(z3.Extract(63, 12, outgoing), z3.BitVecVal(1, 12)),),
        (barrier, z3.Not(store_attempt)),
        (barrier, pointer_after != pointer + 8),
        (barrier, z3.Not(discard_xt), xt_after != outgoing),
        (barrier, discard_xt, xt_after != old_xt),
        (outgoing == pointer, barrier, xt_after != z3.If(discard_xt, old_xt, pointer)),
    ]
    for clauses in obligations:
        solver = z3.Solver()
        solver.add(*clauses)
        assert solver.check() == z3.unsat, (clauses, solver)
    print(f"{len(obligations)} SMT obligations on token validation, resealing, and successful or faulted writeback")


def prove_switch_capability_claim():
    incoming, raw_pointer, observed = z3.BitVecs("incoming raw_pointer observed", 64)
    rt = z3.BitVec("rt", 5)
    enabled, implemented, combined_access, allowed_failed_write = z3.Bools(
        "enabled implemented combined_access allowed_failed_write"
    )
    address = z3.If(rt == 31, z3.BitVecVal(0, 64), incoming)
    pointer = raw_pointer & ~7
    expected = (address & ~0xfff) | 1
    desired = pointer | 5
    permitted = z3.And(enabled, implemented, address & 7 == 0, combined_access)
    matched = observed == expected
    write_reached = z3.And(permitted, z3.Or(matched, allowed_failed_write))
    memory_after = z3.If(write_reached, z3.If(matched, desired, observed), observed)
    pointer_after = z3.If(z3.And(permitted, matched), address & ~7, pointer)
    data_check = z3.And(permitted, z3.Not(matched))

    obligations = [
        (expected != z3.Concat(z3.Extract(63, 12, address), z3.BitVecVal(1, 12)),),
        (desired != z3.Concat(z3.Extract(63, 3, raw_pointer), z3.BitVecVal(5, 3)),),
        (rt == 31, address != 0),
        (z3.Not(enabled), z3.Or(write_reached, data_check, pointer_after != pointer)),
        (address & 7 != 0, permitted),
        (z3.Not(combined_access), z3.Or(write_reached, data_check, pointer_after != pointer)),
        (permitted, matched, z3.Or(memory_after != desired, pointer_after != address)),
        (data_check, z3.Or(memory_after != observed, pointer_after != pointer)),
        (z3.Not(allowed_failed_write), data_check, write_reached),
        (allowed_failed_write, data_check, z3.Not(write_reached)),
        (z3.Extract(63, 56, address) != z3.Extract(63, 56, observed), matched),
        (z3.Extract(63, 56, desired) != z3.Extract(63, 56, raw_pointer),),
        (pointer_after & 7 != 0,),
    ]
    for clauses in obligations:
        proof = z3.Solver()
        proof.add(*clauses)
        assert proof.check() == z3.unsat, (clauses, proof)
    print(f"{len(obligations)} SMT obligations about alignment, access gating, capabilities and pointer commits")


def prove_guarded_branches():
    pointer, target, recorded, pc, old_lr = z3.BitVecs("branch_ptr target recorded pc old_lr", 64)
    enabled, implemented, compare, read_ok, write_ok, capture_lr = z3.Bools(
        "branch_enabled branch_implemented compare read_ok write_ok capture_lr"
    )
    active = z3.And(enabled, implemented)
    link = pc + 4
    captured = z3.If(capture_lr, old_lr, target)
    push = z3.And(active, write_ok)
    branch_call = z3.Or(z3.Not(active), push)
    lr_after = z3.If(branch_call, link, old_lr)
    ptr_after_call = z3.If(push, pointer - 8, pointer)

    compare_fault = z3.And(active, read_ok, compare, recorded != target)
    pop = z3.And(active, read_ok, z3.Not(compare_fault))
    branch_ret = z3.Or(z3.Not(active), pop)
    ptr_after_ret = z3.If(pop, pointer + 8, pointer)
    ret_target = z3.If(active, recorded, target)
    obligations = [
        (active, z3.Not(write_ok), z3.Or(branch_call, lr_after != old_lr, ptr_after_call != pointer)),
        (push, z3.Or(lr_after != link, ptr_after_call != pointer - 8)),
        (branch_call, capture_lr, captured != old_lr),
        (z3.Not(active), z3.Or(z3.Not(branch_call), lr_after != link, ptr_after_call != pointer)),
        (active, z3.Not(read_ok), z3.Or(compare_fault, branch_ret, ptr_after_ret != pointer)),
        (compare_fault, z3.Or(branch_ret, ptr_after_ret != pointer)),
        (pop, z3.Or(z3.Not(branch_ret), ret_target != recorded, ptr_after_ret != pointer + 8)),
        (active, read_ok, z3.Not(compare), z3.Or(z3.Not(pop), ret_target != recorded)),
        (active, read_ok, z3.Not(compare), recorded & 3 != 0, z3.Not(branch_ret)),
        (z3.Not(active), z3.Or(z3.Not(branch_ret), ret_target != target, ptr_after_ret != pointer)),
    ]
    for clauses in obligations:
        solver = z3.Solver()
        solver.add(*clauses)
        assert solver.check() == z3.unsat, (clauses, solver)
    print(f"{len(obligations)} SMT obligations on guarded call commits, return replacement and fault priority")


def verify_qemu(args):
    with tempfile.TemporaryDirectory(prefix="arm64-gcs-stack-") as directory:
        scratch = Path(directory)
        obj, image = scratch / "probe.o", scratch / "probe.elf"
        subprocess.run([args.assembler, "-triple=aarch64-none-elf", "-filetype=obj", str(FIXTURE), "-o", str(obj)], check=True)
        subprocess.run([args.linker, "-Ttext=0x40200000", str(obj), "-o", str(image)], check=True)
        for cpu in ("max", "cortex-a53"):
            log = scratch / f"{cpu}.log"
            run = subprocess.run(
                [args.qemu, "-M", "virt", "-cpu", cpu, "-accel", "tcg,thread=single", "-smp", "1", "-m", "128",
                 "-nographic", "-monitor", "none", "-serial", "none",
                 "-semihosting-config", "enable=on,target=native", "-d", "int", "-D", str(log), "-kernel", str(image)],
                capture_output=True, text=True, timeout=30,
            )
            trace = log.read_text()
            assert run.returncode == 0, (cpu, run.stdout, run.stderr, trace[-2500:])
            if cpu == "max":
                assert "gcs-stack: explicit forms and guarded call/return cases passed" in run.stderr
                for syndrome in ("0x6210dd2e", "0xb6000121", "0xb60003e9", "0x10096000007", "0xb60003e8", "0x10096000047", "0xb6000125", "0xb6000124", "0xb60001a0"):
                    assert syndrome in trace, (cpu, syndrome, trace)
                assert "...with FAR 0x101000" in trace
                assert "...with ESR 0x22/" in trace
                assert "...with FAR 0xffff8" in trace
            else:
                assert "gcs-stack: all seven explicit forms undefined, ordinary call/return passed" in run.stderr
                assert len(re.findall(r"^Taking exception \d+ \[Undefined Instruction\]", trace, re.M)) == 7
            print(f"{cpu}: {run.stderr.strip()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("isa_archive", type=Path)
    parser.add_argument("sysreg_archive", type=Path)
    parser.add_argument("--native", type=Path, help="optional path to the decoded Rust verification executable")
    parser.add_argument("--qemu", default="qemu-system-aarch64")
    parser.add_argument("--assembler", default="llvm-mc")
    parser.add_argument("--linker", default="ld.lld.exe" if os.name == "nt" else "ld.lld")
    parser.add_argument("--skip-qemu", action="store_true")
    args = parser.parse_args()
    verify_xml(args.isa_archive, args.sysreg_archive)
    prove_transitions()
    prove_exception_records()
    prove_switch_completion()
    prove_switch_capability_claim()
    prove_guarded_branches()
    if args.native:
        subprocess.run([str(args.native.resolve())], check=True)
    if not args.skip_qemu:
        verify_qemu(args)


if __name__ == "__main__":
    main()
