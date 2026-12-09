// AArch64 Linux SE fixture. Only the result writes and exit use host syscalls.
.text
.global _start

.macro tstart n
    .inst (0xd5233060 | \n)
.endm
.macro ttest n
    .inst (0xd5233160 | \n)
.endm
.macro tcommit
    .inst 0xd503307f
.endm
.macro tcancel imm
    .inst (0xd4600000 | (\imm << 5))
.endm
.macro report name
    mov x0, #1
    adr x1, \name
    mov x2, #(\name\()_end - \name)
    mov x8, #64
    svc #0
.endm
.macro status value
    mov w11, #(\value & 0xFFFF)
    movk w11, #(\value >> 16), lsl #16
    cmp x9, x11
.endm

_start:
    adrp x19, data
    add x19, x19, :lo12:data
    mov x20, #0x55

    tstart 9
    cbnz x9, unexpected_start_abort
    ttest 10
    cmp x10, #1
    b.ne commit_failed
    mov x2, #0x31
    str x2, [x19]
    tstart 12
    cbnz x12, commit_failed
    ttest 10
    cmp x10, #2
    b.ne commit_failed
    mov x3, #0x32
    str x3, [x19, #8]
    mov x20, #0x56
    tcommit
    ttest 10
    cmp x10, #1
    b.ne commit_failed
    ldp x4, x5, [x19]
    cmp x4, x2
    b.ne commit_failed
    cmp x5, x3
    b.ne commit_failed
    tcommit
    ttest 10
    cbnz x10, commit_failed
    ldp x4, x5, [x19]
    cmp x4, #0x31
    b.ne commit_failed
    cmp x5, #0x32
    b.ne commit_failed
    cmp x20, #0x56
    b.ne commit_failed
    report commit_ok

    mov x21, #0xa0000000
    msr nzcv, x21
    mov x24, sp
    tstart 9
    cbnz x9, explicit_rollback
    tstart 12
    cbnz x12, explicit_failed
    mov x20, #0xff
    mov x9, #0xdd
    mov x2, #0x91
    mov x3, #0x92
    stp x2, x3, [x19]
    sub sp, sp, #16
    msr nzcv, xzr
    tcancel 0x8123
    b explicit_failed
explicit_rollback:
    mrs x13, nzcv
    cmp x13, x21
    b.ne explicit_failed
    status 0x18123
    b.ne explicit_failed
    mov x13, sp
    cmp x13, x24
    b.ne explicit_failed
    ttest 10
    cbnz x10, explicit_failed
    ldp x4, x5, [x19]
    cmp x4, #0x31
    b.ne explicit_failed
    cmp x5, #0x32
    b.ne explicit_failed
    cmp x20, #0x56
    b.ne explicit_failed
    report cancel_ok

    mov x21, #0xa0000000
    msr nzcv, x21
    tstart 9
    cbnz x9, fault_rollback
    mov x20, #0xfe
    mov x2, #0x81
    str x2, [x19]
    msr nzcv, xzr
    udf #0
    tcancel 0x0123
    b fault_failed
fault_rollback:
    mrs x13, nzcv
    cmp x13, x21
    b.ne fault_failed
    status 0x80000
    b.ne fault_failed
    ttest 10
    cbnz x10, fault_failed
    ldp x4, x5, [x19]
    cmp x4, #0x31
    b.ne fault_failed
    cmp x5, #0x32
    b.ne fault_failed
    cmp x20, #0x56
    b.ne fault_failed
    report fault_ok
    mov x0, #0
    b exit

unexpected_start_abort:
    // Emit the full little-endian status bytes for model triage.
    str x9, [x19, #16]
    report start_abort
    mov x0, #1
    add x1, x19, #16
    mov x2, #8
    mov x8, #64
    svc #0
    mov x0, #1
    b exit
commit_failed:
    report commit_fail
    mov x0, #2
    b exit
explicit_failed:
    report cancel_fail
    mov x0, #3
    b exit
fault_failed:
    str x9, [x19, #16]
    report fault_fail
    mov x0, #1
    add x1, x19, #16
    mov x2, #8
    mov x8, #64
    svc #0
    mov x0, #4
exit:
    mov x8, #93
    svc #0

commit_ok: .ascii "TME_COMMIT_OK\n"
commit_ok_end:
cancel_ok: .ascii "TME_CANCEL_OK\n"
cancel_ok_end:
fault_ok: .ascii "TME_ERR_ROLLBACK_OK\n"
fault_ok_end:
start_abort: .ascii "TME_START_ABORT_BYTES\n"
start_abort_end:
commit_fail: .ascii "TME_COMMIT_FAIL\n"
commit_fail_end:
cancel_fail: .ascii "TME_CANCEL_FAIL\n"
cancel_fail_end:
fault_fail: .ascii "TME_ERR_ROLLBACK_FAIL_BYTES\n"
fault_fail_end:
.data
.p2align 6
data: .quad 0,0,0
