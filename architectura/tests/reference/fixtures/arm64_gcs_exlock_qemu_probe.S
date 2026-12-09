// EL1-only probe of explicit guarded writes and the exception-transition rules.
.arch armv8.3-a
.text
.global _start

.equ exlocken, 0x40
.equ locked_esr, 0xb6100000
.equ el1h, 0x3c5
.equ pushx, 0xd508779f
.equ popcx, 0xd50877bf

.macro syndrome value
    mrs x10, esr_el1
    ldr x11, =\value
    cmp x10, x11
    b.ne unexpected
.endm

.macro saved_lock expected
    mrs x10, spsr_el1
    ubfx x10, x10, #34, #1
    cmp x10, #\expected
    b.ne unexpected
.endm

.macro elr_equals destination
    mrs x10, elr_el1
    adr x11, \destination
    cmp x10, x11
    b.ne unexpected
.endm

// Set EXLOCK through the guarded record path independently of PSTATE restore.
.macro acquire_lock
    mov x0, #1
    msr S3_0_C2_C5_0, x0
    isb
    .inst pushx
    mov x0, #(exlocken | 1)
    msr S3_0_C2_C5_0, x0
    isb
    .inst popcx
.endm

_start:
    mov x26, #0
    adr x0, vectors
    msr vbar_el1, x0
    adr x0, stack_top
    mov sp, x0
    isb
    mrs x0, id_aa64pfr1_el1
    ubfx x0, x0, #44, #4
    cbz x0, unexpected
    mrs x0, sctlr_el1
    orr x0, x0, #(1 << 31)       // EnIA.
    msr sctlr_el1, x0
    mov x0, #0x91
    msr APIAKeyLo_EL1, x0
    msr APIAKeyHi_EL1, x0
    isb

    adr x0, l1
    adr x1, l2
    orr x1, x1, #3
    str x1, [x0]
    ldr x1, =0x40000701
    str x1, [x0, #8]
    adr x1, l2
    adr x2, l3
    orr x3, x2, #3
    str x3, [x1]
    ldr x3, =0x40a00743
    str x3, [x2, #2048]
    msr ttbr0_el1, x0
    mov x0, #0xff
    msr mair_el1, x0
    ldr x0, =0x803520
    msr tcr_el1, x0
    mov x0, #0x97
    msr S3_0_C10_C2_3, x0       // PIR index 1 grants GCS access.
    mov x0, #2
    msr S3_0_C2_C0_3, x0        // TCR2_EL1.PIE.
    dsb sy
    isb
    mrs x0, sctlr_el1
    bic x0, x0, #(3 << 24)
    orr x0, x0, #1
    msr sctlr_el1, x0
    isb
    ldr x0, =0x100020
    msr S3_0_C2_C5_1, x0        // GCSPR_EL1 at the top of a guarded record.

    // Explicit writes succeed before the current EL acquires its lock.
    msr S3_0_C2_C5_0, xzr
    adr x0, unexpected
    msr elr_el1, x0
    elr_equals unexpected
    mov x0, #el1h
    msr spsr_el1, x0
    mrs x10, spsr_el1
    cmp x10, x0
    b.ne unexpected
    mov x0, #exlocken
    msr S3_0_C2_C5_0, x0
    isb
    mov x25, #1
    svc #0
    b unexpected

.balign 2048
vectors:
.rept 16
    b vector
    .balign 128
.endr

vector:
    cmp x25, #1
    b.eq entry_locked
    cmp x25, #2
    b.eq elr_locked
    cmp x25, #3
    b.eq spsr_locked
    cmp x25, #4
    b.eq ordinary_returned
    cmp x25, #5
    b.eq authenticated_returned
    cmp x25, #6
    b.eq illegal_returned
    cmp x25, #7
    b.eq check_entry_lock
    b unexpected

entry_locked:
    syndrome 0x56000000
    saved_lock 0
    mov x25, #7
    svc #0
    b unexpected

check_entry_lock:
    syndrome 0x56000000
    mrs x10, spsr_el1
    tbnz x10, #34, 1f
    orr x26, x26, #1
1:
    acquire_lock
    mov x25, #2
    adr x0, unexpected
attempt_elr:
    msr elr_el1, x0
    b unexpected

elr_locked:
    syndrome locked_esr
    saved_lock 1
    elr_equals attempt_elr
    acquire_lock
    mov x25, #3
    mov x0, #el1h
attempt_spsr:
    msr spsr_el1, x0
    b unexpected

spsr_locked:
    syndrome locked_esr
    saved_lock 1
    elr_equals attempt_spsr
    // Disabling the check admits software writes even with live EXLOCK set.
    msr S3_0_C2_C5_0, xzr
    isb
    adr x0, after_ordinary
    msr elr_el1, x0
    mov x0, #el1h
    msr spsr_el1, x0
    eret

after_ordinary:
    mov x25, #4
    svc #0
    b unexpected

ordinary_returned:
    syndrome 0x56000000
    saved_lock 0               // ERET restored SPSR.EXLOCK=0.
    adr x0, after_authenticated
    pacia x0, sp
    msr elr_el1, x0
    mov x0, #(1 << 34)
    orr x0, x0, #0x3c0
    orr x0, x0, #4
    orr x0, x0, #1
    msr spsr_el1, x0
    eretaa

after_authenticated:
    mov x25, #5
    svc #0
    b unexpected

authenticated_returned:
    syndrome 0x56000000
    mrs x10, spsr_el1
    tbnz x10, #34, 1f          // Arm restores the saved bit even with EXLOCKEN=0.
    orr x26, x26, #2
1:
    // Entry with EXLOCKEN=0 cleared the live bit. Reenable after loading the
    // return registers, so the same-EL return must take the illegal-state path.
    adr x0, illegal_target
    msr elr_el1, x0
    mov x0, #(1 << 34)
    orr x0, x0, #0x3c0
    orr x0, x0, #4
    orr x0, x0, #1
    msr spsr_el1, x0
    mov x0, #exlocken
    msr S3_0_C2_C5_0, x0
    isb
    mov x25, #6
    eret

illegal_target:
    b unexpected               // The instruction must fault before execution.

illegal_returned:
    mrs x10, esr_el1
    lsr x10, x10, #26
    cmp x10, #0x0e             // Illegal Execution state, distinct from EXLOCKException.
    b.ne unexpected
    saved_lock 0               // Illegal return did not restore the programmed bit.
    elr_equals illegal_target
    tbz x26, #0, 1f
    adr x1, missing_entry_exlock
    mov x0, #4
    hlt #0xf000
1:
    tbz x26, #1, 2f
    adr x1, missing_return_exlock
    mov x0, #4
    hlt #0xf000
2:
    adr x1, passed
    mov x0, #4
    hlt #0xf000
    adr x1, success_exit
    b exit

unexpected:
    adr x1, failed
    mov x0, #4
    hlt #0xf000
    adr x1, failed_exit
exit:
    mov x0, #0x20
    hlt #0xf000

.section .rodata
passed: .asciz "gcs-exlock: guarded ELR/SPSR writes and illegal-return syndrome passed\n"
missing_entry_exlock: .asciz "gcs-exlock: PSTATE.EXLOCK clear after same-EL entry\n"
missing_return_exlock: .asciz "gcs-exlock: PSTATE.EXLOCK clear after authenticated return\n"
failed: .asciz "gcs-exlock: unexpected outcome\n"
.balign 8
success_exit: .quad 0x20026, 0
failed_exit: .quad 0x20026, 1

.bss
.balign 16
.skip 4096
stack_top:
.balign 4096
l1: .skip 4096
l2: .skip 4096
l3: .skip 4096
