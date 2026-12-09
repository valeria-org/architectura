// AArch64 SE replay. Two contexts share one address space using clone.
// Synchronization flags occupy separate lines and are touched outside TME.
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
.macro put name
    mov x0, #1
    adr x1, \name
    mov x2, #(\name\()_end - \name)
    mov x8, #64
    svc #0
.endm
.macro write_phase base, value
    mov w12, #\value
    stlr w12, [\base]
.endm
.macro wait_phase base, value, fail
    mov w12, #\value
    mov w14, #0x40000
.Lwait\@:
    ldar w13, [\base]
    cmp w13, w12
    b.eq .Lwait_done\@
    subs w14, w14, #1
    b.ne .Lwait\@
    b \fail
.Lwait_done\@:
.endm
.macro spin count
    mov w14, #\count
.Lspin\@:
    subs w14, w14, #1
    b.ne .Lspin\@
.endm
.macro ptr reg, object
    adrp \reg, \object
    add \reg, \reg, :lo12:\object
.endm

_start:
    ptr x19, line_a
    ptr x21, line_b
    ptr x22, command
    ptr x23, ack
    ptr x24, done
    ptr x25, peer_status
    ptr x1, child_stack_end
    // CLONE_THREAD | CLONE_SIGHAND | CLONE_VM.
    movz x0, #0x0900
    movk x0, #1, lsl #16
    mov x2, #0
    mov x3, #0
    mov x4, #0
    mov x8, #220
    svc #0
    cbz x0, peer
    tbnz x0, #63, clone_failed
    put clone_ok

    write_phase x22, 1
    wait_phase x23, 1, sync_failed
    mov x20, #0x56
parent_overlap_start:
    tstart 9
    cbnz x9, overlap_aborted
    mov x20, #0xff
parent_overlap_read:
    ldr x10, [x19]
    cbnz x10, overlap_too_late
    spin 0x4000
    // This write would make the candidate non-serializable after the peer's
    // overwrite if execution were allowed to reach commit.
    mov x11, #0x41
parent_overlap_store:
    str x11, [x19]
parent_overlap_commit:
    tcommit
    b overlap_failed
overlap_too_late:
    tcancel 0x7ffe
    b overlap_failed
overlap_aborted:
    movz x11, #0x8000
    movk x11, #2, lsl #16
    cmp x9, x11
    b.ne overlap_failed
    cmp x20, #0x56
    b.ne overlap_failed
    wait_phase x24, 1, sync_failed
    ldr x10, [x19]
    cmp x10, #0x66
    b.ne overlap_failed
    ttest 10
    cbnz x10, overlap_failed
    put overlap_ok

    write_phase x22, 2
    wait_phase x23, 2, sync_failed
parent_disjoint_start:
    tstart 9
    cbnz x9, disjoint_failed
    mov x10, #0x44
parent_disjoint_store:
    str x10, [x19]
    ldr x11, [x19]
    cmp x11, x10
    b.ne disjoint_bad_forwarding
    ttest 10
    cmp x10, #1
    b.ne disjoint_bad_forwarding
    spin 0x4000
parent_disjoint_commit:
    tcommit
    ttest 10
    cbnz x10, disjoint_failed
    wait_phase x24, 2, sync_failed
    ldr x10, [x25]
    cbnz x10, disjoint_failed
    ldr x10, [x19]
    cmp x10, #0x44
    b.ne disjoint_failed
    ldr x10, [x21]
    cmp x10, #0x99
    b.ne disjoint_failed
    put disjoint_ok
    mov x0, #0
    b exit_group

disjoint_bad_forwarding:
    tcancel 0x7ffd
    b disjoint_failed

peer:
    wait_phase x22, 1, sync_failed
    write_phase x23, 1
    spin 0x800
    mov x11, #0x66
peer_overlap_store:
    str x11, [x19]
    write_phase x24, 1
    wait_phase x22, 2, sync_failed
    write_phase x23, 2
    spin 0x800
peer_disjoint_start:
    tstart 9
    cbnz x9, peer_disjoint_done
    mov x10, #0x99
peer_disjoint_store:
    str x10, [x21]
    ttest 10
    cmp x10, #1
    b.ne peer_wrong_depth
    // Keep the worker active long enough for the logged overlap to be clear.
    spin 0x100
peer_disjoint_commit:
    tcommit
    ttest 10
    cbz x10, peer_disjoint_done
    mov x9, #0xffff
    b peer_disjoint_done
peer_wrong_depth:
    tcancel 0x7ffc
    b disjoint_failed
peer_disjoint_done:
    str x9, [x25]
    write_phase x24, 2
    mov x0, #0
    mov x8, #93
    svc #0

clone_failed:
    mov x9, x0
    put clone_fail
    mov x10, x9
    bl print_hex
    mov x0, #1
    b exit_group
sync_failed:
    put sync_fail
    mov x0, #2
    b exit_group
overlap_failed:
    put overlap_fail
    mov x10, x9
    bl print_hex
    mov x0, #3
    b exit_group
disjoint_failed:
    put disjoint_fail
    mov x10, x9
    bl print_hex
    ldr x10, [x25]
    bl print_hex
    mov x0, #4
exit_group:
    mov x8, #94
    svc #0

print_hex:
    // Used only on failure, from the failing PE immediately before exit.
    ptr x5, hex_line
    adr x6, digits
    mov x7, #60
.Lhex:
    lsr x11, x10, x7
    and x11, x11, #15
    ldrb w11, [x6, x11]
    strb w11, [x5], #1
    subs x7, x7, #4
    b.pl .Lhex
    mov x0, #1
    ptr x1, hex_line
    mov x2, #17
    mov x8, #64
    svc #0
    ret

.section .rodata
clone_ok: .ascii "TME_SHARED_CLONE_OK\n"
clone_ok_end:
overlap_ok: .ascii "TME_SHARED_OVERLAP_MEM_RTRY_ROLLBACK_OK\n"
overlap_ok_end:
disjoint_ok: .ascii "TME_SHARED_DISJOINT_BOTH_COMMIT_OK\n"
disjoint_ok_end:
clone_fail: .ascii "TME_SHARED_CLONE_FAIL\n"
clone_fail_end:
sync_fail: .ascii "TME_SHARED_SYNC_FAIL\n"
sync_fail_end:
overlap_fail: .ascii "TME_SHARED_OVERLAP_FAIL (TSTART status)\n"
overlap_fail_end:
disjoint_fail: .ascii "TME_SHARED_DISJOINT_FAIL (parent/peer status)\n"
disjoint_fail_end:
digits: .ascii "0123456789abcdef"

.data
.p2align 6
line_a: .quad 0
.p2align 6
line_b: .quad 0
.p2align 6
command: .word 0
.p2align 6
ack: .word 0
.p2align 6
done: .word 0
.p2align 6
peer_status: .quad -1
.p2align 6
hex_line: .ascii "0000000000000000\n"

.bss
.p2align 12
child_stack:
    .skip 0x4000
child_stack_end:
