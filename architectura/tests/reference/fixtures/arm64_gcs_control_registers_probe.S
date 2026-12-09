// Compare the explicit control banks and synchronized EL0 pointer access.
.arch armv8.2-a
.text
.global _start

.macro check_mask mask, reported
    cmp x1, #\mask
    b.eq .Lmask_done\@
    cmn x1, #1                  // Known QEMU unmasked readback.
    b.ne fail
    adr x1, \reported
    mov x0, #4
    hlt #0xf000
.Lmask_done\@:
.endm

_start:
    mrs x0, id_aa64pfr1_el1
    ubfx x0, x0, #44, #4
    cbz x0, fail
    mrs x0, CurrentEL
    cmp x0, #8
    b.eq host
    cmp x0, #4
    b.ne fail
    adr x0, vectors
    msr vbar_el1, x0
    isb

    mov x0, #-1
    msr S3_0_C2_C5_0, x0       // GCSCR_EL1.
    mrs x1, S3_0_C2_C5_0
    check_mask 0x361, qemu_gcscr_res0
    mov x0, #-1
    msr S3_0_C2_C5_2, x0       // GCSCRE0_EL1.
    mrs x1, S3_0_C2_C5_2
    check_mask 0x721, qemu_gcscre0_res0

    mov x0, #1                 // PCRSEL, no other permission bits.
    msr S3_0_C2_C5_0, x0
    isb
    mov x16, #1
    .inst 0xd503251f            // CHKFEAT X16.
    cbz x16, chk_observed
    cmp x16, #1
    b.ne fail
    adr x1, chk_inert
    b report_chk
chk_observed:
    adr x1, chk_cleared
report_chk:
    mov x0, #4
    hlt #0xf000

    msr S3_0_C2_C5_0, xzr
    mov x0, #0x400              // nTR with PCRSEL clear.
    msr S3_0_C2_C5_2, x0
    mov x0, #0x1237
    msr S3_3_C2_C5_1, x0
    adr x0, user
    msr elr_el1, x0
    msr spsr_el1, xzr
    isb
    eret
user:
    mrs x9, S3_3_C2_C5_1
    mov x8, #0x1230
    cmp x8, x9
    b.ne fail
    svc #0
    b fail

host:
    mov x0, #(1 << 34)          // VHE host register aliases.
    orr x0, x0, #(1 << 31)
    msr hcr_el2, x0
    isb
    mov x0, #0x220
    msr S3_5_C2_C5_0, x0        // GCSCR_EL12 -> physical EL1.
    isb
    mov x1, #0x140
    msr S3_0_C2_C5_0, x1        // GCSCR_EL1 -> physical EL2.
    isb
    mrs x2, S3_4_C2_C5_0
    cmp x2, x1
    b.ne fail
    mrs x2, S3_0_C2_C5_0
    cmp x2, x1
    b.ne fail
    mrs x2, S3_5_C2_C5_0
    cmp x2, x0
    b.ne fail
    adr x1, passed_host
    b pass

.balign 2048
vectors:
.rept 16
    b vector
    .balign 128
.endr
vector:
    mrs x0, esr_el1
    lsr x0, x0, #26
    cmp x0, #0x15
    b.ne fail
    adr x1, passed_el1
pass:
    mov x0, #4
    hlt #0xf000
    adr x1, passed
    b finish
fail:
    adr x1, failed
finish:
    mov x0, #0x20
    hlt #0xf000

chk_inert: .asciz "CHKFEAT remained a hint\n"
chk_cleared: .asciz "CHKFEAT observed PCRSEL\n"
qemu_gcscr_res0: .asciz "GCSCR_EL1 all-ones write read back all ones\n"
qemu_gcscre0_res0: .asciz "GCSCRE0_EL1 all-ones write read back all ones\n"
passed_el1: .asciz "EL1 control access and synchronized EL0 read passed\n"
passed_host: .asciz "EL2 VHE control-bank aliases passed\n"
.balign 8
passed: .quad 0x20026, 0
failed: .quad 0x20026, 1
