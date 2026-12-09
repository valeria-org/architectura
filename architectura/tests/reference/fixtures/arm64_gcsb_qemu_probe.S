// Test GCSB retirement on GCS-present and GCS-absent QEMU profiles.
// The TCG barrier is stronger than the architectural guarded-scope relation.
.arch armv8-a
.text
.global _start

.equ gcsb_word, 0xd503227f

_start:
    mrs x0, CurrentEL
    cmp x0, #4
    b.ne unexpected
    adr x0, vectors
    msr vbar_el1, x0
    isb
    mrs x0, id_aa64pfr1_el1
    ubfx x19, x0, #44, #4      // FEAT_GCS
    cbz x19, run_hint
    msr S3_0_C2_C5_0, xzr     // GCSCR_EL1, leave the current GCS disabled.
    isb
run_hint:
    mov x20, #0x5a5
    cmp x20, x20
    .inst gcsb_word
    b.ne unexpected
    csdb
    b.ne unexpected
    cmp x20, #0x5a5
    b.ne unexpected
    cbz x19, absent
    mrs x0, S3_0_C2_C5_0
    tbnz x0, #0, unexpected   // GCSCR_EL1.PCRSEL remains clear.
    adr x1, present_message
    b pass
absent:
    adr x1, absent_message
pass:
    mov x0, #4
    hlt #0xf000
    adr x1, success_exit
    b exit

.balign 2048
vectors:
.rept 16
    b unexpected
    .balign 128
.endr

unexpected:
    adr x1, failure_message
    mov x0, #4
    hlt #0xf000
    adr x1, failure_exit
exit:
    mov x0, #0x20
    hlt #0xf000
    b .

.balign 8
success_exit: .quad 0x20026, 0
failure_exit: .quad 0x20026, 1
present_message: .asciz "gcsb: feature present, guarded stack disabled\n"
absent_message: .asciz "gcsb: feature absent, hint retired\n"
failure_message: .asciz "gcsb: unexpected result or exception\n"
