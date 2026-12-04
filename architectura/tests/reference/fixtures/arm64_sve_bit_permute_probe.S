// Observe the optional SVE and streaming bit-permute capabilities at EL3.
.arch armv9-a+sme+sve2-bitperm
.text
.global _start

.macro verify lane, gpr, expected, opcode
    dup z1.\lane, \gpr\()13
    dup z2.\lane, \gpr\()14
    mov w15, #\expected
    dup z3.\lane, \gpr\()15
    ptrue p0.\lane
    \opcode z0.\lane, z1.\lane, z2.\lane
    cmpne p1.\lane, p0/z, z0.\lane, z3.\lane
    ptest p0, p1.b
    b.ne fail_result
.endm

.macro verify_lane lane, gpr
    verify \lane, \gpr, 0x15, bext
    verify \lane, \gpr, 0x84, bdep
    verify \lane, \gpr, 0x95, bgrp
.endm

.macro verify_all
    mov w13, #0xb2
    mov w14, #0xd6
    verify_lane b, w
    verify_lane h, w
    verify_lane s, w
    verify_lane d, x
.endm

_start:
    mrs x0, CurrentEL
    cmp x0, #12
    b.ne fail_result
    adr x0, vectors
    msr vbar_el3, x0
    mrs x25, id_aa64pfr1_el1
    ubfx x25, x25, #24, #4
    mov x0, #0x100
    cbz x25, enable_access
    orr x0, x0, #0x1000
enable_access:
    msr cptr_el3, x0
    msr zcr_el3, xzr
    cbz x25, ready
    msr smcr_el3, xzr
ready:
    isb
    mrs x20, id_aa64zfr0_el1
    ubfx x20, x20, #16, #4
    cbnz x20, available
    mov x21, #0
undefined:
    bext z0.b, z1.b, z2.b
    bdep z0.h, z1.h, z2.h
    bgrp z0.d, z1.d, z2.d
undefined_done:
    cmp x21, #3
    b.ne fail_result
    adr x1, disabled
    b success
available:
    verify_all
    adr x1, normal
    mov x0, #4
    hlt #0xf000
    cbz x25, no_sme

    mrs x22, id_aa64smfr0_el1
    ubfx x22, x22, #25, #1
    mov x21, #0
    smstart sm
streaming:
    bext z0.b, z1.b, z2.b
    bdep z0.b, z1.b, z2.b
    bgrp z0.b, z1.b, z2.b
streaming_done:
    cbz x22, no_streaming_feature
    cbnz x21, fail_result
    verify_all
    smstop sm
    adr x1, streaming_available
    b success
no_streaming_feature:
    smstop sm
    cmp x21, #3
    b.ne fail_result
    adr x1, streaming_disabled
    mrs x0, id_aa64smfr0_el1
    tbz x0, #63, success
    mov x0, #4
    hlt #0xf000
    mov x0, #(1 << 31)
    msr smcr_el3, x0
    isb
    smstart sm
    verify_all
    smstop sm
    adr x1, fa64_available
    b success
no_sme:
    adr x1, no_sme_result
success:
    adr x5, exit_success
    b finish

trap:
    mrs x16, elr_el3
    mrs x17, esr_el3
    lsr x17, x17, #26
    adr x18, undefined
    cmp x16, x18
    b.lo streaming_trap
    adr x18, undefined_done
    cmp x16, x18
    b.hs streaming_trap
    cbnz x17, fail_result
    b resume
streaming_trap:
    adr x18, streaming
    cmp x16, x18
    b.lo fail_result
    adr x18, streaming_done
    cmp x16, x18
    b.hs fail_result
    cmp x17, #0x1d
    b.ne fail_result
resume:
    add x21, x21, #1
    add x16, x16, #4
    msr elr_el3, x16
    eret
fail_result:
    adr x1, mismatch
    adr x5, exit_failure
finish:
    mov x0, #4
    hlt #0xf000
    mov x1, x5
    mov x0, #0x20
    hlt #0xf000

.balign 2048
vectors:
    .rept 16
        b trap
        .balign 128
    .endr

.rodata
disabled: .asciz "BDEP, BEXT and BGRP trapped without SVE_BitPerm\n"
normal: .asciz "Non-streaming BDEP, BEXT and BGRP matched all widths\n"
streaming_available: .asciz "Streaming BDEP, BEXT and BGRP matched all widths with SSVE_BitPerm\n"
streaming_disabled: .asciz "Streaming BDEP, BEXT and BGRP trapped without SSVE_BitPerm or FA64\n"
fa64_available: .asciz "Streaming BDEP, BEXT and BGRP matched all widths with FA64 enabled\n"
no_sme_result: .asciz "Standalone SVE_BitPerm completed without SME\n"
mismatch: .asciz "Unexpected SVE BitPerm data or exception\n"
.balign 8
exit_success: .quad 0x20026, 0
exit_failure: .quad 0x20026, 1
