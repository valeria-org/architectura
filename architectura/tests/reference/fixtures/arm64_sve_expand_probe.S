// Observe EXPAND lane order and the SVE2.2/SME2.2 decode and streaming rules.
.arch armv9-a+sme+sve2p2
.text
.global _start

.macro verify lane, store, lanes, increment
    ptrue p6.\lane
    index z1.\lane, #0, #1
    mov z2.d, z1.d
    and z2.\lane, z2.\lane, #1
    cmpne p7.\lane, p6/z, z2.\lane, #0
    add z1.\lane, z1.\lane, #1
    expand z1.\lane, p7, z1.\lane
    adr x1, result
    \store {z1.\lane}, p6, [x1]
    mov x2, #0
.Lloop\@:
    .if \increment == 1
        ldrb w3, [x1], #1
    .elseif \increment == 2
        ldrh w3, [x1], #2
    .elseif \increment == 4
        ldr w3, [x1], #4
    .else
        ldr x3, [x1], #8
    .endif
    lsr x4, x2, #1
    add x4, x4, #1
    tst x2, #1
    csel x4, x4, xzr, ne
    cmp x3, x4
    b.ne fail_result
    add x2, x2, #1
    cmp x2, #\lanes
    b.ne .Lloop\@
.endm

.macro verify_all
    verify b, st1b, 32, 1
    verify h, st1h, 16, 2
    verify s, st1w, 8, 4
    verify d, st1d, 4, 8
.endm

_start:
    mrs x0, CurrentEL
    cmp x0, #12
    b.ne fail_configuration
    adr x0, vectors
    msr vbar_el3, x0
    mrs x25, id_aa64pfr1_el1
    ubfx x25, x25, #24, #4
    mov x0, #0x100
    cbz x25, enable_access
    orr x0, x0, #0x1000
enable_access:
    msr cptr_el3, x0
    mov x0, #1
    msr zcr_el3, x0
    mov x20, #0
    cbz x25, vector_length_ready
    msr smcr_el3, x0
    mrs x20, id_aa64smfr0_el1
    ubfx x20, x20, #56, #4
vector_length_ready:
    isb
    rdvl x0, #1
    cmp x0, #32
    b.ne fail_configuration
    mrs x22, id_aa64zfr0_el1
    and x22, x22, #15
    cmp x22, #3
    b.hs available
    cmp x20, #3
    b.hs available
    mov x21, #0
unimplemented:
    expand z0.b, p7, z1.b
    expand z0.h, p7, z1.h
    expand z0.s, p7, z1.s
    expand z0.d, p7, z1.d
undefined_done:
    cmp x21, #4
    b.ne fail_result
    adr x1, rejected
    b success
available:
    verify_all
    adr x1, non_streaming_result
    mov x0, #4
    hlt #0xf000
    cbz x25, standalone

    mov x21, #0
    smstart sm
    rdvl x0, #1
    cmp x0, #32
    b.ne fail_configuration
streaming_expand:
    expand z0.s, p7, z1.s
    cmp x20, #3
    b.lo stop_streaming
    verify_all
stop_streaming:
    smstop sm
    cmp x20, #3
    b.hs sme2p2
    cbz x21, fail_result
    adr x1, streaming_rejected
    b success
sme2p2:
    cbnz x21, fail_result
    adr x1, streaming_result
    b success
standalone:
    adr x1, standalone_sve
success:
    adr x5, exit_success
    b finish

trap:
    mrs x16, elr_el3
    mrs x17, esr_el3
    lsr x17, x17, #26
    adr x18, unimplemented
    cmp x16, x18
    b.lo streaming_trap
    adr x18, undefined_done
    cmp x16, x18
    b.hs streaming_trap
    cbnz x17, fail_result
    add x21, x21, #1
    b resume
streaming_trap:
    adr x18, streaming_expand
    cmp x16, x18
    b.ne fail_result
    cmp x17, #0x1d
    b.ne fail_result
    mov x21, #1
resume:
    add x16, x16, #4
    msr elr_el3, x16
    eret

fail_configuration:
    adr x1, configuration
    b failed
fail_result:
    adr x1, mismatch
failed:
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
rejected: .asciz "All EXPAND widths trapped without SVE2.2 or SME2.2\n"
non_streaming_result: .asciz "Non-streaming EXPAND matched all four widths at VL=256\n"
streaming_rejected: .asciz "SVE2.2 streaming EXPAND raised SME access trap\n"
streaming_result: .asciz "SME2.2 streaming EXPAND matched all four widths at SVL=256\n"
standalone_sve: .asciz "Standalone SVE profile completed without SME\n"
configuration: .asciz "Expected EL3 with VL and SVL of 256 bits\n"
mismatch: .asciz "Unexpected EXPAND data or exception\n"
.balign 8
exit_success: .quad 0x20026, 0
exit_failure: .quad 0x20026, 1

.bss
.balign 32
result: .space 32
