// Verify COMPACT byte order and its no-FA64 streaming boundary at EL3.
.arch armv9-a+sme+sve2p2
.text
.global _start

.macro verify lane, store, lanes, increment
    ptrue p7.\lane
    index z1.\lane, #0, #1
    mov z2.d, z1.d
    and z2.\lane, z2.\lane, #1
    cmpne p0.\lane, p7/z, z2.\lane, #0
    compact z0.\lane, p0, z1.\lane
    adr x1, result
    \store {z0.\lane}, p7, [x1]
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
    lsl x4, x2, #1
    add x4, x4, #1
    cmp x2, #(\lanes / 2)
    csel x4, x4, xzr, lo
    cmp x3, x4
    b.ne fail_result
    add x2, x2, #1
    cmp x2, #\lanes
    b.ne .Lloop\@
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
    cbz x25, vector_length_ready
    msr smcr_el3, x0
vector_length_ready:
    isb
    rdvl x0, #1
    cmp x0, #32
    b.ne fail_configuration

    verify s, st1w, 8, 4
    verify d, st1d, 4, 8
    adr x1, vector_result
    mov x0, #4
    hlt #0xf000

    mov x20, #0
    cbz x25, narrow_probe
    mrs x20, id_aa64smfr0_el1
    ubfx x20, x20, #56, #4
narrow_probe:
    mrs x22, id_aa64zfr0_el1
    and x22, x22, #15
    cmp x22, #3
    b.hs narrow_available
    cmp x20, #3
    b.hs narrow_available
    mov x21, #0
narrow_undefined:
    compact z0.b, p0, z1.b
    compact z0.h, p0, z1.h
narrow_done:
    cmp x21, #2
    b.ne fail_result
    adr x1, narrow_rejected
    b print_narrow
narrow_available:
    verify b, st1b, 32, 1
    verify h, st1h, 16, 2
    adr x1, narrow_success
print_narrow:
    mov x0, #4
    hlt #0xf000
    cbz x25, standalone

    mov x21, #0
    smstart sm
    rdvl x0, #1
    cmp x0, #32
    b.ne fail_configuration
streaming_compact:
    compact z0.s, p0, z1.s
    cmp x20, #3
    b.lo stop_streaming
    verify b, st1b, 32, 1
    verify h, st1h, 16, 2
stop_streaming:
    smstop sm
    cmp x20, #3
    b.hs sme2p2
    cbz x21, fail_streaming
    adr x1, baseline_trap
    b success
sme2p2:
    cbnz x21, fail_streaming
    adr x1, newer_success
    b success
standalone:
    adr x1, standalone_sve
success:
    adr x5, exit_success
    b finish

trap:
    mrs x16, elr_el3
    adr x17, narrow_undefined
    cmp x16, x17
    b.lo streaming_trap
    adr x17, narrow_done
    cmp x16, x17
    b.hs streaming_trap
    mrs x17, esr_el3
    lsr x17, x17, #26
    cbnz x17, fail_result
    add x21, x21, #1
    b resume
streaming_trap:
    adr x17, streaming_compact
    cmp x16, x17
    b.ne fail_streaming
    mrs x17, esr_el3
    lsr x17, x17, #26
    cmp x17, #0x1d
    b.ne fail_streaming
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
    b failed
fail_streaming:
    adr x1, unexpected_access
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
vector_result: .asciz "COMPACT .S and .D lane results matched at VL=256\n"
narrow_rejected: .asciz "COMPACT .B and .H trapped without SVE2.2 or SME2.2\n"
narrow_success: .asciz "COMPACT .B and .H lane results matched at VL=256\n"
baseline_trap: .asciz "Baseline streaming COMPACT raised SME access trap\n"
newer_success: .asciz "SME2.2 streaming COMPACT completed\n"
standalone_sve: .asciz "Standalone SVE profile completed without SME\n"
configuration: .asciz "Expected EL3 with VL and SVL of 256 bits\n"
mismatch: .asciz "COMPACT lane mismatch\n"
unexpected_access: .asciz "Unexpected streaming COMPACT access result\n"
.balign 8
exit_success: .quad 0x20026, 0
exit_failure: .quad 0x20026, 1

.bss
.balign 32
result: .space 32
