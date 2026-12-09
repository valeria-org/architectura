// Verify the standard NZCV conversion of both FlagM2 instructions.
.text
.global _start
_start:
    mov x8, #0
    adr x10, axflag_nzcv
    adr x11, xaflag_nzcv
check_flags:
    lsl x1, x8, #28
    msr nzcv, x1
    .inst 0xd500405f                // AXFLAG
    mrs x2, nzcv
    ldrb w3, [x10, x8]
    cmp x2, x3, lsl #28
    b.ne fail

    msr nzcv, x1
    .inst 0xd500403f                // XAFLAG
    mrs x2, nzcv
    ldrb w3, [x11, x8]
    cmp x2, x3, lsl #28
    b.ne fail
    add x8, x8, #1
    cmp x8, #16
    b.ne check_flags

    adr x1, passed
    mov x0, #4                     // SYS_WRITE0
    hlt #0xf000
    adr x1, success_exit
    b exit
fail:
    adr x1, failed
    mov x0, #4
    hlt #0xf000
    adr x1, failed_exit
exit:
    mov x0, #0x20                  // SYS_EXIT_EXTENDED
    hlt #0xf000

.section .rodata
axflag_nzcv: .byte 0, 4, 2, 4, 4, 4, 6, 4, 0, 4, 2, 4, 4, 4, 6, 4
xaflag_nzcv: .byte 8, 8, 2, 2, 3, 3, 6, 6, 8, 8, 2, 2, 3, 3, 6, 6
passed: .asciz "FlagM2: AXFLAG/XAFLAG standard NZCV passed for all inputs\n"
failed: .asciz "FlagM2: unexpected AXFLAG/XAFLAG NZCV result\n"
.balign 8
success_exit: .quad 0x20026, 0
failed_exit: .quad 0x20026, 1
