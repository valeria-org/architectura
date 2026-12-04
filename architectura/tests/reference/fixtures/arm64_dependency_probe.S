// Functional A64 dependency and same-location witness under QEMU.
.text
.global _start

_start:
    adr x0, pointer
    ldr x1, [x0]
    ldr x2, [x1]
    cbz x2, failure

    adr x9, destination
    str x2, [x9]
    ldr x5, [x9]
    cmp x5, #0x11
    b.ne failure

    ldnp x3, x4, [x1]
    cmp x3, #0x11
    b.ne failure
    cmp x4, #0x22
    b.ne failure
    mov x10, #0x33
    str x10, [x9]
    ldr x5, [x9]
    cmp x5, #0x33
    b.ne failure

    adr x1, exit_success
    b finish
failure:
    adr x1, exit_failure
finish:
    mov x0, #0x20
    hlt #0xf000

.rodata
.balign 16
source: .quad 0x11, 0x22
pointer: .quad source
exit_success: .quad 0x20026, 0
exit_failure: .quad 0x20026, 1
.data
.balign 8
destination: .quad 0
