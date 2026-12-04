// Inspect precise LD1/ST1 faults through EL1 Normal and Device page mappings.
.arch armv8-a
.text
.global _start

.macro table_pointer parent, child
    adr x0, \child
    orr x0, x0, #3
    adr x1, \parent
    str x0, [x1]
.endm

.macro map_page index, backing, attributes
    adr x0, \backing
    mov x1, #\attributes
    orr x0, x0, x1
    adr x1, l3
    str x0, [x1, #(8 * \index)]
.endm

.macro report reg
    mov x19, \reg
    bl print_hex
.endm

_start:
    mrs x0, CurrentEL
    cmp x0, #12
    b.ne 1f
    msr cptr_el3, xzr
    mov x0, #0x501               // SCR_EL3.NS, HCE, RW.
    msr scr_el3, x0
    mrs x0, id_aa64pfr0_el1
    ubfx x0, x0, #8, #4          // EL2.
    cbz x0, 0f
    adr x0, start_el2
    msr elr_el3, x0
    mov x0, #0x3c9
    msr spsr_el3, x0
    eret
0:
    adr x0, start_el1
    msr elr_el3, x0
    mov x0, #0x3c5
    msr spsr_el3, x0
    eret
1:
    cmp x0, #8
    b.ne start_el1

start_el2:
    mov x0, #(1 << 31)
    msr hcr_el2, x0              // AArch64 EL1, stage 2 disabled.
    msr cptr_el2, xzr
    adr x0, start_el1
    msr elr_el2, x0
    mov x0, #0x3c5
    msr spsr_el2, x0
    eret

start_el1:
    adr x0, vectors
    msr vbar_el1, x0
    mov x0, #0x300000
    msr cpacr_el1, x0
    table_pointer l0, l1
    table_pointer l1, l2
    table_pointer l2, l3
    map_page 0, normal_backing, 0x703
    map_page 1, device_backing, 0x707
    map_page 2, readonly_backing, 0x787
    // Code, tables and output use a Normal identity mapping.
    adr x0, _start
    lsr x0, x0, #30
    lsl x1, x0, #30
    mov x2, #0x701
    orr x1, x1, x2
    adr x2, l1
    str x1, [x2, x0, lsl #3]
    adr x0, l0
    msr ttbr0_el1, x0
    mov x0, #0xff                // AttrIndx 0 Normal WB, index 1 Device-nGnRnE.
    msr mair_el1, x0
    ldr x0, =0x00b5903510       // 48-bit lower VA, 4 KiB, EPD1 set.
    msr tcr_el1, x0
    dsb sy
    isb
    tlbi vmalle1
    dsb sy
    isb
    mrs x27, sctlr_el1
    bic x27, x27, #2             // Default SCTLR_EL1.A off.
    bic x27, x27, #(3 << 24)     // Little endian.
    bic x27, x27, #(1 << 19)
    orr x27, x27, #1             // MMU enabled.
    orr x27, x27, #4             // Data cache enabled.
    adr x25, cases
    adr x26, cases_end
    mov x28, #0
    mov x17, #0

next_case:
    ldp x14, x15, [x25], #16
    mov x0, x27
    tbz x15, #1, 0f
    orr x0, x0, #2
0:
    msr sctlr_el1, x0
    isb
    mov x2, x14
    mov x20, #0
    mov x21, #0
    movi v0.16b, #0x5a
    mov x17, #1
    tbnz x15, #0, 1f
    ld1 {v0.d}[0], [x2], #8
    b 2f
1:
    st1 {v0.d}[0], [x2], #8
2:
    mov x17, #0
    sub x22, x2, x14
    report x28
    report x20
    report x21
    report x22
    add x28, x28, #1
    cmp x25, x26
    b.ne next_case
    adr x1, exit_block
    mov x0, #0x20
    hlt #0xf000

.balign 2048
vectors:
.rept 16
    b exception
    .balign 128
.endr

exception:
    mrs x20, esr_el1
    mrs x21, far_el1
    cbz x17, fatal
    mrs x0, elr_el1
    add x0, x0, #4
    msr elr_el1, x0
    eret

fatal:
    report x20
    report x21
    adr x1, error_exit
    mov x0, #0x20
    hlt #0xf000

print_hex:
    adr x1, output
    adr x8, digits
    mov x9, #60
1:
    lsr x11, x19, x9
    and x11, x11, #0xf
    ldrb w11, [x8, x11]
    strb w11, [x1], #1
    subs x9, x9, #4
    b.pl 1b
    adr x1, output
    mov x0, #4
    hlt #0xf000
    ret

.section .rodata
.balign 8
cases:
    .quad 0x20,   0              // Aligned Normal control.
    .quad 0x21,   0              // Unaligned Normal with A=0.
    .quad 0x1008, 0              // Aligned Device.
    .quad 0x1009, 0              // Unaligned Device, both ends in one page.
    .quad 0x0ffc, 0              // Normal to Device crossing, load.
    .quad 0x0ffc, 1              // Normal to Device crossing, store.
    .quad 0x2001, 1              // Simultaneous Device and read-only mapping.
    .quad 0x2008, 1              // Read-only Device permission fault control.
    .quad 0x3001, 0              // Translation fault, A=0.
    .quad 0x3001, 2              // Early alignment fault, A=1.
cases_end:
digits: .ascii "0123456789abcdef"
.balign 8
exit_block: .quad 0x20026, 0
error_exit: .quad 0x20026, 1

.data
output: .asciz "0000000000000000\n"
.balign 4096
l0: .zero 4096
l1: .zero 4096
l2: .zero 4096
l3: .zero 4096
normal_backing: .zero 4096
device_backing: .zero 4096
readonly_backing: .zero 4096
