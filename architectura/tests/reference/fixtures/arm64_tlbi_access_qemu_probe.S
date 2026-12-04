// Standalone EL1 TLBI access observations on QEMU virt,virtualization=on.
.arch armv8.4-a
.text
.global _start

.macro report name, value
    mov x19, \value
    .pushsection .rodata
.Lname\@:
    .asciz "\name="
    .popsection
    adr x1, .Lname\@
    mov x0, #4
    hlt #0xf000
    bl print_hex
.endm

.macro observe name, instruction
    adr x1, \instruction
    bl run_el1
    report "\name", x22
.endm

_start:
    adr x0, vectors
    msr vbar_el2, x0
    mov x21, #1 << 31                 // HCR_EL2.RW
    msr hcr_el2, x21
    observe "clear.local", local_tlbi
    orr x0, x21, #1 << 25            // TTLB
    msr hcr_el2, x0
    observe "coarse.local", local_tlbi
    observe "coarse.inner", inner_tlbi
    orr x0, x21, #1 << 54            // TTLBIS
    msr hcr_el2, x0
    observe "scoped.local", local_tlbi
    observe "scoped.inner", inner_tlbi
    mrs x0, id_aa64mmfr2_el1
    ubfx x20, x0, #56, #4            // EVT
    report "evt", x20
    mrs x0, id_aa64isar1_el1
    ubfx x20, x0, #56, #4            // XS
    report "xs", x20
    cbz x20, 1f
    observe "scoped.nxs", nxs_tlbi
1:
    msr hcr_el2, x21
    mrs x0, id_aa64mmfr0_el1
    ubfx x20, x0, #56, #4            // FGT
    report "fgt", x20
    cbz x20, 2f
    mov x0, #1 << 29                 // HFGITR_EL2.TLBIVAE1IS
    msr S3_4_C1_C1_6, x0
    observe "fine.local", local_tlbi
    observe "fine.inner", inner_tlbi
    msr S3_4_C1_C1_6, xzr
2:
    mrs x0, id_aa64mmfr2_el1
    ubfx x20, x0, #24, #4            // NV
    report "nv", x20
    cbz x20, 3f
    orr x0, x21, #1 << 42
    msr hcr_el2, x0
    observe "nested.alle2", nv_tlbi
    observe "nested.local", local_tlbi
3:
    adr x1, exit_block
    mov x0, #0x20
    hlt #0xf000

run_el1:
    msr elr_el2, x1
    mov x0, #0x3c5                   // EL1h with DAIF masked
    msr spsr_el2, x0
    eret

local_tlbi:
    tlbi vae1, x7
    hvc #0
inner_tlbi:
    tlbi vae1is, x7
    hvc #0
nxs_tlbi:
    .inst 0xd5089327                 // TLBI VAE1ISNXS, X7
    hvc #0
nv_tlbi:
    tlbi alle2
    hvc #0

.balign 2048
vectors:
.rept 16
    b exception
    .balign 128
.endr

exception:
    mrs x22, esr_el2
    lsr x0, x22, #26
    cmp x0, #0x16                    // HVC is the successful EL1 return
    csel x22, xzr, x22, eq
    mov x0, #0x3c9                   // EL2h with DAIF masked
    msr spsr_el2, x0
    msr elr_el2, x30
    eret

print_hex:
    adr x1, hex_buffer
    adr x2, hex_digits
    mov x3, #60
1:
    lsr x4, x19, x3
    and x4, x4, #0xf
    ldrb w4, [x2, x4]
    strb w4, [x1], #1
    subs x3, x3, #4
    b.pl 1b
    adr x1, hex_buffer
    mov x0, #4
    hlt #0xf000
    ret

.section .rodata
hex_digits:
    .ascii "0123456789abcdef"
.balign 8
exit_block:
    .quad 0x20026, 0

.data
hex_buffer:
    .asciz "0000000000000000\n"
