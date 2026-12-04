// Bare-metal AArch64 semantic probe for QEMU virt and semihosting.
.arch armv8.5-a
.text
.global _start

.macro report name, value
    mov x19, \value
    .pushsection .rodata
.Lname\@:
    .asciz "\name="
    .popsection
    adr x1, .Lname\@
    mov x0, #4                         // SYS_WRITE0
    hlt #0xf000
    bl print_hex
.endm

// The assembler rejects overlapping writeback operands. Repeat each load
// with a distinct destination to observe the value before any aliasing.
// Mode #1 is post-index and mode #3 is pre-index.
.macro overlap_load name, opcode, byte_offset, mode
    .set .Lword\@, (\opcode | ((\byte_offset & 0x1ff) << 12) | (\mode << 10))
    mov x0, x24
    mov x20, xzr
    .inst .Lword\@
    report \name, x0
    report "\name\().trap", x20
    mov x0, x24
    mov x20, xzr
    .inst (.Lword\@ | 1)
    mov x23, x0
    report "\name\().disjoint_value", x1
    report "\name\().disjoint_base", x23
    report "\name\().disjoint_trap", x20
.endm

.macro overlap_store name, opcode, mode
    stp x21, x21, [x24]
    mov x0, x24
    mov x20, xzr
    .inst (\opcode | (8 << 12) | (\mode << 10))
    sub x23, x0, x24
    report "\name\().writeback", x23
    ldp x22, x23, [x24]
    report "\name\().at_base", x22
    report "\name\().at_offset", x23
    report "\name\().trap", x20
.endm

.macro overlap_pair name, word
    // Distinct signed values at the original and updated base locations.
    stp x25, x26, [x24]
    stp x26, x25, [x24, #16]
    mov x0, x24
    mov x1, x21
    mov x20, xzr
    .inst \word
    mov x22, x0
    mov x23, x1
    report "\name\().x0", x22
    report "\name\().x1", x23
    report "\name\().trap", x20
    ldp x22, x23, [x24]
    report "\name\().at_base", x22
    report "\name\().at_base_plus_8", x23
    ldp x22, x23, [x24, #16]
    report "\name\().at_base_plus_16", x22
    report "\name\().at_base_plus_24", x23
.endm

.macro reg_reader name, reg
    mrs x22, \reg
    report \name, x22
.endm

.macro flag_case name, op:vararg
    mov x0, #0xa0000000
    msr nzcv, x0
    mov x0, #0x180
    mov x20, xzr
    \op
    mrs x22, nzcv
    lsr x22, x22, #28
    report \name, x22
    report "\name\().trap", x20
.endm

_start:
    mrs x0, CurrentEL
    cmp x0, #8
    b.eq dczva_el2_probe
    adr x0, vectors
    msr vbar_el1, x0
    mov x0, #(3 << 20)
    msr cpacr_el1, x0
    isb
    mov x24, #0x40410000
    mov x21, #0xa5a5
    movk x21, #0xa5a5, lsl #16
    movk x21, #0xa5a5, lsl #32
    movk x21, #0xa5a5, lsl #48
    mov x22, #0x8180
    movk x22, #0x8382, lsl #16
    movk x22, #0x8584, lsl #32
    movk x22, #0x8786, lsl #48
    stp x22, x21, [x24]

    reg_reader isar0, id_aa64isar0_el1
    reg_reader isar1, id_aa64isar1_el1
    reg_reader mmfr2, id_aa64mmfr2_el1
    mov x20, xzr
    mov x22, xzr
    mrs x22, S3_0_C0_C7_4              // ID_AA64MMFR4_EL1.TLBID[43:40]
    report mmfr4, x22
    report "mmfr4.trap", x20
    reg_reader dczid, dczid_el0
    flag_case subs.borrow, subs xzr, xzr, x0
    flag_case subs.no_borrow, subs xzr, x0, xzr
    flag_case cfinv, cfinv
    flag_case rmif, rmif x0, #7, #5
    flag_case setf8, setf8 w0
    flag_case setf16, setf16 w0
    flag_case axflag, axflag
    flag_case xaflag, xaflag
    flag_case hinte, .inst 0xd5002000
    flag_case pacia171615, .inst 0xdac18bfe
    flag_case pacib171615, .inst 0xdac18ffe
    flag_case autia171615, .inst 0xdac1bbfe
    flag_case autib171615, .inst 0xdac1bffe
    flag_case lda64b, .inst 0xf8bfd300
    flag_case stl64b, .inst 0xf87f9300
    flag_case stl64bv, .inst 0xf860b300
    flag_case stl64bv0, .inst 0xf860a300
    flag_case cfltgt, .inst 0xf6000000
    flag_case flt, .inst 0xd4200010
    flag_case tfltz, .inst 0x76000240
    flag_case ldapro, .inst 0x85806300
    flag_case stlro, .inst 0xe5c00300
    flag_case slbnd, .inst 0xd503271f
    flag_case srls0, .inst 0xd50326df
    flag_case srls1, .inst 0xd50326ff
    .irp opt,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    flag_case dmb_\opt, .inst (0xd50330bf | (\opt << 8))
    flag_case dsb_\opt, .inst (0xd503309f | (\opt << 8))
    flag_case isb_\opt, .inst (0xd50330df | (\opt << 8))
    .endr
    .irp opt,0,1,2,3
    flag_case dsb_nxs_\opt, .inst (0xd503323f | (\opt << 10))
    .endr
    flag_case tlbi_vmalle1is, .inst 0xd508831f
    flag_case tlbi_reserved_rt_local, .inst 0xd5088700
    flag_case tlbi_reserved_rt_ish, .inst 0xd5088300
    flag_case tlbi_vmalle1isnxs, .inst 0xd508931f
    flag_case tlbi_vmalle1os, .inst 0xd508811f
    flag_case tlbi_vmalle1osnxs, .inst 0xd508911f
    flag_case tlbi_rvae1is, .inst 0xd508823f
    flag_case tlbi_rvae1isnxs, .inst 0xd508923f
    flag_case tlbip_vae1is, .inst 0xd5488320
    flag_case tlbip_vae1isnxs, .inst 0xd5489320
    flag_case tlbip_nonpair_selector, .inst 0xd548831f
    flag_case ldap_zr, .inst 0xd9415b1f
    flag_case ldapp_zr, .inst 0xd9417b1f
    flag_case pacm, .inst 0xd50324ff
    flag_case csdb, csdb
    flag_case esb, esb
    flag_case psb, .inst 0xd503223f
    flag_case sevl, sevl
    flag_case wfe_after_sevl, wfe
    flag_case sev, sev

    // Enable stage-1 translation so the zeroed buffer is Normal memory.
    // The second mapping is used to access a separate buffer as Device memory.
    adr x8, dczva_l1
    ldr x9, =0x40000701                 // VA 0x40000000, Normal WB and Inner Shareable
    str x9, [x8, #8]
    ldr x9, =0x40000405                 // VA 0x80000000, Device-nGnRnE and AF set
    str x9, [x8, #16]
    adr x10, tlbi_l2
    orr x9, x10, #3
    str x9, [x8, #24]
    ldr x9, =0x40400701                 // VA 0xc0000000 initially maps PA 0x40400000
    str x9, [x10]
    mov x11, #0x40400000
    mov x9, #0x34
    str x9, [x11]
    mov x11, #0x40600000
    mov x9, #0x56
    str x9, [x11]
    // A second 2 MiB block gives the address and range probes a neighbor.
    ldr x9, =0x40800701
    str x9, [x10, #8]
    mov x11, #0x40800000
    mov x9, #0x78
    str x9, [x11]
    msr ttbr0_el1, x8
    mov x9, #0xff
    msr mair_el1, x9
    ldr x9, =0x803520                    // 32-bit VA, 4 KiB granule, TTBR1 disabled
    msr tcr_el1, x9
    dsb sy
    isb
    mrs x29, sctlr_el1
    orr x9, x29, #1
    msr sctlr_el1, x9
    isb

    // Prime the stage-1 translation, break the mapping, then invalidate.
    // A lookup after DSB/ISB must fault until the new descriptor is installed.
    mov x11, #0xc0000000
    ldr x22, [x11]
    report "tlbi.before", x22
    str xzr, [x10]
    dsb ishst
    lsr x12, x11, #12
    tlbi vae1is, x12
    dsb ish
    isb
    mov x20, xzr
    ldr x22, [x11]
    report "tlbi.broken_trap", x20
    ldr x9, =0x40600701
    str x9, [x10]
    dsb ishst
    isb
    mov x20, xzr
    ldr x22, [x11]
    report "tlbi.after", x22
    report "tlbi.after_trap", x20

    // Repeat through the nXS variant on CPUs that advertise FEAT_XS.
    mrs x9, id_aa64isar1_el1
    ubfx x9, x9, #56, #4
    cbz x9, 3f
    str xzr, [x10]
    dsb ishst
    .inst 0xd508932c                    // TLBI VAE1ISNXS, X12
    dsb ish
    isb
    mov x20, xzr
    ldr x22, [x11]
    report "tlbi.nxs_broken_trap", x20
    ldr x9, =0x40400701
    str x9, [x10]
    dsb ishst
    isb
    mov x20, xzr
    ldr x22, [x11]
    report "tlbi.nxs_after", x22
    report "tlbi.nxs_after_trap", x20
3:

    // At EL1 without TLBID, VMALLE1IS with Rt != 31 can be undefined
    // or act as though Rt were XZR. Observe the lookup after the barrier.
    mrs x9, S3_0_C0_C7_4
    ubfx x9, x9, #40, #4
    cbnz x9, 3f
    str xzr, [x10]
    dsb ishst
    mov x20, xzr
    .inst 0xd508830c                    // TLBI VMALLE1IS, X12
    report "tlbi.reserved_rt_trap", x20
    // Execute the XZR form if this CPU selects the undefined path.
    cbz x20, 2f
    tlbi vmalle1is
2:
    dsb ish
    isb
    mov x20, xzr
    ldr x22, [x11]
    report "tlbi.reserved_rt_lookup_trap", x20
    ldr x9, =0x40400701
    str x9, [x10]
    dsb ishst
    isb
3:

    ldr x23, =0xc0200000
    ldr x22, [x11]
    ldr x22, [x23]
    report "tlbi.neighbor_before", x22
    stp xzr, xzr, [x10]
    dsb ishst
    lsr x12, x11, #12
    tlbi vae1is, x12
    dsb ish
    isb
    mov x20, xzr
    ldr x22, [x11]
    report "tlbi.single_selected_trap", x20
    mov x20, xzr
    ldr x22, [x23]
    report "tlbi.single_neighbor_trap", x20
    report "tlbi.single_neighbor", x22
    tlbi vmalle1is
    dsb ish
    isb
    ldr x9, =0x40400701
    ldr x12, =0x40800701
    stp x9, x12, [x10]
    dsb ishst
    isb

    mrs x9, id_aa64isar0_el1
    ubfx x9, x9, #52, #4
    cmp x9, #2
    b.lo 3f
    ldr x22, [x11]
    ldr x22, [x23]
    stp xzr, xzr, [x10]
    dsb ishst
    ldr x12, =0x00006000000c0000        // TG=4 KiB, SCALE=2, NUM=0, VA=0xc0000000
    mov x20, xzr
    .inst 0xd508822c                    // TLBI RVAE1IS, X12
    report "tlbi.range_instruction_trap", x20
    dsb ish
    isb
    mov x20, xzr
    ldr x22, [x11]
    report "tlbi.range_first_trap", x20
    mov x20, xzr
    ldr x22, [x23]
    report "tlbi.range_second_trap", x20
    ldr x9, =0x40400701
    ldr x12, =0x40800701
    stp x9, x12, [x10]
    dsb ishst
    isb
3:

    // Both observed block sizes fit inside the middle 512 bytes. Keep
    // surrounding bytes initialized so an off-by-one write is visible.
    add x25, x24, #2, lsl #12
    sub x26, x25, #16
    mov x27, #544
1:
    strb w21, [x26], #1
    subs x27, x27, #1
    b.ne 1b
    add x26, x25, #87
    mov x20, xzr
    dc zva, x26
    dsb sy
    report "dczva.trap", x20
    sub x26, x25, #16
    mov x27, #544
    mov x28, xzr
    mov x13, #544
    mov x14, xzr
    mov x15, xzr
1:
    ldrb w9, [x26], #1
    cbnz w9, 2f
    cmp x28, x13
    csel x13, x28, x13, lo
    mov x14, x28
    add x15, x15, #1
2:
    add x28, x28, #1
    cmp x28, x27
    b.lo 1b
    report "dczva.first_zero_plus_16", x13
    report "dczva.last_zero_plus_16", x14
    report "dczva.zero_count", x15

    mov x20, xzr
    ldr x26, =0x80812057
    dc zva, x26
    report "dczva.device_trap", x20
    dsb sy
    msr sctlr_el1, x29
    isb

    ldr x25, =0x8786858483828180
    ldr x26, =0xf7f6f5f4f3f2f1f0
    overlap_pair ldap_x0_x1, 0xd9415800
    overlap_pair ldapp_x0_x1, 0xd9417800
    overlap_pair stlp_x0_x1, 0xd9015800

    overlap_load ldr_x_pre,  0xf8400000, 0, 3
    overlap_load ldr_w_post, 0xb8400000, 8, 1
    overlap_load ldrb_pre,   0x38400000, 1, 3
    overlap_load ldrh_post,  0x78400000, 8, 1
    overlap_load ldrsb_x_pre, 0x38800000, 1, 3
    overlap_load ldrsb_w_post, 0x38c00000, 8, 1
    overlap_load ldrsh_x_post, 0x78800000, 8, 1
    overlap_load ldrsh_w_pre, 0x78c00000, 2, 3
    overlap_load ldrsw_pre,  0xb8800000, 4, 3

    // Rt=31 is ZR and Rn=31 is SP. V0 and X0 are separate banks.
    mov sp, x24
    ldr xzr, [sp], #8
    mov x23, sp
    sub x23, x23, x24
    report "zr_sp.writeback", x23
    mov x0, x24
    ldr d0, [x0], #8
    sub x23, x0, x24
    fmov x22, d0
    report "simd.value", x22
    report "simd.writeback", x23

    overlap_store str_x_pre, 0xf8000000, 3
    overlap_store str_w_post, 0xb8000000, 1
    overlap_store strb_pre, 0x38000000, 3
    overlap_store strh_post, 0x78000000, 1

    ldr x25, =0x8786858483828180
    ldr x26, =0xf7f6f5f4f3f2f1f0
    overlap_pair ldp_base_post,    0xa8c10400 // LDP X0, X1, [X0], #16
    overlap_pair ldp_base_pre,     0xa9c10400 // LDP X0, X1, [X0, #16]!
    overlap_pair ldp_joint,        0xa8c10000 // LDP X0, X0, [X0], #16
    overlap_pair ldp_same,         0xa9400401 // LDP X1, X1, [X0]
    overlap_pair ldnp_same,        0xa8400401 // LDNP X1, X1, [X0]
    overlap_pair ldpsw_base_pre,   0x69c10400 // LDPSW X0, X1, [X0, #8]!
    overlap_pair stp_base_pre,     0xa9810400 // STP X0, X1, [X0, #16]!
    overlap_pair stp_base2_post,   0xa8810001 // STP X1, X0, [X0], #16

    // SCTLR_EL1.DZE=0 traps DC ZVA from EL0. Check the full syndrome,
    // including the Rt field, before returning to the EL1 semihost.
    mrs x0, sctlr_el1
    bic x0, x0, #(1 << 14)
    msr sctlr_el1, x0
    add x7, x24, #87
    adr x0, dczva_el0
    msr elr_el1, x0
    msr spsr_el1, xzr
    eret
dczva_el0:
    dc zva, x7
dczva_unexpected_return:
    .inst 0 // UDF if the cache operation returned from EL0.
dczva_resume:
    report "dczva.el0_esr", x22

exit_probe:
    adr x1, exit_block
    mov x0, #0x20                     // SYS_EXIT_EXTENDED
    hlt #0xf000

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

.balign 2048
vectors:
.rept 16
    b exception
    .balign 128
.endr

exception:
    mrs x18, elr_el1
    adr x17, dczva_el0
    cmp x18, x17
    b.eq dczva_exception
    adr x17, dczva_unexpected_return
    cmp x18, x17
    b.eq dczva_exception
    // Report ESR_EL1.EC plus one, leaving zero for normal completion.
    mrs x20, esr_el1
    lsr x20, x20, #26
    add x20, x20, #1
    add x18, x18, #4
    msr elr_el1, x18
    eret
dczva_exception:
    mrs x22, esr_el1
    mov x18, #5 // EL1h
    msr spsr_el1, x18
    adr x18, dczva_resume
    msr elr_el1, x18
    eret

// With QEMU virtualization enabled the loader enters at EL2. Select TDZ
// and check the syndrome from an EL1 execution of the same instruction.
dczva_el2_probe:
    adr x0, vectors_el2
    msr vbar_el2, x0
    movz x0, #0x9000, lsl #16          // HCR_EL2.RW and TDZ
    msr hcr_el2, x0
    ldr x7, =0x40412057
    adr x0, dczva_el1
    msr elr_el2, x0
    mov x0, #5
    msr spsr_el2, x0
    eret
dczva_el1:
    dc zva, x7
    hvc #0xfe // Unexpected return from the cache operation.

.balign 2048
vectors_el2:
.rept 16
    b dczva_exception_el2
    .balign 128
.endr
dczva_exception_el2:
    mrs x22, esr_el2
    report "dczva.el1_esr", x22
    b exit_probe

.section .rodata
hex_digits:
    .ascii "0123456789abcdef"
.balign 8
exit_block:
    .quad 0x20026, 0                   // ADP_Stopped_ApplicationExit

.data
hex_buffer:
    .asciz "0000000000000000\n"

.bss
.balign 4096
dczva_l1:
    .skip 4096
.balign 4096
tlbi_l2:
    .skip 4096
