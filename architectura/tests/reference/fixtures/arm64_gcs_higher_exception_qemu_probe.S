// Real EL2/EL3 vectors, SP banks, authenticated returns and EL1 ERET FGT.
.arch armv8.3-a
.text
.global _start

.equ el1h, 0x3c5
.equ el2t, 0x3c8
.equ el2h, 0x3c9
.equ el3t, 0x3cc
.equ svc_esr, 0x56000000
.equ eret_esr, 0x6a000000

.macro expect_esr register, value
    mrs x0, \register
    ldr x1, =\value
    cmp x0, x1
    b.ne unexpected
.endm

.macro expect_mode register, value
    mrs x0, \register
    and x0, x0, #0x1f
    cmp x0, #\value
    b.ne unexpected
.endm

.macro expect_elr register, label
    mrs x0, \register
    adr x1, \label
    cmp x0, x1
    b.ne unexpected
.endm

.macro expect_sp label
    mov x0, sp
    adr x1, \label
    cmp x0, x1
    b.ne unexpected
.endm

.macro expect_vector offset
    cmp x24, #\offset
    b.ne unexpected
.endm

.macro vectors name, handler
    .balign 2048
\name:
    .set slot\@, 0
    .rept 16
        mov x24, #slot\@
        b \handler
        .balign 128
        .set slot\@, slot\@ + 0x80
    .endr
.endm

_start:
    mov x27, #0                      // The EL3 boot sets this to one.
    mrs x0, id_aa64isar1_el1
    ubfx x0, x0, #4, #8              // APA or API.
    cbnz x0, pauth_present
    mrs x0, S3_0_C0_C6_2             // ID_AA64ISAR2_EL1.APA3.
    ubfx x0, x0, #12, #4
    cbz x0, unexpected
pauth_present:
    mrs x0, id_aa64mmfr0_el1
    ubfx x0, x0, #56, #4             // Require FEAT_FGT.
    cbz x0, unexpected
    mrs x0, CurrentEL
    cmp x0, #12
    b.eq boot_el3
    cmp x0, #8
    b.ne unexpected
    b boot_el2

boot_el3:
    mov x27, #1
    msr spsel, #1
    adr x0, el3_stack_top
    mov sp, x0
    adr x0, el0_stack_top
    msr sp_el0, x0
    adr x0, el2_stack_top
    msr sp_el2, x0
    adr x0, el3_vectors
    msr vbar_el3, x0
    mrs x0, sctlr_el3
    orr x0, x0, #(3 << 30)          // EnIA and EnIB for source EL3.
    msr sctlr_el3, x0
    mov x0, #0xa91
    msr APIAKeyLo_EL1, x0
    msr APIBKeyHi_EL1, x0
    mov x0, #0xb53
    msr APIAKeyHi_EL1, x0
    msr APIBKeyLo_EL1, x0
    isb

    mov x25, #1
    svc #0
el3h_resumed:
    expect_sp el3_stack_top
    adr x0, el3t_body
    pacia x0, sp                    // ERETAA authenticates with the old SP3.
    msr elr_el3, x0
    mov x0, #el3t
    msr spsr_el3, x0
    eretaa
el3t_body:
    expect_sp el0_stack_top
    mov x25, #2
    svc #0
el3t_saved_pc:
    b unexpected

el3_handler:
    expect_esr esr_el3, svc_esr
    expect_sp el3_stack_top
    cmp x25, #1
    b.eq from_el3h
    cmp x25, #2
    b.ne unexpected
    expect_vector 0
    expect_mode spsr_el3, 0xc
    expect_elr elr_el3, el3t_saved_pc

    // Non-secure AArch64 lower ELs, with PAuth register/use and FGT access.
    mrs x0, scr_el3
    bic x0, x0, #(1 << 62)          // NSE = 0.
    ldr x1, =((1 << 0) | (1 << 8) | (1 << 10) | (3 << 16) | (1 << 27))
    orr x0, x0, x1                  // NS, HCE, RW, APK/API, FGTEn.
    msr scr_el3, x0
    isb
    adr x0, el2_from_el3
    pacib x0, sp                    // The handoff authenticates with SP3.
    msr elr_el3, x0
    mov x0, #el2h
    msr spsr_el3, x0
    eretab
from_el3h:
    expect_vector 0x200
    expect_mode spsr_el3, 0xd
    expect_elr elr_el3, el3h_resumed
    eret

el2_from_el3:
    mrs x0, CurrentEL
    cmp x0, #8
    b.ne unexpected
    expect_sp el2_stack_top
boot_el2:
    msr spsel, #1
    adr x0, el2_stack_top
    mov sp, x0
    adr x0, el0_stack_top
    msr sp_el0, x0
    adr x0, el2_vectors
    msr vbar_el2, x0
    ldr x0, =((1 << 31) | (3 << 40)) // AArch64 EL1, API/APK set, NV disabled.
    msr hcr_el2, x0
    mrs x0, sctlr_el2
    orr x0, x0, #(3 << 30)          // EnIA and EnIB for source EL2.
    msr sctlr_el2, x0
    mov x0, #0xa91
    msr APIAKeyLo_EL1, x0
    msr APIBKeyHi_EL1, x0
    mov x0, #0xb53
    msr APIAKeyHi_EL1, x0
    msr APIBKeyLo_EL1, x0
    isb

    mov x25, #3
    svc #0
el2h_resumed:
    expect_sp el2_stack_top
    adr x0, el2t_body
    pacib x0, sp                    // ERETAB authenticates with the old SP2.
    msr elr_el2, x0
    mov x0, #el2t
    msr spsr_el2, x0
    eretab
el2t_body:
    expect_sp el0_stack_top
    mov x25, #4
    svc #0
el2t_saved_pc:
    b unexpected

el2_handler:
    expect_sp el2_stack_top
    cmp x25, #3
    b.eq from_el2h
    cmp x25, #4
    b.eq from_el2t
    cmp x25, #5
    b.eq trapped_eret
    cmp x25, #6
    b.eq trapped_eretaa
    cmp x25, #7
    b.eq trapped_eretab
    b unexpected
from_el2h:
    expect_vector 0x200
    expect_esr esr_el2, svc_esr
    expect_mode spsr_el2, 0x9
    expect_elr elr_el2, el2h_resumed
    eret
from_el2t:
    expect_vector 0
    expect_esr esr_el2, svc_esr
    expect_mode spsr_el2, 0x8
    expect_elr elr_el2, el2t_saved_pc

    adr x0, el1_stack_top
    msr sp_el1, x0
    mrs x0, S3_4_C1_C1_6             // HFGITR_EL2.
    orr x0, x0, #(1 << 51)           // ERET FGT with NV disabled.
    msr S3_4_C1_C1_6, x0
    mrs x0, hcr_el2
    bic x0, x0, #(1 << 41)           // EL1 PAC use would independently trap.
    msr hcr_el2, x0
    isb
    mov x25, #5
    adr x0, boot_el1
    pacia x0, sp                     // Source EL2 PAC remains enabled.
    msr elr_el2, x0
    mov x0, #el1h
    msr spsr_el2, x0
    eretaa

boot_el1:
    expect_sp el1_stack_top
    mov x0, #el1h
    msr spsr_el1, x0
    adr x0, unexpected
    msr elr_el1, x0
    mrs x0, sctlr_el1
    orr x0, x0, #(3 << 30)           // EnIA/EnIB so API=0 is an observable alternative trap.
    msr sctlr_el1, x0
    isb
el1_eret:
    eret
    b unexpected
el1_eretaa:
    eretaa
    b unexpected
el1_eretab:
    eretab
    b unexpected

trapped_eret:
    expect_vector 0x400
    expect_esr esr_el2, eret_esr
    expect_mode spsr_el2, 0x5
    expect_elr elr_el2, el1_eret
    mov x25, #6
    adr x0, el1_eretaa
    msr elr_el2, x0
    eret
trapped_eretaa:
    expect_vector 0x400
    expect_esr esr_el2, (eret_esr+2)
    expect_mode spsr_el2, 0x5
    expect_elr elr_el2, el1_eretaa
    mov x25, #7
    adr x0, el1_eretab
    msr elr_el2, x0
    eret
trapped_eretab:
    expect_vector 0x400
    expect_esr esr_el2, (eret_esr+3)
    expect_mode spsr_el2, 0x5
    expect_elr elr_el2, el1_eretab
    adr x1, passed_el2
    cbz x27, success
    adr x1, passed_el3
success:
    mov x0, #4
    hlt #0xf000
    adr x1, success_exit
    b exit
unexpected:
    adr x1, failed
    mov x0, #4
    hlt #0xf000
    adr x1, failed_exit
exit:
    mov x0, #0x20
    hlt #0xf000

vectors el2_vectors, el2_handler
vectors el3_vectors, el3_handler

.section .rodata
passed_el2: .asciz "higher-eret: EL2 banks, signed return and ERET/A/B FGT passed\n"
passed_el3: .asciz "higher-eret: EL3 and EL2 banks, signed return and ERET/A/B FGT passed\n"
failed: .asciz "higher-eret: unexpected exception, mode, vector or register\n"
.balign 8
success_exit: .quad 0x20026, 0
failed_exit: .quad 0x20026, 1

.bss
.balign 16
.skip 4096
el0_stack_top:
.skip 4096
el1_stack_top:
.skip 4096
el2_stack_top:
.skip 4096
el3_stack_top:
