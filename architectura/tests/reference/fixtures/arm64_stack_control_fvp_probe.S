// Arm AEM FVP, linked at 0x80200000 and loaded into the sole PE at EL3.
.arch armv8-a
.text
.global _start

.macro phase label
    adr x28, \label
.endm

.macro check reg, expected
    mrs x0, \reg
    mov x1, #\expected
    cmp x0, x1
    b.ne mismatch
.endm

.macro check_sp expected
    mov x0, sp
    mov x1, #\expected
    cmp x0, x1
    b.ne mismatch
.endm

.macro expected_fault opcode, level, esr=0x02000000, pc_delta=0, action=0
    ldr x19, =\esr
    adr x20, .Linsn\@
    add x20, x20, #\pc_delta
    mov x21, #(4 * \level)
    adr x22, .Lreturn\@
    mov x24, #\action
    mov x25, #0
.Linsn\@:
    .inst \opcode
.Lreturn\@:
    cmp x25, #1
    b.ne mismatch
.endm

.macro vector level
    .balign 2048
vectors\level:
    .rept 16
        b handler\level
        .balign 128
    .endr
.endm

.macro handler level
handler\level:
    mrs x2, CurrentEL
    cmp x2, x21
    b.ne mismatch
    mrs x2, esr_el\level
    cmp x2, x19
    b.ne mismatch
    mrs x3, elr_el\level
    cmp x3, x20
    b.ne mismatch
    cbnz x25, mismatch
    mov x25, #1
    .if \level == 2
        cbz x24, .Lresume\@
        mrs x2, hcr_el2
        orr x2, x2, #(1 << 42)      // NV=1, NV1=NV2=0.
        msr hcr_el2, x2
        isb
    .elseif \level == 1
        cbz x24, .Lresume\@
        adr x22, after_el0
        mov x2, #0x3c5
        msr spsr_el1, x2
    .endif
.Lresume\@:
    msr elr_el\level, x22
    eret
.endm

_start:
    phase boot_message
    check CurrentEL, 12
    msr spsel, #1
    adr x0, vectors3
    msr vbar_el3, x0
    mov x0, #0x9000
    mov sp, x0
    mov x0, #0xa000
    msr sp_el0, x0
    mov x0, #0xb000
    msr sp_el2, x0
    phase el3_message
    check sp_el0, 0xa000
    check sp_el2, 0xb000
    .inst 0xd5004ebf               // MSR SPSel, #14: low bit selects SP_EL0.
    check spsel, 0
    check_sp 0xa000
    mov x0, #0xc000
    mov sp, x0
    expected_fault 0xd5384100, 3  // MRS X0, SP_EL0 while SP_EL0 is selected.
    mov x0, #3
    msr spsel, x0
    check spsel, 1
    check_sp 0x9000
    check sp_el0, 0xc000
    mrs x0, scr_el3
    bic x0, x0, #(1 << 62)
    ldr x1, =0x501                // NS, HCE and RW.
    orr x0, x0, x1
    msr scr_el3, x0
    isb
    adr x0, el2
    msr elr_el3, x0
    mov x0, #0x3c9
    msr spsr_el3, x0
    eret

el2:
    phase el2_message
    check CurrentEL, 8
    check_sp 0xb000
    adr x0, vectors2
    msr vbar_el2, x0
    mov x0, #(1 << 31)             // RW, no NV initially.
    msr hcr_el2, x0
    isb
    expected_fault 0xd53e4100, 2   // EL2 cannot directly read SP_EL2.
    mov x0, #0xd000
    msr sp_el1, x0
    check sp_el1, 0xd000
    mrs x27, id_aa64mmfr2_el1
    ubfx x27, x27, #24, #4         // FEAT_NV.
    adr x0, el1
    msr elr_el2, x0
    mov x0, #0x3c5
    msr spsr_el2, x0
    eret

el1:
    phase el1_message
    check CurrentEL, 4
    check_sp 0xd000
    adr x0, vectors1
    msr vbar_el1, x0
    isb
    expected_fault 0xd53c4100, 1   // EL1 SP_EL1 access without NV.
    msr spsel, xzr
    check spsel, 0
    check_sp 0xc000
    expected_fault 0xd5184100, 1   // MSR SP_EL0 while selected.
    .inst 0xd5004fbf               // MSR SPSel, #15: select SP_EL1.
    check spsel, 1
    check_sp 0xd000
    check sp_el0, 0xc000
    adr x0, el0
    msr elr_el1, x0
    mov x0, #0x3c0
    msr spsr_el1, x0
    eret

el0:
    phase el0_message
    check_sp 0xc000
    expected_fault 0xd5384240, 1   // CurrentEL unavailable at EL0.
    expected_fault 0xd5384200, 1   // SPSel unavailable at EL0.
    expected_fault 0xd50041bf, 1   // Immediate SPSel unavailable at EL0.
    expected_fault 0xd4000001, 1, 0x56000000, 4, 1
    b mismatch

after_el0:
    adr x1, ordinary_success
    mov x0, #4
    hlt #0xf000
    cbz x27, no_nv
    phase nv_message
    expected_fault 0xd40008e2, 2, 0x5a000047, 4, 1 // HVC #0x47.
    check CurrentEL, 8
    expected_fault 0xd53c4111, 2, 0x62311223       // MRS X17, SP_EL1.
    expected_fault 0xd51c411f, 2, 0x623113e2       // MSR SP_EL1, XZR.
    adr x1, nv_success
    b passed
no_nv:
    adr x1, nv_unavailable
passed:
    mov x0, #4
    hlt #0xf000
    adr x1, success
    b finish

mismatch:
    adr x1, failure_message
    mov x0, #4
    hlt #0xf000
    mov x1, x28
    mov x0, #4
    hlt #0xf000
    adr x1, failure
finish:
    mov x0, #0x20
    hlt #0xf000
    b .

handler 1
handler 2
handler 3
.ltorg
vector 1
vector 2
vector 3

.rodata
boot_message: .asciz "at reset\n"
el3_message: .asciz "EL3 ordinary stack banks\n"
el2_message: .asciz "EL2 ordinary stack banks\n"
el1_message: .asciz "EL1 ordinary stack banks\n"
el0_message: .asciz "EL0 stack banks and access faults\n"
nv_message: .asciz "EL1 nested stack access routing\n"
ordinary_success: .asciz "A64 stack control matched CurrentEL, SPSel, SP banks and EL0 faults\n"
nv_success: .asciz "A64 stack control matched NV CurrentEL and SP_EL1 trap ESR/ELR\n"
nv_unavailable: .asciz "A64 stack control skipped optional NV checks: FEAT_NV absent\n"
failure_message: .asciz "Unexpected A64 stack control behavior: "
.balign 8
success: .quad 0x20026, 0
failure: .quad 0x20026, 1
