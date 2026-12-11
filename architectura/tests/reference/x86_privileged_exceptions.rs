//! Concrete SDM privilege and exception rules of the x86 system instructions a
//! user-mode program can execute to provoke a fault: MOV to/from CR and DR,
//! RDTSC under CR4.TSD, SLDT/STR/SMSW under CR4.UMIP, RDMSR/WRMSR,
//! XGETBV/XSETBV, CLTS/LMSW, and the VMREAD/VMWRITE status flags. (RDTSCP
//! shares RDTSC's check, but its acquire fence is a lift this backend refuses;
//! `system_state_opaque_parity` pins its check-then-fence order.)
//!
//! CPL is CS.RPL in 64-bit mode (CS = 0x10 is ring 0, 0x33 ring 3); in the
//! 16-bit mode it is 0 in real-address mode and 3 in virtual-8086 mode.

use architectura::reference::{
    BitVector, ChoiceEnvironment, ConcreteEnvironment, EnvironmentError, FloatingPointEnvironment,
    FloatingPointRequest, MemoryEnvironment, OpaqueEnvironment, OpaqueInvocation,
    ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig, ReferenceExecution,
    RegisterEnvironment,
};
use architectura::x86::decode::{sem_index, IcedX86Decoder};
use architectura::x86::{profile_of, regmap, LONG64, REAL16, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    lookup, BinaryMode, ChoiceContext, ChoiceSpec, CpuMode, DecodeContext, DecodeFeature, Decoder,
    EnabledFeatures, InsnView, LiftCtx, MemoryAccessRequest, NoDecodeState, NoState, RegisterDesc,
    RegisterWritePolicy, ResourceLimits,
};

const RING0: u64 = 0x10;
const RING3: u64 = 0x33;
const CR0_PE: u64 = 1;
const CR0_TS: u64 = 1 << 3;
const CR4_TSD: u64 = 1 << 2;
const CR4_UMIP: u64 = 1 << 11;
const CR4_OSXSAVE: u64 = 1 << 18;
const DR7_GD: u64 = 1 << 13;
const RFLAGS_VM: u64 = 1 << 17;
const TSC: u64 = 0x1122_3344_5566_7788;
const OPAQUE_OUTPUT: u64 = 0xA5A5_0000_5A5A_1234;

fn decode_context(mode: CpuMode) -> DecodeContext<NoDecodeState> {
    DecodeContext::for_manifest(
        &X86_MANIFEST,
        mode,
        EnabledFeatures::try_from_iter(
            (0..X86_MANIFEST.extensions.len()).map(|id| {
                DecodeFeature(u16::try_from(id).expect("x86 extension catalog fits u16"))
            }),
            &ResourceLimits::STANDARD,
        )
        .expect("feature set"),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .expect("decode context")
}

fn cs() -> RegisterDesc {
    regmap::system(regmap::SEG_BASE + 1, 16)
}
fn cr(index: u32) -> RegisterDesc {
    regmap::system(regmap::CR_BASE + index, 64)
}
fn dr(index: u32) -> RegisterDesc {
    regmap::system(regmap::DR_BASE + index, 64)
}
fn rflags() -> RegisterDesc {
    regmap::system(regmap::RFLAGS_CONTROL, 64)
}
fn gpr(cid: u32) -> RegisterDesc {
    regmap::gpr(cid, 64)
}

/// The concrete machine plus a scripted opaque environment: every opaque
/// boundary is recorded, and each output it declares is `OPAQUE_OUTPUT`
/// except a VMX status output, which is `vmx_status`.
struct Host {
    state: ConcreteEnvironment,
    vmx_status: u64,
    opaque_calls: Vec<String>,
}

/// Registers are seeded as 64-bit cells (16-bit for CS/LDTR/TR); a narrower
/// read of a cell nothing has written at that width is its low bits.
impl RegisterEnvironment for Host {
    fn read_register(&mut self, register: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        if let Some(value) = self.state.register(register) {
            return Ok(value.clone());
        }
        let wide = RegisterDesc::new(register.id, 64);
        match self.state.register(wide) {
            Some(value) if register.bits < 64 => {
                let mask = (1u64 << register.bits) - 1;
                BitVector::from_u64(value.low_u64() & mask, register.bits)
                    .map_err(|error| EnvironmentError::failure("register view", error.to_string()))
            }
            _ => self.state.read_register(register),
        }
    }

    fn write_register(
        &mut self,
        register: RegisterDesc,
        value: &BitVector,
        policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.state.write_register(register, value, policy)
    }
}

impl MemoryEnvironment for Host {
    fn load_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.state.load_memory(address, request)
    }

    fn store_memory(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.state.store_memory(address, value, request)
    }
}

impl ChoiceEnvironment for Host {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        _context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        BitVector::from_u64(TSC, spec.request.bits)
            .map_err(|error| EnvironmentError::failure("choice", error.to_string()))
    }
}

impl FloatingPointEnvironment for Host {
    fn evaluate_fp(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.state.evaluate_fp(request)
    }
}

impl OpaqueEnvironment for Host {
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        let name = invocation.descriptor.identity.name.clone();
        let vmx = name == "x86.vmread" || name == "x86.vmwrite";
        let outputs = invocation.descriptor.outputs.len();
        let values = invocation
            .descriptor
            .outputs
            .iter()
            .enumerate()
            .map(|(index, output)| {
                let value = if vmx && index + 1 == outputs {
                    self.vmx_status
                } else {
                    OPAQUE_OUTPUT
                };
                BitVector::from_u64(value, output.bits).expect("opaque output")
            })
            .collect();
        self.opaque_calls.push(name);
        Ok(values)
    }
}

/// One instruction's concrete execution and the state it leaves.
struct Run {
    mnemonic: &'static str,
    execution: ReferenceExecution,
    state: ConcreteEnvironment,
    opaque_calls: Vec<String>,
}

impl Run {
    fn register(&self, register: RegisterDesc) -> u64 {
        self.state
            .register(register)
            .expect("register remains present")
            .low_u64()
    }

    fn flag(&self, cid: u32) -> u64 {
        self.register(regmap::flag(cid))
    }

    fn completed(&self) -> bool {
        let completed = matches!(
            self.execution.completion,
            Ok(ReferenceCompletion::Control(_))
        );
        if !completed {
            eprintln!("{}: {:?}", self.mnemonic, self.execution.completion);
        }
        completed
    }

    fn exit(&self) -> Option<&str> {
        match &self.execution.completion {
            Ok(ReferenceCompletion::ArchitecturalExit(exit)) => Some(exit.kind.name),
            _ => None,
        }
    }
}

/// Distinct RAX, RCX, RDX and RBX seeds.
const GPRS: [u64; 4] = [
    0x0000_0000_dead_0000,
    0x0000_0000_0000_0010,
    0x0000_0000_feed_0002,
    0x0000_0000_0000_beef,
];

/// The machine state one execution starts from. Every register the routes
/// read is seeded; the GPRs and control/debug registers hold distinct values.
#[derive(Clone)]
struct Machine {
    mode: CpuMode,
    cs: u64,
    cr0: u64,
    cr4: u64,
    rflags: u64,
    dr7: u64,
    vmx_status: u64,
    /// RAX, RCX, RDX and RBX, indexed by register number.
    gprs: [u64; 4],
}

impl Machine {
    fn long(cs: u64) -> Self {
        Self {
            mode: LONG64,
            cs,
            cr0: 0x8005_0033,
            cr4: 0,
            rflags: 0,
            dr7: 0x400,
            vmx_status: 0,
            gprs: GPRS,
        }
    }

    fn real16(cr0: u64, rflags: u64) -> Self {
        Self {
            mode: REAL16,
            cs: 0,
            cr0,
            cr4: 0,
            rflags,
            dr7: 0x400,
            vmx_status: 0,
            gprs: GPRS,
        }
    }

    fn cr4(mut self, cr4: u64) -> Self {
        self.cr4 = cr4;
        self
    }

    fn dr7(mut self, dr7: u64) -> Self {
        self.dr7 = dr7;
        self
    }

    fn vmx_status(mut self, status: u64) -> Self {
        self.vmx_status = status;
        self
    }

    fn gpr(mut self, cid: u32, value: u64) -> Self {
        self.gprs[cid as usize] = value;
        self
    }

    fn run(&self, bytes: &[u8]) -> Run {
        let instruction = IcedX86Decoder
            .decode(bytes, 0x1000, &decode_context(self.mode))
            .unwrap_or_else(|error| panic!("{bytes:02x?} decodes: {error:?}"))
            .instruction;
        let entry = lookup(
            X86_SEMANTICS,
            sem_index(instruction.instruction()).expect("semantic row"),
        )
        .expect("semantic index");

        let mut host = Host {
            state: ConcreteEnvironment::default(),
            vmx_status: self.vmx_status,
            opaque_calls: Vec::new(),
        };
        let mut seed = |register: RegisterDesc, value: u64| {
            host.state
                .set_register(
                    register,
                    BitVector::from_u64(value, register.bits).expect("register seed"),
                )
                .expect("set register");
        };
        for (cid, &value) in (regmap::RAX..).zip(&self.gprs) {
            seed(gpr(cid), value);
        }
        // x87 and SSE state enabled, MXCSR at its reset value.
        seed(regmap::system(regmap::XCR0, 64), 3);
        seed(regmap::system(regmap::MXCSR, 32), 0x1f80);
        for index in 0..16 {
            seed(cr(index), 0x1000 + u64::from(index));
            seed(dr(index), 0x2000 + u64::from(index));
        }
        seed(cr(0), self.cr0);
        seed(cr(4), self.cr4);
        seed(dr(7), self.dr7);
        seed(cs(), self.cs);
        seed(rflags(), self.rflags);
        seed(regmap::system(regmap::LDTR, 16), 0x0028);
        seed(regmap::system(regmap::TR, 16), 0x0040);
        for flag in [
            regmap::CF,
            regmap::PF,
            regmap::AF,
            regmap::ZF,
            regmap::SF,
            regmap::OF,
        ] {
            seed(regmap::flag(flag), 1);
        }

        let mut emitter = ReferenceEmitter::new(&mut host, ReferenceEmitterConfig::default());
        let mut state = NoState;
        let control = {
            let mut context = LiftCtx {
                emitter: &mut emitter,
                arch: &X86_MANIFEST,
                mode: self.mode,
                profile: profile_of(self.mode).expect("profile"),
                insn_va: instruction.address(),
                next_va: instruction.next_address(),
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            architectura::x86::lift(&mut context, &instruction, entry)
        };
        assert!(control.is_ok(), "{bytes:02x?} lifts: {control:?}");
        let execution = emitter.finish_vm(control);
        Run {
            mnemonic: entry.mnemonic,
            execution,
            state: host.state,
            opaque_calls: host.opaque_calls,
        }
    }
}

// ───────────────────────────── MOV CR / MOV DR ─────────────────────────────

#[test]
fn mov_from_cr_is_a_ring_zero_copy_and_gp_elsewhere() {
    // mov rdx, cr0
    let ring0 = Machine::long(RING0).run(&[0x0F, 0x20, 0xC2]);
    assert_eq!(ring0.mnemonic, "MOV_FROM_CR");
    assert!(ring0.completed());
    assert_eq!(ring0.register(gpr(regmap::RDX)), 0x8005_0033);

    let ring3 = Machine::long(RING3).run(&[0x0F, 0x20, 0xC2]);
    assert_eq!(ring3.exit(), Some("#GP"));
    assert_eq!(ring3.register(gpr(regmap::RDX)), 0xfeed_0002);

    // mov rax, cr8 (REX.R) is the task-priority register, still ring 0 only.
    let cr8 = Machine::long(RING0).run(&[0x44, 0x0F, 0x20, 0xC0]);
    assert!(cr8.completed());
    assert_eq!(cr8.register(gpr(regmap::RAX)), 0x1008);
    assert_eq!(
        Machine::long(RING3).run(&[0x44, 0x0F, 0x20, 0xC0]).exit(),
        Some("#GP")
    );
}

#[test]
fn mov_to_cr_checks_cpl_before_its_boundary_and_write() {
    // mov cr0, rbx
    let ring0 = Machine::long(RING0).run(&[0x0F, 0x22, 0xC3]);
    assert_eq!(ring0.mnemonic, "MOV_TO_CR");
    assert!(ring0.completed());
    assert_eq!(ring0.register(cr(0)), 0xbeef);
    assert_eq!(ring0.opaque_calls, ["x86.mov_to_cr"]);

    let ring3 = Machine::long(RING3).run(&[0x0F, 0x22, 0xC3]);
    assert_eq!(ring3.exit(), Some("#GP"));
    assert_eq!(ring3.register(cr(0)), 0x8005_0033);
    assert!(ring3.opaque_calls.is_empty());
}

#[test]
fn reserved_control_and_debug_registers_are_undefined_at_any_privilege() {
    // mov rax, cr1 / cr5 / cr9 / dr8 / dr15: the decoder makes each the #UD
    // instruction, ahead of every privilege check.
    for bytes in [
        &[0x0F, 0x20, 0xC8][..],
        &[0x0F, 0x20, 0xE8][..],
        &[0x44, 0x0F, 0x20, 0xC8][..],
        &[0x44, 0x0F, 0x21, 0xC0][..],
        &[0x44, 0x0F, 0x23, 0xF8][..],
    ] {
        for cs in [RING0, RING3] {
            let run = Machine::long(cs).run(bytes);
            assert_eq!(run.mnemonic, "UD2", "{bytes:02x?}");
            assert!(
                matches!(
                    &run.execution.completion,
                    Ok(ReferenceCompletion::Control(control))
                        if format!("{control:?}").contains("\"#UD\"")
                ),
                "{bytes:02x?}: {:?}",
                run.execution.completion
            );
        }
    }
}

#[test]
fn mov_dr_is_gp_outside_ring_zero_then_db_under_general_detect() {
    // mov dr0, rbx
    let ring0 = Machine::long(RING0).run(&[0x0F, 0x23, 0xC3]);
    assert_eq!(ring0.mnemonic, "MOV_TO_DR");
    assert!(ring0.completed());
    assert_eq!(ring0.register(dr(0)), 0xbeef);
    assert_eq!(ring0.opaque_calls, ["x86.mov_to_dr"]);

    let detect = Machine::long(RING0).dr7(0x400 | DR7_GD);
    let guarded = detect.run(&[0x0F, 0x23, 0xC3]);
    assert_eq!(guarded.exit(), Some("#DB"));
    assert_eq!(guarded.register(dr(0)), 0x2000);
    assert!(guarded.opaque_calls.is_empty());

    let ring3 = Machine::long(RING3)
        .dr7(0x400 | DR7_GD)
        .run(&[0x0F, 0x23, 0xC3]);
    assert_eq!(ring3.exit(), Some("#GP"));
    assert_eq!(ring3.register(dr(0)), 0x2000);

    // mov rax, dr7
    let read = Machine::long(RING0).run(&[0x0F, 0x21, 0xF8]);
    assert_eq!(read.mnemonic, "MOV_FROM_DR");
    assert!(read.completed());
    assert_eq!(read.register(gpr(regmap::RAX)), 0x400);
    assert_eq!(detect.run(&[0x0F, 0x21, 0xF8]).exit(), Some("#DB"));
    assert_eq!(
        Machine::long(RING3).run(&[0x0F, 0x21, 0xF8]).exit(),
        Some("#GP")
    );
}

#[test]
fn virtual_8086_mode_counts_as_ring_three_and_real_mode_as_ring_zero() {
    // mov eax, cr0 in the 16-bit mode.
    let real = Machine::real16(0x10, 0).run(&[0x0F, 0x20, 0xC0]);
    assert!(real.completed());
    assert_eq!(real.register(gpr(regmap::RAX)), 0x10);

    let v86 = Machine::real16(CR0_PE, RFLAGS_VM).run(&[0x0F, 0x20, 0xC0]);
    assert_eq!(v86.exit(), Some("#GP"));
    assert_eq!(v86.register(gpr(regmap::RAX)), 0xdead_0000);
}

// ───────────────────────────── RDTSC / RDTSCP ─────────────────────────────

#[test]
fn rdtsc_faults_only_at_cpl_above_zero_under_cr4_tsd() {
    for (machine, faults) in [
        (Machine::long(RING3), false),
        (Machine::long(RING3).cr4(CR4_TSD), true),
        (Machine::long(RING0).cr4(CR4_TSD), false),
        (Machine::real16(0, 0).cr4(CR4_TSD), false),
        (Machine::real16(CR0_PE, RFLAGS_VM).cr4(CR4_TSD), true),
    ] {
        let run = machine.run(&[0x0F, 0x31]);
        assert_eq!(run.mnemonic, "RDTSC");
        if faults {
            assert_eq!(run.exit(), Some("#GP"));
            assert_eq!(run.register(gpr(regmap::RAX)), 0xdead_0000);
            assert_eq!(run.register(gpr(regmap::RDX)), 0xfeed_0002);
        } else {
            assert!(run.completed());
            assert_eq!(run.register(regmap::gpr(regmap::RAX, 32)), 0x5566_7788);
            assert_eq!(run.register(regmap::gpr(regmap::RDX, 32)), 0x1122_3344);
        }
    }
}

// ──────────────────────────── SLDT / STR / SMSW ────────────────────────────

#[test]
fn umip_makes_descriptor_and_status_stores_ring_zero_only() {
    for (bytes, mnemonic, value) in [
        (&[0x0F, 0x00, 0xC0][..], "SLDT", 0x0028),
        (&[0x0F, 0x00, 0xC8][..], "STR", 0x0040),
        (&[0x0F, 0x01, 0xE0][..], "SMSW", 0x8005_0033),
    ] {
        for (machine, faults) in [
            (Machine::long(RING3), false),
            (Machine::long(RING3).cr4(CR4_UMIP), true),
            (Machine::long(RING0).cr4(CR4_UMIP), false),
        ] {
            let run = machine.run(bytes);
            assert_eq!(run.mnemonic, mnemonic);
            if faults {
                assert_eq!(run.exit(), Some("#GP"), "{mnemonic}");
                assert_eq!(run.register(gpr(regmap::RAX)), 0xdead_0000, "{mnemonic}");
            } else {
                assert!(run.completed(), "{mnemonic}");
                assert_eq!(run.register(gpr(regmap::RAX)), value, "{mnemonic}");
            }
        }
    }
}

#[test]
fn umip_also_gates_the_descriptor_table_stores() {
    // sgdt [rax]; sidt [rax]
    for (bytes, mnemonic, identity) in [
        (&[0x0F, 0x01, 0x00][..], "SGDT", "x86.sgdt"),
        (&[0x0F, 0x01, 0x08][..], "SIDT", "x86.sidt"),
    ] {
        let denied = Machine::long(RING3).cr4(CR4_UMIP).run(bytes);
        assert_eq!(denied.mnemonic, mnemonic);
        assert_eq!(denied.exit(), Some("#GP"), "{mnemonic}");
        assert!(denied.opaque_calls.is_empty(), "{mnemonic}");
        for machine in [Machine::long(RING3), Machine::long(RING0).cr4(CR4_UMIP)] {
            let run = machine.run(bytes);
            assert!(run.completed(), "{mnemonic}");
            assert_eq!(run.opaque_calls, [identity], "{mnemonic}");
        }
    }
}

#[test]
fn smsw_is_unrestricted_in_real_mode_but_not_in_virtual_8086_mode() {
    // smsw ax
    let real = Machine::real16(0x10, 0)
        .cr4(CR4_UMIP)
        .run(&[0x0F, 0x01, 0xE0]);
    assert!(real.completed());
    assert_eq!(real.register(regmap::gpr(regmap::RAX, 16)), 0x10);

    let v86 = Machine::real16(CR0_PE, RFLAGS_VM)
        .cr4(CR4_UMIP)
        .run(&[0x0F, 0x01, 0xE0]);
    assert_eq!(v86.exit(), Some("#GP"));
}

// ──────────────────── RDMSR / WRMSR / XGETBV / XSETBV ────────────────────

#[test]
fn msr_access_is_ring_zero_only_ahead_of_the_msr_boundary() {
    let read = Machine::long(RING0).run(&[0x0F, 0x32]);
    assert_eq!(read.mnemonic, "RDMSR");
    assert!(read.completed());
    assert_eq!(read.opaque_calls, ["x86.rdmsr"]);
    assert_eq!(read.register(regmap::gpr(regmap::RAX, 32)), 0x5A5A_1234);
    assert_eq!(read.register(regmap::gpr(regmap::RDX, 32)), 0xA5A5_0000);

    let denied = Machine::long(RING3).run(&[0x0F, 0x32]);
    assert_eq!(denied.exit(), Some("#GP"));
    assert!(denied.opaque_calls.is_empty());
    assert_eq!(denied.register(gpr(regmap::RAX)), 0xdead_0000);

    let write = Machine::long(RING0).run(&[0x0F, 0x30]);
    assert_eq!(write.mnemonic, "WRMSR");
    assert!(write.completed());
    assert_eq!(write.opaque_calls, ["x86.wrmsr"]);
    let denied = Machine::long(RING3).run(&[0x0F, 0x30]);
    assert_eq!(denied.exit(), Some("#GP"));
    assert!(denied.opaque_calls.is_empty());
}

#[test]
fn xcr_access_needs_osxsave_and_xsetbv_needs_ring_zero() {
    // xgetbv: #UD without CR4.OSXSAVE at any CPL, otherwise unprivileged. An
    // ECX naming no XCR is #GP(0).
    assert_eq!(
        Machine::long(RING0).run(&[0x0F, 0x01, 0xD0]).exit(),
        Some("#UD")
    );
    assert_eq!(
        Machine::long(RING3)
            .cr4(CR4_OSXSAVE)
            .run(&[0x0F, 0x01, 0xD0])
            .exit(),
        Some("#GP")
    );
    let read = Machine::long(RING3)
        .cr4(CR4_OSXSAVE)
        .gpr(regmap::RCX, 0)
        .run(&[0x0F, 0x01, 0xD0]);
    assert_eq!(read.mnemonic, "XGETBV");
    assert!(read.completed());
    assert_eq!(read.opaque_calls, ["x86.xgetbv"]);
    // EDX:EAX = XCR0.
    assert_eq!(read.register(regmap::gpr(regmap::RAX, 32)), 3);
    assert_eq!(read.register(regmap::gpr(regmap::RDX, 32)), 0);

    // xsetbv: the #UD outranks the privilege #GP.
    assert_eq!(
        Machine::long(RING3).run(&[0x0F, 0x01, 0xD1]).exit(),
        Some("#UD")
    );
    let denied = Machine::long(RING3)
        .cr4(CR4_OSXSAVE)
        .run(&[0x0F, 0x01, 0xD1]);
    assert_eq!(denied.exit(), Some("#GP"));
    assert!(denied.opaque_calls.is_empty());
    // xsetbv XCR0 <- x87 | SSE.
    let write = Machine::long(RING0)
        .cr4(CR4_OSXSAVE)
        .gpr(regmap::RAX, 3)
        .gpr(regmap::RCX, 0)
        .gpr(regmap::RDX, 0)
        .run(&[0x0F, 0x01, 0xD1]);
    assert_eq!(write.mnemonic, "XSETBV");
    assert!(write.completed());
    assert_eq!(write.opaque_calls, ["x86.xsetbv"]);
}

// ───────────────────────────────── CLTS / LMSW ─────────────────────────────

#[test]
fn clts_and_lmsw_are_ring_zero_only() {
    let clear = Machine {
        cr0: 0x8005_0033 | CR0_TS,
        ..Machine::long(RING0)
    };
    let ring0 = clear.run(&[0x0F, 0x06]);
    assert_eq!(ring0.mnemonic, "CLTS");
    assert!(ring0.completed());
    assert_eq!(ring0.register(cr(0)), 0x8005_0033);

    let ring3 = Machine { cs: RING3, ..clear }.run(&[0x0F, 0x06]);
    assert_eq!(ring3.exit(), Some("#GP"));
    assert_eq!(ring3.register(cr(0)), 0x8005_0033 | CR0_TS);
    assert!(ring3.opaque_calls.is_empty());

    // lmsw ax
    let lmsw = Machine::long(RING0).run(&[0x0F, 0x01, 0xF0]);
    assert_eq!(lmsw.mnemonic, "LMSW");
    assert!(lmsw.completed());
    assert_eq!(lmsw.opaque_calls, ["x86.lmsw"]);
    let denied = Machine::long(RING3).run(&[0x0F, 0x01, 0xF0]);
    assert_eq!(denied.exit(), Some("#GP"));
    assert!(denied.opaque_calls.is_empty());
}

// ─────────────────────────────── VMREAD / VMWRITE ─────────────────────────

#[test]
fn vmx_status_sets_cf_or_zf_and_clears_the_other_status_flags() {
    // vmread rax, rbx; vmwrite rbx, rax
    for bytes in [&[0x0F, 0x78, 0xD8][..], &[0x0F, 0x79, 0xD8][..]] {
        for (status, carry, zero) in [(0, 0, 0), (1, 1, 0), (2, 0, 1), (3, 1, 0)] {
            let run = Machine::long(RING0).vmx_status(status).run(bytes);
            assert!(run.completed(), "{}: {status}", run.mnemonic);
            assert_eq!(
                [
                    run.flag(regmap::CF),
                    run.flag(regmap::ZF),
                    run.flag(regmap::PF),
                    run.flag(regmap::AF),
                    run.flag(regmap::SF),
                    run.flag(regmap::OF),
                ],
                [carry, zero, 0, 0, 0, 0],
                "{}: status {status}",
                run.mnemonic
            );
        }
    }
    // VMREAD writes its destination on VMsucceed only; a VMfail leaves the
    // register (vmread rax, rbx) and the memory (vmread [rbx], rax) alone.
    for (status, written) in [(0, true), (1, false), (2, false)] {
        let read = Machine::long(RING0)
            .vmx_status(status)
            .run(&[0x0F, 0x78, 0xD8]);
        assert_eq!(read.mnemonic, "VMREAD");
        let expected = if written {
            OPAQUE_OUTPUT
        } else {
            0x0000_0000_dead_0000
        };
        assert_eq!(read.register(gpr(regmap::RAX)), expected, "status {status}");
        let stored = Machine::long(RING0)
            .vmx_status(status)
            .run(&[0x0F, 0x78, 0x03]);
        assert!(stored.completed(), "status {status}");
        assert_eq!(
            !stored.execution.outcome.state_delta.memory.is_empty(),
            written,
            "status {status}: {:?}",
            stored.execution.outcome.state_delta.memory
        );
    }
}
