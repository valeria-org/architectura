//! Every machine form must account for the architectural state its routed
//! program touches without an explicit operand.
//!
//! A form describes which encodings realize a semantic program. When the
//! program reads or writes a named register that no operand names — `CPUID`'s
//! `EAX`, `MUL`'s `RDX`, `LOOP`'s `RCX` — a consumer reading only the form
//! catalog would conclude the instruction touches nothing. These tests keep the
//! two descriptions in agreement across the whole x86 corpus.
//!
//! **What is and is not checked.** A form's declared implicit registers must
//! all be registers its program really touches, in a direction the program
//! really performs; and a program with named-register dataflow must account for
//! it somehow. The converse — that every touched register is declared — is
//! deliberately *not* asserted, because a program's `static if` branches are
//! all present in the built graph while only one is live for a given form:
//! `MUL_RM8` shares its program with `MUL_RM64` but writes no `RDX`. Asserting
//! it would require evaluating build predicates per form, so the coverage
//! direction is guarded by the weaker non-empty check instead. That check does
//! resolve the one predicate a form decides on its own — a general-purpose
//! operand's width (`static if operand_width(i) >= n`) — so a form whose own
//! width selects an arm with no named-register dataflow (`CVTSI2SD xmm, r/m32`
//! converts exactly and never reaches the MXCSR-rounding arm of the program it
//! shares with `r/m64`) is not asked to declare state it never touches.
//! This non-empty check counts dataflow, excluding flag effects covered by
//! the flag tests and reads used solely by the SSE/AVX activation guards.
//!
//! The direction check also falls back to the whole unit before failing. A
//! routed program may delegate part of its work to an internal subprogram it
//! references rather than inlines — `string_ops`' REP forms read `RCX` in the
//! root program and decrement it in the referenced continuation — and those
//! references are not walkable from here. Widening to the unit keeps a register
//! that nothing in the unit touches, or that is only ever read where the form
//! claims a write, a failure.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use architectura_core::vm::{BuildPred, MicroOpRef, RegRef, SemProgramRef};
use architectura_core::{
    FaultTrigger, FormImplicitOperandKind, FormOperand, FormOperandAccess, FormRegisterClass,
    RegisterId, RegisterRole, Segment,
};

fn semantics_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .join("architectura/semantics/x86")
}

fn units() -> Vec<(String, String)> {
    let mut units: Vec<(String, String)> = std::fs::read_dir(semantics_dir())
        .expect("architectura/semantics/x86 exists")
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "asem"))
        .map(|path| {
            let name = path
                .file_name()
                .expect("directory entries are files")
                .to_string_lossy()
                .into_owned();
            (name, std::fs::read_to_string(&path).expect("readable unit"))
        })
        .collect();
    units.sort();
    assert!(units.len() > 100, "the x86 corpus should be substantial");
    units
}

/// Compile one x86 unit, resolving its `import`s from `architectura/semantics/x86`.
fn compile_unit(unit: &str, source: &str) -> architectura_lang::CompiledUnit {
    let loader = architectura_lang::FileLoader::new(unit, &semantics_dir().join(unit));
    architectura_lang::compile_with_loader(
        unit,
        source,
        &architectura_lang::RegisterEnv::new(),
        &loader,
    )
    .unwrap_or_else(|d| panic!("{unit} must compile:\n{}", d.render()))
}

/// `register NAME = KIND cid [arch n] [offset n];` declarations of one unit and
/// of the files it imports (transitively; shared registers live in
/// `registers.asem`).
///
/// The compiled program identifies registers by id, and a form's implicit
/// operand names one by role string, so resolving the source declarations is
/// what lets the two be compared at all.
fn declared_registers(source: &str) -> BTreeMap<String, (RegisterRole, u32)> {
    let mut declared = BTreeMap::new();
    let mut visited = BTreeSet::new();
    collect_registers(source, &mut declared, &mut visited);
    declared
}

fn collect_registers(
    source: &str,
    declared: &mut BTreeMap<String, (RegisterRole, u32)>,
    visited: &mut BTreeSet<String>,
) {
    for line in source.lines() {
        let line = line.trim();
        if let Some(import) = line
            .strip_prefix("import \"")
            .and_then(|rest| rest.strip_suffix("\";"))
        {
            if visited.insert(import.to_owned()) {
                let imported = std::fs::read_to_string(semantics_dir().join(import))
                    .unwrap_or_else(|error| panic!("read imported {import}: {error}"));
                collect_registers(&imported, declared, visited);
            }
            continue;
        }
        let Some(rest) = line.strip_prefix("register ") else {
            continue;
        };
        let Some((name, tail)) = rest.split_once('=') else {
            continue;
        };
        let mut words = tail.trim().trim_end_matches(';').split_whitespace();
        let (Some(kind), Some(cid)) = (words.next(), words.next()) else {
            continue;
        };
        let role = match kind {
            "physical" => RegisterRole::Physical,
            "flag" => RegisterRole::Flag,
            "system" => RegisterRole::System,
            other => panic!("unhandled register kind `{other}`"),
        };
        let cid: u32 = cid.parse().expect("register cid is a decimal literal");
        declared.insert(name.trim().to_owned(), (role, cid));
    }
}

#[derive(Default)]
struct RegisterUse {
    read: BTreeSet<(RegisterRole, u32)>,
    written: BTreeSet<(RegisterRole, u32)>,
    read_count: BTreeMap<(RegisterRole, u32), usize>,
    checks_simd_state: bool,
    checks_alignment: bool,
}

impl RegisterUse {
    fn record_read(&mut self, id: RegisterId) {
        let id = key(id);
        self.read.insert(id);
        *self.read_count.entry(id).or_default() += 1;
    }

    fn has_named_dataflow(&self, declared: &BTreeMap<String, (RegisterRole, u32)>) -> bool {
        let reads_once = |name| {
            declared
                .get(name)
                .is_some_and(|id| self.read_count.get(id) == Some(&1))
        };
        let simd_guard = self.checks_simd_state && reads_once("CR0") && reads_once("CR4");
        let guard_input = |id| {
            simd_guard
                && self.read_count.get(&id) == Some(&1)
                && (["CR0", "CR4"]
                    .iter()
                    .any(|name| declared.get(*name) == Some(&id))
                    || reads_once("XCR0")
                        && ["XCR0", "RFLAGS_CONTROL"]
                            .iter()
                            .any(|name| declared.get(*name) == Some(&id))
                    || self.checks_alignment && declared.get("MXCSR") == Some(&id))
        };
        // The shared guards read each control once. Another read of the
        // same register (e.g. MXCSR for DAZ or rounding) remains dataflow.
        self.read
            .iter()
            .any(|&id| id.0 != RegisterRole::Flag && !guard_input(id))
            || self.written.iter().any(|id| id.0 != RegisterRole::Flag)
    }
}

fn key(id: RegisterId) -> (RegisterRole, u32) {
    (id.role, id.cid)
}

/// Collect every named register the program reads or writes, descending into
/// `static if` and unrolled bodies.
fn register_uses(ops: &[MicroOpRef<'_>], uses: &mut RegisterUse) {
    form_register_uses(ops, None, uses);
}

/// [`register_uses`] restricted to the arms live for a form with `operands`.
///
/// A `static if operand_width(i) >= n` over a general-purpose operand is
/// decided by the form: a GPR has the same width as a register or as memory.
/// A vector `r/m` operand is not: the form records its memory width while its
/// register realization is the whole vector register. The form also decides
/// operand count and operand kind on register-only or memory-only operands.
fn form_register_uses(
    ops: &[MicroOpRef<'_>],
    operands: Option<&[FormOperand]>,
    uses: &mut RegisterUse,
) {
    for op in ops {
        match op {
            MicroOpRef::ReadReg {
                reg: RegRef::Named(id),
                ..
            } => {
                uses.record_read(*id);
            }
            MicroOpRef::WriteReg {
                reg: RegRef::Named(id),
                ..
            }
            | MicroOpRef::WriteRegCond {
                reg: RegRef::Named(id),
                ..
            } => {
                uses.written.insert(key(*id));
            }
            MicroOpRef::StaticIf {
                pred, then, els, ..
            } => {
                let decided = match pred {
                    BuildPred::OperandWidthGe { op, n } => operands
                        .and_then(|operands| operands.get(usize::from(*op)))
                        .filter(|operand| {
                            operand.register_class == FormRegisterClass::GeneralPurpose
                        })
                        .map(|operand| operand.bits >= *n),
                    BuildPred::OperandIsMemory(op) => operands
                        .and_then(|operands| operands.get(usize::from(*op)))
                        .filter(|operand| {
                            !operand.kind.admits_memory() || !operand.kind.admits_register()
                        })
                        .map(|operand| operand.kind.admits_memory()),
                    // VEX gathers carry the mask as a third explicit operand.
                    // EVEX gathers select the other branch and use the decorator.
                    BuildPred::OperandCountGe(n) => {
                        operands.map(|operands| operands.len() >= usize::from(*n))
                    }
                    _ => None,
                };
                if decided != Some(false) {
                    form_register_uses(then, operands, uses);
                }
                if decided != Some(true) {
                    form_register_uses(els, operands, uses);
                }
            }
            MicroOpRef::Unroll { body, .. } => form_register_uses(body, operands, uses),
            MicroOpRef::TrapIf { kind, .. } | MicroOpRef::TrapIfCode { kind, .. } => {
                uses.checks_simd_state |=
                    kind.name == "#NM" && kind.trigger == FaultTrigger::FloatingPoint;
                uses.checks_alignment |=
                    kind.name == "#GP" && kind.trigger == FaultTrigger::Alignment;
            }
            // A rounding-bearing FP op names its control register in a
            // `RoundSrc::ControlReg` rather than in a `ReadReg`, and
            // `RoundSrc::ControlReg`'s own contract is that "the program's
            // recorded effects carry a read of the entire register". Without
            // this arm the walker is blind to it: every MXCSR.RC and x87
            // FPCW dependency in the corpus looks like no register use at all,
            // so a form declaring the implicit read would be *rejected* as
            // undeclared-by-the-program, and one omitting it would pass.
            // `RoundSrc::EmbeddedWithControlReg` carries the same contract: the
            // `{er}` RC replaces only the rounding field, and the effects still
            // record a read of the register whose DAZ/FTZ bits govern the op.
            MicroOpRef::FpFmaEx { round, .. }
            | MicroOpRef::FpBinOpEx { round, .. }
            | MicroOpRef::FpUnaryEx { round, .. }
            | MicroOpRef::FpToIntEx { round, .. }
            | MicroOpRef::FpConvertEx { round, .. }
            | MicroOpRef::IntToFpEx { round, .. }
            | MicroOpRef::VecFpBinOpEx { round, .. }
            | MicroOpRef::VecFpUnaryEx { round, .. }
            | MicroOpRef::VecFpFmaEx { round, .. }
            | MicroOpRef::VecFpConvertEx { round, .. }
            | MicroOpRef::VecFpToIntEx { round, .. }
            | MicroOpRef::VecIntToFpEx { round, .. } => {
                if let architectura_core::RoundSrc::ControlReg(id)
                | architectura_core::RoundSrc::EmbeddedWithControlReg(id) = round
                {
                    uses.record_read(*id);
                }
            }
            _ => {}
        }
    }
}

fn uses_of(program: &SemProgramRef<'_>) -> RegisterUse {
    let mut uses = RegisterUse::default();
    register_uses(program.ops, &mut uses);
    uses
}

/// Register touches an opaque intrinsic *declares* rather than performs with a
/// `ReadReg`/`WriteReg` micro-op.
///
/// `x86.rdfsbase` reads FS.base and `x86.syscall` clobbers the RFLAGS control
/// cell; both are named in the descriptor's register effects, not in the op
/// stream. A form is entitled to declare those as implicit state, so they count
/// when checking a declaration — but they are deliberately *not* folded into
/// `register_uses`, which drives the converse check (a program with named
/// register dataflow must declare implicit state) and would otherwise start
/// demanding declarations for every `all_registers` opaque in the corpus.
fn opaque_register_uses(ops: &[MicroOpRef<'_>], uses: &mut RegisterUse) {
    for op in ops {
        match op {
            MicroOpRef::OpaqueIntrinsic { descriptor, .. } => {
                let effects: &[architectura_core::OpaqueRegisterEffect] = match descriptor {
                    architectura_core::OpaqueIntrinsicTemplateRef::Borrowed(spec) => spec.registers,
                    architectura_core::OpaqueIntrinsicTemplateRef::Owned(spec) => &spec.registers,
                };
                for effect in effects {
                    let architectura_core::OpaqueRegisterTarget::Slice(register) = effect.target
                    else {
                        continue;
                    };
                    match effect.effect {
                        architectura_core::OpaqueRegisterEffectKind::Read => {
                            uses.record_read(register.id);
                        }
                        architectura_core::OpaqueRegisterEffectKind::ConservativeClobber
                        | architectura_core::OpaqueRegisterEffectKind::Undefined => {
                            uses.record_read(register.id);
                            uses.written.insert(key(register.id));
                        }
                        _ => {}
                    }
                }
            }
            MicroOpRef::StaticIf { then, els, .. } => {
                opaque_register_uses(then, uses);
                opaque_register_uses(els, uses);
            }
            MicroOpRef::Unroll { body, .. } => opaque_register_uses(body, uses),
            _ => {}
        }
    }
}

/// Registers a program names symbolically rather than by register id: flags
/// through `ReadFlag`/`WriteFlag` and the stack pointer through
/// `RegRef::StackPointer`.
///
/// `write flag zero <- …` (`CMPXCHG8B`'s ZF) names the flag by its ISA-neutral
/// [`Flag`](architectura_core::Flag) and `read reg stack_pointer` (far `CALL`'s
/// RSP) the architecture's stack pointer; `registers.asem` binds the x86 names
/// to ids. Like [`opaque_register_uses`] this only entitles a declaration and
/// is kept out of `register_uses`: the flag engine's `EmitFlags` is not walked,
/// so the converse check would then demand a flag declaration from programs
/// that write a flag by hand but not from those that write flags through the
/// engine.
fn symbolic_register_uses(
    ops: &[MicroOpRef<'_>],
    declared: &BTreeMap<String, (RegisterRole, u32)>,
    uses: &mut RegisterUse,
) {
    let flag = |flag: architectura_core::Flag| {
        let name = match flag {
            architectura_core::Flag::Zero => "ZF",
            architectura_core::Flag::Sign => "SF",
            architectura_core::Flag::Carry => "CF",
            architectura_core::Flag::Overflow => "OF",
            architectura_core::Flag::Parity => "PF",
            architectura_core::Flag::AuxCarry => "AF",
            // A flag x86 does not name has no implicit-operand spelling.
            _ => return None,
        };
        declared.get(name).copied()
    };
    let stack_pointer = declared.get("RSP").copied();
    for op in ops {
        match op {
            MicroOpRef::ReadFlag { flag: f, .. } => uses.read.extend(flag(*f)),
            MicroOpRef::WriteFlag { flag: f, .. } => uses.written.extend(flag(*f)),
            MicroOpRef::ReadReg {
                reg: RegRef::StackPointer,
                ..
            } => uses.read.extend(stack_pointer),
            MicroOpRef::WriteReg {
                reg: RegRef::StackPointer,
                ..
            }
            | MicroOpRef::WriteRegCond {
                reg: RegRef::StackPointer,
                ..
            } => uses.written.extend(stack_pointer),
            MicroOpRef::SegmentAddress { segment, .. } => {
                let prefix = match segment {
                    Segment::Es => "ES",
                    Segment::Cs => "CS",
                    Segment::Ss => "SS",
                    Segment::Ds => "DS",
                    Segment::Fs => "FS",
                    Segment::Gs => "GS",
                };
                // Architectural segmentation uses the hidden segment cache
                // even though the op only names its selector symbolically.
                for field in ["BASE", "LIMIT", "ATTR"] {
                    uses.read
                        .extend(declared.get(&format!("{prefix}_{field}")).copied());
                }
            }
            MicroOpRef::StaticIf { then, els, .. } => {
                symbolic_register_uses(then, declared, uses);
                symbolic_register_uses(els, declared, uses);
            }
            MicroOpRef::Unroll { body, .. } => symbolic_register_uses(body, declared, uses),
            _ => {}
        }
    }
}

/// Declared registers an opaque intrinsic *may* touch through a whole-class
/// effect: `all_flags`, `all_registers`, or all architectural state (`ENCLV`'s
/// `all_flags conservative_clobber` covers the ZF its form declares).
///
/// A class-wide effect names no register in particular, so it entitles a
/// declaration to exist but says nothing about its direction: a far `JMP`'s
/// task-switch outcome conservatively clobbers every register, which must not
/// make its `CS` write look like a read.
fn opaque_class_uses(
    ops: &[MicroOpRef<'_>],
    declared: &BTreeMap<String, (RegisterRole, u32)>,
    uses: &mut RegisterUse,
) {
    for op in ops {
        match op {
            MicroOpRef::OpaqueIntrinsic { descriptor, .. } => {
                let effects: &[architectura_core::OpaqueRegisterEffect] = match descriptor {
                    architectura_core::OpaqueIntrinsicTemplateRef::Borrowed(spec) => spec.registers,
                    architectura_core::OpaqueIntrinsicTemplateRef::Owned(spec) => &spec.registers,
                };
                for effect in effects {
                    let (reads, writes) = match effect.effect {
                        architectura_core::OpaqueRegisterEffectKind::Read => (true, false),
                        architectura_core::OpaqueRegisterEffectKind::Write { .. } => (false, true),
                        architectura_core::OpaqueRegisterEffectKind::ConservativeClobber
                        | architectura_core::OpaqueRegisterEffectKind::Undefined => (true, true),
                        _ => continue,
                    };
                    let in_class = |role: RegisterRole| match effect.target {
                        architectura_core::OpaqueRegisterTarget::AllFlags => {
                            role == RegisterRole::Flag
                        }
                        architectura_core::OpaqueRegisterTarget::AllRegisters => {
                            role != RegisterRole::Flag
                        }
                        architectura_core::OpaqueRegisterTarget::AllArchitecturalState => true,
                        _ => false,
                    };
                    for &id in declared.values().filter(|(role, _)| in_class(*role)) {
                        if reads {
                            uses.read.insert(id);
                        }
                        if writes {
                            uses.written.insert(id);
                        }
                    }
                }
            }
            MicroOpRef::StaticIf { then, els, .. } => {
                opaque_class_uses(then, declared, uses);
                opaque_class_uses(els, declared, uses);
            }
            MicroOpRef::Unroll { body, .. } => opaque_class_uses(body, declared, uses),
            _ => {}
        }
    }
}

#[test]
fn declared_implicit_registers_are_ones_the_program_actually_touches() {
    let mut checked = 0usize;
    let mut failures = Vec::new();
    for (unit, source) in units() {
        let compiled = compile_unit(&unit, &source);
        let declared = declared_registers(&source);
        // Union over the unit, for the referenced-subprogram case above.
        let mut unit_uses = RegisterUse::default();
        for program in &compiled.programs {
            register_uses(program.program.as_program().ops, &mut unit_uses);
            symbolic_register_uses(program.program.as_program().ops, &declared, &mut unit_uses);
        }

        for form in &compiled.forms {
            let program = compiled
                .programs
                .iter()
                .find(|program| program.symbol == form.descriptor.semantic)
                .or_else(|| {
                    compiled
                        .programs
                        .iter()
                        .find(|program| program.route == form.descriptor.semantic)
                })
                .unwrap_or_else(|| {
                    panic!(
                        "{unit}/{}: form names an unknown program",
                        form.descriptor.name
                    )
                });
            let mut uses = uses_of(&program.program.as_program());
            opaque_register_uses(program.program.as_program().ops, &mut uses);
            symbolic_register_uses(program.program.as_program().ops, &declared, &mut uses);
            let mut may = RegisterUse::default();
            opaque_class_uses(program.program.as_program().ops, &declared, &mut may);

            for implicit in &form.extensions.implicit_operands {
                if implicit.kind != FormImplicitOperandKind::Register
                    && implicit.kind != FormImplicitOperandKind::Flag
                {
                    continue;
                }
                let Some(&id) = declared.get(&implicit.name) else {
                    // Roles such as SRC/DEST name a memory operand, not a
                    // register this unit declares.
                    continue;
                };
                // The positive checks accept the unit-wide fallback and the
                // program's class-wide opaque effects: a form may name state
                // that its own program reaches indirectly or only possibly. The
                // *negative* checks below must not, because the fallback is true
                // whenever any sibling program in the unit touches the register —
                // `cet_shadow_stack.asem` has `RDSSPQ` only reading SSP next to
                // `INCSSPQ` writing it, and a unit-wide "writes" would make the
                // honest `read` declaration look understated.
                let reads = uses.read.contains(&id)
                    || unit_uses.read.contains(&id)
                    || may.read.contains(&id);
                let writes = uses.written.contains(&id)
                    || unit_uses.written.contains(&id)
                    || may.written.contains(&id);
                let program_reads = uses.read.contains(&id);
                let program_writes = uses.written.contains(&id);
                let mut fail = |problem: &str| {
                    failures.push(format!(
                        "{unit}/{}: `{}` {problem}",
                        form.descriptor.name, implicit.name
                    ));
                };
                if !reads && !writes {
                    fail("is declared implicit, but its program never touches it");
                }
                match implicit.access {
                    // A declaration that understates the access is as wrong as
                    // one that overstates it: a consumer reading `read` on a
                    // register the program also writes will treat the write as
                    // impossible. MXCSR is the live example — it is read for
                    // RC and written for the sticky exception flags.
                    FormOperandAccess::Read => {
                        if !reads {
                            fail("is declared read but the program only writes it");
                        }
                        if program_writes {
                            fail("is declared read but the program also writes it; declare it read_write");
                        }
                    }
                    FormOperandAccess::Write => {
                        if !writes {
                            fail("is declared write but the program only reads it");
                        }
                        if program_reads {
                            fail("is declared write but the program also reads it; declare it read_write");
                        }
                    }
                    FormOperandAccess::ReadWrite if !(reads && writes) => {
                        fail("is declared read_write but the program does not do both");
                    }
                    _ => {}
                }
                checked += 1;
            }
        }
    }
    assert!(
        failures.is_empty(),
        "implicit declarations that disagree with their programs:\n  {}",
        failures.join("\n  ")
    );
    assert!(
        checked > 150,
        "expected the corpus to declare many implicit registers, saw {checked}"
    );
}

#[test]
fn a_form_whose_program_touches_named_registers_declares_implicit_state() {
    let mut missing = Vec::new();
    for (unit, source) in units() {
        let compiled = compile_unit(&unit, &source);
        let declared = declared_registers(&source);
        if declared.is_empty() {
            continue;
        }

        for form in &compiled.forms {
            let Some(program) = compiled
                .programs
                .iter()
                .find(|program| program.symbol == form.descriptor.semantic)
                .or_else(|| {
                    compiled
                        .programs
                        .iter()
                        .find(|program| program.route == form.descriptor.semantic)
                })
            else {
                continue;
            };
            let mut uses = RegisterUse::default();
            form_register_uses(
                program.program.as_program().ops,
                Some(&form.descriptor.operands),
                &mut uses,
            );
            opaque_register_uses(program.program.as_program().ops, &mut uses);
            if !uses.has_named_dataflow(&declared) {
                continue;
            }
            // A `state` implicit accounts for an architectural object that has
            // no single register identity — the x87 status word, a VMCS — and
            // is as much an accounting as a named register is.
            let declares_state = form.extensions.implicit_operands.iter().any(|implicit| {
                matches!(
                    implicit.kind,
                    FormImplicitOperandKind::Register
                        | FormImplicitOperandKind::Flag
                        | FormImplicitOperandKind::ArchitectureState
                )
            });
            // A fixed operand pins the register as an explicit operand instead,
            // which is the other legitimate way to account for it.
            let pins_register = !form.extensions.fixed_operands.is_empty();
            if !declares_state && !pins_register {
                missing.push(format!("{unit}/{}", form.descriptor.name));
            }
        }
    }
    assert!(
        missing.is_empty(),
        "these forms route to programs with named-register dataflow but declare \
         no implicit state; add the `implicit \"…\"` contract to each:\n  {}",
        missing.join("\n  ")
    );
}

#[test]
fn every_form_extension_validates_against_its_base_form() {
    for (unit, source) in units() {
        let compiled = compile_unit(&unit, &source);
        for form in &compiled.forms {
            form.descriptor.validate().unwrap_or_else(|error| {
                panic!(
                    "{unit}/{}: form does not validate: {error:?}",
                    form.descriptor.name
                )
            });
        }
    }
}
