use std::cmp::Ordering;
use std::collections::HashMap;
use std::fmt::Write as _;

use architectura::ir::{BasicBlock, BlockId, Function, Terminator};
use architectura::lifter::{Lifter, TargetArch};
use architectura::symex::{
    build_symbolic_program, check_obligation_equivalence, execute, export_equivalence_smtlib2,
    ExecutionConfig, ExprId, ObligationEquivConfig, ObligationEquivMismatchKind,
    ObligationEquivOutcome, PathExit, ProofObligation, ProofObligationBuilder,
    ProofObligationLimits, ProofOutputKind, SmtLibConfig, SmtLibEquivConfig, SymbolicProgram,
};
use architectura_core::{
    ArchManifest, ChoiceDomainRef, ChoiceId, ChoiceScope, RegisterId, RegisterRole,
};

const DEFAULT_ADDRESS: u64 = 0x1000;

/// Exit status returned by [`equiv_command`] to `main`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EquivExitCode {
    /// Proven equivalent (or SMT-LIB2 successfully exported).
    Equivalent = 0,
    /// Refuted with mismatch/counterexample.
    Inequivalent = 1,
    /// Undecided in-process (try `--smtlib` with Z3/Bitwuzla).
    Unknown = 3,
}

#[derive(Clone, Debug)]
pub(crate) struct SmtLibCliArgs {
    pub architecture: String,
    pub encoded: String,
    pub address: u64,
    pub simplify: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct EquivCliArgs {
    pub architecture: String,
    pub lhs_encoded: String,
    pub rhs_encoded: String,
    pub address: u64,
    pub no_flags: bool,
    pub regs: Option<Vec<String>>,
    pub emit_smtlib: bool,
    pub simplify_lhs: bool,
    pub simplify_rhs: bool,
    pub correlate_choices: bool,
}

pub(crate) fn parse_smtlib_args(args: &[String]) -> Result<SmtLibCliArgs, String> {
    if args.len() < 2 {
        return Err(
            "usage: archsem-export smtlib <arch> <hex> [--simplify] [--address <hex>]".to_owned(),
        );
    }
    let architecture = args[0].clone();
    let encoded = args[1].clone();
    let mut address = DEFAULT_ADDRESS;
    let mut simplify = false;
    let mut idx = 2;
    while idx < args.len() {
        match args[idx].as_str() {
            "--simplify" => simplify = true,
            "--address" => {
                idx += 1;
                let value = args
                    .get(idx)
                    .ok_or_else(|| "--address requires a hexadecimal value".to_owned())?;
                address = parse_address(value)?;
            }
            other => return Err(format!("unknown smtlib option {other:?}")),
        }
        idx += 1;
    }
    Ok(SmtLibCliArgs {
        architecture,
        encoded,
        address,
        simplify,
    })
}

pub(crate) fn parse_equiv_args(args: &[String]) -> Result<EquivCliArgs, String> {
    if args.len() < 3 {
        return Err(
            "usage: archsem-export equiv <arch> <lhs_hex> <rhs_hex> [--no-flags] [--regs r1,r2] [--smtlib] [--simplify-lhs] [--simplify-rhs] [--correlate-choices] [--address <hex>]"
                .to_owned(),
        );
    }
    let architecture = args[0].clone();
    let lhs_encoded = args[1].clone();
    let rhs_encoded = args[2].clone();
    let mut address = DEFAULT_ADDRESS;
    let mut no_flags = false;
    let mut regs: Option<Vec<String>> = None;
    let mut emit_smtlib = false;
    let mut simplify_lhs = false;
    let mut simplify_rhs = false;
    let mut correlate_choices = false;

    let mut idx = 3;
    while idx < args.len() {
        match args[idx].as_str() {
            "--no-flags" => no_flags = true,
            "--smtlib" => emit_smtlib = true,
            "--simplify-lhs" => simplify_lhs = true,
            "--simplify-rhs" => simplify_rhs = true,
            "--correlate-choices" => correlate_choices = true,
            "--regs" => {
                idx += 1;
                let list = args
                    .get(idx)
                    .ok_or_else(|| "--regs requires a comma-separated register list".to_owned())?;
                let parsed: Vec<String> = list
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .collect();
                if parsed.is_empty() {
                    return Err("--regs requires at least one register name".to_owned());
                }
                regs = Some(parsed);
            }
            "--address" => {
                idx += 1;
                let value = args
                    .get(idx)
                    .ok_or_else(|| "--address requires a hexadecimal value".to_owned())?;
                address = parse_address(value)?;
            }
            other => return Err(format!("unknown equiv option {other:?}")),
        }
        idx += 1;
    }
    Ok(EquivCliArgs {
        architecture,
        lhs_encoded,
        rhs_encoded,
        address,
        no_flags,
        regs,
        emit_smtlib,
        simplify_lhs,
        simplify_rhs,
        correlate_choices,
    })
}

pub(crate) fn smtlib_command(args: &SmtLibCliArgs) -> Result<String, String> {
    let target = parse_target_arch(&args.architecture)?;
    let bytes = parse_code_bytes(target, &args.encoded)?;
    let lifted =
        lift_sequence_obligation(target, &bytes, args.address, args.simplify, false, None)?;
    lifted
        .obligation
        .to_smtlib2(&SmtLibConfig::default())
        .map_err(|error| error.to_string())
}

pub(crate) fn equiv_command(args: &EquivCliArgs) -> Result<(String, EquivExitCode), String> {
    let target = parse_target_arch(&args.architecture)?;
    let lhs_bytes = parse_code_bytes(target, &args.lhs_encoded)?;
    let rhs_bytes = parse_code_bytes(target, &args.rhs_encoded)?;
    let filter_regs = match &args.regs {
        Some(names) => Some(
            names
                .iter()
                .map(|name| resolve_register_name(target, name))
                .collect::<Result<Vec<_>, _>>()?,
        ),
        None => None,
    };

    let lhs = lift_sequence_obligation(
        target,
        &lhs_bytes,
        args.address,
        args.simplify_lhs,
        args.no_flags,
        filter_regs.as_deref(),
    )?;
    let rhs = lift_sequence_obligation(
        target,
        &rhs_bytes,
        args.address,
        args.simplify_rhs,
        args.no_flags,
        filter_regs.as_deref(),
    )?;

    if args.emit_smtlib {
        let mut config = SmtLibEquivConfig {
            correlate_choices: args.correlate_choices,
            ..SmtLibEquivConfig::default()
        };
        if let Some(regs) = &filter_regs {
            config.outputs = Some(
                regs.iter()
                    .map(|&(id, bits)| ProofOutputKind::Register { id, bits })
                    .collect(),
            );
        }
        let script = export_equivalence_smtlib2(&lhs.obligation, &rhs.obligation, &config)
            .map_err(|error| error.to_string())?;
        return Ok((script, EquivExitCode::Equivalent));
    }

    let mut config = ObligationEquivConfig {
        correlate_choices: args.correlate_choices,
        ..ObligationEquivConfig::default()
    };
    if let Some(regs) = &filter_regs {
        config.outputs = Some(
            regs.iter()
                .map(|&(id, bits)| ProofOutputKind::Register { id, bits })
                .collect(),
        );
    }
    let report = check_obligation_equivalence(&lhs.obligation, &rhs.obligation, &config)
        .map_err(|error| error.to_string())?;

    let mut out = String::new();
    writeln!(out, "architecture: {}", arch_label(target)).unwrap();
    writeln!(out, "lhs: {}", lhs.disassembly.join("; ")).unwrap();
    writeln!(out, "rhs: {}", rhs.disassembly.join("; ")).unwrap();
    let outputs_list: Vec<String> = report
        .checked_outputs
        .iter()
        .map(|kind| format_output(target, kind))
        .collect();
    writeln!(out, "checked-outputs: {}", outputs_list.join(", ")).unwrap();

    let exit_code = match &report.outcome {
        ObligationEquivOutcome::Equivalent => {
            writeln!(out, "verdict: equivalent").unwrap();
            EquivExitCode::Equivalent
        }
        ObligationEquivOutcome::Inequivalent {
            output,
            reason,
            counterexample,
        } => {
            writeln!(out, "verdict: inequivalent").unwrap();
            let reason_str = match reason {
                ObligationEquivMismatchKind::Definedness => "definedness",
                ObligationEquivMismatchKind::Value => "value",
            };
            writeln!(
                out,
                "mismatch: {} ({reason_str})",
                format_output(target, output)
            )
            .unwrap();
            if let Some(witness) = counterexample {
                writeln!(out, "counterexample:").unwrap();
                for (name, value) in witness {
                    writeln!(out, "  {name} = {}", format_exact_bitvec(value)).unwrap();
                }
            }
            EquivExitCode::Inequivalent
        }
        ObligationEquivOutcome::Unknown { output, reason } => {
            writeln!(out, "verdict: unknown").unwrap();
            if let Some(output) = output {
                writeln!(out, "output: {}", format_output(target, output)).unwrap();
            }
            writeln!(out, "reason: {reason}").unwrap();
            EquivExitCode::Unknown
        }
    };
    Ok((out, exit_code))
}

struct LiftedObligation {
    disassembly: Vec<String>,
    obligation: ProofObligation,
}

fn lift_sequence_obligation(
    target: TargetArch,
    bytes: &[u8],
    address: u64,
    simplify: bool,
    no_flags: bool,
    filter_regs: Option<&[(RegisterId, u16)]>,
) -> Result<LiftedObligation, String> {
    let lifter = Lifter::builder(target)
        .simplify(simplify)
        .build()
        .map_err(|error| error.to_string())?;
    let instructions = lifter
        .lift_sequence(bytes, address)
        .map_err(|error| error.to_string())?;
    if instructions.is_empty() {
        return Err("instruction sequence must not be empty".to_owned());
    }

    let disassembly: Vec<String> = instructions
        .iter()
        .map(|insn| insn.metadata.disassembly.clone())
        .collect();

    let mut block = BasicBlock::new(BlockId(0), address);
    for insn in instructions {
        block.fragments.push(insn.fragment);
    }
    block.terminator = Terminator::Return { target: None };
    let mut function = Function::new(BlockId(0));
    function.insert_block(block);
    function
        .mark_complete()
        .map_err(|error| error.to_string())?;

    let manifest: &ArchManifest = lifter.manifest();
    let mut program = build_symbolic_program(&function, manifest)
        .map_err(|error| format!("symbolic program build failed: {error}"))?;
    let profile = default_machine_profile(&mut program)?;
    let report = execute(&mut program, &ExecutionConfig::default(), &profile);
    let returning: Vec<_> = report
        .paths
        .iter()
        .filter(|path| matches!(path.exit, PathExit::Return { .. }))
        .collect();
    if returning.len() != 1 {
        return Err(format!(
            "expected a single straight-line returning path, got {} returning path(s) out of {} total",
            returning.len(),
            report.paths.len()
        ));
    }
    let path = returning[0];

    let mut builder = ProofObligationBuilder::for_program(&program, path.ordinal);
    for &constraint in &path.constraints {
        builder
            .assumption(constraint)
            .map_err(|error| error.to_string())?;
    }
    for (reg, &value) in &path.registers {
        if no_flags && reg.id.role == RegisterRole::Flag {
            continue;
        }
        if let Some(allowed) = filter_regs
            && !allowed.iter().any(|&(id, _)| id == reg.id)
        {
            continue;
        }
        builder
            .output(
                ProofOutputKind::Register {
                    id: reg.id,
                    bits: reg.bits,
                },
                value,
            )
            .map_err(|error| error.to_string())?;
    }
    let obligation = builder
        .build(&ProofObligationLimits::STANDARD)
        .map_err(|error| error.to_string())?;

    Ok(LiftedObligation {
        disassembly,
        obligation,
    })
}

/// Machine-profile choices select one implementation's behavior (for example
/// the values a measured CPU gives an architecturally undefined flag), and
/// symbolic execution requires each to be bound. Both sides are checked on the
/// default profile: the least value each key's domain permits, which is what
/// the reference `ConcreteEnvironment` and the C API machine select when no
/// profile is supplied. That is the generic architectural model, whose
/// undefined values stay free choices.
fn default_machine_profile(
    program: &mut SymbolicProgram,
) -> Result<HashMap<ExprId, ExprId>, String> {
    let failed =
        |error: architectura::symex::ExprError| format!("machine-profile binding failed: {error}");
    let arena = program.arena();
    let mut sites = Vec::new();
    for index in 0..arena.choice_count() {
        let Some(site) = u32::try_from(index)
            .ok()
            .and_then(|index| arena.choice_expr(ChoiceId(index)))
        else {
            continue;
        };
        if let Some(spec) = arena.choice_spec(site).map_err(failed)?
            && spec.request.scope == ChoiceScope::MachineProfile
        {
            sites.push((site, spec.request));
        }
    }

    let arena = program.arena_mut();
    let mut bindings = HashMap::with_capacity(sites.len());
    for (site, request) in sites {
        let least = match request.domain {
            ChoiceDomainRef::Any => &[0][..],
            ChoiceDomainRef::Masked { known_one, .. } => known_one,
            ChoiceDomainRef::UnsignedRange { min, .. } => min,
            ChoiceDomainRef::Finite(values) => values
                .iter()
                .map(|value| value.limbs)
                .min_by(|a, b| compare_limbs(a, b))
                .ok_or("a machine-profile choice has an empty domain")?,
            _ => {
                return Err(format!(
                    "machine profile {:?} has a choice domain without a known default",
                    request.correlation
                ))
            }
        };
        let value = arena.constant(least, request.bits).map_err(failed)?;
        bindings.insert(site, value);
    }
    Ok(bindings)
}

/// Unsigned order of two little-endian limb lists; omitted high limbs are zero.
fn compare_limbs(a: &[u64], b: &[u64]) -> Ordering {
    (0..a.len().max(b.len()))
        .rev()
        .map(|index| {
            let limb = |limbs: &[u64]| limbs.get(index).copied().unwrap_or(0);
            limb(a).cmp(&limb(b))
        })
        .find(|order| order.is_ne())
        .unwrap_or(Ordering::Equal)
}

fn parse_target_arch(name: &str) -> Result<TargetArch, String> {
    match name {
        "x86" | "x86-64" | "x86_64" | "amd64" => Ok(TargetArch::X86_64),
        "x86-32" | "x86_32" | "i386" => Ok(TargetArch::X86_32),
        "x86-16" | "x86_16" => Ok(TargetArch::X86_16),
        "arm64" | "aarch64" => Ok(TargetArch::AArch64),
        other => Err(format!(
            "unknown architecture {other:?} (expected x86 | x86-64 | x86-32 | x86-16 | arm64)"
        )),
    }
}

fn arch_label(target: TargetArch) -> &'static str {
    match target {
        TargetArch::X86_64 => "x86-64",
        TargetArch::X86_32 => "x86-32",
        TargetArch::X86_16 => "x86-16",
        TargetArch::AArch64 => "aarch64",
        _ => "unknown",
    }
}

fn parse_address(value: &str) -> Result<u64, String> {
    let value = value.strip_prefix("0x").unwrap_or(value);
    u64::from_str_radix(value, 16).map_err(|error| format!("invalid hexadecimal address: {error}"))
}

fn parse_code_bytes(target: TargetArch, encoded: &str) -> Result<Vec<u8>, String> {
    if target.is_aarch64() {
        let mut bytes = Vec::new();
        for token in encoded
            .split(|c: char| c.is_ascii_whitespace() || c == ',' || c == ';')
            .filter(|s| !s.is_empty())
        {
            let compact: String = token
                .strip_prefix("0x")
                .unwrap_or(token)
                .chars()
                .filter(|c| *c != '_')
                .collect();
            if compact.len() != 8 {
                return Err(format!(
                    "AArch64 instruction word {token:?} must have 8 hex digits, got {}",
                    compact.len()
                ));
            }
            let word = u32::from_str_radix(&compact, 16)
                .map_err(|error| format!("invalid AArch64 word {token:?}: {error}"))?;
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        if bytes.is_empty() {
            return Err("AArch64 encoding must contain at least one 32-bit word".to_owned());
        }
        Ok(bytes)
    } else {
        let compact: String = encoded
            .strip_prefix("0x")
            .unwrap_or(encoded)
            .chars()
            .filter(|c| !c.is_ascii_whitespace() && *c != '_' && *c != ',' && *c != ';')
            .collect();
        if compact.is_empty() || !compact.len().is_multiple_of(2) {
            return Err("x86 encoding must contain complete hexadecimal byte pairs".to_owned());
        }
        compact
            .as_bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| {
                let s = core::str::from_utf8(pair).expect("hex pair is UTF-8");
                u8::from_str_radix(s, 16).map_err(|error| format!("invalid byte {s:?}: {error}"))
            })
            .collect()
    }
}

fn resolve_register_name(target: TargetArch, name: &str) -> Result<(RegisterId, u16), String> {
    let lower = name.to_ascii_lowercase();
    if target.is_x86() {
        use architectura::x86::regmap;
        let gpr_bits = match target {
            TargetArch::X86_64 => 64,
            TargetArch::X86_32 => 32,
            _ => 16,
        };
        let phys = |cid: u32, bits: u16| (RegisterId::physical(cid, regmap::ARCH), bits);
        let flag = |cid: u32| (RegisterId::flag(cid, regmap::ARCH), 1);
        let resolved = match lower.as_str() {
            "rax" | "eax" | "ax" => phys(regmap::RAX, gpr_bits),
            "rcx" | "ecx" | "cx" => phys(regmap::RCX, gpr_bits),
            "rdx" | "edx" | "dx" => phys(regmap::RDX, gpr_bits),
            "rbx" | "ebx" | "bx" => phys(regmap::RBX, gpr_bits),
            "rsp" | "esp" | "sp" => phys(regmap::RSP, gpr_bits),
            "rbp" | "ebp" | "bp" => phys(regmap::RBP, gpr_bits),
            "rsi" | "esi" | "si" => phys(regmap::RSI, gpr_bits),
            "rdi" | "edi" | "di" => phys(regmap::RDI, gpr_bits),
            "r8" => phys(8, gpr_bits),
            "r9" => phys(9, gpr_bits),
            "r10" => phys(10, gpr_bits),
            "r11" => phys(regmap::R11, gpr_bits),
            "r12" => phys(12, gpr_bits),
            "r13" => phys(13, gpr_bits),
            "r14" => phys(14, gpr_bits),
            "r15" => phys(15, gpr_bits),
            "cf" => flag(regmap::CF),
            "pf" => flag(regmap::PF),
            "af" => flag(regmap::AF),
            "zf" => flag(regmap::ZF),
            "sf" => flag(regmap::SF),
            "of" => flag(regmap::OF),
            "df" => flag(regmap::DF),
            _ => {
                if let Some(rest) = lower.strip_prefix("xmm")
                    && let Ok(n) = rest.parse::<u32>()
                    && n < 32
                {
                    phys(regmap::VEC_BASE + n, 512)
                } else if let Some(rest) = lower.strip_prefix("ymm")
                    && let Ok(n) = rest.parse::<u32>()
                    && n < 32
                {
                    phys(regmap::VEC_BASE + n, 512)
                } else if let Some(rest) = lower.strip_prefix("zmm")
                    && let Ok(n) = rest.parse::<u32>()
                    && n < 32
                {
                    phys(regmap::VEC_BASE + n, 512)
                } else {
                    return Err(format!("unknown x86 register name {name:?}"));
                }
            }
        };
        Ok(resolved)
    } else {
        use architectura::arm64::regmap;
        let phys = |cid: u32, bits: u16| (RegisterId::physical(cid, regmap::ARCH), bits);
        let flag = |cid: u32| (RegisterId::flag(cid, regmap::ARCH), 1);
        let resolved = match lower.as_str() {
            "sp" => phys(regmap::SP, 64),
            "n" => flag(regmap::N),
            "z" => flag(regmap::Z),
            "c" => flag(regmap::C),
            "v" => flag(regmap::V),
            _ => {
                if let Some(rest) = lower.strip_prefix('x').or_else(|| lower.strip_prefix('w'))
                    && let Ok(n) = rest.parse::<u32>()
                    && n <= 30
                {
                    phys(n, 64)
                } else if let Some(rest) = lower
                    .strip_prefix('v')
                    .or_else(|| lower.strip_prefix('q'))
                    .or_else(|| lower.strip_prefix('d'))
                    .or_else(|| lower.strip_prefix('s'))
                    && let Ok(n) = rest.parse::<u32>()
                    && n < 32
                {
                    phys(regmap::VEC_BASE + n, 128)
                } else {
                    return Err(format!("unknown AArch64 register name {name:?}"));
                }
            }
        };
        Ok(resolved)
    }
}

fn format_output(target: TargetArch, kind: &ProofOutputKind) -> String {
    match kind {
        ProofOutputKind::Register { id, bits } => {
            format!("{} ({bits}b)", format_register_id(target, *id))
        }
        other => format!("{other:?}"),
    }
}

fn format_register_id(target: TargetArch, id: RegisterId) -> String {
    if target.is_x86() {
        use architectura::x86::regmap;
        match id.role {
            RegisterRole::Physical => match id.cid {
                regmap::RAX => "RAX".to_owned(),
                regmap::RCX => "RCX".to_owned(),
                regmap::RDX => "RDX".to_owned(),
                regmap::RBX => "RBX".to_owned(),
                regmap::RSP => "RSP".to_owned(),
                regmap::RBP => "RBP".to_owned(),
                regmap::RSI => "RSI".to_owned(),
                regmap::RDI => "RDI".to_owned(),
                8..=15 => format!("R{}", id.cid),
                cid if (regmap::VEC_BASE..regmap::VEC_BASE + 32).contains(&cid) => {
                    format!("ZMM{}", cid - regmap::VEC_BASE)
                }
                cid => format!("phys#{cid}"),
            },
            RegisterRole::Flag => match id.cid {
                regmap::CF => "CF".to_owned(),
                regmap::PF => "PF".to_owned(),
                regmap::AF => "AF".to_owned(),
                regmap::ZF => "ZF".to_owned(),
                regmap::SF => "SF".to_owned(),
                regmap::OF => "OF".to_owned(),
                regmap::DF => "DF".to_owned(),
                cid => format!("flag#{cid}"),
            },
            role => format!("{role:?}#{}", id.cid),
        }
    } else {
        use architectura::arm64::regmap;
        match id.role {
            RegisterRole::Physical => match id.cid {
                0..=30 => format!("X{}", id.cid),
                regmap::SP => "SP".to_owned(),
                cid if (regmap::VEC_BASE..regmap::VEC_BASE + 32).contains(&cid) => {
                    format!("V{}", cid - regmap::VEC_BASE)
                }
                cid => format!("phys#{cid}"),
            },
            RegisterRole::Flag => match id.cid {
                regmap::N => "N".to_owned(),
                regmap::Z => "Z".to_owned(),
                regmap::C => "C".to_owned(),
                regmap::V => "V".to_owned(),
                cid => format!("flag#{cid}"),
            },
            role => format!("{role:?}#{}", id.cid),
        }
    }
}

fn format_exact_bitvec(value: &architectura_core::ExactBitVec) -> String {
    let limbs = value.limbs();
    let mut s = String::from("0x");
    for (idx, &limb) in limbs.iter().rev().enumerate() {
        if idx == 0 {
            write!(s, "{limb:x}").unwrap();
        } else {
            write!(s, "{limb:016x}").unwrap();
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smtlib_subcommand_exports_valid_qfbv_for_x86_and_arm64() {
        let x86_args = parse_smtlib_args(&["x86".to_owned(), "48 01 d8".to_owned()]).unwrap();
        let x86_smt = smtlib_command(&x86_args).unwrap();
        assert!(x86_smt.contains("(set-logic QF_BV)"));
        assert!(x86_smt.contains("(bvadd"));
        assert!(x86_smt.contains("(check-sat)"));

        let arm_args = parse_smtlib_args(&["arm64".to_owned(), "8b020020".to_owned()]).unwrap();
        let arm_smt = smtlib_command(&arm_args).unwrap();
        assert!(arm_smt.contains("(set-logic QF_BV)"));
        assert!(arm_smt.contains("(bvadd"));
    }

    #[test]
    fn equiv_subcommand_proves_and_refutes_x86_and_arm64_pairs() {
        // x86: add rax, rax (48 01 c0) vs shl rax, 1 (48 d1 e0), ignoring flags -> equivalent
        let eq_args = parse_equiv_args(&[
            "x86".to_owned(),
            "48 01 c0".to_owned(),
            "48 d1 e0".to_owned(),
            "--no-flags".to_owned(),
        ])
        .unwrap();
        let (report, code) = equiv_command(&eq_args).unwrap();
        assert_eq!(code, EquivExitCode::Equivalent, "{report}");
        assert!(report.contains("verdict: equivalent"));

        // x86: add rax, rbx (48 01 d8) vs lea rax, [rax+rbx] (48 8d 04 18)
        // With --no-flags -> equivalent; with flags -> inequivalent!
        let lea_eq = parse_equiv_args(&[
            "x86".to_owned(),
            "48 01 d8".to_owned(),
            "48 8d 04 18".to_owned(),
            "--no-flags".to_owned(),
        ])
        .unwrap();
        let (report, code) = equiv_command(&lea_eq).unwrap();
        assert_eq!(code, EquivExitCode::Equivalent, "{report}");

        let lea_neq = parse_equiv_args(&[
            "x86".to_owned(),
            "48 01 d8".to_owned(),
            "48 8d 04 18".to_owned(),
        ])
        .unwrap();
        let (report, code) = equiv_command(&lea_neq).unwrap();
        assert_eq!(code, EquivExitCode::Inequivalent, "{report}");
        assert!(report.contains("verdict: inequivalent"));

        // x86: --smtlib emits a valid SMT-LIB2 refutation query
        let smt_args = parse_equiv_args(&[
            "x86".to_owned(),
            "31 c0".to_owned(),
            "29 c0".to_owned(),
            "--regs".to_owned(),
            "rax,zf,sf,cf,of,pf".to_owned(),
            "--smtlib".to_owned(),
        ])
        .unwrap();
        let (smt, code) = equiv_command(&smt_args).unwrap();
        assert_eq!(code, EquivExitCode::Equivalent);
        assert!(smt.contains("(set-logic QF_BV)"));
        assert!(smt.contains("(check-sat)"));

        // arm64: add x0, x1, x1 (8b010020) vs lsl x0, x1, #1 (d37ff820) -> equivalent!
        let arm_eq = parse_equiv_args(&[
            "arm64".to_owned(),
            "8b010020".to_owned(),
            "d37ff820".to_owned(),
        ])
        .unwrap();
        let (report, code) = equiv_command(&arm_eq).unwrap();
        assert_eq!(code, EquivExitCode::Equivalent, "{report}");
    }
}
