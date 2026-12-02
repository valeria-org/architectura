//! Program → Rust source generation — the **optional zero-cost path** (proposal
//! §11.5). A `build.rs` can compile the `const` [`SemProgram`]s of a built-in
//! architecture into straight-line Rust that calls [`LiftCtx`](crate::LiftCtx) /
//! [`IrEmitter`](crate::IrEmitter) directly, so the shipped handler has *no*
//! interpreter overhead — programs are the source of truth, the generated Rust is
//! the optimized artifact. Custom architectures interpret at runtime (fine —
//! lifting is not the hot path).
//!
//! [`emit_rust`] covers the declarative/procedural straight-line subset (the L1/L2
//! patterns and simple L3 bodies). It returns `None` for programs using control
//! structures or side-effecting ops it does not specialize (`StaticIf`, `Unroll`,
//! `VLoop`, `Intrinsic`, `TrapIf`, FP/atomic/exclusive, indexed registers) — a
//! `build.rs` simply leaves those to the interpreter. The generated body is meant
//! to be spliced into
//! `fn(&mut LiftCtx<E>, &dyn InsnView) -> ControlEffect<E::Value>`.

use core::fmt::Write;

use crate::register::{RegisterId, RegisterRole};
use crate::vm::{CondSrc, EffectSpec, ImmExpr, MicroOp, RegRef, SemProgram};

/// Emit a Rust function *body* equivalent to `prog`, or `None` if it uses ops
/// outside the codegen subset.
pub fn emit_rust(prog: &SemProgram) -> Option<String> {
    let mut out = String::new();
    let mut slot_widths = vec![None; prog.n_slots as usize];
    out.push_str("// generated from a SemProgram — do not edit by hand\n");
    emit_ops(prog.ops, &mut out, &mut slot_widths)?;
    // Programs that don't end in an explicit RETURN fall through.
    if !out
        .trim_end()
        .ends_with("return architectura_core::ControlEffect::FallThrough;")
    {
        out.push_str("architectura_core::ControlEffect::FallThrough\n");
    }
    Some(out)
}

fn emit_ops(ops: &[MicroOp], out: &mut String, slot_widths: &mut [Option<String>]) -> Option<()> {
    for op in ops {
        emit_op(*op, out, slot_widths)?;
    }
    Some(())
}

fn emit_op(op: MicroOp, out: &mut String, slot_widths: &mut [Option<String>]) -> Option<()> {
    match op {
        MicroOp::ReadOp { dst, op, w } => {
            let bits = width(w)?;
            let _ = writeln!(out, "let v{dst} = ctx.read_operand(insn, {op}, {bits});");
            remember_width(slot_widths, dst, bits)?;
        }
        MicroOp::WriteOp { op, src } => {
            let _ = writeln!(out, "ctx.write_dst(insn, {op}, v{src}.clone());");
        }
        MicroOp::EffAddr { dst, op } => {
            let _ = writeln!(out, "let v{dst} = ctx.effective_address(insn, {op});");
            remember_width(
                slot_widths,
                dst,
                format!("ctx.effective_address_bits(insn, {op})"),
            )?;
        }
        MicroOp::EffOffset { dst, op } => {
            let _ = writeln!(out, "let v{dst} = ctx.effective_offset(insn, {op});");
            remember_width(
                slot_widths,
                dst,
                format!("ctx.effective_address_bits(insn, {op})"),
            )?;
        }
        MicroOp::ApplyWriteback { op } => {
            let _ = writeln!(
                out,
                "if let architectura_core::OperandView::Memory(memory) = insn.operand({op}) {{ ctx.apply_writeback(&memory); }} else {{ unreachable!(\"verified ApplyWriteback operand must be memory\"); }}"
            );
        }
        MicroOp::Const { dst, val, w } => {
            let bits = width(w)?;
            let _ = writeln!(
                out,
                "let v{dst} = ctx.emitter.imm_signed(({}) as i64, {});",
                imm(val)?,
                bits
            );
            remember_width(slot_widths, dst, bits)?;
        }
        MicroOp::Choice { .. } => return None,
        MicroOp::ReadReg { dst, reg, w } => {
            let id = named(reg)?;
            let bits = width(w)?;
            let _ = writeln!(
                out,
                "let v{dst} = ctx.emitter.reg(architectura_core::RegisterDesc::new({}, {}));",
                reg_id(id),
                bits
            );
            remember_width(slot_widths, dst, bits)?;
        }
        MicroOp::WriteReg { reg, src, w } => {
            let id = named(reg)?;
            let _ = writeln!(
                out,
                "ctx.emitter.write_reg(architectura_core::RegisterDesc::new({}, {}), v{src}.clone());",
                reg_id(id),
                width(w)?
            );
        }
        MicroOp::ReadFlag { dst, flag } => {
            let _ = writeln!(
                out,
                "let v{dst} = ctx.read_flag(architectura_core::Flag::{flag:?});"
            );
            remember_width(slot_widths, dst, "1u16".into())?;
        }
        MicroOp::WriteFlag { flag, src } => {
            let _ = writeln!(
                out,
                "ctx.write_flag(architectura_core::Flag::{flag:?}, v{src}.clone());"
            );
        }
        MicroOp::BinOp { dst, op, a, b, w } => {
            let bits = width(w)?;
            let _ = writeln!(out, "let v{dst} = ctx.emitter.binop(architectura_core::BinOp::{op:?}, v{a}.clone(), v{b}.clone(), {bits});");
            let result_bits = if matches!(op, crate::BinOp::MulWideU | crate::BinOp::MulWideS) {
                format!("({bits}).saturating_mul(2)")
            } else {
                bits
            };
            remember_width(slot_widths, dst, result_bits)?;
        }
        MicroOp::UnOp { dst, op, a, w } => {
            let bits = width(w)?;
            let _ = writeln!(
                out,
                "let v{dst} = ctx.emitter.unop(architectura_core::UnOp::{op:?}, v{a}.clone(), {bits});"
            );
            remember_width(slot_widths, dst, bits)?;
        }
        MicroOp::Cmp { dst, op, a, b } => {
            let _ = writeln!(out, "let v{dst} = ctx.emitter.compare(architectura_core::CmpOp::{op:?}, v{a}.clone(), v{b}.clone());");
            remember_width(slot_widths, dst, "1u16".into())?;
        }
        MicroOp::Zext { dst, a, w } => {
            let bits = width(w)?;
            let _ = writeln!(out, "let v{dst} = ctx.emitter.zext(v{a}.clone(), {bits});");
            remember_width(slot_widths, dst, bits)?;
        }
        MicroOp::Sext { dst, a, w } => {
            let bits = width(w)?;
            let _ = writeln!(out, "let v{dst} = ctx.emitter.sext(v{a}.clone(), {bits});");
            remember_width(slot_widths, dst, bits)?;
        }
        MicroOp::Trunc { dst, a, w } => {
            let bits = width(w)?;
            let _ = writeln!(out, "let v{dst} = ctx.emitter.trunc(v{a}.clone(), {bits});");
            remember_width(slot_widths, dst, bits)?;
        }
        MicroOp::Snapshot { dst, a, w } => {
            let bits = width(w)?;
            let _ = writeln!(
                out,
                "let v{dst} = ctx.emitter.snapshot(v{a}.clone(), {bits});"
            );
            remember_width(slot_widths, dst, bits)?;
        }
        MicroOp::Load { dst, addr, w } => {
            let bits = width(w)?;
            let _ = writeln!(
                out,
                "let m{dst} = ctx.default_memory_request({bits});\nlet v{dst} = ctx.emitter.load(v{addr}.clone(), m{dst});"
            );
            remember_width(slot_widths, dst, bits)?;
        }
        MicroOp::Store { addr, src } => {
            let bits = recalled_width(slot_widths, src)?;
            let _ = writeln!(out, "let mstore_{addr}_{src} = ctx.default_memory_request({bits});\nctx.emitter.store(v{addr}.clone(), v{src}.clone(), mstore_{addr}_{src});");
        }
        MicroOp::Select { dst, cond, a, b } => {
            let _ = writeln!(
                out,
                "let v{dst} = ctx.emitter.select(v{cond}.clone(), v{a}.clone(), v{b}.clone());"
            );
            let bits = recalled_width(slot_widths, a)?;
            remember_width(slot_widths, dst, bits)?;
        }
        MicroOp::EmitFlags {
            kind,
            result,
            a,
            b,
            w,
        } => {
            let _ = writeln!(out, "ctx.emit_flags(architectura_core::ArithKind::{kind:?}, v{result}.clone(), v{a}.clone(), v{b}.clone(), {});", width(w)?);
        }
        MicroOp::EvalCond {
            dst,
            cond: CondSrc::Lit(c),
        } => {
            let _ = writeln!(
                out,
                "let v{dst} = ctx.eval_cond(architectura_core::Cond::{c:?});"
            );
            remember_width(slot_widths, dst, "1u16".into())?;
        }
        MicroOp::Return(EffectSpec::FallThrough) => {
            out.push_str("return architectura_core::ControlEffect::FallThrough;\n");
        }
        // Everything else (control structures, side-effecting/multi-output ops) is
        // left to the interpreter.
        _ => return None,
    }
    Some(())
}

fn remember_width(slot_widths: &mut [Option<String>], slot: u16, bits: String) -> Option<()> {
    *slot_widths.get_mut(slot as usize)? = Some(bits);
    Some(())
}

fn recalled_width(slot_widths: &[Option<String>], slot: u16) -> Option<String> {
    slot_widths.get(slot as usize)?.clone()
}

/// A `u16` width expression.
fn width(e: ImmExpr) -> Option<String> {
    Some(format!("(({}) as u16)", imm(e)?))
}

/// An `i64` emit-time integer expression.
fn imm(e: ImmExpr) -> Option<String> {
    Some(match e {
        ImmExpr::Lit(n) => format!("{n}i64"),
        ImmExpr::DstWidth => "(ctx.dst_width(insn) as i64)".into(),
        ImmExpr::DstWidthX2 => "(ctx.dst_width(insn) as i64 * 2)".into(),
        ImmExpr::HalfDst => "((ctx.dst_width(insn) as i64 / 2).max(1))".into(),
        ImmExpr::OperandWidth(i) => format!("(ctx.operand_bits(insn, {i}) as i64)"),
        ImmExpr::SystemRegisterSelectorOfOperand(i) => format!(
            "(match insn.operand({i}usize) {{ architectura_core::OperandView::SystemRegister(selector) => selector.encoding() as i64, _ => 0i64 }})"
        ),
        ImmExpr::StackWidth => "(ctx.profile.stack_width as i64)".into(),
        ImmExpr::AddrWidth => "(ctx.profile.addr_bits as i64)".into(),
        ImmExpr::Add(a, b) => format!("({} + {})", imm(*a)?, imm(*b)?),
        ImmExpr::Sub(a, b) => format!("({} - {})", imm(*a)?, imm(*b)?),
        ImmExpr::Mul(a, b) => format!("({} * {})", imm(*a)?, imm(*b)?),
        ImmExpr::Shl(a, b) => format!("({} << {})", imm(*a)?, imm(*b)?),
        ImmExpr::Shr(a, b) => format!("({} >> {})", imm(*a)?, imm(*b)?),
        ImmExpr::And(a, b) => format!("({} & {})", imm(*a)?, imm(*b)?),
        _ => return None,
    })
}

fn named(reg: RegRef) -> Option<RegisterId> {
    match reg {
        RegRef::Named(id) => Some(id),
        _ => None, // Indexed / StackPointer — outside the codegen subset
    }
}

fn reg_id(id: RegisterId) -> String {
    let role = match id.role {
        RegisterRole::Flag => "Flag",
        RegisterRole::System => "System",
        RegisterRole::ProgramCounter => "ProgramCounter",
        _ => "Physical", // Physical + any future non_exhaustive variant
    };
    format!(
        "architectura_core::RegisterId {{ cid: {}, arch: {}, offset: {}, role: architectura_core::RegisterRole::{role} }}",
        id.cid, id.arch, id.offset
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::BinOp as Bin;
    use crate::vm::BuildPred;
    use crate::vm::ImmExprRef::*;
    use crate::vm::MicroOpRef::*;
    use crate::ArithKind;

    /// The ADD program compiles to straight-line Rust calling the same helpers.
    #[test]
    fn add_program_generates_rust() {
        static ADD: SemProgram = SemProgram::new(
            3,
            &[
                ReadOp {
                    dst: 0,
                    op: 0,
                    w: DstWidth,
                },
                ReadOp {
                    dst: 1,
                    op: 1,
                    w: DstWidth,
                },
                BinOp {
                    dst: 2,
                    op: Bin::Add,
                    a: 0,
                    b: 1,
                    w: DstWidth,
                },
                WriteOp { op: 0, src: 2 },
                EmitFlags {
                    kind: ArithKind::Add,
                    result: 2,
                    a: 0,
                    b: 1,
                    w: DstWidth,
                },
                Return(EffectSpec::FallThrough),
            ],
        );
        let src = emit_rust(&ADD).expect("ADD is in the codegen subset");
        assert!(src.contains("ctx.read_operand(insn, 0"));
        assert!(src.contains("ctx.emitter.binop(architectura_core::BinOp::Add"));
        assert!(src.contains("ctx.write_dst(insn, 0"));
        assert!(src.contains("ctx.emit_flags(architectura_core::ArithKind::Add"));
        assert!(src.trim_end().ends_with("ControlEffect::FallThrough;"));
    }

    /// A program with a `StaticIf` is outside the subset → `None`, so a build.rs
    /// leaves it to the interpreter.
    #[test]
    fn control_structures_bail_to_interpreter() {
        static P: SemProgram = SemProgram::new(
            0,
            &[StaticIf {
                pred: BuildPred::DstWidthEq(8),
                then: &[],
                els: &[],
            }],
        );
        assert!(emit_rust(&P).is_none());
    }

    #[test]
    fn memory_codegen_preserves_load_and_store_widths_in_requests() {
        static P: SemProgram = SemProgram::new(
            3,
            &[
                Const {
                    dst: 0,
                    val: Lit(0x1000),
                    w: AddrWidth,
                },
                Const {
                    dst: 1,
                    val: Lit(0x1234),
                    w: Lit(16),
                },
                Store { addr: 0, src: 1 },
                Load {
                    dst: 2,
                    addr: 0,
                    w: Lit(32),
                },
                ApplyWriteback { op: 2 },
                Return(EffectSpec::FallThrough),
            ],
        );
        let src = emit_rust(&P).expect("memory program is in the codegen subset");
        assert!(src.contains("default_memory_request(((16i64) as u16))"));
        assert!(src.contains("default_memory_request(((32i64) as u16))"));
        assert!(src.contains("ctx.emitter.store(v0.clone(), v1.clone(), mstore_0_1)"));
        assert!(src.contains("ctx.emitter.load(v0.clone(), m2)"));
        assert!(src.contains("ctx.apply_writeback(&memory)"));
    }
}
