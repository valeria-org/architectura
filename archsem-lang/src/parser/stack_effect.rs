//! Expand the EVM stack calling convention before ordinary template lowering.

use super::Parser;
use crate::ast::{
    ControlEffect, FaultStmt, FinishEffect, FinishStmt, LetStmt, MetaExpr, Rvalue, Spanned,
    StackEffectDecl, Stmt, TypeParam, WriteRegStmt, WriteStmt,
};
use crate::diag::{Diagnostic, Span};
use crate::lexer::TokenKind;

impl Parser<'_> {
    pub(super) fn parse_stack_effect(
        &mut self,
        type_params: &[TypeParam],
    ) -> Result<StackEffectDecl, Diagnostic> {
        self.expect_keyword("stack")?;
        self.expect_keyword("evm")?;
        // The ordinary operator resolver consults template parameters before
        // builtins. Don't let a parameter replace a compiler-authored check
        // or the arithmetic that adjusts SP.
        for param in type_params {
            if matches!(param.name.node.as_str(), "ult" | "ugt" | "sub" | "add") {
                return Err(self.error(
                    param.name.span,
                    "type parameter shadows an EVM stack operator",
                ));
            }
        }
        if self.is_keyword("swap") {
            self.bump();
            self.expect(&TokenKind::LParen, "after stack swap")?;
            self.expect(&TokenKind::RParen, "in stack swap()")?;
            return Ok(StackEffectDecl::Swap);
        }
        let peek = self.is_keyword("peek");
        if peek {
            self.bump();
        }
        let inputs = self.parse_parenthesized_idents("stack input names")?;
        self.expect(&TokenKind::RArrow, "before stack outputs")?;
        let outputs = self.parse_parenthesized_idents("stack output names")?;
        if let Some(out) = outputs.iter().find(|out| out.node == "_") {
            return Err(self.error(
                out.span,
                "`_` discards a stack input; it cannot be an output",
            ));
        }
        if peek {
            return match (&inputs[..], &outputs[..]) {
                ([value], [out]) if out.node == value.node => Ok(StackEffectDecl::Peek {
                    value: value.clone(),
                }),
                _ => Err(self.error(
                    self.previous_span(),
                    "stack peek must have one input and return that same name",
                )),
            };
        }
        if let Some(excess) = inputs.get(usize::from(u8::MAX)) {
            return Err(self.error(excess.span, "at most 255 EVM stack inputs are supported"));
        }
        let mut names = std::collections::HashSet::with_capacity(inputs.len());
        for input in &inputs {
            if input.node != "_" && !names.insert(&input.node) {
                return Err(self.error(
                    input.span,
                    format!("duplicate stack input `{}`", input.node),
                ));
            }
        }
        if let Some(extra) = outputs.get(1) {
            return Err(self.error(extra.span, "at most one EVM stack output is supported"));
        }
        Ok(StackEffectDecl::Apply {
            inputs,
            output: outputs.into_iter().next(),
        })
    }
}

fn body_fault(name: &str) -> bool {
    !matches!(name, "EVM_STACK_UNDERFLOW" | "EVM_STACK_OVERFLOW")
}

/// Only the last, top-level statement may transfer control. A conditional
/// exceptional exit is written as `fault ... when ...` *before* the commit.
fn terminal(stmt: &Stmt) -> bool {
    let Stmt::Control(control) = stmt else {
        return false;
    };
    match &control.effect {
        ControlEffect::Stop { .. }
        | ControlEffect::Jump { .. }
        | ControlEffect::Branch { .. }
        | ControlEffect::Switch { .. } => true,
        ControlEffect::Trap {
            fault,
            condition: None,
            payload: None,
        } => body_fault(&fault.node),
        _ => false,
    }
}

/// Check authored statements before mixing them with privileged stack I/O.
fn validate_body(
    body: &mut [Stmt],
    inputs: &[Spanned<String>],
    decoder_start: Option<usize>,
) -> Result<(), Diagnostic> {
    let body_register = |s: &str| !matches!(s, "EVM_SP" | "stack_pointer");
    let check_binding = |name: &Spanned<String>| {
        if name.node != "_" && inputs.iter().any(|v| v.node == name.node) {
            Err(Diagnostic::error(name.span, "cannot rebind a stack input"))
        } else {
            Ok(())
        }
    };
    for stmt in body {
        match stmt {
            Stmt::Let(binding) => {
                check_binding(&binding.name)?;
                match &binding.value {
                    Rvalue::Const { .. } | Rvalue::BinOp { .. } | Rvalue::UnOp { .. }
                    | Rvalue::Cmp { .. } | Rvalue::Select { .. } | Rvalue::Resize { .. }
                    | Rvalue::Snapshot { .. } | Rvalue::Zext { .. } | Rvalue::Sext { .. }
                    | Rvalue::Trunc { .. } | Rvalue::BitSlice { .. } | Rvalue::BitInsert { .. }
                    | Rvalue::FunnelShift { .. } | Rvalue::Load { .. } | Rvalue::LoadCond { .. } => {}
                    Rvalue::ReadReg { register, index: None, .. } if body_register(&register.node) => {}
                    // An explicit, discard-only observation (e.g. STOP). Never
                    // expose the value through `_` or add a read to every no-op.
                    Rvalue::ReadReg { register, index: None, width: MetaExpr::Lit(width), .. }
                        if binding.name.node == "_" && register.node == "EVM_SP" && width.node == 64 => {
                            binding.name.node = "__asem_#discard_sp".into();
                        }
                    Rvalue::ReadOperand { operand: MetaExpr::Lit(i), .. }
                        if decoder_start.is_some_and(|first| i.node >= first as i64) => {}
                    other => return Err(Diagnostic::error(other.span(), "unsupported stack body expression; use bound stack inputs, scalar computations, memory, or a nonstack register")),
                }
            }
            Stmt::SelectArm { body, .. } => validate_body(body, inputs, decoder_start)?,
            Stmt::StaticFor(loop_) => validate_body(&mut loop_.body, inputs, decoder_start)?,
            Stmt::OpaqueIntrinsic(call) => {
                // The contract itself is checked at instantiation, after
                // substituting opaque template parameters and register IDs.
                for dst in &call.destinations {
                    check_binding(dst)?;
                }
            }
            Stmt::WriteReg(write) if write.index.is_none() && body_register(&write.register.node) => {}
            Stmt::Store(_) | Stmt::StoreCond(_) | Stmt::ProbeWrite(_) => {}
            Stmt::Fault(fault) if fault.condition.is_some() && body_fault(&fault.name.node) => {}
            _ => return Err(Diagnostic::error(crate::lower::stmt_span(stmt), "unsupported stack body statement; stack I/O and bounds checks are implicit, and control must be last")),
        }
    }
    Ok(())
}

fn binds_output(body: &[Stmt], output: &str) -> bool {
    body.iter().any(|stmt| match stmt {
        Stmt::Let(binding) => binding.name.node == output,
        Stmt::OpaqueIntrinsic(call) => call.destinations.iter().any(|d| d.node == output),
        Stmt::StaticFor(loop_) => binds_output(&loop_.body, output),
        _ => false,
    })
}

pub(super) fn expand(
    effect: &StackEffectDecl,
    mut body: Vec<Stmt>,
    span: Span,
) -> Result<Vec<Stmt>, Diagnostic> {
    let (inputs, output, pops, decoder_start) = match effect {
        StackEffectDecl::Apply { inputs, output } => (
            inputs.as_slice(),
            output.as_ref(),
            inputs.len(),
            Some(inputs.len() + usize::from(output.is_some())),
        ),
        StackEffectDecl::Peek { value } => (std::slice::from_ref(value), Some(value), 0, None),
        StackEffectDecl::Swap => {
            if let Some(stmt) = body.first() {
                return Err(Diagnostic::error(
                    crate::lower::stmt_span(stmt),
                    "stack swap() requires an empty body",
                ));
            }
            (&[][..], None, 0, None)
        }
    };
    let terminal = if body.last().is_some_and(terminal) {
        body.pop()
    } else {
        None
    };
    validate_body(&mut body, inputs, decoder_start)?;
    if let Some(out) = output
        && !inputs.iter().any(|input| input.node == out.node)
        && !binds_output(&body, &out.node)
    {
        return Err(Diagnostic::error(
            out.span,
            format!("unbound EVM stack output `{}`", out.node),
        ));
    }

    // `__asem_` hides these compiler slots from source schematics; `#`
    // separates them from every authored binding and `#tmp_` inline value.
    const SP: &str = "__asem_#sp";
    // The two check operands die at each trap; neither crosses the body.
    // Rebind these private slots for the next check and the final SP update.
    const COUNT: &str = "__asem_#count";
    const TMP: &str = "__asem_#tmp";

    let delta = i64::from(output.is_some()) - pops as i64;
    let mut stmts = Vec::with_capacity(body.len() + inputs.len() + 13);
    let name = |s: &str| Spanned::new(s.to_owned(), span);
    let lit = |n| MetaExpr::Lit(Spanned::new(n, span));
    let bind = |name: Spanned<String>, value| {
        Stmt::Let(LetStmt {
            name,
            slot: None,
            value,
            span,
        })
    };
    let constant = |n| Rvalue::Const {
        value: lit(n),
        width: lit(64),
        span,
    };
    let read = |i, w| Rvalue::ReadOperand {
        operand: lit(i),
        width: lit(w),
        span,
    };
    let compare = |op, rhs| Rvalue::Cmp {
        op: name(op),
        lhs: name(SP),
        rhs: name(rhs),
        span,
    };
    let trap = |kind, cond| {
        Stmt::Fault(FaultStmt {
            name: name(kind),
            condition: Some(name(cond)),
            code: None,
            span,
        })
    };
    let write_word = |i, value: Spanned<String>| {
        Stmt::Write(WriteStmt {
            operand: lit(i),
            span: value.span,
            value,
            expected_width: Some(256),
        })
    };

    // Peek and swap get their checked depth from the decoder. All bounds
    // checks precede every stack-cell access and authored effect.
    let dynamic_depth = matches!(effect, StackEffectDecl::Peek { .. } | StackEffectDecl::Swap);
    if !inputs.is_empty() || delta != 0 || dynamic_depth {
        stmts.push(bind(
            name(SP),
            Rvalue::ReadReg {
                register: name("EVM_SP"),
                index: None,
                width: lit(64),
                span,
            },
        ));
    }
    if !inputs.is_empty() || dynamic_depth {
        let depth = if dynamic_depth {
            read(2, 64)
        } else {
            constant(pops as i64)
        };
        stmts.push(bind(name(COUNT), depth));
        stmts.push(bind(name(TMP), compare("ult", COUNT)));
        stmts.push(trap("EVM_STACK_UNDERFLOW", TMP));
    }
    if delta > 0 {
        stmts.push(bind(name(COUNT), constant(1024 - delta)));
        stmts.push(bind(name(TMP), compare("ugt", COUNT)));
        stmts.push(trap("EVM_STACK_OVERFLOW", TMP));
    }
    for (i, input) in inputs.iter().enumerate() {
        if input.node != "_" {
            stmts.push(bind(input.clone(), read(i as i64, 256)));
        }
    }

    if matches!(effect, StackEffectDecl::Swap) {
        // Both snapshots must precede the first write.
        const TOP: &str = "__asem_#top";
        const DEEP: &str = "__asem_#deep";
        stmts.push(bind(name(TOP), read(0, 256)));
        stmts.push(bind(name(DEEP), read(1, 256)));
        stmts.push(write_word(0, name(DEEP)));
        stmts.push(write_word(1, name(TOP)));
    }
    stmts.extend(body);
    if let Some(output) = output {
        stmts.push(write_word(inputs.len() as i64, output.clone()));
    }
    if delta != 0 {
        stmts.push(bind(name(COUNT), constant(delta.abs())));
        stmts.push(bind(
            name(TMP),
            Rvalue::BinOp {
                op: name(if delta > 0 { "add" } else { "sub" }),
                lhs: name(SP),
                rhs: name(COUNT),
                width: lit(64),
                span,
            },
        ));
        stmts.push(Stmt::WriteReg(WriteRegStmt {
            register: name("EVM_SP"),
            index: None,
            value: name(TMP),
            raw: false,
            width: lit(64),
            span,
        }));
    }
    stmts.push(terminal.unwrap_or_else(|| {
        Stmt::Finish(FinishStmt {
            effect: Spanned::new(FinishEffect::FallThrough, span),
            span,
        })
    }));
    Ok(stmts)
}
