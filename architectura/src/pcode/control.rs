use super::{
    ControlTarget, ExportError, Opcode, PcodeEmitter, SemanticControl, Space, Value, Varnode,
};
use crate::core::{
    ControlDestination, ControlGuard, ControlLinkValue, ControlSchedule, ControlSuccessor,
    ControlTransferKind, DecodeTransitionIntent, SuccessorDecodeContext,
};

type Edge = ControlSuccessor<Value, ControlTarget<Value>, DecodeTransitionIntent>;

fn target(edge: &Edge) -> Result<&ControlTarget<Value>, ExportError> {
    match (edge.destination(), edge.context(), edge.schedule()) {
        (
            ControlDestination::Target(t),
            SuccessorDecodeContext::Next(DecodeTransitionIntent::Preserve),
            ControlSchedule::InstructionBoundary,
        ) => Ok(t),
        _ => Err(ExportError::Unsupported("control edge")),
    }
}

fn next_instruction(destination: &ControlTarget<Value>, next: u64) -> bool {
    matches!(destination, ControlTarget::NextInstruction)
        || matches!(destination, ControlTarget::Direct(va) if *va == next)
}

impl PcodeEmitter {
    pub(super) fn emit_control(
        &mut self,
        next: u64,
        control: &SemanticControl<Value>,
    ) -> Result<(), ExportError> {
        use ControlTransferKind as Kind;
        let kind = control.kind();
        let destination = if let Some(call) = control.call() {
            // CALL only marks the transfer. Any architectural link write
            // must already have been emitted by the instruction provider.
            let link_ok = match call.link().return_address() {
                ControlLinkValue::NextInstruction => true,
                ControlLinkValue::Direct(va) => *va == next,
                ControlLinkValue::Computed(v) => {
                    v.bits == 64 && v.node == super::constant(next, 64)
                }
            };
            if !link_ok
                || !call.continuation().is_some_and(|c| {
                    *c.context() == DecodeTransitionIntent::Preserve
                        && next_instruction(c.target(), next)
                })
            {
                return Err(ExportError::Unsupported("call continuation"));
            }
            target(call.target())?
        } else {
            let edges = control.edges().ok_or(ExportError::Unsupported("repeat"))?;
            match (kind, edges.successors()) {
                (Kind::Fallthrough, [edge]) if next_instruction(target(edge)?, next) => {
                    return Ok(())
                }
                (Kind::Jump | Kind::Return, [edge]) => target(edge)?,
                (Kind::Branch, [taken, other]) if next_instruction(target(other)?, next) => {
                    let (ControlGuard::When(pred), ControlTarget::Direct(va)) =
                        (taken.guard(), target(taken)?)
                    else {
                        return Err(ExportError::Unsupported("conditional destination"));
                    };
                    self.push(
                        Opcode::Cbranch,
                        None,
                        &[Varnode::new(Space::Ram, *va, 8), pred.node],
                    );
                    return Ok(());
                }
                _ => return Err(ExportError::Unsupported("control transfer")),
            }
        };
        let (opcode, input) = match (kind, destination) {
            (Kind::Jump | Kind::Call, ControlTarget::Direct(va)) => (
                if kind == Kind::Call {
                    Opcode::Call
                } else {
                    Opcode::Branch
                },
                Varnode::new(Space::Ram, *va, 8),
            ),
            (_, ControlTarget::Indirect(v)) if v.bits == 64 => (
                match kind {
                    Kind::Jump => Opcode::Branchind,
                    Kind::Call => Opcode::Callind,
                    Kind::Return => Opcode::Return,
                    _ => return Err(ExportError::InvalidControl),
                },
                v.node,
            ),
            _ => return Err(ExportError::Unsupported("control target")),
        };
        self.push(opcode, None, &[input]);
        Ok(())
    }
}
