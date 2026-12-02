use std::error::Error;

use architectura::ir::RtlEmitter;
use architectura::record::{ActionRecorder, ValueRef};
use architectura::simplify::{simplify_fragment, SimplifyOutcome};
use architectura_core::{BinOp, ControlEffect, IrEmitter};
use archsem_examples::TOY_REGISTER;

fn emit_redundant_add<E: IrEmitter>(emitter: &mut E) {
    let input = emitter.temp(64);
    let zero = emitter.imm(0, 64);
    let unchanged = emitter.binop(BinOp::Add, input, zero, 64);
    emitter.write_reg(TOY_REGISTER, unchanged);
}

pub fn main() -> Result<(), Box<dyn Error>> {
    let mut initial_recorder = ActionRecorder::new();
    emit_redundant_add(&mut initial_recorder);
    let initial_record = initial_recorder.finish(ControlEffect::<ValueRef>::FallThrough)?;
    initial_record.validate()?;

    let mut rtl = RtlEmitter::new();
    emit_redundant_add(&mut rtl);
    let mut fragment = rtl.finish_legacy(ControlEffect::FallThrough);
    let before = fragment.nodes_with_ids().len();
    let report = simplify_fragment(&mut fragment)?;
    assert_eq!(report.outcome, SimplifyOutcome::Complete);

    let mut replay_recorder = ActionRecorder::new();
    let replayed_control = fragment.replay(&mut replay_recorder)?;
    let replayed_record = replay_recorder.finish(replayed_control)?;
    replayed_record.validate()?;

    println!(
        "recorded {} events; simplified RTL from {} to {} nodes; replayed {} events",
        initial_record.events().len(),
        before,
        fragment.nodes_with_ids().len(),
        replayed_record.events().len()
    );
    Ok(())
}
