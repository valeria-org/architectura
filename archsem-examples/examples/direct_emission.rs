use std::error::Error;

use architectura::ir::RtlEmitter;
use architectura_core::{BinOp, ControlEffect, IrEmitter};
use archsem_examples::TOY_REGISTER;

pub fn main() -> Result<(), Box<dyn Error>> {
    let mut emitter = RtlEmitter::new();
    let left = emitter.imm(40, 64);
    let right = emitter.imm(2, 64);
    let sum = emitter.binop(BinOp::Add, left, right, 64);
    emitter.write_reg(TOY_REGISTER, sum);

    let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
    fragment.validate()?;
    println!(
        "direct emission produced {} validated RTL nodes",
        fragment.nodes_with_ids().len()
    );
    Ok(())
}
