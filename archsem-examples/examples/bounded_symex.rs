use std::collections::HashMap;
use std::error::Error;

use architectura::ir::{BasicBlock, BlockId, BlockValue, Function, RtlEmitter, Terminator};
use architectura::symex::{
    build_symbolic_program_with_budget, execute, ExecutionConfig, PathBudgets, PathExit,
};
use architectura_core::{ChoiceTemplate, ControlEffect, IrEmitter};
use archsem_examples::{toy_cfg_block, TOY_MANIFEST};

fn return_block(id: u32) -> BasicBlock {
    let mut block = BasicBlock::new(BlockId(id), 0x2000 + u64::from(id));
    block.terminator = Terminator::Return { target: None };
    block
}

pub fn main() -> Result<(), Box<dyn Error>> {
    let mut emitter = RtlEmitter::new();
    let condition = emitter.choice(ChoiceTemplate::unspecified().resolve(1));
    let fragment = emitter.finish_legacy(ControlEffect::FallThrough);

    let mut entry = BasicBlock::new(BlockId(0), 0x2000);
    entry.fragments.push(fragment);
    entry.terminator = Terminator::Branch {
        condition: Some(BlockValue {
            fragment: 0,
            value: condition,
        }),
        taken: toy_cfg_block(BlockId(1))?,
        fallthrough: toy_cfg_block(BlockId(2))?,
    };

    let mut function = Function::new(BlockId(0));
    for block in [entry, return_block(1), return_block(2)] {
        assert!(function.insert_block(block).is_none());
    }
    function.mark_complete()?;

    let mut program = build_symbolic_program_with_budget(&function, &TOY_MANIFEST, 256)?;
    let config = ExecutionConfig {
        paths: PathBudgets {
            max_steps_per_path: 16,
            max_paths: 4,
            max_block_visits_per_path: 2,
        },
        ..ExecutionConfig::default()
    };
    let report = execute(&mut program, &config, &HashMap::new());
    assert_eq!(report.paths.len(), 2);
    assert!(report
        .paths
        .iter()
        .all(|path| matches!(path.exit, PathExit::Return { .. })));

    println!(
        "bounded symex completed {} paths after {} steps",
        report.stats.paths_completed, report.stats.steps
    );
    Ok(())
}
