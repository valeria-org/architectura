use std::collections::HashMap;
use std::convert::Infallible;
use std::error::Error;

use architectura::ir::{BasicBlock, BlockId, BlockValue, Function, RtlEmitter, Terminator};
use architectura::symex::{
    build_symbolic_program, execute, ExecutionConfig, ProofExecutionEvent,
    ProofExpressionStatistics, ProofFault, ProofInput, ProofObligation, ProofObligationArtifact,
    ProofObligationLimits, ProofObligationSink, ProofRoot, ProofTerm,
};
use architectura_core::{ChoiceTemplate, ControlEffect, IrEmitter};
use archsem_examples::{toy_cfg_block, TOY_MANIFEST};

#[derive(Default)]
struct TypedCounts {
    terms: usize,
    roots: usize,
    events: usize,
}

impl ProofObligationSink for TypedCounts {
    type Error = Infallible;

    fn term(&mut self, _term: &ProofTerm) -> Result<(), Self::Error> {
        self.terms += 1;
        Ok(())
    }

    fn input(&mut self, _input: &ProofInput) -> Result<(), Self::Error> {
        Ok(())
    }

    fn root(&mut self, _root: &ProofRoot) -> Result<(), Self::Error> {
        self.roots += 1;
        Ok(())
    }

    fn event(&mut self, _event: &ProofExecutionEvent) -> Result<(), Self::Error> {
        self.events += 1;
        Ok(())
    }

    fn fault(&mut self, _fault: &ProofFault) -> Result<(), Self::Error> {
        Ok(())
    }

    fn statistics(&mut self, _statistics: &ProofExpressionStatistics) -> Result<(), Self::Error> {
        Ok(())
    }
}

fn return_block(id: u32) -> BasicBlock {
    let mut block = BasicBlock::new(BlockId(id), 0x3000 + u64::from(id));
    block.terminator = Terminator::Return { target: None };
    block
}

pub fn main() -> Result<(), Box<dyn Error>> {
    let mut emitter = RtlEmitter::new();
    let condition = emitter.choice(ChoiceTemplate::unspecified().resolve(1));
    let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
    let mut entry = BasicBlock::new(BlockId(0), 0x3000);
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

    let mut program = build_symbolic_program(&function, &TOY_MANIFEST)?;
    let report = execute(&mut program, &ExecutionConfig::default(), &HashMap::new());
    let limits = ProofObligationLimits::default();
    let obligation = ProofObligation::from_program_path(&program, &report.paths[0], &limits)?;

    let mut counts = TypedCounts::default();
    obligation.emit_to(&mut counts)?;
    let artifact = ProofObligationArtifact::new(obligation, &limits)?;
    let json = artifact.to_json(&limits)?;
    println!(
        "typed obligation: {} terms, {} roots, {} events, {} JSON bytes",
        counts.terms,
        counts.roots,
        counts.events,
        json.len()
    );
    Ok(())
}
