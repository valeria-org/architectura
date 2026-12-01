use std::error::Error;

#[path = "../examples/bounded_symex.rs"]
mod bounded_symex;
#[path = "../examples/direct_emission.rs"]
mod direct_emission;
#[path = "../examples/proof_obligation.rs"]
mod proof_obligation;
#[path = "../examples/reachable_cfg.rs"]
mod reachable_cfg;
#[path = "../examples/record_rtl_simplify_replay.rs"]
mod record_rtl_simplify_replay;
#[path = "../examples/runtime_loaded_semantics.rs"]
mod runtime_loaded_semantics;

#[test]
fn every_public_api_example_runs() -> Result<(), Box<dyn Error>> {
    direct_emission::main()?;
    record_rtl_simplify_replay::main()?;
    runtime_loaded_semantics::main()?;
    reachable_cfg::main()?;
    bounded_symex::main()?;
    proof_obligation::main()?;
    Ok(())
}
