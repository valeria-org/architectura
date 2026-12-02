use std::error::Error;

use architectura_core::{
    load_program_json, ArtifactEnvelope, ArtifactLoadError, Decoder, EffectSpec, ImmExpr, MicroOp,
    OwnedProgram, SemEntry, SemProgram,
};
use archsem_examples::{toy_decode_context, ToyDecoder, EXAMPLE_LIMITS, TOY_STOP};

static PROGRAM: SemProgram = SemProgram::new(
    1,
    &[
        MicroOp::Const {
            dst: 0,
            val: ImmExpr::Lit(42),
            w: ImmExpr::Lit(64),
        },
        MicroOp::Return(EffectSpec::FallThrough),
    ],
);

pub fn main() -> Result<(), Box<dyn Error>> {
    let owned: OwnedProgram = serde_json::from_value(serde_json::to_value(PROGRAM)?)?;
    let envelope = ArtifactEnvelope::semantic_program(owned);
    let json = serde_json::to_string(&envelope)?;

    let executable = load_program_json(&json, &EXAMPLE_LIMITS)?;
    assert_eq!(executable.owned().n_slots, 1);
    let decoded = ToyDecoder.decode(&[TOY_STOP], 0x1000, &toy_decode_context()?)?;
    executable.verify_for_insn(
        &decoded.instruction,
        &SemEntry::nop("runtime-loaded-example"),
    )?;

    let mut incompatible = envelope;
    incompatible.version.major += 1;
    let incompatible_json = serde_json::to_string(&incompatible)?;
    assert!(matches!(
        load_program_json(&incompatible_json, &EXAMPLE_LIMITS),
        Err(ArtifactLoadError::IncompatibleMajor { .. })
    ));

    println!(
        "loaded and verified {} runtime semantic operations",
        executable.owned().ops.len()
    );
    Ok(())
}
