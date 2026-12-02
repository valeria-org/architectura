use std::error::Error;

use architectura::ir::{lift_reachable_stateless, Completion};
use archsem_examples::{
    bounded_cfg_config, lift_toy_instruction, toy_decode_context, SliceImage, ToyDecoder,
    TOY_BRANCH, TOY_MANIFEST, TOY_STOP,
};

pub fn main() -> Result<(), Box<dyn Error>> {
    let base = 0x1000;
    let image = SliceImage::new(base, [TOY_BRANCH, TOY_STOP, TOY_STOP]);
    let outcome = lift_reachable_stateless(
        &ToyDecoder,
        &image,
        &TOY_MANIFEST,
        base,
        toy_decode_context()?,
        &bounded_cfg_config(base, image.len()),
        lift_toy_instruction,
    )
    .map_err(|failure| failure.error)?;

    assert_eq!(outcome.function.completion(), Completion::Complete);
    assert_eq!(outcome.stats.instructions, 3);
    println!(
        "reachable lifting discovered {} blocks from {} bytes",
        outcome.stats.blocks, outcome.stats.bytes
    );
    Ok(())
}
