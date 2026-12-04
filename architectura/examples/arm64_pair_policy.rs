//! Emit the compiled pair policies over the address residue classes
//! consumed by formal/arm64_memory_contracts.py.
use architectura::arm64::pair_memory::{
    PairMemoryError, PairMemoryPolicy, ScaGranule, GPR_PAIR, LSCP_PAIR, SIMD_PAIR,
};
use std::io::{self, Write};
use std::num::NonZeroU64;

fn main() -> io::Result<()> {
    let mut output = io::BufWriter::new(io::stdout().lock());
    for (policy, bits) in [
        (GPR_PAIR, 64),
        (GPR_PAIR, 128),
        (SIMD_PAIR, 64),
        (SIMD_PAIR, 128),
        (SIMD_PAIR, 256),
        (LSCP_PAIR, 128),
    ] {
        for bytes in [0, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, -1_i32] {
            let granule = match bytes {
                -1 => ScaGranule::Unbounded,
                0 => ScaGranule::NoLse2,
                bytes => ScaGranule::Bytes(NonZeroU64::new(bytes as u64).unwrap()),
            };
            let cases = if policy == LSCP_PAIR { 32 } else { 16 };
            for flags in 0..cases {
                let context = PairMemoryPolicy {
                    granule,
                    ls64wb: flags & 1 != 0,
                    write_back_shareable: flags & 2 != 0,
                    misaligned_atomic: flags & 4 != 0,
                    alignment_enforced: flags & 8 != 0,
                    non_aligned_access: flags & 16 != 0,
                    ordered_simd_non_wb_fault: false,
                };
                for address in 0..bytes.max(32) as u64 {
                    let unit = match context.resolve(policy, address, bits) {
                        Ok(plan) => plan.unit_bytes(),
                        Err(PairMemoryError::AlignmentFault) => 0,
                        Err(error) => panic!("unexpected pair policy result: {error:?}"),
                    };
                    writeln!(
                        output,
                        "{},{bits},{bytes},{flags},{address},{unit}",
                        policy.selector
                    )?;
                }
            }
        }
    }
    output.flush()
}
