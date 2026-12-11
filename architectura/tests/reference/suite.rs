//! Every integration test of `archsem-ref`, built as one test binary.
//!
//! By default Cargo builds each `tests/*.rs` file as its own executable, links
//! the crate and all of its dependencies (the generated instruction tables
//! included) into every one, and runs the executables one after another.
//! `Cargo.toml` turns `autotests` off and builds this file instead. Each test
//! file is a module of it, so the crate's tests link once and run in parallel
//! with each other.
//!
//! When you add a file under `tests/`, add a `#[path]` module for it below (or,
//! if it must run in its own process, a `[[test]]` target in `Cargo.toml`).
//! `every_test_file_is_built` fails when a file is in neither place.
//!
//! To run the tests of one file: `cargo test -p archsem-ref --test suite -- <file>::`.
//!
//! The host-CPU differentials stay separate `[[test]]` targets: two of them
//! install process-wide signal handlers, and keeping them apart lets
//! `--test suite` leave them out. They are `x86_host_cpu_fuzz.rs`,
//! `x86_host_cpu_fuzz_32.rs` and `x86_host_mmx_fuzz.rs`.

// Several test files load the same helper file (for example a shared
// fixture or harness) as their own private module, as they did when each file
// was a separate crate.
#![allow(clippy::duplicate_mod)]

#[path = "aarch64_crypto_oracle.rs"]
mod aarch64_crypto_oracle;
#[path = "aarch64_crypto_semantics.rs"]
mod aarch64_crypto_semantics;
#[path = "aarch64_fp_cumulative_status.rs"]
mod aarch64_fp_cumulative_status;
#[path = "aarch64_scalar_fp.rs"]
mod aarch64_scalar_fp;
#[path = "aarch64_vector_fp.rs"]
mod aarch64_vector_fp;
#[path = "architectural_memory_faults.rs"]
mod architectural_memory_faults;
#[path = "arm64_crc_flags.rs"]
mod arm64_crc_flags;
#[path = "arm64_decoded_aliases.rs"]
mod arm64_decoded_aliases;
#[path = "arm64_execution_hints.rs"]
mod arm64_execution_hints;
#[path = "arm64_fmov.rs"]
mod arm64_fmov;
#[path = "arm64_guarded_rtl.rs"]
mod arm64_guarded_rtl;
#[path = "arm64_integer_division.rs"]
mod arm64_integer_division;
#[path = "arm64_integer_estimate.rs"]
mod arm64_integer_estimate;
#[path = "arm64_limited_order_memory.rs"]
mod arm64_limited_order_memory;
#[path = "arm64_memory_overlap.rs"]
mod arm64_memory_overlap;
#[path = "arm64_neon_fp_compare.rs"]
mod arm64_neon_fp_compare;
#[path = "arm64_neon_integer.rs"]
mod arm64_neon_integer;
#[path = "arm64_pairwise_reductions.rs"]
mod arm64_pairwise_reductions;
#[path = "arm64_replicate_loads.rs"]
mod arm64_replicate_loads;
#[path = "arm64_saturating_multiply.rs"]
mod arm64_saturating_multiply;
#[path = "arm64_shifted_register.rs"]
mod arm64_shifted_register;
#[path = "arm64_sve2p3_shift_narrow.rs"]
mod arm64_sve2p3_shift_narrow;
#[path = "arm64_tbl_tbx.rs"]
mod arm64_tbl_tbx;
#[path = "arm64_unprivileged_memory.rs"]
mod arm64_unprivileged_memory;
#[path = "arm64_unscaled_memory.rs"]
mod arm64_unscaled_memory;
#[path = "arm64_widen_narrow.rs"]
mod arm64_widen_narrow;
#[path = "atomic_minmax.rs"]
mod atomic_minmax;
#[path = "behavior_set_comparison.rs"]
mod behavior_set_comparison;
#[path = "cross_pipeline_conformance.rs"]
mod cross_pipeline_conformance;
#[path = "fault_reporting_load.rs"]
mod fault_reporting_load;
#[path = "flag_migration_andn.rs"]
mod flag_migration_andn;
#[path = "flag_migration_atomic_bitops.rs"]
mod flag_migration_atomic_bitops;
#[path = "flag_migration_bit_count.rs"]
mod flag_migration_bit_count;
#[path = "flag_migration_bit_extract.rs"]
mod flag_migration_bit_extract;
#[path = "flag_migration_bit_scan.rs"]
mod flag_migration_bit_scan;
#[path = "flag_migration_bls.rs"]
mod flag_migration_bls;
#[path = "flag_migration_comis.rs"]
mod flag_migration_comis;
#[path = "flag_migration_crypto.rs"]
mod flag_migration_crypto;
#[path = "flag_migration_flag_transfer.rs"]
mod flag_migration_flag_transfer;
#[path = "flag_migration_flags_stack.rs"]
mod flag_migration_flags_stack;
#[path = "flag_migration_hardware_rng.rs"]
mod flag_migration_hardware_rng;
#[path = "flag_migration_integer_arithmetic.rs"]
mod flag_migration_integer_arithmetic;
#[path = "flag_migration_opmask_test.rs"]
mod flag_migration_opmask_test;
#[path = "flag_migration_pcmpstr.rs"]
mod flag_migration_pcmpstr;
#[path = "flag_migration_ptest.rs"]
mod flag_migration_ptest;
#[path = "flag_migration_scalar_shifts_bitops.rs"]
mod flag_migration_scalar_shifts_bitops;
#[path = "flag_migration_tbm.rs"]
mod flag_migration_tbm;
#[path = "flag_migration_vtest.rs"]
mod flag_migration_vtest;
#[path = "generated_pipeline_crosscheck.rs"]
mod generated_pipeline_crosscheck;
#[path = "guest_fault_values.rs"]
mod guest_fault_values;
#[path = "opaque_continuations.rs"]
mod opaque_continuations;
#[path = "pcmpstr_equal_ordered_tail.rs"]
mod pcmpstr_equal_ordered_tail;
#[path = "softfloat_ieee.rs"]
mod softfloat_ieee;
#[path = "softfloat_native.rs"]
mod softfloat_native;
#[path = "store_progress.rs"]
mod store_progress;
#[path = "x86_3dnow.rs"]
mod x86_3dnow;
#[path = "x86_approximation_reference.rs"]
mod x86_approximation_reference;
#[path = "x86_avx512_bitops.rs"]
mod x86_avx512_bitops;
#[path = "x86_avx512_fault_suppression.rs"]
mod x86_avx512_fault_suppression;
#[path = "x86_avx512_gaps_oracle.rs"]
mod x86_avx512_gaps_oracle;
#[path = "x86_bcd.rs"]
mod x86_bcd;
#[path = "x86_carry_arithmetic.rs"]
mod x86_carry_arithmetic;
#[path = "x86_cmpccxadd.rs"]
mod x86_cmpccxadd;
#[path = "x86_conditional_move.rs"]
mod x86_conditional_move;
#[path = "x86_flag_stack_exchange.rs"]
mod x86_flag_stack_exchange;
#[path = "x86_fma_nan_sign.rs"]
mod x86_fma_nan_sign;
#[path = "x86_fp16_oracle.rs"]
mod x86_fp16_oracle;
#[path = "x86_funnel_shift.rs"]
mod x86_funnel_shift;
#[path = "x86_gfni.rs"]
mod x86_gfni;
#[path = "x86_hardware_differential.rs"]
mod x86_hardware_differential;
#[path = "x86_knc_convert.rs"]
mod x86_knc_convert;
#[path = "x86_knc_fp.rs"]
mod x86_knc_fp;
#[path = "x86_knc_fp_special.rs"]
mod x86_knc_fp_special;
#[path = "x86_knc_gather.rs"]
mod x86_knc_gather;
#[path = "x86_knc_int.rs"]
mod x86_knc_int;
#[path = "x86_knc_move.rs"]
mod x86_knc_move;
#[path = "x86_knc_scalar.rs"]
mod x86_knc_scalar;
#[path = "x86_mmx_sse_bridge.rs"]
mod x86_mmx_sse_bridge;
#[path = "x86_native_tier_empty.rs"]
mod x86_native_tier_empty;
#[path = "x86_non_temporal.rs"]
mod x86_non_temporal;
#[path = "x86_opmask_transfer.rs"]
mod x86_opmask_transfer;
#[path = "x86_packed_conversions.rs"]
mod x86_packed_conversions;
#[path = "x86_pause.rs"]
mod x86_pause;
#[path = "x86_pmovmskb.rs"]
mod x86_pmovmskb;
#[path = "x86_privileged_exceptions.rs"]
mod x86_privileged_exceptions;
#[path = "x86_rao_sse4a.rs"]
mod x86_rao_sse4a;
#[path = "x86_scalar_alu.rs"]
mod x86_scalar_alu;
#[path = "x86_scalar_evex.rs"]
mod x86_scalar_evex;
#[path = "x86_scalar_gpr_moves.rs"]
mod x86_scalar_gpr_moves;
#[path = "x86_sti.rs"]
mod x86_sti;
#[path = "x86_writeback_segment_broadcast.rs"]
mod x86_writeback_segment_broadcast;
#[path = "x86_x87_environment.rs"]
mod x86_x87_environment;
#[path = "x86_x87_exact.rs"]
mod x86_x87_exact;
#[path = "x86_x87_projection.rs"]
mod x86_x87_projection;
#[path = "x86_x87_routes.rs"]
mod x86_x87_routes;
#[path = "x86_x87_state_image.rs"]
mod x86_x87_state_image;
#[path = "x86_xop.rs"]
mod x86_xop;

/// Fails when a `tests/*.rs` file is neither a module of this suite nor its own
/// `[[test]]` target, since `autotests = false` would silently skip it.
#[test]
fn every_test_file_is_built() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let suite = include_str!("suite.rs");
    let manifest = std::fs::read_to_string(root.join("Cargo.toml")).expect("read Cargo.toml");
    let mut missing = Vec::new();
    for entry in std::fs::read_dir(root.join("tests/reference")).expect("list tests/") {
        let file = entry.expect("read tests/ entry").file_name();
        let file = file.to_string_lossy();
        if !file.ends_with(".rs") || file == "suite.rs" {
            continue;
        }
        let module = format!("#[path = \"{file}\"]");
        let target = format!("path = \"tests/reference/{file}\"");
        if !suite.contains(&module) && !manifest.contains(&target) {
            missing.push(file.into_owned());
        }
    }
    missing.sort();
    assert!(
        missing.is_empty(),
        "add a `#[path]` module to tests/suite.rs (or a `[[test]]` target to Cargo.toml) for: {missing:?}"
    );
}
