//! Concrete scalable-form routing shared by lifting, decoding and export.
#[cfg(feature = "arm64")]
use architectura_core::InsnView;
use architectura_core::SemProgram;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    program_for_register_file(insn, true)
}

#[cfg(feature = "arm64")]
fn program_for_register_file(
    insn: &farm64::Instruction,
    vector_overlap: bool,
) -> Option<&'static SemProgram> {
    if crate::arm64::decoder_extensions::Form::decode(insn.word())
        == Some(crate::arm64::decoder_extensions::Form::ExtendedHint)
    {
        // Use the ordinary HINTE table program instead of the native fallback
        // attached to the same word by an older decoder.
        return None;
    }
    let program = crate::arm64::decoder_extensions::program_for(insn.word())
        .or_else(|| crate::arm64::apple::program_for(insn))
        .or_else(|| crate::arm64::tindex::program_for(insn))
        .or_else(|| crate::arm64::sve_latest::program_for(insn))
        .or_else(|| crate::arm64::sme_luti6::program_for(insn))
        .or_else(|| crate::arm64::fp_atomic::program_for(insn))
        .or_else(|| crate::arm64::fp_misc::register_conversion_program(insn, vector_overlap))
        .or_else(|| crate::arm64::fp_misc::program_for(insn))
        .or_else(|| crate::arm64::memory_pair_extra::program_for(insn))
        .or_else(|| crate::arm64::rcw::program_for(insn))
        .or_else(|| crate::arm64::atomic_extra::program_for(insn))
        .or_else(|| crate::arm64::system_extra::program_for(insn))
        .or_else(|| crate::arm64::base_integer_extra::program_for(insn))
        .or_else(|| crate::arm64::mops::program_for(insn))
        .or_else(|| crate::arm64::ls64::program_for(insn))
        .or_else(|| crate::arm64::pauth::program_for(insn))
        .or_else(|| crate::arm64::mte_memory::program_for(insn))
        .or_else(|| crate::arm64::pointer::program_for(insn))
        .or_else(|| crate::arm64::base_system::program_for(insn))
        .or_else(|| crate::arm64::lse_pair::program_for(insn))
        .or_else(|| crate::arm64::sve_integer::program_for(insn))
        .or_else(|| crate::arm64::sve_predicates::program_for(insn))
        .or_else(|| crate::arm64::sve_predicate_extra::program_for(insn))
        .or_else(|| crate::arm64::sve_count::program_for(insn))
        .or_else(|| crate::arm64::sve_counter::program_for(insn))
        .or_else(|| crate::arm64::sve_compare::program_for(insn))
        .or_else(|| crate::arm64::sve_reduce::program_for(insn))
        .or_else(|| crate::arm64::sve_narrow::program_for(insn))
        .or_else(|| crate::arm64::sve_crypto_group::program_for(insn))
        .or_else(|| crate::arm64::sve_crypto::program_for(insn))
        .or_else(|| crate::arm64::sve_last::program_for(insn))
        .or_else(|| crate::arm64::vector_lookup::program_for(insn))
        .or_else(|| crate::arm64::sve_prefetch::program_for(insn))
        .or_else(|| crate::arm64::sve_memory::program_for(insn))
        .or_else(|| crate::arm64::sme_memory::program_for(insn))
        .or_else(|| crate::arm64::sme_group::program_for(insn))
        .or_else(|| crate::arm64::sme_convert::program_for(insn))
        .or_else(|| crate::arm64::sme_fp_convert::program_for(insn))
        .or_else(|| crate::arm64::sme_array::program_for(insn))
        .or_else(|| crate::arm64::sme_multiply::program_for(insn))
        .or_else(|| crate::arm64::sve_fp_reduce::program_for(insn))
        .or_else(|| crate::arm64::sve_fp_special::program_for(insn))
        .or_else(|| crate::arm64::sve_fp_trig::program_for(insn))
        .or_else(|| crate::arm64::sve_fp::program_for(insn))
        .or_else(|| crate::arm64::sve_fp_compare::program_for(insn))
        .or_else(|| crate::arm64::fp_complex::program_for(insn))
        .or_else(|| crate::arm64::bfloat::program_for(insn))
        .or_else(|| crate::arm64::fp_bfloat::program_for(insn))
        .or_else(|| crate::arm64::fp_matrix::program_for(insn))
        .or_else(|| crate::arm64::fp8_arith::program_for(insn))
        .or_else(|| crate::arm64::fp8_convert::program_for(insn))
        .or_else(|| crate::arm64::fp_scale::program_for(insn))
        .or_else(|| crate::arm64::sme::program_for(insn))
        .or_else(|| crate::arm64::sme_storage::program_for(insn))
        .or_else(|| crate::arm64::sme_tile::program_for(insn))
        .or_else(|| crate::arm64::sme_mop4::program_for(insn))
        .or_else(|| crate::arm64::sme_outer::program_for(insn))
        .or_else(|| crate::arm64::sme_fp_outer::program_for(insn))
        .or_else(|| {
            if vector_overlap {
                crate::arm64::vector_state::program_for_native(insn)
            } else {
                None
            }
        })?;
    // A concrete definition has one immutable identity. Factory pointers are
    // only an in-process cache key; the public identity uses canonical bytes.
    let key = (
        program as *const SemProgram as usize,
        insn.code() as u16,
        insn.mnemonic() as u16,
    );
    type Key = (usize, u16, u16);
    static CACHE: OnceLock<Mutex<HashMap<Key, &'static SemProgram>>> = OnceLock::new();
    let mut cache = CACHE
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    Some(*cache.entry(key).or_insert_with(|| {
        use architectura_core::{CanonicalEncode, CanonicalEncoder};
        let mut encoder =
            CanonicalEncoder::new(64 * 1024 * 1024).expect("bounded static definition");
        program
            .encode_canonical(&mut encoder)
            .expect("static scalable definition encoding");
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for &byte in encoder.as_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let identity = Box::leak(
            format!(
                "aarch64.scalable.{:?}.{}.{hash:016x}",
                insn.code(),
                insn.mnemonic().name()
            )
            .to_ascii_lowercase()
            .into_boxed_str(),
        );
        Box::leak(Box::new((*program).with_identity(identity)))
    }))
}
#[cfg(feature = "arm64")]
pub fn program_for_view(insn: &dyn InsnView, vector_overlap: bool) -> Option<&'static SemProgram> {
    let bytes = insn.encoding()?;
    if bytes.as_bytes().len() != 4 {
        return None;
    }
    let mut decoder = farm64::Decoder::new(
        bytes.as_bytes(),
        insn.address(),
        farm64::DecoderOptions::NONE,
    );
    program_for_register_file(&decoder.decode(), vector_overlap)
}
fn build_prototype(mnemonic: &str) -> Option<&'static SemProgram> {
    crate::arm64::decoder_extensions::prototype_for(mnemonic)
        .or_else(|| crate::arm64::conditional_fault::program_for(mnemonic))
        .or_else(|| crate::arm64::apple::prototype_for(mnemonic))
        .or_else(|| crate::arm64::tindex::prototype_for(mnemonic))
        .or_else(|| crate::arm64::sve_latest::prototype_for(mnemonic))
        .or_else(|| crate::arm64::fp_atomic::prototype_for(mnemonic))
        .or_else(|| crate::arm64::memory_pair_extra::prototype_for(mnemonic))
        .or_else(|| crate::arm64::rcw::prototype_for(mnemonic))
        .or_else(|| crate::arm64::atomic_extra::prototype_for(mnemonic))
        .or_else(|| crate::arm64::system_extra::prototype_for(mnemonic))
        .or_else(|| crate::arm64::base_integer_extra::prototype_for(mnemonic))
        .or_else(|| crate::arm64::mops::prototype_for(mnemonic))
        .or_else(|| crate::arm64::ls64::prototype_for(mnemonic))
        .or_else(|| crate::arm64::pauth::prototype_for(mnemonic))
        .or_else(|| crate::arm64::mte_memory::prototype_for(mnemonic))
        .or_else(|| crate::arm64::pointer::prototype_for(mnemonic))
        .or_else(|| crate::arm64::base_system::prototype_for(mnemonic))
        .or_else(|| crate::arm64::lse_pair::prototype_for(mnemonic))
        .or_else(|| crate::arm64::sve_integer::prototype_for(mnemonic))
        .or_else(|| crate::arm64::sve_predicates::prototype_for(mnemonic))
        .or_else(|| crate::arm64::sve_predicate_extra::prototype_for(mnemonic))
        .or_else(|| crate::arm64::sve_count::prototype_for(mnemonic))
        .or_else(|| crate::arm64::sve_counter::prototype_for(mnemonic))
        .or_else(|| crate::arm64::sme_array::prototype_for(mnemonic))
        .or_else(|| crate::arm64::sme_multiply::prototype_for(mnemonic))
        .or_else(|| crate::arm64::sme_group::prototype_for(mnemonic))
        .or_else(|| crate::arm64::sme_convert::prototype_for(mnemonic))
        .or_else(|| crate::arm64::sme_fp_convert::prototype_for(mnemonic))
        .or_else(|| crate::arm64::sve_compare::prototype_for(mnemonic))
        .or_else(|| crate::arm64::sve_reduce::prototype_for(mnemonic))
        .or_else(|| crate::arm64::sve_narrow::prototype_for(mnemonic))
        .or_else(|| crate::arm64::sve_crypto_group::prototype_for(mnemonic))
        .or_else(|| crate::arm64::sve_last::prototype_for(mnemonic))
        .or_else(|| crate::arm64::vector_lookup::prototype_for(mnemonic))
        .or_else(|| crate::arm64::sve_prefetch::prototype_for(mnemonic))
        .or_else(|| crate::arm64::sve_memory::prototype_for(mnemonic))
        .or_else(|| crate::arm64::sve_fp_reduce::prototype_for(mnemonic))
        .or_else(|| crate::arm64::sve_fp_trig::prototype_for(mnemonic))
        .or_else(|| crate::arm64::sve_fp::prototype_for(mnemonic))
        .or_else(|| crate::arm64::sve_fp_compare::prototype_for(mnemonic))
        .or_else(|| crate::arm64::fp_complex::prototype_for(mnemonic))
        .or_else(|| crate::arm64::bfloat::prototype_for(mnemonic))
        .or_else(|| crate::arm64::fp_bfloat::prototype_for(mnemonic))
        .or_else(|| crate::arm64::fp_matrix::prototype_for(mnemonic))
        .or_else(|| crate::arm64::fp8_arith::prototype_for(mnemonic))
        .or_else(|| crate::arm64::fp8_convert::prototype_for(mnemonic))
        .or_else(|| crate::arm64::fp_scale::prototype_for(mnemonic))
        .or_else(|| crate::arm64::sme::prototype_for(mnemonic))
        .or_else(|| crate::arm64::sme_storage::prototype_for(mnemonic))
        .or_else(|| crate::arm64::sme_tile::prototype_for(mnemonic))
        .or_else(|| crate::arm64::sme_mop4::prototype_for(mnemonic))
        .or_else(|| crate::arm64::sme_outer::prototype_for(mnemonic))
        .or_else(|| crate::arm64::sme_fp_outer::prototype_for(mnemonic))
}

pub fn prototype_for(mnemonic: &str) -> Option<&'static SemProgram> {
    static CACHE: OnceLock<Mutex<HashMap<String, &'static SemProgram>>> = OnceLock::new();
    let cache_lock = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(&program) = cache_lock
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(mnemonic)
    {
        return Some(program);
    }
    let program = build_prototype(mnemonic)?;
    let mut cache = cache_lock.lock().unwrap_or_else(|e| e.into_inner());
    let entry = *cache.entry(mnemonic.to_string()).or_insert_with(|| {
        let identity = Box::leak(
            format!("aarch64.scalable.{}", mnemonic.to_ascii_lowercase()).into_boxed_str(),
        );
        Box::leak(Box::new((*program).with_identity(identity)))
    });
    Some(entry)
}
