//! Concrete scalable-form routing shared by lifting, decoding and export.
#[cfg(feature = "farm64")]
use archsem_core::InsnView;
use archsem_core::SemProgram;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

#[cfg(feature = "farm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    let program = crate::decoder_extensions::program_for(insn.word())
        .or_else(|| crate::apple::program_for(insn))
        .or_else(|| crate::tindex::program_for(insn))
        .or_else(|| crate::sve_latest::program_for(insn))
        .or_else(|| crate::sme_luti6::program_for(insn))
        .or_else(|| crate::fp_atomic::program_for(insn))
        .or_else(|| crate::fp_misc::program_for(insn))
        .or_else(|| crate::memory_pair_extra::program_for(insn))
        .or_else(|| crate::rcw::program_for(insn))
        .or_else(|| crate::atomic_extra::program_for(insn))
        .or_else(|| crate::system_extra::program_for(insn))
        .or_else(|| crate::base_integer_extra::program_for(insn))
        .or_else(|| crate::mops::program_for(insn))
        .or_else(|| crate::ls64::program_for(insn))
        .or_else(|| crate::pauth::program_for(insn))
        .or_else(|| crate::mte_memory::program_for(insn))
        .or_else(|| crate::pointer::program_for(insn))
        .or_else(|| crate::base_system::program_for(insn))
        .or_else(|| crate::lse_pair::program_for(insn))
        .or_else(|| crate::sve_integer::program_for(insn))
        .or_else(|| crate::sve_predicates::program_for(insn))
        .or_else(|| crate::sve_predicate_extra::program_for(insn))
        .or_else(|| crate::sve_count::program_for(insn))
        .or_else(|| crate::sve_counter::program_for(insn))
        .or_else(|| crate::sve_compare::program_for(insn))
        .or_else(|| crate::sve_reduce::program_for(insn))
        .or_else(|| crate::sve_narrow::program_for(insn))
        .or_else(|| crate::sve_crypto_group::program_for(insn))
        .or_else(|| crate::sve_crypto::program_for(insn))
        .or_else(|| crate::sve_last::program_for(insn))
        .or_else(|| crate::vector_lookup::program_for(insn))
        .or_else(|| crate::sve_prefetch::program_for(insn))
        .or_else(|| crate::sve_memory::program_for(insn))
        .or_else(|| crate::sme_memory::program_for(insn))
        .or_else(|| crate::sme_group::program_for(insn))
        .or_else(|| crate::sme_convert::program_for(insn))
        .or_else(|| crate::sme_fp_convert::program_for(insn))
        .or_else(|| crate::sme_array::program_for(insn))
        .or_else(|| crate::sme_multiply::program_for(insn))
        .or_else(|| crate::sve_fp_reduce::program_for(insn))
        .or_else(|| crate::sve_fp_special::program_for(insn))
        .or_else(|| crate::sve_fp_trig::program_for(insn))
        .or_else(|| crate::sve_fp::program_for(insn))
        .or_else(|| crate::sve_fp_compare::program_for(insn))
        .or_else(|| crate::fp_complex::program_for(insn))
        .or_else(|| crate::bfloat::program_for(insn))
        .or_else(|| crate::fp_bfloat::program_for(insn))
        .or_else(|| crate::fp_matrix::program_for(insn))
        .or_else(|| crate::fp8_arith::program_for(insn))
        .or_else(|| crate::fp8_convert::program_for(insn))
        .or_else(|| crate::fp_scale::program_for(insn))
        .or_else(|| crate::sme::program_for(insn))
        .or_else(|| crate::sme_storage::program_for(insn))
        .or_else(|| crate::sme_tile::program_for(insn))
        .or_else(|| crate::sme_mop4::program_for(insn))
        .or_else(|| crate::sme_outer::program_for(insn))
        .or_else(|| crate::sme_fp_outer::program_for(insn))
        .or_else(|| crate::vector_state::program_for_native(insn))?;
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
        use archsem_core::{CanonicalEncode, CanonicalEncoder};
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
#[cfg(feature = "farm64")]
pub fn program_for_view(insn: &dyn InsnView) -> Option<&'static SemProgram> {
    let bytes = insn.encoding()?;
    if bytes.as_bytes().len() != 4 {
        return None;
    }
    let mut decoder = farm64::Decoder::new(
        bytes.as_bytes(),
        insn.address(),
        farm64::DecoderOptions::NONE,
    );
    program_for(&decoder.decode())
}
fn build_prototype(mnemonic: &str) -> Option<&'static SemProgram> {
    crate::decoder_extensions::prototype_for(mnemonic)
        .or_else(|| crate::apple::prototype_for(mnemonic))
        .or_else(|| crate::tindex::prototype_for(mnemonic))
        .or_else(|| crate::sve_latest::prototype_for(mnemonic))
        .or_else(|| crate::fp_atomic::prototype_for(mnemonic))
        .or_else(|| crate::memory_pair_extra::prototype_for(mnemonic))
        .or_else(|| crate::rcw::prototype_for(mnemonic))
        .or_else(|| crate::atomic_extra::prototype_for(mnemonic))
        .or_else(|| crate::system_extra::prototype_for(mnemonic))
        .or_else(|| crate::base_integer_extra::prototype_for(mnemonic))
        .or_else(|| crate::mops::prototype_for(mnemonic))
        .or_else(|| crate::ls64::prototype_for(mnemonic))
        .or_else(|| crate::pauth::prototype_for(mnemonic))
        .or_else(|| crate::mte_memory::prototype_for(mnemonic))
        .or_else(|| crate::pointer::prototype_for(mnemonic))
        .or_else(|| crate::base_system::prototype_for(mnemonic))
        .or_else(|| crate::lse_pair::prototype_for(mnemonic))
        .or_else(|| crate::sve_integer::prototype_for(mnemonic))
        .or_else(|| crate::sve_predicates::prototype_for(mnemonic))
        .or_else(|| crate::sve_predicate_extra::prototype_for(mnemonic))
        .or_else(|| crate::sve_count::prototype_for(mnemonic))
        .or_else(|| crate::sve_counter::prototype_for(mnemonic))
        .or_else(|| crate::sme_array::prototype_for(mnemonic))
        .or_else(|| crate::sme_multiply::prototype_for(mnemonic))
        .or_else(|| crate::sme_group::prototype_for(mnemonic))
        .or_else(|| crate::sme_convert::prototype_for(mnemonic))
        .or_else(|| crate::sme_fp_convert::prototype_for(mnemonic))
        .or_else(|| crate::sve_compare::prototype_for(mnemonic))
        .or_else(|| crate::sve_reduce::prototype_for(mnemonic))
        .or_else(|| crate::sve_narrow::prototype_for(mnemonic))
        .or_else(|| crate::sve_crypto_group::prototype_for(mnemonic))
        .or_else(|| crate::sve_last::prototype_for(mnemonic))
        .or_else(|| crate::vector_lookup::prototype_for(mnemonic))
        .or_else(|| crate::sve_prefetch::prototype_for(mnemonic))
        .or_else(|| crate::sve_memory::prototype_for(mnemonic))
        .or_else(|| crate::sve_fp_reduce::prototype_for(mnemonic))
        .or_else(|| crate::sve_fp_trig::prototype_for(mnemonic))
        .or_else(|| crate::sve_fp::prototype_for(mnemonic))
        .or_else(|| crate::sve_fp_compare::prototype_for(mnemonic))
        .or_else(|| crate::fp_complex::prototype_for(mnemonic))
        .or_else(|| crate::bfloat::prototype_for(mnemonic))
        .or_else(|| crate::fp_bfloat::prototype_for(mnemonic))
        .or_else(|| crate::fp_matrix::prototype_for(mnemonic))
        .or_else(|| crate::fp8_arith::prototype_for(mnemonic))
        .or_else(|| crate::fp8_convert::prototype_for(mnemonic))
        .or_else(|| crate::fp_scale::prototype_for(mnemonic))
        .or_else(|| crate::sme::prototype_for(mnemonic))
        .or_else(|| crate::sme_storage::prototype_for(mnemonic))
        .or_else(|| crate::sme_tile::prototype_for(mnemonic))
        .or_else(|| crate::sme_mop4::prototype_for(mnemonic))
        .or_else(|| crate::sme_outer::prototype_for(mnemonic))
        .or_else(|| crate::sme_fp_outer::prototype_for(mnemonic))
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
