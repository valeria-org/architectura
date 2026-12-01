#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| archsem_fuzz::fuzz_owned_serialization(data));
