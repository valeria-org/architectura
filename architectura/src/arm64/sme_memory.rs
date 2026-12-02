//! SME2 multi-vector LD1/LDNT1/ST1/STNT1 route selection. The transfers
//! (consecutive registers governed by a predicate-as-counter PN, in
//! architectural register-major element order) are authored in
//! `semantics/arm64/sme_mem_group.asem`.
#[cfg(feature = "arm64")]
use architectura_core::SemProgram;
#[cfg(feature = "arm64")]
use std::collections::HashMap;
#[cfg(feature = "arm64")]
use std::sync::{Mutex, OnceLock};
#[cfg(feature = "arm64")]
#[derive(Clone, Copy)]
struct Form {
    count: u8,
    bits: u16,
    load: bool,
    vl_offset: bool,
}
#[cfg(feature = "arm64")]
fn form(insn: &farm64::Instruction) -> Option<Form> {
    use farm64::{Code, Operand, SveMemMode};
    if !matches!(
        insn.code(),
        Code::SmeLd1bMV
            | Code::SmeLd1hMV
            | Code::SmeLd1wMV
            | Code::SmeLd1dMV
            | Code::SmeLdnt1bMV
            | Code::SmeLdnt1hMV
            | Code::SmeLdnt1wMV
            | Code::SmeLdnt1dMV
            | Code::SmeSt1bMV
            | Code::SmeSt1hMV
            | Code::SmeSt1wMV
            | Code::SmeSt1dMV
            | Code::SmeStnt1bMV
            | Code::SmeStnt1hMV
            | Code::SmeStnt1wMV
            | Code::SmeStnt1dMV
    ) {
        return None;
    }
    let Operand::SveVecGroup { count, arr, .. } = insn.op(0) else {
        return None;
    };
    Some(Form {
        count,
        bits: arr?.element_bits(),
        load: insn.mnemonic().name().starts_with("ld"),
        vl_offset: matches!(
            insn.op(2),
            Operand::SveMem {
                mode: SveMemMode::ScalarImmMulVl,
                ..
            }
        ),
    })
}
#[cfg(feature = "arm64")]
pub fn element_bits(insn: &farm64::Instruction) -> Option<u16> {
    form(insn).map(|f| f.bits)
}
#[cfg(feature = "arm64")]
pub fn memory_access_bits(insn: &farm64::Instruction) -> Option<u16> {
    element_bits(insn)
}
/// The generated route `LD1<T>|ST1<T>.x<count>.vl|ss`. The non-temporal
/// LDNT1/STNT1 forms share the LD1/ST1 route: the hint has no separate
/// semantics here.
#[cfg(feature = "arm64")]
fn route(f: Form) -> String {
    let size = match f.bits {
        8 => 'B',
        16 => 'H',
        32 => 'W',
        _ => 'D',
    };
    format!(
        "{}{size}.x{}.{}",
        if f.load { "LD1" } else { "ST1" },
        f.count,
        if f.vl_offset { "vl" } else { "ss" }
    )
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    let f = form(insn)?;
    let key = u32::from(f.count)
        | u32::from(f.bits) << 8
        | u32::from(f.load) << 16
        | u32::from(f.vl_offset) << 17;
    static CACHE: OnceLock<Mutex<HashMap<u32, Option<&'static SemProgram>>>> = OnceLock::new();
    let mut cache = CACHE
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap();
    *cache
        .entry(key)
        .or_insert_with(|| crate::arm64::programs::sme_mem_group::program_for(&route(f)))
}

#[cfg(all(test, feature = "arm64"))]
mod tests {
    /// One decoded word per generated route.
    const EXEMPLARS: &[(u32, &str)] = &[
        (0xa0000000, "LD1B.x2.ss"),
        (0xa0400000, "LD1B.x2.vl"),
        (0xa0008000, "LD1B.x4.ss"),
        (0xa0408000, "LD1B.x4.vl"),
        (0xa0006000, "LD1D.x2.ss"),
        (0xa0406000, "LD1D.x2.vl"),
        (0xa000e000, "LD1D.x4.ss"),
        (0xa040e000, "LD1D.x4.vl"),
        (0xa0002000, "LD1H.x2.ss"),
        (0xa0402000, "LD1H.x2.vl"),
        (0xa000a000, "LD1H.x4.ss"),
        (0xa040a000, "LD1H.x4.vl"),
        (0xa0004000, "LD1W.x2.ss"),
        (0xa0404000, "LD1W.x2.vl"),
        (0xa000c000, "LD1W.x4.ss"),
        (0xa040c000, "LD1W.x4.vl"),
        (0xa0200000, "ST1B.x2.ss"),
        (0xa0600000, "ST1B.x2.vl"),
        (0xa0208000, "ST1B.x4.ss"),
        (0xa0608000, "ST1B.x4.vl"),
        (0xa0206000, "ST1D.x2.ss"),
        (0xa0606000, "ST1D.x2.vl"),
        (0xa020e000, "ST1D.x4.ss"),
        (0xa060e000, "ST1D.x4.vl"),
        (0xa0202000, "ST1H.x2.ss"),
        (0xa0602000, "ST1H.x2.vl"),
        (0xa020a000, "ST1H.x4.ss"),
        (0xa060a000, "ST1H.x4.vl"),
        (0xa0204000, "ST1W.x2.ss"),
        (0xa0604000, "ST1W.x2.vl"),
        (0xa020c000, "ST1W.x4.ss"),
        (0xa060c000, "ST1W.x4.vl"),
    ];
    #[test]
    fn every_route_resolves() {
        for &(word, route) in EXEMPLARS {
            let bytes = word.to_le_bytes();
            let insn = farm64::Decoder::new(&bytes, 0, farm64::DecoderOptions::NONE).decode();
            let program = super::program_for(&insn).unwrap_or_else(|| panic!("{word:#010x}"));
            let generated = crate::arm64::programs::sme_mem_group::program_for(route).unwrap();
            assert!(core::ptr::eq(program, generated), "{word:#010x} {route}");
        }
    }
}
