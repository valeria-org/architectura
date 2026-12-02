//! Decoded-form selection for LUTI2/LUTI4 (Advanced SIMD, SVE and SME2 ZT0).
//! The semantics are authored in `semantics/arm64/neon_lookup_luti.asem`; this
//! adapter only maps a decoded form to its generated route.
use architectura_core::SemProgram;
#[cfg(feature = "arm64")]
#[derive(Clone, Copy)]
struct Form {
    fixed: bool,
    zt: bool,
    count: u8,
    bits: u16,
    index_bits: u16,
    tables: u8,
    sources: u8,
    part: u8,
    strided: bool,
}
#[cfg(feature = "arm64")]
fn form(insn: &farm64::Instruction) -> Option<Form> {
    use farm64::{Code, Operand};
    let (fixed, zt, index_bits) = match insn.code() {
        Code::Luti2Vec => (true, false, 2),
        Code::Luti4Vec | Code::Luti4TwoVec => (true, false, 4),
        Code::SveLuti2 => (false, false, 2),
        Code::SveLuti4 | Code::SveLuti4Two => (false, false, 4),
        Code::SmeLuti2Zt => (false, true, 2),
        Code::SmeLuti4Zt => (false, true, 4),
        _ => return None,
    };
    let (count, bits, strided) = match insn.op(0) {
        Operand::Reg { arr: Some(a), .. } => (1, a.element_bits(), false),
        Operand::SveVecGroup {
            count,
            arr: Some(a),
            stride,
            ..
        } => (count, a.element_bits(), stride != 1),
        _ => return None,
    };
    let tables = match insn.op(1) {
        Operand::MultiReg { count, .. } => count,
        _ => 1,
    };
    let (sources, part) = match insn.op(2) {
        Operand::SveVecGroup { count, lane, .. } | Operand::MultiReg { count, lane, .. } => {
            (count, lane.unwrap_or(0))
        }
        Operand::Reg { lane, .. } => (1, lane.unwrap_or(0)),
        _ => return None,
    };
    Some(Form {
        fixed,
        zt,
        count,
        bits,
        index_bits,
        tables,
        sources,
        part,
        strided,
    })
}
#[cfg(feature = "arm64")]
pub fn element_bits(insn: &farm64::Instruction) -> Option<u16> {
    form(insn).map(|f| f.bits)
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    let f = form(insn)?;
    let p = generated(f)?;
    if f.fixed {
        let view = crate::arm64::decode::FarmInsn::try_from(*insn).ok()?;
        Some(
            crate::arm64::programs::neon_vector_state::vector_overlap(
                p,
                &view,
                if f.index_bits == 2 { "LUTI2" } else { "LUTI4" },
            )
            .unwrap_or(p),
        )
    } else {
        Some(p)
    }
}
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    let route = match name {
        "LUTI2" => "LUTI2.sve.b8.seg0",
        "LUTI4" => "LUTI4.sve.b8.seg0",
        _ => return None,
    };
    crate::arm64::programs::neon_lookup_luti::program_for(route)
}
/// Bounded stack buffer for composing a route without allocating.
#[cfg(feature = "arm64")]
struct RouteBuf {
    bytes: [u8; 40],
    len: usize,
}
#[cfg(feature = "arm64")]
impl std::fmt::Write for RouteBuf {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        let end = self.len + s.len();
        self.bytes
            .get_mut(self.len..end)
            .ok_or(std::fmt::Error)?
            .copy_from_slice(s.as_bytes());
        self.len = end;
        Ok(())
    }
}
/// Route: `LUTI<ib>.<simd|sve|zt>.b<bits>[.x<count>][.t2](.seg<n>|.pair)[.strided]`.
/// The segment is the index operand's part modulo the segments one index
/// register holds; a two-source (index pair) form has none.
#[cfg(feature = "arm64")]
fn generated(f: Form) -> Option<&'static SemProgram> {
    use std::fmt::Write;
    let mut route = RouteBuf {
        bytes: [0; 40],
        len: 0,
    };
    let kind = if f.fixed {
        "simd"
    } else if f.zt {
        "zt"
    } else {
        "sve"
    };
    write!(route, "LUTI{}.{kind}.b{}", f.index_bits, f.bits).ok()?;
    if f.zt {
        write!(route, ".x{}", f.count).ok()?;
    }
    if f.tables == 2 {
        route.write_str(".t2").ok()?;
    }
    if f.sources == 2 {
        route.write_str(".pair").ok()?;
    } else {
        let segments = if f.zt {
            f.bits / (f.index_bits * u16::from(f.count))
        } else {
            f.bits / f.index_bits
        };
        write!(route, ".seg{}", u16::from(f.part) % segments.max(1)).ok()?;
    }
    if f.strided {
        route.write_str(".strided").ok()?;
    }
    let route = std::str::from_utf8(&route.bytes[..route.len]).ok()?;
    crate::arm64::programs::neon_lookup_luti::program_for(route)
}
#[cfg(all(test, feature = "arm64"))]
mod tests {
    /// Every decoded realization class resolves to a generated route; the
    /// segment is the index operand's part modulo the segments per register.
    #[test]
    fn decoded_forms_resolve_to_generated_routes() {
        use architectura_core::SemProgram;
        // An SVE LUTI2 and an SME2 ZT0 LUTI4 encoding.
        for word in [0x4520_a800u32, 0xc08a_4000] {
            let bytes = word.to_le_bytes();
            let insn = farm64::Decoder::new(&bytes, 0, farm64::DecoderOptions::default()).decode();
            let f = super::form(&insn).unwrap_or_else(|| panic!("{word:#010x} is not LUTI"));
            let p: &SemProgram = super::generated(f)
                .unwrap_or_else(|| panic!("{word:#010x} has no generated route"));
            assert_eq!(p.explicit_identity(), Some("aarch64.vector.lookup.packed"));
        }
        for name in ["LUTI2", "LUTI4"] {
            assert!(super::prototype_for(name).is_some());
        }
    }
}
