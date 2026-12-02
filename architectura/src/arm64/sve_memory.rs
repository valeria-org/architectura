//! Scalable contiguous, structured, broadcast, replicating, gather/scatter,
//! first-fault/non-fault and whole-register access route selection. The
//! semantics are authored in `semantics/arm64/sve_mem_access.asem`; this module
//! only classifies the decoded form and names its generated route.
//! Access/trap/endian policy is supplied by the architectural guest binding.
use architectura_core::SemProgram;
#[cfg(feature = "arm64")]
use std::collections::HashMap;
#[cfg(feature = "arm64")]
use std::sync::{Mutex, OnceLock};

#[derive(Clone, Copy)]
enum Address {
    Vl,
    Plain,
    #[cfg(feature = "arm64")]
    ScalarIndex,
    #[cfg(feature = "arm64")]
    ScalarVector {
        bits: u16,
        narrow: bool,
        signed: bool,
    },
    #[cfg(feature = "arm64")]
    Vector {
        bits: u16,
        scalar: bool,
    },
}
#[derive(Clone, Copy)]
struct Form {
    address: Address,
    #[cfg(feature = "arm64")]
    memory_bits: u16,
    element_bits: u16,
    whole: Option<bool>,
}
fn size(name: &str) -> Option<u16> {
    Some(match name.as_bytes().last()? {
        b'b' => 8,
        b'h' => 16,
        b'w' => 32,
        b'd' => 64,
        b'q' => 128,
        _ => return None,
    })
}
#[cfg(feature = "arm64")]
fn form(insn: &farm64::Instruction) -> Option<Form> {
    use farm64::{Code, ExtendType, Operand, RegClass, SveMemMode};
    if crate::arm64::decoded_profile::classify_decoded_form(insn)
        != crate::arm64::decoded_profile::DecodedFormProfile::SveSve2
    {
        return None;
    }
    let name = insn.mnemonic().name();
    let whole = match insn.code() {
        Code::SveLdrZ | Code::SveStrZ => Some(false),
        Code::SveLdrP | Code::SveStrP => Some(true),
        _ => None,
    };
    if whole.is_none()
        && !(name.starts_with("ldff1")
            || name.starts_with("ldnf1")
            || name.starts_with("ld1")
            || name.starts_with("st1")
            || name.starts_with("ldnt1")
            || name.starts_with("stnt1")
            || name.starts_with("ld2")
            || name.starts_with("ld3")
            || name.starts_with("ld4")
            || name.starts_with("st2")
            || name.starts_with("st3")
            || name.starts_with("st4"))
    {
        return None;
    }
    let element_bits = match insn.op(0) {
        Operand::Reg { reg, arr, .. }
            if reg.class() == RegClass::Sve || reg.class() == RegClass::Predicate =>
        {
            arr.map_or(8, |a| a.element_bits())
        }
        Operand::MultiReg { regs, arr, .. } if regs[0].class() == RegClass::Sve => {
            arr?.element_bits()
        }
        _ => return None,
    };
    let native_memory = insn.op_count() - 1;
    let address = match insn.op(native_memory) {
        Operand::SveMem {
            mode: SveMemMode::ScalarImmMulVl,
            ..
        } => Address::Vl,
        Operand::SveMem {
            mode: SveMemMode::ScalarImm | SveMemMode::ScalarImmDec,
            ..
        }
        | Operand::MemImm { .. } => Address::Plain,
        Operand::MemExt { .. } => Address::ScalarIndex,
        Operand::SveMem {
            mode: SveMemMode::ScalarVec,
            arr,
            extend,
            ..
        } => Address::ScalarVector {
            bits: arr?.element_bits(),
            narrow: matches!(extend, ExtendType::Sxtw | ExtendType::Uxtw),
            signed: extend == ExtendType::Sxtw,
        },
        Operand::SveMem {
            mode: mode @ (SveMemMode::VecImm | SveMemMode::VecScalar),
            arr,
            ..
        } => Address::Vector {
            bits: arr?.element_bits(),
            scalar: mode == SveMemMode::VecScalar,
        },
        _ => return None,
    };
    Some(Form {
        address,
        memory_bits: if whole.is_some() { 8 } else { size(name)? },
        element_bits,
        whole,
    })
}
#[cfg(feature = "arm64")]
pub fn element_bits(insn: &farm64::Instruction) -> Option<(u16, u16)> {
    form(insn).map(|f| {
        (
            f.element_bits,
            if f.whole == Some(true) { 256 } else { 2048 },
        )
    })
}
#[cfg(feature = "arm64")]
pub fn memory_access_bits(insn: &farm64::Instruction) -> Option<u16> {
    form(insn).map(|f| f.memory_bits)
}
/// The generated route for one decoded form: `<MNEMONIC>[.P|.Z].<address>[.q]`.
fn route(mnemonic: &str, f: &Form) -> String {
    #[cfg(feature = "arm64")]
    use std::fmt::Write;
    let mut route = mnemonic.to_ascii_uppercase();
    match f.whole {
        Some(true) => route.push_str(".P"),
        Some(false) => route.push_str(".Z"),
        None => {}
    }
    match f.address {
        Address::Vl => route.push_str(".vl"),
        Address::Plain => route.push_str(".imm"),
        #[cfg(feature = "arm64")]
        Address::ScalarIndex => route.push_str(".ss"),
        #[cfg(feature = "arm64")]
        Address::ScalarVector {
            bits,
            narrow,
            signed,
        } => {
            let _ = write!(route, ".sv{bits}");
            if narrow {
                route.push_str(if signed { ".sxtw" } else { ".uxtw" });
            }
        }
        #[cfg(feature = "arm64")]
        Address::Vector { bits, scalar } => {
            let _ = write!(route, ".{}{bits}", if scalar { "vs" } else { "vi" });
        }
    }
    if f.element_bits == 128 {
        route.push_str(".q");
    }
    route
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    let f = form(insn)?;
    let address = match f.address {
        Address::Vl => 0,
        Address::Plain => 1,
        Address::ScalarIndex => 2,
        Address::ScalarVector {
            bits,
            narrow,
            signed,
        } => 3 | u64::from(bits) << 8 | u64::from(narrow) << 16 | u64::from(signed) << 17,
        Address::Vector { bits, scalar } => 4 | u64::from(bits) << 8 | u64::from(scalar) << 18,
    };
    let key =
        u64::from(insn.code() as u16) | u64::from(insn.mnemonic() as u16) << 16 | address << 32;
    static CACHE: OnceLock<Mutex<HashMap<u64, Option<&'static SemProgram>>>> = OnceLock::new();
    let mut cache = CACHE
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap();
    *cache.entry(key).or_insert_with(|| {
        crate::arm64::programs::sve_mem_access::program_for(&route(insn.mnemonic().name(), &f))
    })
}
/// Mnemonics with a representative (decoder-independent) prototype program.
const PROTOTYPES: &[&str] = &[
    "LD1RQB", "LD1RQH", "LD1RQW", "LD1RQD", "LD1ROB", "LD1ROH", "LD1ROW", "LD1ROD", "LDFF1B",
    "LDFF1H", "LDFF1W", "LDFF1D", "LDFF1SB", "LDFF1SH", "LDFF1SW", "LDNF1B", "LDNF1H", "LDNF1W",
    "LDNF1D", "LDNF1SB", "LDNF1SH", "LDNF1SW", "LD1B", "LD1H", "LD1W", "LD1D", "LD1Q", "LD1SB",
    "LD1SH", "LD1SW", "ST1B", "ST1H", "ST1W", "ST1D", "ST1Q", "LD2B", "LD2H", "LD2W", "LD2D",
    "LD2Q", "LD3B", "LD3H", "LD3W", "LD3D", "LD3Q", "LD4B", "LD4H", "LD4W", "LD4D", "LD4Q", "ST2B",
    "ST2H", "ST2W", "ST2D", "ST2Q", "ST3B", "ST3H", "ST3W", "ST3D", "ST3Q", "ST4B", "ST4H", "ST4W",
    "ST4D", "ST4Q", "LDNT1B", "LDNT1H", "LDNT1W", "LDNT1D", "LDNT1SB", "LDNT1SH", "LDNT1SW",
    "STNT1B", "STNT1H", "STNT1W", "STNT1D", "LD1RB", "LD1RH", "LD1RW", "LD1RD", "LD1RSB", "LD1RSH",
    "LD1RSW",
];
/// The prototype form of a mnemonic: scalar + imm MUL VL (scalar + imm for
/// LD1RQ*/LD1RO*), element size equal to the memory size.
fn prototype_form(name: &str) -> Option<Form> {
    if !PROTOTYPES.contains(&name) {
        return None;
    }
    let lower = name.to_ascii_lowercase();
    Some(Form {
        address: if lower.starts_with("ld1rq") || lower.starts_with("ld1ro") {
            Address::Plain
        } else {
            Address::Vl
        },
        #[cfg(feature = "arm64")]
        memory_bits: size(&lower)?,
        element_bits: size(&lower)?,
        whole: None,
    })
}
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    let f = prototype_form(name)?;
    crate::arm64::programs::sve_mem_access::program_for(&route(name, &f))
}

#[cfg(all(test, feature = "arm64"))]
mod tests {
    /// One decoded word per generated route: route selection must name an
    /// existing route, and the program must carry its decoder-form identity.
    const EXEMPLARS: &[(u32, &str)] = &[
        (0xa4004000, "LD1B.ss"),
        (0x84404000, "LD1B.sv32.sxtw"),
        (0x84004000, "LD1B.sv32.uxtw"),
        (0xc440c000, "LD1B.sv64"),
        (0xc4404000, "LD1B.sv64.sxtw"),
        (0xc4004000, "LD1B.sv64.uxtw"),
        (0x8420c000, "LD1B.vi32"),
        (0xc420c000, "LD1B.vi64"),
        (0xa400a000, "LD1B.vl"),
        (0xa5e04000, "LD1D.ss"),
        (0xa5808000, "LD1D.ss.q"),
        (0xc5c0c000, "LD1D.sv64"),
        (0xc5c04000, "LD1D.sv64.sxtw"),
        (0xc5804000, "LD1D.sv64.uxtw"),
        (0xc5a0c000, "LD1D.vi64"),
        (0xa5e0a000, "LD1D.vl"),
        (0xa5902000, "LD1D.vl.q"),
        (0xa4a04000, "LD1H.ss"),
        (0x84c04000, "LD1H.sv32.sxtw"),
        (0x84804000, "LD1H.sv32.uxtw"),
        (0xc4c0c000, "LD1H.sv64"),
        (0xc4c04000, "LD1H.sv64.sxtw"),
        (0xc4804000, "LD1H.sv64.uxtw"),
        (0x84a0c000, "LD1H.vi32"),
        (0xc4a0c000, "LD1H.vi64"),
        (0xa4a0a000, "LD1H.vl"),
        (0xc41fa000, "LD1Q.vi64.q"),
        (0xc400a000, "LD1Q.vs64.q"),
        (0x84408000, "LD1RB.imm"),
        (0x85c0e000, "LD1RD.imm"),
        (0x84c0a000, "LD1RH.imm"),
        (0xa4202000, "LD1ROB.imm"),
        (0xa4200000, "LD1ROB.ss"),
        (0xa5a02000, "LD1ROD.imm"),
        (0xa5a00000, "LD1ROD.ss"),
        (0xa4a02000, "LD1ROH.imm"),
        (0xa4a00000, "LD1ROH.ss"),
        (0xa5202000, "LD1ROW.imm"),
        (0xa5200000, "LD1ROW.ss"),
        (0xa4002000, "LD1RQB.imm"),
        (0xa4000000, "LD1RQB.ss"),
        (0xa5802000, "LD1RQD.imm"),
        (0xa5800000, "LD1RQD.ss"),
        (0xa4802000, "LD1RQH.imm"),
        (0xa4800000, "LD1RQH.ss"),
        (0xa5002000, "LD1RQW.imm"),
        (0xa5000000, "LD1RQW.ss"),
        (0x85c08000, "LD1RSB.imm"),
        (0x85408000, "LD1RSH.imm"),
        (0x84c08000, "LD1RSW.imm"),
        (0x8540c000, "LD1RW.imm"),
        (0xa5804000, "LD1SB.ss"),
        (0x84400000, "LD1SB.sv32.sxtw"),
        (0x84000000, "LD1SB.sv32.uxtw"),
        (0xc4408000, "LD1SB.sv64"),
        (0xc4400000, "LD1SB.sv64.sxtw"),
        (0xc4000000, "LD1SB.sv64.uxtw"),
        (0x84208000, "LD1SB.vi32"),
        (0xc4208000, "LD1SB.vi64"),
        (0xa580a000, "LD1SB.vl"),
        (0xa5004000, "LD1SH.ss"),
        (0x84c00000, "LD1SH.sv32.sxtw"),
        (0x84800000, "LD1SH.sv32.uxtw"),
        (0xc4c08000, "LD1SH.sv64"),
        (0xc4c00000, "LD1SH.sv64.sxtw"),
        (0xc4800000, "LD1SH.sv64.uxtw"),
        (0x84a08000, "LD1SH.vi32"),
        (0xc4a08000, "LD1SH.vi64"),
        (0xa500a000, "LD1SH.vl"),
        (0xa4804000, "LD1SW.ss"),
        (0xc5408000, "LD1SW.sv64"),
        (0xc5400000, "LD1SW.sv64.sxtw"),
        (0xc5000000, "LD1SW.sv64.uxtw"),
        (0xc5208000, "LD1SW.vi64"),
        (0xa480a000, "LD1SW.vl"),
        (0xa5404000, "LD1W.ss"),
        (0xa5008000, "LD1W.ss.q"),
        (0x85404000, "LD1W.sv32.sxtw"),
        (0x85004000, "LD1W.sv32.uxtw"),
        (0xc540c000, "LD1W.sv64"),
        (0xc5404000, "LD1W.sv64.sxtw"),
        (0xc5004000, "LD1W.sv64.uxtw"),
        (0x8520c000, "LD1W.vi32"),
        (0xc520c000, "LD1W.vi64"),
        (0xa540a000, "LD1W.vl"),
        (0xa5102000, "LD1W.vl.q"),
        (0xa420c000, "LD2B.ss"),
        (0xa420e000, "LD2B.vl"),
        (0xa5a0c000, "LD2D.ss"),
        (0xa5a0e000, "LD2D.vl"),
        (0xa4a0c000, "LD2H.ss"),
        (0xa4a0e000, "LD2H.vl"),
        (0xa4a08000, "LD2Q.ss.q"),
        (0xa490e000, "LD2Q.vl.q"),
        (0xa520c000, "LD2W.ss"),
        (0xa520e000, "LD2W.vl"),
        (0xa440c000, "LD3B.ss"),
        (0xa440e000, "LD3B.vl"),
        (0xa5c0c000, "LD3D.ss"),
        (0xa5c0e000, "LD3D.vl"),
        (0xa4c0c000, "LD3H.ss"),
        (0xa4c0e000, "LD3H.vl"),
        (0xa5208000, "LD3Q.ss.q"),
        (0xa510e000, "LD3Q.vl.q"),
        (0xa540c000, "LD3W.ss"),
        (0xa540e000, "LD3W.vl"),
        (0xa460c000, "LD4B.ss"),
        (0xa460e000, "LD4B.vl"),
        (0xa5e0c000, "LD4D.ss"),
        (0xa5e0e000, "LD4D.vl"),
        (0xa4e0c000, "LD4H.ss"),
        (0xa4e0e000, "LD4H.vl"),
        (0xa5a08000, "LD4Q.ss.q"),
        (0xa590e000, "LD4Q.vl.q"),
        (0xa560c000, "LD4W.ss"),
        (0xa560e000, "LD4W.vl"),
        (0xa4006000, "LDFF1B.ss"),
        (0x84406000, "LDFF1B.sv32.sxtw"),
        (0x84006000, "LDFF1B.sv32.uxtw"),
        (0xc440e000, "LDFF1B.sv64"),
        (0xc4406000, "LDFF1B.sv64.sxtw"),
        (0xc4006000, "LDFF1B.sv64.uxtw"),
        (0x8420e000, "LDFF1B.vi32"),
        (0xc420e000, "LDFF1B.vi64"),
        (0xa5e06000, "LDFF1D.ss"),
        (0xc5c0e000, "LDFF1D.sv64"),
        (0xc5c06000, "LDFF1D.sv64.sxtw"),
        (0xc5806000, "LDFF1D.sv64.uxtw"),
        (0xc5a0e000, "LDFF1D.vi64"),
        (0xa4a06000, "LDFF1H.ss"),
        (0x84c06000, "LDFF1H.sv32.sxtw"),
        (0x84806000, "LDFF1H.sv32.uxtw"),
        (0xc4c0e000, "LDFF1H.sv64"),
        (0xc4c06000, "LDFF1H.sv64.sxtw"),
        (0xc4806000, "LDFF1H.sv64.uxtw"),
        (0x84a0e000, "LDFF1H.vi32"),
        (0xc4a0e000, "LDFF1H.vi64"),
        (0xa5806000, "LDFF1SB.ss"),
        (0x84402000, "LDFF1SB.sv32.sxtw"),
        (0x84002000, "LDFF1SB.sv32.uxtw"),
        (0xc440a000, "LDFF1SB.sv64"),
        (0xc4402000, "LDFF1SB.sv64.sxtw"),
        (0xc4002000, "LDFF1SB.sv64.uxtw"),
        (0x8420a000, "LDFF1SB.vi32"),
        (0xc420a000, "LDFF1SB.vi64"),
        (0xa5006000, "LDFF1SH.ss"),
        (0x84c02000, "LDFF1SH.sv32.sxtw"),
        (0x84802000, "LDFF1SH.sv32.uxtw"),
        (0xc4c0a000, "LDFF1SH.sv64"),
        (0xc4c02000, "LDFF1SH.sv64.sxtw"),
        (0xc4802000, "LDFF1SH.sv64.uxtw"),
        (0x84a0a000, "LDFF1SH.vi32"),
        (0xc4a0a000, "LDFF1SH.vi64"),
        (0xa4806000, "LDFF1SW.ss"),
        (0xc540a000, "LDFF1SW.sv64"),
        (0xc5402000, "LDFF1SW.sv64.sxtw"),
        (0xc5002000, "LDFF1SW.sv64.uxtw"),
        (0xc520a000, "LDFF1SW.vi64"),
        (0xa5406000, "LDFF1W.ss"),
        (0x85406000, "LDFF1W.sv32.sxtw"),
        (0x85006000, "LDFF1W.sv32.uxtw"),
        (0xc540e000, "LDFF1W.sv64"),
        (0xc5406000, "LDFF1W.sv64.sxtw"),
        (0xc5006000, "LDFF1W.sv64.uxtw"),
        (0x8520e000, "LDFF1W.vi32"),
        (0xc520e000, "LDFF1W.vi64"),
        (0xa410a000, "LDNF1B.vl"),
        (0xa5f0a000, "LDNF1D.vl"),
        (0xa4b0a000, "LDNF1H.vl"),
        (0xa590a000, "LDNF1SB.vl"),
        (0xa510a000, "LDNF1SH.vl"),
        (0xa490a000, "LDNF1SW.vl"),
        (0xa550a000, "LDNF1W.vl"),
        (0xa400c000, "LDNT1B.ss"),
        (0xa400e000, "LDNT1B.vl"),
        (0x8400a000, "LDNT1B.vs32"),
        (0xc400c000, "LDNT1B.vs64"),
        (0xa580c000, "LDNT1D.ss"),
        (0xa580e000, "LDNT1D.vl"),
        (0xc580c000, "LDNT1D.vs64"),
        (0xa480c000, "LDNT1H.ss"),
        (0xa480e000, "LDNT1H.vl"),
        (0x8480a000, "LDNT1H.vs32"),
        (0xc480c000, "LDNT1H.vs64"),
        (0x84008000, "LDNT1SB.vs32"),
        (0xc4008000, "LDNT1SB.vs64"),
        (0x84808000, "LDNT1SH.vs32"),
        (0xc4808000, "LDNT1SH.vs64"),
        (0xc5008000, "LDNT1SW.vs64"),
        (0xa500c000, "LDNT1W.ss"),
        (0xa500e000, "LDNT1W.vl"),
        (0x8500a000, "LDNT1W.vs32"),
        (0xc500c000, "LDNT1W.vs64"),
        (0x85800000, "LDR.P.vl"),
        (0x85804000, "LDR.Z.vl"),
        (0xe4004000, "ST1B.ss"),
        (0xe440c000, "ST1B.sv32.sxtw"),
        (0xe4408000, "ST1B.sv32.uxtw"),
        (0xe400a000, "ST1B.sv64"),
        (0xe400c000, "ST1B.sv64.sxtw"),
        (0xe4008000, "ST1B.sv64.uxtw"),
        (0xe460a000, "ST1B.vi32"),
        (0xe440a000, "ST1B.vi64"),
        (0xe400e000, "ST1B.vl"),
        (0xe5e04000, "ST1D.ss"),
        (0xe5c04000, "ST1D.ss.q"),
        (0xe580a000, "ST1D.sv64"),
        (0xe580c000, "ST1D.sv64.sxtw"),
        (0xe5808000, "ST1D.sv64.uxtw"),
        (0xe5c0a000, "ST1D.vi64"),
        (0xe5e0e000, "ST1D.vl"),
        (0xe5c0e000, "ST1D.vl.q"),
        (0xe4a04000, "ST1H.ss"),
        (0xe4c0c000, "ST1H.sv32.sxtw"),
        (0xe4c08000, "ST1H.sv32.uxtw"),
        (0xe480a000, "ST1H.sv64"),
        (0xe480c000, "ST1H.sv64.sxtw"),
        (0xe4808000, "ST1H.sv64.uxtw"),
        (0xe4e0a000, "ST1H.vi32"),
        (0xe4c0a000, "ST1H.vi64"),
        (0xe4a0e000, "ST1H.vl"),
        (0xe43f2000, "ST1Q.vi64.q"),
        (0xe4202000, "ST1Q.vs64.q"),
        (0xe5404000, "ST1W.ss"),
        (0xe5004000, "ST1W.ss.q"),
        (0xe540c000, "ST1W.sv32.sxtw"),
        (0xe5408000, "ST1W.sv32.uxtw"),
        (0xe500a000, "ST1W.sv64"),
        (0xe500c000, "ST1W.sv64.sxtw"),
        (0xe5008000, "ST1W.sv64.uxtw"),
        (0xe560a000, "ST1W.vi32"),
        (0xe540a000, "ST1W.vi64"),
        (0xe540e000, "ST1W.vl"),
        (0xe500e000, "ST1W.vl.q"),
        (0xe4206000, "ST2B.ss"),
        (0xe430e000, "ST2B.vl"),
        (0xe5a06000, "ST2D.ss"),
        (0xe5b0e000, "ST2D.vl"),
        (0xe4a06000, "ST2H.ss"),
        (0xe4b0e000, "ST2H.vl"),
        (0xe4600000, "ST2Q.ss.q"),
        (0xe4400000, "ST2Q.vl.q"),
        (0xe5206000, "ST2W.ss"),
        (0xe530e000, "ST2W.vl"),
        (0xe4406000, "ST3B.ss"),
        (0xe450e000, "ST3B.vl"),
        (0xe5c06000, "ST3D.ss"),
        (0xe5d0e000, "ST3D.vl"),
        (0xe4c06000, "ST3H.ss"),
        (0xe4d0e000, "ST3H.vl"),
        (0xe4a00000, "ST3Q.ss.q"),
        (0xe4800000, "ST3Q.vl.q"),
        (0xe5406000, "ST3W.ss"),
        (0xe550e000, "ST3W.vl"),
        (0xe4606000, "ST4B.ss"),
        (0xe470e000, "ST4B.vl"),
        (0xe5e06000, "ST4D.ss"),
        (0xe5f0e000, "ST4D.vl"),
        (0xe4e06000, "ST4H.ss"),
        (0xe4f0e000, "ST4H.vl"),
        (0xe4e00000, "ST4Q.ss.q"),
        (0xe4c00000, "ST4Q.vl.q"),
        (0xe5606000, "ST4W.ss"),
        (0xe570e000, "ST4W.vl"),
        (0xe4006000, "STNT1B.ss"),
        (0xe410e000, "STNT1B.vl"),
        (0xe4402000, "STNT1B.vs32"),
        (0xe4002000, "STNT1B.vs64"),
        (0xe5806000, "STNT1D.ss"),
        (0xe590e000, "STNT1D.vl"),
        (0xe5802000, "STNT1D.vs64"),
        (0xe4806000, "STNT1H.ss"),
        (0xe490e000, "STNT1H.vl"),
        (0xe4c02000, "STNT1H.vs32"),
        (0xe4802000, "STNT1H.vs64"),
        (0xe5006000, "STNT1W.ss"),
        (0xe510e000, "STNT1W.vl"),
        (0xe5402000, "STNT1W.vs32"),
        (0xe5002000, "STNT1W.vs64"),
        (0xe5800000, "STR.P.vl"),
        (0xe5804000, "STR.Z.vl"),
    ];
    #[test]
    fn every_route_resolves() {
        for &(word, route) in EXEMPLARS {
            let bytes = word.to_le_bytes();
            let insn = farm64::Decoder::new(&bytes, 0, farm64::DecoderOptions::NONE).decode();
            let program = super::program_for(&insn).unwrap_or_else(|| panic!("{word:#010x}"));
            let generated = crate::arm64::programs::sve_mem_access::program_for(route).unwrap();
            assert!(core::ptr::eq(program, generated), "{word:#010x} {route}");
            let identity = format!("aarch64.sve.memory.{:?}", insn.code()).to_ascii_lowercase();
            assert_eq!(program.explicit_identity(), Some(identity.as_str()));
        }
        for name in super::PROTOTYPES {
            assert!(super::prototype_for(name).is_some(), "{name}");
        }
    }
}
