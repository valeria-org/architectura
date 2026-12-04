//! Export the compiled AArch64 TLBI operand range decisions.
use architectura::arm64::tlbi::{
    AddressRange, EntryContext, Granule, OperandRangeConfig, Regime, SecurityState, SelectionError,
    Tlbi,
};
use std::io::{self, Write};

const RVA: u32 = 0xd508_8220;
const RIPA: u32 = 0xd50c_8040;
const RPA: u32 = 0xd50e_8460;
const PAIR: u32 = 0x0040_0000;

const BASES: [u64; 9] = [
    0,
    1,
    0x201,
    0x20_000,
    (1 << 35) - 1,
    (1 << 36) - 1,
    1 << 36,
    (1 << 43) - 2,
    (1 << 44) - 1,
];
const GPT_BASES: [u64; 10] = [
    0,
    1,
    3,
    0x200,
    0x210,
    1 << 20,
    1 << 39,
    1 << 40,
    (1 << 44) - 1,
    0x300_0000_0000,
];

fn context() -> EntryContext {
    EntryContext {
        ttl_implemented: true,
        security: SecurityState::NonSecure,
        regime: Regime::El1And0,
        vmid: 0,
        use_vmid: false,
        secure_el2_enabled: false,
        lpa2: false,
        tlbid_implemented: false,
        pa_bits: 52,
        vmalls12_stage1_only: false,
        gpt_granule: None,
    }
}

fn emit(
    output: &mut impl Write,
    result: Result<Option<AddressRange>, SelectionError>,
) -> io::Result<()> {
    match result {
        Ok(Some(range)) => writeln!(
            output,
            "range,{:014x},{:014x}",
            range.start(),
            range.end_exclusive()
        ),
        Ok(None) => writeln!(output, "none,0,0"),
        Err(SelectionError::UnpredictableRangeAlignment {
            base,
            alignment_bits,
        }) => {
            writeln!(output, "alignment,{base:014x},{alignment_bits:x}")
        }
        Err(error) => panic!("unexpected range result: {error:?}"),
    }
}

fn address_case(
    output: &mut impl Write,
    word: u32,
    controls: u8,
    fields: u64,
    base: u64,
) -> io::Result<()> {
    let tlbi = Tlbi::from_word(word).unwrap();
    let low = fields | if controls & 16 != 0 { 1 << 32 } else { 0 };
    let operand = if tlbi.paired() {
        (u128::from(base) << 64) | u128::from(low)
    } else {
        // Bit 32 is part of the unpaired BaseADDR.
        u128::from(fields | (base & ((1 << 37) - 1)))
    };
    let configuration = OperandRangeConfig {
        large_address: controls & 2 != 0,
        lva3: controls & 4 != 0,
        d128: tlbi.paired(),
    };
    let state = EntryContext {
        lpa2: controls & 1 != 0,
        tlbid_implemented: controls & 8 != 0,
        // A narrower implemented PA width does not truncate the IPA.
        pa_bits: 40,
        ..context()
    };
    write!(output, "address,{word:08x},{controls},{operand:032x},")?;
    emit(
        output,
        tlbi.decode_operand_range(operand, state, configuration),
    )
}

fn main() -> io::Result<()> {
    let mut output = io::BufWriter::new(io::stdout().lock());
    for word in [RVA, RIPA, RVA | PAIR, RIPA | PAIR] {
        for tg in 0..4 {
            for scale in 0..4 {
                for ttl in 0..4 {
                    let common = (tg << 46) | (scale << 44) | (ttl << 37);
                    for num in 0..32 {
                        address_case(&mut output, word, 0, common | (num << 39), 0)?;
                    }
                    for controls in 0..32 {
                        for base in BASES.into_iter().skip(1) {
                            let num = if controls & 1 == 0 { 0 } else { 31 };
                            address_case(&mut output, word, controls, common | (num << 39), base)?;
                        }
                    }
                }
            }
        }
    }
    for pa_bits in [32, 48, 52, 56] {
        for (pgs, granule) in [
            (0, Some(Granule::K4)),
            (1, Some(Granule::K64)),
            (2, Some(Granule::K16)),
            (3, None),
        ] {
            for d128 in [false, true] {
                for size in 0..32 {
                    for base in GPT_BASES {
                        let operand = u128::from(base | (size << 44));
                        let state = EntryContext {
                            pa_bits,
                            gpt_granule: granule,
                            ..context()
                        };
                        let configuration = OperandRangeConfig {
                            d128,
                            ..OperandRangeConfig::default()
                        };
                        let tlbi = Tlbi::from_word(RPA).unwrap();
                        write!(
                            output,
                            "gpt,{pa_bits},{pgs},{},{operand:032x},",
                            u8::from(d128)
                        )?;
                        emit(
                            &mut output,
                            tlbi.decode_operand_range(operand, state, configuration),
                        )?;
                    }
                }
            }
        }
    }
    let qemu = Tlbi::from_word(RVA | 12).unwrap();
    let fixture_operand = 0x0000_6000_000c_0000;
    write!(output, "qemu,{fixture_operand:016x},")?;
    emit(
        &mut output,
        qemu.decode_operand_range(fixture_operand, context(), OperandRangeConfig::default()),
    )?;
    let boundary_operand = 0x0000_4000_000c_0001;
    write!(output, "boundary,{boundary_operand:016x},")?;
    emit(
        &mut output,
        qemu.decode_operand_range(boundary_operand, context(), OperandRangeConfig::default()),
    )?;
    output.flush()
}
