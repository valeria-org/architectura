//! Check concrete retained encodings against their Code-specific definitions.
//! Run after implementation; --word HEX focuses a failing native form.
use architectura_core::InsnView;
fn main() {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let mut words = if args.first().is_some_and(|s| s == "--word") {
        vec![u32::from_str_radix(args[1].trim_start_matches("0x"), 16).unwrap()]
    } else {
        {
            let source = if args.first().is_some_and(|s| s == "--file") {
                std::fs::read_to_string(&args[1]).unwrap()
            } else {
                include_str!("../src/arm64/decoder_contract_words.rs").to_owned()
            };
            source
                .match_indices("0x")
                .filter_map(|(n, _)| {
                    source
                        .get(n + 2..n + 10)
                        .and_then(|s| u32::from_str_radix(s, 16).ok())
                })
                .collect::<Vec<_>>()
        }
    };
    if args.is_empty() {
        // Authored MOPS field combinations: Rd0, Rn1, Rs2; each copy stage/options,
        // and SET/SETG Rd0,count2,value1. Distinct registers exercise live transfers.
        for family in 0..2 {
            for stage in [0, 2, 4] {
                for options in 0..16 {
                    words.push(0x19010440 | (family << 26) | (stage << 21) | (options << 12));
                }
            }
            for stage in 0..3 {
                for options in 0..4 {
                    words.push(
                        0x19010440 | (family << 26) | (6 << 21) | ((stage * 4 + options) << 12),
                    );
                }
            }
        }
    }
    let mut seen = std::collections::HashSet::new();
    words.retain(|word| seen.insert(*word));
    let mut checked = 0;
    let mut errors = 0;
    let mut rejected = 0;
    for word in words {
        let bytes = word.to_le_bytes();
        let mut d = farm64::Decoder::new(&bytes, 0x1000, farm64::DecoderOptions::NONE);
        let native = d.decode();
        if native.is_invalid() {
            continue;
        }
        if args.first().is_some_and(|s| s == "--word") {
            eprintln!("NATIVE {native:?}");
        }
        if !architectura::arm64::decode::decoder_profile_supported(&native) {
            rejected += 1;
            eprintln!(
                "REJECT {word:08x} {:?} {:?}",
                native.code(),
                architectura::arm64::decode::specification_boundary(native.code())
            );
            continue;
        }
        let Some(index) = architectura::arm64::decode::sem_index(&native) else {
            eprintln!(
                "UNMAPPED {word:08x} {:?} {}",
                native.code(),
                native.mnemonic().name()
            );
            errors += 1;
            continue;
        };
        let entry = &architectura::arm64::ARM64_SEMANTICS[usize::from(index.get())];
        let view = match architectura::arm64::decode::FarmInsn::try_from(native) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("OPERANDS {word:08x} {:?}: {e}", native.code());
                errors += 1;
                continue;
            }
        };
        let concrete = architectura::arm64::scalable::program_for(&native);
        let program = concrete
            .or_else(|| architectura::arm64::programs::program_for(entry.mnemonic))
            .or(entry.program);
        let Some(program) = program else {
            continue;
        };
        checked += 1;
        if let Err(e) = architectura_core::vm_verify::verify_program_for_insn(program, &view, entry)
        {
            errors += 1;
            eprintln!(
                "VERIFY {word:08x} {:?} {} operands={} shape={:?}: {e}",
                native.code(),
                entry.mnemonic,
                view.operand_count(),
                view.vector_shape()
            );
        }
    }
    println!("checked={checked} rejected={rejected} failures={errors}");
    if errors != 0 {
        std::process::exit(1);
    }
}
