use std::io::{self, Read, Write};

fn is_memory(_: u32) -> bool {
    false
}
fn m5_fp_profile() -> bool {
    false
}

// Standard input contains the fixed initial patterns once, then the words.
// Model::new decodes each word with the production Farm64 decoder. Keep one
// form in memory at a time and replay all inputs through its reference emitter.
fn main() {
    let mut buffer = Vec::new();
    io::stdin().read_to_end(&mut buffer).unwrap();
    let count = u32::from_le_bytes(buffer[..4].try_into().unwrap()) as usize;
    let mut states = Vec::with_capacity(count);
    for row in buffer[4..4 + 32 * count].chunks_exact(32) {
        let limb = |i: usize| u64::from_le_bytes(row[i * 8..i * 8 + 8].try_into().unwrap());
        let mut state = [0; 12];
        state[0..3].copy_from_slice(&[limb(0), limb(1), limb(2)]);
        state[9] = limb(3);
        states.push(state);
    }
    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut errors = 0usize;
    for chunk in buffer[4 + 32 * count..].chunks_exact(4) {
        let word = u32::from_le_bytes(chunk.try_into().unwrap());
        let m = model::Model::new(word);
        for (i, state) in states.iter().enumerate() {
            match m
                .as_ref()
                .map_err(Clone::clone)
                .and_then(|model| model.run(state))
            {
                Ok(v) => {
                    out.write_all(&v[0].to_le_bytes()).unwrap();
                    out.write_all(&(v[3] as u32).to_le_bytes()).unwrap();
                }
                Err(e) => {
                    // Out-of-band marker: a legal NZCV readback cannot have bit 0 set.
                    out.write_all(&0u64.to_le_bytes()).unwrap();
                    out.write_all(&1u32.to_le_bytes()).unwrap();
                    if errors < 12 {
                        eprintln!("{word:08x}, input {i}: {e}");
                    }
                    errors += 1;
                }
            }
        }
    }
    eprintln!("{errors} model errors");
}
