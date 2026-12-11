use architectura::arm64::apple::{amx, Generation, Operation};
use std::io::{self, Read, Write};

struct NoMemory;
impl amx::Memory for NoMemory {
    type Error = ();
    fn read(&mut self, _: u64) -> Result<[u8; 64], ()> {
        Err(())
    }
    fn write(&mut self, _: u64, _: &[u8; 64]) -> Result<(), ()> {
        Err(())
    }
}

const CASES: &[&[(u32, u64)]] = include!("cases.rs");
fn main() {
    let g = match std::env::args().nth(1).as_deref() {
        Some("1") => Generation::M1,
        Some("2") => Generation::M2,
        Some("3") => Generation::M3,
        Some("4") => Generation::M4,
        Some("5") => Generation::M5,
        _ => panic!(),
    };
    let mut frames = Vec::new();
    io::stdin().read_to_end(&mut frames).unwrap();
    let mut out = io::BufWriter::new(io::stdout().lock());
    assert_eq!(frames.len() % 5124, 0);
    for frame in frames.chunks_exact(5124) {
        let id = u32::from_le_bytes(frame[..4].try_into().unwrap()) as usize;
        let mut state = amx::State {
            enabled: true,
            ..Default::default()
        };
        let mut source = frame[4..].chunks_exact(64);
        for row in state.x.iter_mut().chain(&mut state.y).chain(&mut state.z) {
            row.copy_from_slice(source.next().unwrap());
        }
        for &(word, control) in CASES[id] {
            let Some(Operation::Amx(op)) = Operation::decode(word) else {
                panic!("catalog decode")
            };
            state.execute(g, op, control, &mut NoMemory).unwrap();
        }
        for row in state.x.iter().chain(&state.y).chain(&state.z) {
            out.write_all(row).unwrap();
        }
    }
}
