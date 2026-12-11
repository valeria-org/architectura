use architectura::arm64::apple::{amx, Generation, Operation};
use std::io::{self, Read, Write};

struct PrivateMemory<'a>(&'a mut [u8]);
impl amx::Memory for PrivateMemory<'_> {
    type Error = ();
    fn read(&mut self, addr: u64) -> Result<[u8; 64], ()> {
        let start = usize::try_from(addr).map_err(|_| ())?;
        self.0
            .get(start..)
            .and_then(|r| r.first_chunk())
            .copied()
            .ok_or(())
    }
    fn write(&mut self, addr: u64, row: &[u8; 64]) -> Result<(), ()> {
        let start = usize::try_from(addr).map_err(|_| ())?;
        self.0
            .get_mut(start..)
            .and_then(|r| r.first_chunk_mut::<64>())
            .ok_or(())?
            .copy_from_slice(row);
        Ok(())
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
    let extra = match std::env::args().nth(2).as_deref() {
        None => 0,
        Some("private-memory") => 768,
        _ => panic!("unknown frame format"),
    };
    let stride = 5124 + extra;
    assert_eq!(frames.len() % stride, 0);
    for frame in frames.chunks_exact_mut(stride) {
        let id = u32::from_le_bytes(frame[..4].try_into().unwrap()) as usize;
        let mut state = amx::State {
            enabled: true,
            ..Default::default()
        };
        let (registers, scratch) = frame[4..].split_at_mut(5120);
        let mut source = registers.chunks_exact(64);
        for row in state.x.iter_mut().chain(&mut state.y).chain(&mut state.z) {
            row.copy_from_slice(source.next().unwrap());
        }
        for &(word, control) in CASES[id] {
            let Some(Operation::Amx(op)) = Operation::decode(word) else {
                panic!("catalog decode")
            };
            state
                .execute(g, op, control, &mut PrivateMemory(scratch))
                .unwrap();
        }
        for row in state.x.iter().chain(&state.y).chain(&state.z) {
            out.write_all(row).unwrap();
        }
        out.write_all(scratch).unwrap();
    }
}
