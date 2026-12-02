use architectura::lua::flua::{Endianness, Version};

fn uleb(mut n: u64, out: &mut Vec<u8>) {
    loop {
        let byte = n as u8 & 127;
        n >>= 7;
        out.push(byte | if n == 0 { 0 } else { 128 });
        if n == 0 {
            return;
        }
    }
}

/// One stripped, vararg LuaJIT function with one fixed parameter and a numeric
/// constant carrying TSETM's first index in its low 32 payload bits.
pub fn chunk(version: Version, order: Endianness, fr2: bool, words: &[u32], first: u32) -> Vec<u8> {
    chunk_with_integer_constant(version, order, fr2, words, first, false)
}

pub fn chunk_with_integer_constant(
    version: Version,
    order: Endianness,
    fr2: bool,
    words: &[u32],
    first: u32,
    integer: bool,
) -> Vec<u8> {
    let mut proto = vec![2, 1, 8, 0, 0, 1];
    uleb(words.len() as u64, &mut proto);
    for &word in words {
        proto.extend(if order == Endianness::Little {
            word.to_le_bytes()
        } else {
            word.to_be_bytes()
        });
    }
    uleb(u64::from(first) * 2 + u64::from(!integer), &mut proto);
    if !integer {
        uleb(0x43300000, &mut proto);
    }
    let flags = 2
        | if fr2 { 8 } else { 0 }
        | u8::from(order == Endianness::Big)
        | if version == Version::LuaJit21BitOps {
            16
        } else {
            0
        };
    let mut bytes = vec![0x1b, b'L', b'J', 2, flags];
    uleb(proto.len() as u64, &mut bytes);
    bytes.extend(proto);
    bytes.push(0);
    bytes
}
