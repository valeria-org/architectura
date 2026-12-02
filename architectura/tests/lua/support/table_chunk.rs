use architectura::lua::flua::{Code, Endianness, Version};

pub fn uleb(mut value: u32, out: &mut Vec<u8>) {
    loop {
        let byte = value as u8 & 127;
        value >>= 7;
        out.push(byte | if value == 0 { 0 } else { 128 });
        if value == 0 {
            return;
        }
    }
}

/// Minimal stripped LuaJIT chunk: TDUP R0,K0; RET1 R0. The caller supplies
/// one complete serialized KGC table constant, including its type tag.
pub fn table_chunk(version: Version, order: Endianness, table: &[u8]) -> Vec<u8> {
    table_chunk_with_layout(version, order, true, table)
}

pub fn table_chunk_with_layout(
    version: Version,
    order: Endianness,
    fr2: bool,
    table: &[u8],
) -> Vec<u8> {
    let mut proto = vec![0, 0, 8, 0, 1, 0, 2];
    for word in [
        u32::from(Code::LjTdup.op_code(version).unwrap().opcode),
        u32::from(Code::LjRet1.op_code(version).unwrap().opcode) | 2 << 16,
    ] {
        let bytes = if order == Endianness::Little {
            word.to_le_bytes()
        } else {
            word.to_be_bytes()
        };
        proto.extend(bytes);
    }
    proto.extend(table);
    let flags = 2
        | if fr2 { 8 } else { 0 }
        | u8::from(order == Endianness::Big)
        | if version == Version::LuaJit21BitOps {
            16
        } else {
            0
        };
    let mut chunk = vec![0x1b, b'L', b'J', 2, flags];
    uleb(proto.len() as u32, &mut chunk);
    chunk.extend(proto);
    chunk.push(0);
    chunk
}
