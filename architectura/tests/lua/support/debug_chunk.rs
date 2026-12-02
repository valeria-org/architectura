//! Small complete containers with independently controlled debug records.
use architectura::lua::flua::{self, Code, Endianness, Version};

#[derive(Clone, Debug)]
pub struct Prototype {
    pub words: usize,
    pub first: u32,
    pub last: u32,
    pub frame: u8,
    pub upvalues: u8,
    pub source: Option<&'static [u8]>,
    pub constant: Option<&'static [u8]>,
    pub lines: Vec<u32>,
    pub absolute: Vec<(u32, u32)>,
    pub locals: Vec<(Option<&'static [u8]>, u32, u32)>,
    pub names: Vec<Option<&'static [u8]>>,
    pub children: Vec<Prototype>,
}
impl Default for Prototype {
    fn default() -> Self {
        Self {
            words: 3,
            first: 0,
            last: 0,
            frame: 2,
            upvalues: 1,
            source: Some(b"debug.lua"),
            constant: Some(b"constant"),
            lines: vec![1, 1, 1],
            absolute: vec![],
            locals: vec![(Some(b"x"), 0, 3)],
            names: vec![Some(b"u")],
            children: vec![],
        }
    }
}
fn fixed(n: u64, size: usize, order: Endianness, out: &mut Vec<u8>) {
    if order == Endianness::Little {
        out.extend(&n.to_le_bytes()[..size]);
    } else {
        out.extend(&n.to_be_bytes()[8 - size..]);
    }
}
fn count(n: u32, v: Version, order: Endianness, out: &mut Vec<u8>) {
    if v == Version::Lua54 {
        let mut shift = 28;
        while shift > 0 && (n >> shift) == 0 {
            shift -= 7;
        }
        loop {
            out.push(((n >> shift) & 127) as u8 | if shift == 0 { 128 } else { 0 });
            if shift == 0 {
                break;
            }
            shift -= 7;
        }
    } else {
        fixed(u64::from(n), 4, order, out);
    }
}
fn string(s: Option<&[u8]>, v: Version, order: Endianness, out: &mut Vec<u8>) {
    let n = s.map_or(0, |s| s.len() + 1);
    if v == Version::Lua54 {
        count(n as u32, v, order, out);
    } else if v == Version::Lua53 {
        if n < 255 {
            out.push(n as u8);
        } else {
            out.push(255);
            fixed(n as u64, 8, order, out);
        }
    } else {
        fixed(n as u64, 8, order, out);
    }
    if let Some(s) = s {
        out.extend(s);
        if matches!(v, Version::Lua51 | Version::Lua52) {
            out.push(0);
        }
    }
}
fn prototype(p: &Prototype, v: Version, order: Endianness, out: &mut Vec<u8>) {
    if v != Version::Lua52 {
        string(p.source, v, order, out);
    }
    count(p.first, v, order, out);
    count(p.last, v, order, out);
    if v == Version::Lua51 {
        out.push(p.upvalues);
    }
    out.extend([0, 0, p.frame]);
    count(p.words as u32, v, order, out);
    for pc in 0..p.words {
        let (code, fields) = if pc + 1 == p.words {
            (Code::Return, &[0, 1, 0][..])
        } else {
            (Code::Move, &[0, 0][..])
        };
        let mut raw = flua::decode_word(v, u32::from(code.op_code(v).unwrap().opcode), 0);
        for (i, &field) in fields.iter().enumerate() {
            assert!(raw.set_field(i as u32, field));
        }
        fixed(u64::from(raw.encode().unwrap()), 4, order, out);
    }
    count(u32::from(p.constant.is_some()), v, order, out);
    if let Some(s) = p.constant {
        out.push(4);
        string(Some(s), v, order, out);
    }
    if matches!(v, Version::Lua53 | Version::Lua54) {
        captures(p, v, order, out);
    }
    count(p.children.len() as u32, v, order, out);
    for child in &p.children {
        prototype(child, v, order, out);
    }
    if v == Version::Lua52 {
        captures(p, v, order, out);
        string(p.source, v, order, out);
    }
    count(p.lines.len() as u32, v, order, out);
    for &line in &p.lines {
        if v == Version::Lua54 {
            out.push(line as u8);
        } else {
            fixed(u64::from(line), 4, order, out);
        }
    }
    if v == Version::Lua54 {
        count(p.absolute.len() as u32, v, order, out);
        for &(pc, line) in &p.absolute {
            count(pc, v, order, out);
            count(line, v, order, out);
        }
    }
    count(p.locals.len() as u32, v, order, out);
    for &(name, start, end) in &p.locals {
        string(name, v, order, out);
        count(start, v, order, out);
        count(end, v, order, out);
    }
    count(p.names.len() as u32, v, order, out);
    for &name in &p.names {
        string(name, v, order, out);
    }
}
fn captures(p: &Prototype, v: Version, order: Endianness, out: &mut Vec<u8>) {
    count(u32::from(p.upvalues), v, order, out);
    for _ in 0..p.upvalues {
        out.extend([1, 0]);
        if v == Version::Lua54 {
            out.push(0);
        }
    }
}
pub fn chunk(v: Version, order: Endianness, p: &Prototype) -> Vec<u8> {
    let mut out = vec![
        0x1b,
        b'L',
        b'u',
        b'a',
        match v {
            Version::Lua51 => 0x51,
            Version::Lua52 => 0x52,
            Version::Lua53 => 0x53,
            Version::Lua54 => 0x54,
            _ => unreachable!(),
        },
        0,
    ];
    if matches!(v, Version::Lua51 | Version::Lua52) {
        out.extend([u8::from(order == Endianness::Little), 4, 8, 4, 8, 0]);
        if v == Version::Lua52 {
            out.extend(b"\x19\x93\r\n\x1a\n");
        }
    } else {
        out.extend(b"\x19\x93\r\n\x1a\n");
        if v == Version::Lua53 {
            out.extend([4, 8]);
        }
        out.extend([4, 8, 8]);
        fixed(0x5678, 8, order, &mut out);
        fixed(370.5f64.to_bits(), 8, order, &mut out);
        out.push(p.upvalues);
    }
    prototype(p, v, order, &mut out);
    out
}
