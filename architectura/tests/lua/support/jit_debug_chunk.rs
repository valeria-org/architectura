//! Complete LuaJIT dumps with controlled debug blobs and postorder prototypes.
use architectura::lua::flua::{Code, Endianness, Version};
#[derive(Clone, Debug)]
pub enum Name {
    Internal(u8),
    Text(&'static [u8]),
}
#[derive(Clone, Debug)]
pub struct Prototype {
    pub words: usize,
    pub frame: u8,
    pub upvalues: u8,
    pub first: u32,
    pub span: u32,
    pub debug: Option<Vec<u8>>,
    pub children: Vec<Prototype>,
}
impl Default for Prototype {
    fn default() -> Self {
        Self {
            words: 3,
            frame: 2,
            upvalues: 1,
            first: 1,
            span: 4,
            debug: Some(blob(
                Endianness::Little,
                4,
                &[0, 1, 4],
                &[b"u"],
                &[(Name::Internal(1), 0, 4), (Name::Text(b"x"), 0, 4)],
            )),
            children: vec![],
        }
    }
}
pub fn uleb(mut n: u32, out: &mut Vec<u8>) {
    loop {
        let b = (n & 127) as u8;
        n >>= 7;
        out.push(b | if n != 0 { 128 } else { 0 });
        if n == 0 {
            break;
        }
    }
}
fn fixed(n: u32, width: usize, o: Endianness, out: &mut Vec<u8>) {
    if o == Endianness::Little {
        out.extend(&n.to_le_bytes()[..width]);
    } else {
        out.extend(&n.to_be_bytes()[4 - width..]);
    }
}
pub fn blob(
    o: Endianness,
    span: u32,
    lines: &[u32],
    names: &[&[u8]],
    locals: &[(Name, u32, u32)],
) -> Vec<u8> {
    let width = if span < 256 {
        1
    } else if span < 65536 {
        2
    } else {
        4
    };
    let mut out = vec![];
    for &line in lines {
        fixed(line, width, o, &mut out);
    }
    for &name in names {
        out.extend(name);
        out.push(0);
    }
    for (name, start, len) in locals {
        match name {
            Name::Internal(id) => out.push(*id),
            Name::Text(s) => {
                out.extend(*s);
                out.push(0);
            }
        }
        uleb(*start, &mut out);
        uleb(*len, &mut out);
    }
    out.push(0);
    out
}
fn prototype(p: &Prototype, v: Version, o: Endianness, strip: bool, out: &mut Vec<u8>) {
    for child in &p.children {
        prototype(child, v, o, strip, out);
    }
    let mut bytes = vec![u8::from(!p.children.is_empty()), 0, p.frame, p.upvalues];
    uleb(1 + p.children.len() as u32, &mut bytes);
    uleb(0, &mut bytes);
    uleb(p.words as u32, &mut bytes);
    if !strip {
        uleb(p.debug.as_ref().map_or(0, |b| b.len()) as u32, &mut bytes);
        if p.debug.as_ref().is_some_and(|b| !b.is_empty()) {
            uleb(p.first, &mut bytes);
            uleb(p.span, &mut bytes);
        }
    }
    for pc in 0..p.words {
        let word = if pc + 1 == p.words {
            u32::from(Code::LjRet0.op_code(v).unwrap().opcode) | 1 << 16
        } else {
            u32::from(Code::LjMov.op_code(v).unwrap().opcode)
        };
        fixed(word, 4, o, &mut bytes);
    }
    for _ in 0..p.upvalues {
        fixed(0x8000, 2, o, &mut bytes);
    }
    // KGC table: array [nil,true], hash {k=false}; then child KGC entries.
    bytes.extend([1, 2, 1, 0, 2, 6, b'k', 1]);
    bytes.resize(bytes.len() + p.children.len(), 0);
    if !strip && let Some(debug) = &p.debug {
        bytes.extend(debug);
    }
    uleb(bytes.len() as u32, out);
    out.extend(bytes);
}
pub fn chunk(v: Version, o: Endianness, fr2: bool, strip: bool, p: &Prototype) -> Vec<u8> {
    let mut out = vec![
        0x1b,
        b'L',
        b'J',
        2,
        u8::from(o == Endianness::Big)
            | if fr2 { 8 } else { 0 }
            | if strip { 2 } else { 0 }
            | if v == Version::LuaJit21BitOps { 16 } else { 0 },
    ];
    if !strip {
        uleb(5, &mut out);
        out.extend(b"debug");
    }
    prototype(p, v, o, strip, &mut out);
    out.push(0);
    out
}
