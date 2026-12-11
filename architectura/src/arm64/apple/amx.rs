//! Explicit M1–M4 value model derived from corsix/amx hardware research.
//! The M5 profile adds GENLUT index-generation behavior observed on an M5 Pro.
//! Ported from <https://github.com/corsix/amx>, Copyright (c) 2022 Peter Cawley.
//! The upstream MIT notice is retained in LICENSE-MIT-amx beside this module.
//! All storage is bytes; numerical kernels use integer-only IEEE helpers.
//! Memory permission, translation and exception delivery remain guest services.
use super::Generation;
use crate::arm64::fp_values::{vendor_alu, vendor_compare, vendor_convert};
type Row = [u8; 64];
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct State {
    pub enabled: bool,
    pub x: [Row; 8],
    pub y: [Row; 8],
    pub z: [Row; 64],
}
impl Default for State {
    fn default() -> Self {
        Self {
            enabled: false,
            x: [[0; 64]; 8],
            y: [[0; 64]; 8],
            z: [[0; 64]; 64],
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error<E> {
    Disabled,
    AlreadyEnabled,
    InvalidOpcode,
    Alignment,
    Memory(E),
}
pub trait Memory {
    type Error;
    fn read(&mut self, address: u64) -> Result<Row, Self::Error>;
    fn write(&mut self, address: u64, value: &Row) -> Result<(), Self::Error>;
}
fn version(g: Generation) -> u8 {
    match g {
        Generation::M1 => 1,
        Generation::M2 => 2,
        Generation::M3 => 3,
        Generation::M4 => 4,
        Generation::M5 => 5,
    }
}
fn bit(v: u64, n: u32) -> bool {
    v & (1 << n) != 0
}
fn select(a: usize, b: usize, mask: usize) -> usize {
    a & !mask | b & mask
}
fn read(row: &Row, offset: usize, bytes: usize) -> u64 {
    let mut out = 0;
    for n in 0..bytes {
        out |= u64::from(row[offset + n]) << (8 * n);
    }
    out
}
fn signed(row: &Row, offset: usize, bytes: usize, sign: bool) -> i64 {
    let value = read(row, offset, bytes);
    if sign {
        ((value << (64 - bytes * 8)) as i64) >> (64 - bytes * 8)
    } else {
        value as i64
    }
}
fn write(row: &mut Row, offset: usize, bytes: usize, value: u64) {
    for n in 0..bytes {
        row[offset + n] = (value >> (8 * n)) as u8;
    }
}
fn window(rows: &[Row; 8], offset: usize) -> Row {
    let mut out = [0; 64];
    for (i, byte) in out.iter_mut().enumerate() {
        let n = (offset + i) & 511;
        *byte = rows[n / 64][n % 64];
    }
    out
}
fn store_window(rows: &mut [Row; 8], offset: usize, data: Row, mask: u64) {
    for (i, byte) in data.into_iter().enumerate() {
        if mask >> i & 1 != 0 {
            let n = (offset + i) & 511;
            rows[n / 64][n % 64] = byte;
        }
    }
}
fn writemask(mut value: u64, group: usize, bits: u8) -> u64 {
    let mode = if bits >= 9 {
        value >> 6 & 7
    } else {
        value >> 5 & 3
    };
    if mode != 0 {
        value *= group as u64;
    }
    value &= 63;
    match mode {
        0 => {
            if value == 1 || value == 2 {
                let mut out = 0;
                for i in 0..64 {
                    if i / group % 2 == usize::from(value == 1) {
                        out |= 1 << i;
                    }
                }
                out
            } else if value < if bits >= 9 { 6 } else { 3 } {
                u64::MAX
            } else {
                0
            }
        }
        1 => ((1u64 << group) - 1) << value,
        2 | 3 if value == 0 => u64::MAX,
        2 | 4 => (1u64 << value) - 1,
        3 | 5 => {
            if value == 0 {
                0
            } else {
                u64::MAX << (64 - value)
            }
        }
        _ => 0,
    }
}
fn shuffle(data: &mut Row, mode: usize, bytes: usize) {
    if mode == 0 {
        return;
    }
    let old = *data;
    let mut src = 0;
    for dst in (0..64).step_by(bytes) {
        data[dst..dst + bytes].copy_from_slice(&old[src..src + bytes]);
        src += 64 >> mode;
        if src & 64 != 0 {
            src += bytes;
        }
        src &= 63;
    }
}
fn indexed(data: &mut Row, table: &Row, ibits: usize, ebits: usize) {
    let old = *data;
    let bytes = ebits / 8;
    for i in 0..64 / bytes {
        let offset = i * ibits;
        let mut index = 0;
        for b in 0..ibits {
            index |= usize::from(old[(offset + b) / 8] >> ((offset + b) % 8) & 1) << b;
        }
        let source = (index * bytes) & 63;
        data[i * bytes..(i + 1) * bytes].copy_from_slice(&table[source..source + bytes]);
    }
}
fn integer_alu(x: i64, y: i64, z: i64, mode: u8, shift: u32) -> i64 {
    if mode == 9 {
        return z.wrapping_add(((!(x ^ y) as u64) << shift).count_ones() as i64);
    }
    let mut value = match mode {
        2 | 3 => x.wrapping_add(y),
        11 => x,
        12 => y,
        _ => x.wrapping_mul(y),
    };
    if mode == 5 || mode == 6 {
        value = value.wrapping_add(1i64 << (shift - 1));
    }
    value >>= shift;
    if matches!(mode, 1 | 3 | 6) {
        value = value.wrapping_neg();
    }
    if mode != 10 {
        value = value.wrapping_add(z);
    }
    if mode == 5 || mode == 6 {
        value = value.clamp(-32768, 32767);
    }
    value
}
fn shift_saturate(mut value: i64, bits: usize, v: u64) -> i64 {
    let shift = (v >> 58 & 31) as u32;
    if shift != 0 && bit(v, 29) {
        value = value.wrapping_add(1i64 << (shift - 1));
    }
    value >>= shift;
    if bit(v, 30) {
        let high = 1i64 << (bits - usize::from(bit(v, 26)));
        if bit(v, 63) {
            value = value.clamp(if bit(v, 26) { -high } else { 0 }, high - 1);
        } else if value as u64 >= high as u64 {
            value = high - 1;
        }
    }
    value
}
impl State {
    fn integer(&mut self, g: Generation, matrix: bool, mut v: u64) {
        if if matrix {
            v >> 55 & 3 != 0 || bit(v, 54) && !bit(v, 53)
        } else {
            v >> 54 & 7 != 0
        } {
            return;
        }
        let mut zstep = 64usize;
        let mut xstep = 64usize;
        let mut ystep = 64usize;
        let mut xbroadcast = false;
        let mut zrow = (v >> 20) as usize;
        if !matrix && version(g) >= 2 && bit(v, 31) {
            let bmode = v >> 32 & 7;
            v &= !(511u64 << 32);
            match bmode {
                1 => v |= 3 << 32,
                2 => xstep = 0,
                3 => ystep = 0,
                4 => v |= 4 << 32,
                5 => v |= 5 << 32,
                6 => {
                    xstep = 0;
                    xbroadcast = true;
                }
                7 => {
                    ystep = 0;
                    v |= 1 << 38;
                }
                _ => {}
            }
            zstep = if zrow & 32 != 0 { 16 } else { 32 };
        }
        zrow &= if matrix { 3 } else { zstep - 1 };
        let mode = if bit(v, 53) {
            if matrix && bit(v, 54) {
                8
            } else {
                0
            }
        } else {
            (v >> 47 & 63) as u8
        };
        let width = v >> 42 & 15;
        let mut shift = (v >> 58 & 31) as u32;
        let (xb, yb, zb, sat) = if mode == 4 {
            let (zb, sat) = match width {
                3 => (4, 16),
                4 => (4, 32),
                9 if !matrix => (1, 8),
                10 => (4, 8),
                11 => (2, 8),
                _ => (2, 16),
            };
            (0, 0, zb, sat)
        } else if mode == 5 || mode == 6 {
            shift = 15;
            (2, 2, 2, 16)
        } else if matrix && mode == 8 {
            match width {
                10 => (1, 1, 4, 0),
                12 if version(g) >= 3 => (1, 2, 4, 0),
                _ => (1, 1, 2, 0),
            }
        } else if matrix && mode == 9 {
            let bytes = match width {
                3 => 2,
                4 => 4,
                _ => 2,
            };
            shift = (64 - bytes * 8) as u32;
            (
                bytes,
                bytes,
                if width == 3 || width == 4 { 4 } else { 2 },
                0,
            )
        } else {
            match width {
                3 => (2, 2, 4, 0),
                10 if !matrix => (1, 1, 4, 0),
                11 if !matrix => (1, 1, 2, 0),
                12 if !matrix => (1, 2, 4, 0),
                13 if !matrix => (2, 1, 4, 0),
                _ => (2, 2, 2, 0),
            }
        };
        let zero = v >> 32 & 511 == 3;
        let broadcast = !matrix && v >> 38 & 7 == 1;
        if mode == 4 {
            let mask = if broadcast {
                u64::MAX
            } else {
                writemask(v >> 32, zb, 9)
            };
            if matrix {
                for j in (0..64).step_by(zb) {
                    for i in (0..64).step_by(zb) {
                        if mask >> if bit(v, 25) { j } else { i } & 1 == 0 {
                            continue;
                        }
                        let row = select(j, zrow, zb - 1);
                        let value = shift_saturate(signed(&self.z[row], i, zb, bit(v, 63)), sat, v);
                        write(&mut self.z[row], i, zb, if zero { 0 } else { value as u64 });
                    }
                }
            } else {
                for row in (zrow..64).step_by(zstep) {
                    for i in (0..64).step_by(zb) {
                        if mask >> i & 1 == 0 {
                            continue;
                        }
                        let value = shift_saturate(signed(&self.z[row], i, zb, bit(v, 63)), sat, v);
                        write(&mut self.z[row], i, zb, if zero { 0 } else { value as u64 });
                    }
                }
            }
            return;
        }
        if matrix && (mode == 7 || mode >= 10)
            || !matrix && mode >= 7 && !(version(g) >= 2 && matches!(mode, 10..=12))
        {
            return;
        }
        let ibits = if bit(v, 48) { 4 } else { 2 };
        let mut xo = (v >> 10) as usize;
        let mut yo = v as usize;
        if !matrix && bit(v, 53) {
            if bit(v, 47) {
                ystep = ystep * ibits / (yb * 8);
            } else {
                xstep = xstep * ibits / (xb * 8);
            }
        }
        if !matrix && version(g) >= 4 && zstep < 64 {
            xo &= if bit(v, 53) && !bit(v, 47) {
                (!63usize) | 0usize.wrapping_sub(512 * ibits / (xb * zstep))
            } else if xbroadcast {
                0usize.wrapping_sub(xb)
            } else {
                !63
            };
            yo &= if bit(v, 53) && bit(v, 47) {
                (!63usize) | 0usize.wrapping_sub(512 * ibits / (yb * zstep))
            } else if broadcast {
                0usize.wrapping_sub(yb)
            } else {
                !63
            };
        }
        let run = |this: &mut Self, row: usize, xoff: usize, yoff: usize| {
            let mut x = window(&this.x, xoff & 511);
            let mut y = window(&this.y, yoff & 511);
            if bit(v, 53) {
                let table = (v >> 49) as usize & 7;
                if bit(v, 47) {
                    indexed(&mut y, &this.y[table], ibits, yb * 8);
                } else {
                    indexed(&mut x, &this.x[table], ibits, xb * 8);
                }
            }
            shuffle(&mut x, (v >> 29) as usize & 3, xb);
            shuffle(&mut y, (v >> 27) as usize & 3, yb);
            let mut xm = if matrix && bit(v, 25) || broadcast {
                u64::MAX
            } else {
                writemask(v >> 32, xb, 9)
            };
            let mut ym = if matrix && !bit(v, 25) || broadcast {
                u64::MAX
            } else {
                writemask(v >> 32, yb, 9)
            };
            if v >> 38 & 7 == 0 {
                let value = v >> 32 & 63;
                if matrix && (value == 4 || value == 5) {
                    if bit(v, 25) {
                        y = [0; 64];
                    } else {
                        x = [0; 64];
                    }
                } else if !matrix && !broadcast {
                    if value == 4 {
                        x = [0; 64];
                    } else if value == 5 {
                        y = [0; 64];
                    }
                }
            }
            if broadcast {
                xm = u64::MAX;
                ym = u64::MAX;
            }
            let step = if matrix { xb } else { xb.min(yb) };
            let zmask = zb / step - 1;
            for j in
                (0..if matrix { 64 } else { 1 }).step_by(if matrix && xb == 1 { zb } else { step })
            {
                if matrix && ym >> j & 1 == 0 {
                    continue;
                }
                for i in (0..64).step_by(step) {
                    let xi = if xbroadcast { 0 } else { i & !(xb - 1) };
                    let yj = if matrix {
                        j
                    } else if broadcast {
                        ((v >> 32) as usize * yb) & 63
                    } else {
                        i & !(yb - 1)
                    };
                    if xm >> xi & 1 == 0 || ym >> yj & 1 == 0 {
                        continue;
                    }
                    let zr = if matrix {
                        select(select(j, row, xb - 1), i / xb, zmask)
                    } else {
                        select(row, i / step, zmask)
                    };
                    let col = i & !(zb - 1);
                    let value = integer_alu(
                        signed(&x, xi, xb, bit(v, 63)),
                        signed(&y, yj, yb, bit(v, 26)),
                        signed(&this.z[zr], col, zb, true),
                        mode,
                        shift,
                    );
                    write(
                        &mut this.z[zr],
                        col,
                        zb,
                        if zero { 0 } else { value as u64 },
                    );
                }
            }
        };
        if matrix {
            run(self, zrow, xo, yo);
        } else {
            for row in (zrow..64).step_by(zstep) {
                run(self, row, xo, yo);
                xo = xo.wrapping_add(xstep);
                yo = yo.wrapping_add(ystep);
            }
        }
    }
    fn floating(&mut self, g: Generation, matrix: bool, mut v: u64) {
        if v >> 54 & 7 != 0 {
            return;
        }
        v &= !(1 << 37);
        if matrix {
            v &= !(1 << 63);
        }
        let mode = if bit(v, 53) { 0 } else { (v >> 47 & 63) as u8 };
        if if matrix {
            !matches!(mode, 0 | 1 | 4)
        } else {
            !(matches!(mode, 0 | 1 | 4 | 5 | 7) || version(g) >= 2 && matches!(mode, 10..=12))
        } {
            return;
        }
        let (xybits, zbits, bf) = match v >> 42 & 15 {
            0 if version(g) >= 2 => (16, 16, true),
            1 if version(g) >= 2 => (16, 32, true),
            3 => (16, 32, false),
            4 => (32, 32, false),
            7 => (64, 64, false),
            _ => (16, 16, false),
        };
        let bytes = xybits / 8;
        let zb = zbits / 8;
        let ibits = if bit(v, 48) { 4 } else { 2 };
        let mut row = (v >> 20) as usize;
        let mut step = 64usize;
        let mut xs = 64usize;
        let mut ys = 64usize;
        let mut xbroadcast = false;
        let mut xo = (v >> 10) as usize;
        let mut yo = v as usize;
        if !matrix && version(g) >= 2 && bit(v, 31) {
            let bmode = v >> 32 & 7;
            v &= !(511u64 << 32);
            match bmode {
                1 => v |= 3 << 32,
                2 => xs = 0,
                3 => ys = 0,
                4 => v |= 4 << 32,
                5 => v |= 5 << 32,
                6 => {
                    xs = 0;
                    xbroadcast = true;
                }
                7 => {
                    ys = 0;
                    v |= 1 << 38;
                }
                _ => {}
            }
            step = if row & 32 != 0 { 16 } else { 32 };
            if version(g) >= 4 {
                xo &= if bit(v, 53) && !bit(v, 47) {
                    (!63usize) | 0usize.wrapping_sub(512 * ibits / (bytes * step))
                } else if bmode == 6 {
                    0usize.wrapping_sub(bytes)
                } else {
                    !63
                };
                yo &= if bit(v, 53) && bit(v, 47) {
                    (!63usize) | 0usize.wrapping_sub(512 * ibits / (bytes * step))
                } else if bmode == 7 {
                    0usize.wrapping_sub(bytes)
                } else {
                    !63
                };
            }
        }
        if !matrix && bit(v, 53) {
            if bit(v, 47) {
                ys = ys * ibits / xybits;
            } else {
                xs = xs * ibits / xybits;
            }
        }
        row &= if matrix { 7 } else { step - 1 };
        let broadcast = !matrix && v >> 38 & 7 == 1;
        let run = |this: &mut Self, row: usize, xoff: usize, yoff: usize| {
            let mut x = window(&this.x, xoff & 511);
            let mut y = window(&this.y, yoff & 511);
            if bit(v, 53) {
                let table = (v >> 49) as usize & 7;
                if bit(v, 47) {
                    indexed(&mut y, &this.y[table], ibits, xybits);
                } else {
                    indexed(&mut x, &this.x[table], ibits, xybits);
                }
            }
            shuffle(&mut x, (v >> 29) as usize & 3, bytes);
            shuffle(&mut y, (v >> 27) as usize & 3, bytes);
            let xm = if broadcast {
                u64::MAX
            } else {
                writemask(v >> 32, bytes, 9)
            };
            let ym = if matrix {
                writemask(((v >> 23 & 7) << 6) | (v >> 58), bytes, 9)
            } else {
                u64::MAX
            };
            let mut zero = false;
            if v >> 38 & 7 == 0 {
                match v >> 32 & 63 {
                    3 => zero = true,
                    4 => x = [0; 64],
                    5 => {
                        if matrix {
                            x = [0; 64];
                        } else {
                            y = [0; 64];
                        }
                    }
                    _ => {}
                }
            }
            if matrix && v >> 23 & 7 == 0 {
                match v >> 58 & 63 {
                    3 => zero = true,
                    4 | 5 => y = [0; 64],
                    _ => {}
                }
            }
            for j in 0..if matrix { 64 / bytes } else { 1 } {
                if matrix && ym >> (j * bytes) & 1 == 0 {
                    continue;
                }
                for i in 0..64 / bytes {
                    if xm >> (i * bytes) & 1 == 0 {
                        continue;
                    }
                    let yi = if matrix {
                        j
                    } else if broadcast {
                        (v >> 32) as usize & (64 / bytes - 1)
                    } else {
                        i
                    };
                    let mut xv = read(&x, if xbroadcast { 0 } else { i * bytes }, bytes);
                    let mut yv = read(&y, yi * bytes, bytes);
                    if xybits != zbits {
                        xv = vendor_convert(xv, xybits as u16, zbits as u16, bf, false);
                        yv = vendor_convert(yv, xybits as u16, zbits as u16, bf, false);
                    }
                    let zr = if matrix {
                        if xybits != zbits {
                            j * 2 + (i & 1)
                        } else {
                            j * bytes + (row & (bytes - 1))
                        }
                    } else if xybits != zbits {
                        select(row, i, 1)
                    } else {
                        row
                    };
                    let col = if xybits != zbits {
                        i / 2 * 4
                    } else {
                        i * bytes
                    };
                    let z = read(&this.z[zr], col, zb);
                    let value = if zero {
                        0
                    } else {
                        vendor_alu(mode, zbits as u16, bf && zbits == 16, xv, yv, z)
                    };
                    write(&mut this.z[zr], col, zb, value);
                }
            }
        };
        if matrix {
            run(self, row, xo, yo);
        } else {
            for r in (row..64).step_by(step) {
                run(self, r, xo, yo);
                xo = xo.wrapping_add(xs);
                yo = yo.wrapping_add(ys);
            }
        }
    }
    fn extract(&mut self, g: Generation, vertical: bool, mut v: u64) {
        let hv = bit(v, 26);
        let mut coordinate = (v >> 20) as usize;
        if !hv && bit(v, 27) {
            if vertical {
                self.y[(v >> 6) as usize & 7] = self.x[coordinate & 7];
            } else {
                self.x[(v >> 16) as usize & 7] = self.y[coordinate & 7];
            }
            return;
        }
        let mut offset = if !vertical && !hv {
            (v >> 10) as usize
        } else {
            v as usize
        };
        let mut step = 64;
        let mut stride = 0;
        let (mut xybytes, zbytes) = if hv {
            match ((v >> 63) << 4) | (v >> 11 & 15) {
                0 => (1, 1),
                8 | 24 => (4, 4),
                9 => {
                    stride = 1;
                    (2, 4)
                }
                10 => {
                    stride = 2;
                    (2, 4)
                }
                11 => {
                    stride = 1;
                    (1, 4)
                }
                13 => {
                    stride = 1;
                    (1, 2)
                }
                17 => (8, 8),
                // The hardware-tested EXTRH/EXTRV selectors 25 and 26 take the
                // 16-bit copy path on M1.
                // https://github.com/corsix/amx/blob/483714bb051da088d08a66724b22dd08a5db3c99/extr.c#L60-L70
                25 | 26 if version(g) >= 2 => {
                    stride = if v >> 11 & 15 == 10 { 2 } else { 1 };
                    (2, 4)
                }
                _ => (2, 2),
            }
        } else {
            let bytes = 8 >> (v >> 28 & 3);
            (bytes as usize, bytes as usize)
        };
        let mut mask = u64::MAX;
        if hv {
            if version(g) >= 2 && bit(v, 31) {
                v &= !(511u64 << 32);
                step = if coordinate & 32 != 0 { 16 } else { 32 };
                if version(g) >= 4 {
                    offset &= !63;
                }
            }
            mask &= writemask(v >> 32, xybytes, 9);
        } else {
            if xybytes == 1 {
                xybytes = 2;
                mask &= 0x5555555555555555;
            }
            mask &= writemask(v >> if vertical { 32 } else { 41 }, xybytes, 7);
        }
        let zbytes = if !hv { xybytes } else { zbytes };
        coordinate &= step - 1;
        while coordinate < 64 {
            let mut buffer = [0; 64];
            for i in (0..64).step_by(xybytes) {
                let extra = (i & (zbytes - 1)) / xybytes * stride;
                let row = if vertical {
                    select(i, coordinate + extra, zbytes - 1)
                } else {
                    select(coordinate, coordinate + extra, zbytes - 1)
                };
                let col = if vertical {
                    coordinate & !(zbytes - 1)
                } else {
                    i & !(zbytes - 1)
                };
                let mut value = signed(&self.z[row], col, zbytes, bit(v, 57));
                if stride != 0 {
                    let shift = (v >> 58 & 31) as u32;
                    if bit(v, 63) {
                        value =
                            vendor_convert(value as u32 as u64, 32, 16, false, shift >= 16) as i64;
                    } else {
                        if shift != 0 && bit(v, 54) {
                            value = value.wrapping_add(1i64 << (shift - 1));
                        }
                        value >>= shift;
                        if bit(v, 55) {
                            let width = xybytes * 8 - usize::from(bit(v, 56));
                            let high = 1i64 << width;
                            if bit(v, 57) {
                                value = value.clamp(if bit(v, 56) { -high } else { 0 }, high - 1);
                            } else if value as u64 >= high as u64 {
                                value = high - 1;
                            }
                        }
                    }
                }
                write(&mut buffer, i, xybytes, value as u64);
            }
            if (hv || vertical) && v >> 32 & 511 == 3 {
                buffer = [0; 64];
            }
            let to_y = if hv { bit(v, 10) } else { vertical };
            store_window(
                if to_y { &mut self.y } else { &mut self.x },
                offset,
                buffer,
                mask,
            );
            offset = offset.wrapping_add(64);
            coordinate += step;
        }
    }
    fn lookup(&mut self, g: Generation, v: u64) {
        let mode = (v >> 53 & 15) as usize;
        // On M5 Pro, all seven generation selectors preserve the complete X/Y/Z
        // register file. The nine indexed lookup selectors still write results.
        if g == Generation::M5 && mode <= 6 {
            return;
        }
        let (ibits, ebits) = match mode {
            0 | 3 | 5 => (4, 32),
            1 | 4 | 6 => (5, 16),
            2 => (4, 64),
            7 => (2, 32),
            8 => (2, 16),
            9 => (2, 8),
            10 => (4, 64),
            11 => (4, 32),
            12 => (4, 16),
            13 => (4, 8),
            14 => (5, 16),
            _ => (5, 8),
        };
        let table = if bit(v, 59) {
            self.y[(v >> 60) as usize & 7]
        } else {
            self.x[(v >> 60) as usize & 7]
        };
        let mut data = window(if bit(v, 10) { &self.y } else { &self.x }, v as usize & 511);
        if mode <= 6 {
            let input = data;
            data = [0; 64];
            let bytes = ebits / 8;
            for i in 0..64 / bytes {
                let mut index = 0;
                while index < 64 / bytes {
                    let bigger = match mode {
                        0..=2 => {
                            vendor_compare(
                                read(&table, index * bytes, bytes),
                                read(&input, i * bytes, bytes),
                                ebits as u16,
                                mode == 1 && version(g) >= 2 && bit(v, 30),
                            ) == Some(core::cmp::Ordering::Greater)
                        }
                        3 | 4 => {
                            signed(&table, index * bytes, bytes, true)
                                > signed(&input, i * bytes, bytes, true)
                        }
                        _ => read(&table, index * bytes, bytes) > read(&input, i * bytes, bytes),
                    };
                    if bigger {
                        break;
                    }
                    index += 1;
                }
                let index = index.wrapping_sub(1) & if ebits == 64 { 7 } else { (1 << ibits) - 1 };
                for b in 0..ibits {
                    let p = i * ibits + b;
                    data[p / 8] |= ((index >> b & 1) as u8) << (p % 8);
                }
            }
        } else {
            indexed(&mut data, &table, ibits, ebits);
        }
        let dest = (v >> 20) as usize;
        if mode >= 7 && bit(v, 26) {
            self.z[dest & 63] = data;
        } else if bit(v, 25) {
            self.y[dest & 7] = data;
        } else {
            self.x[dest & 7] = data;
        }
    }
    pub fn execute<M: Memory>(
        &mut self,
        g: Generation,
        opcode: u8,
        operand: u64,
        memory: &mut M,
    ) -> Result<(), Error<M::Error>> {
        if opcode > 22 {
            return Err(Error::InvalidOpcode);
        }
        if opcode == 17 {
            if operand == 0 {
                if self.enabled {
                    return Err(Error::AlreadyEnabled);
                }
                *self = Self::default();
                self.enabled = true;
            } else if operand == 1 {
                self.enabled = false;
            } else {
                return Err(Error::InvalidOpcode);
            }
            return Ok(());
        }
        if !self.enabled {
            return Err(Error::Disabled);
        }
        match opcode {
            0..=7 => self.memory(g, opcode, operand, memory)?,
            8 | 9 => self.extract(g, opcode == 9, operand),
            10..=16 => self.multiply(opcode, operand),
            18 | 20 => self.integer(g, opcode == 20, operand),
            19 | 21 => self.floating(g, opcode == 21, operand),
            22 => self.lookup(g, operand),
            _ => return Err(Error::InvalidOpcode),
        }
        Ok(())
    }
    fn memory<M: Memory>(
        &mut self,
        g: Generation,
        op: u8,
        v: u64,
        memory: &mut M,
    ) -> Result<(), Error<M::Error>> {
        let address = v & 0x00ff_ffff_ffff_ffff;
        let row = (v >> 56) as usize & if op < 4 { 7 } else { 63 };
        let load = op == 0 || op == 1 || op == 4 || op == 6;
        if op >= 6 {
            let half = (row & 1) * 8;
            if load {
                let data = memory.read(address).map_err(Error::Memory)?;
                for i in 0..16 {
                    write(
                        &mut self.z[select(row, i, 1)],
                        (half + i / 2) * 4,
                        4,
                        read(&data, i * 4, 4),
                    );
                }
            } else {
                let mut data = [0; 64];
                for i in 0..16 {
                    write(
                        &mut data,
                        i * 4,
                        4,
                        read(&self.z[select(row, i, 1)], (half + i / 2) * 4, 4),
                    );
                }
                memory.write(address, &data).map_err(Error::Memory)?;
            }
            return Ok(());
        }
        let count = if bit(v, 62) {
            if load && op < 2 && version(g) >= 2 && bit(v, 60) {
                4
            } else {
                2
            }
        } else {
            1
        };
        if count > 1 && address & 127 != 0 {
            return Err(Error::Alignment);
        }
        let step = if load && op < 2 && version(g) >= 3 && bit(v, 61) {
            if bit(v, 60) {
                2
            } else {
                4
            }
        } else {
            1
        };
        for i in 0..count {
            let n = (row + i * step) & if op < 4 { 7 } else { 63 };
            let rows: &mut [Row] = match op {
                0 | 2 => &mut self.x,
                1 | 3 => &mut self.y,
                _ => &mut self.z,
            };
            let address = address.wrapping_add((i * 64) as u64);
            if load {
                rows[n] = memory.read(address).map_err(Error::Memory)?;
            } else {
                memory.write(address, &rows[n]).map_err(Error::Memory)?;
            }
        }
        Ok(())
    }
    fn multiply(&mut self, opcode: u8, v: u64) {
        let bits = match opcode {
            10 | 11 => 64,
            12 | 13 => 32,
            _ => 16,
        };
        let bytes = bits / 8;
        let row = (v >> 20) as usize & 63;
        let x = window(&self.x, (v >> 10) as usize & 511);
        let y = window(&self.y, v as usize & 511);
        let xm = writemask(v >> 41, bytes, 7);
        let ym = writemask(v >> 32, bytes, 7);
        for i in 0..64 / bytes {
            if xm >> (i * bytes) & 1 == 0 {
                continue;
            }
            for j in 0..if bit(v, 63) { 1 } else { 64 / bytes } {
                let j = if bit(v, 63) { i } else { j };
                if !bit(v, 63) && ym >> (j * bytes) & 1 == 0 {
                    continue;
                }
                let wide = bits == 16 && bit(v, 62) && !bit(v, 63);
                let zb = if wide { 4 } else { bytes };
                let zr = if bit(v, 63) {
                    row
                } else if wide {
                    j * 2 + (i & 1)
                } else {
                    j * bytes + (row & (bytes - 1))
                };
                let offset = if wide { (i / 2) * 4 } else { i * bytes };
                let z = read(&self.z[zr], offset, zb);
                let value = if opcode == 14 {
                    let xi = signed(&x, i * 2, if bit(v, 61) { 1 } else { 2 }, true);
                    let yj = signed(&y, j * 2, if bit(v, 60) { 1 } else { 2 }, true);
                    let p = match v >> 28 & 3 {
                        0 => xi * yj,
                        1 => xi,
                        2 => yj,
                        _ => 0,
                    } >> (v >> 55 & 31);
                    p.wrapping_add(if bit(v, 27) {
                        0
                    } else {
                        signed(&self.z[zr], offset, zb, true)
                    }) as u64
                } else {
                    let mut xv = read(&x, i * bytes, bytes);
                    let mut yv = read(&y, j * bytes, bytes);
                    let subtract = matches!(opcode, 11 | 13 | 16);
                    let widen = |raw: u64| {
                        let value = vendor_convert(raw & 0xffff, 16, 32, false, false);
                        // Mixed FMS inputs negate a widened NaN before the ALU.
                        // https://github.com/corsix/amx/blob/483714bb051da088d08a66724b22dd08a5db3c99/fms.c#L46-L54
                        if subtract && value & 0x7fff_ffff > 0x7f80_0000 {
                            value ^ 0x8000_0000
                        } else {
                            value
                        }
                    };
                    if wide || bits == 32 && bit(v, 61) {
                        xv = widen(xv);
                    }
                    if wide || bits == 32 && bit(v, 60) {
                        yv = widen(yv);
                    }
                    let width = (zb * 8) as u16;
                    let sign = 1u64 << (width - 1);
                    match v >> 27 & 7 {
                        0 => vendor_alu(u8::from(subtract), width, false, xv, yv, z),
                        1 => {
                            if subtract {
                                vendor_alu(1, width, false, xv, yv, sign)
                            } else {
                                vendor_alu(10, width, false, xv, yv, 0)
                            }
                        }
                        2 => {
                            vendor_alu(11, width, false, xv ^ if subtract { sign } else { 0 }, 0, z)
                        }
                        3 => xv ^ if subtract { sign } else { 0 },
                        4 => {
                            vendor_alu(12, width, false, 0, yv ^ if subtract { sign } else { 0 }, z)
                        }
                        5 => yv ^ if subtract { sign } else { 0 },
                        6 => z,
                        _ => {
                            if subtract {
                                sign
                            } else {
                                0
                            }
                        }
                    }
                };
                write(&mut self.z[zr], offset, zb, value);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    struct NoMemory;
    impl Memory for NoMemory {
        type Error = ();
        fn read(&mut self, _: u64) -> Result<Row, ()> {
            panic!("AMX register fixture must not read memory")
        }
        fn write(&mut self, _: u64, _: &Row) -> Result<(), ()> {
            panic!("AMX register fixture must not write memory")
        }
    }
    #[test]
    fn m5_genlut_preserves_index_generation_destinations_and_performs_lookups() {
        let word = 0x0020_12c0;
        let Some(super::super::Operation::Amx(op)) = super::super::Operation::decode(word) else {
            panic!("GENLUT must decode");
        };
        let base = (1_u64 << 59) | (3 << 60) | (2 << 20); // X0 source, Y3 table, X2 output
        let mut initial = State {
            enabled: true,
            ..State::default()
        };
        initial.x[2] = [0x5a; 64];
        for mode in 0..=6 {
            for generation in [Generation::M4, Generation::M5] {
                let mut actual = initial.clone();
                actual
                    .execute(generation, op, base | (mode << 53), &mut NoMemory)
                    .unwrap();
                let mut expected = initial.clone();
                if generation == Generation::M4 {
                    // All table entries equal the key. The generated index is the maximum.
                    let (length, byte) = match mode {
                        1 | 4 | 6 => (20, 0xff),
                        2 => (4, 0x77),
                        _ => (8, 0xff),
                    };
                    expected.x[2] = [0; 64];
                    expected.x[2][..length].fill(byte);
                }
                assert_eq!(actual, expected, "{generation:?} mode {mode}");
            }
        }
        initial.y[3] = [0x86; 64];
        let mut expected = initial.clone();
        expected.x[2] = initial.y[3];
        initial
            .execute(Generation::M5, op, base | (11 << 53), &mut NoMemory)
            .unwrap();
        assert_eq!(initial, expected);
    }

    #[test]
    fn extract_mixed_float_mode_copies_halfwords_on_m1() {
        for generation in [Generation::M1, Generation::M2] {
            for opcode in [8, 9] {
                for bfloat in [false, true] {
                    let mut state = State {
                        enabled: true,
                        ..State::default()
                    };
                    for row in &mut state.z {
                        for lane in row.as_chunks_mut::<4>().0 {
                            *lane = 0x3f80_0001u32.to_le_bytes();
                        }
                    }
                    let to_y = opcode == 9;
                    let operand = (1 << 63)
                        | (u64::from(bfloat) << 62)
                        | (1 << 26)
                        | (9 << 11)
                        | (u64::from(to_y) << 10);
                    state
                        .execute(generation, opcode, operand, &mut NoMemory)
                        .unwrap();
                    let actual = if to_y { &state.y[0] } else { &state.x[0] };
                    for (index, lane) in actual.as_chunks::<2>().0.iter().enumerate() {
                        let expected: u16 = match generation {
                            Generation::M1 if !to_y && index % 2 == 1 => 0x3f80,
                            Generation::M1 => 0x0001,
                            _ if bfloat => 0x3f80,
                            _ => 0x3c00,
                        };
                        assert_eq!(
                            lane,
                            &expected.to_le_bytes(),
                            "{generation:?}, opcode {opcode}, bfloat {bfloat}, lane {index}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn floating_arithmetic_defaults_nans_and_raw_copies_preserve_the_payload() {
        for (fma, bytes, payload, default_nan, one) in [
            (15, 2, 0xfd15, 0x7e00, 0x3c00),
            (12, 4, 0xff80_0115, 0x7fc0_0000, 0x3f80_0000),
            (
                10,
                8,
                0xfff0_0000_0000_0115,
                0x7ff8_0000_0000_0000,
                0x3ff0_0000_0000_0000,
            ),
        ] {
            let sign = 1u64 << (bytes * 8 - 1);
            for (opcode, skip, expected) in [
                (fma, 0u64, default_nan),
                (fma + 1, 0, default_nan),
                (fma, 1, default_nan),
                (fma, 2, default_nan),
                (fma, 3, payload),
                (fma + 1, 3, payload ^ sign),
            ] {
                let mut state = State {
                    enabled: true,
                    ..State::default()
                };
                write(&mut state.x[0], 0, bytes, payload);
                write(&mut state.y[0], 0, bytes, one);
                state
                    .execute(
                        Generation::M1,
                        opcode,
                        (1 << 63) | (skip << 27),
                        &mut NoMemory,
                    )
                    .unwrap();
                assert_eq!(
                    read(&state.z[0], 0, bytes),
                    expected,
                    "opcode {opcode}, mode {skip}"
                );
            }
        }
    }

    #[test]
    fn extract_float_narrowing_defaults_nan_and_m1_copies_raw_halfwords() {
        for (generation, expected) in [(Generation::M1, 0x4242), (Generation::M2, 0x7e00)] {
            let mut state = State {
                enabled: true,
                ..State::default()
            };
            write(&mut state.z[0], 0, 4, 0xffc1_4242);
            let control = (1 << 63) | (1 << 26) | (9 << 11);
            state
                .execute(generation, 8, control, &mut NoMemory)
                .unwrap();
            assert_eq!(read(&state.x[0], 0, 2), expected);
        }
    }

    #[test]
    fn vecfp_minimum_and_matfp_fused_arithmetic_return_default_nan() {
        let fp32 = 4 << 42;
        for (opcode, control) in [(19, fp32 | (5 << 47)), (21, fp32)] {
            let mut state = State {
                enabled: true,
                ..State::default()
            };
            write(&mut state.x[0], 0, 4, 0xffc0_1122);
            write(&mut state.y[0], 0, 4, 0x3f80_0000);
            state
                .execute(Generation::M2, opcode, control, &mut NoMemory)
                .unwrap();
            assert_eq!(read(&state.z[0], 0, 4), 0x7fc0_0000);
        }
    }

    #[test]
    fn subtract_mixed_float_modes_negate_widened_nan_before_alu() {
        for (alu_mode, half_flag, from_y) in [(3u64, 1u64 << 61, false), (5, 1 << 60, true)] {
            for (opcode, operand) in [(13, (1 << 63) | half_flag), (16, 1 << 62)] {
                let mut state = State {
                    enabled: true,
                    ..State::default()
                };
                let row = if from_y {
                    &mut state.y[0]
                } else {
                    &mut state.x[0]
                };
                row[..2].copy_from_slice(&0xfe15u16.to_le_bytes());
                state
                    .execute(
                        Generation::M1,
                        opcode,
                        operand | (alu_mode << 27),
                        &mut NoMemory,
                    )
                    .unwrap();
                // The input negation and the ALU's negated-source mode cancel.
                assert_eq!(
                    read(&state.z[0], 0, 4),
                    0x7fc0_0000,
                    "opcode {opcode}, mode {alu_mode}"
                );
            }
        }
    }

    #[test]
    fn integer_and_lookup_modes_match_the_upstream_hardware_research_oracle() {
        let mut count = 0;
        for line in include_str!("../../../tests/arm64/fixtures/amx_integer.csv")
            .lines()
            .filter(|line| !line.starts_with('#'))
        {
            let f = line.split(',').collect::<Vec<_>>();
            let generation = match f[0] {
                "1" => Generation::M1,
                "2" => Generation::M2,
                "3" => Generation::M3,
                "4" => Generation::M4,
                _ => unreachable!(),
            };
            let opcode = f[1].parse().unwrap();
            let seed = f[2].parse::<usize>().unwrap();
            let operand = u64::from_str_radix(f[3], 16).unwrap();
            let expected = u64::from_str_radix(f[4], 16).unwrap();
            let mut state = State {
                enabled: true,
                ..State::default()
            };
            for (i, byte) in state
                .x
                .iter_mut()
                .chain(&mut state.y)
                .chain(&mut state.z)
                .flat_map(|r| r.iter_mut())
                .enumerate()
            {
                *byte = (i * 37 + (i >> 5) * 11 + seed) as u8;
            }
            state
                .execute(generation, opcode, operand, &mut NoMemory)
                .unwrap();
            let actual = state
                .x
                .iter()
                .chain(&state.y)
                .chain(&state.z)
                .flatten()
                .fold(0xcbf29ce484222325u64, |hash, &byte| {
                    (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
                });
            assert_eq!(actual, expected, "{line}");
            count += 1;
        }
        assert_eq!(count, 1024);
    }
}
