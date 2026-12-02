//! Lua 5.3/5.4 binary string packer. Format behavior follows lstrlib.c.
use super::*;
use crate::reference::{EnvironmentError, ReferenceEnvironment};
use flua::Version;

/// C ABI facts used by the target Lua string library. Set this when running a
/// chunk from another target; the bytecode header alone cannot supply them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StringPackProfile {
    pub little_endian: bool,
    pub short_size: u8,
    pub int_size: u8,
    pub long_size: u8,
    pub size_t_size: u8,
    pub max_align: u8,
    pub pad_byte: u8,
}

impl Default for StringPackProfile {
    fn default() -> Self {
        Self {
            little_endian: cfg!(target_endian = "little"),
            short_size: std::mem::size_of::<std::ffi::c_short>() as u8,
            int_size: std::mem::size_of::<std::ffi::c_int>() as u8,
            long_size: std::mem::size_of::<std::ffi::c_long>() as u8,
            size_t_size: std::mem::size_of::<usize>() as u8,
            max_align: if cfg!(all(target_pointer_width = "64", not(target_os = "windows"))) {
                16
            } else {
                8
            },
            pad_byte: 0,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Signed,
    Unsigned,
    Float,
    Number,
    Double,
    Chars,
    SizedString,
    ZeroString,
    Padding,
    Align,
    Noop,
}

struct Format<'a> {
    bytes: &'a [u8],
    cursor: usize,
    little: bool,
    max_align: usize,
    profile: StringPackProfile,
    lua_int_size: usize,
    lua_number_size: usize,
    name: &'static str,
}

impl<'a> Format<'a> {
    fn new(
        bytes: &'a [u8],
        profile: StringPackProfile,
        int_size: usize,
        number_size: usize,
        name: &'static str,
    ) -> Self {
        Self {
            bytes: bytes.split(|&b| b == 0).next().unwrap_or_default(),
            cursor: 0,
            little: profile.little_endian,
            max_align: 1,
            profile,
            lua_int_size: int_size,
            lua_number_size: number_size,
            name,
        }
    }

    fn max_size(&self) -> usize {
        // Lua's MAXSIZE is the smaller of target SIZE_MAX and target INT_MAX.
        let size_t_bits = u32::from(self.profile.size_t_size) * 8;
        let int_bits = u32::from(self.profile.int_size) * 8;
        let size_t_max = if size_t_bits == 128 {
            u128::MAX
        } else {
            (1u128 << size_t_bits) - 1
        };
        let int_max = (1u128 << (int_bits - 1)) - 1;
        size_t_max.min(int_max).min(usize::MAX as u128) as usize
    }

    fn number(&mut self, default: Option<usize>) -> Option<usize> {
        if self.cursor == self.bytes.len() || !self.bytes[self.cursor].is_ascii_digit() {
            return default;
        }
        let mut number = 0usize;
        let threshold = (self.max_size() - 9) / 10;
        loop {
            number = number * 10 + usize::from(self.bytes[self.cursor] - b'0');
            self.cursor += 1;
            if self.cursor == self.bytes.len()
                || !self.bytes[self.cursor].is_ascii_digit()
                || number > threshold
            {
                break;
            }
        }
        Some(number)
    }

    fn option<E: ReferenceEnvironment>(
        &mut self,
        e: &mut RuntimeEnvironment<'_, '_, E>,
    ) -> Result<(Kind, usize), EnvironmentError> {
        let opt = self.bytes[self.cursor];
        self.cursor += 1;
        let (kind, size) = match opt {
            b'b' => (Kind::Signed, 1),
            b'B' => (Kind::Unsigned, 1),
            b'h' => (Kind::Signed, usize::from(self.profile.short_size)),
            b'H' => (Kind::Unsigned, usize::from(self.profile.short_size)),
            b'l' => (Kind::Signed, usize::from(self.profile.long_size)),
            b'L' => (Kind::Unsigned, usize::from(self.profile.long_size)),
            b'j' => (Kind::Signed, self.lua_int_size),
            b'J' => (Kind::Unsigned, self.lua_int_size),
            b'T' => (Kind::Unsigned, usize::from(self.profile.size_t_size)),
            b'i' | b'I' | b's' | b'!' => {
                let default = match opt {
                    b'i' | b'I' => usize::from(self.profile.int_size),
                    b's' => usize::from(self.profile.size_t_size),
                    _ => usize::from(self.profile.max_align),
                };
                let size = self.number(Some(default)).unwrap();
                if !(1..=16).contains(&size) {
                    return Err(raise(
                        e,
                        format!("integral size ({size}) out of limits [1,16]"),
                    ));
                }
                match opt {
                    b'i' => (Kind::Signed, size),
                    b'I' => (Kind::Unsigned, size),
                    b's' => (Kind::SizedString, size),
                    _ => {
                        self.max_align = size;
                        (Kind::Noop, 0)
                    }
                }
            }
            b'f' => (Kind::Float, 4),
            b'n' => (Kind::Number, self.lua_number_size),
            b'd' => (Kind::Double, 8),
            b'c' => {
                let Some(size) = self.number(None) else {
                    return Err(raise(e, "missing size for format option 'c'"));
                };
                (Kind::Chars, size)
            }
            b'z' => (Kind::ZeroString, 0),
            b'x' => (Kind::Padding, 1),
            b'X' => (Kind::Align, 0),
            b'<' => {
                self.little = true;
                (Kind::Noop, 0)
            }
            b'>' => {
                self.little = false;
                (Kind::Noop, 0)
            }
            b'=' => {
                self.little = self.profile.little_endian;
                (Kind::Noop, 0)
            }
            b' ' => (Kind::Noop, 0),
            _ => {
                return Err(raise(
                    e,
                    format!("invalid format option '{}'", char::from(opt)),
                ))
            }
        };
        Ok((kind, size))
    }

    fn next<E: ReferenceEnvironment>(
        &mut self,
        e: &mut RuntimeEnvironment<'_, '_, E>,
        total: usize,
    ) -> Result<Option<(Kind, usize, usize)>, EnvironmentError> {
        if self.cursor >= self.bytes.len() {
            return Ok(None);
        }
        let (kind, size) = self.option(e)?;
        let mut align = size;
        if kind == Kind::Align {
            if self.cursor == self.bytes.len() {
                return Err(super::string_library::bad_argument(
                    e,
                    self.name,
                    1,
                    "invalid next option for option 'X'",
                ));
            }
            let (next_kind, next_size) = self.option(e)?;
            if next_kind == Kind::Chars || next_size == 0 {
                return Err(super::string_library::bad_argument(
                    e,
                    self.name,
                    1,
                    "invalid next option for option 'X'",
                ));
            }
            align = next_size;
        }
        let padding = if align <= 1 || kind == Kind::Chars {
            0
        } else {
            align = align.min(self.max_align);
            if !align.is_power_of_two() {
                return Err(super::string_library::bad_argument(
                    e,
                    self.name,
                    1,
                    "format asks for alignment not power of 2",
                ));
            }
            (align - (total & (align - 1))) & (align - 1)
        };
        Ok(Some((kind, size, padding)))
    }
}

fn raise<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    message: impl AsRef<str>,
) -> EnvironmentError {
    super::base::raise_text(e, message.as_ref().as_bytes(), 1)
}

fn pack_integer(
    number: u64,
    size: usize,
    little: bool,
    negative: bool,
    int_size: usize,
) -> Vec<u8> {
    let number = if int_size == 4 {
        u64::from(number as u32)
    } else {
        number
    };
    let mut output = vec![0; size];
    for i in 0..size {
        output[if little { i } else { size - 1 - i }] = if i >= int_size && negative {
            0xff
        } else if i >= 8 {
            0
        } else {
            (number >> (i * 8)) as u8
        };
    }
    output
}

fn unpack_integer(bytes: &[u8], little: bool, signed: bool, int_size: usize) -> Option<u64> {
    let size = bytes.len();
    let mut value = 0u64;
    for i in (0..size.min(int_size)).rev() {
        value = (value << 8) | u64::from(bytes[if little { i } else { size - 1 - i }]);
    }
    if size < int_size && signed {
        let shift = 64 - size * 8;
        value = ((value << shift) as i64 >> shift) as u64;
    } else if size > int_size {
        let sign = if signed && (value & (1u64 << (int_size * 8 - 1))) != 0 {
            0xff
        } else {
            0
        };
        for i in int_size..size {
            if bytes[if little { i } else { size - 1 - i }] != sign {
                return None;
            }
        }
    }
    Some(value)
}

fn check_profile<E: ReferenceEnvironment>(
    e: &RuntimeEnvironment<'_, '_, E>,
) -> Result<(), EnvironmentError> {
    let p = e.string_pack_profile;
    let h = e.runtime.module.header();
    if [
        p.short_size,
        p.int_size,
        p.long_size,
        p.size_t_size,
        p.max_align,
    ]
    .iter()
    .any(|&x| x == 0 || x > 16)
        || !matches!(h.integer_size, 4 | 8)
        || !matches!(h.number_size, 4 | 8)
        || p.int_size > h.integer_size
    {
        return Err(EnvironmentError::unsupported(
            "Lua string pack",
            "invalid target ABI sizes",
        ));
    }
    Ok(())
}

fn format_arg<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
    name: &str,
) -> Result<Vec<u8>, EnvironmentError> {
    super::string_library::checked_bytes(e, args, 1, name)
}

fn checked_number<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
    index: usize,
) -> Result<(f64, Option<u32>), EnvironmentError> {
    let Some(&value) = args.get(index - 1) else {
        return Err(super::string_library::bad_argument(
            e,
            "pack",
            index,
            "number expected",
        ));
    };
    e.runtime
        .heap
        .validate(value)
        .map_err(|error| e.object_error(error))?;
    let Some(number) = e.coerce_number(value, false)? else {
        return Err(super::string_library::bad_argument(
            e,
            "pack",
            index,
            "number expected",
        ));
    };
    if number >> 64 == 2 {
        let bits = u16::from(e.runtime.module.header().number_size) * 8;
        let converted = e.integer_float_bits(number as u64 as i64, bits, "Lua string.pack")?;
        if bits == 32 {
            let narrow = converted.low_u64() as u32;
            Ok((
                e.widen_binary32_bits(narrow, "Lua string.pack")?,
                Some(narrow),
            ))
        } else {
            Ok((f64::from_bits(converted.low_u64()), None))
        }
    } else {
        let value = f64::from_bits(number as u64);
        if e.runtime.module.header().number_size == 4 {
            let narrow = e.binary32_bits(value, "Lua string.pack")?;
            Ok((
                e.widen_binary32_bits(narrow, "Lua string.pack")?,
                Some(narrow),
            ))
        } else {
            Ok((value, None))
        }
    }
}

fn bounded_extend<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    output: &mut Vec<u8>,
    bytes: &[u8],
) -> Result<(), EnvironmentError> {
    if output
        .len()
        .checked_add(bytes.len())
        .is_none_or(|n| n > e.runtime.heap.limits.string_bytes)
    {
        return Err(raise(e, "format result too large"));
    }
    output.extend_from_slice(bytes);
    Ok(())
}

fn bounded_pad<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    output: &mut Vec<u8>,
    count: usize,
    byte: u8,
) -> Result<(), EnvironmentError> {
    let end = output
        .len()
        .checked_add(count)
        .filter(|&n| n <= e.runtime.heap.limits.string_bytes)
        .ok_or_else(|| raise(e, "format result too large"))?;
    output.resize(end, byte);
    Ok(())
}

fn pack_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    check_profile(e)?;
    let spec = format_arg(e, args, "pack")?;
    let p = e.string_pack_profile;
    let h = e.runtime.module.header();
    let mut fmt = Format::new(
        &spec,
        p,
        usize::from(h.integer_size),
        usize::from(h.number_size),
        "pack",
    );
    let mut out = Vec::new();
    let mut arg = 1usize;
    while let Some((kind, size, pad)) = fmt.next(e, out.len())? {
        bounded_pad(e, &mut out, pad, p.pad_byte)?;
        match kind {
            Kind::Signed | Kind::Unsigned => {
                arg += 1;
                let n = super::string_library::checked_integer(e, args, arg, "pack", false)?;
                let width = usize::from(h.integer_size);
                if size < width {
                    let bits = size * 8;
                    if kind == Kind::Signed
                        && (i128::from(n) < -(1i128 << (bits - 1))
                            || i128::from(n) >= (1i128 << (bits - 1)))
                    {
                        return Err(super::string_library::bad_argument(
                            e,
                            "pack",
                            arg,
                            "integer overflow",
                        ));
                    }
                    if kind == Kind::Unsigned && ((n as u64) >= (1u64 << bits)) {
                        return Err(super::string_library::bad_argument(
                            e,
                            "pack",
                            arg,
                            "unsigned overflow",
                        ));
                    }
                }
                let bytes = pack_integer(
                    n as u64,
                    size,
                    fmt.little,
                    kind == Kind::Signed && n < 0,
                    width,
                );
                bounded_extend(e, &mut out, &bytes)?;
            }
            Kind::Float | Kind::Number | Kind::Double => {
                arg += 1;
                let (number, narrow) = checked_number(e, args, arg)?;
                let bytes = if kind == Kind::Float || (kind == Kind::Number && size == 4) {
                    let bits = match narrow {
                        Some(bits) => bits,
                        None => e.binary32_bits(number, "Lua string.pack")?,
                    };
                    bits.to_le_bytes().to_vec()
                } else {
                    number.to_bits().to_le_bytes().to_vec()
                };
                if fmt.little {
                    bounded_extend(e, &mut out, &bytes)?;
                } else {
                    bounded_extend(e, &mut out, &bytes.into_iter().rev().collect::<Vec<_>>())?;
                }
            }
            Kind::Chars | Kind::SizedString | Kind::ZeroString => {
                arg += 1;
                let bytes = super::string_library::checked_bytes(e, args, arg, "pack")?;
                match kind {
                    Kind::Chars => {
                        if bytes.len() > size {
                            return Err(super::string_library::bad_argument(
                                e,
                                "pack",
                                arg,
                                "string longer than given size",
                            ));
                        }
                        bounded_extend(e, &mut out, &bytes)?;
                        bounded_pad(e, &mut out, size - bytes.len(), p.pad_byte)?;
                    }
                    Kind::SizedString => {
                        if size < usize::from(p.size_t_size)
                            && bytes.len() as u128 >= (1u128 << (size * 8))
                        {
                            return Err(super::string_library::bad_argument(
                                e,
                                "pack",
                                arg,
                                "string length does not fit in given size",
                            ));
                        }
                        let prefix = pack_integer(
                            bytes.len() as u64,
                            size,
                            fmt.little,
                            false,
                            usize::from(h.integer_size),
                        );
                        bounded_extend(e, &mut out, &prefix)?;
                        bounded_extend(e, &mut out, &bytes)?;
                    }
                    _ => {
                        if bytes.contains(&0) {
                            return Err(super::string_library::bad_argument(
                                e,
                                "pack",
                                arg,
                                "string contains zeros",
                            ));
                        }
                        bounded_extend(e, &mut out, &bytes)?;
                        bounded_extend(e, &mut out, &[0])?;
                    }
                }
            }
            Kind::Padding => bounded_extend(e, &mut out, &[p.pad_byte])?,
            Kind::Align | Kind::Noop => {}
        }
    }
    e.runtime
        .heap
        .intern(&out)
        .map(|value| vec![value])
        .map_err(|error| e.object_error(error))
}

fn packsize_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    check_profile(e)?;
    let spec = format_arg(e, args, "packsize")?;
    let h = e.runtime.module.header();
    let version = h.version;
    let mut fmt = Format::new(
        &spec,
        e.string_pack_profile,
        usize::from(h.integer_size),
        usize::from(h.number_size),
        "packsize",
    );
    let mut total = 0usize;
    while let Some((kind, size, pad)) = fmt.next(e, total)? {
        let variable = matches!(kind, Kind::SizedString | Kind::ZeroString);
        if variable && version == Version::Lua54 {
            return Err(super::string_library::bad_argument(
                e,
                "packsize",
                1,
                "variable-length format",
            ));
        }
        let max_result = fmt.max_size();
        total = total
            .checked_add(size)
            .and_then(|n| n.checked_add(pad))
            .filter(|&n| n <= max_result)
            .ok_or_else(|| {
                super::string_library::bad_argument(e, "packsize", 1, "format result too large")
            })?;
        if variable {
            return Err(super::string_library::bad_argument(
                e,
                "packsize",
                1,
                "variable-length format",
            ));
        }
    }
    e.box_length(total as u64).map(|v| vec![v])
}

fn unpack_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    check_profile(e)?;
    let spec = format_arg(e, args, "unpack")?;
    let data = super::string_library::checked_bytes(e, args, 2, "unpack")?;
    let initial = super::string_library::optional_integer(e, args, 3, 1, "unpack")?;
    let version = e.runtime.module.header().version;
    let outside_53 = version == Version::Lua53
        && (initial == 0 || (initial < 0 && i128::from(initial) < -(data.len() as i128)));
    let position = super::string_library::relative_start(initial, data.len()) - 1;
    if outside_53 || position > data.len() as i128 {
        return Err(super::string_library::bad_argument(
            e,
            "unpack",
            3,
            "initial position out of string",
        ));
    }
    let h = e.runtime.module.header();
    let int_size = usize::from(h.integer_size);
    let mut fmt = Format::new(
        &spec,
        e.string_pack_profile,
        int_size,
        usize::from(h.number_size),
        "unpack",
    );
    let mut pos = position as usize;
    let mut results = Vec::new();
    let limit = e
        .runtime
        .driver
        .as_ref()
        .map_or(0, |d| d.native_result_limit());
    while let Some((kind, size, pad)) = fmt.next(e, pos)? {
        if pad.checked_add(size).is_none_or(|n| n > data.len() - pos) {
            return Err(super::string_library::bad_argument(
                e,
                "unpack",
                2,
                "data string too short",
            ));
        }
        pos += pad;
        if results.len() + 2 > limit {
            return Err(raise(e, "too many results"));
        }
        match kind {
            Kind::Signed | Kind::Unsigned | Kind::SizedString => {
                let Some(bits) = unpack_integer(
                    &data[pos..pos + size],
                    fmt.little,
                    kind == Kind::Signed,
                    int_size,
                ) else {
                    return Err(raise(
                        e,
                        format!("{size}-byte integer does not fit into Lua Integer"),
                    ));
                };
                if kind == Kind::SizedString {
                    let length = usize::try_from(bits).unwrap_or(usize::MAX);
                    if length > data.len() - pos - size {
                        return Err(super::string_library::bad_argument(
                            e,
                            "unpack",
                            2,
                            "data string too short",
                        ));
                    }
                    let value = e
                        .runtime
                        .heap
                        .intern(&data[pos + size..pos + size + length])
                        .map_err(|error| e.object_error(error))?;
                    results.push(value);
                    pos += length;
                } else {
                    let value = if int_size == 4 {
                        (bits as u32 as i32 as i64) as u64
                    } else {
                        bits
                    };
                    results.push(crate::lua::INTEGER_TAG | u128::from(value));
                }
            }
            Kind::Float | Kind::Number | Kind::Double => {
                let mut bytes = data[pos..pos + size].to_vec();
                if !fmt.little {
                    bytes.reverse();
                }
                let value = if size == 4 {
                    e.widen_binary32_bits(
                        u32::from_le_bytes(bytes.try_into().unwrap()),
                        "Lua string.unpack",
                    )?
                } else {
                    let value = f64::from_bits(u64::from_le_bytes(bytes.try_into().unwrap()));
                    e.narrow_binary32_float(value, "Lua string.unpack")?
                };
                results.push(crate::lua::FLOAT_TAG | u128::from(value.to_bits()));
            }
            Kind::Chars => {
                let value = e
                    .runtime
                    .heap
                    .intern(&data[pos..pos + size])
                    .map_err(|error| e.object_error(error))?;
                results.push(value);
            }
            Kind::ZeroString => {
                let Some(end) = data[pos..].iter().position(|&b| b == 0) else {
                    return Err(super::string_library::bad_argument(
                        e,
                        "unpack",
                        2,
                        "unfinished string for format 'z'",
                    ));
                };
                let value = e
                    .runtime
                    .heap
                    .intern(&data[pos..pos + end])
                    .map_err(|error| e.object_error(error))?;
                results.push(value);
                pos += end + 1;
            }
            Kind::Padding | Kind::Align | Kind::Noop => {}
        }
        pos += size;
    }
    results.push(e.box_length((pos + 1) as u64)?);
    Ok(results)
}

impl<E: ReferenceEnvironment> RuntimeEnvironment<'_, '_, E> {
    pub fn register_string_pack(&mut self) -> Result<u128, RuntimeError> {
        if !matches!(
            self.runtime.module.header().version,
            Version::Lua53 | Version::Lua54
        ) {
            return Err(RuntimeError::UnsupportedLibrary);
        }
        self.register_native(pack_callback::<E>)
    }
    pub fn register_string_packsize(&mut self) -> Result<u128, RuntimeError> {
        if !matches!(
            self.runtime.module.header().version,
            Version::Lua53 | Version::Lua54
        ) {
            return Err(RuntimeError::UnsupportedLibrary);
        }
        self.register_native(packsize_callback::<E>)
    }
    pub fn register_string_unpack(&mut self) -> Result<u128, RuntimeError> {
        if !matches!(
            self.runtime.module.header().version,
            Version::Lua53 | Version::Lua54
        ) {
            return Err(RuntimeError::UnsupportedLibrary);
        }
        self.register_native(unpack_callback::<E>)
    }
}

#[cfg(test)]
mod tests {
    use super::{pack_integer, unpack_integer};

    #[test]
    fn four_byte_lua_integer_extends_signed_but_not_unsigned_fields() {
        assert_eq!(
            pack_integer(u64::MAX, 8, true, false, 4),
            [255, 255, 255, 255, 0, 0, 0, 0]
        );
        assert_eq!(pack_integer(u64::MAX, 8, true, true, 4), [255; 8]);
        assert_eq!(
            unpack_integer(&[255, 255, 255, 255, 0, 0, 0, 0], true, false, 4),
            Some(u32::MAX as u64)
        );
        assert_eq!(
            unpack_integer(&[255; 8], true, true, 4),
            Some(u32::MAX as u64)
        );
        assert_eq!(unpack_integer(&[255; 8], true, false, 4), None);
    }
}
