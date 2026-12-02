//! Lua's byte-oriented pattern matcher shared by `string.find` and `match`.
use super::*;
use crate::reference::{EnvironmentError, ReferenceEnvironment};
use flua::Version;

use super::string_library::{bad_argument, checked_bytes, optional_integer};

/// Target C-locale classification for PUC pattern classes. The class byte is
/// lowercase. LuaJIT uses ASCII classes regardless of this binding.
pub type StringPatternClassFunction = fn(u8, u8) -> bool;

const MAX_CAPTURES: usize = 32;
const MAX_DEPTH: usize = 200;
const MAX_STEPS: usize = 1_000_000;

#[derive(Clone, Debug)]
struct Capture {
    start: usize,
    end: Option<usize>,
    position: bool,
}

#[derive(Debug)]
struct Found {
    start: usize,
    end: usize,
    captures: Vec<Capture>,
}

struct ReplacementMatch<'a> {
    source: &'a [u8],
    start: usize,
    end: usize,
    captures: &'a [Capture],
}

#[derive(Clone, Copy)]
pub(super) struct StringIterator {
    pub(super) source: u128,
    pub(super) pattern: u128,
    next: usize,
    last_end: Option<usize>,
}

struct Matcher<'a> {
    source: &'a [u8],
    pattern: &'a [u8],
    class_fn: Option<StringPatternClassFunction>,
    legacy: bool,
    steps: usize,
}

impl Matcher<'_> {
    fn step(&mut self, depth: usize) -> Result<(), &'static str> {
        self.steps += 1;
        if depth >= MAX_DEPTH || self.steps > MAX_STEPS {
            Err("pattern too complex")
        } else {
            Ok(())
        }
    }

    fn class_end(&self, p: usize) -> Result<usize, &'static str> {
        match self.pattern[p] {
            b'%' => {
                if p + 1 == self.pattern.len() {
                    Err("malformed pattern (ends with '%')")
                } else {
                    Ok(p + 2)
                }
            }
            b'[' => {
                let mut i = p + 1;
                if self.pattern.get(i) == Some(&b'^') {
                    i += 1;
                }
                loop {
                    let Some(&byte) = self.pattern.get(i) else {
                        return Err("malformed pattern (missing ']')");
                    };
                    i += 1;
                    if byte == b'%' && i < self.pattern.len() {
                        i += 1;
                    }
                    if self.pattern.get(i) == Some(&b']') {
                        return Ok(i + 1);
                    }
                }
            }
            _ => Ok(p + 1),
        }
    }

    fn class_match(&self, byte: u8, class: u8) -> bool {
        let lower = class.to_ascii_lowercase();
        let known = matches!(
            lower,
            b'a' | b'c' | b'd' | b'l' | b'p' | b's' | b'u' | b'w' | b'x' | b'z'
        ) || (!self.legacy && lower == b'g');
        if !known {
            return byte == class;
        }
        if lower == b'z' {
            return if class == b'z' { byte == 0 } else { byte != 0 };
        }
        let ascii = || match lower {
            b'a' => byte.is_ascii_alphabetic(),
            b'c' => byte.is_ascii_control(),
            b'd' => byte.is_ascii_digit(),
            b'g' => byte.is_ascii_graphic(),
            b'l' => byte.is_ascii_lowercase(),
            b'p' => byte.is_ascii_punctuation(),
            b's' => byte.is_ascii_whitespace(),
            b'u' => byte.is_ascii_uppercase(),
            b'w' => byte.is_ascii_alphanumeric(),
            b'x' => byte.is_ascii_hexdigit(),
            b'z' => byte == 0,
            _ => unreachable!(),
        };
        let result = self
            .class_fn
            .map_or_else(ascii, |class_fn| class_fn(byte, lower));
        if class.is_ascii_lowercase() {
            result
        } else {
            !result
        }
    }

    fn bracket_match(&self, byte: u8, p: usize, close: usize) -> bool {
        let mut i = p + 1;
        let negate = self.pattern.get(i) == Some(&b'^');
        if negate {
            i += 1;
        }
        while i < close {
            if self.pattern[i] == b'%' {
                i += 1;
                if self.class_match(byte, self.pattern[i]) {
                    return !negate;
                }
            } else if i + 2 < close && self.pattern[i + 1] == b'-' {
                if self.pattern[i] <= byte && byte <= self.pattern[i + 2] {
                    return !negate;
                }
                i += 2;
            } else if self.pattern[i] == byte {
                return !negate;
            }
            i += 1;
        }
        negate
    }

    fn single_match(&self, s: usize, p: usize, ep: usize) -> bool {
        let Some(&byte) = self.source.get(s) else {
            return false;
        };
        match self.pattern[p] {
            b'.' => true,
            b'%' => self.class_match(byte, self.pattern[p + 1]),
            b'[' => self.bracket_match(byte, p, ep - 1),
            literal => byte == literal,
        }
    }

    fn match_at(
        &mut self,
        mut s: usize,
        mut p: usize,
        mut captures: Vec<Capture>,
        depth: usize,
    ) -> Result<Option<(usize, Vec<Capture>)>, &'static str> {
        loop {
            self.step(depth)?;
            let Some(&token) = self.pattern.get(p) else {
                return Ok(Some((s, captures)));
            };
            match token {
                b'(' => {
                    if captures.len() == MAX_CAPTURES {
                        return Err("too many captures");
                    }
                    let position = self.pattern.get(p + 1) == Some(&b')');
                    captures.push(Capture {
                        start: s,
                        end: position.then_some(s),
                        position,
                    });
                    return self.match_at(s, p + if position { 2 } else { 1 }, captures, depth + 1);
                }
                b')' => {
                    let Some(capture) = captures.iter_mut().rev().find(|c| c.end.is_none()) else {
                        return Err("invalid pattern capture");
                    };
                    capture.end = Some(s);
                    return self.match_at(s, p + 1, captures, depth + 1);
                }
                b'$' if p + 1 == self.pattern.len() => {
                    return Ok((s == self.source.len()).then_some((s, captures)));
                }
                b'%' if p + 1 < self.pattern.len() => match self.pattern[p + 1] {
                    b'b' => {
                        if p + 3 >= self.pattern.len() {
                            return Err("malformed pattern (missing arguments to '%b')");
                        }
                        let open = self.pattern[p + 2];
                        let close = self.pattern[p + 3];
                        if self.source.get(s) != Some(&open) {
                            return Ok(None);
                        }
                        let mut nesting = 1usize;
                        s += 1;
                        while let Some(&byte) = self.source.get(s) {
                            if byte == close {
                                nesting -= 1;
                                if nesting == 0 {
                                    break;
                                }
                            } else if byte == open {
                                nesting += 1;
                            }
                            s += 1;
                            self.step(depth)?;
                        }
                        if nesting != 0 {
                            return Ok(None);
                        }
                        s += 1;
                        p += 4;
                        continue;
                    }
                    b'f' => {
                        if self.pattern.get(p + 2) != Some(&b'[') {
                            return Err("missing '[' after '%f' in pattern");
                        }
                        let ep = self.class_end(p + 2)?;
                        let previous = if s == 0 { 0 } else { self.source[s - 1] };
                        let current = self.source.get(s).copied().unwrap_or(0);
                        if self.bracket_match(previous, p + 2, ep - 1)
                            || !self.bracket_match(current, p + 2, ep - 1)
                        {
                            return Ok(None);
                        }
                        p = ep;
                        continue;
                    }
                    b'0' => return Err("invalid capture index"),
                    b'1'..=b'9' => {
                        let index = usize::from(self.pattern[p + 1] - b'1');
                        let Some(capture) = captures.get(index) else {
                            return Err("invalid capture index");
                        };
                        let Some(end) = capture.end else {
                            return Err("invalid capture index");
                        };
                        if capture.position
                            || !self.source[s..].starts_with(&self.source[capture.start..end])
                        {
                            return Ok(None);
                        }
                        s += end - capture.start;
                        p += 2;
                        continue;
                    }
                    _ => {}
                },
                _ => {}
            }
            let ep = self.class_end(p)?;
            let matched = self.single_match(s, p, ep);
            let suffix = self.pattern.get(ep).copied();
            match suffix {
                Some(b'?') => {
                    if matched
                        && let Some(result) =
                            self.match_at(s + 1, ep + 1, captures.clone(), depth + 1)?
                    {
                        return Ok(Some(result));
                    }
                    p = ep + 1;
                }
                Some(b'*' | b'+') => {
                    if suffix == Some(b'+') && !matched {
                        return Ok(None);
                    }
                    let mut last = s;
                    while self.single_match(last, p, ep) {
                        last += 1;
                        self.step(depth)?;
                    }
                    let minimum = if suffix == Some(b'+') { s + 1 } else { s };
                    for candidate in (minimum..=last).rev() {
                        if let Some(result) =
                            self.match_at(candidate, ep + 1, captures.clone(), depth + 1)?
                        {
                            return Ok(Some(result));
                        }
                    }
                    return Ok(None);
                }
                Some(b'-') => {
                    let mut candidate = s;
                    loop {
                        if let Some(result) =
                            self.match_at(candidate, ep + 1, captures.clone(), depth + 1)?
                        {
                            return Ok(Some(result));
                        }
                        if !self.single_match(candidate, p, ep) {
                            return Ok(None);
                        }
                        candidate += 1;
                        self.step(depth)?;
                    }
                }
                _ => {
                    if !matched {
                        return Ok(None);
                    }
                    s += 1;
                    p = ep;
                }
            }
        }
    }

    fn search(&mut self, start: usize, plain: bool) -> Result<Option<Found>, &'static str> {
        if start > self.source.len() {
            return Ok(None);
        }
        if plain {
            let offset = if self.pattern.is_empty() {
                Some(0)
            } else {
                self.source[start..]
                    .windows(self.pattern.len())
                    .position(|window| window == self.pattern)
            };
            return Ok(offset.map(|offset| Found {
                start: start + offset,
                end: start + offset + self.pattern.len(),
                captures: Vec::new(),
            }));
        }
        let anchored = self.pattern.first() == Some(&b'^');
        if anchored {
            self.pattern = &self.pattern[1..];
        }
        for position in start..=self.source.len() {
            if let Some((end, captures)) = self.match_at(position, 0, Vec::new(), 0)? {
                if captures.iter().any(|capture| capture.end.is_none()) {
                    return Err("unfinished capture");
                }
                return Ok(Some(Found {
                    start: position,
                    end,
                    captures,
                }));
            }
            if anchored {
                break;
            }
        }
        Ok(None)
    }
}

fn find_or_match<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
    find: bool,
) -> Result<Vec<u128>, EnvironmentError> {
    let name = if find { "find" } else { "match" };
    let source = checked_bytes(e, args, 1, name)?;
    let mut pattern = checked_bytes(e, args, 2, name)?;
    let initial = optional_integer(e, args, 3, 1, name)?;
    let start = super::string_library::relative_start(initial, source.len()) - 1;
    let explicit_plain = find
        && args
            .get(3)
            .is_some_and(|&value| value != 0 && value != FALSE_VALUE);
    let version = e.runtime.module.header().version;
    let legacy_pattern = matches!(version, Version::Lua51) || version.is_luajit();
    let pattern_prefix = if version == Version::Lua51 {
        &pattern[..pattern
            .iter()
            .position(|&byte| byte == 0)
            .unwrap_or(pattern.len())]
    } else {
        &pattern
    };
    let plain = find
        && (explicit_plain
            || !pattern_prefix
                .iter()
                .any(|byte| b"^$*+?.([%-".contains(byte)));
    if start > source.len() as i128 {
        if version == Version::Lua51 || version.is_luajit() {
            // LuaJIT's optional LJ_52 mode instead returns nil here.
            // The default profile follows its Lua 5.1-compatible path.
        } else {
            return Ok(vec![0]);
        }
    }
    let start = start.min(source.len() as i128) as usize;
    if legacy_pattern && !plain {
        pattern.truncate(
            pattern
                .iter()
                .position(|&byte| byte == 0)
                .unwrap_or(pattern.len()),
        );
    }
    let mut matcher = Matcher {
        source: &source,
        pattern: &pattern,
        class_fn: if version.is_luajit() {
            None
        } else {
            e.string_pattern_class
        },
        legacy: version == Version::Lua51,
        steps: 0,
    };
    let found = matcher
        .search(start, plain)
        .map_err(|message| super::base::raise_text(e, message.as_bytes(), 1))?;
    let Some(found) = found else {
        return Ok(vec![0]);
    };
    let result_count = usize::from(find) * 2
        + if found.captures.is_empty() {
            usize::from(!find)
        } else {
            found.captures.len()
        };
    let limit = e
        .runtime
        .driver
        .as_ref()
        .map_or(0, |driver| driver.native_result_limit());
    if result_count > limit {
        return Err(super::base::raise_text(e, b"too many captures", 1));
    }
    let mut result = Vec::with_capacity(found.captures.len().max(1) + usize::from(find) * 2);
    if find {
        result.push(e.box_length((found.start + 1) as u64)?);
        result.push(e.box_length(found.end as u64)?);
    }
    if found.captures.is_empty() && !find {
        let value = e
            .runtime
            .heap
            .intern(&source[found.start..found.end])
            .map_err(|error| e.object_error(error))?;
        result.push(value);
    }
    for capture in &found.captures {
        let value = if capture.position {
            e.box_length((capture.start + 1) as u64)?
        } else {
            e.runtime
                .heap
                .intern(&source[capture.start..capture.end.unwrap()])
                .map_err(|error| e.object_error(error))?
        };
        result.push(value);
    }
    Ok(result)
}

fn find_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    find_or_match(e, args, true)
}

fn match_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    find_or_match(e, args, false)
}

fn capture_value<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    source: &[u8],
    start: usize,
    end: usize,
    captures: &[Capture],
    index: usize,
) -> Result<u128, EnvironmentError> {
    if let Some(capture) = captures.get(index) {
        if capture.position {
            return e.box_length((capture.start + 1) as u64);
        }
        let Some(capture_end) = capture.end else {
            return Err(super::base::raise_text(e, b"unfinished capture", 1));
        };
        return e
            .runtime
            .heap
            .intern(&source[capture.start..capture_end])
            .map_err(|error| e.object_error(error));
    }
    if index != 0 {
        return Err(super::base::raise_text(e, b"invalid capture index", 1));
    }
    e.runtime
        .heap
        .intern(&source[start..end])
        .map_err(|error| e.object_error(error))
}

fn capture_values<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    source: &[u8],
    start: usize,
    end: usize,
    captures: &[Capture],
) -> Result<Vec<u128>, EnvironmentError> {
    let count = captures.len().max(1);
    let limit = e
        .runtime
        .driver
        .as_ref()
        .map_or(0, |driver| driver.native_result_limit());
    if count > limit {
        return Err(super::base::raise_text(e, b"too many captures", 1));
    }
    (0..count)
        .map(|index| capture_value(e, source, start, end, captures, index))
        .collect()
}

fn append_output<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    output: &mut Vec<u8>,
    bytes: &[u8],
) -> Result<(), EnvironmentError> {
    let Some(size) = output.len().checked_add(bytes.len()) else {
        return Err(e.object_error(RuntimeError::StringLimit));
    };
    if size > e.runtime.heap.limits.string_bytes || size > i32::MAX as usize {
        return Err(e.object_error(RuntimeError::StringLimit));
    }
    output.extend_from_slice(bytes);
    Ok(())
}

fn replacement_bytes<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    value: u128,
) -> Result<Vec<u8>, EnvironmentError> {
    match value >> 64 {
        4 => e
            .runtime
            .heap
            .string(value)
            .map(|bytes| bytes.to_vec())
            .map_err(|error| e.object_error(error)),
        2 | 3 => e.format_number(value),
        _ => Err(super::base::raise_text(e, b"invalid replacement value", 1)),
    }
}

fn expand_replacement<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    output: &mut Vec<u8>,
    template: &[u8],
    matched: ReplacementMatch<'_>,
    legacy: bool,
) -> Result<(), EnvironmentError> {
    let mut cursor = 0;
    while cursor < template.len() {
        if template[cursor] != b'%' {
            append_output(e, output, &template[cursor..cursor + 1])?;
            cursor += 1;
            continue;
        }
        cursor += 1;
        let next = template.get(cursor).copied().unwrap_or(0);
        match next {
            b'0' => append_output(e, output, &matched.source[matched.start..matched.end])?,
            b'1'..=b'9' => {
                let index = usize::from(next - b'1');
                if let Some(capture) = matched.captures.get(index) {
                    if capture.position {
                        let value = e.box_length((capture.start + 1) as u64)?;
                        let formatted = e.format_number(value)?;
                        append_output(e, output, &formatted)?;
                    } else if let Some(capture_end) = capture.end {
                        append_output(e, output, &matched.source[capture.start..capture_end])?;
                    } else {
                        return Err(super::base::raise_text(e, b"unfinished capture", 1));
                    }
                } else if matched.captures.is_empty() && index == 0 {
                    append_output(e, output, &matched.source[matched.start..matched.end])?;
                } else {
                    return Err(super::base::raise_text(e, b"invalid capture index", 1));
                }
            }
            b'%' => append_output(e, output, b"%")?,
            other if legacy => append_output(e, output, &[other])?,
            _ => {
                return Err(super::base::raise_text(
                    e,
                    b"invalid use of '%' in replacement string",
                    1,
                ));
            }
        }
        cursor += 1;
    }
    Ok(())
}

fn gsub_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let source = checked_bytes(e, args, 1, "gsub")?;
    let mut pattern = checked_bytes(e, args, 2, "gsub")?;
    let Some(&replacement) = args.get(2) else {
        return Err(bad_argument(e, "gsub", 3, "string/function/table expected"));
    };
    e.runtime
        .heap
        .validate(replacement)
        .map_err(|error| e.object_error(error))?;
    if !matches!(replacement >> 64, 2..=7) {
        return Err(bad_argument(e, "gsub", 3, "string/function/table expected"));
    }
    let version = e.runtime.module.header().version;
    let mut max = optional_integer(e, args, 4, source.len() as i64 + 1, "gsub")?;
    if version == Version::Lua51 {
        max = i64::from(max as i32);
    }
    let max = if max < 0 && version == Version::Lua52 {
        usize::MAX
    } else {
        usize::try_from(max).unwrap_or(0)
    };
    let legacy_pattern = version == Version::Lua51 || version.is_luajit();
    if legacy_pattern {
        pattern.truncate(
            pattern
                .iter()
                .position(|&byte| byte == 0)
                .unwrap_or(pattern.len()),
        );
    }
    let anchor = pattern.first() == Some(&b'^');
    let pattern = if anchor { &pattern[1..] } else { &pattern };
    let mut matcher = Matcher {
        source: &source,
        pattern,
        class_fn: if version.is_luajit() {
            None
        } else {
            e.string_pattern_class
        },
        legacy: version == Version::Lua51,
        steps: 0,
    };
    let mut output = Vec::with_capacity(source.len());
    let mut position = 0;
    let mut count = 0usize;
    let mut last_end = None;
    let modern_empty = matches!(version, Version::Lua53 | Version::Lua54);
    while count < max {
        let found = matcher
            .match_at(position, 0, Vec::new(), 0)
            .map_err(|message| super::base::raise_text(e, message.as_bytes(), 1))?;
        let found = found.filter(|(end, _)| !modern_empty || Some(*end) != last_end);
        if let Some((end, captures)) = found {
            count += 1;
            match replacement >> 64 {
                2..=4 => {
                    let template = replacement_bytes(e, replacement)?;
                    expand_replacement(
                        e,
                        &mut output,
                        &template,
                        ReplacementMatch {
                            source: &source,
                            start: position,
                            end,
                            captures: &captures,
                        },
                        version == Version::Lua51 || version.is_luajit(),
                    )?;
                }
                5 => {
                    let key = capture_value(e, &source, position, end, &captures, 0)?;
                    let value = e.indexed_get(replacement, key)?;
                    if value == 0 || value == FALSE_VALUE {
                        append_output(e, &mut output, &source[position..end])?;
                    } else {
                        let bytes = replacement_bytes(e, value)?;
                        append_output(e, &mut output, &bytes)?;
                    }
                }
                6 | 7 => {
                    let arguments = capture_values(e, &source, position, end, &captures)?;
                    let values = e.call_function(replacement, &arguments)?;
                    let value = values.first().copied().unwrap_or(0);
                    if value == 0 || value == FALSE_VALUE {
                        append_output(e, &mut output, &source[position..end])?;
                    } else {
                        let bytes = replacement_bytes(e, value)?;
                        append_output(e, &mut output, &bytes)?;
                    }
                }
                _ => unreachable!(),
            }
            if modern_empty {
                position = end;
                last_end = Some(end);
            } else if end > position {
                position = end;
            } else if position < source.len() {
                append_output(e, &mut output, &source[position..position + 1])?;
                position += 1;
            } else {
                break;
            }
        } else if position < source.len() {
            append_output(e, &mut output, &source[position..position + 1])?;
            position += 1;
        } else {
            break;
        }
        if anchor {
            break;
        }
    }
    append_output(e, &mut output, &source[position..])?;
    let string = e
        .runtime
        .heap
        .intern(&output)
        .map_err(|error| e.object_error(error))?;
    let count = e.box_length(count as u64)?;
    Ok(vec![string, count])
}

fn gmatch_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let source = checked_bytes(e, args, 1, "gmatch")?;
    let pattern = checked_bytes(e, args, 2, "gmatch")?;
    let version = e.runtime.module.header().version;
    let start = if version == Version::Lua54 {
        let index = optional_integer(e, args, 3, 1, "gmatch")?;
        (super::string_library::relative_start(index, source.len()) - 1)
            .min(source.len() as i128 + 1) as usize
    } else {
        0
    };
    let source = e
        .runtime
        .heap
        .intern(&source)
        .map_err(|error| e.object_error(error))?;
    let pattern = e
        .runtime
        .heap
        .intern(&pattern)
        .map_err(|error| e.object_error(error))?;
    let iterator = e
        .register_native(gmatch_next_callback::<E>)
        .map_err(|error| e.object_error(error))?;
    e.runtime
        .heap
        .set_native_roots(iterator, &[source, pattern])
        .map_err(|error| e.object_error(error))?;
    e.string_iterators.insert(
        iterator,
        StringIterator {
            source,
            pattern,
            next: start,
            last_end: None,
        },
    );
    Ok(vec![iterator])
}

fn gmatch_next_callback<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    _args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let callable = e
        .current_native_callable()
        .ok_or_else(|| e.object_error(RuntimeError::InvalidFrameState))?;
    let state = e
        .string_iterators
        .get(&callable)
        .copied()
        .ok_or_else(|| e.object_error(RuntimeError::InvalidHandle))?;
    let source = match e.runtime.heap.string(state.source) {
        Ok(bytes) => bytes.to_vec(),
        Err(error) => return Err(e.object_error(error)),
    };
    let mut pattern = match e.runtime.heap.string(state.pattern) {
        Ok(bytes) => bytes.to_vec(),
        Err(error) => return Err(e.object_error(error)),
    };
    let version = e.runtime.module.header().version;
    if version == Version::Lua51 || version.is_luajit() {
        pattern.truncate(
            pattern
                .iter()
                .position(|&byte| byte == 0)
                .unwrap_or(pattern.len()),
        );
    }
    let mut matcher = Matcher {
        source: &source,
        pattern: &pattern,
        class_fn: if version.is_luajit() {
            None
        } else {
            e.string_pattern_class
        },
        legacy: version == Version::Lua51,
        steps: 0,
    };
    let modern_empty = matches!(version, Version::Lua53 | Version::Lua54);
    for position in state.next..=source.len() {
        let found = matcher
            .match_at(position, 0, Vec::new(), 0)
            .map_err(|message| super::base::raise_text(e, message.as_bytes(), 1))?;
        if let Some((end, captures)) = found {
            if modern_empty && Some(end) == state.last_end {
                continue;
            }
            e.string_iterators.insert(
                callable,
                StringIterator {
                    next: if modern_empty || end > position {
                        end
                    } else {
                        end + 1
                    },
                    last_end: Some(end),
                    ..state
                },
            );
            return capture_values(e, &source, position, end, &captures);
        }
    }
    e.string_iterators.insert(
        callable,
        StringIterator {
            next: source.len() + 1,
            ..state
        },
    );
    Ok(Vec::new())
}

impl<E: ReferenceEnvironment> RuntimeEnvironment<'_, '_, E> {
    pub fn register_string_find(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(find_callback::<E>)
    }

    pub fn register_string_match(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(match_callback::<E>)
    }

    pub fn register_string_gsub(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(gsub_callback::<E>)
    }

    pub fn register_string_gmatch(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(gmatch_callback::<E>)
    }
}
