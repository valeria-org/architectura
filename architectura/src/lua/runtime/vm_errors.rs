//! VM-owned error construction. Host failures never enter this mapping.
use super::*;
use crate::reference::{
    BitVector, EnvironmentError, MemoryEnvironment, ReferenceExecution, ReferenceTraceEvent,
};
use flua::Code;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VmErrorPolicy {
    /// Preserve architectural/model faults for analysis clients.
    #[default]
    ModelFaults,
    /// Supported standard Lua 5.1 binary64 VM errors.
    Lua51,
    /// Supported standard Lua 5.2 binary64 VM errors.
    Lua52,
    /// Supported standard Lua 5.3 i64/binary64 VM errors.
    Lua53,
    /// Construct Lua 5.4 VM strings and raise them through the value boundary.
    Lua54,
    /// Supported LuaJIT 2.1 interpreter VM errors. Native allocation, FFI,
    /// trace and full library/status policies remain separate requirements.
    LuaJit21,
}

#[derive(Clone, Copy)]
pub(super) enum ValueOrigin {
    Unknown,
    Register(u32),
    Upvalue(u32),
    Operand(u8),
}
type Name = (&'static [u8], Vec<u8>);
fn cstr(value: &[u8]) -> &[u8] {
    &value[..value.iter().position(|&c| c == 0).unwrap_or(value.len())]
}
pub(super) fn chunk_id(source: Option<&[u8]>, version: flua::Version) -> Vec<u8> {
    let Some(source) = source else {
        return b"?".to_vec();
    };
    if version.is_luajit() {
        return cstr(&match source.first() {
            Some(b'=') => source[1..].iter().take(59).copied().collect(),
            Some(b'@') if source.len() <= 60 => source[1..].to_vec(),
            Some(b'@') => [b"...".as_slice(), &source[source.len() - 56..]].concat(),
            _ => {
                let length = source
                    .iter()
                    .take(48)
                    .position(|&b| b < b' ')
                    .unwrap_or(source.len().min(48));
                let truncate = source.get(length).is_some_and(|&b| b != 0);
                let length = if truncate { length.min(45) } else { length };
                [
                    b"[string \"".as_slice(),
                    &source[..length],
                    if truncate { b"..." } else { b"" },
                    b"\"]",
                ]
                .concat()
            }
        })
        .to_vec();
    }
    let source = if version != flua::Version::Lua54 {
        cstr(source)
    } else {
        source
    };
    if version == flua::Version::Lua51 {
        return match source.first() {
            Some(b'=') => source[1..].iter().take(59).copied().collect(),
            Some(b'@') => {
                let name = &source[1..];
                let limit = 60 - (b" '...' ".len() + 1);
                if name.len() > limit {
                    [b"...".as_slice(), &name[name.len() - limit..]].concat()
                } else {
                    name.to_vec()
                }
            }
            _ => {
                let limit = 60 - (b" [string \"...\"] ".len() + 1);
                let length = source
                    .iter()
                    .position(|&b| matches!(b, b'\n' | b'\r'))
                    .unwrap_or(source.len())
                    .min(limit);
                [
                    b"[string \"".as_slice(),
                    &source[..length],
                    if length < source.len() { b"..." } else { b"" },
                    b"\"]",
                ]
                .concat()
            }
        };
    }
    let out = match source.first() {
        Some(b'=') => source[1..].iter().take(59).copied().collect(),
        Some(b'@') if source.len() <= 60 => source[1..].to_vec(),
        Some(b'@') => [b"...".as_slice(), &source[source.len() - 56..]].concat(),
        _ => {
            let newline = cstr(source).iter().position(|&c| c == b'\n');
            let short = source.len() < 45 && newline.is_none();
            let length = if short {
                source.len()
            } else {
                newline.unwrap_or(source.len()).min(45)
            };
            [
                b"[string \"".as_slice(),
                &source[..length],
                if short { b"" } else { b"..." },
                b"\"]",
            ]
            .concat()
        }
    };
    cstr(&out).to_vec()
}

impl<E: MemoryEnvironment> RuntimeEnvironment<'_, '_, E> {
    pub(super) fn vm_enabled(&self) -> bool {
        matches!(
            (self.vm_errors, self.runtime.module.header().version),
            (VmErrorPolicy::Lua51, flua::Version::Lua51)
                | (VmErrorPolicy::Lua52, flua::Version::Lua52)
                | (VmErrorPolicy::Lua53, flua::Version::Lua53)
                | (VmErrorPolicy::Lua54, flua::Version::Lua54)
                | (
                    VmErrorPolicy::LuaJit21,
                    flua::Version::LuaJit21 | flua::Version::LuaJit21BitOps
                )
        )
    }
    pub(super) fn vm_fail(&mut self, fallback: RuntimeError, message: &[u8]) -> EnvironmentError {
        if !self.vm_enabled() {
            return self.object_error(fallback);
        }
        let site = self.runtime.driver.as_ref().and_then(|d| d.error_site);
        let prefix = site
            .map(|s| {
                let line = self
                    .runtime
                    .module
                    .source_location(s.prototype, s.origin)
                    .map_or(
                        if self.runtime.module.header().version.is_luajit()
                            || matches!(
                                self.runtime.module.header().version,
                                flua::Version::Lua51 | flua::Version::Lua52
                            )
                        {
                            0
                        } else {
                            -1
                        },
                        |l| i64::from(l.line),
                    );
                [
                    chunk_id(
                        self.runtime.module.source_name(s.prototype).or_else(|| {
                            if !self.runtime.module.header().version.is_luajit() {
                                return None;
                            }
                            Some(match self.luajit_chunk_name.as_deref() {
                                Some(name) if name.first() != Some(&0x1b) => cstr(name),
                                _ => b"=?",
                            })
                        }),
                        self.runtime.module.header().version,
                    ),
                    format!(":{line}: ").into_bytes(),
                ]
                .concat()
            })
            .unwrap_or_default();
        if prefix
            .len()
            .checked_add(message.len())
            .is_none_or(|n| n > self.runtime.heap.limits.string_bytes)
        {
            return self.object_error(RuntimeError::StringLimit);
        }
        let mut text = prefix;
        text.extend_from_slice(message);
        match self.runtime.heap.intern(&text) {
            Ok(value) => {
                self.begin_raised_error();
                self.runtime.last_error = Some(fallback);
                EnvironmentError::architectural_fault_with_value(
                    LUA_RAISED_ERROR,
                    BitVector::from_u128(value, 128).unwrap(),
                )
            }
            Err(error) => self.object_error(error),
        }
    }
    pub(super) fn vm_type_name(&self, value: u128) -> Vec<u8> {
        if value >> 64 == 5
            && matches!(
                self.runtime.module.header().version,
                flua::Version::Lua53 | flua::Version::Lua54
            )
            && let Ok(name) = self.runtime.heap.metamethod(value, b"__name")
            && let Ok(bytes) = self.runtime.heap.string(name)
        {
            return cstr(bytes).to_vec();
        }
        match value >> 64 {
            0 => b"nil".as_slice(),
            1 => b"boolean",
            2 | 3 => b"number",
            4 => b"string",
            5 => b"table",
            6 | 7 => b"function",
            8 => b"cdata",
            10 => b"thread",
            _ => b"userdata",
        }
        .to_vec()
    }
    fn vm_instruction(&self) -> Option<(driver::ErrorSite, usize, flua::Instruction)> {
        let site = self.runtime.driver.as_ref()?.error_site?;
        let p = &self.runtime.module.prototypes()[site.prototype];
        let pc = usize::try_from((site.origin.checked_sub(p.code_offset() as u64)?) / 4).ok()?;
        Some((site, pc, *p.instructions().get(pc)?))
    }
    fn vm_operation(&self) -> Option<(driver::ErrorSite, usize, flua::Instruction)> {
        let (mut site, mut pc, mut instruction) = self.vm_instruction()?;
        if let Some(next) = self.runtime.module.prototypes()[site.prototype]
            .instructions()
            .get(pc + 1)
            .filter(|n| matches!(n.code(), Code::Mmbin | Code::Mmbini | Code::Mmbink))
        {
            instruction = *next;
            pc += 1;
            site.origin += 4;
        }
        Some((site, pc, instruction))
    }
    fn vm_operator_fail(&mut self, fallback: RuntimeError, message: &[u8]) -> EnvironmentError {
        let site = self.vm_operation().map(|(s, _, _)| s);
        let saved = self
            .runtime
            .driver
            .as_mut()
            .map(|d| std::mem::replace(&mut d.error_site, site));
        let error = self.vm_fail(fallback, message);
        if let Some(saved) = saved {
            self.runtime.driver.as_mut().unwrap().error_site = saved;
        }
        error
    }
    fn constant_name(&self, prototype: usize, index: u32) -> Vec<u8> {
        match self
            .runtime
            .module
            .constants(prototype)
            .and_then(|p| p.values.get(index as usize))
        {
            Some(LuaConstant::String(name)) => cstr(name).to_vec(),
            _ => b"?".to_vec(),
        }
    }
    fn upvalue_name(&self, prototype: usize, index: u32) -> Vec<u8> {
        self.runtime
            .module
            .debug_info(prototype)
            .and_then(|d| d.upvalue_name(index))
            .map_or_else(|| b"?".to_vec(), |s| cstr(s).to_vec())
    }
    fn definition(&self, prototype: usize, mut end: usize, register: u32) -> Option<usize> {
        if self.runtime.module.header().version == flua::Version::Lua51 {
            return self.definition51(prototype, end, register);
        }
        let code = self.runtime.module.prototypes()[prototype].instructions();
        if matches!(
            code.get(end).map(|i| i.code()),
            Some(Code::Mmbin | Code::Mmbini | Code::Mmbink)
        ) {
            end = end.saturating_sub(1);
        }
        let mut barrier = 0i64;
        let mut definition = None;
        for (pc, i) in code.iter().enumerate().take(end) {
            let a = i.a().unwrap_or(0);
            let writes = match i.code() {
                Code::Jmp => {
                    let dest = pc as i64 + 1 + i64::from(i.sj().or_else(|| i.sbx()).unwrap());
                    if dest <= end as i64 {
                        barrier = barrier.max(dest);
                    }
                    false
                }
                Code::Loadnil => (a..=a + i.b().unwrap()).contains(&register),
                Code::Test if i.version() == flua::Version::Lua52 => register == a,
                Code::Call | Code::Tailcall => register >= a,
                Code::Tforcall => register >= a + 2,
                Code::Setupval
                | Code::Settabup
                | Code::Settable
                | Code::Seti
                | Code::Setfield
                | Code::Mmbin
                | Code::Mmbini
                | Code::Mmbink
                | Code::Close
                | Code::Tbc
                | Code::Eq
                | Code::Lt
                | Code::Le
                | Code::Eqk
                | Code::Eqi
                | Code::Lti
                | Code::Lei
                | Code::Gti
                | Code::Gei
                | Code::Test
                | Code::Return
                | Code::Return0
                | Code::Return1
                | Code::Tforprep
                | Code::Setlist
                | Code::Extraarg
                | Code::Setglobal => false,
                _ => a == register,
            };
            if writes {
                definition = (pc as i64 >= barrier).then_some(pc);
            }
        }
        definition
    }
    fn definition51(&self, prototype: usize, end: usize, register: u32) -> Option<usize> {
        let code = self.runtime.module.prototypes()[prototype].instructions();
        let mut pc = 0;
        let mut last = None;
        while pc < end {
            let i = &code[pc];
            let a = i.a().unwrap_or(0);
            let writes = match i.code() {
                Code::Loadnil => (a..=i.b().unwrap()).contains(&register),
                Code::SelfOp => register == a || register == a + 1,
                Code::Call | Code::Tailcall => register >= a,
                Code::Tforloop => register >= a + 2,
                Code::Setupval
                | Code::Setglobal
                | Code::Settable
                | Code::Jmp
                | Code::Eq
                | Code::Lt
                | Code::Le
                | Code::Test
                | Code::Return
                | Code::Setlist
                | Code::Close => false,
                _ => register == a,
            };
            if writes {
                last = Some(pc);
            }
            match i.code() {
                Code::Jmp | Code::Forprep | Code::Forloop => {
                    let next = pc as i64 + 1 + i64::from(i.sbx().unwrap());
                    if next > pc as i64 && next <= end as i64 {
                        pc = next as usize;
                        continue;
                    }
                }
                Code::Closure => {
                    let p = &self.runtime.module.prototypes()[prototype];
                    pc += self.runtime.module.prototypes()[p.children()[i.bx().unwrap() as usize]]
                        .upvalue_count as usize;
                }
                Code::Setlist if i.c() == Some(0) => pc += 1,
                _ => (),
            }
            pc += 1;
        }
        last
    }
    fn basic_name(
        &self,
        prototype: usize,
        pc: usize,
        register: u32,
    ) -> (Option<Name>, Option<usize>) {
        if let Some(name) = self
            .runtime
            .module
            .debug_info(prototype)
            .and_then(|d| d.local_name(register, pc as u32))
        {
            return (Some((b"local", cstr(name).to_vec())), None);
        }
        let Some(at) = self.definition(prototype, pc, register) else {
            return (None, None);
        };
        let code = self.runtime.module.prototypes()[prototype].instructions();
        let i = &code[at];
        let name = match i.code() {
            Code::Move if i.b().unwrap() < i.a().unwrap() => {
                return self.basic_name(
                    prototype,
                    if i.version() == flua::Version::Lua51 {
                        pc
                    } else {
                        at
                    },
                    i.b().unwrap(),
                )
            }
            Code::Getupval => Some((
                b"upvalue".as_slice(),
                self.upvalue_name(prototype, i.b().unwrap()),
            )),
            Code::Getglobal => Some((
                b"global".as_slice(),
                self.constant_name(prototype, i.bx().unwrap()),
            )),
            Code::Loadk | Code::Loadkx if i.version() != flua::Version::Lua51 => {
                let k = if i.code() == Code::Loadk {
                    i.bx().unwrap()
                } else {
                    code[at + 1].ax().unwrap()
                };
                if matches!(
                    self.runtime
                        .module
                        .constants(prototype)
                        .and_then(|p| p.values.get(k as usize)),
                    Some(LuaConstant::String(_))
                ) {
                    Some((b"constant".as_slice(), self.constant_name(prototype, k)))
                } else {
                    None
                }
            }
            _ => None,
        };
        (name, Some(at))
    }
    fn register_key_name(&self, prototype: usize, pc: usize, register: u32) -> Vec<u8> {
        self.basic_name(prototype, pc, register)
            .0
            .filter(|(k, _)| *k == b"constant")
            .map_or_else(|| b"?".to_vec(), |(_, n)| n)
    }
    fn key_name(&self, prototype: usize, pc: usize, i: &flua::Instruction) -> Vec<u8> {
        match crate::lua::normalize::semantic_operand(i, 2) {
            flua::Operand::Constant(k) | flua::Operand::StringConstant(k) => {
                self.constant_name(prototype, k)
            }
            flua::Operand::Register(r) if i.version() != flua::Version::Lua51 => {
                self.register_key_name(prototype, pc, r)
            }
            _ => b"?".to_vec(),
        }
    }
    fn object_name(&self, prototype: usize, pc: usize, register: u32) -> Option<Name> {
        if self.runtime.module.header().version.is_luajit() {
            return self.jit_object_name(prototype, pc, register);
        }
        let (name, at) = self.basic_name(prototype, pc, register);
        if name.is_some() {
            return name;
        }
        let at = at?;
        let i = &self.runtime.module.prototypes()[prototype].instructions()[at];
        let (kind, name) = match i.code() {
            Code::Geti => (b"field".as_slice(), b"integer index".to_vec()),
            Code::Gettabup | Code::Getfield | Code::Gettable => {
                let name = if i.version() != flua::Version::Lua54 || i.code() == Code::Gettable {
                    self.key_name(prototype, at, i)
                } else {
                    self.constant_name(prototype, i.c().unwrap())
                };
                let env = if i.code() == Code::Gettabup {
                    self.upvalue_name(prototype, i.b().unwrap()) == b"_ENV"
                } else if i.version() != flua::Version::Lua54 {
                    self.runtime
                        .module
                        .debug_info(prototype)
                        .and_then(|d| d.local_name(i.b().unwrap(), at as u32))
                        == Some(b"_ENV".as_slice())
                } else {
                    self.basic_name(prototype, at, i.b().unwrap())
                        .0
                        .is_some_and(|(k, n)| matches!(k, b"local" | b"upvalue") && n == b"_ENV")
                };
                (if env { b"global".as_slice() } else { b"field" }, name)
            }
            Code::SelfOp => (
                b"method".as_slice(),
                if i.version() != flua::Version::Lua54 {
                    self.key_name(prototype, at, i)
                } else if i.k().unwrap() {
                    self.constant_name(prototype, i.c().unwrap())
                } else {
                    self.register_key_name(prototype, at, i.c().unwrap())
                },
            ),
            _ => return None,
        };
        Some((kind, name))
    }
    fn jit_object_name(&self, prototype: usize, mut pc: usize, mut register: u32) -> Option<Name> {
        let code = self.runtime.module.prototypes()[prototype].instructions();
        // LuaJIT scans backward without PUC jump barriers. A MOVE restarts
        // name lookup at its own PC; base-mode instructions invalidate ranges.
        'search: loop {
            if let Some(name) = self
                .runtime
                .module
                .debug_info(prototype)?
                .local_name(register, pc as u32)
            {
                return Some((b"local", cstr(name).to_vec()));
            }
            while pc > 0 {
                pc -= 1;
                let i = &code[pc];
                let a = i.a().unwrap_or(0);
                let base = matches!(
                    i.code(),
                    Code::LjKnil
                        | Code::LjTsetm
                        | Code::LjCall
                        | Code::LjCallm
                        | Code::LjCallt
                        | Code::LjCallmt
                        | Code::LjIterc
                        | Code::LjItern
                        | Code::LjVarg
                        | Code::LjIsnext
                        | Code::LjRetm
                        | Code::LjFori
                        | Code::LjJfori
                        | Code::LjForl
                        | Code::LjIforl
                        | Code::LjJforl
                        | Code::LjIterl
                        | Code::LjIiterl
                        | Code::LjJiterl
                );
                if base && register >= a && (i.code() != Code::LjKnil || register <= i.d().unwrap())
                {
                    return None;
                }
                let dst = matches!(
                    i.code(),
                    Code::LjIstc
                        | Code::LjIsfc
                        | Code::LjMov
                        | Code::LjNot
                        | Code::LjUnm
                        | Code::LjLen
                        | Code::LjAddvn
                        | Code::LjSubvn
                        | Code::LjMulvn
                        | Code::LjDivvn
                        | Code::LjModvn
                        | Code::LjAddnv
                        | Code::LjSubnv
                        | Code::LjMulnv
                        | Code::LjDivnv
                        | Code::LjModnv
                        | Code::LjAddvv
                        | Code::LjSubvv
                        | Code::LjMulvv
                        | Code::LjDivvv
                        | Code::LjModvv
                        | Code::LjPow
                        | Code::LjCat
                        | Code::LjKstr
                        | Code::LjKcdata
                        | Code::LjKshort
                        | Code::LjKnum
                        | Code::LjKpri
                        | Code::LjUget
                        | Code::LjFnew
                        | Code::LjTnew
                        | Code::LjTdup
                        | Code::LjGget
                        | Code::LjTgetv
                        | Code::LjTgets
                        | Code::LjTgetb
                        | Code::LjTgetr
                        | Code::LjBnot
                        | Code::LjBand
                        | Code::LjBor
                        | Code::LjBxor
                        | Code::LjBshl
                        | Code::LjBshr
                        | Code::LjBsar
                );
                if !dst || a != register {
                    continue;
                }
                return match i.code() {
                    Code::LjMov => {
                        register = i.d().unwrap();
                        continue 'search;
                    }
                    Code::LjGget => {
                        Some((b"global", self.constant_name(prototype, i.d().unwrap())))
                    }
                    Code::LjUget => Some((
                        b"upvalue",
                        self.runtime
                            .module
                            .debug_info(prototype)?
                            .upvalue_name(i.d().unwrap())
                            .map_or_else(Vec::new, |n| cstr(n).to_vec()),
                    )),
                    Code::LjTgets => {
                        let method = pc.checked_sub(1).map(|p| code[p]).is_some_and(|prior| {
                            prior.code() == Code::LjMov
                                && prior.a()
                                    == Some(
                                        a + 1
                                            + u32::from(
                                                self.runtime.module.header().flags & 8 != 0,
                                            ),
                                    )
                                && prior.d() == i.b()
                        });
                        Some((
                            if method {
                                b"method".as_slice()
                            } else {
                                b"field"
                            },
                            self.constant_name(prototype, i.c().unwrap()),
                        ))
                    }
                    _ => None,
                };
            }
            return None;
        }
    }
    pub(super) fn vm_operand(&self, side: u8) -> ValueOrigin {
        let Some((_, _, i)) = self.vm_operation() else {
            return ValueOrigin::Unknown;
        };
        let source = match i.code() {
            Code::Mmbin => Some(if side == 0 {
                i.a().unwrap()
            } else {
                i.b().unwrap()
            }),
            Code::Mmbini | Code::Mmbink => {
                if (side == 0) != i.k().unwrap() {
                    i.a()
                } else {
                    None
                }
            }
            Code::Unm | Code::Bnot | Code::Len => i.b(),
            Code::LjUnm | Code::LjLen | Code::LjBnot => i.d(),
            Code::LjTgetv
            | Code::LjTgets
            | Code::LjTgetb
            | Code::LjTgetr
            | Code::LjTsetv
            | Code::LjTsets
            | Code::LjTsetb
            | Code::LjTsetr => i.b(),
            Code::LjAddnv | Code::LjSubnv | Code::LjMulnv | Code::LjDivnv | Code::LjModnv => {
                if side == 0 {
                    None
                } else {
                    i.b()
                }
            }
            Code::Gettable | Code::Getfield | Code::Geti | Code::SelfOp => i.b(),
            Code::Settable | Code::Setfield | Code::Seti => i.a(),
            Code::Gettabup => return ValueOrigin::Upvalue(i.b().unwrap()),
            Code::Settabup => return ValueOrigin::Upvalue(i.a().unwrap()),
            _ => match crate::lua::normalize::semantic_operand(&i, if side == 0 { 1 } else { 2 }) {
                flua::Operand::Register(r) => Some(r),
                _ => None,
            },
        };
        source.map_or(ValueOrigin::Unknown, ValueOrigin::Register)
    }
    fn variable_name(&self, origin: ValueOrigin) -> Option<Name> {
        let (site, pc, _) = self.vm_operation()?;
        match origin {
            ValueOrigin::Operand(side) => self.variable_name(self.vm_operand(side)),
            ValueOrigin::Register(r) => self.object_name(site.prototype, pc, r),
            ValueOrigin::Upvalue(u) => {
                Some((b"upvalue".as_slice(), self.upvalue_name(site.prototype, u)))
            }
            ValueOrigin::Unknown => None,
        }
    }
    fn variable_info(&self, origin: ValueOrigin) -> Vec<u8> {
        let name = self.variable_name(origin);
        name.map_or_else(Vec::new, |(kind, name)| {
            [b" (".as_slice(), kind, b" '", &name, b"')"].concat()
        })
    }
    pub(super) fn vm_type_error(
        &mut self,
        fallback: RuntimeError,
        value: u128,
        op: &[u8],
        origin: ValueOrigin,
    ) -> EnvironmentError {
        if !self.vm_enabled() {
            return self.object_error(fallback);
        }
        if (self.runtime.module.header().version.is_luajit()
            || matches!(
                self.runtime.module.header().version,
                flua::Version::Lua51 | flua::Version::Lua52
            ))
            && let Some((kind, name)) = self.variable_name(origin)
        {
            let message = [
                b"attempt to ".as_slice(),
                op,
                b" ",
                kind,
                b" '",
                &name,
                b"' (a ",
                &self.vm_type_name(value),
                b" value)",
            ]
            .concat();
            return self.vm_operator_fail(fallback, &message);
        }
        let message = [
            b"attempt to ".as_slice(),
            op,
            b" a ",
            &self.vm_type_name(value),
            b" value",
            &self.variable_info(origin),
        ]
        .concat();
        self.vm_operator_fail(fallback, &message)
    }
    pub(super) fn vm_call_error(&mut self, value: u128) -> EnvironmentError {
        if !self.vm_enabled() {
            return self.object_error(RuntimeError::TypeError);
        }
        if self.runtime.module.header().version.is_luajit()
            && self.vm_instruction().is_some_and(|(_, _, i)| {
                !matches!(
                    i.code(),
                    Code::LjCall
                        | Code::LjCallm
                        | Code::LjCallt
                        | Code::LjCallmt
                        | Code::LjIterc
                        | Code::LjItern
                )
            })
        {
            // A failing metamethod call uses LuaJIT's dummy C frame. It has
            // neither a Lua slot name nor an inherited source location.
            let saved = self.runtime.driver.as_mut().unwrap().error_site.take();
            let error = self.vm_type_error(
                RuntimeError::TypeError,
                value,
                b"call",
                ValueOrigin::Unknown,
            );
            self.runtime.driver.as_mut().unwrap().error_site = saved;
            return error;
        }
        if self.runtime.module.header().version != flua::Version::Lua54 {
            let origin = self
                .vm_instruction()
                .filter(|(_, _, i)| {
                    matches!(
                        i.code(),
                        Code::Call
                            | Code::Tailcall
                            | Code::LjCall
                            | Code::LjCallm
                            | Code::LjCallt
                            | Code::LjCallmt
                    )
                })
                .map_or(ValueOrigin::Unknown, |(_, _, i)| {
                    ValueOrigin::Register(i.a().unwrap())
                });
            return self.vm_type_error(RuntimeError::TypeError, value, b"call", origin);
        }
        let name = self.vm_operation().and_then(|(site, pc, i)| {
            let method = match i.code() {
                Code::Call | Code::Tailcall => {
                    return self.object_name(site.prototype, pc, i.a().unwrap())
                }
                Code::Tforcall => {
                    return Some((b"for iterator".as_slice(), b"for iterator".to_vec()))
                }
                Code::Gettable | Code::Getfield | Code::Geti | Code::Gettabup | Code::SelfOp => {
                    b"index".as_slice()
                }
                Code::Settable | Code::Setfield | Code::Seti | Code::Settabup => b"newindex",
                Code::Close | Code::Return => b"close",
                Code::Len => b"len",
                Code::Concat => b"concat",
                Code::Eq => b"eq",
                Code::Lt | Code::Lti | Code::Gti => b"lt",
                Code::Le | Code::Lei | Code::Gei => b"le",
                Code::Unm => b"unm",
                Code::Bnot => b"bnot",
                Code::Mmbin | Code::Mmbini | Code::Mmbink => [
                    b"add".as_slice(),
                    b"sub",
                    b"mul",
                    b"mod",
                    b"pow",
                    b"div",
                    b"idiv",
                    b"band",
                    b"bor",
                    b"bxor",
                    b"shl",
                    b"shr",
                    b"unm",
                    b"bnot",
                ]
                .get(i.c()?.checked_sub(6)? as usize)
                .copied()?,
                _ => return None,
            };
            Some((b"metamethod".as_slice(), method.to_vec()))
        });
        let extra = name.map_or_else(Vec::new, |(k, n)| {
            [b" (".as_slice(), k, b" '", &n, b"')"].concat()
        });
        let message = [
            b"attempt to call a ".as_slice(),
            &self.vm_type_name(value),
            b" value",
            &extra,
        ]
        .concat();
        self.vm_operator_fail(RuntimeError::TypeError, &message)
    }
    pub(super) fn vm_nonclosable(
        &mut self,
        frame: u64,
        prototype: usize,
        slot: u32,
    ) -> EnvironmentError {
        let name = self
            .vm_instruction()
            .filter(|(s, _, _)| s.frame == frame && s.prototype == prototype)
            .and_then(|(_, pc, _)| {
                self.runtime
                    .module
                    .debug_info(prototype)?
                    .local_name(slot, pc as u32)
            })
            .unwrap_or(b"(temporary)");
        let text = [
            b"variable '".as_slice(),
            cstr(name),
            b"' got a non-closable value",
        ]
        .concat();
        self.vm_fail(RuntimeError::NonClosableValue, &text)
    }
    pub(super) fn vm_key_error(&mut self, error: RuntimeError, key: u128) -> EnvironmentError {
        if error != RuntimeError::InvalidKey {
            return self.object_error(error);
        }
        self.vm_fail(
            error,
            if key == 0 {
                b"table index is nil"
            } else {
                b"table index is NaN"
            },
        )
    }
    pub(super) fn vm_order_error(&mut self, left: u128, right: u128) -> EnvironmentError {
        let a = self.vm_type_name(left);
        let b = self.vm_type_name(right);
        let text = if a == b {
            [b"attempt to compare two ".as_slice(), &a, b" values"].concat()
        } else {
            [b"attempt to compare ".as_slice(), &a, b" with ", &b].concat()
        };
        self.vm_fail(RuntimeError::OrderError, &text)
    }
    pub(super) fn vm_for_error(&mut self, parameter: usize, value: u128) -> EnvironmentError {
        if self.runtime.module.header().version != flua::Version::Lua54 {
            return self.vm_fail(
                [
                    RuntimeError::ForInitialError,
                    RuntimeError::ForLimitError,
                    RuntimeError::ForStepError,
                ][parameter]
                    .clone(),
                &[
                    b"'for' ".as_slice(),
                    [b"initial value".as_slice(), b"limit", b"step"][parameter],
                    b" must be a number",
                ]
                .concat(),
            );
        }
        let text = [
            b"bad 'for' ".as_slice(),
            [b"initial value".as_slice(), b"limit", b"step"][parameter],
            b" (number expected, got ",
            &self.vm_type_name(value),
            b")",
        ]
        .concat();
        self.vm_fail(
            [
                RuntimeError::ForInitialError,
                RuntimeError::ForLimitError,
                RuntimeError::ForStepError,
            ][parameter]
                .clone(),
            &text,
        )
    }
    pub(super) fn vm_index_loop(&mut self, set: bool) -> EnvironmentError {
        let legacy = self.runtime.module.header().version.is_luajit()
            || matches!(
                self.runtime.module.header().version,
                flua::Version::Lua51 | flua::Version::Lua52
            );
        self.vm_fail(
            if set {
                RuntimeError::NewIndexChainLoop
            } else {
                RuntimeError::IndexChainLoop
            },
            match (legacy, set) {
                (true, false) => b"loop in gettable",
                (true, true) => b"loop in settable",
                (false, false) => b"'__index' chain too long; possible loop",
                (false, true) => b"'__newindex' chain too long; possible loop",
            },
        )
    }
    pub(super) fn vm_integer_error(&mut self, origin: ValueOrigin) -> EnvironmentError {
        self.vm_operator_fail(
            RuntimeError::IntegerRepresentationError,
            &[
                b"number".as_slice(),
                &self.variable_info(origin),
                b" has no integer representation",
            ]
            .concat(),
        )
    }
    pub(super) fn vm_instruction_error(
        &mut self,
        execution: &ReferenceExecution,
    ) -> EnvironmentError {
        let code = self.vm_instruction().map(|(_, _, i)| i.code());
        self.vm_execution_error(execution, code)
    }
    pub(super) fn vm_execution_error(
        &mut self,
        execution: &ReferenceExecution,
        code: Option<Code>,
    ) -> EnvironmentError {
        let error = errors::execution_error(execution);
        if !self.vm_enabled() {
            return error;
        }
        let Some(kind) = execution.trace.iter().find_map(|event| match event {
            ReferenceTraceEvent::GuardedFault {
                kind, taken: true, ..
            } => Some(*kind),
            _ => None,
        }) else {
            return error;
        };
        if kind == architectura_core::FaultKind::software("LUA_INTEGER_DIVIDE_BY_ZERO") {
            let modulo = matches!(code, Some(Code::Mod | Code::Modk));
            return self.vm_fail(
                RuntimeError::ArithmeticError,
                if modulo {
                    b"attempt to perform 'n%0'"
                } else {
                    b"attempt to divide by zero"
                },
            );
        }
        if kind == architectura_core::FaultKind::software("LUA_FOR_STEP_ZERO") {
            return self.vm_fail(RuntimeError::ForStepError, b"'for' step is zero");
        }
        error
    }

    pub(super) fn vm_string_arithmetic_error(
        &mut self,
        left: u128,
        right: u128,
        operation: &[u8],
    ) -> EnvironmentError {
        // luaL_typename uses base Lua types, unlike luaT_objtypename's __name.
        let type_name = |v: u128| match v >> 64 {
            0 => b"nil".as_slice(),
            1 => b"boolean",
            2 | 3 => b"number",
            4 => b"string",
            5 => b"table",
            _ => b"function",
        };
        let text = [
            b"attempt to ".as_slice(),
            operation,
            b" a '",
            type_name(left),
            b"' with a '",
            type_name(right),
            b"'",
        ]
        .concat();
        // luaL_error adds only the immediate caller's positive source line.
        // A native caller does not borrow an older Lua frame's location.
        let parent = self
            .runtime
            .driver
            .as_ref()
            .and_then(|d| d.library_error_caller());
        let saved = self
            .runtime
            .driver
            .as_mut()
            .map(|d| std::mem::replace(&mut d.error_site, parent));
        let parent = self.vm_operation().map(|(s, _, _)| s).filter(|s| {
            self.runtime
                .module
                .source_location(s.prototype, s.origin)
                .is_some_and(|l| l.line > 0)
        });
        if let Some(d) = self.runtime.driver.as_mut() {
            d.error_site = parent;
        }
        let error = self.vm_fail(RuntimeError::ArithmeticError, &text);
        if let Some(saved) = saved {
            self.runtime.driver.as_mut().unwrap().error_site = saved;
        }
        error
    }
}
