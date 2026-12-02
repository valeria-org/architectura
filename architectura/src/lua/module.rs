use flua::{Chunk, ChunkHeader, ChunkLimits, Code, Prototype};

use crate::lua::{LuaDecodeError, LuaFunction};

/// A borrowed Lua/LuaJIT binary chunk. Constants, debug data, source names and
/// capture descriptors remain available as typed inventories. Source lines are
/// reconstructed during admission; names and other debug records remain in the
/// original bytes. fLUA supplies prototypes and instruction words.
#[derive(Clone, Debug)]
pub struct LuaModule<'a> {
    chunk: Chunk<'a>,
    constants: Vec<crate::lua::LuaConstantPool<'a>>,
    captures: Vec<Vec<crate::lua::LuaCapture>>,
    debug: Vec<crate::lua::LuaDebugInfo>,
    parents: Vec<Option<usize>>,
}

impl<'a> LuaModule<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self, LuaDecodeError> {
        Self::parse_with_limits(bytes, ChunkLimits::default())
    }

    pub fn parse_with_limits(bytes: &'a [u8], limits: ChunkLimits) -> Result<Self, LuaDecodeError> {
        Self::parse_with_resource_limits(
            bytes,
            limits,
            &architectura_core::ResourceLimits::STANDARD,
        )
    }

    /// Apply independent chunk-structure and typed-inventory admission budgets.
    pub fn parse_with_resource_limits(
        bytes: &'a [u8],
        chunk_limits: ChunkLimits,
        limits: &architectura_core::ResourceLimits,
    ) -> Result<Self, LuaDecodeError> {
        limits
            .check(
                architectura_core::ResourceKind::InputBytes,
                bytes.len() as u64,
            )
            .map_err(LuaDecodeError::Limit)?;
        let chunk =
            Chunk::decode_with_limits(bytes, chunk_limits).map_err(LuaDecodeError::Chunk)?;
        let (constants, ends) = crate::lua::constants::inventory(&chunk, limits)?;
        let rows = constants
            .iter()
            .flat_map(|p| p.values.iter().chain(&p.numbers))
            .map(crate::lua::LuaConstant::inventory_rows)
            .sum();
        let strings = constants
            .iter()
            .flat_map(|p| p.values.iter().chain(&p.numbers))
            .map(crate::lua::LuaConstant::inventory_string_bytes)
            .sum();
        let captures = crate::lua::captures::inventory(&chunk, &ends, rows, strings, limits)?;
        let mut parents = vec![None; chunk.prototypes().len()];
        for (i, p) in chunk.prototypes().iter().enumerate() {
            for &child in p.children() {
                parents[child] = Some(i);
            }
        }
        Ok(Self {
            chunk,
            constants,
            captures: captures.captures,
            debug: captures.debug,
            parents,
        })
    }

    pub fn bytes(&self) -> &'a [u8] {
        self.chunk.original_bytes()
    }
    pub fn header(&self) -> &ChunkHeader {
        self.chunk.header()
    }
    pub fn prototypes(&self) -> &[Prototype<'a>] {
        self.chunk.prototypes()
    }
    pub fn root_index(&self) -> usize {
        self.chunk.root_index()
    }
    pub fn debug_info(&self, prototype: usize) -> Option<&crate::lua::LuaDebugInfo> {
        self.debug.get(prototype)
    }
    /// Look up an original, aligned serialized instruction address. Synthetic
    /// ASEM helpers must supply their `origin_address()` instead.
    pub fn source_location(
        &self,
        prototype: usize,
        origin: u64,
    ) -> Option<crate::lua::LuaSourceLocation<'a>> {
        let p = self.prototypes().get(prototype)?;
        let offset = origin.checked_sub(p.code_offset() as u64)?;
        if offset % 4 != 0 {
            return None;
        }
        let line = *self
            .debug
            .get(prototype)?
            .lines
            .get(usize::try_from(offset / 4).ok()?)?;
        Some(crate::lua::LuaSourceLocation {
            source: self.source_name(prototype),
            line,
        })
    }
    /// Resolve a prototype's binary source name, including inherited names.
    /// Missing/stripped names and invalid indices return None.
    pub fn source_name(&self, prototype: usize) -> Option<&'a [u8]> {
        self.prototypes().get(prototype)?;
        // 5.2 serializes source names after child prototypes. Resolve missing
        // child sources here as well as fLUA's earlier-header inheritance.
        let mut index = prototype;
        loop {
            if let Some(source) = self.prototypes()[index].source {
                return Some(source);
            }
            index = self.parents[index]?;
        }
    }
    pub fn chunk(&self) -> &Chunk<'a> {
        &self.chunk
    }
    pub fn constants(&self, index: usize) -> Option<&crate::lua::LuaConstantPool<'a>> {
        self.constants.get(index)
    }
    /// Serialized capture descriptors. Lua 5.1 instead stores captures after
    /// each CLOSURE instruction, so its prototype slice is empty.
    pub fn captures(&self, index: usize) -> Option<&[crate::lua::LuaCapture]> {
        self.captures.get(index).map(Vec::as_slice)
    }
    pub fn parent_index(&self, index: usize) -> Option<usize> {
        self.parents.get(index).copied().flatten()
    }

    /// Decode one prototype at its absolute chunk byte offset. Prototype
    /// indices are fLUA's inventory indices; use `root_index()` for the entry.
    /// Module admission already checks debug/container consistency. This
    /// pass additionally checks opcode operands, fixed frame windows, typed
    /// constants, companions and direct
    /// control destinations; see the README for remaining verifier boundaries.
    pub fn decode_function(&self, index: usize) -> Result<LuaFunction, LuaDecodeError> {
        self.decode_function_with_limits(index, &architectura_core::ResourceLimits::STANDARD)
    }

    pub fn decode_function_with_limits(
        &self,
        index: usize,
        limits: &architectura_core::ResourceLimits,
    ) -> Result<LuaFunction, LuaDecodeError> {
        let prototype = self
            .prototypes()
            .get(index)
            .ok_or_else(|| LuaDecodeError::invalid(0, "prototype index is out of range"))?;
        LuaFunction::from_prototype(self, index, prototype, limits)
    }

    /// Decode a captured LuaJIT prototype after restoring interpreter words
    /// from its trace start table. Prototype constants, captures and frame
    /// metadata are checked against the restored code.
    pub fn decode_function_restored(
        &self,
        index: usize,
        trace_starts: &[(u16, u32)],
    ) -> Result<LuaFunction, LuaDecodeError> {
        self.decode_function_restored_with_limits(
            index,
            trace_starts,
            &architectura_core::ResourceLimits::STANDARD,
        )
    }

    /// Resource-limited form of [`Self::decode_function_restored`].
    pub fn decode_function_restored_with_limits(
        &self,
        index: usize,
        trace_starts: &[(u16, u32)],
        limits: &architectura_core::ResourceLimits,
    ) -> Result<LuaFunction, LuaDecodeError> {
        let prototype = self
            .prototypes()
            .get(index)
            .ok_or_else(|| LuaDecodeError::invalid(0, "prototype index is out of range"))?;
        LuaFunction::from_prototype_restored(self, index, prototype, trace_starts, limits)
    }

    /// Decode a captured LuaJIT prototype after checking its separate live
    /// function-header word. Serialized chunks omit that word; `header_word`
    /// is the in-memory PC zero word, possibly patched to I/J form. A J header
    /// must name a saved original header in `trace_starts`.
    pub fn decode_function_restored_with_header(
        &self,
        index: usize,
        header_word: u32,
        trace_starts: &[(u16, u32)],
    ) -> Result<LuaFunction, LuaDecodeError> {
        self.decode_function_restored_with_header_and_limits(
            index,
            header_word,
            trace_starts,
            &architectura_core::ResourceLimits::STANDARD,
        )
    }

    /// Resource-limited form of [`Self::decode_function_restored_with_header`].
    pub fn decode_function_restored_with_header_and_limits(
        &self,
        index: usize,
        header_word: u32,
        trace_starts: &[(u16, u32)],
        limits: &architectura_core::ResourceLimits,
    ) -> Result<LuaFunction, LuaDecodeError> {
        let prototype = self
            .prototypes()
            .get(index)
            .ok_or_else(|| LuaDecodeError::invalid(0, "prototype index is out of range"))?;
        let version = self.header().version;
        let address = prototype.code_offset() as u64;
        if !version.is_luajit() {
            return Err(LuaDecodeError::invalid(
                address,
                "function-header restoration requires a LuaJIT dialect",
            ));
        }
        limits
            .check(
                architectura_core::ResourceKind::DecodeRows,
                trace_starts.len() as u64,
            )
            .map_err(LuaDecodeError::Limit)?;
        // LuaJIT's loader uses BC_NOT at PC zero to mark a dump whose FR2
        // frame convention differs from the current native build.
        if header_word == u32::from(Code::LjNot.op_code(version).unwrap().opcode) {
            return LuaFunction::from_prototype_restored(
                self,
                index,
                prototype,
                trace_starts,
                limits,
            );
        }
        let raw = flua::decode_word(version, header_word, address);
        let (base, interpreted, traced) = if prototype.is_vararg {
            (Code::LjFuncv, Code::LjIfuncv, Code::LjJfuncv)
        } else {
            (Code::LjFuncf, Code::LjIfuncf, Code::LjJfuncf)
        };
        if !matches!(raw.code(), code if code == base || code == interpreted || code == traced) {
            return Err(LuaDecodeError::invalid(
                address,
                "LuaJIT function header disagrees with prototype kind",
            ));
        }
        if raw.a() != Some(u32::from(prototype.max_stack_size)) {
            return Err(LuaDecodeError::invalid(
                address,
                "LuaJIT function header disagrees with prototype frame",
            ));
        }
        let original = u32::from(base.op_code(version).unwrap().opcode)
            | (u32::from(prototype.max_stack_size) << 8);
        if raw.code() == traced {
            let id = (header_word >> 16) as u16;
            if id == 0 {
                return Err(LuaDecodeError::invalid(
                    address,
                    "LuaJIT function header has zero trace ID",
                ));
            }
            let mut saved = trace_starts
                .iter()
                .filter(|(trace, _)| *trace == id)
                .map(|(_, word)| *word);
            let Some(word) = saved.next() else {
                return Err(LuaDecodeError::invalid(
                    address,
                    "missing LuaJIT function-header trace start word",
                ));
            };
            if saved.next().is_some() {
                return Err(LuaDecodeError::invalid(
                    address,
                    "duplicate LuaJIT trace start ID",
                ));
            }
            if word != original {
                return Err(LuaDecodeError::invalid(
                    address,
                    "LuaJIT function-header trace start word disagrees with prototype",
                ));
            }
            let start = prototype.code_offset();
            let body = &self.bytes()[start..start + prototype.instructions().len() * 4];
            for position in 0..prototype.instructions().len() {
                let bytes = &body[position * 4..position * 4 + 4];
                let word = match self.header().endianness {
                    flua::Endianness::Little => u32::from_le_bytes(bytes.try_into().unwrap()),
                    flua::Endianness::Big => u32::from_be_bytes(bytes.try_into().unwrap()),
                };
                let raw = flua::decode_word(version, word, start as u64 + position as u64 * 4);
                if matches!(raw.code(), Code::LjJforl | Code::LjJiterl | Code::LjJloop)
                    && raw.d() == Some(u32::from(id))
                {
                    return Err(LuaDecodeError::invalid(
                        raw.ip(),
                        "LuaJIT trace ID patches multiple start instructions",
                    ));
                }
            }
        } else if header_word != original
            && header_word
                != (u32::from(interpreted.op_code(version).unwrap().opcode)
                    | (u32::from(prototype.max_stack_size) << 8))
        {
            return Err(LuaDecodeError::invalid(
                address,
                "LuaJIT function header has unexpected operand bits",
            ));
        }
        LuaFunction::from_prototype_restored(self, index, prototype, trace_starts, limits)
    }
}
