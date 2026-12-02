//! Adapt fWASM's validated module inventory to Architectura's lifting API.

use crate::wasm::{wasmparser, WasmDecodeError, WasmValueType};
use std::ops::Range;

pub use fwasm::{
    WasmCustomSection, WasmDataKind, WasmDataSegment, WasmElementKind, WasmElementSegment,
    WasmExport, WasmExternalType, WasmFeatures, WasmImport, WasmNames, WasmProposal,
    WasmSectionInfo,
};

/// A function signature in the module type index space.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WasmFuncType {
    params: Vec<WasmValueType>,
    results: Vec<WasmValueType>,
}

impl WasmFuncType {
    pub fn new(params: Vec<WasmValueType>, results: Vec<WasmValueType>) -> Self {
        Self { params, results }
    }

    pub fn params(&self) -> &[WasmValueType] {
        &self.params
    }

    pub fn results(&self) -> &[WasmValueType] {
        &self.results
    }
}

/// A GC field type retained in the module type graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WasmFieldType {
    PackedI8,
    PackedI16,
    Value(WasmValueType),
}

/// A type definition, including non-function GC types.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WasmTypeDef {
    Func(WasmFuncType),
    Struct {
        fields: Vec<WasmFieldType>,
        shared: bool,
    },
    Array {
        element: WasmFieldType,
        shared: bool,
    },
    Continuation {
        type_index: u32,
        shared: bool,
    },
}

/// Function index-space entry. Imported functions have no body range.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WasmFunctionInfo {
    pub index: u32,
    pub type_index: u32,
    pub locals: Vec<WasmValueType>,
    body_range: Option<Range<usize>>,
}

impl WasmFunctionInfo {
    pub fn is_imported(&self) -> bool {
        self.body_range.is_none()
    }

    pub fn body_range(&self) -> Option<Range<usize>> {
        self.body_range.clone()
    }
}

/// A core module validated and decoded by fWASM.
#[derive(Clone, Debug)]
pub struct WasmModule {
    inner: fwasm::WasmModule,
    types: Vec<WasmTypeDef>,
    functions: Vec<WasmFunctionInfo>,
}

impl WasmModule {
    pub fn parse(bytes: &[u8]) -> Result<Self, WasmDecodeError> {
        Self::parse_with_features(bytes, WasmFeatures::default())
    }

    pub fn parse_with_features(
        bytes: &[u8],
        features: WasmFeatures,
    ) -> Result<Self, WasmDecodeError> {
        let inner = fwasm::WasmModule::parse_with_features(bytes, features)
            .map_err(|error| WasmDecodeError::module(error.to_string()))?;
        let types = inner.types().iter().map(type_def).collect();
        let functions = inner
            .functions()
            .iter()
            .map(|info| WasmFunctionInfo {
                index: info.index,
                type_index: info.type_index,
                locals: info.locals.iter().copied().map(value_type).collect(),
                body_range: info.body_range(),
            })
            .collect();
        Ok(Self {
            inner,
            types,
            functions,
        })
    }

    pub fn bytes(&self) -> &[u8] {
        self.inner.bytes()
    }

    pub fn features(&self) -> WasmFeatures {
        self.inner.features()
    }

    pub fn types(&self) -> &[WasmTypeDef] {
        &self.types
    }

    pub fn function_type(&self, index: u32) -> Option<&WasmFuncType> {
        match self.types.get(index as usize) {
            Some(WasmTypeDef::Func(signature)) => Some(signature),
            _ => None,
        }
    }

    pub fn imports(&self) -> &[WasmImport] {
        self.inner.imports()
    }

    pub fn functions(&self) -> &[WasmFunctionInfo] {
        &self.functions
    }

    pub fn function(&self, index: u32) -> Option<&WasmFunctionInfo> {
        self.functions.get(index as usize)
    }

    pub fn tables(&self) -> &[wasmparser::TableType] {
        self.inner.tables()
    }

    pub fn memories(&self) -> &[wasmparser::MemoryType] {
        self.inner.memories()
    }

    pub fn globals(&self) -> &[wasmparser::GlobalType] {
        self.inner.globals()
    }

    pub fn tags(&self) -> &[wasmparser::TagType] {
        self.inner.tags()
    }

    pub fn exports(&self) -> &[WasmExport] {
        self.inner.exports()
    }

    pub fn start(&self) -> Option<u32> {
        self.inner.start()
    }

    pub fn elements(&self) -> &[WasmElementSegment] {
        self.inner.elements()
    }

    pub fn data(&self) -> &[WasmDataSegment] {
        self.inner.data()
    }

    /// Every section, standard and custom, in declaration order.
    pub fn sections(&self) -> &[WasmSectionInfo] {
        self.inner.sections()
    }

    /// Every custom section, in the order the module declares them.
    pub fn custom_sections(&self) -> &[WasmCustomSection] {
        self.inner.custom_sections()
    }

    /// The named custom section, when the module has one. A module may repeat
    /// a custom-section name; this returns the first.
    pub fn custom_section(&self, name: &str) -> Option<&WasmCustomSection> {
        self.inner.custom_sections().iter().find(|s| s.name == name)
    }

    /// The resolved `name` custom section. Empty when the module has none.
    pub fn names(&self) -> &WasmNames {
        self.inner.names()
    }

    /// The `name`-section name of a function in the whole function index
    /// space (imports first), when the module names it.
    pub fn function_name(&self, index: u32) -> Option<&str> {
        self.inner.names().functions.get(&index).map(String::as_str)
    }

    /// One local's name. `local` indexes parameters first, then declared
    /// locals — the same numbering the function's instructions use.
    pub fn local_name(&self, function: u32, local: u32) -> Option<&str> {
        self.inner
            .names()
            .locals
            .get(&function)
            .and_then(|m| m.get(&local))
            .map(String::as_str)
    }

    /// A global's `name`-section name, when the module names it.
    pub fn global_name(&self, index: u32) -> Option<&str> {
        self.inner.names().globals.get(&index).map(String::as_str)
    }

    /// Retain fWASM's validated operator ranges, arities, and block signatures.
    pub fn function_body(&self, index: u32) -> Result<WasmFunctionBody, WasmDecodeError> {
        let body = self
            .inner
            .function_body(index)
            .map_err(|error| WasmDecodeError::module(error.to_string()))?;
        Ok(WasmFunctionBody {
            function_index: body.function_index,
            type_index: body.type_index,
            locals: body.locals.into_iter().map(value_type).collect(),
            expression_start: body.expression_start,
            expression: body.expression,
            operators: body
                .operators
                .into_iter()
                .map(|operator| WasmOperator {
                    mnemonic: WasmOperatorMnemonic(camel_to_wasm_name(
                        operator.mnemonic().as_str(),
                    )),
                    offset: operator.offset,
                    byte_len: operator.byte_len,
                    raw: operator.raw,
                    stack_inputs: operator.stack_inputs,
                    stack_outputs: operator.stack_outputs,
                    block_params: operator.block_params.into_iter().map(value_type).collect(),
                    result_types: operator.result_types.into_iter().map(value_type).collect(),
                })
                .collect(),
        })
    }

    /// Decode a defined function through the stack-normalizing ASEM adapter.
    ///
    /// This entry point lowers the structured scalar/core route set and the
    /// validator-approved proposal operators into `WasmInsn` operands.
    /// Proposal operators whose richer runtime state is not represented by
    /// the neutral model use an explicit ASEM opaque route; the complete
    /// original operator inventory remains available through
    /// [`Self::function_body`].
    pub fn decode_function(
        &self,
        index: u32,
    ) -> Result<crate::wasm::WasmFunction, WasmDecodeError> {
        let body = self.function_body(index)?;
        let info = self
            .function(index)
            .ok_or_else(|| WasmDecodeError::invalid(0, "function index is out of range"))?;
        let signature = self.function_type(info.type_index).ok_or_else(|| {
            WasmDecodeError::invalid(0, "function type index does not refer to a function type")
        })?;
        let mut locals = signature.params().to_vec();
        locals.extend_from_slice(&body.locals);
        let globals = self
            .globals()
            .iter()
            .map(|global| parser_value_type(global.content_type))
            .collect::<Vec<_>>();
        let function_types = self
            .functions
            .iter()
            .map(|function| {
                self.function_type(function.type_index)
                    .cloned()
                    .ok_or_else(|| {
                        WasmDecodeError::invalid(
                            0,
                            "function type index does not refer to a function type",
                        )
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        crate::wasm::WasmFunction::decode_at_with_features(
            body.expression_start as u64,
            &body.expression,
            crate::wasm::WasmDecodeContext {
                locals: &locals,
                globals: &globals,
                block_types: Some(&self.types),
                table_types: Some(self.tables()),
                memory_types: Some(self.memories()),
                function_types: Some(&function_types),
                function_results: Some(signature.results()),
                opaque_operators: Some(&body.operators),
            },
            self.features(),
        )
    }
}

/// A fully decoded function body with all validated operators represented.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WasmFunctionBody {
    pub function_index: u32,
    pub type_index: u32,
    pub locals: Vec<WasmValueType>,
    pub expression_start: usize,
    pub expression: Vec<u8>,
    pub operators: Vec<WasmOperator>,
}

/// Operator identity used before the ASEM stack normalizer assigns operands.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WasmOperatorMnemonic(String);

impl WasmOperatorMnemonic {
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for WasmOperatorMnemonic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// One operator, including its original byte range for exact diagnostics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WasmOperator {
    pub mnemonic: WasmOperatorMnemonic,
    pub offset: usize,
    pub byte_len: usize,
    pub raw: Vec<u8>,
    pub stack_inputs: u32,
    pub stack_outputs: u32,
    /// Validated block parameter types for proposal control operators such as
    /// `try` and `try_table`. Other operators carry an empty vector.
    pub block_params: Vec<WasmValueType>,
    /// Validated block result types for proposal control operators such as
    /// `try` and `try_table`. Other operators carry an empty vector.
    pub result_types: Vec<WasmValueType>,
}

fn type_def(ty: &fwasm::WasmTypeDef) -> WasmTypeDef {
    match ty {
        fwasm::WasmTypeDef::Func(signature) => WasmTypeDef::Func(WasmFuncType::new(
            signature.params().iter().copied().map(value_type).collect(),
            signature
                .results()
                .iter()
                .copied()
                .map(value_type)
                .collect(),
        )),
        fwasm::WasmTypeDef::Struct { fields, shared } => WasmTypeDef::Struct {
            fields: fields.iter().map(field_type).collect(),
            shared: *shared,
        },
        fwasm::WasmTypeDef::Array { element, shared } => WasmTypeDef::Array {
            element: field_type(element),
            shared: *shared,
        },
        fwasm::WasmTypeDef::Continuation { type_index, shared } => WasmTypeDef::Continuation {
            type_index: *type_index,
            shared: *shared,
        },
    }
}

fn field_type(ty: &fwasm::WasmFieldType) -> WasmFieldType {
    match ty {
        fwasm::WasmFieldType::PackedI8 => WasmFieldType::PackedI8,
        fwasm::WasmFieldType::PackedI16 => WasmFieldType::PackedI16,
        fwasm::WasmFieldType::Value(ty) => WasmFieldType::Value(value_type(*ty)),
    }
}

fn value_type(ty: fwasm::WasmValueType) -> WasmValueType {
    match ty {
        fwasm::WasmValueType::I32 => WasmValueType::I32,
        fwasm::WasmValueType::I64 => WasmValueType::I64,
        fwasm::WasmValueType::F32 => WasmValueType::F32,
        fwasm::WasmValueType::F64 => WasmValueType::F64,
        fwasm::WasmValueType::V128 => WasmValueType::V128,
        fwasm::WasmValueType::Reference(ty) => WasmValueType::Reference(ty),
    }
}

pub(crate) fn parser_value_type(ty: wasmparser::ValType) -> WasmValueType {
    match ty {
        wasmparser::ValType::I32 => WasmValueType::I32,
        wasmparser::ValType::I64 => WasmValueType::I64,
        wasmparser::ValType::F32 => WasmValueType::F32,
        wasmparser::ValType::F64 => WasmValueType::F64,
        wasmparser::ValType::V128 => WasmValueType::V128,
        wasmparser::ValType::Ref(ty) => WasmValueType::Reference(ty),
    }
}

fn camel_to_wasm_name(name: &str) -> String {
    let mut result = String::with_capacity(name.len() + 4);
    let chars: Vec<char> = name.chars().collect();
    for (index, ch) in chars.iter().copied().enumerate() {
        if index > 0 {
            let prev = chars[index - 1];
            let next = chars.get(index + 1).copied();
            if ch.is_ascii_uppercase()
                && (prev.is_ascii_lowercase()
                    || prev.is_ascii_digit()
                    || next.is_some_and(|next| next.is_ascii_lowercase()))
            {
                result.push('_');
            }
        }
        result.push(ch.to_ascii_uppercase());
    }
    result
}
