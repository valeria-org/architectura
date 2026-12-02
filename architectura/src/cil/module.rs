//! Whole-image parsing and per-method context.
//!
//! This layer owns what a CIL instruction cannot resolve on its own. A `call`
//! operand is a token into the metadata tables, a local's width comes from a
//! `LocalVarSig` blob, and the shape of `this` depends on whether the owning
//! type is a value type. `cildec` reads all of that; this module turns it into
//! the per-method facts the evaluation-stack normalizer consumes: one typed
//! slot per argument and local, the admitted method body, and the mode.
//!
//! Nothing here decodes an instruction or claims a semantic. Everything that
//! depends on the runtime rather than the image — the width of `native int`,
//! the layout of an auto-layout value type, an enum defined in another
//! assembly — is either taken from the caller or reported as unknown.

use std::borrow::Cow;
use std::fmt;

use architectura_core::mode::CpuMode;
use cildec::tables::{
    ClassLayoutRow, FieldRow, MemberRefRow, MethodDefRow, MethodSpecRow, StandAloneSigRow,
    TypeDefRow, TypeRefRow, TypeSpecRow,
};
use cildec::{
    marker, Diagnostic, FieldSig, LocalVarSig, Metadata, MethodBody, MethodSig, PeImage, Rid,
    Strictness, StringIndex, TableId, Token, Type, TypeSpecSig,
};

use crate::cil::{mode_for_image_flags, pointer_bits};

/// A type's namespace and name, lossily decoded.
type QualifiedName<'a> = (Cow<'a, str>, Cow<'a, str>);

/// The type a value has on the evaluation stack (ECMA-335 III.1.1).
///
/// The stack tracks fewer types than the signature language: every integer
/// narrower than 32 bits is an `int32` once loaded, every pointer-sized value
/// is a `native int`, and every floating-point value is the runtime's `F`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StackType {
    /// `int32`, including every narrower integer, `bool`, and `char`.
    Int32,
    /// `int64`.
    Int64,
    /// `native int`, unmanaged pointers, and function pointers.
    NativeInt,
    /// `F`, the runtime's internal floating-point type.
    Float,
    /// `O`, an object reference.
    ObjectRef,
    /// `&`, a managed pointer.
    ManagedPointer,
    /// A value type carried on the stack by value.
    ValueType,
    /// A generic type or method parameter: its stack type depends on an
    /// instantiation this crate does not yet carry.
    Unknown,
}

/// One argument or local: its declared type and how it lives on the stack.
#[derive(Clone, Debug, PartialEq)]
pub struct Slot<'a> {
    /// The declared type. A by-reference argument or local is wrapped in
    /// [`Type::ByRef`] here so that `home` alone describes the slot.
    pub home: Type<'a>,
    /// The type a load of this slot pushes.
    pub stack: StackType,
    /// The storage width in bits in the selected mode, or `None` when the
    /// signature alone does not determine it (auto-layout value types,
    /// generic parameters, value types defined in another assembly).
    pub bits: Option<u16>,
    /// Whether a load widens by sign extension (`int8`, `int16`) rather than
    /// zero extension (`unsigned int8`, `unsigned int16`, `bool`, `char`).
    /// Meaningful only when `bits` is below the stack width.
    pub sign_extend: bool,
    /// The local is pinned for its lifetime (`LocalVarSig` only).
    pub pinned: bool,
}

/// Why a `MethodDef` row has no CIL body this crate can lift.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UnsupportedBody {
    /// `MethodAttributes.Abstract`: no body by definition.
    Abstract,
    /// `MethodAttributes.PInvokeImpl`: the body is an unmanaged import.
    PInvoke,
    /// `MethodImplAttributes.InternalCall`: the body is inside the runtime.
    InternalCall,
    /// `MethodImplAttributes.CodeType == Native`.
    Native,
    /// `MethodImplAttributes.CodeType == OPTIL`, reserved and unsupported.
    OptimizedIl,
    /// `MethodImplAttributes.CodeType == Runtime`: the runtime synthesizes
    /// the body (delegate constructors and `Invoke`, for example).
    RuntimeProvided,
    /// The row claims CIL but has no RVA.
    NoRva,
}

impl UnsupportedBody {
    /// The admission decision for one `MethodDef` row, or `None` when the row
    /// describes a CIL body this crate should try to read.
    pub const fn of(row: &MethodDefRow) -> Option<Self> {
        if row.is_pinvoke() {
            Some(Self::PInvoke)
        } else if row.is_abstract() {
            Some(Self::Abstract)
        } else if row.is_native() {
            Some(Self::Native)
        } else if row.impl_flags & 0x0003 == 0x0002 {
            Some(Self::OptimizedIl)
        } else if row.is_runtime() {
            Some(Self::RuntimeProvided)
        } else if row.impl_flags & 0x1000 != 0 {
            Some(Self::InternalCall)
        } else if row.rva == 0 {
            Some(Self::NoRva)
        } else {
            None
        }
    }
}

impl fmt::Display for UnsupportedBody {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Abstract => "abstract method has no body",
            Self::PInvoke => "P/Invoke method body is an unmanaged import",
            Self::InternalCall => "internal-call method body lives in the runtime",
            Self::Native => "method body is native code",
            Self::OptimizedIl => "method body is OPTIL, which is reserved",
            Self::RuntimeProvided => "method body is synthesized by the runtime",
            Self::NoRva => "method claims CIL but has no RVA",
        })
    }
}

/// A failure to build per-method context.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CilModuleError {
    /// `cildec` rejected the image, the metadata, a signature, or a body.
    Decode(cildec::Error),
    /// The method has no CIL body this crate can lift.
    UnsupportedBody {
        /// The `MethodDef` token.
        method: Token,
        /// Why.
        reason: UnsupportedBody,
    },
    /// The body parsed but its exception clauses are malformed.
    ExceptionTable {
        /// The `MethodDef` token.
        method: Token,
        /// The clause validation failure.
        error: cildec::Error,
    },
    /// The metadata is structurally valid but says something impossible.
    Malformed {
        /// The `MethodDef` token, when the problem is method-specific.
        method: Option<Token>,
        /// What was wrong.
        detail: &'static str,
    },
    /// The caller asked for a mode the manifest does not declare, or one the
    /// image forbids.
    Mode {
        /// The requested mode.
        requested: CpuMode,
        /// The mode the image forces, when it forces one.
        forced: Option<CpuMode>,
    },
}

impl fmt::Display for CilModuleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Decode(error) => write!(f, "cildec: {error}"),
            Self::UnsupportedBody { method, reason } => write!(f, "{method}: {reason}"),
            Self::ExceptionTable { method, error } => {
                write!(f, "{method}: exception table: {error}")
            }
            Self::Malformed {
                method: Some(method),
                detail,
            } => write!(f, "{method}: {detail}"),
            Self::Malformed {
                method: None,
                detail,
            } => f.write_str(detail),
            Self::Mode { requested, forced } => match forced {
                Some(forced) => write!(
                    f,
                    "mode {requested:?} was requested but the image forces {forced:?}"
                ),
                None => write!(f, "mode {requested:?} is not a CIL mode"),
            },
        }
    }
}

impl std::error::Error for CilModuleError {}

impl From<cildec::Error> for CilModuleError {
    fn from(error: cildec::Error) -> Self {
        Self::Decode(error)
    }
}

/// A parsed managed image with the mode decision made.
#[derive(Clone, Debug)]
pub struct CilModule<'a> {
    image: PeImage<'a>,
    metadata: Metadata<'a>,
    forced_mode: Option<CpuMode>,
}

impl<'a> CilModule<'a> {
    /// Parses a managed PE image with `cildec`'s permissive strictness.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, CilModuleError> {
        Self::parse_with(bytes, Strictness::Permissive)
    }

    /// Parses a managed PE image with an explicit strictness.
    pub fn parse_with(bytes: &'a [u8], strictness: Strictness) -> Result<Self, CilModuleError> {
        let image = PeImage::parse_with(bytes, strictness)?;
        let header = image.cli_header()?;
        let forced_mode = mode_for_image_flags(header.flags, image.is_pe32_plus());
        let metadata = image.metadata()?;
        Ok(Self {
            image,
            metadata,
            forced_mode,
        })
    }

    /// The underlying image.
    pub fn image(&self) -> &PeImage<'a> {
        &self.image
    }

    /// The parsed metadata.
    pub fn metadata(&self) -> &Metadata<'a> {
        &self.metadata
    }

    /// The metadata tables.
    pub fn tables(&self) -> &cildec::Tables<'a> {
        self.metadata.tables()
    }

    /// The mode the image's CLI header forces, if any. `None` means the
    /// runtime decides (AnyCPU) and the caller must choose.
    pub fn forced_mode(&self) -> Option<CpuMode> {
        self.forced_mode
    }

    /// Validates a caller-selected mode against the manifest and the image.
    pub fn mode(&self, requested: CpuMode) -> Result<CpuMode, CilModuleError> {
        if pointer_bits(requested).is_none() || self.forced_mode.is_some_and(|m| m != requested) {
            return Err(CilModuleError::Mode {
                requested,
                forced: self.forced_mode,
            });
        }
        Ok(requested)
    }

    /// Every deviation from ECMA-335 that permissive parsing accepted, from
    /// the PE container, the CLI header, and the metadata, in that order.
    pub fn diagnostics(&self) -> Vec<Diagnostic> {
        let mut out = self.image.diagnostics().to_vec();
        out.extend(self.image.cli_header_diagnostics());
        out.extend_from_slice(self.metadata.diagnostics());
        out
    }

    /// The managed entry point, when the image declares one.
    pub fn entry_point(&self) -> Option<Rid<marker::MethodDef>> {
        self.image.entry_point_token()?.as_rid()
    }

    /// Every `MethodDef` row, in table order.
    pub fn methods(&self) -> impl Iterator<Item = Rid<marker::MethodDef>> + 'a {
        let count = self.tables().logical_row_count(TableId::MethodDef);
        (1..=count).map(Rid::new)
    }

    /// The `MethodDef` rows whose name is exactly `name`, in table order.
    pub fn methods_named(&self, name: &str) -> Vec<Rid<marker::MethodDef>> {
        self.tables()
            .iter::<MethodDefRow>()
            .filter_map(|(rid, row)| {
                let row = row.ok()?;
                (self.metadata.strings().str_opt(row.name) == Some(name)).then(|| Rid::new(rid))
            })
            .collect()
    }

    fn string(&self, index: StringIndex) -> Cow<'a, str> {
        self.metadata
            .strings()
            .lossy(index)
            .unwrap_or(Cow::Borrowed(""))
    }

    /// The namespace and name of a `TypeDef` or `TypeRef` token, or `None`
    /// for any other table.
    fn type_full_name(&self, token: Token) -> Result<Option<QualifiedName<'a>>, CilModuleError> {
        Ok(match token.table() {
            Some(TableId::TypeDef) => {
                let row: TypeDefRow = self.tables().type_def(token.rid())?;
                Some((self.string(row.type_namespace), self.string(row.type_name)))
            }
            Some(TableId::TypeRef) => {
                let row: TypeRefRow = self.tables().type_ref(token.rid())?;
                Some((self.string(row.type_namespace), self.string(row.type_name)))
            }
            _ => None,
        })
    }

    fn extends_system(&self, row: &TypeDefRow, name: &str) -> Result<bool, CilModuleError> {
        if row.extends.is_null() {
            return Ok(false);
        }
        Ok(self
            .type_full_name(row.extends)?
            .is_some_and(|(namespace, base)| namespace == "System" && base == name))
    }

    /// Whether a `TypeDef` is a value type (I.8.9.7): it extends
    /// `System.ValueType` or `System.Enum`, and is neither of those itself.
    pub fn type_def_is_value_type(
        &self,
        rid: Rid<marker::TypeDef>,
    ) -> Result<bool, CilModuleError> {
        let row: TypeDefRow = self.tables().type_def(rid.get())?;
        if self.string(row.type_namespace) == "System"
            && matches!(&*self.string(row.type_name), "ValueType" | "Enum")
        {
            return Ok(false);
        }
        Ok(self.extends_system(&row, "ValueType")? || self.extends_system(&row, "Enum")?)
    }

    /// The underlying integer type of an enum `TypeDef` (II.14.3): the type of
    /// its single instance field. `None` when the type is not an enum.
    pub fn enum_underlying_type(
        &self,
        rid: Rid<marker::TypeDef>,
    ) -> Result<Option<Type<'a>>, CilModuleError> {
        let row: TypeDefRow = self.tables().type_def(rid.get())?;
        if !self.extends_system(&row, "Enum")? {
            return Ok(None);
        }
        for field_rid in self.tables().field_range(rid)? {
            let field: FieldRow = self.tables().field(field_rid)?;
            if field.is_static() {
                continue;
            }
            let blob = self.metadata.blobs().get(field.signature)?;
            let sig = cildec::FieldSig::parse(blob)?;
            return Ok(Some(sig.type_));
        }
        Err(CilModuleError::Malformed {
            method: None,
            detail: "enum type has no instance field",
        })
    }

    /// The declared size of a `TypeDef` with an explicit or sequential layout
    /// whose `ClassLayout` row carries a non-zero `ClassSize`, in bits.
    fn declared_size_bits(&self, rid: Rid<marker::TypeDef>) -> Result<Option<u16>, CilModuleError> {
        let layout: Option<ClassLayoutRow> = self.tables().class_layout_of(rid)?;
        Ok(layout
            .filter(|layout| layout.class_size != 0)
            .and_then(|layout| u16::try_from(layout.class_size).ok()?.checked_mul(8)))
    }

    /// Classifies one declared type as an argument or local slot in `mode`.
    ///
    /// `pinned` is recorded on the slot; `by_ref` wraps the home type.
    pub fn slot(
        &self,
        type_: &Type<'a>,
        by_ref: bool,
        pinned: bool,
        mode: CpuMode,
    ) -> Result<Slot<'a>, CilModuleError> {
        let ptr = pointer_bits(mode).ok_or(CilModuleError::Mode {
            requested: mode,
            forced: self.forced_mode,
        })?;
        let home = if by_ref {
            Type::ByRef(Box::new(type_.clone()))
        } else {
            type_.clone()
        };
        let (stack, bits, sign_extend) = self.classify(home.unwrap_modifiers(), ptr)?;
        Ok(Slot {
            home,
            stack,
            bits,
            sign_extend,
            pinned,
        })
    }

    fn classify(
        &self,
        type_: &Type<'a>,
        ptr: u16,
    ) -> Result<(StackType, Option<u16>, bool), CilModuleError> {
        use StackType::*;
        Ok(match type_ {
            Type::Boolean | Type::U1 => (Int32, Some(8), false),
            Type::I1 => (Int32, Some(8), true),
            Type::Char | Type::U2 => (Int32, Some(16), false),
            Type::I2 => (Int32, Some(16), true),
            Type::I4 => (Int32, Some(32), true),
            Type::U4 => (Int32, Some(32), false),
            Type::I8 => (Int64, Some(64), true),
            Type::U8 => (Int64, Some(64), false),
            Type::IntPtr => (NativeInt, Some(ptr), true),
            Type::UIntPtr | Type::Ptr(..) | Type::FnPtr(_) => (NativeInt, Some(ptr), false),
            Type::R4 => (Float, Some(32), true),
            Type::R8 => (Float, Some(64), true),
            Type::String
            | Type::Object
            | Type::Class(_)
            | Type::SzArray(..)
            | Type::Array(..)
            | Type::GenericInst {
                is_value_type: false,
                ..
            } => (ObjectRef, Some(ptr), false),
            Type::ByRef(_) => (ManagedPointer, Some(ptr), false),
            Type::TypedByRef => (ValueType, Some(ptr * 2), false),
            Type::ValueType(token) => self.classify_value_type(*token, ptr)?,
            Type::GenericInst {
                is_value_type: true,
                ..
            } => (ValueType, None, false),
            Type::Var(_) | Type::MVar(_) => (Unknown, None, false),
            Type::Modified(_, inner) | Type::Pinned(inner) => self.classify(inner, ptr)?,
            Type::Void => {
                return Err(CilModuleError::Malformed {
                    method: None,
                    detail: "void is not a valid argument or local type",
                });
            }
            Type::Sentinel | Type::Internal(_) => {
                return Err(CilModuleError::Malformed {
                    method: None,
                    detail: "signature element is not valid in an argument or local",
                });
            }
            // `Type` is not exhaustive across `cildec` releases.
            _ => (Unknown, None, false),
        })
    }

    fn classify_value_type(
        &self,
        token: Token,
        ptr: u16,
    ) -> Result<(StackType, Option<u16>, bool), CilModuleError> {
        // An enum defined in this module is its underlying integer on the
        // stack. One defined elsewhere cannot be told from any other value
        // type without loading that assembly, so it stays a value type with
        // an unknown width; the normalizer treats that conservatively.
        let Some(rid) = token.as_rid::<marker::TypeDef>() else {
            return Ok((StackType::ValueType, None, false));
        };
        if let Some(underlying) = self.enum_underlying_type(rid)? {
            return self.classify(underlying.unwrap_modifiers(), ptr);
        }
        Ok((StackType::ValueType, self.declared_size_bits(rid)?, false))
    }

    /// Per-method context without the body: owner, signature, and one typed
    /// slot per argument, `this` first when the method has one.
    pub fn method(
        &self,
        rid: Rid<marker::MethodDef>,
        mode: CpuMode,
    ) -> Result<CilMethod<'a>, CilModuleError> {
        let mode = self.mode(mode)?;
        let token = rid.token();
        let row: MethodDefRow = self.tables().method_def(rid.get())?;
        let owner = self
            .tables()
            .type_of_method(rid)?
            .ok_or(CilModuleError::Malformed {
                method: Some(token),
                detail: "method has no owning type",
            })?;
        let owner_row: TypeDefRow = self.tables().type_def(owner.get())?;
        let owner_is_value_type = self.type_def_is_value_type(owner)?;
        let signature = MethodSig::parse(self.metadata.blobs().get(row.signature)?)?;

        let mut args = Vec::with_capacity(signature.params.len() + 1);
        if signature.has_this && !signature.explicit_this {
            let this = if owner_is_value_type {
                Type::ByRef(Box::new(Type::ValueType(owner.token())))
            } else {
                Type::Class(owner.token())
            };
            args.push(self.slot(&this, false, false, mode)?);
        }
        for param in &signature.params {
            args.push(self.slot(&param.type_, param.by_ref, false, mode)?);
        }

        Ok(CilMethod {
            rid,
            token,
            row,
            name: self.string(row.name),
            owner,
            owner_row,
            owner_is_value_type,
            signature,
            args,
            mode,
        })
    }

    /// Per-method context with the admitted body and typed locals.
    pub fn method_body(
        &self,
        rid: Rid<marker::MethodDef>,
        mode: CpuMode,
    ) -> Result<CilMethodBody<'a>, CilModuleError> {
        let method = self.method(rid, mode)?;
        if let Some(reason) = UnsupportedBody::of(&method.row) {
            return Err(CilModuleError::UnsupportedBody {
                method: method.token,
                reason,
            });
        }
        let body = MethodBody::from_image(&self.image, &method.row)?.ok_or(
            CilModuleError::UnsupportedBody {
                method: method.token,
                reason: UnsupportedBody::NoRva,
            },
        )?;
        body.validate_handlers()
            .map_err(|error| CilModuleError::ExceptionTable {
                method: method.token,
                error,
            })?;

        let local_sig = match body.local_var_sig {
            Some(token) if token.table() == Some(TableId::StandAloneSig) => {
                let row = self.tables().stand_alone_sig(token.rid())?;
                Some(LocalVarSig::parse(
                    self.metadata.blobs().get(row.signature)?,
                )?)
            }
            Some(_) => {
                return Err(CilModuleError::Malformed {
                    method: Some(method.token),
                    detail: "local variable signature token is not a StandAloneSig",
                });
            }
            None => None,
        };
        let mut locals = Vec::new();
        if let Some(sig) = &local_sig {
            for local in &sig.locals {
                locals.push(self.slot(&local.type_, local.by_ref, local.pinned, method.mode)?);
            }
        }

        Ok(CilMethodBody {
            method,
            body,
            local_sig,
            locals,
        })
    }
}

/// What a call-shaped instruction consumes from the stack and pushes back.
#[derive(Clone, Debug)]
pub struct CallShape<'a> {
    /// The resolved method signature.
    pub signature: MethodSig<'a>,
    /// Whether the callee takes an implicit `this` that the caller pushes
    /// before the declared parameters (`newobj` supplies its own).
    pub has_implicit_this: bool,
    /// The slot the return value occupies on the stack, `None` for `void`.
    pub ret: Option<Slot<'a>>,
    /// Whether the owning type is a value type, when the token says. A
    /// `MemberRef` into a `TypeRef` cannot tell without loading that assembly.
    pub owner_is_value_type: Option<bool>,
}

impl CallShape<'_> {
    /// Stack values a `call`/`callvirt` consumes: `this` plus every parameter.
    pub fn arg_count(&self) -> usize {
        usize::from(self.has_implicit_this) + self.signature.param_count()
    }
}

impl<'a> CilModule<'a> {
    fn owner_of_member_ref_parent(&self, class: Token) -> Result<Option<bool>, CilModuleError> {
        Ok(match class.table() {
            Some(TableId::TypeDef) => Some(self.type_def_is_value_type(Rid::new(class.rid()))?),
            Some(TableId::TypeSpec) => {
                let row: TypeSpecRow = self.tables().type_spec(class.rid())?;
                let spec = TypeSpecSig::parse(self.metadata.blobs().get(row.signature)?)?;
                match spec.type_.unwrap_modifiers() {
                    Type::ValueType(_)
                    | Type::GenericInst {
                        is_value_type: true,
                        ..
                    } => Some(true),
                    Type::Class(_)
                    | Type::GenericInst {
                        is_value_type: false,
                        ..
                    }
                    | Type::SzArray(..)
                    | Type::Array(..)
                    | Type::String
                    | Type::Object => Some(false),
                    _ => None,
                }
            }
            Some(TableId::MethodDef) => {
                let owner = self.tables().type_of_method(Rid::new(class.rid()))?;
                match owner {
                    Some(owner) => Some(self.type_def_is_value_type(owner)?),
                    None => None,
                }
            }
            _ => None,
        })
    }

    fn call_shape_from(
        &self,
        signature: MethodSig<'a>,
        owner_is_value_type: Option<bool>,
        mode: CpuMode,
    ) -> Result<CallShape<'a>, CilModuleError> {
        let ret = if signature.return_type.is_void() {
            None
        } else {
            Some(self.slot(
                &signature.return_type.type_,
                signature.return_type.by_ref,
                false,
                mode,
            )?)
        };
        Ok(CallShape {
            has_implicit_this: signature.has_this && !signature.explicit_this,
            ret,
            owner_is_value_type,
            signature,
        })
    }

    /// The shape of a `MethodDef`, `MemberRef`, or `MethodSpec` operand of
    /// `call`, `callvirt`, `newobj`, `jmp`, `ldftn`, or `ldvirtftn`.
    pub fn method_shape(
        &self,
        token: Token,
        mode: CpuMode,
    ) -> Result<CallShape<'a>, CilModuleError> {
        match token.table() {
            Some(TableId::MethodDef) => {
                let row: MethodDefRow = self.tables().method_def(token.rid())?;
                let signature = MethodSig::parse(self.metadata.blobs().get(row.signature)?)?;
                let owner = self.tables().type_of_method(Rid::new(token.rid()))?;
                let owner_is_value_type = match owner {
                    Some(owner) => Some(self.type_def_is_value_type(owner)?),
                    None => None,
                };
                self.call_shape_from(signature, owner_is_value_type, mode)
            }
            Some(TableId::MemberRef) => {
                let row: MemberRefRow = self.tables().member_ref(token.rid())?;
                let blob = self.metadata.blobs().get(row.signature)?;
                if blob.first() == Some(&0x06) {
                    return Err(CilModuleError::Malformed {
                        method: None,
                        detail: "MemberRef names a field where a method was expected",
                    });
                }
                let signature = MethodSig::parse(blob)?;
                let owner_is_value_type = self.owner_of_member_ref_parent(row.class)?;
                self.call_shape_from(signature, owner_is_value_type, mode)
            }
            Some(TableId::MethodSpec) => {
                let row: MethodSpecRow = self.tables().method_spec(token.rid())?;
                // The instantiation is not applied: a generic method's `MVar`
                // parameters stay `Unknown` until an instantiation context is
                // carried through the decoder.
                self.method_shape(row.method, mode)
            }
            _ => Err(CilModuleError::Malformed {
                method: None,
                detail: "method operand token is not a MethodDef, MemberRef, or MethodSpec",
            }),
        }
    }

    /// The code RVA of a `MethodDef` token's IL body, when the token names an
    /// IL method in this module that this crate admits. That address is the
    /// direct target of `call`, `newobj`, and `jmp`; anything else is an
    /// external target the semantics leave opaque.
    pub fn method_code_rva(&self, token: Token) -> Result<Option<u32>, CilModuleError> {
        if token.table() != Some(TableId::MethodDef) {
            return Ok(None);
        }
        let row: MethodDefRow = self.tables().method_def(token.rid())?;
        if UnsupportedBody::of(&row).is_some() {
            return Ok(None);
        }
        Ok(MethodBody::from_image(&self.image, &row)?.map(|body| body.code_rva))
    }

    /// The shape of the `StandAloneSig` operand of `calli`.
    pub fn calli_shape(
        &self,
        token: Token,
        mode: CpuMode,
    ) -> Result<CallShape<'a>, CilModuleError> {
        if token.table() != Some(TableId::StandAloneSig) {
            return Err(CilModuleError::Malformed {
                method: None,
                detail: "calli operand token is not a StandAloneSig",
            });
        }
        let row: StandAloneSigRow = self.tables().stand_alone_sig(token.rid())?;
        let signature = MethodSig::parse(self.metadata.blobs().get(row.signature)?)?;
        self.call_shape_from(signature, None, mode)
    }

    /// The slot type of a `Field` or `MemberRef` operand of the field
    /// instructions.
    pub fn field_slot(&self, token: Token, mode: CpuMode) -> Result<Slot<'a>, CilModuleError> {
        let blob = match token.table() {
            Some(TableId::Field) => {
                let row: FieldRow = self.tables().field(token.rid())?;
                self.metadata.blobs().get(row.signature)?
            }
            Some(TableId::MemberRef) => {
                let row: MemberRefRow = self.tables().member_ref(token.rid())?;
                self.metadata.blobs().get(row.signature)?
            }
            _ => {
                return Err(CilModuleError::Malformed {
                    method: None,
                    detail: "field operand token is not a Field or MemberRef",
                });
            }
        };
        let sig = FieldSig::parse(blob).map_err(|_| CilModuleError::Malformed {
            method: None,
            detail: "field operand does not carry a field signature",
        })?;
        self.slot(&sig.type_, false, false, mode)
    }

    /// The slot type a `TypeDef`, `TypeRef`, or `TypeSpec` operand denotes.
    ///
    /// A `TypeRef` alone does not say whether it is a value type, so it
    /// classifies as [`StackType::Unknown`].
    pub fn type_slot(&self, token: Token, mode: CpuMode) -> Result<Slot<'a>, CilModuleError> {
        match token.table() {
            Some(TableId::TypeDef) => {
                let rid = Rid::new(token.rid());
                let home = if self.type_def_is_value_type(rid)? {
                    Type::ValueType(token)
                } else {
                    Type::Class(token)
                };
                self.slot(&home, false, false, mode)
            }
            Some(TableId::TypeRef) => Ok(Slot {
                home: Type::Class(token),
                stack: StackType::Unknown,
                bits: None,
                sign_extend: false,
                pinned: false,
            }),
            Some(TableId::TypeSpec) => {
                let row: TypeSpecRow = self.tables().type_spec(token.rid())?;
                let spec = TypeSpecSig::parse(self.metadata.blobs().get(row.signature)?)?;
                self.slot(&spec.type_, false, false, mode)
            }
            _ => Err(CilModuleError::Malformed {
                method: None,
                detail: "type operand token is not a TypeDef, TypeRef, or TypeSpec",
            }),
        }
    }
}

/// A method's identity, owner, signature, and argument slots.
#[derive(Clone, Debug)]
pub struct CilMethod<'a> {
    /// The `MethodDef` row id.
    pub rid: Rid<marker::MethodDef>,
    /// The same as a token, for operands and diagnostics.
    pub token: Token,
    /// The raw row: RVA, flags, and list pointers.
    pub row: MethodDefRow,
    /// The method name, lossily decoded.
    pub name: Cow<'a, str>,
    /// The owning `TypeDef`.
    pub owner: Rid<marker::TypeDef>,
    /// The owning type's raw row.
    pub owner_row: TypeDefRow,
    /// Whether the owner is a value type, which makes `this` a managed
    /// pointer rather than an object reference.
    pub owner_is_value_type: bool,
    /// The parsed `MethodDefSig`.
    pub signature: MethodSig<'a>,
    /// One slot per argument as `ldarg` numbers them: `this` first when the
    /// signature has an implicit one, then the declared parameters.
    pub args: Vec<Slot<'a>>,
    /// The validated mode.
    pub mode: CpuMode,
}

impl CilMethod<'_> {
    /// Whether `ldarg.0` is `this`.
    pub fn has_implicit_this(&self) -> bool {
        self.signature.has_this && !self.signature.explicit_this
    }
}

/// A method with its admitted CIL body.
#[derive(Clone, Debug)]
pub struct CilMethodBody<'a> {
    /// The method context.
    pub method: CilMethod<'a>,
    /// The parsed body; its exception clauses have passed validation.
    pub body: MethodBody<'a>,
    /// The parsed `LocalVarSig`, when the body declares locals.
    pub local_sig: Option<LocalVarSig<'a>>,
    /// One slot per local as `ldloc` numbers them.
    pub locals: Vec<Slot<'a>>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use cildec::{BlobIndex, StringIndex};

    fn row(rva: u32, impl_flags: u16, flags: u16) -> MethodDefRow {
        MethodDefRow {
            rva,
            impl_flags,
            flags,
            name: StringIndex(0),
            signature: BlobIndex(0),
            param_list: Rid::new(1),
        }
    }

    #[test]
    fn admission_names_every_reason_in_precedence_order() {
        use UnsupportedBody::*;
        assert_eq!(UnsupportedBody::of(&row(0x2050, 0, 0)), None);
        assert_eq!(UnsupportedBody::of(&row(0, 0, 0x2000)), Some(PInvoke));
        assert_eq!(UnsupportedBody::of(&row(0, 0, 0x0400)), Some(Abstract));
        // P/Invoke wins over abstract, both over the code-type bits.
        assert_eq!(UnsupportedBody::of(&row(0, 0x0001, 0x2400)), Some(PInvoke));
        assert_eq!(UnsupportedBody::of(&row(0x10, 0x0001, 0)), Some(Native));
        assert_eq!(
            UnsupportedBody::of(&row(0x10, 0x0002, 0)),
            Some(OptimizedIl)
        );
        assert_eq!(
            UnsupportedBody::of(&row(0, 0x0003, 0)),
            Some(RuntimeProvided)
        );
        assert_eq!(UnsupportedBody::of(&row(0, 0x1000, 0)), Some(InternalCall));
        assert_eq!(UnsupportedBody::of(&row(0, 0, 0)), Some(NoRva));
    }
}
