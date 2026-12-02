//! The ASEM route vocabulary: one [`Route`] per distinct semantic shape.
//!
//! A CIL opcode alone does not fix an instruction's semantics. `add` is a
//! 32-bit, 64-bit, or floating-point addition depending on what is on the
//! stack, and `ldloc` widens by sign or zero depending on the local's declared
//! type. The normalizer resolves all of that and names the result as a route;
//! the generated ASEM programs are keyed by the route's `Display` form.
//!
//! Operand conventions, which every route's ASEM template relies on:
//!
//! - operand 0 is the result register when the route produces one;
//! - stack inputs follow in push order, deepest first (`lhs` then `rhs`,
//!   `object` then `index` then `value`);
//! - immediates come last (branch targets, tokens, frame offsets).
//!
//! Widths in route names are concrete. `native int`, object references, and
//! managed pointers are 32 or 64 bits depending on the mode, so a route never
//! says "native": the normalizer has already picked `32` or `64`.

use std::fmt;

/// The width class of a stack value as a route sees it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum W {
    /// A 32-bit integer.
    W32,
    /// A 64-bit integer.
    W64,
    /// The runtime's `F`, modeled at 64 bits.
    F,
}

impl W {
    /// The register width for this class.
    pub const fn bits(self) -> u16 {
        match self {
            W::W32 => 32,
            W::W64 | W::F => 64,
        }
    }

    /// The integer class of `bits` bits.
    pub const fn int(bits: u16) -> Option<W> {
        match bits {
            32 => Some(W::W32),
            64 => Some(W::W64),
            _ => None,
        }
    }
}

impl fmt::Display for W {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            W::W32 => "32",
            W::W64 => "64",
            W::F => "F",
        })
    }
}

/// Which side of a mixed `int32`/`native int` binary operation is the narrow
/// one. ECMA-335 III.1.5 sign-extends it to the native width before the
/// operation.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Ext {
    /// Both operands have the route's width.
    None,
    /// The left operand is a 32-bit value to be sign-extended to 64.
    L32,
    /// The right operand is a 32-bit value to be sign-extended to 64.
    R32,
}

impl fmt::Display for Ext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Ext::None => "",
            Ext::L32 => "_L32",
            Ext::R32 => "_R32",
        })
    }
}

/// How a slot's stored value becomes a stack value.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum SlotLoad {
    /// Same width, plain copy.
    Same(W),
    /// Sign-extend an 8-bit home to `int32`.
    S8,
    /// Zero-extend an 8-bit home to `int32`.
    U8,
    /// Sign-extend a 16-bit home to `int32`.
    S16,
    /// Zero-extend a 16-bit home to `int32`.
    U16,
    /// Widen a `float32` home to `F`.
    F32,
}

impl fmt::Display for SlotLoad {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SlotLoad::Same(w) => write!(f, "{w}"),
            SlotLoad::S8 => f.write_str("S8"),
            SlotLoad::U8 => f.write_str("U8"),
            SlotLoad::S16 => f.write_str("S16"),
            SlotLoad::U16 => f.write_str("U16"),
            SlotLoad::F32 => f.write_str("F32"),
        }
    }
}

/// How a stack value becomes a slot's stored value.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum SlotStore {
    /// Same width, plain copy.
    Same(W),
    /// Truncate an `int32` to an 8-bit home.
    T8,
    /// Truncate an `int32` to a 16-bit home.
    T16,
    /// Round `F` to a `float32` home.
    F32,
    /// Sign-extend an `int32` into a 64-bit `native int` home (III.1.6).
    SX32,
}

impl fmt::Display for SlotStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SlotStore::Same(w) => write!(f, "{w}"),
            SlotStore::T8 => f.write_str("8"),
            SlotStore::T16 => f.write_str("16"),
            SlotStore::F32 => f.write_str("F32"),
            SlotStore::SX32 => f.write_str("64_SX32"),
        }
    }
}

/// The shape of a memory-resident value: `ldind`/`stind`, fields, elements,
/// `ldobj`/`stobj`, and `unbox.any`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum MemKind {
    /// `int8`, sign-extended to `int32` on load.
    I1,
    /// `unsigned int8`, zero-extended on load.
    U1,
    /// `int16`, sign-extended on load.
    I2,
    /// `unsigned int16`, zero-extended on load.
    U2,
    /// Any 32-bit integer.
    I32,
    /// Any 64-bit integer.
    I64,
    /// `float32`, widened to `F` on load.
    R4,
    /// `float64`.
    R8,
    /// An object reference or managed pointer of `bits` bits.
    Ref(u16),
    /// A value type of `bits` bits, or of unknown size when 0. The object
    /// model carries these opaquely until value-type layout is modeled.
    Opaque(u16),
}

impl MemKind {
    /// The width of the value on the stack after a load of this kind.
    pub const fn stack_bits(self) -> u16 {
        match self {
            MemKind::I1 | MemKind::U1 | MemKind::I2 | MemKind::U2 | MemKind::I32 => 32,
            MemKind::I64 | MemKind::R4 | MemKind::R8 => 64,
            MemKind::Ref(bits) => bits,
            MemKind::Opaque(bits) => bits,
        }
    }
}

impl fmt::Display for MemKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MemKind::I1 => f.write_str("I1"),
            MemKind::U1 => f.write_str("U1"),
            MemKind::I2 => f.write_str("I2"),
            MemKind::U2 => f.write_str("U2"),
            MemKind::I32 => f.write_str("I32"),
            MemKind::I64 => f.write_str("I64"),
            MemKind::R4 => f.write_str("R4"),
            MemKind::R8 => f.write_str("R8"),
            MemKind::Ref(bits) => write!(f, "REF{bits}"),
            // A value type is an opaque handle on the stack whatever its
            // size; the size is carried for the day layout is modeled.
            MemKind::Opaque(_) => f.write_str("VT"),
        }
    }
}

/// A binary numeric operation (III.1.5, III.3).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[allow(missing_docs)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    DivUn,
    Rem,
    RemUn,
    And,
    Or,
    Xor,
    AddOvf,
    AddOvfUn,
    SubOvf,
    SubOvfUn,
    MulOvf,
    MulOvfUn,
}

impl fmt::Display for BinOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            BinOp::Add => "ADD",
            BinOp::Sub => "SUB",
            BinOp::Mul => "MUL",
            BinOp::Div => "DIV",
            BinOp::DivUn => "DIV_UN",
            BinOp::Rem => "REM",
            BinOp::RemUn => "REM_UN",
            BinOp::And => "AND",
            BinOp::Or => "OR",
            BinOp::Xor => "XOR",
            BinOp::AddOvf => "ADD_OVF",
            BinOp::AddOvfUn => "ADD_OVF_UN",
            BinOp::SubOvf => "SUB_OVF",
            BinOp::SubOvfUn => "SUB_OVF_UN",
            BinOp::MulOvf => "MUL_OVF",
            BinOp::MulOvfUn => "MUL_OVF_UN",
        })
    }
}

/// A shift.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[allow(missing_docs)]
pub enum ShiftOp {
    Shl,
    Shr,
    ShrUn,
}

impl fmt::Display for ShiftOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            ShiftOp::Shl => "SHL",
            ShiftOp::Shr => "SHR",
            ShiftOp::ShrUn => "SHR_UN",
        })
    }
}

/// A comparison producing an `int32` 0 or 1.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[allow(missing_docs)]
pub enum CmpOp {
    Ceq,
    Cgt,
    CgtUn,
    Clt,
    CltUn,
}

impl fmt::Display for CmpOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            CmpOp::Ceq => "CEQ",
            CmpOp::Cgt => "CGT",
            CmpOp::CgtUn => "CGT_UN",
            CmpOp::Clt => "CLT",
            CmpOp::CltUn => "CLT_UN",
        })
    }
}

/// A two-operand conditional branch.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[allow(missing_docs)]
pub enum BranchOp {
    Beq,
    Bge,
    Bgt,
    Ble,
    Blt,
    BneUn,
    BgeUn,
    BgtUn,
    BleUn,
    BltUn,
}

impl fmt::Display for BranchOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            BranchOp::Beq => "BEQ",
            BranchOp::Bge => "BGE",
            BranchOp::Bgt => "BGT",
            BranchOp::Ble => "BLE",
            BranchOp::Blt => "BLT",
            BranchOp::BneUn => "BNE_UN",
            BranchOp::BgeUn => "BGE_UN",
            BranchOp::BgtUn => "BGT_UN",
            BranchOp::BleUn => "BLE_UN",
            BranchOp::BltUn => "BLT_UN",
        })
    }
}

/// The target of a `conv.*` instruction, with native widths already made
/// concrete by the normalizer.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[allow(missing_docs)]
pub enum ConvTarget {
    I1,
    U1,
    I2,
    U2,
    I4,
    U4,
    I8,
    U8,
    R4,
    R8,
    /// `conv.r.un`: unsigned integer to `F`.
    RUn,
}

impl ConvTarget {
    /// The stack width class of the converted value.
    pub const fn result(self) -> W {
        match self {
            ConvTarget::I1
            | ConvTarget::U1
            | ConvTarget::I2
            | ConvTarget::U2
            | ConvTarget::I4
            | ConvTarget::U4 => W::W32,
            ConvTarget::I8 | ConvTarget::U8 => W::W64,
            ConvTarget::R4 | ConvTarget::R8 | ConvTarget::RUn => W::F,
        }
    }
}

impl fmt::Display for ConvTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            ConvTarget::I1 => "I1",
            ConvTarget::U1 => "U1",
            ConvTarget::I2 => "I2",
            ConvTarget::U2 => "U2",
            ConvTarget::I4 => "I4",
            ConvTarget::U4 => "U4",
            ConvTarget::I8 => "I8",
            ConvTarget::U8 => "U8",
            ConvTarget::R4 => "R4",
            ConvTarget::R8 => "R8",
            ConvTarget::RUn => "R_UN",
        })
    }
}

/// The kind of a call-shaped route.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[allow(missing_docs)]
pub enum CallKind {
    Call,
    Callvirt,
    Calli,
    Newobj,
}

impl fmt::Display for CallKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            CallKind::Call => "CALL",
            CallKind::Callvirt => "CALLVIRT",
            CallKind::Calli => "CALLI",
            CallKind::Newobj => "NEWOBJ",
        })
    }
}

/// The largest argument count a call-shaped route is authored for. A method
/// with more arguments is rejected explicitly by the normalizer rather than
/// silently truncated, as the WebAssembly frontend does at its own limit.
pub const MAX_CALL_ARGS: usize = 32;

/// The largest `switch` table authored as an exact switch terminal. A larger
/// table lowers to the opaque `SWITCH` route, whose successors the decoder
/// still enumerates exactly.
pub const MAX_SWITCH_CASES: usize = 64;

/// One semantic shape. Its `Display` form is the ASEM route name.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Route {
    /// `nop`, and the structural no-ops.
    Nop,
    /// `break`.
    Break,
    /// Load an argument or local register onto the stack.
    LdSlot(SlotLoad),
    /// Store the stack top into an argument or local register.
    StSlot(SlotStore),
    /// Load an address-taken argument or local from frame memory.
    LdFrame(SlotLoad),
    /// Store the stack top into an address-taken argument or local in frame
    /// memory.
    StFrame(SlotStore),
    /// `ldloca`/`ldarga`: the address of a frame-resident slot.
    FrameAddr,
    /// `ldc.i4` in every encoding.
    LdcI32,
    /// `ldc.i8`.
    LdcI64,
    /// `ldc.r4`, widened to `F`.
    LdcR4,
    /// `ldc.r8`.
    LdcR8,
    /// `ldnull`.
    LdNull,
    /// `dup`.
    Dup(W),
    /// `pop`.
    Pop,
    /// A binary numeric or integer operation.
    Binary(BinOp, W, Ext),
    /// A shift: value width, then count width.
    Shift(ShiftOp, W, W),
    /// `neg`.
    Neg(W),
    /// `not`.
    Not(W),
    /// `ceq`/`cgt`/`clt` and the unsigned/unordered forms.
    Compare(CmpOp, W, Ext),
    /// A `conv.*` from a stack width to a target; `ovf` and `un` are the
    /// `conv.ovf.*` and `.un` variants.
    Conv {
        /// The source width class.
        from: W,
        /// The conversion target.
        to: ConvTarget,
        /// Overflow-checked.
        ovf: bool,
        /// Source treated as unsigned.
        un: bool,
    },
    /// `ckfinite`.
    Ckfinite,
    /// `ldind.*`; `volatile` is the prefix.
    Ldind(MemKind, bool),
    /// `stind.*`.
    Stind(MemKind, bool),
    /// `ldobj`.
    Ldobj(MemKind, bool),
    /// `stobj`.
    Stobj(MemKind, bool),
    /// `cpobj`.
    Cpobj(MemKind),
    /// `initobj`.
    Initobj(MemKind),
    /// `ldfld` through an object reference or pointer.
    Ldfld(MemKind, bool),
    /// `ldfld` on a value type carried on the stack as an opaque handle.
    LdfldValue(MemKind),
    /// `ldflda`.
    Ldflda,
    /// `stfld`.
    Stfld(MemKind, bool),
    /// `ldsfld`.
    Ldsfld(MemKind, bool),
    /// `ldsflda`.
    Ldsflda,
    /// `stsfld`.
    Stsfld(MemKind, bool),
    /// `ldelem.*` and `ldelem <T>`.
    Ldelem(MemKind),
    /// `stelem.*` and `stelem <T>`.
    Stelem(MemKind),
    /// `ldelema`.
    Ldelema,
    /// `ldlen`.
    Ldlen,
    /// `newarr`.
    Newarr,
    /// `br`.
    Br,
    /// `brtrue`/`brfalse` on a value of the given width.
    BrCond {
        /// Branch when non-zero.
        when_true: bool,
        /// The width of the tested value.
        w: W,
    },
    /// A two-operand conditional branch.
    BrCmp(BranchOp, W, Ext),
    /// `switch` with `cases` table entries, each an exact `int32` constant
    /// `0..cases` with a direct target and the fallthrough as default. Zero
    /// means the table exceeds the authored bound and the route is the
    /// opaque indirect jump whose edges the decoder supplies.
    Switch {
        /// Table entries, `1..=MAX_SWITCH_CASES`, or 0 for the opaque form.
        cases: u8,
    },
    /// `call`, `callvirt`, `calli`, `newobj`, with argument count and whether
    /// a value is returned.
    Call {
        /// The kind.
        kind: CallKind,
        /// Stack arguments consumed, including `this` and the `calli`
        /// function pointer.
        args: u8,
        /// A value is pushed.
        ret: bool,
        /// `tail.` prefix.
        tail: bool,
        /// `constrained.` prefix.
        constrained: bool,
        /// The callee is an IL method in this module whose code address is
        /// an operand, so the transfer is direct. Otherwise the target is
        /// opaque in the token (`CALLX`/`NEWOBJX`). Always true for
        /// `callvirt` and `calli`, whose targets are values.
        direct: bool,
    },
    /// `jmp`; `direct` as for [`Route::Call`].
    Jmp {
        /// The callee's code address is an operand.
        direct: bool,
    },
    /// `ret`, with or without a value.
    Ret(bool),
    /// `throw`.
    Throw,
    /// `rethrow`.
    Rethrow,
    /// `leave`, or the last step of a leave chain: the jump to the target.
    Leave,
    /// One step of a leave chain: push the next step's address and call a
    /// `finally` handler the `leave` exits (III.3.43).
    LeaveCall,
    /// `endfinally` / `endfault`.
    Endfinally,
    /// `endfilter`.
    Endfilter,
    /// `ldstr`.
    Ldstr,
    /// `ldtoken`.
    Ldtoken,
    /// `ldftn`; `direct` when the method's code address is an operand.
    Ldftn {
        /// The method is an IL method in this module.
        direct: bool,
    },
    /// `ldvirtftn`.
    Ldvirtftn,
    /// `box`.
    Box,
    /// `unbox`.
    Unbox,
    /// `unbox.any`.
    UnboxAny(MemKind),
    /// `castclass`.
    Castclass,
    /// `isinst`.
    Isinst,
    /// `sizeof`.
    Sizeof,
    /// `localloc`.
    Localloc,
    /// `mkrefany`.
    Mkrefany,
    /// `refanyval`.
    Refanyval,
    /// `refanytype`.
    Refanytype,
    /// `arglist`.
    Arglist,
    /// `cpblk`.
    Cpblk(bool),
    /// `initblk`.
    Initblk(bool),
}

fn vol(volatile: bool) -> &'static str {
    if volatile {
        "_VOL"
    } else {
        ""
    }
}

impl fmt::Display for Route {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Route::Nop => f.write_str("NOP"),
            Route::Break => f.write_str("BREAK"),
            Route::LdSlot(load) => write!(f, "LDSLOT_{load}"),
            Route::StSlot(store) => write!(f, "STSLOT_{store}"),
            Route::LdFrame(load) => write!(f, "LDFRAME_{load}"),
            Route::StFrame(store) => write!(f, "STFRAME_{store}"),
            Route::FrameAddr => f.write_str("FRAME_ADDR"),
            Route::LdcI32 => f.write_str("LDC_I32"),
            Route::LdcI64 => f.write_str("LDC_I64"),
            Route::LdcR4 => f.write_str("LDC_R4"),
            Route::LdcR8 => f.write_str("LDC_R8"),
            Route::LdNull => f.write_str("LDNULL"),
            Route::Dup(w) => write!(f, "DUP_{w}"),
            Route::Pop => f.write_str("POP"),
            Route::Binary(op, w, ext) => write!(f, "{op}_{w}{ext}"),
            Route::Shift(op, w, count) => write!(f, "{op}_{w}_C{count}"),
            Route::Neg(w) => write!(f, "NEG_{w}"),
            Route::Not(w) => write!(f, "NOT_{w}"),
            Route::Compare(op, w, ext) => write!(f, "{op}_{w}{ext}"),
            Route::Conv { from, to, ovf, un } => {
                let ovf = if *ovf { "_OVF" } else { "" };
                let un = if *un && !matches!(to, ConvTarget::RUn) {
                    "_UN"
                } else {
                    ""
                };
                write!(f, "CONV{ovf}_{from}_{to}{un}")
            }
            Route::Ckfinite => f.write_str("CKFINITE"),
            Route::Ldind(kind, v) => write!(f, "LDIND_{kind}{}", vol(*v)),
            Route::Stind(kind, v) => write!(f, "STIND_{kind}{}", vol(*v)),
            Route::Ldobj(kind, v) => write!(f, "LDOBJ_{kind}{}", vol(*v)),
            Route::Stobj(kind, v) => write!(f, "STOBJ_{kind}{}", vol(*v)),
            Route::Cpobj(kind) => write!(f, "CPOBJ_{kind}"),
            Route::Initobj(kind) => write!(f, "INITOBJ_{kind}"),
            Route::Ldfld(kind, v) => write!(f, "LDFLD_{kind}{}", vol(*v)),
            Route::LdfldValue(kind) => write!(f, "LDFLDV_{kind}"),
            Route::Ldflda => f.write_str("LDFLDA"),
            Route::Stfld(kind, v) => write!(f, "STFLD_{kind}{}", vol(*v)),
            Route::Ldsfld(kind, v) => write!(f, "LDSFLD_{kind}{}", vol(*v)),
            Route::Ldsflda => f.write_str("LDSFLDA"),
            Route::Stsfld(kind, v) => write!(f, "STSFLD_{kind}{}", vol(*v)),
            Route::Ldelem(kind) => write!(f, "LDELEM_{kind}"),
            Route::Stelem(kind) => write!(f, "STELEM_{kind}"),
            Route::Ldelema => f.write_str("LDELEMA"),
            Route::Ldlen => f.write_str("LDLEN"),
            Route::Newarr => f.write_str("NEWARR"),
            Route::Br => f.write_str("BR"),
            Route::BrCond { when_true, w } => {
                write!(f, "{}_{w}", if *when_true { "BRTRUE" } else { "BRFALSE" })
            }
            Route::BrCmp(op, w, ext) => write!(f, "{op}_{w}{ext}"),
            Route::Switch { cases: 0 } => f.write_str("SWITCH"),
            Route::Switch { cases } => write!(f, "SWITCH_{cases}"),
            Route::Call {
                kind,
                args,
                ret,
                tail,
                constrained,
                direct,
            } => {
                if *tail {
                    f.write_str("TAIL_")?;
                }
                if *constrained {
                    f.write_str("CONSTRAINED_")?;
                }
                let external = if *direct { "" } else { "X" };
                match kind {
                    CallKind::Newobj => write!(f, "{kind}{external}_I{args}"),
                    _ => write!(f, "{kind}{external}_I{args}_O{}", u8::from(*ret)),
                }
            }
            Route::Jmp { direct: true } => f.write_str("JMP"),
            Route::Jmp { direct: false } => f.write_str("JMPX"),
            Route::Ret(false) => f.write_str("RET"),
            Route::Ret(true) => f.write_str("RET_V"),
            Route::Throw => f.write_str("THROW"),
            Route::Rethrow => f.write_str("RETHROW"),
            Route::Leave => f.write_str("LEAVE"),
            Route::LeaveCall => f.write_str("LEAVE_CALL"),
            Route::Endfinally => f.write_str("ENDFINALLY"),
            Route::Endfilter => f.write_str("ENDFILTER"),
            Route::Ldstr => f.write_str("LDSTR"),
            Route::Ldtoken => f.write_str("LDTOKEN"),
            Route::Ldftn { direct: true } => f.write_str("LDFTN"),
            Route::Ldftn { direct: false } => f.write_str("LDFTNX"),
            Route::Ldvirtftn => f.write_str("LDVIRTFTN"),
            Route::Box => f.write_str("BOX"),
            Route::Unbox => f.write_str("UNBOX"),
            Route::UnboxAny(kind) => write!(f, "UNBOX_ANY_{kind}"),
            Route::Castclass => f.write_str("CASTCLASS"),
            Route::Isinst => f.write_str("ISINST"),
            Route::Sizeof => f.write_str("SIZEOF"),
            Route::Localloc => f.write_str("LOCALLOC"),
            Route::Mkrefany => f.write_str("MKREFANY"),
            Route::Refanyval => f.write_str("REFANYVAL"),
            Route::Refanytype => f.write_str("REFANYTYPE"),
            Route::Arglist => f.write_str("ARGLIST"),
            Route::Cpblk(v) => write!(f, "CPBLK{}", vol(*v)),
            Route::Initblk(v) => write!(f, "INITBLK{}", vol(*v)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_names_are_concrete_and_stable() {
        assert_eq!(
            Route::Binary(BinOp::Add, W::W64, Ext::L32).to_string(),
            "ADD_64_L32"
        );
        assert_eq!(
            Route::Binary(BinOp::DivUn, W::W32, Ext::None).to_string(),
            "DIV_UN_32"
        );
        assert_eq!(
            Route::Shift(ShiftOp::ShrUn, W::W64, W::W32).to_string(),
            "SHR_UN_64_C32"
        );
        assert_eq!(
            Route::Compare(CmpOp::CgtUn, W::F, Ext::None).to_string(),
            "CGT_UN_F"
        );
        assert_eq!(
            Route::Conv {
                from: W::F,
                to: ConvTarget::U8,
                ovf: true,
                un: false
            }
            .to_string(),
            "CONV_OVF_F_U8"
        );
        assert_eq!(
            Route::Conv {
                from: W::W32,
                to: ConvTarget::RUn,
                ovf: false,
                un: true
            }
            .to_string(),
            "CONV_32_R_UN"
        );
        assert_eq!(
            Route::Ldind(MemKind::Ref(64), true).to_string(),
            "LDIND_REF64_VOL"
        );
        assert_eq!(
            Route::Ldfld(MemKind::Opaque(0), false).to_string(),
            "LDFLD_VT"
        );
        assert_eq!(Route::LdSlot(SlotLoad::S16).to_string(), "LDSLOT_S16");
        assert_eq!(Route::StSlot(SlotStore::SX32).to_string(), "STSLOT_64_SX32");
        assert_eq!(
            Route::Call {
                kind: CallKind::Callvirt,
                args: 3,
                ret: true,
                tail: false,
                constrained: true,
                direct: true,
            }
            .to_string(),
            "CONSTRAINED_CALLVIRT_I3_O1"
        );
        assert_eq!(
            Route::Call {
                kind: CallKind::Call,
                args: 2,
                ret: false,
                tail: true,
                constrained: false,
                direct: false,
            }
            .to_string(),
            "TAIL_CALLX_I2_O0"
        );
        assert_eq!(
            Route::Call {
                kind: CallKind::Newobj,
                args: 1,
                ret: true,
                tail: false,
                constrained: false,
                direct: true,
            }
            .to_string(),
            "NEWOBJ_I1"
        );
        assert_eq!(
            Route::BrCond {
                when_true: false,
                w: W::W64
            }
            .to_string(),
            "BRFALSE_64"
        );
        assert_eq!(
            Route::BrCmp(BranchOp::BltUn, W::W32, Ext::None).to_string(),
            "BLT_UN_32"
        );
        assert_eq!(Route::Switch { cases: 13 }.to_string(), "SWITCH_13");
        assert_eq!(Route::Switch { cases: 0 }.to_string(), "SWITCH");
    }
}
