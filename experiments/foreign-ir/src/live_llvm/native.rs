//! Lifetime and opcode checks at the LLVM 21 C boundary. Every handle below
//! derives from a verified function. None escapes as evidence or as a cache key
//! beyond the lifetime of the borrowed module.

use super::Profile;
use crate::{Budget, Stop};
use bitwright::{Context, Width};
use llvm_sys::{
    analysis::*, core::*, prelude::*, LLVMAttributeFunctionIndex, LLVMAttributeReturnIndex,
    LLVMIntPredicate, LLVMOpcode::*, LLVMTypeKind::LLVMIntegerTypeKind,
};
use std::marker::PhantomData;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Id<'m>(LLVMValueRef, PhantomData<&'m ()>);

#[derive(Clone, Copy)]
pub(super) struct Cursor<'m> {
    id: Id<'m>,
    pub block: LLVMBasicBlockRef,
    pred: LLVMBasicBlockRef,
    pub first: bool,
}

/// An immutable LLVM function. Verification and signature checks happen
/// once when establishing the borrow, outside the traversal measurements.
pub struct Function<'m> {
    pub(super) params: Vec<(Id<'m>, Width)>,
    pub(super) result: Width,
    pub(super) entry: Cursor<'m>,
}

fn width(kind: llvm_sys::LLVMTypeKind, bits: impl FnOnce() -> u32) -> Result<Width, Stop> {
    if kind != LLVMIntegerTypeKind {
        return Err(Stop::Unsupported);
    }
    match bits() {
        n @ 1..=64 => Width::new(n as u16).map_err(|_| Stop::Unsupported),
        _ => Err(Stop::Unsupported),
    }
}

impl<'m> Function<'m> {
    /// Borrow an integer function from its module or emitter.
    ///
    /// # Safety
    /// `f` must be a live LLVM 21 value from the owner. Its module and
    /// context must remain live, free of concurrent access and unmodified
    /// throughout the borrow. Finish building and terminating all blocks first.
    pub unsafe fn borrow<T: ?Sized>(_owner: &'m T, f: LLVMValueRef) -> Result<Self, Stop> {
        // SAFETY: the caller keeps the value live. Guard function-only calls
        // and reject declarations before querying the entry block.
        unsafe {
            if f.is_null()
                || LLVMIsAFunction(f).is_null()
                || LLVMIsDeclaration(f) != 0
                || LLVMVerifyFunction(f, LLVMVerifierFailureAction::LLVMReturnStatusAction) != 0
            {
                return Err(Stop::Unsupported);
            }
            let ty = LLVMGlobalGetValueType(f);
            if LLVMIsFunctionVarArg(ty) != 0
                || LLVMGetFunctionCallConv(f) != 0
                || LLVMGetAttributeCountAtIndex(f, LLVMAttributeReturnIndex) != 0
                || LLVMGetAttributeCountAtIndex(f, LLVMAttributeFunctionIndex) != 0
            {
                return Err(Stop::Unsupported);
            }
            let ret = LLVMGetReturnType(ty);
            let result = width(LLVMGetTypeKind(ret), || LLVMGetIntTypeWidth(ret))?;
            let noundef = LLVMGetEnumAttributeKindForName(c"noundef".as_ptr(), 7);
            let mut params = Vec::new();
            for index in 0..LLVMCountParams(f) {
                if LLVMGetAttributeCountAtIndex(f, index + 1) != 1
                    || LLVMGetEnumAttributeAtIndex(f, index + 1, noundef).is_null()
                {
                    return Err(Stop::Unsupported);
                }
                let arg = LLVMGetParam(f, index);
                let ty = LLVMTypeOf(arg);
                let w = width(LLVMGetTypeKind(ty), || LLVMGetIntTypeWidth(ty))?;
                params.push((Id(arg, PhantomData), w));
            }
            let block = LLVMGetEntryBasicBlock(f);
            let entry = Cursor {
                id: Id(LLVMGetFirstInstruction(block), PhantomData),
                block,
                pred: std::ptr::null_mut(),
                first: true,
            };
            Ok(Self {
                params,
                result,
                entry,
            })
        }
    }
}

impl Id<'_> {
    pub fn undef(self, p: &mut Profile) -> bool {
        // SAFETY: this is a live operand. Only freeze may consume undef.
        p.call(|| unsafe { LLVMIsUndef(self.0) }) != 0
    }

    pub fn width(self, p: &mut Profile) -> Result<Width, Stop> {
        // SAFETY: the handle is live and integer-specific access is guarded.
        unsafe {
            let ty = p.call(|| LLVMTypeOf(self.0));
            width(p.call(|| LLVMGetTypeKind(ty)), || {
                p.call(|| LLVMGetIntTypeWidth(ty))
            })
        }
    }

    /// The caller has already checked the path's bindings. Only literals can
    /// remain. In particular, never synthesize an input for an unknown value.
    pub fn literal(self, p: &mut Profile) -> Result<(Width, Option<u64>), Stop> {
        let w = self.width(p)?;
        // SAFETY: integer width is at most 64. ZExtValue needs ConstantInt.
        unsafe {
            if p.call(|| LLVMIsPoison(self.0)) != 0 {
                Ok((w, None))
            } else if !p.call(|| LLVMIsAConstantInt(self.0)).is_null() {
                Ok((w, Some(p.call(|| LLVMConstIntGetZExtValue(self.0)))))
            } else if !p.call(|| LLVMIsAInstruction(self.0)).is_null() {
                Err(Stop::MissingDefinition)
            } else {
                Err(Stop::Unsupported)
            }
        }
    }
}

impl<'m> Cursor<'m> {
    pub fn id(self) -> Id<'m> {
        self.id
    }

    fn opcode(self, p: &mut Profile) -> llvm_sys::LLVMOpcode {
        // SAFETY: only non-null instruction handles form cursors.
        p.call(|| unsafe { LLVMGetInstructionOpcode(self.id.0) })
    }

    pub fn checked_opcode(self, p: &mut Profile) -> Result<llvm_sys::LLVMOpcode, Stop> {
        let code = self.opcode(p);
        if !matches!(code, LLVMRet | LLVMBr) {
            self.id.width(p)?;
        }
        let i = self.id.0;
        // SAFETY: instruction-specific flag queries are gated on the opcode.
        let unsupported = unsafe {
            p.call(|| LLVMHasMetadata(i)) != 0
                || match code {
                    LLVMAdd | LLVMShl => {
                        p.call(|| LLVMGetNSW(i)) != 0 || p.call(|| LLVMGetNUW(i)) != 0
                    }
                    LLVMLShr | LLVMAShr | LLVMUDiv | LLVMSDiv => p.call(|| LLVMGetExact(i)) != 0,
                    LLVMICmp => p.call(|| LLVMGetICmpSameSign(i)) != 0,
                    LLVMRet | LLVMBr | LLVMPHI | LLVMSelect | LLVMXor | LLVMFreeze => false,
                    _ => true,
                }
        };
        if unsupported {
            Err(Stop::Unsupported)
        } else {
            Ok(code)
        }
    }

    pub fn advance(&mut self, p: &mut Profile) -> Result<(), Stop> {
        // SAFETY: this cursor denotes a live instruction.
        let next = p.call(|| unsafe { LLVMGetNextInstruction(self.id.0) });
        if next.is_null() {
            return Err(Stop::Unresolved);
        }
        self.id.0 = next;
        self.first = false;
        Ok(())
    }

    pub fn operand(self, index: u32, p: &mut Profile) -> Result<Id<'m>, Stop> {
        // SAFETY: check the instruction's operand bounds first.
        unsafe {
            if index >= p.call(|| LLVMGetNumOperands(self.id.0)) as u32 {
                return Err(Stop::MissingDefinition);
            }
            Ok(Id(p.call(|| LLVMGetOperand(self.id.0, index)), PhantomData))
        }
    }

    pub fn predicate(self, p: &mut Profile) -> Result<LLVMIntPredicate, Stop> {
        if self.opcode(p) != LLVMICmp {
            return Err(Stop::Unsupported);
        }
        // SAFETY: this instruction is an icmp.
        Ok(p.call(|| unsafe { LLVMGetICmpPredicate(self.id.0) }))
    }

    pub fn condition(self, p: &mut Profile) -> Result<Option<Id<'m>>, Stop> {
        if self.opcode(p) != LLVMBr {
            return Err(Stop::Unsupported);
        }
        // SAFETY: only conditional branch instructions have a condition.
        unsafe {
            Ok((p.call(|| LLVMIsConditional(self.id.0)) != 0)
                .then(|| Id(p.call(|| LLVMGetCondition(self.id.0)), PhantomData)))
        }
    }

    pub fn successor(self, index: u32, p: &mut Profile) -> Result<Self, Stop> {
        // SAFETY: the successor index is in range on a verified branch.
        unsafe {
            if self.opcode(p) != LLVMBr || index >= p.call(|| LLVMGetNumSuccessors(self.id.0)) {
                return Err(Stop::Unresolved);
            }
            let block = p.call(|| LLVMGetSuccessor(self.id.0, index));
            Ok(Self {
                id: Id(p.call(|| LLVMGetFirstInstruction(block)), PhantomData),
                block,
                pred: self.block,
                first: true,
            })
        }
    }

    pub fn incoming(
        self,
        cx: &Context,
        b: &mut Budget<'_>,
        p: &mut Profile,
    ) -> Result<Id<'m>, Stop> {
        if self.opcode(p) != LLVMPHI {
            return Err(Stop::Unsupported);
        }
        // SAFETY: use only indices belonging to this verified PHI.
        unsafe {
            for j in 0..p.call(|| LLVMCountIncoming(self.id.0)) {
                b.step(cx)?;
                if p.call(|| LLVMGetIncomingBlock(self.id.0, j)) == self.pred {
                    return Ok(Id(
                        p.call(|| LLVMGetIncomingValue(self.id.0, j)),
                        PhantomData,
                    ));
                }
            }
        }
        Err(Stop::MissingDefinition)
    }
}
