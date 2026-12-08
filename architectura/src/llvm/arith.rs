//! Integer, packed-lane and floating-point operations.
//!
//! Operations without an exact LLVM form produce a frozen unknown rather than
//! an approximation.

use architectura_core::{BinOp, CmpOp, FpOp, UnOp};
use llvm_sys::core::*;
use llvm_sys::prelude::*;
use llvm_sys::LLVMIntPredicate;

use crate::llvm::llvm::NONAME;
use crate::llvm::LlvmEmitter;

impl LlvmEmitter {
    pub(crate) fn lower_binop(
        &mut self,
        op: BinOp,
        a: LLVMValueRef,
        b: LLVMValueRef,
        bits: u16,
    ) -> LLVMValueRef {
        unsafe {
            let bld = self.builder;
            match op {
                BinOp::Add => LLVMBuildAdd(bld, a, b, NONAME),
                BinOp::Sub => LLVMBuildSub(bld, a, b, NONAME),
                BinOp::Mul => LLVMBuildMul(bld, a, b, NONAME),
                BinOp::UDiv => LLVMBuildUDiv(bld, a, b, NONAME),
                BinOp::SDiv => LLVMBuildSDiv(bld, a, b, NONAME),
                BinOp::URem => LLVMBuildURem(bld, a, b, NONAME),
                BinOp::SRem => LLVMBuildSRem(bld, a, b, NONAME),
                BinOp::And => LLVMBuildAnd(bld, a, b, NONAME),
                BinOp::Or => LLVMBuildOr(bld, a, b, NONAME),
                BinOp::Xor => LLVMBuildXor(bld, a, b, NONAME),
                BinOp::Shl => LLVMBuildShl(bld, a, b, NONAME),
                BinOp::LShr => LLVMBuildLShr(bld, a, b, NONAME),
                BinOp::AShr => LLVMBuildAShr(bld, a, b, NONAME),
                BinOp::Rol => {
                    let w = LLVMConstInt(self.int_type(bits), bits as u64, 0);
                    let mask = LLVMConstInt(self.int_type(bits), (bits - 1) as u64, 0);
                    let l = LLVMBuildShl(bld, a, b, NONAME);
                    let sh = LLVMBuildSub(bld, w, b, NONAME);
                    let sh = LLVMBuildAnd(bld, sh, mask, NONAME);
                    let r = LLVMBuildLShr(bld, a, sh, NONAME);
                    LLVMBuildOr(bld, l, r, NONAME)
                }
                BinOp::Ror => {
                    let w = LLVMConstInt(self.int_type(bits), bits as u64, 0);
                    let mask = LLVMConstInt(self.int_type(bits), (bits - 1) as u64, 0);
                    let r = LLVMBuildLShr(bld, a, b, NONAME);
                    let sh = LLVMBuildSub(bld, w, b, NONAME);
                    let sh = LLVMBuildAnd(bld, sh, mask, NONAME);
                    let l = LLVMBuildShl(bld, a, sh, NONAME);
                    LLVMBuildOr(bld, l, r, NONAME)
                }
                BinOp::MulWideU => {
                    let aw = LLVMBuildZExt(bld, a, self.int_type(bits * 2), NONAME);
                    let bw = LLVMBuildZExt(bld, b, self.int_type(bits * 2), NONAME);
                    LLVMBuildMul(bld, aw, bw, NONAME)
                }
                BinOp::MulWideS => {
                    let aw = LLVMBuildSExt(bld, a, self.int_type(bits * 2), NONAME);
                    let bw = LLVMBuildSExt(bld, b, self.int_type(bits * 2), NONAME);
                    LLVMBuildMul(bld, aw, bw, NONAME)
                }
                // Typed LLVM saturating intrinsics preserve the exact relation.
                BinOp::AddSatS | BinOp::AddSatU | BinOp::SubSatS | BinOp::SubSatU => {
                    let name = match op {
                        BinOp::AddSatS => "sadd.sat",
                        BinOp::AddSatU => "uadd.sat",
                        BinOp::SubSatS => "ssub.sat",
                        _ => "usub.sat",
                    };
                    self.integer_intrinsic(name, bits, &[a, b])
                }
                BinOp::AndNot => {
                    let nb = LLVMBuildNot(bld, b, NONAME);
                    LLVMBuildAnd(bld, a, nb, NONAME)
                }
                BinOp::OrNot => {
                    let nb = LLVMBuildNot(bld, b, NONAME);
                    LLVMBuildOr(bld, a, nb, NONAME)
                }
                BinOp::Xnor => {
                    let nb = LLVMBuildNot(bld, b, NONAME);
                    LLVMBuildXor(bld, a, nb, NONAME)
                }
                // `llvm.smin`/`smax`/`umin`/`umax` would need an intrinsic
                // declaration; the compare-and-select form is exact and needs
                // none, and instcombine folds it back to the intrinsic.
                BinOp::SMin | BinOp::SMax | BinOp::UMin | BinOp::UMax => {
                    let predicate = match op {
                        BinOp::SMin | BinOp::SMax => CmpOp::SLt,
                        _ => CmpOp::ULt,
                    };
                    let less = LLVMBuildICmp(bld, int_pred(predicate), a, b, NONAME);
                    let (if_true, if_false) = match op {
                        BinOp::SMin | BinOp::UMin => (a, b),
                        _ => (b, a),
                    };
                    LLVMBuildSelect(bld, less, if_true, if_false, NONAME)
                }
                _ => self.opaque_value(bits),
            }
        }
    }

    pub(crate) fn lower_unop(&mut self, op: UnOp, a: LLVMValueRef, bits: u16) -> LLVMValueRef {
        unsafe {
            match op {
                UnOp::Not => LLVMBuildNot(self.builder, a, NONAME),
                UnOp::Neg => LLVMBuildNeg(self.builder, a, NONAME),
                UnOp::Bswap if bits == 8 => a,
                UnOp::Bswap if !bits.is_multiple_of(16) && bits.is_multiple_of(8) => {
                    let mut value = LLVMConstNull(self.int_type(bits));
                    for byte in 0..bits / 8 {
                        let shift = LLVMConstInt(self.int_type(bits), u64::from(byte * 8), 0);
                        let part = LLVMBuildLShr(self.builder, a, shift, NONAME);
                        let part = LLVMBuildTrunc(self.builder, part, self.int_type(8), NONAME);
                        let part = LLVMBuildZExt(self.builder, part, self.int_type(bits), NONAME);
                        let shift =
                            LLVMConstInt(self.int_type(bits), u64::from(bits - 8 - byte * 8), 0);
                        let part = LLVMBuildShl(self.builder, part, shift, NONAME);
                        value = LLVMBuildOr(self.builder, value, part, NONAME);
                    }
                    value
                }
                UnOp::Popcnt | UnOp::Clz | UnOp::Ctz | UnOp::Bswap | UnOp::BitReverse => {
                    let name = match op {
                        UnOp::Popcnt => "ctpop",
                        UnOp::Clz => "ctlz",
                        UnOp::Ctz => "cttz",
                        UnOp::Bswap => "bswap",
                        _ => "bitreverse",
                    };
                    let mut args = vec![a];
                    if matches!(op, UnOp::Clz | UnOp::Ctz) {
                        args.push(LLVMConstNull(self.int_type(1)));
                    }
                    self.integer_intrinsic(name, bits, &args)
                }
                _ => self.opaque_value(bits),
            }
        }
    }

    pub(crate) fn lower_extract_element(
        &mut self,
        vector: LLVMValueRef,
        lane: u32,
        element_bits: u16,
    ) -> LLVMValueRef {
        unsafe {
            let vector_bits = self.width(vector);
            let offset = lane
                .checked_mul(u32::from(element_bits))
                .expect("vector lane offset overflow");
            let end = offset
                .checked_add(u32::from(element_bits))
                .expect("vector lane end overflow");
            assert!(
                element_bits != 0 && end <= u32::from(vector_bits),
                "vector lane must fit its packed input"
            );
            if self.vector_lanes
                && vector_bits > element_bits
                && vector_bits.is_multiple_of(element_bits)
            {
                let lanes = u32::from(vector_bits / element_bits);
                let vec_ty = LLVMVectorType(self.int_type(element_bits), lanes);
                let as_vec = LLVMBuildBitCast(self.builder, vector, vec_ty, NONAME);
                let idx = LLVMConstInt(self.int_type(32), u64::from(lane), 0);
                return LLVMBuildExtractElement(self.builder, as_vec, idx, NONAME);
            }
            let shifted = if offset == 0 {
                vector
            } else {
                let count = LLVMConstInt(self.int_type(vector_bits), u64::from(offset), 0);
                LLVMBuildLShr(self.builder, vector, count, NONAME)
            };
            if element_bits == vector_bits {
                shifted
            } else {
                LLVMBuildTrunc(self.builder, shifted, self.int_type(element_bits), NONAME)
            }
        }
    }

    pub(crate) fn lower_insert_element(
        &mut self,
        vector: LLVMValueRef,
        element: LLVMValueRef,
        lane: u32,
        total_bits: u16,
    ) -> LLVMValueRef {
        unsafe {
            let vector_bits = self.width(vector);
            let element_bits = self.width(element);
            assert_eq!(
                vector_bits, total_bits,
                "insert result width must match its packed input"
            );
            let offset = lane
                .checked_mul(u32::from(element_bits))
                .expect("insert lane offset overflow");
            let end = offset
                .checked_add(u32::from(element_bits))
                .expect("insert lane end overflow");
            assert!(
                element_bits != 0 && end <= u32::from(total_bits),
                "inserted lane must fit its packed result"
            );
            if self.vector_lanes
                && total_bits > element_bits
                && total_bits.is_multiple_of(element_bits)
            {
                let lanes = u32::from(total_bits / element_bits);
                let vec_ty = LLVMVectorType(self.int_type(element_bits), lanes);
                let as_vec = LLVMBuildBitCast(self.builder, vector, vec_ty, NONAME);
                let idx = LLVMConstInt(self.int_type(32), u64::from(lane), 0);
                let updated = LLVMBuildInsertElement(self.builder, as_vec, element, idx, NONAME);
                return LLVMBuildBitCast(self.builder, updated, self.int_type(total_bits), NONAME);
            }

            let mut clear_mask = vec![u64::MAX; usize::from(total_bits).div_ceil(64)];
            if !total_bits.is_multiple_of(64) {
                clear_mask[usize::from(total_bits).div_ceil(64) - 1] =
                    (1_u64 << (total_bits % 64)) - 1;
            }
            for bit in offset..end {
                clear_mask[bit as usize / 64] &= !(1_u64 << (bit % 64));
            }
            let mask = LLVMConstIntOfArbitraryPrecision(
                self.int_type(total_bits),
                clear_mask.len() as u32,
                clear_mask.as_ptr(),
            );
            let packed = LLVMBuildAnd(self.builder, vector, mask, NONAME);
            let element = if element_bits == total_bits {
                element
            } else {
                LLVMBuildZExt(self.builder, element, self.int_type(total_bits), NONAME)
            };
            let element = if offset == 0 {
                element
            } else {
                let count = LLVMConstInt(self.int_type(total_bits), u64::from(offset), 0);
                LLVMBuildShl(self.builder, element, count, NONAME)
            };
            LLVMBuildOr(self.builder, packed, element, NONAME)
        }
    }

    pub(crate) fn lower_fp_binop(
        &mut self,
        op: FpOp,
        a: LLVMValueRef,
        b: LLVMValueRef,
        bits: u16,
    ) -> LLVMValueRef {
        unsafe {
            let Some(fty) = self.fp_type(bits) else {
                return self.opaque_value(bits);
            };
            let af = LLVMBuildBitCast(self.builder, a, fty, NONAME);
            let bf = LLVMBuildBitCast(self.builder, b, fty, NONAME);
            let rf = match op {
                FpOp::Add => LLVMBuildFAdd(self.builder, af, bf, NONAME),
                FpOp::Sub => LLVMBuildFSub(self.builder, af, bf, NONAME),
                FpOp::Mul => LLVMBuildFMul(self.builder, af, bf, NONAME),
                FpOp::MulX => return self.lower_fp_mulx(a, b, af, bf, bits),
                FpOp::Div => LLVMBuildFDiv(self.builder, af, bf, NONAME),
                FpOp::Rem => LLVMBuildFRem(self.builder, af, bf, NONAME),
                _ => return self.opaque_value(bits),
            };
            LLVMBuildBitCast(self.builder, rf, self.int_type(bits), NONAME)
        }
    }

    /// Arm64 `FMULX`: an ordinary product, except that zero times infinity
    /// (either way round) is 2.0 with the XOR of the operand signs instead of
    /// the default NaN. `af`/`bf` are `a`/`b` already bitcast to FP.
    unsafe fn lower_fp_mulx(
        &mut self,
        a: LLVMValueRef,
        b: LLVMValueRef,
        af: LLVMValueRef,
        bf: LLVMValueRef,
        bits: u16,
    ) -> LLVMValueRef {
        unsafe {
            let normal = LLVMBuildFMul(self.builder, af, bf, NONAME);
            let normal = LLVMBuildBitCast(self.builder, normal, self.int_type(bits), NONAME);
            let Some((sign, magnitude, infinity, two)) = (match bits {
                16 => Some((0x8000, 0x7fff, 0x7c00, 0x4000)),
                32 => Some((0x8000_0000, 0x7fff_ffff, 0x7f80_0000, 0x4000_0000)),
                64 => Some((
                    0x8000_0000_0000_0000,
                    0x7fff_ffff_ffff_ffff,
                    0x7ff0_0000_0000_0000,
                    0x4000_0000_0000_0000,
                )),
                _ => None,
            }) else {
                return self.opaque_value(bits);
            };
            let ty = self.int_type(bits);
            let constant = |value| LLVMConstInt(ty, value, 0);
            let zero = constant(0);
            let amag = LLVMBuildAnd(self.builder, a, constant(magnitude), NONAME);
            let bmag = LLVMBuildAnd(self.builder, b, constant(magnitude), NONAME);
            let az = LLVMBuildICmp(
                self.builder,
                LLVMIntPredicate::LLVMIntEQ,
                amag,
                zero,
                NONAME,
            );
            let bz = LLVMBuildICmp(
                self.builder,
                LLVMIntPredicate::LLVMIntEQ,
                bmag,
                zero,
                NONAME,
            );
            let ai = LLVMBuildICmp(
                self.builder,
                LLVMIntPredicate::LLVMIntEQ,
                amag,
                constant(infinity),
                NONAME,
            );
            let bi = LLVMBuildICmp(
                self.builder,
                LLVMIntPredicate::LLVMIntEQ,
                bmag,
                constant(infinity),
                NONAME,
            );
            let special = LLVMBuildOr(
                self.builder,
                LLVMBuildAnd(self.builder, az, bi, NONAME),
                LLVMBuildAnd(self.builder, ai, bz, NONAME),
                NONAME,
            );
            let sign = LLVMBuildAnd(
                self.builder,
                LLVMBuildXor(self.builder, a, b, NONAME),
                constant(sign),
                NONAME,
            );
            let special_value = LLVMBuildOr(self.builder, constant(two), sign, NONAME);
            LLVMBuildSelect(self.builder, special, special_value, normal, NONAME)
        }
    }
}

pub(crate) fn int_pred(op: CmpOp) -> LLVMIntPredicate {
    use LLVMIntPredicate::*;
    match op {
        CmpOp::Eq => LLVMIntEQ,
        CmpOp::Ne => LLVMIntNE,
        CmpOp::ULt => LLVMIntULT,
        CmpOp::ULe => LLVMIntULE,
        CmpOp::UGt => LLVMIntUGT,
        CmpOp::UGe => LLVMIntUGE,
        CmpOp::SLt => LLVMIntSLT,
        CmpOp::SLe => LLVMIntSLE,
        CmpOp::SGt => LLVMIntSGT,
        CmpOp::SGe => LLVMIntSGE,
        _ => LLVMIntNE,
    }
}
