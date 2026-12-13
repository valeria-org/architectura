//! Shared by the integration test and benchmark only. Parsing here creates
//! independent, synthetic LLVM modules *before* timing or visiting a function.

use bitwright::transform::Mismatch;
use foreign_ir::{live_llvm::Function, Stop};
use llvm_sys::{core::*, ir_reader::LLVMParseIRInContext, prelude::*};
use std::ffi::CStr;

pub struct Module {
    context: LLVMContextRef,
    module: LLVMModuleRef,
}

impl Module {
    pub fn new(ir: &str) -> Self {
        // SAFETY: the parser takes ownership of the copied buffer. The
        // returned module stays in this context until Drop.
        unsafe {
            let context = LLVMContextCreate();
            let buf = LLVMCreateMemoryBufferWithMemoryRangeCopy(
                ir.as_ptr().cast(),
                ir.len(),
                c"fixture".as_ptr(),
            );
            let mut module = std::ptr::null_mut();
            let mut error = std::ptr::null_mut();
            if LLVMParseIRInContext(context, buf, &mut module, &mut error) != 0 {
                let reason = if error.is_null() {
                    String::from("LLVM parser failed")
                } else {
                    let reason = CStr::from_ptr(error).to_string_lossy().into_owned();
                    LLVMDisposeMessage(error);
                    reason
                };
                LLVMContextDispose(context);
                panic!("{reason}");
            }
            Self { context, module }
        }
    }

    pub fn borrow(&self) -> Result<Function<'_>, Stop> {
        // SAFETY: the module is immutable and only accessible through self.
        unsafe { Function::borrow(self, LLVMGetNamedFunction(self.module, c"f".as_ptr())) }
    }

    pub fn render(&self) -> String {
        // SAFETY: the module owns @f. Release the returned message after copy.
        unsafe {
            let f = LLVMGetNamedFunction(self.module, c"f".as_ptr());
            assert!(!f.is_null());
            let text = LLVMPrintValueToString(f);
            let result = CStr::from_ptr(text).to_string_lossy().into_owned();
            LLVMDisposeMessage(text);
            result
        }
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        // SAFETY: all function borrows have ended.
        unsafe {
            LLVMDisposeModule(self.module);
            LLVMContextDispose(self.context);
        }
    }
}

pub struct Pair {
    pub name: &'static str,
    pub source: &'static str,
    pub target: &'static str,
    pub reverse: Option<Mismatch>,
}

pub const PAIRS: &[Pair] = &[
    Pair {
        name: "shift",
        source: "define i8 @f(i8 noundef %x) {
  %s = shl i8 1, %x
  ret i8 %s
}",
        target: "define i8 @f(i8 noundef %x) {
  %s = shl i8 1, %x
  %ok = icmp ult i8 %x, 8
  %r = select i1 %ok, i8 %s, i8 0
  ret i8 %r
}",
        reverse: Some(Mismatch::TargetPoison),
    },
    Pair {
        name: "division",
        source: "define i8 @f(i8 noundef %x) {
  %q = udiv i8 17, %x
  %nz = icmp ne i8 %x, 0
  %r = select i1 %nz, i8 %q, i8 0
  ret i8 %r
}",
        target: "define i8 @f(i8 noundef %x) {
entry:
  %nz = icmp ne i8 %x, 0
  br i1 %nz, label %divide, label %fallback
divide:
  %q = udiv i8 17, %x
  br label %join
fallback:
  br label %join
join:
  %r = phi i8 [ 0, %fallback ], [ %q, %divide ]
  ret i8 %r
}",
        reverse: Some(Mismatch::TargetUb),
    },
    Pair {
        name: "diamond",
        source: "define i8 @f(i8 noundef %x) {
entry:
  %c = icmp slt i8 %x, 0
  br i1 %c, label %yes, label %no
yes:
  %a = add i8 %x, 42
  br label %join
no:
  %b = xor i8 %x, -1
  br label %join
join:
  %r = phi i8 [ %a, %yes ], [ %b, %no ]
  ret i8 %r
}",
        target: "define i8 @f(i8 noundef %x) {
  %a = add i8 %x, 42
  %b = xor i8 %x, -1
  %c = icmp slt i8 %x, 0
  %r = select i1 %c, i8 %a, i8 %b
  ret i8 %r
}",
        reverse: None,
    },
    Pair {
        name: "branch",
        source: "define i8 @f(i8 noundef %x) {
entry:
  %s = lshr i8 %x, %x
  %c = icmp eq i8 %s, 0
  br i1 %c, label %yes, label %no
yes:
  ret i8 %x
no:
  ret i8 %x
}",
        target: "define i8 @f(i8 noundef %x) {
  ret i8 %x
}",
        reverse: Some(Mismatch::TargetUb),
    },
    Pair {
        name: "signed",
        source: "define i8 @f(i8 noundef %x) {
  %q = sdiv i8 %x, -1
  ret i8 %q
}",
        target: "define i8 @f(i8 noundef %x) {
  %c = xor i8 %x, -1
  %q = add i8 %c, 1
  ret i8 %q
}",
        reverse: Some(Mismatch::TargetUb),
    },
    Pair {
        name: "freeze",
        source: "define i1 @f(i1 noundef %x) {
  %a = freeze i1 poison
  %b = freeze i1 poison
  %r = xor i1 %a, %b
  ret i1 %r
}",
        target: "define i1 @f(i1 noundef %x) {
  %a = freeze i1 poison
  %r = xor i1 %a, %a
  ret i1 %r
}",
        reverse: Some(Mismatch::Value),
    },
];
