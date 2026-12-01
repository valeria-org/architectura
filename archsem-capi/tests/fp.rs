//! Typed floating-point operations (`archsem_fragment_node_fp`).

use std::ffi::CStr;
use std::ptr;

use archsem::abi;
use archsem::*;

struct Lifted {
    lifter: *mut LifterHandle,
    fragment: *mut FragmentView,
}

impl Drop for Lifted {
    fn drop(&mut self) {
        unsafe {
            archsem_fragment_free(self.fragment);
            archsem_lifter_free(self.lifter);
        }
    }
}

fn lift(arch: u32, bytes: &[u8]) -> Lifted {
    let mut lifter = ptr::null_mut();
    assert_eq!(
        unsafe { archsem_lifter_new(arch, 0, &mut lifter, ptr::null_mut()) },
        abi::STATUS_OK
    );
    let mut fragment = ptr::null_mut();
    let mut error = ptr::null_mut();
    let status = unsafe {
        archsem_lift_instruction(
            lifter,
            bytes.as_ptr(),
            bytes.len(),
            0x1000,
            &mut fragment,
            &mut error,
        )
    };
    if status != abi::STATUS_OK {
        let message = unsafe { CStr::from_ptr(archsem_error_message(error)) }.to_string_lossy();
        panic!("{bytes:02x?}: {message}");
    }
    Lifted { lifter, fragment }
}

/// What a test needs from a node with a typed FP record, read while the
/// fragment is alive. `abi::Node` itself borrows the fragment's storage
/// (`outputs`, `op_name`), and the `Lifted` returned by `lift(..)` is usually a
/// temporary dropped at the end of the statement, so nothing that dereferences
/// those pointers may outlive this function.
#[derive(Clone, Copy, Debug)]
struct FpNode {
    kind: u32,
    /// The record's status value is the node's second output.
    status_is_output: bool,
}

/// `(op_name, fp, node)` of every node with a typed FP record.
fn fp_ops(lifted: &Lifted) -> Vec<(String, abi::FpInfo, FpNode)> {
    let mut count = 0;
    let nodes = unsafe { archsem_fragment_nodes(lifted.fragment, &mut count) };
    let mut out = Vec::new();
    for index in 0..count {
        let node = unsafe { *nodes.add(index) };
        let info = unsafe { archsem_fragment_node_fp(lifted.fragment, index) };
        if info.is_null() {
            continue;
        }
        let info = unsafe { *info };
        assert_eq!(
            info.struct_size as usize,
            std::mem::size_of::<abi::FpInfo>()
        );
        let name = if node.op_name.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(node.op_name) }
                .to_string_lossy()
                .into_owned()
        };
        let status_is_output = info.status != abi::NO_VALUE
            && node.output_count == 2
            && unsafe { *node.outputs.add(1) } == info.status;
        out.push((
            name,
            info,
            FpNode {
                kind: node.kind,
                status_is_output,
            },
        ));
    }
    // Out of range and null are absent, not errors.
    assert!(unsafe { archsem_fragment_node_fp(lifted.fragment, count + 5) }.is_null());
    assert!(unsafe { archsem_fragment_node_fp(ptr::null(), 0) }.is_null());
    out
}

fn only(lifted: &Lifted) -> (abi::FpInfo, FpNode) {
    let ops = fp_ops(lifted);
    assert_eq!(
        ops.len(),
        1,
        "{:?}",
        ops.iter().map(|op| &op.0).collect::<Vec<_>>()
    );
    (ops[0].1, ops[0].2)
}

fn lift_status(bytes: &[u8]) -> i32 {
    let mut lifter = ptr::null_mut();
    unsafe { archsem_lifter_new(abi::ARCH_X86_64, 0, &mut lifter, ptr::null_mut()) };
    let mut fragment = ptr::null_mut();
    let status = unsafe {
        archsem_lift_instruction(
            lifter,
            bytes.as_ptr(),
            bytes.len(),
            0,
            &mut fragment,
            ptr::null_mut(),
        )
    };
    unsafe {
        archsem_fragment_free(fragment);
        archsem_lifter_free(lifter);
    }
    status
}

#[test]
fn x86_scalar_sqrt_rounds_per_mxcsr_or_its_static_mode() {
    // vsqrtsd xmm0, xmm1, xmm2 (legacy SSE SQRTSD has no admitted semantics).
    let (info, node) = only(&lift(abi::ARCH_X86_64, &[0xc5, 0xf3, 0x51, 0xc2]));
    assert_eq!((info.kind, info.op), (abi::FP_UNARY, abi::FPUNOP_SQRT));
    assert_eq!(info.round, abi::ROUND_DYNAMIC);
    assert_eq!(
        (info.format, info.result_format),
        (abi::FP_FORMAT_F64, abi::FP_FORMAT_F64)
    );
    assert_eq!((info.bits, info.result_bits), (64, 64));
    assert!(node.status_is_output);
    // vsqrtsd xmm0{rd-sae}, xmm1, xmm2: toward -inf, exceptions suppressed.
    let (info, _) = only(&lift(
        abi::ARCH_X86_64,
        &[0x62, 0xf1, 0xf7, 0x38, 0x51, 0xc2],
    ));
    assert_eq!((info.op, info.round), (abi::FPUNOP_SQRT, abi::ROUND_DOWN));
    assert_eq!(info.status, abi::NO_VALUE);
    // sqrtsd xmm0, xmm1: legacy SSE folds its IEEE status into MXCSR too.
    assert_eq!(lift_status(&[0xf2, 0x0f, 0x51, 0xc1]), abi::STATUS_OK);
    let (info, node) = only(&lift(abi::ARCH_X86_64, &[0xf2, 0x0f, 0x51, 0xc1]));
    assert_eq!((info.kind, info.op), (abi::FP_UNARY, abi::FPUNOP_SQRT));
    assert_eq!(info.round, abi::ROUND_DYNAMIC);
    assert!(node.status_is_output);
}

#[test]
fn x86_conversions() {
    // cvttsd2si rax, xmm1
    let (info, node) = only(&lift(abi::ARCH_X86_64, &[0xf2, 0x48, 0x0f, 0x2c, 0xc1]));
    assert_eq!(info.kind, abi::FP_TO_INTEGER);
    assert_eq!(info.is_signed, 1);
    assert_eq!(info.round, abi::ROUND_ZERO);
    assert_eq!(
        (info.format, info.result_format),
        (abi::FP_FORMAT_F64, abi::FP_FORMAT_NONE)
    );
    assert_eq!((info.bits, info.result_bits), (64, 64));
    assert!(node.status_is_output);

    // cvtsi2sd xmm0, eax: rounded per MXCSR
    let (info, _) = only(&lift(abi::ARCH_X86_64, &[0xf2, 0x0f, 0x2a, 0xc0]));
    assert_eq!((info.kind, info.is_signed), (abi::FP_FROM_INTEGER, 1));
    assert_eq!(info.round, abi::ROUND_DYNAMIC);
    assert_eq!(
        (info.format, info.result_format),
        (abi::FP_FORMAT_NONE, abi::FP_FORMAT_F64)
    );
    assert_eq!((info.bits, info.result_bits), (32, 64));

    // cvtss2sd xmm0, xmm1
    let (info, _) = only(&lift(abi::ARCH_X86_64, &[0xf3, 0x0f, 0x5a, 0xc1]));
    assert_eq!(info.kind, abi::FP_CONVERT);
    assert_eq!(
        (info.format, info.result_format),
        (abi::FP_FORMAT_F32, abi::FP_FORMAT_F64)
    );
}

#[test]
fn x86_ucomisd_compares_with_three_predicates() {
    let ops = fp_ops(&lift(abi::ARCH_X86_64, &[0x66, 0x0f, 0x2e, 0xc1]));
    let predicates: Vec<_> = ops.iter().map(|(_, info, _)| info.op).collect();
    assert_eq!(predicates, [abi::FPCMP_OLT, abi::FPCMP_UNO, abi::FPCMP_UEQ]);
    for (name, info, node) in &ops {
        assert!(name.starts_with("fp.cmp."), "{name}");
        assert_eq!(info.kind, abi::FP_COMPARE);
        assert_eq!((info.format, info.bits), (abi::FP_FORMAT_F64, 64));
        assert_eq!(
            (info.result_format, info.result_bits),
            (abi::FP_FORMAT_NONE, 1)
        );
        assert!(node.status_is_output, "{name}: {info:?}");
    }
}

#[test]
fn x86_vcmpps_imm8_bit_4_selects_the_quiet_or_signalling_compare() {
    let predicates = |imm: u8| -> Vec<u32> {
        // vcmpps xmm0, xmm1, xmm2, imm8
        fp_ops(&lift(abi::ARCH_X86_64, &[0xc5, 0xf0, 0xc2, 0xc2, imm]))
            .iter()
            .map(|(_, info, _)| info.op)
            .collect()
    };
    // GT_OS signals on a QNaN, so each of the four lanes adds the unordered
    // compare that widens IE to any NaN; GT_OQ is quiet and does not.
    assert_eq!(predicates(0x0e), [abi::FPCMP_OGT, abi::FPCMP_UNO].repeat(4));
    assert_eq!(predicates(0x1e), [abi::FPCMP_OGT; 4]);
    // EQ_OQ is quiet; EQ_OS signals.
    assert_eq!(predicates(0x00), [abi::FPCMP_OEQ; 4]);
    assert_eq!(predicates(0x10), [abi::FPCMP_OEQ, abi::FPCMP_UNO].repeat(4));
}

#[test]
fn x86_roundsd_and_addsd() {
    // roundsd xmm0, xmm1, 2: toward +inf
    let (info, _) = only(&lift(
        abi::ARCH_X86_64,
        &[0x66, 0x0f, 0x3a, 0x0b, 0xc1, 0x02],
    ));
    assert_eq!(
        (info.kind, info.op, info.round),
        (abi::FP_UNARY, abi::FPUNOP_ROUND, abi::ROUND_UP)
    );
    // roundsd xmm0, xmm1, 4: the MXCSR mode
    let (info, _) = only(&lift(
        abi::ARCH_X86_64,
        &[0x66, 0x0f, 0x3a, 0x0b, 0xc1, 0x04],
    ));
    assert_eq!(
        (info.op, info.round),
        (abi::FPUNOP_ROUND, abi::ROUND_DYNAMIC)
    );
    // addsd xmm0, xmm1
    let (info, node) = only(&lift(abi::ARCH_X86_64, &[0xf2, 0x0f, 0x58, 0xc1]));
    assert_eq!(
        (info.kind, info.op, info.round),
        (abi::FP_BINARY, abi::FPOP_ADD, abi::ROUND_DYNAMIC)
    );
    assert!(node.status_is_output);
}

#[test]
fn aarch64_fsqrt_fcvtzs_fcmp() {
    // fsqrt d0, d1
    let (info, node) = only(&lift(abi::ARCH_AARCH64, &0x1e61_c020u32.to_le_bytes()));
    assert_eq!(
        (info.kind, info.op, info.round),
        (abi::FP_UNARY, abi::FPUNOP_SQRT, abi::ROUND_DYNAMIC)
    );
    assert_eq!(info.format, abi::FP_FORMAT_F64);
    assert_eq!(info.status, abi::NO_VALUE);
    // FP unary operations have their own typed node kind (view.rs), not a
    // generic intrinsic.
    assert_eq!(node.kind, abi::NODE_FP_UNARY);

    // fcvtzs x0, d1
    let (info, _) = only(&lift(abi::ARCH_AARCH64, &0x9e78_0020u32.to_le_bytes()));
    assert_eq!(
        (info.kind, info.is_signed, info.round),
        (abi::FP_TO_INTEGER, 1, abi::ROUND_ZERO)
    );
    assert_eq!((info.format, info.result_bits), (abi::FP_FORMAT_F64, 64));

    // fcmp s0, s1: NZCV and the FPSR exception flags are exact integer
    // semantics over the operand bits, so no typed FP compare remains.
    assert!(fp_ops(&lift(abi::ARCH_AARCH64, &0x1e21_2000u32.to_le_bytes())).is_empty());

    // fadd s0, s1, s2
    let (info, _) = only(&lift(abi::ARCH_AARCH64, &0x1e22_2820u32.to_le_bytes()));
    assert_eq!((info.kind, info.op), (abi::FP_BINARY, abi::FPOP_ADD));
    assert_eq!(info.format, abi::FP_FORMAT_F32);
}

#[test]
fn non_fp_nodes_have_no_record() {
    // add rax, rbx
    assert!(fp_ops(&lift(abi::ARCH_X86_64, &[0x48, 0x01, 0xd8])).is_empty());
    // cpuid is opaque, not floating point.
    assert!(fp_ops(&lift(abi::ARCH_X86_64, &[0x0f, 0xa2])).is_empty());
}
