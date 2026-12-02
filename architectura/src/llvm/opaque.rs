//! Structured opaque intrinsics.
//!
//! LLVM has no node that carries archsem's full opaque contract, so a valid
//! fall-through descriptor becomes exactly one external call
//! (`archsem.opaque.<hex identity>.v<revision>.<signature>`). Register reads
//! are passed as extra arguments, and writes and clobbers are applied from that
//! single call's results.

use std::ffi::CString;
use std::fmt;

use architectura_core::{
    IrEmitter, OpaqueBitWidth, OpaqueControlBehavior, OpaqueIntrinsic, OpaqueIntrinsicIdentity,
    OpaqueRegisterEffectKind, OpaqueRegisterTarget, OpaqueValidationError, OpaqueValueRef,
    RegisterDesc, RegisterId, RegisterRole,
};
use llvm_sys::core::*;
use llvm_sys::prelude::*;

use crate::llvm::llvm::NONAME;
use crate::llvm::LlvmEmitter;

/// LLVM has no native node carrying archsem's complete opaque contract. A
/// valid fall-through descriptor is therefore emitted as exactly one ordinary
/// external call, whose default LLVM effects make it an observable conservative
/// fallback. The full descriptor remains available through diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpaqueLoweringCapability {
    ObservableExternalCall,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpaqueLoweringPlan {
    pub capability: OpaqueLoweringCapability,
    pub output_count: usize,
}

/// A structured-opaque preflight failure. No LLVM state is changed when this is
/// returned by [`LlvmEmitter::try_opaque_intrinsic`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OpaqueLoweringError {
    InvalidDescriptor(OpaqueValidationError),
    InputWidthMismatch {
        input: usize,
        expected: OpaqueBitWidth,
        actual: u16,
    },
    UnsupportedRegisterTarget(OpaqueRegisterTarget),
    UnsupportedRegisterEffect(OpaqueRegisterEffectKind),
    ConflictingIdentityContract(OpaqueIntrinsicIdentity),
    UnsupportedControl(OpaqueControlBehavior),
}

impl fmt::Display for OpaqueLoweringError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDescriptor(error) => {
                write!(formatter, "invalid opaque descriptor: {error}")
            }
            Self::InputWidthMismatch {
                input,
                expected,
                actual,
            } => write!(
                formatter,
                "opaque input {input} requires {expected:?}, but LLVM received {actual} bits"
            ),
            Self::UnsupportedRegisterTarget(target) => write!(
                formatter,
                "LLVM does not understand opaque register target {target:?}"
            ),
            Self::UnsupportedRegisterEffect(effect) => write!(
                formatter,
                "LLVM does not understand opaque register effect {effect:?}"
            ),
            Self::ConflictingIdentityContract(identity) => write!(
                formatter,
                "opaque identity {} revision {} was reused with a conflicting contract",
                identity.name, identity.revision
            ),
            Self::UnsupportedControl(control) => write!(
                formatter,
                "LLVM cannot preserve opaque control contract {control:?} in an external call"
            ),
        }
    }
}

impl std::error::Error for OpaqueLoweringError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidDescriptor(error) => Some(error),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpaqueLoweringDiagnostic {
    pub descriptor: OpaqueIntrinsic,
    pub capability: OpaqueLoweringCapability,
}

impl LlvmEmitter {
    /// Validate a structured opaque invocation without changing the module or
    /// builder insertion point.
    pub fn preflight_opaque_intrinsic(
        &self,
        descriptor: &OpaqueIntrinsic,
        args: &[LLVMValueRef],
    ) -> Result<OpaqueLoweringPlan, OpaqueLoweringError> {
        descriptor
            .validate(args.len())
            .map_err(OpaqueLoweringError::InvalidDescriptor)?;
        for (input, (contract, value)) in descriptor.inputs.iter().zip(args).enumerate() {
            let actual = unsafe { self.width(*value) };
            if !opaque_width_accepts(contract.width, actual) {
                return Err(OpaqueLoweringError::InputWidthMismatch {
                    input,
                    expected: contract.width,
                    actual,
                });
            }
        }
        self.preflight_opaque_descriptor(descriptor)
    }

    pub(crate) fn preflight_opaque_descriptor(
        &self,
        descriptor: &OpaqueIntrinsic,
    ) -> Result<OpaqueLoweringPlan, OpaqueLoweringError> {
        descriptor
            .validate(descriptor.inputs.len())
            .map_err(OpaqueLoweringError::InvalidDescriptor)?;
        for effect in &descriptor.registers {
            match effect.target {
                OpaqueRegisterTarget::Slice(_)
                | OpaqueRegisterTarget::Flag(_)
                | OpaqueRegisterTarget::Storage(_)
                | OpaqueRegisterTarget::AllRegisters
                | OpaqueRegisterTarget::AllFlags
                | OpaqueRegisterTarget::AllArchitecturalState => {}
                target => return Err(OpaqueLoweringError::UnsupportedRegisterTarget(target)),
            }
            match effect.effect {
                OpaqueRegisterEffectKind::Read
                | OpaqueRegisterEffectKind::Write { .. }
                | OpaqueRegisterEffectKind::Preserved
                | OpaqueRegisterEffectKind::Undefined
                | OpaqueRegisterEffectKind::ConservativeClobber => {}
                effect => return Err(OpaqueLoweringError::UnsupportedRegisterEffect(effect)),
            }
        }
        if !matches!(descriptor.control, OpaqueControlBehavior::FallThrough) {
            return Err(OpaqueLoweringError::UnsupportedControl(descriptor.control));
        }
        if self
            .opaque_contracts
            .get(&opaque_signature_key(descriptor))
            .is_some_and(|existing| existing != descriptor)
        {
            return Err(OpaqueLoweringError::ConflictingIdentityContract(
                descriptor.identity.clone(),
            ));
        }
        Ok(OpaqueLoweringPlan {
            capability: OpaqueLoweringCapability::ObservableExternalCall,
            output_count: descriptor.outputs.len(),
        })
    }

    /// Emit one observable external call and retain the complete descriptor in
    /// a typed diagnostic. Register writes and clobbers are applied from the
    /// same returned values after that single invocation.
    pub fn try_opaque_intrinsic(
        &mut self,
        descriptor: OpaqueIntrinsic,
        args: &[LLVMValueRef],
    ) -> Result<smallvec::SmallVec<[LLVMValueRef; 4]>, OpaqueLoweringError> {
        let plan = self.preflight_opaque_intrinsic(&descriptor, args)?;
        self.opaque_contracts
            .insert(opaque_signature_key(&descriptor), descriptor.clone());
        let mut invocation_args = args.to_vec();
        self.push_opaque_register_reads(&descriptor, &mut invocation_args);

        self.opaque_diagnostics.push(OpaqueLoweringDiagnostic {
            descriptor: descriptor.clone(),
            capability: plan.capability,
        });
        let outputs = unsafe {
            self.external_structured_opaque_call(&descriptor, invocation_args.as_slice())
        };
        self.apply_opaque_register_effects(&descriptor, args, &outputs);
        Ok(outputs)
    }

    /// Append the current value of every register the descriptor reads, in
    /// descriptor order. Aggregate targets read every tracked register view
    /// they cover, in ascending `(register, width)` order.
    fn push_opaque_register_reads(
        &mut self,
        descriptor: &OpaqueIntrinsic,
        invocation_args: &mut Vec<LLVMValueRef>,
    ) {
        for effect in &descriptor.registers {
            if !matches!(effect.effect, OpaqueRegisterEffectKind::Read) {
                continue;
            }
            match effect.target {
                OpaqueRegisterTarget::Slice(register) | OpaqueRegisterTarget::Flag(register) => {
                    invocation_args.push(self.reg(register));
                }
                OpaqueRegisterTarget::Storage(register) => {
                    invocation_args.push(self.reg(RegisterDesc {
                        id: register,
                        bits: 64,
                    }));
                }
                OpaqueRegisterTarget::AllRegisters
                | OpaqueRegisterTarget::AllFlags
                | OpaqueRegisterTarget::AllArchitecturalState => {
                    for register in
                        self.tracked_registers(|id| opaque_aggregate_includes(effect.target, id))
                    {
                        invocation_args.push(self.reg(register));
                    }
                }
                _ => unreachable!("opaque register target passed LLVM preflight"),
            }
        }
    }

    /// Apply the descriptor's register writes and clobbers. Written values come
    /// from the call's inputs or outputs; clobbers become fresh unknowns.
    fn apply_opaque_register_effects(
        &mut self,
        descriptor: &OpaqueIntrinsic,
        args: &[LLVMValueRef],
        outputs: &[LLVMValueRef],
    ) {
        for effect in &descriptor.registers {
            match effect.effect {
                OpaqueRegisterEffectKind::Read | OpaqueRegisterEffectKind::Preserved => {}
                OpaqueRegisterEffectKind::Write { value, policy } => {
                    let value = match value {
                        OpaqueValueRef::Input(input) => args[usize::from(input)],
                        OpaqueValueRef::Output(output) => outputs[usize::from(output)],
                    };
                    match effect.target {
                        OpaqueRegisterTarget::Slice(register)
                        | OpaqueRegisterTarget::Flag(register) => {
                            self.write_reg_with_policy(register, value, policy);
                        }
                        OpaqueRegisterTarget::Storage(register) => {
                            // Write every tracked view of the storage, plus the
                            // view at the written value's own width.
                            let value_bits = unsafe { self.width(value) };
                            let mut widths = self
                                .tracked_registers(|id| id == register)
                                .into_iter()
                                .map(|view| view.bits)
                                .collect::<Vec<_>>();
                            widths.push(value_bits);
                            widths.sort_unstable();
                            widths.dedup();
                            for bits in widths {
                                self.write_reg_with_policy(
                                    RegisterDesc { id: register, bits },
                                    value,
                                    policy,
                                );
                            }
                        }
                        OpaqueRegisterTarget::AllRegisters
                        | OpaqueRegisterTarget::AllFlags
                        | OpaqueRegisterTarget::AllArchitecturalState => {
                            unreachable!("aggregate opaque write rejected by validation")
                        }
                        _ => unreachable!("opaque register target passed LLVM preflight"),
                    }
                }
                OpaqueRegisterEffectKind::Undefined
                | OpaqueRegisterEffectKind::ConservativeClobber => {
                    let targets = match effect.target {
                        OpaqueRegisterTarget::Slice(register)
                        | OpaqueRegisterTarget::Flag(register) => vec![register],
                        OpaqueRegisterTarget::Storage(register) => {
                            self.tracked_registers(|id| id == register)
                        }
                        target @ (OpaqueRegisterTarget::AllRegisters
                        | OpaqueRegisterTarget::AllFlags
                        | OpaqueRegisterTarget::AllArchitecturalState) => {
                            self.tracked_registers(|id| opaque_aggregate_includes(target, id))
                        }
                        _ => unreachable!("opaque register target passed LLVM preflight"),
                    };
                    for register in targets {
                        let unknown = unsafe { self.opaque_value(register.bits) };
                        self.write_reg(register, unknown);
                    }
                }
                _ => unreachable!("opaque register effect passed LLVM preflight"),
            }
        }
    }

    /// Every register view this emitter has storage for whose register
    /// matches, in ascending `(register, width)` order.
    fn tracked_registers(&self, matches: impl Fn(RegisterId) -> bool) -> Vec<RegisterDesc> {
        let mut views = self
            .regs
            .keys()
            .filter(|(id, _)| matches(*id))
            .map(|&(id, bits)| RegisterDesc { id, bits })
            .collect::<Vec<_>>();
        views.sort_unstable_by_key(|view| (view.id, view.bits));
        views
    }

    /// Emit one call whose return type contains every result. A struct return is
    /// used for multiple outputs so independently extracting values never
    /// re-executes a non-deterministic or side-effecting opaque operation.
    unsafe fn external_structured_opaque_call(
        &mut self,
        descriptor: &OpaqueIntrinsic,
        args: &[LLVMValueRef],
    ) -> smallvec::SmallVec<[LLVMValueRef; 4]> {
        unsafe {
            let mut parameter_types = args
                .iter()
                .map(|&argument| LLVMTypeOf(argument))
                .collect::<Vec<_>>();
            let mut output_types = descriptor
                .outputs
                .iter()
                .map(|output| self.int_type(output.bits))
                .collect::<Vec<_>>();
            let result_type = match output_types.as_mut_slice() {
                [] => LLVMVoidTypeInContext(self.ctx),
                [output] => *output,
                outputs => {
                    LLVMStructTypeInContext(self.ctx, outputs.as_mut_ptr(), outputs.len() as u32, 0)
                }
            };
            let function_type = LLVMFunctionType(
                result_type,
                parameter_types.as_mut_ptr(),
                parameter_types.len() as u32,
                0,
            );
            let signature = args
                .iter()
                .map(|&argument| format!("i{}", self.width(argument)))
                .chain(
                    descriptor
                        .outputs
                        .iter()
                        .map(|output| format!("r{}", output.bits)),
                )
                .collect::<Vec<_>>()
                .join(".");
            let identity = encode_opaque_symbol_component(&descriptor.identity.name);
            let symbol = if signature.is_empty() {
                format!(
                    "archsem.opaque.{identity}.v{}",
                    descriptor.identity.revision
                )
            } else {
                format!(
                    "archsem.opaque.{identity}.v{}.{signature}",
                    descriptor.identity.revision
                )
            };
            let name = CString::new(symbol).expect("hex-encoded LLVM symbol has no NUL byte");
            let function = self.declare_function(&name, function_type);
            let call = self.build_call(function_type, function, args, c"");
            match descriptor.outputs.len() {
                0 => smallvec::SmallVec::new(),
                1 => smallvec::smallvec![call],
                count => (0..count)
                    .map(|index| LLVMBuildExtractValue(self.builder, call, index as u32, NONAME))
                    .collect(),
            }
        }
    }
}

/// What must agree for two descriptors to share one external symbol: the
/// identity and the input and output widths.
pub(crate) type OpaqueSignatureKey = (OpaqueIntrinsicIdentity, Vec<OpaqueBitWidth>, Vec<u16>);

fn opaque_signature_key(d: &OpaqueIntrinsic) -> OpaqueSignatureKey {
    (
        d.identity.clone(),
        d.inputs.iter().map(|i| i.width).collect(),
        d.outputs.iter().map(|o| o.bits).collect(),
    )
}

const fn opaque_width_accepts(contract: OpaqueBitWidth, actual: u16) -> bool {
    match contract {
        OpaqueBitWidth::Exact(expected) => actual == expected,
        OpaqueBitWidth::Range { min, max } => actual >= min && actual <= max,
        OpaqueBitWidth::Unknown => actual != 0,
        _ => false,
    }
}

fn opaque_aggregate_includes(target: OpaqueRegisterTarget, register: RegisterId) -> bool {
    match target {
        OpaqueRegisterTarget::AllRegisters => register.role != RegisterRole::Flag,
        OpaqueRegisterTarget::AllFlags => register.role == RegisterRole::Flag,
        OpaqueRegisterTarget::AllArchitecturalState => true,
        _ => false,
    }
}

/// Hex-encode an identity so any name is a valid, unambiguous LLVM symbol.
fn encode_opaque_symbol_component(identity: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut encoded = String::with_capacity(identity.len().saturating_mul(2));
    for &byte in identity.as_bytes() {
        encoded.push(HEX[usize::from(byte >> 4)] as char);
        encoded.push(HEX[usize::from(byte & 0x0f)] as char);
    }
    encoded
}
