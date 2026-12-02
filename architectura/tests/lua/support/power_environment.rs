//! Test FP binding for power paths; arithmetic remains in emitted ASEM.
use architectura::reference::*;
use architectura_core::*;
#[derive(Default)]
pub struct Environment {
    pub state: ConcreteEnvironment,
    pub requests: Vec<FloatingPointRequest>,
    pub statuses: Vec<u32>,
    pub reject_at: Option<usize>,
}
impl From<ConcreteEnvironment> for Environment {
    fn from(state: ConcreteEnvironment) -> Self {
        Self {
            state,
            requests: vec![],
            statuses: vec![],
            reject_at: None,
        }
    }
}
impl RegisterEnvironment for Environment {
    fn read_register(&mut self, r: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        self.state.read_register(r)
    }
    fn write_register(
        &mut self,
        r: RegisterDesc,
        v: &BitVector,
        p: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.state.write_register(r, v, p)
    }
}
impl MemoryEnvironment for Environment {
    fn load_memory(
        &mut self,
        a: &BitVector,
        r: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.state.load_memory(a, r)
    }
    fn store_memory(
        &mut self,
        a: &BitVector,
        v: &BitVector,
        r: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.state.store_memory(a, v, r)
    }
}
impl ChoiceEnvironment for Environment {
    fn choose(&mut self, s: ChoiceSpec, c: ChoiceContext) -> Result<BitVector, EnvironmentError> {
        self.state.choose(s, c)
    }
}
impl OpaqueEnvironment for Environment {
    fn invoke_opaque(
        &mut self,
        i: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        self.state.invoke_opaque(i)
    }
}
impl FloatingPointEnvironment for Environment {
    fn evaluate_fp_with_status(
        &mut self,
        r: &FloatingPointRequest,
    ) -> Result<(BitVector, u32), EnvironmentError> {
        use architectura::reference::softfloat::{
            fused_multiply_add, FloatFormat, FmaSigns, FpControl,
        };
        self.requests.push(r.clone());
        if self.reject_at == Some(self.requests.len()) {
            return Err(EnvironmentError::unsupported("test FP", "refused"));
        }
        let answer = match r {
            FloatingPointRequest::Binary {
                op: FpOp::Add,
                left,
                right,
                bits: 64,
                round: RoundMode::Nearest,
            } => {
                let (bits, flags) = fused_multiply_add(
                    FloatFormat::BINARY64,
                    left.low_u64(),
                    1.0f64.to_bits(),
                    right.low_u64(),
                    FmaSigns::ADD,
                    FpControl::IEEE_NEAREST,
                );
                Ok((BitVector::from_u64(bits, 64).unwrap(), flags.bits()))
            }
            FloatingPointRequest::ToInteger {
                value,
                to_bits,
                signed: true,
                round: RoundMode::Zero,
            } if matches!(to_bits, 32 | 64) => {
                let n = if value.bits() == 32 {
                    f64::from(f32::from_bits(value.low_u64() as u32))
                } else {
                    f64::from_bits(value.low_u64())
                };
                let (minimum, maximum, indefinite) = if *to_bits == 32 {
                    (f64::from(i32::MIN), 2147483648.0, i64::from(i32::MIN))
                } else {
                    (-9223372036854775808.0, 9223372036854775808.0, i64::MIN)
                };
                let valid = n.is_finite() && (minimum..maximum).contains(&n);
                let bits = if valid { n.trunc() as i64 } else { indefinite };
                let flags = if !valid {
                    FpExceptionFlags::INVALID
                } else if n.trunc() != n {
                    FpExceptionFlags::INEXACT
                } else {
                    FpExceptionFlags::NONE
                };
                Ok((
                    BitVector::from_u64(bits as u64, *to_bits).unwrap(),
                    flags.bits(),
                ))
            }
            FloatingPointRequest::ToInteger {
                value,
                to_bits,
                signed: false,
                round: RoundMode::Zero,
            } if matches!(to_bits, 32 | 64) => {
                let n = if value.bits() == 32 {
                    f64::from(f32::from_bits(value.low_u64() as u32))
                } else {
                    f64::from_bits(value.low_u64())
                };
                let high = if *to_bits == 32 {
                    4294967296.0
                } else {
                    18446744073709551616.0
                };
                let valid = n.is_finite() && (0.0..high).contains(&n);
                let bits = if valid {
                    n.trunc() as u64
                } else {
                    1u64 << (*to_bits - 1)
                };
                let flags = if !valid {
                    FpExceptionFlags::INVALID
                } else if n.trunc() != n {
                    FpExceptionFlags::INEXACT
                } else {
                    FpExceptionFlags::NONE
                };
                Ok((BitVector::from_u64(bits, *to_bits).unwrap(), flags.bits()))
            }
            FloatingPointRequest::FromInteger {
                value,
                to_bits: 64,
                signed: true,
                round: RoundMode::Nearest,
            } if value.bits() == 32 => Ok((
                BitVector::from_u64(f64::from(value.low_u64() as u32 as i32).to_bits(), 64)
                    .unwrap(),
                FpExceptionFlags::NONE.bits(),
            )),
            FloatingPointRequest::Compare {
                predicate: FpCmp::Oeq,
                left,
                right,
                bits: 64,
            } => Ok((
                BitVector::from_u64(
                    u64::from(f64::from_bits(left.low_u64()) == f64::from_bits(right.low_u64())),
                    1,
                )
                .unwrap(),
                FpExceptionFlags::NONE.bits(),
            )),
            _ => Err(EnvironmentError::unsupported(
                "test FP status",
                "unsupported request",
            )),
        }?;
        self.statuses.push(answer.1);
        Ok(answer)
    }
    fn evaluate_fp(&mut self, r: &FloatingPointRequest) -> Result<BitVector, EnvironmentError> {
        self.requests.push(r.clone());
        if self.reject_at == Some(self.requests.len()) {
            return Err(EnvironmentError::unsupported("test FP", "refused"));
        }
        let (value, bits) = match r {
            FloatingPointRequest::Convert {
                value,
                from_bits: 64,
                to_bits: 32,
                ..
            } => (
                u64::from((f64::from_bits(value.low_u64()) as f32).to_bits()),
                32,
            ),
            FloatingPointRequest::Convert {
                value,
                from_bits: 32,
                to_bits: 64,
                ..
            } => (
                (f32::from_bits(value.low_u64() as u32) as f64).to_bits(),
                64,
            ),
            FloatingPointRequest::Binary {
                op,
                left,
                right,
                bits: 32,
                ..
            } => (
                u64::from(
                    match op {
                        FpOp::Add => {
                            f32::from_bits(left.low_u64() as u32)
                                + f32::from_bits(right.low_u64() as u32)
                        }
                        FpOp::Sub => {
                            f32::from_bits(left.low_u64() as u32)
                                - f32::from_bits(right.low_u64() as u32)
                        }
                        FpOp::Mul => {
                            f32::from_bits(left.low_u64() as u32)
                                * f32::from_bits(right.low_u64() as u32)
                        }
                        FpOp::Div => {
                            f32::from_bits(left.low_u64() as u32)
                                / f32::from_bits(right.low_u64() as u32)
                        }
                        _ => panic!("unexpected binary32 request"),
                    }
                    .to_bits(),
                ),
                32,
            ),
            FloatingPointRequest::Compare {
                predicate,
                left,
                right,
                bits: 32,
            } => (
                u64::from(match predicate {
                    FpCmp::Oeq => {
                        f32::from_bits(left.low_u64() as u32)
                            == f32::from_bits(right.low_u64() as u32)
                    }
                    FpCmp::Olt => {
                        f32::from_bits(left.low_u64() as u32)
                            < f32::from_bits(right.low_u64() as u32)
                    }
                    FpCmp::Ole => {
                        f32::from_bits(left.low_u64() as u32)
                            <= f32::from_bits(right.low_u64() as u32)
                    }
                    _ => panic!("unexpected binary32 comparison"),
                }),
                1,
            ),
            FloatingPointRequest::Binary {
                op,
                left,
                right,
                bits: 64,
                ..
            } => (
                match op {
                    FpOp::Mul => f64::from_bits(left.low_u64()) * f64::from_bits(right.low_u64()),
                    FpOp::Sub => f64::from_bits(left.low_u64()) - f64::from_bits(right.low_u64()),
                    _ => panic!("unexpected binary64 request"),
                }
                .to_bits(),
                64,
            ),
            FloatingPointRequest::Unary {
                op: FpUnOp::Round(_),
                value,
                bits: 64,
                round: RoundMode::Down,
            } => (f64::from_bits(value.low_u64()).floor().to_bits(), 64),
            FloatingPointRequest::Compare {
                predicate: FpCmp::Oeq,
                left,
                right,
                bits: 64,
            } => (
                u64::from(f64::from_bits(left.low_u64()) == f64::from_bits(right.low_u64())),
                1,
            ),
            FloatingPointRequest::FromInteger {
                value,
                to_bits: 32,
                signed: false,
                round: RoundMode::Nearest,
            } if value.bits() == 64 => (u64::from((value.low_u64() as f32).to_bits()), 32),
            FloatingPointRequest::FromInteger {
                value,
                to_bits: 64,
                signed: true,
                ..
            } if value.bits() == 64 => ((value.low_u64() as i64 as f64).to_bits(), 64),
            FloatingPointRequest::FromInteger {
                value,
                to_bits: 64,
                signed: false,
                round: RoundMode::Nearest,
            } if value.bits() == 64 => ((value.low_u64() as f64).to_bits(), 64),
            FloatingPointRequest::ToInteger {
                value,
                to_bits: 64,
                signed,
                round: RoundMode::Zero,
            } => {
                let n = if value.bits() == 32 {
                    f64::from(f32::from_bits(value.low_u64() as u32))
                } else {
                    f64::from_bits(value.low_u64())
                };
                (if *signed { n as i64 as u64 } else { n as u64 }, 64)
            }
            FloatingPointRequest::ToInteger {
                value,
                to_bits: 32,
                signed: true,
                round: RoundMode::Zero,
            } => (
                u64::from(
                    (if value.bits() == 32 {
                        f64::from(f32::from_bits(value.low_u64() as u32))
                    } else {
                        f64::from_bits(value.low_u64())
                    }) as i32 as u32,
                ),
                32,
            ),
            FloatingPointRequest::ToInteger {
                value,
                to_bits: 32,
                signed: false,
                round: RoundMode::Zero,
            } => (
                u64::from(
                    (if value.bits() == 32 {
                        f64::from(f32::from_bits(value.low_u64() as u32))
                    } else {
                        f64::from_bits(value.low_u64())
                    }) as u32,
                ),
                32,
            ),
            _ => {
                return Err(EnvironmentError::unsupported(
                    "test power FP",
                    "unsupported request",
                ))
            }
        };
        Ok(BitVector::from_u64(value, bits).unwrap())
    }
}
