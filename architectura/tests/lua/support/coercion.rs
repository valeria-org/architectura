//! Runtime coercion tests. Host f64 arithmetic is an independent test oracle.
use super::*;
use architectura::reference::*;
use architectura_core::*;
#[derive(Default)]
pub(super) struct Environment {
    pub(super) state: ConcreteEnvironment,
    pub(super) deny_result_store_after_fp: bool,
    pub(super) stores: Vec<u64>,
    pub(super) fp_calls: usize,
    pub(super) fp_requests: Vec<FloatingPointRequest>,
    pub(super) reject_fp_at: Option<usize>,
    integer_fp_calls: usize,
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
        if self.deny_result_store_after_fp
            && self.fp_calls > 0
            && a.low_u64() == RunConfig::default().frame_base
        {
            return Err(EnvironmentError::failure(
                "test memory",
                "destination denied after FP",
            ));
        }
        let previous = self.state.store_memory(a, v, r)?;
        self.stores.push(a.low_u64());
        Ok(previous)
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
        if let FloatingPointRequest::FromInteger {
            value,
            to_bits: 64,
            signed: true,
            round: RoundMode::Nearest,
        } = r
        {
            self.fp_calls += 1;
            self.fp_requests.push(r.clone());
            if self.reject_fp_at == Some(self.fp_calls) {
                return Err(EnvironmentError::unsupported("test FP", "refused"));
            }
            let integer = value.low_u64() as i64;
            assert!((-9_007_199_254_740_992..=9_007_199_254_740_992).contains(&integer));
            return Ok((
                BitVector::from_u64((integer as f64).to_bits(), 64).unwrap(),
                0,
            ));
        }
        let FloatingPointRequest::Binary {
            op: FpOp::Add,
            left,
            right,
            bits: 64,
            round: RoundMode::Nearest,
        } = r
        else {
            panic!("unexpected status FP request {r:?}");
        };
        self.fp_calls += 1;
        self.fp_requests.push(r.clone());
        if self.reject_fp_at == Some(self.fp_calls) {
            return Err(EnvironmentError::unsupported("test FP", "refused"));
        }
        // x * 1 + y is exactly binary addition; this integer-only oracle
        // provides both IEEE status and nearest-even rounding independently
        // of the host arithmetic used in the LuaJIT expected-result formula.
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
    fn evaluate_fp(&mut self, r: &FloatingPointRequest) -> Result<BitVector, EnvironmentError> {
        self.fp_calls += 1;
        self.fp_requests.push(r.clone());
        if self.reject_fp_at == Some(self.fp_calls) {
            return Err(EnvironmentError::unsupported("test FP", "refused"));
        }
        match r {
            FloatingPointRequest::Convert {
                value,
                from_bits: 64,
                to_bits: 32,
                ..
            } => Ok(BitVector::from_u64(
                u64::from((f64::from_bits(value.low_u64()) as f32).to_bits()),
                32,
            )
            .unwrap()),
            FloatingPointRequest::Convert {
                value,
                from_bits: 32,
                to_bits: 64,
                ..
            } => Ok(BitVector::from_u64(
                (f32::from_bits(value.low_u64() as u32) as f64).to_bits(),
                64,
            )
            .unwrap()),
            FloatingPointRequest::Binary {
                op,
                left,
                right,
                bits: 32,
                ..
            } => {
                let a = f32::from_bits(left.low_u64() as u32);
                let b = f32::from_bits(right.low_u64() as u32);
                let result = match op {
                    FpOp::Add => a + b,
                    FpOp::Sub => a - b,
                    FpOp::Mul => a * b,
                    FpOp::Div => a / b,
                    FpOp::Rem => a % b,
                    _ => panic!("unexpected binary32 operation"),
                };
                Ok(BitVector::from_u64(u64::from(result.to_bits()), 32).unwrap())
            }
            FloatingPointRequest::Compare {
                predicate,
                left,
                right,
                bits: 32,
            } => {
                let a = f32::from_bits(left.low_u64() as u32);
                let b = f32::from_bits(right.low_u64() as u32);
                let result = match predicate {
                    FpCmp::Oeq => a == b,
                    FpCmp::Olt => a < b,
                    FpCmp::Ole => a <= b,
                    FpCmp::Ogt => a > b,
                    FpCmp::Oge => a >= b,
                    _ => panic!("unexpected binary32 comparison"),
                };
                Ok(BitVector::from_u64(u64::from(result), 1).unwrap())
            }
            FloatingPointRequest::FromInteger {
                value,
                to_bits: 32,
                signed: true,
                ..
            } => {
                self.integer_fp_calls += 1;
                Ok(
                    BitVector::from_u64(u64::from((value.low_u64() as i64 as f32).to_bits()), 32)
                        .unwrap(),
                )
            }
            FloatingPointRequest::FromInteger {
                value,
                to_bits: 32,
                signed: false,
                ..
            } => {
                self.integer_fp_calls += 1;
                Ok(BitVector::from_u64(u64::from((value.low_u64() as f32).to_bits()), 32).unwrap())
            }
            FloatingPointRequest::Unary {
                op: FpUnOp::Round(_),
                value,
                bits: 32,
                round: RoundMode::Down,
            } => Ok(BitVector::from_u64(
                u64::from(f32::from_bits(value.low_u64() as u32).floor().to_bits()),
                32,
            )
            .unwrap()),
            FloatingPointRequest::Binary {
                op,
                left,
                right,
                bits: 64,
                ..
            } => {
                let a = f64::from_bits(left.low_u64());
                let b = f64::from_bits(right.low_u64());
                let result = match op {
                    FpOp::Add => a + b,
                    FpOp::Sub => a - b,
                    FpOp::Mul => a * b,
                    FpOp::Div => a / b,
                    FpOp::Rem => a % b,
                    _ => panic!("unexpected operation"),
                };
                Ok(BitVector::from_u64(result.to_bits(), 64).unwrap())
            }
            FloatingPointRequest::Unary {
                op: FpUnOp::Round(_),
                value,
                bits: 64,
                round: RoundMode::Down,
            } => Ok(
                BitVector::from_u64(f64::from_bits(value.low_u64()).floor().to_bits(), 64).unwrap(),
            ),
            FloatingPointRequest::Unary {
                op: FpUnOp::Round(_),
                value,
                bits: 64,
                round: RoundMode::Up,
            } => Ok(
                BitVector::from_u64(f64::from_bits(value.low_u64()).ceil().to_bits(), 64).unwrap(),
            ),
            FloatingPointRequest::FromInteger {
                value,
                to_bits: 64,
                signed: true,
                ..
            } => {
                self.integer_fp_calls += 1;
                let result = value.low_u64() as i64 as f64;
                Ok(BitVector::from_u64(result.to_bits(), 64).unwrap())
            }
            FloatingPointRequest::FromInteger {
                value,
                to_bits: 64,
                signed: false,
                ..
            } => {
                self.integer_fp_calls += 1;
                Ok(BitVector::from_u64((value.low_u64() as f64).to_bits(), 64).unwrap())
            }
            FloatingPointRequest::ToInteger {
                value,
                to_bits: 64,
                signed: true,
                round: RoundMode::Zero,
            } => {
                let number = if value.bits() == 32 {
                    f64::from(f32::from_bits(value.low_u64() as u32))
                } else {
                    f64::from_bits(value.low_u64())
                };
                assert!(number.is_finite());
                assert!(number >= -9223372036854775808.0);
                assert!(number < 9223372036854775808.0);
                Ok(BitVector::from_u64(number as i64 as u64, 64).unwrap())
            }
            FloatingPointRequest::ToInteger {
                value,
                to_bits: 64,
                signed: false,
                round: RoundMode::Zero,
            } => {
                let number = if value.bits() == 32 {
                    f64::from(f32::from_bits(value.low_u64() as u32))
                } else {
                    f64::from_bits(value.low_u64())
                };
                assert!(number.is_finite());
                assert!(number >= 0.0);
                assert!(number < 18446744073709551616.0);
                Ok(BitVector::from_u64(number as u64, 64).unwrap())
            }
            FloatingPointRequest::ToInteger {
                value,
                to_bits: 32,
                signed: true,
                round: RoundMode::Zero,
            } => {
                let number = if value.bits() == 32 {
                    f64::from(f32::from_bits(value.low_u64() as u32))
                } else {
                    f64::from_bits(value.low_u64())
                };
                assert!(number.is_finite());
                assert!(number >= f64::from(i32::MIN));
                assert!(number < 2147483648.0);
                Ok(BitVector::from_u64(number as i32 as u32 as u64, 32).unwrap())
            }
            FloatingPointRequest::ToInteger {
                value,
                to_bits: 32,
                signed: false,
                round: RoundMode::Zero,
            } => {
                let number = if value.bits() == 32 {
                    f64::from(f32::from_bits(value.low_u64() as u32))
                } else {
                    f64::from_bits(value.low_u64())
                };
                assert!(number.is_finite());
                assert!((0.0..4294967296.0).contains(&number));
                Ok(BitVector::from_u64(u64::from(number as u32), 32).unwrap())
            }
            FloatingPointRequest::Compare {
                predicate,
                left,
                right,
                bits: 64,
            } => {
                let a = f64::from_bits(left.low_u64());
                let b = f64::from_bits(right.low_u64());
                let result = match predicate {
                    FpCmp::Oeq => a == b,
                    FpCmp::Olt => a < b,
                    FpCmp::Ole => a <= b,
                    FpCmp::Ogt => a > b,
                    FpCmp::Oge => a >= b,
                    _ => panic!("unexpected comparison"),
                };
                Ok(BitVector::from_u64(u64::from(result), 1).unwrap())
            }
            _ => panic!("unexpected FP request {r:?}"),
        }
    }
}

fn program(v: Version, event: u64) -> Vec<u32> {
    let code = if v == Version::LuaJit21BitOps && (13..=20).contains(&event) && event != 18 {
        [
            Code::LjBand,
            Code::LjBor,
            Code::LjBxor,
            Code::LjBshl,
            Code::LjBshr,
            Code::LjUnm,
            Code::LjBnot,
            Code::LjBsar,
        ][(event - 13) as usize]
    } else {
        arithmetic::code(v, event).unwrap()
    };
    vec![
        arithmetic::vararg(v),
        word(
            v,
            code,
            &[0, 1, 2][..if matches!(event, 18 | 19) { 2 } else { 3 }],
        ),
        arithmetic::ret(v),
    ]
}
fn run_case(source: &[u8], event: u64, a: &[u8], b: &[u8], expected: u128) {
    let v = LuaModule::parse(source).unwrap().header().version;
    let bytes = patched_root(source, |_| program(v, event));
    let m = LuaModule::parse(&bytes).unwrap();
    let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let entry = r.load_root().unwrap();
    let a = r.heap.intern(a).unwrap();
    let b = r.heap.intern(b).unwrap();
    let mut e = RuntimeEnvironment::new(Environment::default(), r);
    assert_eq!(
        e.run(entry, &[FALSE_VALUE, a, b], RunConfig::default())
            .unwrap(),
        vec![expected],
        "{v:?} event {event}"
    );
    assert_eq!(arithmetic::slot(&e.inner.state, 1), a);
    assert_eq!(arithmetic::slot(&e.inner.state, 2), b);
}
#[test]
fn string_coercion_follows_native_arithmetic_and_bit_operator_policies() {
    for source in arithmetic::sources() {
        let v = LuaModule::parse(&source).unwrap().header().version;
        if v == Version::Lua54 {
            continue;
        }
        for (event, a, b, expected) in [
            (6, "12", "3", 15.0),
            (7, "12", "3", 9.0),
            (8, "12", "3", 36.0),
            (9, "-7", "3", 2.0),
            (10, "2", "3", 8.0),
            (11, "12", "3", 4.0),
            (18, "12", "unused", -12.0),
        ] {
            run_case(&source, event, a.as_bytes(), b.as_bytes(), float(expected));
        }
        if v == Version::Lua53 {
            run_case(&source, 12, b"-7", b"3", float(-3.0));
            for (event, a, b, n) in [
                (13, "0xffffffffffffffff", "3", 3),
                (14, "4", "3", 7),
                (15, "7", "3", 4),
                (16, "1", "-1", 0),
                (17, "8", "2", 2),
                (19, "3", "unused", -4),
            ] {
                run_case(&source, event, a.as_bytes(), b.as_bytes(), int(n));
            }
        }
        if v == Version::LuaJit21BitOps {
            for event in [13, 14, 15, 16, 17, 19, 20] {
                let bytes = patched_root(&source, |_| program(v, event));
                let m = LuaModule::parse(&bytes).unwrap();
                let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
                let entry = r.load_root().unwrap();
                let a = r.heap.intern(b"3").unwrap();
                let mut e = RuntimeEnvironment::new(Environment::default(), r);
                e.run(entry, &[FALSE_VALUE, a, float(2.0)], RunConfig::default())
                    .unwrap_err();
                assert_eq!(e.runtime.last_error, Some(RuntimeError::BitwiseError));
                assert_eq!(arithmetic::slot(&e.inner.state, 1), a);
            }
        }
    }
}
#[test]
fn failed_parsing_and_integer_conversion_preserve_original_method_arguments() {
    for source in arithmetic::sources() {
        let v = LuaModule::parse(&source).unwrap().header().version;
        if v == Version::Lua54 {
            continue;
        }
        for event in [6, 13] {
            if event == 13 && v != Version::Lua53 {
                continue;
            }
            let bytes = patched_root(&source, |_| program(v, event));
            let m = LuaModule::parse(&bytes).unwrap();
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let entry = r.load_root().unwrap();
            let a = r
                .heap
                .intern(if event == 13 {
                    b"1.25"
                } else {
                    b"not a number"
                })
                .unwrap();
            let b = r.heap.intern(b"3").unwrap();
            let mut e = RuntimeEnvironment::new(Environment::default(), r);
            let method = e.register_native(|_, args| Ok(args.to_vec())).unwrap();
            metatables::attach(
                &mut e.runtime.heap,
                a,
                if event == 13 { b"__band" } else { b"__add" },
                method,
            );
            assert_eq!(
                e.run(entry, &[FALSE_VALUE, a, b], RunConfig::default())
                    .unwrap(),
                vec![a]
            );
            assert_eq!(arithmetic::slot(&e.inner.state, 1), a);
            assert_eq!(arithmetic::slot(&e.inner.state, 2), b);
        }
    }
}
#[test]
fn parsing_binding_and_nocvts2n_take_effect_before_numeric_dispatch() {
    let bytes = patched_root(NUMBERS[2], |_| program(Version::Lua53, 6));
    let m = LuaModule::parse(&bytes).unwrap();
    let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let entry = r.load_root().unwrap();
    let s = r.heap.intern(b"12").unwrap();
    let mut e = RuntimeEnvironment::new(Environment::default(), r);
    e.string_number = |v, s| {
        assert_eq!(v, Version::Lua53);
        assert_eq!(s, b"12");
        Ok(Some(int(7)))
    };
    assert_eq!(
        e.run(entry, &[FALSE_VALUE, s, int(3)], RunConfig::default())
            .unwrap(),
        vec![float(10.0)]
    );
    assert_eq!(e.inner.integer_fp_calls, 2);
    e.puc_string_to_number = false;
    e.string_number = |_, _| panic!("NOCVTS2N disables parsing");
    let method = e.register_native(|_, args| Ok(args.to_vec())).unwrap();
    metatables::attach(&mut e.runtime.heap, s, b"__add", method);
    assert_eq!(
        e.run(entry, &[FALSE_VALUE, s, int(3)], RunConfig::default())
            .unwrap(),
        vec![s]
    );
    e.puc_string_to_number = true;
    e.string_number = |_, _| Ok(Some(TRUE_VALUE));
    assert!(matches!(
        e.run(entry, &[FALSE_VALUE, s, int(3)], RunConfig::default()),
        Err(EnvironmentError::Failure { .. })
    ));
    assert_eq!(arithmetic::slot(&e.inner.state, 0), FALSE_VALUE);
}
#[test]
fn coerced_power_uses_the_configured_library_and_preserves_failure_prefix() {
    let bytes = patched_root(NUMBERS[2], |_| program(Version::Lua53, 10));
    let m = LuaModule::parse(&bytes).unwrap();
    let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let entry = r.load_root().unwrap();
    let s = r.heap.intern(b"2").unwrap();
    let mut e = RuntimeEnvironment::new(Environment::default(), r);
    e.power = |a, b| {
        assert_eq!(a, 2.0f64.to_bits());
        assert_eq!(b, 3.0f64.to_bits());
        Ok(99.0f64.to_bits())
    };
    assert_eq!(
        e.run(entry, &[FALSE_VALUE, s, int(3)], RunConfig::default())
            .unwrap(),
        vec![float(99.0)]
    );
    e.power = |_, _| Err(EnvironmentError::unsupported("test power", "refused"));
    assert!(matches!(
        e.run(entry, &[FALSE_VALUE, s, int(3)], RunConfig::default()),
        Err(EnvironmentError::Unsupported { .. })
    ));
    assert_eq!(arithmetic::slot(&e.inner.state, 0), FALSE_VALUE);
}

#[test]
fn numeric_strings_without_integer_representation_get_the_specific_fault() {
    let bytes = patched_root(NUMBERS[2], |_| program(Version::Lua53, 13));
    let m = LuaModule::parse(&bytes).unwrap();
    let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let entry = r.load_root().unwrap();
    let a = r.heap.intern(b"1.25").unwrap();
    let b = r.heap.intern(b"3").unwrap();
    let mut e = RuntimeEnvironment::new(Environment::default(), r);
    assert!(matches!(
        e.run(entry, &[FALSE_VALUE, a, b], RunConfig::default()),
        Err(EnvironmentError::ArchitecturalFault { .. })
    ));
    assert_eq!(
        e.runtime.last_error,
        Some(RuntimeError::IntegerRepresentationError)
    );
}
#[test]
fn conversion_visits_left_before_right_and_short_circuits_on_a_non_number() {
    for &source in &NUMBERS[..3] {
        let v = LuaModule::parse(source).unwrap().header().version;
        let bytes = patched_root(source, |_| program(v, 6));
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let a = r.heap.new_table().unwrap();
        let b = r.heap.intern(b"not parsed").unwrap();
        let mut e = RuntimeEnvironment::new(Environment::default(), r);
        e.string_number = |_, _| panic!("right conversion must be skipped");
        let method = e.register_native(|_, _| Ok(vec![TRUE_VALUE])).unwrap();
        metatables::attach(&mut e.runtime.heap, a, b"__add", method);
        assert_eq!(
            e.run(entry, &[FALSE_VALUE, a, b], RunConfig::default())
                .unwrap(),
            vec![TRUE_VALUE]
        );
    }
}

#[test]
fn unary_conversion_count_follows_the_vm_helpers() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    for source in arithmetic::sources() {
        let v = LuaModule::parse(&source).unwrap().header().version;
        if v == Version::Lua54 {
            continue;
        }
        let bytes = patched_root(&source, |_| program(v, 18));
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let a = r.heap.intern(b"12").unwrap();
        let mut e = RuntimeEnvironment::new(Environment::default(), r);
        e.string_number = |_, _| {
            CALLS.fetch_add(1, Ordering::SeqCst);
            Ok(Some(float(12.0)))
        };
        CALLS.store(0, Ordering::SeqCst);
        assert_eq!(
            e.run(entry, &[FALSE_VALUE, a, 0], RunConfig::default())
                .unwrap(),
            vec![float(-12.0)]
        );
        assert_eq!(
            CALLS.load(Ordering::SeqCst),
            if v == Version::Lua53 { 1 } else { 2 },
            "{v:?}"
        );
    }
}
