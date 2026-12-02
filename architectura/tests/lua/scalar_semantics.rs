#[path = "support/encoding.rs"]
mod encoding;
use architectura::lua::scalar::{CompareOp, ScalarOp};
use architectura::lua::{
    flua::{self, Code, Endianness, Version},
    *,
};
use architectura::reference::*;
use architectura_core::*;

#[path = "support/comparison_fp.rs"]
mod comparison_fp_tests;
#[path = "support/loops.rs"]
mod numeric_loop_tests;
#[path = "support/power.rs"]
mod power_tests;
#[path = "support/scalar_replay.rs"]
mod scalar_replay_tests;

#[test]
fn lua54_float_origin_immediates_keep_integer_comparisons_without_fp_requests() {
    for code in [Code::Lti, Code::Lei, Code::Gti, Code::Gei] {
        let f = decode(
            Version::Lua54,
            &[
                word(Version::Lua54, code, &[1, 132, 1, 1]),
                word(Version::Lua54, Code::Jmp, &[0]),
                ret(Version::Lua54),
            ],
        );
        for value in [i64::MIN, 4, 5, 6, i64::MAX] {
            let expected = match code {
                Code::Lti => value < 5,
                Code::Lei => value <= 5,
                Code::Gti => value > 5,
                _ => value >= 5,
            };
            let mut e = Environment::new(&[integer(33), integer(value)]);
            assert_eq!(
                run_compare(&f, &mut e),
                if expected { 0x1004 } else { 0x1008 }
            );
            assert_eq!(e.fp_calls, 0);
            assert!(e.runtime_calls.is_empty());
        }
    }
}

fn word(version: Version, code: Code, fields: &[i64]) -> u32 {
    let mut instruction =
        flua::decode_word(version, u32::from(code.op_code(version).unwrap().opcode), 0);
    for (i, &value) in fields.iter().enumerate() {
        instruction.set_field(i as u32, value);
    }
    instruction.encode().unwrap()
}
fn decode(version: Version, words: &[u32]) -> LuaFunction {
    let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    LuaFunction::decode_at(version, Endianness::Little, 0x1000, &bytes).unwrap()
}
fn ret(version: Version) -> u32 {
    word(
        version,
        if version.is_luajit() {
            Code::LjRet0
        } else {
            Code::Return
        },
        &[0, 1],
    )
}
fn integer(i: i64) -> u128 {
    INTEGER_TAG | u128::from(i as u64)
}
fn float(f: f64) -> u128 {
    FLOAT_TAG | u128::from(f.to_bits())
}

/// FP is explicitly supplied to the reference executor. Small exact operands
/// exercise the emitted FP operations; the implementation never calls host FP
/// arithmetic to execute Lua instructions.
type PowerFunction = fn(u64, u64) -> Result<u64, EnvironmentError>;
#[derive(Clone, Debug, PartialEq, Eq)]
enum ScalarEvent {
    Fp(FloatingPointRequest),
    Store(u64),
}
#[derive(Default)]
struct Environment {
    state: ConcreteEnvironment,
    fp_calls: usize,
    events: Vec<ScalarEvent>,
    reject_fp_at: Option<usize>,
    reject_store_at: Option<u64>,
    integer_fp_calls: usize,
    runtime_predicate: Option<bool>,
    runtime_calls: Vec<Vec<BitVector>>,
    power: Option<PowerFunction>,
    power_calls: Vec<(u64, u64)>,
    coerce_result: Option<u128>,
    coerce_calls: Vec<Vec<BitVector>>,
    method_result: Option<u128>,
    method_calls: Vec<Vec<BitVector>>,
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
        if self.reject_store_at == Some(a.low_u64()) {
            return Err(EnvironmentError::failure(
                "test memory",
                "loop store refused",
            ));
        }
        let previous = self.state.store_memory(a, v, r)?;
        self.events.push(ScalarEvent::Store(a.low_u64()));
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
        if i.descriptor.identity.name.as_str() == "lua.runtime.arithmetic.coerce" {
            self.coerce_calls.push(i.arguments.to_vec());
            return self
                .coerce_result
                .map(|value| vec![BitVector::from_u128(value, 128).unwrap()])
                .ok_or_else(|| {
                    EnvironmentError::unsupported("test arithmetic coercion", "not bound")
                });
        }
        if i.descriptor.identity.name.as_str() == "lua.runtime.arithmetic.method" {
            self.method_calls.push(i.arguments.to_vec());
            return self
                .method_result
                .map(|value| vec![BitVector::from_u128(value, 128).unwrap()])
                .ok_or_else(|| {
                    EnvironmentError::unsupported("test arithmetic method", "not bound")
                });
        }
        if i.descriptor.identity.name.as_str() == "lua.runtime.number.pow" {
            assert_eq!(i.descriptor.identity.revision, 0);
            assert_eq!(i.arguments.len(), 2);
            assert!(i.arguments.iter().all(|v| v.bits() == 64));
            let args = (i.arguments[0].low_u64(), i.arguments[1].low_u64());
            self.power_calls.push(args);
            let backend = self
                .power
                .ok_or_else(|| EnvironmentError::unsupported("power backend", "not installed"))?;
            return backend(args.0, args.1)
                .map(|bits| vec![BitVector::from_u64(bits, 64).unwrap()]);
        }
        if let Some(predicate) = self.runtime_predicate {
            self.runtime_calls.push(i.arguments.to_vec());
            return Ok(vec![BitVector::from_u64(u64::from(predicate), 1).unwrap()]);
        }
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
        self.record_fp(r)?;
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
        self.record_fp(r)?;
        match r {
            FloatingPointRequest::Convert {
                value,
                from_bits: 64,
                to_bits: 32,
                ..
            } => Ok(BitVector::from_u64(
                (f64::from_bits(value.low_u64()) as f32).to_bits() as u64,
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
                    _ => panic!("unexpected binary32 operation"),
                };
                Ok(BitVector::from_u64(u64::from(result.to_bits()), 32).unwrap())
            }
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
            FloatingPointRequest::ToInteger {
                value,
                to_bits: 64,
                signed: true,
                round: RoundMode::Zero,
            } => {
                let number = f64::from_bits(value.low_u64());
                assert!(number.is_finite());
                assert!(number >= -9223372036854775808.0);
                assert!(number < 9223372036854775808.0);
                Ok(BitVector::from_u64(number as i64 as u64, 64).unwrap())
            }
            FloatingPointRequest::ToInteger {
                value,
                to_bits: 32,
                signed: true,
                round: RoundMode::Zero,
            } => {
                let number = f64::from_bits(value.low_u64());
                assert!(number.is_finite());
                assert!(number >= f64::from(i32::MIN));
                assert!(number < 2147483648.0);
                Ok(BitVector::from_u64(number as i32 as u32 as u64, 32).unwrap())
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
                    _ => panic!("unexpected binary32 comparison"),
                };
                Ok(BitVector::from_u64(u64::from(result), 1).unwrap())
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
impl Environment {
    fn record_fp(&mut self, r: &FloatingPointRequest) -> Result<(), EnvironmentError> {
        self.fp_calls += 1;
        self.events.push(ScalarEvent::Fp(r.clone()));
        if self.reject_fp_at == Some(self.fp_calls) {
            return Err(EnvironmentError::unsupported(
                "test FP",
                "loop operation refused",
            ));
        }
        Ok(())
    }
    fn new(values: &[u128]) -> Self {
        let mut e = Self::default();
        e.state
            .set_register(LUA_FRAME, BitVector::from_u64(0x2000, 64).unwrap())
            .unwrap();
        for (i, value) in values.iter().enumerate() {
            e.set(i, *value);
        }
        e
    }
    fn set(&mut self, i: usize, value: u128) {
        self.state
            .initialize_memory_bytes(
                LUA_STATE_SPACE,
                &BitVector::from_u64(0x2000 + i as u64 * 16, 64).unwrap(),
                &value.to_le_bytes(),
            )
            .unwrap();
    }
    fn get(&self, i: usize) -> u128 {
        let mut bytes = [0; 16];
        for (n, b) in bytes.iter_mut().enumerate() {
            *b = self
                .state
                .memory_byte(
                    LUA_STATE_SPACE,
                    &BitVector::from_u64(0x2000 + i as u64 * 16 + n as u64, 64).unwrap(),
                )
                .unwrap();
        }
        u128::from_le_bytes(bytes)
    }
}
fn execute_report(insn: &LuaInsn, e: &mut Environment) -> ReferenceExecution {
    let mut emitter = ReferenceEmitter::new(e, ReferenceEmitterConfig::default());
    let mut state = NoState;
    let mut ctx = LiftCtx {
        emitter: &mut emitter,
        arch: &LUA_MANIFEST,
        mode: mode_for_version(insn.instruction().version()),
        profile: ModeProfile::flat(64),
        insn_va: insn.address(),
        next_va: insn.next_address(),
        image: None,
        binary_mode: BinaryMode::Image,
        arch_state: &mut state,
    };
    let result = lift(&mut ctx, insn);
    emitter.finish_vm(result)
}
fn execute(
    insn: &LuaInsn,
    e: &mut Environment,
) -> Result<ConcreteControl, ReferenceCompletionError> {
    match execute_report(insn, e).completion {
        Ok(ReferenceCompletion::Control(c)) => Ok(*c),
        other => panic!("unexpected completion: {other:?}"),
    }
}
fn destination(c: &ConcreteControl, next: u64) -> u64 {
    let edges = c.edges().unwrap();
    for successor in edges.successors() {
        let taken = match successor.guard() {
            ControlGuard::Always => true, ControlGuard::When(v) => !v.is_zero(), ControlGuard::Unless(v) => v.is_zero(),
            ControlGuard::SelectorEquals { selector, value } => selector.low_u64() == value.limbs()[0],
            ControlGuard::SelectorDefault { selector } => !edges.successors().iter().any(|s| matches!(s.guard(), ControlGuard::SelectorEquals { value, .. } if value.limbs()[0] == selector.low_u64())),
            other => panic!("unexpected guard {other:?}"),
        };
        if taken {
            return match successor.destination() {
                ControlDestination::Target(ControlTarget::Direct(a)) => *a,
                ControlDestination::Target(ControlTarget::NextInstruction) => next,
                other => panic!("{other:?}"),
            };
        }
    }
    panic!("no successor");
}
fn operation(version: Version, code: Code) -> LuaFunction {
    let mut words = vec![word(
        version,
        code,
        &[0, 1, 2, 0][..if version.is_luajit() {
            if matches!(code, Code::LjBnot | Code::LjUnm) {
                2
            } else {
                3
            }
        } else if version == Version::Lua54 {
            4
        } else {
            3
        }],
    )];
    if version == Version::Lua54 && !matches!(code, Code::Unm | Code::Bnot) {
        words.push(encoding::companion(code, 1, 2));
    }
    words.push(ret(version));
    decode(version, &words)
}
fn run_operation(f: &LuaFunction, e: &mut Environment) {
    let first = usize::from(f.instructions()[0].opcode() == Code::Varargprep);
    let guard = &f.instructions()[first];
    assert_eq!(guard.route(), LuaRoute::NumericGuard);
    let control = execute(guard, e).unwrap();
    let mut at = destination(&control, guard.next_address());
    for _ in 0..8 {
        if at == guard.next_address() {
            return;
        }
        let fast = f.instruction_at(at).unwrap();
        assert!(fast.is_synthetic());
        assert_ne!(fast.route(), LuaRoute::RuntimeContinue);
        let control = execute(fast, e).unwrap();
        at = destination(&control, fast.next_address());
    }
    panic!("scalar path did not reach its original continuation");
}

#[test]
fn integer_arithmetic_wraps_and_floor_operations_follow_lua() {
    for version in [Version::Lua53, Version::Lua54] {
        for (code, a, b, expected) in [
            (Code::Add, i64::MAX, 1, i64::MIN),
            (Code::Sub, i64::MIN, 1, i64::MAX),
            (Code::Mul, i64::MAX, 2, -2),
            (Code::Idiv, -7, 3, -3),
            (Code::Idiv, 7, -3, -3),
            (Code::Idiv, -7, -3, 2),
            (Code::Idiv, i64::MIN, -1, i64::MIN),
            (Code::Mod, -7, 3, 2),
            (Code::Mod, 7, -3, -2),
            (Code::Mod, -7, -3, -1),
            (Code::Mod, i64::MIN, -1, 0),
            (Code::Band, 0x35, 0x0f, 5),
            (Code::Bor, 0x30, 0x0f, 0x3f),
            (Code::Bxor, 0x35, 0x0f, 0x3a),
        ] {
            let f = operation(version, code);
            let mut e = Environment::new(&[integer(99), integer(a), integer(b)]);
            run_operation(&f, &mut e);
            assert_eq!(e.get(0), integer(expected), "{version:?} {code:?} {a} {b}");
            assert_eq!(e.fp_calls, 0);
        }
    }
}

#[test]
fn unary_integer_and_float_paths_preserve_extreme_bit_patterns() {
    for version in [Version::Lua53, Version::Lua54] {
        for (code, value, expected) in [
            (Code::Unm, integer(i64::MIN), integer(i64::MIN)),
            (Code::Bnot, integer(0), integer(-1)),
            (Code::Unm, float(0.0), float(-0.0)),
            (
                Code::Unm,
                FLOAT_TAG | 0x7ff0_0000_0000_0001,
                FLOAT_TAG | 0xfff0_0000_0000_0001,
            ),
        ] {
            let f = operation(version, code);
            let mut e = Environment::new(&[0, value]);
            run_operation(&f, &mut e);
            assert_eq!(e.get(0), expected);
            assert_eq!(e.fp_calls, 0);
        }
    }
}

#[test]
fn lua54_immediate_arithmetic_retains_signed_bias_and_operand_order() {
    let version = Version::Lua54;
    for (code, source, immediate, result) in [
        (Code::Addi, 5, -2, 3),
        (Code::Shri, 8, -2, 32),
        (Code::Shli, 2, 4, 16),
        (Code::Shli, -2, 8, 2),
    ] {
        let f = decode(
            version,
            &[
                word(version, code, &[0, 1, immediate + 127, 0]),
                encoding::companion(code, 1, immediate + 127),
                ret(version),
            ],
        );
        let mut e = Environment::new(&[0, integer(source)]);
        run_operation(&f, &mut e);
        assert_eq!(e.get(0), integer(result));
    }
}

#[test]
fn division_by_zero_exits_before_committing_the_destination() {
    let f = operation(Version::Lua54, Code::Idiv);
    let mut e = Environment::new(&[integer(33), integer(7), integer(0)]);
    let c = execute(&f.instructions()[0], &mut e).unwrap();
    let fast = f.instruction_at(destination(&c, 0)).unwrap();
    let mut emitter = ReferenceEmitter::new(&mut e, ReferenceEmitterConfig::default());
    let mut state = NoState;
    let mut ctx = LiftCtx {
        emitter: &mut emitter,
        arch: &LUA_MANIFEST,
        mode: LUA54,
        profile: ModeProfile::flat(64),
        insn_va: fast.address(),
        next_va: fast.next_address(),
        image: None,
        binary_mode: BinaryMode::Image,
        arch_state: &mut state,
    };
    let result = lift(&mut ctx, fast);
    assert!(matches!(
        emitter.finish_vm(result).completion,
        Ok(ReferenceCompletion::ArchitecturalExit(_))
    ));
    assert_eq!(e.get(0), integer(33));
}

#[test]
fn constant_inventory_handles_big_endian_and_embedded_nul_strings() {
    for big in [false, true] {
        let mut bytes = vec![27, b'L', b'u', b'a', 0x51, 0, u8::from(!big), 4, 8, 4, 8, 0];
        let put = |out: &mut Vec<u8>, value: u64, n: usize| {
            let encoded = if big {
                value.to_be_bytes()
            } else {
                value.to_le_bytes()
            };
            out.extend_from_slice(if big {
                &encoded[8 - n..]
            } else {
                &encoded[..n]
            });
        };
        put(&mut bytes, 0, 8);
        put(&mut bytes, 0, 4);
        put(&mut bytes, 0, 4);
        bytes.extend([0, 0, 0, 2]);
        put(&mut bytes, 2, 4);
        put(
            &mut bytes,
            u64::from(word(Version::Lua51, Code::Loadk, &[0, 2])),
            4,
        );
        put(&mut bytes, u64::from(ret(Version::Lua51)), 4);
        put(&mut bytes, 4, 4);
        bytes.extend([0, 1, 0, 3]);
        put(&mut bytes, 1.25f64.to_bits(), 8);
        bytes.push(4);
        put(&mut bytes, 4, 8);
        bytes.extend(b"a\0b\0");
        for _ in 0..4 {
            put(&mut bytes, 0, 4);
        }
        let m = LuaModule::parse(&bytes).unwrap();
        let p = m.constants(m.root_index()).unwrap();
        assert_eq!(
            p.values,
            vec![
                LuaConstant::Nil,
                LuaConstant::Boolean(false),
                LuaConstant::Number {
                    bits: 1.25f64.to_bits(),
                    width: 64
                },
                LuaConstant::String(b"a\0b")
            ]
        );
        let f = m.decode_function(m.root_index()).unwrap();
        let mut e = Environment::new(&[0]);
        execute(&f.instructions()[0], &mut e).unwrap();
        assert_eq!(e.get(0), float(1.25));
    }
}
#[test]
fn shifts_reverse_negative_counts_and_zero_oversized_counts() {
    for version in [Version::Lua53, Version::Lua54] {
        for (code, value, count, result) in [
            (Code::Shl, 8, -2, 2),
            (Code::Shr, 8, -2, 32),
            (Code::Shr, -1, 1, i64::MAX),
            (Code::Shl, 1, 64, 0),
            (Code::Shr, -1, -64, 0),
            (Code::Shl, 1, i64::MIN, 0),
        ] {
            let f = operation(version, code);
            let mut e = Environment::new(&[0, integer(value), integer(count)]);
            run_operation(&f, &mut e);
            assert_eq!(e.get(0), integer(result));
        }
    }
}
#[test]
fn floating_arithmetic_uses_typed_fp_operations_in_every_dialect() {
    for &version in Version::ALL {
        for (code, expected) in [
            (Code::Add, 9.5),
            (Code::Sub, 6.5),
            (Code::Mul, 12.0),
            (Code::Div, 8.0 / 1.5),
        ] {
            let code = if version.is_luajit() {
                match code {
                    Code::Add => Code::LjAddvv,
                    Code::Sub => Code::LjSubvv,
                    Code::Mul => Code::LjMulvv,
                    _ => Code::LjDivvv,
                }
            } else {
                code
            };
            let f = operation(version, code);
            let mut e = Environment::new(&[0, float(8.0), float(1.5)]);
            run_operation(&f, &mut e);
            assert_eq!(e.get(0), float(expected));
            assert_eq!(e.fp_calls, 1);
        }
    }
}
#[test]
fn unknown_arithmetic_values_preserve_the_original_runtime_contract() {
    let f = operation(Version::Lua54, Code::Add);
    for (a, b) in [(12u128 << 64, integer(1)), (integer(1), 12u128 << 64)] {
        let mut e = Environment::new(&[integer(33), a, b]);
        let c = execute(&f.instructions()[0], &mut e).unwrap();
        let guard = f.instruction_at(destination(&c, 0)).unwrap();
        assert_eq!(guard.route(), LuaRoute::ArithmeticMethodGuard);
        let c = execute(guard, &mut e).unwrap();
        let fallback = f.instruction_at(destination(&c, 0)).unwrap();
        assert_eq!(fallback.route(), LuaRoute::RuntimeContinue);
        assert_eq!(fallback.origin_address(), 0x1000);
        assert_eq!(
            fallback.operands()[3],
            OperandView::Immediate(DecodedImmediate::try_from_u64(0x1000, 64).unwrap())
        );
        assert_eq!(e.get(0), integer(33));
    }
}

#[test]
fn length_dispatch_keeps_unknown_value_runtime_context_and_delays_destination_writes() {
    for &v in Version::ALL {
        let encoded = word(
            v,
            if v.is_luajit() {
                Code::LjLen
            } else {
                Code::Len
            },
            &[0, 1],
        );
        let f = decode(v, &[encoded, ret(v)]);
        for tag in [0u128, 1, 2, 3, 4, 5, 6, 7, 12, 255] {
            let mut e = Environment::new(&[integer(77), tag << 64 | 123]);
            let control = execute(&f.instructions()[0], &mut e).unwrap();
            let selected = f.instruction_at(destination(&control, 0)).unwrap();
            assert_eq!(selected.origin_address(), 0x1000);
            if tag <= 7 {
                assert_eq!(selected.route().as_str(), "OBJECT_LENGTH");
            } else {
                assert_eq!(selected.route(), LuaRoute::RuntimeContinue);
                let imm =
                    |v| OperandView::Immediate(DecodedImmediate::try_from_u64(v, 64).unwrap());
                assert_eq!(
                    selected.operands(),
                    &[
                        OperandView::Register(LUA_FRAME),
                        imm(u64::from(mode_for_version(v).0)),
                        imm(0),
                        imm(0x1000),
                        imm(u64::from(encoded)),
                        imm(0),
                        imm(0x1004)
                    ]
                );
            }
            assert_eq!(e.get(0), integer(77));
            assert!(e.runtime_calls.is_empty());
        }
    }
}

#[test]
fn narrow_or_integral_number_chunks_use_the_typed_length_route() {
    for (width, integral) in [(4, 0), (4, 1), (8, 1)] {
        let mut bytes = vec![27, b'L', b'u', b'a', 0x51, 0, 1, 4, 8, 4, width, integral];
        bytes.extend([0u8; 16]);
        bytes.extend([0, 0, 0, 3]);
        bytes.extend(2u32.to_le_bytes());
        bytes.extend(word(Version::Lua51, Code::Len, &[0, 1]).to_le_bytes());
        bytes.extend(ret(Version::Lua51).to_le_bytes());
        bytes.extend([0u8; 20]);
        let m = LuaModule::parse(&bytes).unwrap();
        let f = m.decode_function(m.root_index()).unwrap();
        assert_eq!(
            f.instructions()[0].route(),
            LuaRoute::Object(architectura::lua::object::ObjectRoute::LengthGuard)
        );
        assert!(
            f.instructions()
                .iter()
                .any(|i| i.route()
                    == LuaRoute::Object(architectura::lua::object::ObjectRoute::Length))
        );
    }
}

#[test]
fn narrow_or_integral_number_chunks_use_the_typed_concat_route() {
    for (width, integral) in [(4, 0), (4, 1), (8, 1)] {
        let mut bytes = vec![27, b'L', b'u', b'a', 0x51, 0, 1, 4, 8, 4, width, integral];
        bytes.extend([0u8; 16]);
        bytes.extend([0, 0, 0, 3]);
        bytes.extend(2u32.to_le_bytes());
        bytes.extend(word(Version::Lua51, Code::Concat, &[0, 1, 2]).to_le_bytes());
        bytes.extend(ret(Version::Lua51).to_le_bytes());
        bytes.extend([0u8; 20]);
        let m = LuaModule::parse(&bytes).unwrap();
        let f = m.decode_function(m.root_index()).unwrap();
        assert_eq!(
            f.instructions()[0].route(),
            LuaRoute::Object(architectura::lua::object::ObjectRoute::Concat)
        );
    }
}

fn binary32_function(version: Version, words: &[u32]) -> LuaFunction {
    binary32_function_with_constants(version, words, &[])
}

fn binary32_function_with_constants(
    version: Version,
    words: &[u32],
    constants: &[f32],
) -> LuaFunction {
    binary32_function_with_frame(version, words, constants, 3)
}

fn binary32_function_with_frame(
    version: Version,
    words: &[u32],
    constants: &[f32],
    frame: u8,
) -> LuaFunction {
    assert!(matches!(version, Version::Lua51 | Version::Lua52));
    let mut bytes = vec![
        27,
        b'L',
        b'u',
        b'a',
        if version == Version::Lua51 {
            0x51
        } else {
            0x52
        },
        0,
        1,
        4,
        8,
        4,
        4,
        0,
    ];
    if version == Version::Lua52 {
        bytes.extend(b"\x19\x93\r\n\x1a\n");
    } else {
        bytes.extend([0u8; 8]); // absent source name
    }
    bytes.extend([0u8; 8]); // line range
    if version == Version::Lua51 {
        bytes.push(0); // upvalue count
    }
    bytes.extend([0, 0, frame]); // parameters, vararg, frame
    bytes.extend((words.len() as u32).to_le_bytes());
    for &word in words {
        bytes.extend(word.to_le_bytes());
    }
    bytes.extend((constants.len() as u32).to_le_bytes());
    for &value in constants {
        bytes.push(3); // numeric constant
        bytes.extend(value.to_bits().to_le_bytes());
    }
    bytes.extend(0u32.to_le_bytes()); // children
    if version == Version::Lua52 {
        bytes.extend([0u8; 12]); // captures and absent source name
    }
    bytes.extend([0u8; 12]); // stripped debug arrays
    let module = LuaModule::parse(&bytes).unwrap();
    module.decode_function(module.root_index()).unwrap()
}

fn binary32_operation(version: Version, code: Code) -> LuaFunction {
    let fields = if code == Code::Unm {
        &[0, 1][..]
    } else {
        &[0, 1, 2][..]
    };
    binary32_function(version, &[word(version, code, fields), ret(version)])
}

fn binary32_comparison(version: Version, code: Code, expected: bool) -> LuaFunction {
    binary32_function(
        version,
        &[
            word(version, code, &[i64::from(expected), 1, 2]),
            word(version, Code::Jmp, &[0, 0]),
            ret(version),
        ],
    )
}

fn integral_number_function(
    version: Version,
    width: u8,
    words: &[u32],
    constants: &[i64],
) -> LuaFunction {
    integral_number_function_with_frame(version, width, words, constants, 3)
}

fn integral_number_function_with_frame(
    version: Version,
    width: u8,
    words: &[u32],
    constants: &[i64],
    frame: u8,
) -> LuaFunction {
    assert!(matches!(version, Version::Lua51 | Version::Lua52));
    assert!(matches!(width, 4 | 8));
    let mut bytes = vec![
        27,
        b'L',
        b'u',
        b'a',
        if version == Version::Lua51 {
            0x51
        } else {
            0x52
        },
        0,
        1,
        4,
        8,
        4,
        width,
        1,
    ];
    if version == Version::Lua52 {
        bytes.extend(b"\x19\x93\r\n\x1a\n");
    } else {
        bytes.extend([0u8; 8]); // absent source name
    }
    bytes.extend([0u8; 8]); // line range
    if version == Version::Lua51 {
        bytes.push(0); // upvalue count
    }
    bytes.extend([0, 0, frame]); // parameters, vararg, frame
    bytes.extend((words.len() as u32).to_le_bytes());
    for &word in words {
        bytes.extend(word.to_le_bytes());
    }
    bytes.extend((constants.len() as u32).to_le_bytes());
    for &value in constants {
        bytes.push(3); // numeric constant in an integral-number chunk
        bytes.extend(&value.to_le_bytes()[..usize::from(width)]);
    }
    bytes.extend(0u32.to_le_bytes()); // children
    if version == Version::Lua52 {
        bytes.extend([0u8; 12]); // captures and absent source name
    }
    bytes.extend([0u8; 12]); // stripped debug arrays
    let module = LuaModule::parse(&bytes).unwrap();
    module.decode_function(module.root_index()).unwrap()
}

fn integral_number_comparison(
    version: Version,
    width: u8,
    code: Code,
    expected: bool,
    right: i64,
    constant: bool,
) -> LuaFunction {
    let constants = [right];
    integral_number_function(
        version,
        width,
        &[
            word(
                version,
                code,
                &[i64::from(expected), 1, if constant { 256 } else { 2 }],
            ),
            word(version, Code::Jmp, &[0, 0]),
            ret(version),
        ],
        if constant { &constants } else { &[] },
    )
}

fn integral_number(number: i64) -> u128 {
    INTEGER_TAG | u128::from(number as u64)
}

#[test]
fn puc_integral_number_core_arithmetic_uses_chunk_width_and_number_tag() {
    use scalar_replay_tests::{run as run_path, ExecutionPath};
    for version in [Version::Lua51, Version::Lua52] {
        for width in [4, 8] {
            let maximum = if width == 4 {
                i64::from(i32::MAX)
            } else {
                i64::MAX
            };
            let minimum = if width == 4 {
                i64::from(i32::MIN)
            } else {
                i64::MIN
            };
            for (code, left, right, expected) in [
                (Code::Add, maximum, 1, minimum),
                (Code::Sub, minimum, 1, maximum),
                (Code::Mul, maximum, 2, -2),
                (Code::Unm, minimum, 0, minimum),
                (Code::Add, -7, 3, -4),
            ] {
                for constant in [false, true] {
                    if code == Code::Unm && constant {
                        continue;
                    }
                    let constants = [right];
                    let function = integral_number_function(
                        version,
                        width,
                        &[
                            word(version, code, &[0, 1, if constant { 256 } else { 2 }]),
                            ret(version),
                        ],
                        if constant { &constants } else { &[] },
                    );
                    let mut environment = Environment::new(&[
                        integral_number(99),
                        integral_number(left),
                        integral_number(right),
                    ]);
                    run_operation(&function, &mut environment);
                    assert_eq!(
                        environment.get(0),
                        integral_number(expected),
                        "{version:?} width={width} {code:?} constant={constant}"
                    );
                    assert_eq!(environment.fp_calls, 0);
                    assert!(environment.runtime_calls.is_empty());
                }
            }
            let function = integral_number_function(
                version,
                width,
                &[word(version, Code::Loadk, &[0, 0]), ret(version)],
                &[minimum],
            );
            let mut environment = Environment::new(&[integral_number(99)]);
            execute(&function.instructions()[0], &mut environment).unwrap();
            assert_eq!(environment.get(0), integral_number(minimum));

            let function = integral_number_function(
                version,
                width,
                &[word(version, Code::Sub, &[0, 1, 2]), ret(version)],
                &[],
            );
            for path in [
                ExecutionPath::Direct,
                ExecutionPath::Rtl,
                ExecutionPath::Optimized,
            ] {
                let mut environment = Environment::new(&[
                    integral_number(99),
                    integral_number(minimum),
                    integral_number(1),
                ]);
                run_path(&function, &mut environment, path).unwrap();
                assert_eq!(
                    environment.get(0),
                    integral_number(maximum),
                    "{version:?} width={width} {path:?}"
                );
                assert!(environment.runtime_calls.is_empty());
            }
        }
    }
}

#[test]
fn puc_integral_number_target_operations_replay_without_speculative_writes() {
    use scalar_replay_tests::{run as run_path, ExecutionPath};

    for version in [Version::Lua51, Version::Lua52] {
        for width in [4, 8] {
            for code in [Code::Div, Code::Mod, Code::Pow] {
                let function = integral_number_function(
                    version,
                    width,
                    &[word(version, code, &[0, 1, 2]), ret(version)],
                    &[],
                );
                for path in [
                    ExecutionPath::Direct,
                    ExecutionPath::Rtl,
                    ExecutionPath::Optimized,
                ] {
                    let mut environment = Environment::new(&[integer(99), integer(4), integer(2)]);
                    environment.coerce_result = Some(integer(2));
                    run_path(&function, &mut environment, path).unwrap();
                    assert_eq!(
                        environment.get(0),
                        integer(2),
                        "{version:?} width={width} {code:?} {path:?}"
                    );
                    assert_eq!(environment.coerce_calls.len(), 1);
                    assert!(environment.method_calls.is_empty());

                    let mut refused = Environment::new(&[integer(99), integer(4), integer(2)]);
                    assert!(run_path(&function, &mut refused, path).is_err());
                    assert_eq!(refused.get(0), integer(99));
                    assert_eq!(refused.coerce_calls.len(), 1);
                }
            }
        }
    }
}

#[test]
fn puc_integral_number_comparisons_preserve_signed_width_and_branch_polarity() {
    for version in [Version::Lua51, Version::Lua52] {
        for width in [4, 8] {
            let min = if width == 4 {
                i64::from(i32::MIN)
            } else {
                i64::MIN
            };
            let max = if width == 4 {
                i64::from(i32::MAX)
            } else {
                i64::MAX
            };
            for (code, left, right, result, route) in [
                (Code::Eq, min, min, true, CompareOp::Eq),
                (Code::Eq, max, min, false, CompareOp::Eq),
                (Code::Lt, min, max, true, CompareOp::Lt),
                (Code::Lt, -1, min, false, CompareOp::Lt),
                (Code::Le, max, max, true, CompareOp::Le),
                (Code::Le, max, min, false, CompareOp::Le),
            ] {
                for expected in [false, true] {
                    for constant in [false, true] {
                        let function = integral_number_comparison(
                            version, width, code, expected, right, constant,
                        );
                        assert!(function
                            .instructions()
                            .iter()
                            .any(|i| i.route() == LuaRoute::CompareInteger(route)));
                        assert!(!function.instructions().iter().any(|i| matches!(
                            i.route(),
                            LuaRoute::CompareFloat(_) | LuaRoute::CompareMixed(_)
                        )));
                        let mut env = Environment::new(&[
                            integral_number(99),
                            integral_number(left),
                            integral_number(right),
                        ]);
                        let base = function.original_instructions().next().unwrap().address();
                        assert_eq!(
                            run_compare(&function, &mut env),
                            base + if result == expected { 4 } else { 8 },
                            "{version:?} {width} {code:?} {left} {right} {constant}"
                        );
                        assert_eq!(env.get(0), integral_number(99));
                        assert_eq!(env.fp_calls, 0);
                        assert!(env.runtime_calls.is_empty());
                    }
                }
            }
        }
    }
}

#[test]
fn puc_integral_number_comparisons_replay_and_keep_unknown_values_on_runtime_path() {
    use scalar_replay_tests::{run as run_path, ExecutionPath};

    for version in [Version::Lua51, Version::Lua52] {
        for width in [4, 8] {
            let min = if width == 4 {
                i64::from(i32::MIN)
            } else {
                i64::MIN
            };
            let function = integral_number_comparison(version, width, Code::Lt, true, -1, true);
            for path in [
                ExecutionPath::Direct,
                ExecutionPath::Rtl,
                ExecutionPath::Optimized,
            ] {
                let mut env = Environment::new(&[
                    integral_number(99),
                    integral_number(min),
                    integral_number(-1),
                ]);
                let base = function.original_instructions().next().unwrap().address();
                assert_eq!(run_path(&function, &mut env, path).unwrap(), base + 4);
                assert_eq!(env.fp_calls, 0);
                assert!(env.runtime_calls.is_empty());
            }

            let function = integral_number_comparison(version, width, Code::Lt, true, 0, false);
            let mut env =
                Environment::new(&[integral_number(99), 12u128 << 64, integral_number(0)]);
            env.runtime_predicate = Some(true);
            let control = execute(&function.instructions()[0], &mut env).unwrap();
            let fallback = function.instruction_at(destination(&control, 0)).unwrap();
            assert_eq!(fallback.route(), LuaRoute::ObjectCompareGuard);
            let control = execute(fallback, &mut env).unwrap();
            let fallback = function.instruction_at(destination(&control, 0)).unwrap();
            assert_eq!(fallback.route(), LuaRoute::RuntimeBranchContinue);
            let control = execute(fallback, &mut env).unwrap();
            let base = function.original_instructions().next().unwrap().address();
            assert_eq!(destination(&control, fallback.next_address()), base + 8);
            assert_eq!(env.runtime_calls.len(), 1);
            assert_eq!(env.get(0), integral_number(99));
        }
    }
}

fn modern_narrow_integer_function(
    version: Version,
    words: &[u32],
    constant: Option<i32>,
) -> LuaFunction {
    modern_narrow_integer_function_with_frame(version, words, constant, 3)
}

fn modern_narrow_integer_function_with_frame(
    version: Version,
    words: &[u32],
    constant: Option<i32>,
    frame: u8,
) -> LuaFunction {
    let bytes = modern_narrow_integer_chunk_with_frame(version, words, constant, frame, 0, 0);
    let module = LuaModule::parse(&bytes).unwrap();
    module.decode_function(module.root_index()).unwrap()
}

fn modern_narrow_integer_chunk_with_frame(
    version: Version,
    words: &[u32],
    constant: Option<i32>,
    frame: u8,
    parameters: u8,
    vararg: u8,
) -> Vec<u8> {
    assert!(matches!(version, Version::Lua53 | Version::Lua54));
    fn count(bytes: &mut Vec<u8>, version: Version, value: u32) {
        if version == Version::Lua54 {
            assert!(value < 128);
            bytes.push(value as u8 | 0x80);
        } else {
            bytes.extend(value.to_le_bytes());
        }
    }
    let mut bytes = vec![
        27,
        b'L',
        b'u',
        b'a',
        if version == Version::Lua53 {
            0x53
        } else {
            0x54
        },
        0,
    ];
    bytes.extend(b"\x19\x93\r\n\x1a\n");
    if version == Version::Lua53 {
        bytes.extend([4, 8]); // C int and size_t widths
    }
    bytes.extend([4, 4, 8]); // instruction, lua_Integer, lua_Number widths
    bytes.extend(0x5678u32.to_le_bytes());
    bytes.extend(370.5f64.to_bits().to_le_bytes());
    bytes.push(0); // main upvalues
    bytes.push(if version == Version::Lua54 { 0x80 } else { 0 }); // absent source
    count(&mut bytes, version, 0); // line range
    count(&mut bytes, version, 0);
    bytes.extend([parameters, vararg, frame]);
    count(&mut bytes, version, words.len() as u32);
    for &word in words {
        bytes.extend(word.to_le_bytes());
    }
    count(&mut bytes, version, u32::from(constant.is_some()));
    if let Some(value) = constant {
        bytes.push(if version == Version::Lua53 { 19 } else { 3 });
        bytes.extend(value.to_le_bytes());
    }
    count(&mut bytes, version, 0); // captures
    count(&mut bytes, version, 0); // children
    count(&mut bytes, version, 0); // line info
    if version == Version::Lua54 {
        count(&mut bytes, version, 0); // absolute line info
    }
    count(&mut bytes, version, 0); // locals
    count(&mut bytes, version, 0); // capture names
    bytes
}

fn modern_narrow_integer_comparison(
    version: Version,
    code: Code,
    expected: bool,
    constant: Option<i32>,
) -> LuaFunction {
    let fields = if code == Code::Eqk {
        vec![1, 0, 0, i64::from(expected)]
    } else if version == Version::Lua54 {
        vec![1, 2, 0, i64::from(expected)]
    } else {
        vec![
            i64::from(expected),
            1,
            if constant.is_some() { 256 } else { 2 },
        ]
    };
    modern_narrow_integer_function(
        version,
        &[
            word(version, code, &fields),
            if version == Version::Lua54 {
                word(version, Code::Jmp, &[0])
            } else {
                word(version, Code::Jmp, &[0, 0])
            },
            ret(version),
        ],
        constant,
    )
}

fn modern_narrow_integer_operation(
    version: Version,
    code: Code,
    constant: Option<i32>,
) -> LuaFunction {
    let unary = matches!(code, Code::Unm | Code::Bnot);
    let fields = if version == Version::Lua54 {
        [0, 1, if constant.is_some() { 0 } else { 2 }, 0]
    } else {
        [0, 1, if constant.is_some() { 256 } else { 2 }, 0]
    };
    let mut words = vec![word(
        version,
        code,
        &fields[..if unary {
            2
        } else if version == Version::Lua54 {
            4
        } else {
            3
        }],
    )];
    if version == Version::Lua54 && !unary {
        words.push(encoding::companion(
            code,
            1,
            if constant.is_some() { 0 } else { 2 },
        ));
    }
    words.push(ret(version));
    modern_narrow_integer_function(version, &words, constant)
}

#[test]
fn modern_narrow_integer_arithmetic_wraps_divides_shifts_and_preserves_width() {
    for version in [Version::Lua53, Version::Lua54] {
        for (code, left, right, result) in [
            (Code::Add, i32::MAX, 1, i32::MIN),
            (Code::Sub, i32::MIN, 1, i32::MAX),
            (Code::Mul, i32::MAX, 2, -2),
            (Code::Idiv, i32::MIN, -1, i32::MIN),
            (Code::Idiv, -7, 3, -3),
            (Code::Idiv, -7, -3, 2),
            (Code::Mod, -7, 3, 2),
            (Code::Mod, 7, -3, -2),
            (Code::Mod, i32::MIN, -1, 0),
            (Code::Band, -1, 0xff, 0xff),
            (Code::Bor, i32::MIN, i32::MAX, -1),
            (Code::Bxor, -1, i32::MIN, i32::MAX),
            (Code::Shl, 1, 31, i32::MIN),
            (Code::Shl, -1, 1, -2),
            (Code::Shl, -1, -1, i32::MAX),
            (Code::Shl, 1, 32, 0),
            (Code::Shl, -1, i32::MIN, 0),
            (Code::Shr, -1, 1, i32::MAX),
            (Code::Shr, 1, -1, 2),
            (Code::Shr, -1, 32, 0),
            (Code::Shr, -1, i32::MIN, 0),
            (Code::Unm, i32::MIN, 0, i32::MIN),
            (Code::Bnot, 0, 0, -1),
            (Code::Bnot, -1, 0, 0),
        ] {
            let function = modern_narrow_integer_operation(version, code, None);
            let mut env = Environment::new(&[
                integer(99),
                integer(i64::from(left)),
                integer(i64::from(right)),
            ]);
            assert!(function
                .instructions()
                .iter()
                .any(|i| matches!(i.route(), LuaRoute::Integer32(_))));
            run_operation(&function, &mut env);
            assert_eq!(
                env.get(0),
                integer(i64::from(result)),
                "{version:?} {code:?}"
            );
            assert_eq!(env.fp_calls, 0);
            assert!(env.runtime_calls.is_empty());
        }
    }
}

#[test]
fn modern_narrow_integer_arithmetic_uses_signed_constants_and_binary64_mixed_paths() {
    for version in [Version::Lua53, Version::Lua54] {
        let code = if version == Version::Lua53 {
            Code::Add
        } else {
            Code::Addk
        };
        let function = modern_narrow_integer_operation(version, code, Some(i32::MIN));
        let mut env = Environment::new(&[integer(99), integer(1), 0]);
        run_operation(&function, &mut env);
        assert_eq!(env.get(0), integer(i64::from(i32::MIN) + 1));
        assert_eq!(env.fp_calls, 0);

        for (code, left, right, result) in [
            (
                Code::Add,
                integer(i64::from(i32::MAX)),
                float(0.5),
                float(2_147_483_647.5),
            ),
            (Code::Div, integer(7), integer(2), float(3.5)),
            (Code::Div, float(3.0), float(2.0), float(1.5)),
            (Code::Unm, float(-0.0), float(-0.0), float(0.0)),
        ] {
            let function = modern_narrow_integer_operation(version, code, None);
            let mut env = Environment::new(&[integer(99), left, right]);
            run_operation(&function, &mut env);
            assert_eq!(env.get(0), result, "{version:?} {code:?}");
            assert!(env.runtime_calls.is_empty());
        }
    }
}

#[test]
fn modern_narrow_integer_arithmetic_replays_and_divide_by_zero_keeps_destination() {
    use scalar_replay_tests::{run as run_path, ExecutionPath};

    for version in [Version::Lua53, Version::Lua54] {
        for (code, left, right, result) in [
            (
                Code::Add,
                integer(i64::from(i32::MAX)),
                integer(1),
                integer(i64::from(i32::MIN)),
            ),
            (
                Code::Shr,
                integer(-1),
                integer(1),
                integer(i64::from(i32::MAX)),
            ),
            (
                Code::Add,
                integer(i64::from(i32::MAX)),
                float(0.5),
                float(2_147_483_647.5),
            ),
        ] {
            let function = modern_narrow_integer_operation(version, code, None);
            for path in [
                ExecutionPath::Direct,
                ExecutionPath::Rtl,
                ExecutionPath::Optimized,
            ] {
                let mut env = Environment::new(&[integer(99), left, right]);
                run_path(&function, &mut env, path).unwrap();
                assert_eq!(env.get(0), result, "{version:?} {code:?} {path:?}");
            }
        }

        let function = modern_narrow_integer_operation(version, Code::Idiv, None);
        let mut env = Environment::new(&[integer(99), integer(1), integer(0)]);
        let guard = &function.instructions()[0];
        let control = execute(guard, &mut env).unwrap();
        let operation = function
            .instruction_at(destination(&control, guard.next_address()))
            .unwrap();
        assert_eq!(operation.route(), LuaRoute::Integer32(ScalarOp::FloorDiv));
        assert!(matches!(
            execute_report(operation, &mut env).completion,
            Ok(ReferenceCompletion::ArchitecturalExit(_))
        ));
        assert_eq!(env.get(0), integer(99));
    }
}

#[test]
fn modern_narrow_integer_bitwise_converts_exact_floats_with_signed32_bounds() {
    for version in [Version::Lua53, Version::Lua54] {
        for (code, left, right, result) in [
            (
                Code::Band,
                float(-2_147_483_648.0),
                integer(-1),
                integer(i64::from(i32::MIN)),
            ),
            (Code::Bor, float(-0.0), integer(1), integer(1)),
            (Code::Bxor, float(3.0), float(1.0), integer(2)),
            (
                Code::Shl,
                float(1.0),
                float(31.0),
                integer(i64::from(i32::MIN)),
            ),
            (
                Code::Shr,
                float(-1.0),
                float(1.0),
                integer(i64::from(i32::MAX)),
            ),
            (Code::Bnot, float(0.0), float(0.0), integer(-1)),
        ] {
            let function = modern_narrow_integer_operation(version, code, None);
            assert!(function.instructions().iter().any(|i| matches!(
                i.route(),
                LuaRoute::IntegerCoerceGuard32 | LuaRoute::CoercedInteger32(_)
            )));
            let mut env = Environment::new(&[integer(99), left, right]);
            run_operation(&function, &mut env);
            assert_eq!(env.get(0), result, "{version:?} {code:?}");
            assert_eq!(env.fp_calls, 0);
            assert!(env.runtime_calls.is_empty());
        }
    }
}

#[test]
fn modern_narrow_integer_bitwise_rejects_fractional_nonfinite_and_out_of_range_floats() {
    for version in [Version::Lua53, Version::Lua54] {
        let function = modern_narrow_integer_operation(version, Code::Band, None);
        for bad in [
            1.5,
            2_147_483_648.0,
            -2_147_483_649.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            for reversed in [false, true] {
                let values = if reversed {
                    [integer(99), integer(1), float(bad)]
                } else {
                    [integer(99), float(bad), integer(1)]
                };
                let mut env = Environment::new(&values);
                let mut at = function.instructions()[0].address();
                let mut reached_guard = false;
                for _ in 0..4 {
                    let instruction = function.instruction_at(at).unwrap();
                    if instruction.route() == LuaRoute::IntegerCoerceGuard32 {
                        reached_guard = true;
                        let control = execute(instruction, &mut env).unwrap();
                        let fallback = function
                            .instruction_at(destination(&control, instruction.next_address()))
                            .unwrap();
                        assert_eq!(fallback.route(), LuaRoute::ArithmeticMethodGuard);
                        break;
                    }
                    let control = execute(instruction, &mut env).unwrap();
                    at = destination(&control, instruction.next_address());
                    assert_ne!(at, function.instructions()[0].next_address());
                }
                assert!(reached_guard);
                assert_eq!(env.get(0), integer(99));
                assert_eq!(env.fp_calls, 0);
            }
        }
    }
}

#[test]
fn modern_narrow_integer_bitwise_conversion_replays() {
    use scalar_replay_tests::{run as run_path, ExecutionPath};

    for version in [Version::Lua53, Version::Lua54] {
        for path in [
            ExecutionPath::Direct,
            ExecutionPath::Rtl,
            ExecutionPath::Optimized,
        ] {
            let function = modern_narrow_integer_operation(version, Code::Shr, None);
            let mut env = Environment::new(&[integer(99), float(-1.0), float(1.0)]);
            run_path(&function, &mut env, path).unwrap();
            assert_eq!(env.get(0), integer(i64::from(i32::MAX)));
            assert_eq!(env.fp_calls, 0);
        }
    }
}

#[test]
fn modern_narrow_integer_chunks_compare_signed_integer_float_and_mixed_pairs() {
    for version in [Version::Lua53, Version::Lua54] {
        for (code, left, right, result, route) in [
            (
                Code::Eq,
                integer(i64::from(i32::MIN)),
                integer(i64::from(i32::MIN)),
                true,
                CompareOp::Eq,
            ),
            (
                Code::Lt,
                integer(i64::from(i32::MIN)),
                integer(i64::from(i32::MAX)),
                true,
                CompareOp::Lt,
            ),
            (
                Code::Le,
                integer(i64::from(i32::MAX)),
                integer(-1),
                false,
                CompareOp::Le,
            ),
            (Code::Eq, float(-0.0), float(0.0), true, CompareOp::Eq),
            (
                Code::Lt,
                float(f64::NEG_INFINITY),
                float(-1.0),
                true,
                CompareOp::Lt,
            ),
            (Code::Le, float(f64::NAN), float(0.0), false, CompareOp::Le),
            (
                Code::Eq,
                integer(i64::from(i32::MAX)),
                float(f64::from(i32::MAX)),
                true,
                CompareOp::Eq,
            ),
            (
                Code::Lt,
                integer(i64::from(i32::MAX)),
                float(2_147_483_648.0),
                true,
                CompareOp::Lt,
            ),
            (
                Code::Le,
                float(-2_147_483_648.0),
                integer(i64::from(i32::MIN)),
                true,
                CompareOp::Le,
            ),
            (Code::Lt, integer(-2), float(-1.5), true, CompareOp::Lt),
            (Code::Le, float(-1.5), integer(-2), false, CompareOp::Le),
        ] {
            for expected in [false, true] {
                let function = modern_narrow_integer_comparison(version, code, expected, None);
                assert!(function.instructions().iter().any(|i| matches!(
                    i.route(),
                    LuaRoute::CompareInteger(op) | LuaRoute::CompareFloat(op) | LuaRoute::CompareMixed(op)
                        if op == route
                )));
                let mut env = Environment::new(&[integer(99), left, right]);
                let base = function.original_instructions().next().unwrap().address();
                assert_eq!(
                    run_compare(&function, &mut env),
                    base + if result == expected { 4 } else { 8 },
                    "{version:?} {code:?} {left:#x} {right:#x}"
                );
                assert!(env.runtime_calls.is_empty());
                assert_eq!(env.get(0), integer(99));
            }
        }
    }
}

#[test]
fn modern_narrow_integer_constants_and_replay_keep_sign_extension() {
    use scalar_replay_tests::{run as run_path, ExecutionPath};

    for version in [Version::Lua53, Version::Lua54] {
        let function = modern_narrow_integer_comparison(
            version,
            if version == Version::Lua53 {
                Code::Eq
            } else {
                Code::Eqk
            },
            true,
            Some(i32::MIN),
        );
        assert!(function
            .instructions()
            .iter()
            .any(|i| i.route() == LuaRoute::CompareInteger(CompareOp::Eq)));
        for path in [
            ExecutionPath::Direct,
            ExecutionPath::Rtl,
            ExecutionPath::Optimized,
        ] {
            let mut env = Environment::new(&[integer(99), integer(i64::from(i32::MIN)), 0]);
            let base = function.original_instructions().next().unwrap().address();
            assert_eq!(run_path(&function, &mut env, path).unwrap(), base + 4);
            assert_eq!(env.fp_calls, 0);
            assert!(env.runtime_calls.is_empty());
        }

        let mixed = modern_narrow_integer_comparison(version, Code::Lt, true, None);
        for path in [
            ExecutionPath::Direct,
            ExecutionPath::Rtl,
            ExecutionPath::Optimized,
        ] {
            let mut env = Environment::new(&[
                integer(99),
                integer(i64::from(i32::MAX)),
                float(2_147_483_648.0),
            ]);
            let base = mixed.original_instructions().next().unwrap().address();
            assert_eq!(run_path(&mixed, &mut env, path).unwrap(), base + 4);
            assert!(env.runtime_calls.is_empty());
        }
    }
}

#[test]
fn puc_binary32_basic_arithmetic_uses_binary32_fp_requests() {
    for version in [Version::Lua51, Version::Lua52] {
        for (code, left, right, expected) in [
            (Code::Add, 16_777_216.0f32, 1.0f32, 16_777_216.0f32),
            (Code::Sub, 16_777_216.0f32, -1.0f32, 16_777_216.0f32),
            (Code::Mul, 1.0000001f32, 1.0000001f32, 1.0000002f32),
            (Code::Div, 1.0f32, 3.0f32, 1.0f32 / 3.0f32),
            (Code::Unm, -0.0f32, 0.0f32, 0.0f32),
        ] {
            let function = binary32_operation(version, code);
            assert!(function.instructions().iter().any(|i| i.route()
                == LuaRoute::Float32(match code {
                    Code::Add => ScalarOp::Add,
                    Code::Sub => ScalarOp::Sub,
                    Code::Mul => ScalarOp::Mul,
                    Code::Div => ScalarOp::Div,
                    _ => ScalarOp::Neg,
                })));
            let mut env = Environment::new(&[float(99.0), float(left as f64), float(right as f64)]);
            run_operation(&function, &mut env);
            assert_eq!(
                env.get(0),
                float(expected as f64),
                "{version:?} {code:?} {left} {right}"
            );
            assert_eq!(env.fp_calls, if code == Code::Unm { 2 } else { 4 });
            assert!(env.runtime_calls.is_empty());
        }
    }
}

#[test]
fn puc_binary32_modulo_uses_narrow_quotient_and_wide_floor_expression() {
    for version in [Version::Lua51, Version::Lua52] {
        let function = binary32_operation(version, Code::Mod);
        assert!(function
            .instructions()
            .iter()
            .any(|i| i.route() == LuaRoute::Float32(ScalarOp::LegacyMod)));
        // 1 / 0.1f rounds to 10f; a double quotient would floor to 9.
        let divisor = 0.1f32;
        let expected = (1.0f64 - 10.0 * f64::from(divisor)) as f32;
        let mut env = Environment::new(&[float(99.0), float(1.0), float(f64::from(divisor))]);
        run_operation(&function, &mut env);
        assert_eq!(env.get(0), float(f64::from(expected)), "{version:?}");
        assert!(env.events.iter().any(|event| matches!(
            event,
            ScalarEvent::Fp(FloatingPointRequest::Binary {
                op: FpOp::Div,
                bits: 32,
                ..
            })
        )));
        assert!(env.events.iter().any(|event| matches!(
            event,
            ScalarEvent::Fp(FloatingPointRequest::Unary {
                bits: 64,
                round: RoundMode::Down,
                ..
            })
        )));
        assert!(env.runtime_calls.is_empty());
    }
}

#[test]
fn puc_binary32_power_promotes_narrow_inputs_and_narrows_backend_result() {
    fn target(a: u64, b: u64) -> Result<u64, EnvironmentError> {
        assert_eq!(a, 16_777_216.0f64.to_bits());
        assert_eq!(b, 2.0f64.to_bits());
        Ok(1.00000008f64.to_bits())
    }
    for version in [Version::Lua51, Version::Lua52] {
        let function = binary32_operation(version, Code::Pow);
        assert!(function
            .instructions()
            .iter()
            .any(|i| i.route() == LuaRoute::Float32(ScalarOp::Pow)));
        let mut env = Environment::new(&[float(99.0), float(16_777_217.0), float(2.0)]);
        env.power = Some(target);
        run_operation(&function, &mut env);
        assert_eq!(
            env.power_calls,
            [(16_777_216.0f64.to_bits(), 2.0f64.to_bits())]
        );
        assert_eq!(env.get(0), float(f64::from(1.00000008f64 as f32)));
        assert!(env.events.iter().any(|event| matches!(
            event,
            ScalarEvent::Fp(FloatingPointRequest::Convert {
                from_bits: 64,
                to_bits: 32,
                ..
            })
        )));
        assert!(env.runtime_calls.is_empty());
    }
}

#[test]
fn puc_binary32_modulo_and_power_refusal_preserve_destination_and_method_guard() {
    for version in [Version::Lua51, Version::Lua52] {
        for (code, op) in [(Code::Mod, ScalarOp::LegacyMod), (Code::Pow, ScalarOp::Pow)] {
            let function = binary32_operation(version, code);
            let guard = &function.instructions()[0];
            let mut env = Environment::new(&[float(99.0), float(1.0), float(2.0)]);
            env.reject_fp_at = Some(3);
            let at = destination(&execute(guard, &mut env).unwrap(), guard.next_address());
            let fast = function.instruction_at(at).unwrap();
            assert_eq!(fast.route(), LuaRoute::Float32(op));
            assert!(execute_report(fast, &mut env).completion.is_err());
            assert_eq!(env.get(0), float(99.0));

            let mut env = Environment::new(&[float(99.0), 4u128 << 64, float(2.0)]);
            let at = destination(&execute(guard, &mut env).unwrap(), guard.next_address());
            assert_eq!(
                function.instruction_at(at).unwrap().route(),
                LuaRoute::ArithmeticMethodGuard
            );
            assert_eq!(env.fp_calls, 0);
        }
    }
}

#[test]
fn puc_binary32_fp_refusal_keeps_destination_and_nonnumbers_use_method_guard() {
    for version in [Version::Lua51, Version::Lua52] {
        let function = binary32_operation(version, Code::Add);
        let guard = &function.instructions()[0];
        let mut env = Environment::new(&[float(99.0), float(1.0), float(2.0)]);
        env.reject_fp_at = Some(3);
        let control = execute(guard, &mut env).unwrap();
        let at = destination(&control, guard.next_address());
        let fast = function.instruction_at(at).unwrap();
        assert_eq!(fast.route(), LuaRoute::Float32(ScalarOp::Add));
        assert!(execute_report(fast, &mut env).completion.is_err());
        assert_eq!(env.get(0), float(99.0));
        assert_eq!(env.fp_calls, 3);

        let mut env = Environment::new(&[float(99.0), 4u128 << 64, float(2.0)]);
        let control = execute(guard, &mut env).unwrap();
        let at = destination(&control, guard.next_address());
        assert_eq!(
            function.instruction_at(at).unwrap().route(),
            LuaRoute::ArithmeticMethodGuard
        );
        assert_eq!(env.fp_calls, 0);
    }
}

#[test]
fn puc_binary32_numeric_comparisons_round_before_ordered_fp_comparison() {
    for version in [Version::Lua51, Version::Lua52] {
        for (code, left, right, result, route) in [
            (Code::Eq, 16_777_217.0, 16_777_216.0, true, CompareOp::Eq),
            (Code::Eq, f64::NAN, f64::NAN, false, CompareOp::Eq),
            (Code::Lt, -0.0, 0.0, false, CompareOp::Lt),
            (Code::Lt, f64::NEG_INFINITY, 1.0, true, CompareOp::Lt),
            (Code::Le, 16_777_217.0, 16_777_216.0, true, CompareOp::Le),
            (Code::Le, 1.0, f64::NAN, false, CompareOp::Le),
        ] {
            for expected in [false, true] {
                let function = binary32_comparison(version, code, expected);
                assert!(function
                    .instructions()
                    .iter()
                    .any(|i| i.route() == LuaRoute::CompareFloat32(route)));
                let mut env = Environment::new(&[float(99.0), float(left), float(right)]);
                let base = function.original_instructions().next().unwrap().address();
                assert_eq!(
                    run_compare(&function, &mut env),
                    base + if result == expected { 4 } else { 8 },
                    "{version:?} {code:?} {left} {right}"
                );
                assert_eq!(env.get(0), float(99.0));
                assert_eq!(env.fp_calls, 3);
                assert!(env.runtime_calls.is_empty());
            }
        }
    }
}

#[test]
fn puc_binary32_numeric_rk_constants_use_direct_fp_rows() {
    for version in [Version::Lua51, Version::Lua52] {
        let function = binary32_function_with_constants(
            version,
            &[word(version, Code::Add, &[0, 1, 256]), ret(version)],
            &[1.0],
        );
        assert!(function
            .instructions()
            .iter()
            .any(|i| i.route() == LuaRoute::Float32(ScalarOp::Add)));
        let mut env = Environment::new(&[float(99.0), float(16_777_216.0), 0]);
        run_operation(&function, &mut env);
        assert_eq!(env.get(0), float(16_777_216.0));
        assert_eq!(env.fp_calls, 4);
        assert!(env.runtime_calls.is_empty());

        let function = binary32_function_with_constants(
            version,
            &[
                word(version, Code::Eq, &[1, 1, 256]),
                word(version, Code::Jmp, &[0, 0]),
                ret(version),
            ],
            &[16_777_216.0],
        );
        assert!(function
            .instructions()
            .iter()
            .any(|i| i.route() == LuaRoute::CompareFloat32(CompareOp::Eq)));
        let mut env = Environment::new(&[float(99.0), float(16_777_217.0), 0]);
        let base = function.original_instructions().next().unwrap().address();
        assert_eq!(run_compare(&function, &mut env), base + 4);
        assert_eq!(env.fp_calls, 3);
        assert!(env.runtime_calls.is_empty());
    }
}

#[test]
fn nil_ranges_clear_all_slots_and_preserve_neighbors() {
    for &version in Version::ALL {
        let (code, fields) = if version.is_luajit() {
            (Code::LjKnil, vec![1, 3])
        } else if version == Version::Lua51 {
            (Code::Loadnil, vec![1, 3, 0])
        } else {
            (Code::Loadnil, vec![1, 2, 0])
        };
        let f = decode(version, &[word(version, code, &fields), ret(version)]);
        let mut e = Environment::new(&[integer(1); 5]);
        execute(&f.instructions()[0], &mut e).unwrap();
        for i in 0..5 {
            assert_eq!(e.get(i), if (1..=3).contains(&i) { 0 } else { integer(1) });
        }
    }
}
#[test]
fn test_copy_writes_only_the_matching_path_without_reading_the_old_destination() {
    for &version in Version::ALL {
        let (code, fields, jump) = if version.is_luajit() {
            (
                Code::LjIstc,
                vec![0, 1],
                word(version, Code::LjJmp, &[0, 0]),
            )
        } else if version == Version::Lua54 {
            (
                Code::Testset,
                vec![0, 1, 0, 1],
                word(version, Code::Jmp, &[0]),
            )
        } else {
            (
                Code::Testset,
                vec![0, 1, 1],
                word(version, Code::Jmp, &[0, 0]),
            )
        };
        let f = decode(version, &[word(version, code, &fields), jump, ret(version)]);
        for (value, copies) in [(integer(0), true), (FALSE_VALUE, false), (0, false)] {
            let mut e = Environment::new(&[]);
            e.set(1, value); // destination is deliberately uninitialized
            let control = execute(&f.instructions()[0], &mut e).unwrap();
            let target = destination(&control, 0);
            if copies {
                let copy = f.instruction_at(target).unwrap();
                execute(copy, &mut e).unwrap();
                assert_eq!(e.get(0), value);
            } else {
                assert_eq!(target, 0x1008);
                assert!(e
                    .state
                    .memory_byte(LUA_STATE_SPACE, &BitVector::from_u64(0x2000, 64).unwrap())
                    .is_none());
            }
        }
    }
}
#[test]
fn mixed_arithmetic_and_integer_division_use_double_conversion() {
    for version in [Version::Lua53, Version::Lua54] {
        for (code, left, right, expected) in [
            (Code::Add, integer(7), float(0.5), 7.5),
            (Code::Sub, float(0.5), integer(7), -6.5),
            (Code::Mul, integer(-7), float(0.5), -3.5),
            (Code::Div, integer(7), float(2.0), 3.5),
            (Code::Div, float(7.0), integer(2), 3.5),
            (Code::Div, integer(7), integer(2), 3.5),
            (Code::Div, integer(1), integer(0), f64::INFINITY),
            (Code::Div, integer(1), float(-0.0), f64::NEG_INFINITY),
            (Code::Add, integer(i64::MAX), float(0.0), i64::MAX as f64),
            (Code::Sub, integer(i64::MIN), float(0.0), i64::MIN as f64),
        ] {
            let f = operation(version, code);
            let mut e = Environment::new(&[integer(33), left, right]);
            run_operation(&f, &mut e);
            assert_eq!(e.get(0), float(expected), "{version:?} {code:?}");
            assert_eq!(
                e.fp_calls,
                1 + usize::from(left >> 64 == 2) + usize::from(right >> 64 == 2)
            );
        }
        let f = operation(version, Code::Div);
        let mut e = Environment::new(&[integer(33), integer(0), integer(0)]);
        run_operation(&f, &mut e);
        assert_eq!(e.get(0) >> 64, 3);
        assert!(f64::from_bits(e.get(0) as u64).is_nan());
    }
    // Earlier dialects do not admit integer-tagged numeric values.
    for version in [
        Version::Lua51,
        Version::Lua52,
        Version::LuaJit21,
        Version::LuaJit21BitOps,
    ] {
        let code = if version.is_luajit() {
            Code::LjAddvv
        } else {
            Code::Add
        };
        let f = operation(version, code);
        let mut e = Environment::new(&[0, integer(1), float(2.0)]);
        let at = scalar_endpoint(&f, &mut e);
        assert_eq!(
            f.instruction_at(at).unwrap().route(),
            LuaRoute::RuntimeContinue
        );
        assert_eq!(e.fp_calls, 0);
    }
}

fn compare_function(version: Version, code: Code, expected: bool) -> LuaFunction {
    let fields = if version.is_luajit() {
        vec![1, 2]
    } else if version == Version::Lua54 {
        vec![1, 2, 0, i64::from(expected)]
    } else {
        vec![i64::from(expected), 1, 2]
    };
    let jump = if version.is_luajit() {
        word(version, Code::LjJmp, &[0, 0])
    } else if version == Version::Lua54 {
        word(version, Code::Jmp, &[0])
    } else {
        word(version, Code::Jmp, &[0, 0])
    };
    decode(version, &[word(version, code, &fields), jump, ret(version)])
}

fn run_compare(f: &LuaFunction, e: &mut Environment) -> u64 {
    let first = usize::from(f.instructions()[0].opcode() == Code::Varargprep);
    let mut pc = f.instructions()[first].address();
    for step in 0..12 {
        let i = f.instruction_at(pc).unwrap();
        if step > 0 && !i.is_synthetic() {
            return pc;
        }
        assert_ne!(i.route(), LuaRoute::RuntimeBranchContinue);
        let control = execute(i, e).unwrap();
        pc = destination(&control, i.next_address());
    }
    panic!("comparison helpers did not terminate");
}

#[test]
fn integer_comparisons_preserve_signed_order_and_large_integer_precision() {
    for version in [Version::Lua53, Version::Lua54] {
        for (code, a, b, result) in [
            (Code::Eq, i64::MAX, i64::MAX, true),
            (Code::Eq, 9007199254740992, 9007199254740993, false),
            (Code::Lt, i64::MIN, i64::MAX, true),
            (Code::Lt, 9007199254740993, 9007199254740992, false),
            (Code::Le, -1, -1, true),
            (Code::Le, i64::MAX, i64::MIN, false),
        ] {
            for expected in [false, true] {
                let f = compare_function(version, code, expected);
                let mut e = Environment::new(&[integer(33), integer(a), integer(b)]);
                assert_eq!(
                    run_compare(&f, &mut e),
                    if result == expected { 0x1004 } else { 0x1008 }
                );
                assert_eq!(e.get(0), integer(33));
                assert_eq!(e.fp_calls, 0);
            }
        }
    }
}

#[test]
fn double_comparisons_follow_ordered_nan_zero_and_infinity_rules() {
    for &version in Version::ALL {
        for (standard, jit, a, b, result) in [
            (Code::Eq, Code::LjIseqv, -0.0, 0.0, true),
            (Code::Eq, Code::LjIseqv, f64::NAN, f64::NAN, false),
            (
                Code::Lt,
                Code::LjIslt,
                f64::NEG_INFINITY,
                f64::INFINITY,
                true,
            ),
            (Code::Lt, Code::LjIslt, f64::NAN, 1.0, false),
            (Code::Le, Code::LjIsle, 0.0, -0.0, true),
            (Code::Le, Code::LjIsle, 1.0, f64::NAN, false),
        ] {
            let expected_values: &[bool] = if version.is_luajit() {
                &[true]
            } else {
                &[true, false]
            };
            for &expected in expected_values {
                let f = compare_function(
                    version,
                    if version.is_luajit() { jit } else { standard },
                    expected,
                );
                let mut e = Environment::new(&[integer(33), float(a), float(b)]);
                assert_eq!(
                    run_compare(&f, &mut e),
                    if result == expected { 0x1004 } else { 0x1008 },
                    "{version:?} {standard:?}"
                );
                assert_eq!(e.get(0), integer(33));
                assert_eq!(e.fp_calls, 1);
            }
        }
    }
}

#[test]
fn luajit_negated_comparisons_include_unordered_pairs() {
    for version in [Version::LuaJit21, Version::LuaJit21BitOps] {
        for code in [Code::LjIsge, Code::LjIsgt, Code::LjIsnev] {
            let f = compare_function(version, code, false);
            for (a, b) in [(f64::NAN, 1.0), (1.0, f64::NAN)] {
                let mut e = Environment::new(&[integer(33), float(a), float(b)]);
                assert_eq!(run_compare(&f, &mut e), 0x1004, "{code:?}");
            }
        }
        let f = compare_function(version, Code::LjIsge, false);
        let mut e = Environment::new(&[0, float(1.0), float(2.0)]);
        assert_eq!(run_compare(&f, &mut e), 0x1008);
    }
}

#[test]
fn mixed_comparisons_preserve_integer_precision_and_fractional_order() {
    for version in [Version::Lua53, Version::Lua54] {
        for (code, a, b, result) in [
            (Code::Eq, integer(3), float(3.0), true),
            (Code::Eq, float(-0.0), integer(0), true),
            (Code::Lt, integer(-3), float(-2.5), true),
            (Code::Le, float(3.5), integer(3), false),
            (Code::Lt, integer(3), float(f64::NAN), false),
            (
                Code::Eq,
                integer(9007199254740993),
                float(9007199254740992.0),
                false,
            ),
            (
                Code::Eq,
                float(-9007199254740992.0),
                integer(-9007199254740993),
                false,
            ),
            (Code::Eq, integer(i64::MAX), float(i64::MAX as f64), false),
            (Code::Lt, integer(i64::MAX), float(i64::MAX as f64), true),
            (Code::Le, float(i64::MAX as f64), integer(i64::MAX), false),
            (Code::Eq, integer(i64::MIN), float(i64::MIN as f64), true),
            (Code::Lt, integer(-2), float(-2.5), false),
            (Code::Lt, float(-2.5), integer(-2), true),
            (Code::Le, integer(2), float(2.5), true),
            (Code::Le, float(2.5), integer(2), false),
            (
                Code::Eq,
                integer(9007199254740992),
                float(9007199254740992.0),
                true,
            ),
            (
                Code::Eq,
                float(-9007199254740992.0),
                integer(-9007199254740992),
                true,
            ),
        ] {
            let f = compare_function(version, code, true);
            let mut e = Environment::new(&[integer(33), a, b]);
            assert_eq!(
                run_compare(&f, &mut e),
                if result { 0x1004 } else { 0x1008 }
            );
            let requests: Vec<_> = e
                .events
                .iter()
                .filter_map(|event| match event {
                    ScalarEvent::Fp(r) => Some(r.clone()),
                    _ => None,
                })
                .collect();
            assert_eq!(
                requests,
                comparison_fp_tests::expected_requests(version, code, a, b)
            );
        }
        let f = compare_function(version, Code::Eq, true);
        for (a, b) in [
            (4u128 << 64 | 1, float(0.0)),
            (4u128 << 64 | 1, 4u128 << 64 | 2),
        ] {
            let mut e = Environment::new(&[integer(33), a, b]);
            let control = execute(&f.instructions()[0], &mut e).unwrap();
            let fallback = f.instruction_at(destination(&control, 0)).unwrap();
            assert_eq!(fallback.route(), LuaRoute::ObjectCompareGuard);
            let control = execute(fallback, &mut e).unwrap();
            assert_eq!(
                f.instruction_at(destination(&control, 0)).unwrap().route(),
                LuaRoute::CompareObject(CompareOp::Eq)
            );
            assert_eq!(e.fp_calls, 0);
        }
    }
}

#[test]
fn primitive_equality_uses_exact_types_and_does_not_invoke_runtime() {
    for &version in Version::ALL {
        let values = [
            0,
            FALSE_VALUE,
            TRUE_VALUE,
            float(0.0),
            float(-0.0),
            float(1.0),
            float(f64::NAN),
        ];
        for (i, &a) in values.iter().enumerate().take(3) {
            for (j, &b) in values.iter().enumerate() {
                for reversed in [false, true] {
                    for expected in [false, true] {
                        let code = if version.is_luajit() {
                            if expected {
                                Code::LjIseqv
                            } else {
                                Code::LjIsnev
                            }
                        } else {
                            Code::Eq
                        };
                        let f = compare_function(version, code, expected);
                        let (left, right) = if reversed { (b, a) } else { (a, b) };
                        let mut e = Environment::new(&[integer(33), left, right]);
                        assert_eq!(
                            run_compare(&f, &mut e),
                            if (i == j) == expected { 0x1004 } else { 0x1008 },
                            "{version:?} {a:#x} {b:#x}"
                        );
                        assert_eq!(e.fp_calls, 0);
                        assert_eq!(e.get(0), integer(33));
                    }
                }
            }
        }
        if matches!(version, Version::Lua53 | Version::Lua54) {
            for primitive in [0, FALSE_VALUE, TRUE_VALUE] {
                let f = compare_function(version, Code::Eq, true);
                let mut e = Environment::new(&[integer(33), primitive, integer(0)]);
                assert_eq!(run_compare(&f, &mut e), 0x1008);
            }
        }
    }
}

#[test]
fn object_identity_is_exact_for_puc_and_luajit_cdata_keeps_runtime() {
    for &version in Version::ALL {
        let f = compare_function(
            version,
            if version.is_luajit() {
                Code::LjIseqv
            } else {
                Code::Eq
            },
            true,
        );
        for tag in [4u128, 5, 8, 12] {
            let value = tag << 64 | 0x1234;
            let mut e = Environment::new(&[integer(33), value, value]);
            if version.is_luajit() {
                e.runtime_predicate = Some(false);
                let control = execute(&f.instructions()[0], &mut e).unwrap();
                let fallback = f.instruction_at(destination(&control, 0)).unwrap();
                assert_eq!(fallback.route(), LuaRoute::ObjectCompareGuard);
                let control = execute(fallback, &mut e).unwrap();
                let fallback = f.instruction_at(destination(&control, 0)).unwrap();
                assert_eq!(
                    fallback.route(),
                    if tag <= 8 {
                        LuaRoute::CompareObject(CompareOp::Eq)
                    } else {
                        LuaRoute::RuntimeBranchContinue
                    }
                );
                execute(fallback, &mut e).unwrap();
                assert_eq!(e.runtime_calls.len(), 1);
            } else {
                assert_eq!(run_compare(&f, &mut e), 0x1004);
                assert!(e.runtime_calls.is_empty());
            }
            assert_eq!(e.get(0), integer(33));
        }
        let mut e = Environment::new(&[integer(33), 4u128 << 64 | 1, 4u128 << 64 | 2]);
        let control = execute(&f.instructions()[0], &mut e).unwrap();
        assert_eq!(
            f.instruction_at(destination(&control, 0)).unwrap().route(),
            LuaRoute::ObjectCompareGuard
        );
    }
}

#[test]
fn luajit_primitive_constant_equality_honors_nil_false_true_and_negation() {
    for version in [Version::LuaJit21, Version::LuaJit21BitOps] {
        for code in [Code::LjIseqp, Code::LjIsnep] {
            for (index, constant) in [0, FALSE_VALUE, TRUE_VALUE].into_iter().enumerate() {
                let f = decode(
                    version,
                    &[
                        word(version, code, &[1, index as i64]),
                        word(version, Code::LjJmp, &[0, 0]),
                        ret(version),
                    ],
                );
                for value in [0, FALSE_VALUE, TRUE_VALUE, float(0.0), float(f64::NAN)] {
                    let mut e = Environment::new(&[integer(33), value]);
                    let matches = (value == constant) == (code == Code::LjIseqp);
                    assert_eq!(
                        run_compare(&f, &mut e),
                        if matches { 0x1004 } else { 0x1008 }
                    );
                    assert_eq!(e.fp_calls, 0);
                }
                let lifted = lift_decoded_function_cfg(f, &ResourceLimits::STANDARD).unwrap();
                assert_eq!(
                    lifted.outcome.function.completion(),
                    architectura::ir::Completion::Complete
                );
            }
        }
    }
}

fn assert_double(value: u128, expected: f64) {
    assert_eq!(value >> 64, 3);
    let result = f64::from_bits(value as u64);
    if expected.is_nan() {
        assert!(result.is_nan());
    } else {
        assert_eq!(result.to_bits(), expected.to_bits());
    }
}

#[test]
fn floating_floor_division_and_mixed_modulo_preserve_result_type_and_ieee_edges() {
    for version in [Version::Lua53, Version::Lua54] {
        for (code, a, b, expected) in [
            (Code::Idiv, float(-7.5), float(3.0), -3.0),
            (Code::Idiv, float(7.5), float(-3.0), -3.0),
            (Code::Idiv, float(-0.0), float(3.0), -0.0),
            (Code::Idiv, float(1.0), float(0.0), f64::INFINITY),
            (Code::Idiv, float(1.0), float(-0.0), f64::NEG_INFINITY),
            (Code::Idiv, float(0.0), float(0.0), f64::NAN),
            (Code::Idiv, integer(-7), float(3.0), -3.0),
            (Code::Idiv, float(7.5), integer(-3), -3.0),
            (Code::Idiv, integer(1), float(0.0), f64::INFINITY),
            (Code::Idiv, float(f64::INFINITY), integer(1), f64::INFINITY),
            (Code::Mod, integer(-7), float(3.0), 2.0),
            (Code::Mod, float(7.5), integer(-3), -1.5),
            (Code::Mod, integer(i64::MAX), float(3.0), 2.0),
            (Code::Mod, integer(1), float(0.0), f64::NAN),
        ] {
            let f = operation(version, code);
            let mut e = Environment::new(&[integer(33), a, b]);
            run_operation(&f, &mut e);
            assert_double(e.get(0), expected);
        }
    }
}

#[test]
fn modulo_dialects_retain_their_signed_zero_infinity_and_overflow_behavior() {
    for &version in Version::ALL {
        let legacy = matches!(version, Version::Lua51 | Version::Lua52) || version.is_luajit();
        let f = operation(
            version,
            if version.is_luajit() {
                Code::LjModvv
            } else {
                Code::Mod
            },
        );
        for (a, b, legacy_result, modern_result) in [
            (-7.5, 3.0, 1.5, 1.5),
            (7.5, -3.0, -1.5, -1.5),
            (-7.5, -3.0, -1.5, -1.5),
            (-0.0, 3.0, 0.0, -0.0),
            (-6.0, 3.0, 0.0, -0.0),
            (6.0, -3.0, 0.0, 0.0),
            (3.0, f64::INFINITY, f64::NAN, 3.0),
            (-3.0, f64::INFINITY, f64::NAN, f64::INFINITY),
            (3.0, f64::NEG_INFINITY, f64::NAN, f64::NEG_INFINITY),
            (f64::MAX, f64::from_bits(1), f64::NEG_INFINITY, 0.0),
            (-f64::MAX, f64::from_bits(1), f64::INFINITY, -0.0),
            (3.0, 0.0, f64::NAN, f64::NAN),
            (f64::INFINITY, 3.0, f64::NAN, f64::NAN),
            (f64::NAN, 3.0, f64::NAN, f64::NAN),
            (3.0, f64::NAN, f64::NAN, f64::NAN),
        ] {
            let mut e = Environment::new(&[integer(33), float(a), float(b)]);
            run_operation(&f, &mut e);
            assert_double(e.get(0), if legacy { legacy_result } else { modern_result });
        }
        let lifted = lift_decoded_function_cfg(f, &ResourceLimits::STANDARD).unwrap();
        assert_eq!(
            lifted.outcome.function.completion(),
            architectura::ir::Completion::Complete
        );
    }
}

#[test]
fn lua54_arithmetic_constant_forms_read_register_b_and_validate_its_frame_index() {
    let mut bytes = include_bytes!("fixtures/numbers54.luac").to_vec();
    let offset = bytes
        .windows(8)
        .position(|w| w == 1.25f64.to_le_bytes())
        .unwrap();
    assert_eq!(bytes[offset - 1], 19); // replace only the typed constant
    bytes[offset - 1] = 3;
    bytes[offset..offset + 8].copy_from_slice(&3i64.to_le_bytes());
    let module = LuaModule::parse(&bytes).unwrap();
    let root = module.root_index();
    let base = module.prototypes()[root].code_offset() + 4;
    let frame_size = i64::from(module.prototypes()[root].max_stack_size);
    let index = module
        .constants(root)
        .unwrap()
        .values
        .iter()
        .position(|c| *c == LuaConstant::Integer(3))
        .unwrap() as i64;
    for (code, expected) in [
        (Code::Addk, integer(11)),
        (Code::Subk, integer(5)),
        (Code::Mulk, integer(24)),
        (Code::Divk, float(8.0 / 3.0)),
        (Code::Modk, integer(2)),
        (Code::Idivk, integer(2)),
        (Code::Bandk, integer(0)),
        (Code::Bork, integer(11)),
        (Code::Bxork, integer(11)),
    ] {
        bytes[base..base + 4]
            .copy_from_slice(&word(Version::Lua54, code, &[0, 1, index, 0]).to_le_bytes());
        bytes[base + 4..base + 8]
            .copy_from_slice(&encoding::companion(code, 1, index).to_le_bytes());
        let module = LuaModule::parse(&bytes).unwrap();
        let f = module.decode_function(root).unwrap();
        let mut e = Environment::new(&[integer(33), integer(8)]);
        run_operation(&f, &mut e);
        assert_eq!(e.get(0), expected, "{code:?}");
        bytes[base..base + 4]
            .copy_from_slice(&word(Version::Lua54, code, &[0, frame_size, index, 0]).to_le_bytes());
        let module = LuaModule::parse(&bytes).unwrap();
        assert!(
            matches!(
                module.decode_function(root),
                Err(LuaDecodeError::Invalid { .. })
            ),
            "{code:?}"
        );
    }
    bytes[base..base + 4].copy_from_slice(
        &word(Version::Lua54, Code::Powk, &[0, frame_size, index, 0]).to_le_bytes(),
    );
    let module = LuaModule::parse(&bytes).unwrap();
    assert!(matches!(
        module.decode_function(root),
        Err(LuaDecodeError::Invalid { .. })
    ));
}

#[test]
fn lua54_bitwise_constants_require_integer_tags_and_accept_integral_float_registers() {
    let mut bytes = include_bytes!("fixtures/numbers54.luac").to_vec();
    let module = LuaModule::parse(&bytes).unwrap();
    let root = module.root_index();
    let base = module.prototypes()[root].code_offset() + 4;
    let index = module
        .constants(root)
        .unwrap()
        .values
        .iter()
        .position(|c| {
            *c == LuaConstant::Number {
                bits: 1.25f64.to_bits(),
                width: 64,
            }
        })
        .unwrap() as i64;
    let offset = bytes
        .windows(8)
        .position(|w| w == 1.25f64.to_le_bytes())
        .unwrap();
    for (code, expected) in [(Code::Bandk, 0), (Code::Bork, 11), (Code::Bxork, 11)] {
        bytes[offset - 1] = 19;
        bytes[offset..offset + 8].copy_from_slice(&1.25f64.to_le_bytes());
        bytes[base..base + 4]
            .copy_from_slice(&word(Version::Lua54, code, &[0, 1, index, 0]).to_le_bytes());
        bytes[base + 4..base + 8]
            .copy_from_slice(&encoding::companion(code, 1, index).to_le_bytes());
        let module = LuaModule::parse(&bytes).unwrap();
        assert!(matches!(
            module.decode_function(root),
            Err(LuaDecodeError::Invalid {
                detail: "Lua 5.4 bitwise constant must be an integer",
                ..
            })
        ));
        bytes[offset - 1] = 3;
        bytes[offset..offset + 8].copy_from_slice(&3i64.to_le_bytes());
        let module = LuaModule::parse(&bytes).unwrap();
        let f = module.decode_function(root).unwrap();
        let mut e = Environment::new(&[integer(33), float(8.0)]);
        run_operation(&f, &mut e);
        assert_eq!(e.get(0), integer(expected));
        assert_eq!(e.fp_calls, 0);
    }
}

#[test]
fn lua54_immediate_shift_coercion_keeps_reversed_shli_operands() {
    for (code, value, immediate, expected) in [
        (Code::Shri, 8.0, -2, 32),
        (Code::Shli, 2.0, 4, 16),
        (Code::Shli, -2.0, 8, 2),
    ] {
        let f = decode(
            Version::Lua54,
            &[
                word(Version::Lua54, code, &[0, 1, immediate + 127, 0]),
                encoding::companion(code, 1, immediate + 127),
                ret(Version::Lua54),
            ],
        );
        let mut e = Environment::new(&[integer(33), float(value)]);
        run_operation(&f, &mut e);
        assert_eq!(e.get(0), integer(expected));
        assert_eq!(e.fp_calls, 0);
    }
}

#[test]
fn modulo_constant_forms_resolve_register_sources_and_luajit_operand_order() {
    for fixture in [
        include_bytes!("fixtures/numbers51.luac").as_slice(),
        include_bytes!("fixtures/numbers52.luac").as_slice(),
        include_bytes!("fixtures/numbers53.luac").as_slice(),
        include_bytes!("fixtures/numbers54.luac").as_slice(),
        include_bytes!("fixtures/numbers-luajit.luac").as_slice(),
    ] {
        let mut bytes = fixture.to_vec();
        let module = LuaModule::parse(&bytes).unwrap();
        let version = module.header().version;
        let root = module.root_index();
        let base = module.prototypes()[root].code_offset()
            + 4 * usize::from(version == Version::Lua54 && module.prototypes()[root].is_vararg);
        let pool = module.constants(root).unwrap();
        let values = if version.is_luajit() {
            &pool.numbers
        } else {
            &pool.values
        };
        let index = values
            .iter()
            .position(|c| {
                *c == LuaConstant::Number {
                    bits: 1.25f64.to_bits(),
                    width: 64,
                }
            })
            .unwrap() as i64;
        for reverse in [false, true] {
            let (code, fields) = if version.is_luajit() {
                (
                    if reverse {
                        Code::LjModnv
                    } else {
                        Code::LjModvn
                    },
                    vec![0, 1, index],
                )
            } else if version == Version::Lua54 {
                (Code::Modk, vec![0, 1, index, 0])
            } else {
                (
                    Code::Mod,
                    vec![
                        0,
                        if reverse { 256 + index } else { 1 },
                        if reverse { 1 } else { 256 + index },
                    ],
                )
            };
            bytes[base..base + 4].copy_from_slice(&word(version, code, &fields).to_le_bytes());
            if version == Version::Lua54 {
                bytes[base + 4..base + 8]
                    .copy_from_slice(&encoding::companion(code, 1, index).to_le_bytes());
            }
            let module = LuaModule::parse(&bytes).unwrap();
            let f = module.decode_function(root).unwrap();
            let mut e = Environment::new(&[integer(33), float(8.0)]);
            run_operation(&f, &mut e);
            let expected = if reverse && version != Version::Lua54 {
                1.25
            } else {
                0.5
            };
            assert_double(e.get(0), expected);
        }
    }
}

#[test]
fn exact_float_bitwise_operands_use_signed_i64_without_fp_requests() {
    for version in [Version::Lua53, Version::Lua54] {
        for (code, a, b, expected) in [
            (Code::Band, float(53.0), float(15.0), 5),
            (Code::Bor, integer(48), float(15.0), 63),
            (Code::Bxor, float(53.0), integer(15), 58),
            (Code::Shl, float(3.0), float(-1.0), 1),
            (Code::Shr, float(-1.0), integer(63), 1),
            (Code::Shl, float(-1.0), float(64.0), 0),
            (Code::Shl, float(1.0), float(i64::MIN as f64), 0),
            (Code::Shr, float(i64::MIN as f64), float(63.0), 1),
            (Code::Band, float(-0.0), integer(-1), 0),
            (Code::Bnot, float(i64::MIN as f64), 0, i64::MAX),
            (
                Code::Bnot,
                float(9223372036854774784.0),
                0,
                !9223372036854774784i64,
            ),
        ] {
            let f = operation(version, code);
            let mut e = Environment::new(&[integer(33), a, b]);
            run_operation(&f, &mut e);
            assert_eq!(e.get(0), integer(expected), "{version:?} {code:?}");
            assert_eq!(e.fp_calls, 0);
        }
        let f = operation(version, Code::Band);
        let lifted = lift_decoded_function_cfg(f, &ResourceLimits::STANDARD).unwrap();
        assert_eq!(
            lifted.outcome.function.completion(),
            architectura::ir::Completion::Complete
        );
    }
}

fn scalar_endpoint(f: &LuaFunction, e: &mut Environment) -> u64 {
    let mut at = f.instructions()[0].address();
    for _ in 0..8 {
        let insn = f.instruction_at(at).unwrap();
        if matches!(
            insn.route(),
            LuaRoute::RuntimeContinue | LuaRoute::ArithmeticMethod | LuaRoute::ArithmeticCoerce
        ) {
            return at;
        }
        let control = execute(insn, e).unwrap();
        at = destination(&control, insn.next_address());
        if at == f.instructions()[0].next_address() {
            return at;
        }
    }
    panic!("scalar route failed to terminate");
}

#[test]
fn failed_integer_conversion_retains_operands_for_methods_and_legacy_string_fallback() {
    for version in [Version::Lua53, Version::Lua54] {
        for code in [
            Code::Band,
            Code::Bor,
            Code::Bxor,
            Code::Shl,
            Code::Shr,
            Code::Bnot,
        ] {
            let f = operation(version, code);
            for value in [
                float(0.5),
                float(-0.5),
                float(1.25),
                float(-1.25),
                FLOAT_TAG | 1,
                FLOAT_TAG | 0x8000_0000_0000_0001,
                float(9223372036854775808.0),
                FLOAT_TAG | 0xc3e0_0000_0000_0001,
                float(f64::INFINITY),
                float(f64::NEG_INFINITY),
                float(f64::NAN),
                FALSE_VALUE,
                4u128 << 64 | 17,
            ] {
                for reverse in [false, true] {
                    if code == Code::Bnot && reverse {
                        continue;
                    }
                    let (a, b) = if reverse {
                        (integer(3), value)
                    } else {
                        (value, integer(3))
                    };
                    let mut e = Environment::new(&[integer(33), a, b]);
                    let at = scalar_endpoint(&f, &mut e);
                    let fallback = f.instruction_at(at).unwrap();
                    let coerce = version == Version::Lua53 && value >> 64 == 4;
                    assert_eq!(
                        fallback.route(),
                        if coerce {
                            LuaRoute::ArithmeticCoerce
                        } else {
                            LuaRoute::ArithmeticMethod
                        }
                    );
                    assert_eq!(e.get(0), integer(33));
                    assert_eq!(e.fp_calls, 0);
                    e.method_result = Some(integer(777));
                    e.coerce_result = Some(integer(777));
                    let c = execute(fallback, &mut e).unwrap();
                    assert_eq!(
                        destination(&c, fallback.next_address()),
                        f.instructions()[0].next_address()
                    );
                    let args = if coerce {
                        &e.coerce_calls[0]
                    } else {
                        &e.method_calls[0]
                    };
                    assert_eq!(args.len(), 3);
                    assert_eq!(args[1].limbs(), &[a as u64, (a >> 64) as u64]);
                    let right = if code == Code::Bnot { a } else { b };
                    assert_eq!(args[2].limbs(), &[right as u64, (right >> 64) as u64]);
                    assert_eq!(e.get(0), integer(777));
                }
            }
        }
    }
}

#[test]
fn float_bitwise_conversion_matches_checked_host_oracle_for_every_exponent() {
    let mut patterns = vec![
        0,
        1,
        0x8000_0000_0000_0000,
        0xc3e0_0000_0000_0000,
        0x43df_ffff_ffff_ffff,
        0xc3df_ffff_ffff_ffff,
        0x43e0_0000_0000_0000,
        0xc3e0_0000_0000_0001,
        0x7ff8_0000_0000_0001,
    ];
    for exponent in 0..2048u64 {
        let fraction = match exponent % 3 {
            0 => 0,
            1 => 1,
            _ => (1u64 << 52) - 1,
        };
        patterns.push(((exponent & 1) << 63) | (exponent << 52) | fraction);
    }
    for version in [Version::Lua53, Version::Lua54] {
        let f = operation(version, Code::Bnot);
        for &bits in &patterns {
            let number = f64::from_bits(bits);
            let expected = if number.is_finite()
                && (-9223372036854775808.0..9223372036854775808.0).contains(&number)
                && number.fract() == 0.0
            {
                Some(!(number as i64))
            } else {
                None
            };
            let mut e = Environment::new(&[integer(33), FLOAT_TAG | u128::from(bits)]);
            let at = scalar_endpoint(&f, &mut e);
            if let Some(expected) = expected {
                assert_eq!(at, f.instructions()[0].next_address(), "{bits:#x}");
                assert_eq!(e.get(0), integer(expected), "{bits:#x}");
            } else {
                assert_eq!(
                    f.instruction_at(at).unwrap().route(),
                    LuaRoute::ArithmeticMethod,
                    "{bits:#x}"
                );
                assert_eq!(e.get(0), integer(33));
            }
            assert_eq!(e.fp_calls, 0);
        }
    }
}

fn jit_num2bit(n: f64) -> i32 {
    (n + 6755399441055744.0).to_bits() as u32 as i32
}
fn jit_bit_result(code: Code, a: f64, b: f64) -> i32 {
    let a = jit_num2bit(a);
    let b = jit_num2bit(b);
    match code {
        Code::LjBnot => !a,
        Code::LjBand => a & b,
        Code::LjBor => a | b,
        Code::LjBxor => a ^ b,
        Code::LjBshl => (a as u32).wrapping_shl(b as u32 & 31) as i32,
        Code::LjBshr => ((a as u32) >> (b as u32 & 31)) as i32,
        Code::LjBsar => a >> (b as u32 & 31),
        _ => unreachable!(),
    }
}

#[test]
fn luajit_bit_operators_use_num2bit_rounding_signed_results_and_mod32_shifts() {
    let version = Version::LuaJit21BitOps;
    for code in [
        Code::LjBnot,
        Code::LjBand,
        Code::LjBor,
        Code::LjBxor,
        Code::LjBshl,
        Code::LjBshr,
        Code::LjBsar,
    ] {
        let f = operation(version, code);
        for (a, b) in [
            (-3.5, -1.5),
            (-2.5, -0.5),
            (-1.5, 0.5),
            (0.5, 1.5),
            (1.5, 2.5),
            (2.5, 3.5),
            (-1.0, 1.0),
            (2147483648.0, 31.0),
            (4294967295.0, 32.0),
            (4294967296.0, 33.0),
            (3.0, -1.0),
            (-2147483648.0, 63.0),
            (-0.0, 64.0),
            (1e100, -1e100),
            (f64::INFINITY, f64::NEG_INFINITY),
            (f64::NAN, 1.0),
            (f64::from_bits(0x7ff8_0000_dead_beef), 3.0),
        ] {
            let mut e = Environment::new(&[integer(33), float(a), float(b)]);
            run_operation(&f, &mut e);
            assert_double(e.get(0), f64::from(jit_bit_result(code, a, b)));
        }
        let lifted = lift_decoded_function_cfg(f, &ResourceLimits::STANDARD).unwrap();
        assert_eq!(
            lifted.outcome.function.completion(),
            architectura::ir::Completion::Complete
        );
        for (a, b) in [
            (FALSE_VALUE, float(1.0)),
            (integer(1), float(1.0)),
            (4u128 << 64 | 9, float(1.0)),
            (float(1.0), 4u128 << 64 | 9),
        ] {
            if code == Code::LjBnot && a >> 64 == 3 {
                continue;
            }
            let mut e = Environment::new(&[integer(33), a, b]);
            let at = scalar_endpoint(&lifted.function, &mut e);
            assert_eq!(
                lifted.function.instruction_at(at).unwrap().route(),
                if a >> 64 == 2 {
                    LuaRoute::RuntimeContinue
                } else {
                    LuaRoute::ArithmeticCoerce
                }
            );
            assert_eq!(e.get(0), integer(33));
            assert_eq!(e.fp_calls, 0);
        }
    }
}

#[test]
fn compiled_luajit_bitwise_function_executes_without_a_runtime_adapter() {
    let module = LuaModule::parse(include_bytes!("fixtures/bitops-luajit.luac")).unwrap();
    let index = module
        .prototypes()
        .iter()
        .position(|p| p.instructions().iter().any(|i| i.code() == Code::LjBnot))
        .unwrap();
    let f = module.decode_function(index).unwrap();
    let mut e = Environment::new(&[float(7.0), float(2.0)]);
    let mut at = f.code_base();
    let mut returned = false;
    for _ in 0..64 {
        let insn = f.instruction_at(at).unwrap();
        if matches!(
            insn.route(),
            LuaRoute::Frame(architectura::lua::calls::CallRoute::Return)
        ) {
            returned = true;
            let first = insn.instruction().a().unwrap() as usize;
            for (i, expected) in [-8.0, 2.0, 7.0, 5.0, 28.0, 1.0].into_iter().enumerate() {
                assert_double(e.get(first + i), expected);
            }
            break;
        }
        assert!(!matches!(
            insn.route(),
            LuaRoute::Runtime | LuaRoute::RuntimeContinue
        ));
        let control = execute(insn, &mut e).unwrap();
        at = destination(&control, insn.next_address());
    }
    assert!(returned);
    assert!(e.runtime_calls.is_empty());
}

fn exact_integer_double_order(integer: i64, bits: u64) -> Option<std::cmp::Ordering> {
    use std::cmp::Ordering;
    let negative = bits >> 63 != 0;
    let exponent = (bits >> 52) & 0x7ff;
    let fraction = bits & ((1u64 << 52) - 1);
    if exponent == 0x7ff {
        return if fraction != 0 {
            None
        } else {
            Some(if negative {
                Ordering::Greater
            } else {
                Ordering::Less
            })
        };
    }
    let (mantissa, power) = if exponent == 0 {
        (fraction, -1074)
    } else {
        (fraction | (1u64 << 52), exponent as i32 - 1023 - 52)
    };
    if mantissa == 0 {
        return Some(integer.cmp(&0));
    }
    if (integer < 0) != negative {
        return Some(if integer < 0 {
            Ordering::Less
        } else {
            Ordering::Greater
        });
    }
    let magnitude = u128::from(integer.unsigned_abs());
    // Independent oracle: compare the exact dyadic rational encoded by the
    // double against the integer with u128 arithmetic. No FP conversion.
    let order = if power >= 64 {
        Ordering::Less
    } else if power >= 0 {
        magnitude.cmp(&(u128::from(mantissa) << power))
    } else if power <= -64 {
        if magnitude == 0 {
            Ordering::Less
        } else {
            Ordering::Greater
        }
    } else {
        (magnitude << -power).cmp(&u128::from(mantissa))
    };
    Some(if negative { order.reverse() } else { order })
}

#[test]
fn mixed_comparisons_match_exact_dyadic_order_at_boundaries_and_random_bit_patterns() {
    use std::cmp::Ordering;
    let integers = [
        i64::MIN,
        i64::MIN + 1,
        i64::MAX - 1,
        i64::MAX,
        -9007199254740993,
        -9007199254740992,
        9007199254740992,
        9007199254740993,
        -3,
        -2,
        -1,
        0,
        1,
        2,
        3,
    ];
    let floats = [
        0,
        1,
        0x8000_0000_0000_0000,
        0x8000_0000_0000_0001,
        0x3ff0_0000_0000_0000,
        0x4004_0000_0000_0000,
        0xc004_0000_0000_0000,
        0x4340_0000_0000_0000,
        0x4340_0000_0000_0001,
        0xc340_0000_0000_0000,
        0x43df_ffff_ffff_ffff,
        0x43e0_0000_0000_0000,
        0xc3df_ffff_ffff_ffff,
        0xc3e0_0000_0000_0000,
        0xc3e0_0000_0000_0001,
        0x7fef_ffff_ffff_ffff,
        0xffef_ffff_ffff_ffff,
        0x7ff0_0000_0000_0000,
        0xfff0_0000_0000_0000,
        0x7ff8_0000_0000_0000,
        0x7ff0_0000_0000_0001,
        0xfff8_0000_0000_0001,
    ];
    let mut pairs: Vec<_> = integers
        .into_iter()
        .flat_map(|i| floats.into_iter().map(move |f| (i, f)))
        .collect();
    let mut seed = 0x805b_6af9_c301_ae17u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for _ in 0..256 {
        pairs.push((next() as i64, next()));
    }
    for version in [Version::Lua53, Version::Lua54] {
        for code in [Code::Eq, Code::Lt, Code::Le] {
            for expected in [false, true] {
                let f = compare_function(version, code, expected);
                for &(integer_value, float_bits) in &pairs {
                    for reversed in [false, true] {
                        let order = exact_integer_double_order(integer_value, float_bits)
                            .map(|o| if reversed { o.reverse() } else { o });
                        let result = match code {
                            Code::Eq => order == Some(Ordering::Equal),
                            Code::Lt => order == Some(Ordering::Less),
                            Code::Le => matches!(order, Some(Ordering::Less | Ordering::Equal)),
                            _ => unreachable!(),
                        };
                        let (mut left, mut right) =
                            (integer(integer_value), FLOAT_TAG | u128::from(float_bits));
                        if reversed {
                            std::mem::swap(&mut left, &mut right);
                        }
                        let mut e = Environment::new(&[integer(33), left, right]);
                        assert_eq!(run_compare(&f, &mut e),
                            if result == expected { 0x1004 } else { 0x1008 },
                            "{version:?} {code:?} {integer_value} {float_bits:#x} reversed={reversed}");
                        assert!(e.runtime_calls.is_empty());
                        assert_eq!(e.get(0), integer(33));
                        let requests: Vec<_> = e
                            .events
                            .iter()
                            .filter_map(|event| match event {
                                ScalarEvent::Fp(r) => Some(r.clone()),
                                ScalarEvent::Store(_) => None,
                            })
                            .collect();
                        assert_eq!(
                            requests,
                            comparison_fp_tests::expected_requests(version, code, left, right)
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn lua54_immediate_comparisons_use_signed_bias_and_ordered_relations() {
    let version = Version::Lua54;
    for (code, source, immediate, result) in [
        (Code::Eqi, integer(-2), -2, true),
        (Code::Eqi, float(-2.0), -2, true),
        (Code::Lti, integer(-3), -2, true),
        (Code::Lei, float(-1.5), -2, false),
        (Code::Gti, integer(-1), -2, true),
        (Code::Gei, float(-2.0), -2, true),
        (Code::Gei, float(f64::NAN), -2, false),
        (Code::Gti, float(f64::NAN), -2, false),
    ] {
        for expected in [false, true] {
            let f = decode(
                version,
                &[
                    word(version, code, &[1, immediate + 127, 0, i64::from(expected)]),
                    word(version, Code::Jmp, &[0]),
                    ret(version),
                ],
            );
            let mut e = Environment::new(&[integer(33), source]);
            assert_eq!(
                run_compare(&f, &mut e),
                if result == expected { 0x1004 } else { 0x1008 },
                "{code:?}"
            );
        }
    }
}

#[test]
fn comparison_runtime_fallback_preserves_original_context_and_both_continuations() {
    for &version in Version::ALL {
        let f = compare_function(
            version,
            if version.is_luajit() {
                Code::LjIslt
            } else {
                Code::Lt
            },
            true,
        );
        for predicate in [false, true] {
            let mut e = Environment::new(&[integer(33), 12u128 << 64, float(1.0)]);
            e.runtime_predicate = Some(predicate);
            let control = execute(&f.instructions()[0], &mut e).unwrap();
            let fallback = f.instruction_at(destination(&control, 0)).unwrap();
            assert_eq!(fallback.route(), LuaRoute::ObjectCompareGuard);
            let control = execute(fallback, &mut e).unwrap();
            let fallback = f.instruction_at(destination(&control, 0)).unwrap();
            assert_eq!(fallback.route(), LuaRoute::RuntimeBranchContinue);
            let control = execute(fallback, &mut e).unwrap();
            assert_eq!(
                destination(&control, fallback.next_address()),
                if predicate { 0x1008 } else { 0x1004 }
            );
            assert_eq!(e.runtime_calls.len(), 1);
            let args = &e.runtime_calls[0];
            assert_eq!(args[0].low_u64(), 0x2000);
            assert_eq!(args[1].low_u64(), mode_for_version(version).0 as u64);
            assert_eq!(args[3].low_u64(), 0x1000);
            assert_eq!(
                args[4].low_u64(),
                u64::from(f.instructions()[0].instruction().word())
            );
            assert_eq!(e.get(0), integer(33));
        }
        let lifted = lift_decoded_function_cfg(f, &ResourceLimits::STANDARD).unwrap();
        assert_eq!(
            lifted.outcome.function.completion(),
            architectura::ir::Completion::Complete
        );
    }
}

#[test]
fn compiler_constant_pools_preserve_numbers_and_binary_strings() {
    for bytes in [
        include_bytes!("fixtures/numbers51.luac").as_slice(),
        include_bytes!("fixtures/numbers52.luac").as_slice(),
        include_bytes!("fixtures/numbers53.luac").as_slice(),
        include_bytes!("fixtures/numbers54.luac").as_slice(),
        include_bytes!("fixtures/numbers-luajit.luac").as_slice(),
    ] {
        let m = LuaModule::parse(bytes).unwrap();
        let pool = m.constants(m.root_index()).unwrap();
        assert!(pool.values.iter().chain(&pool.numbers).any(|c| c
            == &LuaConstant::Number {
                bits: 1.25f64.to_bits(),
                width: 64
            }));
        assert!(pool
            .values
            .iter()
            .any(|c| c == &LuaConstant::String(b"short")));
        assert!(pool
            .values
            .iter()
            .any(|c| matches!(c, LuaConstant::String(s) if s.len() > 255)));
        let f = m.decode_function(m.root_index()).unwrap();
        for insn in f.original_instructions().filter(|i| {
            matches!(
                i.opcode(),
                Code::Loadk | Code::Loadkx | Code::LjKnum | Code::LjKshort
            ) && i.route() == LuaRoute::Constant
        }) {
            let mut e = Environment::new(&[0; 16]);
            execute(insn, &mut e).unwrap();
            assert!(matches!(&insn.operands()[1], OperandView::Immediate(v) if v.bits() == 128));
        }
    }
}

#[test]
fn numeric_constant_comparisons_resolve_dialect_specific_pool_operands() {
    for fixture in [
        include_bytes!("fixtures/numbers51.luac").as_slice(),
        include_bytes!("fixtures/numbers52.luac").as_slice(),
        include_bytes!("fixtures/numbers53.luac").as_slice(),
        include_bytes!("fixtures/numbers54.luac").as_slice(),
        include_bytes!("fixtures/numbers-luajit.luac").as_slice(),
    ] {
        let mut bytes = fixture.to_vec();
        let module = LuaModule::parse(&bytes).unwrap();
        let version = module.header().version;
        let root = module.root_index();
        let base = module.prototypes()[root].code_offset()
            + 4 * usize::from(version == Version::Lua54 && module.prototypes()[root].is_vararg);
        let pool = module.constants(root).unwrap();
        let constants = if version.is_luajit() {
            &pool.numbers
        } else {
            &pool.values
        };
        let index = constants
            .iter()
            .position(|c| {
                *c == LuaConstant::Number {
                    bits: 1.25f64.to_bits(),
                    width: 64,
                }
            })
            .unwrap() as i64;
        for reversed in [false, true] {
            let (code, fields, jump) = if version.is_luajit() {
                (
                    if reversed {
                        Code::LjIsnen
                    } else {
                        Code::LjIseqn
                    },
                    vec![1, index],
                    word(version, Code::LjJmp, &[0, 0]),
                )
            } else if version == Version::Lua54 {
                (
                    Code::Eqk,
                    vec![1, index, 0, 1],
                    word(version, Code::Jmp, &[0]),
                )
            } else {
                let (left, right) = if reversed {
                    (256 + index, 1)
                } else {
                    (1, 256 + index)
                };
                (
                    Code::Eq,
                    vec![1, left, right],
                    word(version, Code::Jmp, &[0, 0]),
                )
            };
            bytes[base..base + 4].copy_from_slice(&word(version, code, &fields).to_le_bytes());
            bytes[base + 4..base + 8].copy_from_slice(&jump.to_le_bytes());
            let module = LuaModule::parse(&bytes).unwrap();
            let f = module.decode_function(root).unwrap();
            for equal in [false, true] {
                let mut e = Environment::new(&[integer(33), float(if equal { 1.25 } else { 2.5 })]);
                let expected = equal != (version.is_luajit() && reversed);
                assert_eq!(
                    run_compare(&f, &mut e),
                    base as u64 + if expected { 4 } else { 8 }
                );
                assert_eq!(e.get(0), integer(33));
            }
            if matches!(version, Version::Lua53 | Version::Lua54) {
                let mut e = Environment::new(&[integer(33), integer(1)]);
                assert_eq!(run_compare(&f, &mut e), base as u64 + 8);
                let (a, b) = if reversed && version == Version::Lua53 {
                    (float(1.25), integer(1))
                } else {
                    (integer(1), float(1.25))
                };
                let requests: Vec<_> = e
                    .events
                    .iter()
                    .filter_map(|event| match event {
                        ScalarEvent::Fp(r) => Some(r.clone()),
                        ScalarEvent::Store(_) => None,
                    })
                    .collect();
                assert_eq!(
                    requests,
                    comparison_fp_tests::expected_requests(version, Code::Eq, a, b)
                );
            }
            let lifted = lift_function_cfg(&module, root, &ResourceLimits::STANDARD).unwrap();
            assert_eq!(
                lifted.outcome.function.completion(),
                architectura::ir::Completion::Complete
            );
        }
    }
}

#[test]
fn synthetic_steps_obey_decode_limits_and_map_to_the_source_operation() {
    let version = Version::Lua53;
    let words = [word(version, Code::Add, &[0, 1, 2]), ret(version)];
    let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    for limits in [
        ResourceLimits {
            decode_rows: 2,
            ..ResourceLimits::STANDARD
        },
        ResourceLimits {
            decode_rows: 8,
            ..ResourceLimits::STANDARD
        },
        ResourceLimits {
            instruction_operands: 7,
            ..ResourceLimits::STANDARD
        },
    ] {
        assert!(matches!(
            LuaFunction::decode_at_with_limits(
                version,
                Endianness::Little,
                0x1000,
                &bytes,
                &limits
            ),
            Err(LuaDecodeError::Limit(_))
        ));
    }
    let f = decode(version, &words);
    assert_eq!(f.original_instructions().count(), 2);
    assert_eq!(f.code_len(), 8);
    assert_eq!(f.modeled_byte_len(), 48);
    LuaFunction::decode_at_with_limits(
        version,
        Endianness::Little,
        0x1000,
        &bytes,
        &ResourceLimits {
            decode_rows: 12,
            ..ResourceLimits::STANDARD
        },
    )
    .unwrap();
    for i in f.instructions().iter().filter(|i| i.is_synthetic()) {
        assert_eq!(i.origin_address(), 0x1000);
        assert!(f.synthetic_range().contains(&i.address()));
    }
}

#[test]
fn luajit_gc_constants_resolve_child_indices_and_validate_numeric_indices() {
    let bytes = include_bytes!("fixtures/common-luajit.luac");
    let m = LuaModule::parse(bytes).unwrap();
    assert!(m
        .constants(m.root_index())
        .unwrap()
        .values
        .iter()
        .any(|c| matches!(c, LuaConstant::Prototype(i) if *i < m.prototypes().len())));
    let bytes = include_bytes!("fixtures/numbers-luajit.luac");
    let m = LuaModule::parse(bytes).unwrap();
    let version = m.header().version;
    let root = m.root_index();
    let mut chunk = m.chunk().clone();
    chunk.prototypes_mut()[root].instructions_mut()[0] =
        flua::decode_word(version, word(version, Code::LjKnum, &[0, 65535]), 0);
    let corrupt = chunk.encode().unwrap();
    assert!(LuaModule::parse(&corrupt)
        .unwrap()
        .decode_function(root)
        .is_err());
}

#[test]
fn typed_constant_inventory_has_finite_admission_budgets() {
    for bytes in [
        include_bytes!("fixtures/numbers54.luac").as_slice(),
        include_bytes!("fixtures/numbers-luajit.luac").as_slice(),
    ] {
        for limits in [
            ResourceLimits {
                decode_rows: 0,
                ..ResourceLimits::STANDARD
            },
            ResourceLimits {
                string_bytes: 3,
                ..ResourceLimits::STANDARD
            },
            ResourceLimits {
                input_bytes: 1,
                ..ResourceLimits::STANDARD
            },
        ] {
            assert!(matches!(
                LuaModule::parse_with_resource_limits(bytes, flua::ChunkLimits::default(), &limits),
                Err(LuaDecodeError::Limit(_))
            ));
        }
    }
}
