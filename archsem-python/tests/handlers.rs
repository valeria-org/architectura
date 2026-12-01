use std::collections::BTreeMap;

use archsem_core::*;
use archsem_python::*;
use archsem_ref::*;
use StackSlot::{Null, Object, Unknown};

const IP: u64 = 0x1000;
const ERROR: u64 = 0xf000;
const LOCALS: u64 = 0x2000;
const STACK: u64 = LOCALS + 8 * 4;

fn frame(stack: &[StackSlot]) -> FrameContext<'_> {
    FrameContext {
        localsplus_count: 4,
        stack_capacity: 16,
        stack,
        call: None,
        error_target: ERROR,
    }
}

fn call_frame(stack: &[StackSlot], argc: u32) -> FrameContext<'_> {
    FrameContext {
        call: Some(PreparedVectorcall { precall_argc: argc }),
        ..frame(stack)
    }
}

fn bits(v: u64) -> BitVector {
    BitVector::from_u64(v, 64).unwrap()
}

#[test]
fn source_and_generated_module_agree() {
    let source = include_str!("../../semantics/python/handlers.asem");
    let generated = archsem_lang::compile_to_rust("handlers.asem", source)
        .unwrap_or_else(|e| panic!("{}", e.render()));
    let checked = include_str!("../src/generated/handlers_programs.rs");
    assert_eq!(
        generated.replace("\r\n", "\n"),
        checked.replace("\r\n", "\n")
    );
}

#[test]
fn normalizer_preserves_prefix_and_cache_boundaries() {
    let large = FrameContext {
        localsplus_count: 257,
        ..frame(&[])
    };
    let i = decode_3119(&[144, 1, 124, 0, 124, 1], IP, large).unwrap();
    assert_eq!(i.handler(), Handler::LoadFast { index: 256 });
    assert_eq!(
        (i.address(), i.opcode_address(), i.next_address()),
        (IP, IP + 2, IP + 4)
    );
    for selector in 0..26 {
        let i = decode_3119(&[122, selector, 0, 0], IP, frame(&[Object, Object])).unwrap();
        let Handler::BinaryOp {
            operation,
            in_place,
        } = i.handler()
        else {
            panic!()
        };
        assert_eq!((operation as u8, in_place), (selector % 13, selector >= 13));
        assert_eq!(i.next_address(), IP + 4);
    }
    let i = decode_3119(
        &[171, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        IP,
        call_frame(&[Object, Object], 0),
    )
    .unwrap();
    assert_eq!(
        i.handler(),
        Handler::Call {
            argc: 0,
            implicit_self: true
        }
    );
    assert_eq!(i.next_address(), IP + 10);
}

#[test]
fn unsupported_encodings_and_missing_context_are_not_lifted() {
    use DecodeError::*;
    let s = &[Object, Object];
    let call = &[171, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    for (bytes, context, error) in [
        (&[0, 0][..], frame(s), UnsupportedOpcode(0)), // CACHE is not a handler
        (&[5, 0], frame(s), UnsupportedOpcode(5)),     // BINARY_OP_ADD_INT
        (&[172, 0], frame(s), UnsupportedOpcode(172)), // KW_NAMES
        (&[144, 1, 124], frame(s), Truncated),
        (
            &[144, 0, 144, 0, 144, 0, 144, 0],
            frame(s),
            ArgumentOverflow,
        ),
        (
            &[144, 128, 144, 0, 144, 0, 124, 0],
            frame(s),
            ArgumentOverflow,
        ),
        (&[124, 4], frame(s), BadLocal(4)),
        (&[122, 26, 0, 0], frame(s), BadBinarySelector(26)),
        (&[122, 0, 0], frame(s), Truncated),
        (&[122, 0, 0, 1], frame(s), NonBaselineCache),
        (&[122, 0, 0, 0], frame(&[Object, Unknown]), StackShape),
        (&[122, 0, 0, 0], frame(&[Null, Object]), StackShape),
        (call, frame(s), CallContext),
        (call, call_frame(s, 1), CallContext),
        (call, call_frame(&[Unknown, Object], 0), StackShape),
        (call, call_frame(&[Object, Null], 0), StackShape),
        (call, call_frame(&[Object], 0), StackShape),
        (&call[..8], call_frame(s, 0), Truncated),
    ] {
        assert_eq!(decode_3119(bytes, IP, context).unwrap_err(), error);
    }
    assert_eq!(
        decode_3119(&[124, 0], IP + 1, frame(s)).unwrap_err(),
        Unaligned
    );
    assert_eq!(
        decode_3119(&[124, 0], u64::MAX - 1, frame(s)).unwrap_err(),
        AddressOverflow
    );
}

/// A protocol probe, not a Python implementation. The test supplies the
/// callee's new-reference result (or error), counts actual owners, and runs
/// a final-release observer inside DECREF, before control returns to Asem.
#[derive(Debug, PartialEq, Eq)]
enum Event {
    Inc(u64),
    Unbound(u64),
    Binary(u64, u64, u64),
    Call(u64, Vec<u64>),
    Drop(u64, u64),
    Finalize(u64, bool),
    Store(u64, u64),
    Poll,
}

#[derive(Default)]
struct Host {
    state: ConcreteEnvironment,
    owners: BTreeMap<u64, usize>,
    events: Vec<Event>,
    result: u64,
    pending_failure: bool,
    error: bool,
}

impl Host {
    fn new(stack: &[u64]) -> Self {
        let mut h = Self::default();
        h.state.set_register(PY_LOCALS, bits(LOCALS)).unwrap();
        h.state
            .set_register(PY_SP, bits(STACK + 8 * stack.len() as u64))
            .unwrap();
        for (i, &obj) in stack.iter().enumerate() {
            h.slot(STACK + i as u64 * 8, obj);
        }
        h
    }
    fn slot(&mut self, addr: u64, obj: u64) {
        self.state
            .initialize_memory_bytes(AddrSpace::Data, &bits(addr), &obj.to_le_bytes())
            .unwrap();
        if obj != 0 {
            *self.owners.entry(obj).or_default() += 1;
        }
    }
    fn word(&self, addr: u64) -> u64 {
        u64::from_le_bytes(std::array::from_fn(|i| {
            self.state
                .memory_byte(AddrSpace::Data, &bits(addr + i as u64))
                .unwrap()
        }))
    }
    fn sp(&self) -> u64 {
        self.state.register(PY_SP).unwrap().low_u64()
    }
    fn new_reference(&mut self) -> Vec<BitVector> {
        if self.result == 0 {
            self.error = true;
        } else {
            *self.owners.entry(self.result).or_default() += 1;
        }
        vec![bits(self.result)]
    }
}

impl RegisterEnvironment for Host {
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
impl MemoryEnvironment for Host {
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
        self.events.push(Event::Store(a.low_u64(), v.low_u64()));
        self.state.store_memory(a, v, r)
    }
}
impl ChoiceEnvironment for Host {
    fn choose(&mut self, s: ChoiceSpec, c: ChoiceContext) -> Result<BitVector, EnvironmentError> {
        self.state.choose(s, c)
    }
}
impl FloatingPointEnvironment for Host {
    fn evaluate_fp(&mut self, r: &FloatingPointRequest) -> Result<BitVector, EnvironmentError> {
        self.state.evaluate_fp(r)
    }
}
impl OpaqueEnvironment for Host {
    fn invoke_opaque(
        &mut self,
        i: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        assert_eq!(i.descriptor.identity.revision, 0);
        let a = |n: usize| i.arguments[n].low_u64();
        assert_eq!(a(0), LOCALS);
        assert_eq!(a(1), self.state.register(PY_LASTI).unwrap().low_u64());
        assert_eq!(a(2), self.sp());
        match i.descriptor.identity.name.as_str() {
            "cpython.3119.own_fast" => {
                if a(4) == 0 {
                    self.error = true;
                    self.events.push(Event::Unbound(a(3)));
                } else {
                    *self.owners.get_mut(&a(4)).unwrap() += 1;
                    self.events.push(Event::Inc(a(4)));
                }
            }
            "cpython.3119.binary" => {
                self.events.push(Event::Binary(a(3), a(4), a(5)));
                return Ok(self.new_reference());
            }
            "cpython.3119.vectorcall" => {
                let args = (0..a(5)).map(|j| self.word(a(4) + j * 8)).collect();
                self.events.push(Event::Call(a(3), args));
                return Ok(self.new_reference());
            }
            "cpython.3119.decref" => {
                self.events.push(Event::Drop(a(3), self.sp()));
                let n = self.owners.get_mut(&a(3)).unwrap();
                *n -= 1;
                if *n == 0 {
                    self.events.push(Event::Finalize(a(3), self.error));
                }
            }
            "cpython.3119.pending_after_success" => {
                if a(3) != 0 {
                    self.events.push(Event::Poll);
                    self.error = self.pending_failure;
                }
                return Ok(vec![BitVector::from_u64(
                    u64::from(a(3) != 0 && self.pending_failure),
                    1,
                )
                .unwrap()]);
            }
            id => panic!("unexpected service {id}"),
        }
        Ok(Vec::new())
    }
}

fn run(host: &mut Host, bytes: &[u8], frame: FrameContext<'_>) -> u64 {
    let i = decode_3119(bytes, IP, frame).unwrap();
    let mut emitter = ReferenceEmitter::new(host, ReferenceEmitterConfig::default());
    let control = lift(
        &mut LiftCtx {
            emitter: &mut emitter,
            arch: &PYTHON_MANIFEST,
            mode: PYTHON_3119,
            profile: ModeProfile::flat(64),
            insn_va: i.address(),
            next_va: i.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        },
        &i,
    );
    let execution = emitter.finish_vm(control);
    let ReferenceCompletion::Control(c) = execution.completion.unwrap() else {
        panic!("expected control edges")
    };
    for edge in c.edges().unwrap().successors() {
        if match edge.guard() {
            ControlGuard::When(v) => v.low_u64() != 0,
            ControlGuard::Unless(v) => v.low_u64() == 0,
            ControlGuard::Always => true,
            guard => panic!("unexpected guard {guard:?}"),
        } {
            return match edge.destination() {
                ControlDestination::Target(ControlTarget::NextInstruction) => i.next_address(),
                ControlDestination::Target(ControlTarget::Direct(va)) => *va,
                other => panic!("unexpected target {other:?}"),
            };
        }
    }
    panic!("no selected edge")
}

#[test]
fn load_fast_borrows_then_acquires_or_raises_without_pushing() {
    for value in [0, 42] {
        let mut host = Host::new(&[]);
        host.slot(LOCALS + 8, value);
        let next = run(&mut host, &[144, 0, 124, 1], frame(&[]));
        assert_eq!(host.state.register(PY_LASTI).unwrap().low_u64(), IP + 2);
        if value == 0 {
            assert_eq!((next, host.sp(), host.error), (ERROR, STACK, true));
            assert_eq!(host.events, [Event::Unbound(1)]);
        } else {
            assert_eq!((next, host.sp(), host.owners[&42]), (IP + 4, STACK + 8, 2));
            assert_eq!(host.events, [Event::Inc(42), Event::Store(STACK, 42)]);
        }
    }
}

#[test]
fn binary_drops_left_then_right_before_publishing_even_on_error() {
    use Event::*;
    for result in [0, 20] {
        // success aliases rhs but owns a new reference
        let mut host = Host::new(&[10, 20]);
        host.result = result;
        let next = run(&mut host, &[122, 23, 0, 0], frame(&[Object, Object]));
        let mut expected = vec![
            Binary(23, 10, 20),
            Drop(10, STACK + 8),
            Finalize(10, result == 0),
            Drop(20, STACK + 8),
        ];
        if result == 0 {
            expected.push(Finalize(20, true));
        }
        expected.push(Store(STACK, result));
        assert_eq!(host.events, expected);
        assert_eq!(next, if result == 0 { ERROR } else { IP + 4 });
        assert_eq!(
            (host.word(STACK), host.sp(), host.error),
            (result, STACK + 8, result == 0)
        );
    }
}

#[test]
fn positional_call_releases_function_then_each_argument_before_result_test() {
    use Event::*;
    let bytes = [171, 2, 0, 0, 0, 0, 0, 0, 0, 0];
    for (result, pending) in [(0, false), (42, false), (42, true)] {
        let mut host = Host::new(&[0, 10, 20, 30]);
        host.result = result;
        host.pending_failure = pending;
        let next = run(
            &mut host,
            &bytes,
            call_frame(&[Null, Object, Object, Object], 2),
        );
        let err = result == 0;
        let mut expected = vec![
            Call(10, vec![20, 30]),
            Drop(10, STACK + 32),
            Finalize(10, err),
            Drop(20, STACK + 16),
            Finalize(20, err),
            Drop(30, STACK + 16),
            Finalize(30, err),
            Store(STACK, result),
        ];
        if !err {
            expected.push(Poll);
        }
        assert_eq!(host.events, expected);
        assert_eq!(next, if err || pending { ERROR } else { IP + 10 });
        assert_eq!(
            (host.word(STACK), host.sp(), host.error),
            (result, STACK + 8, err || pending)
        );
    }
}

#[test]
fn prepared_method_has_self_first_and_no_null_to_decref() {
    use Event::*;
    let mut host = Host::new(&[99, 11, 22, 22]); // alias: self and argument
    host.result = 44;
    let next = run(
        &mut host,
        &[171, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        call_frame(&[Unknown, Object, Object, Object], 1),
    );
    assert_eq!(next, IP + 10);
    assert_eq!(
        host.events,
        [
            Call(11, vec![22, 22]),
            Drop(11, STACK + 32),
            Finalize(11, false),
            Drop(22, STACK + 16),
            Drop(22, STACK + 16),
            Finalize(22, false),
            Store(STACK + 8, 44),
            Poll
        ]
    );
    assert_eq!((host.word(STACK), host.sp()), (99, STACK + 16));
}
