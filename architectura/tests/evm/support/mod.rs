//! Concrete execution of lifted EVM instructions through `archsem-ref`.
//!
//! [`Env`] is a reference environment with the EVM's data areas as sparse,
//! zero-filled byte memories, and the opaque intrinsics modeled as a
//! concrete but arbitrary environment: storage and transient storage are
//! real key-value stores, calls succeed and return nothing, and every other
//! opaque value is a deterministic hash of its identity and arguments.
//! That is one possible world, which is all a soundness check needs.

#![allow(dead_code)]

use std::collections::HashMap;

use architectura::evm::{
    evm_profile, lift, EvmInsn, CALLDATA_SPACE, EVM, EVM_MANIFEST, EVM_MSIZE, EVM_RETURNDATASIZE,
    EVM_SP, RETURNDATA_SPACE, STACK_SPACE,
};
use architectura::reference::{
    BitVector, ChoiceEnvironment, EnvironmentError, FloatingPointEnvironment, FloatingPointRequest,
    MemoryEnvironment, OpaqueEnvironment, OpaqueInvocation, ReferenceCompletion, ReferenceEmitter,
    ReferenceEmitterConfig, RegisterEnvironment,
};
use architectura_core::register::RegisterWritePolicy;
use architectura_core::{
    AddrSpace, BinaryMode, ChoiceContext, ChoiceSpec, ControlDestination, ControlGuard,
    ControlTarget, InsnView, LiftCtx, MemoryAccessRequest, MemoryEndian, NoState, RegisterDesc,
};

/// A 256-bit word as four little-endian limbs.
pub type Word = [u64; 4];

pub fn word(value: u64) -> Word {
    [value, 0, 0, 0]
}

pub fn word_from_hex(text: &str) -> Word {
    let text = text.trim_start_matches("0x");
    assert!(text.len() <= 64, "{text} is wider than 256 bits");
    let padded = format!("{text:0>64}");
    let mut limbs = [0; 4];
    for (index, limb) in limbs.iter_mut().enumerate() {
        let start = 64 - 16 * (index + 1);
        *limb = u64::from_str_radix(&padded[start..start + 16], 16).expect("hex word");
    }
    limbs
}

pub fn word_to_hex(word: &Word) -> String {
    let text = format!(
        "{:016x}{:016x}{:016x}{:016x}",
        word[3], word[2], word[1], word[0]
    );
    let trimmed = text.trim_start_matches('0');
    if trimmed.is_empty() {
        "0".to_owned()
    } else {
        trimmed.to_owned()
    }
}

/// A word from 32 big-endian bytes.
pub fn word_from_be(bytes: &[u8]) -> Word {
    let mut limbs = [0; 4];
    for (position, &byte) in bytes.iter().rev().enumerate().take(32) {
        limbs[position / 8] |= u64::from(byte) << (8 * (position % 8));
    }
    limbs
}

fn bits_of(word: &Word) -> BitVector {
    BitVector::from_limbs(256, word).expect("a 256-bit word")
}

fn word_of(value: &BitVector) -> Word {
    let mut limbs = [0; 4];
    for (index, limb) in value.limbs().iter().take(4).enumerate() {
        limbs[index] = *limb;
    }
    limbs
}

fn space_key(space: AddrSpace) -> u32 {
    match space {
        AddrSpace::Data => 0x1_0000,
        AddrSpace::Code => 0x1_0001,
        AddrSpace::Io => 0x1_0002,
        AddrSpace::Vendor(id) => u32::from(id),
        _ => 0x1_ffff,
    }
}

fn mix(mut state: u64, value: u64) -> u64 {
    state ^= value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    state = state.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    state ^= state >> 31;
    state.wrapping_mul(0x94d0_49bb_1331_11eb) ^ (state >> 29)
}

/// Why execution of one instruction ended where it did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Step {
    /// Continue at this address.
    Next(u64),
    /// Normal halting: `STOP`, `RETURN`, `SELFDESTRUCT`.
    Halt,
    /// A trap or guarded fault, by its declared name.
    Fault(String),
}

/// The reference environment.
#[derive(Clone, Default)]
pub struct Env {
    registers: HashMap<(u32, u16), BitVector>,
    memory: HashMap<(u32, u64), u8>,
    storage: HashMap<(bool, Word), Word>,
    /// Seed for the arbitrary parts of the world.
    pub seed: u64,
    /// Opaque identities invoked, in order.
    pub opaques: Vec<String>,
}

impl Env {
    pub fn new(seed: u64) -> Self {
        let mut env = Self {
            seed,
            ..Self::default()
        };
        env.set_reg(EVM_SP, 0);
        env.set_reg(EVM_MSIZE, 0);
        env.set_reg(EVM_RETURNDATASIZE, 0);
        env
    }

    pub fn set_reg(&mut self, register: RegisterDesc, value: u64) {
        self.registers.insert(
            (register.id.cid, register.bits),
            BitVector::from_u64(value, register.bits).expect("register width"),
        );
    }

    pub fn set_reg_word(&mut self, register: RegisterDesc, value: &Word) {
        let bits = BitVector::from_limbs(256, value)
            .and_then(|value| value.truncate(register.bits))
            .expect("register width");
        self.registers
            .insert((register.id.cid, register.bits), bits);
    }

    pub fn reg(&self, register: RegisterDesc) -> u64 {
        self.registers
            .get(&(register.id.cid, register.bits))
            .map_or(0, BitVector::low_u64)
    }

    pub fn sp(&self) -> u64 {
        self.reg(EVM_SP)
    }

    fn write_bytes(&mut self, space: AddrSpace, address: u64, bytes: &[u8]) {
        for (index, &byte) in bytes.iter().enumerate() {
            self.memory
                .insert((space_key(space), address.wrapping_add(index as u64)), byte);
        }
    }

    fn read_bytes(&self, space: AddrSpace, address: u64, count: usize) -> Vec<u8> {
        (0..count)
            .map(|index| {
                self.memory
                    .get(&(space_key(space), address.wrapping_add(index as u64)))
                    .copied()
                    .unwrap_or(0)
            })
            .collect()
    }

    /// The stack, bottom first.
    pub fn stack(&self) -> Vec<Word> {
        (0..self.sp()).map(|index| self.stack_word(index)).collect()
    }

    /// The word at `index` from the bottom.
    pub fn stack_word(&self, index: u64) -> Word {
        word_from_be(&self.read_bytes(STACK_SPACE, index * 32, 32))
    }

    /// Replaces the stack with `words`, bottom first.
    pub fn set_stack(&mut self, words: &[Word]) {
        for (index, word) in words.iter().enumerate() {
            let mut bytes = [0_u8; 32];
            for (position, byte) in bytes.iter_mut().rev().enumerate() {
                *byte = (word[position / 8] >> (8 * (position % 8))) as u8;
            }
            self.write_bytes(STACK_SPACE, index as u64 * 32, &bytes);
        }
        self.set_reg(EVM_SP, words.len() as u64);
    }

    pub fn memory(&self, address: u64, count: usize) -> Vec<u8> {
        self.read_bytes(AddrSpace::Data, address, count)
    }

    pub fn write_space(&mut self, space: AddrSpace, address: u64, bytes: &[u8]) {
        self.write_bytes(space, address, bytes);
    }

    fn arbitrary(&self, identity: &str, arguments: &[BitVector], output: usize) -> Word {
        let mut state = mix(self.seed, output as u64);
        for byte in identity.bytes() {
            state = mix(state, u64::from(byte));
        }
        for argument in arguments {
            for &limb in argument.limbs() {
                state = mix(state, limb);
            }
        }
        [state, mix(state, 1), mix(state, 2), mix(state, 3)]
    }
}

impl RegisterEnvironment for Env {
    fn read_register(&mut self, register: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        if let Some(value) = self.registers.get(&(register.id.cid, register.bits)) {
            return Ok(value.clone());
        }
        // An unset context register holds an arbitrary, fixed value.
        let word = self.arbitrary("register", &[], register.id.cid as usize);
        let value = bits_of(&word)
            .truncate(register.bits)
            .map_err(|error| EnvironmentError::failure("register", error.to_string()))?;
        self.registers
            .insert((register.id.cid, register.bits), value.clone());
        Ok(value)
    }

    fn write_register(
        &mut self,
        register: RegisterDesc,
        value: &BitVector,
        _policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        Ok(self
            .registers
            .insert((register.id.cid, register.bits), value.clone()))
    }
}

impl MemoryEnvironment for Env {
    fn load_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        let count = usize::from(request.data_width_bits / 8);
        let bytes = self.read_bytes(request.address_space, address.low_u64(), count);
        let mut limbs = vec![0_u64; count.div_ceil(8)];
        for (index, &byte) in bytes.iter().enumerate() {
            // Big-endian: the first byte is the most significant.
            let position = match request.endian {
                MemoryEndian::Little => index,
                _ => count - 1 - index,
            };
            limbs[position / 8] |= u64::from(byte) << (8 * (position % 8));
        }
        BitVector::from_limbs(request.data_width_bits, &limbs)
            .map_err(|error| EnvironmentError::failure("memory read", error.to_string()))
    }

    fn store_memory(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        let count = usize::from(request.data_width_bits / 8);
        let mut bytes = vec![0_u8; count];
        for (index, byte) in bytes.iter_mut().enumerate() {
            let position = match request.endian {
                MemoryEndian::Little => index,
                _ => count - 1 - index,
            };
            *byte = (value.limbs()[position / 8] >> (8 * (position % 8))) as u8;
        }
        self.write_bytes(request.address_space, address.low_u64(), &bytes);
        Ok(None)
    }
}

impl ChoiceEnvironment for Env {
    fn choose(
        &mut self,
        _spec: ChoiceSpec,
        _context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        Err(EnvironmentError::unsupported(
            "choice",
            "no EVM route makes a choice",
        ))
    }
}

impl OpaqueEnvironment for Env {
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        let identity = invocation.descriptor.identity.name.clone();
        self.opaques.push(identity.clone());
        let arguments = invocation.arguments;
        let key = |index: usize| word_of(&arguments[index]);
        let outputs: Vec<Word> = match identity.as_str() {
            "evm.sload" | "evm.tload" => {
                let transient = identity == "evm.tload";
                let value = self
                    .storage
                    .get(&(transient, key(0)))
                    .copied()
                    .unwrap_or_else(|| self.arbitrary(&identity, arguments, 0));
                vec![value]
            }
            "evm.sstore" | "evm.tstore" => {
                let transient = identity == "evm.tstore";
                self.storage.insert((transient, key(0)), key(1));
                vec![]
            }
            "evm.calldataload" => {
                // Call data past its end reads as zeros.
                let offset = key(0);
                let bytes = if offset[1..].iter().all(|&limb| limb == 0) {
                    self.read_bytes(CALLDATA_SPACE, offset[0], 32)
                } else {
                    vec![0; 32]
                };
                vec![word_from_be(&bytes)]
            }
            "evm.calldatacopy" | "evm.codecopy" | "evm.returndatacopy" | "evm.mcopy" => {
                let source_space = match identity.as_str() {
                    "evm.calldatacopy" => CALLDATA_SPACE,
                    "evm.codecopy" => AddrSpace::Code,
                    "evm.returndatacopy" => RETURNDATA_SPACE,
                    _ => AddrSpace::Data,
                };
                let destination = arguments[0].low_u64();
                let offset = key(1);
                let size = arguments[2].low_u64() as usize;
                let bytes = if offset[1..].iter().all(|&limb| limb == 0) {
                    self.read_bytes(source_space, offset[0], size)
                } else {
                    vec![0; size]
                };
                self.write_bytes(AddrSpace::Data, destination, &bytes);
                vec![]
            }
            "evm.keccak256" => {
                let bytes = self.read_bytes(
                    AddrSpace::Data,
                    arguments[0].low_u64(),
                    arguments[1].low_u64() as usize,
                );
                let mut state = mix(self.seed, bytes.len() as u64);
                for byte in bytes {
                    state = mix(state, u64::from(byte));
                }
                vec![[state, mix(state, 1), mix(state, 2), mix(state, 3)]]
            }
            "evm.call" | "evm.callcode" | "evm.delegatecall" | "evm.staticcall" => {
                // The call succeeds and returns no data.
                vec![word(1), word(0)]
            }
            "evm.create" | "evm.create2" => {
                let address = self.arbitrary(&identity, arguments, 0);
                vec![
                    [address[0], address[1], address[2] & 0xffff_ffff, 0],
                    word(0),
                ]
            }
            _ => (0..invocation.descriptor.outputs.len())
                .map(|output| self.arbitrary(&identity, arguments, output))
                .collect(),
        };
        outputs
            .iter()
            .map(|word| Ok(bits_of(word)))
            .collect::<Result<Vec<_>, EnvironmentError>>()
    }
}

impl FloatingPointEnvironment for Env {
    fn evaluate_fp(
        &mut self,
        _request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        Err(EnvironmentError::unsupported(
            "floating point",
            "the EVM has none",
        ))
    }
}

/// Execute without discarding the ordered observations or fault state.
pub fn execute(env: &mut Env, insn: &EvmInsn) -> architectura::reference::ReferenceExecution {
    let mut emitter = ReferenceEmitter::new(env, ReferenceEmitterConfig::default());
    let mut state = NoState;
    let control = {
        let mut context = LiftCtx {
            emitter: &mut emitter,
            arch: &EVM_MANIFEST,
            mode: EVM,
            profile: evm_profile(),
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };
        lift(&mut context, insn)
    };
    emitter.finish_vm(control)
}

/// Executes one instruction on `env` and says where control goes.
pub fn step(env: &mut Env, insn: &EvmInsn) -> Step {
    match execute(env, insn).completion {
        Ok(ReferenceCompletion::Control(control)) => {
            let edges = control.edges().expect("an EVM route transfers by edges");
            let mut default = None;
            for successor in edges.successors() {
                let taken = match successor.guard() {
                    ControlGuard::Always => true,
                    ControlGuard::When(value) => value.limbs().iter().any(|&limb| limb != 0),
                    ControlGuard::Unless(value) => value.limbs().iter().all(|&limb| limb == 0),
                    ControlGuard::SelectorEquals { selector, value } => {
                        let wanted = value.limbs();
                        selector
                            .limbs()
                            .iter()
                            .zip(wanted.iter().chain(std::iter::repeat(&0)))
                            .all(|(a, b)| a == b)
                    }
                    ControlGuard::SelectorDefault { .. } => {
                        default = Some(successor.destination().clone());
                        false
                    }
                    other => panic!("{}: unexpected guard {other:?}", insn.route()),
                };
                if taken {
                    return destination(successor.destination(), insn);
                }
            }
            destination(
                &default.expect("an unmatched switch takes its default"),
                insn,
            )
        }
        Ok(ReferenceCompletion::ArchitecturalExit(exit)) => Step::Fault(exit.kind.name.to_string()),
        Ok(other) => panic!("{}: unexpected completion {other:?}", insn.route()),
        Err(error) => panic!("{} at 0x{:x}: {error}", insn.route(), insn.address()),
    }
}

fn destination(destination: &ControlDestination<ControlTarget<BitVector>>, insn: &EvmInsn) -> Step {
    match destination {
        ControlDestination::Target(ControlTarget::NextInstruction) => {
            Step::Next(insn.next_address())
        }
        ControlDestination::Target(ControlTarget::Direct(address)) => Step::Next(*address),
        ControlDestination::Stop(_) => Step::Halt,
        ControlDestination::Trap(trap) => Step::Fault(trap.kind().name.to_string()),
        other => panic!("{}: unexpected destination {other:?}", insn.route()),
    }
}
