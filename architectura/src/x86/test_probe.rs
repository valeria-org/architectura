//! Test-only concrete emitter. Unlike the recorder it preserves guarded faults
//! and requirements, so explicit-policy routes run end to end; it folds every
//! value it can (seeded registers, byte memory) to check stored images and
//! register results concretely.
use architectura_core::{
    BinOp, ChoiceRequest, CmpOp, FaultKind, IrEmitter, MemoryAccessRequest, OpaqueIntrinsic,
    RegisterDesc, UnOp,
};
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub(crate) struct V {
    pub bits: u16,
    pub known: Option<u128>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Event {
    Load {
        addr: Option<u64>,
        addr_bits: u16,
        bits: u16,
    },
    Store {
        addr: Option<u64>,
        addr_bits: u16,
        bits: u16,
        value: Option<u128>,
    },
    /// A write-permission probe performed (its guard did not fold to zero).
    ProbeWrite {
        addr: Option<u64>,
        addr_bits: u16,
        bits: u16,
    },
    Trap(&'static str),
    Require,
    Choice,
    WriteReg {
        cid: u32,
        bits: u16,
        value: Option<u128>,
    },
    /// An opaque boundary call: identity name and the known value of each
    /// argument.
    Opaque {
        name: String,
        args: Vec<Option<u128>>,
    },
}

#[derive(Default)]
pub(crate) struct Probe {
    pub events: Vec<Event>,
    /// Register values by `cid`, read at any width (low bits).
    pub registers: HashMap<u32, u128>,
    /// Little-endian guest bytes.
    pub memory: HashMap<u64, u8>,
    /// The segmentation model the lift runs under.
    pub segmentation: architectura_core::SegmentationModel,
    /// Guarded faults whose condition folded to one, in emission order.
    pub fired: Vec<&'static str>,
    /// The error code of each fired fault raised with one, in emission order.
    pub fired_codes: Vec<(&'static str, Option<u128>)>,
    /// Act as a native re-emitting backend that leaves CALL/RET stack effects
    /// to the hardware instruction.
    pub native_stack_effects: bool,
    /// Seeded outputs of opaque boundaries, by descriptor identity name
    /// (outputs are unknown when unseeded).
    pub opaque_outputs: HashMap<String, Vec<u128>>,
    /// Every opaque descriptor the lift handed over, in emission order.
    pub opaque_descriptors: Vec<OpaqueIntrinsic>,
    /// Seeded values of keyed (correlated) choices, by choice key; every
    /// other choice is unknown.
    pub keyed_choices: HashMap<u64, u128>,
    /// Lift under [`architectura_core::OpaqueExpansion::CRYPTO`] (the exact
    /// cryptographic routes) instead of the default opaque boundaries.
    pub crypto_expansion: bool,
}

/// Flag-role registers share cids with the GPRs (`CF` = 1 = `RCX`); the probe
/// keeps them apart under this tag.
pub(crate) const FLAG_KEY: u32 = 0x1_0000;

/// The probe's register-map key for `reg`.
pub(crate) fn key(reg: RegisterDesc) -> u32 {
    if reg.id.role == architectura_core::RegisterRole::Flag {
        FLAG_KEY | reg.id.cid
    } else {
        reg.id.cid
    }
}

pub(crate) fn low(value: u128, bits: u16) -> u128 {
    if bits >= 128 {
        value
    } else {
        value & ((1u128 << bits) - 1)
    }
}

fn signed(value: u128, bits: u16) -> i128 {
    let shift = 128 - u32::from(bits);
    ((value << shift) as i128) >> shift
}

impl Probe {
    pub(crate) fn write_memory(&mut self, addr: u64, value: u128, bytes: u64) {
        let value_bytes = value.to_le_bytes();
        for i in 0..bytes {
            let byte = value_bytes.get(i as usize).copied().unwrap_or(0);
            self.memory.insert(addr.wrapping_add(i), byte);
        }
    }
    pub(crate) fn read_memory(&self, addr: u64, bytes: u64) -> Option<u128> {
        (0..bytes).rev().try_fold(0u128, |acc, i| {
            self.memory
                .get(&addr.wrapping_add(i))
                .map(|&b| (acc << 8) | u128::from(b))
        })
    }
    /// Final value written to `cid`, if any write happened.
    pub(crate) fn written(&self, cid: u32) -> Option<Option<u128>> {
        self.events.iter().rev().find_map(|event| match *event {
            Event::WriteReg { cid: c, value, .. } if c == cid => Some(value),
            _ => None,
        })
    }
}

impl IrEmitter for Probe {
    type Value = V;
    fn preserves_guarded_faults(&self) -> bool {
        true
    }
    fn preserves_requirements(&self) -> bool {
        true
    }
    fn segmentation_model(&self) -> architectura_core::SegmentationModel {
        self.segmentation
    }
    fn opaque_expansion(&self) -> architectura_core::OpaqueExpansion {
        if self.crypto_expansion {
            architectura_core::OpaqueExpansion::CRYPTO
        } else {
            architectura_core::OpaqueExpansion::NONE
        }
    }
    fn commit_effects(&mut self) {}
    fn load_cond(&mut self, addr: V, cond: V, request: MemoryAccessRequest) -> V {
        assert_eq!(cond.bits, 1);
        match cond.known {
            Some(1) => self.load(addr, request),
            Some(_) => V {
                bits: request.data_width_bits,
                known: Some(0),
            },
            None => V {
                bits: request.data_width_bits,
                known: None,
            },
        }
    }
    fn store_cond(&mut self, addr: V, value: V, cond: V, request: MemoryAccessRequest) {
        assert_eq!(cond.bits, 1);
        assert_eq!(value.bits, request.data_width_bits);
        if cond.known == Some(1) {
            self.store(addr, value, request);
        }
    }
    fn predeclare_persistent_choices(
        &mut self,
        _requests: &[ChoiceRequest],
    ) -> Result<(), architectura_core::ChoiceBindingError> {
        // The probe observes every choice as unknown.
        Ok(())
    }
    fn temp(&mut self, bits: u16) -> V {
        V { bits, known: None }
    }
    fn choice(&mut self, request: ChoiceRequest) -> V {
        self.events.push(Event::Choice);
        V {
            bits: request.bits,
            known: request
                .correlation
                .and_then(|key| self.keyed_choices.get(&key.0))
                .map(|&v| low(v, request.bits)),
        }
    }
    fn imm(&mut self, value: u64, bits: u16) -> V {
        V {
            bits,
            known: Some(low(u128::from(value), bits)),
        }
    }
    fn reg(&mut self, reg: RegisterDesc) -> V {
        V {
            bits: reg.bits,
            known: self.registers.get(&key(reg)).map(|&v| low(v, reg.bits)),
        }
    }
    fn binop(&mut self, op: BinOp, a: V, b: V, bits: u16) -> V {
        assert_eq!((a.bits, b.bits), (bits, bits), "{op:?} operand widths");
        let known = match (a.known, b.known) {
            (Some(a), Some(b)) => match op {
                BinOp::Add => Some(a.wrapping_add(b)),
                BinOp::Sub => Some(a.wrapping_sub(b)),
                BinOp::Mul => Some(a.wrapping_mul(b)),
                BinOp::And => Some(a & b),
                BinOp::AndNot => Some(a & !b),
                BinOp::Or => Some(a | b),
                BinOp::Xor => Some(a ^ b),
                BinOp::Shl => Some(if b >= u128::from(bits) { 0 } else { a << b }),
                BinOp::LShr => Some(if b >= u128::from(bits) { 0 } else { a >> b }),
                BinOp::AShr => {
                    let by = b.min(u128::from(bits) - 1) as u32;
                    Some((signed(a, bits) >> by) as u128)
                }
                _ => None,
            },
            // Absorbing operands fold even when the other side is unknown.
            (Some(0), None) | (None, Some(0)) if op == BinOp::And => Some(0),
            (Some(0), None) if op == BinOp::AndNot => Some(0),
            (None, Some(x)) if op == BinOp::AndNot && x == low(u128::MAX, bits) => Some(0),
            (Some(x), None) | (None, Some(x)) if op == BinOp::Or && x == low(u128::MAX, bits) => {
                Some(x)
            }
            _ => None,
        };
        V {
            bits,
            known: known.map(|v| low(v, bits)),
        }
    }
    fn unop(&mut self, op: UnOp, a: V, bits: u16) -> V {
        let known = match op {
            UnOp::Not => a.known.map(|v| low(!v, bits)),
            UnOp::Neg => a.known.map(|v| low(v.wrapping_neg(), bits)),
            _ => None,
        };
        V { bits, known }
    }
    fn compare(&mut self, op: CmpOp, a: V, b: V) -> V {
        assert_eq!(a.bits, b.bits, "{op:?} operand widths");
        let bits = a.bits;
        let known = match (a.known, b.known) {
            (Some(a), Some(b)) => match op {
                CmpOp::Eq => Some(a == b),
                CmpOp::Ne => Some(a != b),
                CmpOp::ULt => Some(a < b),
                CmpOp::ULe => Some(a <= b),
                CmpOp::UGt => Some(a > b),
                CmpOp::UGe => Some(a >= b),
                CmpOp::SLt => Some(signed(a, bits) < signed(b, bits)),
                CmpOp::SLe => Some(signed(a, bits) <= signed(b, bits)),
                CmpOp::SGt => Some(signed(a, bits) > signed(b, bits)),
                CmpOp::SGe => Some(signed(a, bits) >= signed(b, bits)),
                _ => None,
            },
            _ => None,
        };
        V {
            bits: 1,
            known: known.map(u128::from),
        }
    }
    fn zext(&mut self, value: V, to_bits: u16) -> V {
        assert!(value.bits <= to_bits);
        V {
            bits: to_bits,
            known: value.known,
        }
    }
    fn sext(&mut self, value: V, to_bits: u16) -> V {
        V {
            bits: to_bits,
            known: value
                .known
                .map(|v| low(signed(v, value.bits) as u128, to_bits)),
        }
    }
    fn trunc(&mut self, value: V, to_bits: u16) -> V {
        assert!(value.bits >= to_bits);
        V {
            bits: to_bits,
            known: value.known.map(|v| low(v, to_bits)),
        }
    }
    fn load(&mut self, addr: V, request: MemoryAccessRequest) -> V {
        assert_eq!(addr.bits, request.address_width_bits);
        let bits = request.data_width_bits;
        let at = addr.known.map(|a| a as u64);
        self.events.push(Event::Load {
            addr: at,
            addr_bits: addr.bits,
            bits,
        });
        V {
            bits,
            known: at.and_then(|a| self.read_memory(a, u64::from(bits / 8))),
        }
    }
    fn store(&mut self, addr: V, value: V, request: MemoryAccessRequest) {
        assert_eq!(addr.bits, request.address_width_bits);
        assert_eq!(value.bits, request.data_width_bits);
        let bits = request.data_width_bits;
        let at = addr.known.map(|a| a as u64);
        if let (Some(a), Some(v)) = (at, value.known) {
            self.write_memory(a, v, u64::from(bits / 8));
        }
        self.events.push(Event::Store {
            addr: at,
            addr_bits: addr.bits,
            bits,
            value: value.known,
        });
    }
    fn probe_write(&mut self, addr: V, cond: Option<V>, request: MemoryAccessRequest) {
        assert_eq!(addr.bits, request.address_width_bits);
        if let Some(cond) = &cond {
            assert_eq!(cond.bits, 1);
            if cond.known == Some(0) {
                return;
            }
        }
        self.events.push(Event::ProbeWrite {
            addr: addr.known.map(|a| a as u64),
            addr_bits: addr.bits,
            bits: request.data_width_bits,
        });
    }
    fn write_reg(&mut self, reg: RegisterDesc, value: V) {
        assert_eq!(reg.bits, value.bits);
        let key = key(reg);
        // Later reads in the same instruction observe the write. A partial
        // write merges into the known parent; an unknown value forgets it.
        let merged = match (value.known, self.registers.get(&key)) {
            (Some(v), _) if reg.bits >= 128 => Some(v),
            (Some(v), Some(&old)) => Some((old & !low(u128::MAX, reg.bits)) | v),
            (Some(v), None) => Some(v),
            (None, _) => None,
        };
        match merged {
            Some(v) => {
                self.registers.insert(key, v);
            }
            None => {
                self.registers.remove(&key);
            }
        }
        self.events.push(Event::WriteReg {
            cid: key,
            bits: reg.bits,
            value: value.known,
        });
    }
    fn preserves_guarded_register_writes(&self) -> bool {
        true
    }
    fn write_reg_cond_with_policy(
        &mut self,
        reg: RegisterDesc,
        value: V,
        condition: V,
        policy: architectura_core::RegisterWritePolicy,
    ) {
        assert_eq!(condition.bits, 1);
        match condition.known {
            Some(1) => self.write_reg_with_policy(reg, value, policy),
            Some(_) => {}
            None => {
                self.registers.remove(&key(reg));
            }
        }
    }
    fn select(&mut self, cond: V, if_true: V, if_false: V) -> V {
        assert_eq!(cond.bits, 1);
        assert_eq!(if_true.bits, if_false.bits);
        let known = match cond.known {
            Some(1) => if_true.known,
            Some(_) => if_false.known,
            None if if_true.known == if_false.known => if_true.known,
            None => None,
        };
        V {
            bits: if_true.bits,
            known,
        }
    }
    fn preflight_opaque_contract(
        &self,
        _descriptor: &OpaqueIntrinsic,
    ) -> Result<(), architectura_core::BackendCapabilityError> {
        // The probe records every descriptor whole.
        Ok(())
    }
    fn opaque_intrinsic(
        &mut self,
        descriptor: OpaqueIntrinsic,
        args: &[V],
    ) -> smallvec::SmallVec<[V; 4]> {
        descriptor
            .validate(args.len())
            .unwrap_or_else(|error| panic!("{}: {error:?}", descriptor.identity.name));
        let name = descriptor.identity.name.clone();
        let seeded = self.opaque_outputs.get(&name);
        let outputs = descriptor
            .outputs
            .iter()
            .enumerate()
            .map(|(i, output)| V {
                bits: output.bits,
                known: seeded
                    .and_then(|values| values.get(i))
                    .map(|&v| low(v, output.bits)),
            })
            .collect();
        self.events.push(Event::Opaque {
            name,
            args: args.iter().map(|a| a.known).collect(),
        });
        self.opaque_descriptors.push(descriptor);
        outputs
    }
    fn fault(&mut self, kind: FaultKind) {
        self.events.push(Event::Trap(kind.name));
    }
    fn trap_if(&mut self, cond: V, kind: FaultKind) {
        assert_eq!(cond.bits, 1);
        if cond.known == Some(1) {
            self.fired.push(kind.name);
        }
        self.events.push(Event::Trap(kind.name));
    }
    fn preserves_fault_error_codes(&self) -> bool {
        true
    }
    fn trap_if_with_error_code(&mut self, cond: V, kind: FaultKind, error_code: V) {
        assert_eq!(cond.bits, 1);
        if cond.known == Some(1) {
            self.fired_codes.push((kind.name, error_code.known));
        }
        self.trap_if(cond, kind);
    }
    fn materialize_implicit_control_transfer_stack_effect(
        &self,
        _effect: architectura_core::ImplicitControlTransferStackEffect,
    ) -> bool {
        !self.native_stack_effects
    }
    fn require(&mut self, pred: V, _reason: &'static str) {
        assert_eq!(pred.bits, 1);
        self.events.push(Event::Require);
    }
}
