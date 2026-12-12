use super::{constant, ExportError, Opcode, PcodeEmitter, Space, Value, Varnode};
use crate::core::{
    AddrSpace, AddressSpaceAliasGroup, AddressSpaceResolution, MayFaultPolicy, MemoryAccessRequest,
    MemoryEndian, MemoryVolatility, OpaqueBitWidth, OpaqueControlBehavior, OpaqueFaultBehavior,
    OpaqueInputRole, OpaqueIntrinsic, OpaqueMemoryBehavior, OpaqueOutputRole, OpaqueOutputState,
    OpaqueReasonCode, OpaqueRegisterEffect, OpaqueRegisterEffectKind, OpaqueRegisterTarget,
};

// The flat profile resolves only the address helper in memory_address.asem.
// Validate the contract at admission and again at the actual callback.
pub(super) fn address_contract(d: &OpaqueIntrinsic) -> bool {
    // Program verification materializes a descriptor with 1-bit dummy
    // widths. Concrete widths are checked again during emission.
    use OpaqueInputRole::{Address, Predicate, Value};
    d.identity.name == "aarch64.memory.address"
        && d.identity.revision == 0
        && d.reason == OpaqueReasonCode::ExternalEnvironment
        && d.volatile
        && d.choices.is_empty()
        && d.memory == OpaqueMemoryBehavior::None
        && d.control == OpaqueControlBehavior::FallThrough
        && d.faults == OpaqueFaultBehavior::Unknown
        && d.registers
            == [OpaqueRegisterEffect {
                target: OpaqueRegisterTarget::AllArchitecturalState,
                effect: OpaqueRegisterEffectKind::Read,
            }]
        && d.inputs
            .iter()
            .map(|i| i.role)
            .eq([Address, Address, Value, Value, Predicate])
        && d.outputs.len() == 2
        && d.outputs
            .iter()
            .all(|o| o.role == OpaqueOutputRole::Value && o.state == OpaqueOutputState::Defined)
}

pub(super) fn flat_address(d: &OpaqueIntrinsic, args: &[Value]) -> Option<[Value; 2]> {
    let [base, raw, flags, _, enabled] = args else {
        return None;
    };
    if !address_contract(d)
        || !d
            .inputs
            .iter()
            .map(|i| i.width)
            .eq([64, 64, 4, 64, 1].map(OpaqueBitWidth::Exact))
        || !d.outputs.iter().all(|o| o.bits == 64)
        || !args.iter().map(|v| v.bits).eq([64, 64, 4, 64, 1])
        || flags.node.space != Space::Const
        || enabled.node != constant(1, 1)
    {
        return None;
    }
    // No SP/SIMD checks, post-index, checked pointer arithmetic or masking.
    // 0 is ordinary base + offset, 8 is a direct address (e.g. literal).
    match flags.node.offset {
        0 => Some([*raw, *raw]),
        8 => Some([*raw, *base]),
        _ => None,
    }
}

impl PcodeEmitter {
    fn admit_memory(
        &self,
        addr: Value,
        r: &MemoryAccessRequest,
        guarded: bool,
        load: bool,
    ) -> bool {
        // A restartable fault must never expose an earlier mutation.
        if self.mutated || addr.bits != 64 || !matches!(r.data_width_bits, 8 | 16 | 32 | 64) {
            return false;
        }
        let mut supported = MemoryAccessRequest::new(
            AddrSpace::Data,
            64,
            r.data_width_bits,
            8,
            MemoryEndian::Little,
        );
        if matches!(&r.space_resolution, AddressSpaceResolution::Resolved {
            name, alias_group: AddressSpaceAliasGroup(0)
        } if name.as_ref() == "data")
        {
            supported.space_resolution = r.space_resolution.clone();
        }
        // All addresses in this profile resolve to ordinary RAM.
        if r.volatility == MemoryVolatility::AddressDependent {
            supported.volatility = r.volatility;
        }
        if r.may_fault == MayFaultPolicy::MayFault {
            supported.may_fault = r.may_fault;
        }
        if guarded {
            supported = if load {
                supported.conventional_guarded_load()
            } else {
                supported.conventional_guarded_store()
            };
        }
        *r == supported
    }

    fn ram(&self) -> Varnode {
        constant(u64::from(self.language.ram_space_id), 32)
    }

    pub(super) fn read_memory(
        &mut self,
        addr: Value,
        cond: Option<Value>,
        request: MemoryAccessRequest,
    ) -> Value {
        if !self.admit_memory(addr, &request, cond.is_some(), true) {
            return self.fail(ExportError::Unsupported("load contract"));
        }
        let bits = request.data_width_bits;
        let node = self.unique(bits);
        let load = |e: &mut Self| e.push(Opcode::Load, Some(node), &[e.ram(), addr.node]);
        if let Some(pred) = cond {
            self.push(Opcode::Copy, Some(node), &[constant(0, bits)]);
            self.guarded(pred, load);
        } else {
            load(self);
        }
        Value { node, bits }
    }

    pub(super) fn write_memory(
        &mut self,
        addr: Value,
        value: Value,
        cond: Option<Value>,
        request: MemoryAccessRequest,
    ) {
        if !self.admit_memory(addr, &request, cond.is_some(), false)
            || value.bits != request.data_width_bits
        {
            self.fail(ExportError::Unsupported("store contract"));
            return;
        }
        let store = |e: &mut Self| e.push(Opcode::Store, None, &[e.ram(), addr.node, value.node]);
        if let Some(pred) = cond {
            self.guarded(pred, store);
        } else {
            store(self);
        }
        self.mutated = true;
    }
}
