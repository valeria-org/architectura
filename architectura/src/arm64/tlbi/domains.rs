//! Resolve AArch64 TLBI domain selection for an admitted system instruction.
use super::{Broadcast, BroadcastState, Completion, GptRecipientGranule, Operation, Scope, Tlbi};
use std::num::NonZeroU16;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Widths {
    physical: u8,
    virtual_bits: u8,
}

/// Implemented domain widths from TLBIDIDR_EL1.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DomainWidths {
    inner: Widths,
    outer: Widths,
}

impl DomainWidths {
    /// Decode NIS, NVIS, NOS and NVOS. Reserved width combinations return None.
    pub fn from_tlbididr(value: u64) -> Option<Self> {
        let pair = |shift| {
            let physical = ((value >> shift) & 31u64) as u8;
            let virtual_bits = ((value >> (shift + 8)) & 31u64) as u8;
            let max_virtual = match physical {
                0 => 0,
                1..=8 => 5,
                9..=16 => 4,
                _ => return None,
            };
            // TLBIDomains defines virtual width zero as selecting TD0.
            (virtual_bits <= max_virtual).then_some(Widths {
                physical,
                virtual_bits,
            })
        };
        Some(Self {
            inner: pair(0u32)?,
            outer: pair(32u32)?,
        })
    }
}

/// Effective domain configuration of the executing guest.
#[derive(Clone, Copy, Debug, Default)]
pub struct DomainRegisters<'a> {
    pub widths: DomainWidths,
    /// Effective HCR_EL2.TGE for the EL0 host bypass.
    pub hcr_el2_tge: bool,
    /// VTLBID0-3_EL2 when EL3 and HCRX_EL2 enable the transformation.
    pub virtual_inner: Option<&'a [u64; 4]>,
    /// VTLBIDOS0-3_EL2 when EL3 and HCRX_EL2 enable the transformation.
    pub virtual_outer: Option<&'a [u64; 4]>,
}

/// The domain filters peers within the selected broadcast scope. A physical
/// ID of zero addresses the full broadcast scope.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Domain {
    All,
    Identifier(NonZeroU16),
}

/// Arm's two allowed behaviors for a reserved Rt on affected instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReservedRtChoice {
    Undefined,
    UseZeroRegister,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeliveryError {
    InvalidExceptionLevel,
    ReservedRtChoiceRequired,
    Undefined,
}

/// The scope and completion of an admitted invalidation. The translation
/// regime, privilege checks, and entry match remain with the guest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Delivery {
    pub broadcast: Broadcast,
    pub domain: Domain,
    pub completion: Completion,
}

/// Optional eviction of Secure EL1&0 entries across different EEL2 settings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MixedSecureEl2 {
    #[default]
    Keep,
    /// Broadcast between an untagged peer and VMID 0.
    InvalidateVmidZero,
}

/// An observer's relationship to the issuing PE and to the resolved domain.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Recipient {
    pub issuer: bool,
    pub inner_shareable: bool,
    pub outer_shareable: bool,
    /// The PE would share applicable entries if CnP were enabled.
    pub shares_if_cnp: bool,
    /// The PE belongs to the physical domain selected by this operation.
    pub in_domain: bool,
    /// Effective SCR_EL3.EEL2 on the recipient PE.
    pub secure_el2_enabled: bool,
    pub mixed_secure_el2: MixedSecureEl2,
    /// Effective GPCCR_EL3.PGS on the recipient PE.
    pub gpt_granule: GptRecipientGranule,
}

impl Delivery {
    /// Whether the PE is in the resolved broadcast and TLBID scope.
    /// EntrySelection::requires_pe also checks Secure EL2 compatibility.
    pub const fn requires_recipient(self, peer: Recipient) -> bool {
        peer.issuer || self.reaches_peer(peer)
    }

    pub(super) const fn reaches_peer(self, peer: Recipient) -> bool {
        let in_scope = match self.broadcast {
            Broadcast::Local => false,
            Broadcast::InnerShareable | Broadcast::ForcedInnerShareable => peer.inner_shareable,
            Broadcast::InnerShareableCnp => peer.shares_if_cnp,
            Broadcast::OuterShareable => peer.outer_shareable,
            Broadcast::OuterShareableWithoutInner => peer.outer_shareable && !peer.inner_shareable,
        };
        in_scope && (matches!(self.domain, Domain::All) || peer.in_domain)
    }
}

impl Tlbi {
    /// Whether Arm constrains a nonzero-register spelling to an undefined
    /// instruction or execution with XZR for the supplied feature state.
    pub const fn requires_reserved_rt_choice(self, tlbid_implemented: bool) -> bool {
        if self.rt() == 31 {
            return false;
        }
        match self.operation() {
            Operation::GptAll => true,
            // ALLE3 never uses a domain operand regardless of the qualifier.
            Operation::All if self.selector.bits >> 7 == 6 => true,
            Operation::All
            | Operation::VmAll
            | Operation::VmAllStages
            | Operation::VmDirtyStage2 => {
                matches!(self.encoded_scope(), Scope::Local) || !tlbid_implemented
            }
            _ => false,
        }
    }

    /// Resolve scope, domain and completion after guest permission checks.
    /// The operand is the value of Xt or the packed Xt/Xt+1 pair.
    pub fn resolve_delivery(
        self,
        operand: u128,
        state: BroadcastState,
        registers: DomainRegisters<'_>,
        effective_fnxs: bool,
        reserved_rt: Option<ReservedRtChoice>,
    ) -> Result<Delivery, DeliveryError> {
        if state.current_el > 3 {
            return Err(DeliveryError::InvalidExceptionLevel);
        }
        let tlbid = if self.requires_reserved_rt_choice(state.tlbid_implemented) {
            match reserved_rt {
                None => return Err(DeliveryError::ReservedRtChoiceRequired),
                Some(ReservedRtChoice::Undefined) => return Err(DeliveryError::Undefined),
                Some(ReservedRtChoice::UseZeroRegister) => 0,
            }
        } else if self.rt() == 31 {
            0
        } else {
            operand as u16
        };
        let initial = self.initial_broadcast(state);
        let id = self.resolve_domain_id(tlbid, initial, state, registers);
        let exceeds_inner = u32::from(id) >> registers.widths.inner.physical != 0;
        let broadcast = self.finish_broadcast(
            initial,
            state.tlbid_implemented
                && matches!(state.current_el, 1 | 2)
                && state.outer_excludes_inner,
            exceeds_inner,
        );
        Ok(Delivery {
            broadcast,
            domain: NonZeroU16::new(id).map_or(Domain::All, Domain::Identifier),
            completion: self.completion(state.current_el, effective_fnxs),
        })
    }

    fn resolve_domain_id(
        self,
        mut tlbid: u16,
        broadcast: Broadcast,
        state: BroadcastState,
        registers: DomainRegisters<'_>,
    ) -> u16 {
        if !self.has_domain_operand()
            || !state.tlbid_implemented
            || state.current_el == 3
            || (state.current_el == 0 && registers.hcr_el2_tge)
        {
            return 0;
        }
        let (widths, registers) = match broadcast {
            Broadcast::ForcedInnerShareable => {
                tlbid = 0;
                (registers.widths.inner, registers.virtual_inner)
            }
            Broadcast::InnerShareable => (registers.widths.inner, registers.virtual_inner),
            Broadcast::OuterShareable => (registers.widths.outer, registers.virtual_outer),
            _ => return 0,
        };
        if widths.physical == 0 {
            return 0;
        }
        if state.current_el != 2
            && let Some(registers) = registers
        {
            let index = usize::from(tlbid & low_bits(widths.virtual_bits));
            let entry_bits = if widths.physical <= 8 { 8 } else { 16 };
            let per_register = 64 / entry_bits;
            tlbid = (registers[index / per_register] >> (index % per_register * entry_bits)) as u16;
        }
        tlbid & low_bits(widths.physical)
    }
}

const fn low_bits(width: u8) -> u16 {
    ((1u32 << width) - 1) as u16
}
