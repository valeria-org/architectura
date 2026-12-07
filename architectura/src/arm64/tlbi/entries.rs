//! A64 translation-cache selection and mutation after guest access checks.
use super::{
    Completion, Delivery, MixedSecureEl2, OperandRangeConfig, Operation, Recipient, Scope, Tlbi,
};

mod gpt;
mod secure;
pub use gpt::*;
pub use secure::*;

/// NUM_PABITS and the VA operand match slice both have 56 bits in Arm ASL.
pub(super) const ADDRESS_MATCH_BITS: u8 = 56;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SecurityState {
    NonSecure,
    Secure,
    Realm,
    Root,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Regime {
    El1And0,
    El2And0,
    El2,
    El3And0,
    El3,
}

impl Regime {
    const fn uses_asid(self) -> bool {
        matches!(self, Self::El1And0 | Self::El2And0 | Self::El3And0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    First,
    Second,
    Combined,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Granule {
    K4,
    K16,
    K64,
}

impl Granule {
    pub(super) const fn decode(bits: u8) -> Option<Self> {
        match bits {
            1 => Some(Self::K4),
            2 => Some(Self::K16),
            3 => Some(Self::K64),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DescriptorWidth {
    Bits64,
    Bits128,
}

/// One power-of-two region covered by a cached translation or GPT entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CachedBlock {
    address: u64,
    log2_bytes: u8,
}

impl CachedBlock {
    pub const fn new(address: u64, log2_bytes: u8) -> Option<Self> {
        if log2_bytes > ADDRESS_MATCH_BITS {
            return None;
        }
        Some(Self {
            address,
            log2_bytes,
        })
    }

    fn contains(self, address: u64) -> bool {
        let mask = low_mask(ADDRESS_MATCH_BITS) & !low_mask(self.log2_bytes);
        (self.address ^ address) & mask == 0
    }

    fn overlaps(self, range: AddressRange) -> bool {
        let address = self.address & low_mask(ADDRESS_MATCH_BITS);
        let offset_mask = low_mask(self.log2_bytes);
        let block_start = address & !offset_mask;
        let block_end = address | offset_mask;
        range.start <= block_end && range.end > block_start
    }
}

/// A canonicalized TLBI range with an exclusive upper bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AddressRange {
    start: u64,
    end: u64,
}

impl AddressRange {
    pub const fn new(start: u64, exclusive_end: u64) -> Option<Self> {
        if start >= exclusive_end {
            return None;
        }
        Some(Self {
            start,
            end: exclusive_end,
        })
    }

    pub const fn start(self) -> u64 {
        self.start
    }

    pub const fn end_exclusive(self) -> u64 {
        self.end
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GptEntry {
    /// Covered physical addresses. For a cached stage 2 table descriptor,
    /// this is the next-level table address, not the descriptor's fetch address.
    pub block: CachedBlock,
    pub granule: Granule,
    pub table: bool,
}

/// Guest-supplied state of a cached translation. A non-global or tagged
/// intermediate entry supplies its ASID. A global entry uses None.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TranslationEntry {
    pub security: SecurityState,
    pub regime: Regime,
    pub stage: Stage,
    pub vmid: Option<u16>,
    pub asid: Option<u16>,
    pub ipa_space: SecurityState,
    pub input: CachedBlock,
    pub granule: Granule,
    pub descriptor_width: DescriptorWidth,
    pub level: i8,
    pub table: bool,
    pub xs: bool,
    pub stage2_write: bool,
    pub gpt: Option<GptEntry>,
    /// The entry caches information derived from GPC control registers.
    pub gpc_controls_cached: bool,
}

/// Implementation choice allowed by Arm for an XS=1 cached translation
/// under nXS. The completion rule is independent of this choice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XsEntryPolicy {
    Keep,
    Invalidate,
}

/// Guest state for an admitted TLBI operation. The effective regime and
/// security state already reflect the system instruction's trap/access rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EntryContext {
    pub security: SecurityState,
    pub regime: Regime,
    pub vmid: u16,
    pub use_vmid: bool,
    /// Effective SCR_EL3.EEL2 on the issuing PE for Secure EL1&0.
    pub secure_el2_enabled: bool,
    /// FEAT_TTL, advertised by ID_AA64MMFR2_EL1.TTL.
    pub ttl_implemented: bool,
    pub lpa2: bool,
    pub tlbid_implemented: bool,
    /// Implemented physical address width for the GPT range controls.
    pub pa_bits: u8,
    /// VMALLS12 falls back to stage 1 in the EL3 path with EL2 disabled.
    pub vmalls12_stage1_only: bool,
    /// Sender granule for a GPT range invalidation. None is reserved PGS
    /// when decoding the range from an operand.
    pub gpt_granule: Option<Granule>,
}

/// Range resolution from the guest's effective address and page-walk
/// configuration. Reserved controls can yield no required invalidation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RangeResolution {
    NotSupplied,
    FromOperand(OperandRangeConfig),
    NoRequiredEffect,
    Resolved(AddressRange),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelectionError {
    InvalidPaBits,
    InvalidIpaSecurity,
    RangeRequired,
    RangeOutsideAddressSize,
    UnpredictableRangeAlignment { base: u64, alignment_bits: u8 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Address {
    Any,
    None,
    Single(u64),
    Range(AddressRange),
}

/// Match criteria for one authorized translation-maintenance operation.
#[derive(Clone, Copy, Debug)]
pub struct EntrySelection {
    operation: Operation,
    encoded_scope: Scope,
    explicit_nxs: bool,
    context: EntryContext,
    address: Address,
    asid: Option<u16>,
    ipa_space: Option<SecurityState>,
    descriptor_width: Option<DescriptorWidth>,
    granule: Option<Granule>,
    level: Option<i8>,
    last_level: bool,
}

impl Tlbi {
    /// Build a cache selector from the checked instruction and its resolved
    /// operand, after access, reserved-Rt and runtime range choices.
    pub fn entry_selection(
        self,
        operand: u128,
        context: EntryContext,
        range: RangeResolution,
    ) -> Result<EntrySelection, SelectionError> {
        use Operation::*;
        if !(1..=56).contains(&context.pa_bits) {
            return Err(SelectionError::InvalidPaBits);
        }
        let mut operation = self.operation();
        if operation == VmAllStages && context.vmalls12_stage1_only {
            operation = VmAll;
        }
        let operand = if self.rt() == 31 { 0 } else { operand };
        let low = operand as u64;
        let high = (operand >> 64) as u64;
        let ipa = matches!(operation, Ipa | RangeIpa);
        let ipa_space = if ipa {
            Some(match context.security {
                SecurityState::Secure if low >> 63 != 0 => SecurityState::NonSecure,
                SecurityState::Root => return Err(SelectionError::InvalidIpaSecurity),
                state => state,
            })
        } else {
            None
        };
        let mut selection = EntrySelection {
            operation,
            encoded_scope: self.encoded_scope(),
            explicit_nxs: self.explicit_nxs(),
            context,
            address: Address::Any,
            asid: matches!(operation, Asid | Va | RangeVa).then_some((low >> 48) as u16),
            ipa_space,
            descriptor_width: None,
            granule: None,
            level: None,
            last_level: self.last_level_only(),
        };
        let format = self.descriptor_format(low, context.tlbid_implemented);
        match operation {
            Ipa | Va | VaAllAsids => {
                let page = if self.paired() { high } else { low };
                let page_bits = if ipa && !self.paired() { 40 } else { 44 };
                selection.address = Address::Single((page & low_mask(page_bits)) << 12);
                // Without FEAT_TTL this entire field is RES0.
                let ttl = if context.ttl_implemented {
                    (low >> 44 & 15) as u8
                } else {
                    0
                };
                let level_unqualified = reserved_single_ttl(ttl, context.lpa2 || self.paired());
                // The paired instruction pages include hints treated as 00xx
                // in the rule that selects both descriptor widths.
                let width_qualified = if self.paired() {
                    !level_unqualified
                } else {
                    ttl >> 2 != 0
                };
                if width_qualified {
                    selection.descriptor_width = Some(format);
                }
                if !level_unqualified {
                    selection.granule = Granule::decode(ttl >> 2);
                    selection.level = Some((ttl & 3) as i8);
                }
            }
            RangeVa | RangeVaAllAsids | RangeIpa => {
                let tg = Granule::decode((low >> 46 & 3) as u8);
                if let Some(granule) = tg {
                    selection.address = self.checked_range(operand, context, range)?;
                    selection.granule = Some(granule);
                    let level = (low >> 37 & 3) as i8;
                    if level != 0 {
                        selection.descriptor_width = Some(format);
                        if self.paired() || level != 1 || granule != Granule::K16 || context.lpa2 {
                            selection.level = Some(level);
                        }
                    }
                } else {
                    selection.address = Address::None;
                }
            }
            GptRange => {
                selection.address = if context.gpt_granule.is_none()
                    || super::ranges::gpt_size_bits(low).is_none()
                {
                    Address::None
                } else {
                    self.checked_range(operand, context, range)?
                };
            }
            _ => {}
        }
        Ok(selection)
    }

    pub(super) fn descriptor_format(self, low: u64, tlbid_implemented: bool) -> DescriptorWidth {
        if !self.paired() || (tlbid_implemented && low >> 32 & 1 != 0) {
            DescriptorWidth::Bits64
        } else {
            DescriptorWidth::Bits128
        }
    }

    fn checked_range(
        self,
        operand: u128,
        context: EntryContext,
        range: RangeResolution,
    ) -> Result<Address, SelectionError> {
        match range {
            RangeResolution::NotSupplied => Err(SelectionError::RangeRequired),
            RangeResolution::FromOperand(config) => self
                .decode_operand_range(operand, context, config)
                .map(|range| range.map_or(Address::None, Address::Range)),
            RangeResolution::NoRequiredEffect => Ok(Address::None),
            RangeResolution::Resolved(range) if range.end <= 1u64 << ADDRESS_MATCH_BITS => {
                Ok(Address::Range(range))
            }
            RangeResolution::Resolved(_) => Err(SelectionError::RangeOutsideAddressSize),
        }
    }
}

impl EntrySelection {
    pub(crate) const fn encoded_scope(self) -> Scope {
        self.encoded_scope
    }

    pub(crate) const fn explicit_nxs(self) -> bool {
        self.explicit_nxs
    }

    /// Address and translation-regime part of the scope of an invalidation.
    /// The caller checks delivery, completion and the model's effect classes.
    pub(crate) fn matches_stage1_leaf(self, entry: &TranslationEntry) -> bool {
        !matches!(self.address, Address::None)
            && !matches!(
                self.operation,
                Operation::Ipa
                    | Operation::RangeIpa
                    | Operation::VmDirtyStage2
                    | Operation::GptAll
                    | Operation::GptRange
            )
            && self.matches_translation(entry)
    }

    /// Whether a PE is required to process this invalidation.
    pub fn requires_pe(self, delivery: Delivery, peer: Recipient) -> bool {
        !matches!(self.address, Address::None)
            && delivery.requires_recipient(peer)
            && (peer.issuer || self.gpt_recipient_matches(peer.gpt_granule))
            && (peer.issuer
                || !self.secure_vmid_scope()
                || self.context.secure_el2_enabled == peer.secure_el2_enabled)
    }

    fn secure_vmid_scope(self) -> bool {
        self.context.security == SecurityState::Secure
            && self.context.regime == Regime::El1And0
            && !matches!(
                self.operation,
                Operation::All | Operation::GptAll | Operation::GptRange
            )
    }

    fn matches_translation(self, entry: &TranslationEntry) -> bool {
        use Operation::*;
        let context = self.context;
        if entry.security != context.security {
            return false;
        }
        let both_el2 = |regime| matches!(regime, Regime::El2And0 | Regime::El2);
        if self.operation == All {
            return entry.regime == context.regime
                || both_el2(entry.regime) && both_el2(context.regime);
        }
        if entry.regime != context.regime {
            return false;
        }
        let vmid_matches = entry.vmid.is_none_or(|vmid| vmid == context.vmid);
        if matches!(self.operation, VmDirtyStage2 | VmAllStages | Ipa | RangeIpa) {
            if !vmid_matches {
                return false;
            }
            match self.operation {
                VmAllStages => return true,
                VmDirtyStage2 => return !matches!(entry.stage, Stage::First),
                _ if entry.stage != Stage::Second || self.ipa_space != Some(entry.ipa_space) => {
                    return false;
                }
                _ => {}
            }
        } else {
            if entry.stage == Stage::Second
                || !vmid_matches
                || entry.vmid.is_some() != context.use_vmid
            {
                return false;
            }
            if self.operation == Asid {
                return entry.regime.uses_asid() && entry.asid.is_some() && self.asid == entry.asid;
            }
            if let (Some(wanted), Some(actual)) = (self.asid, entry.asid)
                && entry.regime.uses_asid()
                && wanted != actual
            {
                return false;
            }
        }
        if (self.last_level && entry.table)
            || self.granule.is_some_and(|granule| granule != entry.granule)
            || self
                .descriptor_width
                .is_some_and(|width| width != entry.descriptor_width)
        {
            return false;
        }
        if let Some(level) = self.level {
            // The range TTL requirements include non-leaf entries above
            // the indicated level on the all-level variants.
            if matches!(self.address, Address::Range(_)) && entry.table {
                if entry.level >= level {
                    return false;
                }
            } else if level != entry.level {
                return false;
            }
        }
        self.matches_address(entry.input)
    }

    fn matches_address(self, block: CachedBlock) -> bool {
        match self.address {
            Address::Any => true,
            Address::None => false,
            Address::Single(address) => block.contains(address),
            Address::Range(range) => block.overlaps(range),
        }
    }

    /// Apply the architectural effect to one PE's guest-owned cache.
    pub fn apply(
        mut self,
        delivery: Delivery,
        recipient: Recipient,
        xs_policy: XsEntryPolicy,
        cache: &mut TranslationCache,
    ) -> CacheMutations {
        let mut mutations = CacheMutations::default();
        if matches!(self.operation, Operation::GptAll | Operation::GptRange) {
            return if self.requires_pe(delivery, recipient) {
                self.apply_gpt(recipient.gpt_granule, cache)
            } else {
                mutations
            };
        }
        if !self.requires_pe(delivery, recipient) {
            let evict_vmid_zero = !matches!(self.address, Address::None)
                && delivery.reaches_peer(recipient)
                && recipient.mixed_secure_el2 == MixedSecureEl2::InvalidateVmidZero
                && (!self.context.secure_el2_enabled || self.context.vmid == 0)
                && !matches!(
                    self.operation,
                    Operation::Ipa | Operation::RangeIpa | Operation::VmDirtyStage2
                );
            if !evict_vmid_zero {
                return mutations;
            }
            self.context.vmid = 0;
            self.context.use_vmid = recipient.secure_el2_enabled;
        }
        let retain_xs =
            delivery.completion == Completion::XsZero && xs_policy == XsEntryPolicy::Keep;
        cache.translations.retain_mut(|entry| {
            if (retain_xs && entry.xs) || !self.matches_translation(entry) {
                return true;
            }
            if self.operation == Operation::VmDirtyStage2 {
                mutations.stage2_write_removed += usize::from(entry.stage2_write);
                entry.stage2_write = false;
                true
            } else {
                mutations.translations_invalidated += 1;
                false
            }
        });
        mutations
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TranslationCache {
    pub translations: Vec<TranslationEntry>,
    pub gpt: Vec<GptEntry>,
    /// The cache holds a separate copy of the active GPC control information.
    pub gpc_controls_cached: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheMutations {
    pub translations_invalidated: usize,
    pub stage2_write_removed: usize,
    pub gpt_invalidated: usize,
    pub gpc_controls_invalidated: bool,
}

const fn reserved_single_ttl(ttl: u8, has_extended_levels: bool) -> bool {
    matches!(ttl, 0..=3 | 8 | 12) || matches!(ttl, 4 | 9) && !has_extended_levels
}

pub(super) const fn low_mask(bits: u8) -> u64 {
    (1u64 << bits) - 1
}
