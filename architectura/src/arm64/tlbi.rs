//! A64 translation-maintenance selectors and ordering attributes.
//!
//! The selector catalog comes from Arm AARCHMRS 2026-09. Runtime helpers
//! follow the matching A64 shared pseudocode. Effective guest controls
//! determine permission, translation regime, and the final recipient set.
use architectura_core::{DecodeFeature, EnabledFeatures};

use super::ARM64_FEATURE_XS;

mod access;
mod domains;
mod entries;
mod ranges;
pub use access::*;
pub use domains::*;
pub use entries::*;
pub use ranges::*;

pub const FEATURE_TLBIOS: DecodeFeature = DecodeFeature(11);
pub const FEATURE_TLBIRANGE: DecodeFeature = DecodeFeature(12);
pub const FEATURE_TLBIW: DecodeFeature = DecodeFeature(13);
pub const FEATURE_TLBID: DecodeFeature = DecodeFeature(14);
pub const FEATURE_D128: DecodeFeature = DecodeFeature(15);
pub const FEATURE_RME: DecodeFeature = DecodeFeature(16);

/// Invalidation or dirty-state maintenance operation encoded in a selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operation {
    All,
    Asid,
    Ipa,
    RangeIpa,
    GptAll,
    GptRange,
    RangeVa,
    RangeVaAllAsids,
    Va,
    VaAllAsids,
    VmAll,
    VmAllStages,
    VmDirtyStage2,
}

/// Encoded broadcast scope. Some operations can override it at EL1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scope {
    Local,
    InnerShareable,
    OuterShareable,
}

/// Broadcast effect after applying the guest's architectural controls.
/// The issuing PE is affected in every case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Broadcast {
    Local,
    InnerShareable,
    ForcedInnerShareable,
    InnerShareableCnp,
    OuterShareable,
    OuterShareableWithoutInner,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BroadcastState {
    pub current_el: u8,
    pub el2_enabled: bool,
    pub tlbid_implemented: bool,
    /// Effective HCR_EL2.FB, with TGE and guest enable state accounted for.
    pub hcr_el2_fb: bool,
    /// HCRX_EL2.FNB when IsHCRXEL2Enabled(), otherwise false.
    pub effective_hcrx_el2_fnb: bool,
    /// Effective SCTLR2_ELx.TLBOSNIS for the executing EL.
    pub outer_excludes_inner: bool,
    /// The resolved outer TLBID has bits above the inner TLBID width.
    pub outer_domain_exceeds_inner_width: bool,
}

/// Accesses that must complete before the invalidation completes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Completion {
    All,
    XsZero,
}

#[derive(Clone, Copy)]
enum SingleFeature {
    Base,
    Outer,
    Range,
    RangeOuter,
    Dirty,
    Rme,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PairFeature {
    Unallocated,
    D128,
    D128OrTlbId,
}

#[derive(Clone, Copy)]
struct Selector {
    bits: u16,
    name: &'static str,
    operation: Operation,
    scope: Scope,
    single: SingleFeature,
    pair: PairFeature,
}

impl Selector {
    const fn new(
        bits: u16,
        name: &'static str,
        operation: Operation,
        scope: Scope,
        single: SingleFeature,
        pair: PairFeature,
    ) -> Self {
        Self {
            bits,
            name,
            operation,
            scope,
            single,
            pair,
        }
    }
}

include!("tlbi_selectors.rs");

/// A decoded translation-maintenance instruction.
#[derive(Clone, Copy)]
pub struct Tlbi {
    selector: &'static Selector,
    paired: bool,
    nxs: bool,
    rt: u8,
}

impl Tlbi {
    pub(crate) const fn in_namespace(word: u32) -> bool {
        word & 0xffb8_e000 == 0xd508_8000
    }

    /// Decode an A64 TLBI or TLBIP word independently of the CPU profile.
    pub fn from_word(word: u32) -> Option<Self> {
        if !Self::in_namespace(word) {
            return None;
        }
        let bits = (((word >> 16) & 7) << 7 | ((word >> 5) & 127)) as u16;
        let selector = &SELECTORS[SELECTORS.binary_search_by_key(&bits, |row| row.bits).ok()?];
        let paired = word & 0x0040_0000 != 0;
        let nxs = word & 0x1000 != 0;
        let rt = (word & 31) as u8;
        if paired && (selector.pair == PairFeature::Unallocated || rt & 1 != 0 && rt != 31)
            || nxs && matches!(selector.single, SingleFeature::Rme)
        {
            return None;
        }
        Some(Self {
            selector,
            paired,
            nxs,
            rt,
        })
    }

    /// Operation token without an explicit nXS suffix.
    pub const fn operation_name(self) -> &'static str {
        self.selector.name
    }

    pub const fn operation(self) -> Operation {
        self.selector.operation
    }

    /// The encoded variant targets entries from the final lookup level.
    pub fn last_level_only(self) -> bool {
        [
            "VALE", "VAALE", "RVALE", "RVAALE", "IPAS2L", "RIPAS2L", "RPAL",
        ]
        .iter()
        .any(|prefix| self.operation_name().starts_with(prefix))
    }

    pub const fn encoded_scope(self) -> Scope {
        self.selector.scope
    }

    pub const fn paired(self) -> bool {
        self.paired
    }

    pub const fn explicit_nxs(self) -> bool {
        self.nxs
    }

    /// Encoded source register. 31 denotes XZR or the zero pair.
    pub const fn rt(self) -> u8 {
        self.rt
    }

    /// Resolve completion for an admitted instruction. The effective FnXS
    /// input incorporates FEAT_XS and IsHCRXEL2Enabled().
    pub const fn completion(self, current_el: u8, effective_fnxs: bool) -> Completion {
        // Only these shared pseudocode helpers apply ExcludeXS() for an
        // ordinary instruction. VMALLS12, ALLE and stage-2 IPA have their
        // own helpers and lack the override.
        use Operation::*;
        let override_applies = matches!(
            self.operation(),
            Asid | RangeVa | RangeVaAllAsids | Va | VaAllAsids | VmAll
        );
        if self.nxs || (override_applies && current_el == 1 && effective_fnxs) {
            Completion::XsZero
        } else {
            Completion::All
        }
    }

    /// Whether this operation passes an operand domain ID to TLBIDomains().
    /// For these forms the domain ID is in bits 15:0 of the operand.
    pub const fn has_domain_operand(self) -> bool {
        use Operation::*;
        self.paired
            || matches!(
                self.operation(),
                All | Asid | VmAll | VmAllStages | VmDirtyStage2
            )
    }

    /// Resolve broadcast after the guest has checked whether execution is
    /// permitted. Use resolve_delivery to derive the domain from registers.
    pub const fn broadcast(self, state: BroadcastState) -> Broadcast {
        self.finish_broadcast(
            self.initial_broadcast(state),
            state.outer_excludes_inner,
            state.outer_domain_exceeds_inner_width,
        )
    }

    const fn initial_broadcast(self, state: BroadcastState) -> Broadcast {
        use Operation::*;
        let operation = self.operation();
        let apply_el1_controls = matches!(
            operation,
            Asid | RangeVa | RangeVaAllAsids | Va | VaAllAsids | VmAll | VmAllStages
        ) && state.current_el == 1;
        match self.encoded_scope() {
            Scope::Local
                if apply_el1_controls
                    && state.hcr_el2_fb
                    && if state.tlbid_implemented {
                        !state.effective_hcrx_el2_fnb
                    } else {
                        state.el2_enabled
                    } =>
            {
                Broadcast::ForcedInnerShareable
            }
            Scope::Local => Broadcast::Local,
            Scope::InnerShareable
                if apply_el1_controls
                    && state.tlbid_implemented
                    && state.effective_hcrx_el2_fnb =>
            {
                if state.hcr_el2_fb {
                    Broadcast::InnerShareableCnp
                } else {
                    Broadcast::Local
                }
            }
            Scope::InnerShareable => Broadcast::InnerShareable,
            Scope::OuterShareable => Broadcast::OuterShareable,
        }
    }

    const fn finish_broadcast(
        self,
        broadcast: Broadcast,
        outer_excludes_inner: bool,
        outer_domain_exceeds_inner_width: bool,
    ) -> Broadcast {
        if matches!(broadcast, Broadcast::OuterShareable)
            && !matches!(self.operation(), Operation::GptAll | Operation::GptRange)
            && (outer_excludes_inner
                || self.has_domain_operand() && outer_domain_exceeds_inner_width)
        {
            Broadcast::OuterShareableWithoutInner
        } else {
            broadcast
        }
    }

    /// D128 and TLBID each imply SYSINSTR128 in Arm's feature constraints.
    pub(crate) fn missing_feature(self, enabled: &EnabledFeatures) -> Option<DecodeFeature> {
        if self.nxs && !enabled.contains(ARM64_FEATURE_XS) {
            return Some(ARM64_FEATURE_XS);
        }
        if self.paired {
            return (!enabled.contains(FEATURE_D128)
                && !(self.selector.pair == PairFeature::D128OrTlbId
                    && enabled.contains(FEATURE_TLBID)))
            .then_some(FEATURE_D128);
        }
        use SingleFeature::*;
        let required: &[DecodeFeature] = match self.selector.single {
            Base => &[],
            Outer => &[FEATURE_TLBIOS],
            Range => &[FEATURE_TLBIRANGE],
            RangeOuter => &[FEATURE_TLBIRANGE, FEATURE_TLBIOS],
            Dirty => &[FEATURE_TLBIW],
            Rme => &[FEATURE_RME],
        };
        required
            .iter()
            .copied()
            .find(|&feature| !enabled.contains(feature))
    }
}
