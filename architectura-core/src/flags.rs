//! Flag vocabulary. Flags are modeled as a bank of 1-bit registers (see
//! [`RegisterRole::Flag`](crate::register::RegisterRole)), so a flag *read* is
//! just `emitter.reg(flag_desc)` and a flag *write* is `emitter.write_reg(..)` —
//! no new emitter surface. The manifest's [`FlagModel`](crate::manifest::FlagModel)
//! says which flags exist, how they are selected per instruction, and which
//! [`FlagRecipe`](crate::manifest::FlagRecipe) computes each. The shared
//! `LiftCtx::emit_flags` engine (in `ctx.rs`) drives them.

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// The conceptual flags, unified across architectures. x86 `ZF`/`SF`/`CF`/`OF`/
/// `PF`/`AF` and ARM64 `Z`/`N`/`C`/`V` map onto the same set (`Sign` = `N`,
/// `Overflow` = `V`); ARM64 simply lacks `Parity`/`AuxCarry`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum Flag {
    /// `ZF` / `Z`.
    Zero,
    /// `SF` / `N`.
    Sign,
    /// `CF` / `C` (polarity from the manifest on subtraction).
    Carry,
    /// `OF` / `V`.
    Overflow,
    /// `PF` (x86 only).
    Parity,
    /// `AF` (x86 only).
    AuxCarry,
}

/// The arithmetic family an instruction belongs to, which selects the carry /
/// overflow recipes. Unifies x86's and ARM64's `ArithKind`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum ArithKind {
    Add,
    Sub,
    /// Add-with-carry (`ADC`): like [`Add`](ArithKind::Add), but the carry-out
    /// folds in the carry-in via a two-step recipe, so `CF` is correct on the
    /// carry-propagation inputs (`b == all-ones && CF == 1`) that a single-step
    /// `res <u a` gets wrong.
    AddCarry,
    /// Subtract-with-borrow (`SBB`): like [`Sub`](ArithKind::Sub) with a
    /// two-step borrow-out, correct when `a == b && CF == 1`.
    SubBorrow,
    /// Like [`Add`](ArithKind::Add) but CF is left alone (`INC`). The carry is
    /// architecturally PRESERVED, so the engine must not write it -- modelling
    /// that as a write plus a restore of the hoisted prior value gives the same
    /// architectural result but publishes a carry DEPENDENCY the instruction
    /// does not have, and every consumer that tracks flag liveness inherits it.
    AddKeepCarry,
    /// [`Sub`](ArithKind::Sub) with CF preserved (`DEC`).
    SubKeepCarry,
    /// Bitwise: CF/OF cleared, ZF/SF/PF from the result.
    Logic,
    /// Everything else: status flags become architecturally undefined.
    Other,
}

/// Per-semantic-entry flag behavior, chosen at the dispatch site. This is the
/// declarative form the L1 table carries (`flags(Arith)`, `flags(Logic)`, …).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum FlagBehavior {
    /// No flags written.
    #[default]
    None,
    /// Addition status flags.
    Add,
    /// Subtraction/compare status flags.
    Sub,
    /// Logical status flags.
    Logic,
}

impl FlagBehavior {
    /// The [`ArithKind`] this behavior drives, if any.
    pub const fn arith_kind(self) -> Option<ArithKind> {
        match self {
            FlagBehavior::None => None,
            FlagBehavior::Add => Some(ArithKind::Add),
            FlagBehavior::Sub => Some(ArithKind::Sub),
            FlagBehavior::Logic => Some(ArithKind::Logic),
        }
    }
}

impl Flag {
    /// Every conceptual flag, in declaration order. This is the iteration
    /// order of [`FlagDemand`] and the bit assignment behind it.
    pub const ALL: [Flag; 6] = [
        Flag::Zero,
        Flag::Sign,
        Flag::Carry,
        Flag::Overflow,
        Flag::Parity,
        Flag::AuxCarry,
    ];

    const fn demand_bit(self) -> u8 {
        match self {
            Flag::Zero => 1 << 0,
            Flag::Sign => 1 << 1,
            Flag::Carry => 1 << 2,
            Flag::Overflow => 1 << 3,
            Flag::Parity => 1 << 4,
            Flag::AuxCarry => 1 << 5,
        }
    }
}

/// A set of conceptual [`Flag`]s.
///
/// The type serves two roles. As a consumer's *demand* it names the status
/// flags an emitted program must produce
/// ([`IrEmitter::flag_demand`](crate::IrEmitter::flag_demand),
/// [`LiftCtx::flag_demand`](crate::LiftCtx::flag_demand)); the default,
/// [`FlagDemand::ALL`], asks for every flag and reproduces the unconditional
/// flag emission Architectura has always performed. As a *mask* it describes
/// the static flag effect of one instruction form ([`FlagEffects`]).
///
/// Narrowing a demand is a consumer assertion, never an Architectura decision.
/// Under the consumer flag-demand contract (see the Architectura Book), a
/// consumer may drop a flag only when it is overwritten before any read on
/// every path leaving the instruction, including fault and exception edges.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(into = "Vec<Flag>", from = "Vec<Flag>"))]
pub struct FlagDemand(u8);

impl FlagDemand {
    /// No flag is demanded: the flag engine computes and writes nothing.
    pub const NONE: Self = Self(0);
    /// Every conceptual flag is demanded. This is the default.
    pub const ALL: Self = Self(
        Flag::Zero.demand_bit()
            | Flag::Sign.demand_bit()
            | Flag::Carry.demand_bit()
            | Flag::Overflow.demand_bit()
            | Flag::Parity.demand_bit()
            | Flag::AuxCarry.demand_bit(),
    );

    /// The demand containing exactly `flag`.
    pub const fn only(flag: Flag) -> Self {
        Self(flag.demand_bit())
    }

    /// `self` plus `flag`.
    #[must_use]
    pub const fn with(self, flag: Flag) -> Self {
        Self(self.0 | flag.demand_bit())
    }

    /// `self` minus `flag`.
    #[must_use]
    pub const fn without(self, flag: Flag) -> Self {
        Self(self.0 & !flag.demand_bit())
    }

    /// Whether `flag` is demanded.
    pub const fn contains(self, flag: Flag) -> bool {
        self.0 & flag.demand_bit() != 0
    }

    /// Whether every flag in `other` is also in `self`.
    pub const fn contains_all(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// The flags in `self` that are not in `other`.
    pub const fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Whether this is [`FlagDemand::ALL`].
    pub const fn is_all(self) -> bool {
        self.0 == Self::ALL.0
    }

    /// The number of demanded flags.
    pub const fn len(self) -> usize {
        self.0.count_ones() as usize
    }

    /// The demanded flags in [`Flag::ALL`] order.
    pub fn iter(self) -> impl Iterator<Item = Flag> {
        Flag::ALL
            .into_iter()
            .filter(move |flag| self.contains(*flag))
    }
}

impl Default for FlagDemand {
    /// Every flag: the historical, always-sound behaviour.
    fn default() -> Self {
        Self::ALL
    }
}

impl core::fmt::Debug for FlagDemand {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter.debug_set().entries(self.iter()).finish()
    }
}

impl FromIterator<Flag> for FlagDemand {
    fn from_iter<I: IntoIterator<Item = Flag>>(flags: I) -> Self {
        flags
            .into_iter()
            .fold(Self::NONE, |demand, flag| demand.with(flag))
    }
}

impl Extend<Flag> for FlagDemand {
    fn extend<I: IntoIterator<Item = Flag>>(&mut self, flags: I) {
        for flag in flags {
            *self = self.with(flag);
        }
    }
}

impl From<Vec<Flag>> for FlagDemand {
    fn from(flags: Vec<Flag>) -> Self {
        flags.into_iter().collect()
    }
}

impl From<FlagDemand> for Vec<Flag> {
    fn from(demand: FlagDemand) -> Self {
        demand.iter().collect()
    }
}

/// The static flag effect of one instruction form, projected onto the
/// conceptual [`Flag`] vocabulary.
///
/// Produced by
/// [`ProgramEffectSummary::flag_effects_mask`](crate::ProgramEffectSummary::flag_effects_mask)
/// and [`infer_flag_effects_for_insn`](crate::infer_flag_effects_for_insn)
/// from the conservative program-effect inference, so a consumer can run a
/// flag-liveness analysis over decoded instructions without executing a
/// semantic program. Every set is a *may* set unless stated otherwise; a
/// consumer computing [`FlagDemand`] must treat `reads` as uses and only
/// [`always_defined`](Self::always_defined) as kills.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FlagEffects {
    /// Flags whose incoming value the instruction may read.
    pub reads: FlagDemand,
    /// Flags the instruction may write a defined value to on some path or
    /// form.
    pub writes: FlagDemand,
    /// Flags the instruction may leave architecturally undefined (an
    /// implementation-defined write, never a preserved value).
    pub undefined: FlagDemand,
    /// Flags written, with a defined or an undefined value, on every path of
    /// the selected form. Only these may kill an incoming flag's liveness.
    pub always_defined: FlagDemand,
    /// Inference could not bound the flag effect to the conceptual
    /// vocabulary: the program names a flag-bank register, touches every
    /// flag through an aggregate target, or left the flag dimension unknown.
    /// A consumer must treat every flag as possibly read and must not treat
    /// any flag as killed.
    pub unbounded: bool,
}

impl Default for FlagEffects {
    /// No effect on any flag. (Deliberately not the derived default, whose
    /// [`FlagDemand`] fields would be [`FlagDemand::ALL`].)
    fn default() -> Self {
        Self {
            reads: FlagDemand::NONE,
            writes: FlagDemand::NONE,
            undefined: FlagDemand::NONE,
            always_defined: FlagDemand::NONE,
            unbounded: false,
        }
    }
}

impl FlagEffects {
    /// Flags the instruction may write, defined or undefined.
    pub const fn may_define(self) -> FlagDemand {
        self.writes.union(self.undefined)
    }

    /// Flags a liveness analysis must consider used at this instruction. When
    /// the effect is unbounded, every flag.
    pub const fn uses(self) -> FlagDemand {
        if self.unbounded {
            FlagDemand::ALL
        } else {
            self.reads
        }
    }

    /// Flags a liveness analysis may consider killed by this instruction.
    /// When the effect is unbounded, none.
    pub const fn kills(self) -> FlagDemand {
        if self.unbounded {
            FlagDemand::NONE
        } else {
            self.always_defined
        }
    }
}

#[cfg(test)]
mod flag_demand_tests {
    use super::*;

    #[test]
    fn all_contains_every_flag_and_none_contains_none() {
        for flag in Flag::ALL {
            assert!(FlagDemand::ALL.contains(flag));
            assert!(!FlagDemand::NONE.contains(flag));
        }
        assert_eq!(FlagDemand::default(), FlagDemand::ALL);
        assert!(FlagDemand::ALL.is_all());
        assert!(FlagDemand::NONE.is_empty());
        assert_eq!(FlagDemand::ALL.len(), Flag::ALL.len());
    }

    #[test]
    fn with_without_and_set_algebra_round_trip() {
        let zc = FlagDemand::only(Flag::Zero).with(Flag::Carry);
        assert!(zc.contains(Flag::Zero) && zc.contains(Flag::Carry));
        assert!(!zc.contains(Flag::Sign));
        assert_eq!(zc.without(Flag::Zero), FlagDemand::only(Flag::Carry));
        assert_eq!(zc.without(Flag::Sign), zc);
        assert_eq!(
            zc.union(FlagDemand::only(Flag::Sign)),
            [Flag::Zero, Flag::Sign, Flag::Carry]
                .into_iter()
                .collect::<FlagDemand>()
        );
        assert_eq!(
            zc.intersection(FlagDemand::only(Flag::Carry)),
            FlagDemand::only(Flag::Carry)
        );
        assert_eq!(
            zc.difference(FlagDemand::only(Flag::Carry)),
            FlagDemand::only(Flag::Zero)
        );
        assert!(FlagDemand::ALL.contains_all(zc));
        assert!(!zc.contains_all(FlagDemand::ALL));
        assert_eq!(zc.iter().collect::<Vec<_>>(), vec![Flag::Zero, Flag::Carry]);
        assert_eq!(format!("{zc:?}"), "{Zero, Carry}");
    }

    #[test]
    fn flag_effects_default_touches_nothing() {
        let effects = FlagEffects::default();
        assert_eq!(effects.reads, FlagDemand::NONE);
        assert_eq!(effects.may_define(), FlagDemand::NONE);
        assert_eq!(effects.always_defined, FlagDemand::NONE);
        assert!(!effects.unbounded);
    }

    #[test]
    fn flag_effects_uses_and_kills_respect_unbounded() {
        let exact = FlagEffects {
            reads: FlagDemand::only(Flag::Carry),
            writes: FlagDemand::ALL.without(Flag::AuxCarry),
            undefined: FlagDemand::only(Flag::AuxCarry),
            always_defined: FlagDemand::ALL,
            unbounded: false,
        };
        assert_eq!(exact.uses(), FlagDemand::only(Flag::Carry));
        assert_eq!(exact.kills(), FlagDemand::ALL);
        assert_eq!(exact.may_define(), FlagDemand::ALL);
        let unbounded = FlagEffects {
            unbounded: true,
            ..exact
        };
        assert_eq!(unbounded.uses(), FlagDemand::ALL);
        assert_eq!(unbounded.kills(), FlagDemand::NONE);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn serde_round_trips_as_a_flag_list() {
        let demand = FlagDemand::only(Flag::Overflow).with(Flag::Zero);
        let json = serde_json::to_string(&demand).unwrap();
        assert_eq!(json, r#"["Zero","Overflow"]"#);
        let decoded: FlagDemand = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, demand);
        let all: FlagDemand = serde_json::from_str(
            r#"["Zero","Sign","Carry","Overflow","Parity","AuxCarry","Zero"]"#,
        )
        .unwrap();
        assert_eq!(all, FlagDemand::ALL);
        let effects = FlagEffects {
            reads: FlagDemand::NONE,
            writes: FlagDemand::ALL,
            undefined: FlagDemand::NONE,
            always_defined: FlagDemand::ALL,
            unbounded: false,
        };
        let json = serde_json::to_string(&effects).unwrap();
        assert_eq!(serde_json::from_str::<FlagEffects>(&json).unwrap(), effects);
    }
}
