//! Relations between sets of observable behaviors.

/// A directional relation between a left and a right behavior set.
///
/// The direction is intentionally explicit: `LeftRefinesRight` means every
/// behavior admitted by the left side is admitted by the right side and the
/// right admits at least one additional behavior, while `RightRefinesLeft`
/// means the strict converse. `Unknown` is a first-class result;
/// it must not be read as equivalence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum BehaviorRelation {
    /// Both sides admit exactly the same observable behaviors.
    Equivalent,
    /// The left behavior set is a proper subset of the right behavior set.
    LeftRefinesRight,
    /// The right behavior set is a proper subset of the left behavior set.
    RightRefinesLeft,
    /// No sound relation is claimed.
    Unknown,
}
