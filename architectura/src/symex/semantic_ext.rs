//! Semantic operations as bitwright extension operations.
//!
//! A registered semantic operation that is pure, deterministic, total, choice-free, not
//! occurrence-sensitive, has an exact evaluator and takes one to three arguments, becomes a
//! bitwright [`ExtOp`] in the arena's bitwright context once the arena invokes it: its
//! projections then have exact values, the descriptor's known bits as facts, and take part in
//! constraints, instead of being opaque. A built-in qualifies as it is (a test checks its
//! contract); any other descriptor must also pass [`check_extension_contract`], whose result is
//! remembered in this arena. Other operations stay opaque. `ExprFactDb` can still apply
//! their known-bits transfer unless the descriptor failed its contract check.
//!
//! The mapping follows the registry: operations are appended to the bitwright registry as they
//! qualify (in identity order), so every node already built keeps its meaning, and an identity
//! whose descriptor changed (a replaced registry) is unmapped and, if the new descriptor
//! qualifies, mapped again as a new operation. Mapping never fails a query: past the bitwright
//! registry's capacity, or on any registration error, an operation stays opaque.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use crate::simplify::KnownBits as ArchKnownBits;
use architectura_core::ExactBitVec;
use bitwright::ext::{ExtOp, ExtSig, Registry};
use bitwright::{BitVec, KnownBits, Width};

use crate::symex::{ExprArena, SemanticOpDescriptor, SemanticRegistry, SemanticTotality};

/// The widths a descriptor's validator accepts for some argument widths: the invocation width
/// and the output widths and roles.
type Validated = Option<(u16, Vec<(&'static str, u16)>)>;

/// A semantic operation descriptor as a bitwright extension operation.
struct DescriptorOp {
    d: SemanticOpDescriptor,
    name: String,
    /// Validations by argument widths (the validator needs an arena; this keeps it off the hot
    /// path).
    validated: Mutex<HashMap<Vec<u16>, Validated>>,
    /// Set when the evaluator refused arguments of widths the operation accepts. bitwright's
    /// evaluation cannot fail, so such a call leaves its outputs at zero: a contract breach
    /// that `check_extension_contract` reports.
    refused: AtomicBool,
}

impl DescriptorOp {
    /// The operation at `position` in an arena's bitwright registry. The position makes the
    /// name unique there (descriptor identities with different spellings could otherwise map
    /// to one name).
    fn new(d: SemanticOpDescriptor, position: usize) -> DescriptorOp {
        // Letters, digits and `_`; `.` separates the parts.
        let clean = |s: &str| -> String {
            s.chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '_' {
                        c
                    } else {
                        '_'
                    }
                })
                .collect()
        };
        let name = format!(
            "s{position}.{}.{}.r{}",
            clean(d.id.namespace),
            clean(d.id.name),
            d.id.revision
        );
        DescriptorOp {
            d,
            name,
            validated: Mutex::new(HashMap::new()),
            refused: AtomicBool::new(false),
        }
    }

    fn validate(&self, widths: &[u16]) -> Validated {
        let mut cache = self.validated.lock().ok()?;
        if let Some(v) = cache.get(widths) {
            return v.clone();
        }
        let v = (|| {
            let mut scratch = ExprArena::new(64);
            let args: Vec<_> = widths
                .iter()
                .map(|&w| scratch.fresh_symbol(w))
                .collect::<Result<_, _>>()
                .ok()?;
            let (width, spec) = (self.d.validate)(&scratch, self.d.id, &args).ok()?;
            Some((width, spec.iter().map(|(r, w)| (r.name, *w)).collect()))
        })();
        cache.insert(widths.to_vec(), v.clone());
        v
    }

    fn widths(args: &[BitVec]) -> Vec<u16> {
        args.iter().map(|a| a.width().bits()).collect()
    }
}

/// Whether `d` can be a bitwright extension operation.
fn mappable(d: &SemanticOpDescriptor) -> bool {
    d.pure
        && d.deterministic
        && !d.introduces_choice
        && !d.occurrence_sensitive
        && !d.reads_memory
        && !d.writes_memory
        && !d.may_fault
        && !d.changes_control
        && d.totality == SemanticTotality::Total
        && d.exact_evaluator.is_some()
        && (1..=bitwright::ext::MAX_ARGS).contains(&usize::from(d.input_count))
        && (1..=bitwright::ext::MAX_OUTPUTS).contains(&usize::from(d.output_count))
}

pub(crate) fn to_exact(v: &BitVec) -> Option<ExactBitVec> {
    ExactBitVec::new(v.width().bits(), v.limbs()).ok()
}

pub(crate) fn from_exact(v: &ExactBitVec) -> Option<BitVec> {
    BitVec::from_limbs(Width::new(v.bits()).ok()?, v.limbs()).ok()
}

/// bitwright known bits in Architectura's representation.
pub(crate) fn to_arch_known(k: &KnownBits) -> Option<ArchKnownBits> {
    ArchKnownBits::from_limb_slices(
        k.width().bits(),
        k.known_zero().limbs(),
        k.known_one().limbs(),
    )
}

/// Architectura known bits in bitwright's representation.
pub(crate) fn from_arch_known(k: &ArchKnownBits) -> Option<KnownBits> {
    let w = Width::new(k.width()).ok()?;
    let n = usize::from(k.width()).div_ceil(64);
    let zero: Vec<u64> = (0..n).map(|i| k.known_zero_limb(i).unwrap_or(0)).collect();
    let one: Vec<u64> = (0..n).map(|i| k.known_one_limb(i).unwrap_or(0)).collect();
    KnownBits::new(
        BitVec::wrapping_from_limbs(w, &zero),
        BitVec::wrapping_from_limbs(w, &one),
    )
}

impl ExtOp for DescriptorOp {
    fn name(&self) -> &str {
        &self.name
    }

    fn revision(&self) -> u32 {
        self.d.id.revision
    }

    fn signature(&self, args: &[Width]) -> Result<ExtSig, String> {
        if args.len() != usize::from(self.d.input_count) {
            return Err(format!(
                "{} arguments, not {}",
                args.len(),
                self.d.input_count
            ));
        }
        let widths: Vec<u16> = args.iter().map(|w| w.bits()).collect();
        let (_, outputs) = self
            .validate(&widths)
            .ok_or_else(|| "the descriptor's validator refuses these widths".to_string())?;
        let outputs: Vec<(&'static str, Width)> = outputs
            .iter()
            .map(|&(r, w)| Width::new(w).map(|w| (r, w)).map_err(|e| e.to_string()))
            .collect::<Result<_, _>>()?;
        Ok(ExtSig::new(&outputs))
    }

    fn eval(&self, args: &[BitVec], out: &mut [BitVec]) {
        let values = self.validate(&Self::widths(args)).and_then(|(width, _)| {
            let exact: Vec<ExactBitVec> = args.iter().map(to_exact).collect::<Option<_>>()?;
            self.d.exact_evaluator?(self.d.id, width, &exact).ok()
        });
        // Bitwright preinitializes every output to zero. A short tuple
        // would silently turn a missing projection into a constant.
        let Some(values) = values.filter(|values| values.len() == out.len()) else {
            self.refused.store(true, Ordering::Relaxed);
            return;
        };
        for (slot, v) in out.iter_mut().zip(values.iter()) {
            match from_exact(v) {
                Some(v) if v.width() == slot.width() => *slot = v,
                _ => self.refused.store(true, Ordering::Relaxed),
            }
        }
    }

    fn known_bits(&self, args: &[KnownBits], out: &mut [KnownBits]) {
        let Some(transfer) = self.d.known_bits_transfer else {
            return;
        };
        let widths: Vec<u16> = args.iter().map(|k| k.width().bits()).collect();
        if self.validate(&widths).is_none() {
            return;
        }
        let Some(arch): Option<Vec<ArchKnownBits>> = args.iter().map(to_arch_known).collect()
        else {
            return;
        };
        for (k, slot) in out.iter_mut().enumerate() {
            let Ok(k16) = u16::try_from(k) else {
                continue;
            };
            // The width argument is the projection's, as `ExprFactDb` passes it.
            if let Some(kb) = transfer(self.d.id, slot.width().bits(), k16, &arch)
                .and_then(|kb| from_arch_known(&kb))
                && kb.width() == slot.width()
            {
                *slot = kb;
            }
        }
    }
}

/// Whether `d` is exactly one of the built-in descriptors.
pub(crate) fn is_builtin(d: &SemanticOpDescriptor) -> bool {
    crate::symex::semantic::builtin_from_id(d.id).is_some_and(|op| op.descriptor() == *d)
}

/// Runs bitwright's extension-operation contract self-test on `descriptor` as the operation
/// it becomes in the arena (known bits against the evaluator, determinism, declared widths, at
/// many argument widths), and fails if the evaluator refused any arguments it was given. `Ok`
/// also for a descriptor that stays opaque (nothing to check). An arena maps a descriptor only
/// if this passes; built-ins are covered by a test instead.
pub fn check_extension_contract(descriptor: &SemanticOpDescriptor) -> Result<(), String> {
    if !mappable(descriptor) {
        return Ok(());
    }
    let op = DescriptorOp::new(*descriptor, 0);
    bitwright::ext::check(&op).map_err(|e| e.to_string())?;
    if op.refused.load(Ordering::Relaxed) {
        return Err(format!(
            "`{}` is declared total but its evaluator refused arguments or returned invalid outputs",
            op.name
        ));
    }
    Ok(())
}

/// Bound the work retained for custom descriptors to the lifetime of this arena.
/// A failed check is cached too. Built-ins are checked by the test suite.
const CHECK_MEMO_CAP: usize = 1024;

impl super::shadow::Shadow {
    fn contract_holds(&mut self, d: &SemanticOpDescriptor) -> bool {
        if is_builtin(d) {
            return true;
        }
        if let Some(&(_, holds)) = self.checked.iter().find(|(e, _)| e == d) {
            return holds;
        }
        let holds = check_extension_contract(d).is_ok();
        if self.checked.len() < CHECK_MEMO_CAP {
            self.checked.push((*d, holds));
        }
        holds
    }
}

impl ExprArena {
    /// Makes the invoked semantic operations of `registry` meaningful in this arena's
    /// bitwright context (those that can be; see the module docs). `epoch` identifies the
    /// registry contents (it must change when they do), and `invoked` is every invocation so
    /// far, append-only while `epoch` is unchanged; `operation` names each one's operation.
    /// Never fails: an operation that cannot be mapped stays opaque.
    ///
    /// The call is cheap when nothing changed, and while the registry is unchanged it only
    /// looks at the invocations added since the last call: everything before them was mapped
    /// or found unmappable then, and nothing that decided it can have changed. Rescanning
    /// them made a caller that alternates invoking and asking for facts -- a rule pack
    /// evaluating templates -- quadratic in its invocations.
    ///
    /// Mapping follows the registry: an operation whose descriptor changed under its identity
    /// (a replaced registry) is unmapped, and mapped again as a new operation if the new
    /// descriptor qualifies. Every translation is forgotten when the mapping changes.
    pub(crate) fn sync_semantics<T>(
        &self,
        registry: &SemanticRegistry,
        epoch: u64,
        invoked: &[T],
        operation: impl Fn(&T) -> crate::symex::SemanticOpId,
    ) {
        let mut sh = self.shadow.borrow_mut();
        // The invocations already synced under this registry, or `None` when the registry
        // changed (or nothing was synced yet) and every invocation must be looked at again.
        let synced = match sh.semantic_key {
            Some((e, n)) if e == epoch && n <= invoked.len() => Some(n),
            _ => None,
        };
        if synced == Some(invoked.len()) {
            return;
        }
        sh.semantic_key = Some((epoch, invoked.len()));
        let mapped = std::mem::take(&mut sh.mapped);
        let mut changed = false;
        if synced.is_none() {
            sh.rejected.clear();
            // Unmap what the registry no longer describes the same way.
            let before = sh.semantics.len();
            sh.semantics
                .retain(|id, &mut (_, position)| registry.get(*id) == Some(&mapped[position]));
            changed = sh.semantics.len() != before;
        }
        let mut candidates: Vec<SemanticOpDescriptor> = invoked[synced.unwrap_or(0)..]
            .iter()
            .map(operation)
            .filter(|id| !sh.semantics.contains_key(id) && !sh.rejected.contains(id))
            .filter_map(|id| registry.get(id).copied())
            .filter(mappable)
            .collect();
        candidates.sort_by_key(|d| d.id);
        candidates.dedup_by_key(|d| d.id);
        candidates.retain(|d| {
            if sh.contract_holds(d) {
                true
            } else {
                sh.rejected.insert(d.id);
                false
            }
        });
        let room = bitwright::ext::MAX_OPS.saturating_sub(mapped.len());
        candidates.truncate(room);
        if !candidates.is_empty() {
            // Every operation registered so far again, at its position (bitwright registries
            // only grow), then the new ones; all were checked when they qualified.
            let all: Vec<SemanticOpDescriptor> =
                mapped.iter().chain(candidates.iter()).copied().collect();
            let built = all
                .iter()
                .enumerate()
                .try_fold(Registry::builder(), |b, (position, d)| {
                    b.register_unchecked(DescriptorOp::new(*d, position))
                })
                .map(|b| Arc::new(b.build()));
            if let Ok(reg) = built
                && sh.cx.extend_registry(reg.clone()).is_ok()
            {
                for (position, d) in all.iter().enumerate().skip(mapped.len()) {
                    if let Some(ext) = reg.id(&DescriptorOp::new(*d, position).name) {
                        sh.semantics.insert(d.id, (ext, position));
                    }
                }
                sh.mapped = all;
                changed = true;
            } else {
                sh.mapped = mapped;
            }
        } else {
            sh.mapped = mapped;
        }
        if changed {
            // Projections translated before now mean something else.
            sh.forget_translations();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symex::{SemanticExprArena, SemanticOp};

    #[test]
    fn missing_extension_outputs_are_not_zeroes() {
        let descriptor = SemanticOpDescriptor {
            exact_evaluator: Some(|_, _, _| Ok(Default::default())),
            known_bits_transfer: None,
            ..SemanticOp::AddWithCarry.descriptor()
        };
        assert!(check_extension_contract(&descriptor).is_err());
    }

    #[test]
    fn rejected_transfer_cannot_reenter_through_opaque_projection_facts() {
        let mut arena = SemanticExprArena::default();
        let descriptor = SemanticOpDescriptor {
            known_bits_transfer: Some(|_, width, _, _| {
                to_arch_known(&KnownBits::constant(&BitVec::zero(Width::new(width).ok()?)))
            }),
            ..SemanticOp::FunnelShiftLeft.descriptor()
        };
        *arena.registry_mut() = SemanticRegistry::default();
        arena.registry_mut().register(descriptor).unwrap();
        let x = arena.expressions_mut().fresh_symbol(8).unwrap();
        let zero = arena.expressions_mut().imm(0, 8).unwrap();
        // Funnel shift by zero preserves x, which can have any value.
        let out = arena
            .invoke_registered(descriptor.id, &[x, x, zero])
            .unwrap()[0];
        let facts = arena.facts(out).unwrap();
        assert_eq!(facts.known, ArchKnownBits::unknown(8).unwrap());
        assert!(arena
            .expressions()
            .shadow
            .borrow_mut()
            .rejected
            .contains(&descriptor.id));
    }
}
