//! Post-lowering cleanup over a program's micro-op list.
//!
//! `archsemc` used to emit exactly what it lowered. Nothing in the
//! `.asem` -> `SemProgram` -> `IrEmitter` path ran a simplifier, so a value
//! that no one read, or a computation that did not vary between lanes, was
//! written into the checked-in table and re-emitted on every lift.
//! `archsem-simplify` implements the equivalent folds, but its reverse
//! dependencies are `archsem-benchmarks`, `archsem-ref`, `archsem-examples`
//! and `archsem-symex` — none of them on the generation path.
//!
//! Two passes run here, both semantics-preserving:
//!
//! * **Dead-value elimination** drops a pure op whose destination no slot ever
//!   reads.
//! * **Loop-invariant hoisting** lifts a pure op out of a `static for` body
//!   when none of its inputs vary between lanes.
//!
//! # Soundness
//!
//! The analysis never enumerates the reads of an arbitrary micro-op. Only a
//! whitelist of variants with known, side-effect-free shapes is understood;
//! **anything else is treated as reading every slot in the program**. An op
//! outside the whitelist therefore keeps every value alive and blocks nothing —
//! a new `MicroOpRef` variant loses optimisation, never correctness.
//!
//! The same applies to `Return`, whose `EffectSpec` can carry slots (a branch
//! condition, a call's link value, a computed return address): it is not in the
//! whitelist, so it pins every slot.

use std::collections::{BTreeSet, HashSet};

use architectura_core::vm::{ImmExprRef, MicroOpRef, Slot};

/// What a whitelisted op does with slots: `(reads, write)`.
///
/// `None` means "not understood" — the caller must fall back to pinning
/// everything.
pub(crate) fn pure_shape(op: &MicroOpRef<'_>) -> Option<(Vec<Slot>, Slot)> {
    use MicroOpRef as M;
    Some(match op {
        // Values with no architectural effect and no fault or trap path.
        M::Const { dst, .. } => (vec![], *dst),
        M::ReadReg { dst, reg, .. } => match reg {
            architectura_core::RegRef::Indexed { index, .. } => (vec![*index], *dst),
            _ => (vec![], *dst),
        },
        M::ReadFlag { dst, .. } => (vec![], *dst),
        M::ReadWriteMask { dst, .. } => (vec![], *dst),
        M::UnOp { dst, a, .. } => (vec![*a], *dst),
        M::Zext { dst, a, .. } | M::Sext { dst, a, .. } | M::Trunc { dst, a, .. } => {
            (vec![*a], *dst)
        }
        M::Snapshot { dst, a, .. } => (vec![*a], *dst),
        M::Cmp { dst, a, b, .. } => (vec![*a, *b], *dst),
        M::Select { dst, cond, a, b } => (vec![*cond, *a, *b], *dst),
        M::Lut { dst, idx, .. } => (vec![*idx], *dst),
        M::VExtract { dst, vec, .. } => (vec![*vec], *dst),
        M::VInsert { dst, vec, elem, .. } => (vec![*vec, *elem], *dst),
        M::VBroadcast { dst, scalar, .. } => (vec![*scalar], *dst),
        M::VShuffle { dst, a, b, .. } => (vec![*a, *b], *dst),
        M::FpUnary { dst, a, .. } => (vec![*a], *dst),
        M::FpConvert { dst, a, .. } => (vec![*a], *dst),
        M::FpToInt { dst, a, .. } => (vec![*a], *dst),
        M::IntToFp { dst, a, .. } => (vec![*a], *dst),
        M::FpBinOp { dst, a, b, .. } => (vec![*a, *b], *dst),
        M::FpCompare { dst, a, b, .. } => (vec![*a, *b], *dst),
        M::FpFma { dst, a, b, c, .. } => (vec![*a, *b, *c], *dst),
        M::VecUnOp { dst, a, .. } => (vec![*a], *dst),
        M::VecReduce { dst, a, .. } => (vec![*a], *dst),
        M::VecIntToFp { dst, a, .. } => (vec![*a], *dst),
        M::VecFpToInt { dst, a, .. } => (vec![*a], *dst),
        M::VecFpUnary { dst, a, .. } => (vec![*a], *dst),
        M::VecBinOp { dst, a, b, .. } => (vec![*a, *b], *dst),
        M::VecCompare { dst, a, b, .. } => (vec![*a, *b], *dst),
        M::VecFpBinOp { dst, a, b, .. } => (vec![*a, *b], *dst),
        M::VecFpCompare { dst, a, b, .. } => (vec![*a, *b], *dst),
        M::VecShiftVar { dst, a, count, .. } => (vec![*a, *count], *dst),
        M::VecFpFma { dst, a, b, c, .. } => (vec![*a, *b, *c], *dst),
        // `BinOp` is split: the partial operations carry a verification
        // obligation (a divisor that must be nonzero, a shift count that must
        // be below the width). Dropping one is fine — nothing depends on a
        // value nobody reads — but *hoisting* one out of a loop that may run
        // zero times would introduce an obligation the program never had, so
        // `hoistable` excludes them below.
        M::BinOp { dst, a, b, .. } => (vec![*a, *b], *dst),
        _ => return None,
    })
}

/// Reads of an op that is *not* removable but whose slot use is known.
///
/// Without this every program would pin every slot: a `WriteOp` or a `Return`
/// appears in essentially all of them, and falling back to "reads everything"
/// for those disables dead-value elimination entirely. `None` keeps the
/// conservative meaning.
pub(crate) fn effect_reads(op: &MicroOpRef<'_>) -> Option<Vec<Slot>> {
    use MicroOpRef as M;
    Some(match op {
        M::WriteOp { src, .. } => vec![*src],
        M::WriteMasked { src, .. } => vec![*src],
        M::WriteWriteMask { src, .. } => vec![*src],
        M::WriteRegCond { reg, src, cond, .. } => {
            let mut reads = vec![*src, *cond];
            if let architectura_core::RegRef::Indexed { index, .. } = reg {
                reads.push(*index);
            }
            reads
        }
        M::ApplyWritebackCond { cond, .. } => vec![*cond],
        M::WriteReg { reg, src, .. } => {
            let mut reads = vec![*src];
            if let architectura_core::RegRef::Indexed { index, .. } = reg {
                reads.push(*index);
            }
            reads
        }
        M::WriteFlag { src, .. } => vec![*src],
        // A computed register read is not `pure_shape`: its bank member varies
        // per lane, and a loop that writes the bank must not see it hoisted.
        M::ReadRegComputed { .. } => vec![],
        M::WriteRegComputed { src, .. } => vec![*src],
        M::WriteRegCondComputed { src, cond, .. } => vec![*src, *cond],
        M::Store { addr, src } => vec![*addr, *src],
        M::StoreCond { addr, src, cond }
        | M::StoreContractCond {
            addr, src, cond, ..
        } => vec![*addr, *src, *cond],
        M::ProbeWrite { addr, cond, .. } => {
            let mut reads = vec![*addr];
            reads.extend(*cond);
            reads
        }
        M::Load { addr, .. } | M::LoadContract { addr, .. } => vec![*addr],
        M::StoreContract { addr, src, .. } => vec![*addr, *src],
        M::LoadTry { addr, cond, .. }
        | M::LoadCond { addr, cond, .. }
        | M::LoadContractCond { addr, cond, .. } => {
            vec![*addr, *cond]
        }
        M::EmitFlags { result, a, b, .. } => vec![*result, *a, *b],
        M::EmitFlagsEntry { result, a, b, .. } => vec![*result, *a, *b],
        M::TrapIf { cond, .. } => vec![*cond],
        M::EvalCond { .. } => vec![],
        // Reads no slot, but never removable: a `Choice` materializes an
        // architectural observation, and an `EffAddr`/`MemBase`/`MemIndex`
        // is tied to a decoded operand the verifier tracks.
        M::Choice { .. }
        | M::EffAddr { .. }
        | M::EffOffset { .. }
        | M::MemBase { .. }
        | M::MemIndex { .. }
        | M::ApplyWriteback { .. }
        | M::Fence { .. }
        | M::ClearReservation { .. }
        | M::Transaction { .. }
        | M::Progress { .. }
        | M::Commit
        | M::Fault { .. }
        | M::ReadOp { .. }
        | M::StructuredLoad { .. }
        | M::StructuredStore { .. } => vec![],
        // Only the slot-free terminal is modeled. Every other `EffectSpec`
        // can carry a branch condition, a call's link value or a computed
        // return address, so those keep pinning everything.
        M::Return(architectura_core::vm::EffectSpecRef::FallThrough) => vec![],
        _ => return None,
    })
}

/// The slot an op defines, if its writes are known. `Some(None)` means the op
/// is understood and defines nothing.
pub(crate) fn writes(op: &MicroOpRef<'_>) -> Option<Option<Slot>> {
    use MicroOpRef as M;
    if let Some((_, dst)) = pure_shape(op) {
        return Some(Some(dst));
    }
    Some(match op {
        M::Load { dst, .. }
        | M::LoadCond { dst, .. }
        | M::LoadContract { dst, .. }
        | M::LoadContractCond { dst, .. }
        | M::EffAddr { dst, .. }
        | M::EffOffset { dst, .. }
        | M::MemBase { dst, .. }
        | M::MemIndex { dst, .. }
        | M::Choice { dst, .. }
        | M::EvalCond { dst, .. }
        | M::ReadOp { dst, .. }
        | M::ReadRegComputed { dst, .. } => Some(*dst),
        M::WriteOp { .. }
        | M::WriteMasked { .. }
        | M::WriteWriteMask { .. }
        | M::WriteReg { .. }
        | M::WriteRegCond { .. }
        | M::WriteRegComputed { .. }
        | M::WriteRegCondComputed { .. }
        | M::ApplyWritebackCond { .. }
        | M::WriteFlag { .. }
        | M::Store { .. }
        | M::StoreCond { .. }
        | M::ProbeWrite { .. }
        | M::StoreContractCond { .. }
        | M::StoreContract { .. }
        | M::EmitFlags { .. }
        | M::EmitFlagsEntry { .. }
        | M::TrapIf { .. }
        | M::ApplyWriteback { .. }
        | M::Fence { .. }
        | M::ClearReservation { .. }
        | M::Transaction { .. }
        | M::Progress { .. }
        | M::Commit
        | M::Fault { .. }
        | M::StructuredLoad { .. }
        | M::StructuredStore { .. }
        | M::Return(_) => None,
        _ => return None,
    })
}

/// Whether a whitelisted op may also be lifted out of a loop.
///
/// A `static for` can have a zero iteration count, so hoisting a partial
/// operation would evaluate a division or a shift the program never performed.
fn hoistable(op: &MicroOpRef<'_>) -> bool {
    use architectura_core::BinOp::*;
    status_write(op).is_none()
        && !matches!(
            op,
            MicroOpRef::BinOp {
                op: UDiv | SDiv | URem | SRem | Shl | LShr | AShr | Rol | Ror,
                ..
            } | MicroOpRef::VecBinOp {
                op: UDiv | SDiv | URem | SRem | Shl | LShr | AShr | Rol | Ror,
                ..
            } | MicroOpRef::VecShiftVar { .. }
        )
}

/// The IEEE status slot a whitelisted FP op also defines, besides `dst`.
///
/// `pure_shape` reports one destination, so without this a loop that binds
/// `status(s)` and later reads `s` looked as if `s` were never written in the
/// body, and the read was hoisted above the loop (a stale, pre-loop status).
fn status_write(op: &MicroOpRef<'_>) -> Option<Slot> {
    use MicroOpRef as M;
    match op {
        M::FpConvert { status, .. }
        | M::FpCompare { status, .. }
        | M::VecFpCompare { status, .. } => *status,
        _ => None,
    }
}

/// The nested op lists a variant carries, if any.
pub(crate) fn bodies<'a>(op: &MicroOpRef<'a>) -> Vec<&'a [MicroOpRef<'a>]> {
    match op {
        MicroOpRef::StaticIf { then, els, .. } => vec![then, els],
        MicroOpRef::Unroll { body, .. } => vec![body],
        MicroOpRef::VLoop { body, .. } => vec![body],
        _ => vec![],
    }
}

/// Whether an immediate expression mentions a loop lane index — the enclosing
/// loop's or an outer one's. An outer lane is invariant in the innermost loop,
/// but hoisting it one level out would change which loop it names, so it pins
/// the op exactly as the innermost lane does.
fn mentions_lane(expr: &ImmExprRef<'_>) -> bool {
    use ImmExprRef as I;
    match expr {
        I::Lane | I::OuterLane(_) => true,
        I::Add(a, b)
        | I::Sub(a, b)
        | I::Mul(a, b)
        | I::Shl(a, b)
        | I::Shr(a, b)
        | I::And(a, b)
        | I::Xor(a, b)
        | I::Div(a, b) => mentions_lane(a) || mentions_lane(b),
        I::Mask(a) => mentions_lane(a),
        _ => false,
    }
}

/// Every immediate expression an op carries, for the lane check.
fn immediates<'a, 'b>(op: &'b MicroOpRef<'a>) -> Vec<&'b ImmExprRef<'a>> {
    use MicroOpRef as M;
    match op {
        M::Const { val, w, .. } => vec![val, w],
        M::UnOp { w, .. }
        | M::BinOp { w, .. }
        | M::Zext { w, .. }
        | M::Sext { w, .. }
        | M::Trunc { w, .. }
        | M::Snapshot { w, .. }
        | M::ReadReg { w, .. }
        | M::ReadWriteMask { w, .. }
        | M::FpUnary { w, .. }
        | M::FpBinOp { w, .. }
        | M::FpCompare { w, .. }
        | M::FpFma { w, .. } => vec![w],
        M::VExtract {
            lane, elem_bits, ..
        } => vec![lane, elem_bits],
        M::VInsert { lane, .. } => vec![lane],
        M::VBroadcast {
            elem_bits, lanes, ..
        }
        | M::VecUnOp {
            elem_bits, lanes, ..
        }
        | M::VecBinOp {
            elem_bits, lanes, ..
        }
        | M::VecCompare {
            elem_bits, lanes, ..
        }
        | M::VecReduce {
            elem_bits, lanes, ..
        }
        | M::VecShiftVar {
            elem_bits, lanes, ..
        }
        | M::VecFpBinOp {
            elem_bits, lanes, ..
        }
        | M::VecFpUnary {
            elem_bits, lanes, ..
        }
        | M::VecFpCompare {
            elem_bits, lanes, ..
        }
        | M::VecFpFma {
            elem_bits, lanes, ..
        }
        | M::VecIntToFp {
            elem_bits, lanes, ..
        }
        | M::VecFpToInt {
            elem_bits, lanes, ..
        } => vec![elem_bits, lanes],
        M::Lut { elem_bits, .. } => vec![elem_bits],
        M::FpConvert { from, to, .. } | M::FpConvertEx { from, to, .. } => vec![from, to],
        M::FpToInt { to, .. } | M::IntToFp { to, .. } => vec![to],
        // Anything else is not in the pure whitelist, so it is never a
        // hoisting candidate and its immediates do not matter.
        _ => vec![],
    }
}

/// Collect every slot that any op reads, treating an unrecognised op as
/// reading all `n_slots` slots.
fn collect_reads(ops: &[MicroOpRef<'_>], n_slots: Slot, reads: &mut HashSet<Slot>) {
    for op in ops {
        match pure_shape(op)
            .map(|(sources, _)| sources)
            .or_else(|| effect_reads(op))
        {
            Some(sources) => reads.extend(sources),
            None => {
                // Not understood: pin everything. Atomics, intrinsics,
                // structured vector memory and every non-fallthrough terminal
                // land here.
                reads.extend(0..n_slots);
            }
        }
        for body in bodies(op) {
            collect_reads(body, n_slots, reads);
        }
    }
}

/// Whether an unread value should be rejected outright.
///
/// Off by default: it turns sources that compile today into errors, which is a
/// language-policy change rather than a bug fix. `ARCHSEMC_DENY_DEAD_VALUES=1`
/// (or `archsemc build --deny-dead-values`) turns it on, which is how CI can
/// hold the corpus at zero once it is clean.
pub fn deny_dead_values() -> bool {
    std::env::var_os("ARCHSEMC_DENY_DEAD_VALUES").is_some_and(|v| v != "0")
}

/// Slots defined by a pure op that nothing ever reads.
///
/// These are reported rather than deleted. The checked-in tables are meant to
/// be a faithful transcription of the `.asem` source, and this repository's
/// parity tests are built on exactly that property — silently dropping an
/// authored value would fix the table while leaving the source misleading,
/// which is the state tbm.asem was in (nine templates each declaring two
/// inverted operands and using at most one).
pub fn dead_values(ops: &[MicroOpRef<'_>], n_slots: Slot) -> BTreeSet<Slot> {
    let mut reads = HashSet::new();
    collect_reads(ops, n_slots, &mut reads);
    let mut dead = BTreeSet::new();
    collect_dead(ops, &reads, &mut dead);
    dead
}

fn collect_dead(ops: &[MicroOpRef<'_>], reads: &HashSet<Slot>, dead: &mut BTreeSet<Slot>) {
    for op in ops {
        if let Some((_, dst)) = pure_shape(op)
            && !reads.contains(&dst)
        {
            dead.insert(dst);
        }
        for body in bodies(op) {
            collect_dead(body, reads, dead);
        }
    }
}

fn leak(ops: Vec<MicroOpRef<'static>>) -> &'static [MicroOpRef<'static>] {
    Box::leak(ops.into_boxed_slice())
}

/// Lift pure, lane-independent ops out of `static for` bodies.
///
/// An op is hoisted when it is pure and hoistable, mentions no `Lane` in any
/// immediate, reads only slots defined outside the loop (computed to a fixpoint,
/// so hoisting one op can make its consumer hoistable too), and is the only
/// writer of its destination within the body.
fn hoist_invariants(ops: &mut Vec<MicroOpRef<'static>>, hoisted: &mut usize) {
    let mut out: Vec<MicroOpRef<'static>> = Vec::with_capacity(ops.len());
    for op in ops.drain(..) {
        match op {
            MicroOpRef::StaticIf { pred, then, els } => {
                let mut t = then.to_vec();
                let mut e = els.to_vec();
                hoist_invariants(&mut t, hoisted);
                hoist_invariants(&mut e, hoisted);
                out.push(MicroOpRef::StaticIf {
                    pred,
                    then: leak(t),
                    els: leak(e),
                });
            }
            MicroOpRef::Unroll { count, body } => {
                let mut inner = body.to_vec();
                hoist_invariants(&mut inner, hoisted);
                // A single-iteration `static for` repeats nothing, so there is
                // no emission to save -- and pcmpstr.asem uses `0 .. 1` loops
                // as *phase wrappers*, whose top-level positions its parity
                // test and the `compound(..)` mechanism both describe. Leave
                // them exactly as authored.
                let lifted = if matches!(count, ImmExprRef::Lit(1)) {
                    Vec::new()
                } else {
                    split_invariants(&mut inner)
                };
                *hoisted += lifted.len();
                out.extend(lifted);
                out.push(MicroOpRef::Unroll {
                    count,
                    body: leak(inner),
                });
            }
            other => out.push(other),
        }
    }
    *ops = out;
}

/// Remove the loop-invariant prefix-closure from `body`, returning it in the
/// order it must be emitted before the loop.
fn split_invariants(body: &mut Vec<MicroOpRef<'static>>) -> Vec<MicroOpRef<'static>> {
    // Slots written anywhere inside the loop, and how many ops write each.
    // Nested arms and loops count too: a slot they redefine is not invariant
    // even if the top-level definition looks like it is.
    let mut writers: std::collections::HashMap<Slot, usize> = std::collections::HashMap::new();
    fn tally(ops: &[MicroOpRef<'_>], writers: &mut std::collections::HashMap<Slot, usize>) -> bool {
        for op in ops {
            if let Some(status) = status_write(op) {
                *writers.entry(status).or_default() += 1;
            }
            match writes(op) {
                Some(Some(dst)) => *writers.entry(dst).or_default() += 1,
                Some(None) => {}
                // An op whose writes are not understood could redefine any
                // slot, so nothing in this body can be safely hoisted.
                None => return false,
            }
            for body in bodies(op) {
                if !tally(body, writers) {
                    return false;
                }
            }
        }
        true
    }
    if !tally(body, &mut writers) {
        return Vec::new();
    }

    let mut invariant: BTreeSet<usize> = BTreeSet::new();
    let mut defined_outside: HashSet<Slot> = HashSet::new();
    loop {
        let mut changed = false;
        for (index, op) in body.iter().enumerate() {
            if invariant.contains(&index) {
                continue;
            }
            let Some((sources, dst)) = pure_shape(op) else {
                continue;
            };
            if !hoistable(op) || !bodies(op).is_empty() {
                continue;
            }
            if writers.get(&dst).copied().unwrap_or(0) != 1 {
                continue;
            }
            if immediates(op).into_iter().any(mentions_lane) {
                continue;
            }
            let ready = sources
                .iter()
                .all(|slot| !writers.contains_key(slot) || defined_outside.contains(slot));
            if ready {
                invariant.insert(index);
                defined_outside.insert(dst);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    if invariant.is_empty() {
        return Vec::new();
    }
    let mut lifted = Vec::with_capacity(invariant.len());
    let mut kept = Vec::with_capacity(body.len() - invariant.len());
    for (index, op) in body.drain(..).enumerate() {
        if invariant.contains(&index) {
            lifted.push(op);
        } else {
            kept.push(op);
        }
    }
    *body = kept;
    lifted
}

/// Hoist loop-invariant work out of every `static for` body.
///
/// Unlike dropping a value, this changes only *where* a computation happens,
/// not which values the program defines, so the source stays an honest
/// description of the table either way.
pub fn run(ops: &mut Vec<MicroOpRef<'static>>) -> usize {
    let mut hoisted = 0;
    hoist_invariants(ops, &mut hoisted);
    hoisted
}
