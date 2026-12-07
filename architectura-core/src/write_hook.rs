//! Dispatch-time register write hooks (Asem `write_hook`).
//!
//! A write hook is a program transformer an architecture applies at dispatch:
//! for a decoded instruction with at least one operand in a register class (and
//! none wider than `max_bits`), every write to a class register in a program is
//! bracketed by the hook's `before_write` and `after_write` op templates, and
//! the hook's `prologue` runs once. For a structured load it runs at the first
//! hooked operation so the instruction can check access before reading wider
//! register state. ARM64 uses it for the V registers'
//! overlap with the scalable Z storage: a fixed-width write keeps the low
//! 128 bits the program wrote and zeroes (or, by a constrained-unpredictable
//! choice, preserves) the storage above it, up to the current vector length.
//!
//! Template slots are **hook-relative**: template slot `k` becomes
//! `original.n_slots + k`, and the result has `original.n_slots + slots`
//! slots. Two sentinels stand for per-site values:
//!
//! - [`HOOK_TARGET_OPERAND`] as a [`RegRef::DecodedOperand`] operand is the
//!   written register. For a decoded operand `k` (a `WriteOp`, a
//!   `VectorTableLookup` destination, or a `DecodedOperand` reference) it
//!   becomes `DecodedOperand { operand: k, parent_bits, extension }` with the
//!   template's parent contract; a named register `id` becomes
//!   `Named(id.at_offset(0))`; any other reference (a class bank `Indexed`
//!   access) is substituted unchanged.
//! - [`HOOK_GUARD_SLOT`] as the `cond` of a template `WriteRegCond` is the
//!   original write's guard: the original `WriteRegCond` condition, or — for an
//!   unconditional write — the template op becomes a plain `WriteReg`.
//!
//! Write sites are `WriteOp` to a decoded class register operand, `WriteReg` /
//! `WriteRegCond` to a class register (named, decoded, or an indexed class
//! bank), and `VectorTableLookup` into a decoded class register operand. Each
//! becomes `before_write`, the original op, `after_write`. `StaticIf` and
//! `Unroll` bodies are rewritten recursively. With a [`WriteHookListSpill`], a
//! `StructuredLoad` whose list operand holds class registers is a write site
//! for each such register: `before_write` runs once per register with its
//! single bound value placed at `spill.first + i`, then the load, then per
//! register a snapshot of that value back into the bound slot followed by
//! `after_write` (unguarded). Without a spill, structured loads are untouched.
//!
//! The result keeps the original revision, remaps compound member boundaries
//! onto the rewritten top-level ops, and takes the identity
//! `hook.identity` with `{mnemonic}` replaced by the lower-cased mnemonic and
//! `{hash}` by the 16-digit FNV-1a/64 hash of its canonical encoding.
use crate::vm::{MicroOpRef, RegRef, SemProgram, Slot};
use crate::{InsnView, OperandView, RegisterId};

/// Operand index naming the hook's written register in a template.
pub const HOOK_TARGET_OPERAND: u8 = u8::MAX;
/// Slot naming the original write's guard in a template `WriteRegCond`.
pub const HOOK_GUARD_SLOT: Slot = Slot::MAX;

/// A register bank: `count` registers of architecture `arch` from `first_cid`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RegisterClassSpec {
    pub arch: u8,
    pub first_cid: u32,
    pub count: u32,
}

impl RegisterClassSpec {
    /// Whether `id` is a member (sub-register offset and role are ignored).
    #[must_use]
    pub const fn contains(self, id: RegisterId) -> bool {
        id.arch == self.arch && id.cid >= self.first_cid && id.cid - self.first_cid < self.count
    }
}

/// Where `before_write`'s single value is parked per register of a
/// multi-register `StructuredLoad`, and how it is restored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WriteHookListSpill {
    /// First hook-relative spill slot; register `i` uses `first + i`.
    pub first: Slot,
    /// Maximum list length; longer lists leave the program unhooked.
    pub count: u16,
    /// The hook-relative slot `before_write` binds.
    pub saved: Slot,
    /// That value's width, for the restoring snapshot.
    pub width: u16,
}

/// A compiled write hook; see the module documentation.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct WriteHookRef<'a> {
    pub name: &'a str,
    pub class: RegisterClassSpec,
    /// Instructions with a class operand wider than this are not hooked.
    pub max_bits: u16,
    /// Identity pattern with `{mnemonic}` and `{hash}` placeholders.
    pub identity: &'a str,
    /// Hook-relative slot count appended to the original program's.
    pub slots: u16,
    pub list_spill: Option<WriteHookListSpill>,
    pub prologue: &'a [MicroOpRef<'a>],
    pub before_write: &'a [MicroOpRef<'a>],
    pub after_write: &'a [MicroOpRef<'a>],
}

/// A hook template that the engine cannot instantiate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WriteHookError(pub String);

impl core::fmt::Display for WriteHookError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for WriteHookError {}

/// Rewrite every slot and register field of a hook-vocabulary op. `None` for
/// an op outside the vocabulary.
fn map_op<'a>(
    op: MicroOpRef<'a>,
    slot: &mut impl FnMut(Slot) -> Slot,
    reg: &mut impl FnMut(RegRef, &mut dyn FnMut(Slot) -> Slot) -> RegRef,
    dsts: &mut impl FnMut(&'a [Slot], &mut dyn FnMut(Slot) -> Slot) -> &'a [Slot],
) -> Option<MicroOpRef<'a>> {
    use MicroOpRef as M;
    Some(match op {
        M::Const { dst, val, w } => M::Const {
            dst: slot(dst),
            val,
            w,
        },
        M::Choice { dst, w, request } => M::Choice {
            dst: slot(dst),
            w,
            request,
        },
        M::ReadReg { dst, reg: r, w } => {
            let r = reg(r, slot);
            M::ReadReg {
                dst: slot(dst),
                reg: r,
                w,
            }
        }
        M::WriteReg { reg: r, src, w } => M::WriteReg {
            reg: reg(r, slot),
            src: slot(src),
            w,
        },
        M::WriteRegCond {
            reg: r,
            src,
            cond,
            w,
        } => M::WriteRegCond {
            reg: reg(r, slot),
            src: slot(src),
            cond: slot(cond),
            w,
        },
        M::BinOp { dst, op, a, b, w } => M::BinOp {
            dst: slot(dst),
            op,
            a: slot(a),
            b: slot(b),
            w,
        },
        M::UnOp { dst, op, a, w } => M::UnOp {
            dst: slot(dst),
            op,
            a: slot(a),
            w,
        },
        M::Cmp { dst, op, a, b } => M::Cmp {
            dst: slot(dst),
            op,
            a: slot(a),
            b: slot(b),
        },
        M::Zext { dst, a, w } => M::Zext {
            dst: slot(dst),
            a: slot(a),
            w,
        },
        M::Sext { dst, a, w } => M::Sext {
            dst: slot(dst),
            a: slot(a),
            w,
        },
        M::Trunc { dst, a, w } => M::Trunc {
            dst: slot(dst),
            a: slot(a),
            w,
        },
        M::Snapshot { dst, a, w } => M::Snapshot {
            dst: slot(dst),
            a: slot(a),
            w,
        },
        M::Select { dst, cond, a, b } => M::Select {
            dst: slot(dst),
            cond: slot(cond),
            a: slot(a),
            b: slot(b),
        },
        M::VExtract {
            dst,
            vec,
            lane,
            elem_bits,
        } => M::VExtract {
            dst: slot(dst),
            vec: slot(vec),
            lane,
            elem_bits,
        },
        M::VInsert {
            dst,
            vec,
            elem,
            lane,
        } => M::VInsert {
            dst: slot(dst),
            vec: slot(vec),
            elem: slot(elem),
            lane,
        },
        M::OpaqueIntrinsic {
            dsts: outputs,
            args,
            w,
            descriptor,
        } => M::OpaqueIntrinsic {
            dsts: dsts(outputs, slot),
            args: dsts(args, slot),
            w,
            descriptor,
        },
        _ => return None,
    })
}

fn op_name(op: &dyn std::fmt::Debug) -> String {
    let debug = format!("{op:?}");
    debug
        .split(|c: char| !c.is_ascii_alphanumeric())
        .next()
        .unwrap_or_default()
        .to_owned()
}

fn validate_hook_meta(
    name: &str,
    class: RegisterClassSpec,
    slots: u16,
    list_spill: Option<WriteHookListSpill>,
) -> Result<(), WriteHookError> {
    if class.count == 0 {
        return Err(WriteHookError(format!(
            "write hook `{name}` has an empty register class"
        )));
    }
    if let Some(spill) = list_spill
        && (u32::from(spill.first) + u32::from(spill.count) > u32::from(slots)
            || spill.saved >= slots
            || spill.count == 0)
    {
        return Err(WriteHookError(format!(
            "write hook `{name}`: list spill slots {}..{} (saving slot {}) exceed the hook's {slots} slot(s)",
            spill.first,
            u32::from(spill.first) + u32::from(spill.count),
            spill.saved,
        )));
    }
    Ok(())
}

fn validate_hook_op(
    name: &str,
    block: &str,
    slots: u16,
    target: bool,
    op: &dyn std::fmt::Debug,
    visit: impl FnOnce(&dyn Fn(Slot), &mut dyn FnMut(RegRef)) -> bool,
) -> Result<(), WriteHookError> {
    let first_bad_slot = std::cell::Cell::new(None);
    let mut target_error = false;
    let check_slot = |s: Slot| {
        if s >= slots && first_bad_slot.get().is_none() {
            first_bad_slot.set(Some(s));
        }
    };
    let mut check_reg = |r: RegRef| match r {
        RegRef::DecodedOperand { operand, .. } if operand == HOOK_TARGET_OPERAND && !target => {
            target_error = true;
        }
        RegRef::Indexed { index, .. } => check_slot(index),
        _ => {}
    };
    if !visit(&check_slot, &mut check_reg) {
        return Err(WriteHookError(format!(
            "write hook `{name}`: `{}` in `{block}` is outside the write-hook vocabulary",
            op_name(op)
        )));
    }
    if target_error {
        return Err(WriteHookError(format!(
            "write hook `{name}`: the written register is not defined in `{block}`"
        )));
    }
    if let Some(s) = first_bad_slot.get() {
        let detail = if s == HOOK_GUARD_SLOT {
            "uses the write guard outside a guarded register write".to_owned()
        } else {
            format!("uses slot {s} beyond the hook's {slots} slot(s)")
        };
        return Err(WriteHookError(format!(
            "write hook `{name}`: `{}` in `{block}` {detail}",
            op_name(op)
        )));
    }
    Ok(())
}

impl WriteHookRef<'_> {
    /// Check that every template op is in the hook vocabulary, every slot is
    /// hook-relative and in range, the target register appears only in
    /// `before_write`/`after_write`, and the guard only as a `WriteRegCond`
    /// condition in `after_write`.
    ///
    /// # Errors
    /// The first violation found.
    pub fn validate(&self) -> Result<(), WriteHookError> {
        validate_hook_meta(self.name, self.class, self.slots, self.list_spill)?;
        for (block, ops, target, guard) in [
            ("prologue", self.prologue, false, false),
            ("before_write", self.before_write, true, false),
            ("after_write", self.after_write, true, true),
        ] {
            for op in ops {
                let guarded = guard
                    && matches!(op, MicroOpRef::WriteRegCond { cond, .. } if *cond == HOOK_GUARD_SLOT);
                validate_hook_op(
                    self.name,
                    block,
                    self.slots,
                    target,
                    op,
                    |check_slot, check_reg| {
                        let mut slot = |s: Slot| {
                            check_slot(s);
                            s
                        };
                        let mut reg = |r: RegRef, _slot: &mut dyn FnMut(Slot) -> Slot| {
                            check_reg(r);
                            r
                        };
                        let mut dsts = |s: &[Slot], slot: &mut dyn FnMut(Slot) -> Slot| {
                            s.iter().for_each(|s| {
                                slot(*s);
                            });
                            &[][..]
                        };
                        let op = if guarded {
                            match *op {
                                MicroOpRef::WriteRegCond { reg, src, w, .. } => {
                                    MicroOpRef::WriteReg { reg, src, w }
                                }
                                _ => unreachable!(),
                            }
                        } else {
                            *op
                        };
                        map_op(op, &mut slot, &mut reg, &mut dsts).is_some()
                    },
                )?;
            }
        }
        Ok(())
    }
}

/// One instantiation site: where hook slots land and what the sentinels mean.
struct Site {
    base: Slot,
    target: RegRef,
    guard: Option<Slot>,
    /// `(saved, absolute spill slot)` while emitting a list `before_write`.
    spill: Option<(Slot, Slot)>,
}

impl Site {
    fn slot(&self, s: Slot) -> Slot {
        match self.spill {
            Some((saved, spill)) if s == saved => spill,
            _ => self.base + s,
        }
    }

    fn emit(&self, ops: &[MicroOpRef<'static>], out: &mut Vec<MicroOpRef<'static>>) {
        for &op in ops {
            let op = match op {
                MicroOpRef::WriteRegCond { reg, src, cond, w } if cond == HOOK_GUARD_SLOT => {
                    match self.guard {
                        Some(cond) => MicroOpRef::WriteRegCond {
                            reg: self.target_reg(reg),
                            src: self.slot(src),
                            cond,
                            w,
                        },
                        None => MicroOpRef::WriteReg {
                            reg: self.target_reg(reg),
                            src: self.slot(src),
                            w,
                        },
                    }
                }
                op => map_op(
                    op,
                    &mut |s| self.slot(s),
                    &mut |r, slot| match r {
                        RegRef::Indexed {
                            base,
                            index,
                            count,
                            index_bits,
                        } => RegRef::Indexed {
                            base,
                            index: slot(index),
                            count,
                            index_bits,
                        },
                        r => self.target_reg(r),
                    },
                    &mut |slots, slot| {
                        Box::leak(slots.iter().map(|s| slot(*s)).collect::<Box<[Slot]>>())
                    },
                )
                .expect("validated write hook vocabulary"),
            };
            out.push(op);
        }
    }

    fn target_reg(&self, reg: RegRef) -> RegRef {
        match reg {
            RegRef::DecodedOperand {
                operand: HOOK_TARGET_OPERAND,
                parent_bits,
                extension,
            } => match self.target {
                RegRef::DecodedOperand { operand, .. } => RegRef::DecodedOperand {
                    operand,
                    parent_bits,
                    extension,
                },
                RegRef::Named(id) => RegRef::Named(id.at_offset(0)),
                other => other,
            },
            other => other,
        }
    }
}

struct Rewrite<'h, 'o> {
    hook: &'h WriteHookRef<'static>,
    operands: &'o [OperandView],
    base: Slot,
    changed: bool,
    structured_load: bool,
}

impl Rewrite<'_, '_> {
    fn class_operand(&self, op: u8) -> bool {
        matches!(
            self.operands.get(usize::from(op)),
            Some(OperandView::Register(r)) if self.hook.class.contains(r.id)
        )
    }

    fn class_register(&self, reg: RegRef) -> bool {
        match reg {
            RegRef::Named(id) => self.hook.class.contains(id),
            RegRef::DecodedOperand { operand, .. } => self.class_operand(operand),
            RegRef::Indexed { base, .. } => self.hook.class.contains(base),
            _ => false,
        }
    }

    fn site(&self, target: RegRef, guard: Option<Slot>) -> Site {
        Site {
            base: self.base,
            target,
            guard,
            spill: None,
        }
    }

    /// `None` when a structured load's list is longer than the spill area.
    fn transform(&mut self, source: &[MicroOpRef<'static>]) -> Option<Vec<MicroOpRef<'static>>> {
        use MicroOpRef as M;
        let decoded = |operand| RegRef::DecodedOperand {
            operand,
            parent_bits: 0,
            extension: crate::FormRegisterWriteExtension::Preserve,
        };
        let mut result = Vec::new();
        for &op in source {
            let write = match op {
                M::WriteOp { op, .. } if self.class_operand(op) => Some((decoded(op), None)),
                M::WriteReg { reg, .. } if self.class_register(reg) => Some((reg, None)),
                M::WriteRegCond { reg, cond, .. } if self.class_register(reg) => {
                    Some((reg, Some(cond)))
                }
                M::VectorTableLookup { dst, .. } if self.class_operand(dst) => {
                    Some((decoded(dst), None))
                }
                _ => None,
            };
            if let Some((target, guard)) = write {
                self.changed = true;
                let site = self.site(target, guard);
                site.emit(self.hook.before_write, &mut result);
                result.push(op);
                site.emit(self.hook.after_write, &mut result);
                continue;
            }
            match op {
                M::StaticIf { pred, then, els } => {
                    let then = self.transform(then)?;
                    let els = self.transform(els)?;
                    result.push(M::StaticIf {
                        pred,
                        then: Box::leak(then.into_boxed_slice()),
                        els: Box::leak(els.into_boxed_slice()),
                    });
                }
                M::Unroll { count, body } => {
                    let body = self.transform(body)?;
                    result.push(M::Unroll {
                        count,
                        body: Box::leak(body.into_boxed_slice()),
                    });
                }
                M::StructuredLoad { list, .. } => {
                    let (Some(spill), Some(OperandView::MultiReg(regs))) =
                        (self.hook.list_spill, self.operands.get(usize::from(list)))
                    else {
                        result.push(op);
                        continue;
                    };
                    let regs = regs
                        .iter()
                        .filter(|r| self.hook.class.contains(r.id))
                        .map(|r| r.id)
                        .collect::<Vec<_>>();
                    if regs.is_empty() {
                        result.push(op);
                        continue;
                    }
                    if regs.len() > usize::from(spill.count) {
                        return None;
                    }
                    self.changed = true;
                    self.structured_load = true;
                    for (i, id) in regs.iter().enumerate() {
                        let mut site = self.site(RegRef::Named(*id), None);
                        site.spill = Some((spill.saved, self.base + spill.first + i as Slot));
                        site.emit(self.hook.before_write, &mut result);
                    }
                    result.push(op);
                    for (i, id) in regs.iter().enumerate() {
                        result.push(M::Snapshot {
                            dst: self.base + spill.saved,
                            a: self.base + spill.first + i as Slot,
                            w: crate::vm::ImmExprRef::Lit(i64::from(spill.width)),
                        });
                        self.site(RegRef::Named(*id), None)
                            .emit(self.hook.after_write, &mut result);
                    }
                }
                _ => result.push(op),
            }
        }
        Some(result)
    }
}

fn build(
    hook: &'static WriteHookRef<'static>,
    original: &SemProgram,
    operands: &[OperandView],
    mnemonic: &str,
) -> Option<&'static SemProgram> {
    let base = original.n_slots;
    let mut ops = Vec::new();
    let mut rewrite = Rewrite {
        hook,
        operands,
        base,
        changed: false,
        structured_load: false,
    };
    let mut boundaries = Vec::new();
    let mut first_hook = None;
    for (index, &op) in original.ops.iter().enumerate() {
        boundaries.push(ops.len() as u32);
        let changed = rewrite.changed;
        ops.extend(rewrite.transform(&[op])?);
        if !changed && rewrite.changed {
            first_hook = Some(index);
        }
    }
    let first_hook = first_hook?;
    boundaries.push(ops.len() as u32);
    let prologue_at = if rewrite.structured_load {
        first_hook
    } else {
        0
    };
    let mut prologue = Vec::new();
    Site {
        base,
        target: RegRef::StackPointer,
        guard: None,
        spill: None,
    }
    .emit(hook.prologue, &mut prologue);
    for boundary in &mut boundaries[prologue_at + 1..] {
        *boundary += prologue.len() as u32;
    }
    let insertion = boundaries[prologue_at] as usize;
    ops.splice(insertion..insertion, prologue);
    let mut program = SemProgram::new(base + hook.slots, Box::leak(ops.into_boxed_slice()))
        .with_revision(original.revision());
    if let Some(compound) = original.compound_instruction() {
        let members = compound
            .members
            .iter()
            .enumerate()
            .map(|(i, m)| {
                crate::CompoundMemberSpec::new(
                    m.role,
                    if i == 0 {
                        0
                    } else {
                        boundaries[m.first_op as usize]
                    },
                    boundaries[m.last_op as usize + 1] - 1,
                )
            })
            .collect::<Vec<_>>();
        program = program.with_compound_members(Box::leak(members.into_boxed_slice()));
    }
    use crate::{CanonicalEncode, CanonicalEncoder};
    let mut encoded = CanonicalEncoder::new(64 * 1024 * 1024).expect("bounded hooked program");
    program
        .encode_canonical(&mut encoded)
        .expect("hooked program encoding");
    let hash = encoded
        .as_bytes()
        .iter()
        .fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
            (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3)
        });
    let identity = hook
        .identity
        .replace("{mnemonic}", &mnemonic.to_ascii_lowercase())
        .replace("{hash}", &format!("{hash:016x}"));
    Some(Box::leak(Box::new(
        program.with_identity(Box::leak(identity.into_boxed_str())),
    )))
}

/// Apply `hook` to `original` for the decoded `insn`. `None` when the
/// instruction has no class operand, has one wider than `hook.max_bits`, or
/// `original` writes no class register. Results are leaked and cached per
/// hook, program, mnemonic, and class-operand shape: the index of each class
/// operand, whether it is a register or a register list, and its registers.
pub fn apply_write_hook(
    hook: &'static WriteHookRef<'static>,
    original: &'static SemProgram,
    insn: &dyn InsnView,
    mnemonic: &'static str,
) -> Option<&'static SemProgram> {
    use std::collections::HashMap;
    use std::sync::{LazyLock, Mutex};
    let class = hook.class;
    let operands = (0..insn.operand_count())
        .map(|i| insn.operand(i))
        .collect::<Vec<_>>();
    // The rewrite hooks a register operand as a write target and a register
    // list only as a structured-load list, so the key must tell them apart:
    // `LD1 {v0.16b}` and `LDR q0` name the same register at the same index.
    let shape = operands
        .iter()
        .enumerate()
        .filter_map(|(i, op)| match op {
            OperandView::Register(r) if class.contains(r.id) => {
                Some((i as u8, false, vec![(r.id, r.bits)]))
            }
            OperandView::MultiReg(rs) if rs.iter().any(|r| class.contains(r.id)) => {
                Some((i as u8, true, rs.iter().map(|r| (r.id, r.bits)).collect()))
            }
            _ => None,
        })
        .collect::<Vec<_>>();
    if shape.is_empty()
        || operands.iter().any(|op| match op {
            OperandView::Register(r) => class.contains(r.id) && r.bits > hook.max_bits,
            OperandView::MultiReg(rs) => rs
                .iter()
                .any(|r| class.contains(r.id) && r.bits > hook.max_bits),
            _ => false,
        })
    {
        return None;
    }
    type Key = (
        usize,
        usize,
        &'static str,
        Vec<(u8, bool, Vec<(RegisterId, u16)>)>,
    );
    static CACHE: LazyLock<Mutex<HashMap<Key, Option<&'static SemProgram>>>> =
        LazyLock::new(|| Mutex::new(HashMap::new()));
    let mut cache = CACHE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *cache
        .entry((
            hook as *const WriteHookRef<'static> as usize,
            original as *const SemProgram as usize,
            mnemonic,
            shape,
        ))
        .or_insert_with(|| build(hook, original, &operands, mnemonic))
}

/// Owned mirror of [`WriteHookRef`], as stored in an `.asemc` package.
#[cfg(feature = "serde")]
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct OwnedWriteHook {
    pub name: String,
    pub class: RegisterClassSpec,
    pub max_bits: u16,
    pub identity: String,
    pub slots: u16,
    pub list_spill: Option<WriteHookListSpill>,
    pub prologue: Vec<crate::vm_owned::OwnedMicroOp>,
    pub before_write: Vec<crate::vm_owned::OwnedMicroOp>,
    pub after_write: Vec<crate::vm_owned::OwnedMicroOp>,
}

#[cfg(feature = "serde")]
impl OwnedWriteHook {
    /// Validate the owned hook before promoting it to process-lifetime storage.
    fn validate(&self) -> Result<(), WriteHookError> {
        use crate::vm_owned::OwnedMicroOp as M;
        validate_hook_meta(&self.name, self.class, self.slots, self.list_spill)?;
        for (block, ops, target, guard) in [
            ("prologue", &self.prologue, false, false),
            ("before_write", &self.before_write, true, false),
            ("after_write", &self.after_write, true, true),
        ] {
            for op in ops {
                validate_hook_op(
                    &self.name,
                    block,
                    self.slots,
                    target,
                    op,
                    |slot, reg| match op {
                        M::Const { dst, .. } | M::Choice { dst, .. } => {
                            slot(*dst);
                            true
                        }
                        M::ReadReg { dst, reg: r, .. } => {
                            reg(*r);
                            slot(*dst);
                            true
                        }
                        M::WriteReg { reg: r, src, .. } => {
                            reg(*r);
                            slot(*src);
                            true
                        }
                        M::WriteRegCond {
                            reg: r, src, cond, ..
                        } => {
                            reg(*r);
                            slot(*src);
                            if !(guard && *cond == HOOK_GUARD_SLOT) {
                                slot(*cond);
                            }
                            true
                        }
                        M::BinOp { dst, a, b, .. } | M::Cmp { dst, a, b, .. } => {
                            slot(*dst);
                            slot(*a);
                            slot(*b);
                            true
                        }
                        M::UnOp { dst, a, .. }
                        | M::Zext { dst, a, .. }
                        | M::Sext { dst, a, .. }
                        | M::Trunc { dst, a, .. }
                        | M::Snapshot { dst, a, .. } => {
                            slot(*dst);
                            slot(*a);
                            true
                        }
                        M::Select { dst, cond, a, b } => {
                            slot(*dst);
                            slot(*cond);
                            slot(*a);
                            slot(*b);
                            true
                        }
                        M::VExtract { dst, vec, .. } => {
                            slot(*dst);
                            slot(*vec);
                            true
                        }
                        M::VInsert { dst, vec, elem, .. } => {
                            slot(*dst);
                            slot(*vec);
                            slot(*elem);
                            true
                        }
                        M::OpaqueIntrinsic { dsts, args, .. } => {
                            for s in dsts {
                                slot(*s);
                            }
                            for s in args {
                                slot(*s);
                            }
                            true
                        }
                        _ => false,
                    },
                )?;
            }
        }
        Ok(())
    }

    /// Project into process-lifetime storage and validate, ready for
    /// [`apply_write_hook`].
    ///
    /// # Errors
    /// The hook fails [`WriteHookRef::validate`].
    pub fn leak(self) -> Result<&'static WriteHookRef<'static>, WriteHookError> {
        self.validate()?;
        let hook: &'static WriteHookRef<'static> = Box::leak(Box::new(WriteHookRef {
            name: Box::leak(self.name.into_boxed_str()),
            class: self.class,
            max_bits: self.max_bits,
            identity: Box::leak(self.identity.into_boxed_str()),
            slots: self.slots,
            list_spill: self.list_spill,
            prologue: crate::vm_owned::project_static_ops(self.prologue),
            before_write: crate::vm_owned::project_static_ops(self.before_write),
            after_write: crate::vm_owned::project_static_ops(self.after_write),
        }));
        debug_assert!(hook.validate().is_ok());
        Ok(hook)
    }
}
