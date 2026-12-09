//! A masked-off lane raises nothing.
//!
//! Each EVEX/MVEX instruction's Operation section computes an element only
//! under its mask bit (`FOR j := 0 TO KL-1: IF k1[j] OR *no writemask* THEN
//! DEST[i] := op(...) ELSE *merge or zero* FI`): a masked-off element is never
//! computed, so it raises no IEEE exception and sets no MXCSR flag, just as a
//! masked-off memory element is never accessed and cannot fault. A program
//! that folds every lane's status into MXCSR sets sticky flags the hardware
//! does not whenever a masked-off lane holds an sNaN, a zero divisor, a
//! denormal…
//!
//! This audit lifts every EVEX and MVEX decoder identity that admits a write
//! mask, encoded with `{k1}` in each of its operand realizations (register,
//! memory and — where admitted — broadcast; merge and zeroing), through the
//! real lifter into a taint-tracking emitter, and follows each IEEE status
//! value to MXCSR:
//!
//! * every status-bearing FP operation is a status origin, attributed to the
//!   lane it computes — the element lane of a packed op, the `static for` lane
//!   of an unrolled body, lane 0 for a scalar op;
//! * the bits of `k1` are tracked symbolically through the bit operations a
//!   program uses to isolate one lane's predicate (`lshr`/`and`/`trunc`/
//!   `cmp ne 0`/`sext`…), so `select(k1[j], status, 0)` — or an `and` with a
//!   value whose every bit is `k1[j]` or zero — gates lane `j`'s origins;
//! * a write of MXCSR that still carries an ungated origin is an offender;
//! * an opaque primitive that may write MXCSR computes its status internally,
//!   so it must be handed the predicate of every lane it computes (each such
//!   `k1` bit, through an input with role `predicate`).
//!
//! The lift runs exactly as production lifting does (decoder adapter,
//! `sem_index`, `architectura::x86::lift`), so every static branch, unroll count and
//! write-mask decoration is resolved by the VM itself, not re-derived here.

use architectura::x86::decode::{sem_index, IcedX86DecoderWithOptions};
use architectura::x86::{regmap, LONG64, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    BinOp, BinaryMode, ChoiceRequest, CmpOp, CpuMode, DecodeContext, Decoder, EnabledFeatures,
    FaultKind, FpCmp, FpOp, FpUnOp, InsnView, IrEmitter, LiftCtx, MemoryAccessRequest,
    NoDecodeState, NoState, OpaqueInputRole, OpaqueIntrinsic, OpaqueRegisterEffectKind,
    OpaqueRegisterTarget, RegisterDesc, RegisterId, RegisterWritePolicy, ResourceLimits, RoundMode,
    SemanticPathElement, SemanticSiteRef, SemanticSiteRefinement, UnOp,
};
use iced_x86::{Code, Encoder, EncodingKind, Instruction, OpKind, Register};
use smallvec::SmallVec;
use std::collections::{BTreeMap, BTreeSet};

/// What one bit of a tracked value is, relative to the write-mask register.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Bit {
    Zero,
    One,
    /// Bit `j` of the write-mask register.
    K(u8),
    Unknown,
}

impl Bit {
    fn and(self, other: Self) -> Self {
        match (self, other) {
            (Bit::Zero, _) | (_, Bit::Zero) => Bit::Zero,
            (Bit::One, bit) | (bit, Bit::One) => bit,
            (Bit::K(a), Bit::K(b)) if a == b => Bit::K(a),
            _ => Bit::Unknown,
        }
    }

    fn or(self, other: Self) -> Self {
        match (self, other) {
            (Bit::One, _) | (_, Bit::One) => Bit::One,
            (Bit::Zero, bit) | (bit, Bit::Zero) => bit,
            (Bit::K(a), Bit::K(b)) if a == b => Bit::K(a),
            _ => Bit::Unknown,
        }
    }

    fn xor(self, other: Self) -> Self {
        match (self, other) {
            (Bit::Zero, bit) | (bit, Bit::Zero) => bit,
            (Bit::One, Bit::One) => Bit::Zero,
            _ => Bit::Unknown,
        }
    }
}

/// Values at most this wide carry a per-bit [`Bit`] image (the write mask is
/// 64 bits; vectors never need one).
const TRACKED_BITS: u16 = 64;

#[derive(Clone, Debug, Default)]
struct Node {
    bits: u16,
    /// Per-bit image, low bit first, for values of at most [`TRACKED_BITS`].
    image: Option<Vec<Bit>>,
    /// IEEE status origins that reach this value without being gated.
    status: BTreeSet<usize>,
    /// Element-local status origins for a vector assembled by `insert_element`.
    elements: Option<ElementStatus>,
}

#[derive(Clone, Debug)]
struct ElementStatus {
    width: u16,
    origins: Vec<BTreeSet<usize>>,
}

impl Node {
    fn known(&self) -> Option<u64> {
        let image = self.image.as_ref()?;
        image
            .iter()
            .enumerate()
            .try_fold(0u64, |acc, (index, bit)| match bit {
                Bit::Zero => Some(acc),
                Bit::One => Some(acc | 1 << index),
                _ => None,
            })
    }

    /// `Some(j)` when every bit is either zero or `k[j]`, and at least one is
    /// `k[j]`: the value is non-zero exactly when lane `j` is active.
    fn lane_predicate(&self) -> Option<u8> {
        let image = self.image.as_ref()?;
        let mut lane = None;
        for bit in image {
            match (bit, lane) {
                (Bit::Zero, _) => {}
                (Bit::K(j), None) => lane = Some(*j),
                (Bit::K(j), Some(seen)) if *j == seen => {}
                _ => return None,
            }
        }
        lane
    }
}

/// One status contribution: where it came from and which lane it belongs to.
struct Origin {
    what: String,
    lane: u32,
}

/// An opaque primitive that may write MXCSR, with the lane it computes (when
/// lane-scoped) and the `k` bits its `predicate` inputs carry.
struct OpaqueWriter {
    name: String,
    lane: Option<u32>,
    predicated: BTreeSet<u8>,
}

#[derive(Default)]
struct TaintEmitter {
    nodes: Vec<Node>,
    mask_register: Option<RegisterId>,
    origins: Vec<Origin>,
    /// Innermost `static for` iteration of the installed semantic site.
    unroll_lane: Option<u32>,
    /// Lane refinements pushed by the VM / default emitter expansions.
    refinements: Vec<Option<Option<u32>>>,
    /// Widest write-mask blend (lanes), i.e. the instruction's mask lanes.
    mask_lanes: u16,
    opaque_writers: Vec<OpaqueWriter>,
    /// Whether anything on the lifted path writes MXCSR status.
    writes_status: bool,
    /// Ungated status reaching MXCSR: operation -> lanes.
    findings: BTreeMap<String, BTreeSet<u32>>,
}

impl TaintEmitter {
    fn push(&mut self, node: Node) -> usize {
        self.nodes.push(node);
        self.nodes.len() - 1
    }

    fn fresh(&mut self, bits: u16, inputs: &[usize]) -> usize {
        let status = self.union(inputs);
        self.push(Node {
            bits,
            image: None,
            status,
            elements: None,
        })
    }

    fn union(&self, inputs: &[usize]) -> BTreeSet<usize> {
        inputs
            .iter()
            .flat_map(|&input| self.nodes[input].status.iter().copied())
            .collect()
    }

    fn with_image(&mut self, bits: u16, image: Option<Vec<Bit>>, inputs: &[usize]) -> usize {
        let status = self.union(inputs);
        self.push(Node {
            bits,
            image: image.filter(|_| bits <= TRACKED_BITS),
            status,
            elements: None,
        })
    }

    fn image(&self, value: usize) -> Option<&[Bit]> {
        self.nodes[value].image.as_deref()
    }

    fn current_lane(&self) -> Option<u32> {
        self.refinements
            .iter()
            .rev()
            .find_map(|refinement| *refinement)
            .flatten()
            .or(self.unroll_lane)
    }

    /// A status value raised by one FP operation on lane `lane`.
    fn status_origin(&mut self, what: &str, lanes: impl IntoIterator<Item = u32>) -> usize {
        let mut status = BTreeSet::new();
        for lane in lanes {
            self.origins.push(Origin {
                what: what.to_owned(),
                lane,
            });
            status.insert(self.origins.len() - 1);
        }
        self.push(Node {
            bits: 32,
            image: None,
            status,
            elements: None,
        })
    }

    /// Scalar (or lane-scoped) status-bearing op: value plus its status.
    fn scalar_status(&mut self, what: &str, inputs: &[usize], bits: u16) -> (usize, usize) {
        let lane = self.current_lane().unwrap_or(0);
        let value = self.fresh(bits, inputs);
        let status = self.status_origin(what, [lane]);
        (value, status)
    }

    /// Packed status-bearing op over `lanes` element lanes.
    fn packed_status(
        &mut self,
        what: &str,
        inputs: &[usize],
        bits: u16,
        lanes: u16,
    ) -> (usize, usize) {
        let value = self.fresh(bits, inputs);
        let status = self.status_origin(what, 0..u32::from(lanes));
        (value, status)
    }

    fn gate(&self, status: &BTreeSet<usize>, lane: u8) -> BTreeSet<usize> {
        status
            .iter()
            .copied()
            .filter(|&origin| self.origins[origin].lane != u32::from(lane))
            .collect()
    }

    fn record_mxcsr_write(&mut self, reg: RegisterDesc, value: usize, cond: Option<usize>) {
        if reg.id.cid != regmap::MXCSR
            || cond.is_some_and(|cond| self.nodes[cond].known() == Some(0))
        {
            return;
        }
        self.writes_status = true;
        let value_status = &self.nodes[value].status;
        let mut status = match cond.and_then(|cond| self.nodes[cond].lane_predicate()) {
            Some(lane) => self.gate(value_status, lane),
            None => value_status.clone(),
        };
        if let Some(cond) = cond {
            status.extend(&self.nodes[cond].status);
        }
        for origin in status {
            let origin = &self.origins[origin];
            self.findings
                .entry(origin.what.clone())
                .or_default()
                .insert(origin.lane);
        }
    }
}

fn shifted(image: &[Bit], amount: u64, left: bool) -> Vec<Bit> {
    let width = image.len();
    (0..width)
        .map(|index| {
            let source = if left {
                index.checked_sub(amount as usize)
            } else {
                index.checked_add(amount as usize).filter(|&s| s < width)
            };
            source.map_or(Bit::Zero, |source| image[source])
        })
        .collect()
}

fn names_mxcsr(target: OpaqueRegisterTarget) -> bool {
    match target {
        OpaqueRegisterTarget::Slice(register) | OpaqueRegisterTarget::Flag(register) => {
            register.id.cid == regmap::MXCSR
        }
        OpaqueRegisterTarget::Storage(register) => register.cid == regmap::MXCSR,
        _ => true,
    }
}

impl IrEmitter for TaintEmitter {
    type Value = usize;

    // A full-contract backend: guarded faults, requirements, error codes and
    // structured opaque descriptors are all retained, so every route lifts.
    fn preserves_guarded_faults(&self) -> bool {
        true
    }

    fn preserves_guarded_register_writes(&self) -> bool {
        true
    }

    fn preserves_requirements(&self) -> bool {
        true
    }

    fn preserves_fault_error_codes(&self) -> bool {
        true
    }

    fn commit_effects(&mut self) {}

    fn predeclare_persistent_choices(
        &mut self,
        _requests: &[ChoiceRequest],
    ) -> Result<(), architectura_core::ChoiceBindingError> {
        Ok(())
    }

    fn preflight_opaque_contract(
        &self,
        _descriptor: &OpaqueIntrinsic,
    ) -> Result<(), architectura_core::BackendCapabilityError> {
        Ok(())
    }

    fn preflight_preserved_opaque_form(
        &self,
        _descriptor: &OpaqueIntrinsic,
    ) -> Result<(), architectura_core::BackendCapabilityError> {
        Ok(())
    }

    fn trap_if(&mut self, _cond: usize, _kind: FaultKind) {}

    fn trap_if_with_error_code(&mut self, _cond: usize, _kind: FaultKind, _error_code: usize) {}

    fn require(&mut self, _pred: usize, _reason: &'static str) {}

    fn set_semantic_site(&mut self, site: Option<SemanticSiteRef<'_>>) {
        self.unroll_lane = site.and_then(|site| {
            site.path().iter().rev().find_map(|element| match element {
                SemanticPathElement::UnrollIteration(lane) => Some(*lane),
                _ => None,
            })
        });
    }

    fn push_semantic_site_refinement(&mut self, refinement: SemanticSiteRefinement) {
        self.refinements.push(refinement.lane());
    }

    fn pop_semantic_site_refinement(&mut self) {
        self.refinements.pop();
    }

    fn temp(&mut self, bits: u16) -> usize {
        self.fresh(bits, &[])
    }

    fn choice(&mut self, request: ChoiceRequest) -> usize {
        self.fresh(request.bits, &[])
    }

    fn imm(&mut self, value: u64, bits: u16) -> usize {
        let image = (bits <= TRACKED_BITS).then(|| {
            (0..bits)
                .map(|index| {
                    if value >> index & 1 == 1 {
                        Bit::One
                    } else {
                        Bit::Zero
                    }
                })
                .collect()
        });
        self.with_image(bits, image, &[])
    }

    fn imm_wide(&mut self, limbs: &[u64], bits: u16) -> usize {
        if bits <= TRACKED_BITS {
            self.imm(limbs.first().copied().unwrap_or(0), bits)
        } else {
            self.fresh(bits, &[])
        }
    }

    fn reg(&mut self, reg: RegisterDesc) -> usize {
        let image = (Some(reg.id) == self.mask_register)
            .then(|| (0..reg.bits).map(|bit| Bit::K(bit as u8)).collect());
        self.with_image(reg.bits, image, &[])
    }

    fn binop(&mut self, op: BinOp, a: usize, b: usize, bits: u16) -> usize {
        let (left, right) = (self.image(a), self.image(b));
        let image = match (op, left, right) {
            (BinOp::And | BinOp::Or | BinOp::Xor, Some(left), Some(right))
                if left.len() == right.len() =>
            {
                Some(
                    left.iter()
                        .zip(right)
                        .map(|(l, r)| match op {
                            BinOp::And => l.and(*r),
                            BinOp::Or => l.or(*r),
                            _ => l.xor(*r),
                        })
                        .collect(),
                )
            }
            (BinOp::Shl | BinOp::LShr, Some(left), Some(_)) => self.nodes[b]
                .known()
                .map(|amount| shifted(left, amount, op == BinOp::Shl)),
            _ => None,
        };
        let value = self.with_image(bits, image, &[a, b]);
        if op == BinOp::And {
            // `status & m` where every bit of `m` is `k[j]` or zero keeps the
            // status only when lane `j` is active.
            for (status, predicate) in [(a, b), (b, a)] {
                if let Some(lane) = self.nodes[predicate].lane_predicate() {
                    let gated = self.gate(&self.nodes[status].status, lane);
                    let other = self.nodes[predicate].status.clone();
                    self.nodes[value].status = gated.union(&other).copied().collect();
                    break;
                }
            }
        }
        value
    }

    fn unop(&mut self, op: UnOp, a: usize, bits: u16) -> usize {
        let image = match op {
            UnOp::Not => self.image(a).map(|image| {
                image
                    .iter()
                    .map(|bit| match bit {
                        Bit::Zero => Bit::One,
                        Bit::One => Bit::Zero,
                        _ => Bit::Unknown,
                    })
                    .collect()
            }),
            _ => None,
        };
        self.with_image(bits, image, &[a])
    }

    fn compare(&mut self, op: CmpOp, a: usize, b: usize) -> usize {
        let image = match op {
            CmpOp::Ne => [(a, b), (b, a)].into_iter().find_map(|(value, zero)| {
                (self.nodes[zero].known() == Some(0))
                    .then(|| self.nodes[value].lane_predicate())
                    .flatten()
                    .map(|lane| vec![Bit::K(lane)])
            }),
            _ => None,
        };
        self.with_image(1, image, &[a, b])
    }

    fn zext(&mut self, value: usize, to_bits: u16) -> usize {
        let image = self.image(value).map(|image| {
            let mut image = image.to_vec();
            image.resize(usize::from(to_bits), Bit::Zero);
            image
        });
        self.with_image(to_bits, image, &[value])
    }

    fn sext(&mut self, value: usize, to_bits: u16) -> usize {
        let image = self.image(value).and_then(|image| {
            let top = *image.last()?;
            let mut image = image.to_vec();
            image.resize(usize::from(to_bits), top);
            Some(image)
        });
        self.with_image(to_bits, image, &[value])
    }

    fn trunc(&mut self, value: usize, to_bits: u16) -> usize {
        let image = self
            .image(value)
            .map(|image| image[..usize::from(to_bits).min(image.len())].to_vec());
        self.with_image(to_bits, image, &[value])
    }

    fn snapshot(&mut self, value: usize, bits: u16) -> usize {
        let mut node = self.nodes[value].clone();
        node.bits = bits;
        self.push(node)
    }

    fn load(&mut self, addr: usize, request: MemoryAccessRequest) -> usize {
        let _ = addr;
        self.fresh(request.data_width_bits, &[])
    }

    fn load_cond(&mut self, addr: usize, cond: usize, request: MemoryAccessRequest) -> usize {
        let _ = (addr, cond);
        self.fresh(request.data_width_bits, &[])
    }

    fn store(&mut self, _addr: usize, _value: usize, _request: MemoryAccessRequest) {}

    fn store_cond(
        &mut self,
        _addr: usize,
        _value: usize,
        _cond: usize,
        _request: MemoryAccessRequest,
    ) {
    }

    fn write_reg(&mut self, reg: RegisterDesc, value: usize) {
        self.record_mxcsr_write(reg, value, None);
    }

    fn write_reg_cond_with_policy(
        &mut self,
        reg: RegisterDesc,
        value: usize,
        cond: usize,
        _policy: RegisterWritePolicy,
    ) {
        self.record_mxcsr_write(reg, value, Some(cond));
    }

    fn select(&mut self, cond: usize, if_true: usize, if_false: usize) -> usize {
        let bits = self.nodes[if_true].bits;
        let value = self.fresh(bits, &[cond, if_true, if_false]);
        let lane = match self.image(cond) {
            Some([Bit::K(lane)]) => Some(*lane),
            _ => None,
        };
        if let Some(lane) = lane {
            // Lane `j`'s origins on the true arm contribute only when k[j]
            // is set; the false arm's contribute only when it is clear, so
            // they stay as they are.
            let gated = self.gate(&self.nodes[if_true].status, lane);
            let rest = self.union(&[cond, if_false]);
            self.nodes[value].status = gated.union(&rest).copied().collect();
        }
        value
    }

    fn opaque_intrinsic(
        &mut self,
        descriptor: OpaqueIntrinsic,
        args: &[usize],
    ) -> SmallVec<[usize; 4]> {
        let writes_mxcsr = descriptor.registers.iter().any(|effect| {
            names_mxcsr(effect.target)
                && !matches!(
                    effect.effect,
                    OpaqueRegisterEffectKind::Read | OpaqueRegisterEffectKind::Preserved
                )
        });
        if writes_mxcsr {
            self.writes_status = true;
            let predicated = descriptor
                .inputs
                .iter()
                .zip(args)
                .filter(|(input, _)| input.role == OpaqueInputRole::Predicate)
                .filter_map(|(_, &arg)| self.image(arg))
                .flat_map(|image| {
                    image.iter().filter_map(|bit| match bit {
                        Bit::K(lane) => Some(*lane),
                        _ => None,
                    })
                })
                .collect();
            let lane = self.current_lane();
            self.opaque_writers.push(OpaqueWriter {
                name: descriptor.identity.name.clone(),
                lane,
                predicated,
            });
        }
        let outputs: Vec<u16> = descriptor
            .outputs
            .iter()
            .map(|output| output.bits)
            .collect();
        outputs
            .into_iter()
            .map(|bits| self.fresh(bits, args))
            .collect()
    }

    fn fault(&mut self, _kind: FaultKind) {}

    fn mask_blend(
        &mut self,
        computed: usize,
        old: usize,
        mask: usize,
        elem_bits: u16,
        lanes: u16,
        _zeroing: bool,
    ) -> usize {
        self.mask_lanes = self.mask_lanes.max(lanes);
        self.fresh(elem_bits.saturating_mul(lanes), &[computed, old, mask])
    }

    fn extract_element(&mut self, vec: usize, idx: u32, elem_bits: u16) -> usize {
        let status = self.nodes[vec]
            .elements
            .as_ref()
            .filter(|elements| elements.width == elem_bits)
            .and_then(|elements| elements.origins.get(idx as usize))
            .unwrap_or(&self.nodes[vec].status)
            .clone();
        self.push(Node {
            bits: elem_bits,
            status,
            ..Node::default()
        })
    }

    fn insert_element(&mut self, vec: usize, elem: usize, idx: u32, total_bits: u16) -> usize {
        let width = self.nodes[elem].bits;
        if width == 0 || !total_bits.is_multiple_of(width) || idx >= u32::from(total_bits / width) {
            return self.fresh(total_bits, &[vec, elem]);
        }
        let count = usize::from(total_bits / width);
        let mut origins = self.nodes[vec]
            .elements
            .as_ref()
            .filter(|elements| elements.width == width && elements.origins.len() == count)
            .map_or_else(
                || vec![self.nodes[vec].status.clone(); count],
                |elements| elements.origins.clone(),
            );
        origins[idx as usize] = self.nodes[elem].status.clone();
        let status = origins.iter().flatten().copied().collect();
        self.push(Node {
            bits: total_bits,
            status,
            elements: Some(ElementStatus { width, origins }),
            ..Node::default()
        })
    }

    fn broadcast(&mut self, scalar: usize, elem_bits: u16, lanes: u16) -> usize {
        self.fresh(elem_bits.saturating_mul(lanes), &[scalar])
    }

    // ── status-bearing FP operations: each is a status origin ──

    fn fp_binop_ex(
        &mut self,
        op: FpOp,
        a: usize,
        b: usize,
        bits: u16,
        _round: RoundMode,
    ) -> (usize, usize) {
        self.scalar_status(&format!("fp_binop_ex {op:?}"), &[a, b], bits)
    }

    fn fp_unop_ex_status(
        &mut self,
        op: FpUnOp,
        a: usize,
        bits: u16,
        _round: RoundMode,
    ) -> (usize, usize) {
        self.scalar_status(&format!("fp_unary_ex {op:?}"), &[a], bits)
    }

    fn fp_fma_ex_status(
        &mut self,
        a: usize,
        b: usize,
        c: usize,
        bits: u16,
        _round: RoundMode,
    ) -> (usize, usize) {
        self.scalar_status("fp_fma_ex", &[a, b, c], bits)
    }

    fn fp_convert_status(&mut self, value: usize, _from_bits: u16, to_bits: u16) -> (usize, usize) {
        self.scalar_status("fp_convert", &[value], to_bits)
    }

    fn fp_convert_ex_status(
        &mut self,
        value: usize,
        _from_bits: u16,
        to_bits: u16,
        _round: RoundMode,
    ) -> (usize, usize) {
        self.scalar_status("fp_convert_ex", &[value], to_bits)
    }

    fn fp_to_int_ex_status(
        &mut self,
        value: usize,
        to_bits: u16,
        _signed: bool,
        _round: RoundMode,
    ) -> (usize, usize) {
        self.scalar_status("fp_to_int_ex", &[value], to_bits)
    }

    fn int_to_fp_ex_status(
        &mut self,
        value: usize,
        to_bits: u16,
        _signed: bool,
        _round: RoundMode,
    ) -> (usize, usize) {
        self.scalar_status("int_to_fp_ex", &[value], to_bits)
    }

    fn fp_compare_status(&mut self, pred: FpCmp, a: usize, b: usize, _bits: u16) -> (usize, usize) {
        self.scalar_status(&format!("fp_compare {pred:?}"), &[a, b], 1)
    }

    fn vec_fp_binop_ex_status(
        &mut self,
        op: FpOp,
        a: usize,
        b: usize,
        elem_bits: u16,
        lanes: u16,
        _round: RoundMode,
    ) -> (usize, usize) {
        let what = format!("vec_fp_binop_ex {op:?}");
        self.packed_status(&what, &[a, b], elem_bits.saturating_mul(lanes), lanes)
    }

    fn vec_fp_unary_ex_status(
        &mut self,
        op: FpUnOp,
        a: usize,
        elem_bits: u16,
        lanes: u16,
        _round: RoundMode,
    ) -> (usize, usize) {
        let what = format!("vec_fp_unary_ex {op:?}");
        self.packed_status(&what, &[a], elem_bits.saturating_mul(lanes), lanes)
    }

    fn vec_fp_fma_ex_status(
        &mut self,
        a: usize,
        b: usize,
        c: usize,
        elem_bits: u16,
        lanes: u16,
        _round: RoundMode,
    ) -> (usize, usize) {
        self.packed_status(
            "vec_fp_fma_ex",
            &[a, b, c],
            elem_bits.saturating_mul(lanes),
            lanes,
        )
    }

    fn vec_fp_convert_ex_status(
        &mut self,
        a: usize,
        _from: u16,
        to: u16,
        lanes: u16,
        _round: RoundMode,
    ) -> (usize, usize) {
        self.packed_status("vec_fp_convert_ex", &[a], to.saturating_mul(lanes), lanes)
    }

    fn vec_fp_to_int_ex_status(
        &mut self,
        a: usize,
        _from: u16,
        to: u16,
        lanes: u16,
        _signed: bool,
        _round: RoundMode,
    ) -> (usize, usize) {
        self.packed_status("vec_fp_to_int_ex", &[a], to.saturating_mul(lanes), lanes)
    }

    fn vec_int_to_fp_ex_status(
        &mut self,
        a: usize,
        _from: u16,
        to: u16,
        lanes: u16,
        _signed: bool,
        _round: RoundMode,
    ) -> (usize, usize) {
        self.packed_status("vec_int_to_fp_ex", &[a], to.saturating_mul(lanes), lanes)
    }

    fn vec_fp_compare_status(
        &mut self,
        pred: FpCmp,
        a: usize,
        b: usize,
        elem_bits: u16,
        lanes: u16,
    ) -> (usize, usize) {
        let what = format!("vec_fp_compare {pred:?}");
        self.packed_status(&what, &[a, b], elem_bits.saturating_mul(lanes), lanes)
    }
}

// ───────────────────────── encoding ─────────────────────────

fn decode_context(mode: CpuMode) -> DecodeContext<NoDecodeState> {
    DecodeContext::for_manifest(
        &X86_MANIFEST,
        mode,
        EnabledFeatures::try_from_iter(
            (0..X86_MANIFEST.extensions.len()).map(|id| {
                architectura_core::DecodeFeature(u16::try_from(id).expect("small manifest"))
            }),
            &ResourceLimits::STANDARD,
        )
        .expect("every manifest feature"),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .expect("64-bit decode context")
}

/// How an operand that admits register or memory is realized.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Realization {
    Register,
    Memory,
    Broadcast,
}

/// A register for explicit operand `index` of iced operand kind `kind`.
/// Distinct operands get distinct registers (the complex-multiply forms #UD
/// when the destination aliases a source); a `p3` register block starts at a
/// multiple of four.
fn register_operand(kind: &str, index: u32) -> Option<Register> {
    let class = kind.split('_').next()?;
    Some(match class {
        "xmm" => Register::XMM1 + index,
        "ymm" => Register::YMM1 + index,
        "zmm" => Register::ZMM1 + index,
        "xmmp3" => Register::XMM8,
        "zmmp3" => Register::ZMM8,
        "k" => Register::K2 + index,
        "r32" => Register::EAX + index,
        "r64" => Register::RAX + index,
        _ => return None,
    })
}

/// Encode `code` with write mask k1 in `realization`; `Ok(None)` when the
/// realization does not apply to this code.
fn encode(code: Code, realization: Realization, zeroing: bool) -> Result<Option<Vec<u8>>, String> {
    let opcode = code.op_code();
    let mut insn = Instruction::default();
    insn.set_code(code);
    let mut has_rm = false;
    for index in 0..opcode.op_count() {
        let kind = format!("{:?}", opcode.op_kind(index));
        if kind == "imm8" {
            insn.set_op_kind(index, OpKind::Immediate8);
            insn.set_immediate8(0);
        } else if kind.starts_with("mem") {
            has_rm = true;
            if realization == Realization::Register {
                return Ok(None);
            }
            insn.set_op_kind(index, OpKind::Memory);
            insn.set_memory_base(Register::RAX);
            let index_register = match kind.as_str() {
                "mem" => None,
                "mem_vsib32x" | "mem_vsib64x" => Some(Register::XMM20),
                "mem_vsib32y" | "mem_vsib64y" => Some(Register::YMM20),
                "mem_vsib32z" | "mem_vsib64z" => Some(Register::ZMM20),
                _ => return Err(format!("operand {index} has unhandled kind {kind}")),
            };
            if let Some(index_register) = index_register {
                insn.set_memory_index(index_register);
                insn.set_memory_index_scale(1);
            }
        } else if kind.ends_with("_or_mem") && realization != Realization::Register {
            has_rm = true;
            insn.set_op_kind(index, OpKind::Memory);
            insn.set_memory_base(Register::RAX);
        } else if let Some(register) = register_operand(&kind, index) {
            has_rm |= kind.ends_with("_or_mem");
            insn.set_op_kind(index, OpKind::Register);
            insn.set_op_register(index, register);
        } else {
            return Err(format!("operand {index} has unhandled kind {kind}"));
        }
    }
    if realization != Realization::Register && !has_rm {
        return Ok(None);
    }
    if realization == Realization::Broadcast {
        if !opcode.can_broadcast() {
            return Ok(None);
        }
        insn.set_is_broadcast(true);
    }
    insn.set_op_mask(Register::K1);
    insn.set_zeroing_masking(zeroing);
    let mut encoder = Encoder::new(64);
    encoder
        .encode(&insn, 0x1000)
        .map_err(|error| format!("does not encode: {error}"))?;
    Ok(Some(encoder.take_buffer()))
}

/// Every write-masked EVEX/MVEX decoder identity whose lifted program writes
/// MXCSR status gates each lane's status by that lane's `k1` bit.
///
/// Out of scope: identities the adapter refuses or whose row has no program
/// (both lift nothing — the coverage export reports them as gaps), and `{z}`
/// on a memory destination (#UD: zeroing-masking applies only to a register
/// destination). An identity that decodes to a row with a program but fails to
/// lift is an offender.
#[test]
fn masked_off_lanes_raise_no_mxcsr_status() {
    let context = decode_context(LONG64);
    let mut offenders = BTreeSet::new();
    let mut audited = BTreeSet::new();
    for code in Code::values() {
        let opcode = code.op_code();
        let mvex = code.encoding() == EncodingKind::MVEX;
        if !opcode.is_instruction()
            || !opcode.mode64()
            || !opcode.can_use_op_mask_register()
            || !(mvex || code.encoding() == EncodingKind::EVEX)
        {
            continue;
        }
        let decoder = if mvex {
            IcedX86DecoderWithOptions::KNC
        } else {
            IcedX86DecoderWithOptions(0)
        };
        for realization in [
            Realization::Register,
            Realization::Memory,
            Realization::Broadcast,
        ] {
            for zeroing in [false, true] {
                let memory_destination = realization != Realization::Register
                    && opcode.op_count() > 0
                    && format!("{:?}", opcode.op_kind(0)).contains("mem");
                if zeroing && (!opcode.can_use_zeroing_masking() || memory_destination) {
                    continue;
                }
                let identity = format!(
                    "{code:?} {realization:?}{}",
                    if zeroing { " {z}" } else { "" }
                );
                let bytes = match encode(code, realization, zeroing) {
                    Ok(Some(bytes)) => bytes,
                    Ok(None) => continue,
                    Err(error) => {
                        offenders.insert(format!("{identity}: {error}"));
                        continue;
                    }
                };
                let insn = match decoder.decode(&bytes, 0x1000, &context) {
                    Ok(outcome) => outcome.instruction,
                    Err(error) => {
                        offenders.insert(format!(
                            "{identity}: decoder rejects its own encoding: {error:?}"
                        ));
                        continue;
                    }
                };
                assert_eq!(insn.instruction().code(), code, "{identity} round-trips");
                let Some(index) = sem_index(insn.instruction()) else {
                    continue;
                };
                let entry =
                    architectura_core::lookup(X86_SEMANTICS, index).expect("valid semantic row");
                let Some(mask) = insn.write_mask() else {
                    offenders.insert(format!(
                        "{identity} ({}): the adapter dropped the encoded write mask",
                        entry.mnemonic
                    ));
                    continue;
                };
                let mut emitter = TaintEmitter {
                    mask_register: Some(mask.reg),
                    ..TaintEmitter::default()
                };
                let mut state = NoState;
                let mut ctx = LiftCtx {
                    emitter: &mut emitter,
                    arch: &X86_MANIFEST,
                    mode: LONG64,
                    profile: architectura::x86::profile_of(LONG64).expect("64-bit profile"),
                    insn_va: 0x1000,
                    next_va: 0x1000 + bytes.len() as u64,
                    image: None,
                    binary_mode: BinaryMode::Image,
                    arch_state: &mut state,
                };
                match architectura::x86::lift(&mut ctx, &insn, entry) {
                    Ok(_) => {}
                    Err(architectura_core::LiftError::UnsupportedSemantics(error))
                        if error.reason
                            == architectura_core::UnsupportedSemanticsReason::MissingProgram => {}
                    Err(error) => {
                        offenders.insert(format!(
                            "{identity} ({}): does not lift: {error:?}",
                            entry.mnemonic
                        ));
                        continue;
                    }
                }
                if !emitter.writes_status {
                    continue;
                }
                audited.insert(code);
                let lanes = u32::from(emitter.mask_lanes.max(1));
                for writer in &emitter.opaque_writers {
                    let required: BTreeSet<u8> = match writer.lane {
                        Some(lane) => [lane as u8].into(),
                        None => (0..lanes as u8).collect(),
                    };
                    let missing: Vec<u8> =
                        required.difference(&writer.predicated).copied().collect();
                    if !missing.is_empty() {
                        offenders.insert(format!(
                            "{code:?} ({}): opaque {} may write MXCSR but is not handed the \
                             predicate of k1 bits {missing:?}",
                            entry.mnemonic, writer.name
                        ));
                    }
                }
                for (what, lanes) in &emitter.findings {
                    offenders.insert(format!(
                        "{identity} ({}): status of {what} reaches MXCSR ungated by k1 on \
                         lanes {lanes:?}",
                        entry.mnemonic
                    ));
                }
            }
        }
    }
    assert!(
        audited.len() > 300,
        "audited only {} status-writing masked identities",
        audited.len()
    );
    assert!(
        offenders.is_empty(),
        "{} masked-status findings over {} audited identities:\n  {}",
        offenders.len(),
        audited.len(),
        offenders.into_iter().collect::<Vec<_>>().join("\n  ")
    );
}
