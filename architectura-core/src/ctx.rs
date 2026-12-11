//! The lift context, generic over the emitter — the single object every provider
//! is handed. All mode/flag/condition/addressing complexity concentrates in its
//! helper methods, so provider bodies stay small and mode-oblivious.

use core::any::Any;

use crate::choice::ChoiceTemplate;
use crate::cond::Cond;
use crate::decoder::{InsnView, MemoryFaultSuppression, WriteMask};
use crate::emitter::{
    materialize_decoded_memory_address, DecodedMemoryAddress, IrEmitter, SegmentBaseResolution,
};
use crate::flags::{ArithKind, Flag, FlagDemand};
use crate::form::FormRegisterWriteExtension;
use crate::manifest::{ArchManifest, CarryPolarity};
use crate::memory::{
    AddressSpaceDesc, GuardPolicy, MayFaultPolicy, MemoryAccessClass, MemoryAccessRequest,
    MemoryAlignment, MemoryOrdering, MemoryVolatility,
};
use crate::mode::{CpuMode, ModeProfile};
use crate::operand::{AddrSpace, MemoryView, OperandView, Segment, Writeback};
use crate::ops::{BinOp, CmpOp, UnOp};
use crate::provenance::{SemanticOperandRole, SemanticOperandSite, SemanticSiteRefinement};
use crate::register::{RegisterDesc, RegisterId, RegisterRole};
use crate::types::BinaryMode;

/// The image-read boundary: fill `out` with bytes at virtual address `va`,
/// returning false if any byte is outside a mapped, readable region.
pub trait ImageReader {
    fn read_bytes(&self, va: u64, out: &mut [u8]) -> bool;
}

/// Mutable per-architecture lift-time state (x87 TOP, SPARC register window,
/// Thumb IT state). Carried behind a trait object so the generic core needn't
/// know its shape; L3 providers downcast via [`Any`].
pub trait ArchState {
    fn as_any_mut(&mut self) -> &mut dyn Any;

    /// Driver hook for hardware (zero-overhead) loops (Hexagon, SHARC): checked
    /// after each instruction. Defaulted `None`. Returns a pending branch when
    /// the loop counter reaches its end.
    fn post_instruction(&mut self) -> Option<PendingBranch> {
        None
    }
}

/// A zero-sized [`ArchState`] for architectures with no lift-time state.
#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct NoState;

impl ArchState for NoState {
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// A driver-side pending branch produced by [`ArchState::post_instruction`].
#[derive(Clone, Copy, Debug)]
pub struct PendingBranch {
    /// Optional 1-bit condition register; `None` means unconditional.
    pub cond: Option<RegisterId>,
    pub target: u64,
}

/// The context passed to every semantic provider — generic over the target IR,
/// not coupled to any specific builder type.
pub struct LiftCtx<'a, E: IrEmitter> {
    pub emitter: &'a mut E,
    pub arch: &'a ArchManifest,
    pub mode: CpuMode,
    /// Semantic parameters for `mode` (address/operand widths, segmentation, PC bias).
    pub profile: ModeProfile,
    pub insn_va: u64,
    pub next_va: u64,
    pub image: Option<&'a dyn ImageReader>,
    pub binary_mode: BinaryMode,
    pub arch_state: &'a mut dyn ArchState,
}

impl<E: IrEmitter> LiftCtx<'_, E> {
    // ───────────────────── guest-memory contract ─────────────────────

    /// Build the ordinary guest-memory contract for a decoded memory operand.
    /// The caller supplies the transferred width because it may intentionally
    /// differ from the operand's nominal width (element and structured accesses).
    /// The address width is the operand's ([`Self::operand_address_bits`]).
    pub fn memory_request(&self, memory: &MemoryView, data_bits: u16) -> MemoryAccessRequest {
        let mut request = self.explicit_memory_request(memory.space, data_bits);
        request.address_width_bits = self.operand_address_bits(memory);
        request
    }

    /// The width of decoded memory operand `memory`'s effective address
    /// ([`crate::memory_offset_bits`]): the address size it is formed at,
    /// zero-extended to the mode's address width and never narrowed. It differs
    /// from the mode's width only for an x86 `67` prefix in 16-bit code, whose
    /// 32-bit offset stays 32 bits wide.
    pub fn operand_address_bits(&self, memory: &MemoryView) -> u16 {
        crate::memory_offset_bits(memory, self.profile.addr_bits)
    }

    /// The width of the value [`Self::effective_address`] and
    /// [`Self::effective_offset`] produce for operand `i`.
    pub fn effective_address_bits(&self, insn: &dyn InsnView, i: usize) -> u16 {
        match insn.operand(i) {
            OperandView::Memory(memory) => self.operand_address_bits(&memory),
            OperandView::Register(desc) => desc.bits,
            _ => panic!("malformed decoded operand: effective address requires memory/register"),
        }
    }

    /// Make a flat-model data access through `address` (an `address_bits`
    /// offset) at no less than [`Self::guest_address_bits`], the linear width:
    /// the address is zero-extended when narrower and the request retargeted
    /// to its width. Other address spaces are returned unchanged.
    pub fn flat_data_access(
        &mut self,
        address: E::Value,
        address_bits: u16,
        mut request: MemoryAccessRequest,
    ) -> (E::Value, MemoryAccessRequest) {
        if request.address_space != AddrSpace::Data {
            return (address, request);
        }
        let linear = self.guest_address_bits().max(address_bits);
        request.address_width_bits = linear;
        let address = self.fit(address, address_bits, linear);
        (address, request)
    }

    /// Build an ordinary request for an already-computed address in a named
    /// address space. This is the bridge used by semantic micro-ops after their
    /// address dataflow has been separated from the decoded operand.
    pub fn explicit_memory_request(&self, space: AddrSpace, data_bits: u16) -> MemoryAccessRequest {
        match self.arch.resolve_address_space(space).copied() {
            Some(descriptor) => synthesize_memory_request(&self.profile, descriptor, data_bits),
            None if space == AddrSpace::Data => {
                panic!("validated architecture manifest must declare its default Data space")
            }
            None => synthesize_unknown_memory_request(&self.profile, space, data_bits),
        }
    }

    /// Build an ordinary request for an explicit address in the architecture's
    /// default data space.
    pub fn default_memory_request(&self, data_bits: u16) -> MemoryAccessRequest {
        self.explicit_memory_request(AddrSpace::Data, data_bits)
    }

    // ───────────────────────── operand access ─────────────────────────

    /// The instruction's dominant operand width.
    pub fn dst_width(&self, insn: &dyn InsnView) -> u16 {
        insn.operand_width()
    }

    /// The natural width of operand `i` (register/immediate/memory size), used
    /// by extend patterns whose source width is encoded, not tabulated (`MOVZX`).
    pub fn operand_bits(&self, insn: &dyn InsnView, i: usize) -> u16 {
        match insn.operand(i) {
            OperandView::Register(d) => d.bits,
            OperandView::Immediate(immediate) => immediate.bits(),
            OperandView::SystemRegister(selector) => selector.encoding_bits(),
            OperandView::Memory(m) => m.size_bits,
            OperandView::Condition(_) => 1,
            OperandView::MultiReg(regs) => regs.first().map(|d| d.bits).unwrap_or(0),
        }
    }

    /// Read operand `i`, materialized at `bits` width. Handles the zero register
    /// (returns `imm(0)`), immediates, memory loads, and condition operands.
    pub fn read_operand(&mut self, insn: &dyn InsnView, i: usize, bits: u16) -> E::Value {
        self.read_operand_with_access(insn, i, bits, crate::SegmentAccess::Read)
    }

    /// [`Self::read_operand`] with the segment access kind a segmented memory
    /// operand is checked for: [`crate::SegmentAccess::Write`] for the read of
    /// a destination operand (a read-modify-write), whose segment must be
    /// writable before the first access.
    pub fn read_operand_with_access(
        &mut self,
        insn: &dyn InsnView,
        i: usize,
        bits: u16,
        access: crate::SegmentAccess,
    ) -> E::Value {
        let operand = insn.operand(i);
        let role = if matches!(&operand, OperandView::Condition(_)) {
            SemanticOperandRole::Predicate
        } else {
            SemanticOperandRole::Read
        };
        self.emitter
            .push_semantic_site_refinement(operand_refinement(i, role));
        if let (OperandView::Memory(mv), Some(mask), Some(map)) = (
            &operand,
            insn.write_mask(),
            insn.memory_fault_suppression(i),
        ) {
            let loaded = self.read_fault_suppressed_memory(i, mv, mask, map, access);
            let value = self.fit(loaded, mv.size_bits, bits);
            self.emitter.pop_semantic_site_refinement();
            return value;
        }
        let value = match operand {
            OperandView::Register(desc) => {
                if self.is_zero_reg(desc) {
                    self.emitter.imm(0, bits)
                } else {
                    let v = self.emitter.reg(desc);
                    self.fit(v, desc.bits, bits)
                }
            }
            OperandView::Immediate(immediate) => self.emitter.imm_wide(immediate.limbs(), bits),
            OperandView::SystemRegister(_) => {
                panic!("system-register selectors require explicit state-selector semantics")
            }
            OperandView::Memory(mv) if self.segmented_space(&mv) => {
                let refinement = operand_refinement(i, SemanticOperandRole::Address);
                self.emitter.push_semantic_site_refinement(refinement);
                let addr = self.segmented_operand_address(&mv, access);
                self.emitter.pop_semantic_site_refinement();
                let request = self.segmented_request(self.memory_request(&mv, mv.size_bits));
                let loaded = self.emitter.with_semantic_site_refinement(
                    operand_refinement(i, SemanticOperandRole::MemoryData),
                    |emitter| emitter.load(addr, request),
                );
                self.apply_operand_writeback(&mv, i);
                self.fit(loaded, mv.size_bits, bits)
            }
            OperandView::Memory(mv) => {
                let address = self.decoded_memory_address(&mv);
                let request = self.memory_request(&mv, mv.size_bits);
                let structured = self.emitter.with_semantic_site_refinement(
                    operand_refinement(i, SemanticOperandRole::MemoryData),
                    |emitter| emitter.try_load_decoded_memory(address, request.clone()),
                );
                let loaded = structured.unwrap_or_else(|| {
                    let refinement = operand_refinement(i, SemanticOperandRole::Address);
                    self.emitter.push_semantic_site_refinement(refinement);
                    let addr = self.compute_address(&mv);
                    let bits = self.operand_address_bits(&mv);
                    let (addr, request) = self.flat_data_access(addr, bits, request);
                    self.emitter.pop_semantic_site_refinement();
                    self.emitter.with_semantic_site_refinement(
                        operand_refinement(i, SemanticOperandRole::MemoryData),
                        |emitter| emitter.load(addr, request),
                    )
                });
                // Pre/post indexing changes which address is used, but the base
                // write itself is architecturally sequenced after the access so
                // a fault cannot expose writeback without the memory event.
                self.apply_operand_writeback(&mv, i);
                self.fit(loaded, mv.size_bits, bits)
            }
            OperandView::Condition(c) => self.eval_cond(c),
            OperandView::MultiReg(regs) => match regs.first() {
                Some(&d) => {
                    let v = self.emitter.reg(d);
                    self.fit(v, d.bits, bits)
                }
                None => panic!("malformed decoded operand: empty MultiReg"),
            },
        };
        self.emitter.pop_semantic_site_refinement();
        value
    }

    /// Read memory operand `i` element by element under the write mask
    /// (memory fault suppression, [`InsnView::memory_fault_suppression`]):
    /// element `e` is a guarded load whose predicate is "some mask lane that
    /// uses `e` is set", so a masked-off element is neither read nor faulted
    /// on — including its segment-limit check — and reads as zero (its lanes
    /// are masked off, so the program discards it).
    fn read_fault_suppressed_memory(
        &mut self,
        i: usize,
        memory: &MemoryView,
        mask: WriteMask,
        map: MemoryFaultSuppression,
        access: crate::SegmentAccess,
    ) -> E::Value {
        let elements = memory.size_bits / map.element_bits;
        let segmented = self.segmented_space(memory);
        self.emitter
            .push_semantic_site_refinement(operand_refinement(i, SemanticOperandRole::Address));
        let base = self.compute_address(memory);
        // Elements are addressed contiguously from the effective address, which
        // wraps once at its address size: the offsets are formed at the linear
        // width, so an element past the top of the offset space is checked
        // against the segment limit (architectural model) or reached in full
        // (flat model) rather than wrapping back to offset 0.
        let base_bits = self.operand_address_bits(memory);
        let offset_bits = base_bits.max(self.guest_address_bits());
        let base = self.fit(base, base_bits, offset_bits);
        self.emitter.pop_semantic_site_refinement();
        let mask_bits = self.emitter.reg(RegisterDesc::new(mask.reg, 64));
        let none = self.emitter.imm(0, 64);
        let mut value = (elements > 1).then(|| self.emitter.imm(0, memory.size_bits));
        let mut single = None;
        for element in 0..elements {
            let lanes = self.emitter.imm(map.element_lanes(element, elements), 64);
            let selected = self.emitter.binop(BinOp::And, mask_bits.clone(), lanes, 64);
            let active = self.emitter.compare(CmpOp::Ne, selected, none.clone());
            self.emitter
                .push_semantic_site_refinement(operand_refinement(i, SemanticOperandRole::Address));
            let offset = if element == 0 {
                base.clone()
            } else {
                let delta = self.emitter.imm(
                    u64::from(element) * u64::from(map.element_bits / 8),
                    offset_bits,
                );
                self.emitter
                    .binop(BinOp::Add, base.clone(), delta, offset_bits)
            };
            let request = self.memory_request(memory, map.element_bits);
            let (address, request) = if segmented {
                let address = self.segment_linear_address(
                    Self::operand_segment(memory),
                    offset,
                    offset_bits,
                    map.element_bits,
                    access,
                    false,
                    Some(active.clone()),
                );
                (address, self.segmented_request(request))
            } else {
                self.flat_data_access(offset, offset_bits, request)
            };
            self.emitter.pop_semantic_site_refinement();
            let request = request.conventional_guarded_load();
            let loaded = self.emitter.with_semantic_site_refinement(
                operand_refinement(i, SemanticOperandRole::MemoryData),
                |emitter| emitter.load_cond(address, active, request),
            );
            match value.take() {
                Some(vector) => {
                    value = Some(self.emitter.insert_element(
                        vector,
                        loaded,
                        u32::from(element),
                        memory.size_bits,
                    ))
                }
                None => single = Some(loaded),
            }
        }
        self.apply_operand_writeback(memory, i);
        value
            .or(single)
            .expect("a fault-suppressed operand has at least one element")
    }

    /// Write `value` to destination operand `i`. Returns `true` when the write
    /// targets the program counter (ARM32 PC-as-GPR): the caller upgrades its
    /// `FallThrough` to an indirect `Jump`.
    pub fn write_dst(&mut self, insn: &dyn InsnView, i: usize, value: E::Value) -> bool {
        self.emitter
            .push_semantic_site_refinement(operand_refinement(i, SemanticOperandRole::Write));
        let wrote_pc = match insn.operand(i) {
            OperandView::Register(desc) => {
                if self.is_zero_reg(desc) {
                    false // XZR write is discarded
                } else {
                    let is_pc = desc.id.role == RegisterRole::ProgramCounter;
                    self.write_register_destination(insn, i, desc, value);
                    is_pc
                }
            }
            OperandView::Memory(mv) if self.segmented_space(&mv) => {
                let refinement = operand_refinement(i, SemanticOperandRole::Address);
                self.emitter.push_semantic_site_refinement(refinement);
                let addr = self.segmented_operand_address(&mv, crate::SegmentAccess::Write);
                self.emitter.pop_semantic_site_refinement();
                let request = self.segmented_request(self.memory_request(&mv, mv.size_bits));
                self.emitter.with_semantic_site_refinement(
                    operand_refinement(i, SemanticOperandRole::MemoryData),
                    |emitter| emitter.store(addr, value, request),
                );
                self.apply_operand_writeback(&mv, i);
                false
            }
            OperandView::Memory(mv) => {
                let address = self.decoded_memory_address(&mv);
                let request = self.memory_request(&mv, mv.size_bits);
                let stored = self.emitter.with_semantic_site_refinement(
                    operand_refinement(i, SemanticOperandRole::MemoryData),
                    |emitter| {
                        emitter.try_store_decoded_memory(address, value.clone(), request.clone())
                    },
                );
                if !stored {
                    let refinement = operand_refinement(i, SemanticOperandRole::Address);
                    self.emitter.push_semantic_site_refinement(refinement);
                    let addr = self.compute_address(&mv);
                    let bits = self.operand_address_bits(&mv);
                    let (addr, request) = self.flat_data_access(addr, bits, request);
                    self.emitter.pop_semantic_site_refinement();
                    self.emitter.with_semantic_site_refinement(
                        operand_refinement(i, SemanticOperandRole::MemoryData),
                        |emitter| emitter.store(addr, value, request),
                    );
                }
                self.apply_operand_writeback(&mv, i);
                false
            }
            _ => false,
        };
        self.emitter.pop_semantic_site_refinement();
        wrote_pc
    }

    /// Apply the architecture's parent-register write contract to a decoded
    /// destination. `WriteRules::gpr_zero_extend_to` is the 32-bit GPR rule
    /// (x86/AArch64: a 32-bit write clears the upper half of the 64-bit
    /// parent). Bare low scalar SIMD destinations follow the manifest's
    /// fixed-vector parent width. Explicit lane writes and decoder-selected
    /// merge or zero-upper policies retain their own semantics.
    ///
    /// The bank determines which parent to write. AArch64 W0 clears the
    /// upper half of X0, while an ordinary S0 destination clears bits
    /// 32 through 127 of Q0.
    fn write_register_destination(
        &mut self,
        insn: &dyn InsnView,
        operand: usize,
        desc: RegisterDesc,
        value: E::Value,
    ) {
        if desc.id.role == RegisterRole::Physical
            && let Some(parent_bits) = self.arch.register_file.write_rules.gpr_zero_extend_to
        {
            let in_gpr_bank = self
                .arch
                .register_file
                .bank_of(desc.id)
                .is_some_and(|bank| bank.widths.iter().copied().max() == Some(parent_bits));
            if in_gpr_bank && desc.bits == 32 && parent_bits > desc.bits {
                self.emitter.write_reg_with_parent(
                    desc,
                    value,
                    parent_bits,
                    FormRegisterWriteExtension::ZeroExtend,
                );
                return;
            }
        }
        let policy = insn.register_write_policy(operand);
        if desc.id.role == RegisterRole::Physical
            && desc.id.offset == 0
            && policy == crate::RegisterWritePolicy::Default
            && let Some(parent_bits) = self.arch.register_file.write_rules.vec_zero_extend_to
            && desc.bits < parent_bits
            && insn.operand_lane(operand).is_none()
            && self
                .arch
                .register_file
                .bank_of(desc.id)
                .is_some_and(|bank| {
                    bank.sub_register_map == crate::SubRegMap::VectorNested
                        && bank.widths.contains(&parent_bits)
                })
        {
            self.emitter.write_reg_with_parent(
                desc,
                value,
                parent_bits,
                FormRegisterWriteExtension::ZeroExtend,
            );
            return;
        }
        self.emitter.write_reg_with_policy(desc, value, policy);
    }

    /// Read a register selected by a decoded explicit operand.  Memory and
    /// immediate realizations are rejected so a semantic body cannot silently
    /// reinterpret a dynamic register destination as another operand kind.
    pub fn read_decoded_register(
        &mut self,
        insn: &dyn InsnView,
        operand: usize,
        bits: u16,
    ) -> E::Value {
        self.emitter
            .push_semantic_site_refinement(operand_refinement(operand, SemanticOperandRole::Read));
        let value = match insn.operand(operand) {
            OperandView::Register(desc) if self.is_zero_reg(desc) => self.emitter.imm(0, bits),
            OperandView::Register(desc) => {
                let value = self.emitter.reg(desc);
                self.fit(value, desc.bits, bits)
            }
            _ => panic!("malformed decoded operand: expected a register"),
        };
        self.emitter.pop_semantic_site_refinement();
        value
    }

    /// Read the architectural parent of a register selected by a decoded
    /// explicit operand. This is distinct from reading the encoded slice:
    /// narrowing destinations such as RDSSPD must retain the parent when a
    /// guarded write is not taken.
    pub fn read_decoded_register_parent(
        &mut self,
        insn: &dyn InsnView,
        operand: usize,
        parent_bits: u16,
    ) -> E::Value {
        self.emitter
            .push_semantic_site_refinement(operand_refinement(operand, SemanticOperandRole::Read));
        let value = match insn.operand(operand) {
            OperandView::Register(desc) if self.is_zero_reg(desc) => {
                self.emitter.imm(0, parent_bits)
            }
            OperandView::Register(desc) => self
                .emitter
                .reg(RegisterDesc::new(desc.id.at_offset(0), parent_bits)),
            _ => panic!("malformed decoded operand: expected a register"),
        };
        self.emitter.pop_semantic_site_refinement();
        value
    }

    /// Write a register selected by a decoded explicit operand using an
    /// explicit parent-register contract.
    pub fn write_decoded_register(
        &mut self,
        insn: &dyn InsnView,
        operand: usize,
        value: E::Value,
        parent_bits: u16,
        extension: FormRegisterWriteExtension,
    ) -> bool {
        self.emitter
            .push_semantic_site_refinement(operand_refinement(operand, SemanticOperandRole::Write));
        let wrote_pc = match insn.operand(operand) {
            OperandView::Register(desc) if self.is_zero_reg(desc) => false,
            OperandView::Register(desc) => {
                let is_pc = desc.id.role == RegisterRole::ProgramCounter;
                self.emitter
                    .write_reg_with_parent(desc, value, parent_bits, extension);
                is_pc
            }
            _ => panic!("malformed decoded operand: expected a register"),
        };
        self.emitter.pop_semantic_site_refinement();
        wrote_pc
    }

    /// Commit a decoded register's complete parent update under a predicate.
    /// Conditional PC destinations are rejected by semantic verification.
    pub fn write_decoded_register_cond(
        &mut self,
        insn: &dyn InsnView,
        operand: usize,
        value: E::Value,
        cond: E::Value,
        parent_bits: u16,
        extension: FormRegisterWriteExtension,
    ) {
        self.emitter
            .push_semantic_site_refinement(operand_refinement(operand, SemanticOperandRole::Write));
        match insn.operand(operand) {
            OperandView::Register(desc) if self.is_zero_reg(desc) => {}
            OperandView::Register(desc) => {
                self.emitter
                    .write_reg_cond_with_parent(desc, value, cond, parent_bits, extension)
            }
            _ => unreachable!("verified conditional destination must be a register"),
        }
        self.emitter.pop_semantic_site_refinement();
    }

    /// The effective address of memory operand `i`, as a computed value
    /// [`Self::effective_address_bits`] wide.
    ///
    /// This is deliberately side-effect free. Helpers that emit one or more
    /// accesses from this address must call [`Self::apply_writeback`] exactly
    /// once after their final memory event.
    pub fn effective_address(&mut self, insn: &dyn InsnView, i: usize) -> E::Value {
        self.operand_address(insn, i, false)
    }

    /// The offset of memory operand `i`: its effective address without any
    /// segment base, [`Self::effective_address_bits`] wide. Under the flat model
    /// this omits the `FS`/`GS` base [`Self::effective_address`] adds; under the
    /// architectural model the two agree, since translation adds the base.
    /// x86 `LEA` stores this value, which no segment override changes.
    pub fn effective_offset(&mut self, insn: &dyn InsnView, i: usize) -> E::Value {
        self.operand_address(insn, i, true)
    }

    fn operand_address(&mut self, insn: &dyn InsnView, i: usize, offset_only: bool) -> E::Value {
        self.emitter
            .push_semantic_site_refinement(operand_refinement(i, SemanticOperandRole::Address));
        let address = match insn.operand(i) {
            OperandView::Memory(mv) => {
                let mut address = self.decoded_memory_address(&mv);
                if offset_only {
                    address.segment_base = SegmentBaseResolution::Flat;
                }
                materialize_decoded_memory_address(self.emitter, address)
            }
            OperandView::Register(desc) => self.emitter.reg(desc),
            _ => panic!("malformed decoded operand: effective address requires memory/register"),
        };
        self.emitter.pop_semantic_site_refinement();
        address
    }

    /// Apply ARM64 pre/post-index writeback (no-op on x86, whose operands never
    /// set writeback).
    pub fn apply_writeback(&mut self, mv: &MemoryView) {
        self.apply_writeback_guarded(mv, None);
    }

    /// Predicate the architectural commit of a decoded address update.
    pub fn apply_writeback_cond(&mut self, mv: &MemoryView, cond: E::Value) {
        self.apply_writeback_guarded(mv, Some(cond));
    }

    fn apply_writeback_guarded(&mut self, mv: &MemoryView, cond: Option<E::Value>) {
        if matches!(mv.writeback, Writeback::None) {
            return;
        }
        let base = mv
            .base
            .expect("pre/post-indexed memory operands require a base register");
        let abits = self.profile.addr_bits;
        let raw_base = self.emitter.reg(base);
        let bv = self.fit(raw_base, base.bits, abits);
        let delta = match mv.writeback {
            Writeback::None => unreachable!("handled above"),
            Writeback::Pre | Writeback::Post => self.emitter.imm_signed(mv.displacement, abits),
            Writeback::PostRegister(index) => {
                if self.is_zero_reg(index) {
                    self.emitter.imm(0, abits)
                } else {
                    let raw_index = self.emitter.reg(index);
                    self.fit(raw_index, index.bits, abits)
                }
            }
        };
        let updated = self.emitter.binop(BinOp::Add, bv, delta, abits);
        let register = RegisterDesc::new(base.id, abits);
        if let Some(cond) = cond {
            self.emitter.write_reg_cond_with_policy(
                register,
                updated,
                cond,
                crate::RegisterWritePolicy::Default,
            );
        } else {
            self.emitter.write_reg(register, updated);
        }
    }

    fn apply_operand_writeback(&mut self, memory: &MemoryView, operand: usize) {
        self.emitter
            .push_semantic_site_refinement(operand_refinement(
                operand,
                SemanticOperandRole::Writeback,
            ));
        self.apply_writeback(memory);
        self.emitter.pop_semantic_site_refinement();
    }

    fn is_zero_reg(&self, desc: RegisterDesc) -> bool {
        self.arch.register_file.zero_register == Some(desc.id)
    }

    pub(crate) fn read_address_register(&mut self, desc: RegisterDesc) -> E::Value {
        if self.is_zero_reg(desc) {
            self.emitter.imm(0, desc.bits)
        } else {
            self.emitter.reg(desc)
        }
    }

    fn compute_address(&mut self, mv: &MemoryView) -> E::Value {
        let address = self.decoded_memory_address(mv);
        materialize_decoded_memory_address(self.emitter, address)
    }

    /// Whether a decoded memory operand is segment-translated in this lift:
    /// the architectural segmentation model is active and the operand names
    /// guest data memory (port I/O and other spaces are not segmented).
    pub fn segmented_space(&self, memory: &MemoryView) -> bool {
        memory.space == AddrSpace::Data && self.segmentation_active()
    }

    /// The segment a decoded memory operand is relative to (`DS` when the
    /// decoder reported none).
    pub fn operand_segment(memory: &MemoryView) -> Segment {
        memory.segment.unwrap_or(Segment::Ds)
    }

    /// The checked linear address of a whole decoded memory operand under the
    /// architectural segmentation model.
    pub fn segmented_operand_address(
        &mut self,
        memory: &MemoryView,
        access: crate::SegmentAccess,
    ) -> E::Value {
        let offset = self.compute_address(memory);
        let bits = self.operand_address_bits(memory);
        self.segment_linear_address(
            Self::operand_segment(memory),
            offset,
            bits,
            memory.size_bits,
            access,
            false,
            None,
        )
    }

    fn decoded_memory_address(&self, memory: &MemoryView) -> DecodedMemoryAddress {
        // Under the architectural segmentation model the effective address is
        // the offset alone: the base is added by the checked translation.
        let segment_base = match memory.segment {
            Some(_) if self.segmentation_active() => SegmentBaseResolution::Flat,
            Some(segment) => match self.arch.addressing.segment_base(segment) {
                Some(register) => SegmentBaseResolution::Register(register),
                None if matches!(segment, Segment::Fs | Segment::Gs) => {
                    SegmentBaseResolution::Intrinsic(segment)
                }
                None => SegmentBaseResolution::Flat,
            },
            None => SegmentBaseResolution::Flat,
        };
        // A base plus the architectural zero register is a base-only address.
        // Keeping the base also preserves the decoded address arithmetic width.
        let mut components = *memory;
        if memory.base.is_some() {
            components.index = memory.index.filter(|(reg, _)| !self.is_zero_reg(*reg));
        }
        DecodedMemoryAddress {
            memory: components,
            address_width_bits: self.operand_address_bits(memory),
            segment_base,
        }
    }

    /// Zero/sign-agnostic width fit: zero-extend up, truncate down, else identity.
    fn fit(&mut self, v: E::Value, from: u16, to: u16) -> E::Value {
        match from.cmp(&to) {
            core::cmp::Ordering::Equal => v,
            core::cmp::Ordering::Less => self.emitter.zext(v, to),
            core::cmp::Ordering::Greater => self.emitter.trunc(v, to),
        }
    }

    // ───────────────────────── flags ─────────────────────────

    /// Read a conceptual flag (returns `imm(0)` if the architecture lacks it).
    pub fn read_flag(&mut self, flag: Flag) -> E::Value {
        match self.arch.flag_model.reg_of(flag) {
            Some(desc) => self.emitter.reg(desc),
            None => self.emitter.imm(0, 1),
        }
    }

    /// The logical negation of a flag read.
    pub fn not_flag(&mut self, flag: Flag) -> E::Value {
        let f = self.read_flag(flag);
        self.bnot(f)
    }

    /// The consumer's flag demand for the instruction being lifted: the
    /// emitter's [`IrEmitter::flag_demand`]. Every conceptual-flag write in
    /// this context ([`Self::write_flag`], [`Self::emit_flags`], and a
    /// semantic-program `WriteReg` naming a declared flag register) is
    /// suppressed for an undemanded flag; native providers that compute a
    /// flag outside the shared engine consult this before computing it.
    pub fn flag_demand(&self) -> FlagDemand {
        self.emitter.flag_demand()
    }

    /// Whether a direct register write to `reg` targets a conceptual flag the
    /// consumer did not demand. Only exact declared flag registers are
    /// recognized; every other register write proceeds unconditionally.
    pub fn flag_write_suppressed(&self, reg: RegisterDesc) -> bool {
        self.flag_write_suppressed_with_demand(reg, self.flag_demand())
    }

    /// [`Self::flag_write_suppressed`] under an explicit demand instead of the
    /// emitter's. The semantic-program interpreter uses this: a repeat
    /// instruction's body and latch run under full demand regardless of the
    /// consumer's, because they communicate through the flags the body writes.
    pub fn flag_write_suppressed_with_demand(&self, reg: RegisterDesc, demand: FlagDemand) -> bool {
        if reg.id.role != RegisterRole::Flag {
            return false;
        }
        if demand.is_all() {
            return false;
        }
        self.arch
            .flag_model
            .flag_of(reg)
            .is_some_and(|flag| !demand.contains(flag))
    }

    /// Write a conceptual flag (no-op if the architecture lacks it, or if the
    /// consumer's [`Self::flag_demand`] excludes it). The caller's `value` is
    /// discarded for an undemanded flag; providers that compute a non-trivial
    /// value should check the demand first so the computation is not emitted
    /// either.
    pub fn write_flag(&mut self, flag: Flag, value: E::Value) {
        let demand = self.flag_demand();
        self.write_flag_with_demand(flag, value, demand);
    }

    /// [`Self::write_flag`] under an explicit demand instead of the emitter's.
    pub fn write_flag_with_demand(&mut self, flag: Flag, value: E::Value, demand: FlagDemand) {
        if !demand.contains(flag) {
            return;
        }
        if let Some(desc) = self.arch.flag_model.reg_of(flag) {
            self.emitter.write_reg(desc, value);
        }
    }

    /// The shared flag engine. Computes ZF/SF/PF from the result and CF/OF/AF
    /// from the operand family, writing each flag the architecture actually has.
    /// `ArithKind::Other` leaves the status flags architecturally undefined.
    ///
    /// Only the flags in the consumer's [`Self::flag_demand`] are computed and
    /// written. Each demanded flag's computation is exactly the one emitted
    /// under full demand, in the same relative order, so narrowing removes
    /// whole per-flag groups without changing any surviving flag's program.
    pub fn emit_flags(
        &mut self,
        kind: ArithKind,
        result: E::Value,
        a: E::Value,
        b: E::Value,
        bits: u16,
    ) {
        let demand = self.flag_demand();
        self.emit_flags_with_demand(kind, result, a, b, bits, demand);
    }

    /// [`Self::emit_flags`] under an explicit demand instead of the emitter's.
    pub fn emit_flags_with_demand(
        &mut self,
        kind: ArithKind,
        result: E::Value,
        a: E::Value,
        b: E::Value,
        bits: u16,
        demand: FlagDemand,
    ) {
        if matches!(kind, ArithKind::Other) {
            return;
        }
        if demand.is_empty() {
            return;
        }

        // ZF / SF / PF — always from the result.
        if demand.contains(Flag::Zero) {
            let zero = self.emitter.imm(0, bits);
            let zf = self.emitter.compare(CmpOp::Eq, result.clone(), zero);
            self.write_flag_with_demand(Flag::Zero, zf, demand);
        }

        if demand.contains(Flag::Sign) {
            let zero = self.emitter.imm(0, bits);
            let sf = self.emitter.compare(CmpOp::SLt, result.clone(), zero);
            self.write_flag_with_demand(Flag::Sign, sf, demand);
        }

        if demand.contains(Flag::Parity) {
            let pf = self.parity(result.clone(), bits);
            self.write_flag_with_demand(Flag::Parity, pf, demand);
        }

        match kind {
            ArithKind::Add => {
                if demand.contains(Flag::Carry) {
                    let cf = self.emitter.compare(CmpOp::ULt, result.clone(), a.clone());
                    self.write_flag_with_demand(Flag::Carry, cf, demand);
                }
                if demand.contains(Flag::Overflow) {
                    let of = self.overflow_add(a.clone(), b.clone(), result.clone(), bits);
                    self.write_flag_with_demand(Flag::Overflow, of, demand);
                }
                if demand.contains(Flag::AuxCarry) {
                    let af = self.aux_carry(a, b, result, bits);
                    self.write_flag_with_demand(Flag::AuxCarry, af, demand);
                }
            }
            // `INC`/`DEC`: identical to Add/Sub except CF is architecturally
            // preserved, so it is simply never written. The kind carries that
            // in the program rather than leaving the engine to write a carry a
            // later micro-op has to undo.
            ArithKind::AddKeepCarry => {
                if demand.contains(Flag::Overflow) {
                    let of = self.overflow_add(a.clone(), b.clone(), result.clone(), bits);
                    self.write_flag_with_demand(Flag::Overflow, of, demand);
                }
                if demand.contains(Flag::AuxCarry) {
                    let af = self.aux_carry(a, b, result, bits);
                    self.write_flag_with_demand(Flag::AuxCarry, af, demand);
                }
            }
            ArithKind::SubKeepCarry => {
                if demand.contains(Flag::Overflow) {
                    let of = self.overflow_sub(a.clone(), b.clone(), result.clone(), bits);
                    self.write_flag_with_demand(Flag::Overflow, of, demand);
                }
                if demand.contains(Flag::AuxCarry) {
                    let af = self.aux_carry(a, b, result, bits);
                    self.write_flag_with_demand(Flag::AuxCarry, af, demand);
                }
            }
            ArithKind::AddCarry => {
                // `result = a + b + CF_in`. Two-step carry-out: a single
                // `result <u a` misses the `b == all-ones && CF_in == 1` case
                // (then `result == a` yet a carry occurred). Recompute the
                // pre-carry sum and OR both carry stages.
                if demand.contains(Flag::Carry) {
                    let mid = self.emitter.binop(BinOp::Add, a.clone(), b.clone(), bits);
                    let c1 = self.emitter.compare(CmpOp::ULt, mid.clone(), a.clone());
                    let c2 = self.emitter.compare(CmpOp::ULt, result.clone(), mid);
                    let cf = self.emitter.binop(BinOp::Or, c1, c2, 1);
                    self.write_flag_with_demand(Flag::Carry, cf, demand);
                }
                if demand.contains(Flag::Overflow) {
                    let of = self.overflow_add(a.clone(), b.clone(), result.clone(), bits);
                    self.write_flag_with_demand(Flag::Overflow, of, demand);
                }
                if demand.contains(Flag::AuxCarry) {
                    let af = self.aux_carry(a, b, result, bits);
                    self.write_flag_with_demand(Flag::AuxCarry, af, demand);
                }
            }
            ArithKind::SubBorrow => {
                // `result = a - b - CF_in`. Two-step borrow-out: `mid = a - b`,
                // `CF_in = mid - result`; borrow = (a <u b) || (mid <u CF_in).
                // The single-step `a <u b` misses `a == b && CF_in == 1`.
                if demand.contains(Flag::Carry) {
                    let mid = self.emitter.binop(BinOp::Sub, a.clone(), b.clone(), bits);
                    let cf_in = self
                        .emitter
                        .binop(BinOp::Sub, mid.clone(), result.clone(), bits);
                    let b1 = self.emitter.compare(CmpOp::ULt, a.clone(), b.clone());
                    let b2 = self.emitter.compare(CmpOp::ULt, mid, cf_in);
                    let borrow = self.emitter.binop(BinOp::Or, b1, b2, 1);
                    let cf = match self.arch.flag_model.carry_polarity {
                        CarryPolarity::BorrowSet => borrow,
                        CarryPolarity::BorrowClear => {
                            let zero = self.emitter.imm(0, 1);
                            self.emitter.compare(CmpOp::Eq, borrow, zero) // carry = !borrow
                        }
                    };
                    self.write_flag_with_demand(Flag::Carry, cf, demand);
                }
                if demand.contains(Flag::Overflow) {
                    let of = self.overflow_sub(a.clone(), b.clone(), result.clone(), bits);
                    self.write_flag_with_demand(Flag::Overflow, of, demand);
                }
                if demand.contains(Flag::AuxCarry) {
                    let af = self.aux_carry(a, b, result, bits);
                    self.write_flag_with_demand(Flag::AuxCarry, af, demand);
                }
            }
            ArithKind::Sub => {
                if demand.contains(Flag::Carry) {
                    let cf = match self.arch.flag_model.carry_polarity {
                        CarryPolarity::BorrowSet => {
                            self.emitter.compare(CmpOp::ULt, a.clone(), b.clone())
                        }
                        CarryPolarity::BorrowClear => {
                            self.emitter.compare(CmpOp::UGe, a.clone(), b.clone())
                        }
                    };
                    self.write_flag_with_demand(Flag::Carry, cf, demand);
                }
                if demand.contains(Flag::Overflow) {
                    let of = self.overflow_sub(a.clone(), b.clone(), result.clone(), bits);
                    self.write_flag_with_demand(Flag::Overflow, of, demand);
                }
                if demand.contains(Flag::AuxCarry) {
                    let af = self.aux_carry(a, b, result, bits);
                    self.write_flag_with_demand(Flag::AuxCarry, af, demand);
                }
            }
            ArithKind::Logic => {
                if demand.contains(Flag::Carry) {
                    let c0 = self.emitter.imm(0, 1);
                    self.write_flag_with_demand(Flag::Carry, c0, demand);
                }
                if demand.contains(Flag::Overflow) {
                    let o0 = self.emitter.imm(0, 1);
                    self.write_flag_with_demand(Flag::Overflow, o0, demand);
                }
                // x86 leaves AF undefined after logical operations. Preserve the
                // full architectural behavior set instead of under-approximating
                // that produced value as the incoming flag. Architectures without
                // an auxiliary-carry flag incur no choice or write, and neither
                // does a consumer that did not demand AF.
                if demand.contains(Flag::AuxCarry)
                    && self.arch.flag_model.reg_of(Flag::AuxCarry).is_some()
                {
                    let af = self
                        .emitter
                        .choice(ChoiceTemplate::unspecified().resolve(1));
                    self.write_flag_with_demand(Flag::AuxCarry, af, demand);
                }
            }
            ArithKind::Other => {}
        }
    }

    fn parity(&mut self, v: E::Value, bits: u16) -> E::Value {
        let mask = self.emitter.imm(0xff, bits);
        let low = self.emitter.binop(BinOp::And, v, mask, bits);
        let pc = self.emitter.unop(UnOp::Popcnt, low, bits);
        let one = self.emitter.imm(1, bits);
        let lsb = self.emitter.binop(BinOp::And, pc, one, bits);
        let zero = self.emitter.imm(0, bits);
        // Even parity (PF) = low bit of popcount is 0.
        self.emitter.compare(CmpOp::Eq, lsb, zero)
    }

    fn overflow_add(&mut self, a: E::Value, b: E::Value, result: E::Value, bits: u16) -> E::Value {
        let ar = self.emitter.binop(BinOp::Xor, a, result.clone(), bits);
        let br = self.emitter.binop(BinOp::Xor, b, result, bits);
        let t = self.emitter.binop(BinOp::And, ar, br, bits);
        let zero = self.emitter.imm(0, bits);
        self.emitter.compare(CmpOp::SLt, t, zero)
    }

    fn overflow_sub(&mut self, a: E::Value, b: E::Value, result: E::Value, bits: u16) -> E::Value {
        let ab = self.emitter.binop(BinOp::Xor, a.clone(), b, bits);
        let ar = self.emitter.binop(BinOp::Xor, a, result, bits);
        let t = self.emitter.binop(BinOp::And, ab, ar, bits);
        let zero = self.emitter.imm(0, bits);
        self.emitter.compare(CmpOp::SLt, t, zero)
    }

    fn aux_carry(&mut self, a: E::Value, b: E::Value, result: E::Value, bits: u16) -> E::Value {
        let ab = self.emitter.binop(BinOp::Xor, a, b, bits);
        let t = self.emitter.binop(BinOp::Xor, ab, result, bits);
        let four = self.emitter.imm(4, bits);
        let sh = self.emitter.binop(BinOp::LShr, t, four, bits);
        self.emitter.trunc(sh, 1) // bit 4 of t
    }

    // ───────────────────────── conditions ─────────────────────────

    /// Evaluate a condition predicate against the flag bank. Driven by the
    /// manifest's carry polarity, so the same code serves x86 and ARM64.
    pub fn eval_cond(&mut self, c: Cond) -> E::Value {
        match c {
            Cond::Always => self.emitter.imm(1, 1),
            Cond::Eq => self.read_flag(Flag::Zero),
            Cond::Ne => self.not_flag(Flag::Zero),
            Cond::Neg => self.read_flag(Flag::Sign),
            Cond::Pos => self.not_flag(Flag::Sign),
            Cond::Ovf => self.read_flag(Flag::Overflow),
            Cond::NoOvf => self.not_flag(Flag::Overflow),
            Cond::ParityEven => self.read_flag(Flag::Parity),
            Cond::ParityOdd => self.not_flag(Flag::Parity),
            Cond::ULt => match self.arch.flag_model.carry_polarity {
                CarryPolarity::BorrowSet => self.read_flag(Flag::Carry),
                CarryPolarity::BorrowClear => self.not_flag(Flag::Carry),
            },
            Cond::UGe => {
                let v = self.eval_cond(Cond::ULt);
                self.bnot(v)
            }
            Cond::ULe => {
                let lt = self.eval_cond(Cond::ULt);
                let eq = self.eval_cond(Cond::Eq);
                self.bor(lt, eq)
            }
            Cond::UGt => {
                let le = self.eval_cond(Cond::ULe);
                self.bnot(le)
            }
            Cond::SLt => {
                let s = self.read_flag(Flag::Sign);
                let o = self.read_flag(Flag::Overflow);
                self.bxor(s, o)
            }
            Cond::SGe => {
                let v = self.eval_cond(Cond::SLt);
                self.bnot(v)
            }
            Cond::SLe => {
                let lt = self.eval_cond(Cond::SLt);
                let eq = self.eval_cond(Cond::Eq);
                self.bor(lt, eq)
            }
            Cond::SGt => {
                let le = self.eval_cond(Cond::SLe);
                self.bnot(le)
            }
        }
    }

    // ───────────────────────── 1-bit helpers ─────────────────────────

    fn bnot(&mut self, v: E::Value) -> E::Value {
        let one = self.emitter.imm(1, 1);
        self.emitter.binop(BinOp::Xor, v, one, 1)
    }
    fn band(&mut self, a: E::Value, b: E::Value) -> E::Value {
        self.emitter.binop(BinOp::And, a, b, 1)
    }
    fn bor(&mut self, a: E::Value, b: E::Value) -> E::Value {
        self.emitter.binop(BinOp::Or, a, b, 1)
    }
    fn bxor(&mut self, a: E::Value, b: E::Value) -> E::Value {
        self.emitter.binop(BinOp::Xor, a, b, 1)
    }
}

fn operand_refinement(operand: usize, role: SemanticOperandRole) -> SemanticSiteRefinement {
    SemanticSiteRefinement::new().with_operand(SemanticOperandSite::new(
        u8::try_from(operand).expect("decoded operand index must fit the semantic-site schema"),
        role,
    ))
}

fn synthesize_memory_request(
    profile: &ModeProfile,
    descriptor: AddressSpaceDesc,
    data_bits: u16,
) -> MemoryAccessRequest {
    let volatility = match descriptor.class {
        MemoryAccessClass::PortIo => MemoryVolatility::Volatile,
        MemoryAccessClass::Opaque | MemoryAccessClass::Vendor(_) => MemoryVolatility::Unknown,
        _ => MemoryVolatility::AddressDependent,
    };
    let mut request = descriptor.access(profile.addr_bits, data_bits, profile.endianness);
    request.guard = GuardPolicy::Unconditional;
    request.alignment = MemoryAlignment::Unknown;
    request.volatility = volatility;
    request.may_fault = MayFaultPolicy::Unknown;
    request.ordering = MemoryOrdering::Unordered;
    request
        .validated()
        .unwrap_or_else(|error| panic!("invalid synthesized guest-memory request: {error}"))
}

fn synthesize_unknown_memory_request(
    profile: &ModeProfile,
    space: AddrSpace,
    data_bits: u16,
) -> MemoryAccessRequest {
    MemoryAccessRequest::unknown_address_space(space, profile.addr_bits, data_bits)
        .validated()
        .unwrap_or_else(|error| panic!("invalid unknown-space memory request: {error}"))
}

#[cfg(test)]
mod memory_request_tests {
    use super::*;
    use crate::memory::{
        AddressSpaceAliasGroup, AddressSpaceEndianPolicy, AddressSpaceResolution,
        AddressableUnitWidth, EvaluationStrictness, FalseGuardEffect, FalseLoadValue,
        GuardEvaluation, MemoryEndian,
    };
    use crate::types::Endian;

    fn descriptor(
        space: AddrSpace,
        name: &'static str,
        alias: u32,
        unit_bits: u16,
        endian_policy: AddressSpaceEndianPolicy,
        class: MemoryAccessClass,
    ) -> AddressSpaceDesc {
        AddressSpaceDesc::new(
            space,
            name,
            AddressSpaceAliasGroup(alias),
            unit_bits,
            endian_policy,
            class,
        )
    }

    #[test]
    fn request_uses_mode_and_manifest_memory_shape() {
        let mut profile = ModeProfile::flat(32);
        profile.addr_bits = 24;
        profile.endianness = Endian::Big;

        let request = synthesize_memory_request(
            &profile,
            descriptor(
                AddrSpace::Data,
                "words",
                4,
                16,
                AddressSpaceEndianPolicy::ModeDerived,
                MemoryAccessClass::NormalData,
            ),
            64,
        );
        assert_eq!(request.address_width_bits, 24);
        assert_eq!(request.data_width_bits, 64);
        assert_eq!(request.addressable_unit, AddressableUnitWidth::Bits(16));
        assert_eq!(request.endian, MemoryEndian::Big);
        assert!(matches!(
            request.space_resolution,
            AddressSpaceResolution::Resolved {
                ref name,
                alias_group: AddressSpaceAliasGroup(4)
            } if &**name == "words"
        ));
        assert_eq!(request.ordering, MemoryOrdering::Unordered);
        assert_eq!(request.alignment, MemoryAlignment::Unknown);
        assert_eq!(request.may_fault, MayFaultPolicy::Unknown);
        assert_eq!(request.volatility, MemoryVolatility::AddressDependent);
    }

    #[test]
    fn data_code_io_and_vendor_spaces_keep_distinct_classes() {
        let profile = ModeProfile::flat(64);
        let data = synthesize_memory_request(
            &profile,
            descriptor(
                AddrSpace::Data,
                "data",
                0,
                8,
                AddressSpaceEndianPolicy::ModeDerived,
                MemoryAccessClass::NormalData,
            ),
            8,
        );
        let code = synthesize_memory_request(
            &profile,
            descriptor(
                AddrSpace::Code,
                "code",
                0,
                8,
                AddressSpaceEndianPolicy::ModeDerived,
                MemoryAccessClass::InstructionFetch,
            ),
            8,
        );
        let io = synthesize_memory_request(
            &profile,
            descriptor(
                AddrSpace::Io,
                "io",
                1,
                8,
                AddressSpaceEndianPolicy::Fixed(Endian::Little),
                MemoryAccessClass::PortIo,
            ),
            8,
        );
        let vendor = synthesize_memory_request(
            &profile,
            descriptor(
                AddrSpace::Vendor(9),
                "vendor-device",
                9,
                8,
                AddressSpaceEndianPolicy::Unknown,
                MemoryAccessClass::Device,
            ),
            8,
        );

        assert_eq!(data.class, MemoryAccessClass::NormalData);
        assert_eq!(code.class, MemoryAccessClass::InstructionFetch);
        assert_eq!(io.class, MemoryAccessClass::PortIo);
        assert_eq!(io.volatility, MemoryVolatility::Volatile);
        assert_eq!(vendor.class, MemoryAccessClass::Device);
        assert_eq!(vendor.volatility, MemoryVolatility::AddressDependent);
    }

    #[test]
    fn conventional_guarded_requests_state_exact_false_behavior() {
        let profile = ModeProfile::flat(64);
        let data = descriptor(
            AddrSpace::Data,
            "data",
            0,
            8,
            AddressSpaceEndianPolicy::ModeDerived,
            MemoryAccessClass::NormalData,
        );
        let load = synthesize_memory_request(&profile, data, 32).conventional_guarded_load();
        let store = synthesize_memory_request(&profile, data, 32).conventional_guarded_store();

        let expected_evaluation = GuardEvaluation {
            address: EvaluationStrictness::SuppressedWhenFalse,
            data: EvaluationStrictness::SuppressedWhenFalse,
        };
        assert!(matches!(
            load.guard,
            GuardPolicy::Conditional {
                evaluation,
                false_effect: FalseGuardEffect::SuppressAccessAndFaults,
                false_load: FalseLoadValue::Zero,
            } if evaluation == expected_evaluation
        ));
        assert!(matches!(
            store.guard,
            GuardPolicy::Conditional {
                evaluation,
                false_effect: FalseGuardEffect::SuppressAccessAndFaults,
                false_load: FalseLoadValue::NotApplicable,
            } if evaluation == expected_evaluation
        ));
    }

    #[test]
    fn fixed_endian_ignores_mode_while_mode_derived_tracks_it() {
        let mut profile = ModeProfile::flat(64);
        profile.endianness = Endian::Big;
        let fixed = synthesize_memory_request(
            &profile,
            descriptor(
                AddrSpace::Io,
                "io",
                1,
                8,
                AddressSpaceEndianPolicy::Fixed(Endian::Little),
                MemoryAccessClass::PortIo,
            ),
            32,
        );
        let derived = synthesize_memory_request(
            &profile,
            descriptor(
                AddrSpace::Data,
                "data",
                0,
                8,
                AddressSpaceEndianPolicy::ModeDerived,
                MemoryAccessClass::NormalData,
            ),
            32,
        );
        assert_eq!(fixed.endian, MemoryEndian::Little);
        assert_eq!(derived.endian, MemoryEndian::Big);
    }

    #[test]
    fn unlisted_space_does_not_inherit_data_properties() {
        let profile = ModeProfile::flat(64);
        let request = synthesize_unknown_memory_request(&profile, AddrSpace::Vendor(77), 13);
        assert_eq!(request.addressable_unit, AddressableUnitWidth::Unknown);
        assert_eq!(request.endian, MemoryEndian::Unknown);
        assert_eq!(request.class, MemoryAccessClass::Opaque);
        assert_eq!(request.volatility, MemoryVolatility::Unknown);
        assert_eq!(request.ordering, MemoryOrdering::Unknown);
        assert_eq!(request.space_resolution, AddressSpaceResolution::Unknown);
    }
}
