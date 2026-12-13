//! Concrete step-by-step execution sandbox over `architectura::reference`.
//!
//! Runs lifted `Function` / `Fragment` sequences against user-initialized
//! registers, flags, and sparse memory (with full manifest-accurate sub-register
//! aliasing via `architectura::ir::register_view`), capturing before/after
//! snapshots and exact deltas at every step.

use std::collections::{BTreeMap, HashMap};

use architectura::ir::{
    register_view, BlockValue, CfgTarget, Function, ParentReg, RegisterView, Terminator, WriteKind,
};
use architectura::reference::{
    ArchitecturallyVisibleState, BitVector, ChoiceEnvironment, ConcreteEnvironment,
    EnvironmentError, ExecutionConfig, FloatingPointEnvironment, FloatingPointRequest,
    MemoryEnvironment, OpaqueEnvironment, OpaqueInvocation, ReferenceCompletion, ReferenceEmitter,
    ReferenceEmitterConfig, RegisterEnvironment, StateDelta,
};
use architectura_core::{
    AddrSpace, AddressableUnitWidth, ArchManifest, ChoiceBits, ChoiceContext, ChoiceSpec,
    ControlCaseConstant, MemoryAccessRequest, MemoryEndian, RegisterDesc, RegisterWritePolicy,
    ResourceLimits, TransferMask,
};
use serde::{Deserialize, Serialize};

use crate::format::limbs_to_hex;
use crate::names::{is_flag_register, parse_register_name, register_name, ArchFamily};
use crate::sequence::FragmentMeta;

// ── Request / Response Models ────────────────────────────────────────────

#[derive(Clone, Debug, Default, Deserialize)]
pub struct MemoryInit {
    pub address: String,
    pub hex: String,
}

#[derive(Clone, Debug, Deserialize)]
pub struct SandboxConfig {
    /// Initial register & flag values by architectural name (e.g. `"RAX": "40"`, `"CF": "1"`).
    #[serde(default)]
    pub registers: BTreeMap<String, String>,
    /// Initial sparse memory bytes at specified addresses.
    #[serde(default)]
    pub memory: Vec<MemoryInit>,
    /// Make the native instruction bytes readable as data below explicit overrides.
    #[serde(default)]
    pub map_code: bool,
    /// Policy for `Choice` requests (`"zero"` = minimum valid value, `"one"` = prefer 1 when valid).
    #[serde(default = "default_choice_policy")]
    pub choice_policy: String,
    /// Maximum number of instruction steps to execute (capped at 128).
    #[serde(default = "default_max_steps")]
    pub max_steps: usize,
}

fn default_choice_policy() -> String {
    "zero".to_string()
}

fn default_max_steps() -> usize {
    64
}

impl Default for SandboxConfig {
    fn default() -> Self {
        Self {
            registers: BTreeMap::new(),
            memory: Vec::new(),
            map_code: false,
            choice_policy: default_choice_policy(),
            max_steps: default_max_steps(),
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct RegSnapshotEntry {
    pub name: String,
    pub bits: u16,
    pub is_flag: bool,
    pub hex: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dec: Option<String>,
    pub changed: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct RegDeltaEntry {
    pub name: String,
    pub parent: String,
    pub bits: u16,
    pub is_flag: bool,
    pub old_hex: String,
    pub new_hex: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct MemSnapshotEntry {
    pub address: String,
    pub hex: String,
    pub byte_len: usize,
    pub changed: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct MemDeltaEntry {
    pub space: String,
    pub address: String,
    pub bits: u16,
    pub old_hex: String,
    pub new_hex: String,
}

/// Byte offsets are in ascending memory order, independent of scalar endianness.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ByteSource {
    /// Offset within the original instruction, or within the image if undecoded.
    Mapped {
        #[serde(skip_serializing_if = "Option::is_none")]
        insn_index: Option<usize>,
        offset: usize,
    },
    Manual {
        init_index: usize,
        offset: usize,
    },
    Zero,
    Store {
        step_index: usize,
        #[serde(skip_serializing_if = "Option::is_none")]
        insn_index: Option<usize>,
        event_index: usize,
        offset: usize,
    },
}

#[derive(Clone, Debug, Serialize)]
pub struct AccessByte {
    pub address: String,
    pub hex: String,
    pub source: ByteSource,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub old_hex: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub old_source: Option<ByteSource>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AccessKind {
    Load,
    Store,
}

#[derive(Clone, Debug, Serialize)]
pub struct MemoryEvent {
    pub kind: AccessKind,
    pub space: String,
    pub address: String,
    pub bits: u16,
    /// Loads record what was actually observed. Only stores can be rolled back.
    pub committed: bool,
    pub bytes: Vec<AccessByte>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ObservedChoiceEntry {
    pub kind: String,
    pub scope: String,
    pub bits: u16,
    pub chosen_hex: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct ExecutionStepReport {
    /// 0 = initial state before execution; 1..=N = state after executing step k.
    pub step_index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub insn_index: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub block_id: Option<u32>,
    pub address: String,
    pub disassembly: String,
    pub mnemonic: String,
    /// `"Initial"` | `"FallThrough"` | `"BranchTaken"` | `"BranchNotTaken"` | `"Jump"` | `"Call"` | `"Return"` | `"Stop"` | `"Fault"` | `"Boundary"` | `"ExitSequence"`
    pub outcome: String,
    pub outcome_detail: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_pc: Option<String>,
    pub reg_deltas: Vec<RegDeltaEntry>,
    pub mem_deltas: Vec<MemDeltaEntry>,
    pub memory_events: Vec<MemoryEvent>,
    pub memory_events_truncated: bool,
    pub choices: Vec<ObservedChoiceEntry>,
    pub registers: Vec<RegSnapshotEntry>,
    pub flags: Vec<RegSnapshotEntry>,
    pub memory: Vec<MemSnapshotEntry>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ExecutionTraceReport {
    pub completed: bool,
    pub halted_reason: String,
    pub total_steps: usize,
    pub init_warnings: Vec<String>,
    pub steps: Vec<ExecutionStepReport>,
}

// ── Bit Manipulation Helpers ─────────────────────────────────────────────

fn limbs_for(bits: u16) -> usize {
    usize::from(bits).div_ceil(64).max(1)
}

fn mask_top(limbs: &mut [u64], bits: u16) {
    let rem = bits % 64;
    if rem != 0
        && let Some(last) = limbs.last_mut()
    {
        *last &= (1u64 << rem) - 1;
    }
}

fn get_bit(limbs: &[u64], idx: usize) -> bool {
    limbs
        .get(idx / 64)
        .is_some_and(|w| (w >> (idx % 64)) & 1 != 0)
}

fn set_bit(limbs: &mut [u64], idx: usize, val: bool) {
    if let Some(w) = limbs.get_mut(idx / 64) {
        if val {
            *w |= 1u64 << (idx % 64);
        } else {
            *w &= !(1u64 << (idx % 64));
        }
    }
}

fn extract_bits(limbs: &[u64], offset: u16, bits: u16) -> Vec<u64> {
    let mut out = vec![0u64; limbs_for(bits)];
    for i in 0..usize::from(bits) {
        set_bit(&mut out, i, get_bit(limbs, usize::from(offset) + i));
    }
    out
}

fn insert_bits(limbs: &mut [u64], offset: u16, val: &[u64], bits: u16) {
    for i in 0..usize::from(bits) {
        set_bit(limbs, usize::from(offset) + i, get_bit(val, i));
    }
}

fn limbs_dec_opt(limbs: &[u64], bits: u16) -> Option<String> {
    if bits <= 64 {
        Some(limbs.first().copied().unwrap_or(0).to_string())
    } else if bits <= 128 {
        let lo = u128::from(limbs.first().copied().unwrap_or(0));
        let hi = u128::from(limbs.get(1).copied().unwrap_or(0));
        Some((lo | (hi << 64)).to_string())
    } else {
        None
    }
}

pub(crate) fn parse_u64_addr(raw: &str) -> Result<u64, String> {
    let s = raw.trim().replace('_', "");
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).map_err(|e| format!("invalid hex address {raw:?}: {e}"))
    } else {
        s.parse::<u64>()
            .map_err(|e| format!("invalid address {raw:?}: {e}"))
    }
}

fn parse_value_limbs(raw: &str, bits: u16) -> Result<Vec<u64>, String> {
    let s = raw.trim().replace('_', "");
    let count = limbs_for(bits);
    let mut out = vec![0u64; count];

    if let Some(neg) = s.strip_prefix('-') {
        let mag = parse_value_limbs(neg, bits)?;
        // Two's complement negation across limbs.
        let mut carry = 1u128;
        for i in 0..count {
            let sum = u128::from(!mag[i]) + carry;
            out[i] = sum as u64;
            carry = sum >> 64;
        }
        mask_top(&mut out, bits);
        return Ok(out);
    }

    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        let hex = hex.trim();
        if hex.is_empty() {
            return Err(format!("empty hex literal {raw:?}"));
        }
        for (i, ch) in hex.chars().rev().enumerate() {
            let digit = ch
                .to_digit(16)
                .ok_or_else(|| format!("invalid hex digit {ch:?} in {raw:?}"))?;
            let bit_pos = i * 4;
            if bit_pos < usize::from(bits) {
                let limb_idx = bit_pos / 64;
                let shift = bit_pos % 64;
                if limb_idx < count {
                    out[limb_idx] |= u64::from(digit) << shift;
                }
            }
        }
        mask_top(&mut out, bits);
        Ok(out)
    } else {
        let val = s
            .parse::<u128>()
            .map_err(|e| format!("invalid integer value {raw:?}: {e}"))?;
        out[0] = val as u64;
        if count > 1 {
            out[1] = (val >> 64) as u64;
        }
        mask_top(&mut out, bits);
        Ok(out)
    }
}

pub(crate) fn parse_hex_slice(raw: &str) -> Result<Vec<u8>, String> {
    // Keep both concrete overrides and static exclusions on the same parser.
    // Filtering bad characters could silently move bytes to another address.
    crate::parse_hex_bytes(raw).map_err(|e| format!("Invalid initial memory: {e}"))
}

// ── Playground Machine ───────────────────────────────────────────────────

// Limit the JSON expansion across the complete trace. Never split an access.
const MAX_TRACE_BYTES: usize = 16_384;

#[derive(Clone, Copy, Debug)]
struct MemoryCell {
    value: u8,
    source: ByteSource,
}

struct CodeImage<'a> {
    base: u64,
    bytes: &'a [u8],
    meta: &'a BTreeMap<u64, FragmentMeta>,
}

impl CodeImage<'_> {
    fn read(&self, address: u64) -> Option<MemoryCell> {
        let index = usize::try_from(address.wrapping_sub(self.base)).ok()?;
        let &value = self.bytes.get(index)?;
        let mut source = ByteSource::Mapped {
            insn_index: None,
            offset: index,
        };
        if let Some((&start, meta)) = self.meta.range(..=address).next_back()
            && let Ok(offset) = usize::try_from(address - start)
            && offset < meta.byte_len
        {
            source = ByteSource::Mapped {
                insn_index: Some(meta.insn_index),
                offset,
            };
        }
        Some(MemoryCell { value, source })
    }
}

type MemoryKey = (AddrSpace, u64);

#[derive(Clone, Debug)]
enum Undo {
    Register(ParentReg, Option<Vec<u64>>),
    Memory(usize, MemoryKey, Option<MemoryCell>),
}

struct PlaygroundMachine<'a> {
    manifest: &'static ArchManifest,
    family: ArchFamily,
    choice_prefer_one: bool,
    registers: BTreeMap<ParentReg, Vec<u64>>,
    image: Option<CodeImage<'a>>,
    // The overlay contains only manual initializers and executed writes.
    memory: HashMap<MemoryKey, MemoryCell>,
    step_index: usize,
    insn_index: Option<usize>,
    step_events: Vec<MemoryEvent>,
    step_truncated: bool,
    remaining_bytes: usize,
    journal: Option<Vec<Undo>>,
    step_choices: Vec<ObservedChoiceEntry>,
    step_mem_deltas: Vec<MemDeltaEntry>,
}

impl PlaygroundMachine<'_> {
    fn new(manifest: &'static ArchManifest, family: ArchFamily, choice_prefer_one: bool) -> Self {
        Self {
            manifest,
            family,
            choice_prefer_one,
            registers: BTreeMap::new(),
            image: None,
            memory: HashMap::new(),
            step_index: 0,
            insn_index: None,
            step_events: Vec::new(),
            step_truncated: false,
            remaining_bytes: MAX_TRACE_BYTES,
            journal: None,
            step_choices: Vec::new(),
            step_mem_deltas: Vec::new(),
        }
    }

    fn is_zero_register(&self, reg: RegisterDesc) -> bool {
        self.manifest
            .register_file
            .zero_register
            .is_some_and(|zero| {
                zero.cid == reg.id.cid && zero.arch == reg.id.arch && zero.role == reg.id.role
            })
    }

    fn view(&self, reg: RegisterDesc, policy: RegisterWritePolicy) -> RegisterView {
        let mut view = register_view(reg, &self.manifest.register_file);
        if view.bits < view.parent.bits {
            match policy {
                RegisterWritePolicy::Merge => view.write = WriteKind::Merge,
                RegisterWritePolicy::ZeroUpper => view.write = WriteKind::ZeroExtend,
                RegisterWritePolicy::Default => {}
            }
        }
        view
    }

    fn read_reg_limbs(&self, reg: RegisterDesc) -> Vec<u64> {
        if self.is_zero_register(reg) {
            return vec![0u64; limbs_for(reg.bits)];
        }
        let view = self.view(reg, RegisterWritePolicy::Default);
        match self.registers.get(&view.parent) {
            Some(parent_limbs) => extract_bits(parent_limbs, view.offset, view.bits),
            None => vec![0u64; limbs_for(reg.bits)],
        }
    }

    fn write_reg_limbs(
        &mut self,
        reg: RegisterDesc,
        val: &[u64],
        policy: RegisterWritePolicy,
    ) -> Vec<u64> {
        let prev = self.read_reg_limbs(reg);
        if self.is_zero_register(reg) {
            return prev;
        }
        let mut masked = val.to_vec();
        masked.resize(limbs_for(reg.bits), 0);
        mask_top(&mut masked, reg.bits);

        let view = self.view(reg, policy);
        let parent_len = limbs_for(view.parent.bits);
        let old = self.registers.get(&view.parent).cloned();
        let mut new_parent = match view.write {
            WriteKind::Replace | WriteKind::Exact | WriteKind::ZeroExtend => {
                vec![0u64; parent_len]
            }
            WriteKind::Merge => old.clone().unwrap_or_else(|| vec![0u64; parent_len]),
        };
        insert_bits(&mut new_parent, view.offset, &masked, view.bits);
        mask_top(&mut new_parent, view.parent.bits);

        if let Some(j) = self.journal.as_mut() {
            j.push(Undo::Register(view.parent, old));
        }
        self.registers.insert(view.parent, new_parent);
        prev
    }

    fn begin_step(&mut self, step_index: usize, insn_index: Option<usize>) {
        self.step_index = step_index;
        self.insn_index = insn_index;
        self.step_events.clear();
        self.step_truncated = false;
        self.journal = Some(Vec::new());
        self.step_choices.clear();
        self.step_mem_deltas.clear();
    }

    fn rollback(&mut self, visible: Option<&StateDelta>) {
        // This environment only implements whole stores, one per MemoryDelta.
        // On a fault the reference engine gives the guaranteed visible prefix.
        // Keep its original writer IDs and undo only later stores, in reverse.
        let keep = visible.map_or(0, |delta| delta.memory.len());
        self.step_mem_deltas.truncate(keep);
        for event in self
            .step_events
            .iter_mut()
            .filter(|e| e.kind == AccessKind::Store)
            .skip(keep)
        {
            event.committed = false;
        }
        if let Some(journal) = self.journal.take() {
            for entry in journal.into_iter().rev() {
                match entry {
                    Undo::Register(parent, Some(old)) => {
                        self.registers.insert(parent, old);
                    }
                    Undo::Register(parent, None) => {
                        self.registers.remove(&parent);
                    }
                    Undo::Memory(ordinal, _, _) if ordinal < keep => {}
                    Undo::Memory(_, key, Some(byte)) => {
                        self.memory.insert(key, byte);
                    }
                    Undo::Memory(_, key, None) => {
                        self.memory.remove(&key);
                    }
                }
            }
        }
        if let Some(delta) = visible {
            for r in &delta.registers {
                self.write_reg_limbs(r.register, r.value.limbs(), r.policy);
            }
        }
    }

    fn snapshot_registers(
        &self,
        changed_parents: &BTreeMap<ParentReg, ()>,
    ) -> (Vec<RegSnapshotEntry>, Vec<RegSnapshotEntry>) {
        let mut regs = Vec::new();
        let mut flags = Vec::new();
        for (&parent, limbs) in &self.registers {
            let desc = RegisterDesc::new(parent.id, parent.bits);
            let name = register_name(self.family, desc);
            let is_flag = is_flag_register(desc);
            let entry = RegSnapshotEntry {
                name,
                bits: parent.bits,
                is_flag,
                hex: limbs_to_hex(limbs, parent.bits),
                dec: limbs_dec_opt(limbs, parent.bits),
                changed: changed_parents.contains_key(&parent),
            };
            if is_flag {
                flags.push(entry);
            } else {
                regs.push(entry);
            }
        }
        (regs, flags)
    }

    fn snapshot_memory(&self) -> Vec<MemSnapshotEntry> {
        let mut data_bytes = self
            .memory
            .iter()
            .filter(|((space, _), _)| *space == AddrSpace::Data)
            .map(|((_, address), cell)| {
                let changed = matches!(cell.source, ByteSource::Store { step_index, .. }
                    if step_index == self.step_index);
                (*address, cell.value, changed)
            })
            .collect::<Vec<_>>();
        data_bytes.sort_unstable_by_key(|&(address, _, _)| address);
        if data_bytes.is_empty() {
            return Vec::new();
        }
        let mut rows = Vec::new();
        let mut start = data_bytes[0].0;
        let mut buf = vec![data_bytes[0].1];
        let mut any_changed = data_bytes[0].2;

        for &(addr, b, changed) in &data_bytes[1..] {
            if addr == start.wrapping_add(buf.len() as u64) && buf.len() < 16 {
                buf.push(b);
                any_changed |= changed;
            } else {
                rows.push(MemSnapshotEntry {
                    address: format!("{start:#x}"),
                    hex: crate::format::format_bytes_hex(&buf),
                    byte_len: buf.len(),
                    changed: any_changed,
                });
                start = addr;
                buf = vec![b];
                any_changed = changed;
            }
        }
        rows.push(MemSnapshotEntry {
            address: format!("{start:#x}"),
            hex: crate::format::format_bytes_hex(&buf),
            byte_len: buf.len(),
            changed: any_changed,
        });
        rows
    }
}

fn bv_to_bytes(bv: &BitVector, count: usize, endian: MemoryEndian) -> Vec<u8> {
    let mut raw = vec![0u8; count];
    for i in 0..count {
        let limb = bv.limbs().get(i / 8).copied().unwrap_or(0);
        let b = ((limb >> ((i % 8) * 8)) & 0xff) as u8;
        let idx = match endian {
            MemoryEndian::Big => count - 1 - i,
            _ => i,
        };
        raw[idx] = b;
    }
    raw
}

fn bytes_to_bv(
    bytes: &[MemoryCell],
    bits: u16,
    endian: MemoryEndian,
) -> Result<BitVector, EnvironmentError> {
    let count = bytes.len();
    let mut limbs = vec![0u64; limbs_for(bits)];
    for i in 0..count {
        let src_idx = match endian {
            MemoryEndian::Big => count - 1 - i,
            _ => i,
        };
        limbs[i / 8] |= u64::from(bytes[src_idx].value) << ((i % 8) * 8);
    }
    mask_top(&mut limbs, bits);
    BitVector::from_limbs(bits, &limbs)
        .map_err(|e| EnvironmentError::failure("memory load", e.to_string()))
}

impl RegisterEnvironment for PlaygroundMachine<'_> {
    fn read_register(&mut self, register: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        let limbs = self.read_reg_limbs(register);
        BitVector::from_limbs(register.bits, &limbs)
            .map_err(|e| EnvironmentError::failure("register read", e.to_string()))
    }

    fn write_register(
        &mut self,
        register: RegisterDesc,
        value: &BitVector,
        policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        let prev = self.write_reg_limbs(register, value.limbs(), policy);
        BitVector::from_limbs(register.bits, &prev)
            .map(Some)
            .map_err(|e| EnvironmentError::failure("register write", e.to_string()))
    }
}

impl PlaygroundMachine<'_> {
    fn read_cell(&self, key: MemoryKey) -> MemoryCell {
        if let Some(&cell) = self.memory.get(&key) {
            return cell;
        }
        if key.0 == AddrSpace::Data
            && let Some(cell) = self.image.as_ref().and_then(|image| image.read(key.1))
        {
            return cell;
        }
        MemoryCell {
            value: 0,
            source: ByteSource::Zero,
        }
    }

    fn access_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
        store: Option<&BitVector>,
    ) -> Result<BitVector, EnvironmentError> {
        let bits = request.data_width_bits;
        if !matches!(request.addressable_unit, AddressableUnitWidth::Bits(8))
            || !matches!(request.transfer_mask, TransferMask::All)
            || !bits.is_multiple_of(8)
            || bits == 0
            || !(1..=64).contains(&request.address_width_bits)
            || (bits > 8 && !matches!(request.endian, MemoryEndian::Big | MemoryEndian::Little))
        {
            return Err(EnvironmentError::unsupported(
                "memory access",
                "sandbox requires whole bytes, known byte order and addresses up to 64 bits",
            ));
        }
        let mask = u64::MAX >> (64 - request.address_width_bits);
        let base = address.low_u64() & mask;
        let space = request.address_space;
        let key = |offset: usize| (space, base.wrapping_add(offset as u64) & mask);
        let count = usize::from(bits / 8);
        let old: Vec<_> = (0..count).map(|i| self.read_cell(key(i))).collect();
        let previous = bytes_to_bv(&old, bits, request.endian)?;
        let new = store.map(|v| bv_to_bytes(v, count, request.endian));
        let record = count <= self.remaining_bytes;
        if !record {
            self.step_truncated = true;
        }
        self.remaining_bytes = self.remaining_bytes.saturating_sub(count);
        let mut bytes = Vec::with_capacity(if record { count } else { 0 });
        for (offset, prior) in old.into_iter().enumerate() {
            let at = key(offset);
            let current = if let Some(new) = &new {
                let cell = MemoryCell {
                    value: new[offset],
                    source: ByteSource::Store {
                        step_index: self.step_index,
                        insn_index: self.insn_index,
                        event_index: self.step_events.len(),
                        offset,
                    },
                };
                let prev = self.memory.insert(at, cell);
                if let Some(j) = &mut self.journal {
                    j.push(Undo::Memory(self.step_mem_deltas.len(), at, prev));
                }
                cell
            } else {
                prior
            };
            if record {
                bytes.push(AccessByte {
                    address: format!("{:#x}", at.1),
                    hex: format!("{:02x}", current.value),
                    source: current.source,
                    old_hex: store.map(|_| format!("{:02x}", prior.value)),
                    old_source: store.map(|_| prior.source),
                });
            }
        }
        if let Some(value) = store {
            self.step_mem_deltas.push(MemDeltaEntry {
                space: format!("{space:?}"),
                address: format!("{base:#x}"),
                bits,
                old_hex: limbs_to_hex(previous.limbs(), bits),
                new_hex: limbs_to_hex(value.limbs(), bits),
            });
        }
        if record {
            self.step_events.push(MemoryEvent {
                kind: if store.is_some() {
                    AccessKind::Store
                } else {
                    AccessKind::Load
                },
                space: format!("{space:?}"),
                address: format!("{base:#x}"),
                bits,
                committed: true,
                bytes,
            });
        }
        Ok(previous)
    }
}

impl MemoryEnvironment for PlaygroundMachine<'_> {
    fn load_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.access_memory(address, request, None)
    }

    fn store_memory(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.access_memory(address, request, Some(value)).map(Some)
    }
}

impl ChoiceEnvironment for PlaygroundMachine<'_> {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        let bits = spec.request.bits;
        let chosen = if self.choice_prefer_one {
            let mut ones = vec![0u64; limbs_for(bits)];
            ones[0] = 1;
            mask_top(&mut ones, bits);
            let candidate = ChoiceBits::new(bits, &ones).ok();
            if candidate
                .as_ref()
                .is_some_and(|c| spec.accepts(c).unwrap_or(false))
            {
                BitVector::from_limbs(bits, &ones)
                    .map_err(|e| EnvironmentError::failure("choice", e.to_string()))?
            } else {
                ConcreteEnvironment::new().choose(spec, context)?
            }
        } else {
            ConcreteEnvironment::new().choose(spec, context)?
        };
        self.step_choices.push(ObservedChoiceEntry {
            kind: format!("{:?}", spec.request.kind),
            scope: format!("{:?}", spec.request.scope),
            bits,
            chosen_hex: limbs_to_hex(chosen.limbs(), bits),
        });
        Ok(chosen)
    }
}

impl OpaqueEnvironment for PlaygroundMachine<'_> {
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        Err(EnvironmentError::unsupported(
            "opaque intrinsic",
            format!(
                "opaque `{}` has no concrete model in the browser sandbox",
                invocation.descriptor.identity.name
            ),
        ))
    }
}

impl FloatingPointEnvironment for PlaygroundMachine<'_> {
    fn evaluate_fp(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        ConcreteEnvironment::new().evaluate_fp(request)
    }
}

// ── Public Stepping Entrypoint ───────────────────────────────────────────

pub fn execute_function_trace(
    function: &Function,
    meta_by_addr: &BTreeMap<u64, FragmentMeta>,
    manifest: &'static ArchManifest,
    family: ArchFamily,
    config: &SandboxConfig,
    image: Option<(u64, &[u8])>,
) -> ExecutionTraceReport {
    let mut machine = PlaygroundMachine::new(
        manifest,
        family,
        config.choice_policy.eq_ignore_ascii_case("one"),
    );
    machine.image = image.map(|(base, bytes)| CodeImage {
        base,
        bytes,
        meta: meta_by_addr,
    });
    let mut init_warnings = Vec::new();

    // Seed initial registers & flags.
    for (raw_name, raw_val) in &config.registers {
        let Some(desc) = parse_register_name(family, raw_name) else {
            init_warnings.push(format!("Unrecognized register name {raw_name:?}"));
            continue;
        };
        match parse_value_limbs(raw_val, desc.bits) {
            Ok(limbs) => {
                machine.write_reg_limbs(desc, &limbs, RegisterWritePolicy::Default);
            }
            Err(err) => init_warnings.push(format!("Register {raw_name}: {err}")),
        }
    }

    // Seed initial sparse memory.
    for (init_index, mem) in config.memory.iter().enumerate() {
        match (parse_u64_addr(&mem.address), parse_hex_slice(&mem.hex)) {
            (Ok(addr), Ok(bytes)) => {
                for (offset, value) in bytes.into_iter().enumerate() {
                    machine.memory.insert(
                        (AddrSpace::Data, addr.wrapping_add(offset as u64)),
                        MemoryCell {
                            value,
                            source: ByteSource::Manual { init_index, offset },
                        },
                    );
                }
            }
            (Err(e), _) | (_, Err(e)) => {
                init_warnings.push(format!("Memory row {}: {e}", init_index + 1))
            }
        }
    }

    // Also pre-seed every register read anywhere in the function at 0 so the UI
    // shows all relevant registers immediately at Step 0.
    seed_touched_registers(&mut machine, function);

    let entry_block = function.entry();
    let entry_addr = function.block(entry_block).map_or(0, |b| b.start_address);
    let empty_changed_regs = BTreeMap::new();
    let (init_regs, init_flags) = machine.snapshot_registers(&empty_changed_regs);
    let init_mem = machine.snapshot_memory();

    let mut steps = vec![ExecutionStepReport {
        step_index: 0,
        insn_index: None,
        block_id: Some(entry_block.0),
        address: format!("{entry_addr:#x}"),
        disassembly: "Initial State".to_string(),
        mnemonic: "INIT".to_string(),
        outcome: "Initial".to_string(),
        outcome_detail: "Ready to execute from entry point.".to_string(),
        next_pc: Some(format!("{entry_addr:#x}")),
        reg_deltas: Vec::new(),
        mem_deltas: Vec::new(),
        memory_events: Vec::new(),
        memory_events_truncated: false,
        choices: Vec::new(),
        registers: init_regs,
        flags: init_flags,
        memory: init_mem,
    }];

    let max_steps = config.max_steps.clamp(1, 128);
    let mut cur_block_id = entry_block;
    let mut executed = 0usize;
    let mut block_hops = 0usize;
    let mut completed = true;
    let mut halted_reason = "Reached end of sequence".to_string();

    let emitter_cfg = ReferenceEmitterConfig {
        execution: ExecutionConfig {
            max_steps: 1 << 18,
            max_events: 1 << 16,
            max_state_deltas: 1 << 16,
            ..ExecutionConfig::STANDARD
        },
        control_limits: ResourceLimits::STANDARD,
        sequential_atomics: true,
        ..ReferenceEmitterConfig::default()
    };

    'outer: loop {
        if executed >= max_steps || block_hops >= 256 {
            completed = false;
            halted_reason = if executed >= max_steps {
                format!("Reached step budget ({max_steps} steps)")
            } else {
                "Reached block traversal budget (256 blocks)".to_string()
            };
            break;
        }
        block_hops += 1;
        let Some(block) = function.block(cur_block_id) else {
            completed = false;
            halted_reason = format!("Missing CFG block B{}", cur_block_id.0);
            break;
        };

        let mut block_values: Vec<Vec<Option<BitVector>>> =
            Vec::with_capacity(block.fragments.len());

        for (frag_idx, fragment) in block.fragments.iter().enumerate() {
            if executed >= max_steps {
                completed = false;
                halted_reason = format!("Reached step budget ({max_steps} steps)");
                break 'outer;
            }

            let addr = fragment.source_address.unwrap_or(block.start_address);
            let meta = meta_by_addr.get(&addr);
            let insn_index = meta.map(|m| m.insn_index);
            let disasm = meta
                .map(|m| m.disassembly.clone())
                .or_else(|| fragment.mnemonic.clone())
                .unwrap_or_else(|| "OP".to_string());
            let mnemonic = meta
                .map(|m| m.mnemonic.clone())
                .or_else(|| fragment.mnemonic.clone())
                .unwrap_or_else(|| "OP".to_string());

            let before_regs = machine.registers.clone();
            machine.begin_step(executed + 1, insn_index);

            let mut emitter = ReferenceEmitter::new(&mut machine, emitter_cfg);
            let replay_res = fragment.replay_with_values(&mut emitter);
            let (execution, frag_vals) = match replay_res {
                Ok(replayed) => {
                    let vals = replayed
                        .values()
                        .iter()
                        .map(|v| v.clone().and_then(|rv| rv.into_bitvector()))
                        .collect::<Vec<_>>();
                    (emitter.finish_vm(Ok(replayed.into_control())), vals)
                }
                Err(err) => {
                    let reason = emitter
                        .first_error()
                        .map_or_else(|| format!("replay error: {err}"), ToString::to_string);
                    drop(emitter);
                    machine.rollback(None);
                    executed += 1;
                    let (regs, flags) = machine.snapshot_registers(&BTreeMap::new());
                    let mem = machine.snapshot_memory();
                    steps.push(ExecutionStepReport {
                        step_index: executed,
                        insn_index,
                        block_id: Some(cur_block_id.0),
                        address: format!("{addr:#x}"),
                        disassembly: disasm,
                        mnemonic,
                        outcome: "Boundary".to_string(),
                        outcome_detail: reason.clone(),
                        next_pc: None,
                        reg_deltas: Vec::new(),
                        mem_deltas: Vec::new(),
                        memory_events: std::mem::take(&mut machine.step_events),
                        memory_events_truncated: machine.step_truncated,
                        choices: std::mem::take(&mut machine.step_choices),
                        registers: regs,
                        flags,
                        memory: mem,
                    });
                    completed = false;
                    halted_reason = reason;
                    break 'outer;
                }
            };

            let mut step_stopped = false;
            let mut outcome = "FallThrough".to_string();
            let mut outcome_detail = "Continues to next instruction".to_string();

            match execution.completion {
                Ok(ReferenceCompletion::Control(_)) => {
                    machine.journal = None;
                }
                Ok(ReferenceCompletion::ArchitecturalExit(exit)) => {
                    machine.rollback(extract_visible_delta(&execution.visible_state));
                    outcome = "Fault".to_string();
                    outcome_detail = format!("Raised architectural fault: {}", exit.kind.name);
                    halted_reason = outcome_detail.clone();
                    step_stopped = true;
                }
                Ok(ReferenceCompletion::RequirementViolated { reason }) => {
                    machine.rollback(None);
                    outcome = "Boundary".to_string();
                    outcome_detail = format!("Requirement violated: {reason}");
                    halted_reason = outcome_detail.clone();
                    completed = false;
                    step_stopped = true;
                }
                Ok(other) => {
                    machine.rollback(None);
                    outcome = "Boundary".to_string();
                    outcome_detail = format!("Unhandled completion: {other:?}");
                    halted_reason = outcome_detail.clone();
                    completed = false;
                    step_stopped = true;
                }
                Err(err) => {
                    machine.rollback(None);
                    outcome = "Boundary".to_string();
                    outcome_detail = err.to_string();
                    halted_reason = outcome_detail.clone();
                    completed = false;
                    step_stopped = true;
                }
            }

            let (reg_deltas, changed_parents) =
                compute_reg_deltas(&before_regs, &machine.registers, family);
            let (regs_after, flags_after) = machine.snapshot_registers(&changed_parents);
            let mem_after = machine.snapshot_memory();

            executed += 1;
            let is_last_in_block = frag_idx + 1 == block.fragments.len();
            block_values.push(frag_vals);

            let mut next_pc = None;
            if !step_stopped
                && !is_last_in_block
                && let Some(next_frag) = block.fragments.get(frag_idx + 1)
                && let Some(na) = next_frag.source_address
            {
                next_pc = Some(format!("{na:#x}"));
            }

            steps.push(ExecutionStepReport {
                step_index: executed,
                insn_index,
                block_id: Some(cur_block_id.0),
                address: format!("{addr:#x}"),
                disassembly: disasm,
                mnemonic,
                outcome,
                outcome_detail,
                next_pc,
                reg_deltas,
                mem_deltas: std::mem::take(&mut machine.step_mem_deltas),
                memory_events: std::mem::take(&mut machine.step_events),
                memory_events_truncated: machine.step_truncated,
                choices: std::mem::take(&mut machine.step_choices),
                registers: regs_after,
                flags: flags_after,
                memory: mem_after,
            });

            if step_stopped {
                break 'outer;
            }
        }

        // Resolve block terminator to pick next block or end execution cleanly.
        let value_of = |bv: &BlockValue| -> Option<BitVector> {
            block_values
                .get(bv.fragment)
                .and_then(|vals| vals.get(bv.value.0 as usize).cloned().flatten())
        };

        let last_step = steps.last_mut();
        match &block.terminator {
            Terminator::Jump(target)
            | Terminator::Repeat {
                continuation: target,
            } => match target {
                CfgTarget::Block { block: next_b, .. } => {
                    if let Some(s) = last_step {
                        let next_va = function.block(*next_b).map_or(0, |b| b.start_address);
                        s.outcome = "Jump".to_string();
                        s.outcome_detail =
                            format!("Continues at block B{} ({next_va:#x})", next_b.0);
                        s.next_pc = Some(format!("{next_va:#x}"));
                    }
                    cur_block_id = *next_b;
                }
                CfgTarget::Direct { va, .. } => {
                    if let Some(s) = last_step {
                        s.outcome = "ExitSequence".to_string();
                        s.outcome_detail = format!("Sequence completed → next PC {va:#x}");
                        s.next_pc = Some(format!("{va:#x}"));
                    }
                    halted_reason = format!("Completed sequence (next PC {va:#x})");
                    break;
                }
                CfgTarget::Indirect { value, .. } => {
                    let target_va = value.as_ref().and_then(value_of).map(|v| v.low_u64());
                    if let Some(s) = last_step {
                        s.outcome = "Jump".to_string();
                        s.outcome_detail = match target_va {
                            Some(va) => format!("Indirect jump → {va:#x}"),
                            None => "Indirect jump (external)".to_string(),
                        };
                        s.next_pc = target_va.map(|va| format!("{va:#x}"));
                    }
                    halted_reason = "Indirect jump exited sequence".to_string();
                    break;
                }
            },
            Terminator::Branch {
                condition,
                taken,
                fallthrough,
            } => {
                let cond_true = condition.as_ref().and_then(value_of).map(|v| !v.is_zero());
                match cond_true {
                    Some(is_taken) => {
                        let chosen = if is_taken { taken } else { fallthrough };
                        let tag = if is_taken {
                            "BranchTaken"
                        } else {
                            "BranchNotTaken"
                        };
                        match chosen {
                            CfgTarget::Block { block: next_b, .. } => {
                                let next_va =
                                    function.block(*next_b).map_or(0, |b| b.start_address);
                                if let Some(s) = last_step {
                                    s.outcome = tag.to_string();
                                    s.outcome_detail = format!(
                                        "{} → block B{} ({next_va:#x})",
                                        if is_taken {
                                            "Branch taken"
                                        } else {
                                            "Branch not taken"
                                        },
                                        next_b.0
                                    );
                                    s.next_pc = Some(format!("{next_va:#x}"));
                                }
                                cur_block_id = *next_b;
                            }
                            CfgTarget::Direct { va, .. } => {
                                if let Some(s) = last_step {
                                    s.outcome = tag.to_string();
                                    s.outcome_detail = format!(
                                        "{} → {va:#x} (outside slice)",
                                        if is_taken {
                                            "Branch taken"
                                        } else {
                                            "Branch not taken"
                                        }
                                    );
                                    s.next_pc = Some(format!("{va:#x}"));
                                }
                                halted_reason = format!("{tag} → {va:#x}");
                                break;
                            }
                            CfgTarget::Indirect { value, .. } => {
                                let va = value.as_ref().and_then(value_of).map(|v| v.low_u64());
                                if let Some(s) = last_step {
                                    s.outcome = tag.to_string();
                                    s.outcome_detail = format!("{tag} (indirect)");
                                    s.next_pc = va.map(|v| format!("{v:#x}"));
                                }
                                halted_reason = format!("{tag} (indirect)");
                                break;
                            }
                        }
                    }
                    None => {
                        completed = false;
                        halted_reason =
                            "Branch condition could not be evaluated concretely".to_string();
                        break;
                    }
                }
            }
            Terminator::Switch {
                selector,
                cases,
                default,
            } => {
                let Some(sel_val) = selector.as_ref().and_then(value_of) else {
                    completed = false;
                    halted_reason = "Switch selector could not be evaluated concretely".to_string();
                    break;
                };
                let matched = cases.iter().find(|(c, _)| switch_case_matches(&sel_val, c));
                let (chosen, case_desc, tag) = match matched {
                    Some((c, target)) => {
                        let case_hex = limbs_to_hex(c.limbs(), c.bits());
                        let is_binary_cond = cases.len() == 2
                            && cases[0].0.limbs().iter().all(|&w| w == 0)
                            && cases[1].0.limbs().first() == Some(&1)
                            && cases[1].0.limbs()[1..].iter().all(|&w| w == 0);
                        let outcome_tag = if is_binary_cond {
                            if sel_val.is_zero() {
                                "BranchNotTaken"
                            } else {
                                "BranchTaken"
                            }
                        } else {
                            "Switch"
                        };
                        (target, format!("case {case_hex}"), outcome_tag)
                    }
                    None => {
                        let sel_hex = limbs_to_hex(sel_val.limbs(), sel_val.bits());
                        (default, format!("default (selector={sel_hex})"), "Switch")
                    }
                };
                match chosen {
                    CfgTarget::Block { block: next_b, .. } => {
                        let next_va = function.block(*next_b).map_or(0, |b| b.start_address);
                        if let Some(s) = last_step {
                            s.outcome = tag.to_string();
                            s.outcome_detail =
                                format!("Switch {case_desc} → block B{} ({next_va:#x})", next_b.0);
                            s.next_pc = Some(format!("{next_va:#x}"));
                        }
                        cur_block_id = *next_b;
                    }
                    CfgTarget::Direct { va, .. } => {
                        if let Some(s) = last_step {
                            s.outcome = tag.to_string();
                            s.outcome_detail =
                                format!("Switch {case_desc} → {va:#x} (outside slice)");
                            s.next_pc = Some(format!("{va:#x}"));
                        }
                        halted_reason = format!("Switch {case_desc} → {va:#x}");
                        break;
                    }
                    CfgTarget::Indirect { value, .. } => {
                        let va = value.as_ref().and_then(value_of).map(|v| v.low_u64());
                        if let Some(s) = last_step {
                            s.outcome = tag.to_string();
                            s.outcome_detail = format!("Switch {case_desc} (indirect)");
                            s.next_pc = va.map(|v| format!("{v:#x}"));
                        }
                        halted_reason = format!("Switch {case_desc} (indirect)");
                        break;
                    }
                }
            }
            Terminator::Call { target, .. } => {
                let va = match target {
                    CfgTarget::Direct { va, .. } => Some(*va),
                    CfgTarget::Block { block: b, .. } => {
                        function.block(*b).map(|blk| blk.start_address)
                    }
                    CfgTarget::Indirect { value, .. } => {
                        value.as_ref().and_then(value_of).map(|v| v.low_u64())
                    }
                };
                if let Some(s) = last_step {
                    s.outcome = "Call".to_string();
                    s.outcome_detail = match va {
                        Some(v) => format!("Call target {v:#x}"),
                        None => "Call external target".to_string(),
                    };
                    s.next_pc = va.map(|v| format!("{v:#x}"));
                }
                halted_reason = "Reached call transfer".to_string();
                break;
            }
            Terminator::Return { target } => {
                let va = target.as_ref().and_then(value_of).map(|v| v.low_u64());
                if let Some(s) = last_step {
                    s.outcome = "Return".to_string();
                    s.outcome_detail = match va {
                        Some(v) => format!("Returned to {v:#x}"),
                        None => "Returned from function".to_string(),
                    };
                    s.next_pc = va.map(|v| format!("{v:#x}"));
                }
                halted_reason = "Function returned".to_string();
                break;
            }
            Terminator::Stop { reason } => {
                if let Some(s) = last_step {
                    s.outcome = "Stop".to_string();
                    s.outcome_detail = format!("Stopped ({reason:?})");
                }
                halted_reason = format!("Stopped ({reason:?})");
                break;
            }
            Terminator::Trap { trap } => {
                if let Some(s) = last_step {
                    s.outcome = "Fault".to_string();
                    s.outcome_detail = format!("Trapped: {}", trap.kind().name);
                }
                halted_reason = format!("Trapped: {}", trap.kind().name);
                break;
            }
            Terminator::ConditionalTrap {
                condition,
                trap,
                fallthrough,
            } => {
                let Some(predicate) = value_of(condition) else {
                    completed = false;
                    halted_reason = "Trap condition could not be evaluated concretely".to_string();
                    break;
                };
                if !predicate.is_zero() {
                    if let Some(s) = last_step {
                        s.outcome = "Fault".to_string();
                        s.outcome_detail = format!("Trapped: {}", trap.kind().name);
                    }
                    halted_reason = format!("Trapped: {}", trap.kind().name);
                    break;
                } else if let CfgTarget::Block { block: next_b, .. } = fallthrough {
                    cur_block_id = *next_b;
                } else {
                    break;
                }
            }
            Terminator::Unreachable => {
                if let Some(s) = last_step {
                    s.outcome = "Fault".to_string();
                    s.outcome_detail = "Reached unreachable terminator".to_string();
                }
                halted_reason = "Reached unreachable terminator".to_string();
                break;
            }
        }
    }

    ExecutionTraceReport {
        completed,
        halted_reason,
        total_steps: executed,
        init_warnings,
        steps,
    }
}

fn switch_case_matches(sel: &BitVector, case: &ControlCaseConstant) -> bool {
    let a = sel.limbs();
    let b = case.limbs();
    let n = a.len().max(b.len());
    (0..n).all(|i| a.get(i).copied().unwrap_or(0) == b.get(i).copied().unwrap_or(0))
}

fn extract_visible_delta(visible: &ArchitecturallyVisibleState) -> Option<&StateDelta> {
    match visible {
        ArchitecturallyVisibleState::Exact(d) | ArchitecturallyVisibleState::CanonicalPrefix(d) => {
            Some(d)
        }
        ArchitecturallyVisibleState::PermittedMemorySubset { known_visible, .. }
        | ArchitecturallyVisibleState::Aarch64StructuredStoreFault { known_visible, .. }
        | ArchitecturallyVisibleState::Aarch64StructuredLoadFault { known_visible, .. } => {
            Some(known_visible)
        }
        ArchitecturallyVisibleState::Unsupported {
            known_visible_prefix,
            ..
        } => Some(known_visible_prefix),
        #[allow(unreachable_patterns)]
        _ => None,
    }
}

fn seed_touched_registers(machine: &mut PlaygroundMachine, function: &Function) {
    use architectura::ir::Node;
    for block in function.blocks().values() {
        for frag in &block.fragments {
            for node in &frag.nodes {
                let reg_opt = match node {
                    Node::ReadReg { reg, .. }
                    | Node::WriteReg { reg, .. }
                    | Node::WriteRegCond { reg, .. } => Some(*reg),
                    _ => None,
                };
                if let Some(reg) = reg_opt
                    && !machine.is_zero_register(reg)
                {
                    let view = machine.view(reg, RegisterWritePolicy::Default);
                    machine
                        .registers
                        .entry(view.parent)
                        .or_insert_with(|| vec![0u64; limbs_for(view.parent.bits)]);
                }
            }
        }
    }
}

fn compute_reg_deltas(
    before: &BTreeMap<ParentReg, Vec<u64>>,
    after: &BTreeMap<ParentReg, Vec<u64>>,
    family: ArchFamily,
) -> (Vec<RegDeltaEntry>, BTreeMap<ParentReg, ()>) {
    let mut deltas = Vec::new();
    let mut changed = BTreeMap::new();
    for (&parent, new_limbs) in after {
        let old_limbs = before
            .get(&parent)
            .cloned()
            .unwrap_or_else(|| vec![0u64; limbs_for(parent.bits)]);
        if old_limbs != *new_limbs {
            let desc = RegisterDesc::new(parent.id, parent.bits);
            let name = register_name(family, desc);
            let is_flag = is_flag_register(desc);
            changed.insert(parent, ());
            deltas.push(RegDeltaEntry {
                name: name.clone(),
                parent: name,
                bits: parent.bits,
                is_flag,
                old_hex: limbs_to_hex(&old_limbs, parent.bits),
                new_hex: limbs_to_hex(new_limbs, parent.bits),
            });
        }
    }
    (deltas, changed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use architectura::reference::MemoryDelta;
    use architectura::x86::X86_MANIFEST;
    use serde_json::{json, Value};

    fn trace(hex: &str, sandbox: Value) -> Value {
        let request = json!({"arch":"x86_64", "base":"0x4000", "hex":hex, "sandbox":sandbox});
        let report: Value =
            serde_json::from_str(&crate::analyze_json(&request.to_string())).unwrap();
        assert_eq!(report["ok"], true, "{report}");
        report["execution"].clone()
    }

    #[test]
    fn data_mapping_is_opt_in_and_explicit_bytes_override_instruction_bytes() {
        // mov eax,[rbx] then nop. The load spans both instructions and one missing byte.
        let mut config = json!({"registers":{"RBX":"0x4000"}});
        let off = trace("8b 03 90", config.clone());
        let access = &off["steps"][1]["memory_events"][0];
        assert_eq!(access["bytes"][0]["source"]["kind"], "zero");
        config["map_code"] = json!(true);
        config["memory"] = json!([
            {"address":"0x4001","hex":"aa"},
            {"address":"0x4001","hex":"0Xbb"},
            {"address":"0x4000","hex":"cc ? dd"}
        ]);
        let on = trace("8b 03 90", config);
        assert_eq!(on["init_warnings"].as_array().unwrap().len(), 1);
        let step = &on["steps"][1];
        assert_eq!(step["memory"].as_array().unwrap().len(), 1);
        assert_eq!(step["memory"][0]["byte_len"], 1);
        let access = &step["memory_events"][0];
        assert_eq!(access["kind"], "load");
        assert_eq!(access["space"], "Data");
        let bytes = &access["bytes"];
        assert_eq!(
            bytes[0]["source"],
            json!({"kind":"mapped", "insn_index":0, "offset":0})
        );
        assert_eq!(
            bytes[1]["source"],
            json!({"kind":"manual", "init_index":1, "offset":0})
        );
        assert_eq!(
            bytes[2]["source"],
            json!({"kind":"mapped", "insn_index":1, "offset":0})
        );
        assert_eq!(bytes[3]["source"], json!({"kind":"zero"}));
        assert_eq!(step["reg_deltas"][0]["new_hex"], "0x90bb8b");
    }

    #[test]
    fn image_offsets_stop_at_instruction_boundaries_and_rollback_restores_the_image() {
        let meta = BTreeMap::from([(
            0x1000,
            FragmentMeta {
                insn_index: 3,
                byte_len: 2,
                disassembly: String::new(),
                mnemonic: String::new(),
            },
        )]);
        let mut m = PlaygroundMachine::new(&X86_MANIFEST, ArchFamily::X86, false);
        m.image = Some(CodeImage {
            base: 0x1000,
            bytes: &[0x8b, 0x03, 0xef],
            meta: &meta,
        });
        assert_eq!(
            m.read_cell((AddrSpace::Code, 0x1001)).source,
            ByteSource::Zero
        );
        let address = BitVector::from_u64(0x1001, 64).unwrap();
        let request = MemoryAccessRequest::new(AddrSpace::Data, 64, 16, 8, MemoryEndian::Little);
        m.begin_step(1, Some(1));
        // Even a same-value write changes the identity of the last writer.
        let value = m.load_memory(&address, &request).unwrap();
        assert_eq!(value.low_u64(), 0xef03);
        m.store_memory(&address, &value, &request).unwrap();
        assert!(matches!(
            m.read_cell((AddrSpace::Data, 0x1001)).source,
            ByteSource::Store { .. }
        ));
        m.rollback(None);
        assert!(!m.step_events[1].committed);
        assert!(m.snapshot_memory().is_empty());
        assert_eq!(
            m.read_cell((AddrSpace::Data, 0x1001)).source,
            ByteSource::Mapped {
                insn_index: Some(3),
                offset: 1,
            }
        );
        assert_eq!(
            m.read_cell((AddrSpace::Data, 0x1002)).source,
            ByteSource::Mapped {
                insn_index: None,
                offset: 2,
            }
        );
    }

    #[test]
    fn overlapping_stores_preserve_original_writer_for_untouched_bytes() {
        // mov [rbx],ecx; mov [rbx+1],dl; mov eax,[rbx]
        let t = trace(
            "89 0b 88 53 01 8b 03",
            json!({
                "registers":{"RBX":"0x5000", "ECX":"0x44332211", "DL":"0xfe"}
            }),
        );
        let steps = &t["steps"];
        let overwrite = &steps[2]["memory_events"][0]["bytes"][0];
        assert_eq!(overwrite["old_hex"], "22");
        assert_eq!(overwrite["old_source"]["offset"], 1);
        let read = &steps[3]["memory_events"][0]["bytes"];
        for (i, writer) in [1, 2, 1, 1].into_iter().enumerate() {
            assert_eq!(
                read[i]["source"],
                json!({"kind":"store", "step_index":writer,
                "insn_index":writer - 1, "event_index":0, "offset":if writer == 2 {0} else {i}})
            );
        }
        assert_eq!(steps[3]["reg_deltas"][0]["new_hex"], "0x4433fe11");
    }

    #[test]
    fn fault_retains_only_the_visible_prefix_without_reordering_reads() {
        let mut m = PlaygroundMachine::new(&X86_MANIFEST, ArchFamily::X86, false);
        let address = BitVector::from_u64(0xff, 8).unwrap();
        let request = MemoryAccessRequest::new(AddrSpace::Vendor(1), 8, 16, 8, MemoryEndian::Big);
        let first = BitVector::from_u64(0xaabb, 16).unwrap();
        m.begin_step(4, Some(2));
        let previous = m.store_memory(&address, &first, &request).unwrap();
        assert_eq!(m.step_events[0].bytes[1].address, "0x0");
        assert_eq!(m.step_events[0].bytes[1].hex, "bb");
        assert_eq!(m.load_memory(&address, &request).unwrap(), first);
        let second = BitVector::from_u64(0xccdd, 16).unwrap();
        m.store_memory(&address, &second, &request).unwrap();
        assert_eq!(m.load_memory(&address, &request).unwrap(), second);
        let visible = StateDelta {
            memory: vec![MemoryDelta {
                address: address.clone(),
                request: request.clone(),
                previous,
                value: first.clone(),
                aarch64_asimd_access: None,
            }],
            ..StateDelta::default()
        };
        m.rollback(Some(&visible));
        assert_eq!(m.step_mem_deltas.len(), 1);
        assert!(m.step_events[0].committed);
        assert!(!m.step_events[2].committed);
        assert_eq!(
            m.step_events[3].bytes[1].source,
            ByteSource::Store {
                step_index: 4,
                insn_index: Some(2),
                event_index: 2,
                offset: 1
            }
        );
        m.begin_step(5, Some(2));
        assert_eq!(m.load_memory(&address, &request).unwrap(), first);
        assert_eq!(
            m.step_events[0].bytes[1].source,
            ByteSource::Store {
                step_index: 4,
                insn_index: Some(2),
                event_index: 0,
                offset: 1
            }
        );
        let mut other = request.clone();
        other.address_space = AddrSpace::Vendor(2);
        assert!(m.load_memory(&address, &other).unwrap().is_zero());
        m.store_memory(&address, &second, &request).unwrap();
        m.rollback(None);
        assert!(m.step_mem_deltas.is_empty());
        assert_eq!(m.load_memory(&address, &request).unwrap(), first);
    }

    #[test]
    fn trace_cap_preserves_concrete_execution_and_reports_truncation() {
        let mut m = PlaygroundMachine::new(&X86_MANIFEST, ArchFamily::X86, false);
        let address = BitVector::zero(64).unwrap();
        let request = MemoryAccessRequest::new(AddrSpace::Data, 64, 16, 8, MemoryEndian::Little);
        let value = BitVector::from_u64(0x1234, 16).unwrap();
        m.remaining_bytes = 1;
        m.begin_step(1, Some(0));
        m.store_memory(&address, &value, &request).unwrap();
        assert!(m.step_events.is_empty() && m.step_truncated);
        m.begin_step(2, Some(1));
        assert_eq!(m.load_memory(&address, &request).unwrap(), value);
        assert!(m.step_events.is_empty() && m.step_truncated);
    }

    #[test]
    fn step_budget_at_a_back_edge_is_incomplete() {
        let t = trace("eb fe", json!({"max_steps":2}));
        assert_eq!(t["total_steps"], 2);
        assert_eq!(t["completed"], false);
        assert!(t["halted_reason"].as_str().unwrap().contains("step budget"));
    }
}
