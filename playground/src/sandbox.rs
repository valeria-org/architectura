//! Concrete step-by-step execution sandbox over `architectura::reference`.
//!
//! Runs lifted `Function` / `Fragment` sequences against user-initialized
//! registers, flags, and sparse memory (with full manifest-accurate sub-register
//! aliasing via `architectura::ir::register_view`), capturing before/after
//! snapshots and exact deltas at every step.

use std::collections::BTreeMap;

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
    ResourceLimits,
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
    pub address: String,
    pub bits: u16,
    pub old_hex: String,
    pub new_hex: String,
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

fn parse_u64_addr(raw: &str) -> Result<u64, String> {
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

fn parse_hex_slice(raw: &str) -> Result<Vec<u8>, String> {
    let cleaned: String = raw
        .replace("0x", "")
        .replace("0X", "")
        .chars()
        .filter(|c| c.is_ascii_hexdigit())
        .collect();
    if !cleaned.len().is_multiple_of(2) {
        return Err(format!("odd hex digit count in memory init {raw:?}"));
    }
    let mut out = Vec::with_capacity(cleaned.len() / 2);
    for pair in cleaned.as_bytes().as_chunks::<2>().0 {
        let s = std::str::from_utf8(pair).map_err(|e| e.to_string())?;
        let b = u8::from_str_radix(s, 16).map_err(|e| e.to_string())?;
        out.push(b);
    }
    Ok(out)
}

// ── Playground Machine ───────────────────────────────────────────────────

#[derive(Clone, Debug)]
enum Undo {
    Register(ParentReg, Option<Vec<u64>>),
    Memory((u8, u64), Option<u8>),
}

struct PlaygroundMachine {
    manifest: &'static ArchManifest,
    family: ArchFamily,
    choice_prefer_one: bool,
    registers: BTreeMap<ParentReg, Vec<u64>>,
    memory: BTreeMap<(u8, u64), u8>,
    journal: Option<Vec<Undo>>,
    step_choices: Vec<ObservedChoiceEntry>,
    step_mem_deltas: Vec<MemDeltaEntry>,
}

impl PlaygroundMachine {
    fn new(manifest: &'static ArchManifest, family: ArchFamily, choice_prefer_one: bool) -> Self {
        Self {
            manifest,
            family,
            choice_prefer_one,
            registers: BTreeMap::new(),
            memory: BTreeMap::new(),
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

    fn rollback(&mut self) {
        if let Some(journal) = self.journal.take() {
            for entry in journal.into_iter().rev() {
                match entry {
                    Undo::Register(parent, Some(old)) => {
                        self.registers.insert(parent, old);
                    }
                    Undo::Register(parent, None) => {
                        self.registers.remove(&parent);
                    }
                    Undo::Memory(key, Some(byte)) => {
                        self.memory.insert(key, byte);
                    }
                    Undo::Memory(key, None) => {
                        self.memory.remove(&key);
                    }
                }
            }
        }
    }

    fn apply_delta(&mut self, delta: &StateDelta) {
        for r in &delta.registers {
            let _ = self.write_reg_limbs(r.register, r.value.limbs(), r.policy);
        }
        for m in &delta.memory {
            let space = space_id(m.request.address_space);
            let base = m.address.low_u64();
            let count = usize::from(m.request.data_width_bits / 8);
            let bytes = bv_to_bytes(&m.value, count, m.request.endian);
            for (i, b) in bytes.into_iter().enumerate() {
                self.memory.insert((space, base.wrapping_add(i as u64)), b);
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

    fn snapshot_memory(&self, changed_addrs: &BTreeMap<u64, ()>) -> Vec<MemSnapshotEntry> {
        // Group contiguous byte runs in Data address space (space = 0) into clean rows.
        let data_bytes: Vec<(u64, u8)> = self
            .memory
            .iter()
            .filter(|((space, _), _)| *space == 0)
            .map(|((_, addr), &b)| (*addr, b))
            .collect();
        if data_bytes.is_empty() {
            return Vec::new();
        }
        let mut rows = Vec::new();
        let mut start = data_bytes[0].0;
        let mut buf = vec![data_bytes[0].1];
        let mut any_changed = changed_addrs.contains_key(&start);

        for &(addr, b) in &data_bytes[1..] {
            if addr == start.wrapping_add(buf.len() as u64) && buf.len() < 16 {
                buf.push(b);
                if changed_addrs.contains_key(&addr) {
                    any_changed = true;
                }
            } else {
                rows.push(MemSnapshotEntry {
                    address: format!("{start:#x}"),
                    hex: crate::format::format_bytes_hex(&buf),
                    byte_len: buf.len(),
                    changed: any_changed,
                });
                start = addr;
                buf = vec![b];
                any_changed = changed_addrs.contains_key(&addr);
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

fn space_id(space: AddrSpace) -> u8 {
    match space {
        AddrSpace::Data => 0,
        AddrSpace::Code => 1,
        AddrSpace::Io => 2,
        AddrSpace::Vendor(_) => 3,
        _ => 4,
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
    bytes: &[u8],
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
        limbs[i / 8] |= u64::from(bytes[src_idx]) << ((i % 8) * 8);
    }
    mask_top(&mut limbs, bits);
    BitVector::from_limbs(bits, &limbs)
        .map_err(|e| EnvironmentError::failure("memory load", e.to_string()))
}

impl RegisterEnvironment for PlaygroundMachine {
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

impl MemoryEnvironment for PlaygroundMachine {
    fn load_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        if !matches!(request.addressable_unit, AddressableUnitWidth::Bits(8))
            || !request.data_width_bits.is_multiple_of(8)
        {
            return Err(EnvironmentError::unsupported(
                "memory load",
                "non-byte-aligned memory width is not supported in sandbox",
            ));
        }
        let space = space_id(request.address_space);
        let addr_mask = if request.address_width_bits >= 64 {
            u64::MAX
        } else {
            (1u64 << request.address_width_bits) - 1
        };
        let base = address.low_u64() & addr_mask;
        let count = usize::from(request.data_width_bits / 8);
        let mut bytes = vec![0u8; count];
        for (i, slot) in bytes.iter_mut().enumerate() {
            let a = base.wrapping_add(i as u64) & addr_mask;
            *slot = self.memory.get(&(space, a)).copied().unwrap_or(0);
        }
        bytes_to_bv(&bytes, request.data_width_bits, request.endian)
    }

    fn store_memory(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        if !matches!(request.addressable_unit, AddressableUnitWidth::Bits(8))
            || !request.data_width_bits.is_multiple_of(8)
        {
            return Err(EnvironmentError::unsupported(
                "memory store",
                "non-byte-aligned memory width is not supported in sandbox",
            ));
        }
        let space = space_id(request.address_space);
        let addr_mask = if request.address_width_bits >= 64 {
            u64::MAX
        } else {
            (1u64 << request.address_width_bits) - 1
        };
        let base = address.low_u64() & addr_mask;
        let count = usize::from(request.data_width_bits / 8);

        let mut old_bytes = vec![0u8; count];
        for (i, slot) in old_bytes.iter_mut().enumerate() {
            let a = base.wrapping_add(i as u64) & addr_mask;
            *slot = self.memory.get(&(space, a)).copied().unwrap_or(0);
        }
        let old_bv = bytes_to_bv(&old_bytes, request.data_width_bits, request.endian)?;

        let new_bytes = bv_to_bytes(value, count, request.endian);
        for (i, b) in new_bytes.into_iter().enumerate() {
            let a = base.wrapping_add(i as u64) & addr_mask;
            let prev = self.memory.insert((space, a), b);
            if let Some(j) = self.journal.as_mut() {
                j.push(Undo::Memory((space, a), prev));
            }
        }
        self.step_mem_deltas.push(MemDeltaEntry {
            address: format!("{base:#x}"),
            bits: request.data_width_bits,
            old_hex: limbs_to_hex(old_bv.limbs(), request.data_width_bits),
            new_hex: limbs_to_hex(value.limbs(), request.data_width_bits),
        });
        Ok(Some(old_bv))
    }
}

impl ChoiceEnvironment for PlaygroundMachine {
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

impl OpaqueEnvironment for PlaygroundMachine {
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

impl FloatingPointEnvironment for PlaygroundMachine {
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
) -> ExecutionTraceReport {
    let mut machine = PlaygroundMachine::new(
        manifest,
        family,
        config.choice_policy.eq_ignore_ascii_case("one"),
    );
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
    for mem in &config.memory {
        match (parse_u64_addr(&mem.address), parse_hex_slice(&mem.hex)) {
            (Ok(addr), Ok(bytes)) => {
                for (i, b) in bytes.into_iter().enumerate() {
                    machine.memory.insert((0, addr.wrapping_add(i as u64)), b);
                }
            }
            (Err(e), _) | (_, Err(e)) => init_warnings.push(e),
        }
    }

    // Also pre-seed every register read anywhere in the function at 0 so the UI
    // shows all relevant registers immediately at Step 0.
    seed_touched_registers(&mut machine, function);

    let entry_block = function.entry();
    let entry_addr = function.block(entry_block).map_or(0, |b| b.start_address);
    let empty_changed_regs = BTreeMap::new();
    let empty_changed_mem = BTreeMap::new();
    let (init_regs, init_flags) = machine.snapshot_registers(&empty_changed_regs);
    let init_mem = machine.snapshot_memory(&empty_changed_mem);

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

    'outer: while executed < max_steps && block_hops < 256 {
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
            machine.journal = Some(Vec::new());
            machine.step_choices.clear();
            machine.step_mem_deltas.clear();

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
                    machine.rollback();
                    executed += 1;
                    let (regs, flags) = machine.snapshot_registers(&BTreeMap::new());
                    let mem = machine.snapshot_memory(&BTreeMap::new());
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
                    machine.rollback();
                    if let Some(delta) = extract_visible_delta(&execution.visible_state) {
                        machine.apply_delta(&delta);
                    }
                    outcome = "Fault".to_string();
                    outcome_detail = format!("Raised architectural fault: {}", exit.kind.name);
                    halted_reason = outcome_detail.clone();
                    step_stopped = true;
                }
                Ok(ReferenceCompletion::RequirementViolated { reason }) => {
                    machine.rollback();
                    outcome = "Boundary".to_string();
                    outcome_detail = format!("Requirement violated: {reason}");
                    halted_reason = outcome_detail.clone();
                    completed = false;
                    step_stopped = true;
                }
                Ok(other) => {
                    machine.rollback();
                    outcome = "Boundary".to_string();
                    outcome_detail = format!("Unhandled completion: {other:?}");
                    halted_reason = outcome_detail.clone();
                    completed = false;
                    step_stopped = true;
                }
                Err(err) => {
                    machine.rollback();
                    outcome = "Boundary".to_string();
                    outcome_detail = err.to_string();
                    halted_reason = outcome_detail.clone();
                    completed = false;
                    step_stopped = true;
                }
            }

            let (reg_deltas, changed_parents) =
                compute_reg_deltas(&before_regs, &machine.registers, family);
            let mut changed_mem = BTreeMap::new();
            for md in &machine.step_mem_deltas {
                if let Ok(a) = parse_u64_addr(&md.address) {
                    for off in 0..u64::from(md.bits / 8).max(1) {
                        changed_mem.insert(a.wrapping_add(off), ());
                    }
                }
            }
            let (regs_after, flags_after) = machine.snapshot_registers(&changed_parents);
            let mem_after = machine.snapshot_memory(&changed_mem);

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
                let fired = value_of(condition).is_some_and(|v| !v.is_zero());
                if fired {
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

fn extract_visible_delta(visible: &ArchitecturallyVisibleState) -> Option<StateDelta> {
    match visible {
        ArchitecturallyVisibleState::Exact(d) | ArchitecturallyVisibleState::CanonicalPrefix(d) => {
            Some(d.clone())
        }
        ArchitecturallyVisibleState::PermittedMemorySubset { known_visible, .. }
        | ArchitecturallyVisibleState::Aarch64StructuredStoreFault { known_visible, .. }
        | ArchitecturallyVisibleState::Aarch64StructuredLoadFault { known_visible, .. } => {
            Some(known_visible.clone())
        }
        ArchitecturallyVisibleState::Unsupported {
            known_visible_prefix,
            ..
        } => Some(known_visible_prefix.clone()),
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
