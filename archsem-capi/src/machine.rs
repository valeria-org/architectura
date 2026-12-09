//! Concrete execution: a register file and sparse memory that lifted code runs
//! against through `archsem-ref`'s independent reference emitter.
//!
//! `archsem-ref` deliberately keeps every register descriptor an independent
//! cell. An emulator cannot: writing `AL` must be visible through `RAX`. The
//! machine therefore stores each register under the parent the manifest's
//! sub-register map declares (`architectura::ir::register_view`) and applies each
//! write's policy (merge, zero-extend, replace). The one rule the manifest does
//! not state is AArch64's vector bank: `Bn`/`Hn`/`Sn`/`Dn`/`Qn` share a `cid`
//! and, architecturally, a narrower write zeroes the rest of `Vn`, so the
//! machine aliases them to a 128-bit parent with that write rule.
//!
//! Every fragment runs transactionally: mutations are journaled, and when the
//! fragment does not complete normally the machine rolls back and re-applies
//! exactly the architecturally visible state the reference emitter reports.

use std::collections::BTreeMap;
use std::ptr;

use architectura::ir::{register_view, Fragment, ParentReg, RegisterView, WriteKind};
use architectura::reference::aarch64_asimd_access::{
    AsimdStructuredAccessPlan, AsimdStructuredMemoryControls,
};
use architectura::reference::{
    Aarch64AsimdByteAccess, ArchitecturallyVisibleState, BitVector, ChoiceEnvironment,
    ConcreteEnvironment, EnvironmentError, FloatingPointEnvironment, FloatingPointRequest,
    MemoryAccessKind, MemoryEnvironment, MemoryStoreProgress, MemoryWriteFragment,
    ObservedOpaqueResult, OpaqueEnvironment, OpaqueInvocation, ReferenceCompletion,
    ReferenceEmitter, ReferenceEmitterConfig, RegisterEnvironment, StateDelta,
};
use architectura_core::ops::{FpCmp, FpUnOp, RoundMode};
use architectura_core::{
    AddrSpace, AddressableUnitWidth, ArchManifest, ChoiceContext, ChoiceDomainRef, ChoiceSpec,
    ControlDestination, ControlGuard, ControlTarget, ControlTransferInner, GuardPolicy,
    MemoryAccessRequest, MemoryEndian, RegisterDesc, RegisterId, RegisterRole, RegisterWritePolicy,
    ReservationAction, TransferMask,
};

use crate::abi;
use crate::lift::{Failure, Isa, Lifter};
use crate::platform::Platform;

// ─── storage ─────────────────────────────────────────────────────────────

/// Bounds one `REP` instruction's iterations.
const MAX_REPEAT_ITERATIONS: u64 = 1 << 20;

/// Per-instruction evaluation bounds: generous enough for a long `REP`, still
/// finite.
fn execution_config() -> ReferenceEmitterConfig {
    ReferenceEmitterConfig {
        execution: architectura::reference::ExecutionConfig {
            max_steps: 1 << 26,
            max_events: 1 << 24,
            max_state_deltas: 1 << 24,
            ..architectura::reference::ExecutionConfig::STANDARD
        },
        // Single agent: an atomic read-modify-write is exactly a
        // load-modify-store.
        sequential_atomics: true,
        ..ReferenceEmitterConfig::default()
    }
}

/// A memory cell key: address space discriminator, vendor id, byte address.
type ByteKey = (u8, u16, u64);

/// A register's storage: its value and which of its bits are known.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Cell {
    value: Vec<u64>,
    known: Vec<u64>,
}

#[derive(Clone, Debug)]
enum Undo {
    Register(ParentReg, Option<Cell>),
    Memory(ByteKey, Option<u8>),
}

/// One committed register write, as the caller sees it.
#[derive(Clone, Debug)]
pub(crate) struct RegisterWrite {
    pub register: RegisterDesc,
    pub value: Vec<u64>,
}

/// One committed memory store.
#[derive(Clone, Debug)]
pub(crate) struct MemoryWrite {
    pub address: u64,
    pub bytes: Vec<u8>,
    pub space: u8,
    pub vendor: u16,
}

/// How a step or run ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Exit {
    /// Control continues at the address (fallthrough, jump, branch, call,
    /// return; `control` says which).
    Next { address: u64 },
    /// An architectural fault; state is what the architecture makes visible.
    /// `error_code` is the code it delivers, when raised with one (x86
    /// `#GP(selector)`).
    Fault {
        name: String,
        error_code: Option<u64>,
        value: Option<BitVector>,
    },
    /// A halt or wait.
    Stop { reason: String },
    /// Execution needed a byte that is not mapped; the instruction had no
    /// effect.
    Unmapped { address: u64 },
    /// Execution could not continue (uninitialized register, floating point,
    /// an opaque operation, ...); the instruction had no effect.
    Boundary { reason: String },
    /// A modeled-domain requirement the semantics depend on was false; the
    /// instruction had no effect.
    Requirement { reason: String },
    /// The instruction budget ran out before any other exit.
    Budget,
    /// A lifted function returned (to `address`, when its target is known).
    Return { address: Option<u64> },
    /// A lifted function reached a call: `target` is the callee (an address,
    /// or a Wasm function index), and `resume` the block to continue at once
    /// the callee returns.
    Call {
        target: Option<u64>,
        resume: Option<u32>,
    },
}

/// A caller-supplied handler plus its context pointer.
#[derive(Clone, Copy)]
pub(crate) struct Handler<F> {
    pub function: F,
    pub context: *mut core::ffi::c_void,
}

#[derive(Clone, Copy)]
pub(crate) enum GuestServiceHandler {
    V1(Handler<abi::GuestServiceFn>),
    V2(Handler<abi::GuestServiceFnV2>),
}

#[derive(Clone)]
pub struct Machine {
    pub(crate) guest_service: Option<GuestServiceHandler>,
    pub(crate) guest_service_bound: usize,
    pub(crate) named_guest_services: BTreeMap<(String, u32), (GuestServiceHandler, usize)>,
    pub(crate) arm64_bindings: Option<architectura::arm64::guest::Bindings>,
    pub(crate) apple_amx: Option<(
        architectura::arm64::apple::Generation,
        architectura::arm64::apple::amx::State,
    )>,
    arm64_fp_trace: Vec<(FloatingPointRequest, u32)>,
    pub(crate) arm64_services: architectura::reference::aarch64_guest::State,
    pub(crate) arm64_asimd_memory: Option<AsimdStructuredMemoryControls>,
    /// The `ARCHSEM_ARCH_*` a lifter must match to step this machine; `None`
    /// for a machine made for a lifted function of another platform.
    arch: Option<u32>,
    platform: Platform,
    manifest: &'static ArchManifest,
    zero_registers: bool,
    zero_memory: bool,
    pc: u64,
    registers: BTreeMap<ParentReg, Cell>,
    memory: BTreeMap<ByteKey, u8>,
    journal: Option<Vec<Undo>>,
    /// The unmapped byte that stopped the current fragment, if any.
    unmapped: Option<u64>,
    /// Committed effects of the most recent step/run/execute.
    pub(crate) register_writes: Vec<RegisterWrite>,
    pub(crate) memory_writes: Vec<MemoryWrite>,
    pub(crate) fp: Option<Handler<abi::FpFn>>,
    pub(crate) opaque: Option<Handler<abi::OpaqueFn>>,
    pub(crate) choice: Option<Handler<abi::ChoiceFn>>,
    /// The control kind (`ARCHSEM_CONTROL_*`) of the last instruction run.
    pub(crate) last_control: u32,
}

fn limbs_for(bits: u16) -> usize {
    usize::from(bits).div_ceil(64)
}

fn mask_top(limbs: &mut [u64], bits: u16) {
    let rem = bits % 64;
    if rem != 0
        && let Some(last) = limbs.last_mut()
    {
        *last &= (1u64 << rem) - 1;
    }
}

fn get_bit(limbs: &[u64], index: usize) -> bool {
    limbs
        .get(index / 64)
        .is_some_and(|limb| limb >> (index % 64) & 1 != 0)
}

fn set_bit(limbs: &mut [u64], index: usize, value: bool) {
    let limb = &mut limbs[index / 64];
    if value {
        *limb |= 1 << (index % 64);
    } else {
        *limb &= !(1 << (index % 64));
    }
}

fn extract(limbs: &[u64], offset: u16, bits: u16) -> Vec<u64> {
    let mut out = vec![0u64; limbs_for(bits)];
    for i in 0..usize::from(bits) {
        set_bit(&mut out, i, get_bit(limbs, usize::from(offset) + i));
    }
    out
}

fn insert(limbs: &mut [u64], offset: u16, value: &[u64], bits: u16) {
    for i in 0..usize::from(bits) {
        set_bit(limbs, usize::from(offset) + i, get_bit(value, i));
    }
}

fn space_key(space: AddrSpace) -> Result<(u8, u16), EnvironmentError> {
    Ok(match space {
        AddrSpace::Data => (abi::ADDRESS_SPACE_DATA, 0),
        AddrSpace::Code => (abi::ADDRESS_SPACE_CODE, 0),
        AddrSpace::Io => (abi::ADDRESS_SPACE_IO, 0),
        AddrSpace::Vendor(id) => (abi::ADDRESS_SPACE_VENDOR, id),
        #[allow(unreachable_patterns)]
        _ => {
            return Err(EnvironmentError::unsupported(
                "memory",
                "unknown address space",
            ))
        }
    })
}

fn bitvector(
    limbs: &[u64],
    bits: u16,
    surface: &'static str,
) -> Result<BitVector, EnvironmentError> {
    BitVector::from_limbs(bits, limbs)
        .map_err(|error| EnvironmentError::failure(surface, error.to_string()))
}

impl Machine {
    /// A machine for `ARCHSEM_ARCH_*` `arch` (x86 or AArch64).
    pub fn new(arch: u32, flags: u32) -> Result<Self, Failure> {
        let (isa, _, _) = crate::lift::architecture(arch).ok_or_else(|| {
            Failure::new(
                abi::STATUS_INVALID_ARGUMENT,
                format!("unknown architecture {arch}"),
            )
        })?;
        Self::for_platform(Platform::of_isa(isa), Some(arch), flags)
    }

    /// A machine for any platform; only one with `arch` can be stepped by a
    /// lifter, but any runs lifted functions of its platform.
    pub fn for_platform(
        platform: Platform,
        arch: Option<u32>,
        flags: u32,
    ) -> Result<Self, Failure> {
        if flags & !abi::MACHINE_KNOWN_FLAGS != 0 {
            return Err(Failure::new(
                abi::STATUS_INVALID_ARGUMENT,
                format!(
                    "unknown machine flags {:#x}",
                    flags & !abi::MACHINE_KNOWN_FLAGS
                ),
            ));
        }
        Ok(Self {
            guest_service: None,
            guest_service_bound: 0,
            named_guest_services: BTreeMap::new(),
            arm64_bindings: None,
            arm64_services: architectura::reference::aarch64_guest::State::default(),
            arm64_asimd_memory: None,
            apple_amx: None,
            arm64_fp_trace: Vec::new(),
            arch,
            platform,
            manifest: platform.manifest(),
            zero_registers: flags & abi::MACHINE_ZERO_REGISTERS != 0,
            zero_memory: flags & abi::MACHINE_ZERO_MEMORY != 0,
            pc: 0,
            registers: BTreeMap::new(),
            memory: BTreeMap::new(),
            journal: None,
            unmapped: None,
            register_writes: Vec::new(),
            memory_writes: Vec::new(),
            fp: None,
            opaque: None,
            choice: None,
            last_control: abi::CONTROL_FALLTHROUGH,
        })
    }

    pub fn pc(&self) -> u64 {
        self.pc
    }

    pub fn set_pc(&mut self, pc: u64) {
        self.pc = pc;
    }

    pub fn platform(&self) -> Platform {
        self.platform
    }

    // ── registers ────────────────────────────────────────────────────────

    fn is_zero_register(&self, reg: RegisterDesc) -> bool {
        self.manifest
            .register_file
            .zero_register
            .is_some_and(|zero| {
                zero.cid == reg.id.cid && zero.arch == reg.id.arch && zero.role == reg.id.role
            })
    }

    fn view(&self, reg: RegisterDesc, policy: RegisterWritePolicy) -> RegisterView {
        let mut view = if self.platform == Platform::Aarch64
            && reg.id.role == RegisterRole::Physical
            && reg.id.arch == architectura::arm64::regmap::ARCH
            && (architectura::arm64::regmap::VEC_BASE..architectura::arm64::regmap::VEC_BASE + 32)
                .contains(&reg.id.cid)
            && reg.bits <= 128
        {
            RegisterView {
                parent: ParentReg {
                    id: RegisterId {
                        offset: 0,
                        ..reg.id
                    },
                    bits: 2048,
                },
                offset: reg.id.offset,
                bits: reg.bits,
                write: WriteKind::ZeroExtend,
            }
        } else {
            register_view(reg, &self.manifest.register_file)
        };
        // The same policy refinement archsem-ir applies to write views.
        if view.bits < view.parent.bits {
            match policy {
                RegisterWritePolicy::Merge => view.write = WriteKind::Merge,
                RegisterWritePolicy::ZeroUpper => view.write = WriteKind::ZeroExtend,
                _ => {}
            }
        }
        view
    }

    fn describe(&self, reg: RegisterDesc) -> String {
        (self.platform.namer())(reg)
    }

    /// Read `reg` as limbs. Every bit read must be known, unless the machine
    /// reads unknown bits as zero.
    pub fn read_register(&self, reg: RegisterDesc) -> Result<Vec<u64>, String> {
        if self.is_zero_register(reg) {
            return Ok(vec![0; limbs_for(reg.bits)]);
        }
        let view = self.view(reg, RegisterWritePolicy::Default);
        let ones = vec![u64::MAX; limbs_for(view.bits)];
        let mut all = ones.clone();
        mask_top(&mut all, view.bits);
        match self.registers.get(&view.parent) {
            Some(cell) => {
                let known = extract(&cell.known, view.offset, view.bits);
                if known == all || self.zero_registers {
                    let mut value = extract(&cell.value, view.offset, view.bits);
                    for (value, known) in value.iter_mut().zip(&known) {
                        *value &= known;
                    }
                    Ok(value)
                } else {
                    Err(format!(
                        "register {} is partly uninitialized",
                        self.describe(reg)
                    ))
                }
            }
            None if self.zero_registers => Ok(vec![0; limbs_for(reg.bits)]),
            None => Err(format!("register {} is uninitialized", self.describe(reg))),
        }
    }

    /// Write `reg` under `policy`; returns the previous value of the slice
    /// when it was fully known.
    pub fn write_register(
        &mut self,
        reg: RegisterDesc,
        value: &[u64],
        policy: RegisterWritePolicy,
    ) -> Result<Option<Vec<u64>>, String> {
        if value.len() != limbs_for(reg.bits) {
            return Err(format!(
                "value for {} needs {} limbs",
                self.describe(reg),
                limbs_for(reg.bits)
            ));
        }
        let mut value = value.to_vec();
        mask_top(&mut value, reg.bits);
        if self.is_zero_register(reg) {
            return Ok(Some(vec![0; limbs_for(reg.bits)]));
        }
        let previous = Machine::read_register(self, reg).ok();
        let view = self.view(reg, policy);
        let parent_limbs = limbs_for(view.parent.bits);
        let old = self.registers.get(&view.parent).cloned();
        let mut slice_ones = vec![u64::MAX; limbs_for(view.bits)];
        mask_top(&mut slice_ones, view.bits);
        let new = match view.write {
            WriteKind::Replace | WriteKind::Exact | WriteKind::ZeroExtend => {
                let mut cell = Cell {
                    value: vec![0; parent_limbs],
                    known: vec![u64::MAX; parent_limbs],
                };
                mask_top(&mut cell.known, view.parent.bits);
                insert(&mut cell.value, view.offset, &value, view.bits);
                cell
            }
            WriteKind::Merge => {
                let mut cell = old.clone().unwrap_or_else(|| Cell {
                    value: vec![0; parent_limbs],
                    known: vec![0; parent_limbs],
                });
                insert(&mut cell.value, view.offset, &value, view.bits);
                insert(&mut cell.known, view.offset, &slice_ones, view.bits);
                cell
            }
        };
        if let Some(journal) = self.journal.as_mut() {
            journal.push(Undo::Register(view.parent, old));
        }
        self.registers.insert(view.parent, new);
        Ok(previous)
    }

    // ── memory ───────────────────────────────────────────────────────────

    pub fn write_memory(&mut self, space: (u8, u16), address: u64, bytes: &[u8]) {
        for (index, &byte) in bytes.iter().enumerate() {
            let key = (space.0, space.1, address.wrapping_add(index as u64));
            let old = self.memory.insert(key, byte);
            if let Some(journal) = self.journal.as_mut() {
                journal.push(Undo::Memory(key, old));
            }
        }
    }

    /// Copy the mapped prefix of `[address, address + out.len())`.
    pub fn read_memory(&self, space: (u8, u16), address: u64, out: &mut [u8]) -> usize {
        for (index, slot) in out.iter_mut().enumerate() {
            match self
                .memory
                .get(&(space.0, space.1, address.wrapping_add(index as u64)))
            {
                Some(&byte) => *slot = byte,
                None => return index,
            }
        }
        out.len()
    }

    pub fn unmap(&mut self, address: u64, len: u64) {
        let (space, vendor) = (abi::ADDRESS_SPACE_DATA, 0);
        for offset in 0..len {
            self.memory
                .remove(&(space, vendor, address.wrapping_add(offset)));
        }
    }

    fn access_bytes(
        &self,
        request: &MemoryAccessRequest,
        address: &BitVector,
        resolved_backing: Option<u64>,
    ) -> Result<(u8, u16, u64, usize, u64), EnvironmentError> {
        use architectura::arm64::pair_memory::{
            PairMemoryError, PairMemoryPolicy, GPR_ORDERED, LSCP_PAIR, SIMD_ORDERED,
        };
        use architectura_core::MemoryOrdering;
        if let architectura_core::Atomicity::GuestDefined { policy, group } = request.atomicity {
            let compatible = if policy == GPR_ORDERED {
                matches!(request.endian, MemoryEndian::Little | MemoryEndian::Big)
                    && matches!(
                        request.ordering,
                        MemoryOrdering::Acquire
                            | MemoryOrdering::AcquirePerLocation
                            | MemoryOrdering::AcquireLimitedRegion
                            | MemoryOrdering::Release
                            | MemoryOrdering::ReleaseLimitedRegion
                    )
            } else if matches!(policy, LSCP_PAIR | SIMD_ORDERED) {
                matches!(request.endian, MemoryEndian::Little | MemoryEndian::Big)
                    && match request.ordering {
                        MemoryOrdering::AcquirePerLocation | MemoryOrdering::Release => true,
                        MemoryOrdering::Acquire | MemoryOrdering::Relaxed => policy == LSCP_PAIR,
                        _ => false,
                    }
            } else {
                request.endian == MemoryEndian::Little
                    && request.ordering == MemoryOrdering::Unordered
            };
            if group.is_some()
                || request.address_space != AddrSpace::Data
                || request.address_width_bits != 64
                || !compatible
            {
                return Err(EnvironmentError::unsupported(
                    "guest atomicity",
                    "request does not match the A64 transfer policy",
                ));
            }
            match PairMemoryPolicy::FLAT_BASELINE.resolve(
                policy,
                address.low_u64(),
                request.data_width_bits,
            ) {
                Ok(_) => {}
                Err(PairMemoryError::AlignmentFault) => {
                    use architectura::reference::MemoryAccessKind;
                    use architectura_core::{FaultClass, FaultKind, FaultTrigger};
                    let access = if matches!(
                        request.ordering,
                        MemoryOrdering::Release | MemoryOrdering::ReleaseLimitedRegion
                    ) {
                        MemoryAccessKind::Store
                    } else {
                        MemoryAccessKind::Load
                    };
                    return Err(EnvironmentError::architectural_memory_fault(
                        FaultKind::new(
                            PairMemoryPolicy::alignment_fault_name(policy),
                            FaultTrigger::Alignment,
                            FaultClass::Fault,
                        ),
                        access,
                        1,
                    ));
                }
                Err(error) => {
                    return Err(EnvironmentError::unsupported(
                        "guest atomicity",
                        format!("{error:?}"),
                    ))
                }
            }
        }
        if request.privilege != architectura_core::MemoryPrivilegePolicy::Current {
            return Err(EnvironmentError::unsupported(
                "memory privilege",
                "unprivileged or unknown access policies require a guest permission model",
            ));
        }
        if request.ordering.is_limited_region() {
            return Err(EnvironmentError::unsupported(
                "limited-region ordering",
                "LORegion configuration and physical-address selection require a guest adapter",
            ));
        }
        if !matches!(request.addressable_unit, AddressableUnitWidth::Bits(8)) {
            return Err(EnvironmentError::unsupported(
                "memory",
                "only eight-bit addressable units are modeled",
            ));
        }
        if !matches!(request.transfer_mask, TransferMask::All)
            || !matches!(request.guard, GuardPolicy::Unconditional)
            || !matches!(request.reservation, ReservationAction::None)
        {
            return Err(EnvironmentError::unsupported(
                "memory",
                "masked, predicated, and reservation accesses are not modeled",
            ));
        }
        if !request.data_width_bits.is_multiple_of(8) || request.address_width_bits > 64 {
            return Err(EnvironmentError::unsupported(
                "memory",
                "access is not a whole number of bytes or its address exceeds 64 bits",
            ));
        }
        let (space, vendor) = space_key(request.address_space)?;
        let mask = if request.address_width_bits == 64 {
            u64::MAX
        } else {
            (1u64 << request.address_width_bits) - 1
        };
        let backing = if let Some(backing) = resolved_backing {
            backing
        } else {
            let controls = self.arm64_services.ordered_simd_memory();
            let logical = controls.structured_address(address.low_u64(), request)?;
            if request.aarch64_asimd_access.is_some() {
                logical & controls.address_mask
            } else {
                logical
            }
        };
        Ok((
            space,
            vendor,
            backing & mask,
            usize::from(request.data_width_bits / 8),
            mask,
        ))
    }

    fn byte_order(
        request: &MemoryAccessRequest,
        count: usize,
        index: usize,
    ) -> Result<usize, EnvironmentError> {
        match request.endian {
            MemoryEndian::Little => Ok(index),
            MemoryEndian::Big => Ok(count - 1 - index),
            _ => Err(EnvironmentError::unsupported(
                "memory",
                "unknown byte order",
            )),
        }
    }

    fn store_memory_at(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
        resolved_backing: Option<u64>,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        let (space, vendor, base, count, mask) =
            self.access_bytes(request, address, resolved_backing)?;
        if value.bits() != request.data_width_bits {
            return Err(EnvironmentError::failure(
                "memory write",
                "value width differs from the request",
            ));
        }
        let limbs = value.limbs();
        let mut previous = Some(vec![0u64; limbs_for(request.data_width_bits)]);
        for index in 0..count {
            let byte_address = base.wrapping_add(index as u64) & mask;
            let value_index = Self::byte_order(request, count, index)?;
            let byte = (limbs[value_index / 8] >> (8 * (value_index % 8))) as u8;
            let key = (space, vendor, byte_address);
            let old = self.memory.insert(key, byte);
            match (old, previous.as_mut()) {
                (Some(old), Some(previous)) => {
                    previous[value_index / 8] |= u64::from(old) << (8 * (value_index % 8));
                }
                (None, _) => previous = None,
                _ => {}
            }
            if let Some(journal) = self.journal.as_mut() {
                journal.push(Undo::Memory(key, old));
            }
        }
        previous
            .map(|limbs| bitvector(&limbs, request.data_width_bits, "memory write"))
            .transpose()
    }

    fn load_memory_at(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
        resolved_backing: Option<u64>,
    ) -> Result<BitVector, EnvironmentError> {
        let (space, vendor, base, count, mask) =
            self.access_bytes(request, address, resolved_backing)?;
        let mut limbs = vec![0u64; limbs_for(request.data_width_bits)];
        for index in 0..count {
            let byte_address = base.wrapping_add(index as u64) & mask;
            let byte = match self.memory.get(&(space, vendor, byte_address)) {
                Some(&byte) => byte,
                None if self.zero_memory => 0,
                None => {
                    self.unmapped.get_or_insert(byte_address);
                    return Err(EnvironmentError::unsupported(
                        "memory read",
                        format!("byte at {byte_address:#x} is not mapped"),
                    ));
                }
            };
            let value_index = Self::byte_order(request, count, index)?;
            limbs[value_index / 8] |= u64::from(byte) << (8 * (value_index % 8));
        }
        bitvector(&limbs, request.data_width_bits, "memory read")
    }

    fn arm64_asimd_plan(
        &self,
        address: &BitVector,
        request: &MemoryAccessRequest,
        kind: MemoryAccessKind,
    ) -> Result<Option<AsimdStructuredAccessPlan>, EnvironmentError> {
        let controls = self.arm64_services.ordered_simd_memory();
        let Some(policy) = self.arm64_asimd_memory.or_else(|| {
            controls
                .cpa
                .checks_address_increment()
                .then(AsimdStructuredMemoryControls::default)
        }) else {
            return Ok(None);
        };
        policy.plan(controls, address.low_u64(), request, kind)
    }

    fn arm64_asimd_store_backing(
        &self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<u64>, EnvironmentError> {
        let Some(plan) = self.arm64_asimd_plan(address, request, MemoryAccessKind::Store)? else {
            return Ok(None);
        };
        if plan.is_split() {
            return Err(EnvironmentError::unsupported(
                "AdvSIMD structured store",
                "split access requires store progress",
            ));
        }
        let logical = plan.units().next().unwrap().logical_address;
        Ok(Some(
            logical & self.arm64_services.ordered_simd_memory().address_mask,
        ))
    }

    // ── fragments ────────────────────────────────────────────────────────

    fn rollback(&mut self) {
        if let Some(journal) = self.journal.take() {
            for undo in journal.into_iter().rev() {
                match undo {
                    Undo::Register(parent, Some(old)) => {
                        self.registers.insert(parent, old);
                    }
                    Undo::Register(parent, None) => {
                        self.registers.remove(&parent);
                    }
                    Undo::Memory(key, Some(old)) => {
                        self.memory.insert(key, old);
                    }
                    Undo::Memory(key, None) => {
                        self.memory.remove(&key);
                    }
                }
            }
        }
    }

    fn apply(&mut self, delta: &StateDelta) -> Result<(), String> {
        for write in &delta.registers {
            self.write_register(write.register, write.value.limbs(), write.policy)?;
        }
        for store in &delta.memory {
            let result = if let Some(access) = store.aarch64_asimd_access {
                self.store_memory_at(
                    &store.address,
                    &store.value,
                    &store.request,
                    Some(access.backing_address),
                )
            } else {
                self.store_memory(&store.address, &store.value, &store.request)
            };
            result.map_err(|error| error.to_string())?;
        }
        Ok(())
    }

    fn record(&mut self, delta: &StateDelta) {
        for write in &delta.registers {
            self.register_writes.push(RegisterWrite {
                register: write.register,
                value: write.value.limbs().to_vec(),
            });
        }
        for store in &delta.memory {
            let backing = if let Some(access) = store.aarch64_asimd_access {
                Some(access.backing_address)
            } else {
                let Ok(backing) = self.arm64_asimd_store_backing(&store.address, &store.request)
                else {
                    continue;
                };
                backing
            };
            let Ok((space, vendor, address, count, _)) =
                self.access_bytes(&store.request, &store.address, backing)
            else {
                continue;
            };
            let limbs = store.value.limbs();
            let bytes = (0..count)
                .map(|index| {
                    let value_index =
                        Self::byte_order(&store.request, count, index).unwrap_or(index);
                    (limbs[value_index / 8] >> (8 * (value_index % 8))) as u8
                })
                .collect();
            self.memory_writes.push(MemoryWrite {
                address,
                bytes,
                space,
                vendor,
            });
        }
    }

    /// Run one fragment transactionally. On normal completion the effects are
    /// committed and the concrete control plus every value is returned; on any
    /// other outcome the machine holds exactly the architecturally visible
    /// state and the exit says why.
    pub(crate) fn run_fragment(
        &mut self,
        fragment: &Fragment,
    ) -> Result<architectura::reference::ConcreteControl, Exit> {
        // Kept separate from `run_fragment_values`: resolving the control needs
        // the settled execution, not just its values.
        self.journal = Some(Vec::new());
        self.unmapped = None;
        let mut emitter = ReferenceEmitter::new(&mut *self, execution_config());
        let execution = match fragment.replay_with_values(&mut emitter) {
            Ok(replayed) => emitter.finish_vm(Ok(replayed.into_control())),
            Err(error) => {
                let reason = emitter
                    .first_error()
                    .map_or_else(|| format!("replay failed: {error}"), ToString::to_string);
                drop(emitter);
                self.rollback();
                return Err(self.boundary(reason));
            }
        };
        self.settle(execution)
    }

    /// [`Self::run_fragment`], returning the fragment's concrete values (which
    /// terminator conditions and targets refer to) instead of its control.
    fn run_fragment_values(&mut self, fragment: &Fragment) -> Result<Vec<Option<BitVector>>, Exit> {
        self.journal = Some(Vec::new());
        self.unmapped = None;
        let mut emitter = ReferenceEmitter::new(&mut *self, execution_config());
        let (execution, values) = match fragment.replay_with_values(&mut emitter) {
            Ok(replayed) => {
                let values = replayed
                    .values()
                    .iter()
                    .map(|value| value.clone().and_then(|value| value.into_bitvector()))
                    .collect::<Vec<_>>();
                (emitter.finish_vm(Ok(replayed.into_control())), values)
            }
            Err(error) => {
                let reason = emitter
                    .first_error()
                    .map_or_else(|| format!("replay failed: {error}"), ToString::to_string);
                drop(emitter);
                self.rollback();
                return Err(self.boundary(reason));
            }
        };
        self.settle(execution).map(|_| values)
    }

    /// Commit a finished execution, or roll back to its architecturally
    /// visible state.
    fn settle(
        &mut self,
        execution: architectura::reference::ReferenceExecution,
    ) -> Result<architectura::reference::ConcreteControl, Exit> {
        let visible_delta = |visible: &ArchitecturallyVisibleState| -> Option<StateDelta> {
            match visible {
                ArchitecturallyVisibleState::Exact(delta)
                | ArchitecturallyVisibleState::CanonicalPrefix(delta) => Some(delta.clone()),
                ArchitecturallyVisibleState::PermittedMemorySubset { known_visible, .. }
                | ArchitecturallyVisibleState::Aarch64StructuredStoreFault {
                    known_visible, ..
                }
                | ArchitecturallyVisibleState::Aarch64StructuredLoadFault {
                    known_visible, ..
                } => Some(known_visible.clone()),
                ArchitecturallyVisibleState::Unsupported {
                    known_visible_prefix,
                    ..
                } => Some(known_visible_prefix.clone()),
                #[allow(unreachable_patterns)]
                _ => None,
            }
        };
        match execution.completion {
            Ok(ReferenceCompletion::Control(control)) => {
                // Normal completion: the journal already holds the visible
                // state.
                self.journal = None;
                if let Some(delta) = visible_delta(&execution.visible_state) {
                    self.record(&delta);
                }
                Ok(*control)
            }
            Ok(ReferenceCompletion::ArchitecturalExit(exit)) => {
                self.rollback();
                self.journal = Some(Vec::new());
                if let Some(delta) = visible_delta(&execution.visible_state) {
                    if let Err(reason) = self.apply(&delta) {
                        self.rollback();
                        return Err(Exit::Boundary { reason });
                    }
                    self.record(&delta);
                }
                self.journal = None;
                Err(Exit::Fault {
                    name: exit.kind.name.to_string(),
                    error_code: exit.error_code,
                    value: execution.trace.iter().rev().find_map(|event| match event {
                        architectura::reference::ReferenceTraceEvent::FaultWithValue {
                            kind,
                            value,
                        } if *kind == exit.kind => Some(value.clone()),
                        _ => None,
                    }),
                })
            }
            Ok(ReferenceCompletion::RequirementViolated { reason }) => {
                self.rollback();
                Err(Exit::Requirement {
                    reason: reason.to_string(),
                })
            }
            #[allow(unreachable_patterns)]
            Ok(other) => {
                self.rollback();
                Err(Exit::Boundary {
                    reason: format!("{other:?}"),
                })
            }
            Err(error) => {
                self.rollback();
                Err(self.boundary(error.to_string()))
            }
        }
    }

    /// Execute one fragment and resolve its control; `next` is the address of
    /// the following instruction.
    pub(crate) fn execute_fragment(&mut self, fragment: &Fragment, next: Option<u64>) -> Exit {
        self.last_control = crate::view::control_kind(&fragment.control);
        let exit = match self.run_fragment(fragment) {
            Ok(control) => resolve_control(&control, next),
            Err(exit) => exit,
        };
        if let Exit::Next { address } = exit {
            self.pc = address;
        }
        exit
    }

    fn boundary(&self, reason: String) -> Exit {
        match self.unmapped {
            Some(address) => Exit::Unmapped { address },
            None => Exit::Boundary { reason },
        }
    }

    /// Fetch, lift, and execute the instruction at the program counter.
    ///
    /// The instruction is lifted straight into the reference emitter, so a
    /// `REP` loop runs to completion inside one transaction whose visible
    /// state honors the loop's per-iteration commit points.
    /// Interpret a lifted function's CFG from `start` (its entry when `None`)
    /// until control leaves it, faults, or `max_blocks` blocks have run.
    /// Returns the exit and the number of fragments completed.
    pub(crate) fn run_function(
        &mut self,
        function: &architectura::ir::Function,
        start: Option<architectura::ir::BlockId>,
        max_blocks: u64,
    ) -> (Exit, u64) {
        let mut block_id = start.unwrap_or_else(|| function.entry());
        let mut completed = 0u64;
        for _ in 0..max_blocks {
            let Some(block) = function.block(block_id) else {
                return (
                    Exit::Boundary {
                        reason: format!("no block {}", block_id.0),
                    },
                    completed,
                );
            };
            self.pc = block.start_address;
            let mut values: Vec<Vec<Option<BitVector>>> = Vec::with_capacity(block.fragments.len());
            for fragment in &block.fragments {
                self.last_control = crate::view::control_kind(&fragment.control);
                if let Some(address) = fragment.source_address {
                    self.pc = address;
                }
                // The block terminator, not the fragment's own control,
                // decides the successor.
                match self.run_fragment_values(fragment) {
                    Ok(fragment_values) => values.push(fragment_values),
                    Err(exit) => return (exit, completed),
                }
                completed += 1;
            }
            let value_of = |value: &architectura::ir::BlockValue| -> Option<BitVector> {
                values
                    .get(value.fragment)
                    .and_then(|fragment| fragment.get(value.value.0 as usize).cloned().flatten())
            };
            let resolve = |target: &architectura::ir::CfgTarget| -> Result<Option<u64>, Exit> {
                match target {
                    architectura::ir::CfgTarget::Block { .. } => Ok(None),
                    architectura::ir::CfgTarget::Direct { va, .. } => Ok(Some(*va)),
                    architectura::ir::CfgTarget::Indirect { value, .. } => value
                        .as_ref()
                        .and_then(value_of)
                        .map(|value| Some(value.low_u64()))
                        .ok_or_else(|| Exit::Boundary {
                            reason: "indirect target value is unknown".into(),
                        }),
                }
            };
            let target = match next_target(&block.terminator, &value_of) {
                Step::Follow(target) => target,
                Step::Call {
                    target,
                    continuation,
                } => {
                    let callee = match resolve(target) {
                        Ok(address) => address,
                        Err(exit) => return (exit, completed),
                    };
                    let resume = continuation.and_then(|continuation| match continuation {
                        architectura::ir::CfgTarget::Block { block, .. } => Some(block.0),
                        _ => None,
                    });
                    if let Some(address) = callee {
                        self.pc = address;
                    }
                    return (
                        Exit::Call {
                            target: callee,
                            resume,
                        },
                        completed,
                    );
                }
                Step::Exit(exit) => {
                    if let Exit::Return {
                        address: Some(address),
                    } = exit
                    {
                        self.pc = address;
                    }
                    return (exit, completed);
                }
            };
            match target {
                architectura::ir::CfgTarget::Block { block, .. } => block_id = *block,
                other => {
                    return match resolve(other) {
                        Ok(Some(address)) => {
                            self.pc = address;
                            (Exit::Next { address }, completed)
                        }
                        Ok(None) => unreachable!("only block targets resolve to no address"),
                        Err(exit) => (exit, completed),
                    };
                }
            }
        }
        self.pc = function
            .block(block_id)
            .map_or(self.pc, |block| block.start_address);
        (Exit::Budget, completed)
    }

    pub(crate) fn step(&mut self, lifter: &Lifter) -> Exit {
        let pc = self.pc;
        let mut window = vec![0u8; lifter.max_instruction_bytes()];
        let fetched = self.read_memory((abi::ADDRESS_SPACE_DATA, 0), pc, &mut window);
        if fetched == 0 {
            return Exit::Unmapped { address: pc };
        }
        window.truncate(fetched);

        self.journal = Some(Vec::new());
        self.unmapped = None;
        let mut emitter = ReferenceEmitter::new(&mut *self, execution_config())
            .with_segmentation_model(lifter.segmentation_model());
        let taken = |value: &architectura::reference::ReferenceValue| {
            value.as_bitvector().map(|value| !value.is_zero())
        };
        let direct =
            lifter.execute_direct(&window, pc, &mut emitter, &taken, MAX_REPEAT_ITERATIONS);
        let direct = match direct {
            Ok(direct) => direct,
            Err(failure) => {
                drop(emitter);
                self.rollback();
                let truncated =
                    failure.decoder == Some(architectura_core::DecoderFailureKind::TruncatedInput);
                return if truncated && fetched < lifter.max_instruction_bytes() {
                    // The instruction continues into unmapped memory. Any
                    // other decode failure is about the bytes that were read:
                    // a complete invalid x86 encoding is not one (it decodes
                    // to #UD), so it never becomes a fetch fault here.
                    Exit::Unmapped {
                        address: pc.wrapping_add(fetched as u64),
                    }
                } else {
                    Exit::Boundary {
                        reason: failure.message,
                    }
                };
            }
        };
        let kind = direct.control.as_ref().ok().map(crate::view::control_kind);
        let execution = emitter.finish_vm(direct.control);
        if let Some(kind) = kind {
            self.last_control = kind;
        }
        let exit = match self.settle(execution) {
            Ok(control) => resolve_control(&control, Some(pc.wrapping_add(direct.length as u64))),
            Err(exit) => exit,
        };
        if let Exit::Next { address } = exit {
            self.pc = address;
        }
        exit
    }

    pub(crate) fn clear_effects(&mut self) {
        self.register_writes.clear();
        self.memory_writes.clear();
    }

    /// Whether this machine can run code from `lifter`.
    pub(crate) fn compatible(&self, lifter: &Lifter) -> bool {
        self.arch == Some(lifter.arch())
    }
}

/// Where a block's terminator sends control.
enum Step<'a> {
    Follow(&'a architectura::ir::CfgTarget),
    Call {
        target: &'a architectura::ir::CfgTarget,
        continuation: Option<&'a architectura::ir::CfgTarget>,
    },
    Exit(Exit),
}

fn next_target<'a>(
    terminator: &'a architectura::ir::Terminator,
    value_of: &dyn Fn(&architectura::ir::BlockValue) -> Option<BitVector>,
) -> Step<'a> {
    use architectura::ir::Terminator;
    let unknown = |what: &str| {
        Step::Exit(Exit::Boundary {
            reason: format!("{what} value is unknown"),
        })
    };
    let condition = |value: Option<&architectura::ir::BlockValue>| {
        value.and_then(value_of).map(|value| !value.is_zero())
    };
    match terminator {
        Terminator::Jump(target)
        | Terminator::Repeat {
            continuation: target,
        } => Step::Follow(target),
        Terminator::Branch {
            condition: cond,
            taken,
            fallthrough,
        } => match condition(cond.as_ref()) {
            Some(true) => Step::Follow(taken),
            Some(false) => Step::Follow(fallthrough),
            None => unknown("branch condition"),
        },
        Terminator::Switch {
            selector,
            cases,
            default,
        } => match selector.as_ref().and_then(value_of) {
            Some(selector) => Step::Follow(
                cases
                    .iter()
                    .find(|(case, _)| case.limbs() == selector.limbs())
                    .map_or(default, |(_, target)| target),
            ),
            None => unknown("switch selector"),
        },
        Terminator::Call {
            target,
            continuation,
        } => Step::Call {
            target,
            continuation: continuation.as_ref(),
        },
        Terminator::Return { target } => Step::Exit(Exit::Return {
            address: target
                .as_ref()
                .and_then(value_of)
                .map(|value| value.low_u64()),
        }),
        Terminator::ConditionalTrap {
            condition: cond,
            trap,
            fallthrough,
        } => match condition(Some(cond)) {
            Some(true) => Step::Exit(Exit::Fault {
                name: trap.kind().name.to_string(),
                error_code: None,
                value: None,
            }),
            Some(false) => Step::Follow(fallthrough),
            None => unknown("trap condition"),
        },
        Terminator::Trap { trap } => Step::Exit(Exit::Fault {
            name: trap.kind().name.to_string(),
            error_code: None,
            value: None,
        }),
        Terminator::Stop { reason } => Step::Exit(Exit::Stop {
            reason: format!("{reason:?}"),
        }),
        Terminator::Unreachable => Step::Exit(Exit::Boundary {
            reason: "reached an unreachable terminator".into(),
        }),
        #[allow(unreachable_patterns)]
        other => Step::Exit(Exit::Boundary {
            reason: format!("unsupported terminator {other:?}"),
        }),
    }
}

fn guard_holds(guard: &ControlGuard<BitVector>, taken_default: bool) -> Option<bool> {
    match guard {
        ControlGuard::Always => Some(true),
        ControlGuard::When(value) => Some(!value.is_zero()),
        ControlGuard::Unless(value) => Some(value.is_zero()),
        ControlGuard::SelectorEquals { selector, value } => Some(selector.limbs() == value.limbs()),
        ControlGuard::SelectorDefault { .. } => Some(taken_default),
        #[allow(unreachable_patterns)]
        _ => None,
    }
}

fn resolve_control(control: &architectura::reference::ConcreteControl, next: Option<u64>) -> Exit {
    let destination = |destination: &ControlDestination<ControlTarget<BitVector>>| match destination
    {
        ControlDestination::Target(ControlTarget::NextInstruction) => match next {
            Some(address) => Exit::Next { address },
            None => Exit::Boundary {
                reason: "fallthrough address is unknown".into(),
            },
        },
        ControlDestination::Target(ControlTarget::Direct(address)) => {
            Exit::Next { address: *address }
        }
        ControlDestination::Target(ControlTarget::Indirect(value)) => Exit::Next {
            address: value.low_u64(),
        },
        ControlDestination::Trap(trap) => Exit::Fault {
            name: trap.kind().name.to_string(),
            error_code: None,
            value: None,
        },
        ControlDestination::Stop(stop) => Exit::Stop {
            reason: format!("{:?}", stop.reason()),
        },
        ControlDestination::Incomplete(unresolved) => Exit::Boundary {
            reason: format!("unresolved control: {:?}", unresolved.reason()),
        },
        #[allow(unreachable_patterns)]
        _ => Exit::Boundary {
            reason: "unknown control destination".into(),
        },
    };
    match control.inner() {
        ControlTransferInner::Edges(edges) => {
            let successors = edges.successors();
            let any_case = successors.iter().any(|s| {
                matches!(s.guard(), ControlGuard::SelectorEquals { .. })
                    && guard_holds(s.guard(), false) == Some(true)
            });
            for successor in successors {
                match guard_holds(successor.guard(), !any_case) {
                    Some(true) => return destination(successor.destination()),
                    Some(false) => {}
                    None => {
                        return Exit::Boundary {
                            reason: "unknown control guard".into(),
                        }
                    }
                }
            }
            Exit::Boundary {
                reason: "no successor guard holds".into(),
            }
        }
        ControlTransferInner::Call(call) => destination(call.target().destination()),
        // A completed (or never entered) repeat continues at its exit.
        ControlTransferInner::Repeat(repeat) => destination(repeat.exit().destination()),
        other => Exit::Boundary {
            reason: format!("unsupported control {other:?}"),
        },
    }
}

// ─── the reference environment ───────────────────────────────────────────

impl RegisterEnvironment for Machine {
    fn read_register(&mut self, register: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        let limbs = Machine::read_register(self, register)
            .map_err(|detail| EnvironmentError::unsupported("register read", detail))?;
        bitvector(&limbs, register.bits, "register read")
    }

    fn write_register(
        &mut self,
        register: RegisterDesc,
        value: &BitVector,
        policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        let previous = Machine::write_register(self, register, value.limbs(), policy)
            .map_err(|detail| EnvironmentError::unsupported("register write", detail))?;
        previous
            .map(|limbs| bitvector(&limbs, register.bits, "register write"))
            .transpose()
    }
}

impl MemoryEnvironment for Machine {
    fn memory_endian(&self, request: &MemoryAccessRequest) -> MemoryEndian {
        architectura::reference::aarch64_memory::guest_data_endian(
            request,
            self.arm64_services.ordered_simd_memory(),
        )
    }

    fn preflight_guest_atomicity(
        &self,
        policy: architectura_core::GuestAtomicityPolicy,
    ) -> Result<(), EnvironmentError> {
        if architectura::arm64::pair_memory::PairMemoryPolicy::recognizes(policy) {
            Ok(())
        } else {
            Err(EnvironmentError::unsupported(
                "guest atomicity policy",
                "the flat machine resolves A64 register pairs and ordered transfers",
            ))
        }
    }

    fn load_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        let Some(plan) = self.arm64_asimd_plan(address, request, MemoryAccessKind::Load)? else {
            return self.load_memory_at(address, request, None);
        };
        let address_mask = self.arm64_services.ordered_simd_memory().address_mask;
        if !plan.is_split() {
            let backing = plan.units().next().unwrap().logical_address & address_mask;
            return self.load_memory_at(address, request, Some(backing));
        }
        let mut byte_request = request.clone();
        byte_request.data_width_bits = 8;
        let byte_count = usize::from(request.data_width_bits / 8);
        let mut value = 0u64;
        for byte in plan.units() {
            let backing = byte.logical_address & address_mask;
            let loaded = self.load_memory_at(address, &byte_request, Some(backing))?;
            let index = Self::byte_order(request, byte_count, usize::from(byte.offset_bytes))?;
            value |= loaded.low_u64() << (index * 8);
        }
        bitvector(&[value], request.data_width_bits, "AdvSIMD structured load")
    }

    fn memory_store_progress_bound(
        &self,
        address: &BitVector,
        _value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<u16>, EnvironmentError> {
        Ok(self
            .arm64_asimd_plan(address, request, MemoryAccessKind::Store)?
            .filter(|plan| plan.is_split())
            .map(AsimdStructuredAccessPlan::unit_count))
    }

    fn store_memory_progress(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<MemoryStoreProgress, EnvironmentError> {
        let plan = self
            .arm64_asimd_plan(address, request, MemoryAccessKind::Store)?
            .filter(|plan| plan.is_split())
            .ok_or_else(|| {
                EnvironmentError::unsupported("store progress", "missing byte access plan")
            })?;
        if value.bits() != request.data_width_bits {
            return Err(EnvironmentError::failure(
                "memory write",
                "value width differs from the request",
            ));
        }
        let address_mask = self.arm64_services.ordered_simd_memory().address_mask;
        let mut byte_request = request.clone();
        byte_request.data_width_bits = 8;
        self.access_bytes(&byte_request, address, Some(0))?;
        let byte_count = usize::from(request.data_width_bits / 8);
        let mut writes = Vec::with_capacity(byte_count);
        for byte in plan.units() {
            let backing_address = byte.logical_address & address_mask;
            let index = Self::byte_order(request, byte_count, usize::from(byte.offset_bytes))?;
            let value = bitvector(
                &[(value.low_u64() >> (index * 8)) & 255],
                8,
                "AdvSIMD byte store",
            )?;
            let previous =
                self.store_memory_at(address, &value, &byte_request, Some(backing_address))?;
            writes.push(MemoryWriteFragment {
                offset_bytes: byte.offset_bytes,
                width_bits: 8,
                previous,
                aarch64_asimd_access: Some(Aarch64AsimdByteAccess {
                    offset_bytes: byte.offset_bytes,
                    effective_address: byte.logical_address,
                    backing_address,
                }),
            });
        }
        Ok(MemoryStoreProgress {
            writes,
            fault: None,
        })
    }

    fn store_memory(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        let backing = self.arm64_asimd_store_backing(address, request)?;
        self.store_memory_at(address, value, request, backing)
    }

    /// Every addressable byte of the machine image is writable (a store maps
    /// it), so a probe the request admits is permitted and changes nothing.
    fn probe_store_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<(), EnvironmentError> {
        let address_mask = self.arm64_services.ordered_simd_memory().address_mask;
        let backing = self
            .arm64_asimd_plan(address, request, MemoryAccessKind::Store)?
            .map(|plan| plan.units().next().unwrap().logical_address & address_mask);
        self.access_bytes(request, address, backing).map(|_| ())
    }
}

impl ChoiceEnvironment for Machine {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        // Without a handler, or when it declines, an architecturally
        // unspecified value resolves to the least value its domain permits
        // (the stock environment's deterministic policy).
        let Some(handler) = self.choice else {
            return ConcreteEnvironment::new().choose(spec, context);
        };
        let bits = spec.request.bits;
        let limbs = limbs_for(bits);
        let pad = |values: &[u64]| {
            let mut padded = values.to_vec();
            padded.resize(limbs, 0);
            padded
        };
        let mut owned: Vec<Vec<u64>> = Vec::new();
        let mut request = abi::ChoiceRequest {
            kind: match spec.request.kind {
                architectura_core::ChoiceKind::Unspecified => abi::CHOICE_KIND_UNSPECIFIED,
                architectura_core::ChoiceKind::ConstrainedUnpredictable => {
                    abi::CHOICE_KIND_CONSTRAINED_UNPREDICTABLE
                }
                architectura_core::ChoiceKind::ImplementationDefined => {
                    abi::CHOICE_KIND_IMPLEMENTATION_DEFINED
                }
                architectura_core::ChoiceKind::Environment => abi::CHOICE_KIND_ENVIRONMENT,
                architectura_core::ChoiceKind::Entropy => abi::CHOICE_KIND_ENTROPY,
                architectura_core::ChoiceKind::Uninitialized => abi::CHOICE_KIND_UNINITIALIZED,
                #[allow(unreachable_patterns)]
                _ => abi::CHOICE_KIND_OTHER,
            },
            domain: abi::CHOICE_DOMAIN_OTHER,
            bits,
            reserved: [0; 3],
            known_zero: ptr::null(),
            known_one: ptr::null(),
            min: ptr::null(),
            max: ptr::null(),
            values: ptr::null(),
            value_count: 0,
            limb_count: limbs as u32,
            detail: ptr::null(),
        };
        let mut value_ptrs: Vec<*const u64> = Vec::new();
        match spec.request.domain {
            ChoiceDomainRef::Any => request.domain = abi::CHOICE_DOMAIN_ANY,
            ChoiceDomainRef::Masked {
                known_zero,
                known_one,
            } => {
                request.domain = abi::CHOICE_DOMAIN_MASKED;
                owned.push(pad(known_zero));
                owned.push(pad(known_one));
            }
            ChoiceDomainRef::UnsignedRange { min, max } => {
                request.domain = abi::CHOICE_DOMAIN_RANGE;
                owned.push(pad(min));
                owned.push(pad(max));
            }
            ChoiceDomainRef::Finite(values) => {
                request.domain = abi::CHOICE_DOMAIN_FINITE;
                owned.extend(values.iter().map(|value| pad(value.limbs)));
            }
            #[allow(unreachable_patterns)]
            _ => {}
        }
        match request.domain {
            abi::CHOICE_DOMAIN_MASKED => {
                request.known_zero = owned[0].as_ptr();
                request.known_one = owned[1].as_ptr();
            }
            abi::CHOICE_DOMAIN_RANGE => {
                request.min = owned[0].as_ptr();
                request.max = owned[1].as_ptr();
            }
            abi::CHOICE_DOMAIN_FINITE => {
                value_ptrs = owned.iter().map(|value| value.as_ptr()).collect();
                request.values = value_ptrs.as_ptr();
                request.value_count = value_ptrs.len() as u32;
            }
            _ => {}
        }
        let detail = std::ffi::CString::new(format!("{spec:?}").replace('\0', "?"))
            .expect("NULs were replaced");
        request.detail = detail.as_ptr();
        let mut chosen = vec![0u64; limbs];
        // SAFETY: the handler's installer promised it is callable with its
        // context; `request` and its buffers outlive the call.
        let answered =
            unsafe { (handler.function)(handler.context, &request, chosen.as_mut_ptr()) } != 0;
        drop(value_ptrs);
        if !answered {
            return ConcreteEnvironment::new().choose(spec, context);
        }
        mask_top(&mut chosen, bits);
        let candidate = architectura_core::ChoiceBits::new(bits, &chosen)
            .map_err(|error| EnvironmentError::failure("choice", format!("{error:?}")))?;
        match spec.accepts(&candidate) {
            Ok(true) => bitvector(&chosen, bits, "choice"),
            _ => Err(EnvironmentError::failure(
                "choice",
                "the choice handler returned a value outside the permitted domain",
            )),
        }
    }
}

struct AmxMemory<'a>(&'a mut Machine);
impl architectura::arm64::apple::amx::Memory for AmxMemory<'_> {
    type Error = EnvironmentError;
    fn read(&mut self, address: u64) -> Result<[u8; 64], Self::Error> {
        let address = BitVector::from_u64(address, 64).expect("64-bit address");
        let value = MemoryEnvironment::load_memory(
            self.0,
            &address,
            &MemoryAccessRequest::new(AddrSpace::Data, 64, 512, 8, MemoryEndian::Little),
        )?;
        let mut bytes = [0; 64];
        for (n, limb) in value.limbs().iter().enumerate() {
            bytes[n * 8..n * 8 + 8].copy_from_slice(&limb.to_le_bytes());
        }
        Ok(bytes)
    }
    fn write(&mut self, address: u64, value: &[u8; 64]) -> Result<(), Self::Error> {
        let address = BitVector::from_u64(address, 64).expect("64-bit address");
        let limbs = value
            .as_chunks::<8>()
            .0
            .iter()
            .map(|bytes| u64::from_le_bytes(*bytes))
            .collect::<Vec<_>>();
        let value = BitVector::from_limbs(512, &limbs).expect("512-bit AMX row");
        MemoryEnvironment::store_memory(
            self.0,
            &address,
            &value,
            &MemoryAccessRequest::new(AddrSpace::Data, 64, 512, 8, MemoryEndian::Little),
        )?;
        Ok(())
    }
}
impl Machine {
    fn named_guest_service(&self, i: OpaqueInvocation<'_>) -> Option<(GuestServiceHandler, usize)> {
        self.named_guest_services
            .get(&(
                i.descriptor.identity.name.clone(),
                i.descriptor.identity.revision,
            ))
            .copied()
    }

    fn selected_guest_service(
        &self,
        i: OpaqueInvocation<'_>,
    ) -> Option<(GuestServiceHandler, usize)> {
        self.named_guest_service(i)
            .or_else(|| {
                if architectura::reference::aarch64_guest::has_legacy_extension_invocation(i) {
                    self.named_guest_services
                        .get(&(i.descriptor.identity.name.clone(), 0))
                        .copied()
                } else {
                    None
                }
            })
            .or_else(|| {
                self.guest_service
                    .map(|handler| (handler, self.guest_service_bound))
            })
    }
    fn invoke_guest_service(
        &mut self,
        i: OpaqueInvocation<'_>,
    ) -> Result<architectura::reference::OpaqueResult, EnvironmentError> {
        architectura::reference::aarch64_guest::apple_system::Invocation::decode(i)?;
        let (handler, bound) = self
            .selected_guest_service(i)
            .expect("installed guest service");
        let d = i.descriptor;
        let name = std::ffi::CString::new(d.identity.name.as_str())
            .map_err(|_| EnvironmentError::failure("guest service", "identity contains NUL"))?;
        let detail = std::ffi::CString::new(format!("{d:?}").replace('\0', "?")).unwrap();
        let input_bits = i.arguments.iter().map(BitVector::bits).collect::<Vec<_>>();
        let inputs = i
            .arguments
            .iter()
            .map(|v| v.limbs().as_ptr())
            .collect::<Vec<_>>();
        let output_bits = d.outputs.iter().map(|v| v.bits).collect::<Vec<_>>();
        let mut output_limbs = output_bits
            .iter()
            .map(|&bits| vec![0; limbs_for(bits)])
            .collect::<Vec<_>>();
        let output_ptrs = output_limbs
            .iter_mut()
            .map(|v| v.as_mut_ptr())
            .collect::<Vec<_>>();
        let call = abi::GuestServiceCall {
            struct_size: std::mem::size_of::<abi::GuestServiceCall>() as u32,
            revision: d.identity.revision,
            execution: i.execution.0,
            reserved: 0,
            opaque: abi::OpaqueCall {
                name: name.as_ptr(),
                detail: detail.as_ptr(),
                argument_count: inputs.len() as u32,
                output_count: output_bits.len() as u32,
                argument_bits: input_bits.as_ptr(),
                arguments: inputs.as_ptr(),
                output_bits: output_bits.as_ptr(),
            },
        };
        let mut report_v2 = abi::GuestServiceReportV2 {
            struct_size: std::mem::size_of::<abi::GuestServiceReportV2>() as u32,
            reserved: 0,
            effects: abi::GuestServiceReport {
                struct_size: std::mem::size_of::<abi::GuestServiceReport>() as u32,
                fault: 0,
                register_writes: ptr::null(),
                register_count: 0,
                memory_count: 0,
                memory_writes: ptr::null(),
                fault_class: 0,
                reserved: 0,
            },
            fault_bits: 0,
            reserved2: 0,
            fault_limb_count: 0,
            fault_value: ptr::null(),
        };
        // SAFETY: the installer promises the callback and report buffers obey
        // their C contracts. No machine reference is passed to the callback.
        let accepted = unsafe {
            match handler {
                GuestServiceHandler::V1(handler) => (handler.function)(
                    handler.context,
                    &call,
                    output_ptrs.as_ptr(),
                    &mut report_v2.effects,
                ),
                GuestServiceHandler::V2(handler) => {
                    (handler.function)(handler.context, &call, output_ptrs.as_ptr(), &mut report_v2)
                }
            }
        };
        if accepted == 0 {
            return Err(EnvironmentError::unsupported(
                "guest service",
                format!("{} was declined", d.identity.name),
            ));
        }
        let fail = |detail: &str| EnvironmentError::failure("guest service report", detail);
        if report_v2.struct_size != std::mem::size_of::<abi::GuestServiceReportV2>() as u32
            || report_v2.reserved != 0
            || report_v2.reserved2 != 0
        {
            return Err(fail("invalid v2 report size or reserved fields"));
        }
        let report = report_v2.effects;
        if report.struct_size != std::mem::size_of::<abi::GuestServiceReport>() as u32
            || report.reserved != 0
            || report.register_count as usize + report.memory_count as usize > bound
        {
            return Err(fail("invalid size, reserved fields or mutation bound"));
        }
        let value = if report_v2.fault_bits == 0 {
            if report_v2.fault_limb_count != 0 || !report_v2.fault_value.is_null() {
                return Err(fail("fault limbs without a value width"));
            }
            None
        } else {
            let bits = report_v2.fault_bits;
            if report.fault == 0
                || !(1..=architectura::reference::MAX_VALUE_BITS).contains(&bits)
                || report_v2.fault_limb_count as usize != limbs_for(bits)
                || report_v2.fault_value.is_null()
            {
                return Err(fail("invalid fault value width, limbs or fault kind"));
            }
            // SAFETY: callback buffer validity is part of the installation
            // contract; width and exact count are bounded before reading.
            let limbs =
                unsafe { std::slice::from_raw_parts(report_v2.fault_value, limbs_for(bits)) };
            Some(bitvector(limbs, bits, "guest exception value")?)
        };
        let fault = if report.fault == 0 {
            if report.fault_class != 0 {
                return Err(fail("fault class without a fault"));
            }
            None
        } else {
            if matches!(d.faults, architectura_core::OpaqueFaultBehavior::None) {
                return Err(fail("descriptor does not admit faults"));
            }
            let (name, trigger) = match report.fault {
                1 => (
                    "guest.undefined",
                    architectura_core::FaultTrigger::Undefined,
                ),
                2 => ("guest.access", architectura_core::FaultTrigger::Privileged),
                3 => (
                    "guest.alignment",
                    architectura_core::FaultTrigger::Alignment,
                ),
                4 => ("guest.memory", architectura_core::FaultTrigger::Page),
                5 => (
                    "guest.floating_point",
                    architectura_core::FaultTrigger::FloatingPoint,
                ),
                6 => ("guest.software", architectura_core::FaultTrigger::Software),
                abi::GUEST_FAULT_LUA_ERROR | abi::GUEST_FAULT_LUA_GC_ERROR
                    if matches!(handler, GuestServiceHandler::V2(_))
                        && report.fault_class == 1
                        && value.as_ref().is_some_and(|v| v.bits() == 128) =>
                {
                    (
                        if report.fault == abi::GUEST_FAULT_LUA_ERROR {
                            "LUA_ERROR"
                        } else {
                            "LUA_GC_ERROR"
                        },
                        architectura_core::FaultTrigger::Software,
                    )
                }
                _ => return Err(fail("unknown fault kind")),
            };
            let class = match report.fault_class {
                0 => architectura_core::FaultClass::Fault,
                1 => architectura_core::FaultClass::Trap,
                2 => architectura_core::FaultClass::Abort,
                _ => return Err(fail("unknown fault class")),
            };
            let kind = architectura_core::FaultKind::new(name, trigger, class);
            Some(match value {
                Some(value) => EnvironmentError::architectural_fault_with_value(kind, value),
                None => EnvironmentError::architectural_fault(kind),
            })
        };
        if report.register_count != 0 && report.register_writes.is_null()
            || report.memory_count != 0 && report.memory_writes.is_null()
        {
            return Err(fail("null mutation records"));
        }
        let register_records = if report.register_count == 0 {
            &[][..]
        } else {
            // SAFETY: promised callback buffer validity, count checked above.
            unsafe {
                std::slice::from_raw_parts(report.register_writes, report.register_count as usize)
            }
        };
        let memory_records = if report.memory_count == 0 {
            &[][..]
        } else {
            // SAFETY: as above.
            unsafe {
                std::slice::from_raw_parts(report.memory_writes, report.memory_count as usize)
            }
        };
        let mut registers = Vec::new();
        for r in register_records {
            let role = match r.reg.role {
                abi::REGISTER_ROLE_PHYSICAL => RegisterRole::Physical,
                abi::REGISTER_ROLE_FLAG => RegisterRole::Flag,
                abi::REGISTER_ROLE_SYSTEM => RegisterRole::System,
                abi::REGISTER_ROLE_PROGRAM_COUNTER => RegisterRole::ProgramCounter,
                _ => return Err(fail("unknown register role")),
            };
            let reg = RegisterDesc::new(
                RegisterId {
                    cid: r.reg.cid,
                    arch: r.reg.bank,
                    offset: r.reg.offset,
                    role,
                },
                r.reg.bits,
            );
            if reg.bits == 0
                || reg.bits > architectura::reference::MAX_VALUE_BITS
                || r.limb_count as usize != limbs_for(reg.bits)
                || r.value.is_null()
                || r.reserved != 0
                || r.reg.reserved != [0; 6]
            {
                return Err(fail("invalid register mutation"));
            }
            let admitted = d.registers.iter().any(|e| {
                use architectura_core::{OpaqueRegisterEffectKind as K, OpaqueRegisterTarget as T};
                !matches!(e.effect, K::Read | K::Preserved)
                    && match e.target {
                        T::AllArchitecturalState => true,
                        T::AllFlags => role == RegisterRole::Flag,
                        T::AllRegisters => role != RegisterRole::Flag,
                        T::Storage(id) => id == reg.id,
                        T::Slice(r) | T::Flag(r) => r == reg,
                        _ => false,
                    }
            });
            if !admitted {
                return Err(fail("register mutation outside the descriptor"));
            }
            let view = self.view(reg, RegisterWritePolicy::Default);
            if u32::from(view.offset) + u32::from(view.bits) > u32::from(view.parent.bits) {
                return Err(fail("register slice exceeds its parent"));
            }
            // SAFETY: readable limbs promised by the handler.
            let value = bitvector(
                unsafe { std::slice::from_raw_parts(r.value, r.limb_count as usize) },
                reg.bits,
                "guest register result",
            )?;
            registers.push((reg, value));
        }
        let mut memory = Vec::new();
        if !memory_records.is_empty() && !d.may_write_memory() {
            return Err(fail("memory mutation outside the descriptor"));
        }
        for m in memory_records {
            if m.reserved != 0
                || m.size == 0
                || m.size > u32::from(architectura::reference::MAX_VALUE_BITS / 8)
                || m.bytes.is_null()
            {
                return Err(fail("invalid memory mutation"));
            }
            let space = match m.space {
                abi::ADDRESS_SPACE_DATA => AddrSpace::Data,
                abi::ADDRESS_SPACE_CODE => AddrSpace::Code,
                abi::ADDRESS_SPACE_IO => AddrSpace::Io,
                abi::ADDRESS_SPACE_VENDOR => AddrSpace::Vendor(m.vendor_space),
                _ => return Err(fail("unknown address space")),
            };
            if m.space != abi::ADDRESS_SPACE_VENDOR && m.vendor_space != 0 {
                return Err(fail("vendor id on a standard address space"));
            }
            // SAFETY: readable bytes promised by the handler.
            let bytes = unsafe { std::slice::from_raw_parts(m.bytes, m.size as usize) };
            let mut limbs = vec![0; m.size.div_ceil(8) as usize];
            for (n, &byte) in bytes.iter().enumerate() {
                limbs[n / 8] |= u64::from(byte) << (n % 8 * 8);
            }
            let value = bitvector(&limbs, m.size as u16 * 8, "guest memory result")?;
            memory.push((
                m.address,
                value,
                MemoryAccessRequest::new(space, 64, m.size as u16 * 8, 8, MemoryEndian::Little),
            ));
        }
        let outputs = if fault.is_some() {
            vec![]
        } else {
            output_limbs
                .iter()
                .zip(&output_bits)
                .map(|(limbs, &bits)| bitvector(limbs, bits, "guest output"))
                .collect::<Result<Vec<_>, _>>()?
        };
        // All callback records are copied and validated before any mutation.
        let mut effects = StateDelta::default();
        for (reg, value) in registers {
            let previous = Machine::read_register(self, reg)
                .ok()
                .map(|v| bitvector(&v, reg.bits, "previous guest register"))
                .transpose()?;
            Machine::write_register(self, reg, value.limbs(), RegisterWritePolicy::Default)
                .map_err(|e| EnvironmentError::failure("guest register commit", e))?;
            effects
                .registers
                .push(architectura::reference::RegisterDelta {
                    register: reg,
                    previous,
                    value,
                    policy: RegisterWritePolicy::Default,
                });
        }
        for (address, value, request) in memory {
            let address = BitVector::from_u64(address, 64).unwrap();
            let previous = MemoryEnvironment::store_memory(self, &address, &value, &request)?;
            effects.memory.push(architectura::reference::MemoryDelta {
                address,
                request,
                previous,
                value,
                aarch64_asimd_access: None,
            });
        }
        Ok(architectura::reference::OpaqueResult {
            outputs,
            effects: Some(effects),
            fault,
        })
    }
}
impl OpaqueEnvironment for Machine {
    fn opaque_memory_trace_bound(&self, invocation: OpaqueInvocation<'_>) -> Option<usize> {
        self.arm64_bindings.as_ref()?;
        if self.opaque.is_some() || self.selected_guest_service(invocation).is_some() {
            return None;
        }
        self.arm64_services.memory_trace_bound(invocation)
    }

    fn invoke_opaque_observed(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<ObservedOpaqueResult, EnvironmentError> {
        if self.opaque_memory_trace_bound(invocation).is_some()
            && let Some(bindings) = self.arm64_bindings.clone()
        {
            let mut services = std::mem::take(&mut self.arm64_services);
            let result = services.invoke_observed(self, &bindings, invocation);
            self.arm64_services = services;
            if let Some(report) = result? {
                return Ok(report);
            }
        }
        self.invoke_opaque_with_effects(invocation).map(Into::into)
    }

    fn opaque_effect_bound(
        &self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Option<usize>, EnvironmentError> {
        if let Some((_, bound)) = self.selected_guest_service(invocation) {
            return Ok(Some(bound));
        }
        if architectura::reference::aarch64_memory::is_address(invocation)
            || invocation.descriptor.identity.name
                == architectura::reference::aarch64_memory::STRUCTURED_SIMD_ACCESS
        {
            return Ok(Some(0));
        }
        if self.opaque.is_none()
            && self.arm64_bindings.is_some()
            && let Some(bound) = self.arm64_services.effect_bound(invocation)
        {
            return Ok(Some(bound));
        }
        if self.opaque.is_none()
            && let Some(bound) = self.arm64_services.limited_order_effect_bound(invocation)
        {
            return Ok(Some(bound));
        }
        if self.opaque.is_none()
            && let Some(bound) = architectura::reference::aarch64_memory::effect_bound(invocation)
        {
            return Ok(Some(bound));
        }
        Ok(
            if self.opaque.is_none()
                && self.apple_amx.is_some()
                && invocation
                    .descriptor
                    .identity
                    .name
                    .starts_with("aarch64.apple.")
                && !architectura::arm64::apple::system::is_binding(
                    &invocation.descriptor.identity.name,
                )
            {
                Some(337)
            } else if self.opaque.is_none()
                && self.arm64_bindings.is_some()
                && invocation.descriptor.identity.name.starts_with("aarch64.")
                && invocation.descriptor.identity.name.ends_with(".effects")
            {
                Some(1)
            } else {
                None
            },
        )
    }
    fn invoke_opaque_with_effects(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<architectura::reference::OpaqueResult, EnvironmentError> {
        use architectura::reference::aarch64_guest::{
            has_legacy_extension_invocation, invoke_legacy_extension,
        };
        let legacy_invocation = has_legacy_extension_invocation(invocation)
            && self.named_guest_service(invocation).is_none();
        if self.selected_guest_service(invocation).is_some() {
            if legacy_invocation {
                return invoke_legacy_extension(self, invocation, |machine, legacy| {
                    machine.invoke_guest_service(legacy)
                });
            }
            return self.invoke_guest_service(invocation);
        }
        if legacy_invocation && self.opaque.is_some() {
            return invoke_legacy_extension(self, invocation, |machine, legacy| {
                machine
                    .invoke_opaque(legacy)
                    .map(|outputs| architectura::reference::OpaqueResult {
                        outputs,
                        effects: None,
                        fault: None,
                    })
            });
        }
        let built_in = self.opaque.is_none()
            || architectura::reference::aarch64_memory::is_address(invocation)
            || invocation.descriptor.identity.name
                == architectura::reference::aarch64_memory::STRUCTURED_SIMD_ACCESS;
        if built_in && let Some(bindings) = self.arm64_bindings.clone() {
            let mut services = std::mem::take(&mut self.arm64_services);
            let result = services.invoke(self, &bindings, invocation);
            self.arm64_services = services;
            if let Some(report) = result? {
                return Ok(report);
            }
        }
        if built_in {
            if self.arm64_bindings.is_none()
                && let Some(report) = self.arm64_services.invoke_limited_order(invocation)?
            {
                return Ok(report);
            }
            let memory = self.arm64_services.ordered_simd_memory();
            if let Some(report) =
                architectura::reference::aarch64_memory::invoke(self, invocation, memory, None)?
            {
                return Ok(report);
            }
        }
        if self.opaque_effect_bound(invocation)?.is_none() {
            return self.invoke_opaque(invocation).map(|outputs| {
                architectura::reference::OpaqueResult {
                    outputs,
                    effects: None,
                    fault: None,
                }
            });
        }
        let start = self.journal.as_ref().map_or(0, Vec::len);
        let owned_journal = self.journal.is_none();
        if owned_journal {
            self.journal = Some(Vec::new());
        }
        let result = self.invoke_opaque(invocation);
        let entries = self.journal.as_ref().expect("guest mutation journal")[start..].to_vec();
        let mut effects = architectura::reference::StateDelta::default();
        for (index, entry) in entries.iter().enumerate() {
            match entry {
                Undo::Register(parent, old) => {
                    let next = entries[index + 1..]
                        .iter()
                        .find_map(|entry| match entry {
                            Undo::Register(key, previous) if key == parent => {
                                Some(previous.as_ref())
                            }
                            _ => None,
                        })
                        .unwrap_or_else(|| self.registers.get(parent));
                    if let Some(next) = next {
                        if next.known.iter().any(|&limb| limb != u64::MAX) && parent.bits % 64 == 0
                        {
                            return Err(EnvironmentError::failure(
                                "opaque mutation report",
                                "partly unknown register parent",
                            ));
                        }
                        effects
                            .registers
                            .push(architectura::reference::RegisterDelta {
                                register: RegisterDesc::new(parent.id, parent.bits),
                                previous: old
                                    .as_ref()
                                    .map(|old| {
                                        bitvector(
                                            &old.value,
                                            parent.bits,
                                            "previous guest register",
                                        )
                                    })
                                    .transpose()?,
                                value: bitvector(&next.value, parent.bits, "guest register")?,
                                policy: RegisterWritePolicy::Default,
                            });
                    }
                }
                Undo::Memory(key, old) => {
                    let next = entries[index + 1..]
                        .iter()
                        .find_map(|entry| match entry {
                            Undo::Memory(other, previous) if other == key => Some(*previous),
                            _ => None,
                        })
                        .unwrap_or_else(|| self.memory.get(key).copied());
                    if let Some(next) = next {
                        effects.memory.push(architectura::reference::MemoryDelta {
                            address: BitVector::from_u64(key.2, 64).expect("64-bit address"),
                            aarch64_asimd_access: None,
                            request: MemoryAccessRequest::new(
                                match key.0 {
                                    abi::ADDRESS_SPACE_CODE => AddrSpace::Code,
                                    abi::ADDRESS_SPACE_IO => AddrSpace::Io,
                                    abi::ADDRESS_SPACE_VENDOR => AddrSpace::Vendor(key.1),
                                    _ => AddrSpace::Data,
                                },
                                64,
                                8,
                                8,
                                MemoryEndian::Little,
                            ),
                            previous: old
                                .map(|old| BitVector::from_u64(u64::from(old), 8).unwrap()),
                            value: BitVector::from_u64(u64::from(next), 8).unwrap(),
                        });
                    }
                }
            }
        }
        if owned_journal {
            self.journal = None;
        }
        match result {
            Ok(outputs) => Ok(architectura::reference::OpaqueResult {
                outputs,
                effects: Some(effects),
                fault: None,
            }),
            Err(
                error @ (EnvironmentError::ArchitecturalFault { .. }
                | EnvironmentError::ArchitecturalValueFault { .. }
                | EnvironmentError::ArchitecturalMemoryFault { .. }),
            ) => Ok(architectura::reference::OpaqueResult {
                outputs: Vec::new(),
                effects: Some(effects),
                fault: Some(error),
            }),
            Err(error) => Err(error),
        }
    }
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        let descriptor = invocation.descriptor;
        let name = descriptor.identity.name.as_str();
        let Some(handler) = self.opaque else {
            if name.ends_with(".effects")
                && let Some(mut bindings) = self.arm64_bindings.clone()
            {
                if let Ok(sm) =
                    Machine::read_register(self, architectura::arm64::regmap::REG_STREAMING)
                {
                    bindings.scalable.streaming = sm[0] != 0;
                }
                bindings.check_simd_access().map_err(|error| {
                    if let Some(kind) = bindings.fault(&error) {
                        EnvironmentError::architectural_fault(kind)
                    } else {
                        EnvironmentError::unsupported("AArch64 FP access", error.to_string())
                    }
                })?;
                let fpcr = Machine::read_register(self, architectura::arm64::regmap::REG_FPCR)
                    .ok()
                    .map_or(bindings.fpcr, |v| v[0] as u32);
                if let Some(effect) = architectura::reference::aarch64::fp_effects(
                    invocation,
                    bindings.effective_fpcr(fpcr),
                    bindings.fp_traps_suppressed(bindings.scalable.streaming) == Some(true),
                    &self.arm64_fp_trace,
                )? {
                    self.arm64_fp_trace.clear();
                    if let Some(fault) = effect.trap_fault() {
                        return Err(fault);
                    }
                    if effect.commit_status && effect.mask != 0 {
                        let old =
                            Machine::read_register(self, architectura::arm64::regmap::REG_FPSR)
                                .map_err(|error| {
                                    EnvironmentError::unsupported("AArch64 FPSR", error)
                                })?;
                        Machine::write_register(
                            self,
                            architectura::arm64::regmap::REG_FPSR,
                            &[old[0] | u64::from(effect.mask)],
                            RegisterWritePolicy::Default,
                        )
                        .map_err(|error| EnvironmentError::failure("AArch64 FPSR", error))?;
                    }
                    return Ok(if descriptor.outputs.is_empty() {
                        Vec::new()
                    } else {
                        vec![BitVector::from_u64(effect.mask.into(), 32).unwrap()]
                    });
                }
            }
            if name.starts_with("aarch64.apple.")
                && !architectura::arm64::apple::system::is_binding(name)
                && let Some((generation, mut state)) = self.apple_amx.take()
            {
                // Named architectural storage is authoritative after API
                // writes and fragment rollback; the kernel is scratch state.
                for (base, rows) in [
                    (
                        architectura::arm64::regmap::AMX_X_BASE,
                        state.x.as_mut_slice(),
                    ),
                    (
                        architectura::arm64::regmap::AMX_Y_BASE,
                        state.y.as_mut_slice(),
                    ),
                    (
                        architectura::arm64::regmap::AMX_Z_BASE,
                        state.z.as_mut_slice(),
                    ),
                ] {
                    for (n, row) in rows.iter_mut().enumerate() {
                        if let Ok(limbs) = Machine::read_register(
                            self,
                            architectura::arm64::regmap::system(base + n as u32, 512),
                        ) {
                            for (chunk, limb) in row.as_chunks_mut::<8>().0.iter_mut().zip(limbs) {
                                chunk.copy_from_slice(&limb.to_le_bytes());
                            }
                        }
                    }
                }
                if let Ok(enabled) = Machine::read_register(
                    self,
                    architectura::arm64::regmap::system(
                        architectura::arm64::regmap::AMX_ENABLED,
                        1,
                    ),
                ) {
                    state.enabled = enabled[0] != 0;
                }
                let previous_state = state.clone();
                let result = (|| {
                    if descriptor.identity.revision != 0
                        || invocation.arguments.len() != 4
                        || !descriptor.outputs.is_empty()
                    {
                        return Err(EnvironmentError::unsupported(
                            "Apple AMX binding",
                            "invalid contract or GXF service",
                        ));
                    }
                    let word = invocation.arguments[0].low_u64() as u32;
                    let Some(architectura::arm64::apple::Operation::Amx(op)) =
                        architectura::arm64::apple::Operation::decode(word)
                    else {
                        return Err(EnvironmentError::unsupported(
                            "Apple AMX binding",
                            "not an AMX opcode",
                        ));
                    };
                    let expected = format!(
                        "aarch64.apple.{}.binding",
                        architectura::arm64::apple::Operation::Amx(op)
                            .mnemonic(word)
                            .to_ascii_lowercase()
                    );
                    if expected != name {
                        return Err(EnvironmentError::unsupported(
                            "Apple AMX binding",
                            "opcode/identity mismatch",
                        ));
                    }
                    let value = if op == 17 {
                        u64::from(word & 31)
                    } else {
                        invocation.arguments[1].low_u64()
                    };
                    state
                        .execute(generation, op, value, &mut AmxMemory(self))
                        .map_err(|error| match error {
                            architectura::arm64::apple::amx::Error::Memory(error) => error,
                            architectura::arm64::apple::amx::Error::Alignment => {
                                EnvironmentError::architectural_fault(
                                    architectura_core::FaultKind::new(
                                        "aarch64.apple.amx.alignment",
                                        architectura_core::FaultTrigger::Alignment,
                                        architectura_core::FaultClass::Fault,
                                    ),
                                )
                            }
                            _ => EnvironmentError::architectural_fault(
                                architectura::arm64::programs::AARCH64_UNDEFINED_INSTRUCTION,
                            ),
                        })?;
                    for (base, rows) in [
                        (architectura::arm64::regmap::AMX_X_BASE, state.x.as_slice()),
                        (architectura::arm64::regmap::AMX_Y_BASE, state.y.as_slice()),
                        (architectura::arm64::regmap::AMX_Z_BASE, state.z.as_slice()),
                    ] {
                        for (n, row) in rows.iter().enumerate() {
                            let reg = architectura::arm64::regmap::system(base + n as u32, 512);
                            let limbs = row
                                .as_chunks::<8>()
                                .0
                                .iter()
                                .map(|b| u64::from_le_bytes(*b))
                                .collect::<Vec<_>>();
                            if Machine::read_register(self, reg).ok().as_ref() != Some(&limbs) {
                                Machine::write_register(
                                    self,
                                    reg,
                                    &limbs,
                                    RegisterWritePolicy::Default,
                                )
                                .map_err(|error| {
                                    EnvironmentError::failure("AMX register commit", error)
                                })?;
                            }
                        }
                    }
                    Machine::write_register(
                        self,
                        architectura::arm64::regmap::system(
                            architectura::arm64::regmap::AMX_ENABLED,
                            1,
                        ),
                        &[u64::from(state.enabled)],
                        RegisterWritePolicy::Default,
                    )
                    .map_err(|error| EnvironmentError::failure("AMX enable commit", error))?;
                    Ok(())
                })();
                if result.is_err() {
                    state = previous_state;
                }
                self.apple_amx = Some((generation, state));
                return result.map(|()| Vec::new());
            }
            if let Some(mut bindings) = self.arm64_bindings.clone() {
                if let Ok(sm) = self.read_register(architectura::arm64::regmap::REG_STREAMING) {
                    bindings.scalable.streaming = sm.low_u64() != 0;
                }
                if invocation.arguments.iter().all(|a| a.bits() <= 64) {
                    let args = invocation
                        .arguments
                        .iter()
                        .map(BitVector::low_u64)
                        .collect::<Vec<_>>();
                    let result = bindings.invoke(descriptor, &args).map_err(|error| {
                        if let Some(kind) = bindings.fault(&error) {
                            EnvironmentError::architectural_fault(kind)
                        } else {
                            EnvironmentError::unsupported(
                                "AArch64 guest binding",
                                error.to_string(),
                            )
                        }
                    })?;
                    if let Some(values) = result {
                        return values
                            .into_iter()
                            .zip(&descriptor.outputs)
                            .map(|(value, out)| {
                                BitVector::from_u64(value, out.bits).map_err(|error| {
                                    EnvironmentError::failure(
                                        "AArch64 binding result",
                                        error.to_string(),
                                    )
                                })
                            })
                            .collect();
                    }
                }
            }
            return Err(EnvironmentError::unsupported(
                "opaque operation",
                format!("{name} has no concrete model (set an opaque handler)"),
            ));
        };
        let c_name = std::ffi::CString::new(name.replace('\0', "?")).expect("NULs were replaced");
        let detail = std::ffi::CString::new(format!("{descriptor:?}").replace('\0', "?"))
            .expect("NULs were replaced");
        let argument_bits: Vec<u16> = invocation.arguments.iter().map(BitVector::bits).collect();
        let arguments: Vec<*const u64> = invocation
            .arguments
            .iter()
            .map(|argument| argument.limbs().as_ptr())
            .collect();
        let output_bits: Vec<u16> = descriptor
            .outputs
            .iter()
            .map(|output| output.bits)
            .collect();
        let mut outputs: Vec<Vec<u64>> = output_bits
            .iter()
            .map(|&bits| vec![0u64; limbs_for(bits)])
            .collect();
        let output_ptrs: Vec<*mut u64> = outputs
            .iter_mut()
            .map(|output| output.as_mut_ptr())
            .collect();
        let call = abi::OpaqueCall {
            name: c_name.as_ptr(),
            detail: detail.as_ptr(),
            argument_count: arguments.len() as u32,
            output_count: output_bits.len() as u32,
            argument_bits: argument_bits.as_ptr(),
            arguments: arguments.as_ptr(),
            output_bits: output_bits.as_ptr(),
        };
        // SAFETY: the handler's installer promised it is callable with its
        // context; every pointer in `call` and `output_ptrs` outlives the call.
        let ok = unsafe { (handler.function)(handler.context, &call, output_ptrs.as_ptr()) };
        if ok == 0 {
            return Err(EnvironmentError::unsupported(
                "opaque operation",
                format!("the opaque handler declined {name}"),
            ));
        }
        outputs
            .iter_mut()
            .zip(&output_bits)
            .map(|(limbs, &bits)| {
                mask_top(limbs, bits);
                bitvector(limbs, bits, "opaque output")
            })
            .collect()
    }
}

fn round_code(round: RoundMode) -> u32 {
    match round {
        RoundMode::Dynamic => abi::ROUND_DYNAMIC,
        RoundMode::Nearest => abi::ROUND_NEAREST_EVEN,
        RoundMode::NearestAway => abi::ROUND_NEAREST_AWAY,
        RoundMode::Zero => abi::ROUND_ZERO,
        RoundMode::Up => abi::ROUND_UP,
        RoundMode::Down => abi::ROUND_DOWN,
        RoundMode::Odd => abi::ROUND_ODD,
        #[allow(unreachable_patterns)]
        _ => abi::OP_UNKNOWN,
    }
}

impl Machine {
    /// The FP control register the architecture's scalar/vector FP reads
    /// (x86 MXCSR, AArch64 FPCR; x87's 80-bit operations have none here),
    /// when it holds a value.
    fn fp_control(&self, bits: u16) -> Option<(Isa, u64)> {
        let isa = self.platform.isa()?;
        let register = match isa {
            Isa::X86 if bits != 80 => {
                architectura::x86::regmap::system(architectura::x86::regmap::MXCSR, 32)
            }
            Isa::Aarch64 => architectura::arm64::regmap::REG_FPCR,
            Isa::X86 => return None,
        };
        Machine::read_register(self, register)
            .ok()
            .map(|value| (isa, value[0]))
    }

    /// Resolve `RoundMode::Dynamic` from MXCSR.RC / FPCR.RMode.
    fn resolve_rounding(&self, round: RoundMode, bits: u16) -> u32 {
        if round != RoundMode::Dynamic {
            return round_code(round);
        }
        match self.fp_control(bits) {
            Some((Isa::X86, mxcsr)) => [
                abi::ROUND_NEAREST_EVEN,
                abi::ROUND_DOWN,
                abi::ROUND_UP,
                abi::ROUND_ZERO,
            ][((mxcsr >> 13) & 3) as usize],
            Some((Isa::Aarch64, fpcr)) => [
                abi::ROUND_NEAREST_EVEN,
                abi::ROUND_UP,
                abi::ROUND_DOWN,
                abi::ROUND_ZERO,
            ][((fpcr >> 22) & 3) as usize],
            None => abi::ROUND_DYNAMIC,
        }
    }

    /// (denormals-are-zero, flush-to-zero) from MXCSR.DAZ/FTZ or FPCR.FZ
    /// (FZ16 for half precision).
    fn flush_modes(&self, bits: u16) -> (bool, bool) {
        match self.fp_control(bits) {
            Some((Isa::X86, mxcsr)) => (mxcsr >> 6 & 1 != 0, mxcsr >> 15 & 1 != 0),
            Some((Isa::Aarch64, fpcr)) => {
                let fz = if bits == 16 {
                    fpcr >> 19 & 1
                } else {
                    fpcr >> 24 & 1
                } != 0;
                (fz, fz)
            }
            None => (false, false),
        }
    }

    fn fp_request(
        &self,
        request: &FloatingPointRequest,
    ) -> Result<abi::FpRequest, EnvironmentError> {
        let mut record = abi::FpRequest {
            kind: 0,
            op: abi::OP_NONE,
            round: abi::ROUND_DYNAMIC,
            bits: 0,
            result_bits: request.output_bits(),
            is_signed: 0,
            denormals_are_zero: 0,
            flush_to_zero: 0,
            reserved: [0; 5],
            operand_count: 0,
            reserved2: 0,
            operands: [[0; 2]; 3],
        };
        let mut operands = |values: &[&BitVector]| -> Result<(), EnvironmentError> {
            for (slot, value) in record.operands.iter_mut().zip(values) {
                let limbs = value.limbs();
                if limbs.len() > 2 {
                    return Err(EnvironmentError::unsupported(
                        "floating point",
                        "operands wider than 128 bits are not passed to handlers",
                    ));
                }
                slot[..limbs.len()].copy_from_slice(limbs);
            }
            record.operand_count = values.len() as u32;
            Ok(())
        };
        match request {
            FloatingPointRequest::Binary {
                op,
                left,
                right,
                bits,
                round,
            } => {
                operands(&[left, right])?;
                record.kind = abi::FP_BINARY;
                record.op = crate::view::fpop_code(*op);
                record.bits = *bits;
                record.round = self.resolve_rounding(*round, *bits);
            }
            FloatingPointRequest::FusedMultiplyAdd {
                left,
                right,
                addend,
                bits,
                round,
            } => {
                operands(&[left, right, addend])?;
                record.kind = abi::FP_FMA;
                record.bits = *bits;
                record.round = self.resolve_rounding(*round, *bits);
            }
            FloatingPointRequest::Unary {
                op,
                value,
                bits,
                round,
            } => {
                operands(&[value])?;
                record.kind = abi::FP_UNARY;
                record.op = match op {
                    FpUnOp::Sqrt => abi::FPUNOP_SQRT,
                    FpUnOp::Neg => abi::FPUNOP_NEG,
                    FpUnOp::Abs => abi::FPUNOP_ABS,
                    FpUnOp::Round(_) => abi::FPUNOP_ROUND,
                    FpUnOp::Sin => abi::FPUNOP_SIN,
                    FpUnOp::Cos => abi::FPUNOP_COS,
                    FpUnOp::Tan => abi::FPUNOP_TAN,
                    FpUnOp::Exp2M1 => abi::FPUNOP_EXP2M1,
                    #[allow(unreachable_patterns)]
                    _ => abi::OP_UNKNOWN,
                };
                record.bits = *bits;
                record.round = self.resolve_rounding(*round, *bits);
            }
            FloatingPointRequest::Compare {
                predicate,
                left,
                right,
                bits,
            } => {
                operands(&[left, right])?;
                record.kind = abi::FP_COMPARE;
                record.op = match predicate {
                    FpCmp::Oeq => abi::FPCMP_OEQ,
                    FpCmp::One => abi::FPCMP_ONE,
                    FpCmp::Olt => abi::FPCMP_OLT,
                    FpCmp::Ole => abi::FPCMP_OLE,
                    FpCmp::Ogt => abi::FPCMP_OGT,
                    FpCmp::Oge => abi::FPCMP_OGE,
                    FpCmp::Ord => abi::FPCMP_ORD,
                    FpCmp::Uno => abi::FPCMP_UNO,
                    FpCmp::Ueq => abi::FPCMP_UEQ,
                    FpCmp::Une => abi::FPCMP_UNE,
                    #[allow(unreachable_patterns)]
                    _ => abi::OP_UNKNOWN,
                };
                record.bits = *bits;
            }
            FloatingPointRequest::Convert {
                value,
                from_bits,
                round,
                ..
            } => {
                operands(&[value])?;
                record.kind = abi::FP_CONVERT;
                record.bits = *from_bits;
                record.round = self.resolve_rounding(*round, *from_bits);
            }
            FloatingPointRequest::ToInteger {
                value,
                signed,
                round,
                ..
            } => {
                operands(&[value])?;
                record.kind = abi::FP_TO_INTEGER;
                record.bits = value.bits();
                record.is_signed = u8::from(*signed);
                record.round = self.resolve_rounding(*round, value.bits());
            }
            FloatingPointRequest::FromInteger {
                value,
                signed,
                round,
                to_bits,
            } => {
                operands(&[value])?;
                record.kind = abi::FP_FROM_INTEGER;
                record.bits = value.bits();
                record.is_signed = u8::from(*signed);
                record.round = self.resolve_rounding(*round, *to_bits);
            }
            #[allow(unreachable_patterns)]
            other => {
                return Err(EnvironmentError::unsupported(
                    "floating point",
                    format!("{other:?} has no handler encoding"),
                ))
            }
        }
        let (daz, ftz) = self.flush_modes(record.bits.max(record.result_bits));
        record.denormals_are_zero = u8::from(daz);
        record.flush_to_zero = u8::from(ftz);
        Ok(record)
    }

    fn call_fp(
        &mut self,
        request: &FloatingPointRequest,
        need_status: bool,
    ) -> Result<(BitVector, u32), EnvironmentError> {
        let Some(handler) = self.fp else {
            if let Some(bindings) = &self.arm64_bindings {
                let fpcr = Machine::read_register(self, architectura::arm64::regmap::REG_FPCR)
                    .ok()
                    .map_or(bindings.fpcr, |value| value[0] as u32);
                let streaming =
                    Machine::read_register(self, architectura::arm64::regmap::REG_STREAMING)
                        .ok()
                        .map_or(bindings.scalable.streaming, |value| value[0] != 0);
                let result = architectura::reference::aarch64::evaluate_fp(
                    request,
                    bindings.effective_fpcr_at(fpcr, streaming),
                )?;
                self.arm64_fp_trace.push((request.clone(), result.1));
                return Ok(result);
            }
            return Err(EnvironmentError::unsupported(
                "floating point",
                format!("{request:?} has no concrete model (set a floating-point handler)"),
            ));
        };
        let record = self.fp_request(request)?;
        let mut result = [0u64; 2];
        let mut status = 0u32;
        // SAFETY: the handler's installer promised it is callable with its
        // context; `record`, `result`, and `status` outlive the call.
        let answer = unsafe {
            (handler.function)(handler.context, &record, result.as_mut_ptr(), &mut status)
        };
        let bits = record.result_bits;
        let value = |result: &mut [u64; 2]| {
            let limbs = &mut result[..limbs_for(bits).min(2)];
            mask_top(limbs, bits);
            bitvector(limbs, bits, "floating point")
        };
        match answer {
            abi::FP_VALUE_AND_STATUS => Ok((value(&mut result)?, status & abi::FP_STATUS_ALL)),
            abi::FP_VALUE if !need_status => Ok((value(&mut result)?, 0)),
            abi::FP_VALUE => Err(EnvironmentError::unsupported(
                "floating point",
                "the handler answered a value but not the IEEE status this instruction records",
            )),
            _ => Err(EnvironmentError::unsupported(
                "floating point",
                format!("the floating-point handler declined {request:?}"),
            )),
        }
    }
}

impl FloatingPointEnvironment for Machine {
    fn begin_fp_instruction(&mut self) {
        self.arm64_fp_trace.clear();
        self.arm64_services.begin_instruction();
    }
    fn evaluate_fp(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.call_fp(request, false).map(|(value, _)| value)
    }

    fn evaluate_fp_with_status(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<(BitVector, u32), EnvironmentError> {
        self.call_fp(request, true)
    }
}

#[cfg(test)]
mod guest_service_tests {
    use super::*;
    struct Context {
        calls: usize,
        invalid: bool,
        value: [u64; 1],
        bytes: [u8; 2],
        register: abi::RegisterWrite,
        memory: abi::MemoryWrite,
    }
    unsafe extern "C" fn service(
        context: *mut core::ffi::c_void,
        call: *const abi::GuestServiceCall,
        _outputs: *const *mut u64,
        report: *mut abi::GuestServiceReport,
    ) -> i32 {
        // SAFETY: owned by the enclosing test invocation.
        let context = unsafe { &mut *context.cast::<Context>() };
        let call = unsafe { &*call };
        let report = unsafe { &mut *report };
        assert_eq!(call.revision, 0);
        context.calls += 1;
        context.register.reg.cid = u32::from(context.invalid);
        context.register.value = context.value.as_ptr();
        context.memory.bytes = context.bytes.as_ptr();
        report.register_writes = &context.register;
        report.register_count = 1;
        report.memory_writes = &context.memory;
        report.memory_count = 1;
        report.fault = 6;
        report.fault_class = 1;
        1
    }
    fn context() -> Context {
        Context {
            calls: 0,
            invalid: false,
            value: [47],
            bytes: [12, 13],
            register: abi::RegisterWrite {
                reg: abi::Register {
                    cid: 0,
                    offset: 0,
                    bits: 64,
                    bank: architectura::arm64::regmap::ARCH,
                    role: abi::REGISTER_ROLE_PHYSICAL,
                    reserved: [0; 6],
                    name: ptr::null(),
                },
                value: ptr::null(),
                limb_count: 1,
                reserved: 0,
            },
            memory: abi::MemoryWrite {
                address: 0x1000,
                bytes: ptr::null(),
                size: 2,
                vendor_space: 0xa64,
                space: abi::ADDRESS_SPACE_VENDOR,
                reserved: 0,
            },
        }
    }
    fn descriptor() -> architectura_core::OpaqueIntrinsic {
        architectura_core::OpaqueIntrinsic::legacy_multi(
            "aarch64.test.guest",
            0,
            &[64],
            &[architectura::arm64::regmap::gpr(0, 64).id],
            true,
        )
    }
    #[test]
    fn guest_service_reports_completed_registers_tag_plane_and_architectural_exit() {
        let mut machine = Machine::new(abi::ARCH_AARCH64, 0).unwrap();
        let mut context = context();
        machine.guest_service = Some(GuestServiceHandler::V1(Handler {
            function: service,
            context: (&mut context as *mut Context).cast(),
        }));
        machine.guest_service_bound = 2;
        let d = descriptor();
        let i = OpaqueInvocation {
            execution: architectura_core::OpaqueExecutionId(0),
            descriptor: &d,
            arguments: &[],
        };
        let result = machine.invoke_opaque_with_effects(i).unwrap();
        assert!(
            matches!(result.fault,Some(EnvironmentError::ArchitecturalFault{kind})if kind.class==architectura_core::FaultClass::Trap)
        );
        assert!(result.outputs.is_empty());
        let effects = result.effects.unwrap();
        assert_eq!(effects.registers.len(), 1);
        assert_eq!(effects.memory.len(), 1);
        assert_eq!(
            effects.memory[0].request.address_space,
            AddrSpace::Vendor(0xa64)
        );
        assert_eq!(
            machine
                .read_register(architectura::arm64::regmap::gpr(0, 64))
                .unwrap(),
            [47]
        );
        assert_eq!(context.calls, 1);
    }
    #[test]
    fn invalid_service_report_is_rejected_before_any_mutation() {
        let mut machine = Machine::new(abi::ARCH_AARCH64, 0).unwrap();
        let mut context = context();
        context.invalid = true;
        machine
            .write_register(
                architectura::arm64::regmap::gpr(0, 64),
                &[11],
                RegisterWritePolicy::Default,
            )
            .unwrap();
        machine.guest_service = Some(GuestServiceHandler::V1(Handler {
            function: service,
            context: (&mut context as *mut Context).cast(),
        }));
        machine.guest_service_bound = 2;
        let d = descriptor();
        assert!(machine
            .invoke_opaque_with_effects(OpaqueInvocation {
                execution: architectura_core::OpaqueExecutionId(0),
                descriptor: &d,
                arguments: &[]
            })
            .is_err());
        assert_eq!(
            machine
                .read_register(architectura::arm64::regmap::gpr(0, 64))
                .unwrap(),
            [11]
        );
        assert!(machine.memory.is_empty());
    }
    #[test]
    fn service_mutation_budget_is_checked_before_the_callback() {
        let mut machine = Machine::new(abi::ARCH_AARCH64, 0).unwrap();
        let mut context = context();
        machine.guest_service = Some(GuestServiceHandler::V1(Handler {
            function: service,
            context: (&mut context as *mut Context).cast(),
        }));
        machine.guest_service_bound = 2;
        let d = descriptor();
        let config = architectura::reference::ExecutionConfig {
            max_state_deltas: 1,
            ..Default::default()
        };
        let mut session = architectura::reference::ExecutionSession::new(&mut machine, config);
        assert!(session
            .invoke_opaque(architectura_core::OpaqueExecutionId(0), &d, &[])
            .is_err());
        drop(session);
        assert_eq!(context.calls, 0);
        assert!(machine.memory.is_empty());
    }
}
