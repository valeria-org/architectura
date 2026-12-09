//! Opt-in QEMU-T8030 WKDM compatibility on admitted flat normal RAM.
//!
//! The embedding supplies a resolved, readable/writable normal-RAM extent,
//! effective EL, and target page size. This models selected little-endian
//! behavior from the QEMU fork where its scratch accesses and output bytes
//! are defined. The sparse decoder consumes a single initialized entry.
//!
//! https://github.com/TrungNguyen1909/QEMU-T8030/blob/fd4b0f790903044d90b8a35fcf03758401252063/target/arm/helper-a64.c#L1180-L1240
//! https://github.com/TrungNguyen1909/QEMU-T8030/tree/fd4b0f790903044d90b8a35fcf03758401252063/target/arm

use super::Invocation;
use crate::arm64::{
    apple::system::{Instruction, RegisterSelector, WkdmOperation},
    regmap::REG_SP,
};
use crate::reference::{
    BitVector, ConcreteEnvironment, EnvironmentError, OpaqueInvocation, OpaqueResult, RegisterDelta,
};
use architectura_core::{
    AddrSpace, OpaqueRegisterEffectKind, OpaqueRegisterTarget, RegisterDesc, RegisterWritePolicy,
};

pub(crate) fn owns(invocation: OpaqueInvocation<'_>) -> bool {
    invocation.descriptor.identity.revision == 0
        && matches!(
            invocation.descriptor.identity.name.as_str(),
            "aarch64.apple.system.wkdmc" | "aarch64.apple.system.wkdmd"
        )
}

/// A resolved contiguous byte region in the flat normal-RAM image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RamSpan {
    pub address: u64,
    pub bytes: usize,
}

/// The guest selects this profile only for an admitted, single-agent
/// AArch64 context with little-endian flat normal RAM.
#[derive(Clone, Copy, Debug)]
pub struct Policy {
    pub effective_el: u8,
    pub target_page_bits: u8,
    pub normal_ram: RamSpan,
}

impl Policy {
    /// At most one register write, one monitor invalidation and a full
    /// decompressed page in 64-byte report chunks.
    pub(crate) fn max_mutations(self) -> usize {
        (1usize << self.target_page_bits.min(MAX_PAGE_BITS)) / SLOT_BYTES + 2
    }

    pub(crate) fn invoke(
        self,
        env: &mut ConcreteEnvironment,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<OpaqueResult, EnvironmentError> {
        let descriptor = invocation.descriptor;
        let reports_state = descriptor.registers.iter().any(|effect| {
            effect.target == OpaqueRegisterTarget::AllArchitecturalState
                && effect.effect == OpaqueRegisterEffectKind::ConservativeClobber
        });
        if !reports_state || !descriptor.may_write_memory() {
            return Err(unsupported("invalid WKDM effect descriptor"));
        }
        let call = Invocation::decode(invocation)?
            .ok_or_else(|| unsupported("invalid WKDM binding identity"))?;
        let Instruction::Wkdm {
            source,
            destination,
            ..
        } = call.instruction
        else {
            return Err(unsupported("invalid WKDM opcode"));
        };
        let source = env
            .register(register(source))
            .cloned()
            .ok_or_else(|| unsupported("uninitialized source register"))?;
        let destination = env
            .register(register(destination))
            .ok_or_else(|| unsupported("uninitialized destination register"))?;
        let plan = Plan::new(
            call.instruction,
            self.effective_el,
            self.target_page_bits,
            source.low_u64(),
            destination.low_u64(),
        )
        .ok_or_else(|| unsupported("unresolved privilege or target page size"))?;
        if !self.contains(plan.source) || !self.contains(plan.destination) {
            return Err(unsupported(
                "transfer falls outside the resolved flat RAM extent",
            ));
        }

        // Snapshot the input first, including source/destination aliases.
        let source_bytes: Option<Vec<_>> = (0..plan.source.bytes)
            .map(|offset| {
                let address = value(plan.source.address + offset as u64);
                env.memory_byte(AddrSpace::Data, &address)
            })
            .collect();
        let prepared = source_bytes
            .as_ref()
            .and_then(|bytes| plan.prepare(bytes))
            .ok_or_else(|| unsupported("unsupported data stream or uninitialized source bytes"))?;

        let status = value(prepared.status);
        let mut delta =
            env.commit_arm64_flat_ram_write(plan.destination.address, &prepared.store)?;
        // Both GPR and SP status cells have the validated 64-bit width.
        env.set_register(plan.status_register, status.clone())
            .expect("width-checked WKDM status register");
        delta.registers.push(RegisterDelta {
            register: plan.status_register,
            previous: Some(source),
            value: status,
            policy: RegisterWritePolicy::Default,
        });
        Ok(OpaqueResult {
            outputs: Vec::new(),
            effects: Some(delta),
            fault: None,
        })
    }

    fn contains(self, area: RamSpan) -> bool {
        area.address
            .checked_sub(self.normal_ram.address)
            .and_then(|start| start.checked_add(area.bytes as u64))
            .is_some_and(|end| end <= self.normal_ram.bytes as u64)
            && area.address.checked_add((area.bytes - 1) as u64).is_some()
    }
}

fn unsupported(detail: &'static str) -> EnvironmentError {
    EnvironmentError::unsupported("QEMU-T8030 WKDM", detail)
}

fn value(value: u64) -> BitVector {
    BitVector::from_u64(value, 64).expect("64-bit WKDM address or status")
}

const SLOT_BYTES: usize = 64;
const HEADER_BYTES: usize = 3 * 4;
const MAX_PAGE_BITS: u8 = 14;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Plan {
    operation: WkdmOperation,
    source: RamSpan,
    destination: RamSpan,
    status_register: RegisterDesc,
}

#[derive(Debug, PartialEq, Eq)]
struct Prepared {
    status: u64,
    store: Vec<u8>,
}

const fn register(selector: RegisterSelector) -> RegisterDesc {
    match selector.x_register() {
        Some(register) => register,
        None => REG_SP,
    }
}

impl Plan {
    /// Resolve authorized, little-endian flat normal RAM addresses, before
    /// either operand register is changed. The actual RAM snapshot and write
    /// permission remain the embedding's responsibility.
    fn new(
        instruction: Instruction,
        el: u8,
        page_bits: u8,
        source_address: u64,
        destination_address: u64,
    ) -> Option<Self> {
        let Instruction::Wkdm {
            operation,
            source: status,
            ..
        } = instruction
        else {
            return None;
        };
        if !(1..=3).contains(&el) || !(10..=MAX_PAGE_BITS).contains(&page_bits) {
            return None;
        }
        let page_bytes = 1 << page_bits;
        let page = |address| RamSpan {
            address: address & !(page_bytes as u64 - 1),
            bytes: page_bytes,
        };
        let slot = |address| {
            let address = address & !(SLOT_BYTES as u64 - 1);
            let page_offset = (address & (page_bytes as u64 - 1)) as usize;
            RamSpan {
                address,
                bytes: page_bytes - page_offset,
            }
        };
        let (source, destination) = match operation {
            WkdmOperation::Compress => (page(source_address), slot(destination_address)),
            WkdmOperation::Decompress => (slot(source_address), page(destination_address)),
        };
        Some(Self {
            operation,
            source,
            destination,
            status_register: register(status),
        })
    }

    /// The caller checks both spans, takes the source snapshot, and applies
    /// the returned bytes and status only after successful preparation.
    fn prepare(self, source: &[u8]) -> Option<Prepared> {
        if source.len() != self.source.bytes {
            return None;
        }
        match self.operation {
            WkdmOperation::Compress => compress(source, self.destination.bytes),
            WkdmOperation::Decompress => decompress(source, self.destination.bytes),
        }
    }
}

// Hashes are dictionary cell indices. The fork's table expresses these
// same indices as byte offsets into its 32-bit dictionary.
const HASH_SLOTS: [u8; 256] = [
    0, 13, 2, 14, 4, 3, 7, 5, 1, 9, 12, 6, 11, 10, 8, 15, 2, 3, 7, 5, 1, 15, 4, 9, 6, 12, 11, 8,
    13, 14, 10, 3, 2, 12, 4, 13, 15, 7, 14, 8, 5, 6, 9, 10, 11, 1, 2, 10, 15, 8, 5, 11, 1, 9, 13,
    6, 4, 14, 12, 3, 7, 4, 2, 10, 9, 7, 8, 3, 1, 11, 13, 5, 6, 12, 15, 14, 10, 12, 2, 8, 7, 9, 1,
    11, 5, 14, 15, 6, 13, 4, 3, 3, 1, 12, 5, 2, 13, 4, 15, 6, 9, 11, 7, 14, 10, 8, 9, 5, 6, 15, 10,
    11, 13, 4, 8, 1, 12, 2, 7, 14, 3, 7, 8, 10, 13, 9, 4, 5, 12, 2, 1, 15, 6, 14, 11, 3, 2, 9, 6,
    7, 4, 15, 5, 14, 8, 10, 12, 3, 1, 11, 13, 11, 10, 3, 14, 2, 9, 6, 15, 7, 12, 1, 8, 5, 4, 13,
    15, 3, 6, 9, 2, 1, 4, 14, 12, 11, 10, 13, 8, 5, 7, 8, 3, 9, 7, 6, 14, 10, 4, 13, 11, 1, 5, 15,
    2, 12, 12, 13, 3, 5, 8, 11, 9, 7, 1, 10, 6, 2, 14, 15, 4, 9, 8, 2, 10, 1, 13, 6, 11, 5, 3, 7,
    12, 14, 4, 15, 1, 13, 15, 12, 5, 4, 14, 11, 6, 2, 10, 3, 8, 7, 9, 6, 8, 3, 1, 5, 4, 15, 9, 7,
    2, 13, 10, 12, 11, 14,
];

const LOW_BITS: u32 = 10;
const LOW_MASK: u32 = (1 << LOW_BITS) - 1;
const ZERO: u8 = 0;
const PARTIAL: u8 = 1;
const MISS: u8 = 2;
const EXACT: u8 = 3;
const SPARSE_MAGIC: u32 = 0x4321;
const CODEC_TEMP_WORDS: usize = 4096;
const COMPRESSION_FAILED: u64 = u64::MAX;
const DECOMPRESSION_FAILED: u64 = 0x3000;

fn dictionary_slot(word: u32) -> usize {
    usize::from(HASH_SLOTS[((word >> LOW_BITS) & 0xff) as usize])
}

fn without_store(status: u64) -> Option<Prepared> {
    Some(Prepared {
        status,
        store: Vec::new(),
    })
}

fn compress(source: &[u8], capacity: usize) -> Option<Prepared> {
    let tags_end = HEADER_BYTES + source.len() / 16;
    if capacity <= tags_end {
        return without_store(COMPRESSION_FAILED);
    }

    let mut dictionary = [1u32; 16];
    let mut store = vec![0; tags_end];
    let mut positions = Vec::new();
    let mut low_fields = Vec::new();

    for (index, bytes) in source.chunks_exact(4).enumerate() {
        let word = u32::from_le_bytes(bytes.try_into().expect("four-byte page word"));
        let slot = dictionary_slot(word);
        let entry = &mut dictionary[slot];
        let tag = if word == *entry {
            positions.push(slot as u8);
            EXACT
        } else if word == 0 {
            ZERO
        } else if (word ^ *entry) >> LOW_BITS == 0 {
            positions.push(slot as u8);
            low_fields.push(word & LOW_MASK);
            *entry = word;
            PARTIAL
        } else {
            if store.len() + 4 > capacity {
                return without_store(COMPRESSION_FAILED);
            }
            store.extend(word.to_le_bytes());
            *entry = word;
            MISS
        };
        pack_striped(&mut store[HEADER_BYTES..tags_end], index, 2, tag);
    }

    let misses = (store.len() - tags_end) / 4;
    let hits = positions.len();
    let partials = low_fields.len();
    let first_tag = store[HEADER_BYTES] & 3;
    let word_count = source.len() / 4;
    if misses + hits == 0
        || (misses == 1 && partials == 0 && hits == word_count - 1 && first_tag == MISS)
        || (partials == 1 && hits == word_count && first_tag == PARTIAL)
    {
        return without_store(0);
    }

    let sparse_size = (misses + hits) * 6 + 4;
    let ordinary_estimate = store.len() + hits / 2 + 2 * partials / 3;
    if sparse_size < ordinary_estimate {
        // The helper can reject a sparse result without reading scratch.
        // On success the fork copies uninitialized gaps into guest RAM.
        return if sparse_size > capacity {
            without_store(COMPRESSION_FAILED)
        } else {
            None
        };
    }

    let positions_start = store.len();
    let positions_end = positions_start + hits.div_ceil(8) * 4;
    let low_words = partials.div_ceil(3);
    let stream_end = positions_end + low_words * 4;
    // The pinned encoder fills scratch before the helper checks capacity.
    // Its low-bit padding can also overrun its 4096-element temporary array.
    if stream_end > source.len() || low_words * 3 > CODEC_TEMP_WORDS {
        return None;
    }
    if stream_end > capacity {
        return without_store(COMPRESSION_FAILED);
    }

    store.resize(positions_end, 0);
    for (index, position) in positions.into_iter().enumerate() {
        pack_striped(&mut store[positions_start..], index, 4, position);
    }
    for fields in low_fields.chunks(3) {
        let field_word = fields
            .iter()
            .enumerate()
            .fold(0, |packed, (index, &field)| {
                packed | (field << (index as u32 * LOW_BITS))
            });
        store.extend(field_word.to_le_bytes());
    }
    for (field, offset) in [positions_start, positions_end, stream_end]
        .into_iter()
        .enumerate()
    {
        let start = field * 4;
        store[start..start + 4].copy_from_slice(&((offset / 4) as u32).to_le_bytes());
    }
    Some(Prepared {
        status: (store.len() / SLOT_BYTES) as u64,
        store,
    })
}

fn decompress(source: &[u8], page_bytes: usize) -> Option<Prepared> {
    if word_at(source, 0)? == SPARSE_MAGIC {
        let index = usize::from(u16::from_le_bytes(source.get(8..10)?.try_into().ok()?));
        if !index.is_multiple_of(4) {
            return None;
        }
        let mut store = vec![0; page_bytes];
        // The pinned sparse decoder consumes only the first entry.
        store
            .get_mut(index..index + 4)?
            .copy_from_slice(source.get(4..8)?);
        return Some(Prepared { status: 0, store });
    }

    let tags_end = HEADER_BYTES + page_bytes / 16;
    if tags_end >= source.len() {
        return without_store(DECOMPRESSION_FAILED);
    }
    let mut offsets = [0; 3];
    for (field, offset) in offsets.iter_mut().enumerate() {
        let words = word_at(source, field)? as usize;
        if words > page_bytes / 4 {
            // The fork would form a pointer beyond its source scratch.
            return None;
        }
        *offset = words * 4;
        if *offset >= source.len() {
            return without_store(DECOMPRESSION_FAILED);
        }
    }

    let [positions_start, low_start, low_end] = offsets;
    // Reversed bounds produce an empty unpacking loop in the pinned decoder.
    let positions = source.get(positions_start..low_start).unwrap_or_default();
    let low_fields = source.get(low_start..low_end).unwrap_or_default();
    if positions.len() / 4 * 2 > CODEC_TEMP_WORDS || low_fields.len() / 4 * 3 > CODEC_TEMP_WORDS {
        return None;
    }

    let tags = &source[HEADER_BYTES..tags_end];
    let full_words = &source[tags_end..];
    let mut dictionary = [1u32; 16];
    let mut store = Vec::with_capacity(page_bytes);
    let (mut full_index, mut position_index, mut low_index) = (0, 0, 0);

    for index in 0..page_bytes / 4 {
        let word = match unpack_striped(tags, index, 2)? {
            ZERO => 0,
            MISS => {
                let word = word_at(full_words, full_index)?;
                full_index += 1;
                dictionary[dictionary_slot(word)] = word;
                word
            }
            tag => {
                let slot = usize::from(unpack_striped(positions, position_index, 4)?);
                position_index += 1;
                let entry = &mut dictionary[slot];
                if tag == PARTIAL {
                    let packed = word_at(low_fields, low_index / 3)?;
                    let item = low_index % 3;
                    let field = packed >> (item as u32 * LOW_BITS);
                    // The last field retains bits 31:30 for noncanonical input.
                    let field = if item == 2 { field } else { field & LOW_MASK };
                    *entry = (*entry & !LOW_MASK) | field;
                    low_index += 1;
                }
                *entry
            }
        };
        store.extend(word.to_le_bytes());
    }
    Some(Prepared { status: 0, store })
}

fn word_at(bytes: &[u8], word: usize) -> Option<u32> {
    let start = word * 4;
    Some(u32::from_le_bytes(
        bytes.get(start..start + 4)?.try_into().ok()?,
    ))
}

// Tags and queue positions are striped across four byte lanes per packed word.
fn striped(index: usize, bits: usize) -> (usize, usize) {
    let group = 32 / bits;
    (index / group * 4 + index % 4, (index % group / 4) * bits)
}

fn pack_striped(bytes: &mut [u8], index: usize, bits: usize, value: u8) {
    let (byte, shift) = striped(index, bits);
    bytes[byte] |= value << shift;
}

fn unpack_striped(bytes: &[u8], index: usize, bits: usize) -> Option<u8> {
    let (byte, shift) = striped(index, bits);
    Some((*bytes.get(byte)? >> shift) & ((1 << bits) - 1))
}
