//! Operand geometry for Arm's TLBI, TLBIP and GPT range operations.
use super::entries::{low_mask, ADDRESS_MATCH_BITS};
use super::{
    AddressRange, DescriptorWidth, EntryContext, Granule, Operation, SelectionError, Tlbi,
};

/// Effective address-regime inputs for the Arm range helpers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OperandRangeConfig {
    /// The selected regime uses HasLargeAddress() for its scalar range operand.
    pub large_address: bool,
    /// FEAT_LVA3 is implemented.
    pub lva3: bool,
    /// FEAT_D128 is implemented. Used by GPT ranges with a 56-bit PA size.
    pub d128: bool,
}

impl Tlbi {
    /// Decode the range from a checked Xt value or packed Xt/Xt+1 pair.
    /// None means the instruction has no range or selects no required range.
    pub fn decode_operand_range(
        self,
        operand: u128,
        context: EntryContext,
        config: OperandRangeConfig,
    ) -> Result<Option<AddressRange>, SelectionError> {
        let operand = if self.rt() == 31 { 0 } else { operand };
        let low = operand as u64;
        if self.operation() == Operation::GptRange {
            return gpt_range(low, context, config);
        }
        if !matches!(
            self.operation(),
            Operation::RangeVa | Operation::RangeVaAllAsids | Operation::RangeIpa
        ) {
            return Ok(None);
        }
        let Some(granule) = Granule::decode((low >> 46 & 3) as u8) else {
            return Ok(None);
        };
        let granule_bits = granule_bits(granule);
        let scale = (low >> 44 & 3) as u8;
        let count = (low >> 39 & 31) + 1;
        let length = count << (5 * scale + 1 + granule_bits);
        let ttl = (low >> 37 & 3) as u8;

        let start = if self.paired() {
            let address = ((operand >> 64) as u64 & low_mask(44)) << 12;
            address & !low_mask(granule_bits)
        } else {
            let encoded_base = low & low_mask(37);
            let signed_base = ((encoded_base << 27) as i64 >> 27) as u64;
            let base_shift = if context.lpa2 && config.large_address {
                16
            } else {
                granule_bits
            };
            signed_base << base_shift
        };
        let width = self.descriptor_format(low, context.tlbid_implemented);
        let alignment = if self.paired() {
            if width == DescriptorWidth::Bits128 && ttl != 0 {
                // TranslationSize for 16-byte descriptors and a final level of 3.
                // Paired level 1 is defined for 16 KiB without FEAT_LPA2.
                granule_bits + (3 - ttl) * (granule_bits - 4)
            } else {
                granule_bits
            }
        } else {
            // These are the unpredictable-alignment cases specified for
            // the 64-bit range instructions.
            match (granule, ttl) {
                (Granule::K4, 1) => 30,
                (Granule::K4, 2) => 21,
                (Granule::K16, 2) => 25,
                (Granule::K64, 1) => 42,
                (Granule::K64, 2) => 29,
                _ => granule_bits,
            }
        };
        let address_mask = low_mask(ADDRESS_MATCH_BITS);
        if start & low_mask(alignment) != 0 {
            return Err(SelectionError::UnpredictableRangeAlignment {
                base: start & address_mask,
                alignment_bits: alignment,
            });
        }

        let mut end = start.wrapping_add(length);
        let changed = start ^ end;
        let saturate_at = if self.paired() {
            (changed & (1 << 55) != 0).then_some(55)
        } else if config.lva3 && changed & (1 << 56) != 0 {
            Some(56)
        } else {
            (changed & (1 << 52) != 0).then_some(52)
        };
        if let Some(bit) = saturate_at {
            end = (0u64.wrapping_sub(start >> bit & 1) << bit) | low_mask(bit);
        }
        Ok(AddressRange::new(start & address_mask, end & address_mask))
    }
}

fn gpt_range(
    operand: u64,
    context: EntryContext,
    config: OperandRangeConfig,
) -> Result<Option<AddressRange>, SelectionError> {
    if !(1..=ADDRESS_MATCH_BITS).contains(&context.pa_bits) {
        return Err(SelectionError::InvalidPaBits);
    }
    let (Some(granule), Some(size_bits)) = (context.gpt_granule, gpt_size_bits(operand)) else {
        // Reserved PGS or SIZE has no required invalidation.
        return Ok(None);
    };
    let granule_bits = granule_bits(granule);
    let mut base = ((operand & low_mask(40)) << 12) & !low_mask(granule_bits);
    if config.d128 && context.pa_bits == ADDRESS_MATCH_BITS {
        base |= (operand >> 40 & 15) << 52;
    }
    let effective_size = size_bits.max(granule_bits);
    let limit = 1u64 << context.pa_bits;
    if base >= limit || base & low_mask(effective_size) != 0 {
        return Ok(None);
    }
    let end = (base + (1 << effective_size)).min(limit);
    Ok(AddressRange::new(base, end))
}

pub(super) fn gpt_size_bits(operand: u64) -> Option<u8> {
    let sizes = [12, 14, 16, 21, 25, 29, 30, 34, 36, 39];
    sizes.get((operand >> 44 & 31) as usize).copied()
}

const fn granule_bits(granule: Granule) -> u8 {
    match granule {
        Granule::K4 => 12,
        Granule::K16 => 14,
        Granule::K64 => 16,
    }
}
