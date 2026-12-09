//! Typed inputs for guest-owned Apple system instructions.
//!
//! Register 31 remains an encoded selector. A registered guest runtime
//! resolves that operand and the instruction's effects and reports them
//! through the existing ExtensionBinding or C ABI guest service contract.

#[path = "aarch64_t8030_wkdm.rs"]
pub mod wkdm_t8030;

use super::contract;
use crate::arm64::apple::system::{self, Instruction};
use crate::reference::{EnvironmentError, OpaqueInvocation};

/// Revision 0 carries the 32-bit word and the 64-bit current and next PCs.
/// The exact DC INCPA4K form additionally passes the raw physical X8 operand.
/// Status and translation results are architectural register writes within the
/// same guest mutation report as memory effects and faults.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Invocation {
    pub instruction: Instruction,
    pub word: u32,
    pub pc: u64,
    pub next_pc: u64,
}

impl Invocation {
    /// Recognize these identities without claiming other guest services.
    pub fn decode(invocation: OpaqueInvocation<'_>) -> Result<Option<Self>, EnvironmentError> {
        let identity = &invocation.descriptor.identity;
        if !system::is_binding(&identity.name) {
            return Ok(None);
        }
        let invalid = || {
            EnvironmentError::unsupported("Apple system instruction", "invalid binding contract")
        };
        if identity.revision != 0 {
            return Err(invalid());
        }
        let inputs: &[u16] = if identity.name == Instruction::DcIncpa4k.binding_name() {
            &[32, 64, 64, 64]
        } else {
            &[32, 64, 64]
        };
        contract(invocation, inputs, &[])?;
        let word = invocation.arguments[0].low_u64() as u32;
        let instruction = Instruction::decode(word)
            .filter(|instruction| instruction.binding_name() == identity.name.as_str())
            .ok_or_else(invalid)?;
        Ok(Some(Self {
            instruction,
            word,
            pc: invocation.arguments[1].low_u64(),
            next_pc: invocation.arguments[2].low_u64(),
        }))
    }

    /// The raw physical X8 value captured before DC INCPA4K dispatch.
    /// The guest handles any address eligibility or privilege checks and
    /// the cache effects. Apple's documented caller supplies aligned pages.
    pub fn dc_incpa4k_address(
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Option<u64>, EnvironmentError> {
        let Some(decoded) = Self::decode(invocation)? else {
            return Ok(None);
        };
        Ok((decoded.instruction == Instruction::DcIncpa4k)
            .then(|| invocation.arguments[3].low_u64()))
    }
}
