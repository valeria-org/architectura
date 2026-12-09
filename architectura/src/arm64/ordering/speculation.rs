//! A64 speculative consumption constraints from Arm ARM M.d B2.6.4.
//!
//! The caller supplies prediction state and measured or modeled program
//! points. These constraints do not contribute ordinary memory-order edges.
use super::precedes;
use crate::arm64::release_scope::ProgramPoint;

#[cfg(feature = "reference")]
pub(crate) const CSDB_BINDING: &str = "aarch64.hint.csdb";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prediction {
    DataValue,
    Nzcv { from_conditional_branch: bool },
    SvePredication,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Consumption {
    pub producer: ProgramPoint,
    pub consumer: ProgramPoint,
    pub prediction: Prediction,
    pub architecturally_resolved: bool,
    pub consumer_is_branch: bool,
}

/// One executed CSDB, projected independently of data memory barriers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConsumptionBarrier(ProgramPoint);

impl ConsumptionBarrier {
    #[cfg(feature = "reference")]
    pub fn from_event(
        point: ProgramPoint,
        event: &crate::reference::ExecutionEvent,
    ) -> Option<Self> {
        use crate::reference::{ExecutionEvent, StateDelta};
        match event {
            ExecutionEvent::Opaque {
                descriptor,
                arguments,
                outputs,
                effects: Some(effects),
                fault: None,
                ..
            } if is_csdb(descriptor)
                && arguments.is_empty()
                && outputs.is_empty()
                && effects == &StateDelta::default() =>
            {
                Some(Self(point))
            }
            _ => None,
        }
    }

    pub fn blocks(self, consumption: Consumption) -> bool {
        !consumption.architecturally_resolved
            && !consumption.consumer_is_branch
            && precedes(consumption.producer, self.0)
            && precedes(self.0, consumption.consumer)
            && !matches!(
                consumption.prediction,
                Prediction::Nzcv {
                    from_conditional_branch: true
                }
            )
    }
}

#[cfg(feature = "reference")]
pub(crate) fn is_csdb(descriptor: &architectura_core::OpaqueIntrinsic) -> bool {
    descriptor.identity.revision == 0 && descriptor.identity.name == CSDB_BINDING
}
