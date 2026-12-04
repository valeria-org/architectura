//! Runtime preparation and memory requests for scalar ordered SIMD transfers.
use super::aarch64_memory::{check_simd, check_sp};
use super::{
    BitVector, EnvironmentError, MemoryDelta, MemoryEnvironment, OpaqueInvocation, OpaqueResult,
    RegisterEnvironment, StateDelta,
};
use crate::arm64::{guest::Bindings, pair_memory::SIMD_ORDERED, rcpc::SimdUnscaled};
use architectura_core::{
    AddrSpace, Atomicity, MayFaultPolicy, MemoryAccessRequest, MemoryEndian, MemoryOrdering,
    OpaqueMemoryBehavior, OpaqueValueRef,
};

pub use super::aarch64_memory::MemoryControls;

#[derive(Clone, Copy)]
enum Service {
    Prepare,
    Load,
    Store,
}

fn service(i: OpaqueInvocation<'_>) -> Option<Service> {
    Some(match i.descriptor.identity.name.as_str() {
        "aarch64.rcpc.simd.prepare" => Service::Prepare,
        "aarch64.rcpc.simd.load" => Service::Load,
        "aarch64.rcpc.simd.store" => Service::Store,
        _ => return None,
    })
}

pub fn effect_bound(i: OpaqueInvocation<'_>) -> Option<usize> {
    Some(match service(i)? {
        Service::Prepare | Service::Load => 0,
        Service::Store => i
            .arguments
            .first()
            .and_then(|word| SimdUnscaled::decode(word.low_u64() as u32))
            .map_or(0, |form| usize::from(form.bits / 8)),
    })
}

pub fn invoke<E: MemoryEnvironment + RegisterEnvironment>(
    env: &mut E,
    i: OpaqueInvocation<'_>,
    memory: MemoryControls,
    bindings: Option<&Bindings>,
) -> Result<Option<OpaqueResult>, EnvironmentError> {
    let Some(service) = service(i) else {
        return Ok(None);
    };
    let invalid = || {
        EnvironmentError::failure(
            "AArch64 ordered SIMD transfer",
            "incorrect service contract",
        )
    };
    let [word, address, data @ ..] = i.arguments else {
        return Err(invalid());
    };
    let Some(form) = SimdUnscaled::decode(word.low_u64() as u32) else {
        return Err(invalid());
    };
    if i.descriptor.identity.revision != 0
        || word.bits() != 32
        || address.bits() != 64
        || !matches!(memory.endian, MemoryEndian::Little | MemoryEndian::Big)
    {
        return Err(invalid());
    }
    let mut effects = StateDelta::default();
    let result = match service {
        Service::Prepare
            if data.is_empty() && i.descriptor.outputs.iter().map(|o| o.bits).eq([64]) =>
        {
            prepare(env, form, address.low_u64(), memory, bindings)
                .map(|address| vec![BitVector::from_u64(address, 64).unwrap()])
        }
        Service::Load | Service::Store => {
            let load = matches!(service, Service::Load);
            let ordering = if load {
                MemoryOrdering::AcquirePerLocation
            } else {
                MemoryOrdering::Release
            };
            let atomicity = Atomicity::GuestDefined {
                policy: SIMD_ORDERED,
                group: None,
            };
            let valid = if load {
                data.is_empty() && i.descriptor.outputs.iter().map(|o| o.bits).eq([form.bits])
            } else {
                matches!(data, [value] if value.bits() == form.bits)
                    && i.descriptor.outputs.is_empty()
            };
            if !valid
                || load != form.load
                || !matches!(&i.descriptor.memory, OpaqueMemoryBehavior::Events(events)
                    if matches!(events.as_slice(), [event] if event.atomicity == atomicity
                        && event.ordering == ordering && event.address == Some(OpaqueValueRef::Input(1))))
            {
                return Err(invalid());
            }
            env.preflight_guest_atomicity(SIMD_ORDERED)?;
            let mut request =
                MemoryAccessRequest::new(AddrSpace::Data, 64, form.bits, 8, memory.endian);
            request.atomicity = atomicity;
            request.ordering = ordering;
            request.may_fault = MayFaultPolicy::MayFault;
            if load {
                env.load_memory(address, &request).map(|value| vec![value])
            } else {
                store_ordered_transfer(env, &mut effects, address, &data[0], request)
                    .map(|()| vec![])
            }
        }
        Service::Prepare => return Err(invalid()),
    };
    let (outputs, fault) = match result {
        Ok(outputs) => (outputs, None),
        Err(
            fault @ (EnvironmentError::ArchitecturalFault { .. }
            | EnvironmentError::ArchitecturalValueFault { .. }
            | EnvironmentError::ArchitecturalMemoryFault { .. }),
        ) => (vec![], Some(fault)),
        Err(error) => return Err(error),
    };
    Ok(Some(OpaqueResult {
        outputs,
        effects: Some(effects),
        fault,
    }))
}

fn prepare<E: RegisterEnvironment>(
    env: &mut E,
    form: SimdUnscaled,
    base: u64,
    memory: MemoryControls,
    bindings: Option<&Bindings>,
) -> Result<u64, EnvironmentError> {
    if let Some(bindings) = bindings {
        if !(bindings.has_feature("LRCPC3") || bindings.has_feature("SVE_LRCPC")) {
            return Err(EnvironmentError::architectural_fault(
                crate::arm64::programs::AARCH64_UNDEFINED_INSTRUCTION,
            ));
        }
        check_simd(env, bindings)?;
    }
    check_sp(base, form.uses_sp && memory.enforce_sp_alignment)?;
    let offset = i64::from(form.offset) as u64;
    Ok(memory.cpa.address_add(base, offset) & memory.address_mask)
}

pub(crate) fn store_ordered_transfer<E: MemoryEnvironment>(
    env: &mut E,
    delta: &mut StateDelta,
    address: &BitVector,
    value: &BitVector,
    request: MemoryAccessRequest,
) -> Result<(), EnvironmentError> {
    let Some(bound) = env.memory_store_progress_bound(address, value, &request)? else {
        let previous = env.store_memory(address, value, &request)?;
        delta.memory.push(MemoryDelta {
            address: address.clone(),
            request,
            previous,
            value: value.clone(),
            aarch64_asimd_access: None,
        });
        return Ok(());
    };
    if !(1..=request.data_width_bits / 8).contains(&bound) {
        return Err(EnvironmentError::failure(
            "AArch64 ordered transfer",
            "invalid store fragment bound",
        ));
    }
    let progress = env.store_memory_progress(address, value, &request)?;
    let writes =
        super::execution::validate_store_progress(address, value, &request, bound, &progress)
            .map_err(|error| {
                EnvironmentError::failure("AArch64 ordered transfer", error.to_string())
            })?;
    delta.memory.extend(writes);
    progress.fault.map_or(Ok(()), Err)
}
