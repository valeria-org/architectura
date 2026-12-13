use architectura::core::{AddrSpace, MayFaultPolicy, MemoryEndian, MemoryVolatility};
use bitwright::memory::Endian;

use super::*;

pub struct AccessFault {
    pub condition: Expr,
    pub kind: FaultKind,
    pub code: Option<Expr>,
}

/// Pure host classifier for the flat data space. A successful answer asserts
/// that every nonfaulting address resolves to ordinary RAM, including when
/// volatility depends on the address. Return Unsupported for possible MMIO.
/// Ok(None) additionally asserts that the access cannot fault.
pub type Permissions<'a> = dyn Fn(
        &mut Context,
        MemoryEventKind,
        Expr,
        &MemoryAccessRequest,
    ) -> Result<Option<AccessFault>, Stop>
    + 'a;

impl Emitter<'_, '_, '_> {
    pub(super) fn access(
        &mut self,
        address: Expr,
        data: Option<Expr>,
        cond: Option<Expr>,
        request: MemoryAccessRequest,
    ) -> Result<Expr, Stop> {
        let kind = if data.is_some() {
            MemoryEventKind::Write
        } else {
            MemoryEventKind::Read
        };
        request.validate_for(kind).map_err(|_| Stop::Unsupported)?;
        let endian = match request.endian {
            MemoryEndian::Little => Endian::Little,
            MemoryEndian::Big => Endian::Big,
            _ => return Err(Stop::Unsupported),
        };
        let bits = request.data_width_bits;
        let w = width(bits)?;
        if self.memory.cell_width() != Width::W8 || !bits.is_multiple_of(8) {
            return Err(Stop::Unsupported);
        }
        // Match the complete profile. An additional constraint such as
        // ordering, a mask or structured progress must fail closed.
        let mut supported = MemoryAccessRequest::new(
            AddrSpace::Data,
            self.memory.addr_width().bits(),
            bits,
            8,
            request.endian,
        );
        supported.space_resolution = request.space_resolution.clone();
        supported.may_fault = request.may_fault;
        if request.volatility == MemoryVolatility::AddressDependent {
            // The mandatory host classifier below resolves this fact.
            supported.volatility = request.volatility;
        }
        if cond.is_some() {
            supported = if data.is_some() {
                supported.conventional_guarded_store()
            } else {
                supported.conventional_guarded_load()
            };
        }
        if request != supported {
            return Err(Stop::Unsupported);
        }
        self.check(address, request.address_width_bits)?;
        if let Some(value) = data {
            self.check(value, bits)?;
        }
        let guard = self.cx.and(self.normal, cond.unwrap_or(self.one))?;
        if guard == self.zero {
            return Ok(self.cx.zero(w)?);
        }
        self.budget.memory(self.cx)?;
        let fault = (self.permissions)(self.cx, kind, address, &request)?;
        match request.may_fault {
            MayFaultPolicy::Never if fault.is_some() => return Err(Stop::Unsupported),
            MayFaultPolicy::MustFault
                if !fault.as_ref().is_some_and(|f| f.condition == self.one) =>
            {
                return Err(Stop::Unsupported)
            }
            _ => {}
        }
        let before = self.version;
        let exits_before = self.failures.len();
        let mut completed = guard;
        if let Some(fault) = fault {
            if let Some(code) = fault.code {
                self.cx.width(code)?;
            }
            let denied = self.cx.and(guard, fault.condition)?;
            self.split(
                denied,
                Failure::Fault {
                    kind: fault.kind,
                    code: fault.code,
                    payload: TrapPayload::None,
                },
            )?;
            completed = self.cx.and(guard, self.normal)?;
        }
        let value = if let Some(value) = data {
            if completed != self.zero {
                let written = self
                    .memory
                    .store_endian(self.cx, before, address, value, endian)?;
                self.version = if completed == self.one {
                    written
                } else {
                    self.memory.merge(self.cx, completed, written, before)?
                };
            }
            value
        } else if completed == self.zero {
            self.cx.zero(w)?
        } else {
            let raw = self
                .memory
                .load_endian(self.cx, before, address, bits / 8, endian)?;
            let zero = self.cx.zero(w)?;
            self.cx.select(completed, raw, zero)?
        };
        self.events.push(Event {
            guard,
            effect: Effect::Access {
                kind,
                address,
                request: Box::new(request),
                value,
                completed,
                after: self.version,
            },
        });
        // The faulting access was attempted, but no bytes were transferred.
        if let Some(exit) = self.failures.get_mut(exits_before) {
            exit.attempted += 1;
        }
        Ok(value)
    }
}
