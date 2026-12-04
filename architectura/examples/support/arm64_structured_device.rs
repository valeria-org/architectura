use core::num::NonZeroU64;
use std::sync::atomic::{AtomicUsize, Ordering};

use architectura::arm64::{
    guest::Bindings,
    pair_memory::ScaGranule,
    regmap,
    unprivileged::{DataPermissions, ExceptionLevel},
};
use architectura::reference::{
    aarch64_asimd_access::{
        AsimdDevicePagePolicy, AsimdMemoryAccess, AsimdMemoryAttributes, AsimdMemoryMapping,
        AsimdMemoryPolicy, AsimdStructuredMemoryControls, AsimdTagCheckMode, StreamingTagChecks,
    },
    ConcreteEnvironment, EnvironmentError, ReferenceCompletion, ReferenceTraceEvent,
};
use architectura_core::{
    AddrSpace, DecodeContext, FaultClass, FaultKind, FaultTrigger, NoDecodeState, RegisterDesc,
};

use super::{bv, execute};

const NORMAL: u64 = 0x7000;
const DEVICE: u64 = 0x9000;
const READ_ONLY: u64 = 0xb000;
static TRANSLATIONS: AtomicUsize = AtomicUsize::new(0);

fn translate<const DEVICE_UNALIGNED: bool>(
    access: AsimdMemoryAccess,
) -> Result<AsimdMemoryMapping, EnvironmentError> {
    TRANSLATIONS.fetch_add(1, Ordering::Relaxed);
    let page = access.logical_address >> 12;
    let (backing, attributes) = match page {
        0 => (
            NORMAL,
            AsimdMemoryAttributes::Normal {
                tag_check: AsimdTagCheckMode::Ignore,
            },
        ),
        1 | 2 => (
            if page == 1 { DEVICE } else { READ_ONLY },
            AsimdMemoryAttributes::Device {
                supports_unaligned: DEVICE_UNALIGNED,
            },
        ),
        _ => {
            return Err(EnvironmentError::architectural_memory_fault(
                FaultKind::new("probe.translation", FaultTrigger::Page, FaultClass::Fault),
                access.kind,
                1,
            ))
        }
    };
    Ok(AsimdMemoryMapping {
        backing_address: backing + (access.logical_address & 4095),
        permissions: DataPermissions {
            privileged_read: true,
            privileged_write: page != 2,
            ..Default::default()
        },
        attributes,
    })
}

fn observe(
    decode: &DecodeContext<NoDecodeState>,
    address: u64,
    store: bool,
    alignment_enforced: bool,
    device_page: AsimdDevicePagePolicy,
    supports_device_unaligned: bool,
) -> (u64, u64, u64) {
    let mut env = ConcreteEnvironment::new()
        .with_arm64_bindings(Bindings::configured(128, 128, 0, 1 << 2, None).unwrap())
        .with_arm64_asimd_memory(AsimdMemoryPolicy {
            access_el: ExceptionLevel::El1,
            streaming_tag_checks: StreamingTagChecks::Check,
            translate: if supports_device_unaligned {
                translate::<true>
            } else {
                translate::<false>
            },
        })
        .with_arm64_asimd_access_controls(AsimdStructuredMemoryControls {
            alignment_enforced,
            sca_granule: ScaGranule::Bytes(NonZeroU64::new(16).unwrap()),
            device_page,
        });
    for (backing, count) in [
        (NORMAL, 48),
        (NORMAL + 4080, 16),
        (DEVICE, 32),
        (READ_ONLY, 32),
    ] {
        env.initialize_memory_bytes(AddrSpace::Data, &bv(backing, 64), &vec![0x7f; count])
            .unwrap();
    }
    let base = regmap::gpr(2, 64);
    env.set_register(base, bv(address, 64)).unwrap();
    env.set_register(regmap::scalable_vector(0), bv(0x5a, 2048))
        .unwrap();
    env.set_register(
        RegisterDesc::physical(regmap::VEC_BASE, regmap::ARCH, 128),
        bv(0x5a, 128),
    )
    .unwrap();
    let before = TRANSLATIONS.load(Ordering::Relaxed);
    let result = execute(decode, &mut env, store);
    let delta = env.register(base).unwrap().low_u64() - address;
    if alignment_enforced && !address.is_multiple_of(8) {
        assert_eq!(TRANSLATIONS.load(Ordering::Relaxed), before);
    }
    match result.completion {
        Ok(ReferenceCompletion::Control(_)) => (0, 0, delta),
        Ok(ReferenceCompletion::ArchitecturalExit(exit)) => {
            let class = match exit.kind.name {
                "aarch64.asimd.alignment" | "aarch64.asimd.device_alignment" => 1,
                "aarch64.asimd.permission" => 2,
                "probe.translation" => 3,
                other => panic!("unexpected fault {other}"),
            };
            let far = result
                .trace
                .iter()
                .find_map(|event| match event {
                    ReferenceTraceEvent::MemoryFault {
                        address,
                        aarch64_asimd_access,
                        ..
                    } => Some(
                        aarch64_asimd_access
                            .map_or(address.low_u64(), |unit| unit.effective_address),
                    ),
                    _ => None,
                })
                .unwrap();
            (class, far, delta)
        }
        other => panic!("address {address:#x}: {other:?}"),
    }
}

pub(super) fn run(decode: &DecodeContext<NoDecodeState>) {
    use AsimdDevicePagePolicy::{Allow, Fault};
    let cases = [
        (0x20, false, false, (0, 0, 8)),
        (0x21, false, false, (0, 0, 8)),
        (0x1008, false, false, (0, 0, 8)),
        (0x1009, false, false, (1, 0x1009, 0)),
        (0x0ffc, false, false, (0, 0, 8)),
        (0x0ffc, true, false, (0, 0, 8)),
        (0x2001, true, false, (1, 0x2001, 0)),
        (0x2008, true, false, (2, 0x2008, 0)),
        (0x3001, false, false, (3, 0x3001, 0)),
        (0x3001, false, true, (1, 0x3001, 0)),
    ];
    for (index, (address, store, strict, expected)) in cases.into_iter().enumerate() {
        let result = observe(decode, address, store, strict, Allow, false);
        assert_eq!(result, expected, "case {index}");
        let (class, far, delta) = result;
        println!("{index} {class} {far:x} {delta}");
    }
    for store in [false, true] {
        let (class, far, delta) = observe(decode, 0x0ffc, store, false, Fault, false);
        assert_eq!((class, far, delta), (1, 0x1000, 0));
        println!("{} {class} {far:x} {delta}", if store { 5 } else { 4 });
    }
    // Inside a finite LSE2 granule the operation reaches translation as a
    // single unit, and strict Device alignment still faults.
    assert_eq!(
        observe(decode, 0x1001, false, false, Allow, false),
        (1, 0x1001, 0)
    );
    for address in [0x1001, 0x1009] {
        assert_eq!(
            observe(decode, address, false, false, Allow, true),
            (0, 0, 8)
        );
    }
}
