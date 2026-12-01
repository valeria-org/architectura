use archsem::abi;

#[repr(C)]
struct PreviousMemoryLayout {
    address_bits: u16,
    data_bits: u16,
    vendor_space: u16,
    space: u8,
    may_fault: u8,
    endian: u8,
    reserved: [u8; 7],
    detail: *const core::ffi::c_char,
}

#[test]
fn memory_privilege_consumes_only_one_reserved_abi_byte() {
    use core::mem::{align_of, offset_of, size_of};
    assert_eq!(size_of::<abi::Memory>(), size_of::<PreviousMemoryLayout>());
    assert_eq!(
        align_of::<abi::Memory>(),
        align_of::<PreviousMemoryLayout>()
    );
    assert_eq!(
        offset_of!(abi::Memory, detail),
        offset_of!(PreviousMemoryLayout, detail)
    );
    assert_eq!(
        offset_of!(abi::Memory, privilege),
        offset_of!(PreviousMemoryLayout, reserved)
    );
    assert_eq!(
        offset_of!(abi::Memory, reserved),
        offset_of!(abi::Memory, privilege) + 1
    );
    assert_eq!(
        abi::MEMORY_PRIVILEGE_CURRENT,
        0,
        "ordinary accesses retain zero in the old reserved byte"
    );
}
