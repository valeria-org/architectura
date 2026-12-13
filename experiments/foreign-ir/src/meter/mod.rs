//! Thread-local requested heap measurements for standalone benchmark binaries.
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

#[derive(Clone, Copy, Default)]
pub struct Heap {
    pub calls: usize,
    pub live: usize,
    pub peak: usize,
}

thread_local! {
    static METER: Cell<Option<Heap>> = const { Cell::new(None) };
}

fn account(up: usize, down: usize) {
    // No locks, formatting or allocation inside allocator hooks.
    let _ = METER.try_with(|m| {
        if let Some(mut stats) = m.get() {
            stats.calls = stats.calls.wrapping_add(usize::from(up != 0));
            stats.live = stats.live.saturating_sub(down).saturating_add(up);
            stats.peak = stats.peak.max(stats.live);
            m.set(Some(stats));
        }
    });
}

struct Meter;

// SAFETY: Layout and pointers pass directly to System. Each successful
// allocation is counted on this thread. The standard realloc fallback uses
// the same hooks, including the transient overlap of old and new storage.
unsafe impl GlobalAlloc for Meter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            account(layout.size(), 0);
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        account(0, layout.size());
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Meter = Meter;

pub fn measure<T>(f: impl FnOnce() -> T) -> (T, Heap) {
    METER.set(Some(Heap::default()));
    let result = f();
    (result, METER.replace(None).unwrap())
}
