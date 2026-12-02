//! Splits one exhaustive sweep across several `#[test]` functions, so the
//! crate's test binary runs it on several cores without changing what it
//! covers.
//!
//! The sweep keeps its loops and calls [`Shard::take`] once per item, in the
//! same order in every part. Part `p` of `n` runs items `p`, `p + n`,
//! `p + 2n`, ..., so the parts are disjoint and together run every item
//! exactly once. An item must not depend on state left by an earlier item.
//!
//! `sharded_tests!(sweep; part_0, part_1, ...)` declares a module named after
//! the sweep function with one test per listed part, so the tests are
//! `<file>::<sweep>::part_<p>` and a filter on the sweep's name runs them all.
//! It takes `n` from the number of parts listed, so no part can go missing.
//! Declare this module as `#[macro_use] #[path = "support/shard.rs"] mod
//! shard;` so the macro is in scope and can name `shard::Shard`.
//!
//! `archsem-ref` and `archsem-lang` each have this file under `tests/support/`;
//! keep the two identical.

/// One part of a sweep; see the module documentation.
pub struct Shard {
    part: usize,
    parts: usize,
    next: usize,
}

impl Shard {
    pub fn new(part: usize, parts: usize) -> Self {
        assert!(part < parts, "part {part} of {parts}");
        Self {
            part,
            parts,
            next: 0,
        }
    }

    /// Whether this part runs the sweep's next item.
    pub fn take(&mut self) -> bool {
        let item = self.next;
        self.next += 1;
        item % self.parts == self.part
    }
}

macro_rules! sharded_tests {
    ($sweep:ident; $($part:ident),+ $(,)?) => {
        mod $sweep {
            sharded_tests!(@part $sweep; [$(stringify!($part)),+].len(); 0usize; $($part),+);
        }
    };
    (@part $sweep:ident; $parts:expr; $index:expr; $part:ident $(, $rest:ident)*) => {
        #[test]
        fn $part() {
            super::$sweep(super::shard::Shard::new($index, $parts))
        }
        sharded_tests!(@part $sweep; $parts; $index + 1; $($rest),*);
    };
    (@part $sweep:ident; $parts:expr; $index:expr;) => {};
}
