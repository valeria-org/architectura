//! Memory attributes for the Non-secure, untagged AT profile.

use crate::reference::aarch64_walk::stage2::{Config, Output};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Cacheability {
    NonCacheable,
    WriteThrough,
    WriteBack,
}

use Cacheability::{NonCacheable, WriteBack, WriteThrough};

#[derive(Clone, Copy)]
struct Cache {
    kind: Cacheability,
    allocation: u8,
    transient: bool,
}

impl Cache {
    const NC: Self = Self {
        kind: NonCacheable,
        allocation: 0,
        transient: false,
    };

    fn from_mair(field: u8) -> Self {
        if field == 4 {
            return Self::NC;
        }
        let allocation = field & 3;
        Self {
            kind: if field & 4 == 0 {
                WriteThrough
            } else {
                WriteBack
            },
            allocation,
            transient: allocation != 0 && field & 8 == 0,
        }
    }

    fn encode(self) -> u8 {
        let cacheability = match self.kind {
            NonCacheable => return 4,
            WriteThrough => 0,
            WriteBack => 4,
        };
        cacheability | (u8::from(!self.transient) << 3) | self.allocation
    }

    fn force_write_back(self) -> Self {
        if self.kind == NonCacheable {
            Self {
                kind: WriteBack,
                allocation: 3,
                transient: false,
            }
        } else {
            Self {
                kind: WriteBack,
                ..self
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Memory {
    Device(u8),
    Normal { outer: Cache, inner: Cache },
}

impl Memory {
    const NC: Self = Self::Normal {
        inner: Cache::NC,
        outer: Cache::NC,
    };

    fn from_mair(attr: u8, has_xs: bool) -> Option<(Self, bool)> {
        if attr >> 4 == 0 {
            let legal = attr & 3 == 0 || (has_xs && attr & 3 == 1);
            return legal.then_some((Self::Device(attr >> 2), attr & 1 == 0));
        }
        match attr {
            0x40 if has_xs => Some((Self::NC, false)),
            0xa0 if has_xs => {
                let cache = Cache::from_mair(0xa);
                Some((
                    Self::Normal {
                        outer: cache,
                        inner: cache,
                    },
                    false,
                ))
            }
            _ if attr & 15 == 0 => None,
            _ => {
                let outer = Cache::from_mair(attr >> 4);
                let inner = Cache::from_mair(attr & 15);
                Some((
                    Self::Normal { outer, inner },
                    outer.kind != WriteBack || inner.kind != WriteBack,
                ))
            }
        }
    }

    fn force_outer_shareable(self) -> bool {
        match self {
            Self::Device(_) => true,
            Self::Normal { outer, inner } => {
                outer.kind == NonCacheable && inner.kind == NonCacheable
            }
        }
    }

    fn encode_par(self, xs: bool) -> u8 {
        match self {
            Self::Device(kind) => (kind << 2) | u8::from(!xs),
            Self::Normal { outer, inner } => {
                if !xs {
                    if outer.kind == WriteThrough
                        && inner.kind == WriteThrough
                        && !outer.transient
                        && outer.allocation == 2
                    {
                        return 0xa0;
                    }
                    if self.force_outer_shareable() {
                        return 0x40;
                    }
                }
                (outer.encode() << 4) | inner.encode()
            }
        }
    }
}

fn shareability(sh: u8) -> u8 {
    // Choose Non-shareable for the constrained-unpredictable encoding 01.
    if sh == 1 {
        0
    } else {
        sh
    }
}

pub(super) fn write_back_shareable(attr: u8, sh: u8, xs: bool) -> bool {
    matches!(sh, 2 | 3)
        && matches!(Memory::from_mair(attr, xs), Some((Memory::Normal { outer, inner }, _))
            if outer.kind == WriteBack && inner.kind == WriteBack)
}

pub(super) fn combine(
    mair: u8,
    stage1_sh: u8,
    stage1_effective_sh: bool,
    has_xs: bool,
    stage2: Output,
    config: Config,
) -> Option<(u8, u8)> {
    let (stage1, xs) = Memory::from_mair(mair, has_xs)?;
    let sh1 = if stage1_effective_sh && stage1.force_outer_shareable() {
        2
    } else {
        shareability(stage1_sh)
    };
    let sh2 = shareability(stage2.shareability);
    let sh = if sh1 == 2 || sh2 == 2 {
        2
    } else {
        sh1.max(sh2)
    };
    let (memory, xs) = if config.force_write_back {
        forced(stage1, xs, stage2.attributes, config.data_cache_enabled)
    } else {
        unforced(stage1, xs, stage2.attributes, config.data_cache_enabled)
    };
    let report_xs = !has_xs || (xs && !stage2.force_non_xs);
    Some((
        memory.encode_par(report_xs),
        if memory.force_outer_shareable() {
            2
        } else {
            sh
        },
    ))
}

fn forced(stage1: Memory, xs: bool, attr: u8, data_cache_enabled: bool) -> (Memory, bool) {
    let (memory, xs) = match attr & 7 {
        device @ 0..=3 => {
            let kind = match stage1 {
                Memory::Device(stage1_kind) => device.min(stage1_kind),
                Memory::Normal { .. } => device,
            };
            (Memory::Device(kind), xs)
        }
        6 => {
            let (outer, inner) = match stage1 {
                Memory::Device(_) => (Cache::NC, Cache::NC),
                Memory::Normal { outer, inner } => (outer, inner),
            };
            (
                Memory::Normal {
                    outer: outer.force_write_back(),
                    inner: inner.force_write_back(),
                },
                false,
            )
        }
        7 => (stage1, xs),
        _ => match stage1 {
            Memory::Device(_) => (stage1, xs),
            Memory::Normal { .. } => (Memory::NC, xs),
        },
    };
    if !data_cache_enabled && matches!(memory, Memory::Normal { .. }) {
        (Memory::NC, xs)
    } else {
        (memory, xs)
    }
}

fn unforced(stage1: Memory, xs: bool, attr: u8, data_cache_enabled: bool) -> (Memory, bool) {
    if attr < 4 {
        let kind = match stage1 {
            Memory::Device(stage1_kind) => attr.min(stage1_kind),
            Memory::Normal { .. } => attr,
        };
        return (Memory::Device(kind), xs);
    }
    match stage1 {
        Memory::Device(_) => (stage1, xs),
        Memory::Normal {
            mut inner,
            mut outer,
        } => {
            let stage2_kind = |field: u8| {
                if !data_cache_enabled || field == 1 {
                    NonCacheable
                } else if field == 2 {
                    WriteThrough
                } else {
                    WriteBack
                }
            };
            outer.kind = outer.kind.min(stage2_kind(attr >> 2));
            inner.kind = inner.kind.min(stage2_kind(attr & 3));
            (
                Memory::Normal { outer, inner },
                xs && !(outer.kind == WriteBack && inner.kind == WriteBack),
            )
        }
    }
}
