use std::fmt::Write as _;

use architectura::ir::{ConvertKind, FpUnaryKind, Fragment, Node, ValueId};
use architectura::simplify::DemandMask;
use architectura_core::known_bits::KnownBits;
use architectura_core::{
    ControlDestination, ControlGuard, ControlLinkValue, ControlTarget, ControlTransferInner,
    RegisterWritePolicy, SemanticControl,
};

use crate::names::{register_name, ArchFamily};

/// Format raw bytes as lowercase space-separated hex pairs.
pub fn format_bytes_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 3);
    for (idx, b) in bytes.iter().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn val(id: ValueId) -> String {
    format!("v{}", id.0)
}

fn bits_of(fragment: &Fragment, id: ValueId) -> u16 {
    fragment.bits(id).unwrap_or(0)
}

fn policy_suffix(policy: RegisterWritePolicy) -> &'static str {
    match policy {
        RegisterWritePolicy::Default => "",
        RegisterWritePolicy::Merge => " [merge]",
        RegisterWritePolicy::ZeroUpper => " [zero_upper]",
    }
}

/// Format all RTL nodes and the terminal control effect of `fragment` into
/// human-readable lines with architectural register names.
pub fn format_fragment_rtl(fragment: &Fragment, family: ArchFamily) -> (Vec<String>, String) {
    let mut lines = Vec::with_capacity(fragment.nodes.len());
    for node in &fragment.nodes {
        lines.push(format_node(fragment, node, family));
    }
    let control = format_control(&fragment.control);
    (lines, control)
}

fn format_node(fragment: &Fragment, node: &Node, family: ArchFamily) -> String {
    match node {
        Node::Const { dst, value } => {
            let w = bits_of(fragment, *dst);
            format!("{} : i{w} = const {value:#x}", val(*dst))
        }
        Node::WideConst { dst, limbs, bits } => {
            let hex = limbs_to_hex(limbs, *bits);
            format!("{} : i{bits} = wide_const {hex}", val(*dst))
        }
        Node::OpaqueValue { dst } => {
            let w = bits_of(fragment, *dst);
            format!("{} : i{w} = opaque", val(*dst))
        }
        Node::Choice { dst, spec } => {
            let w = bits_of(fragment, *dst);
            format!(
                "{} : i{w} = choice({:?}, scope={:?}, domain={:?})",
                val(*dst),
                spec.request.kind,
                spec.request.scope,
                spec.request.domain
            )
        }
        Node::ReadReg { dst, reg } => {
            let name = register_name(family, *reg);
            format!("{} : i{} = read_reg {name}", val(*dst), reg.bits)
        }
        Node::BinOp {
            dst,
            op,
            a,
            b,
            bits,
        } => {
            format!("{} : i{bits} = {op:?}({}, {})", val(*dst), val(*a), val(*b))
        }
        Node::UnOp { dst, op, a, bits } => {
            format!("{} : i{bits} = {op:?}({})", val(*dst), val(*a))
        }
        Node::Compare { dst, op, a, b } => {
            format!("{} : i1 = cmp.{op:?}({}, {})", val(*dst), val(*a), val(*b))
        }
        Node::Convert {
            dst,
            kind,
            a,
            to_bits,
        } => {
            let op = match kind {
                ConvertKind::Zext => "zext",
                ConvertKind::Sext => "sext",
                ConvertKind::Trunc => "trunc",
            };
            format!("{} : i{to_bits} = {op}({})", val(*dst), val(*a))
        }
        Node::Select {
            dst,
            cond,
            if_true,
            if_false,
        } => {
            let w = bits_of(fragment, *dst);
            format!(
                "{} : i{w} = select({}, {}, {})",
                val(*dst),
                val(*cond),
                val(*if_true),
                val(*if_false)
            )
        }
        Node::ExtractElement {
            dst,
            vector,
            lane,
            element_bits,
        } => {
            format!(
                "{} : i{element_bits} = extract({}, lane={lane})",
                val(*dst),
                val(*vector)
            )
        }
        Node::InsertElement {
            dst,
            vector,
            element,
            lane,
            total_bits,
        } => {
            format!(
                "{} : i{total_bits} = insert({}, {}, lane={lane})",
                val(*dst),
                val(*vector),
                val(*element)
            )
        }
        Node::Load { dst, addr, request } => {
            format!(
                "{} : i{} = load({:?}, addr={}, endian={:?})",
                val(*dst),
                request.data_width_bits,
                request.address_space,
                val(*addr),
                request.endian
            )
        }
        Node::LoadCond {
            dst,
            addr,
            cond,
            request,
        } => {
            format!(
                "{} : i{} = load_cond({:?}, addr={}, cond={})",
                val(*dst),
                request.data_width_bits,
                request.address_space,
                val(*addr),
                val(*cond)
            )
        }
        Node::LoadTry {
            dst,
            fault,
            addr,
            cond,
            request,
        } => {
            format!(
                "({}, {}) : (i{}, i1) = load_try({:?}, addr={}, cond={})",
                val(*dst),
                val(*fault),
                request.data_width_bits,
                request.address_space,
                val(*addr),
                val(*cond)
            )
        }
        Node::Store {
            addr,
            value,
            request,
        } => {
            format!(
                "store({:?}, addr={}, val={}, i{})",
                request.address_space,
                val(*addr),
                val(*value),
                request.data_width_bits
            )
        }
        Node::StoreCond {
            addr,
            value,
            cond,
            request,
        } => {
            format!(
                "store_cond({:?}, addr={}, val={}, cond={}, i{})",
                request.address_space,
                val(*addr),
                val(*value),
                val(*cond),
                request.data_width_bits
            )
        }
        Node::ProbeWrite {
            addr,
            cond,
            request,
        } => {
            let cond_str = cond.map_or_else(|| "none".to_string(), val);
            format!(
                "probe_write({:?}, addr={}, cond={cond_str}, i{})",
                request.address_space,
                val(*addr),
                request.data_width_bits
            )
        }
        Node::WriteReg { reg, value, policy } => {
            let name = register_name(family, *reg);
            format!(
                "write_reg {name} : i{} = {}{}",
                reg.bits,
                val(*value),
                policy_suffix(*policy)
            )
        }
        Node::WriteRegCond {
            reg,
            value,
            cond,
            policy,
        } => {
            let name = register_name(family, *reg);
            format!(
                "write_reg_cond {name} : i{} = {} if {}{}",
                reg.bits,
                val(*value),
                val(*cond),
                policy_suffix(*policy)
            )
        }
        Node::IndexedRegisterRead { bank, index } => {
            format!("indexed_reg_read(bank={:?}, index={})", bank, val(*index))
        }
        Node::IndexedRegisterWrite { bank, index, value } => {
            format!(
                "indexed_reg_write(bank={:?}, index={}, val={})",
                bank,
                val(*index),
                val(*value)
            )
        }
        Node::FpUnary {
            dst,
            status,
            kind,
            value,
            from_bits,
            to_bits,
            ..
        } => {
            let kind_str = match kind {
                FpUnaryKind::Unary(op) => format!("{op:?}"),
                FpUnaryKind::Convert => "Convert".to_string(),
                FpUnaryKind::ToInteger { signed } => format!("ToInt(signed={signed})"),
                FpUnaryKind::FromInteger { signed } => format!("FromInt(signed={signed})"),
            };
            match status {
                Some(st) => format!(
                    "({}, {}) = fp_unary.{kind_str}({}, f{from_bits}->f{to_bits})",
                    val(*dst),
                    val(*st),
                    val(*value)
                ),
                None => format!(
                    "{} = fp_unary.{kind_str}({}, f{from_bits}->f{to_bits})",
                    val(*dst),
                    val(*value)
                ),
            }
        }
        Node::FpCompare {
            dst,
            status,
            pred,
            a,
            b,
            bits,
        } => match status {
            Some(st) => format!(
                "({}, {}) = fp_cmp.{pred:?}({}, {}, f{bits})",
                val(*dst),
                val(*st),
                val(*a),
                val(*b)
            ),
            None => format!(
                "{} = fp_cmp.{pred:?}({}, {}, f{bits})",
                val(*dst),
                val(*a),
                val(*b)
            ),
        },
        Node::FpBinOp {
            dst,
            op,
            a,
            b,
            bits,
        } => {
            format!(
                "{} : f{bits} = fp.{op:?}({}, {})",
                val(*dst),
                val(*a),
                val(*b)
            )
        }
        Node::FpBinOpStatus {
            dst,
            status,
            op,
            a,
            b,
            bits,
            round,
            ..
        } => {
            format!(
                "({}, {}) = fp.{op:?}({}, {}, f{bits}, {round:?})",
                val(*dst),
                val(*status),
                val(*a),
                val(*b)
            )
        }
        Node::FpFma {
            dst,
            a,
            b,
            c,
            bits,
            round,
            ..
        } => {
            format!(
                "{} : f{bits} = fp_fma({}, {}, {}, {round:?})",
                val(*dst),
                val(*a),
                val(*b),
                val(*c)
            )
        }
        Node::FpFmaStatus {
            dst,
            status,
            a,
            b,
            c,
            bits,
            round,
            ..
        } => {
            format!(
                "({}, {}) = fp_fma({}, {}, {}, f{bits}, {round:?})",
                val(*dst),
                val(*status),
                val(*a),
                val(*b),
                val(*c)
            )
        }
        Node::Intrinsic {
            descriptor,
            dst,
            args,
            ..
        } => {
            let arg_list: Vec<String> = args.iter().copied().map(val).collect();
            match dst {
                Some(d) => format!(
                    "{} = intrinsic {}({})",
                    val(*d),
                    descriptor.identity.name,
                    arg_list.join(", ")
                ),
                None => format!(
                    "intrinsic {}({})",
                    descriptor.identity.name,
                    arg_list.join(", ")
                ),
            }
        }
        Node::IntrinsicMulti {
            descriptor,
            dsts,
            args,
            ..
        } => {
            let dst_list: Vec<String> = dsts.iter().copied().map(val).collect();
            let arg_list: Vec<String> = args.iter().copied().map(val).collect();
            format!(
                "({}) = intrinsic {}({})",
                dst_list.join(", "),
                descriptor.identity.name,
                arg_list.join(", ")
            )
        }
        Node::AtomicRmw {
            dst,
            op,
            addr,
            value,
            event,
        } => {
            format!(
                "{} : i{} = atomic_rmw.{op:?}({:?}, addr={}, val={})",
                val(*dst),
                event.request().data_width_bits,
                event.request().address_space,
                val(*addr),
                val(*value)
            )
        }
        Node::AtomicCmpxchg {
            old,
            ok,
            addr,
            expected,
            desired,
            event,
        } => {
            format!(
                "({}, {}) = atomic_cmpxchg({:?}, addr={}, exp={}, des={}, i{})",
                val(*old),
                val(*ok),
                event.request().address_space,
                val(*addr),
                val(*expected),
                val(*desired),
                event.request().data_width_bits
            )
        }
        Node::LoadExcl { dst, addr, event } => {
            format!(
                "{} : i{} = load_excl({:?}, addr={})",
                val(*dst),
                event.request().data_width_bits,
                event.request().address_space,
                val(*addr)
            )
        }
        Node::StoreExcl {
            dst,
            addr,
            value,
            event,
        } => {
            format!(
                "{} : i1 = store_excl({:?}, addr={}, val={}, i{})",
                val(*dst),
                event.request().address_space,
                val(*addr),
                val(*value),
                event.request().data_width_bits
            )
        }
        Node::Fence { request } => format!("fence({request:?})"),
        Node::ClearReservation { reservation } => format!("clear_reservation({reservation:?})"),
        Node::Commit => "commit".to_string(),
        Node::Fault { kind } => format!("fault({kind:?})"),
        Node::TrapIf {
            cond,
            kind,
            error_code,
        } => match error_code {
            Some(code) => format!("trap_if({}, {kind:?}, code={})", val(*cond), val(*code)),
            None => format!("trap_if({}, {kind:?})", val(*cond)),
        },
        Node::Require { pred, reason } => {
            format!("require({}, \"{reason}\")", val(*pred))
        }
    }
}

/// Format a terminal `SemanticControl<ValueId>` into human-readable text.
pub fn format_control(control: &SemanticControl<ValueId>) -> String {
    match control.inner() {
        ControlTransferInner::Edges(edges) => {
            let succs: Vec<String> = edges
                .successors()
                .iter()
                .map(|succ| {
                    let guard = format_guard(succ.guard());
                    let dest = format_destination(succ.destination());
                    if guard.is_empty() {
                        format!("{:?} -> {dest}", succ.role())
                    } else {
                        format!("{:?} [{guard}] -> {dest}", succ.role())
                    }
                })
                .collect();
            format!("{:?}: {}", edges.kind(), succs.join(" | "))
        }
        ControlTransferInner::Call(call) => {
            let target = format_destination(call.target().destination());
            let link = match call.link().return_address() {
                ControlLinkValue::NextInstruction => "next_insn".to_string(),
                ControlLinkValue::Direct(va) => format!("{va:#x}"),
                ControlLinkValue::Computed(v) => val(*v),
            };
            let cont = call
                .continuation()
                .map_or_else(|| "none".to_string(), |c| format_target(c.target()));
            format!("Call: target={target}, link={link}, cont={cont}")
        }
        ControlTransferInner::Repeat(rep) => {
            let cond = val(*rep.condition());
            let exit = format_destination(rep.exit().destination());
            format!(
                "Repeat: cond={cond}, body={}, latch={}, exit={exit}",
                rep.body().entry.mnemonic,
                rep.body().latch.revision().get(),
            )
        }
        ControlTransferInner::LoopLatch(latch) => {
            format!("LoopLatch: cond={}", val(*latch.condition()))
        }
    }
}

fn format_guard(guard: &ControlGuard<ValueId>) -> String {
    match guard {
        ControlGuard::Always => String::new(),
        ControlGuard::When(v) => format!("when {}", val(*v)),
        ControlGuard::Unless(v) => format!("unless {}", val(*v)),
        ControlGuard::SelectorEquals { selector, value } => {
            format!("{} == {value:?}", val(*selector))
        }
        ControlGuard::SelectorDefault { selector } => format!("default({})", val(*selector)),
        _ => format!("{guard:?}"),
    }
}

fn format_destination(dest: &ControlDestination<ControlTarget<ValueId>>) -> String {
    match dest {
        ControlDestination::Target(t) => format_target(t),
        ControlDestination::Trap(trap) => format!("Trap({:?})", trap.kind()),
        ControlDestination::Stop(stop) => format!("Stop({:?})", stop.reason()),
        ControlDestination::Incomplete(inc) => format!("Incomplete({:?})", inc.reason()),
    }
}

fn format_target(target: &ControlTarget<ValueId>) -> String {
    match target {
        ControlTarget::NextInstruction => "next_insn".to_string(),
        ControlTarget::Direct(va) => format!("{va:#x}"),
        ControlTarget::Indirect(v) => format!("indirect({})", val(*v)),
        _ => format!("{target:?}"),
    }
}

/// Format little-endian `limbs` covering `width` bits as `0x...`.
pub fn limbs_to_hex(limbs: &[u64], width: u16) -> String {
    if width == 0 {
        return "0x0".to_string();
    }
    let hex_digits = usize::from(width).div_ceil(4);
    let mut digits = String::with_capacity(hex_digits + 2);
    digits.push_str("0x");
    let total_limbs = usize::from(width).div_ceil(64);
    let mut started = false;
    for limb_idx in (0..total_limbs).rev() {
        let mut limb = limbs.get(limb_idx).copied().unwrap_or(0);
        if limb_idx + 1 == total_limbs {
            let rem = usize::from(width) % 64;
            if rem != 0 {
                limb &= (1u64 << rem) - 1;
            }
        }
        if !started {
            if limb == 0 && limb_idx > 0 {
                continue;
            }
            let _ = write!(digits, "{limb:x}");
            started = true;
        } else {
            let _ = write!(digits, "{limb:016x}");
        }
    }
    if !started {
        digits.push('0');
    }
    digits
}

/// Format little-endian `limbs` covering `width` bits as decimal if `width <= 128`.
pub fn limbs_to_dec(limbs: &[u64], width: u16) -> Option<String> {
    if width == 0 {
        return Some("0".to_string());
    }
    if width > 128 {
        return None;
    }
    let lo = limbs.first().copied().unwrap_or(0);
    let hi = if width > 64 {
        limbs.get(1).copied().unwrap_or(0)
    } else {
        0
    };
    let mut val = u128::from(lo) | (u128::from(hi) << 64);
    if width < 128 {
        val &= (1u128 << width) - 1;
    }
    Some(val.to_string())
}

/// Format a `KnownBits` lattice element as an MSB-to-LSB `'0'`/`'1'`/`'?'` string.
pub fn known_bits_pattern(known: &KnownBits) -> String {
    let width = known.width();
    let mut out = String::with_capacity(usize::from(width));
    for bit in (0..width).rev() {
        let limb = usize::from(bit / 64);
        let mask = 1u64 << (bit % 64);
        let z = known.known_zero_limb(limb).unwrap_or(0) & mask != 0;
        let o = known.known_one_limb(limb).unwrap_or(0) & mask != 0;
        out.push(match (z, o) {
            (true, false) => '0',
            (false, true) => '1',
            _ => '?',
        });
    }
    out
}

/// Return known-zero mask as hex for `KnownBits`.
pub fn known_zero_hex(known: &KnownBits) -> String {
    let count = usize::from(known.width()).div_ceil(64);
    let limbs: Vec<u64> = (0..count)
        .map(|i| known.known_zero_limb(i).unwrap_or(0))
        .collect();
    limbs_to_hex(&limbs, known.width())
}

/// Return known-one mask as hex for `KnownBits`.
pub fn known_one_hex(known: &KnownBits) -> String {
    let count = usize::from(known.width()).div_ceil(64);
    let limbs: Vec<u64> = (0..count)
        .map(|i| known.known_one_limb(i).unwrap_or(0))
        .collect();
    limbs_to_hex(&limbs, known.width())
}

/// Format a `DemandMask` as an MSB-to-LSB `'1'`/`'.'` string.
pub fn demand_mask_pattern(mask: &DemandMask) -> String {
    let width = mask.width();
    let mut out = String::with_capacity(usize::from(width));
    for bit in (0..width).rev() {
        out.push(if mask.contains(bit) { '1' } else { '.' });
    }
    out
}
